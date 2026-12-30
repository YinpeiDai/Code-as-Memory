"""RememberColor9 controller: remember cue colour, find same-colour cube, touch it."""
import base64
import io
import json
import os
import sys
import time
import traceback

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import perception as P  # noqa: E402

OUT_DIR = "/workspace/output"
CFG = dict(
    gain=2.0,            # action = clip(err/0.1*gain)
    rot_gain=1.5,
    z_safe=0.075,        # TCP z kept until xy aligned (cube tops at 0.04)
    xy_tol_descend=0.012,
    z_touch=0.040,       # final TCP target z for press (closed fingers; resting TCP ~0.048)
    z_contact=0.060,     # TCP below this and stalled -> touching
    cone=0.6,            # z_safe + cone*xy_err during approach
    hold_push=-0.15,
    z_contact_expect=0.046,  # resting TCP z on cube top is ~0.048
    z_k=0.6, z_vmin=0.013, z_vmax=0.045,  # touch-phase z velocity profile (m/step)
    gripper=1.0,         # +1 closes (tool convention)
    hold_steps=3,
    hold_brake=1.0,
    hold_brake_max=0.3,
    max_wait=12,
)


class Log:
    def __init__(self):
        os.makedirs(OUT_DIR, exist_ok=True)
        self.f = open(os.path.join(OUT_DIR, "controller_log.jsonl"), "a")

    def __call__(self, **kw):
        kw["t"] = time.time()
        line = json.dumps(kw, default=lambda o: np.asarray(o).tolist())
        self.f.write(line + "\n"); self.f.flush()
        print(line)


def parse(reply):
    meta = None
    imgs = []
    for b in reply.get("content", []):
        if b.get("type") == "text" and meta is None:
            try:
                meta = json.loads(b["text"])
            except Exception:
                pass
        elif b.get("type") == "image":
            imgs.append(b)
    obs = dict(meta=meta or {})
    if meta is None:
        return obs
    for att in meta.get("attachments", []):
        idx = att["content_index"]
        # content index counts all blocks; text block is index 0
        blocks = reply["content"]
        if idx >= len(blocks):
            continue
        im = Image.open(io.BytesIO(base64.b64decode(blocks[idx]["data"])))
        a = np.array(im)
        if att["kind"] == "rgb":
            obs[att["camera"] + "_rgb"] = a[..., :3]
        else:
            obs[att["camera"] + "_depth"] = a.astype(np.float64) * 0.001
    obs["state"] = np.array(meta.get("state", [np.nan] * 8), float)
    obs["step_id"] = meta.get("step_id")
    obs["ended"] = bool(meta.get("episode_ended", False))
    lim = meta.get("episode_limits") or {}
    obs["remaining"] = lim.get("remaining_episode_steps")
    obs["K"] = {c: np.array(v["matrix"], float) for c, v in (meta.get("camera_intrinsics") or {}).items()}
    obs["c2w"] = {c: P.opengl_pose_to_cv(np.array(v["position_m"]), np.array(v["quaternion_wxyz"]))
                  for c, v in (meta.get("camera_poses") or {}).items()}
    return obs


def cubes(obs, cam):
    if cam + "_rgb" not in obs or cam + "_depth" not in obs or cam not in obs["K"]:
        return []
    try:
        return P.find_cubes(obs[cam + "_rgb"], obs[cam + "_depth"], obs["K"][cam], obs["c2w"][cam])
    except Exception:
        return []


def rpy_to_R(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def aa_to_R(w):
    w = np.asarray(w, float)
    th = np.linalg.norm(w)
    if th < 1e-9:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def rot_log(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    th = np.arccos(c)
    if th < 1e-6:
        return np.zeros(3)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(th))
    return w * th


class Robot:
    def __init__(self, ctx, log):
        self.ctx, self.log = ctx, log
        self.obs = parse(ctx.call("mikasa_observe"))
        # live state[3:6] is an axis-angle rotation vector (verified vs wrist camera quaternion)
        self.R0 = aa_to_R(self.obs["state"][3:6])

    def step(self, rows):
        rows = [[float(np.clip(v, -1, 1)) for v in r] for r in rows]
        reply = self.ctx.call("mikasa_step", actions=rows)
        self.obs = parse(reply)
        return self.obs

    def rot_action(self):
        R = aa_to_R(self.obs["state"][3:6])
        err = rot_log(self.R0 @ R.T)  # world-frame rotation taking current to desired (actions are world-frame)
        return np.clip(err / 0.1 * CFG["rot_gain"], -1, 1)

    def move_row(self, target, grip):
        tcp = self.obs["state"][:3]
        a = np.clip((np.asarray(target) - tcp) / 0.1 * CFG["gain"], -1, 1)
        return list(a) + list(self.rot_action()) + [grip]


def color_dist(a, b):
    return float(np.abs(np.asarray(a, float) - np.asarray(b, float)).sum())


def get_cue(robot, log):
    """Cue colour from current (step 0) observation; front + wrist."""
    obs = robot.obs
    best = None
    for cam in ("wrist", "front"):
        cs = cubes(obs, cam)
        log(ev="cue_scan", cam=cam, n=len(cs), cols=[c["rgb_top"] for c in cs])
        if len(cs) >= 1:
            c = max(cs, key=lambda c: c["n"])
            if best is None:
                best = c["rgb_top"]
    return best


def main(ctx):
    log = Log()
    try:
        run(ctx, log)
    except Exception as e:
        log(ev="fatal", err=repr(e), tb=traceback.format_exc())


def run(ctx, log):
    robot = Robot(ctx, log)
    log(ev="start", step=robot.obs["step_id"], state=robot.obs["state"], remaining=robot.obs["remaining"])
    zero = [0, 0, 0, 0, 0, 0, 0]
    cue = get_cue(robot, log)
    waited = 0
    while cue is None and waited < 3 and not robot.obs["ended"]:
        robot.step([zero]); waited += 1
        cue = get_cue(robot, log)
    log(ev="cue", rgb=cue)
    # wait for the 9 cubes
    F = []
    for _ in range(CFG["max_wait"]):
        if robot.obs["ended"]:
            return
        robot.step([zero])
        F = cubes(robot.obs, "front")
        W = cubes(robot.obs, "wrist")
        log(ev="wait", step=robot.obs["step_id"], nf=len(F), nw=len(W))
        if len(F) >= 7 or len(W) >= 7:
            break
    W = cubes(robot.obs, "wrist")
    cands = [dict(c, cam="front") for c in F] + [dict(c, cam="wrist") for c in W]
    if cue is None or not cands:
        log(ev="no_target", cue=cue, ncand=len(cands))
        # fallback: nothing sensible; just pick nothing
        return
    d = [color_dist(c["rgb_top"], cue) for c in cands]
    i = int(np.argmin(d))
    tcol = cands[i]["rgb_top"]
    same = [c for c, dd in zip(cands, d) if color_dist(c["rgb_top"], tcol) < 40
            and np.linalg.norm(c["xyz"][:2] - cands[i]["xyz"][:2]) < 0.04]
    target = np.mean([c["xyz"] for c in same], 0)
    log(ev="target", cue=cue, rgb=tcol, dist=d[i], second=sorted(set(round(x) for x in d))[:3],
        xyz=target, n_est=len(same), all=[(c["cam"], c["rgb_top"], c["xyz"]) for c in cands])
    approach_and_touch(robot, log, target, tcol)


def relocalize(robot, target, tcol, log):
    best = None
    for cam in ("front", "wrist"):
        for c in cubes(robot.obs, cam):
            if color_dist(c["rgb_top"], tcol) < 40 and c["ntop"] >= 5:
                dd = np.linalg.norm(c["xyz"][:2] - target[:2])
                if dd < 0.40 and (best is None or dd < best[0]):
                    best = (dd, c["xyz"], cam)
    log(ev="relocalize", old=target, new=None if best is None else best[1], cam=None if best is None else best[2])
    return target if best is None else np.asarray(best[1], float)


def refine(robot, target, tcol, log):
    W = cubes(robot.obs, "wrist")
    for c in W:
        if color_dist(c["rgb_top"], tcol) < 40 and np.linalg.norm(c["xyz"][:2] - target[:2]) < 0.04 \
                and c["ntop"] >= 15:
            u, v = c["uv"]
            if 20 < u < 236 and 20 < v < 236:
                new = 0.5 * target + 0.5 * c["xyz"]
                log(ev="refine", old=target, wrist=c["xyz"], ntop=c["ntop"])
                return new
    return target


# Per-axis dynamics fitted on exploration ep2 free motion: d[t+1] = A0*0.1*a[t] + A1*0.1*a[t-1] + B*d[t]
A0, A1, B = 0.333, -0.0943, 0.416


def coast_action(err, a_prev, d_prev, horizon=12):
    """Action whose predicted total displacement (then zero actions) equals err."""
    def total(a):
        s, d, ap = 0.0, d_prev, a_prev
        for k in range(horizon):
            ak = a if k == 0 else 0.0
            d = A0 * 0.1 * ak + A1 * 0.1 * ap + B * d
            ap = ak
            s += d
        return s
    s0, s1 = total(0.0), total(1.0)
    gain = s1 - s0
    return float(np.clip((err - s0) / gain, -1, 1))


def velocity_action(v_des, a_prev, d_prev):
    """Action whose predicted next displacement equals v_des (per-axis model inversion)."""
    return float(np.clip((v_des - A1 * 0.1 * a_prev - B * d_prev) / (A0 * 0.1), -1, 1))


def touch_z_action(z, z_goal, a_prev, d_prev):
    err = z_goal - z
    v = CFG["z_k"] * err
    v = -min(max(-v, CFG["z_vmin"]), CFG["z_vmax"]) if err < 0 else 0.0
    return velocity_action(v, a_prev, d_prev)


def approach_and_touch(robot, log, target, tcol):
    grip = CFG["gripper"]
    phase = "approach"
    hold = 0
    a_prev = np.zeros(3)
    prev_tcp = robot.obs["state"][:3].copy()
    d_prev = np.zeros(3)
    while not robot.obs["ended"]:
        rem = robot.obs["remaining"]
        if rem is not None and rem <= 0:
            break
        tcp = robot.obs["state"][:3].copy()
        d_prev = tcp - prev_tcp
        prev_tcp = tcp
        if phase == "approach":
            target = refine(robot, target, tcol, log)
        exy = np.linalg.norm(target[:2] - tcp[:2])
        if phase == "approach":
            zg = max(CFG["z_touch"], CFG["z_safe"] + CFG["cone"] * max(0.0, exy - CFG["xy_tol_descend"]))
            if exy < CFG["xy_tol_descend"]:
                zg = CFG["z_touch"]
                phase = "touch"
            goal = np.array([target[0], target[1], zg])
        if phase == "touch":
            goal = np.array([target[0], target[1], CFG["z_touch"]])
            if tcp[2] < CFG["z_contact"] and d_prev[2] > -0.004:  # stalled or bounced up
                phase = "hold"
        if phase == "hold":
            hold += 1
            if hold > CFG["hold_steps"]:
                log(ev="hold_failed", step=robot.obs["step_id"], tcp=tcp, target=target)
                target = relocalize(robot, target, tcol, log)
                phase, hold = "approach", 0
                goal = np.array([target[0], target[1], CFG["z_safe"]])
        if phase == "hold":
            bx = by = 0.0
            if hold >= 2:  # v3: brake residual xy drift (cube being dragged) after the first hold step
                # steady-state gain of the fitted model is (A0+A1)*0.1/(1-B) ~ 0.041 m/step per unit action
                ss = (A0 + A1) * 0.1 / (1.0 - B)
                bx, by = [float(np.clip(-CFG["hold_brake"] * d_prev[i] / ss,
                                        -CFG["hold_brake_max"], CFG["hold_brake_max"])) for i in range(2)]
            row = [bx, by, CFG["hold_push"], 0.0, 0.0, 0.0, grip]
        else:
            a = np.array([coast_action(goal[i] - tcp[i], a_prev[i], d_prev[i]) for i in range(3)])
            if phase == "touch":
                a[2] = touch_z_action(tcp[2], CFG["z_contact_expect"], a_prev[2], d_prev[2])
            row = list(a) + list(robot.rot_action()) + [grip]
        a_prev = np.array(row[:3])
        log(ev="ctl", phase=phase, step=robot.obs["step_id"], rem=rem, tcp=tcp, goal=goal, exy=exy,
            row=row, d=d_prev, fingers=robot.obs["state"][6:8].tolist())
        robot.step([row])
    log(ev="end", step=robot.obs["step_id"], ended=robot.obs["ended"], state=robot.obs["state"])

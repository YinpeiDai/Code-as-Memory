"""T07 Pour sauce over frypan twice.

Strategy (derived from the 50 expert demos, which all follow the same script):
  1. locate bottle cap (wrist depth, top-down) and frypan (agentview dark pixels)
  2. closed-loop move above bottle, descend to z=0.468, close gripper
  3. lift to z=0.80, move to pour pose P1 = pan + offset
  4. replay the demo's tilt/hold/untilt action block (segA)
  5. move to P3 = P1 + small offset, replay second tilt/hold block (segB)
"""
import base64
import io
import json
import os
import time
import traceback

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
import sys
sys.path.insert(0, HERE)
from percep import backproject, find_bottle, find_pan  # noqa: E402

OUT = "/workspace/output"
LOGF = None

# ---- constants fitted on the demos (see memory/PROGRESS.md) ----
GRASP_Z = 0.468
LIFT_Z = 0.80
GRASP_BIAS = np.array([-0.0032, 0.0021])     # grasp tcp - wrist cap estimate
AGENT_BOTTLE_BIAS = np.array([-0.0238, 0.0008])  # grasp tcp - agentview estimate
PAN_MEAN = np.array([-0.0364, 0.3286])
P1_FROM_PAN = np.array([0.0340, -0.1063])
P1_Z = 0.729
P3_FROM_P1 = np.array([-0.0105, 0.0152, -0.0279])


def log(*a):
    global LOGF
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    try:
        if LOGF is None:
            os.makedirs(OUT, exist_ok=True)
            LOGF = open(os.path.join(OUT, "controller_log.txt"), "a")
        LOGF.write(f"{time.time():.2f} {s}\n")
        LOGF.flush()
    except Exception:
        pass


# ---------------- rotation helpers ----------------
def rotvec_to_mat(r):
    r = np.asarray(r, float)
    th = np.linalg.norm(r)
    if th < 1e-9:
        return np.eye(3)
    k = r / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def mat_to_rotvec(R):
    c = (np.trace(R) - 1) / 2
    c = np.clip(c, -1, 1)
    th = np.arccos(c)
    if th < 1e-6:
        return np.zeros(3)
    if th > np.pi - 1e-4:
        # near pi: axis from diagonal
        A = (R + np.eye(3)) / 2
        k = np.sqrt(np.clip(np.diag(A), 0, None))
        i = np.argmax(k)
        k = A[:, i] / np.sqrt(A[i, i])
        return k * th
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(th))
    return w * th


def quat_wxyz_to_mat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


R_DOWN = rotvec_to_mat([np.pi, 0, 0])


# ---------------- MCP helpers ----------------
class Robot:
    def __init__(self, ctx):
        self.ctx = ctx
        self.state = None
        self.ended = False
        self.complete = False
        self.steps = 0
        self.last = None

    def _parse(self, reply, want_images):
        blocks = reply.get("content", [])
        meta = None
        imgs = []
        for b in blocks:
            if b.get("type") == "text" and meta is None:
                try:
                    meta = json.loads(b["text"])
                except Exception:
                    meta = {}
            elif b.get("type") == "image":
                imgs.append(b)
        meta = meta or {}
        if "state" in meta:
            self.state = np.array(meta["state"], float)
        txt = json.dumps(meta.get("transition", {})) + json.dumps({k: v for k, v in meta.items() if k in ("task_complete", "episode_ended", "success", "done")})
        if '"task_complete": true' in txt or '"success": true' in txt:
            self.complete = True
        if meta.get("episode_ended") or meta.get("transition", {}).get("episode_ended"):
            self.ended = True
        self.last = meta
        if not want_images:
            return meta, None
        obs = {"meta": meta}
        for att in meta.get("attachments", []):
            ci = att["content_index"]
            b = blocks[ci]
            data = base64.b64decode(b["data"])
            im = np.array(Image.open(io.BytesIO(data)))
            obs[(att["camera"], att["kind"])] = im
        return meta, obs

    def observe(self):
        r = self.ctx.call("arena_observe")
        return self._parse(r, True)[1]

    def step(self, rows):
        rows = [[float(np.clip(v, -1, 1)) for v in row] for row in rows]
        r = self.ctx.call("arena_step", actions=rows)
        meta, _ = self._parse(r, False)
        tr = meta.get("transition", {})
        self.steps += len(tr.get("steps", rows))
        return meta

    @property
    def pos(self):
        return self.state[:3]

    @property
    def rot(self):
        return rotvec_to_mat(self.state[3:6])


def cam_extrinsic(meta, cam):
    p = meta["camera_poses"][cam]
    Rgl = quat_wxyz_to_mat(p["quaternion_wxyz"])
    Rcv = Rgl @ np.diag([1.0, -1.0, -1.0])  # cam->world, OpenCV
    pos = np.array(p["position_m"])
    E = np.zeros((3, 4))
    E[:, :3] = Rcv.T
    E[:, 3] = -Rcv.T @ pos
    return E


def point_cloud(obs, cam):
    meta = obs["meta"]
    K = np.array(meta["camera_intrinsics"][cam]["matrix"])
    E = cam_extrinsic(meta, cam)
    d = obs[(cam, "depth")].astype(np.float64) * meta["depth"][cam].get("meters_per_unit", 0.001)
    return backproject(d, K, E), d > 0


# ---------------- motion ----------------
def move_to(robot, target, R_target=R_DOWN, grip=-1.0, tol=0.003, rot_tol=0.03,
            max_steps=150, kp=7.0, kr=0.8, vmax=1.0, rows_per_call=2, settle_v=None):
    """Closed-loop Cartesian move. Returns final position error."""
    target = np.asarray(target, float)
    used = 0
    err = np.inf
    while used < max_steps and not robot.ended:
        e = target - robot.pos
        err = np.linalg.norm(e)
        w = mat_to_rotvec(R_target @ robot.rot.T)
        if err < tol and np.linalg.norm(w) < rot_tol:
            break
        a_p = np.clip(e * kp, -vmax, vmax)
        a_r = np.clip(w * kr, -0.5, 0.5)
        n = rows_per_call if err > 3 * tol else 1
        robot.step([[*a_p, *a_r, grip]] * n)
        used += n
    return err


def hold(robot, n, grip=1.0, R_target=None):
    rows = []
    for _ in range(n):
        rows.append([0, 0, 0, 0, 0, 0, grip])
    i = 0
    while i < n and not robot.ended:
        robot.step(rows[i:i + 10])
        i += 10


def replay(robot, rows, chunk=4):
    i = 0
    while i < len(rows) and not robot.ended:
        robot.step(rows[i:i + chunk])
        i += chunk


# ---------------- perception ----------------
def locate_bottle(robot):
    obs = robot.observe()
    pw, valid = point_cloud(obs, "wrist")
    r = find_bottle(pw, valid)
    src = "wrist"
    if r is not None and r[1] > 200:
        xy = r[0][:2] + GRASP_BIAS
    else:
        pa, va = point_cloud(obs, "agentview")
        ra = find_bottle(pa, va & (np.abs(pa[..., 1] - robot.pos[1]) < 0.2) & (np.abs(pa[..., 0] - robot.pos[0]) < 0.25))
        if ra is None:
            return None, obs
        xy = ra[0][:2] + AGENT_BOTTLE_BIAS
        src = "agentview"
    log("bottle", src, r if r is None else (np.round(r[0], 4).tolist(), r[1]), "-> grasp xy", np.round(xy, 4).tolist())
    return xy, obs


def locate_pan(obs):
    pa, va = point_cloud(obs, "agentview")
    c, n = find_pan(obs[("agentview", "rgb")], pa)
    log("pan", None if c is None else np.round(c, 4).tolist(), n)
    if c is None:
        return PAN_MEAN.copy()
    d = c - PAN_MEAN
    if np.linalg.norm(d) > 0.08:
        log("pan estimate far from mean, clipping")
        d = d / np.linalg.norm(d) * 0.08
    return PAN_MEAN + d


def grasped(robot):
    f = robot.state[6:8]
    width = f[0] - f[1]
    return width, (width > 0.02 and width < 0.075)


# ---------------- main ----------------
def run(ctx):
    seg = json.load(open(os.path.join(HERE, "pour_segments.json")))
    robot = Robot(ctx)
    obs = robot.observe()
    log("start state", np.round(robot.state, 4).tolist())
    pan = locate_pan(obs)
    P1 = np.array([*(pan + P1_FROM_PAN), P1_Z])
    P3 = P1 + P3_FROM_P1
    log("P1", np.round(P1, 4).tolist(), "P3", np.round(P3, 4).tolist())

    for attempt in range(3):
        if robot.ended:
            return
        xy, _ = locate_bottle(robot)
        if xy is None:
            log("bottle not found; moving to view pose")
            move_to(robot, [-0.0585, 0.0, 0.671], max_steps=60)
            xy, _ = locate_bottle(robot)
            if xy is None:
                xy = np.array([0.0, 0.0])
        # above, then descend
        move_to(robot, [xy[0], xy[1], 0.56], grip=-1, tol=0.004, max_steps=120)
        e = move_to(robot, [xy[0], xy[1], GRASP_Z], grip=-1, tol=0.002, max_steps=120, kp=5.0)
        log("at grasp", np.round(robot.pos, 4).tolist(), "err", round(float(e), 4))
        hold(robot, 30, grip=1.0)
        w, ok = grasped(robot)
        log("finger width", round(float(w), 4), "ok", ok)
        move_to(robot, [xy[0], xy[1], LIFT_Z], grip=1, tol=0.006, max_steps=120, vmax=0.8)
        w, ok = grasped(robot)
        log("after lift width", round(float(w), 4), "ok", ok, "pos", np.round(robot.pos, 4).tolist())
        if ok:
            break
        log("grasp failed; reopening")
        move_to(robot, [xy[0], xy[1], 0.60], grip=-1, tol=0.01, max_steps=40)
        move_to(robot, [-0.0585, 0.0, 0.671], grip=-1, tol=0.01, max_steps=60)

    # go to pour pose 1
    e = move_to(robot, P1, grip=1, tol=0.002, max_steps=150, vmax=0.8)
    log("at P1", np.round(robot.pos, 4).tolist(), "err", round(float(e), 4), "steps", robot.steps)
    replay(robot, seg["segA"])
    log("after segA", np.round(robot.state, 4).tolist(), "steps", robot.steps, "complete", robot.complete)
    e = move_to(robot, P3, grip=1, tol=0.002, max_steps=120, vmax=0.8)
    log("at P3", np.round(robot.pos, 4).tolist(), "err", round(float(e), 4))
    replay(robot, seg["segB"])
    log("after segB", np.round(robot.state, 4).tolist(), "steps", robot.steps, "complete", robot.complete, "ended", robot.ended)
    # keep holding the tilted pose a little in case success needs more time
    k = 0
    while not robot.ended and k < 60:
        robot.step([[0, 0, 0, 0, 0, 0, 1]] * 5)
        k += 5
    log("done; ended", robot.ended, "complete", robot.complete, "steps", robot.steps)


def main(ctx):
    try:
        run(ctx)
    except Exception:
        log("EXCEPTION", traceback.format_exc())

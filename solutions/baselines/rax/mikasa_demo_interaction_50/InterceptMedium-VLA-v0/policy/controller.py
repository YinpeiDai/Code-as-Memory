"""InterceptMedium grasp-and-place controller (experimental): match the rolling ball's velocity with an
open gripper above it, descend around it, close, carry it to the target centre and release it there."""
import sys, os, time, json, traceback
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from io_utils import parse
from perception import detect_ball, detect_target

VERSION = "g3"
Z_GRASP = 0.022
Z_HIGH = 0.10
STEP_GAIN = 0.042


def rotvec_to_R(rv):
    rv = np.asarray(rv, float); th = np.linalg.norm(rv)
    if th < 1e-9:
        return np.eye(3)
    k = rv / th; Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def yaw_of(rv):
    Rm = rotvec_to_R(rv)
    return float(np.arctan2(Rm[1, 0], Rm[0, 0]))


class G:
    def __init__(self):
        self.hist = []; self.target = None; self.target_px = 0; self.now = 0
        self.phase = "TRACK"; self.ps = 0; self.yaw0 = None; self.grip = -1.0
        self.fit = None; self.tries = 0

    def perceive(self, m, imgs):
        K = m["camera_intrinsics"]["front"]["matrix"]; pose = m["camera_poses"]["front"]
        rgb = imgs[("front", "rgb")]
        b = detect_ball(rgb, K, pose); t = detect_target(rgb, K, pose)
        if t is not None and t["px"] > 150 and t["px"] >= 0.9 * self.target_px:
            self.target = t["pos"] if self.target is None else 0.5 * self.target + 0.5 * t["pos"]
            self.target_px = max(self.target_px, t["px"])
        self.now = m.get("step_id", 0)
        if b is not None and not b["edge"] and self.phase in ("TRACK", "DESCEND", "REOPEN"):
            # only trust full (unoccluded) detections: px count near the recent max
            rec = [x[2] for x in self.hist[-5:]]
            if not rec or b["px"] >= 0.7 * max(rec):
                self.hist.append((self.now, b["pos"], b["px"]))
        return b

    def ball_state(self):
        h = self.hist[-10:]
        if len(h) < 2:
            return (h[-1][1] if h else None), None
        ts = np.array([x[0] for x in h], float); ps = np.array([x[1] for x in h])
        A = np.stack([ts - self.now, np.ones_like(ts)], 1)
        coef, *_ = np.linalg.lstsq(A, ps, rcond=None)
        return coef[1], coef[0]

    def move_to(self, tcp, goal, ff=np.zeros(3), rv=None):
        a = np.clip(((np.asarray(goal) - tcp) * 0.8 + ff) / STEP_GAIN, -1, 1)
        drz = 0.0
        if rv is not None and self.yaw0 is not None:
            err = (self.yaw0 - yaw_of(rv) + np.pi) % (2 * np.pi) - np.pi
            drz = float(np.clip(err / 0.04, -1, 1)) * 0.5
        return [float(a[0]), float(a[1]), float(a[2]), 0.0, 0.0, drz, self.grip]

    def decide(self, m):
        st = m["state"]; tcp = np.array(st[:3]); rv = st[3:6]; fw = st[6] + st[7]
        if self.yaw0 is None:
            self.yaw0 = yaw_of(rv)
        self.ps += 1
        B, v = self.ball_state()
        info = {"fw": round(float(fw), 4)}
        if B is None or v is None:
            return self.move_to(tcp, [tcp[0], tcp[1], Z_HIGH], rv=rv), {**info, "why": "wait"}
        ff = np.array([v[0], v[1], 0.0])
        Bn = B + v
        exy = float(np.linalg.norm(B - tcp[:2]))   # tracking error now
        info["exy"] = round(exy, 4)
        if self.phase == "TRACK":
            goal = [B[0], B[1], Z_HIGH if exy > 0.02 else 0.05]
            if exy < 0.012 and self.ps >= 2:
                self.phase = "DESCEND"; self.ps = 0
            return self.move_to(tcp, goal, ff, rv), info
        if self.phase == "DESCEND":
            z = Z_GRASP if exy < 0.02 else 0.06
            if tcp[2] < Z_GRASP + 0.008 and exy < 0.012:
                self.phase = "CLOSE"; self.ps = 0; self.grip = 1.0
            return self.move_to(tcp, [B[0], B[1], z], ff, rv), info
        if self.phase == "CLOSE":
            if self.ps >= 4:
                self.tries += 1
                if fw > 0.02:
                    self.phase = "CARRY"
                else:   # missed: reopen, lift, re-acquire the ball's (possibly new) motion
                    self.phase = "REOPEN"; self.grip = -1.0; self.hist = []
                self.ps = 0
            return self.move_to(tcp, [B[0], B[1], Z_GRASP], ff, rv), info
        if self.phase == "REOPEN":
            if self.ps >= 2:
                self.phase = "TRACK"; self.ps = 0
            return self.move_to(tcp, [tcp[0], tcp[1], 0.07], rv=rv), info
        if self.phase == "CARRY":
            if fw < 0.02:   # ball slipped out
                self.phase = "REOPEN"; self.grip = -1.0; self.hist = []; self.ps = 0
                return self.move_to(tcp, [tcp[0], tcp[1], 0.07], rv=rv), info
            if self.target is None:   # target not seen yet: hold the ball up, keep looking
                return self.move_to(tcp, [tcp[0], tcp[1], 0.08], rv=rv), {**info, "why": "no target"}
            T = self.target
            dxy = float(np.linalg.norm(T - tcp[:2])); info["dT"] = round(dxy, 3)
            z = 0.05 if dxy > 0.03 else 0.03
            if dxy < 0.01 and tcp[2] < 0.036:
                self.phase = "RELEASE"; self.ps = 0; self.grip = -1.0
            a = self.move_to(tcp, [T[0], T[1], z], rv=rv)
            a[0] = float(np.clip(a[0], -0.8, 0.8)); a[1] = float(np.clip(a[1], -0.8, 0.8))
            return a, info
        if self.phase == "RELEASE":
            z = 0.03 if self.ps < 3 else 0.15
            return self.move_to(tcp, [tcp[0], tcp[1], z], rv=rv), info
        return self.move_to(tcp, [tcp[0], tcp[1], 0.12], rv=rv), info


def main(ctx):
    t0 = time.time()
    os.makedirs("/workspace/output", exist_ok=True)
    logf = open("/workspace/output/grasp_log.jsonl", "a")
    def log(d):
        d["t"] = round(time.time() - t0, 2); line = json.dumps(d, default=str)
        print(line, flush=True); logf.write(line + "\n"); logf.flush()
    c = G()
    m, imgs = parse(ctx.call("mikasa_observe"))
    log({"v": VERSION, "start_step": m.get("step_id")})
    while True:
        try:
            if m.get("episode_ended"):
                log({"ended": True, "step": m.get("step_id")}); break
            b = c.perceive(m, imgs)
            act, info = c.decide(m)
            B, v = c.ball_state()
            log({"step": m.get("step_id"), "ph": c.phase, "tcp": np.round(m["state"][:3], 3).tolist(),
                 "ball": None if B is None else np.round(B, 3).tolist(), "vel": None if v is None else np.round(v, 4).tolist(),
                 "seen": None if b is None else [np.round(b["pos"], 3).tolist(), b.get("px")],
                 "tgt": None if c.target is None else np.round(c.target, 3).tolist(), "a": np.round(act, 2).tolist(), **info})
            m, imgs = parse(ctx.call("mikasa_step", actions=[act]))
            if m.get("task_complete") or m.get("transition", {}).get("task_complete"):
                log({"task_complete": True, "step": m.get("step_id")})
        except Exception as e:
            log({"error": repr(e), "tb": traceback.format_exc()})
            try:
                m, imgs = parse(ctx.call("mikasa_observe"))
            except Exception:
                break
            if m.get("episode_ended"):
                break
    logf.close()

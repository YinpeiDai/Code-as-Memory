"""T04_ButterNonEmptyDrawer controller.

Strategy: track the expert reference trajectory (demo episode 0) with feedforward demo
actions + pose feedback, shifted by the cabinet offset perceived from the initial
agentview depth image. Check each opened drawer for contents; put butter in the
non-empty drawer (default top).
"""
import base64
import io
import json
import os
import time
import traceback

import numpy as np
from PIL import Image

from perception import backproject, drawer_content_score

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = "/workspace/output"
REF = np.load(os.path.join(HERE, "ref_ep0.npz"))
REF_TCP = REF["tcp"]
REF_ACT = REF["action"]
K_FALLBACK = REF["K"]
E_FALLBACK = REF["E"]
T_REF = len(REF_ACT)

REF_HANDLE = np.array([0.1229, 0.4418])   # ep0 top handle grasp (tcp at step 50)
HANDLE_Z = {"top": 0.695, "middle": 0.609, "bottom": 0.53}
OFF_X, OFF_Y = -0.1283, -0.2034           # handle = cabinet 98th pct (x, y) + offset
CHECK_T = {"top": (85, 112), "middle": (210, 240), "bottom": (330, 362)}
CONTENT_THRESH = 15
KP, KR = 1.0, 0.5          # per-step feedback (chunk=1)
KP_ROW, KR_ROW = 0.35, 0.2  # per-row feedback when chunking


def log(msg, **kw):
    rec = {"msg": msg}
    rec.update(kw)
    rec["wall"] = round(time.time(), 2)
    line = json.dumps(rec, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print(line, flush=True)
    try:
        with open(os.path.join(OUT, "controller_log.jsonl"), "a") as fh:
            fh.write(line + "\n")
    except Exception:
        pass


# ---------------------------------------------------------------- rotations
def rv2m(v):
    v = np.asarray(v, float)
    th = np.linalg.norm(v)
    if th < 1e-9:
        return np.eye(3)
    k = v / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def m2rv(R):
    c = (np.trace(R) - 1) / 2
    c = np.clip(c, -1, 1)
    th = np.arccos(c)
    if th < 1e-6:
        return np.zeros(3)
    if th > np.pi - 1e-3:
        # near pi: use symmetric part
        A = (R + np.eye(3)) / 2
        k = np.sqrt(np.clip(np.diag(A), 0, None))
        i = int(np.argmax(k))
        k[:] = A[i] / k[i]
        return k / np.linalg.norm(k) * th
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(th))
    return w * th


def quat_wxyz_to_m(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


# ---------------------------------------------------------------- robot io
class Robot:
    def __init__(self, ctx):
        self.ctx = ctx
        self.meta = None
        self.content = None
        self.ended = False
        self.complete = False
        self.steps = 0
        self.track_err = []
        self.recovered = False

    def _parse(self, res):
        content = res.get("content", [])
        meta = json.loads(content[0]["text"])
        self.meta, self.content = meta, content
        self.ended = bool(meta.get("episode_ended")) or self.ended
        tr = meta.get("transition") or {}
        if meta.get("task_complete") or tr.get("task_complete"):
            self.complete = True
        if tr.get("episode_ended"):
            self.ended = True
        return meta

    def observe(self):
        return self._parse(self.ctx.call("arena_observe"))

    @property
    def step_id(self):
        try:
            return int(self.meta.get("step_id"))
        except Exception:
            return self.steps

    def step(self, rows):
        rows = [[float(np.clip(x, -1, 1)) for x in r] for r in rows]
        try:
            meta = self._parse(self.ctx.call("arena_step", actions=rows))
            self.steps += len(rows)
            return meta
        except Exception as e:  # simulator hiccup: back off, re-observe, let caller re-plan
            log("step_error", err=str(e)[:400], step_id=self.step_id)
            if "episode_ended\": true" in str(e) or '"episode_ended": true' in str(e):
                self.ended = True
            last = e
            for attempt in range(4):
                time.sleep(3.0 * (attempt + 1))
                try:
                    meta = self.observe()
                    self.recovered = True
                    self.steps = self.step_id
                    log("step_recovered", step_id=self.step_id, ended=self.ended, attempt=attempt)
                    return meta
                except Exception as e2:
                    last = e2
                    log("observe_error", err=str(e2)[:300], attempt=attempt)
            raise last

    @property
    def state(self):
        return np.array(self.meta["state"], float)

    def remaining(self):
        lim = self.meta.get("episode_limits") or {}
        return lim.get("remaining_episode_steps", 2500 - self.steps)

    def image(self, camera, kind):
        """Decode an attached image of the latest reply (kind 'rgb' or 'depth')."""
        idx = None
        for a in self.meta.get("attachments", []):
            if a.get("camera") == camera and a.get("kind") == kind:
                idx = a.get("content_index")
        if idx is None:
            order = {("agentview", "rgb"): 1, ("wrist", "rgb"): 2,
                     ("agentview", "depth"): 3, ("wrist", "depth"): 4}
            idx = order[(camera, kind)]
        blk = self.content[idx]
        im = Image.open(io.BytesIO(base64.b64decode(blk["data"])))
        arr = np.array(im)
        if kind == "rgb":
            return arr[..., :3]
        return arr.astype(float) * float((self.meta.get("depth", {}).get(camera, {}) or {}).get("meters_per_unit", 0.001))

    def agent_calib(self):
        K, E = K_FALLBACK, E_FALLBACK
        try:
            ci = self.meta.get("camera_intrinsics", {}).get("agentview")
            cp = self.meta.get("camera_poses", {}).get("agentview")
            if ci and cp:
                K = np.array(ci["matrix"], float)
                Rgl = quat_wxyz_to_m(cp["quaternion_wxyz"])
                Rcv = Rgl @ np.diag([1, -1, -1])
                p = np.array(cp["position_m"], float)
                E = np.concatenate([Rcv.T, (-Rcv.T @ p)[:, None]], 1)
        except Exception as e:  # noqa
            log("calib_fallback", err=str(e))
        return K, E


# ---------------------------------------------------------------- perception
def perceive_handle(robot):
    K, E = robot.agent_calib()
    d = robot.image("agentview", "depth")
    rgb = robot.image("agentview", "rgb")
    p = backproject(d, K, E)
    m = ((p[..., 1] > 0.25) & (p[..., 2] > 0.47) & (p[..., 2] < 0.9) & (p[..., 0] > -0.3)
         & (p[..., 0] < 0.7) & (rgb.astype(int).mean(-1) < 70) & (d > 0))
    q = p[m]
    if len(q) < 500:
        log("handle_perception_weak", n=int(len(q)))
        return REF_HANDLE.copy(), False
    hx = np.percentile(q[:, 0], 98) + OFF_X
    hy = np.percentile(q[:, 1], 98) + OFF_Y
    h = np.array([hx, hy])
    ok = bool(np.all(np.abs(h - np.array([0.14, 0.45])) < 0.08))
    log("handle", h=h, n=int(len(q)), ok=ok)
    if not ok:
        return REF_HANDLE.copy(), False
    return h, True


def content_score(robot, handle, drawer):
    try:
        K, E = robot.agent_calib()
        s, n = drawer_content_score(robot.image("agentview", "depth"), robot.image("agentview", "rgb"),
                                    K, E, handle, HANDLE_Z[drawer])
        return s, n
    except Exception as e:
        log("content_score_err", err=str(e))
        return 0, 0


# ---------------------------------------------------------------- tracking
def offset_weight(t, phase):
    """Weight of cabinet offset applied at reference index t."""
    def ramp(t, a, b):
        return float(np.clip((t - a) / float(b - a), 0, 1))
    if t <= 505:
        return ramp(t, 0, 30)
    if t <= 715:
        return 1.0 - ramp(t, 505, 560)
    return ramp(t, 715, 760)


CHUNK = int(os.environ.get("BUTTER_CHUNK", "5"))

# Drawer pull segments of the reference (start, end).  Near the drawer's open limit the
# reference keeps pulling (-0.3); with far cabinets the fingers slide off the handle.
# Once the hand has travelled close to the reference travel, cap the pull.
PULL_SEGS = [(65, 104), (191, 230), (317, 356), (465, 494)]
PULL_CAP = float(os.environ.get("BUTTER_PULL_CAP", "-0.10"))
PULL_MARGIN = 0.004


# Reference indices where the gripper starts closing (handles x4, butter).  Before closing,
# wait until the hand has converged on the reference pose (lag after step hiccups).
GRASP_ONSETS = [int(i) + 1 for i in np.where((REF_ACT[1:, 6] > 0) & (REF_ACT[:-1, 6] <= 0))[0]]
GATE_TOL = 0.003
GATE_MAX = 6


def _seg_travel(s, e):
    return float(REF_TCP[s - 2, 1] - REF_TCP[e - 4, 1])


def track(robot, t0, t1, off_xy, on_step=None, z_shift_fn=None, chunk=None):
    """Follow reference indices t0..t1-1 with feedforward + feedback, `chunk` rows per call."""
    chunk = chunk or CHUNK
    off = np.array([off_xy[0], off_xy[1], 0.0])
    t = t0
    sync = robot.step_id - t0   # sim step id minus reference index
    pull_y0 = {}
    pull_on = set()
    gated = {}
    while t < t1:
        if robot.ended or robot.remaining() <= 1:
            return t
        n = int(min(chunk, t1 - t, max(1, robot.remaining() - 1)))
        # never let a chunk run through a grasp onset: stop at it so it can be gated
        for c in GRASP_ONSETS:
            if t < c < t + n:
                n = c - t
        st = robot.state
        ref_p = REF_TCP[t, :3] + offset_weight(t, None) * off
        if z_shift_fn is not None:
            ref_p[2] += z_shift_fn(t)
        ep = ref_p - st[:3]
        er = m2rv(rv2m(REF_TCP[t, 3:6]) @ rv2m(st[3:6]).T)
        if t in GRASP_ONSETS and float(np.linalg.norm(ep)) > GATE_TOL and gated.get(t, 0) < GATE_MAX:
            gated[t] = gated.get(t, 0) + 1
            log("grasp_gate", t=t, err=round(float(np.linalg.norm(ep)), 4), k=gated[t])
            m = 3
            a = np.zeros(7)
            a[:3] = np.clip(ep / m / 0.05, -0.5, 0.5)
            a[3:6] = np.clip(er / m / 0.5, -0.3, 0.3)
            a[6] = REF_ACT[t - 1, 6]
            robot.step([a.copy() for _ in range(m)])
            robot.recovered = False
            sync = robot.step_id - t
            continue
        robot.track_err.append((t, round(float(np.linalg.norm(ep)), 4)))
        for si, (s0, s1) in enumerate(PULL_SEGS):
            if s0 - 5 <= t <= s0:
                pull_y0[si] = float(st[1])
            if (si in pull_y0 and si not in pull_on and s0 < t <= s1
                    and pull_y0[si] - st[1] >= _seg_travel(s0, s1) - PULL_MARGIN):
                pull_on.add(si)
                log("pull_cap", seg=si, t=t, travel=round(pull_y0[si] - float(st[1]), 4),
                    width=round(float(st[6] - st[7]), 4))
        rows = []
        for k in range(n):
            tk = t + k
            a = REF_ACT[tk].copy()
            kp, kr = (KP, KR) if n == 1 else (KP_ROW, KR_ROW)
            a[:3] = a[:3] + kp * ep / 0.05
            a[3:6] = a[3:6] + kr * er / 0.5
            for si in pull_on:
                s0, s1 = PULL_SEGS[si]
                if s0 < tk <= s1 + 1 and REF_ACT[tk, 1] <= 0:
                    a[1] = max(a[1], PULL_CAP)
            rows.append(a)
        robot.step(rows)
        if robot.recovered:
            robot.recovered = False
            t = int(np.clip(robot.step_id - sync, t, t1))
            continue
        t += n
        if on_step is not None:
            on_step(t - 1)
    return t1


def move_to(robot, target_p, target_rv, grip, max_steps=80, tol=0.004, rtol=0.03, vmax=0.6):
    """Closed-loop move to absolute pose."""
    Rt = rv2m(target_rv)
    for i in range(max_steps):
        if robot.ended or robot.remaining() <= 1:
            return False
        st = robot.state
        ep = np.asarray(target_p) - st[:3]
        er = m2rv(Rt @ rv2m(st[3:6]).T)
        if np.linalg.norm(ep) < tol and np.linalg.norm(er) < rtol:
            return True
        a = np.zeros(7)
        a[:3] = np.clip(3.0 * ep / 0.05, -vmax, vmax)
        a[3:6] = np.clip(1.5 * er / 0.5, -0.5, 0.5)
        a[6] = grip
        robot.step([a])
    return False


def hold(robot, grip, n):
    for _ in range(n):
        if robot.ended:
            return
        robot.step([[0, 0, 0, 0, 0, 0, grip]])


def fingers_width(robot):
    st = robot.state
    return float(st[6] - st[7])


# ---------------------------------------------------------------- main
def run(ctx):
    os.makedirs(OUT, exist_ok=True)
    robot = Robot(ctx)
    robot.observe()
    log("start", state=robot.state, instr=robot.meta.get("instruction"))
    handle, ok = perceive_handle(robot)
    off = handle - REF_HANDLE

    scores = {}

    def on_step(t):
        for name, (a, b) in CHECK_T.items():
            if a <= t <= b and robot.state[1] < handle[1] - 0.16:
                s, n = content_score(robot, handle, name)
                if s > scores.get(name, (-1, 0))[0]:
                    scores[name] = (s, n)

    # Phase A: open/close top, middle, bottom (reference 0..400)
    t = track(robot, 0, 400, off, on_step)
    log("checked", scores=scores, t=t, state=robot.state, steps=robot.steps)
    if robot.ended:
        return robot
    target = "top"
    if scores.get("top", (0, 0))[0] < CONTENT_THRESH:
        others = [(v[0], k) for k, v in scores.items() if k != "top" and v[0] >= CONTENT_THRESH]
        if others:
            target = max(others)[1]
    log("target", target=target)

    if target == "top":
        t = track(robot, 400, 715, off)
    else:
        reopen_other(robot, handle, target)
        if robot.ended:
            return robot
        # go to butter via a pose above the reference transition
        t = track_from_current(robot, 505, 715, off)
    log("after_grasp", state=robot.state, width=fingers_width(robot), steps=robot.steps)

    # verify grasp, retry if needed
    tries = 0
    while not robot.ended and fingers_width(robot) < 0.028 and tries < 3:
        tries += 1
        log("grasp_retry", tries=tries)
        regrasp_butter(robot)

    dz = HANDLE_Z[target] - HANDLE_Z["top"]
    zf = (lambda tt: dz * float(np.clip((tt - 760) / 30.0, 0, 1))) if dz != 0 else None
    t = track(robot, 715, T_REF - 1, off, z_shift_fn=zf)
    log("ref_done", state=robot.state, ended=robot.ended, complete=robot.complete, steps=robot.steps)
    # Finish: descend a bit further, then release
    if not robot.ended:
        st = robot.state
        goal = st[:3].copy()
        goal[2] = max(HANDLE_Z[target] + 0.09, st[2] - 0.06)
        move_to(robot, goal, REF_TCP[-1, 3:6], 1.0, max_steps=40, vmax=0.3)
    if not robot.ended:
        hold(robot, -1.0, 15)
        st = robot.state
        move_to(robot, st[:3] + np.array([0, 0, 0.05]), REF_TCP[-1, 3:6], -1.0, max_steps=20)
    te = np.array(robot.track_err) if robot.track_err else np.zeros((1, 2))
    for a, b in [(0, 50), (50, 400), (400, 505), (505, 715), (715, 800)]:
        m = (te[:, 0] >= a) & (te[:, 0] < b)
        if m.any():
            log("track_err", seg=[a, b], mean=round(float(te[m, 1].mean()), 4), max=round(float(te[m, 1].max()), 4))
    log("end", ended=robot.ended, complete=robot.complete, steps=robot.steps, state=robot.state)
    return robot


def track_from_current(robot, t0, t1, off):
    return track(robot, t0, t1, off)


def reopen_other(robot, handle, drawer):
    """Open middle/bottom drawer and leave it open (generic waypoints)."""
    rv = REF_TCP[455, 3:6]
    z = HANDLE_Z[drawer]
    hx, hy = handle
    st = robot.state
    move_to(robot, [st[0], hy - 0.04, st[2]], rv, -1, max_steps=40)
    move_to(robot, [hx, hy - 0.04, z], rv, -1, max_steps=60)
    move_to(robot, [hx, hy - 0.005, z], rv, -1, max_steps=40, vmax=0.3)
    hold(robot, 1.0, 12)
    move_to(robot, [hx, hy - 0.175, z], rv, 1.0, max_steps=80, vmax=0.4)
    hold(robot, -1.0, 12)
    move_to(robot, [hx, hy - 0.20, z + 0.08], rv, -1, max_steps=40)
    # then go to the reference start pose of the butter transition
    move_to(robot, REF_TCP[505, :3], REF_TCP[505, 3:6], -1, max_steps=80)


def regrasp_butter(robot):
    rv = REF_TCP[655, 3:6]
    g = REF_TCP[655, :3]
    move_to(robot, robot.state[:3] + np.array([0, 0, 0.0]), rv, -1, max_steps=10)
    hold(robot, -1.0, 10)
    move_to(robot, g + np.array([0, 0, 0.10]), rv, -1, max_steps=60)
    move_to(robot, g, rv, -1, max_steps=60, vmax=0.3)
    hold(robot, 1.0, 20)
    move_to(robot, REF_TCP[715, :3], REF_TCP[715, 3:6], 1.0, max_steps=80)


def main(ctx):
    t0 = time.time()
    try:
        run(ctx)
    except Exception as e:
        log("fatal", err=str(e), tb=traceback.format_exc())
    log("done", wall=round(time.time() - t0, 1))

"""Robot I/O wrapper, closed-loop go-to and demo replay."""
import math
import time
import traceback

import numpy as np

import parse

POS_SCALE = 0.05     # m per unit action (tool schema)
ROT_SCALE = 0.5      # rad per unit action (tool schema)
ROT_GAIN = 0.5       # fraction of rotation error corrected per step
ROT_DEADBAND = 0.03  # rad
ROT_MAX_CMD = 0.3    # |action| cap per axis for rotation
TOL_LOW = 0.004      # m, waypoints near contact height
TOL_TRANSIT = 0.010  # m
MAX_STEPS_LOW = 6
MAX_STEPS_TRANSIT = 4


# ---------------------------------------------------------------- rotations
def rotvec_to_mat(r):
    r = np.asarray(r, float)
    th = float(np.linalg.norm(r))
    if th < 1e-9:
        return np.eye(3)
    k = r / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def mat_to_rotvec(R):
    c = (np.trace(R) - 1) / 2
    c = min(1.0, max(-1.0, c))
    th = math.acos(c)
    if th < 1e-7:
        return np.zeros(3)
    if math.pi - th < 1e-4:
        # near pi: use the diagonal
        A = (R + np.eye(3)) / 2
        k = np.sqrt(np.maximum(np.diag(A), 0))
        i = int(np.argmax(k))
        if k[i] > 1e-9:
            k = A[:, i] / k[i]
        k = k / (np.linalg.norm(k) + 1e-12)
        return k * th
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * math.sin(th))
    return w * th


def rot_angle_between(r1, r2):
    R = rotvec_to_mat(r1).T @ rotvec_to_mat(r2)
    return float(np.linalg.norm(mat_to_rotvec(R)))


# ---------------------------------------------------------------- gripper
def grip_closed(grip):
    """True if the fingers look closed/holding, False if wide open, None if unknown."""
    g = np.asarray(grip, float)
    if g.size == 0 or not np.all(np.isfinite(g)):
        return None
    if np.max(np.abs(g)) <= 0.06:      # Panda finger joints in metres (0..0.04)
        return bool(np.sum(np.abs(g)) < 0.07)
    return None


# ---------------------------------------------------------------- robot
class EpisodeOver(Exception):
    pass


class Robot:
    def __init__(self, ctx, log, deadline):
        self.ctx = ctx
        self.log = log
        self.deadline = deadline
        self.state = None
        self.js = {}
        self.ended = False
        self.complete = False
        self.remaining = None
        self.steps = 0
        self.calls = 0
        self.rot_mode = "world"      # world -> body -> off
        self.rot_hist = []
        self.rot_switches = 0
        self.grip_cmd = 1.0

    def _absorb(self, js):
        self.js = js
        st = parse.find_state(js)
        if st is not None:
            self.state = st
        ended, complete = parse.episode_flags(js)
        self.ended = self.ended or ended
        self.complete = self.complete or complete
        rem = parse.remaining_steps(js)
        if rem is not None:
            self.remaining = rem
        return st

    def observe(self):
        reply = self.ctx.call("plus_observe")
        js = parse.reply_json(reply)
        self._absorb(js)
        return reply, js

    def time_left(self):
        return self.deadline - time.time()

    def step(self, rows):
        if self.ended or self.complete:
            raise EpisodeOver()
        if self.time_left() < 20:
            raise EpisodeOver("deadline")
        rows = [[float(max(-1.0, min(1.0, x))) for x in r] for r in rows]
        if self.remaining is not None and self.remaining <= 0:
            raise EpisodeOver("no steps")
        try:
            reply = self.ctx.call("plus_step", actions=rows)
        except RuntimeError as e:
            txt = str(e).lower()
            if "ended" in txt or "no interactive episode" in txt or "closed" in txt:
                self.ended = True
                raise EpisodeOver("step refused: %s" % str(e)[:200])
            raise
        self.calls += 1
        self.steps += len(rows)
        js = parse.reply_json(reply)
        st = self._absorb(js)
        if st is None and not self.ended:
            self.observe()
        if self.ended or self.complete:
            self.log("episode flags: ended=%s complete=%s after %d steps" % (self.ended, self.complete, self.steps))
        return js

    # rotation command toward target rotvec, with a convention safeguard
    def rot_cmd(self, target_rot):
        if target_rot is None or self.rot_mode == "off" or self.state is None:
            return np.zeros(3)
        cur = self.state["rot"]
        err_angle = rot_angle_between(cur, target_rot)
        if err_angle < ROT_DEADBAND:
            return np.zeros(3)
        Rt, Rc = rotvec_to_mat(target_rot), rotvec_to_mat(cur)
        if self.rot_mode == "world":
            e = mat_to_rotvec(Rt @ Rc.T)
        else:
            # alternative convention: the reported rotvec is the inverse (world->EE) rotation,
            # so the true EE rotations are Rc.T and Rt.T and the world-frame error is log(Rt.T @ Rc)
            e = mat_to_rotvec(Rt.T @ Rc)
        cmd = np.clip(ROT_GAIN * e / ROT_SCALE, -ROT_MAX_CMD, ROT_MAX_CMD)
        return cmd

    def note_rot_result(self, before, target_rot, cmd):
        """Track whether rotation commands reduce the error; switch convention if not."""
        if target_rot is None or np.linalg.norm(cmd) < 1e-6 or self.state is None:
            return
        after = rot_angle_between(self.state["rot"], target_rot)
        self.rot_hist.append(after - before)
        if len(self.rot_hist) >= 4:
            recent = self.rot_hist[-4:]
            if sum(1 for d in recent if d > 0.005) >= 3:
                old = self.rot_mode
                self.rot_switches += 1
                if self.rot_switches >= 3:
                    self.rot_mode = "off"
                else:
                    self.rot_mode = {"world": "body", "body": "world"}.get(self.rot_mode, "off")
                self.rot_hist = []
                self.log("rotation error grew (%s); rot_mode %s -> %s" % (
                    ["%.3f" % d for d in recent], old, self.rot_mode))

    def goto(self, target, target_rot=None, tol=TOL_TRANSIT, max_steps=MAX_STEPS_TRANSIT):
        """Closed-loop: each row aims straight at the target (target = measured + delta)."""
        target = np.asarray(target, float)
        err = None
        for _ in range(max_steps):
            if self.state is None:
                self.observe()
                if self.state is None:
                    raise RuntimeError("no state available")
            err = target - self.state["pos"]
            dist = float(np.linalg.norm(err))
            rerr = rot_angle_between(self.state["rot"], target_rot) if target_rot is not None else 0.0
            if dist < tol and rerr < 0.08:
                return True, dist
            d = err / POS_SCALE
            m = float(np.max(np.abs(d)))
            if m > 1.0:
                d = d / m
            rc = self.rot_cmd(target_rot)
            before = rerr
            self.step([[d[0], d[1], d[2], rc[0], rc[1], rc[2], self.grip_cmd]])
            self.note_rot_result(before, target_rot, rc)
        if self.state is not None:
            err = target - self.state["pos"]
        return (err is not None and float(np.linalg.norm(err)) < tol), (float(np.linalg.norm(err)) if err is not None else None)

    def hold(self, n=1, target_rot=None):
        for _ in range(n):
            rc = self.rot_cmd(target_rot)
            self.step([[0, 0, 0, rc[0], rc[1], rc[2], self.grip_cmd]])


# ---------------------------------------------------------------- waypoints
def build_waypoints(P, R, log, min_spacing=0.006):
    """P: (N,3) positions, R: list of rotvecs or None. Returns list of dict(pos, rot, low, dwell)."""
    P = np.asarray(P, float)
    N = len(P)
    zmin = float(np.min(P[:, 2]))
    low_thr = zmin + 0.012
    # local minima in z that are slightly above the contact level -> deepen (sparse sampling may miss the touch)
    Pz = P.copy()
    steps_ = np.linalg.norm(np.diff(P, axis=0), axis=1) if N > 1 else np.zeros(0)
    moving = steps_[steps_ > 0.001]
    spacing = float(np.median(moving)) if moving.size else 0.0
    sparse = spacing > 0.012
    log("demo frame spacing %.4f m (sparse=%s)" % (spacing, sparse))
    for i in range(1, N - 1):
        if not sparse:
            break
        z = P[i, 2]
        if z <= P[i - 1, 2] and z <= P[i + 1, 2] and zmin + 0.004 < z <= zmin + 0.02:
            if P[i - 1, 2] - z > 0.003 or P[i + 1, 2] - z > 0.003:
                Pz[i, 2] = zmin + 0.002
    wps = []
    last = None
    dwell = 0
    for i in range(N):
        p = Pz[i]
        is_end = i == N - 1
        is_low = p[2] < low_thr
        turn = False
        if 0 < i < N - 1:
            a, b = P[i] - P[i - 1], P[i + 1] - P[i]
            na, nb = np.linalg.norm(a), np.linalg.norm(b)
            if na > 1e-3 and nb > 1e-3 and np.dot(a, b) / (na * nb) < 0.8:
                turn = True
        if last is not None and np.linalg.norm(p - last) < min_spacing and not is_end and not turn:
            dwell += 1
            if wps:
                wps[-1]["dwell"] = min(3, dwell) if is_low else 0
            continue
        dwell = 0
        wps.append({"pos": p.copy(), "rot": (None if R is None else R[i]), "low": bool(is_low), "dwell": 0, "idx": i})
        last = p
    log("waypoints: %d from %d frames, zmin=%.4f, low=%d" % (len(wps), N, zmin, sum(w["low"] for w in wps)))
    return wps, zmin


def decimate(wps, max_n):
    if len(wps) <= max_n or max_n < 2:
        return wps
    keep = [0, len(wps) - 1]
    # keep low points / turns first by priority, then uniform
    step = len(wps) / float(max_n)
    keep += [int(i * step) for i in range(max_n)]
    keep = sorted(set(k for k in keep if 0 <= k < len(wps)))
    return [wps[k] for k in keep]


def replay(robot, wps, zmin, log, phase_log):
    """Go to the first waypoint safely (lift, traverse, descend), then follow all waypoints."""
    st = robot.state
    p0 = st["pos"]
    first = wps[0]["pos"]
    if np.linalg.norm(first - p0) > 0.01:
        z_safe = max(p0[2], first[2], zmin + 0.05)
        phase_log("transit", "from %s to %s z_safe=%.3f" % (np.round(p0, 3), np.round(first, 3), z_safe))
        if z_safe - p0[2] > 0.005:
            robot.goto(np.array([p0[0], p0[1], z_safe]), wps[0]["rot"], tol=0.012, max_steps=8)
        robot.goto(np.array([first[0], first[1], z_safe]), wps[0]["rot"], tol=0.012, max_steps=12)
        robot.goto(first, wps[0]["rot"], tol=TOL_LOW, max_steps=10)
    phase_log("trace", "%d waypoints" % len(wps))
    misses = 0
    errors = 0
    for k, w in enumerate(wps):
        is_last = k == len(wps) - 1
        tol = TOL_LOW if (w["low"] or is_last) else TOL_TRANSIT
        ms = MAX_STEPS_LOW if (w["low"] or is_last) else MAX_STEPS_TRANSIT
        if is_last:
            ms = 10
        try:
            ok, dist = robot.goto(w["pos"], w["rot"], tol=tol, max_steps=ms)
            for _ in range(w.get("dwell", 0)):
                robot.goto(w["pos"], w["rot"], tol=0.0, max_steps=1)
        except EpisodeOver:
            raise
        except Exception as e:
            errors += 1
            log("wp %d error %r\n%s" % (k, e, traceback.format_exc()))
            if errors > 5:
                log("too many errors; abort trace")
                break
            try:
                robot.observe()
            except Exception:
                pass
            continue
        if not ok:
            misses += 1
        if k % 10 == 0 or not ok:
            log("wp %d/%d idx=%s low=%s ok=%s dist=%s pos=%s steps=%d rem=%s rot_mode=%s" % (
                k, len(wps), w.get("idx"), w["low"], ok, None if dist is None else round(dist, 4),
                np.round(robot.state["pos"], 4), robot.steps, robot.remaining, robot.rot_mode))
    phase_log("trace_done", "misses=%d" % misses)
    return misses

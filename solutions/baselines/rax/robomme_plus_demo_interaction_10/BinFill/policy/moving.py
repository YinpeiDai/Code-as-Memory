"""Moving (conveyor) cubes: belt-velocity estimation and an ambush-style intercept pick.

Clock = robot.steps (native control steps executed by this controller). Observations cost
no steps, so the target is re-measured while the gripper waits downstream of it.
"""
import math

import numpy as np

import mcp_io as io
import perception as P
from robot import EpisodeEnded, wrap

ALPHA = 0.39       # steady-state fraction of the commanded per-step delta that is travelled
POS_SCALE = 0.05
ROT_SCALE = 0.5
AMBUSH_Z = 0.10
DESCENT_STEPS = 8
CLOSE_STEPS = 7
ARM_SPEED = 0.012  # conservative average xy travel per step on long moves (m)


def estimate_belt_velocity(cs_a, cs_b, dt, v_prior=None):
    """Common displacement of same-colour cube pairs between two frames dt steps apart.

    Returns (v [m/step] or None, n_support)."""
    if dt <= 0:
        return None, 0
    disp = []
    for b in cs_b:
        for a in cs_a:
            if a["color"] != b["color"]:
                continue
            d = np.asarray(b["xy"]) - np.asarray(a["xy"])
            n = float(np.linalg.norm(d))
            if max(0.008, 0.0006 * dt) < n < 0.012 * dt + 0.01:
                disp.append(d)
    if not disp:
        return None, 0
    best = None
    for d in disp:
        sup = [e for e in disp if np.linalg.norm(e - d) < 0.006 + 0.08 * np.linalg.norm(d)]
        if best is None or len(sup) > len(best):
            best = sup
    v = np.mean(best, axis=0) / dt
    n = len(best)
    if n >= 2:
        return v, n
    if v_prior is not None and np.linalg.norm(v - v_prior) < 0.3 * np.linalg.norm(v_prior) + 0.0004:
        return v, n
    return None, n


def moving_cubes(cs_a, cs_b, dt, v):
    """Cubes in frame b whose motion since frame a matches the belt velocity."""
    out = []
    for b in cs_b:
        for a in cs_a:
            if a["color"] != b["color"]:
                continue
            if np.linalg.norm(np.asarray(b["xy"]) - np.asarray(a["xy"]) - v * dt) < 0.010:
                out.append(b)
                break
    return out


class Track:
    """Constant-velocity track of one cube: samples (step, xy)."""

    def __init__(self, t, xy, v):
        self.samples = [(float(t), np.asarray(xy, float))]
        self.v_belt = np.asarray(v, float)
        self.v = self.v_belt.copy()
        self.t0, self.p0 = float(t), np.asarray(xy, float)

    def add(self, t, xy):
        self.samples.append((float(t), np.asarray(xy, float)))
        ts = np.array([s[0] for s in self.samples])
        ps = np.array([s[1] for s in self.samples])
        span = ts.max() - ts.min()
        if span >= 8 and len(ts) >= 3:
            A = np.vstack([np.ones_like(ts), ts - ts.mean()]).T
            coef, *_ = np.linalg.lstsq(A, ps, rcond=None)
            v_fit = coef[1]
            w = min(1.0, span / 30.0)
            self.v = w * v_fit + (1 - w) * self.v_belt
            # intercept consistent with the blended velocity
            self.t0 = float(ts.mean())
            self.p0 = ps.mean(0) + 0.0 * coef[0]
            self.p0 = np.mean(ps - np.outer(ts - self.t0, self.v), axis=0)
        else:
            # trust the newest sample with the belt velocity
            self.t0, self.p0 = float(t), np.asarray(xy, float)

    def pred(self, t):
        return self.p0 + self.v * (float(t) - self.t0)


def _rows_toward(robot, st, tgt_xyz, tgt_next_xyz, yaw, kp=0.5):
    """One delta row: feed-forward on the target motion plus proportional feedback."""
    pos = st["pos"]
    ff = (np.asarray(tgt_next_xyz) - np.asarray(tgt_xyz)) / ALPHA
    fb = kp * (np.asarray(tgt_next_xyz) - pos) / ALPHA
    d = ff + fb
    rot = robot._rot_cmd(st, yaw)
    if float(np.linalg.norm(rot[:2])) < 0.03:
        rot = np.array([0.0, 0.0, rot[2]])
    dr = np.clip(rot * 0.6 / ALPHA, -0.25, 0.25)
    rs = robot.rot_sign
    row = [d[0] / POS_SCALE, d[1] / POS_SCALE, d[2] / POS_SCALE,
           rs * dr[0] / ROT_SCALE, rs * dr[1] / ROT_SCALE, rs * dr[2] / ROT_SCALE, robot.grip]
    return [float(max(-1.0, min(1.0, x))) for x in row[:6]] + [robot.grip]


END_MARGIN = 0.065  # grasp must happen at least this far before the belt end (m)


def belt_end(belt, vhat):
    """Largest coordinate along vhat of the belt rectangle (None if unknown)."""
    if not belt:
        return None
    cs = [(belt["xmin"], belt["ymin"]), (belt["xmin"], belt["ymax"]), (belt["xmax"], belt["ymin"]),
          (belt["xmax"], belt["ymax"])]
    return max(float(np.dot(c, vhat)) for c in cs)


def plan_intercept(pred, a_xy, t_now, v, belt=None):
    """(N, W, slack): steps until the arm can wait at W, ambush point W, runway left after the grasp."""
    vn = float(np.linalg.norm(v))
    vhat = v / max(vn, 1e-9)
    N = None
    for n in range(12, 220, 2):
        if np.linalg.norm(pred(t_now + n) - a_xy) <= ARM_SPEED * (n - 10):
            N = n
            break
    if N is None:
        return None
    lead = max(10, int(round(0.03 / max(vn, 1e-4))))
    W = pred(t_now + N + lead)
    if not reachable(W):
        return None
    end = belt_end(belt, vhat)
    slack = 1.0 if end is None else end - END_MARGIN - float(np.dot(W, vhat))
    if slack < 0:
        return None
    return N, W, slack


def reachable(xy):
    return -0.42 < xy[0] < 0.22 and -0.36 < xy[1] < 0.36


def pick_moving(ctrl, cand, gy, v, t_obs, max_wait=140, belt=None):
    """Intercept a cube moving with velocity v (m/step) seen at cand['xy'] at step t_obs.

    Returns 'ok' (holding at hover height), 'fail' (grasp attempted, empty) or 'skip'."""
    r = ctrl.r
    color = cand["color"]
    ztop = float(cand.get("ztop") or P.CUBE_TOP)
    gz = float(np.clip(ztop - 0.02, 0.012, 0.09))
    trk = Track(t_obs, cand["xy"], v)
    vn = float(np.linalg.norm(v))
    vhat = v / max(vn, 1e-9)
    st = r.state()
    a = st["pos"][:2]
    plan = plan_intercept(trk.pred, a, r.steps, v, belt)
    if plan is None:
        io.log("moving pick: no feasible intercept")
        return "skip"
    N, W, slack = plan
    end = belt_end(belt, vhat)
    io.log("moving pick %s: seen (%.3f, %.3f) v=(%.4f, %.4f)/step ztop %.3f -> ambush (%.3f, %.3f) in ~%d steps"
           % (color, cand["xy"][0], cand["xy"][1], v[0], v[1], ztop, W[0], W[1], N))
    r.grip = r.g_open
    if st["pos"][2] < AMBUSH_Z - 0.03:
        r.move_to([st["pos"][0], st["pos"][1], AMBUSH_Z + 0.03], speed=0.03, tol=0.012, max_calls=5)
    r.move_to([W[0], W[1], AMBUSH_Z], yaw=gy, speed=0.05, tol=0.008, max_calls=14)
    # wait at the ambush point, re-measuring the target
    waited = 0
    start_dist = 0.5 * vn * DESCENT_STEPS + 0.004
    while True:
        img = r.observe()
        tf = r.front_step
        if img is not None:
            cs = P.cube_candidates(img, r.last_front_depth)
            p_pred = trk.pred(tf)
            m = [c for c in cs if c["color"] == color and np.linalg.norm(c["xy"] - p_pred) < 0.03]
            if m:
                m.sort(key=lambda c: np.linalg.norm(c["xy"] - p_pred))
                trk.add(tf, m[0]["xy"])
                if m[0].get("ztop"):
                    gz = float(np.clip(m[0]["ztop"] - 0.02, 0.012, 0.09))
        s = float(np.dot(W - trk.pred(r.steps), vhat))  # distance still to travel to W
        if s <= start_dist:
            break
        if end is not None and float(np.dot(trk.pred(r.steps + DESCENT_STEPS + 4), vhat)) > end - END_MARGIN + 0.02:
            io.log("moving pick: target too close to the belt end; abort")
            return "skip"
        if waited > max_wait:
            io.log("moving pick: target never arrived")
            return "skip"
        k = int(max(1, min(4, (s - start_dist) / max(vn, 1e-4) - 1)))
        r.hold(k)
        waited += k
    io.log("moving pick: start descent, pred (%.3f, %.3f) v=(%.4f, %.4f) samples %d gz %.3f"
           % (*trk.pred(r.steps), trk.v[0], trk.v[1], len(trk.samples), gz))
    # final servo: descend onto the moving cube, close while tracking, lift
    z0 = float(r.state()["pos"][2])
    total = DESCENT_STEPS + 2 + CLOSE_STEPS + 4
    for k in range(total):
        t = r.steps
        st = r.state()
        if k < DESCENT_STEPS:
            z_now = z0 + (gz - z0) * k / DESCENT_STEPS
            z_next = z0 + (gz - z0) * (k + 1) / DESCENT_STEPS
        elif k < DESCENT_STEPS + 2 + CLOSE_STEPS:
            z_now = z_next = gz
        else:
            j = k - (DESCENT_STEPS + 2 + CLOSE_STEPS)
            z_now, z_next = gz + 0.012 * j, gz + 0.012 * (j + 1)
        if k == DESCENT_STEPS + 2:
            r.grip = r.g_close
            io.log("moving pick: closing at", np.round(st["pos"], 4), "pred", np.round(trk.pred(t), 4))
        p_now = trk.pred(t)
        p_next = trk.pred(t + 1)
        row = _rows_toward(r, st, [p_now[0], p_now[1], z_now], [p_next[0], p_next[1], z_next], gy)
        r.step([row])
    st = r.state()
    r.move_to([st["pos"][0], st["pos"][1], 0.10], speed=0.04, tol=0.015, max_calls=4)
    f = r.finger()
    io.log("moving pick: finger after lift", f)
    if f is None:
        return "ok"
    return "ok" if f > 0.006 else "fail"

"""Conveyor-belt mode: cubes ride a grey mat along +y at an episode-specific speed.

Velocity model from matched cube tracks, target choice with an interception-time
feasibility check, and a pursuit grasp that tracks the moving cube with velocity
feed-forward while descending, closing and lifting.
"""
import math

import numpy as np

import mcp_io as io
import perception as P
from robot import EpisodeEnded, wrap, POS_SCALE, ROT_SCALE

V_DEFAULT = np.array([0.0, 0.0028])   # m / step (demos: 2.5 and 3.25 mm/step along +y)
HOVER_Z = 0.10
GRASP_Z_MAT = 0.034                   # tcp z for a cube resting on the mat (expert 0.035)
LIFT_Z = 0.17
APPROACH_SPEED = 0.03                 # m / step
DESCENT_SPEED = 0.011                 # m / step
CLOSE_STEPS = 8
Y_EXIT_MARGIN = 0.06                  # cube must be grasped this far before the mat end


class BeltModel:
    """Belt velocity from pairs of observations (step index, cube list)."""

    def __init__(self):
        self.samples = []   # (vx, vy, weight)

    def update(self, obs_a, obs_b, v_est=None):
        sa, ca = obs_a
        sb, cb = obs_b
        k = sb - sa
        if k < 4 or not ca or not cb:
            return 0
        n = 0
        for c in cb:
            if not P.on_mat(c["xy"]):
                continue
            best = None
            for a in ca:
                if a["color"] != c["color"]:
                    continue
                d = c["xy"] - a["xy"]
                if v_est is not None:
                    win = abs(d[1] - v_est[1] * k) < 0.004 + 0.00025 * k
                else:
                    win = -0.003 < d[1] < 0.0055 * k + 0.004
                if abs(d[0]) < 0.006 + 0.0002 * k and win:
                    if best is None or abs(d[0]) < abs(best[0]):
                        best = d
                    elif best is not None and abs(abs(d[0]) - abs(best[0])) < 0.003:
                        best = None   # ambiguous match
                        break
            if best is not None:
                self.samples.append((best[0] / k, best[1] / k, float(k)))
                n += 1
        if len(self.samples) > 400:
            self.samples = self.samples[-400:]
        return n

    def vel(self):
        if len(self.samples) < 3:
            return V_DEFAULT.copy()
        S = np.array(self.samples)
        vy = _wmedian(S[:, 1], S[:, 2])
        vx = _wmedian(S[:, 0], S[:, 2])
        vy = float(np.clip(vy, 0.0, 0.008))
        vx = float(np.clip(vx, -0.0015, 0.0015))
        return np.array([vx, vy])

    def n(self):
        return len(self.samples)


def _wmedian(x, w):
    o = np.argsort(x)
    x, w = x[o], w[o]
    c = np.cumsum(w)
    return float(x[np.searchsorted(c, 0.5 * c[-1])])


class Target:
    def __init__(self, cand, step):
        self.color = cand["color"]
        self.xy0 = np.array(cand["xy"], float)
        self.s0 = step
        self.yaw = cand["yaw"]
        self.quality = cand["quality"]
        self.ztop = cand.get("ztop", P.CUBE_TOP_MAT)

    def pred(self, step, v):
        return self.xy0 + v * (step - self.s0)


def grip_yaw_options(cube_yaw):
    out = []
    for k in range(4):
        gy = wrap(cube_yaw + k * math.pi / 2)
        if abs(gy) <= math.pi / 2 + 1e-6:
            out.append(gy)
    return out


def choose(ctrl, cands, others, step, need):
    """Best needed-colour cube on the mat that can be intercepted. Returns (cand, gy, T) or None."""
    r = ctrl.r
    v = ctrl.belt.vel()
    st = r.state()
    pos = st["pos"]
    ymax = P.MAT["ymax"] if P.MAT else 0.30
    best = None
    why = {}
    for c in cands:
        if c["color"] not in need or not P.on_mat(c["xy"], -0.005):
            continue
        if c["quality"] == "big":
            why["big"] = why.get("big", 0) + 1
            continue
        # interception time (steps from now)
        T = 0.0
        for _ in range(3):
            aim = c["xy"] + v * T
            d = float(np.linalg.norm(aim - pos[:2])) + abs(pos[2] - HOVER_Z)
            T = d / APPROACH_SPEED + 8.0
        t_done = T + (HOVER_Z - GRASP_Z_MAT) / DESCENT_SPEED + CLOSE_STEPS + 6
        y_done = c["xy"][1] + v[1] * t_done
        if y_done > ymax - Y_EXIT_MARGIN:
            why["late"] = why.get("late", 0) + 1
            continue
        aim = c["xy"] + v * T
        if not (-0.30 < aim[0] < 0.20 and -0.36 < aim[1] < 0.34):
            why["reach"] = why.get("reach", 0) + 1
            continue
        ok_any = False
        oth = [o for o in others if np.linalg.norm(o - c["xy"]) > 0.022]
        for gy in grip_yaw_options(c["yaw"]):
            clr = P.finger_clearance(c["xy"], gy, oth)
            near = P.nearest_other(c["xy"], oth)
            if clr < 0.032 or near < 0.042:
                why["clear"] = why.get("clear", 0) + 1
                continue
            ok_any = True
            score = min(clr, 0.06) + 0.5 * min(near, 0.08)
            score -= 0.010 * abs(math.sin(gy))       # prefer closing along the belt (timing errors)
            score -= 0.0004 * T
            score += {"full": 0.0, "split": -0.015, "partial": -0.03}.get(c["quality"], -0.05)
            for fxy, cnt in ctrl.fail_spots:
                pass
            if best is None or score > best[3]:
                best = (c, gy, T, score)
    if best is None:
        if why:
            io.log("belt choose: no target", why)
        return None
    return best[0], best[1], best[2]


def _row(r, dxy, dz, rot, grip):
    rs = r.rot_sign
    return [dxy[0] / POS_SCALE, dxy[1] / POS_SCALE, dz / POS_SCALE,
            rs * rot[0] / ROT_SCALE, rs * rot[1] / ROT_SCALE, rs * rot[2] / ROT_SCALE, grip]


def _refresh(ctrl, tgt, v):
    """Update the target track from the latest front image when the arm is not over it."""
    r = ctrl.r
    img = r.last_front
    if img is None:
        return False
    st = r.state()
    p = tgt.pred(r.steps, v)
    if np.linalg.norm(st["pos"][:2] - p) < 0.09 and st["pos"][2] < 0.30:
        return False
    try:
        cs = P.cube_candidates(img)
    except Exception:
        return False
    m = [c for c in cs if c["color"] == tgt.color and np.linalg.norm(c["xy"] - p) < 0.02 and c["quality"] == "full"]
    if len(m) != 1:
        return False
    c = m[0]
    tgt.xy0 = np.array(c["xy"], float)
    tgt.s0 = r.steps
    tgt.yaw = c["yaw"]
    return True


def pick(ctrl, cand, gy, step_seen):
    """Intercept and grasp a moving cube. Returns True when holding it at LIFT_Z."""
    r = ctrl.r
    v = ctrl.belt.vel()
    gain = ctrl.gain
    ff = v / gain
    tgt = Target(cand, step_seen)
    gz = GRASP_Z_MAT
    if tgt.ztop is not None and abs(tgt.ztop - P.CUBE_TOP) < 0.005:
        gz = 0.018
    io.log("belt pick %s seen (%.3f, %.3f) at step %d, v=(%.4f, %.4f) yaw %.2f gz %.3f" % (
        tgt.color, tgt.xy0[0], tgt.xy0[1], step_seen, v[0], v[1], gy, gz))
    r.grip = r.g_open
    st = r.state()
    if st["pos"][2] < HOVER_Z - 0.01:
        r.move_to([st["pos"][0], st["pos"][1], HOVER_Z + 0.02], speed=0.03, tol=0.01, max_calls=4)
    ymax = P.MAT["ymax"] if P.MAT else 0.30
    # ---- phase 1: fast approach to a lead point above the cube's future position
    for it in range(12):
        st = r.state()
        pos = st["pos"]
        p_now = tgt.pred(r.steps, v)
        d = float(np.linalg.norm(p_now - pos[:2]))
        if d < 0.05:
            break
        T = d / APPROACH_SPEED + 3.0
        aim = tgt.pred(r.steps + T, v)
        err = np.array([aim[0] - pos[0], aim[1] - pos[1], HOVER_Z - pos[2]])
        n = int(max(1, min(6, math.floor(np.linalg.norm(err) / APPROACH_SPEED))))
        dp = err / max(n, 1)
        if np.linalg.norm(dp) > APPROACH_SPEED:
            dp = dp / np.linalg.norm(dp) * APPROACH_SPEED
        rot = r._rot_cmd(st, gy)
        dr = rot / max(n, 1)
        if np.linalg.norm(dr) > 0.25:
            dr = dr / np.linalg.norm(dr) * 0.25
        r.step([_row(r, dp[:2], dp[2], dr, r.grip)] * n)
        _refresh(ctrl, tgt, v)
    # ---- phase 2: track, descend, close, lift
    phase = "track"
    closed = 0
    lifted = 0
    stuck = 0
    for it in range(70):
        st = r.state()
        pos = st["pos"]
        s = r.steps
        p = tgt.pred(s, v)
        if p[1] > ymax - 0.02 and phase in ("track", "descend"):
            io.log("belt pick: cube reached the mat end before grasp; abort")
            break
        exy = p - pos[:2]
        e = float(np.linalg.norm(exy))
        rot = r._rot_cmd(st, gy)
        n = 2
        corr = exy / 2.0
        if np.linalg.norm(corr) > 0.02:
            corr = corr / np.linalg.norm(corr) * 0.02
        dxy = ff + corr
        dz = 0.0
        if phase == "track":
            if st["pos"][2] > HOVER_Z + 0.015:
                dz = max(-0.02, (HOVER_Z - pos[2]) / 2)
            if e < 0.012 and abs(wrap(rot[2])) < 0.12:
                phase = "descend"
            else:
                _refresh(ctrl, tgt, v)
        if phase == "descend":
            if e > 0.025:
                dz = max(0.0, min(0.01, (0.075 - pos[2]) / 2)) if pos[2] < 0.075 else 0.0
                phase = "track" if pos[2] > 0.06 else phase
                stuck += 1
                if stuck > 12:
                    io.log("belt pick: cannot keep up (err %.3f); abort" % e)
                    break
            else:
                remaining = pos[2] - gz
                if remaining < 0.004:
                    phase = "close"
                    io.log("belt grasp pose", np.round(pos, 4), "pred", np.round(p, 4), "err %.4f" % e)
                else:
                    dz = -min(DESCENT_SPEED, remaining / 2 + 0.001)
        if phase == "close":
            r.grip = r.g_close
            dz = (gz - pos[2]) / 2
            closed += n
            if closed >= CLOSE_STEPS:
                phase = "lift"
        elif phase == "lift":
            dz = 0.02
            lifted += n
            if lifted >= 4:
                break
        dr = rot / n
        if np.linalg.norm(dr) > 0.2:
            dr = dr / np.linalg.norm(dr) * 0.2
        if ctrl.debug:
            io.log("  trk %s pos %s pred %s e %.4f yawerr %.3f f %s" % (phase, np.round(pos, 3), np.round(p, 3), e,
                                                                     rot[2], st.get("finger")))
        r.step([_row(r, dxy, dz, dr, r.grip)] * n)
    if phase not in ("lift",):
        r.grip = r.g_open
        r.hold(2)
        st = r.state()
        r.move_to([st["pos"][0], st["pos"][1], HOVER_Z + 0.03], speed=0.03, tol=0.01, max_calls=4)
        return False
    f_closed = r.finger()
    st = r.state()
    r.move_to([st["pos"][0], st["pos"][1], LIFT_Z], speed=0.03, tol=0.01, max_calls=6)
    f = r.finger()
    io.log("belt pick finger after close %s after lift %s" % (f_closed, f))
    if f is None:
        return True
    if f > 0.030:
        io.log("fingers barely closed (%.4f): something wide; releasing" % f)
        r.set_grip(r.g_open, 6)
        return False
    return f > 0.006

"""Conveyor-belt handling: belt velocity tracking and moving-cube interception.

Cubes on a belt move at constant velocity v (m per control step). The gripper waits
low in the cube's lane, finger axis perpendicular to v, and closes when the predicted
cube centre reaches the gripper centre.
"""
import math

import numpy as np

import mcp_io as io
import perception as P
from robot import EpisodeEnded, wrap

HOVER_ABOVE_TOP = 0.05     # hover TCP height above cube top
GRASP_BELOW_TOP = 0.022    # grasp TCP height below cube top
CLOSE_LEAD = 1.0           # steps before arrival to start closing
LANE_HALF = 0.075          # lateral half-width of the gripper sweep (fingers + cube + margin)
ARM_SPEED = 0.015          # conservative realised arm speed (m/step) for planning
END_MARGIN = 0.06          # keep intercept this far before the belt end
DESC_STEPS = 10            # steps needed to descend from hover to grasp height


class BeltTracker:
    """Estimates the common velocity of all colourful cubes from successive frames."""

    def __init__(self):
        self.hist = []       # (step_id, tops)
        self.v = None        # np.array(2) m/step
        self.samples = []    # recent velocity samples
        self.n_updates = 0

    def update(self, step_id, img):
        if step_id is None or img is None:
            return
        try:
            tops = P.saturated_tops(img)
        except Exception:
            return
        if self.hist and self.hist[-1][0] == step_id:
            return
        # compare with the most recent frame at least 6 steps older
        ref = None
        for sid, t in reversed(self.hist):
            if step_id - sid >= 6:
                ref = (sid, t)
                break
        if ref is not None and tops and ref[1]:
            dt = float(step_id - ref[0])
            if dt <= 40:
                disp = []
                for rgb, xy, z in tops:
                    best = None
                    for rgb0, xy0, z0 in ref[1]:
                        if np.abs(rgb - rgb0).sum() > 90 or abs(z - z0) > 0.01:
                            continue
                        d = xy - xy0
                        if np.linalg.norm(d) > 0.007 * dt + 0.01:
                            continue
                        if self.v is not None and np.linalg.norm(d - self.v * dt) > 0.002 * dt + 0.012:
                            continue
                        if best is None or np.linalg.norm(d) < np.linalg.norm(best):
                            best = d
                    if best is not None:
                        disp.append(best / dt)
                if len(disp) >= 1:
                    med = np.median(np.array(disp), axis=0)
                    # change point (belt starting/stopping): two consecutive samples agree with each
                    # other but not with the running estimate -> restart the window
                    if self.v is not None and self.samples:
                        prev = self.samples[-1][1]
                        if (np.linalg.norm(med - self.v) > 0.0006 and np.linalg.norm(prev - self.v) > 0.0006
                                and np.linalg.norm(med - prev) < 0.0004):
                            self.samples = self.samples[-1:]
                    self.samples.append((len(disp), med))
                    self.samples = self.samples[-12:]
                    w = np.array([s[0] for s in self.samples], float)
                    V = np.array([s[1] for s in self.samples])
                    self.v = (V * w[:, None]).sum(0) / w.sum()
                    self.n_updates += 1
        self.hist.append((step_id, tops))
        self.hist = self.hist[-30:]

    def moving(self):
        return self.v is not None and float(np.linalg.norm(self.v)) > 0.0008


def lane_frame(v):
    vh = v / (np.linalg.norm(v) + 1e-12)
    lat = np.array([-vh[1], vh[0]])
    return vh, lat


def belt_yaw(v, cur_yaw, cube_yaw=None):
    """Gripper yaw with the finger axis perpendicular to the belt motion."""
    vh, _ = lane_frame(v)
    base = math.atan2(vh[1], vh[0])   # finger axis (-sin, cos) is then perpendicular to v
    if cube_yaw is not None:
        # align with the cube faces when that is close to perpendicular-to-motion
        best = None
        for k in range(4):
            g = wrap(cube_yaw + k * math.pi / 2)
            if abs(wrap(g - base)) < math.radians(22) or abs(wrap(g - base - math.pi)) < math.radians(22):
                best = g
                break
        if best is not None:
            base = best
    cands = [wrap(base), wrap(base + math.pi)]
    cands = [c for c in cands if abs(c) <= math.pi / 2 + 0.35] or cands
    return min(cands, key=lambda c: abs(wrap(c - cur_yaw)))


def plan_intercept(cand, t_obs, v, now, pos, belt, others):
    """Choose intercept point p and the step at which the cube reaches it. None if infeasible."""
    vh, lat = lane_frame(v)
    speed = float(np.linalg.norm(v))
    xy0 = np.asarray(cand["xy"], float)
    s_end = None
    if belt is not None:
        corners = np.array([[belt["xmin"], belt["ymin"]], [belt["xmin"], belt["ymax"]],
                            [belt["xmax"], belt["ymin"]], [belt["xmax"], belt["ymax"]]])
        s_end = float((corners @ vh).max())
    ztop = cand.get("ztop") or 0.056
    hover_z = ztop + HOVER_ABOVE_TOP
    for lead in range(12, 220, 2):
        t_arr = now + lead
        p = xy0 + v * (t_arr - t_obs)
        dist = float(np.linalg.norm(p - pos[:2]))
        dz = abs(pos[2] - hover_z)
        need = max(dist, dz) / ARM_SPEED + 8 + (ztop + HOVER_ABOVE_TOP - (ztop - GRASP_BELOW_TOP)) / 0.012
        if need <= lead:
            break
    else:
        return None
    if s_end is not None and float(p @ vh) > s_end - END_MARGIN:
        return None
    # lane check: other cubes ahead of the target in its lane must pass the fingers before we descend
    s_c = float((xy0 + v * (now - t_obs)) @ vh)
    s_p = float(p @ vh)
    t_desc = now
    for o in others:
        oxy = np.asarray(o, float)
        if np.linalg.norm(oxy - (xy0 + v * (now - t_obs))) < 0.012:
            continue   # the target itself
        dl = abs(float((oxy - p) @ lat))
        so = float(oxy @ vh)
        if dl < LANE_HALF and s_c + 0.01 < so < s_p + 0.06:
            t_desc = max(t_desc, now + (s_p + 0.06 - so) / speed)
    if t_arr - t_desc < DESC_STEPS:
        return None
    return dict(p=p, t_arr=t_arr, lead=lead, hover_z=hover_z, grasp_z=ztop - GRASP_BELOW_TOP, t_desc=t_desc)


def find_target(cs, color, pred_xy, v, tol_long=0.05, tol_lat=0.02):
    vh, lat = lane_frame(v)
    best = None
    for c in cs:
        if c["color"] != color:
            continue
        d = np.asarray(c["xy"]) - pred_xy
        if abs(float(d @ lat)) < tol_lat and abs(float(d @ vh)) < tol_long:
            if best is None or np.linalg.norm(d) < np.linalg.norm(np.asarray(best["xy"]) - pred_xy):
                best = c
    return best


def pick_moving(ctrl, cand, t_obs):
    """Intercept and grasp a cube moving on the belt. Returns True when holding it at lift height."""
    r = ctrl.r
    v = ctrl.tracker.v.copy()
    vh, lat = lane_frame(v)
    st = r.state()
    now = r.step_id if r.step_id is not None else t_obs
    others = [o[1] for o in (ctrl.tracker.hist[-1][1] if ctrl.tracker.hist else [])]
    # shift other cubes to "now" is unnecessary: lane test uses longitudinal ranges at a common time
    plan = plan_intercept(cand, t_obs, v, now, st["pos"], ctrl.belt, others)
    if plan is None:
        io.log("belt: no feasible intercept for %s" % cand["color"])
        return None
    gy = belt_yaw(v, st["yaw"] or 0.0, cand.get("yaw"))
    p = plan["p"]
    io.log("belt pick %s obs(%.3f,%.3f)@%s -> intercept (%.3f,%.3f) at step %d (lead %d) yaw %.2f gz %.3f"
           % (cand["color"], cand["xy"][0], cand["xy"][1], t_obs, p[0], p[1], plan["t_arr"], plan["lead"], gy,
              plan["grasp_z"]))
    r.grip = r.g_open
    if st["pos"][2] < plan["hover_z"] - 0.01:
        r.move_to([st["pos"][0], st["pos"][1], plan["hover_z"] + 0.02], speed=0.05, tol=0.012, max_calls=6)
    r.move_to([p[0], p[1], plan["hover_z"]], yaw=gy, speed=0.05, tol=0.006, max_calls=16)
    # wait at hover until cubes ahead in the lane have passed
    for _ in range(60):
        if r.step_id is None or r.step_id >= plan["t_desc"] - 1:
            break
        r.hold(int(max(1, min(4, plan["t_desc"] - r.step_id))))
    # descend into the lane (the fingers straddle the cube path)
    st = r.move_to([p[0], p[1], plan["grasp_z"]], yaw=gy, speed=0.03, tol=0.004, max_calls=10, stall_check=True)
    io.log("belt: at grasp pose", np.round(st["pos"], 4), "step", r.step_id, "arrival", plan["t_arr"])
    if st.get("stalled") and st["pos"][2] > plan["grasp_z"] + 0.015:
        io.log("belt: descent blocked at z %.3f" % st["pos"][2])
        r.move_to([st["pos"][0], st["pos"][1], plan["hover_z"] + 0.03], speed=0.05, tol=0.01, max_calls=5)
        return False
    color = cand["color"]
    xy_ref, t_ref = np.asarray(cand["xy"], float), t_obs
    gpos = st["pos"][:2].copy()
    for _ in range(80):
        now = r.step_id
        pred = xy_ref + v * (now - t_ref)
        # refresh with the latest frame
        try:
            cs = ctrl.candidates(r.last_front, belt_mode=True)
            hit = find_target(cs, color, pred, v)
            if hit is not None:
                xy_ref, t_ref = np.asarray(hit["xy"], float), now
                pred = xy_ref
        except Exception:
            pass
        rem = float((gpos - pred) @ vh) / float(np.linalg.norm(v))
        lat_err = float((pred - gpos) @ lat)
        if rem < -6:
            io.log("belt: cube passed the gripper (rem %.1f)" % rem)
            r.move_to([gpos[0], gpos[1], plan["hover_z"] + 0.03], speed=0.05, tol=0.01, max_calls=5)
            return False
        if rem <= CLOSE_LEAD:
            break
        # small lateral correction while waiting
        row = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, r.grip]
        if abs(lat_err) > 0.004 and rem > 3:
            corr = lat * max(-0.01, min(0.01, lat_err))
            row[0], row[1] = corr[0] / 0.05, corr[1] / 0.05
            gpos = gpos + corr * 0.4
        n = int(max(1, min(3, math.floor(rem - CLOSE_LEAD))))
        r.step([row] * n)
        gp = r.state()["pos"]
        gpos = gp[:2].copy()
    # close while drifting with the belt
    io.log("belt: closing at step", r.step_id, "pred", np.round(pred, 3), "gripper", np.round(gpos, 3))
    r.grip = r.g_close
    follow = v / 0.4 / 0.05
    rows = [[float(follow[0]), float(follow[1]), 0.0, 0.0, 0.0, 0.0, r.g_close]] * 6
    r.step(rows)
    r.hold(2)
    f_closed = r.finger()
    st = r.state()
    r.move_to([st["pos"][0], st["pos"][1], 0.15], speed=0.05, tol=0.012, max_calls=8)
    f_lift = r.finger()
    io.log("belt: finger after close %s after lift %s" % (f_closed, f_lift))
    if f_lift is None:
        return True
    return f_lift > 0.006

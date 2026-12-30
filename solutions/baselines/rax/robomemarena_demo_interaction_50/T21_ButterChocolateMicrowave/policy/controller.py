"""T21 ButterChocolateMicrowave controller v1.

Plan: perceive scene (agentview RGB-D) -> open microwave door by grasping the handle and pulling
along the hinge arc -> for butter then chocolate: wrist close-up, tilted end-grasp, transport,
insert into cavity (object protrudes beyond fingers), release, push deeper with closed fingertips.
"""
import json, math, os, time, traceback
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from robot import Robot, log, OUT
from percept import cloud, table_height, small_objects, microwave, door_angle
from poses import down_rot, tilt_toward, yaw_for_closing, approach_axis, closing_axis, down_near

INFO = {"events": []}
BASE_XY = np.array([-0.56, 0.0])     # approximate robot base (only for choosing approach side)
PHI_GRASP = math.radians(50)
PHI_INS = math.radians(65)
PHI_PUSH = math.radians(80)
ARC_MAX = 56          # deg of handle-held arc (clean range observed)
DOOR_TARGET = 115     # deg; push the door at least this far
PUSH_END = 150        # deg; hand sweep end angle
SAFE_Z_ABOVE_TABLE = 0.17


def dump():
    try:
        with open(os.path.join(OUT, "info.json"), "w") as f:
            json.dump(INFO, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    except Exception as e:
        log("dump failed", e)


def event(name, **kw):
    kw["name"] = name
    INFO["events"].append(kw)
    log("EVENT", json.dumps(kw, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    dump()


# ---------------------------------------------------------------- perception
def perceive(rb, tag, save=True):
    o = rb.observe()
    if save:
        o.save("D" + tag)
    P = cloud(o, "agentview")
    zt = table_height(P)
    mw = microwave(o, zt, ee=rb.pos)
    objs = small_objects(o, "agentview", zt)
    if mw is not None:
        objs = [ob for ob in objs if not in_box(ob["center"], mw, margin=0.03)]
    INFO[tag] = dict(zt=zt, mw=mw, objs=objs, state=o.state.tolist())
    log(tag, "zt", round(zt, 4), "mw", json.dumps(mw))
    for ob in objs:
        log(tag, "obj", json.dumps(ob))
    dump()
    return zt, mw, objs


def in_box(xy, mw, margin=0.0):
    c = np.array(mw["center"])
    n = np.array(mw["normal"])
    t = np.array([-n[1], n[0]])
    d = np.asarray(xy) - c
    return abs(d @ n) < mw["half_depth"] + margin + 0.05 and abs(d @ t) < mw["half_width"] + margin


def wrist_closeup(rb, zt, xy, label):
    """Hover above xy, return refined object dict nearest xy (or None)."""
    tgt = np.r_[xy[0], xy[1], zt + 0.27]
    rb.goto(tgt, down_rot(0.0), tol=0.012, rtol=0.05, max_steps=150, rows=3, label="closeup_" + label)
    rb.hold(3, down_rot(0.0))
    o = rb.observe()
    o.save("D" + "close_" + label)
    objs = small_objects(o, "wrist", zt, min_px=80)
    best = None
    for ob in objs:
        dd = np.linalg.norm(np.array(ob["center"]) - np.asarray(xy))
        if dd < 0.08 and (best is None or dd < best[0]):
            best = (dd, ob)
    log("closeup", label, json.dumps(objs))
    return best[1] if best else None, objs


# ---------------------------------------------------------------- door
def door_geometry(mw):
    n = np.array(mw["normal"])
    t = np.array([-n[1], n[0]])
    fc = np.array(mw["face_center"])
    h = np.array(mw["handle"])
    lat = float((h[:2] - fc) @ t)
    side = math.copysign(1, lat)
    hinge = fc + t * (-side * (mw["half_width"] - 0.015))
    return n, t, fc, h, lat, side, hinge


def open_door(rb, mw, zt):
    n, t, fc, h, lat, side, hinge = door_geometry(mw)
    grasp_xy = h[:2] - n * 0.006
    v0g = grasp_xy - hinge
    s_dir = 1.0 if np.array([-v0g[1], v0g[0]]) @ n > 0 else -1.0
    # choose grasp yaw so that after the ~96deg arc the hand yaw ends near 0
    yaw = yaw_for_closing(t, -s_dir * 0.84)
    Rg = tilt_toward(down_rot(yaw), -n, math.radians(88))
    zc = float(np.clip(h[2], mw["handle_zrange"][0] + 0.03, mw["handle_zrange"][1] - 0.03))
    pre = np.r_[grasp_xy + n * 0.16, zc]
    rb.grip = -1
    rb.goto([pre[0], pre[1], max(zc + 0.05, 0.6)], down_rot(yaw), tol=0.02, rtol=0.1, max_steps=120, rows=3, label="pre_high")
    rb.goto(pre, Rg, tol=0.01, rtol=0.06, max_steps=150, rows=2, label="pre")
    rb.move_to(np.r_[grasp_xy + n * 0.06, zc], Rg, tol=0.008, rtol=0.05, max_steps=60, vmax=0.4, label="approach1")
    rb.move_to(np.r_[grasp_xy, zc], Rg, tol=0.005, rtol=0.05, max_steps=60, vmax=0.25, label="approach2")
    f = rb.set_gripper(1, n=20, Rt=Rg)
    event("handle_grasp", fingers=f)
    if f < 0.004:
        rb.set_gripper(-1, n=10, Rt=Rg)
        rb.move_to(np.r_[grasp_xy + n * 0.12, zc], Rg, tol=0.01, max_steps=40, label="handle_backoff")
        return False
    G0 = rb.pos.copy()
    v0 = G0[:2] - hinge
    tang = np.array([-v0[1], v0[0]])
    s = 1.0 if tang @ n > 0 else -1.0
    trk = []
    for deg in range(4, ARC_MAX + 1, 4):
        th = s * math.radians(deg)
        Rz = Rot.from_euler("z", th)
        tgt_xy = hinge + Rz.apply(np.r_[v0, 0])[:2]
        e = rb.move_to(np.r_[tgt_xy, G0[2]], Rz * Rg, tol=0.008, rtol=0.06, max_steps=25, vmax=0.4, label=f"arc{deg}")
        trk.append((deg, round(float(e), 4), round(rb.fingers, 4)))
        if rb.ended:
            break
    event("arc_done", track=trk)
    Rnow = rb.R
    rb.set_gripper(-1, n=12, Rt=Rnow)
    a = approach_axis(Rnow)
    p = rb.pos.copy()
    rb.move_to(p - a * 0.07, Rnow, tol=0.012, max_steps=30, rows=2, label="retreat")
    zhigh = mw["ztop"] + 0.10
    rb.goto(np.r_[rb.pos[:2], zhigh], Rnow, tol=0.02, max_steps=50, rows=2, label="lift")
    # unwind: retrace to the pre-grasp pose (high) and its vertical orientation, so the arm returns to the
    # configuration it had before the arc (direct re-orientation after the arc gets stuck ~25deg from vertical)
    rb.goto(np.r_[pre[:2], zhigh], Rg, tol=0.02, rtol=0.08, max_steps=80, rows=2, label="unwind")
    rb.goto(np.r_[pre[:2], zhigh], down_rot(yaw), tol=0.02, rtol=0.08, max_steps=80, rows=2, label="unwind_up")
    ang = None
    for k in range(2):
        ang = push_door(rb, mw, zt, hinge, side * t, s, n, k)
        if ang is not None and ang >= 80:
            break
    INFO["door_final_angle"] = ang
    neutral = np.r_[fc + n * 0.30 + t * side * 0.05, zt + 0.25]
    rb.goto(neutral, down_rot(0.0), tol=0.02, rtol=0.08, max_steps=150, rows=3, label="neutral")
    return True


def measure_door(rb, mw, zt, hinge, u0, s, tag):
    o = rb.observe()
    o.save("D" + tag)
    ang, cnt = door_angle(o, mw, zt, hinge, u0, s)
    event("door_angle", tag=tag, angle=ang, count=cnt)
    return ang


def push_door(rb, mw, zt, hinge, u0, s, n, k=0):
    """Push the door wider open from its inner side with a vertical hand (closing axis radial)."""
    zhigh = mw["ztop"] + 0.08
    ang = measure_door(rb, mw, zt, hinge, u0, s, f"door_arc{k}")
    if ang is None or not (25 <= ang <= 120):
        ang = float(ARC_MAX) if k == 0 else 40.0
    if ang >= DOOR_TARGET:
        return ang
    r = 0.22
    zp = zt + 0.11
    a0 = max(ang / 2.0, 20.0)

    def pose(alpha, ref):
        d = Rot.from_euler("z", s * math.radians(alpha)).apply(np.r_[u0, 0])[:2]
        yaw = yaw_for_closing(d, ref)
        return np.r_[hinge + r * d, zp], yaw

    p0, yaw0 = pose(a0, 0.0)
    if abs(yaw0) > math.radians(110):
        yaw0 -= math.copysign(math.pi, yaw0)
    R0 = down_rot(yaw0)
    rb.grip = 1.0
    rb.goto(np.r_[p0[:2], zhigh], R0, tol=0.015, rtol=0.06, max_steps=120, rows=2, label="dpush_above")
    rb.move_to(p0, R0, tol=0.01, rtol=0.06, max_steps=50, vmax=0.5, label="dpush_down")
    if rb.pos[2] > zp + 0.03:
        event("door_push_blocked", pos=rb.pos)
        rb.goto(np.r_[rb.pos[:2], zhigh], R0, tol=0.02, max_steps=40, rows=2, label="dpush_abort")
        return ang
    yaw = yaw0
    trk = []
    alpha = a0
    while alpha < PUSH_END and not rb.ended:
        alpha = min(alpha + 5.0, PUSH_END)
        p, yaw = pose(alpha, yaw)
        e = rb.move_to(p, down_rot(yaw), tol=0.008, rtol=0.06, max_steps=20, vmax=0.5, label=f"dpush{int(alpha)}")
        trk.append((alpha, round(float(e), 4)))
        if e > 0.04:
            break
    event("door_push", track=trk)
    p = rb.pos.copy()
    # back off radially-outward slightly along the push direction reverse, then lift
    rb.goto(np.r_[p[:2], zhigh], down_rot(yaw), tol=0.02, rtol=0.08, max_steps=60, rows=2, label="dpush_lift")
    return measure_door(rb, mw, zt, hinge, u0, s, f"door_pushed{k}")


def door_is_open(mw0, mw1):
    """Open if the handle moved far from its closed position or is no longer detected at the face."""
    if mw1 is None:
        return False
    h0 = np.array(mw0["handle"])
    if mw1.get("handle") is None:
        return True
    h1 = np.array(mw1["handle"])
    return float(np.linalg.norm(h1[:2] - h0[:2])) > 0.07


def inspect_interior(rb, mw, zt):
    n = np.array(mw["normal"])
    fc = np.array(mw["face_center"])
    Rv = tilt_toward(down_rot(0.0), -n, math.radians(75))
    tgt = np.r_[fc + n * 0.18, mw["ztop"] - 0.02]
    rb.goto(tgt, Rv, tol=0.015, rtol=0.08, max_steps=120, rows=2, label="view_in")
    rb.hold(3, Rv)
    o = rb.observe()
    o.save("Dinterior")
    P = cloud(o, "wrist").reshape(-1, 3)
    P = P[np.isfinite(P).all(1)]
    t = np.array([-n[1], n[0]])
    d = (P[:, :2] - fc) @ (-n)      # depth into microwave
    lat = (P[:, :2] - fc) @ t
    sel = (d > 0.03) & (d < 0.2) & (np.abs(lat) < mw["half_width"]) & (P[:, 2] > zt + 0.015) & (P[:, 2] < zt + 0.09)
    floor = zt + 0.039
    walls = None
    if sel.sum() > 200:
        z = P[sel, 2]
        hist, edges = np.histogram(z, bins=np.arange(zt + 0.015, zt + 0.09, 0.003))
        i = int(np.argmax(hist))
        floor = float(0.5 * (edges[i] + edges[i + 1]))
        # side walls: lateral extent of floor points
        fl = sel & (np.abs(P[:, 2] - floor) < 0.006)
        if fl.sum() > 100:
            walls = [float(np.percentile(lat[fl], 1)), float(np.percentile(lat[fl], 99))]
    ok_pose = np.linalg.norm(rb.pos - tgt) < 0.04
    event("interior", floor=floor, walls=walls, n=int(sel.sum()), ok_pose=bool(ok_pose))
    if not ok_pose or not (zt + 0.03 < floor < zt + 0.05):
        floor, walls = zt + 0.039, None
    rb.goto(np.r_[fc + n * 0.30, zt + 0.25], down_rot(0.0), tol=0.02, rtol=0.08, max_steps=120, rows=3, label="view_out")
    return floor, walls


# ---------------------------------------------------------------- objects
def grasp_rot(d, phi, Rref=None):
    t = np.array([-d[1], d[0]])
    y0 = yaw_for_closing(t, 0.0)
    cands = [y for y in (y0 - math.pi, y0, y0 + math.pi) if abs(y) <= math.radians(135)]
    Rs = [tilt_toward(down_rot(y), d, phi) for y in cands]
    if Rref is None:
        return min(zip(cands, Rs), key=lambda c: abs(c[0]))[1]
    return min(Rs, key=lambda c: (c * Rref.inv()).magnitude())


def end_grasp(rb, ob, zt, prefer_dir):
    """Tilted grasp at the object's back end along its long axis. Returns (ok, d, H, L, W)."""
    c = np.array(ob["center"])
    L, W = ob["dims"]
    H = max(ob["top"] - zt, 0.008)
    u = np.array([math.cos(ob["long_ang"]), math.sin(ob["long_ang"])])
    cands = [u, -u]
    d = max(cands, key=lambda v: v @ prefer_dir)
    R = grasp_rot(d, PHI_GRASP, rb.R)
    a = approach_axis(R)
    gz = zt + max(0.55 * H, 0.009)
    g = np.r_[c - d * (L / 2 - 0.016), gz]
    pre = g - a * 0.09
    rb.grip = -1
    rb.goto(np.r_[pre[:2], zt + SAFE_Z_ABOVE_TABLE], R, tol=0.015, rtol=0.08, max_steps=150, rows=3, label="g_above")
    rb.goto(pre, R, tol=0.008, rtol=0.05, max_steps=80, rows=2, label="g_pre")
    rb.move_to(g, R, tol=0.005, rtol=0.05, max_steps=60, vmax=0.3, label="g_at")
    f = rb.set_gripper(1, n=18, Rt=R)
    rb.move_to(g + np.array([0, 0, 0.03]), R, tol=0.008, max_steps=30, label="g_lift1")
    f2 = rb.fingers
    ok = f2 > 0.006
    event("grasp", ok=ok, fingers=f, fingers_lifted=f2, g=g, d=d, H=H, L=L, W=W)
    return ok, d, H, L, W


def insert(rb, mw, zt, floor, slot_lat, d_obj, H, L, W, label):
    n = np.array(mw["normal"])
    t = np.array([-n[1], n[0]])
    fc = np.array(mw["face_center"])
    h = -n
    y_face_off = 0.024          # grip site past the face plane (hand body stays outside)
    R_ins = grasp_rot(h, PHI_INS, rb.R)
    gz = floor + 0.010 + 0.55 * H
    base = fc + t * slot_lat
    g_ins = np.r_[base + h * y_face_off, gz]
    pre = np.r_[base - h * 0.12, gz + 0.03]
    # lift and carry
    rb.goto(rb.pos + np.array([0, 0, 0.10]), rb.R, tol=0.02, max_steps=30, rows=2, label="carry_up")
    mid = np.r_[base - h * 0.20, zt + 0.16]
    rb.goto(mid, R_ins, tol=0.02, rtol=0.08, max_steps=200, rows=3, label="carry_mid")
    rb.goto(pre, R_ins, tol=0.008, rtol=0.04, max_steps=80, rows=2, label="ins_pre")
    rb.observe().save("Dins_pre_" + label)
    rb.move_to(np.r_[g_ins[:2], gz + 0.012], R_ins, tol=0.006, rtol=0.04, max_steps=80, vmax=0.3, label="ins_in")
    rb.move_to(g_ins, R_ins, tol=0.005, rtol=0.04, max_steps=40, vmax=0.25, label="ins_down")
    rb.observe().save("Dins_at_" + label)
    held = rb.fingers
    rb.set_gripper(-1, n=10, Rt=R_ins, stop_open=W + 0.02)
    rb.grip = 0.0
    rb.move_to(g_ins - np.r_[h * 0.10, 0] + np.array([0, 0, 0.02]), R_ins, tol=0.01, max_steps=50, rows=2, label="ins_out")
    rb.observe().save("Dins_released_" + label)
    event("inserted", label=label, g_ins=g_ins, held=held)
    # push deeper with closed fingers
    R_p = grasp_rot(h, PHI_PUSH, rb.R)
    rb.set_gripper(1, n=10, Rt=R_ins)
    pz = floor + 0.009
    p_start = np.r_[base - h * 0.05, pz + 0.01]
    p_end = np.r_[base + h * 0.032, pz]
    rb.goto(np.r_[p_start[:2], pz + 0.04], R_p, tol=0.01, rtol=0.05, max_steps=60, rows=2, label="push_pre")
    rb.move_to(p_start, R_p, tol=0.008, rtol=0.05, max_steps=40, label="push_low")
    rb.move_to(p_end, R_p, tol=0.006, rtol=0.05, max_steps=60, vmax=0.25, label="push")
    rb.move_to(np.r_[base - h * 0.12, zt + 0.12], R_p, tol=0.015, max_steps=60, rows=2, label="push_out")
    rb.goto(np.r_[base - h * 0.25, zt + 0.25], down_near(rb.R), tol=0.02, rtol=0.08, max_steps=120, rows=3, label="after_push")
    rb.observe().save("Dpushed_" + label)


def pick_place(rb, mw, zt, floor, target, slot_lat, label, tries=2):
    h = -np.array(mw["normal"])
    for k in range(tries):
        xy = np.array(target["center"])
        ob, objs = wrist_closeup(rb, zt, xy, f"{label}{k}")
        if ob is None:
            event("closeup_miss", label=label, k=k)
            ob = target
        ok, d, H, L, W = end_grasp(rb, ob, zt, prefer_dir=h + 0.5 * (xy - BASE_XY) / np.linalg.norm(xy - BASE_XY))
        if ok:
            insert(rb, mw, zt, floor, slot_lat, d, H, L, W, label)
            return True
        rb.set_gripper(-1, n=8)
        rb.move_to(rb.pos + np.array([0, 0, 0.12]), rb.R, tol=0.02, max_steps=30, rows=2, label="regrasp_up")
        target = ob
    return False


def identify(objs):
    objs = sorted(objs, key=lambda o: -o["npx"])[:4]
    if len(objs) < 2:
        return None, None
    # two most likely: pick the pair; butter = higher score
    pair = sorted(objs[:2], key=lambda o: -o["score"])
    return pair[0], pair[1]


def main(ctx):
    os.makedirs(OUT, exist_ok=True)
    rb = Robot(ctx)
    t0 = time.time()
    try:
        zt, mw, objs = perceive(rb, "p0")
        butter, choc = identify(objs)
        event("identify", butter=butter, choc=choc)
        if mw is None or mw.get("handle") is None:
            event("no_handle")
        n, t, fc, h, lat, side, hinge = door_geometry(mw)
        for attempt in range(2):
            open_door(rb, mw, zt)
            _, mw1, _ = perceive(rb, f"door{attempt}")
            opened = door_is_open(mw, mw1)
            event("door_check", attempt=attempt, opened=opened)
            if opened:
                break
        floor, walls = inspect_interior(rb, mw, zt)
        # interior lateral bounds (relative to face center along t); the handle-side wall sits ~1.3 cm
        # inside the handle line (v2 measurement). Narrow measurements mean the door occluded the view.
        wh_def = lat - side * 0.013
        wo_def = -side * (mw["half_width"] - 0.015)
        if walls is None or (walls[1] - walls[0]) < 0.17:
            walls = sorted([wh_def, wo_def])
        lo, hi = walls
        # one lane near the handle-side wall (far from the opened door) for BOTH objects: the chocolate
        # goes where the butter was placed (and pushes the butter deeper)
        Wb = butter["dims"][1] if butter else 0.035
        Wc = choc["dims"][1] if choc else 0.047
        Wm = max(Wb, Wc)
        if side > 0:
            slot_b = hi - 0.017 - Wm / 2
        else:
            slot_b = lo + 0.017 + Wm / 2
        slot_c = slot_b
        event("slots", walls=walls, slot_b=slot_b, slot_c=slot_c, floor=floor)
        if butter is not None:
            pick_place(rb, mw, zt, floor, butter, slot_b, "butter")
        # re-perceive chocolate (may have been disturbed)
        rb.goto(np.r_[fc + n * 0.30, zt + 0.30], down_rot(0.0), tol=0.03, rtol=0.1, max_steps=150, rows=3, label="home_view")
        _, _, objs2 = perceive(rb, "p_mid")
        if choc is not None:
            cands = [o for o in objs2 if np.linalg.norm(np.array(o["center"]) - np.array(choc["center"])) < 0.1]
            if cands:
                choc = min(cands, key=lambda o: np.linalg.norm(np.array(o["center"]) - np.array(choc["center"])))
            pick_place(rb, mw, zt, floor, choc, slot_c, "choc")
        rb.goto(np.r_[fc + n * 0.30, zt + 0.30], down_rot(0.0), tol=0.03, rtol=0.1, max_steps=150, rows=3, label="final_view")
        perceive(rb, "p_end")
        rb.hold(5)
    except Exception:
        log("EXC", traceback.format_exc())
    finally:
        INFO["steps"] = rb.steps
        INFO["wall"] = time.time() - t0
        INFO["task_complete"] = rb.task_complete
        dump()
        try:
            with open(os.path.join(OUT, "trace.json"), "w") as f:
                json.dump(rb.trace, f)
        except Exception:
            pass

# v03: v02 + sauce chosen by elimination (not chocolate, not pan), wider sauce prompts, grasp retry on empty close.
import math

report = {}
LOG = []


def P(*args):
    LOG.append(" ".join(str(a) for a in args))


ctx = get_task_context()
report["language"] = ctx.language
P("LANG", ctx.language)
state0 = get_robot_state()
base = state0.base_frame
EMB = state0.embodiment
P("BASE", base, "EMB", EMB)
P("EE0", list(state0.end_effector_poses["primary"].position), list(state0.end_effector_poses["primary"].quaternion_wxyz))

GRIP = {"cmd": 1.0}
TICKS = {"n": 0}
FLAGS = {"done": False}


def q(values, frac):
    s = sorted(float(v) for v in values)
    if not s:
        return 0.0
    return s[int((len(s) - 1) * frac)]


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2)


def axis_quat(axis, deg):
    h = math.radians(deg) / 2.0
    s = math.sin(h)
    return (math.cos(h), axis[0] * s, axis[1] * s, axis[2] * s)


def down_quat(yaw_deg):
    return qmul(axis_quat((0, 0, 1), yaw_deg), (0.0, 1.0, 0.0, 0.0))


def qdot(a, b):
    return sum(a[i] * b[i] for i in range(4))


def qangle(a, b):
    d = abs(qdot(a, b))
    d = min(1.0, d)
    return 2.0 * math.acos(d)


def slerp(a, b, t):
    d = qdot(a, b)
    if d < 0:
        b = tuple(-v for v in b)
        d = -d
    if d > 0.9995:
        r = tuple(a[i] + t * (b[i] - a[i]) for i in range(4))
    else:
        th = math.acos(d)
        s = math.sin(th)
        wa = math.sin((1 - t) * th) / s
        wb = math.sin(t * th) / s
        r = tuple(wa * a[i] + wb * b[i] for i in range(4))
    n = math.sqrt(sum(v * v for v in r))
    return tuple(v / n for v in r)


def ee():
    st = get_robot_state()
    p = st.end_effector_poses["primary"]
    return st, tuple(float(v) for v in p.position), tuple(float(v) for v in p.quaternion_wxyz)


def send(joints):
    if FLAGS["done"]:
        return False
    act = RobotAction(arms={"primary": ArmCommand("joint_position", [float(v) for v in joints],
                                                  gripper_position=GRIP["cmd"], embodiment=EMB)})
    r = step(act)
    TICKS["n"] += 1
    try:
        if not r.ok:
            P("STEP fail", r.error)
    except Exception:
        pass
    try:
        if bool(r.terminated) or bool(r.truncated):
            FLAGS["done"] = True
            P("TERMINATED at tick", TICKS["n"])
    except Exception:
        pass
    return True


def go(pos, quat, label="", spacing=0.012, ang_spacing=0.08, tol=0.004, ang_tol=0.03, settle=40):
    if FLAGS["done"]:
        return False
    st, p0, q0 = ee()
    dist = math.sqrt(sum((pos[i] - p0[i]) ** 2 for i in range(3)))
    ang = qangle(q0, quat)
    n = max(1, int(max(dist / spacing, ang / ang_spacing)) + 1)
    seed = st.joint_positions["primary"]
    last = None
    for k in range(1, n + 1):
        t = float(k) / n
        wp = tuple(p0[i] + t * (pos[i] - p0[i]) for i in range(3))
        wq = slerp(q0, quat, t)
        ik = solve_ik(Pose(wp, wq, base), seed_joints=seed)
        if not ik.ok:
            continue
        last = ik.joint_positions
        seed = last
        send(last)
        if FLAGS["done"]:
            return False
    if last is None:
        P("GO", label, "IK failed entirely")
        return False
    ok = False
    for k in range(settle):
        st, pc, qc = ee()
        perr = math.sqrt(sum((pos[i] - pc[i]) ** 2 for i in range(3)))
        aerr = qangle(qc, quat)
        if perr < tol and aerr < ang_tol:
            ok = True
            break
        send(last)
        if FLAGS["done"]:
            return False
    st, pc, qc = ee()
    perr = math.sqrt(sum((pos[i] - pc[i]) ** 2 for i in range(3)))
    P("GO", label, "ok", ok, "wps", n, "perr", round(perr, 4), "aerr", round(qangle(qc, quat), 3),
          "ee", [round(v, 3) for v in pc], "ticks", TICKS["n"])
    return ok


def hold(n):
    st = get_robot_state()
    j = st.joint_positions["primary"]
    for k in range(n):
        send(j)
        if FLAGS["done"]:
            return


def seg_candidates(cam, prompts, min_score=0.05, max_per=4):
    """Return list of (score, prompt, points) for candidates projected to base frame."""
    out = []
    for p in prompts:
        s = segment_text(cam, p)
        if not s.ok:
            P("SEG", cam, p, "not ok")
            continue
        info = []
        for c in s.segmentations[:max_per]:
            sc = float(c.score)
            box = [round(float(v)) for v in c.box_xyxy]
            if sc < min_score:
                info.append((round(sc, 3), box, "skip"))
                continue
            pc = mask_to_point_cloud(c, cam, target_frame=base)
            pts = [tuple(float(v) for v in pt) for pt in pc.points]
            if len(pts) < 15:
                info.append((round(sc, 3), box, len(pts)))
                continue
            med = (q([pt[0] for pt in pts], 0.5), q([pt[1] for pt in pts], 0.5), q([pt[2] for pt in pts], 0.5))
            info.append((round(sc, 3), box, len(pts), [round(v, 3) for v in med]))
            out.append((sc, p, pts, med))
        P("SEG", cam, p, info)
    return out


def best(cands, near=None, radius=None, zmin=None):
    bestc = None
    for c in cands:
        if near is not None and radius is not None:
            d = math.sqrt((c[3][0] - near[0]) ** 2 + (c[3][1] - near[1]) ** 2)
            if d > radius:
                continue
        if zmin is not None and c[3][2] < zmin:
            continue
        if bestc is None or c[0] > bestc[0]:
            bestc = c
    return bestc


def best_excluding(cands, avoid, near=None, radius=None):
    """Highest-score candidate whose median is not within avoid=[(x, y, r)] and optionally near a point."""
    bestc = None
    for c in cands:
        bad = False
        for a in avoid:
            if math.sqrt((c[3][0] - a[0]) ** 2 + (c[3][1] - a[1]) ** 2) < a[2]:
                bad = True
        if near is not None and math.sqrt((c[3][0] - near[0]) ** 2 + (c[3][1] - near[1]) ** 2) > radius:
            bad = True
        if bad:
            continue
        if bestc is None or c[0] > bestc[0]:
            bestc = c
    return bestc


def mean_shift_center(points, radius, iters=8):
    cx = q([p[0] for p in points], 0.5)
    cy = q([p[1] for p in points], 0.5)
    for it in range(iters):
        sx = 0.0
        sy = 0.0
        n = 0
        for p in points:
            if (p[0] - cx) ** 2 + (p[1] - cy) ** 2 <= radius * radius:
                sx += p[0]
                sy += p[1]
                n += 1
        if n == 0:
            break
        cx = sx / n
        cy = sy / n
    return cx, cy


def long_axis_yaw(points):
    mx = sum(p[0] for p in points) / len(points)
    my = sum(p[1] for p in points) / len(points)
    sxx = sum((p[0] - mx) ** 2 for p in points)
    syy = sum((p[1] - my) ** 2 for p in points)
    sxy = sum((p[0] - mx) * (p[1] - my) for p in points)
    ang = 0.5 * math.atan2(2 * sxy, sxx - syy)
    deg = math.degrees(ang)
    while deg > 90:
        deg -= 180
    while deg < -90:
        deg += 180
    return deg, sxx, syy, sxy


def top_center(points, band=0.012):
    top = q([p[2] for p in points], 0.95)
    tp = [p for p in points if p[2] > top - band]
    if len(tp) < 8:
        tp = points
    return q([p[0] for p in tp], 0.5), q([p[1] for p in tp], 0.5), top, tp


CHOC_P = ("chocolate pudding box", "chocolate box", "brown box")
SAUCE_P = ("tomato sauce bottle", "ketchup bottle", "sauce bottle", "bottle", "can")
PAN_P = ("frying pan", "pan")
DRAIN_P = ("bowl drainer", "dish rack", "metal basket")

def main():
    table = localize_object("table", camera_name="agentview", target_frame=base)
    table_z = None
    if table.ok and len(table.point_cloud.points) > 50:
        table_z = q([p[2] for p in table.point_cloud.points], 0.5)
    P("TABLE z", table_z)

    ag_pan = best(seg_candidates("agentview", PAN_P, min_score=0.3))
    ag_drain = best(seg_candidates("agentview", DRAIN_P, min_score=0.05))
    if table_z is None:
        table_z = 0.0
    w_choc = seg_candidates("wrist", CHOC_P)
    w_pan = seg_candidates("wrist", PAN_P)
    pan_c = best(w_pan, zmin=table_z - 0.02) or ag_pan
    choc_c = best(w_choc, zmin=table_z + 0.003)
    if choc_c is None or pan_c is None:
        # widen the wrist view and retry
        st, p_home, q_home = ee()
        go((p_home[0], p_home[1], p_home[2] + 0.12), q_home, label="obs_high")
        if choc_c is None:
            choc_c = best(seg_candidates("wrist", CHOC_P), zmin=table_z + 0.003)
        if pan_c is None:
            pan_c = best(seg_candidates("wrist", PAN_P), zmin=table_z - 0.02)
    if pan_c is None or choc_c is None:
        raise ValueError("coarse perception failed (pan/choc)")
    avoid = [(choc_c[3][0], choc_c[3][1], 0.04), (pan_c[3][0], pan_c[3][1], 0.09)]
    sauce_c = best_excluding(seg_candidates("wrist", SAUCE_P, min_score=0.005), avoid)
    if sauce_c is None:
        sauce_c = best_excluding(seg_candidates("agentview", SAUCE_P, min_score=0.003), avoid)
    P("COARSE pan", pan_c[3] if pan_c else None, "choc", choc_c[3] if choc_c else None,
          "sauce", sauce_c[3] if sauce_c else None, "drain", ag_drain[3] if ag_drain else None)
    if sauce_c is None:
        raise ValueError("coarse perception failed (sauce)")

    st, p_home, q_home = ee()
    obs_h = 0.26  # hover height above table for wrist refinement

    qd = down_quat(0.0)


    def refine(prompts, coarse, radius, zmin):
        go((coarse[0], coarse[1], table_z + obs_h), qd, label="obs")
        c = best(seg_candidates("wrist", prompts), near=coarse, radius=radius, zmin=zmin)
        return c


    # pan refinement (top-down)
    pc2 = refine(PAN_P, pan_c[3], 0.12, table_z - 0.02)
    if pc2 is not None:
        pan_c = pc2
    ppts = pan_c[2]
    ext = min(q([p[0] for p in ppts], 0.97) - q([p[0] for p in ppts], 0.03),
              q([p[1] for p in ppts], 0.97) - q([p[1] for p in ppts], 0.03))
    ms_x, ms_y = mean_shift_center(ppts, max(0.03, 0.5 * ext))
    pan_top = q([p[2] for p in ppts], 0.95)
    z_floor = q([p[2] for p in ppts], 0.15)
    floor = [p for p in ppts if p[2] < z_floor + 0.008]
    fl_x = q([p[0] for p in floor], 0.5)
    fl_y = q([p[1] for p in floor], 0.5)
    pan_x, pan_y = fl_x, fl_y
    P("PAN n", len(ppts), "x q", [round(q([p[0] for p in ppts], f), 3) for f in (0.02, 0.25, 0.5, 0.75, 0.98)],
      "y q", [round(q([p[1] for p in ppts], f), 3) for f in (0.02, 0.25, 0.5, 0.75, 0.98)],
      "z q", [round(q([p[2] for p in ppts], f), 3) for f in (0.02, 0.15, 0.5, 0.85, 0.98)])
    P("PAN meanshift", round(ms_x, 3), round(ms_y, 3), "floor", round(fl_x, 3), round(fl_y, 3), "nfloor", len(floor),
      "top", round(pan_top, 3), "ext", round(ext, 3))

    # chocolate: refine, grasp, verify by gripper width, retry once
    held = False
    c_top = table_z
    for attempt in range(2):
        cc2 = refine(CHOC_P, choc_c[3], 0.08, table_z + 0.003)
        if cc2 is not None:
            choc_c = cc2
        c_x, c_y, c_top, c_tp = top_center(choc_c[2])
        c_yaw, sxx, syy, sxy = long_axis_yaw(c_tp)
        P("CHOC", attempt, round(c_x, 3), round(c_y, 3), "top", round(c_top, 3), "yaw", round(c_yaw, 1), "eig", round(sxx, 4), round(syy, 4), "n", len(c_tp))
        c_grasp_z = max(c_top - 0.016, table_z + 0.006)
        qc = down_quat(c_yaw)
        open_gripper()
        GRIP["cmd"] = 1.0
        go((c_x, c_y, c_grasp_z + 0.12), qc, label="choc_pre")
        go((c_x, c_y, c_grasp_z), qc, label="choc_grasp", spacing=0.006)
        r = close_gripper()
        GRIP["cmd"] = 0.0
        st, pc, qq = ee()
        g = float(st.gripper_positions["primary"])
        P("CLOSE choc", r.ok, "grip", g)
        if g > 0.15:
            held = True
            break
        open_gripper()
        GRIP["cmd"] = 1.0
        go((c_x, c_y, c_grasp_z + 0.12), qc, label="choc_retry_up")
    report["choc_held"] = held
    safe_z = max(pan_top, c_top) + 0.2
    go((c_x, c_y, safe_z), qc, label="choc_lift")
    go((pan_x, pan_y, safe_z), qc, label="choc_over_pan")
    go((pan_x, pan_y, pan_top + 0.08), qc, label="choc_lower")
    st, pc, qq = ee()
    P("PRE-RELEASE grip", st.gripper_positions["primary"])
    open_gripper()
    GRIP["cmd"] = 1.0
    go((pan_x, pan_y, safe_z), qd, label="choc_retreat")

    # sauce: refine near coarse, grasp, verify, retry once
    s_held = False
    for attempt in range(2):
        go((sauce_c[3][0], sauce_c[3][1], table_z + obs_h), qd, label="obs")
        cands = seg_candidates("wrist", SAUCE_P, min_score=0.005)
        sc2 = best_excluding(cands, [(pan_x, pan_y, 0.09)], near=sauce_c[3], radius=0.06)
        if sc2 is not None:
            sauce_c = sc2
        s_x, s_y, s_top, s_tp = top_center(sauce_c[2], band=0.01)
        s_grasp_z = max(table_z + 0.5 * (s_top - table_z), s_top - 0.04)
        P("SAUCE", attempt, round(s_x, 3), round(s_y, 3), "top", round(s_top, 3), "grasp_z", round(s_grasp_z, 3))
        open_gripper()
        GRIP["cmd"] = 1.0
        go((s_x, s_y, s_top + 0.1), qd, label="sauce_pre")
        go((s_x, s_y, s_grasp_z), qd, label="sauce_grasp", spacing=0.006)
        r = close_gripper()
        GRIP["cmd"] = 0.0
        st, pc, qq = ee()
        g = float(st.gripper_positions["primary"])
        P("CLOSE sauce", r.ok, "grip", g)
        if g > 0.2:
            s_held = True
            break
        open_gripper()
        GRIP["cmd"] = 1.0
        go((s_x, s_y, s_top + 0.1), qd, label="sauce_retry_up")
    report["sauce_held"] = s_held
    pour_z = table_z + 0.34
    go((s_x, s_y, pour_z), qd, label="sauce_lift")
    pour_x = pan_x + 0.03
    pour_y = pan_y - 0.015
    go((pour_x, pour_y, pour_z), qd, label="sauce_over_pan")
    st, pc, qq = ee()
    P("PRE-POUR grip", st.gripper_positions["primary"])

    qtilt = qmul(axis_quat((0, 1, 0), -45.0), qd)
    for k in range(2):
        go((pour_x, pour_y, pour_z), qtilt, label="tilt%d" % k, ang_spacing=0.05)
        hold(20)
        go((pour_x, pour_y, pour_z), qd, label="untilt%d" % k, ang_spacing=0.05)
        hold(5)
        st, pc, qq = ee()
        P("POUR", k, "grip", st.gripper_positions["primary"], "ticks", TICKS["n"])

    report["terminated_after_pour"] = FLAGS["done"]

    # ---------------- drainer ----------------
    if ag_drain is not None and not FLAGS["done"]:
        dpts = ag_drain[2]
        d_x = q([p[0] for p in dpts], 0.5)
        d_y = q([p[1] for p in dpts], 0.5)
        d_top = q([p[2] for p in dpts], 0.95)
        P("DRAIN", round(d_x, 3), round(d_y, 3), round(d_top, 3))
        go((d_x, d_y, max(pour_z, d_top + 0.15)), qd, label="drain_over")
        go((d_x, d_y, d_top + 0.07), qd, label="drain_lower")
        open_gripper()
        GRIP["cmd"] = 1.0
        hold(10)
        go((d_x, d_y, d_top + 0.2), qd, label="drain_retreat")

    report["ticks"] = TICKS["n"]
    report["done"] = FLAGS["done"]


try:
    main()
except Exception as exc:
    P("EXC", exc)
    report["error"] = str(exc)
report["ticks"] = TICKS["n"]
report["done"] = FLAGS["done"]
report["log"] = LOG
result = report

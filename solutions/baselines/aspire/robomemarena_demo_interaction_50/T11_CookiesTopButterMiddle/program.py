# v10: v09 + wrist-camera offset measured at runtime (was a constant) and logging-only estimates
# of the drawer facing direction (handle PCA, cabinet->handle vector).
import math

LOG = []
report = {"log": LOG}
COUNT = {"steps": 0}


def note(*parts):
    LOG.append(" ".join(str(p) for p in parts))


def q(vals, fr):
    s = sorted(float(v) for v in vals)
    if not s:
        return None
    return s[int((len(s) - 1) * fr)]


def r3(v):
    return [round(float(x), 4) for x in v]


def cloud_stats(pc):
    pts = pc.points
    n = len(pts)
    if n == 0:
        return {"n": 0}
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    zs = [p[2] for p in pts]
    return {
        "n": n,
        "med": r3((q(xs, 0.5), q(ys, 0.5), q(zs, 0.5))),
        "lo": r3((q(xs, 0.05), q(ys, 0.05), q(zs, 0.05))),
        "hi": r3((q(xs, 0.95), q(ys, 0.95), q(zs, 0.95))),
    }


def principal_yaw(pc):
    return principal_yaw_pts(pc.points)


def principal_yaw_pts(pts):
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    sxx = sum((p[0] - mx) ** 2 for p in pts) / n
    syy = sum((p[1] - my) ** 2 for p in pts) / n
    sxy = sum((p[0] - mx) * (p[1] - my) for p in pts) / n
    return 0.5 * math.atan2(2 * sxy, sxx - syy), sxx, syy


def candidates(cam, prompt, k=6):
    seg = segment_text(cam, prompt)
    rows = []
    if not seg.ok:
        return rows
    for c in seg.segmentations[:k]:
        row = {"score": round(float(c.score), 3), "box": [int(v) for v in c.box_xyxy]}
        try:
            pc = mask_to_point_cloud(c, cam, target_frame=BASE)
            if len(pc.points) >= 5:
                row["cloud"] = cloud_stats(pc)
                row["pc"] = pc
        except Exception as e:
            row["err"] = str(e)[:100]
        rows.append(row)
    return rows


def strip(rows):
    return [{k: v for k, v in r.items() if k != "pc"} for r in rows]


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2)


def down_quat(yaw):
    return quat_mul((math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)), (0.0, 1.0, 0.0, 0.0))


SIDE_Q = (math.cos(-math.pi / 4), math.sin(-math.pi / 4), 0.0, 0.0)


def quat_err(a, b):
    d = abs(sum(a[i] * b[i] for i in range(4)))
    d = min(1.0, d)
    return 2.0 * math.acos(d)


def eef():
    return get_robot_state().end_effector_poses["primary"]


EMB = get_robot_state().embodiment
BASE = get_robot_state().base_frame
HOME_J = [float(v) for v in get_robot_state().joint_positions["primary"]]


def make_action(joints, grip):
    try:
        cmd = ArmCommand("joint_position", joints, gripper_position=grip, embodiment=EMB)
    except TypeError:
        cmd = ArmCommand("joint_position", joints, gripper_position=grip)
    return RobotAction(arms={"primary": cmd})


PANDA_LIMITS = [(-2.8973, 2.8973), (-1.7628, 1.7628), (-2.8973, 2.8973), (-3.0718, -0.0698),
                (-2.8973, 2.8973), (-0.0175, 3.7525), (-2.8973, 2.8973)]


def margin(joints):
    return min(min(j - lo, hi - j) for j, (lo, hi) in zip([float(v) for v in joints], PANDA_LIMITS))


def solve(pos, quat):
    pose = Pose(tuple(float(v) for v in pos), tuple(quat), BASE)
    cur = get_robot_state().joint_positions["primary"]
    for seed in (cur, HOME_J):
        ik = solve_ik(pose, seed_joints=seed)
        if ik.ok:
            return ik
    return None


def servo_one(pos, quat, grip, label, max_steps=90, tol=0.004, rtol=0.04, zfloor=None, quiet=False):
    pos = [float(v) for v in pos]
    ik = solve(pos, quat)
    while ik is None and zfloor is not None and pos[2] - 0.03 >= zfloor:
        pos[2] -= 0.03
        ik = solve(pos, quat)
    if ik is None:
        note("servo", label, "IK FAILED", r3(pos))
        return False, pos
    target = [float(v) for v in ik.joint_positions]
    action = make_action(target, grip)
    used = 0
    err = 1.0
    rerr = 1.0
    for i in range(max_steps):
        sr = step(action)
        used += 1
        try:
            e = sr.observation.robot_state.end_effector_poses["primary"]
        except Exception:
            e = eef()
        err = math.sqrt(sum((float(e.position[j]) - float(pos[j])) ** 2 for j in range(3)))
        rerr = quat_err([float(v) for v in e.quaternion_wxyz], quat)
        if err < tol and rerr < rtol:
            break
        try:
            if sr.terminated or sr.truncated:
                note("terminated during", label)
                break
        except Exception:
            pass
    COUNT["steps"] += used
    if quiet:
        return err < 0.03, pos
    jn = get_robot_state().joint_positions["primary"]
    jm = margin(jn)
    note("servo", label, "steps", used, "err %.4f rerr %.3f margin %.2f j4 %.2f" % (err, rerr, jm, float(jn[3])), "tgt", r3(pos))
    return err < 0.02, pos


SEG_LEN = 0.05
SEG_ROT = 0.35


def nlerp(a, b, t):
    d = sum(a[i] * b[i] for i in range(4))
    bb = b if d >= 0 else [-v for v in b]
    v = [a[i] * (1 - t) + bb[i] * t for i in range(4)]
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v]


def servo(pos, quat, grip, label, max_steps=90, tol=0.004, rtol=0.04, zfloor=None):
    e = eef()
    p0 = [float(v) for v in e.position]
    q0 = [float(v) for v in e.quaternion_wxyz]
    dist = math.sqrt(sum((float(pos[j]) - p0[j]) ** 2 for j in range(3)))
    rot = quat_err(q0, quat)
    n = int(max(dist / SEG_LEN, rot / SEG_ROT))
    for k in range(1, n + 1):
        t = k / float(n + 1)
        wp = [p0[j] + (float(pos[j]) - p0[j]) * t for j in range(3)]
        servo_one(wp, nlerp(q0, list(quat), t), grip, label + "_seg", max_steps=25, tol=0.015, rtol=0.12, quiet=True)
    return servo_one(pos, quat, grip, label, max_steps=max_steps, tol=tol, rtol=rtol, zfloor=zfloor)


def pick_place_yaw(pos, options):
    best = None
    for y in options:
        ik = solve(pos, down_quat(y))
        if ik is None:
            note("place yaw", round(y, 3), "no IK")
            continue
        m = margin(ik.joint_positions)
        note("place yaw", round(y, 3), "margin %.3f" % m)
        if best is None or m > best[1]:
            best = (y, m)
    return best[0] if best is not None else options[0]


def match(objs, rows, key):
    for r in rows:
        if "cloud" not in r:
            continue
        m = r["cloud"]["med"]
        best = None
        bd = 0.05
        for o in objs:
            d = math.hypot(o["cloud"]["med"][0] - m[0], o["cloud"]["med"][1] - m[1])
            if d < bd:
                bd = d
                best = o
        if best is not None:
            best["sc"][key] = max(best["sc"].get(key, 0.0), r["score"])


def grasp_yaw(obj):
    yaw, sxx, syy = principal_yaw(obj["pc"])
    while yaw > math.pi / 2:
        yaw -= math.pi
    while yaw < -math.pi / 2:
        yaw += math.pi
    return yaw


def tilted(q, x, y, alpha):
    # pitch the hand so its wrist leans back toward the robot base by alpha
    phi = math.atan2(y, x)
    a = -alpha
    qt = (math.cos(a / 2), -math.sin(phi) * math.sin(a / 2), math.cos(phi) * math.sin(a / 2), 0.0)
    return quat_mul(qt, q)


REACH_FREE = 0.68
REACH_MAX = 0.80
TILT_MAX = 0.25


def grasp_and_lift(obj, label):
    st = obj["cloud"]
    cx, cy = st["med"][0], st["med"][1]
    top = st["hi"][2]
    yaw = grasp_yaw(obj)
    # long-axis extent of the box
    pts = obj["pc"].points
    ux, uy = math.cos(yaw), math.sin(yaw)
    proj = [float(p[0]) * ux + float(p[1]) * uy for p in pts]
    long_ext = q(proj, 0.95) - q(proj, 0.05)
    r = math.hypot(cx, cy)
    shift = 0.0
    tilt = 0.0
    if r > REACH_FREE:
        frac = min(1.0, (r - REACH_FREE) / (REACH_MAX - REACH_FREE))
        shift = min(0.03, 0.3 * long_ext) * frac
        tilt = TILT_MAX * frac
        # shift along the long axis in the direction that reduces the radius
        sgn = -1.0 if (ux * cx + uy * cy) > 0 else 1.0
        cx += sgn * shift * ux
        cy += sgn * shift * uy
    qd = tilted(down_quat(yaw), cx, cy, tilt)
    report[label + "_grasp_info"] = {"c": r3((cx, cy, top)), "yaw": round(yaw, 3), "r": round(r, 3),
                                     "shift": round(shift, 3), "tilt": round(tilt, 3), "long": round(long_ext, 3)}
    servo((cx, cy, top + 0.10), qd, 1.0, label + "_above", tol=0.006)
    servo((cx, cy, top + 0.05), qd, 1.0, label + "_pre")
    servo((cx, cy, top - 0.015), qd, 1.0, label + "_grasp", tol=0.0045, max_steps=40)
    c = close_gripper()
    COUNT["steps"] += c.steps_executed
    g = get_robot_state().gripper_positions["primary"]
    note("close", label, c.ok, c.steps_executed, "grip", round(float(g), 3))
    report[label + "_grip"] = round(float(g), 3)
    servo((cx, cy, top + 0.10), qd, 0.0, label + "_lift", tol=0.006)
    return yaw, cx, cy


def place_yaw_for(yaw, release_pos):
    a = yaw + math.pi / 2
    opts = []
    for k in (-1, 0, 1):
        v = a + k * math.pi
        if -math.pi * 0.75 <= v <= math.pi * 0.75:
            opts.append(v)
    return pick_place_yaw(release_pos, opts)


def deliver(obj, label, dx, place_y, release_z, transit_z, hub_x):
    yaw, cx, cy = grasp_and_lift(obj, label)
    qp = down_quat(yaw)
    servo((hub_x, cy, transit_z), qp, 0.0, label + "_in", max_steps=60, tol=0.012, rtol=0.08)
    servo((hub_x, 0.5 * (cy + place_y), transit_z), qp, 0.0, label + "_hub", max_steps=60, tol=0.012, rtol=0.08)
    servo((dx, place_y, transit_z), qp, 0.0, label + "_over", max_steps=80, tol=0.008)
    servo((dx, place_y, release_z), qp, 0.0, label + "_lower", tol=0.006, max_steps=50)
    o = open_gripper()
    COUNT["steps"] += o.steps_executed
    servo((dx, place_y, transit_z), qp, 1.0, label + "_rise", tol=0.01)
    servo((hub_x, place_y - 0.05, transit_z), qp, 1.0, label + "_retreat_in", tol=0.012, rtol=0.08)


def open_drawer(h, label, pull=0.235):
    hx, hy, hz = h["med"]
    servo((hx, hy - 0.08, hz), SIDE_Q, 1.0, label + "_pre")
    servo((hx, hy + 0.005, hz), SIDE_Q, 1.0, label + "_at", tol=0.003)
    c = close_gripper()
    COUNT["steps"] += c.steps_executed
    note("close", label, c.ok, c.steps_executed, "grip", round(float(get_robot_state().gripper_positions["primary"]), 3))
    y = hy + 0.005
    nseg = 3
    for i in range(nseg):
        y = hy + 0.005 - pull * (i + 1) / nseg
        servo((hx, y, hz), SIDE_Q, 0.0, label + "_pull%d" % i, max_steps=60)
    pulled = r3(eef().position)
    o = open_gripper()
    COUNT["steps"] += o.steps_executed
    servo((hx, pulled[1] - 0.07, hz), SIDE_Q, 1.0, label + "_retreat")
    return pulled


def main():
    probe = {}
    report["probe"] = probe
    handles = candidates("agentview", "drawer handle")
    probe["av_handle"] = strip(handles)
    good = [h for h in handles if h["score"] > 0.3 and "cloud" in h]
    good.sort(key=lambda h: -h["cloud"]["med"][2])
    if len(good) < 2:
        raise ValueError("fewer than two drawer handles found")
    top = good[0]["cloud"]
    mid = good[1]["cloud"]
    # drawer facing estimates (logged only in this version)
    try:
        ang, sxx, syy = principal_yaw_pts(list(good[0]["pc"].points) + list(good[1]["pc"].points))
        fx, fy = -math.sin(ang), math.cos(ang)
        hcx = 0.5 * (top["med"][0] + mid["med"][0])
        hcy = 0.5 * (top["med"][1] + mid["med"][1])
        if fx * (-hcx) + fy * (-hcy) < 0:
            fx, fy = -fx, -fy
        report["facing_pca"] = {"angle": round(math.atan2(fy, fx), 3), "sxx": round(sxx, 6), "syy": round(syy, 6)}
        cab = [r for r in candidates("agentview", "dark wooden cabinet", k=2) if "cloud" in r]
        if cab:
            cm = cab[0]["cloud"]["med"]
            report["facing_cab"] = round(math.atan2(hcy - cm[1], hcx - cm[0]), 3)
    except Exception as exc:
        report["facing_err"] = str(exc)[:200]
    report["top_handle"] = top
    report["mid_handle"] = mid
    safe_z = top["med"][2] + 0.16

    av_boxes = [r for r in candidates("agentview", "box", k=8) if r["score"] > 0.15 and "cloud" in r]
    table = [b for b in av_boxes if b["cloud"]["med"][1] < top["med"][1] - 0.15]
    if not table:
        raise ValueError("no table objects")
    ox = sum(b["cloud"]["med"][0] for b in table) / len(table)
    oy = sum(b["cloud"]["med"][1] for b in table) / len(table)
    oz = min(b["cloud"]["lo"][2] for b in table)
    servo((ox - 0.06, oy, oz + 0.38), down_quat(0.0), 1.0, "observe", max_steps=80, tol=0.01, rtol=0.08)

    try:
        cam_p = get_observation(["wrist"]).cameras["wrist"].camera_pose.position
        e_p = eef().position
        cam_dx, cam_dy = float(cam_p[0]) - float(e_p[0]), float(cam_p[1]) - float(e_p[1])
    except Exception as exc:
        report["cam_err"] = str(exc)[:200]
        cam_dx, cam_dy = 0.0, 0.0
    report["cam_offset"] = [round(cam_dx, 4), round(cam_dy, 4)]
    objs = [r for r in candidates("wrist", "box", k=8) if r["score"] > 0.3 and "cloud" in r and r["cloud"]["n"] >= 30]
    for o in objs:
        o["sc"] = {}
    rows = candidates("wrist", "cookies")
    match(objs, rows, "w:c")
    rows = candidates("agentview", "cookies")
    match(objs, rows, "a:c")
    if len(objs) < 2:
        raise ValueError("fewer than two table objects in wrist view")

    cands = [o for o in objs if o["cloud"]["n"] < 2000]
    for o in cands:
        m = o["cloud"]["med"]
        servo((m[0] - cam_dx, m[1] - cam_dy, o["cloud"]["hi"][2] + 0.13), down_quat(0.0), 1.0, "hover", max_steps=70, tol=0.008, rtol=0.06)
        for key, p in (("close:c", "cookies"), ("close:b", "butter box")):
            rows = candidates("wrist", p, k=4)
            near = [r for r in rows if "cloud" in r and math.hypot(r["cloud"]["med"][0] - m[0], r["cloud"]["med"][1] - m[1]) < 0.035]
            o["sc"][key] = max([r["score"] for r in near] + [0.0])
    probe["objects"] = [{"med": o["cloud"]["med"], "lo": o["cloud"]["lo"], "hi": o["cloud"]["hi"], "n": o["cloud"]["n"],
                         "box": o["box"], "sc": o["sc"]} for o in objs]
    if len(cands) < 2:
        raise ValueError("fewer than two candidate items")

    def score_c(o):
        return o["sc"].get("close:c", 0.0) + o["sc"].get("w:c", 0.0) + o["sc"].get("a:c", 0.0)

    item_c = max(cands, key=score_c)
    rest = [o for o in cands if o is not item_c]

    def score_b(o):
        return o["sc"].get("close:b", 0.0)

    item_b = max(rest, key=score_b)
    report["item_c"] = item_c["cloud"]
    report["item_b"] = item_b["cloud"]

    # ---- stage 1: open top drawer ----
    open_gripper()
    hx, hy, hz = top["med"]
    mx, my, mz = mid["med"]
    transit_z = hz + 0.10
    servo((hx, hy - 0.15, hz + 0.06), SIDE_Q, 1.0, "top_stage", max_steps=100, tol=0.01, rtol=0.08)
    pulled_top = open_drawer(top, "top")
    report["pulled_top"] = pulled_top
    report["steps_after_top_open"] = COUNT["steps"]

    # ---- stage 2: first item into top drawer ----
    hub_x = hx - 0.15
    cyaw = grasp_yaw(item_c)
    servo((hub_x, pulled_top[1] - 0.10, transit_z), down_quat(cyaw), 1.0, "c_hub0", max_steps=100, tol=0.012, rtol=0.08)
    deliver(item_c, "c", hx, pulled_top[1] + 0.09, hz + 0.05, transit_z, hub_x)
    report["steps_after_c"] = COUNT["steps"]

    # ---- stage 3: close top drawer ----
    servo((hub_x, pulled_top[1] - 0.10, hz + 0.04), SIDE_Q, 1.0, "close_hub", max_steps=100, tol=0.012, rtol=0.08)
    servo((hx, pulled_top[1] - 0.06, hz), SIDE_Q, 1.0, "close_pre")
    servo((hx, pulled_top[1] + 0.005, hz), SIDE_Q, 1.0, "close_at", tol=0.003)
    c = close_gripper()
    COUNT["steps"] += c.steps_executed
    for i in range(3):
        y = pulled_top[1] + 0.005 + (hy + 0.015 - pulled_top[1]) * (i + 1) / 3.0
        servo((hx, y, hz), SIDE_Q, 0.0, "push%d" % i, max_steps=60 if i < 2 else 30)
    report["after_push"] = r3(eef().position)
    o = open_gripper()
    COUNT["steps"] += o.steps_executed
    servo((hx, hy - 0.08, hz), SIDE_Q, 1.0, "push_retreat")
    report["steps_after_close"] = COUNT["steps"]

    # ---- stage 4: open middle drawer ----
    servo((mx, my - 0.08, mz), SIDE_Q, 1.0, "mid_stage")
    pulled_mid = open_drawer(mid, "mid")
    report["pulled_mid"] = pulled_mid
    report["steps_after_mid_open"] = COUNT["steps"]

    # ---- stage 5: second item into middle drawer ----
    byaw = grasp_yaw(item_b)
    servo((hub_x, pulled_mid[1] - 0.10, transit_z), down_quat(byaw), 1.0, "b_hub0", max_steps=100, tol=0.012, rtol=0.08)
    deliver(item_b, "b", mx, pulled_mid[1] + 0.09, mz + 0.05, transit_z, hub_x)
    report["steps_total"] = COUNT["steps"]


try:
    main()
except Exception as exc:
    report["error"] = str(exc)[:500]
report["steps_counted"] = COUNT["steps"]
result = report

# v04: heights from handle top; v03: higher insertion; v01 base: open microwave door via handle, insert cookies, then chocolate, sideways.
import math

log = []
report = {"log": log}


def note(*parts):
    text = " ".join(str(p) for p in parts)
    log.append(text)
    print(text)


ctx = get_task_context()
report["language"] = ctx.language
state0 = get_robot_state()
BASE = state0.base_frame
note("eef0", [round(float(v), 3) for v in state0.end_effector_poses["primary"].position])


def quant(vals, fr):
    s = sorted(float(v) for v in vals)
    return s[int((len(s) - 1) * fr)]


def cloud_stats(points):
    xs = [float(p[0]) for p in points]
    ys = [float(p[1]) for p in points]
    zs = [float(p[2]) for p in points]
    return {
        "n": len(xs),
        "c": (quant(xs, 0.5), quant(ys, 0.5), quant(zs, 0.5)),
        "lo": (quant(xs, 0.05), quant(ys, 0.05), quant(zs, 0.05)),
        "hi": (quant(xs, 0.95), quant(ys, 0.95), quant(zs, 0.95)),
    }


def r3(v):
    return [round(float(x), 3) for x in v]


def mat_to_quat(m):
    # m[row][col], returns wxyz
    tr = m[0][0] + m[1][1] + m[2][2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        w = 0.25 * s
        x = (m[2][1] - m[1][2]) / s
        y = (m[0][2] - m[2][0]) / s
        z = (m[1][0] - m[0][1]) / s
    elif m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        s = math.sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2
        w = (m[2][1] - m[1][2]) / s
        x = 0.25 * s
        y = (m[0][1] + m[1][0]) / s
        z = (m[0][2] + m[2][0]) / s
    elif m[1][1] > m[2][2]:
        s = math.sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2
        w = (m[0][2] - m[2][0]) / s
        x = (m[0][1] + m[1][0]) / s
        y = 0.25 * s
        z = (m[1][2] + m[2][1]) / s
    else:
        s = math.sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2
        w = (m[1][0] - m[0][1]) / s
        x = (m[0][2] + m[2][0]) / s
        y = (m[1][2] + m[2][1]) / s
        z = 0.25 * s
    if w < 0:
        w, x, y, z = -w, -x, -y, -z
    return (w, x, y, z)


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def side_quat(u):
    # tool z axis = u (horizontal approach), tool x axis = down, y = z cross x
    xe = (0.0, 0.0, -1.0)
    ze = (u[0], u[1], 0.0)
    ye = cross(ze, xe)
    m = [[xe[0], ye[0], ze[0]], [xe[1], ye[1], ze[1]], [xe[2], ye[2], ze[2]]]
    return mat_to_quat(m)


TOP_DOWN = (0.0, 1.0, 0.0, 0.0)
EMB = state0.embodiment
Q0 = [float(v) for v in state0.joint_positions["primary"]]
SEEDS = {"last": None}
GRIP = {"cmd": 1.0}
STEPS = {"n": 0}


def quat_angle(a, b):
    d = abs(sum(float(a[i]) * float(b[i]) for i in range(4)))
    d = min(1.0, d)
    return 2.0 * math.acos(d)


def solve(p, q):
    target = Pose(tuple(float(v) for v in p), q, BASE)
    seeds = []
    if SEEDS["last"] is not None:
        seeds.append(SEEDS["last"])
    seeds.append([float(v) for v in get_robot_state().joint_positions["primary"]])
    seeds.append(Q0)
    for sd in seeds:
        try:
            ik = solve_ik(target, seed_joints=sd)
        except Exception as exc:
            note("ik exc", exc)
            continue
        if ik.ok:
            sol = [float(v) for v in ik.joint_positions]
            SEEDS["last"] = sol
            return sol
    return None


def servo(p, q, label="", max_steps=120, pos_tol=0.006, rot_tol=0.04, stall=20):
    sol = solve(p, q)
    if sol is None:
        note("servo", label, "IK FAILED", r3(p))
        return False
    best = 1e9
    best_i = 0
    i = 0
    perr = 1e9
    rerr = 1e9
    while i < max_steps:
        step(RobotAction(arms={"primary": ArmCommand("joint_position", sol, gripper_position=GRIP["cmd"], embodiment=EMB)}))
        i += 1
        st = get_robot_state()
        e = st.end_effector_poses["primary"]
        perr = math.sqrt(sum((float(e.position[k]) - p[k]) ** 2 for k in range(3)))
        rerr = quat_angle(e.quaternion_wxyz, q)
        if perr < pos_tol and rerr < rot_tol:
            break
        score = perr + 0.1 * rerr
        if score < best - 0.001:
            best = score
            best_i = i
        elif i - best_i > stall:
            break
    STEPS["n"] += i
    note("servo", label, "tgt", r3(p), "steps", i, "perr", round(perr, 4), "rerr", round(rerr, 3), "total", STEPS["n"])
    return perr < 3 * pos_tol + 0.01


def path(p0, p1, q, seg=0.04, label="", **kw):
    d = math.sqrt(sum((p1[i] - p0[i]) ** 2 for i in range(3)))
    n = max(1, int(math.ceil(d / seg)))
    ok = True
    for k in range(1, n + 1):
        t = k / n
        pt = [p0[i] + (p1[i] - p0[i]) * t for i in range(3)]
        ok = servo(pt, q, label=label + str(k), **kw) and ok
    return ok


def grip_open():
    GRIP["cmd"] = 1.0
    r = open_gripper()
    STEPS["n"] += r.steps_executed


def grip_close():
    GRIP["cmd"] = 0.0
    r = close_gripper()
    STEPS["n"] += r.steps_executed
    g = float(get_robot_state().gripper_positions["primary"])
    note("close: status", r.ok, "width", round(g, 3))
    return g


def cur_pos():
    return [float(v) for v in get_robot_state().end_effector_poses["primary"].position]


def main():
    # ---------------- Perception at home ----------------
    handle = None
    for prompt in ("microwave door handle", "handle"):
        seg = segment_text("agentview", prompt)
        if seg.ok and len(seg.segmentations) > 0:
            best = seg.segmentations[0]
            pc = mask_to_point_cloud(best, "agentview", target_frame=BASE)
            if len(pc.points) >= 10:
                handle = cloud_stats(pc.points)
                note("handle", prompt, "score", round(float(best.score), 3), "c", r3(handle["c"]), "lo", r3(handle["lo"]), "hi", r3(handle["hi"]), "n", handle["n"])
                break
    if handle is None:
        raise ValueError("handle not found")

    mw = None
    seg = segment_text("agentview", "microwave")
    if seg.ok and len(seg.segmentations) > 0:
        pc = mask_to_point_cloud(seg.segmentations[0], "agentview", target_frame=BASE)
        if len(pc.points) >= 50:
            mw = cloud_stats(pc.points)
            note("microwave c", r3(mw["c"]), "lo", r3(mw["lo"]), "hi", r3(mw["hi"]), "n", mw["n"])
    if mw is None:
        raise ValueError("microwave not found")

    # approach direction u: from handle toward microwave body, snapped to dominant horizontal axis
    mw_mid = [(mw["lo"][i] + mw["hi"][i]) / 2.0 for i in range(3)]
    note("mw_mid", r3(mw_mid))
    dx = mw_mid[0] - handle["c"][0]
    dy = mw_mid[1] - handle["c"][1]
    if abs(dx) > abs(dy):
        u = (1.0 if dx > 0 else -1.0, 0.0)
    else:
        u = (0.0, 1.0 if dy > 0 else -1.0)
    # v: horizontal perpendicular pointing from microwave center toward the handle side
    v = (-u[1], u[0])
    if v[0] * (-dx) + v[1] * (-dy) < 0:
        v = (-v[0], -v[1])
    note("u", u, "v", v)
    Q_SIDE = side_quat(u)
    note("Q_SIDE", r3(Q_SIDE))


    def rel(origin, du, dv, z):
        return (origin[0] + du * u[0] + dv * v[0], origin[1] + du * u[1] + dv * v[1], z)


    # boxes: candidates from several prompts, dedupe, filter by size, choose by brightness
    cands = []
    for prompt in ("small box", "box", "chocolate bar"):
        seg = segment_text("agentview", prompt)
        if not seg.ok:
            continue
        for c in seg.segmentations[:6]:
            try:
                pc = mask_to_point_cloud(c, "agentview", target_frame=BASE)
            except Exception:
                continue
            if len(pc.points) < 8:
                continue
            st = cloud_stats(pc.points)
            ext = [st["hi"][i] - st["lo"][i] for i in range(3)]
            if ext[0] > 0.10 or ext[1] > 0.10:
                continue
            # skip if near the microwave footprint
            if mw["lo"][0] - 0.02 < st["c"][0] < mw["hi"][0] + 0.02 and mw["lo"][1] - 0.02 < st["c"][1] < mw["hi"][1] + 0.02:
                continue
            dup = False
            for o in cands:
                if abs(o["c"][0] - st["c"][0]) < 0.025 and abs(o["c"][1] - st["c"][1]) < 0.025:
                    dup = True
            if dup:
                continue
            bright = None
            try:
                cols = pc.colors
                br = [float(col[0]) + float(col[1]) + float(col[2]) for col in cols]
                bright = quant(br, 0.5)
            except Exception as exc:
                note("colors err", exc)
            st["bright"] = bright
            st["prompt"] = prompt
            cands.append(st)
            note("cand", prompt, "c", r3(st["c"]), "ext", r3(ext), "n", st["n"], "bright", bright)

    if len(cands) < 2:
        raise ValueError("fewer than two box candidates")
    def brightness(s):
        return s["bright"] if s["bright"] is not None else 0.0


    cookies = cands[0]
    for s in cands:
        if brightness(s) > brightness(cookies):
            cookies = s
    chocolate = None
    for s in cands:
        if s is cookies:
            continue
        if chocolate is None or brightness(s) < brightness(chocolate):
            chocolate = s
    note("cookies", r3(cookies["c"]), "chocolate", r3(chocolate["c"]))
    report["cookies_initial"] = r3(cookies["c"])
    report["chocolate_initial"] = r3(chocolate["c"])

    hc = handle["c"]
    # the bar's top (upper quantile) is stable across views; its median is not
    htop = handle["hi"][2]
    hz = htop - 0.06
    report["handle_top"] = round(htop, 3)

    # ---------------- Open door ----------------
    grip_open()
    servo(rel(hc, -0.17, 0.0, hz), Q_SIDE, label="door_pre", max_steps=150)
    servo(rel(hc, -0.06, 0.0, hz), Q_SIDE, label="door_near")
    servo(rel(hc, 0.005, 0.0, hz), Q_SIDE, label="door_grasp", pos_tol=0.005)
    grip_close()
    # arc: quarter circle radius R (pull back along -u while sweeping -v), then straight along -v
    R = 0.18
    for k in range(1, 7):
        th = (math.pi / 2) * k / 6
        du = -R * math.sin(th)
        dv = -R + R * math.cos(th)
        servo(rel(hc, du, dv, hz), Q_SIDE, label="arc%d" % k, max_steps=60, pos_tol=0.01, rot_tol=0.08)
    path(rel(hc, -R, -R, hz), rel(hc, -R, -0.40, hz), Q_SIDE, seg=0.05, label="sweep", max_steps=60, pos_tol=0.01, rot_tol=0.08)
    grip_open()
    p = cur_pos()
    # back off from the door (against approach dir) and lift a little; tolerate unreachable variants
    if not servo((p[0] - 0.05 * u[0], p[1] - 0.05 * u[1], p[2] + 0.02), Q_SIDE, label="door_back", pos_tol=0.015, max_steps=60):
        servo((p[0] - 0.05 * u[0], p[1] - 0.05 * u[1], p[2]), Q_SIDE, label="door_back2", pos_tol=0.015, max_steps=60)
    report["steps_after_door"] = STEPS["n"]


    # ---------------- Pick & insert ----------------
    INS_Z = htop - 0.025
    DROP_Z = htop - 0.045


    def pick(obj, label):
        c = obj["c"]
        top = obj["hi"][2]
        gz = max(top - 0.03, obj["lo"][2] + 0.005)
        servo((c[0], c[1], top + 0.12), TOP_DOWN, label=label + "_above", max_steps=150, pos_tol=0.01)
        servo((c[0], c[1], gz + 0.04), TOP_DOWN, label=label + "_pre")
        servo((c[0], c[1], gz), TOP_DOWN, label=label + "_grasp", pos_tol=0.005)
        w = grip_close()
        servo((c[0], c[1], INS_Z), TOP_DOWN, label=label + "_lift", pos_tol=0.01)
        return w


    def insert(dv_off, depth, label):
        pre_top = rel(hc, -0.30, dv_off, INS_Z)
        servo(pre_top, TOP_DOWN, label=label + "_pre_top", pos_tol=0.01)
        servo(pre_top, Q_SIDE, label=label + "_rotate", pos_tol=0.01, max_steps=150)
        servo(rel(hc, -0.12, dv_off, INS_Z), Q_SIDE, label=label + "_front", pos_tol=0.01)
        path(rel(hc, -0.12, dv_off, INS_Z), rel(hc, depth, dv_off, INS_Z), Q_SIDE, seg=0.04, label=label + "_in", pos_tol=0.008)
        servo(rel(hc, depth + 0.02, dv_off, DROP_Z), Q_SIDE, label=label + "_settle", pos_tol=0.008, max_steps=40)
        grip_open()
        servo(rel(hc, depth + 0.02, dv_off, DROP_Z), Q_SIDE, label=label + "_hold", pos_tol=0.004, max_steps=8, stall=8)
        servo(rel(hc, -0.12, dv_off, INS_Z), Q_SIDE, label=label + "_out", pos_tol=0.015)
        servo(rel(hc, -0.12, dv_off, INS_Z + 0.10), Q_SIDE, label=label + "_outup", pos_tol=0.015)

    report["cookie_width"] = pick(cookies, "cookies")
    insert(-0.03, 0.04, "cookies")
    report["steps_after_cookies"] = STEPS["n"]
    report["choc_width"] = pick(chocolate, "chocolate")
    insert(-0.09, -0.01, "chocolate")
    report["steps_total"] = STEPS["n"]
    report["final_eef"] = r3(cur_pos())


try:
    main()
except Exception as exc:
    report["error"] = str(exc)
    note("ERROR", exc)
result = report

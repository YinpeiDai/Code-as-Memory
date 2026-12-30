import math

LOG = []
report = {"log": LOG}


def log(*parts):
    LOG.append(" ".join(str(p) for p in parts))


ctx = get_task_context()
report["language"] = ctx.language
state0 = get_robot_state()
base = state0.base_frame
EMB = state0.embodiment
home_pose = state0.end_effector_poses["primary"]
HOME_J = list(state0.joint_positions["primary"])


def quantile(values, frac):
    vals = sorted(float(v) for v in values)
    if not vals:
        return 0.0
    return vals[int((len(vals) - 1) * frac)]


def rnd(v):
    return [round(float(c), 3) for c in v]


def cloud_stats(pc):
    pts = pc.points
    xs = [float(p[0]) for p in pts]
    ys = [float(p[1]) for p in pts]
    zs = [float(p[2]) for p in pts]
    st = {
        "n": len(pts),
        "med": (quantile(xs, 0.5), quantile(ys, 0.5), quantile(zs, 0.5)),
        "lo": (quantile(xs, 0.05), quantile(ys, 0.05), quantile(zs, 0.05)),
        "hi": (quantile(xs, 0.95), quantile(ys, 0.95), quantile(zs, 0.95)),
        "xs": xs, "ys": ys, "zs": zs, "rgb": None,
    }
    try:
        cols = pc.colors
        if cols is not None and len(cols) == len(pts) and len(pts) > 0:
            r = sum(float(c[0]) for c in cols) / len(cols)
            g = sum(float(c[1]) for c in cols) / len(cols)
            b = sum(float(c[2]) for c in cols) / len(cols)
            st["rgb"] = (r, g, b)
    except Exception as exc:
        st["rgb"] = None
    return st


def candidates(camera, prompt, limit=6):
    out = []
    seg = segment_text(camera, prompt)
    if not seg.ok:
        log("SEGFAIL", camera, prompt)
        return out
    for cand in seg.segmentations[:limit]:
        try:
            pc = mask_to_point_cloud(cand, camera, target_frame=base)
        except Exception as exc:
            log("PCERR", prompt, exc)
            continue
        if len(pc.points) < 5:
            continue
        st = cloud_stats(pc)
        st["score"] = float(cand.score)
        st["box"] = [round(float(v), 1) for v in cand.box_xyxy] if cand.box_xyxy is not None else None
        st["prompt"] = prompt
        out.append(st)
        log("CAND", camera, prompt, "s=%.2f" % st["score"], "box", st["box"], "n", st["n"], "med", rnd(st["med"]),
            "lo", rnd(st["lo"]), "hi", rnd(st["hi"]), "rgb", st["rgb"] and rnd(st["rgb"]))
    return out


def pca_xy(xs, ys):
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    cxx = sum((x - mx) ** 2 for x in xs) / n
    cyy = sum((y - my) ** 2 for y in ys) / n
    cxy = sum((xs[i] - mx) * (ys[i] - my) for i in range(n)) / n
    ang = 0.5 * math.atan2(2 * cxy, cxx - cyy)
    tr = cxx + cyy
    det = cxx * cyy - cxy * cxy
    disc = math.sqrt(max(tr * tr / 4 - det, 0.0))
    return ang, tr / 2 + disc, tr / 2 - disc


def mat_to_quat(m):
    tr = m[0][0] + m[1][1] + m[2][2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        return (0.25 * s, (m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s)
    if m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        s = math.sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2
        return ((m[2][1] - m[1][2]) / s, 0.25 * s, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s)
    if m[1][1] > m[2][2]:
        s = math.sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2
        return ((m[0][2] - m[2][0]) / s, (m[0][1] + m[1][0]) / s, 0.25 * s, (m[1][2] + m[2][1]) / s)
    s = math.sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2
    return ((m[1][0] - m[0][1]) / s, (m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, 0.25 * s)


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def frame_quat(xg, yg, zg):
    return mat_to_quat([[xg[0], yg[0], zg[0]], [xg[1], yg[1], zg[1]], [xg[2], yg[2], zg[2]]])


def topdown_quat(yaw):
    xg = (math.cos(yaw), math.sin(yaw), 0.0)
    zg = (0.0, 0.0, -1.0)
    return frame_quat(xg, cross(zg, xg), zg)


def eef_pose():
    return get_robot_state().end_effector_poses["primary"]


def quat_angle(q1, q2):
    d = abs(sum(float(q1[i]) * float(q2[i]) for i in range(4)))
    d = min(1.0, d)
    return 2 * math.acos(d)


STEPS = [0]
LAST_GOOD = []
LAST_ERR = [0.0]
ENDED = [False]


def make_action(joints, grip):
    try:
        cmd = ArmCommand("joint_position", list(joints), gripper_position=grip, embodiment=EMB)
    except Exception:
        cmd = ArmCommand("joint_position", list(joints), gripper_position=grip)
    return RobotAction(arms={"primary": cmd})


def servo(pos, quat, grip, label="", tol=0.006, ang_tol=0.06, max_steps=150, stall=12):
    if ENDED[0]:
        return False
    target = Pose(tuple(float(c) for c in pos), tuple(quat), base)
    joints = None
    seeds = [list(get_robot_state().joint_positions["primary"]), HOME_J] + LAST_GOOD[-3:]
    for si in range(len(seeds)):
        ik = solve_ik(target, seed_joints=seeds[si])
        if ik.ok:
            joints = list(ik.joint_positions)
            if si > 0:
                log("IK seed", si, "used for", label)
            break
    if joints is None:
        log("IKFAIL", label, rnd(pos), str(ik.error)[:160])
        LAST_ERR[0] = -1.0
        return False
    LAST_GOOD.append(joints)
    best = 1e9
    since = 0
    n = 0
    err = 1e9
    aerr = 1e9
    while n < max_steps:
        sr = step(make_action(joints, grip))
        n += 1
        STEPS[0] += 1
        try:
            if sr.terminated or sr.truncated:
                ENDED[0] = True
                log("EPISODE ENDED during", label)
                break
        except Exception:
            pass
        ep = eef_pose()
        p = ep.position
        err = math.sqrt(sum((float(p[i]) - float(pos[i])) ** 2 for i in range(3)))
        aerr = quat_angle(ep.quaternion_wxyz, quat)
        if err < tol and aerr < ang_tol:
            break
        if err < best - 0.001:
            best = err
            since = 0
        else:
            since += 1
            if since >= stall:
                break
    LAST_ERR[0] = err
    log("SERVO", label, "target", rnd(pos), "steps", n, "err %.4f aerr %.3f" % (err, aerr), "eef", rnd(eef_pose().position), "total", STEPS[0])
    return err < max(tol * 2, 0.012)


def hold(grip, n, label=""):
    joints = list(get_robot_state().joint_positions["primary"])
    for k in range(n):
        if ENDED[0]:
            return
        step(make_action(joints, grip))
        STEPS[0] += 1
    log("HOLD", label, n, "grip", get_robot_state().gripper_positions["primary"])


def gripper(close):
    if close:
        r = close_gripper()
    else:
        r = open_gripper()
    try:
        STEPS[0] += int(r.steps_executed)
    except Exception:
        pass
    log("GRIPPER", "close" if close else "open", r.ok, r.status, "pos", get_robot_state().gripper_positions["primary"])
    return r


q_down = topdown_quat(0.0)


def solve_with_fallback(pos, quat, label):
    seeds = [list(get_robot_state().joint_positions["primary"]), HOME_J]
    for seed in seeds:
        ik = solve_ik(Pose(tuple(float(c) for c in pos), tuple(quat), base), seed_joints=seed)
        if ik.ok:
            return list(ik.joint_positions)
    return None


def servo_line(start, end, quat, grip, label, seg=0.01, per=2, settle=20):
    # slow straight-line motion through closely spaced IK waypoints
    dist = math.sqrt(sum((end[i] - start[i]) ** 2 for i in range(3)))
    n = max(1, int(dist / seg))
    seed = list(get_robot_state().joint_positions["primary"])
    for k in range(1, n + 1):
        if ENDED[0]:
            return
        t = k / float(n)
        p = tuple(start[i] + (end[i] - start[i]) * t for i in range(3))
        ik = solve_ik(Pose(p, tuple(quat), base), seed_joints=seed)
        if not ik.ok:
            log("LINE IKFAIL", label, rnd(p))
            continue
        seed = list(ik.joint_positions)
        for j in range(per):
            step(make_action(seed, grip))
            STEPS[0] += 1
    for j in range(settle):
        step(make_action(seed, grip))
        STEPS[0] += 1
        p = eef_pose().position
        if math.sqrt(sum((float(p[i]) - end[i]) ** 2 for i in range(3))) < 0.006:
            break
    log("LINE", label, "end", rnd(end), "eef", rnd(eef_pose().position), "total", STEPS[0])


def home(label, grip=None):
    for k in range(3):
        if ENDED[0]:
            return False
        r = go_home()
        try:
            STEPS[0] += int(r.steps_executed)
        except Exception:
            pass
        log("HOME", label, k, r.ok, r.status, "eef", rnd(eef_pose().position), "total", STEPS[0])
        if r.ok:
            return True
    return False


def servo_safe(pos, quat, grip, label, **kw):
    ok = servo(pos, quat, grip, label=label, **kw)
    if ok or ENDED[0]:
        return ok
    if LAST_ERR[0] > 0.04 and grip > 0.5:
        # stalled far from the goal (wrong IK branch / joint limit): reset the arm and retry once
        home(label + "-recover")
        ok = servo(pos, quat, grip, label=label + "-retry", **kw)
        if ok or ENDED[0]:
            return ok
    # retry at lower heights when IK fails high up
    for dz in (-0.05, -0.10):
        p2 = (pos[0], pos[1], pos[2] + dz)
        if servo(p2, quat, grip, label=label + "-lower", **kw):
            return True
    return False


def colour_feats(c):
    return c.get("feat")


def add_feats(c, pc):
    try:
        cols = pc.colors
        n = len(cols)
    except Exception:
        n = 0
    if n == 0:
        c["feat"] = None
        return
    dark = 0
    blue = 0
    red = 0
    for col in cols:
        r = float(col[0])
        g = float(col[1])
        b = float(col[2])
        if r <= 1.0 and g <= 1.0 and b <= 1.0:
            r, g, b = r * 255, g * 255, b * 255
        if max(r, g, b) < 90:
            dark += 1
        if b > r + 15 and b > g:
            blue += 1
        if r > 120 and g < 70 and b < 70:
            red += 1
    c["feat"] = (dark / float(n), blue / float(n), red / float(n))


def table_candidates(camera, prompts, table_z):
    pool = []
    for prompt in prompts:
        seg = segment_text(camera, prompt)
        if not seg.ok:
            continue
        for cand in seg.segmentations[:8]:
            try:
                pc = mask_to_point_cloud(cand, camera, target_frame=base)
            except Exception:
                continue
            if len(pc.points) < 15:
                continue
            st = cloud_stats(pc)
            st["score"] = float(cand.score)
            st["prompt"] = prompt
            span = max(st["hi"][0] - st["lo"][0], st["hi"][1] - st["lo"][1])
            if span > 0.15 or st["hi"][2] - table_z > 0.16 or st["med"][2] < table_z - 0.02:
                continue
            dup = None
            for q in pool:
                if (q["med"][0] - st["med"][0]) ** 2 + (q["med"][1] - st["med"][1]) ** 2 < 0.025 ** 2:
                    dup = q
            if dup is not None:
                dup["score"] = max(dup["score"], st["score"])
                continue
            add_feats(st, pc)
            pool.append(st)
    for c in pool:
        log("OBJ", camera, "med", rnd(c["med"]), "lo", rnd(c["lo"]), "hi", rnd(c["hi"]), "n", c["n"], "s=%.2f" % c["score"],
            "feat", c["feat"] and rnd(c["feat"]))
    return pool


def butter_score(c):
    f = c["feat"]
    if f is None:
        return -9.0
    return 3.0 * f[1] + f[2] - 0.5 * f[0]


def choc_score(c):
    f = c["feat"]
    if f is None:
        return -9.0
    return f[0] - 3.0 * f[2]


try:
    # ---------------- table and objects ----------------
    tabs = candidates("agentview", "table", limit=3)
    table_z = None
    if tabs:
        tb = max(tabs, key=lambda c: c["n"])
        table_z = tb["med"][2]
    coarse = []
    for c in candidates("agentview", "box"):
        if c["hi"][2] - c["lo"][2] < 0.15 and c["n"] >= 5:
            coarse.append(c)
    if table_z is None:
        table_z = quantile([c["lo"][2] for c in coarse], 0.5) - 0.03 if coarse else 0.0
    if coarse:
        sx = sum(c["med"][0] for c in coarse) / len(coarse)
        sy = sum(c["med"][1] for c in coarse) / len(coarse)
    else:
        sx, sy = home_pose.position[0], home_pose.position[1]
    log("TABLE z", round(table_z, 3), "coarse centre", round(sx, 3), round(sy, 3))
    survey = (sx - 0.05, sy, table_z + 0.48)
    servo_safe(survey, q_down, 1.0, "survey", tol=0.01)
    objs = table_candidates("wrist", ("box", "small box"), table_z)
    butter = max(objs, key=butter_score) if objs else None
    rest = [o for o in objs if o is not butter]
    choc = max(rest, key=choc_score) if rest else None
    log("SELECT butter", butter and rnd(butter["med"]), butter and butter_score(butter),
        "choc", choc and rnd(choc["med"]), choc and choc_score(choc))
    report["butter"] = butter and rnd(butter["med"])
    report["choc"] = choc and rnd(choc["med"])

    # ---------------- drawer handle ----------------
    cabs = candidates("agentview", "cabinet", limit=5)

    def find_handles(near=None):
        hs = candidates("agentview", "drawer handle", limit=8)
        hs = [h for h in hs if h["score"] > 0.3 and h["n"] >= 8]
        # keep handles lying on the cabinet nearest to the strongest handle
        if hs:
            top = max(hs, key=lambda h: h["score"])
            ref = near if near is not None else top["med"]
            cabl = None
            if cabs:
                cabl = min(cabs, key=lambda c: (c["med"][0] - ref[0]) ** 2 + (c["med"][1] - ref[1]) ** 2)
            keep = []
            for h in hs:
                if cabl is not None:
                    if h["med"][0] < cabl["lo"][0] - 0.06 or h["med"][0] > cabl["hi"][0] + 0.06:
                        continue
                    if h["med"][2] > cabl["hi"][2] + 0.03:
                        continue
                if near is None and math.sqrt((h["med"][0] - top["med"][0]) ** 2 + (h["med"][1] - top["med"][1]) ** 2) > 0.06:
                    continue
                keep.append(h)
            hs = keep
        uniq = []
        for h in sorted(hs, key=lambda h: -h["score"]):
            dup = False
            for u in uniq:
                if abs(h["med"][2] - u["med"][2]) < 0.035 and abs(h["med"][0] - u["med"][0]) < 0.06 and abs(h["med"][1] - u["med"][1]) < 0.06:
                    dup = True
            if not dup:
                uniq.append(h)
        uniq.sort(key=lambda h: h["med"][2])
        return uniq

    uniq = find_handles()
    if not uniq:
        raise ValueError("no drawer handles")
    log("HANDLES z", [round(u["med"][2], 3) for u in uniq])
    mid = uniq[len(uniq) // 2]
    hx, hy, hz = mid["med"]
    cab = None
    if cabs:
        cab = min(cabs, key=lambda c: (c["med"][0] - hx) ** 2 + (c["med"][1] - hy) ** 2)
    # drawer front face orientation: PCA of drawer-front points near the handle height
    fronts = candidates("agentview", "drawer front", limit=6)
    best_axis = None
    for f in fronts:
        pts = [(f["xs"][i], f["ys"][i]) for i in range(f["n"]) if abs(f["zs"][i] - hz) < 0.04]
        if len(pts) < 30:
            continue
        if min(abs(f["med"][0] - hx), 1.0) > 0.15 or abs(f["med"][1] - hy) > 0.1:
            continue
        ang, l1, l2 = pca_xy([p[0] for p in pts], [p[1] for p in pts])
        ratio = l1 / max(l2, 1e-9)
        log("FRONT cand med", rnd(f["med"]), "ang %.3f ratio %.1f n %d" % (ang, ratio, len(pts)))
        if ratio > 8 and (best_axis is None or ratio > best_axis[1]):
            best_axis = (ang, ratio)
    if best_axis is None:
        allx = []
        ally = []
        for h in uniq:
            mx = sum(h["xs"]) / len(h["xs"])
            my = sum(h["ys"]) / len(h["ys"])
            allx.extend([x - mx for x in h["xs"]])
            ally.extend([y - my for y in h["ys"]])
        ang, l1, l2 = pca_xy(allx, ally)
        best_axis = (ang, l1 / max(l2, 1e-9))
        log("FRONT fallback to handle bar axis")
    ang = best_axis[0]
    nx, ny = -math.sin(ang), math.cos(ang)
    if cab is not None and nx * (hx - cab["med"][0]) + ny * (hy - cab["med"][1]) < 0:
        nx, ny = -nx, -ny
    gx, gy = hx, hy
    log("HANDLE", rnd(mid["med"]), "normal", rnd((nx, ny)), "axis ratio %.1f" % best_axis[1])
    report["handle"] = rnd((gx, gy, hz))
    report["normal"] = rnd((nx, ny))
    zg = (-nx, -ny, 0.0)
    yg = (0.0, 0.0, -1.0)
    q_handle = frame_quat(cross(yg, zg), yg, zg)

    PULL = 0.22
    opened = False
    pulled = None
    for attempt in range(2):
        gripper(False)
        servo_safe((gx + nx * 0.12, gy + ny * 0.12, hz + 0.04), q_handle, 1.0, "pre-handle-high", tol=0.015)
        servo((gx + nx * 0.08, gy + ny * 0.08, hz), q_handle, 1.0, label="pre-handle", tol=0.008)
        servo((gx, gy, hz), q_handle, 1.0, label="handle", tol=0.005, stall=8)
        gripper(True)
        start = tuple(float(c) for c in eef_pose().position)
        servo_line(start, (start[0] + nx * PULL, start[1] + ny * PULL, start[2]), q_handle, 0.0, "pull", seg=0.01, per=3)
        pulled = tuple(float(c) for c in eef_pose().position)
        gripper(False)
        servo((pulled[0] + nx * 0.07, pulled[1] + ny * 0.07, pulled[2]), q_handle, 1.0, label="backoff", tol=0.015)
        p = eef_pose().position
        servo((p[0], p[1], p[2] + 0.12), q_handle, 1.0, label="rise", tol=0.02)
        # verify: re-detect the middle handle
        hs = find_handles(near=(hx, hy, hz))
        moved = None
        for h in hs:
            if abs(h["med"][2] - hz) < 0.03:
                d = (h["med"][0] - hx) * nx + (h["med"][1] - hy) * ny
                if moved is None or d > moved[0]:
                    moved = (d, h)
        log("VERIFY open", moved and round(moved[0], 3), "eef pull", round((pulled[0] - start[0]) * nx + (pulled[1] - start[1]) * ny, 3))
        if moved is not None and moved[0] > 0.12:
            opened = True
            break
        if moved is not None and moved[0] > 0.02:
            gx, gy = moved[1]["med"][0], moved[1]["med"][1]
    # drawer reference: the re-detected (pulled) middle handle; fallback: where the gripper released it
    if moved is not None and moved[0] > 0.05:
        hpx, hpy, hpz = moved[1]["med"][0], moved[1]["med"][1], hz
        IN_B, IN_C = 0.07, 0.12
        ref_src = "redetected"
    else:
        hpx, hpy, hpz = pulled[0], pulled[1], pulled[2]
        IN_B, IN_C = 0.15, 0.20
        ref_src = "eef"
    report["ref_src"] = ref_src
    log("DRAWER REF", ref_src, rnd((hpx, hpy, hpz)))
    report["opened"] = opened
    report["pulled_handle"] = rnd((hpx, hpy, hpz))
    transit_z = max(hpz, table_z) + 0.17

    def pick_and_drop(obj, inward, name, scorer, drop_dz):
        if obj is None:
            log("SKIP", name)
            return False
        ox, oy, oz = obj["med"]
        servo_safe((ox, oy, transit_z), q_down, 1.0, name + "-above", tol=0.02)
        servo_safe((ox, oy, obj["hi"][2] + 0.20), q_down, 1.0, name + "-look", tol=0.012)
        near = [c for c in table_candidates("wrist", ("box",), table_z)
                if (c["med"][0] - ox) ** 2 + (c["med"][1] - oy) ** 2 < 0.05 ** 2]
        best = obj
        if near:
            best = min(near, key=lambda c: (c["med"][0] - ox) ** 2 + (c["med"][1] - oy) ** 2)
        ox, oy, oz = best["med"]
        ztop = best["hi"][2]
        ang, l1, l2 = pca_xy(best["xs"], best["ys"])
        yaw = ang
        while yaw > math.pi / 2:
            yaw -= math.pi
        while yaw < -math.pi / 2:
            yaw += math.pi
        log(name, "refined", rnd(best["med"]), "ztop", round(ztop, 3), "yaw %.2f l1 %.5f l2 %.5f" % (yaw, l1, l2))
        q = topdown_quat(yaw)
        gz = max(table_z + 0.003, ztop - 0.012)
        held = False
        for attempt in range(2):
            gripper(False)
            servo((ox, oy, gz + 0.10), q, 1.0, label=name + "-pregrasp", tol=0.008)
            servo((ox, oy, gz), q, 1.0, label=name + "-grasp", tol=0.005, stall=8)
            gripper(True)
            hold(0.0, 3, name + "-squeeze")
            servo((ox, oy, gz + 0.10), q, 0.0, label=name + "-lift", tol=0.015)
            gp = get_robot_state().gripper_positions["primary"]
            log(name, "grip after lift", gp)
            if gp > 0.08:
                held = True
                break
            gz = max(table_z + 0.001, gz - 0.006)
        servo_safe((ox, oy, transit_z), q, 0.0, name + "-lift2", tol=0.02)
        dx, dy = hpx - nx * inward, hpy - ny * inward
        servo_safe((dx, dy, transit_z), q_down, 0.0, name + "-transit", tol=0.015, max_steps=200)
        servo((dx, dy, hpz + drop_dz), q_down, 0.0, label=name + "-drop", tol=0.01)
        log(name, "grip before release", get_robot_state().gripper_positions["primary"])
        gripper(False)
        hold(1.0, 6, name + "-settle")
        servo_safe((dx, dy, transit_z), q_down, 1.0, name + "-retreat", tol=0.02)
        return held

    report["butter_held"] = pick_and_drop(butter, IN_B, "butter", butter_score, 0.11)
    home("between-objects")
    report["choc_held"] = pick_and_drop(choc, IN_C, "choc", choc_score, 0.15)
    hold(1.0, 10, "final-settle")
except Exception as exc:
    log("EXCEPTION", exc)

report["steps"] = STEPS[0]
result = report

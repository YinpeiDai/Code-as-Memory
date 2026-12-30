import math

# T04_ButterNonEmptyDrawer v10 (from v09): handles must be co-planar with the best-scoring handle (spurious background handle).
# v09: butter region score = b - 0.3*m with containment matching (ratio blew up on milk sub-region).
# v08: gripper-width grasp verification + one retry (handles, butter); ignore wrist regions on the gripper.
# v07: butter = argmax over wrist regions of (butter+stick-of-butter)/(milk carton+0.05).
# v06: log-only prompt probes for butter disambiguation; tighter content z band.
# v05: grasp at mid-thickness between table and butter top.
# v04: grasp depth from table height + tight tol, slower lift, longer pull.
# v03: custom IK+step servo replaces move_to_pose.
# v02 notes:
#  - execution: joint-space tolerance never converges (7-DoF null-space drift) -> loose joint
#    tolerance + Cartesian check, short step caps (v01 burnt the whole 2500-step budget)
#  - perception: butter chosen via wrist camera at home (label legible), drawer-interior
#    detections rejected when checking drawer contents
#  - transport: lower carry height (reach limit near the cabinet)

LOG = []


def log(*parts):
    line = " ".join(str(p) for p in parts)
    LOG.append(line)
    print(line)


report = {"log": LOG, "steps": []}


def quantile(values, fraction):
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return None
    return ordered[int((len(ordered) - 1) * fraction)]


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )


def axis_quat(axis, angle_deg):
    h = math.radians(angle_deg) / 2.0
    s = math.sin(h)
    return (math.cos(h), axis[0] * s, axis[1] * s, axis[2] * s)


def r3(v):
    return tuple(round(float(x), 3) for x in v)


def trimmed(points, radius):
    xs = [float(p[0]) for p in points]
    ys = [float(p[1]) for p in points]
    zs = [float(p[2]) for p in points]
    m = (quantile(xs, 0.5), quantile(ys, 0.5), quantile(zs, 0.5))
    keep = []
    for p in points:
        d = math.sqrt((float(p[0]) - m[0]) ** 2 + (float(p[1]) - m[1]) ** 2 + (float(p[2]) - m[2]) ** 2)
        if d <= radius:
            keep.append(p)
    return keep


def cloud_stats(points):
    xs = [float(p[0]) for p in points]
    ys = [float(p[1]) for p in points]
    zs = [float(p[2]) for p in points]
    return {
        "n": len(xs),
        "med": (quantile(xs, 0.5), quantile(ys, 0.5), quantile(zs, 0.5)),
        "lo": (quantile(xs, 0.05), quantile(ys, 0.05), quantile(zs, 0.05)),
        "hi": (quantile(xs, 0.95), quantile(ys, 0.95), quantile(zs, 0.95)),
    }


def candidates(camera, prompt, limit=8, trim=None, keep_points=False):
    out = []
    seg = segment_text(camera, prompt)
    if not seg.ok:
        log("SEG", prompt, "not ok", seg.error)
        return out
    for cand in seg.segmentations[:limit]:
        try:
            pc = mask_to_point_cloud(cand, camera, target_frame=BASE)
            pts = pc.points
        except Exception as exc:
            log("  pc err", exc)
            continue
        if trim is not None and len(pts) > 0:
            pts = trimmed(pts, trim)
        if len(pts) < 5:
            continue
        st = cloud_stats(pts)
        try:
            box = [round(float(v), 1) for v in cand.box_xyxy]
        except Exception:
            box = None
        st["score"] = float(cand.score)
        st["box"] = box
        if keep_points:
            st["pts"] = pts
        out.append(st)
    return out


def show(prompt, cands):
    log("SEG", prompt, len(cands))
    for c in cands:
        log("   score=%.3f n=%d box=%s med=%s lo=%s hi=%s" % (
            c["score"], c["n"], c["box"], r3(c["med"]), r3(c["lo"]), r3(c["hi"])))


def ee():
    return get_robot_state().end_effector_poses["primary"]


def dist(a, b):
    return math.sqrt(sum((float(a[i]) - float(b[i])) ** 2 for i in range(3)))


GRIP = [1.0]
DONE = [False]
TICKS = [0]


def quat_angle(a, b):
    d = abs(sum(float(a[i]) * float(b[i]) for i in range(4)))
    d = min(1.0, d)
    return 2.0 * math.acos(d)


def tick(joints):
    if DONE[0]:
        return False
    st = get_robot_state()
    cmd = ArmCommand("joint_position", [float(v) for v in joints], gripper_position=GRIP[0],
                     embodiment=st.embodiment)
    res = step(RobotAction(arms={"primary": cmd}))
    TICKS[0] += 1
    try:
        if res.terminated or res.truncated:
            DONE[0] = True
            log("EPISODE ENDED at tick", TICKS[0])
    except Exception:
        pass
    return True


def move(pos, quat, label, tol_m=0.006, speed=0.012, settle=40, max_ticks=None):
    # Cartesian servo: IK once, joint-interpolate at bounded tool speed, then hold the
    # target until the measured tool position converges (no joint-space convergence test).
    if DONE[0]:
        return 9.9
    st = get_robot_state()
    q0 = [float(v) for v in st.joint_positions["primary"]]
    p0 = st.end_effector_poses["primary"].position
    o0 = st.end_effector_poses["primary"].quaternion_wxyz
    target = Pose(tuple(float(v) for v in pos), quat, BASE)
    ik = solve_ik(target, seed_joints=q0)
    if not ik.ok:
        log("MOVE %-16s IK FAILED %s" % (label, str(ik.error)[:200]))
        report["steps"].append((label, "ik_fail", 0))
        return 9.9
    q1 = [float(v) for v in ik.joint_positions]
    dpos = dist(p0, pos)
    dang = quat_angle(o0, quat)
    n = int(max(dpos / speed, dang / 0.06, 1.0)) + 1
    used = 0
    for k in range(1, n + 1):
        f = float(k) / n
        if not tick([q0[i] + (q1[i] - q0[i]) * f for i in range(7)]):
            break
        used += 1
    err_m = 9.9
    for k in range(settle):
        now = get_robot_state().end_effector_poses["primary"].position
        err_m = dist(now, pos)
        if err_m <= tol_m:
            break
        if not tick(q1):
            break
        used += 1
    now = get_robot_state().end_effector_poses["primary"]
    err_m = dist(now.position, pos)
    oerr = quat_angle(now.quaternion_wxyz, quat)
    log("MOVE %-16s ticks=%d target=%s now=%s err=%.4f oerr=%.3f total=%d" % (
        label, used, r3(pos), r3(now.position), err_m, oerr, TICKS[0]))
    report["steps"].append((label, round(err_m, 4), used))
    return err_m


def gripper(open_it, label):
    if DONE[0]:
        return 1.0
    if open_it:
        res = open_gripper()
        GRIP[0] = 1.0
    else:
        res = close_gripper()
        GRIP[0] = 0.0
    try:
        n = int(res.steps_executed)
    except Exception:
        n = -1
    TICKS[0] += max(0, n)
    try:
        pos = get_robot_state().gripper_positions["primary"]
    except Exception:
        pos = None
    log("GRIP %-16s ok=%s steps=%d width=%s" % (label, res.ok, n, pos))
    try:
        return float(pos)
    except Exception:
        return 1.0


def box_iou(a, b):
    if a is None or b is None:
        return 0.0
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    if ua <= 0:
        return 0.0
    return inter / ua


def box_overlap(a, b):
    # fraction of box a covered by box b
    if a is None or b is None:
        return 0.0
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    return ix * iy / area


def box_area(a):
    return max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])


def principal_yaw(points):
    xs = [float(p[0]) for p in points]
    ys = [float(p[1]) for p in points]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    sxx = sum((x - mx) ** 2 for x in xs) / len(xs)
    syy = sum((y - my) ** 2 for y in ys) / len(ys)
    sxy = sum((xs[i] - mx) * (ys[i] - my) for i in range(len(xs))) / len(xs)
    ang = 0.5 * math.atan2(2.0 * sxy, sxx - syy)
    tr = sxx + syy
    det = sxx * syy - sxy * sxy
    disc = math.sqrt(max(0.0, tr * tr / 4.0 - det))
    l1 = tr / 2.0 + disc
    l2 = max(1e-9, tr / 2.0 - disc)
    return math.degrees(ang), math.sqrt(l1 / l2)


try:
    ctx = get_task_context()
    log("LANG:", ctx.language)
    state0 = get_robot_state()
    BASE = state0.base_frame
    ee0 = state0.end_effector_poses["primary"]
    log("BASE:", BASE, "EE0:", r3(ee0.position), r3(ee0.quaternion_wxyz))

    # ---------------- perception at home ----------------
    handle_c = candidates("agentview", "drawer handle", limit=8, trim=0.06)
    show("drawer handle", handle_c)
    handles = []
    ranked = sorted(handle_c, key=lambda c: -c["score"])
    ref = ranked[0]["med"] if ranked else None
    for c in ranked:
        if c["score"] < 0.25:
            continue
        if abs(c["med"][0] - ref[0]) > 0.06 or abs(c["med"][1] - ref[1]) > 0.04:
            log("  handle rejected (off-plane)", r3(c["med"]), round(c["score"], 3))
            continue
        if len(handles) >= 3:
            continue
        dup = False
        for h in handles:
            if abs(h["med"][2] - c["med"][2]) < 0.03:
                dup = True
        if not dup:
            handles.append(c)
    handles.sort(key=lambda c: -c["med"][2])
    log("HANDLES:", [r3(h["med"]) for h in handles])
    if len(handles) < 3:
        raise ValueError("found %d handles" % len(handles))
    handles = handles[:3]

    # butter: wrist camera at home sees the table and the label
    wb1 = candidates("wrist", "butter", limit=5, trim=0.05, keep_points=True)
    show("wrist butter", wb1)
    wb2 = candidates("wrist", "stick of butter", limit=5, trim=0.05, keep_points=True)
    show("wrist stick of butter", wb2)
    wm = candidates("wrist", "milk carton", limit=5, trim=0.05)
    show("wrist milk carton", wm)
    regions = []
    tcp_z0 = float(ee0.position[2])
    for c in wb1 + wb2:
        if c["n"] < 15 or c["box"] is None:
            continue
        if c["med"][2] > tcp_z0 - 0.05:
            continue
        dup = False
        for r in regions:
            if box_iou(r["box"], c["box"]) > 0.5:
                dup = True
        if not dup:
            regions.append(c)
    wb = []
    for r in regions:
        b = 0.0
        for lst in (wb1, wb2):
            best_s = 0.0
            for c in lst:
                if box_overlap(r["box"], c["box"]) > 0.5:
                    best_s = max(best_s, c["score"])
            b += best_s
        m = 0.0
        for c in wm:
            if box_overlap(r["box"], c["box"]) > 0.5:
                m = max(m, c["score"])
        r["val"] = b - 0.3 * m
        log("  wrist region", r["box"], r3(r["med"]), "b=%.3f m=%.3f val=%.3f" % (b, m, r["val"]))
        wb.append(r)
    wb.sort(key=lambda r: -r["val"])
    ab = candidates("agentview", "butter box", limit=6, trim=0.06, keep_points=True)
    show("agent butter box", ab)
    butter = None
    if wb and wb[0]["n"] >= 15:
        wc = wb[0]
        best_d = None
        for c in ab:
            d = math.sqrt((c["med"][0] - wc["med"][0]) ** 2 + (c["med"][1] - wc["med"][1]) ** 2)
            if best_d is None or d < best_d:
                best_d = d
                butter = c
        if best_d is None or best_d > 0.06:
            butter = wc
            log("BUTTER from wrist only, nearest agent d=", best_d)
        else:
            log("BUTTER agent matched wrist, d=", round(best_d, 3))
        wrist_butter = wc
    else:
        wrist_butter = None
        if ab:
            butter = ab[0]
    if butter is None:
        raise ValueError("no butter")
    log("BUTTER", r3(butter["med"]), r3(butter["lo"]), r3(butter["hi"]), butter["box"])
    table_z = None
    tseg = segment_text("agentview", "table")
    if tseg.ok and len(tseg.segmentations) > 0:
        tpc = mask_to_point_cloud(tseg.segmentations[0], "agentview", target_frame=BASE)
        near = [float(p[2]) for p in tpc.points
                if abs(float(p[0]) - butter["med"][0]) < 0.15 and abs(float(p[1]) - butter["med"][1]) < 0.15]
        if len(near) > 30:
            table_z = quantile(near, 0.5)
    log("TABLE z near butter", table_z)

    Q_DOWN = (0.0, 1.0, 0.0, 0.0)
    Q_DRAWER = qmul(axis_quat((1.0, 0.0, 0.0), 90.0), Q_DOWN)

    PULL = 0.19
    MISS_WIDTH = 0.12
    PRE = 0.09
    names = ("top", "middle", "bottom")
    info = []
    for di in range(3):
        h = handles[di]
        hx, hy, hz = h["med"]
        gy = h["lo"][1] + 0.01
        gripper(True, "open")
        move((hx, gy - PRE, hz), Q_DRAWER, names[di] + "_pre")
        move((hx, gy, hz), Q_DRAWER, names[di] + "_grasp", tol_m=0.008)
        wd = gripper(False, "close")
        if wd < MISS_WIDTH:
            log("HANDLE MISS", names[di], wd)
            gripper(True, "open")
            move((hx, gy - 0.03, hz), Q_DRAWER, names[di] + "_back")
            move((hx, gy + 0.01, hz), Q_DRAWER, names[di] + "_grasp2", tol_m=0.006)
            gripper(False, "close")
        move((hx, gy - PULL, hz), Q_DRAWER, names[di] + "_pull", tol_m=0.02, speed=0.006, settle=40)
        opened = ee().position
        travel = max(0.05, hy - opened[1])
        evidence = []
        rejected = []
        for pr in ("small object in drawer", "object", "toy"):
            for c in candidates("agentview", pr, limit=6, trim=0.15):
                mx, my, mz = c["med"]
                inside = (abs(mx - hx) < 0.10 and my > opened[1] + 0.03 and my < hy + 0.03
                          and mz > hz - 0.10 and mz < hz + 0.04)
                if not inside:
                    continue
                ext = max(c["hi"][0] - c["lo"][0], c["hi"][1] - c["lo"][1])
                item = (pr, round(c["score"], 3), c["n"], r3(c["med"]), round(ext, 3), c["box"])
                if ext > 0.6 * travel:
                    rejected.append(item)
                else:
                    evidence.append(item)
        log("TRAVEL", names[di], round(travel, 3))
        log("EVIDENCE", names[di], evidence)
        log("REJECTED", names[di], rejected)
        info.append({"evidence": evidence, "rejected": rejected, "opened": opened})
        move((hx, gy + 0.005, hz), Q_DRAWER, names[di] + "_push", tol_m=0.012, speed=0.006, settle=25)
        gripper(True, "open")
        move((hx, gy - PRE, hz), Q_DRAWER, names[di] + "_retreat")

    best = 0
    best_score = -1.0
    for di in range(3):
        sc = 0.0
        for e in info[di]["evidence"]:
            sc = max(sc, e[1])
        log("DRAWER", names[di], "score", sc)
        if sc > best_score:
            best_score = sc
            best = di
    report["chosen"] = names[best]
    log("CHOSEN:", names[best])

    h = handles[best]
    hx, hy, hz = h["med"]
    gy = h["lo"][1] + 0.01
    move((hx, gy - PRE, hz), Q_DRAWER, "re_pre")
    move((hx, gy, hz), Q_DRAWER, "re_grasp", tol_m=0.008)
    wd = gripper(False, "close")
    if wd < MISS_WIDTH:
        log("HANDLE MISS re", wd)
        gripper(True, "open")
        move((hx, gy - 0.03, hz), Q_DRAWER, "re_back")
        move((hx, gy + 0.01, hz), Q_DRAWER, "re_grasp2", tol_m=0.006)
        gripper(False, "close")
    move((hx, gy - PULL, hz), Q_DRAWER, "re_pull", tol_m=0.02, speed=0.006, settle=40)
    gripper(True, "open")
    open_y = ee().position[1]
    move((hx, open_y - 0.06, hz), Q_DRAWER, "re_retreat")
    move((hx, open_y - 0.06, hz + 0.15), Q_DRAWER, "re_up")

    # ---------------- butter ----------------
    bx, by = butter["med"][0], butter["med"][1]
    btop = butter["hi"][2]
    bbot = butter["lo"][2]
    move((bx, by, btop + 0.15), Q_DOWN, "butter_view")
    wc = candidates("wrist", "butter", limit=3, trim=0.05, keep_points=True)
    show("wrist butter close", wc)
    yaw = 0.0
    if wc and wc[0]["n"] >= 20:
        w0 = wc[0]
        if abs(w0["med"][0] - bx) < 0.06 and abs(w0["med"][1] - by) < 0.06:
            bx, by = w0["med"][0], w0["med"][1]
            btop = w0["hi"][2]
            ang, ratio = principal_yaw(w0["pts"])
            log("BUTTER yaw", round(ang, 1), "elong", round(ratio, 2))
            if ratio > 1.3:
                yaw = ang
                while yaw > 90.0:
                    yaw -= 180.0
                while yaw < -90.0:
                    yaw += 180.0
    q_grasp = qmul(axis_quat((0.0, 0.0, 1.0), yaw), Q_DOWN)
    floor_z = table_z if table_z is not None else bbot
    grasp_z = max(floor_z + 0.004, 0.5 * (floor_z + btop))
    log("BUTTER grasp", r3((bx, by, grasp_z)), "top", round(btop, 3), "bot", round(bbot, 3), "yaw", round(yaw, 1))
    move((bx, by, grasp_z + 0.08), q_grasp, "butter_pre")
    move((bx, by, grasp_z), q_grasp, "butter_grasp", tol_m=0.003, speed=0.008, settle=40)
    wbut = gripper(False, "close")
    if wbut < MISS_WIDTH and not DONE[0]:
        log("BUTTER MISS", wbut)
        gripper(True, "open")
        move((bx, by, btop + 0.12), q_grasp, "butter_review")
        wr = candidates("wrist", "butter", limit=3, trim=0.05)
        show("wrist butter retry", wr)
        for c in wr:
            if c["n"] >= 20 and abs(c["med"][0] - bx) < 0.06 and abs(c["med"][1] - by) < 0.06 and c["med"][2] < btop + 0.03:
                bx, by = c["med"][0], c["med"][1]
                break
        grasp_z = max(floor_z + 0.003, grasp_z - 0.004)
        move((bx, by, grasp_z + 0.06), q_grasp, "butter_pre2")
        move((bx, by, grasp_z), q_grasp, "butter_grasp2", tol_m=0.003, speed=0.008, settle=40)
        gripper(False, "close")
    drop_y = (open_y + hy) / 2.0 + 0.02
    carry_z = None
    for dz in (0.20, 0.17, 0.14, 0.12):
        probe = solve_ik(Pose((hx, drop_y, hz + dz), Q_DOWN, BASE))
        log("IK probe carry dz", dz, probe.ok)
        if probe.ok:
            carry_z = hz + dz
            break
    if carry_z is None:
        carry_z = hz + 0.12
    move((bx, by, carry_z), q_grasp, "butter_lift", speed=0.006)
    move((hx, drop_y, carry_z), Q_DOWN, "butter_transit")
    release_z = hz + 0.05 + (grasp_z - bbot) + 0.03
    move((hx, drop_y, release_z), Q_DOWN, "butter_lower")
    gripper(True, "open")
    move((hx - 0.08, drop_y - 0.12, release_z + 0.03), Q_DOWN, "final_back")
    report["ok"] = True
except Exception as exc:
    log("ERROR:", exc)
    report["ok"] = False
    report["error"] = str(exc)

result = report

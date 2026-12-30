# v10: v09 without any assumed facing fallback: relaxed re-fit of the face plane, else fail
# v09: drawer facing direction from a vertical-plane (line-in-xy) fit to the depth points of the drawer front
# face behind the handles (v08's cabinet-OBB estimate was ~30 deg off); approach/pull/crop/drop in that frame;
# butter grasp yaw from the PCA long axis of its footprint.
# Task: open/inspect/close drawers top->middle->bottom, then put the butter into an empty drawer.
import math

report = {"task": get_task_context().language, "log": []}


def log(*items):
    text = " ".join(str(item) for item in items)
    report["log"].append(text)


def quantile(values, fraction):
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return None
    return ordered[int((len(ordered) - 1) * fraction)]


def r3(p):
    return [round(float(v), 3) for v in p]


STATE0 = get_robot_state()
BASE = STATE0.base_frame
EMB = STATE0.embodiment
HANDLE_DEPTH = 0.01      # grasp slightly deeper than the visible-surface median of the handle mask
HANDLE_DROP = 0.006      # ... and slightly below it
PULL = 0.18              # commanded pull; the drawer's own travel limit stops it earlier (stall stop)
APPROACH = 0.10          # pre-grasp stand-off in front of the handle
GRIP = {"cmd": 1.0}
STEPS = {"n": 0}
FACE = {"d": None}   # horizontal unit vector pointing INTO the cabinet (set from perception in main)


def into(p, dist_in, dz=0.0):
    d = FACE["d"]
    return (p[0] + d[0] * dist_in, p[1] + d[1] * dist_in, p[2] + dz)


def depth_of(a, b):
    """How far b is into the cabinet relative to a (along the facing direction)."""
    d = FACE["d"]
    return (b[0] - a[0]) * d[0] + (b[1] - a[1]) * d[1]


def quat_from_axes(xa, ya, za):
    m00, m01, m02 = xa[0], ya[0], za[0]
    m10, m11, m12 = xa[1], ya[1], za[1]
    m20, m21, m22 = xa[2], ya[2], za[2]
    tr = m00 + m11 + m22
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (m21 - m12) / s
        y = (m02 - m20) / s
        z = (m10 - m01) / s
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(1.0 + m00 - m11 - m22) * 2.0
        w = (m21 - m12) / s
        x = 0.25 * s
        y = (m01 + m10) / s
        z = (m02 + m20) / s
    elif m11 > m22:
        s = math.sqrt(1.0 + m11 - m00 - m22) * 2.0
        w = (m02 - m20) / s
        x = (m01 + m10) / s
        y = 0.25 * s
        z = (m12 + m21) / s
    else:
        s = math.sqrt(1.0 + m22 - m00 - m11) * 2.0
        w = (m10 - m01) / s
        x = (m02 + m20) / s
        y = (m12 + m21) / s
        z = 0.25 * s
    n = math.sqrt(w * w + x * x + y * y + z * z)
    return (w / n, x / n, y / n, z / n)


def handle_quat():
    """Tool approach axis along the facing direction, fingers pinching vertically."""
    dx, dy = FACE["d"]
    za = (dx, dy, 0.0)
    ya = (0.0, 0.0, -1.0)
    xa = (dy, -dx, 0.0)
    return quat_from_axes(xa, ya, za)


def down_quat(yaw):
    """Tool pointing down (gravity), rotated by yaw about vertical."""
    return (0.0, math.cos(0.5 * yaw), math.sin(0.5 * yaw), 0.0)


def quat_to_matrix(q):
    w, x, y, z = [float(v) for v in q]
    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]


def eef_state():
    st = get_robot_state()
    pose = st.end_effector_poses["primary"]
    return st, (float(pose.position[0]), float(pose.position[1]), float(pose.position[2])), [float(v) for v in pose.quaternion_wxyz]


def quat_angle(qa, qb):
    dot = abs(sum(float(a) * float(b) for a, b in zip(qa, qb)))
    dot = min(1.0, dot)
    return 2.0 * math.acos(dot)


def dist(a, b):
    return math.sqrt(sum((float(a[i]) - float(b[i])) ** 2 for i in range(3)))


def servo(pos, quat, max_steps=100, tol=0.004, rot_tol=0.06, label=""):
    """Cartesian servo: one IK target, stepped until the measured tool pose converges or stalls."""
    st, p, q = eef_state()
    target_pose = Pose((float(pos[0]), float(pos[1]), float(pos[2])), quat, BASE)
    ik = solve_ik(target_pose, seed_joints=st.joint_positions["primary"])
    if not ik.ok:
        log("IK fail", label, r3(pos), str(ik.error)[:120])
        return False
    joints = [float(v) for v in ik.joint_positions]
    best = dist(p, pos)
    since_best = 0
    k = 0
    for k in range(max_steps):
        res = step(RobotAction(arms={"primary": ArmCommand("joint_position", joints, gripper_position=GRIP["cmd"], embodiment=EMB)}))
        STEPS["n"] += 1
        try:
            if res.terminated or res.truncated:
                log("episode ended during", label)
                return False
        except Exception:
            pass
        st, p, q = eef_state()
        e = dist(p, pos)
        a = quat_angle(q, quat)
        if e < tol and a < rot_tol:
            break
        if e < best - 0.001:
            best = e
            since_best = 0
        else:
            since_best += 1
        if since_best >= 8 and a < rot_tol * 2:
            break
    st, p, q = eef_state()
    e = dist(p, pos)
    log("servo", label, "steps", k + 1, "err", round(e, 4), "rot", round(quat_angle(q, quat), 3), "at", r3(p))
    return e < 0.015


def servo_any(candidates, quat, max_steps=100, tol=0.004, label=""):
    for i, pos in enumerate(candidates):
        if servo(pos, quat, max_steps=max_steps, tol=tol, label=label + "#" + str(i)):
            return pos
    return None


def hold(ticks):
    st, p, q = eef_state()
    joints = [float(v) for v in st.joint_positions["primary"]]
    for k in range(ticks):
        res = step(RobotAction(arms={"primary": ArmCommand("joint_position", joints, gripper_position=GRIP["cmd"], embodiment=EMB)}))
        STEPS["n"] += 1
        try:
            if res.terminated or res.truncated:
                return
        except Exception:
            pass


def set_grip(value):
    GRIP["cmd"] = value
    if value > 0.5:
        r = open_gripper()
    else:
        r = close_gripper()
    try:
        STEPS["n"] += int(r.steps_executed)
    except Exception:
        pass
    return r


def full_cloud():
    obs = get_observation()
    K = obs.cameras["agentview"].intrinsics
    w = int(round(2.0 * float(K[0][2]) + 1.0))
    h = int(round(2.0 * float(K[1][2]) + 1.0))
    mask = [[True] * w for r in range(h)]
    return mask_to_point_cloud(mask, "agentview", target_frame=BASE)


def cloud_median(seg):
    pc = mask_to_point_cloud(seg, "agentview", target_frame=BASE)
    pts = pc.points
    if len(pts) < 5:
        return None
    return (quantile([p[0] for p in pts], 0.5), quantile([p[1] for p in pts], 0.5), quantile([p[2] for p in pts], 0.5))


def locate_handles():
    found = []
    for prompt in ("drawer handle", "handle"):
        seg = segment_text("agentview", prompt)
        if not seg.ok:
            continue
        for cand in seg.segmentations[:8]:
            if float(cand.score) < 0.3:
                continue
            med = cloud_median(cand)
            if med is None:
                continue
            dup = False
            for item in found:
                if dist(item["p"], med) < 0.03:
                    dup = True
            if not dup:
                found.append({"p": med, "score": float(cand.score)})
        if len(found) >= 3:
            break
    log("handle candidates", [(r3(it["p"]), round(it["score"], 2)) for it in found])
    best = []
    for anchor in found:
        group = [it for it in found if math.hypot(it["p"][0] - anchor["p"][0], it["p"][1] - anchor["p"][1]) < 0.06]
        if len(group) > len(best):
            best = group
    best = sorted(best, key=lambda it: -it["score"])[:3]
    best = sorted(best, key=lambda it: -it["p"][2])
    return [it["p"] for it in best]


def estimate_facing(handles, inlier_tol=0.006, max_offset=0.05):
    """Fit the drawer front face (a vertical plane just behind the handles) as a line in the horizontal plane.
    Returns the horizontal unit normal pointing from the handles into the cabinet, or None."""
    hx = sum(h[0] for h in handles) / len(handles)
    hy = sum(h[1] for h in handles) / len(handles)
    zlo = min(h[2] for h in handles) - 0.03
    zhi = max(h[2] for h in handles) + 0.03
    crop = crop_point_cloud(full_cloud(), (hx - 0.3, hy - 0.3, zlo), (hx + 0.3, hy + 0.3, zhi))
    pts = []
    for p in crop.points:
        q = (float(p[0]), float(p[1]), float(p[2]))
        if all(dist(q, h) > 0.035 for h in handles):
            pts.append((q[0], q[1]))
    if len(pts) < 60:
        log("facing: too few face points", len(pts))
        return None
    keep = max(1, len(pts) // 600)
    pts = pts[::keep]
    sample = pts[::max(1, len(pts) // 60)]
    best = None
    for i in range(len(sample)):
        for j in range(i + 1, len(sample)):
            ax, ay = sample[i]
            bx, by = sample[j]
            dx = bx - ax
            dy = by - ay
            seg = math.hypot(dx, dy)
            if seg < 0.06:
                continue
            nx = -dy / seg
            ny = dx / seg
            hd = (hx - ax) * nx + (hy - ay) * ny
            if abs(hd) > max_offset:
                continue   # the face carrying the handles passes close behind them
            inl = 0
            for (px, py) in pts:
                if abs((px - ax) * nx + (py - ay) * ny) < inlier_tol:
                    inl += 1
            if best is None or inl > best[0]:
                best = (inl, ax, ay, nx, ny)
    if best is None or best[0] < 30:
        log("facing: no face line", best)
        return None
    inl, ax, ay, nx, ny = best
    # least-squares refit on the inliers (principal direction of the inlier set is the face line)
    ins = [(px, py) for (px, py) in pts if abs((px - ax) * nx + (py - ay) * ny) < inlier_tol]
    mx = sum(p[0] for p in ins) / len(ins)
    my = sum(p[1] for p in ins) / len(ins)
    sxx = sum((p[0] - mx) ** 2 for p in ins)
    syy = sum((p[1] - my) ** 2 for p in ins)
    sxy = sum((p[0] - mx) * (p[1] - my) for p in ins)
    ang = 0.5 * math.atan2(2.0 * sxy, sxx - syy)
    nx = -math.sin(ang)
    ny = math.cos(ang)
    hd = (hx - mx) * nx + (hy - my) * ny
    if hd > 0:
        nx = -nx
        ny = -ny
    log("facing: face line inliers", inl, "of", len(pts), "handle offset", round(abs(hd), 3), "normal", r3((nx, ny)))
    report["face_offset"] = round(abs(hd), 3)
    return (nx, ny)


def locate_butter(scene_pts, handles):
    def local_table_z(cx, cy, cz):
        zs = [float(p[2]) for p in scene_pts if abs(p[0] - cx) < 0.10 and abs(p[1] - cy) < 0.10 and abs(p[2] - cz) < 0.08]
        if len(zs) < 20:
            return None
        return quantile(zs, 0.3)

    hx = sum(h[0] for h in handles) / len(handles)
    hy = sum(h[1] for h in handles) / len(handles)
    cands = []
    for prompt in ("butter", "small box", "butter box", "box"):
        seg = segment_text("agentview", prompt)
        if not seg.ok:
            continue
        for cand in seg.segmentations[:8]:
            sc = float(cand.score)
            if sc < 0.05:
                continue
            pts = mask_to_point_cloud(cand, "agentview", target_frame=BASE).points
            if len(pts) < 8:
                continue
            cx = quantile([p[0] for p in pts], 0.5)
            cy = quantile([p[1] for p in pts], 0.5)
            cz = quantile([p[2] for p in pts], 0.5)
            table = local_table_z(cx, cy, cz)
            if table is None:
                continue
            obj = [p for p in pts if float(p[2]) > table + 0.004]
            if len(obj) < 5:
                continue
            top = quantile([p[2] for p in obj], 0.9)
            height = top - table
            xs = [float(p[0]) for p in obj]
            ys = [float(p[1]) for p in obj]
            ex = quantile(xs, 0.95) - quantile(xs, 0.05)
            ey = quantile(ys, 0.95) - quantile(ys, 0.05)
            ocx = quantile(xs, 0.5)
            ocy = quantile(ys, 0.5)
            near_cabinet = math.hypot(ocx - hx, ocy - hy) < 0.2
            ok = (0.004 < height < 0.05) and ex < 0.14 and ey < 0.14 and not near_cabinet
            if ok:
                # long-axis yaw of the footprint (PCA over the points above the table)
                mx = sum(xs) / len(xs)
                my = sum(ys) / len(ys)
                sxx = sum((x - mx) ** 2 for x in xs)
                syy = sum((y - my) ** 2 for y in ys)
                sxy = sum((xs[i] - mx) * (ys[i] - my) for i in range(len(xs)))
                yaw = 0.5 * math.atan2(2.0 * sxy, sxx - syy)
                cands.append({"score": sc, "c": (ocx, ocy), "table": table, "top": top, "ex": ex, "ey": ey,
                              "yaw": yaw, "prompt": prompt})
    if not cands:
        return None
    return max(cands, key=lambda c: c["score"])


def grasp_yaw(long_axis_yaw):
    """Fingers close across the short axis: with down_quat(yaw) the finger axis is perpendicular to yaw.
    Wrap into [-pi/2, pi/2] (the gripper is symmetric under a half turn) to keep the wrist near neutral."""
    yaw = long_axis_yaw
    while yaw > math.pi / 2:
        yaw -= math.pi
    while yaw < -math.pi / 2:
        yaw += math.pi
    return yaw


def inspect_open_drawer(open_dist):
    """Count points standing above the drawer floor inside the exposed interior (drawer-aligned crop)."""
    st, h, q = eef_state()
    pc = full_cloud()
    crop = crop_point_cloud(pc, (h[0] - 0.3, h[1] - 0.3, h[2] - 0.08), (h[0] + 0.3, h[1] + 0.3, h[2] + 0.06))
    d = FACE["d"]
    far = max(0.09, open_dist - 0.015)
    zs = []
    for p in crop.points:
        rx = float(p[0]) - h[0]
        ry = float(p[1]) - h[1]
        u = rx * d[0] + ry * d[1]          # into the cabinet
        v = -rx * d[1] + ry * d[0]         # across the drawer
        if 0.055 < u < far and abs(v) < 0.07:
            zs.append(float(p[2]))
    zs = sorted(zs)
    if len(zs) < 30:
        log("inspect: too few points", len(zs))
        return None
    floor = zs[int(0.2 * (len(zs) - 1))]
    raised = len([z for z in zs if floor + 0.008 < z < floor + 0.07])
    log("inspect: n", len(zs), "floor rel", round(floor - h[2], 3), "raised", raised)
    return raised


def open_drawer(handle, name):
    """Approach, grasp and pull; returns (closed grasp pos, open pos). One retry if the handle slipped."""
    hq = handle_quat()
    closed_pos = handle
    opened = handle
    for attempt in range(2):
        servo(into(handle, -APPROACH), hq, max_steps=150, label=name + " pre")
        servo(handle, hq, max_steps=60, tol=0.003, label=name + " handle")
        set_grip(0.0)
        st, start, q = eef_state()
        if attempt == 0:
            closed_pos = start
        g = float(st.gripper_positions["primary"])
        log(name, "gripper closed at", round(g, 3))
        servo(into(start, -PULL), hq, max_steps=80, label=name + " pull")
        st, opened, q = eef_state()
        if depth_of(opened, closed_pos) > 0.10 and g > 0.05:
            return closed_pos, opened
        moved = depth_of(opened, start)
        log(name, "open check failed: dist", round(depth_of(opened, closed_pos), 3), "grip", round(g, 3))
        set_grip(1.0)
        st, p, q = eef_state()
        servo(into(p, -0.06), hq, max_steps=40, label=name + " backoff")
        if attempt == 0 and moved > 0.02:
            handle = opened
    return closed_pos, opened


def close_drawer(start, name):
    hq = handle_quat()
    servo(start, hq, max_steps=80, label=name + " push")
    set_grip(1.0)
    st, p, q = eef_state()
    servo(into(p, -APPROACH), hq, max_steps=60, label=name + " retreat")


def main():
    raw_handles = locate_handles()
    log("handle medians top->bottom", [r3(h) for h in raw_handles])
    if len(raw_handles) < 3:
        raise ValueError("could not find three drawer handles")
    facing = estimate_facing(raw_handles)
    if facing is None:
        facing = estimate_facing(raw_handles, inlier_tol=0.01, max_offset=0.08)
    if facing is None:
        raise ValueError("could not estimate the drawer front face")
    FACE["d"] = facing
    log("facing direction", r3(FACE["d"]))
    report["facing"] = r3(FACE["d"])
    handles = [into(h, HANDLE_DEPTH, -HANDLE_DROP) for h in raw_handles]

    scene_pts = full_cloud().points
    butter = locate_butter(scene_pts, raw_handles)
    log("butter", butter)
    if butter is None:
        raise ValueError("butter not found")

    set_grip(1.0)
    results = []
    for idx, handle in enumerate(handles):
        name = ("top", "middle", "bottom")[idx]
        start, opened = open_drawer(handle, name)
        open_dist = depth_of(opened, start)
        raised = inspect_open_drawer(open_dist)
        results.append({"name": name, "raised": raised, "open": round(open_dist, 3)})
        log(name, "open dist", round(open_dist, 3), "raised", raised, "steps so far", STEPS["n"])
        close_drawer(start, name)
    report["drawers"] = results

    empty = [i for i, r in enumerate(results) if r["raised"] is not None and r["raised"] < 12 and r["open"] > 0.08]
    log("empty drawers", empty)
    if not empty:
        scored = [(r["raised"] if r["raised"] is not None else 99999, i) for i, r in enumerate(results)]
        empty = [min(scored)[1]]
    target = empty[0] if len(empty) == 1 else (1 if 1 in empty else empty[0])
    report["target_drawer"] = results[target]["name"]

    th = handles[target]
    start, opened = open_drawer(th, "reopen " + results[target]["name"])
    open_dist = depth_of(opened, start)
    log("reopened dist", round(open_dist, 3))
    set_grip(1.0)
    hq = handle_quat()
    safe_z = handles[0][2] + 0.20
    servo(into(opened, -0.08), hq, max_steps=50, label="release handle")
    rise = into(opened, -0.12)
    servo((rise[0], rise[1], safe_z), hq, max_steps=80, label="rise")

    yaw = grasp_yaw(butter["yaw"])
    grasp_q = down_quat(yaw)
    log("butter grasp yaw", round(yaw, 3))
    servo((rise[0], rise[1], safe_z), grasp_q, max_steps=60, label="rotate down")
    for attempt in range(2):
        bx, by = butter["c"]
        grasp_z = butter["table"] + max(0.006, 0.5 * (butter["top"] - butter["table"]))
        servo((bx, by, grasp_z + 0.10), grasp_q, max_steps=150, label="above butter")
        set_grip(1.0)
        servo((bx, by, grasp_z), grasp_q, max_steps=60, tol=0.003, label="butter grasp")
        set_grip(0.0)
        st, p, q = eef_state()
        g = float(st.gripper_positions["primary"])
        log("gripper on butter", round(g, 3), "steps", STEPS["n"])
        report["butter_grip"] = g
        servo((bx, by, grasp_z + 0.10), grasp_q, max_steps=60, label="lift")
        if g > 0.08:
            break
        # missed: back away so the camera sees the table, re-observe, retry
        set_grip(1.0)
        servo((bx, by, safe_z), grasp_q, max_steps=80, label="clear view")
        again = locate_butter(full_cloud().points, raw_handles)
        log("butter relocalized", again)
        if again is not None:
            butter = again
            yaw = grasp_yaw(butter["yaw"])
            grasp_q = down_quat(yaw)
    st, p, q = eef_state()
    servo((p[0], p[1], safe_z), grasp_q, max_steps=100, label="lift high")

    # carry over the exposed part of the open drawer
    mid = into(opened, 0.5 * open_dist)
    near = into(opened, 0.35 * open_dist)
    over = None
    carry_q = grasp_q
    for dyaw in (0.0, 0.7854, -0.7854, 1.5708):
        yq = down_quat(yaw + dyaw)
        over = servo_any([(mid[0], mid[1], th[2] + 0.20), (near[0], near[1], th[2] + 0.20), (mid[0], mid[1], th[2] + 0.16),
                          (near[0], near[1], th[2] + 0.25), (near[0], near[1], th[2] + 0.13)], yq, max_steps=150,
                         label="over drawer yaw" + str(round(dyaw, 2)))
        if over is not None:
            carry_q = yq
            break
    if over is not None:
        drop = servo_any([(over[0], over[1], th[2] + z) for z in (0.13, 0.16, 0.19)], carry_q, max_steps=80, label="drop height")
        log("drop at", drop)
    set_grip(1.0)
    hold(10)
    st, p, q = eef_state()
    back = into(p, -0.05)
    servo((back[0], back[1], safe_z), carry_q, max_steps=60, label="clear")
    report["steps"] = STEPS["n"]


try:
    main()
except Exception as exc:
    report["error"] = str(exc)[:500]
result = report

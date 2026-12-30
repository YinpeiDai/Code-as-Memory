import math

report = {}
LOG = []


def log(*args):
    line = " ".join(str(a) for a in args)
    print(line)
    LOG.append(line[:700])


ctx = get_task_context()
report["language"] = ctx.language
log("LANG", ctx.language)

state0 = get_robot_state()
base_frame = state0.base_frame
home_pose = state0.end_effector_poses["primary"]
home_q = home_pose.quaternion_wxyz
log("HOME", home_pose.position, home_q)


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


def qrot(q, v):
    p = (0.0, v[0], v[1], v[2])
    qc = (q[0], -q[1], -q[2], -q[3])
    r = qmul(qmul(q, p), qc)
    return (r[1], r[2], r[3])


def yaw_quat(delta):
    return (math.cos(delta / 2.0), 0.0, 0.0, math.sin(delta / 2.0))


def wrap_half_pi(a):
    while a > math.pi / 2:
        a -= math.pi
    while a <= -math.pi / 2:
        a += math.pi
    return a


finger_home = qrot(home_q, (0.0, 1.0, 0.0))
finger_home_angle = math.atan2(finger_home[1], finger_home[0])


def pca_xy(points):
    n = len(points)
    mx = sum(p[0] for p in points) / n
    my = sum(p[1] for p in points) / n
    sxx = sum((p[0] - mx) ** 2 for p in points) / n
    syy = sum((p[1] - my) ** 2 for p in points) / n
    sxy = sum((p[0] - mx) * (p[1] - my) for p in points) / n
    major = 0.5 * math.atan2(2 * sxy, sxx - syy)
    half = (sxx + syy) / 2.0
    rad = math.sqrt(((sxx - syy) / 2.0) ** 2 + sxy ** 2)
    return mx, my, major, math.sqrt(max(half + rad, 0.0)), math.sqrt(max(half - rad, 0.0))


def cloud_of(candidate, camera):
    pc = mask_to_point_cloud(candidate, camera, target_frame=base_frame)
    pts = [tuple(float(c) for c in p) for p in pc.points]
    cols = None
    try:
        cols = [tuple(float(c) for c in p) for p in pc.colors]
        if len(cols) != len(pts):
            cols = None
    except Exception:
        cols = None
    return pts, cols


def summarize(points, colors):
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    zs = [p[2] for p in points]
    s = {
        "n": len(points),
        "x": quantile(xs, 0.5), "y": quantile(ys, 0.5),
        "z_lo": quantile(zs, 0.03), "z_hi": quantile(zs, 0.97), "z_med": quantile(zs, 0.5),
        "r": 0.0, "g": 0.0, "b": 0.0,
    }
    if colors:
        r = quantile([c[0] for c in colors], 0.5)
        g = quantile([c[1] for c in colors], 0.5)
        b = quantile([c[2] for c in colors], 0.5)
        scale = 255.0 if max(r, g, b) > 1.5 else 1.0
        s["r"] = r / scale
        s["g"] = g / scale
        s["b"] = b / scale
    return s


def seg_all(camera, prompts, max_per_prompt=6):
    out = []
    for prompt in prompts:
        found = segment_text(camera, prompt)
        if not found.ok:
            log("SEG none", camera, prompt)
            continue
        for idx, cand in enumerate(found.segmentations[:max_per_prompt]):
            try:
                score = float(cand.score)
            except Exception:
                score = -1.0
            try:
                pts, cols = cloud_of(cand, camera)
            except Exception as exc:
                log("CLOUD ERR", prompt, idx, exc)
                continue
            if len(pts) < 5:
                continue
            s = summarize(pts, cols)
            s["score"] = score
            s["prompt"] = prompt
            log("SEG", camera, prompt, idx, round(score, 3), s["n"], "xy", round(s["x"], 3), round(s["y"], 3),
                "z", round(s["z_lo"], 3), round(s["z_hi"], 3), "rgb", round(s["r"], 2), round(s["g"], 2), round(s["b"], 2))
            out.append((s, pts))
    return out


def redness(s):
    return s["r"] - s["b"]


def blueness(s):
    return s["b"] - s["r"]


def pose_at(x, y, z, q):
    return Pose((x, y, z), q, base_frame)


GRIP = [1.0]


def pos_err(x, y, z):
    p = get_robot_state().end_effector_poses["primary"].position
    return math.sqrt((p[0] - x) ** 2 + (p[1] - y) ** 2 + (p[2] - z) ** 2)


def hold_joints(target, n):
    st = get_robot_state()
    tgt = [float(v) for v in target]
    try:
        cmd = ArmCommand("joint_position", tgt, gripper_position=GRIP[0], embodiment=st.embodiment)
    except Exception:
        cmd = ArmCommand("joint_position", tgt, gripper_position=GRIP[0])
    for i in range(n):
        step(RobotAction(arms={"primary": cmd}))


def send_joints(tgt, st):
    try:
        cmd = ArmCommand("joint_position", tgt, gripper_position=GRIP[0], embodiment=st.embodiment)
    except Exception:
        cmd = ArmCommand("joint_position", tgt, gripper_position=GRIP[0])
    return step(RobotAction(arms={"primary": cmd}))


def move(x, y, z, q, tol=0.01, steps=40, label="", speed=0.008, max_dq=0.03):
    """Plan (PyRoki IK + interpolation), then stream a densified joint path one tick per sample so the
    tool moves at most ~`speed` m and `max_dq` rad per tick, then settle on the final sample until the
    Cartesian error is below tol (metres) or `steps` extra ticks are spent."""
    plan = plan_motion(pose_at(x, y, z, q))
    if not plan.ok:
        log("PLAN FAIL", label, plan.error)
        return False
    st = get_robot_state()
    start = [float(v) for v in st.joint_positions["primary"]]
    path = [start] + [[float(v) for v in wp] for wp in plan.trajectory.joint_positions]
    p0 = st.end_effector_poses["primary"].position
    dist = math.sqrt((p0[0] - x) ** 2 + (p0[1] - y) ** 2 + (p0[2] - z) ** 2)
    seg_dq = []
    total_dq = 0.0
    for i in range(1, len(path)):
        d = max(abs(path[i][j] - path[i - 1][j]) for j in range(7))
        seg_dq.append(d)
        total_dq += d
    n_ticks = int(max(dist / speed, total_dq / max_dq, 1.0)) + 1
    # resample piecewise-linear path uniformly in cumulative joint change
    cum = [0.0]
    for d in seg_dq:
        cum.append(cum[len(cum) - 1] + d)
    seg = 1
    for k in range(1, n_ticks + 1):
        s = total_dq * k / n_ticks if total_dq > 0 else 0.0
        while seg < len(path) - 1 and cum[seg] < s:
            seg += 1
        a = cum[seg - 1]
        b = cum[seg]
        u = 1.0 if b - a <= 1e-9 else (s - a) / (b - a)
        u = max(0.0, min(1.0, u))
        tgt = [path[seg - 1][j] + u * (path[seg][j] - path[seg - 1][j]) for j in range(7)]
        if total_dq <= 0:
            tgt = path[len(path) - 1]
        sr = send_joints(tgt, st)
        try:
            if sr.terminated or sr.truncated:
                log("TERMINATED during", label)
                return True
        except Exception:
            pass
    final = path[len(path) - 1]
    err = pos_err(x, y, z)
    extra = 0
    while err > tol and extra < steps:
        for i in range(3):
            send_joints(final, st)
        extra += 3
        err = pos_err(x, y, z)
    log("MOVE", label, round(x, 3), round(y, 3), round(z, 3), "ticks", n_ticks, "extra", extra, "err", round(err, 4))
    return err <= tol


BOX_PROMPTS = ("butter box", "cream box", "small box")


def find_boxes(camera, table_z):
    """Return de-duplicated raised box-like candidates (above the table)."""
    cands = seg_all(camera, BOX_PROMPTS)
    boxes = []
    for s, pts in sorted(cands, key=lambda c: -c[0]["score"]):
        if s["n"] < 20:
            continue
        if table_z is not None and s["z_hi"] - table_z < 0.007:
            continue  # table patch
        height_span = s["z_hi"] - (table_z if table_z is not None else s["z_lo"])
        if height_span > 0.12:
            continue
        if min(s["r"], s["g"], s["b"]) > 0.55:
            continue  # white/pale: plate or table, not a packaged item
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        if max(quantile(xs, 0.95) - quantile(xs, 0.05), quantile(ys, 0.95) - quantile(ys, 0.05)) > 0.10:
            continue  # too large for a hand-held box (plate / merged mask)
        dup = False
        for b in boxes:
            if math.hypot(b[0]["x"] - s["x"], b[0]["y"] - s["y"]) < 0.025:
                dup = True
        if not dup:
            boxes.append((s, pts))
    return boxes


# ---------------- Scene observation from an overview pose (wrist camera) ----------------
OBS_FORWARD = 0.22
OBS_UP = 0.04
move(home_pose.position[0] + OBS_FORWARD, home_pose.position[1], home_pose.position[2] + OBS_UP, home_q, tol=0.01, label="overview")

def find_plates(prompt):
    plate_c = seg_all("wrist", (prompt,))
    found = []
    for s, pts in sorted(plate_c, key=lambda c: -c[0]["score"]):
        if s["n"] < 100 or s["score"] < 0.3:
            continue
        if s["z_hi"] - s["z_lo"] > 0.03:
            continue
        dup = False
        for p in found:
            if math.hypot(p["x"] - s["x"], p["y"] - s["y"]) < 0.05:
                dup = True
        if not dup:
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            x0 = quantile(xs, 0.02)
            x1 = quantile(xs, 0.98)
            y0 = quantile(ys, 0.02)
            y1 = quantile(ys, 0.98)
            s["x"] = 0.5 * (x0 + x1)
            s["y"] = 0.5 * (y0 + y1)
            s["radius"] = 0.5 * max(x1 - x0, y1 - y0)
            found.append(s)
    return found


def scene_pair(boxes):
    """Butter = the most red/orange box, cream = the most blue of the others (relative colour,
    since the visible face of either box changes with how it lies)."""
    for b in boxes:
        log("BOXCAND", round(b[0]["x"], 3), round(b[0]["y"], 3), "r-b", round(redness(b[0]), 3))
    reds = [b for b in boxes if redness(b[0]) > 0.05]
    if not reds:
        return None, None
    b0 = max(reds, key=lambda b: redness(b[0]))
    rest = [b for b in boxes if b is not b0 and blueness(b[0]) > 0.02]
    if not rest:
        return None, None
    c0 = max(rest, key=lambda b: blueness(b[0]))
    return b0[0], c0[0]


plates = []
butter0 = None
cream0 = None
for view in range(3):
    if view > 0:
        move(home_pose.position[0] + OBS_FORWARD - 0.03 * view, home_pose.position[1], home_pose.position[2] + OBS_UP + 0.06 * view, home_q, tol=0.01, label="overview_wide")
    if len(plates) < 2:
        for prompt in ("plate", "white plate", "round plate"):
            plates = find_plates(prompt)
            if len(plates) >= 2:
                break
    log("PLATES", [(round(p["x"], 3), round(p["y"], 3), round(p["z_lo"], 3), "r", round(p["radius"], 3), "rim", round(p["z_hi"], 3)) for p in plates])
    if len(plates) < 2:
        continue
    table_z = min(p["z_lo"] for p in plates)
    butter0, cream0 = scene_pair(find_boxes("wrist", table_z))
    if butter0 is not None:
        break
if len(plates) < 2:
    raise ValueError("expected two plates")
log("TABLE_Z", table_z)
if butter0 is None:
    # last resort: the two raised boxes ranked by relative redness
    last = find_boxes("wrist", table_z)
    if len(last) < 2:
        raise ValueError("could not find two boxes")
    ranked = sorted(last, key=lambda b: -redness(b[0]))
    butter0 = ranked[0][0]
    cream0 = ranked[len(ranked) - 1][0]
    log("FALLBACK colour ranking used")
log("BUTTER0", butter0)
log("CREAM0", cream0)
objs_xy = ((butter0["x"] + cream0["x"]) / 2.0, (butter0["y"] + cream0["y"]) / 2.0)
plate2 = max(plates, key=lambda p: math.hypot(p["x"] - objs_xy[0], p["y"] - objs_xy[1]))
log("PLATE2", plate2)
report["plate2"] = [plate2["x"], plate2["y"]]


def min_rect(points):
    best = None
    for deg in range(0, 90, 3):
        a = math.radians(deg)
        ca = math.cos(a)
        sa = math.sin(a)
        pu = [p[0] * ca + p[1] * sa for p in points]
        pv = [-p[0] * sa + p[1] * ca for p in points]
        u0 = quantile(pu, 0.04)
        u1 = quantile(pu, 0.96)
        v0 = quantile(pv, 0.04)
        v1 = quantile(pv, 0.96)
        area = (u1 - u0) * (v1 - v0)
        if best is None or area < best[0]:
            uc = 0.5 * (u0 + u1)
            vc = 0.5 * (v0 + v1)
            best = (area, a, u1 - u0, v1 - v0, uc * ca - vc * sa, uc * sa + vc * ca)
    return best


def top_face_stats(pts):
    zs = sorted(p[2] for p in pts)
    z_top = zs[int((len(zs) - 1) * 0.97)]
    top = [p for p in pts if p[2] >= z_top - 0.006]
    if len(top) < 15:
        top = pts
    xs = [p[0] for p in top]
    ys = [p[1] for p in top]
    cx = 0.5 * (quantile(xs, 0.05) + quantile(xs, 0.95))
    cy = 0.5 * (quantile(ys, 0.05) + quantile(ys, 0.95))
    rect = min_rect(top)
    cx = rect[4]
    cy = rect[5]
    return {"cx": cx, "cy": cy, "z_top": z_top, "axis_a": rect[1], "ext_a": rect[2], "ext_b": rect[3], "n_top": len(top),
            "x_rng": (quantile(xs, 0.05), quantile(xs, 0.95)), "y_rng": (quantile(ys, 0.05), quantile(ys, 0.95))}


def is_kind(s, which):
    if which == "butter":
        return redness(s) > 0.05
    return blueness(s) > 0.02


def footprint_stats(pts):
    """Footprint of the object from all of its raised points (not just the highest ones: a box leaning
    on a plate rim has a sloped top, and a top-slab selection only keeps its raised end)."""
    foot = [p for p in pts if p[2] > table_z + 0.008]
    if len(foot) < 20:
        foot = pts
    rect = min_rect(foot)
    zs = [p[2] for p in foot]
    xs = [p[0] for p in foot]
    ys = [p[1] for p in foot]
    return {"cx": rect[4], "cy": rect[5], "z_top": quantile(zs, 0.90), "axis_a": rect[1], "ext_a": rect[2], "ext_b": rect[3],
            "n_top": len(foot), "x_rng": (quantile(xs, 0.05), quantile(xs, 0.95)), "y_rng": (quantile(ys, 0.05), quantile(ys, 0.95)),
            "foot": foot}


def observe_object(which, guess, hover_dz):
    move(guess["x"], guess["y"], guess["z_hi"] + hover_dz, home_q, tol=0.01, label="hover")
    cands = find_boxes("wrist", table_z)
    kind = [c for c in cands if is_kind(c[0], which)]
    if not kind:
        log("NOT IN VIEW", which, "-> overview search")
        move(home_pose.position[0] + OBS_FORWARD, home_pose.position[1], home_pose.position[2] + OBS_UP, home_q, tol=0.01, label="overview")
        cands = find_boxes("wrist", table_z)
        kind = [c for c in cands if is_kind(c[0], which)]
        if not kind:
            return None, cands
        best0 = max(kind, key=lambda b: (redness(b[0]) if which == "butter" else blueness(b[0])))
        g2 = dict(best0[0])
        move(g2["x"], g2["y"], g2["z_hi"] + hover_dz, home_q, tol=0.01, label="hover2")
        cands = find_boxes("wrist", table_z)
        kind = [c for c in cands if is_kind(c[0], which)]
        if not kind:
            return None, cands
    best = min(kind, key=lambda b: math.hypot(b[0]["x"] - guess["x"], b[0]["y"] - guess["y"]) - 0.2 * (redness(b[0]) if which == "butter" else blueness(b[0])))
    s, pts = best
    others = [c for c in cands if c is not best]
    t = footprint_stats(pts)
    s2 = dict(s)
    s2["x"] = t["cx"]
    s2["y"] = t["cy"]
    s2["z_hi"] = t["z_top"]
    s2["top"] = t
    s2["top_pts"] = t["foot"]
    log("OBSERVED", which, "c", round(t["cx"], 4), round(t["cy"], 4), "median", round(s["x"], 4), round(s["y"], 4), "ztop", round(t["z_top"], 4), "axis_deg", round(math.degrees(t["axis_a"]), 1),
        "ext", round(t["ext_a"], 4), round(t["ext_b"], 4), "n", t["n_top"], "xr", [round(v, 3) for v in t["x_rng"]], "yr", [round(v, 3) for v in t["y_rng"]],
        "rgb", round(s["r"], 2), round(s["g"], 2), round(s["b"], 2))
    return s2, others


FINGER_REACH = 0.045   # fingertip offset from the jaw centre when open (Panda jaw ~8 cm)
FINGER_PAD = 0.012     # fingertip half-size used for clearance checks


def fingertip_clearance(cx, cy, ang, others):
    clear = 1.0
    for sign in (1.0, -1.0):
        fx = cx + sign * FINGER_REACH * math.cos(ang)
        fy = cy + sign * FINGER_REACH * math.sin(ang)
        for o in others:
            opts = o[1]
            stride = max(1, len(opts) // 150)
            k = 0
            while k < len(opts):
                p = opts[k]
                if p[2] > table_z + 0.012:
                    clear = min(clear, math.hypot(fx - p[0], fy - p[1]))
                k += stride
    return clear


def plate_conflict(cx, cy, ang):
    """True when either open fingertip would descend onto a plate (the plate is raised above the table)."""
    hit = False
    for pl in plates:
        for sign in (1.0, -1.0):
            fx = cx + sign * FINGER_REACH * math.cos(ang)
            fy = cy + sign * FINGER_REACH * math.sin(ang)
            d = math.hypot(fx - pl["x"], fy - pl["y"])
            if d < pl["radius"] + 0.008:
                hit = True
    return hit


def span_along(points, ang):
    ca = math.cos(ang)
    sa = math.sin(ang)
    pr = [p[0] * ca + p[1] * sa for p in points]
    return quantile(pr, 0.96) - quantile(pr, 0.04)


def angle_diff_mod_pi(a, b):
    d = abs(wrap_half_pi(a - b))
    return d


def choose_finger_angle(obj, others, failed):
    """Candidate jaw axes: the box's two face axes (min-area rectangle) and the two diagonals.
    Score: the span must fit the jaw, fingertips should stay clear of neighbouring objects and off
    the raised plate discs; axes that already failed on this object are avoided."""
    t = obj["top"]
    top_pts = obj.get("top_pts", [])
    cands = []
    for k, off in enumerate((0.0, math.pi / 2.0, math.pi / 4.0, -math.pi / 4.0)):
        ang = t["axis_a"] + off
        if top_pts:
            ext = span_along(top_pts, ang)
        else:
            ext = 0.04
        clear = fingertip_clearance(obj["x"], obj["y"], ang, others)
        over = plate_conflict(obj["x"], obj["y"], ang)
        score = 0.0
        if ext < 0.050:
            score += 3.0
        elif ext < 0.066:
            score += 1.5
        else:
            score -= 3.0
        if clear < 0.008:
            score -= 4.0       # a fingertip would land on the neighbouring object
        elif clear > 0.016:
            score += 2.0
        if not over:
            score += 1.5
        if k < 2:
            score += 0.3
        score += min(clear, 0.05) * 2.0 - ext * 4.0
        for fa in failed:
            if angle_diff_mod_pi(ang, fa) < math.radians(25):
                score -= 3.0
        cands.append((score, ang, ext, clear, over))
        log("AXIS", round(math.degrees(ang), 1), "span", round(ext, 3), "clear", round(clear, 3), "over_plate", over, "score", round(score, 3))
    cands = sorted(cands, key=lambda c: -c[0])
    return cands[0][1], cands[0][4]


def grip_open():
    GRIP[0] = 1.0
    return open_gripper()


def grip_close():
    GRIP[0] = 0.0
    return close_gripper()


def held_width():
    return float(get_robot_state().gripper_positions["primary"])


def pick(name, guess):
    failed = []
    for attempt in range(4):
        grip_open()
        obj, others = observe_object(name, guess, 0.16)
        if obj is None:
            log("OBSERVE FAILED", name, attempt)
            obj = guess
            others = []
            obj["top"] = {"axis_a": 0.0, "ext_a": 0.04, "ext_b": 0.04}
        ang, over = choose_finger_angle(obj, others, failed)
        delta = wrap_half_pi(ang - finger_home_angle)
        q = qmul(yaw_quat(delta), home_q)
        top_z = obj["z_hi"]
        height = top_z - table_z
        grasp_z = table_z + max(0.5 * height, 0.005)
        grasp_z = min(grasp_z, top_z - 0.005)
        log("GRASP", name, attempt, round(obj["x"], 4), round(obj["y"], 4), round(grasp_z, 4), "finger_deg", round(math.degrees(ang), 1), "top", round(top_z, 4))
        move(obj["x"], obj["y"], top_z + 0.10, q, tol=0.01, label="pregrasp")
        approach_z = top_z + 0.03
        move(obj["x"], obj["y"], approach_z, q, tol=0.006, label="approach")
        move(obj["x"], obj["y"], grasp_z, q, tol=0.004, label="grasp", speed=0.004)
        z_now = get_robot_state().end_effector_poses["primary"].position[2]
        if z_now > grasp_z + 0.005:
            log("DESCENT BLOCKED", name, attempt, "z", round(z_now, 4), "target", round(grasp_z, 4))
            failed.append(ang)
            move(obj["x"], obj["y"], top_z + 0.10, q, tol=0.015, label="backoff")
            guess = dict(obj)
            continue
        cg = grip_close()
        w = held_width()
        log("CLOSE", cg.ok, str(cg.status), cg.steps_executed, "width", round(w, 3))
        if w < 0.08:
            failed.append(ang)
            grip_open()
            move(obj["x"], obj["y"], top_z + 0.10, q, tol=0.015, label="backoff")
            guess = dict(obj)
            continue
        lift_z = table_z + 0.22
        move(obj["x"], obj["y"], lift_z, q, tol=0.015, label="lift", speed=0.005, max_dq=0.02)
        w = held_width()
        log("AFTER_LIFT width", round(w, 3))
        if w > 0.08:
            return q, lift_z
        failed.append(ang)
        guess = dict(obj)
    return None, None


def place(name, q, lift_z):
    move(plate2["x"], plate2["y"], lift_z, q, tol=0.015, label="transit", speed=0.006, max_dq=0.02)
    release_z = table_z + 0.09
    move(plate2["x"], plate2["y"], release_z, q, tol=0.01, label="release", speed=0.005, max_dq=0.02)
    log("PRE_RELEASE width", round(held_width(), 3))
    og = grip_open()
    log("OPEN", og.ok, og.steps_executed)
    move(plate2["x"], plate2["y"], lift_z, q, tol=0.02, label="retreat")


def pick_and_place(name, guess):
    q, lift_z = pick(name, guess)
    if q is None:
        log("PICK FAILED", name)
        return False
    place(name, q, lift_z)
    return True


try:
    report["butter"] = pick_and_place("butter", butter0)
    report["cream"] = pick_and_place("cream", cream0)
    report["done"] = True
except Exception as exc:
    log("ERROR", exc)
    report["error"] = str(exc)
report["log"] = LOG
result = report

# T05_ButterEmptyDrawer -- v03_binary_occupancy
# Check drawers top -> middle -> bottom (open, look inside, close), then put the
# butter into the drawer that was perceived empty.
# All object poses/dimensions come from runtime perception (SAM3 + depth).  The only
# constants are generic relative offsets / tolerances (approach standoff, pull length,
# clearance margins) tuned from the demonstrations' relative motion.
import math

CAM = "agentview"
report = {"events": [], "errors": []}
STEPS = [0]


def log(*args):
    text = " ".join(str(a) for a in args)
    print(text)
    report["events"].append(text)


def track(res, label):
    n = 0
    ok = False
    status = "?"
    try:
        n = int(res.steps_executed)
    except Exception:
        n = 0
    try:
        ok = bool(res.ok)
    except Exception:
        ok = False
    try:
        status = str(res.status)
    except Exception:
        status = "?"
    STEPS[0] += n
    log("[motion]", label, "ok=", ok, "status=", status, "steps=", n, "total=", STEPS[0])
    if not ok:
        try:
            log("   error:", str(res.error))
        except Exception:
            pass
    return ok


# ---------------------------------------------------------------- math helpers
def quantile(values, fraction):
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 0:
        return 0.0
    idx = int((len(ordered) - 1) * fraction)
    return ordered[idx]


def vadd(a, b):
    return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]


def vscale(a, s):
    return [a[0] * s, a[1] * s, a[2] * s]


def cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def norm(a):
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def quat_from_axes(xa, ya, za):
    # rotation matrix with columns xa, ya, za -> quaternion wxyz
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
    return [w / n, x / n, y / n, z / n]


def quat_axes(q):
    w, x, y, z = q
    xa = [1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)]
    ya = [2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)]
    za = [2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)]
    return xa, ya, za


def qdot(a, b):
    return abs(a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3])


LOCAL = {"a": [0.0, 0.0, 1.0], "c": [0.0, 1.0, 0.0]}  # eef-frame approach / finger-closing axes


def calibrate_local_axes(home_q):
    # At the arm's home the gripper points straight down with the fingers closing
    # sideways (across the robot's x axis).  Read which end-effector axes those are,
    # so orientations are built independently of the eef frame convention.
    xa, ya, za = quat_axes(home_q)
    axes = [("x", xa), ("y", ya), ("z", za)]
    best_a = None
    for nm, v in axes:
        for sgn in (1.0, -1.0):
            d = -v[2] * sgn  # alignment with world down
            if best_a is None or d > best_a[0]:
                best_a = (d, nm, sgn)
    best_c = None
    for nm, v in axes:
        if nm == best_a[1]:
            continue
        d = abs(v[1])  # alignment with the base y axis
        if best_c is None or d > best_c[0]:
            best_c = (d, nm)
    unit = {"x": [1.0, 0.0, 0.0], "y": [0.0, 1.0, 0.0], "z": [0.0, 0.0, 1.0]}
    LOCAL["a"] = vscale(unit[best_a[1]], best_a[2])
    LOCAL["c"] = unit[best_c[1]]
    log("eef local approach axis", LOCAL["a"], "closing axis", LOCAL["c"], "(align", round(best_a[0], 3), round(best_c[0], 3), ")")


def mat_mul_cols(cols_world, cols_local):
    # R = W * L^T where W, L have the three columns given
    r = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    for i in range(3):
        for j in range(3):
            r[i][j] = sum(cols_world[k][i] * cols_local[k][j] for k in range(3))
    return r


def gripper_quat(approach, closing, current_q):
    # end-effector approach axis -> `approach`, finger-closing axis -> `closing`; pick the
    # closing sign closest to the current orientation so the wrist turns the short way.
    al = LOCAL["a"]
    cl = LOCAL["c"]
    bl = cross(al, cl)
    best = None
    for sgn in (1.0, -1.0):
        cw = vscale(closing, sgn)
        aw = approach
        bw = cross(aw, cw)
        r = mat_mul_cols([aw, cw, bw], [al, cl, bl])
        q = quat_from_axes([r[0][0], r[1][0], r[2][0]], [r[0][1], r[1][1], r[2][1]], [r[0][2], r[1][2], r[2][2]])
        d = qdot(q, current_q)
        if best is None or d > best[0]:
            best = (d, q)
    return best[1]


# ---------------------------------------------------------------- robot helpers
state0 = get_robot_state()
BF = state0.base_frame
EMB = None
try:
    EMB = state0.embodiment
except Exception:
    EMB = None


def eef():
    st = get_robot_state()
    p = st.end_effector_poses["primary"]
    return [float(v) for v in p.position], [float(v) for v in p.quaternion_wxyz]


def executed(res):
    try:
        return int(res.steps_executed)
    except Exception:
        return -1


def goto(pos, quat, label, tol=0.01, steps=200, retries=1, depth=0):
    ok = False
    for attempt in range(retries + 1):
        res = move_to_pose(Pose((pos[0], pos[1], pos[2]), (quat[0], quat[1], quat[2], quat[3]), BF),
                           tolerance=tol, max_steps=steps)
        ok = track(res, label + ("" if attempt == 0 else " retry%d" % attempt))
        if ok:
            break
        if executed(res) == 0:
            # refused before moving (e.g. plan longer than max_steps or IK failure):
            # allow a longer plan once, then split the motion through a midpoint.
            res2 = move_to_pose(Pose((pos[0], pos[1], pos[2]), (quat[0], quat[1], quat[2], quat[3]), BF),
                                tolerance=tol, max_steps=max(steps * 3, 400))
            ok = track(res2, label + " long")
            if ok:
                break
            if executed(res2) == 0 and depth < 2:
                cur, cq = eef()
                midp = [0.5 * (cur[0] + pos[0]), 0.5 * (cur[1] + pos[1]), 0.5 * (cur[2] + pos[2])]
                goto(midp, quat, label + " mid", tol=max(tol, 0.015), steps=steps, retries=0, depth=depth + 1)
                return goto(pos, quat, label, tol=tol, steps=steps, retries=0, depth=depth + 1)
        cur, cq = eef()
        err = norm([cur[0] - pos[0], cur[1] - pos[1], cur[2] - pos[2]])
        log("   pos err after", label, round(err, 4))
        if err < 0.012:
            break
    return ok


def line(start, end, quat, n, label, tol=0.012, steps=120):
    ok = True
    for i in range(1, n + 1):
        f = float(i) / float(n)
        p = [start[0] + (end[0] - start[0]) * f, start[1] + (end[1] - start[1]) * f,
             start[2] + (end[2] - start[2]) * f]
        res = move_to_pose(Pose((p[0], p[1], p[2]), (quat[0], quat[1], quat[2], quat[3]), BF),
                           tolerance=tol, max_steps=steps)
        oki = track(res, "%s %d/%d" % (label, i, n))
        if (not oki) and executed(res) == 0:
            res = move_to_pose(Pose((p[0], p[1], p[2]), (quat[0], quat[1], quat[2], quat[3]), BF),
                               tolerance=tol, max_steps=max(steps * 3, 300))
            oki = track(res, "%s %d/%d long" % (label, i, n))
        ok = oki and ok
    return ok


def do_open():
    return track(open_gripper(), "open_gripper")


def do_close():
    return track(close_gripper(), "close_gripper")


# ---------------------------------------------------------------- perception helpers
def candidates(prompt, min_score, min_points):
    out = []
    try:
        seg = segment_text(CAM, prompt)
    except Exception as exc:
        log("segment_text failed", prompt, str(exc))
        return out
    try:
        if not seg.ok:
            log("segment_text not ok", prompt)
            return out
    except Exception:
        pass
    segs = []
    scores = []
    boxes = []
    try:
        segs = list(seg.segmentations)
        for cand in segs:
            try:
                scores.append(float(cand.score))
            except Exception:
                scores.append(0.0)
            try:
                boxes.append([round(float(v), 1) for v in cand.box_xyxy])
            except Exception:
                boxes.append(None)
    except Exception:
        try:
            segs = list(seg.masks)
            scores = [float(v) for v in seg.scores]
            boxes = []
            try:
                for b in seg.boxes:
                    boxes.append([round(float(v), 1) for v in b])
            except Exception:
                boxes = [None for m in segs]
        except Exception as exc:
            log("segmentation result unreadable", prompt, str(exc))
            return out
    while len(scores) < len(segs):
        scores.append(0.0)
    while len(boxes) < len(segs):
        boxes.append(None)
    for k in range(min(len(segs), 10)):
        cand = segs[k]
        score = scores[k]
        if score < min_score:
            continue
        try:
            pc = mask_to_point_cloud(cand, CAM, target_frame=BF)
            pts = [[float(p[0]), float(p[1]), float(p[2])] for p in pc.points]
        except Exception as exc:
            log("mask_to_point_cloud failed", prompt, str(exc))
            continue
        if len(pts) < min_points:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        zs = [p[2] for p in pts]
        box = boxes[k]
        out.append({"prompt": prompt, "score": score, "pts": pts, "n": len(pts), "box": box,
                    "mx": quantile(xs, 0.5), "my": quantile(ys, 0.5), "mz": quantile(zs, 0.5),
                    "x05": quantile(xs, 0.05), "x95": quantile(xs, 0.95),
                    "y05": quantile(ys, 0.05), "y95": quantile(ys, 0.95),
                    "z10": quantile(zs, 0.1), "z90": quantile(zs, 0.9)})
    return out


def find_handles():
    found = []
    for prompt in ("drawer handle", "handle", "metal drawer handle"):
        for c in candidates(prompt, 0.3, 4):
            # extents sanity: a handle is small
            if c["x95"] - c["x05"] > 0.2 or c["y95"] - c["y05"] > 0.2:
                continue
            dup = False
            for h in found:
                if abs(h["mz"] - c["mz"]) < 0.025 and abs(h["mx"] - c["mx"]) < 0.06 and abs(h["my"] - c["my"]) < 0.06:
                    dup = True
                    if c["score"] > h["score"]:
                        found.remove(h)
                        found.append(c)
                    break
            if not dup:
                found.append(c)
        if len(found) >= 3:
            break
    return found


def butter_candidates():
    best = None
    allc = []
    for prompt in ("butter package", "red butter box", "butter", "small red box"):
        for c in candidates(prompt, 0.12, 6):
            if c["x95"] - c["x05"] > 0.15 or c["y95"] - c["y05"] > 0.15:
                continue
            allc.append(c)
        if len(allc) >= 2:
            break
    for c in allc:
        log("butter cand", c["prompt"], round(c["score"], 3), "n", c["n"], "med",
            [round(c["mx"], 3), round(c["my"], 3), round(c["mz"], 3)], "z90", round(c["z90"], 3), "box", c["box"])
    # the butter is the flat package: lowest top surface among the candidates
    for c in allc:
        key = c["z90"] - 0.02 * c["score"]
        if best is None or key < best[0]:
            best = (key, c)
    return None if best is None else best[1]


def principal_yaw(pts):
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    sxx = sum((p[0] - mx) ** 2 for p in pts) / n
    syy = sum((p[1] - my) ** 2 for p in pts) / n
    sxy = sum((p[0] - mx) * (p[1] - my) for p in pts) / n
    theta = 0.5 * math.atan2(2 * sxy, sxx - syy)
    tr = sxx + syy
    det = sxx * syy - sxy * sxy
    disc = math.sqrt(max(tr * tr / 4 - det, 0.0))
    l1 = tr / 2 + disc
    l2 = max(tr / 2 - disc, 1e-9)
    return theta, l1 / l2


def drawer_occupancy(handle_z_now):
    """Look into the currently-open drawer with the agentview camera.
    Returns (occupied_score, details)."""
    floor = None
    box = None
    drawers = candidates("open drawer", 0.3, 40)
    best = None
    for d in drawers:
        # the open drawer near the current handle height
        dz = abs(d["mz"] - handle_z_now)
        if dz > 0.08:
            continue
        if best is None or d["score"] > best["score"]:
            best = d
    if best is None:
        log("occupancy: no open drawer mask near z", round(handle_z_now, 3))
        return None, {}
    zs = [p[2] for p in best["pts"]]
    floor = quantile(zs, 0.25)
    fl = [p for p in best["pts"] if abs(p[2] - floor) < 0.004]
    if len(fl) < 15:
        log("occupancy: too few floor points", len(fl))
        return None, {}
    fx0 = quantile([p[0] for p in fl], 0.02)
    fx1 = quantile([p[0] for p in fl], 0.98)
    fy0 = quantile([p[1] for p in fl], 0.02)
    fy1 = quantile([p[1] for p in fl], 0.98)
    mg = 0.008
    elevated = 0
    for p in best["pts"]:
        if fx0 + mg < p[0] < fx1 - mg and fy0 + mg < p[1] < fy1 - mg and floor + 0.008 < p[2] < floor + 0.04:
            elevated += 1
    hits = []
    for prompt in ("small object", "object"):
        for c in candidates(prompt, 0.2, 3):
            ext = max(c["x95"] - c["x05"], c["y95"] - c["y05"])
            inside = (fx0 - 0.01 < c["mx"] < fx1 + 0.01) and (fy0 - 0.01 < c["my"] < fy1 + 0.01) \
                and (floor + 0.004 < c["mz"] < floor + 0.06) and ext < 0.12
            if inside:
                hits.append([prompt, round(c["score"], 3), round(c["mz"] - floor, 3), round(ext, 3), c["n"]])
    details = {"floor": round(floor, 4), "box": [round(fx0, 3), round(fx1, 3), round(fy0, 3), round(fy1, 3)],
               "elevated": elevated, "hits": hits, "mask_score": round(best["score"], 3)}
    score = len(hits) * 10 + elevated
    details["occupied"] = (len(hits) > 0) or (elevated >= 8)
    return score, details


# ================================================================== main program
try:
    ctx = get_task_context()
    report["language"] = str(ctx.language)
    log("TASK:", ctx.language)
except Exception as exc:
    log("task context failed", str(exc))
try:
    meta = cam_robomemarena.get_controller_metadata()
    log("controller metadata:", str(meta)[:1500])
except Exception as exc:
    log("controller metadata failed", str(exc))

home_pos, home_q = eef()
log("home eef", [round(v, 3) for v in home_pos], [round(v, 3) for v in home_q])
calibrate_local_axes(home_q)
try:
    log("home joints", [round(float(v), 3) for v in get_robot_state().joint_positions["primary"]])
except Exception:
    pass

# ---- perceive the cabinet handles and the butter while the view is clean
handles = find_handles()
for h in handles:
    log("handle", round(h["score"], 3), "n", h["n"], "med", [round(h["mx"], 3), round(h["my"], 3), round(h["mz"], 3)],
        "x", [round(h["x05"], 3), round(h["x95"], 3)], "y", [round(h["y05"], 3), round(h["y95"], 3)], "box", h["box"])
if len(handles) < 3:
    log("WARNING: found only", len(handles), "handles")
hs = sorted([(-h["mz"], i) for i, h in enumerate(handles)])
handles = [handles[i] for (negz, i) in hs]
if len(handles) > 3:
    # keep the three that are most mutually aligned (same column): closest to the median x/y
    mxs = quantile([h["mx"] for h in handles], 0.5)
    mys = quantile([h["my"] for h in handles], 0.5)
    ranked = sorted([(abs(h["mx"] - mxs) + abs(h["my"] - mys), i) for i, h in enumerate(handles)])
    keep = sorted([i for (d, i) in ranked[:3]])
    handles = [handles[i] for i in keep]
if len(handles) == 2:
    gap = handles[0]["mz"] - handles[1]["mz"]
    cab = candidates("cabinet", 0.3, 50)
    cab_top = None
    cab_bot = None
    if cab:
        cab_top = cab[0]["z90"]
        cab_bot = quantile([p[2] for p in cab[0]["pts"]], 0.02)
    extra = dict(handles[1])
    if gap > 0.1:
        # missing one in between
        extra = dict(handles[0])
        extra["mz"] = 0.5 * (handles[0]["mz"] + handles[1]["mz"])
        handles = [handles[0], extra, handles[1]]
    elif cab_top is not None and (cab_top - handles[0]["mz"]) > (handles[1]["mz"] - cab_bot):
        extra = dict(handles[0])
        extra["mz"] = handles[0]["mz"] + gap
        handles = [extra, handles[0], handles[1]]
    else:
        extra["mz"] = handles[1]["mz"] - gap
        handles = [handles[0], handles[1], extra]
    log("inferred missing handle at z", round(extra["mz"], 3))
if len(handles) < 3:
    raise ValueError("could not localize the three drawer handles")

# pull axis: the handle bar runs along the cabinet face; the face normal is the
# horizontal axis across the bar, pointing away from the cabinet body.
cabinet = candidates("cabinet", 0.3, 50)
bar_x = sum(h["x95"] - h["x05"] for h in handles) / 3.0
bar_y = sum(h["y95"] - h["y05"] for h in handles) / 3.0
hmx = sum(h["mx"] for h in handles) / 3.0
hmy = sum(h["my"] for h in handles) / 3.0
cab_c = None
if cabinet:
    cab_c = [cabinet[0]["mx"], cabinet[0]["my"]]
    log("cabinet med", [round(cabinet[0]["mx"], 3), round(cabinet[0]["my"], 3), round(cabinet[0]["mz"], 3)],
        "z90", round(cabinet[0]["z90"], 3))
if bar_x >= bar_y:
    # bar along x -> normal along y
    sign = -1.0
    if cab_c is not None:
        sign = -1.0 if cab_c[1] > hmy else 1.0
    else:
        sign = -1.0 if hmy > 0 else 1.0
    pull_dir = [0.0, sign, 0.0]
else:
    sign = -1.0
    if cab_c is not None:
        sign = -1.0 if cab_c[0] > hmx else 1.0
    pull_dir = [sign, 0.0, 0.0]
approach = vscale(pull_dir, -1.0)  # gripper approach = toward the cabinet
log("bar extents x/y", round(bar_x, 3), round(bar_y, 3), "pull dir", pull_dir)


def along(p, d):
    return p[0] * d[0] + p[1] * d[1] + p[2] * d[2]


HANDLE_Z_BIAS = 0.006  # visible handle points are biased toward the bar's top face
GRASP_DEPTH = 0.022   # fingertip centre this far past the handle's outer surface
PREGRASP = 0.10       # standoff before approaching a handle
PULL = 0.18           # drawer travel (demonstrated pull length)
drawer_info = []
for h in handles:
    # outer surface of the bar = the 10% quantile along the approach axis
    outer = quantile([along(p, approach) for p in h["pts"]], 0.08)
    # the camera sees mostly the bar's top face: aim slightly below the visible median
    grasp = [h["mx"], h["my"], h["mz"] - HANDLE_Z_BIAS]
    # replace the approach-axis coordinate by outer + depth
    cur = along(grasp, approach)
    grasp = vadd(grasp, vscale(approach, outer + GRASP_DEPTH - cur))
    drawer_info.append({"grasp": grasp, "z": h["mz"]})
names = ["top", "middle", "bottom"]
for i in range(3):
    log("drawer", names[i], "grasp", [round(v, 3) for v in drawer_info[i]["grasp"]])

H_Q = gripper_quat(approach, [0.0, 0.0, -1.0], home_q)
log("handle quat", [round(v, 3) for v in H_Q])

butter = butter_candidates()
if butter is None:
    log("WARNING: butter not found at start")
else:
    log("butter chosen", [round(butter["mx"], 3), round(butter["my"], 3), round(butter["mz"], 3)], "z10", round(butter["z10"], 3))

do_open()


def open_drawer(i, label=""):
    g = drawer_info[i]["grasp"]
    pre = vadd(g, vscale(approach, -PREGRASP))
    goto(pre, H_Q, "pre-grasp " + names[i] + label, tol=0.015, steps=250)
    goto(g, H_Q, "grasp " + names[i] + label, tol=0.008, steps=150)
    do_close()
    pulled = vadd(g, vscale(pull_dir, PULL))
    line(g, pulled, H_Q, 3, "pull " + names[i] + label, tol=0.012, steps=90)
    pos, q = eef()
    log("after pull", names[i], [round(v, 3) for v in pos], "travel", round(along(pos, pull_dir) - along(g, pull_dir), 3))
    return pos


def regrasp_and_pull(i, from_pos):
    # the drawer did not appear open: push it home, release, and try the grasp again
    g = drawer_info[i]["grasp"]
    line(from_pos, vadd(g, vscale(approach, 0.004)), H_Q, 2, "re-seat " + names[i], tol=0.015, steps=80)
    do_open()
    goto(vadd(g, vscale(approach, -0.06)), H_Q, "back off " + names[i], tol=0.02, steps=80, retries=0)
    return open_drawer(i, " retry")


def close_drawer(i, from_pos):
    g = drawer_info[i]["grasp"]
    target = vadd(g, vscale(approach, 0.002))
    line(from_pos, target, H_Q, 3, "push " + names[i], tol=0.012, steps=90)
    do_open()
    back = vadd(g, vscale(approach, -0.08))
    goto(back, H_Q, "retreat " + names[i], tol=0.02, steps=100, retries=0)


# ---- check the drawers in the instructed order
occ = []
occupied = []
for i in range(3):
    opened = open_drawer(i)
    score, det = drawer_occupancy(drawer_info[i]["z"])
    if score is None and STEPS[0] < 1100:
        log("no open drawer seen for", names[i], "-> regrasp and pull again")
        opened = regrasp_and_pull(i, opened)
        score, det = drawer_occupancy(drawer_info[i]["z"])
    log("OCCUPANCY", names[i], score, str(det))
    occ.append(score)
    flag = None
    try:
        flag = bool(det["occupied"])
    except Exception:
        flag = None
    occupied.append(flag)
    close_drawer(i, opened)

report["occupancy"] = occ
report["occupied"] = occupied
# choose the first drawer (in checking order) perceived as empty; if every drawer looked
# occupied, take the least-occupied one.
choice = None
for i in range(3):
    if occupied[i] is False:
        choice = i
        break
known = [s for s in occ if s is not None]
if choice is None and known:
    m = min(known)
    for i in range(3):
        if occ[i] is not None and occ[i] == m:
            choice = i
            break
if choice is None:
    choice = 1
    log("occupancy unknown for all drawers; defaulting to the middle drawer")
log("CHOSEN DRAWER:", names[choice], "occupancy", occ)
report["chosen"] = names[choice]

# ---- re-open the chosen drawer and leave it open
opened = open_drawer(choice)
do_open()
open_handle = opened
back = vadd(opened, vscale(approach, -0.07))
goto(back, H_Q, "leave handle", tol=0.02, steps=100, retries=0)

top_z = drawer_info[0]["z"]
transit_z = top_z + 0.065
up = [back[0], back[1], transit_z]
goto(up, H_Q, "rise", tol=0.02, steps=150, retries=0)

# ---- butter: re-localize (arm is away from the table centre now)
b2 = butter_candidates()
if b2 is not None and butter is not None:
    dxy = math.sqrt((b2["mx"] - butter["mx"]) ** 2 + (b2["my"] - butter["my"]) ** 2)
    log("butter re-localized, shift", round(dxy, 3))
    if dxy < 0.08:
        butter = b2
elif b2 is not None:
    butter = b2
if butter is None:
    raise ValueError("butter not localized")

theta, ratio = principal_yaw(butter["pts"])
if ratio < 1.3:
    theta = 0.0
# closing direction perpendicular to the long axis
close_axis = [-math.sin(theta), math.cos(theta), 0.0]
cur_pos, cur_q = eef()
TD_home = gripper_quat([0.0, 0.0, -1.0], close_axis, home_q)
log("butter yaw", round(math.degrees(theta), 1), "ratio", round(ratio, 2), "quat", [round(v, 3) for v in TD_home])

# grasp height: middle of the package's visible height span (its side and top faces)
grasp_z = 0.5 * (butter["z10"] + butter["z90"])
if grasp_z < butter["z10"] + 0.003:
    grasp_z = butter["z10"] + 0.003
above_b = [butter["mx"], butter["my"], transit_z]
goto(above_b, TD_home, "above butter", tol=0.015, steps=300)
pre_b = [butter["mx"], butter["my"], grasp_z + 0.08]
goto(pre_b, TD_home, "pre butter", tol=0.01, steps=150)
goto([butter["mx"], butter["my"], grasp_z], TD_home, "butter grasp", tol=0.006, steps=120)
do_close()
lift = [butter["mx"], butter["my"], transit_z]
line([butter["mx"], butter["my"], grasp_z], lift, TD_home, 2, "lift butter", tol=0.015, steps=120)

# verify: if a flat package is still lying where the butter was, the grasp missed
check = butter_candidates()
if check is not None:
    dxy = math.sqrt((check["mx"] - butter["mx"]) ** 2 + (check["my"] - butter["my"]) ** 2)
    still = dxy < 0.05 and check["z90"] < butter["z90"] + 0.015
    log("grasp check: candidate shift", round(dxy, 3), "z90", round(check["z90"], 3), "still on table:", still)
    if still and STEPS[0] < 2000:
        butter = check
        grasp_z = 0.5 * (butter["z10"] + butter["z90"])
        if grasp_z < butter["z10"] + 0.003:
            grasp_z = butter["z10"] + 0.003
        do_open()
        goto([butter["mx"], butter["my"], grasp_z + 0.08], TD_home, "pre butter retry", tol=0.01, steps=150)
        goto([butter["mx"], butter["my"], grasp_z], TD_home, "butter grasp retry", tol=0.006, steps=120)
        do_close()
        lift = [butter["mx"], butter["my"], transit_z]
        line([butter["mx"], butter["my"], grasp_z], lift, TD_home, 2, "lift butter retry", tol=0.015, steps=120)

# ---- place into the opened drawer: butter long axis along the drawer depth so the hand's
#      wide side runs across the drawer and stays clear of the cabinet face.
inside = vadd(open_handle, vscale(approach, 0.10))
place_z = drawer_info[choice]["z"] + 0.015
cur_pos, cur_q = eef()
across = cross([0.0, 0.0, 1.0], approach)  # horizontal, perpendicular to the drawer depth
P_Q = gripper_quat([0.0, 0.0, -1.0], across, cur_q)
log("place target", [round(v, 3) for v in inside[:2]], round(place_z, 3), "quat", [round(v, 3) for v in P_Q])
# turn the wrist in place (high above the table, away from the cabinet), then translate
goto(lift, P_Q, "turn wrist", tol=0.02, steps=200, retries=0)
over = [inside[0], inside[1], transit_z]
line(lift, over, P_Q, 5, "transit", tol=0.015, steps=150)
line(over, [inside[0], inside[1], place_z], P_Q, 2, "lower butter", tol=0.01, steps=120)
do_open()
pos, q = eef()
goto([pos[0], pos[1], pos[2] + 0.08], P_Q, "withdraw", tol=0.02, steps=80, retries=0)

report["total_steps"] = STEPS[0]
log("DONE total steps", STEPS[0])
result = report

import math

# T14 CookiesChocolateDrawers: open the top drawer, drop cookies in, close it,
# open the drawer below, drop chocolate in. Every pose is derived at runtime from
# perception (agentview + wrist RGB-D) and the measured robot state.

LOG = []
STATE = {"steps": 0, "moves": 0}
STEP_BUDGET = 2450


def log(*parts):
    text = " ".join(str(p) for p in parts)
    LOG.append(text)
    print(text)


# ---------------------------------------------------------------- vector math
def vadd(a, b):
    return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]


def vsub(a, b):
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]


def vscale(a, s):
    return [a[0] * s, a[1] * s, a[2] * s]


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def norm(a):
    return math.sqrt(dot(a, a))


def unit(a):
    n = norm(a)
    if n < 1e-9:
        return [0.0, 0.0, 0.0]
    return [a[0] / n, a[1] / n, a[2] / n]


def matmul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def col(R, i):
    return [R[0][i], R[1][i], R[2][i]]


def quat_to_mat(q):
    w, x, y, z = [float(v) for v in q]
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ]


def mat_to_quat(R):
    tr = R[0][0] + R[1][1] + R[2][2]
    if tr > 0:
        S = math.sqrt(tr + 1.0) * 2
        w = 0.25 * S
        x = (R[2][1] - R[1][2]) / S
        y = (R[0][2] - R[2][0]) / S
        z = (R[1][0] - R[0][1]) / S
    elif R[0][0] > R[1][1] and R[0][0] > R[2][2]:
        S = math.sqrt(1.0 + R[0][0] - R[1][1] - R[2][2]) * 2
        w = (R[2][1] - R[1][2]) / S
        x = 0.25 * S
        y = (R[0][1] + R[1][0]) / S
        z = (R[0][2] + R[2][0]) / S
    elif R[1][1] > R[2][2]:
        S = math.sqrt(1.0 + R[1][1] - R[0][0] - R[2][2]) * 2
        w = (R[0][2] - R[2][0]) / S
        x = (R[0][1] + R[1][0]) / S
        y = 0.25 * S
        z = (R[1][2] + R[2][1]) / S
    else:
        S = math.sqrt(1.0 + R[2][2] - R[0][0] - R[1][1]) * 2
        w = (R[1][0] - R[0][1]) / S
        x = (R[0][2] + R[2][0]) / S
        y = (R[1][2] + R[2][1]) / S
        z = 0.25 * S
    n = math.sqrt(w * w + x * x + y * y + z * z)
    q = [w / n, x / n, y / n, z / n]
    if q[0] < 0:
        q = [-v for v in q]
    return q


def axis_angle_mat(k, th):
    k = unit(k)
    c = math.cos(th)
    s = math.sin(th)
    t = 1 - c
    x, y, z = k
    return [
        [c + x * x * t, x * y * t - z * s, x * z * t + y * s],
        [y * x * t + z * s, c + y * y * t, y * z * t - x * s],
        [z * x * t - y * s, z * y * t + x * s, c + z * z * t],
    ]


def rot_z(psi):
    c = math.cos(psi)
    s = math.sin(psi)
    return [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]


def signed_angle_z(p, q):
    return math.atan2(p[0] * q[1] - p[1] * q[0], p[0] * q[0] + p[1] * q[1])


def wrap_pi(a):
    while a > math.pi:
        a -= 2 * math.pi
    while a <= -math.pi:
        a += 2 * math.pi
    return a


def quantile(values, fraction):
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return 0.0
    idx = int(round((len(ordered) - 1) * fraction))
    return ordered[max(0, min(len(ordered) - 1, idx))]


def median(values):
    return quantile(values, 0.5)


UP = [0.0, 0.0, 1.0]
DOWN = [0.0, 0.0, -1.0]


# ---------------------------------------------------------------- robot state
def eef_pose():
    st = get_robot_state()
    p = st.end_effector_poses["primary"]
    return [float(v) for v in p.position], [float(v) for v in p.quaternion_wxyz]


STATE0 = get_robot_state()
BASE = STATE0.base_frame
HOME_POS, HOME_Q = eef_pose()
R_HOME = quat_to_mat(HOME_Q)
# Clean the home orientation so the approach axis points exactly down.
z_home = col(R_HOME, 2)
k_fix = cross(z_home, DOWN)
if norm(k_fix) > 1e-6:
    ang_fix = math.acos(max(-1.0, min(1.0, dot(unit(z_home), DOWN))))
    R0C = matmul(axis_angle_mat(k_fix, ang_fix), R_HOME)
else:
    R0C = R_HOME
FINGER_HOME = unit([col(R0C, 1)[0], col(R0C, 1)[1], 0.0])
log("home pos", [round(v, 3) for v in HOME_POS], "home q", [round(v, 3) for v in HOME_Q], "frame", BASE)


def R_topdown(finger_dir):
    """Gripper pointing down, fingers closing along +-finger_dir (horizontal)."""
    f = unit([finger_dir[0], finger_dir[1], 0.0])
    psi = wrap_pi(signed_angle_z(FINGER_HOME, f))
    if psi > math.pi / 2:
        psi -= math.pi
    if psi < -math.pi / 2:
        psi += math.pi
    return matmul(rot_z(psi), R0C)


def R_horizontal(approach):
    """Gripper pointing along horizontal `approach`, fingers closing vertically."""
    a = unit([approach[0], approach[1], 0.0])
    target = [-a[0], -a[1], 0.0]
    psi = wrap_pi(signed_angle_z(FINGER_HOME, target))
    if psi > math.pi / 2:
        psi -= math.pi
    if psi < -math.pi / 2:
        psi += math.pi
    R_yaw = matmul(rot_z(psi), R0C)
    return matmul(axis_angle_mat(cross(DOWN, a), math.pi / 2), R_yaw)


# ---------------------------------------------------------------- motion
CUROBO = None
CUROBO_INT = None
try:
    CUROBO = MotionStrategy(trajectory_planner="curobo")
except Exception as exc:
    log("curobo strategy unavailable", exc)
try:
    CUROBO_INT = MotionStrategy(pose_planner="curobo-integrated")
except Exception as exc:
    log("curobo-integrated strategy unavailable", exc)


def result_info(res):
    ok = False
    steps = 0
    status = "?"
    try:
        ok = bool(res.ok)
    except Exception:
        ok = False
    try:
        steps = int(res.steps_executed)
    except Exception:
        steps = 0
    try:
        status = str(res.status)
    except Exception:
        status = "?"
    return ok, steps, status


def run_pose(pose, tol, max_steps, strat):
    if strat is None:
        return move_to_pose(pose, tolerance=tol, max_steps=max_steps)
    return move_to_pose(pose, tolerance=tol, max_steps=max_steps, strategy=strat)


def eef_error(pos):
    try:
        p, q = eef_pose()
        return norm(vsub(p, pos)), p
    except Exception:
        return 1.0, None


def move(pos, R, label, tol=0.015, max_steps=200, planned=False, retry=True, accept=0.03):
    """Free-space move. Escalates the step cap, then the planner, only when nothing moved."""
    pose = Pose([float(v) for v in pos], mat_to_quat(R), BASE)
    attempts = []
    if planned and CUROBO is not None:
        attempts.append(("curobo", CUROBO, max_steps))
    attempts.append(("interp", None, max_steps))
    attempts.append(("interp-long", None, int(max_steps * 2.5)))
    if not planned and CUROBO is not None:
        attempts.append(("curobo", CUROBO, int(max_steps * 2.5)))
    if CUROBO_INT is not None:
        attempts.append(("curobo-int", CUROBO_INT, int(max_steps * 2.5)))
    for name, strat, cap in attempts:
        if STATE["steps"] > STEP_BUDGET:
            log("move", label, "skipped: step budget")
            return False
        try:
            res = run_pose(pose, tol, cap, strat)
        except Exception as exc:
            log("move", label, name, "exception", exc)
            continue
        ok, steps, status = result_info(res)
        STATE["steps"] += steps
        STATE["moves"] += 1
        err, p = eef_error(pos)
        log("move", label, name, "ok", ok, "steps", steps, "status", status, "err", round(err, 3), "total", STATE["steps"])
        if ok or err < accept:
            return True
        if steps > 0:
            if retry:
                try:
                    res = run_pose(pose, tol, cap, strat)
                    ok, steps, status = result_info(res)
                    STATE["steps"] += steps
                    err, p = eef_error(pos)
                    log("move", label, name, "retry ok", ok, "steps", steps, "err", round(err, 3), "total", STATE["steps"])
                    return ok or err < accept
                except Exception as exc:
                    log("move retry exception", exc)
            return False
    return False


def ik_ok(pos, R):
    try:
        res = solve_ik(Pose([float(v) for v in pos], mat_to_quat(R), BASE))
        return bool(res.ok)
    except Exception as exc:
        log("solve_ik exception", exc)
        return True


def choose_R(positions, options, label):
    """First orientation for which IK solves at every listed position."""
    for i, R in enumerate(options):
        if all(ik_ok(p, R) for p in positions):
            log("orientation", label, "option", i)
            return R
    log("orientation", label, "no option passed IK; using option 0")
    return options[0]


def flip_about(R, axis):
    return matmul(axis_angle_mat(axis, math.pi), R)


def contact_move(pos, R, label, max_steps=120):
    """Interpolated move where contact is intended (pull / push / insert). No collision planning."""
    pose = Pose([float(v) for v in pos], mat_to_quat(R), BASE)
    for cap in (max_steps, max_steps * 3):
        try:
            res = run_pose(pose, 0.02, cap, None)
        except Exception as exc:
            log("contact", label, "exception", exc)
            continue
        ok, steps, status = result_info(res)
        STATE["steps"] += steps
        STATE["moves"] += 1
        err, p = eef_error(pos)
        log("contact", label, "ok", ok, "steps", steps, "status", status, "err", round(err, 3), "total", STATE["steps"])
        if steps > 0 or ok:
            return ok or err < 0.03
    return False


def segmented_line(start, end, R, label, pieces):
    for i in range(1, pieces + 1):
        f = float(i) / pieces
        contact_move(vadd(start, vscale(vsub(end, start), f)), R, label + str(i))


def grip(close):
    try:
        res = close_gripper() if close else open_gripper()
        ok, steps, status = result_info(res)
        STATE["steps"] += steps
        log("gripper", "close" if close else "open", ok, steps, status, "total", STATE["steps"])
    except Exception as exc:
        log("gripper exception", exc)


# ---------------------------------------------------------------- perception
def camera_names():
    agent = "agentview"
    wrist = "wrist"
    try:
        obs = get_observation()
        names = [str(n) for n in obs.cameras.keys()]
        log("cameras", names)
        for n in names:
            if "agent" in n:
                agent = n
        for n in names:
            if "wrist" in n or "hand" in n:
                wrist = n
    except Exception as exc:
        log("camera list failed", exc)
    return agent, wrist


AGENT, WRIST = camera_names()


def cand_score(sset, cand, i):
    try:
        return float(cand.score)
    except Exception:
        pass
    try:
        return float(sset.scores[i])
    except Exception:
        pass
    return 1.0 - 0.05 * i


def cloud_points(cand, camera, cap=5000):
    pc = None
    try:
        pc = mask_to_point_cloud(cand, camera, target_frame=BASE)
    except Exception as exc:
        try:
            pc = mask_to_point_cloud(cand.mask, camera, target_frame=BASE)
        except Exception as exc2:
            log("mask_to_point_cloud failed", exc, exc2)
            return []
    try:
        raw = pc.points
        n = len(raw)
    except Exception:
        return []
    stride = 1
    if n > cap:
        stride = int(n / cap) + 1
    pts = []
    i = 0
    while i < n:
        p = raw[i]
        x = float(p[0])
        y = float(p[1])
        z = float(p[2])
        if x == x and y == y and z == z:
            pts.append([x, y, z])
        i += stride
    return pts


def localize_fallback(camera, prompt):
    try:
        loc = localize_object(prompt, camera_name=camera, target_frame=BASE)
        if not bool(loc.ok):
            return None
        pts = []
        for p in loc.point_cloud.points:
            pts.append([float(p[0]), float(p[1]), float(p[2])])
        if len(pts) < 4:
            return None
        c = [median([p[0] for p in pts]), median([p[1] for p in pts]), median([p[2] for p in pts])]
        log("localize_object fallback", camera, prompt, "n", len(pts), "median", [round(v, 3) for v in c])
        return {"prompt": prompt, "score": 0.5, "pts": pts, "center": c}
    except Exception as exc:
        log("localize_object fallback failed", camera, prompt, exc)
        return None


def segment_candidates(camera, prompts, max_cands=6, stop_on_first=False):
    out = []
    for prompt in prompts:
        try:
            sset = segment_text(camera, prompt)
        except Exception as exc:
            log("segment_text exception", camera, prompt, exc)
            alt = localize_fallback(camera, prompt)
            if alt is not None:
                out.append(alt)
            continue
        try:
            okay = bool(sset.ok)
            cands = list(sset.segmentations)
        except Exception as exc:
            log("segment_text bad result", camera, prompt, exc)
            continue
        if not okay or not cands:
            log("segment", camera, prompt, "no candidates")
            alt = localize_fallback(camera, prompt)
            if alt is not None:
                out.append(alt)
                if stop_on_first:
                    break
            continue
        found = 0
        for i, cand in enumerate(cands[:max_cands]):
            score = cand_score(sset, cand, i)
            pts = cloud_points(cand, camera)
            if len(pts) < 4:
                continue
            c = [median([p[0] for p in pts]), median([p[1] for p in pts]), median([p[2] for p in pts])]
            log("segment", camera, prompt, i, "score", round(score, 3), "n", len(pts), "median", [round(v, 3) for v in c])
            out.append({"prompt": prompt, "score": score, "pts": pts, "center": c})
            found += 1
        if stop_on_first and found:
            break
    return out


def trim(pts, radius):
    if not pts:
        return pts
    c = [median([p[0] for p in pts]), median([p[1] for p in pts]), median([p[2] for p in pts])]
    kept = [p for p in pts if abs(p[0] - c[0]) < radius and abs(p[1] - c[1]) < radius and abs(p[2] - c[2]) < radius]
    return kept if len(kept) >= 4 else pts


def z_clusters(pts, gap, min_pts):
    order = sorted([(p[2], i) for i, p in enumerate(pts)])
    ordered = [pts[i] for zv, i in order]
    clusters = []
    cur = []
    for p in ordered:
        if cur and p[2] - cur[-1][2] > gap:
            if len(cur) >= min_pts:
                clusters.append(cur)
            cur = []
        cur.append(p)
    if len(cur) >= min_pts:
        clusters.append(cur)
    return clusters


# ---------------------------------------------------------------- scene model
def find_cabinet():
    best = None
    for prompt in ["cabinet with drawers", "dark wooden drawer cabinet", "chest of drawers", "cabinet"]:
        cands = segment_candidates(AGENT, [prompt], max_cands=4)
        for c in cands:
            pts = c["pts"]
            if len(pts) < 50:
                continue
            reach = math.sqrt((c["center"][0] - HOME_POS[0]) ** 2 + (c["center"][1] - HOME_POS[1]) ** 2)
            if reach > 1.0:
                log("cabinet candidate too far", round(reach, 2))
                continue
            zs = [p[2] for p in pts]
            height = quantile(zs, 0.95) - quantile(zs, 0.05)
            if height < 0.08:
                continue
            key = c["score"] * math.sqrt(len(pts))
            if best is None or key > best[0]:
                best = (key, c)
        if best is not None:
            break
    if best is None:
        log("cabinet not found")
        return None
    pts = trim(best[1]["pts"], 0.35)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    zs = [p[2] for p in pts]
    cab = {
        "pts": pts,
        "center": [median(xs), median(ys), median(zs)],
        "lo": [quantile(xs, 0.02), quantile(ys, 0.02), quantile(zs, 0.02)],
        "hi": [quantile(xs, 0.98), quantile(ys, 0.98), quantile(zs, 0.98)],
    }
    log("cabinet", best[1]["prompt"], "center", [round(v, 3) for v in cab["center"]], "lo", [round(v, 3) for v in cab["lo"]], "hi", [round(v, 3) for v in cab["hi"]])
    return cab


def near_box(c, lo, hi, margin):
    return all(lo[i] - margin <= c[i] <= hi[i] + margin for i in range(3))


def agent_handles(cab):
    cands = segment_candidates(AGENT, ["drawer handle", "handle"], max_cands=8)
    pts = []
    for c in cands:
        if cab is not None and not near_box(c["center"], cab["lo"], cab["hi"], 0.06):
            continue
        cp = c["pts"]
        xs = [p[0] for p in cp]
        ys = [p[1] for p in cp]
        zs = [p[2] for p in cp]
        if quantile(xs, 0.95) - quantile(xs, 0.05) > 0.3 or quantile(ys, 0.95) - quantile(ys, 0.05) > 0.3:
            continue
        if quantile(zs, 0.95) - quantile(zs, 0.05) > 0.25:
            continue
        pts.extend(cp)
    return pts


def snap_axis(v):
    v = unit([v[0], v[1], 0.0])
    best = None
    for ax in ([1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0]):
        d = dot(v, ax)
        if best is None or d > best[0]:
            best = (d, ax)
    if best[0] > math.cos(math.radians(35)):
        return best[1]
    return v


AXES = ([1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0])


def pull_direction(cab, hpts):
    """Horizontal axis along which the handles are the front-most part of the cabinet."""
    best = None
    if len(hpts) >= 4:
        for ax in AXES:
            th = median([dot(p, ax) for p in hpts])
            tc = quantile([dot(p, ax) for p in cab["pts"]], 0.9)
            score = th - tc
            log("axis", ax, "handle-front score", round(score, 3))
            if best is None or score > best[0]:
                best = (score, ax)
        if best[0] > 0.0:
            return best[1]
        log("no axis with protruding handles; fall back to robot-facing face")
    best = None
    to_robot = vsub(HOME_POS, cab["center"])
    for ax in AXES:
        score = dot(to_robot, ax)
        if best is None or score > best[0]:
            best = (score, ax)
    return best[1]


def handle_frame(d):
    lat = unit(cross(UP, d))
    return lat


def summarize_handle(pts, d):
    """Return (lateral centre, bar-front depth t, centre z) of a handle cluster."""
    lat = handle_frame(d)
    ts = [dot(p, d) for p in pts]
    us = [dot(p, lat) for p in pts]
    zs = [p[2] for p in pts]
    t_front = quantile(ts, 0.6)
    u = 0.5 * (quantile(us, 0.05) + quantile(us, 0.95))
    return {"u": u, "t": t_front, "z": median(zs), "n": len(pts),
            "ulen": quantile(us, 0.95) - quantile(us, 0.05)}


def handle_point(h, d, depth_offset):
    """Point at the handle centre, `depth_offset` behind the bar front (into the cabinet)."""
    lat = handle_frame(d)
    horiz = vadd(vscale(lat, h["u"]), vscale(d, h["t"] - depth_offset))
    return [horiz[0], horiz[1], h["z"]]


def handle_clusters(pts, d):
    """Split handle-labelled points into individual handles by height."""
    if len(pts) < 4:
        return []
    ts = [dot(p, d) for p in pts]
    tmax = quantile(ts, 0.97)
    front = [p for p in pts if dot(p, d) > tmax - 0.015]
    out = []
    for cl in z_clusters(front, 0.012, 3):
        zr = cl[-1][2] - cl[0][2]
        if zr > 0.045:
            continue
        out.append(summarize_handle(cl, d))
    order = sorted([(-h["z"], i) for i, h in enumerate(out)])
    return [out[i] for zv, i in order]


def wrist_handles(d, ref, win_t=0.06):
    cands = segment_candidates(WRIST, ["drawer handle", "handle"], max_cands=8)
    pts = []
    lat = handle_frame(d)
    for c in cands:
        cp = []
        for p in c["pts"]:
            if abs(dot(p, d) - ref["t"]) < win_t and abs(dot(p, lat) - ref["u"]) < 0.15 and abs(p[2] - ref["z"]) < 0.2:
                cp.append(p)
        if len(cp) >= 4:
            pts.extend(cp)
    hs = handle_clusters(pts, d)
    log("wrist handles", [(round(h["u"], 3), round(h["t"], 3), round(h["z"], 3), h["n"]) for h in hs])
    return hs


def localize_box(prompts, avoid, cab):
    best = None
    for prompt in prompts:
        best = best_box(segment_candidates(AGENT, [prompt], max_cands=5), avoid, cab)
        if best is not None:
            break
    if best is None:
        return None
    return box_geometry(best[1], best[2]["prompt"])


def best_box(cands, avoid, cab):
    best = None
    for c in cands:
        pts = trim(c["pts"], 0.08)
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        zs = [p[2] for p in pts]
        if quantile(xs, 0.95) - quantile(xs, 0.05) > 0.2 or quantile(ys, 0.95) - quantile(ys, 0.05) > 0.2:
            continue
        if quantile(zs, 0.95) - quantile(zs, 0.05) > 0.08:
            continue
        cen = [median(xs), median(ys), median(zs)]
        if cab is not None and near_box(cen, cab["lo"], cab["hi"], 0.02):
            continue
        if avoid is not None and norm(vsub(cen, avoid)[:2] + [0.0]) < 0.04:
            continue
        key = c["score"]
        if best is None or key > best[0]:
            best = (key, pts, c)
    return best


def box_geometry(pts, label):
    zs = [p[2] for p in pts]
    top = quantile(zs, 0.9)
    face = [p for p in pts if p[2] > top - 0.008]
    if len(face) < 4:
        face = pts
    xs = [p[0] for p in face]
    ys = [p[1] for p in face]
    cx = 0.5 * (quantile(xs, 0.05) + quantile(xs, 0.95))
    cy = 0.5 * (quantile(ys, 0.05) + quantile(ys, 0.95))
    # principal axes of the top face
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    sxx = sum((x - mx) ** 2 for x in xs) / len(xs)
    syy = sum((y - my) ** 2 for y in ys) / len(ys)
    sxy = sum((xs[i] - mx) * (ys[i] - my) for i in range(len(xs))) / len(xs)
    tr = sxx + syy
    det = sxx * syy - sxy * sxy
    disc = math.sqrt(max(0.0, tr * tr / 4 - det))
    l1 = tr / 2 + disc
    l2 = max(1e-12, tr / 2 - disc)
    major_ang = 0.5 * math.atan2(2 * sxy, sxx - syy)
    if math.sqrt(l1 / l2) > 1.5:
        finger = [-math.sin(major_ang), math.cos(major_ang), 0.0]  # minor axis
    else:
        spread_x = quantile(xs, 0.95) - quantile(xs, 0.05)
        spread_y = quantile(ys, 0.95) - quantile(ys, 0.05)
        finger = [0.0, 1.0, 0.0] if spread_y <= spread_x else [1.0, 0.0, 0.0]
    g = {"center": [cx, cy, top], "top": top, "finger": finger, "n": len(pts), "label": label}
    log("box", label, "center", [round(v, 3) for v in g["center"]], "finger", [round(v, 2) for v in finger], "elong", round(math.sqrt(l1 / l2), 2))
    return g


def refine_box_wrist(prompts, est):
    cands = segment_candidates(WRIST, prompts, max_cands=4, stop_on_first=True)
    best = None
    for c in cands:
        pts = trim(c["pts"], 0.08)
        g = box_geometry(pts, "wrist-" + c["prompt"])
        dxy = math.sqrt((g["center"][0] - est["center"][0]) ** 2 + (g["center"][1] - est["center"][1]) ** 2)
        if dxy > 0.05 or abs(g["top"] - est["top"]) > 0.03:
            continue
        key = c["score"] - 2.0 * dxy
        if best is None or key > best[0]:
            best = (key, g)
    if best is None:
        log("wrist refine failed; keep agentview estimate")
        return est
    return best[1]


# ---------------------------------------------------------------- skills
STANDOFF = 0.08          # pre-grasp distance in front of a handle
GRASP_DEPTH = 0.020      # eef behind the bar front when grasping a handle
PULL = 0.16              # drawer travel commanded
DROP_ABOVE_HANDLE = 0.11 # release height above the drawer's handle
BOX_GRASP_BELOW_TOP = 0.012


def handle_now(h, d, travel):
    """Wrist re-detection of handle `h` after the drawer may have moved by up to `travel` along d."""
    ref = {"u": h["u"], "t": h["t"] + 0.5 * travel, "z": h["z"]}
    hs = wrist_handles(d, ref, win_t=0.5 * abs(travel) + 0.05)
    same = [x for x in hs if abs(x["z"] - h["z"]) < 0.02]
    if not same:
        return None
    order = sorted([(abs(x["z"] - h["z"]), i) for i, x in enumerate(same)])
    return same[order[0][1]]


def grasp_handle_and_pull(h, d, R_h, pull, origin=None, attempt=0):
    grasp = handle_point(h, d, GRASP_DEPTH)
    pre = vadd(grasp, vscale(d, STANDOFF))
    grip(False)
    move(pre, R_h, "handle-pre", tol=0.01, max_steps=200)
    contact_move(grasp, R_h, "handle-in", max_steps=100)
    grip(True)
    p_grasp, q_unused = eef_pose()
    if origin is None:
        origin = {"h": h, "grasp_measured": p_grasp}
    target = vadd(grasp, vscale(d, pull))
    segmented_line(grasp, target, R_h, "pull", 2)
    p_pulled, q_unused2 = eef_pose()
    log("pull eef travel", round(dot(vsub(p_pulled, p_grasp), d), 3), "eef", [round(v, 3) for v in p_pulled])
    grip(False)
    back = vadd(p_pulled, vscale(d, STANDOFF))
    contact_move(back, R_h, "retreat", max_steps=100)
    h0 = origin["h"]
    seen = handle_now(h0, d, PULL)
    pulled_pt = p_pulled
    opened = dot(vsub(p_pulled, origin["grasp_measured"]), d)
    if seen is not None:
        opened = seen["t"] - h0["t"]
        pulled_pt = handle_point(seen, d, GRASP_DEPTH)
        log("drawer opened by (wrist)", round(opened, 3))
        if opened < 0.6 * PULL and attempt == 0 and STATE["steps"] < 1700:
            log("drawer not open enough; re-grasp and pull again")
            return grasp_handle_and_pull(seen, d, R_h, max(0.04, PULL - max(0.0, opened)), origin, 1)
    else:
        log("handle not re-detected; trusting eef travel", round(opened, 3))
    return {"grasp_measured": origin["grasp_measured"], "pulled": pulled_pt, "moved": opened, "h0": h0}


def pick_box(prompts, g, transit_z):
    R_g = R_topdown(g["finger"])
    c = g["center"]
    move([c[0], c[1], transit_z], R_g, "box-above", tol=0.02, max_steps=250)
    hover_z = g["top"] + 0.10
    move([c[0], c[1], hover_z], R_g, "box-hover", tol=0.01, max_steps=150)
    g2 = refine_box_wrist(prompts, g)
    R_g = R_topdown(g2["finger"])
    c = g2["center"]
    grasp_z = g2["top"] - BOX_GRASP_BELOW_TOP
    grip(False)
    shift = math.sqrt((c[0] - g["center"][0]) ** 2 + (c[1] - g["center"][1]) ** 2)
    if shift > 0.006:
        move([c[0], c[1], hover_z], R_g, "box-hover2", tol=0.01, max_steps=100, retry=False)
    contact_move([c[0], c[1], grasp_z], R_g, "box-grasp", max_steps=100)
    grip(True)
    contact_move([c[0], c[1], hover_z], R_g, "box-lift", max_steps=100)
    move([c[0], c[1], transit_z], R_g, "box-transit-up", tol=0.02, max_steps=150)
    return R_g


def drop_in_drawer(R_g, drawer, d, handle_z, transit_z):
    inward = 0.5 * max(0.05, drawer["moved"]) + 0.02
    spot = vsub(drawer["pulled"], vscale(d, inward))
    release_z = handle_z + DROP_ABOVE_HANDLE
    move([spot[0], spot[1], release_z], R_g, "drawer-release", tol=0.015, max_steps=250)
    grip(False)
    move([spot[0], spot[1], transit_z], R_g, "drawer-up", tol=0.02, max_steps=120, retry=False)
    return spot


def push_once(p, closed, d, R_h):
    pre = vadd(p, vscale(d, STANDOFF))
    move(pre, R_h, "close-pre", tol=0.01, max_steps=200)
    contact_move(p, R_h, "close-in", max_steps=100)
    grip(True)
    segmented_line(p, closed, R_h, "push", 2)
    p_end, q_unused = eef_pose()
    log("push end", [round(v, 3) for v in p_end], "remaining", round(dot(vsub(p_end, closed), d), 3))
    grip(False)
    contact_move(vadd(p_end, vscale(d, STANDOFF)), R_h, "close-retreat", max_steps=100)


def push_drawer_closed(drawer, d, R_h, transit_z, R_now):
    p = drawer["pulled"]
    stage = vadd(p, vscale(d, STANDOFF + 0.03))
    move([stage[0], stage[1], transit_z], R_now, "close-stage", tol=0.02, max_steps=200)
    closed = vsub(drawer["grasp_measured"], vscale(d, 0.005))
    push_once(p, closed, d, R_h)
    h0 = drawer["h0"]
    seen = handle_now(h0, d, max(0.0, drawer["moved"]))
    if seen is not None:
        left = seen["t"] - h0["t"]
        log("drawer still open by (wrist)", round(left, 3))
        if left > 0.03 and STATE["steps"] < 2000:
            push_once(handle_point(seen, d, GRASP_DEPTH), closed, d, R_h)


# ---------------------------------------------------------------- main
def main(report):
    report["task"] = get_task_context().language
    log("task:", report["task"])

    cab = find_cabinet()
    # Boxes are localized now, from home, while the agentview is unobstructed.
    cookie_prompts = ["cookies box", "box of cookies", "cookies"]
    choc_prompts = ["chocolate pudding box", "chocolate box", "chocolate"]
    cookie = localize_box(cookie_prompts, None, cab)
    choc = localize_box(choc_prompts, cookie["center"] if cookie else None, cab)
    hpts = agent_handles(cab)
    log("agentview handle points", len(hpts))

    # Pull direction: horizontal, out of the cabinet face. From the cabinet body to its handles.
    if cab is None:
        raise ValueError("cabinet not localized")
    d = pull_direction(cab, hpts)
    log("pull direction", [round(v, 3) for v in d])
    R_h_default = R_horizontal([-d[0], -d[1], 0.0])

    # Coarse top handle from agentview.
    a_hs = handle_clusters(hpts, d) if hpts else []
    log("agent handles", [(round(h["u"], 3), round(h["t"], 3), round(h["z"], 3), h["n"]) for h in a_hs])
    lat = handle_frame(d)
    cab_t = [dot(p, d) for p in cab["pts"]]
    cab_u = [dot(p, lat) for p in cab["pts"]]
    cab_top = cab["hi"][2]
    if a_hs:
        coarse = dict(a_hs[0])
    else:
        coarse = {"u": 0.5 * (quantile(cab_u, 0.05) + quantile(cab_u, 0.95)), "t": quantile(cab_t, 0.97),
                  "z": cab_top - 0.2 * (cab["hi"][2] - cab["lo"][2]), "n": 0}
        log("no agentview handles; coarse from cabinet body")
    transit_z = cab_top + 0.12
    depth = quantile(cab_t, 0.97) - quantile(cab_t, 0.03)
    pull = PULL
    if depth > 0.1:
        pull = min(PULL, 0.9 * depth)
    log("cab top", round(cab_top, 3), "depth", round(depth, 3), "pull", round(pull, 3), "transit z", round(transit_z, 3))

    # Look at the handles with the wrist camera from in front of the coarse top handle.
    look = vadd(handle_point(coarse, d, 0.0), vscale(d, STANDOFF + 0.02))
    g_pt = handle_point(coarse, d, GRASP_DEPTH)
    pulled_pt = vadd(g_pt, vscale(d, pull))
    R_h = choose_R([look, g_pt, pulled_pt], [R_h_default, flip_about(R_h_default, [-d[0], -d[1], 0.0])], "handle")
    move(look, R_h, "look-handles", tol=0.015, max_steps=250, planned=False)
    w_hs = wrist_handles(d, coarse)
    w_hs = [h for h in w_hs if h["z"] < cab_top + 0.01]
    if w_hs:
        top = w_hs[0]
    else:
        top = coarse
        top["t"] = coarse["t"]
    log("top handle", round(top["u"], 3), round(top["t"], 3), round(top["z"], 3))
    lower = [h for h in w_hs if h["z"] < top["z"] - 0.03]
    if not lower:
        lower = [h for h in a_hs if h["z"] < top["z"] - 0.03]
    second = lower[0] if lower else None
    report["handles"] = [[round(h["u"], 3), round(h["t"], 3), round(h["z"], 3)] for h in w_hs]

    # 1) open the top drawer
    top_drawer = grasp_handle_and_pull(top, d, R_h, pull)
    report["top_pulled"] = round(top_drawer["moved"], 3)
    up = vadd(top_drawer["pulled"], vscale(d, STANDOFF))
    move([up[0], up[1], transit_z], R_h, "rise-after-open", tol=0.02, max_steps=150)

    # 2) cookies into the top drawer
    if cookie is None:
        cookie = localize_box(cookie_prompts, None, cab)
    if cookie is None:
        raise ValueError("cookies not localized")
    R_g = pick_box(cookie_prompts, cookie, transit_z)
    drop_in_drawer(R_g, top_drawer, d, top["z"], transit_z)
    report["cookies_dropped"] = True

    # 3) close the top drawer
    push_drawer_closed(top_drawer, d, R_h, transit_z, R_g)

    # 4) open the drawer below
    if second is None:
        look2 = vadd(handle_point(top, d, 0.0), vscale(d, STANDOFF + 0.02))
        look2[2] = top["z"] - 0.06
        move(look2, R_h, "look-lower", tol=0.015, max_steps=150)
        hs2 = [h for h in wrist_handles(d, top) if h["z"] < top["z"] - 0.03]
        if not hs2:
            raise ValueError("second handle not found")
        second = hs2[0]
    else:
        look2 = vadd(handle_point(second, d, 0.0), vscale(d, STANDOFF + 0.02))
        move(look2, R_h, "look-second", tol=0.015, max_steps=150)
        hs2 = [h for h in wrist_handles(d, second) if abs(h["z"] - second["z"]) < 0.03]
        if hs2:
            second = hs2[0]
    log("second handle", round(second["u"], 3), round(second["t"], 3), round(second["z"], 3))
    drawer2 = grasp_handle_and_pull(second, d, R_h, pull)
    report["second_pulled"] = round(drawer2["moved"], 3)
    up2 = vadd(drawer2["pulled"], vscale(d, STANDOFF))
    move([up2[0], up2[1], transit_z], R_h, "rise-after-open2", tol=0.02, max_steps=150)

    # 5) chocolate into the second drawer
    if choc is None:
        choc = localize_box(choc_prompts, None, cab)
    if choc is None:
        raise ValueError("chocolate not localized")
    R_g2 = pick_box(choc_prompts, choc, transit_z)
    drop_in_drawer(R_g2, drawer2, d, second["z"], transit_z)
    report["chocolate_dropped"] = True


report = {}
try:
    main(report)
    report["status"] = "completed"
except Exception as exc:
    report["status"] = "error"
    report["error"] = str(exc)
    log("ERROR", exc)
report["steps"] = STATE["steps"]
report["moves"] = STATE["moves"]
report["log_tail"] = LOG[-40:]
result = report

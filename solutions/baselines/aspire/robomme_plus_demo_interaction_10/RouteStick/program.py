import math

# RouteStick v05 (v04 + pixel fallback for live targets, budget-aware replay speed):
# RouteStick v04 (v03 + faster turns, shorter holds, board wait overlapped with the turn):
# RouteStick v03: transfer the demonstrated route onto the execution layout, at a
# drawing height corrected for the execution stick, with the hand kept tangent to
# the loop when it has to run low between the boards.
#
# The conditioning video shows the stick visiting a contiguous run of the five
# targets, moving each time to the adjacent target along a half loop around the
# board between them.  The execution layout is the demo layout scaled, rotated
# and translated, so a joint replay only works when the layout is unchanged.
# Policy:
#   1. live targets: SAM "target disc" masks -> 3D centres, ordered along the line
#   2. demo targets: whitish pixels of video frame 0 projected with its depth and
#      calibration (pipeline validated on the live frame against SAM)
#   3. demo route: TCP path from the video robot states -> sequence of target visits
#   4. each demo move A->B is mapped to live targets A'->B' with a chord-aligned
#      transform (along-chord scaled, perpendicular clearance kept), solved by IK and
#      replayed at demo speed
#   5. at each arrival: hold for activation, then wait while the next board is
#      displaced from where it was first seen (boards that move on arrival)

GRIP = 0.0
LEAD = 1.5
MAX_TICK_DELTA = 0.06
STEP_BUDGET = 1500
BUDGET_MARGIN = 40
ARRIVAL_HOLD = 12          # ticks held at each target before the next move
BOARD_MOVED = 0.015        # m displacement that counts as a displaced board
BOARD_BACK = 0.010
BOARD_WAIT_MAX = 130        # ticks after arrival (a moving board's cycle is shorter)
VISIT_RADIUS = 0.03
STICK_HEIGHT_GAIN = 0.87   # TCP height change per metre of change in the stick's visible extent (wrist depth)
NEAR_DEPTH = 0.2           # wrist-depth pixels nearer than this are the robot's own tool
TANGENT_DROP = 0.015       # use hand-tangent yaw when the drawing height drops more than this
FLIP_LIFT = 0.04           # lift before turning the hand at a target
FLIP_VERT_TICKS = 8
FLIP_RATE = 0.06           # rad of yaw per tick when turning at a target
DESCEND_STEP = 0.005
DESCEND_MAX_FIRST = 6
DESCEND_MAX_LATER = 2
RED_FRONT_MIN = 12
RED_WRIST_MIN = 80
BOARD_RESERVE = 150        # ticks kept free for moving-board waits when planning speed
MAX_SPEEDUP = 2.0
FORCE_SPEEDUP = None       # debugging only: force a replay speed factor
TARGET_PROMPTS = ("white round target disc", "bullseye target", "round target")
BOARD_PROMPTS = ("rectangular block", "colored block")

report = {"task": None, "mode": None, "notes": []}


def note(msg):
    print(msg)
    if len(report["notes"]) < 80:
        report["notes"].append(str(msg)[:300])


def r3(v):
    return [round(float(x), 3) for x in v]


def dist2(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


def dist3(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def maxabs(a, b):
    m = 0.0
    for i in range(min(len(a), len(b))):
        d = abs(a[i] - b[i])
        if d > m:
            m = d
    return m


def quat_to_mat(q):
    w, x, y, z = q[0], q[1], q[2], q[3]
    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]


# ---------------------------------------------------------------- robot io
def robot_joints():
    st = get_robot_state()
    return [float(v) for v in st.joint_positions["primary"]]


def is_terminal(res):
    for fn in (term_a, term_b):
        try:
            if bool(fn(res)):
                return True
        except Exception:
            pass
    return False


def term_a(r):
    return r.terminated


def term_b(r):
    return r.truncated


EXEC = {"embodiment": None, "ticks": 0, "stopped": False, "mode": None}


def send(target):
    if EXEC["stopped"]:
        return False
    if EXEC["ticks"] >= STEP_BUDGET - 2:
        EXEC["stopped"] = True
        note("step budget reached")
        return False
    tgt = [float(v) for v in target[:7]]
    try:
        if EXEC["mode"] == "plain":
            cmd = ArmCommand("joint_position", tgt, gripper_position=GRIP)
        else:
            cmd = ArmCommand("joint_position", tgt, gripper_position=GRIP, embodiment=EXEC["embodiment"])
        res = step(RobotAction(arms={"primary": cmd}))
    except Exception as exc:
        if EXEC["mode"] is None:
            EXEC["mode"] = "plain"
            note("embodiment ArmCommand failed, plain: " + str(exc)[:150])
            return send(target)
        note("control error: " + str(exc)[:200])
        EXEC["stopped"] = True
        return False
    if EXEC["mode"] is None:
        EXEC["mode"] = "emb"
    EXEC["ticks"] += 1
    if is_terminal(res):
        EXEC["stopped"] = True
        note("episode terminated after " + str(EXEC["ticks"]) + " ticks")
        return False
    return True


def densify(rows, max_delta):
    dense = [rows[0]]
    for i in range(1, len(rows)):
        a = rows[i - 1]
        b = rows[i]
        m = int(math.ceil(maxabs(a, b) / max_delta))
        if m < 1:
            m = 1
        for k in range(1, m + 1):
            t = float(k) / m
            dense.append([a[j] + (b[j] - a[j]) * t for j in range(7)])
    return dense


def sample(dense, t):
    if t <= 0:
        return dense[0]
    if t >= len(dense) - 1:
        return dense[-1]
    i = int(math.floor(t))
    f = t - i
    a = dense[i]
    b = dense[i + 1]
    return [a[j] + (b[j] - a[j]) * f for j in range(7)]


def run_rows(rows):
    """Replay joint rows one per tick (densified), starting from the current state."""
    if not rows:
        return True
    q0 = robot_joints()
    if maxabs(q0, rows[0]) > 0.005:
        rows = [q0] + rows
    dense = densify(rows, MAX_TICK_DELTA)
    k = 0
    while k < len(dense):
        if not send(sample(dense, k + LEAD)):
            return False
        k += 1
    return True


def hold(q, n):
    for i in range(n):
        if not send(q):
            return False
    return True


# ---------------------------------------------------------------- perception
def seg_centers(prompts, zmax, min_pts):
    """Union of SAM candidates over prompts -> list of dicts (center, npts, box)."""
    base = get_robot_state().base_frame
    out = []
    for prompt in prompts:
        try:
            seg = segment_text("front", prompt)
        except Exception as exc:
            note("segment_text error " + prompt + ": " + str(exc)[:120])
            continue
        try:
            cands = list(seg.segmentations)
        except Exception:
            cands = []
        for c in cands:
            try:
                pc = mask_to_point_cloud(c, "front", target_frame=base)
                pts = pc.points
                n = len(pts)
                if n < min_pts:
                    continue
                xs = sorted(float(p[0]) for p in pts)
                ys = sorted(float(p[1]) for p in pts)
                zs = sorted(float(p[2]) for p in pts)
                ctr = [xs[n // 2], ys[n // 2], zs[n // 2]]
                ext = [xs[int(0.95 * (n - 1))] - xs[int(0.05 * (n - 1))],
                       ys[int(0.95 * (n - 1))] - ys[int(0.05 * (n - 1))],
                       zs[int(0.95 * (n - 1))] - zs[int(0.05 * (n - 1))]]
            except Exception as exc:
                continue
            if ctr[2] > zmax:
                continue
            box = None
            try:
                box = [float(v) for v in c.box_xyxy]
            except Exception:
                pass
            dup = False
            for o in out:
                if dist2(o["c"], ctr) < 0.025:
                    dup = True
                    break
            if not dup:
                out.append({"c": ctr, "n": n, "ext": ext, "box": box, "prompt": prompt})
    return out


def line_sort(points):
    """Order points along their dominant axis (base-frame y for this line of targets)."""
    if len(points) < 2:
        return list(points)
    # principal direction from extreme pair
    best = None
    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            d = dist2(points[i], points[j])
            if best is None or d > best[0]:
                best = (d, i, j)
    a = points[best[1]]
    b = points[best[2]]
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    if dy < 0 or (abs(dy) < 1e-9 and dx < 0):
        dx, dy = -dx, -dy
    keyed = sorted([(p[0] * dx + p[1] * dy, i) for i, p in enumerate(points)])
    return [points[i] for kv, i in keyed]


def find_live_targets():
    cands = seg_centers(TARGET_PROMPTS, 0.05, 15)
    # targets are thin discs lying on the table: keep the low, small ones
    flat = []
    for c in cands:
        if c["ext"][2] < 0.03 and c["ext"][0] < 0.08 and c["ext"][1] < 0.08:
            flat.append(c)
    note("live target candidates " + str(len(cands)) + " flat " + str(len(flat)) + ": " + str([r3(c["c"]) for c in flat]))
    pts = [c["c"] for c in flat]
    return line_sort(pts), flat


def find_boards(targets):
    cands = seg_centers(BOARD_PROMPTS, 0.2, 40)
    boards = []
    if len(targets) >= 2:
        a = targets[0]
        b = targets[-1]
        L = dist2(a, b)
        ux = (b[0] - a[0]) / L
        uy = (b[1] - a[1]) / L
        for c in cands:
            p = c["c"]
            s = (p[0] - a[0]) * ux + (p[1] - a[1]) * uy
            d = abs(-(p[0] - a[0]) * uy + (p[1] - a[1]) * ux)
            if -0.05 < s < L + 0.05 and d < 0.10 and c["ext"][2] > 0.03:
                boards.append(c)
    note("boards " + str([r3(c["c"]) for c in boards]))
    return boards


def pixel_targets(cam, z_ref, label):
    """Whitish low pixels of a camera observation projected to the base frame, clustered."""
    try:
        rgb = cam.rgb.tolist()
        dep = cam.depth_m.tolist()
        K = cam.intrinsics.tolist()
        pose = cam.camera_pose
        R = quat_to_mat([float(v) for v in pose.quaternion_wxyz])
        P = [float(v) for v in pose.position]
    except Exception as exc:
        note(label + " pixel_targets unavailable: " + str(exc)[:150])
        return None
    fx, fy, cx, cy = K[0][0], K[1][1], K[0][2], K[1][2]
    H = len(rgb)
    W = len(rgb[0])
    pts = []
    for v in range(H):
        row = rgb[v]
        drow = dep[v]
        for u in range(W):
            px = row[u]
            r = px[0]
            g = px[1]
            b = px[2]
            if r < 165 or g < 165 or b < 165:
                continue
            if max(r, g, b) - min(r, g, b) > 45:
                continue
            d = drow[u]
            try:
                d = float(d[0])
            except Exception:
                d = float(d)
            if not (d > 0.05 and d < 5.0):
                continue
            xc = (u - cx) / fx * d
            yc = (v - cy) / fy * d
            wx = R[0][0] * xc + R[0][1] * yc + R[0][2] * d + P[0]
            wy = R[1][0] * xc + R[1][1] * yc + R[1][2] * d + P[1]
            wz = R[2][0] * xc + R[2][1] * yc + R[2][2] * d + P[2]
            if abs(wz - z_ref) > 0.015:
                continue
            if math.sqrt(wx * wx + wy * wy) < 0.25:
                continue
            pts.append([wx, wy, wz])
    clusters = []
    for p in pts:
        placed = False
        for cl in clusters:
            if dist2(cl["c"], p) < 0.03:
                cl["s"][0] += p[0]
                cl["s"][1] += p[1]
                cl["s"][2] += p[2]
                cl["n"] += 1
                cl["c"] = [cl["s"][0] / cl["n"], cl["s"][1] / cl["n"], cl["s"][2] / cl["n"]]
                placed = True
                break
        if not placed:
            clusters.append({"c": list(p), "s": list(p), "n": 1})
    good = [cl for cl in clusters if cl["n"] >= 6]
    note(label + " pixel clusters " + str([(r3(cl["c"]), cl["n"]) for cl in good]))
    return line_sort([cl["c"] for cl in good])


def match_sets(a, b, tol):
    """True when every point of a has a partner in b within tol and sizes agree."""
    if len(a) != len(b):
        return False
    for p in a:
        if min(dist2(p, q) for q in b) > tol:
            return False
    return True


# ---------------------------------------------------------------- demo route
def video_states(video):
    pos = []
    quat = []
    joints = []
    for fr in video:
        st = fr.robot_state
        ee = st.end_effector_poses["primary"]
        pos.append([float(v) for v in ee.position])
        quat.append([float(v) for v in ee.quaternion_wxyz])
        joints.append([float(v) for v in st.joint_positions["primary"]][:7])
    # the video ends with the first execution observation; drop it when it jumps
    if len(pos) > 3 and dist3(pos[-1], pos[-2]) > 0.03:
        pos = pos[:-1]
        quat = quat[:-1]
        joints = joints[:-1]
        note("dropped trailing execution frame")
    return pos, quat, joints


def dwell_points(pos):
    """Fallback visit detection: clusters of slow, low TCP frames."""
    zmin = min(p[2] for p in pos)
    slow = []
    for i in range(len(pos)):
        a = pos[max(0, i - 1)]
        b = pos[min(len(pos) - 1, i + 1)]
        if pos[i][2] < zmin + 0.02 and dist2(a, b) < 0.004:
            slow.append(i)
    centers = []
    for i in slow:
        p = pos[i]
        hit = False
        for c in centers:
            if dist2(c, p) < VISIT_RADIUS:
                hit = True
                break
        if not hit:
            centers.append([p[0], p[1], p[2]])
    return line_sort(centers)


def visit_sequence(pos, targets, zlow):
    """Time-ordered visits [(target index, first frame, last frame)] for low TCP near targets."""
    visits = []
    for i in range(len(pos)):
        p = pos[i]
        if p[2] > zlow:
            continue
        best = None
        for k in range(len(targets)):
            d = dist2(p, targets[k])
            if d < VISIT_RADIUS and (best is None or d < best[0]):
                best = (d, k)
        if best is None:
            continue
        k = best[1]
        if visits and visits[-1][0] == k:
            visits[-1][2] = i
        else:
            visits.append([k, i, i])
    return visits


def chord_map(p, a, b, a2, b2):
    """Map xy of p from chord a->b onto chord a2->b2: along-chord scaled, perpendicular kept."""
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    L = math.sqrt(dx * dx + dy * dy)
    ux, uy = dx / L, dy / L
    s = (p[0] - a[0]) * ux + (p[1] - a[1]) * uy
    t = -(p[0] - a[0]) * uy + (p[1] - a[1]) * ux
    ex = b2[0] - a2[0]
    ey = b2[1] - a2[1]
    L2 = math.sqrt(ex * ex + ey * ey)
    vx, vy = ex / L2, ey / L2
    s2 = s * L2 / L
    return [a2[0] + s2 * vx - t * vy, a2[1] + s2 * vy + t * vx]


def side_of(path, a, b):
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    acc = 0.0
    for p in path:
        acc += dx * (p[1] - a[1]) - dy * (p[0] - a[0])
    return 1 if acc > 0 else -1


# ---------------------------------------------------------------- IK
def ik_rows(points, quats, seed, stride):
    """IK every stride-th point, then linearly re-expand to one joint row per point."""
    base = get_robot_state().base_frame
    solved = []
    fails = 0
    idxs = list(range(0, len(points), stride))
    if idxs and idxs[-1] != len(points) - 1:
        idxs.append(len(points) - 1)
    for i in idxs:
        p = points[i]
        q = quats[i]
        ok = False
        try:
            ik = solve_ik(Pose((p[0], p[1], p[2]), (q[0], q[1], q[2], q[3]), base), seed_joints=seed)
            ok = bool(ik.ok)
        except Exception as exc:
            if fails < 2:
                note("solve_ik error " + str(exc)[:150])
        if not ok:
            fails += 1
            continue
        sol = [float(v) for v in ik.joint_positions][:7]
        if maxabs(sol, seed) > 0.6:
            fails += 1
            continue
        solved.append((i, sol))
        seed = sol
    out = []
    if not solved:
        return out, fails, seed
    for k in range(len(solved)):
        i1, s1 = solved[k]
        if k == 0:
            out.append(s1)
            continue
        i0, s0 = solved[k - 1]
        span = max(1, i1 - i0)
        for j in range(1, span + 1):
            t = float(j) / span
            out.append([s0[m] + (s1[m] - s0[m]) * t for m in range(7)])
    return out, fails, seed


# ---------------------------------------------------------------- board wait
def board_displacement(board0):
    cands = seg_centers(BOARD_PROMPTS, 0.2, 20)
    best = None
    for c in cands:
        d = dist2(c["c"], board0["c"])
        if c["ext"][2] < 0.03:
            continue
        if best is None or d < best[0]:
            best = (d, c)
    if best is None or best[0] > 0.12:
        return None
    return best[0]


def wait_for_board(board0, q_hold, since_arrival):
    """Hold while the board of the next loop is displaced; boards that move on arrival return."""
    if board0 is None:
        return
    moved = False
    back_count = 0
    none_count = 0
    elapsed = since_arrival
    first = True
    while True:
        d = board_displacement(board0)
        if first:
            note("board check disp " + (str(round(d, 3)) if d is not None else "none") + " at +" + str(elapsed))
            first = False
        if d is None:
            none_count += 1
            if not moved or none_count >= 6:
                return
        else:
            none_count = 0
            if d >= BOARD_MOVED:
                moved = True
                back_count = 0
            elif not moved:
                return
            elif d < BOARD_BACK:
                back_count += 1
                if back_count >= 2:
                    note("board back at +" + str(elapsed))
                    return
        if elapsed >= BOARD_WAIT_MAX:
            note("board wait timeout")
            return
        if EXEC["ticks"] + 5 + EXEC["remaining"] > STEP_BUDGET - BUDGET_MARGIN:
            note("no budget to wait for board")
            return
        if not hold(q_hold, 5):
            return
        elapsed += 5


# ---------------------------------------------------------------- stick / activation
def stick_extent(cam, label):
    """Farthest wrist-depth pixel of the robot's own tool (camera looks straight down)."""
    try:
        dep = cam.depth_m.tolist()
    except Exception as exc:
        note(label + " wrist depth unavailable: " + str(exc)[:120])
        return None
    best = None
    count = 0
    for row in dep:
        for d in row:
            try:
                d = float(d[0])
            except Exception:
                d = float(d)
            if d > 0.0 and d < NEAR_DEPTH:
                count += 1
                if best is None or d > best:
                    best = d
    note(label + " stick extent " + str(best) + " near px " + str(count))
    if count < 50:
        return None
    return best


def red_count(cam):
    try:
        rgb = cam.rgb.tolist()
    except Exception:
        return 0
    n = 0
    for row in rgb:
        for px in row:
            if px[0] > 150 and px[1] < 60 and px[2] < 60:
                n += 1
    return n


def activation():
    try:
        obs = get_observation()
        f = red_count(obs.cameras["front"])
        w = red_count(obs.cameras["wrist"])
    except Exception as exc:
        note("activation check error " + str(exc)[:120])
        return None, 0, 0
    return (f >= RED_FRONT_MIN or w >= RED_WRIST_MIN), f, w


# ---------------------------------------------------------------- orientation
def qmul(a, b):
    return [a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
            a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
            a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
            a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]]


def yaw_quat(psi, q_down):
    return qmul([math.cos(psi / 2.0), 0.0, 0.0, math.sin(psi / 2.0)], q_down)


def wrap(a):
    while a > math.pi:
        a -= 2 * math.pi
    while a < -math.pi:
        a += 2 * math.pi
    return a


def tangent_yaws(pts, phi0):
    """Yaw offsets that keep the hand's long axis along the path tangent (mod pi), unwrapped."""
    n = len(pts)
    raw = [None] * n
    for i in range(n):
        a = pts[max(0, i - 3)]
        b = pts[min(n - 1, i + 3)]
        dx = b[0] - a[0]
        dy = b[1] - a[1]
        if math.sqrt(dx * dx + dy * dy) > 0.006:
            raw[i] = math.atan2(dy, dx) - phi0
    first = None
    for v in raw:
        if v is not None:
            first = v
            break
    if first is None:
        return [0.0] * n
    out = []
    prev = first
    for v in raw:
        if v is None:
            v = prev
        # mod-pi continuity
        while v - prev > math.pi / 2:
            v -= math.pi
        while v - prev < -math.pi / 2:
            v += math.pi
        out.append(v)
        prev = v
    mid = (max(out) + min(out)) / 2.0
    k = round(mid / math.pi)
    return [v - k * math.pi for v in out]


# ---------------------------------------------------------------- main
def solve_points(pts, quats, stride):
    seed = robot_joints()
    rows, fails, seed = ik_rows(pts, quats, seed, stride)
    return rows, fails


def pose_rows(p_from, p_to, psi_from, psi_to, q_down, n):
    pts = []
    qs = []
    for i in range(1, n + 1):
        t = float(i) / n
        pts.append([p_from[j] + (p_to[j] - p_from[j]) * t for j in range(3)])
        qs.append(yaw_quat(psi_from + (psi_to - psi_from) * t, q_down))
    return pts, qs


def main():
    try:
        report["task"] = get_task_context().language
    except Exception as exc:
        report["task"] = "unavailable"
    note("task: " + str(report["task"]))
    st0 = get_robot_state()
    EXEC["embodiment"] = st0.embodiment
    q_start = robot_joints()

    video = cam_robomme.get_conditioning_video()
    pos, quat, joints = video_states(video)
    note("video frames " + str(len(pos)))

    live_targets, live_cands = find_live_targets()
    if len(live_targets) < 2:
        raise ValueError("live targets not found")
    z_ref = sorted(p[2] for p in live_targets)[len(live_targets) // 2]
    boards = find_boards(live_targets)

    live_obs = get_observation()
    demo_targets = None
    try:
        live_px = pixel_targets(live_obs.cameras["front"], z_ref, "live")
        valid = live_px is not None and match_sets(live_px, live_targets, 0.02)
        note("pixel pipeline valid on live frame: " + str(valid))
        if not valid and live_px is not None and len(live_px) == 5 and len(live_targets) < 5:
            # SAM missed targets that the pixel pipeline sees: agree on the ones SAM found
            agree = True
            for p in live_targets:
                if min(dist2(p, q) for q in live_px) > 0.02:
                    agree = False
            if agree:
                note("using pixel live targets (SAM found " + str(len(live_targets)) + ")")
                live_targets = live_px
                boards = find_boards(live_targets)
        if valid or len(live_targets) != 5:
            dt = pixel_targets(video[0].cameras["front"], z_ref, "demo")
            if dt is not None and len(dt) == len(live_targets) and len(dt) >= 2:
                demo_targets = dt
    except Exception as exc:
        note("demo target detection error: " + str(exc)[:200])

    # stick height: compare the tool's visible extent now with the demo's (same home pose)
    dz_stick = 0.0
    try:
        e_demo = stick_extent(video[0].cameras["wrist"], "demo")
        e_live = stick_extent(live_obs.cameras["wrist"], "live")
        if e_demo is not None and e_live is not None and maxabs(joints[0], q_start) < 0.02:
            dz_stick = STICK_HEIGHT_GAIN * (e_live - e_demo)
    except Exception as exc:
        note("stick extent error " + str(exc)[:150])
    note("dz_stick " + str(round(dz_stick, 4)))
    report["dz_stick"] = round(dz_stick, 4)
    tangent = dz_stick < -TANGENT_DROP
    report["tangent_mode"] = tangent

    zmin = min(p[2] for p in pos)
    zlow = zmin + 0.03
    if demo_targets is not None:
        visits = visit_sequence(pos, demo_targets, zlow)
        idx_map = list(range(len(demo_targets)))
        report["mode"] = "demo_targets"
    else:
        dw = dwell_points(pos)
        note("dwell points " + str([r3(p) for p in dw]))
        best = None
        for off in range(0, len(live_targets) - len(dw) + 1):
            cost = sum(dist2(dw[i], live_targets[i + off]) for i in range(len(dw)))
            if best is None or cost < best[0]:
                best = (cost, off)
        off = best[1] if best else 0
        demo_targets = dw
        idx_map = [i + off for i in range(len(dw))]
        visits = visit_sequence(pos, dw, zlow)
        report["mode"] = "dwell_offset_" + str(off)
    note("demo targets " + str([r3(p) for p in demo_targets]))
    if not visits:
        raise ValueError("no demo visits found")
    # each visit ends at its closest approach to the target
    for v in visits:
        best = None
        for i in range(v[1], v[2] + 1):
            d = dist2(pos[i], demo_targets[v[0]])
            if best is None or d < best[0]:
                best = (d, i)
        v.append(best[1])
    note("visits " + str([(v[0], v[1], v[3], v[2]) for v in visits]))

    v0 = visits[0]
    d0 = demo_targets[v0[0]]
    e0 = live_targets[idx_map[v0[0]]]
    dz_layout = e0[2] - d0[2] if report["mode"] == "demo_targets" else 0.0

    # q_down: demo orientation at the first visit; phi0: hand long-axis heading
    q_down = quat[v0[3]]
    Rd = quat_to_mat(q_down)
    phi0 = math.atan2(Rd[1][1], Rd[0][1])

    # ---- segments (xy + demo z; height offsets applied at execution time)
    segments = []
    n_app = v0[3] + 1
    app_pts = []
    app_w = []
    for i in range(n_app):
        w = min(1.0, float(i) / max(1, v0[1]))
        p = pos[i]
        app_pts.append([p[0] + w * (e0[0] - d0[0]), p[1] + w * (e0[1] - d0[1]), p[2]])
        app_w.append(w)
    segments.append({"pts": app_pts, "w": app_w, "q": quat[0:n_app], "to": idx_map[v0[0]], "from": None,
                     "label": "approach->" + str(idx_map[v0[0]])})
    for m in range(1, len(visits)):
        va = visits[m - 1]
        vb = visits[m]
        a = demo_targets[va[0]]
        b = demo_targets[vb[0]]
        la = idx_map[va[0]]
        lb = idx_map[vb[0]]
        frames = list(range(va[3] + 1, vb[3] + 1))
        pts = []
        for i in frames:
            xy = chord_map(pos[i], a, b, live_targets[la], live_targets[lb])
            pts.append([xy[0], xy[1], pos[i][2]])
        side = side_of([pos[i] for i in frames], a, b)
        segments.append({"pts": pts, "w": [1.0] * len(pts), "q": [quat[i] for i in frames], "to": lb, "from": la,
                         "label": str(la) + "->" + str(lb) + " side " + str(side)})
    route = [s["to"] for s in segments]
    note("route " + str(route) + " segments " + str([s["label"] for s in segments]))
    report["route"] = route

    # ---- orientation profiles
    if tangent:
        for s in segments[1:]:
            s["yaw"] = tangent_yaws(s["pts"], phi0)
        first_yaw = segments[1]["yaw"][0] if len(segments) > 1 else 0.0
        n = len(segments[0]["pts"])
        ramp_end = max(1, int(0.6 * n))
        segments[0]["yaw"] = [first_yaw * min(1.0, float(i) / ramp_end) for i in range(n)]
        note("segment yaw ranges " + str([(round(min(s["yaw"]), 2), round(max(s["yaw"]), 2)) for s in segments]))

    # ---- replay speed: fit the plan into the step budget
    n_turns = 0
    if tangent:
        for k in range(1, len(segments)):
            if abs(segments[k]["yaw"][0] - segments[k - 1]["yaw"][-1]) > 0.3:
                n_turns += 1
    turn_cost = 2 * FLIP_VERT_TICKS + int(math.pi / FLIP_RATE) + 4
    est = sum(len(s["pts"]) for s in segments) + len(segments) * (ARRIVAL_HOLD + 4) + n_turns * turn_cost
    avail = STEP_BUDGET - BUDGET_MARGIN - BOARD_RESERVE
    speed = 1.0
    if est > avail:
        frames = sum(len(s["pts"]) for s in segments)
        fixed = est - frames
        if avail - fixed > 0:
            speed = min(MAX_SPEEDUP, float(frames) / float(avail - fixed))
        else:
            speed = MAX_SPEEDUP
    if FORCE_SPEEDUP is not None:
        speed = FORCE_SPEEDUP
    note("plan estimate " + str(est) + " ticks (" + str(n_turns) + " turns), available " + str(avail) + ", speed " + str(round(speed, 2)))
    report["speed"] = round(speed, 2)
    if speed > 1.0:
        for s in segments:
            n = len(s["pts"])
            m = max(2, int(math.ceil(n / speed)))
            keep = []
            for j in range(m):
                keep.append(min(n - 1, int(round(j * (n - 1) / float(m - 1)))))
            for key in ("pts", "w", "q", "yaw"):
                if key in s:
                    s[key] = [s[key][i] for i in keep]

    # ---- execute
    extra = 0.0
    frames_left = sum(len(s["pts"]) for s in segments)
    EXEC["remaining"] = frames_left + ARRIVAL_HOLD * len(segments)
    psi_now = 0.0
    arrival_tick = 0
    for k in range(len(segments)):
        s = segments[k]
        dzk = dz_layout + dz_stick + extra
        pts = [[p[0], p[1], p[2] + s["w"][i] * dzk] for i, p in enumerate(s["pts"])]
        if tangent:
            qs = [yaw_quat(y, q_down) for y in s["yaw"]]
        else:
            qs = s["q"]
        if k > 0:
            here = [float(v) for v in get_robot_state().end_effector_poses["primary"].position]
            turn = tangent and abs(s["yaw"][0] - psi_now) > 0.3
            up = [here[0], here[1], here[2] + FLIP_LIFT]
            if turn:
                n_turn = int(math.ceil(abs(s["yaw"][0] - psi_now) / FLIP_RATE))
                p1, q1 = pose_rows(here, up, psi_now, psi_now, q_down, FLIP_VERT_TICKS)
                p2, q2 = pose_rows(up, up, psi_now, s["yaw"][0], q_down, n_turn)
                rows, fails = solve_points(p1 + p2, q1 + q2, 1)
                note("turn at target " + str(round(psi_now, 2)) + " -> " + str(round(s["yaw"][0], 2)) + " rows " + str(len(rows)) + " fails " + str(fails))
                if not run_rows(rows):
                    break
            # the board of this loop must be back in place before the loop starts
            mid = [(live_targets[s["from"]][0] + live_targets[s["to"]][0]) / 2.0,
                   (live_targets[s["from"]][1] + live_targets[s["to"]][1]) / 2.0]
            board0 = None
            for bd in boards:
                if board0 is None or dist2(bd["c"], mid) < dist2(board0["c"], mid):
                    board0 = bd
            if board0 is not None and dist2(board0["c"], mid) < 0.08:
                wait_for_board(board0, robot_joints(), EXEC["ticks"] - arrival_tick)
            if EXEC["stopped"]:
                break
            if turn:
                p3, q3 = pose_rows(up, [pts[0][0], pts[0][1], pts[0][2]], s["yaw"][0], s["yaw"][0], q_down, FLIP_VERT_TICKS)
                rows, fails = solve_points(p3, q3, 1)
                if not run_rows(rows):
                    break
        if tangent:
            psi_now = s["yaw"][-1]
        rows, fails = solve_points(pts, qs, 2)
        note("ik " + s["label"] + " pts " + str(len(pts)) + " rows " + str(len(rows)) + " fails " + str(fails))
        EXEC["remaining"] -= len(s["pts"])
        if not run_rows(rows):
            break
        arrival_tick = EXEC["ticks"]
        EXEC["remaining"] -= ARRIVAL_HOLD
        budget_hold = ARRIVAL_HOLD
        if EXEC["ticks"] + EXEC["remaining"] + budget_hold > STEP_BUDGET - BUDGET_MARGIN:
            budget_hold = 5
        q_here = robot_joints()
        if not hold(q_here, budget_hold):
            break
        act, fr, wr = activation()
        try:
            ee = [float(v) for v in get_robot_state().end_effector_poses["primary"].position]
        except Exception:
            ee = [0.0, 0.0, 0.0]
        note("arrived " + s["label"] + " tcp " + str(r3(ee)) + " target " + str(r3(live_targets[s["to"]])) + " tick " + str(EXEC["ticks"]) + " red f/w " + str(fr) + "/" + str(wr))
        if act is False:
            limit = DESCEND_MAX_FIRST if k == 0 else DESCEND_MAX_LATER
            q_last = rows[-1] if rows else robot_joints()
            found = False
            for j in range(1, limit + 1):
                p = [ee[0], ee[1], ee[2] - j * DESCEND_STEP]
                qq = qs[-1] if qs else quat[v0[3]]
                rr, ff = solve_points([p], [qq], 1)
                if not rr:
                    break
                if not run_rows(rr) or not hold(rr[-1], 6):
                    break
                act2, fr, wr = activation()
                note("  descend " + str(j) + " red f/w " + str(fr) + "/" + str(wr))
                if act2:
                    extra -= j * DESCEND_STEP
                    found = True
                    hold(rr[-1], 10)
                    break
            if not found:
                note("  no activation seen; keeping height")
                rr, ff = solve_points([ee], [qs[-1] if qs else quat[v0[3]]], 1)
                if rr:
                    run_rows(rr)
        if EXEC["stopped"]:
            break
    report["extra_descent"] = round(extra, 4)
    report["ticks"] = EXEC["ticks"]


try:
    main()
except Exception as main_exc:
    report["error"] = str(main_exc)[:400]
    print("program error: " + str(main_exc)[:400])
result = report

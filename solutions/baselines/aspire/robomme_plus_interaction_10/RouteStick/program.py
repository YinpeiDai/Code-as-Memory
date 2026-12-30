import math

# v08: v07 with the wrist bookkeeping fixed: each move's starting hand yaw (mod pi) is chosen from
#      the predicted joint-7 travel so the whole move stays inside the joint range.
# v07: short-tool mode follows the mapped demo path itself (the drawn path is checked against
#      the demo), with the hand's long axis along the path tangent and lift-and-turn unwinding
#      at targets when the wrist would run out of range.
# v06: when the live tool is shorter than the demonstrated one, the hand must work below the
#      stick tops: re-synthesize the route (target visits + side of each stick) as straight
#      out/along/in legs at a clearance from the measured sticks, hand narrow side along the row.
# v05: tool-tip calibration made relative: the tool's lowest point is measured the same way
#      in the demo video (first drawing frame) and live (same mapped frame); the drawing part
#      of the path is lowered only by the live-minus-demo difference.
# v04: v03 + tool-tip height calibration (absolute; superseded).
# v03: polyline (per-target-segment) re-anchoring instead of one rigid fit.
# RouteStick (RoboMME-Plus): "reproduce the same drawn path" with the attached
# drawing stick.  The conditioning video carries the demonstrated arm motion
# (robot_state per frame).  The execution scene may be laid out differently from
# the demonstration scene, so the demonstrated TCP path is re-anchored onto the
# live scene: the white target discs are detected (RGB + depth + calibration) in
# the video's first front frame and in the live front frame, a 2D rigid
# transform is fitted between the two target sets, and the transformed TCP path
# is solved through IK and replayed tick by tick with the stick gripped.  When
# the fitted transform is the identity, the recorded joints are replayed as-is.

GRIP = 0.0
LEAD = 1.5
MAX_TICK_DELTA = 0.03
HOLD_TICKS = 25
MAX_TICKS = 1400
ID_TRANS = 0.004      # m: below this shift (and ID_ROT) the layout is treated as unchanged
ID_ROT = 0.01         # rad
CLUSTER_R = 0.03      # m: target-pixel clustering radius
MIN_CLUSTER = 15      # pixels per target cluster
BODY_R = 0.2          # m: ignore detections this close to the robot base (robot body)
DUMP = True
TIP_R = 0.04        # m: radius around the TCP axis searched for tool pixels
DISC_H = 0.022      # m: ignore points this close to the table (target discs)
TIP_GOAL = 0.005    # m: demonstrated tip height above the table while drawing
MAX_LOWER = 0.10    # m
MIN_LOWER = 0.012   # m: smaller tool differences are ignored
MIN_TCP_CLEAR = 0.015
VISIT_R = 0.025     # m: demo TCP this close to a target counts as a visit
HAND_HALF = 0.105   # m: half-length of the hand housing along its long axis (generic Panda hand)
CLEAR_MARGIN = 0.02 # m
SAFE_LIFT = 0.03    # m above the demo drawing height for re-orienting the hand (hand clears stick tops)
ROUTE_SPEED = 0.005 # m per tick on the synthesized route
ORI_TOL = 0.05      # rad: IK orientation error accepted on the short-tool path
POS_TOL = 0.004     # m
JUMP_TOL = 0.35     # rad: largest joint change between consecutive path frames
J7_LIM = 2.55       # rad: planned joint-7 travel kept inside this (limit 2.897 less margin)
LOW_TURN = 0.52     # rad: in-place turns at drawing height stay within this of the across-row axis

report = {"notes": []}
TABLE = {"z": 0.0, "vz": 0.0}


def note(msg):
    print(msg)
    if len(report["notes"]) < 80:
        report["notes"].append(str(msg)[:300])


# ---------------------------------------------------------------- geometry
def quat_to_mat(q):
    w, x, y, z = q
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]


def quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return [aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw]


def cam_points(cam, want):
    """World (robot_base) points of pixels passing want(r,g,b). Returns (pts, table_z)."""
    rgb = cam.rgb.tolist()
    dep = cam.depth_m.tolist()
    K = [[float(v) for v in row] for row in cam.intrinsics.tolist()]
    fx, fy, cx, cy = K[0][0], K[1][1], K[0][2], K[1][2]
    pos = [float(v) for v in cam.camera_pose.position]
    R = quat_to_mat([float(v) for v in cam.camera_pose.quaternion_wxyz])
    h = len(dep)
    w = len(dep[0])
    zs = []
    pts = []
    for v in range(h):
        rr = rgb[v]
        dr = dep[v]
        for u in range(w):
            d = dr[u]
            if not (d > 0.05 and d < 5.0):
                continue
            xc = (u - cx) * d / fx
            yc = (v - cy) * d / fy
            X = R[0][0] * xc + R[0][1] * yc + R[0][2] * d + pos[0]
            Y = R[1][0] * xc + R[1][1] * yc + R[1][2] * d + pos[1]
            Z = R[2][0] * xc + R[2][1] * yc + R[2][2] * d + pos[2]
            if (u % 4 == 0) and (v % 4 == 0):
                zs.append(Z)
            px = rr[u]
            if want(px[0], px[1], px[2]):
                pts.append((X, Y, Z))
    zs.sort()
    tz = zs[len(zs) // 2] if zs else 0.0
    return pts, tz


def whitish(r, g, b):
    mn = min(r, g, b)
    mx = max(r, g, b)
    return mn > 150 and (mx - mn) < 45


def detect_targets(cam, label):
    pts, tz = cam_points(cam, whitish)
    cl = []
    for P in pts:
        if P[2] - tz > 0.03 or P[2] - tz < -0.01:
            continue
        if math.hypot(P[0], P[1]) < BODY_R:
            continue
        placed = False
        for c in cl:
            mx = c[0] / c[3]
            my = c[1] / c[3]
            if math.hypot(mx - P[0], my - P[1]) < CLUSTER_R:
                c[0] += P[0]
                c[1] += P[1]
                c[2] += P[2]
                c[3] += 1
                placed = True
                break
        if not placed:
            cl.append([P[0], P[1], P[2], 1])
    out = []
    for c in cl:
        if c[3] >= MIN_CLUSTER:
            out.append((c[0] / c[3], c[1] / c[3], c[3]))
    if label == "live":
        TABLE["z"] = tz
    else:
        TABLE["vz"] = tz
    note(label + " table_z " + str(round(tz, 4)) + " targets " +
         str([(round(a, 3), round(b, 3), n) for a, b, n in out]))
    return [(a, b) for a, b, n in out]


def apply_tf(tf, x, y):
    th, ca, cb = tf[0], tf[1], tf[2]
    dx = x - ca[0]
    dy = y - ca[1]
    c = math.cos(th)
    s = math.sin(th)
    return (c * dx - s * dy + cb[0], s * dx + c * dy + cb[1])


def fit_rigid(A, B):
    """2D rigid fit A->B by ICP from several initial rotations. Returns (theta, ca, cb, rms, pairs)."""
    ca = (sum(p[0] for p in A) / len(A), sum(p[1] for p in A) / len(A))
    cb = (sum(p[0] for p in B) / len(B), sum(p[1] for p in B) / len(B))
    best = None
    for k in range(-8, 9):
        th = k * math.pi / 36.0   # -40..40 deg
        cca, ccb = ca, cb
        pairs = []
        for it in range(20):
            tf = (th, cca, ccb)
            pairs = []
            usedb = {}
            for i in range(len(A)):
                ax, ay = apply_tf(tf, A[i][0], A[i][1])
                bj = None
                bd = None
                for j in range(len(B)):
                    d = math.hypot(B[j][0] - ax, B[j][1] - ay)
                    if bd is None or d < bd:
                        bd, bj = d, j
                if bj in usedb and usedb[bj][1] <= bd:
                    continue
                usedb[bj] = (i, bd)
            for bj in usedb:
                pairs.append((usedb[bj][0], bj))
            if len(pairs) < 2:
                break
            pa = [A[i] for i, j in pairs]
            pb = [B[j] for i, j in pairs]
            cca = (sum(p[0] for p in pa) / len(pa), sum(p[1] for p in pa) / len(pa))
            ccb = (sum(p[0] for p in pb) / len(pb), sum(p[1] for p in pb) / len(pb))
            sxx = 0.0
            sxy = 0.0
            for (i, j) in pairs:
                ax = A[i][0] - cca[0]
                ay = A[i][1] - cca[1]
                bx = B[j][0] - ccb[0]
                by = B[j][1] - ccb[1]
                sxx += ax * bx + ay * by
                sxy += ax * by - ay * bx
            th = math.atan2(sxy, sxx)
        if len(pairs) < 2:
            continue
        tf = (th, cca, ccb)
        err = 0.0
        for (i, j) in pairs:
            ax, ay = apply_tf(tf, A[i][0], A[i][1])
            err += (ax - B[j][0]) ** 2 + (ay - B[j][1]) ** 2
        rms = math.sqrt(err / len(pairs))
        score = rms + 0.02 * (min(len(A), len(B)) - len(pairs))
        if best is None or score < best[0] - 1e-6 or (abs(score - best[0]) <= 1e-6 and abs(th) < abs(best[1][0])):
            best = (score, (th, cca, ccb, rms, len(pairs)))
    return best[1] if best else None


def principal_dir(P):
    cx = sum(p[0] for p in P) / len(P)
    cy = sum(p[1] for p in P) / len(P)
    sxx = sum((p[0] - cx) ** 2 for p in P)
    syy = sum((p[1] - cy) ** 2 for p in P)
    sxy = sum((p[0] - cx) * (p[1] - cy) for p in P)
    ang = 0.5 * math.atan2(2 * sxy, sxx - syy)
    return (math.cos(ang), math.sin(ang)), (cx, cy)


def order_rows(A, B):
    """Order both target sets along their row; the live row direction is chosen to
    rotate least from the demonstrated one."""
    da, ca = principal_dir(A)
    db, cb = principal_dir(B)
    if da[0] * db[0] + da[1] * db[1] < 0:
        db = (-db[0], -db[1])
    As = sorted(A, key=lambda p: (p[0] - ca[0]) * da[0] + (p[1] - ca[1]) * da[1])
    Bs = sorted(B, key=lambda p: (p[0] - cb[0]) * db[0] + (p[1] - cb[1]) * db[1])
    rot = math.atan2(da[0] * db[1] - da[1] * db[0], da[0] * db[0] + da[1] * db[1])
    return As, Bs, rot


def seg_coords(a0, a1, x, y):
    ex = a1[0] - a0[0]
    ey = a1[1] - a0[1]
    L = math.hypot(ex, ey)
    ux = ex / L
    uy = ey / L
    rx = x - a0[0]
    ry = y - a0[1]
    t = (rx * ux + ry * uy) / L
    d = -rx * uy + ry * ux
    tc = min(1.0, max(0.0, t))
    dist = math.hypot(x - (a0[0] + ex * tc), y - (a0[1] + ey * tc))
    return t, d, dist


def seg_point(b0, b1, t, d):
    ex = b1[0] - b0[0]
    ey = b1[1] - b0[1]
    L = math.hypot(ex, ey)
    ux = ex / L
    uy = ey / L
    return (b0[0] + ex * t - d * uy, b0[1] + ey * t + d * ux)


def map_polyline(As, Bs, x, y):
    """Map (x, y) from the demonstrated row frame onto the live row: each segment
    between consecutive targets keeps its fraction along the segment and the metric
    lateral offset; segments are blended by proximity so the map is smooth and exact
    at every target."""
    wsum = 0.0
    mx = 0.0
    my = 0.0
    for k in range(len(As) - 1):
        t, d, dist = seg_coords(As[k], As[k + 1], x, y)
        px, py = seg_point(Bs[k], Bs[k + 1], t, d)
        w = 1.0 / (dist ** 4 + 1e-10)
        wsum += w
        mx += w * px
        my += w * py
    return (mx / wsum, my / wsum)


# ---------------------------------------------------------------- dumps
HEX = "0123456789abcdef"


def dump_image(tag, cam, stride):
    if not DUMP:
        return
    try:
        rgb = cam.rgb.tolist()
        lines = []
        for v in range(0, len(rgb), stride):
            row = rgb[v]
            s = []
            for u in range(0, len(row), stride):
                for c in row[u]:
                    c = int(c)
                    s.append(HEX[c >> 4] + HEX[c & 15])
            lines.append("".join(s))
        print("IMG " + tag + " " + str(len(lines)) + " " + "|".join(lines))
    except Exception as exc:
        note("dump failed " + str(exc)[:100])


# ---------------------------------------------------------------- control
EXEC = {"embodiment": None, "ticks": 0, "stopped": False}


def robot_joints():
    return [float(v) for v in get_robot_state().joint_positions["primary"]]


def is_terminal(res):
    t = False
    try:
        t = t or bool(res.terminated)
    except Exception:
        pass
    try:
        t = t or bool(res.truncated)
    except Exception:
        pass
    return t


def send(target):
    if EXEC["stopped"]:
        return False
    tgt = [float(v) for v in target[:7]]
    try:
        cmd = ArmCommand("joint_position", tgt, gripper_position=GRIP, embodiment=EXEC["embodiment"])
        res = step(RobotAction(arms={"primary": cmd}))
    except Exception as exc:
        note("control error: " + str(exc)[:200])
        EXEC["stopped"] = True
        return False
    EXEC["ticks"] += 1
    if is_terminal(res):
        EXEC["stopped"] = True
        note("episode terminated after " + str(EXEC["ticks"]) + " ticks")
        return False
    return True


def maxabs(a, b):
    m = 0.0
    for i in range(min(len(a), len(b))):
        d = abs(a[i] - b[i])
        if d > m:
            m = d
    return m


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


def replay(path_rows, hold=True):
    q0 = robot_joints()
    rows = [r[:7] for r in path_rows]
    if maxabs(q0, rows[0]) > 0.01:
        note("start offset " + str(round(maxabs(q0, rows[0]), 4)) + " rad; prepending approach")
        rows = [q0] + rows
    dense = densify(rows, MAX_TICK_DELTA)
    note("replay ticks " + str(len(dense)))
    k = 0
    while k < len(dense) and EXEC["ticks"] < MAX_TICKS:
        if not send(sample(dense, k + LEAD)):
            return
        k += 1
    final = dense[-1]
    if not hold:
        return
    for h in range(HOLD_TICKS):
        if EXEC["ticks"] >= MAX_TICKS:
            break
        if not send(final):
            return


def solve_path(poses, q_seed, base):
    """Index-aligned IK; a failed frame repeats the previous solution."""
    joints = []
    seed = q_seed
    fails = 0
    for (p, q) in poses:
        ok = False
        try:
            ik = solve_ik(Pose((p[0], p[1], p[2]), (q[0], q[1], q[2], q[3]), base), seed_joints=seed)
            ok = bool(ik.ok)
        except Exception as exc:
            if fails < 3:
                note("solve_ik error " + str(exc)[:150])
        if ok:
            seed = [float(v) for v in ik.joint_positions][:7]
        else:
            fails += 1
        joints.append(seed)
    note("ik frames " + str(len(poses)) + " failures " + str(fails))
    return joints, fails


def greyish(r, g, b):
    mn = min(r, g, b)
    mx = max(r, g, b)
    return (mx - mn) < 30 and mn > 70


def fmt_low(low):
    parts = []
    for k in low:
        v = low[k]
        parts.append(k + "=" + (str(round(v[0], 4)) if v[0] is not None else "None") + "/" + str(v[1]))
    return " ".join(parts)


def tool_low_z(cam_names, tcp, table_z, obs=None):
    """Lowest grey tool point near the TCP vertical axis, from each camera."""
    out = {}
    if obs is None:
        obs = get_observation()
    for cn in cam_names:
        try:
            cam = obs.cameras[cn]
            pts, tz = cam_points(cam, greyish)
        except Exception as exc:
            note("tool view " + cn + " failed " + str(exc)[:100])
            continue
        best = None
        cnt = 0
        for P in pts:
            if math.hypot(P[0] - tcp[0], P[1] - tcp[1]) > TIP_R:
                continue
            if P[2] < table_z + DISC_H or P[2] > tcp[2] + 0.03:
                continue
            cnt += 1
            if best is None or P[2] < best:
                best = P[2]
        out[cn] = (best, cnt)
    return out



def row_frame(Ps):
    """Unit direction from first to last target and its left normal."""
    ex = Ps[-1][0] - Ps[0][0]
    ey = Ps[-1][1] - Ps[0][1]
    L = math.hypot(ex, ey)
    return (ex / L, ey / L), (-ey / L, ex / L)


def extract_moves(vp, As, zmin):
    """Sequence of target visits in the demo and the side (+1 left / -1 right of the row) of each move."""
    u, nrm = row_frame(As)
    visits = []
    for i in range(len(vp)):
        if vp[i][2] > zmin + 0.01:
            continue
        best = None
        for k in range(len(As)):
            d = math.hypot(vp[i][0] - As[k][0], vp[i][1] - As[k][1])
            if d < VISIT_R and (best is None or d < best[1]):
                best = (k, d)
        if best is None:
            continue
        if visits and visits[-1][0] == best[0]:
            continue
        visits.append((best[0], i))
    moves = []
    for m in range(len(visits) - 1):
        ka, fa = visits[m]
        kb, fb = visits[m + 1]
        acc = 0.0
        cnt = 0
        far = 0.0
        for i in range(fa, fb + 1):
            d = (vp[i][0] - As[0][0]) * nrm[0] + (vp[i][1] - As[0][1]) * nrm[1]
            acc += d
            cnt += 1
            if abs(d) > abs(far):
                far = d
        side = 1 if far > 0 else -1
        moves.append((ka, kb, side, round(far, 3)))
    return visits, moves


def stick_clearance(cam, Bs, table_z):
    """Largest lateral (row-normal) extent of tall obstacle points around the live row."""
    u, nrm = row_frame(Bs)
    pts, tz = cam_points(cam, anycolor)
    smin = -0.05
    smax = math.hypot(Bs[-1][0] - Bs[0][0], Bs[-1][1] - Bs[0][1]) + 0.05
    dmax = 0.0
    cnt = 0
    for P in pts:
        if P[2] < table_z + 0.04 or P[2] > 0.3:
            continue
        if math.hypot(P[0], P[1]) < BODY_R:
            continue
        rx = P[0] - Bs[0][0]
        ry = P[1] - Bs[0][1]
        sv = rx * u[0] + ry * u[1]
        dv = rx * nrm[0] + ry * nrm[1]
        if sv < smin or sv > smax or abs(dv) > 0.15:
            continue
        cnt += 1
        if abs(dv) > dmax:
            dmax = abs(dv)
    note("tall obstacle points " + str(cnt) + " max lateral extent " + str(round(dmax, 4)))
    return dmax


def anycolor(r, g, b):
    return True


def yaw_quat(q_demo, row_u):
    """Demo orientation turned about z so the hand x axis lies along the row (narrow side along the row)."""
    R = quat_to_mat(q_demo)
    a0 = math.atan2(R[1][0], R[0][0])
    b = math.atan2(row_u[1], row_u[0])
    psi = b - a0
    while psi > math.pi / 2:
        psi -= math.pi
    while psi <= -math.pi / 2:
        psi += math.pi
    qz = [math.cos(psi / 2), 0.0, 0.0, math.sin(psi / 2)]
    return quat_mul(qz, q_demo), psi


def go_line(p0, p1, quat, base, speed):
    """Straight Cartesian segment at a fixed speed, one IK target per tick."""
    L = math.sqrt(sum((p1[i] - p0[i]) ** 2 for i in range(3)))
    nstep = int(max(1, math.ceil(L / speed)))
    seed = robot_joints()
    fails = 0
    for k in range(1, nstep + 1):
        t = float(k) / nstep
        p = [p0[i] + (p1[i] - p0[i]) * t for i in range(3)]
        try:
            ik = solve_ik(Pose((p[0], p[1], p[2]), (quat[0], quat[1], quat[2], quat[3]), base), seed_joints=seed)
            if bool(ik.ok):
                seed = [float(v) for v in ik.joint_positions][:7]
            else:
                fails += 1
        except Exception:
            fails += 1
        if not send(seed):
            return fails
    return fails


def rotate_in_place(p, q0, q1, base, nstep):
    seed = robot_joints()
    fails = 0
    for k in range(1, nstep + 1):
        t = float(k) / nstep
        # normalized linear quaternion blend (small, same-hemisphere rotations)
        d = sum(q0[i] * q1[i] for i in range(4))
        qb = [q1[i] if d >= 0 else -q1[i] for i in range(4)]
        q = [q0[i] * (1 - t) + qb[i] * t for i in range(4)]
        nq = math.sqrt(sum(v * v for v in q))
        q = [v / nq for v in q]
        try:
            ik = solve_ik(Pose((p[0], p[1], p[2]), (q[0], q[1], q[2], q[3]), base), seed_joints=seed)
            if bool(ik.ok):
                seed = [float(v) for v in ik.joint_positions][:7]
            else:
                fails += 1
        except Exception:
            fails += 1
        if not send(seed):
            return fails
    return fails


def reachable(p, quat, base, seed):
    try:
        ik = solve_ik(Pose((p[0], p[1], p[2]), (quat[0], quat[1], quat[2], quat[3]), base), seed_joints=seed)
        return bool(ik.ok)
    except Exception:
        return False


def short_tool_route(Bs, moves, start_k, z_draw, z_safe, q_demo, base, D):
    u, nrm = row_frame(Bs)
    q_route, psi = yaw_quat(q_demo, u)
    note("short-tool route: yaw change deg " + str(round(psi * 180 / math.pi, 1)) + " clearance D " + str(round(D, 3)) +
         " z_draw " + str(round(z_draw, 4)))
    tcp = [float(v) for v in get_robot_state().end_effector_poses["primary"].position]
    st = [Bs[start_k][0], Bs[start_k][1]]
    f = go_line(tcp, [tcp[0], tcp[1], z_safe], q_demo, base, 0.004)
    f += go_line([tcp[0], tcp[1], z_safe], [st[0], st[1], z_safe], q_demo, base, 0.004)
    f += rotate_in_place([st[0], st[1], z_safe], q_demo, q_route, base, 40)
    f += go_line([st[0], st[1], z_safe], [st[0], st[1], z_draw], q_route, base, 0.003)
    note("staging ik failures " + str(f) + " ticks " + str(EXEC["ticks"]))
    cur = [st[0], st[1], z_draw]
    for (ka, kb, side, far) in moves:
        if EXEC["stopped"] or EXEC["ticks"] > MAX_TICKS:
            break
        a = Bs[ka]
        b = Bs[kb]
        Dm = D
        seed = robot_joints()
        for shrink in range(6):
            pa = [a[0] + side * Dm * nrm[0], a[1] + side * Dm * nrm[1], z_draw]
            pb = [b[0] + side * Dm * nrm[0], b[1] + side * Dm * nrm[1], z_draw]
            if reachable(pa, q_route, base, seed) and reachable(pb, q_route, base, seed):
                break
            Dm = Dm * 0.9
        fl = go_line(cur, pa, q_route, base, ROUTE_SPEED)
        fl += go_line(pa, pb, q_route, base, ROUTE_SPEED)
        fl += go_line(pb, [b[0], b[1], z_draw], q_route, base, ROUTE_SPEED)
        cur = [b[0], b[1], z_draw]
        note("move " + str(ka) + "->" + str(kb) + " side " + str(side) + " D " + str(round(Dm, 3)) +
             " ik failures " + str(fl) + " ticks " + str(EXEC["ticks"]))
    for h in range(HOLD_TICKS):
        if not send(robot_joints()):
            break



def wrap_half(a):
    while a > math.pi / 2:
        a -= math.pi
    while a <= -math.pi / 2:
        a += math.pi
    return a


def hand_x_yaw(q):
    R = quat_to_mat(q)
    return math.atan2(R[1][0], R[0][0])


def quat_with_yaw(q_demo, yaw):
    """q_demo turned about base z so its hand x axis points at angle yaw."""
    d = yaw - hand_x_yaw(q_demo)
    return quat_mul([math.cos(d / 2), 0.0, 0.0, math.sin(d / 2)], q_demo)


def tangent_yaws(pts):
    """Hand-x yaw per point with the hand's long (y) axis along the path tangent, unwrapped mod pi."""
    n = len(pts)
    out = []
    prev = None
    for i in range(n):
        a = max(0, i - 3)
        b = min(n - 1, i + 3)
        dx = pts[b][0] - pts[a][0]
        dy = pts[b][1] - pts[a][1]
        if math.hypot(dx, dy) < 1e-4:
            raw = prev if prev is not None else 0.0
        else:
            raw = math.atan2(dy, dx) + math.pi / 2
        if prev is None:
            yv = wrap_half(raw)
        else:
            yv = prev + wrap_half(raw - prev)
        out.append(yv)
        prev = yv
    return out


def ik_chain(pts, yaws, q_demo, base, seed):
    """IK along a move; returns (joints, worst orientation error, worst position error, max joint jump)."""
    joints = []
    worst_o = 0.0
    worst_p = 0.0
    jump = 0.0
    for i in range(len(pts)):
        p = pts[i]
        q = quat_with_yaw(q_demo, yaws[i])
        ok = False
        try:
            ik = solve_ik(Pose((p[0], p[1], p[2]), (q[0], q[1], q[2], q[3]), base), seed_joints=seed)
            ok = bool(ik.ok)
        except Exception:
            ok = False
        if not ok:
            worst_o = max(worst_o, 9.0)
            joints.append(seed)
            continue
        qj = [float(v) for v in ik.joint_positions][:7]
        try:
            worst_o = max(worst_o, float(ik.diagnostics["orientation_error_rad"]))
            worst_p = max(worst_p, float(ik.diagnostics["position_error_m"]))
        except Exception:
            pass
        jump = max(jump, maxabs(qj, seed))
        joints.append(qj)
        seed = qj
    return joints, worst_o, worst_p, jump


def chain_ok(res):
    return res[1] < ORI_TOL and res[2] < POS_TOL and res[3] < JUMP_TOL


def turn_at(p_xy, z_start, z_end, z_high, q_demo, yaw_from, yaw_to, base, lift):
    """Re-orient the hand at a target; lifted above the stick tops when the turn is large."""
    if lift:
        go_line([p_xy[0], p_xy[1], z_start], [p_xy[0], p_xy[1], z_high], quat_with_yaw(q_demo, yaw_from), base, 0.006)
        z = z_high
    else:
        z = z_start
    nstep = int(max(6, abs(yaw_to - yaw_from) / 0.08))
    seed = robot_joints()
    for k in range(1, nstep + 1):
        yv = yaw_from + (yaw_to - yaw_from) * float(k) / nstep
        q = quat_with_yaw(q_demo, yv)
        try:
            ik = solve_ik(Pose((p_xy[0], p_xy[1], z), (q[0], q[1], q[2], q[3]), base), seed_joints=seed)
            if bool(ik.ok):
                seed = [float(v) for v in ik.joint_positions][:7]
        except Exception:
            pass
        if not send(seed):
            return
    if lift:
        go_line([p_xy[0], p_xy[1], z_high], [p_xy[0], p_xy[1], z_end], quat_with_yaw(q_demo, yaw_to), base, 0.005)


def visit_frames(vp, As, zmin, f_from):
    """(target, frame of closest approach) for each demo visit at drawing height, from frame f_from."""
    out = []
    run = None
    for i in range(f_from, len(vp)):
        k_near = None
        if vp[i][2] <= zmin + 0.01:
            for k in range(len(As)):
                d = math.hypot(vp[i][0] - As[k][0], vp[i][1] - As[k][1])
                if d < VISIT_R and (k_near is None or d < k_near[1]):
                    k_near = (k, d)
        if k_near is not None and run is not None and run[0] == k_near[0]:
            if k_near[1] < run[2]:
                run = (run[0], i, k_near[1])
            continue
        if run is not None:
            out.append((run[0], run[1]))
            run = None
        if k_near is not None:
            if out and out[-1][0] == k_near[0]:
                continue
            run = (k_near[0], i, k_near[1])
    if run is not None:
        out.append((run[0], run[1]))
    return out


S7 = {"s": -1.0}


def j7_sign(tcp, q_demo, yaw, base):
    """Sign of d(joint7)/d(hand yaw) at the current configuration, from two IK solves."""
    seed = robot_joints()
    vals = []
    for dy in (-0.1, 0.1):
        q = quat_with_yaw(q_demo, yaw + dy)
        try:
            ik = solve_ik(Pose((tcp[0], tcp[1], tcp[2]), (q[0], q[1], q[2], q[3]), base), seed_joints=seed)
            if not bool(ik.ok):
                return -1.0
            vals.append(float(ik.joint_positions[6]))
        except Exception:
            return -1.0
    return 1.0 if vals[1] > vals[0] else -1.0


def follow_short_tool(poses, i0, visits, z_draw, z_high, q_demo, base, zmin, Bs):
    """Follow the mapped demo path (frames i0..) at the lowered height, move by move."""
    pts = []
    for k in range(i0, len(poses)):
        p = poses[k][0]
        z = p[2]
        if z <= zmin + 0.01:
            z = z_draw
        pts.append([p[0], p[1], z])
    # move boundaries (indices into pts) at demo visit frames
    cuts = [0]
    for (kv, fv) in visits:
        j = fv - i0
        if j - cuts[-1] >= 6 and j < len(pts) - 6:
            cuts.append(j)
    cuts.append(len(pts) - 1)
    note("short-tool follow: " + str(len(pts)) + " frames, cuts " + str(cuts) + " z_draw " + str(round(z_draw, 4)))
    tcp = [float(v) for v in get_robot_state().end_effector_poses["primary"].position]
    cur_yaw = hand_x_yaw(q_demo)
    S7["s"] = j7_sign(tcp, q_demo, cur_yaw, base)
    note("joint7 per hand yaw sign " + str(S7["s"]))
    ru, rn = row_frame(Bs)
    row_yaw = math.atan2(ru[1], ru[0])   # hand x along the row = long axis across the row
    # first re-orientation happens lifted, at the start target
    first = True
    for m in range(len(cuts) - 1):
        if EXEC["stopped"] or EXEC["ticks"] > MAX_TICKS:
            break
        seg = pts[cuts[m]:cuts[m + 1] + 1]
        rel = tangent_yaws(seg)
        base_yaw = rel[0]
        r_lo = min(r - base_yaw for r in rel)
        r_hi = max(r - base_yaw for r in rel)
        j7_now = robot_joints()[6]
        chosen_y0 = None
        best_bad = None
        cands = []
        for kk in range(-3, 4):
            y0 = base_yaw + kk * math.pi
            j7s = j7_now + S7["s"] * (y0 - cur_yaw)
            a = j7s + S7["s"] * r_lo
            b = j7s + S7["s"] * r_hi
            lo = min(a, b)
            hi = max(a, b)
            viol = max(0.0, hi - J7_LIM) + max(0.0, -J7_LIM - lo)
            cands.append((viol, abs(y0 - cur_yaw), y0, round(lo, 2), round(hi, 2)))
        cands.sort()
        viol, cost, y0, lo, hi = cands[0]
        yaws = [y0 + (r - base_yaw) for r in rel]
        tried = [(round(c[2], 2), round(c[0], 2), c[3], c[4]) for c in cands[:3]]
        low_ok = (abs(wrap_half(cur_yaw - row_yaw)) < LOW_TURN and abs(wrap_half(y0 - row_yaw)) < LOW_TURN
                  and abs(y0 - cur_yaw) < 2 * LOW_TURN)
        big = not low_ok
        note("move " + str(m) + " frames " + str(len(seg)) + " yaw " + str(round(cur_yaw, 2)) + "->" + str(round(y0, 2)) +
             " sweep " + str(round(yaws[-1] - yaws[0], 2)) + " tried " + str(tried) + " lift " + str(big or first))
        if big or first:
            z_from = tcp[2] if first else seg[0][2]
            turn_at(seg[0], z_from, seg[0][2], z_high, q_demo, cur_yaw, y0, base, True)
        elif abs(y0 - cur_yaw) > 0.02:
            turn_at(seg[0], seg[0][2], seg[0][2], z_high, q_demo, cur_yaw, y0, base, False)
        res = ik_chain(seg, yaws, q_demo, base, robot_joints())
        note("  chain ori_err " + str(round(res[1], 3)) + " pos_err " + str(round(res[2], 4)) + " jump " + str(round(res[3], 3)) +
             " j7 " + str(round(robot_joints()[6], 2)))
        first = False
        replay(res[0], hold=False)
        cur_yaw = yaws[-1]
        note("  done ticks " + str(EXEC["ticks"]))
    for h in range(HOLD_TICKS):
        if not send(robot_joints()):
            break


# ---------------------------------------------------------------- main
def main():
    ctx = get_task_context()
    report["task"] = ctx.language
    note("task: " + str(ctx.language))
    st0 = get_robot_state()
    EXEC["embodiment"] = st0.embodiment
    base = st0.base_frame
    q_start = robot_joints()

    video = cam_robomme.get_conditioning_video()
    n = len(video)
    note("video frames " + str(n))
    vj = [[float(v) for v in fr.robot_state.joint_positions["primary"]] for fr in video]
    vp = []
    vq = []
    for fr in video:
        ee = fr.robot_state.end_effector_poses["primary"]
        vp.append([float(v) for v in ee.position])
        vq.append([float(v) for v in ee.quaternion_wxyz])
    note("video start dist to q_start " + str(round(maxabs(vj[0], q_start), 4)) +
         " end dist " + str(round(maxabs(vj[-1], q_start), 4)))
    if DUMP:
        print("VPATH " + ";".join(",".join(str(round(v, 4)) for v in vp[i]) for i in range(0, n, 2)))

    # drop a trailing frame equal to the live start (the first execution observation)
    if n > 3 and maxabs(vj[-1], q_start) < 0.02 and maxabs(vj[-2], q_start) > 0.02:
        vj = vj[:-1]
        vp = vp[:-1]
        vq = vq[:-1]
        note("dropped trailing live-start frame")

    cam_v = video[0].cameras["front"]
    obs = get_observation()
    cam_l = obs.cameras["front"]
    note("video front cam pos " + str([round(float(v), 4) for v in cam_v.camera_pose.position]) +
         " live " + str([round(float(v), 4) for v in cam_l.camera_pose.position]))
    dump_image("video0_front", cam_v, 2)
    dump_image("live_front", cam_l, 2)

    A = detect_targets(cam_v, "video")
    B = detect_targets(cam_l, "live")
    mapper = None
    rot = 0.0
    As = None
    Bs = None
    if len(A) >= 2 and len(A) == len(B):
        As, Bs, rot = order_rows(A, B)
        resid = 0.0
        for k in range(len(As)):
            resid = max(resid, math.hypot(As[k][0] - Bs[k][0], As[k][1] - Bs[k][1]))
        note("row rotation deg " + str(round(rot * 180 / math.pi, 2)) + " max target displacement " + str(round(resid, 4)))
        report["fit"] = ["polyline", round(rot, 4), round(resid, 4), len(A)]
        if resid > ID_TRANS:
            mapper = ("poly", As, Bs)
    elif len(A) >= 2 and len(B) >= 2:
        fit = fit_rigid(A, B)
        if fit is not None:
            th, ca, cb, rms, npair = fit
            rot = th
            note("count mismatch " + str(len(A)) + " vs " + str(len(B)) + "; rigid fit theta_deg " +
                 str(round(th * 180 / math.pi, 2)) + " rms " + str(round(rms, 4)))
            report["fit"] = ["rigid", round(th, 4), round(rms, 4), npair, len(A), len(B)]
            mapper = ("rigid", (th, ca, cb))
    else:
        note("not enough targets for alignment")

    report["identity"] = mapper is None
    qz = [math.cos(rot / 2), 0.0, 0.0, math.sin(rot / 2)]
    poses = []
    for i in range(len(vp)):
        if mapper is None:
            x2, y2 = vp[i][0], vp[i][1]
        elif mapper[0] == "poly":
            x2, y2 = map_polyline(mapper[1], mapper[2], vp[i][0], vp[i][1])
        else:
            x2, y2 = apply_tf(mapper[1], vp[i][0], vp[i][1])
        poses.append(([x2, y2, vp[i][2]], quat_mul(qz, vq[i]) if mapper is not None else vq[i]))
    if DUMP and mapper is not None:
        print("MPATH " + ";".join(",".join(str(round(v, 4)) for v in poses[i][0]) for i in range(0, len(poses), 2)))

    # table-level drawing height of the demonstration and its first frame
    zmin = min(p[2] for p in vp)
    i0 = 0
    for i in range(len(vp)):
        if vp[i][2] <= zmin + 0.003:
            i0 = i
            break
    note("demo drawing tcp z " + str(round(zmin, 4)) + " first at frame " + str(i0))
    iv = min(i0 + 2, n - 1)
    for kk in range(6):
        fi = i0 + int((n - 1 - i0) * kk / 5.0)
        dump_image("video_f" + str(fi) + "_front", video[fi].cameras["front"], 2)
    dump_image("video_f" + str(iv) + "_wrist", video[iv].cameras["wrist"], 2)
    vtcp = vp[iv]
    vlow = tool_low_z(["front"], vtcp, TABLE["vz"], video[iv])
    note("video tool at frame " + str(iv) + " tcp " + str([round(v, 4) for v in vtcp]) + " low " + fmt_low(vlow))
    vtip = vlow["front"][0] if ("front" in vlow and vlow["front"][1] >= 3) else None

    if mapper is None:
        report["mode"] = "joint_replay"
        joints = vj
    else:
        report["mode"] = "aligned_tcp_replay:" + mapper[0]
        joints, fails = solve_path(poses, q_start, base)

    # phase 1: up to the first drawing frame
    replay(joints[:i0 + 1], hold=False)
    for settle in range(8):
        if not send(joints[i0]):
            break
    if EXEC["stopped"]:
        return
    tcp = [float(v) for v in get_robot_state().end_effector_poses["primary"].position]
    table_z = TABLE["z"]
    low = tool_low_z(["front"], tcp, table_z)
    note("calib tcp " + str([round(v, 4) for v in tcp]) + " table_z " + str(round(table_z, 4)) + " tool low " +
         fmt_low(low))
    obs_c = get_observation()
    dump_image("live_contact_front", obs_c.cameras["front"], 2)
    dump_image("live_contact_wrist", obs_c.cameras["wrist"], 2)
    dz = 0.0
    ltip = low["front"][0] if ("front" in low and low["front"][1] >= 3) else None
    if vtip is not None and ltip is not None:
        # same measurement in both scenes, same TCP height: the difference is the tool change
        dz = (ltip - tcp[2]) - (vtip - vtcp[2])
        note("tip below tcp: demo " + str(round(vtcp[2] - vtip, 4)) + " live " + str(round(tcp[2] - ltip, 4)))
    else:
        note("tool tip not measured (demo " + str(vtip) + ", live " + str(ltip) + "); no height change")
    if dz < MIN_LOWER:
        dz = 0.0
    dz = min(dz, MAX_LOWER, tcp[2] - (table_z + MIN_TCP_CLEAR))
    if dz < 0:
        dz = 0.0
    report["lower_m"] = round(dz, 4)
    note("lowering drawing path by " + str(round(dz, 4)))

    if dz < 0.004:
        replay(joints[i0:])
    elif As is None:
        note("short tool but no target correspondence; replaying lowered path")
        low_poses = [([p[0], p[1], p[2] - dz if p[2] <= zmin + 0.01 else p[2]], q) for (p, q) in poses[i0:]]
        ljoints, lf = solve_path(low_poses, robot_joints(), base)
        replay(ljoints)
    else:
        visits, moves = extract_moves(vp, As, zmin)
        note("demo visits " + str([v[0] for v in visits]) + " moves " + str(moves))
        report["moves"] = moves
        z_draw = zmin - dz
        vf = visit_frames(vp, As, zmin, i0)
        note("visit frames " + str(vf))
        follow_short_tool(poses, i0, vf, z_draw, zmin + SAFE_LIFT, vq[i0], base, zmin, Bs)
        report["mode"] = report["mode"] + "+short_tool_follow"

    report["ticks"] = EXEC["ticks"]
    try:
        ee = get_robot_state().end_effector_poses["primary"]
        report["final_tcp"] = [round(float(v), 4) for v in ee.position]
    except Exception:
        pass


try:
    main()
except Exception as main_exc:
    report["error"] = str(main_exc)[:400]
    print("program error: " + str(main_exc)[:400])
result = report

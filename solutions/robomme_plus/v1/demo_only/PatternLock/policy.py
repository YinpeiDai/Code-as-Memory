"""PatternLock (RoboMME-Plus) policy.

Video phase: the stick (standard mount, tip == TCP) visits lattice buttons; we read the visited lattice
indices from the recorded TCP path. Execution phase: the button board may be rotated/scaled/translated
and the stick may be re-mounted at another angle/length. We re-detect the 5x5 button lattice in front
depth, estimate the stick tip in the tool frame from wrist depth, orient the gripper so the stick axis
(grasp pivot -> tip) points straight down, and trace the same index sequence with the tip 7 cm above
the table (expert height), straight segments, short dwell at each node.
"""

PRESS_Z = 0.070          # expert tip height while pressing / moving (m), all 3 demos
APPROACH_DZ = 0.06       # extra tip height for the first approach
BUTTON_TOP_Z = 0.0156    # button top height from front depth
PIVOT = (0.0, 0.0, -0.092)   # stick grasp pivot in tool frame (fit over 3 demos)
TIP_BIAS = (0.00656, -0.00268, -0.00248)  # deepest-visible-stick estimate minus true tip (tool frame), standard stick (video, all demos)
FRONT_BIAS = (-0.0023, 0.0)  # true node minus front-depth top-centroid (world xy), demos 0-2 video boards
STEP_LEN = 0.006         # commanded advance per control step (m); expert peaks ~6 mm/frame
ROT_STEP = 0.02          # commanded rotation per control step (rad)
NODE_TOL = 0.0025        # TCP settle tolerance (m)
DWELL = 12               # max steps held at each node (early exit once the button looks red)
VISIT_R = 0.35           # fraction of lattice spacing: tip within this of a node = visit (video)
VISIT_ZMAX = 0.10        # tip must be below this to count as visiting (video)
SLOW_V = 0.002           # tip speed (m/frame) below which the video stick is dwelling
SLOW_FRAMES = 3          # consecutive slow frames on one node = a pattern node


# ---------------------------------------------------------------- geometry
def _rot(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def _rpy(R):
    pitch = -math.asin(max(-1.0, min(1.0, float(R[2, 0]))))
    roll = math.atan2(float(R[2, 1]), float(R[2, 2]))
    yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
    return [roll, pitch, yaw]


def _axis_angle(axis, ang):
    a = np.asarray(axis, dtype=float)
    n = float(np.linalg.norm(a))
    if n < 1e-12 or abs(ang) < 1e-12:
        return np.eye(3)
    a = a / n
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * (K @ K)


def _log_rot(R):
    c = max(-1.0, min(1.0, (float(np.trace(R)) - 1.0) / 2.0))
    ang = math.acos(c)
    if ang < 1e-9:
        return np.array([0.0, 0.0, 1.0]), 0.0
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    n = float(np.linalg.norm(v))
    if n < 1e-9:
        # ~180 deg: axis from the largest diagonal entry
        k = int(np.argmax(np.diag(R)))
        col = (R[:, k] + np.eye(3)[:, k])
        return col / max(1e-9, float(np.linalg.norm(col))), ang
    return v / n, ang


def _tcp_rot(f):
    t = [float(v) for v in f.tcp]
    return np.array(t[:3]), _rot(t[3], t[4], t[5])


def _world_points(depth, K, E, mask):
    v, u = np.nonzero(mask)
    if len(v) == 0:
        return np.zeros((0, 3)), v, u
    z = depth[v, u].astype(float) / 1000.0
    K = np.asarray(K, dtype=float)
    E = np.asarray(E, dtype=float)
    x = (u + 0.5 - K[0, 2]) / K[0, 0] * z
    y = (v + 0.5 - K[1, 2]) / K[1, 1] * z
    pc = np.stack([x, y, z], 1)
    pw = (pc - E[:, 3]) @ E[:, :3]
    return pw, v, u


def _project(K, E, p):
    E = np.asarray(E, dtype=float)
    K = np.asarray(K, dtype=float)
    pc = E[:, :3] @ np.asarray(p, dtype=float) + E[:, 3]
    if pc[2] <= 1e-6:
        return None
    uv = K @ pc
    return float(uv[0] / uv[2]), float(uv[1] / uv[2])


# ---------------------------------------------------------------- perception: buttons / lattice
def _button_centers(f):
    """World xy of button tops from front depth (robot assumed not occluding)."""
    depth = getattr(f, "front_depth", None)
    K = getattr(f, "front_K", None)
    E = getattr(f, "front_extrinsic", None)
    if depth is None or K is None or E is None:
        return []
    depth = np.asarray(depth)
    pw, _, _ = _world_points(depth, K, E, depth > 0)
    if len(pw) == 0:
        return []
    inside = (np.abs(pw[:, 0]) < 0.7) & (np.abs(pw[:, 1]) < 0.7)
    keep = (pw[:, 2] > 0.0115) & (pw[:, 2] < 0.08) & inside
    pts = pw[keep]
    tall = pw[(pw[:, 2] > 0.03) & (pw[:, 2] < 0.15) & inside][:, :2]   # robot base / other tall objects
    if len(tall) > 4000:
        tall = tall[::int(len(tall) // 4000) + 1]
    centers = []
    remaining = np.ones(len(pts), dtype=bool)
    guard = 0
    while remaining.any() and guard < 200:
        guard += 1
        idx = np.flatnonzero(remaining)
        seed = pts[idx[0], :2]
        for _ in range(5):
            d = np.linalg.norm(pts[idx, :2] - seed, axis=1)
            mem = idx[d < 0.026]
            if len(mem) == 0:
                break
            seed = pts[mem, :2].mean(0)
        d = np.linalg.norm(pts[idx, :2] - seed, axis=1)
        mem = idx[d < 0.03]
        if len(mem) == 0:
            mem = idx[:1]
        remaining[mem] = False
        cl = pts[mem]
        zmax = float(cl[:, 2].max())
        if len(cl) < 5 or zmax > 0.026:
            continue
        c = cl[:, :2].mean(0)
        if len(tall) and float(np.min(np.linalg.norm(tall - c, axis=1))) < 0.035:
            continue
        centers.append([float(c[0]) + FRONT_BIAS[0], float(c[1]) + FRONT_BIAS[1]])
    return centers


def _lattice(centers):
    """Fit a square lattice. Returns dict(center, a, b, spacing, nodes{(i,j):xy}, n) or None.

    Basis a is the lattice direction closest to world +x, b = a rotated +90 deg. Indices are
    relative to the centre of the detected index extents.
    """
    if len(centers) < 4:
        return None
    P = np.array(centers, dtype=float)
    vecs = []
    for k in range(len(P)):
        d = np.linalg.norm(P - P[k], axis=1)
        d[k] = 1e9
        vecs.append(P[int(np.argmin(d))] - P[k])
    vecs = np.array(vecs)
    lens = np.linalg.norm(vecs, axis=1)
    s = float(np.median(lens))
    if s < 0.02:
        return None
    good = np.abs(lens - s) < 0.25 * s
    # drop isolated detections (no neighbour at the lattice spacing)
    P = P[good]
    vecs = vecs[good]
    if len(P) < 4:
        return None
    alpha = np.arctan2(vecs[:, 1], vecs[:, 0])
    # 4-fold circular mean: lattice direction in (-45, 45] deg, closest to world +x
    th = 0.25 * math.atan2(float(np.mean(np.sin(4 * alpha))), float(np.mean(np.cos(4 * alpha))))
    a = s * np.array([math.cos(th), math.sin(th)])
    b = s * np.array([-math.sin(th), math.cos(th)])
    M = np.c_[a, b]
    # anchor at the member closest to the centroid so rounding is stable
    c0 = P[int(np.argmin(np.linalg.norm(P - P.mean(0), axis=1)))]
    ij = np.linalg.solve(M, (P - c0).T).T
    I = np.round(ij).astype(int)
    inl = np.abs(ij - I).max(1) < 0.3
    o = c0
    for _ in range(3):
        if int(inl.sum()) < 4:
            return None
        A = np.c_[I[inl], np.ones(int(inl.sum()))]
        sol = np.linalg.lstsq(A, P[inl], rcond=None)[0]
        a, b, o = sol[0], sol[1], sol[2]
        M = np.c_[a, b]
        ij = np.linalg.solve(M, (P - o).T).T
        I = np.round(ij).astype(int)
        inl = np.abs(ij - I).max(1) < 0.3
    P = P[inl]
    ij = ij[inl]
    I = I[inl]
    res = float(np.abs(ij - I).max())
    lo, hi = I.min(0), I.max(0)
    cidx = (lo + hi) / 2.0
    center = o + cidx[0] * a + cidx[1] * b
    nodes = {}
    for k in range(len(I)):
        nodes[(float(I[k, 0] - cidx[0]), float(I[k, 1] - cidx[1]))] = [float(P[k, 0]), float(P[k, 1])]
    return {"center": [float(center[0]), float(center[1])], "a": [float(a[0]), float(a[1])],
            "b": [float(b[0]), float(b[1])], "spacing": float((np.linalg.norm(a) + np.linalg.norm(b)) / 2),
            "n": int(len(P)), "extent": [int(hi[0] - lo[0] + 1), int(hi[1] - lo[1] + 1)], "res": res,
            "pts": P.tolist(), "idx": I.tolist()}


def _trim_lattice(lat, expect):
    """If the fitted lattice is larger than the expected button counts (stray detections on its rim),
    keep the expected-size window holding the most detections and refit."""
    if lat is None or expect is None:
        return lat
    ex = [int(expect[0]), int(expect[1])]
    if lat["extent"][0] <= ex[0] and lat["extent"][1] <= ex[1]:
        return lat
    I = np.array(lat["idx"], dtype=int)
    P = np.array(lat["pts"], dtype=float)
    lo, hi = I.min(0), I.max(0)
    best, keep = -1, None
    for i0 in range(int(lo[0]), int(max(lo[0], hi[0] - ex[0] + 1)) + 1):
        for j0 in range(int(lo[1]), int(max(lo[1], hi[1] - ex[1] + 1)) + 1):
            m = (I[:, 0] >= i0) & (I[:, 0] < i0 + ex[0]) & (I[:, 1] >= j0) & (I[:, 1] < j0 + ex[1])
            if int(m.sum()) > best:
                best, keep = int(m.sum()), m
    if keep is None or best < 4:
        return lat
    refit = _lattice(P[keep].tolist())
    return refit if refit is not None else lat


def _lat_point(lat, di, dj):
    c, a, b = lat["center"], lat["a"], lat["b"]
    return [c[0] + di * a[0] + dj * b[0], c[1] + di * a[1] + dj * b[1]]


def _lat_index(lat, xy):
    a, b, c = np.array(lat["a"]), np.array(lat["b"]), np.array(lat["center"])
    return np.linalg.solve(np.c_[a, b], np.asarray(xy, dtype=float) - c)


# ---------------------------------------------------------------- perception: stick tip
def _stick_tip(f):
    """Stick tip in the tool frame from wrist depth (gripper high above the table).

    Returns (tip[3], info). tip falls back to the TCP (0,0,0) when no stick pixels are seen.
    """
    depth = getattr(f, "wrist_depth", None)
    K = getattr(f, "wrist_K", None)
    E = getattr(f, "wrist_extrinsic", None)
    if depth is None or K is None or E is None:
        return [0.0, 0.0, 0.0], {"ok": False, "why": "no wrist depth"}
    depth = np.asarray(depth)
    mask = (depth > 0) & (depth < 250)
    n = int(mask.sum())
    if n < 40:
        return [0.0, 0.0, 0.0], {"ok": False, "why": "few stick pixels", "n": n}
    if n > 0.3 * depth.size:
        return [0.0, 0.0, 0.0], {"ok": False, "why": "camera too close to the scene", "n": n}
    pw, v, u = _world_points(depth, K, E, mask)
    p0, R0 = _tcp_rot(f)
    q = (pw - p0) @ R0          # tool frame
    dv = depth[v, u].astype(float)
    sel = dv >= dv.max() - 3.0
    tip = q[sel].mean(0) - np.array(TIP_BIAS)
    h, w = depth.shape[0], depth.shape[1]
    vv, uu = v[sel], u[sel]
    on_border = bool((vv.min() <= 0) or (uu.min() <= 0) or (vv.max() >= h - 1) or (uu.max() >= w - 1))
    return [float(x) for x in tip], {"ok": True, "n": n, "deepest_mm": float(dv.max()), "tip_on_border": on_border}


def _stick_orientation(R0, tip):
    """Gripper rotation that makes the stick axis (pivot->tip) point world-down, minimal turn from R0."""
    d = np.array(tip, dtype=float) - np.array(PIVOT)
    n = float(np.linalg.norm(d))
    if n < 0.01:
        return R0, 0.0
    w = R0 @ (d / n)
    down = np.array([0.0, 0.0, -1.0])
    ax = np.cross(w, down)
    s = float(np.linalg.norm(ax))
    c = float(np.dot(w, down))
    ang = math.atan2(s, c)
    if ang > math.radians(50):
        ang = math.radians(50)   # cap tilt; beyond this the demos give no evidence
    Ra = _axis_angle(ax, ang) if s > 1e-9 else np.eye(3)
    return Ra @ R0, ang


# ---------------------------------------------------------------- perception: video pattern
def _video_indices(demo, lat, tip_tool):
    """Ordered lattice indices where the stick tip STOPS during the video (consecutive dups removed).

    The expert dwells ~5-10 frames on every pattern node and sweeps over intermediate nodes without
    stopping (those buttons do not light up), so only low-speed frames near a node count.
    Returns (seq, n_slow_frames).
    """
    T = np.array(tip_tool, dtype=float)
    s = lat["spacing"]
    keys = _lat_keys(lat)
    ex = lat["extent"]
    half = np.array([0.5 if int(ex[0]) % 2 == 0 else 0.0, 0.5 if int(ex[1]) % 2 == 0 else 0.0])
    tips = []
    for f in demo:
        p, R = _tcp_rot(f)
        tips.append(p + R @ T)
    seq = []
    run_key, run_len, slow = None, 0, 0
    for k in range(1, len(tips)):
        t = tips[k]
        v = float(np.linalg.norm(tips[k] - tips[k - 1]))
        key = None
        if t[2] < VISIT_ZMAX and v < SLOW_V:
            ij = _lat_index(lat, t[:2])
            r = np.round(ij - half) + half
            dist = float(np.linalg.norm(ij - r)) * s
            cand = (float(r[0]), float(r[1]))
            if dist < min(VISIT_R * s, 0.02) and cand in keys:
                key = cand
                slow += 1
        if key is not None and key == run_key:
            run_len += 1
        else:
            run_key, run_len = key, (1 if key is not None else 0)
        if run_key is not None and run_len == SLOW_FRAMES:
            if not seq or seq[-1] != [run_key[0], run_key[1]]:
                seq.append([run_key[0], run_key[1]])
    return seq, slow


def _video_indices_vision(demo, lat):
    """Fallback: order in which lattice buttons turn red in the front camera during the video."""
    keys = sorted(_lat_keys(lat))
    pts = [_lat_point(lat, k[0], k[1]) for k in keys]
    seq = []
    prev = set()
    stride = 1 if len(demo) <= 1500 else 2
    for idx in range(0, len(demo), stride):
        f = demo[idx]
        lit = set()
        for k, xy in zip(keys, pts):
            v = _red_fraction(f, xy, "front")
            if v is not None and v > 0.25:
                lit.add(k)
        for k in sorted(lit - prev):
            if not seq or seq[-1] != [k[0], k[1]]:
                seq.append([k[0], k[1]])
        prev = lit
    return seq


def _lat_keys(lat):
    ex = lat["extent"]
    keys = set()
    for i in range(ex[0]):
        for j in range(ex[1]):
            keys.add((float(i - (ex[0] - 1) / 2.0), float(j - (ex[1] - 1) / 2.0)))
    return keys


def _red_fraction(f, xy, cam):
    """Fraction of strongly red pixels within ~1 cm of the button-top centre in one camera (None if unseen)."""
    rgb = getattr(f, cam + "_rgb", None)
    K = getattr(f, cam + "_K", None)
    E = getattr(f, cam + "_extrinsic", None)
    if rgb is None or K is None or E is None:
        return None
    p = np.array([xy[0], xy[1], BUTTON_TOP_Z])
    uv = _project(K, E, p)
    uv2 = _project(K, E, p + np.array([0.01, 0.0, 0.0]))
    uv3 = _project(K, E, p + np.array([0.0, 0.01, 0.0]))
    if uv is None or uv2 is None or uv3 is None:
        return None
    r = max(1.5, min(30.0, 0.5 * (math.hypot(uv2[0] - uv[0], uv2[1] - uv[1]) + math.hypot(uv3[0] - uv[0], uv3[1] - uv[1]))))
    h, w = rgb.shape[0], rgb.shape[1]
    u0, v0 = int(round(uv[0])), int(round(uv[1]))
    ri = int(math.ceil(r))
    if u0 - ri < 0 or v0 - ri < 0 or u0 + ri >= w or v0 + ri >= h:
        return None
    patch = np.asarray(rgb[v0 - ri:v0 + ri + 1, u0 - ri:u0 + ri + 1]).astype(int)
    yy, xx = np.mgrid[-ri:ri + 1, -ri:ri + 1]
    disk = (xx * xx + yy * yy) <= r * r
    red = (patch[..., 0] > 140) & (patch[..., 1] < 90) & (patch[..., 2] < 90) & (patch[..., 0] - patch[..., 1] > 80)
    return float(red[disk].mean())


def _is_lit(f, xy):
    vals = [_red_fraction(f, xy, c) for c in ("wrist", "front")]
    seen = [v for v in vals if v is not None]
    if not seen:
        return None, vals
    return bool(max(seen) > 0.25), vals


# ---------------------------------------------------------------- control helpers
def _roll_cmd(robot, roll):
    """Expert convention: roll in [0, 2pi) (e.g. 3.14 for a measured -3.14). Respect action bounds."""
    r = roll % (2 * math.pi)
    names = list(robot.action_names) if robot.action_names else []
    lo, hi = None, None
    if "roll" in names:
        k = names.index("roll")
        lo = robot.action_low[k] if robot.action_low and k < len(robot.action_low) else None
        hi = robot.action_high[k] if robot.action_high and k < len(robot.action_high) else None
    for cand in (r, r - 2 * math.pi, r + 2 * math.pi):
        if (lo is None or cand >= lo) and (hi is None or cand <= hi):
            return cand
    return r


def _send(robot, pos, R):
    rpy = _rpy(R)
    return robot.step(float(pos[0]), float(pos[1]), float(pos[2]), _roll_cmd(robot, rpy[0]),
                      float(rpy[1]), float(rpy[2]), -1.0)


def _goto(robot, pos, R, settle_max=60, tol=NODE_TOL):
    """Straight-line TCP move with orientation slerp, then settle. Returns (steps, final_err)."""
    f = robot.now()
    p0, R0 = _tcp_rot(f)
    goal = np.asarray(pos, dtype=float)
    dist = float(np.linalg.norm(goal - p0))
    ax, ang = _log_rot(R @ R0.T)
    n = max(1, int(math.ceil(max(dist / STEP_LEN, ang / ROT_STEP))))
    steps = 0
    for k in range(1, n + 1):
        s = k / float(n)
        _send(robot, p0 + (goal - p0) * s, _axis_angle(ax, ang * s) @ R0)
        steps += 1
    prev = None
    acc = np.zeros(3)
    still = 0
    for _ in range(settle_max):
        p, _ = _tcp_rot(robot.now())
        err = float(np.linalg.norm(p - goal))
        step_mv = float(np.linalg.norm(p - prev)) if prev is not None else 1.0
        moving = step_mv > 0.0008
        if err < tol and not moving:
            break
        still = still + 1 if step_mv < 0.0003 else 0
        if still >= 4:
            if err < 3 * tol and still >= 8:
                break            # converged with a small steady offset; accept
            # bounded integral correction of a steady-state offset
            acc = acc + 0.5 * (goal - p)
            n = float(np.linalg.norm(acc))
            if n > 0.01:
                acc = acc * (0.01 / n)
            still = 0
        prev = p
        _send(robot, goal + acc, R)
        steps += 1
    p, _ = _tcp_rot(robot.now())
    return steps, float(np.linalg.norm(p - goal))


def _tip_world(f, tip_tool):
    p, R = _tcp_rot(f)
    return p + R @ np.asarray(tip_tool, dtype=float)


def _tcp_for_tip(tip_xyz, R, tip_tool):
    return np.asarray(tip_xyz, dtype=float) - R @ np.asarray(tip_tool, dtype=float)


def _dwell(robot, pos, R, xy, steps, early=True):
    """Hold pos; return (steps_used, lit). With early=True stop as soon as the target looks red."""
    lit = None
    used = 0
    for k in range(int(steps)):
        _send(robot, pos, R)
        used += 1
        l, _ = _is_lit(robot.now(), xy)
        if l:
            lit = True
            if early:
                return used, True
        elif l is not None and lit is None:
            lit = False
    return used, lit


# ---------------------------------------------------------------- act tools
def act_press_node(robot, target, tip_tool, rpy, press_z=PRESS_Z, lift=0.0, dwell=DWELL, search=False,
                   offset=None, max_steps=1300):
    """Move the stick tip to button `target` [x,y] (+ learned `offset` [dx,dy]) at press_z and dwell.

    tip_tool: stick tip in tool frame [x,y,z]; rpy: gripper orientation [roll,pitch,yaw] that keeps the
    stick vertical. lift>0: first go to the node `lift` m higher (orientation blended during the
    transfer), then descend. Otherwise move in a straight line at the current height. After settling,
    holds up to `dwell` steps (buttons light after ~6 steady steps; stops early once red) and, when
    search=True and the target does not turn red, holds longer and tries 5 / 10 mm offsets.
    Returns tip error, lit state, the offset that was in use when the button lit, and steps.
    """
    R = _rot(float(rpy[0]), float(rpy[1]), float(rpy[2]))
    T = [float(v) for v in tip_tool]
    xy = [float(target[0]), float(target[1])]
    off = [0.0, 0.0] if offset is None else [float(offset[0]), float(offset[1])]
    used = 0
    pre_lit, _ = _is_lit(robot.now(), xy)
    early = not pre_lit   # a still-red revisited button gives no arrival evidence: dwell fully
    if lift and lift > 0:
        pre = _tcp_for_tip([xy[0] + off[0], xy[1] + off[1], press_z + lift], R, T)
        s, _ = _goto(robot, pre, R, settle_max=40, tol=0.006)
        used += s
    goal = _tcp_for_tip([xy[0] + off[0], xy[1] + off[1], press_z], R, T)
    s, err = _goto(robot, goal, R)
    used += s
    s, lit = _dwell(robot, goal, R, xy, dwell, early)
    used += s
    tried = 0
    lit_off = list(off) if lit else None
    if search and not lit and early:
        s, lit = _dwell(robot, goal, R, xy, 10)
        used += s
        if lit:
            lit_off = list(off)
        offs = [(0.005, 0.0), (-0.005, 0.0), (0.0, 0.005), (0.0, -0.005),
                (0.010, 0.0), (-0.010, 0.0), (0.0, 0.010), (0.0, -0.010)]
        for dx, dy in offs:
            if lit or used > max_steps - 60:
                break
            o2 = [off[0] + dx, off[1] + dy]
            g2 = _tcp_for_tip([xy[0] + o2[0], xy[1] + o2[1], press_z], R, T)
            s1, _ = _goto(robot, g2, R, settle_max=20)
            s2, lit = _dwell(robot, g2, R, xy, 10)
            used += s1 + s2
            tried += 1
            if lit:
                lit_off = o2
    tip = _tip_world(robot.now(), T)
    return {"tip_err_xy": float(math.hypot(tip[0] - xy[0] - off[0], tip[1] - xy[1] - off[1])),
            "tip_z": float(tip[2]), "tcp_err": err, "lit": lit, "was_lit_before": bool(pre_lit),
            "search_tries": tried, "lit_offset": lit_off, "steps": used}


def act_lift(robot, dz=0.08, steps_max=200):
    """Raise the TCP by dz keeping orientation (used before retracing). Returns steps and final z."""
    f = robot.now()
    p, R = _tcp_rot(f)
    s, err = _goto(robot, p + np.array([0.0, 0.0, float(dz)]), R, settle_max=30, tol=0.006)
    return {"steps": s, "z": float(robot.now().tcp[2])}


def act_hold(robot, steps=10):
    """Hold the current pose for `steps` control steps (gripper closed)."""
    f = robot.now()
    p = [float(v) for v in f.tcp]
    n = int(max(1, min(int(steps), 200)))
    for _ in range(n):
        robot.step(p[0], p[1], p[2], _roll_cmd(robot, p[3]), p[4], p[5], -1.0)
    return {"held": n}


# ---------------------------------------------------------------- perceive tools
def perceive_video_pattern(obs):
    """Read the demonstrated pattern from the task video frames (phase "demo").

    Returns {"nodes": [[di,dj],...] lattice indices relative to the board centre, "lattice":
    [[cx,cy],[ax,ay],[bx,by],[nx,ny]] of the video board, "tip": video stick tip (tool frame),
    "n_demo": frames, "ok": bool, "why": text}.
    """
    demo = [f for f in obs.frames if f.phase == "demo"]
    out = {"nodes": [], "lattice": None, "tip": [0.0, 0.0, 0.0], "n_demo": len(demo), "ok": False, "why": ""}
    if not demo:
        out["why"] = "no video frames"
        return out
    lat = None
    for f in [demo[0], demo[min(len(demo) - 1, 5)]]:
        lat = _lattice(_button_centers(f))
        if lat is not None:
            break
    if lat is None:
        out["why"] = "video board not detected"
        return out
    tip, tinfo = _stick_tip(demo[0])
    seq, slow = _video_indices(demo, lat, tip)
    src = "tcp"
    vseq = _video_indices_vision(demo, lat)
    if len(seq) < 2 and len(vseq) >= 2:
        seq, src = vseq, "vision"
    out["vision_agrees"] = vseq == seq
    out["nodes"] = seq
    out["lattice"] = [lat["center"], lat["a"], lat["b"], [float(lat["extent"][0]), float(lat["extent"][1])]]
    out["tip"] = tip
    out["ok"] = len(seq) >= 2
    out["why"] = "src=%s n_buttons=%d extent=%s res=%.3f slow=%d tip_ok=%s" % (src, lat["n"], lat["extent"], lat["res"], slow, tinfo.get("ok"))
    return out


def perceive_exec_setup(obs, expect=None):
    """Measure the execution board and the (possibly re-mounted) stick from the current frame.

    expect: [nx, ny] button counts of the video board (stray rim detections are trimmed to it).
    Returns {"lattice": [[cx,cy],[ax,ay],[bx,by],[nx,ny]] or None, "tip": [x,y,z] tool frame,
    "rpy": gripper orientation keeping the stick vertical, "tilt_deg", "why"}.
    """
    f = obs.current
    lat = _lattice(_button_centers(f))
    if lat is None or lat["n"] < lat["extent"][0] * lat["extent"][1]:
        # robot may occlude part of the board in the latest frame: try earlier execution frames
        for g in reversed([h for h in obs.frames if h.phase != "demo"][-6:-1]):
            l2 = _lattice(_button_centers(g))
            if l2 is not None and (lat is None or l2["n"] > lat["n"]):
                lat = l2
    lat = _trim_lattice(lat, expect)
    tip, tinfo = _stick_tip(f)
    p0, R0 = _tcp_rot(f)
    Rs, ang = _stick_orientation(R0, tip)
    out = {"lattice": None, "tip": tip, "rpy": _rpy(Rs), "tilt_deg": math.degrees(ang), "why": ""}
    if lat is not None:
        out["lattice"] = [lat["center"], lat["a"], lat["b"], [float(lat["extent"][0]), float(lat["extent"][1])]]
        out["why"] = "n_buttons=%d extent=%s res=%.3f" % (lat["n"], lat["extent"], lat["res"])
    else:
        out["why"] = "exec board not detected"
    out["why"] += " tip=%s" % (tinfo,)
    return out


def _lat_from_mem(L):
    return {"center": [float(L[0][0]), float(L[0][1])], "a": [float(L[1][0]), float(L[1][1])],
            "b": [float(L[2][0]), float(L[2][1])], "extent": [int(L[3][0]), int(L[3][1])],
            "spacing": float((math.hypot(L[1][0], L[1][1]) + math.hypot(L[2][0], L[2][1])) / 2)}


MEM_FIELDS = ("video_nodes", "video_lattice", "plan", "tip_tool", "grip_rpy", "tip_offset", "next_index",
              "pending", "retries", "passes", "lit_count", "detect_ok", "decisions", "notes")


def perceive_decide(obs, goal, memory, last):
    """PatternLock decision: read video pattern once, map it to the execution board, press node by node.

    Memory: video_nodes / video_lattice from the video; plan (tip targets), tip_tool and grip_rpy from
    the first execution frame; next_index / pending / retries track progress; lit_count / detect_ok
    record red-highlight feedback; passes counts complete traces.
    """
    mem = {k: memory.get(k) for k in MEM_FIELDS}
    for k in ("next_index", "retries", "passes", "lit_count", "decisions"):
        if mem[k] is None:
            mem[k] = 0
    if mem["pending"] is None:
        mem["pending"] = False
    if mem["notes"] is None:
        mem["notes"] = ""
    mem["decisions"] = int(mem["decisions"]) + 1
    cur = obs.current

    if mem["video_nodes"] is None:
        demo_present = any(f.phase == "demo" for f in obs.frames)
        if demo_present:
            vp = perceive_video_pattern(obs)
            mem["video_nodes"] = vp["nodes"]
            mem["video_lattice"] = vp["lattice"]
            mem["notes"] = ("video: %s vision_agrees=%s nodes=%s; " % (vp["why"], vp.get("vision_agrees"), vp["nodes"]))[:600]

    if cur.phase == "demo":
        return {"memory": mem, "act": {"tool": "act_hold", "args": {"steps": 1}}}

    if not mem["video_nodes"]:
        mem["notes"] = (mem["notes"] + " no pattern known; holding.")[-900:]
        return {"memory": mem, "act": {"tool": "act_hold", "args": {"steps": 20}}}

    if mem["plan"] is None:
        expect = mem["video_lattice"][3] if mem["video_lattice"] is not None else None
        ex = perceive_exec_setup(obs, expect)
        L = ex["lattice"]
        if L is None:
            L = mem["video_lattice"]
        lat = _lat_from_mem(L)
        vl = mem["video_lattice"]
        if vl is not None and (int(vl[3][0]) != lat["extent"][0] or int(vl[3][1]) != lat["extent"][1]):
            mem["notes"] += " WARNING extent mismatch video=%s exec=%s;" % (vl[3], lat["extent"])
        mem["plan"] = [_lat_point(lat, float(n[0]), float(n[1])) for n in mem["video_nodes"]]
        mem["tip_tool"] = [float(v) for v in ex["tip"]]
        mem["tip_offset"] = [0.0, 0.0]
        mem["grip_rpy"] = [float(v) for v in ex["rpy"]]
        mem["next_index"] = 0
        mem["pending"] = False
        mem["notes"] = (mem["notes"] + " exec: %s tilt=%.1f;" % (ex["why"], ex["tilt_deg"]))[-900:]

    plan = mem["plan"]
    k = int(mem["next_index"])
    if mem["pending"] and k < len(plan):
        lit = None
        if isinstance(last, str):
            if '"lit": true' in last:
                lit = True
            elif '"lit": false' in last:
                lit = False
        if lit:
            mem["lit_count"] = int(mem["lit_count"]) + 1
            mem["detect_ok"] = True
            lo = _parse_offset(last)
            if lo is not None:
                mem["tip_offset"] = lo
        elif lit is False and mem["detect_ok"] is None and k == 0:
            mem["detect_ok"] = False
        tip = _tip_world(cur, mem["tip_tool"])
        off = mem["tip_offset"] if mem["tip_offset"] is not None else [0.0, 0.0]
        d = math.hypot(tip[0] - plan[k][0] - off[0], tip[1] - plan[k][1] - off[1])
        reached = d < 0.016 and abs(tip[2] - PRESS_Z) < 0.015
        if lit or reached or int(mem["retries"]) >= 1:
            k += 1
            mem["retries"] = 0
        else:
            mem["retries"] = int(mem["retries"]) + 1
        mem["next_index"] = k
        mem["pending"] = False

    if k >= len(plan):
        # Every node visited but the episode is still running: retrace once from a lifted pose.
        if int(mem["passes"]) < 1:
            mem["passes"] = int(mem["passes"]) + 1
            mem["next_index"] = 0
            mem["retries"] = 0
            mem["notes"] = (mem["notes"] + " pass complete without episode end; retracing;")[-900:]
            return {"memory": mem, "act": {"tool": "act_lift", "args": {"dz": 0.08}}}
        return {"memory": mem, "act": {"tool": "act_hold", "args": {"steps": 30}}}

    lift = APPROACH_DZ if k == 0 else 0.0
    mem["pending"] = True
    args = {"target": [float(plan[k][0]), float(plan[k][1])], "tip_tool": mem["tip_tool"],
            "rpy": mem["grip_rpy"], "press_z": PRESS_Z, "lift": lift, "dwell": DWELL,
            "search": mem["detect_ok"] is not False,
            "offset": mem["tip_offset"] if mem["tip_offset"] is not None else [0.0, 0.0]}
    return {"memory": mem, "act": {"tool": "act_press_node", "args": args}}


def _parse_offset(last):
    """Extract the "lit_offset": [dx, dy] list from the previous act result string (None if absent)."""
    key = '"lit_offset": ['
    i = last.find(key)
    if i < 0:
        return None
    j = last.find("]", i)
    if j < 0:
        return None
    parts = last[i + len(key):j].split(",")
    if len(parts) != 2:
        return None
    vals = []
    for p in parts:
        try:
            vals.append(float(p))
        except ValueError:
            return None
    if abs(vals[0]) > 0.03 or abs(vals[1]) > 0.03:
        return None
    return vals

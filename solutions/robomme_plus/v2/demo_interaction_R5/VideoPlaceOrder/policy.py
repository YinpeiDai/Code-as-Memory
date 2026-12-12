"""VideoPlaceOrder (RoboMME-Plus) policy.

Task knowledge (from demos 0-2): during the video the robot places the goal-colour cube on
several purple targets in turn, while the targets themselves repeatedly SWAP positions in
pairs (each pair rotates 180 deg about its midpoint along an ellipse, ~31 frames per swap,
several pairs may swap at once). The set of target rest positions ("slots") never changes;
only the identity of the target in each slot permutes. The goal "place the <colour> cube on
the k-th target it was previously placed on" refers to the physical target identity, so the
policy tracks slot permutations through the whole video and places on the slot that holds
the k-th visited target at execution time.
"""

CUBE_HALF = 0.02
GRASP_Z = 0.019
SAFE_Z = 0.15
CUBE_BIAS = 0.007
ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6,
            "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10,
            "1st": 1, "2nd": 2, "3rd": 3, "4th": 4, "5th": 5, "6th": 6}
COLORS = ("red", "green", "blue")
DISC_R = 0.045            # clustering radius for one target disc (purple ring radius ~0.04 m)
SLOT_TOL = 0.015          # a blob farther than this from every slot counts as moving
FULL_FRAC = 0.6           # a moving blob must show >= this fraction of a full disc's pixels
PAIR_GATE = 0.012         # blob-pair midpoint must be this close to a slot-pair midpoint
PAIR_CTOL = 0.004         # ... and consistent (within this) with the run's median midpoint
RUN_GAP = 8               # frames without evidence that split two swap runs of one pair
SWAP_SPAN = 30            # max span (frames) of one swap's mid-swap evidence (swap ~31 frames, cadence ~40)
MIN_SCORE = 3             # minimum consistent frames for a swap run
REL_SLOT_TOL = 0.035      # a release this close to a slot counts as a placement on a target
DIAG_OFFSET = -0.07       # DIAGNOSTIC ONLY (rollout 6): first place offset in x; 0 in final code


def _parse_goal(goal):
    text = str(goal or "").lower().replace(",", " ").replace(".", " ")
    words = text.split()
    color = None
    for c in COLORS:
        if c in words:
            color = c
            break
    k = None
    for i, w in enumerate(words):
        if w in ORDINALS and i + 1 < len(words) and words[i + 1].startswith("target"):
            k = ORDINALS[w]
    if k is None:
        for w in words:
            if w in ORDINALS:
                k = ORDINALS[w]
                break
    if k is None and "last" in words:
        k = -1
    return color, (k if k is not None else 1)


def _color_mask(rgb, color):
    r = rgb[..., 0].astype(np.int32)
    g = rgb[..., 1].astype(np.int32)
    b = rgb[..., 2].astype(np.int32)
    if color == "red":
        return (r > 120) & (g < 70) & (b < 70) & (r - g > 70)
    if color == "green":
        return (g > 120) & (r < 90) & (b < 90) & (g - r > 60)
    return (b > 120) & (r < 70) & (g < 70) & (b - r > 70)


def _purple(rgb):
    """Lighting-tolerant purple/pink target mask (checked on demo 2's coloured spotlights)."""
    r = rgb[..., 0].astype(np.int32)
    g = rgb[..., 1].astype(np.int32)
    b = rgb[..., 2].astype(np.int32)
    return (b - g > 45) & (r - g > 30) & (b > 90) & (r > 70)


def _calib(frame, fallback):
    K = getattr(frame, "front_K", None)
    E = getattr(frame, "front_extrinsic", None)
    if K is None or E is None:
        return fallback
    return (np.asarray(K, float), np.asarray(E, float))


def _cam_center(E):
    return -E[:, :3].T @ E[:, 3]


def _plane_points(vs, us, K, E, z0):
    R = E[:, :3]
    t = E[:, 3]
    C = -R.T @ t
    dc = np.stack([(us - K[0, 2]) / K[0, 0], (vs - K[1, 2]) / K[1, 1], np.ones(len(us))], 1)
    dw = dc @ R
    s = (z0 - C[2]) / np.where(np.abs(dw[:, 2]) < 1e-9, -1e-9, dw[:, 2])
    p = C[None, :] + s[:, None] * dw
    return p[:, :2], s > 0


def _depth_points(frame, mask, K, E):
    d = getattr(frame, "front_depth", None)
    if d is None:
        return None
    d = np.asarray(d)
    if d.ndim == 3:
        d = d[..., 0]
    vs, us = np.nonzero(mask & (d > 0))
    if len(vs) == 0:
        return np.zeros((0, 3))
    z = d[vs, us].astype(float) / 1000.0
    pc = np.stack([(us - K[0, 2]) * z / K[0, 0], (vs - K[1, 2]) * z / K[1, 1], z], 1)
    return (pc - E[:, 3]) @ E[:, :3]


def _target_xy(frame, calib):
    """World XY of purple pixels lying on the table plane (depth z < 2 cm; rejects the lit arm)."""
    K, E = calib
    m = _purple(np.asarray(frame.front_rgb))
    pts = _depth_points(frame, m, K, E)
    if pts is None:
        vs, us = np.nonzero(m)
        if len(vs) == 0:
            return np.zeros((0, 2))
        xy, ok = _plane_points(vs.astype(float), us.astype(float), K, E, 0.008)
        xy = xy[ok]
    else:
        xy = pts[(pts[:, 2] < 0.02) & (pts[:, 2] > -0.02)][:, :2]
    keep = (np.abs(xy[:, 0]) < 0.7) & (np.abs(xy[:, 1]) < 0.7)
    return xy[keep]


def _cluster(xy, radius=DISC_R, min_n=15):
    """Greedy mean-shift clustering of table points into discs: list of [x, y, n]."""
    pts = np.asarray(xy, float)
    out = []
    if len(pts) < min_n:
        return out
    cell = np.floor(pts / 0.03).astype(np.int64)
    key = cell[:, 0] * 100003 + cell[:, 1]
    left = np.ones(len(pts), bool)
    for _ in range(16):
        if left.sum() < min_n:
            break
        kl = key[left]
        uk, inv, cnt = np.unique(kl, return_inverse=True, return_counts=True)
        idx = np.flatnonzero(left)
        seed = pts[idx[inv == int(np.argmax(cnt))]].mean(0)
        c = seed
        for _ in range(8):
            d2 = np.sum((pts - c) ** 2, 1)
            sel = left & (d2 < radius * radius)
            if not sel.any():
                break
            c2 = pts[sel].mean(0)
            if np.sum((c2 - c) ** 2) < 1e-8:
                c = c2
                break
            c = c2
        d2 = np.sum((pts - c) ** 2, 1)
        sel = left & (d2 < radius * radius)
        n = int(sel.sum())
        if n < min_n:
            # drop the seed cell so the loop progresses
            left[idx[inv == int(np.argmax(cnt))]] = False
            left &= ~sel
            continue
        left &= ~sel
        out.append([float(c[0]), float(c[1]), n])
    return out


def _expected_count(xy, cam, C):
    d = math.sqrt((xy[0] - cam[0]) ** 2 + (xy[1] - cam[1]) ** 2 + cam[2] ** 2)
    return C * 0.4 / d ** 3


def _cube_xyz(frame, color, calib):
    """Goal cube centre estimate (x, y, z, yaw, n_pixels) from the front camera or None."""
    K, E = calib
    mask = _color_mask(np.asarray(frame.front_rgb), color)
    if mask.sum() < 8:
        return None
    pts = _depth_points(frame, mask, K, E)
    if pts is not None and len(pts) >= 8:
        # keep the largest blob
        c = np.median(pts[:, :2], 0)
        near = np.sum((pts[:, :2] - c) ** 2, 1) < 0.04 ** 2
        pts = pts[near]
        top = pts[pts[:, 2] > pts[:, 2].max() - 0.006]
        if len(top) >= 4:
            xy = top[:, :2].mean(0)
            yaw = _square_yaw(top[:, :2])
            cam = -E[:, :3].T @ E[:, 3]
            dv = cam[:2] - xy
            nv = float(np.linalg.norm(dv))
            if nv > 1e-6:
                xy = xy - CUBE_BIAS * dv / nv   # visible front-face rim biases the top centroid toward the camera
            return [float(xy[0]), float(xy[1]), float(pts[:, 2].max()) - CUBE_HALF, yaw, int(len(pts))]
    vs, us = np.nonzero(mask)
    xy, ok = _plane_points(vs.astype(float), us.astype(float), K, E, 2 * CUBE_HALF)
    xy = xy[ok]
    if len(xy) < 4:
        return None
    c = np.median(xy, 0)
    return [float(c[0]), float(c[1]), CUBE_HALF, None, int(len(xy))]


def _square_yaw(xy):
    """Yaw (mod pi/2, in [-pi/4, pi/4)) of a square from its points: minimal bounding-box area."""
    if len(xy) < 6:
        return None
    p = xy - xy.mean(0)
    best, by = None, 0.0
    for k in range(45):
        a = (k * 2.0 - 45.0) * math.pi / 180.0
        ca, sa = math.cos(a), math.sin(a)
        u = p[:, 0] * ca + p[:, 1] * sa
        v = -p[:, 0] * sa + p[:, 1] * ca
        area = (u.max() - u.min()) * (v.max() - v.min())
        if best is None or area < best:
            best, by = area, a
    return float(by)




def _frame_blobs(frames, calib_of):
    return [_cluster(_target_xy(f, calib_of(f))) for f in frames]


def _refine_slots(B, S, cam, C):
    """Median of near-full blobs close to each slot (frame-0 centres can be biased by occlusion)."""
    S = np.array(S, float)
    acc = [[] for _ in range(len(S))]
    for bl in B:
        for (x, y, n) in bl:
            d = np.sqrt(np.sum((S - np.array([x, y])) ** 2, 1))
            j = int(np.argmin(d))
            if d[j] < 0.012 and n >= 0.8 * _expected_count((x, y), cam, C):
                acc[j].append((x, y))
    out = S.copy()
    for j in range(len(S)):
        if len(acc[j]) >= 5:
            out[j] = np.median(np.array(acc[j]), 0)
    return out


def _swap_runs(B, steps, S, cam, C):
    """Detect pairwise slot swaps. Returns accepted runs [(end_step, a, b, score, start_step)].

    Evidence: two moving full discs whose midpoint equals the midpoint of slots a, b (the
    swapping pair stays point-symmetric about it), both away from slots a and b (mid-swap),
    with the midpoint consistent across the run."""
    S = np.asarray(S, float)
    N = len(S)
    if N < 2:
        return []
    M = (S[:, None, :] + S[None, :, :]) / 2
    R = np.sqrt(np.sum((S[:, None, :] - M) ** 2, 2))
    pa, pb = [], []
    for a in range(N):
        for b in range(a + 1, N):
            pa.append(a)
            pb.append(b)
    pa = np.array(pa)
    pb = np.array(pb)
    MP = M[pa, pb]
    G = np.maximum(0.03, 0.5 * R[pa, pb])
    hits = {}
    for i, bl in enumerate(B):
        mv = []
        for (x, y, n) in bl:
            d = np.sqrt(np.sum((S - np.array([x, y])) ** 2, 1))
            if d.min() > SLOT_TOL and n >= FULL_FRAC * _expected_count((x, y), cam, C):
                mv.append([x, y])
        if len(mv) < 2:
            continue
        mv = np.array(mv)
        for u in range(len(mv)):
            for w in range(u + 1, len(mv)):
                mid = (mv[u] + mv[w]) / 2
                dm = np.sqrt(np.sum((MP - mid) ** 2, 1))
                for q in np.flatnonzero(dm < PAIR_GATE):
                    a, b = int(pa[q]), int(pb[q])
                    far = min(np.linalg.norm(mv[u] - S[a]), np.linalg.norm(mv[u] - S[b]),
                              np.linalg.norm(mv[w] - S[a]), np.linalg.norm(mv[w] - S[b]))
                    if far >= G[q]:
                        hits.setdefault((a, b), []).append((i, mid))
    runs = []
    for (a, b), lst in hits.items():
        lst = sorted(lst, key=lambda h: h[0])
        groups = [[lst[0]]]
        for h in lst[1:]:
            # one swap lasts ~31 frames: evidence of the same pair within SWAP_SPAN frames of the
            # group's start belongs to the same swap even across an occlusion gap
            if h[0] - groups[-1][-1][0] > RUN_GAP and h[0] - groups[-1][0][0] > SWAP_SPAN:
                groups.append([h])
            else:
                groups[-1].append(h)
        for g in groups:
            mids = np.array([h[1] for h in g])
            med = np.median(mids, 0)
            good = set(h[0] for h in g if np.linalg.norm(h[1] - med) < PAIR_CTOL)
            if len(good) >= MIN_SCORE:
                runs.append((len(good), a, b, g[0][0], g[-1][0]))
    # resolve conflicts: a slot takes part in at most one swap at a time
    runs.sort(key=lambda r: -r[0])
    acc = []
    for r in runs:
        clash = False
        for q in acc:
            if (set((r[1], r[2])) & set((q[1], q[2]))) and not (r[4] + 6 < q[3] or q[4] + 6 < r[3]):
                clash = True
                break
        if not clash:
            acc.append(r)
    out = []
    for (sc, a, b, i0, i1) in acc:
        out.append((int(steps[min(i1, len(steps) - 1)]), a, b, int(sc), int(steps[i0])))
    out.sort()
    return out


def _gripper_events(frames):
    """Grasp/release events from measured fingers and TCP: list of (kind, index, x, y)."""
    out = []
    holding = False
    for i, f in enumerate(frames):
        fg = getattr(f, "fingers", None)
        tcp = getattr(f, "tcp", None)
        if fg is None or tcp is None:
            return None
        w = float(np.mean(np.asarray(fg, float)))
        z = float(np.asarray(tcp, float)[2])
        if not holding and 0.008 < w < 0.03 and z < 0.08:
            # closing on an object: confirm the width stays in the holding band for a few frames
            ok = True
            for j in range(i + 1, min(len(frames), i + 6)):
                wj = float(np.mean(np.asarray(frames[j].fingers, float)))
                if not (0.008 < wj < 0.034):
                    ok = False
                    break
            if ok:
                holding = True
                out.append(("grasp", i, float(tcp[0]), float(tcp[1])))
        elif holding and (w > 0.034 or w < 0.004):
            holding = False
            if w > 0.034 and z < 0.08:
                out.append(("release", i, float(tcp[0]), float(tcp[1])))
    return out


def _held_colour(frames, i, x, y, calib_of):
    """Colour of the cube resting near (x, y) just before the grasp at frame index i."""
    votes = {}
    for back in (0, 8, 16, 30, 45, 60):
        j = max(0, i - back)
        f = frames[j]
        cal = calib_of(f)
        for col in COLORS:
            c = _cube_xyz(f, col, cal)
            if c is None or c[4] < 15:
                continue
            d = math.hypot(c[0] - x, c[1] - y)
            if d < 0.035:
                votes[col] = votes.get(col, 0) + 1
    if not votes:
        return None
    return max(votes, key=lambda k: votes[k])


def _reference_frame(B, horizon=300):
    """Frame defining target identities: frame 0 unless one of its discs is transient. A rest slot is
    occupied for long consecutive runs (>= 6 frames); a mid-swap position only for 1-2 frames. If frame 0
    has a transient disc, use the first later frame whose discs are all rest slots."""
    H = min(len(B), horizon)

    def is_rest(x, y):
        run = 0
        for j in range(H):
            if any(abs(x - q[0]) < 0.012 and abs(y - q[1]) < 0.012 for q in B[j]):
                run += 1
                if run >= 6:
                    return True
            else:
                run = 0
        return False

    def all_rest(bl):
        big = [q for q in bl if q[2] >= 30]
        return bool(big) and all(is_rest(q[0], q[1]) for q in big), len(big)

    ok, n0 = all_rest(B[0])
    if ok:
        return 0
    best, best_n = 0, -1
    for r in range(1, min(H, 150), 3):
        ok, n = all_rest(B[r])
        if ok and n > best_n:
            best, best_n = r, n
            if n >= n0:
                break
    return best


def _released_colour(frames, i, x, y, calib_of):
    votes = {}
    for fwd in (10, 20, 30):
        j = min(len(frames) - 1, i + fwd)
        f = frames[j]
        cal = calib_of(f)
        for col in COLORS:
            c = _cube_xyz(f, col, cal)
            if c is not None and c[4] >= 15 and math.hypot(c[0] - x, c[1] - y) < 0.035 and c[2] < 0.035:
                votes[col] = votes.get(col, 0) + 1
    if not votes:
        return None
    return max(votes, key=lambda k: votes[k])


def _apply_swaps(occ, swaps, upto_step):
    occ = list(occ)
    for (s1, a, b, sc, s0) in swaps:
        if s1 <= upto_step:
            occ[a], occ[b] = occ[b], occ[a]
    return occ


def _analyze_video(frames, goal):
    color, k = _parse_goal(goal)
    demo = [f for f in frames if getattr(f, "phase", "exec") == "demo"]
    cur = frames[-1]
    base_cal = _calib(cur, None)
    if base_cal is None:
        for f in frames:
            base_cal = _calib(f, None)
            if base_cal is not None:
                break

    def calib_of(f):
        return _calib(f, base_cal)

    info = {"color": color, "k": k, "n_demo": len(demo)}
    use = list(demo) + [cur] if demo else [cur]
    # Online step counters restart at 0 when execution starts, so video timing uses frame indices.
    steps = list(range(len(use)))
    B = _frame_blobs(use, calib_of)
    r0 = _reference_frame(B)
    info["ref_frame"] = r0
    S0 = B[r0]
    if not S0:
        return info
    cam = _cam_center(calib_of(use[0])[1])
    C = float(np.median([n / _expected_count((x, y), cam, 1.0) for (x, y, n) in S0]))
    # drop fragments: too few pixels for a disc, or overlapping a larger disc (rest discs >= 8 cm apart)
    keep = []
    for (x, y, n) in sorted(S0, key=lambda q: -q[2]):
        if n < 0.3 * _expected_count((x, y), cam, C):
            continue
        if any(math.hypot(x - q[0], y - q[1]) < 0.06 for q in keep):
            continue
        keep.append((x, y, n))
    S0 = keep
    C = float(np.median([n / _expected_count((x, y), cam, 1.0) for (x, y, n) in S0]))
    S = _refine_slots(B[r0:], [[x, y] for (x, y, n) in S0], cam, C)
    info["slots"] = [[float(p[0]), float(p[1])] for p in S]
    info["C"] = C
    info["cam"] = [float(v) for v in cam]
    swaps = _swap_runs(B[r0:], steps[r0:], S, cam, C) if demo else []
    info["swaps"] = [[s[4], s[0], s[1], s[2], s[3]] for s in swaps]
    ev = _gripper_events(demo) if demo else []
    seq = []
    if ev is None:
        info["release_source"] = "none"
        ev = []
    else:
        info["release_source"] = "robot_state"
    held = None
    rel_log = []
    for (kind, i, x, y) in ev:
        if kind == "grasp":
            held = _held_colour(demo, i, x, y, calib_of)
        else:
            if held is None:
                # fallback: which cube rests at the release point shortly after the release
                held = _released_colour(demo, i, x, y, calib_of)
            d = np.sqrt(np.sum((S - np.array([x, y])) ** 2, 1))
            j = int(np.argmin(d))
            occ = _apply_swaps(list(range(len(S))), swaps, steps[i])
            rel_log.append([steps[i], held, j, round(float(d[j]), 3), occ[j]])
            if held == color and d[j] < REL_SLOT_TOL:
                seq.append(occ[j])
            held = None
    info["releases"] = rel_log
    info["sequence"] = seq
    occ_end = _apply_swaps(list(range(len(S))), swaps, steps[-1])
    info["occ"] = occ_end
    if seq:
        kk = k - 1 if k > 0 else len(seq) - 1
        kk = max(0, min(kk, len(seq) - 1))
        tid = seq[kk]
        info["target_id"] = tid
        info["target_slot"] = occ_end.index(tid)
    info["n_used"] = len(use)
    info["last_step"] = int(getattr(cur, "step", 0)) if getattr(cur, "phase", "exec") != "demo" else -1
    return info


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _grasp_yaw(cube_yaw, cur_yaw):
    """Gripper yaw aligned with cube faces, the one of four equivalent closest to the current yaw."""
    if cube_yaw is None:
        return cur_yaw
    best = None
    for q in range(-4, 5):
        y = cube_yaw + q * math.pi / 2
        if best is None or abs(_wrap(y - cur_yaw)) < abs(_wrap(best - cur_yaw)):
            best = y
    return cur_yaw + _wrap(best - cur_yaw)


def _move(robot, x, y, z, yaw, grip, max_step=0.01, settle=40, tol=0.003):
    f = robot.now()
    p = np.asarray(f.tcp, float)
    roll, pitch = float(p[3]), 0.0
    if abs(abs(roll) - math.pi) < 0.5:
        roll = -math.pi if roll < 0 else math.pi
    start = p[:3].copy()
    goal = np.array([x, y, z], float)
    dist = float(np.linalg.norm(goal - start))
    y0 = float(p[5])
    dyaw = _wrap(yaw - y0)
    n = max(1, int(math.ceil(max(dist / max_step, abs(dyaw) / 0.05))))
    for i in range(1, n + 1):
        s = i / n
        q = start + (goal - start) * s
        robot.step(q[0], q[1], q[2], roll, pitch, y0 + dyaw * s, grip)
    for _ in range(settle):
        cur = np.asarray(robot.now().tcp, float)
        if np.linalg.norm(cur[:3] - goal) < tol:
            break
        robot.step(x, y, z, roll, pitch, y0 + dyaw, grip)
    cur = np.asarray(robot.now().tcp, float)
    return float(np.linalg.norm(cur[:3] - goal))


def _hold(robot, grip, n):
    f = robot.now()
    p = np.asarray(f.tcp, float)
    roll = float(p[3])
    if abs(abs(roll) - math.pi) < 0.5:
        roll = -math.pi if roll < 0 else math.pi
    for _ in range(n):
        robot.step(p[0], p[1], p[2], roll, 0.0, p[5], grip)


def act_pick(robot, x, y, yaw, z=GRASP_Z):
    """Open gripper, go above (x, y), descend to grasp height z, close, lift to SAFE_Z.
    Returns finger width after lifting (about 0.018 when a cube is held, ~0 when empty)."""
    _move(robot, robot.now().tcp[0], robot.now().tcp[1], max(SAFE_Z, float(robot.now().tcp[2])), yaw, 1.0)
    _move(robot, x, y, SAFE_Z, yaw, 1.0)
    _move(robot, x, y, z + 0.03, yaw, 1.0)
    err = _move(robot, x, y, z, yaw, 1.0, max_step=0.006)
    _hold(robot, -1.0, 12)
    _move(robot, x, y, SAFE_Z, yaw, -1.0)
    w = float(np.mean(np.asarray(robot.now().fingers, float)))
    return {"finger_width": w, "holding": bool(w > 0.006), "reach_error": err}


def act_place(robot, x, y, yaw, z=GRASP_Z):
    """Carry the held cube at SAFE_Z to above (x, y), descend to z, open, and retreat upward."""
    _move(robot, robot.now().tcp[0], robot.now().tcp[1], SAFE_Z, yaw, -1.0)
    _move(robot, x, y, SAFE_Z, yaw, -1.0)
    _move(robot, x, y, z + 0.03, yaw, -1.0)
    err = _move(robot, x, y, z, yaw, -1.0, max_step=0.005)
    _hold(robot, 1.0, 10)
    _move(robot, x, y, SAFE_Z, yaw, 1.0)
    return {"placed": True, "reach_error": err}


def act_observe(robot):
    """Hold the current pose (gripper open) for a few control steps."""
    _hold(robot, 1.0, 5)
    return {"observed": True}




MEMORY_FIELDS = ("stage", "color", "k", "slots", "occ", "target_id", "target_pos", "cube_pos",
                 "attempts", "last_step", "recent_swaps", "cam", "disc_scale", "notes")


def _mem_out(mem):
    return {k: mem.get(k) for k in MEMORY_FIELDS}


def _update_swaps(mem, frames):
    """Track target swaps in frames observed since the previous decision (execution phase)."""
    slots = mem.get("slots")
    occ = mem.get("occ")
    if not slots or not occ or mem.get("cam") is None or not mem.get("disc_scale"):
        return mem
    last = mem.get("last_step")
    last = -1 if last is None else int(last)
    new = [f for f in frames if int(getattr(f, "step", 0)) > last]
    if len(new) < 3:
        if new:
            mem["last_step"] = int(getattr(new[-1], "step", last))
        return mem
    cal0 = _calib(new[-1], None)

    def calib_of(f):
        return _calib(f, cal0)

    B = _frame_blobs(new, calib_of)
    steps = [int(getattr(f, "step", 0)) for f in new]
    swaps = _swap_runs(B, steps, np.array(slots, float), np.array(mem["cam"], float), float(mem["disc_scale"]))
    recent = list(mem.get("recent_swaps") or [])
    occ = list(occ)
    for (s1, a, b, sc, s0) in swaps:
        dup = False
        for r in recent:
            ra, rb, rs = r.split(":")
            if int(ra) == a and int(rb) == b and s0 - int(rs) < 40:
                dup = True
        if dup:
            continue
        occ[a], occ[b] = occ[b], occ[a]
        recent.append("%d:%d:%d" % (a, b, s1))
    mem["occ"] = occ
    mem["recent_swaps"] = recent[-6:]
    mem["last_step"] = steps[-1]
    tid = mem.get("target_id")
    if tid is not None and tid in occ:
        j = occ.index(tid)
        mem["target_pos"] = [float(slots[j][0]), float(slots[j][1])]
    return mem


def _holding(frame):
    w = float(np.mean(np.asarray(frame.fingers, float)))
    return 0.006 < w < 0.034


def _pick_cmd(mem, cur):
    color = mem.get("color") or "red"
    cal = _calib(cur, None)
    c = _cube_xyz(cur, color, cal) if cal is not None else None
    if c is None:
        c = mem.get("cube_pos") or [-0.1, 0.0, CUBE_HALF]
        cy = None
    else:
        cy = c[3]
    mem["cube_pos"] = [float(c[0]), float(c[1]), float(c[2])]
    yaw = _grasp_yaw(cy, float(np.asarray(cur.tcp, float)[5]))
    mem["attempts"] = int(mem.get("attempts") or 0) + 1
    mem["stage"] = "pick"
    return {"memory": _mem_out(mem), "act": {"tool": "act_pick",
            "args": {"x": float(c[0]), "y": float(c[1]), "yaw": float(yaw)}}}


def perceive_decide(obs, goal, memory, last):
    """Stage machine: analyse the video once (slot swaps + goal-cube placements), pick the goal
    cube, update target swaps seen since the last action, place on the k-th visited target,
    verify and re-pick if the cube is not on that target."""
    mem = dict(memory)
    stage = mem.get("stage") or "analyse"
    cur = obs.current
    frames = list(obs.frames)
    if stage == "analyse":
        info = _analyze_video(frames, goal)
        mem["color"] = info.get("color") or "red"
        mem["k"] = int(info.get("k") or 1)
        mem["slots"] = info.get("slots")
        mem["occ"] = [int(v) for v in info.get("occ", [])]
        mem["target_id"] = info.get("target_id")
        mem["cam"] = info.get("cam")
        mem["disc_scale"] = info.get("C")
        mem["last_step"] = int(info.get("last_step", -1))
        # video swaps re-expressed in execution-step time (the exec step of the current frame is
        # last_step and the current frame is the last analysed index) for boundary de-duplication
        off = int(info.get("last_step", 0)) - int(info.get("n_used", 1) - 1)
        mem["recent_swaps"] = ["%d:%d:%d" % (q[2], q[3], q[1] + off) for q in info.get("swaps", [])[-4:]]
        if info.get("target_slot") is not None:
            p = info["slots"][info["target_slot"]]
            mem["target_pos"] = [float(p[0]), float(p[1])]
        else:
            mem["target_pos"] = None
        mem["notes"] = str({q: info[q] for q in ("k", "release_source", "sequence", "target_id",
                                                 "target_slot", "n_demo", "releases") if q in info})[:1500]
        mem["attempts"] = 0
        mem["stage"] = "pick"
        return _pick_cmd(mem, cur)
    mem = _update_swaps(mem, frames)
    if stage == "pick":
        if _holding(cur):
            stage = "place"
        elif int(mem.get("attempts") or 0) >= 4:
            mem["stage"] = "done"
            return {"memory": _mem_out(mem), "act": {"tool": "act_observe", "args": {}}}
        else:
            return _pick_cmd(mem, cur)
    if stage == "place":
        t = mem.get("target_pos")
        if t is None:
            sl = mem.get("slots") or [[0.0, 0.0]]
            t = sl[0]   # no usable video evidence: guess the first target
        mem["stage"] = "verify"
        dx = DIAG_OFFSET if int(mem.get("attempts") or 0) <= 1 else 0.0
        return {"memory": _mem_out(mem), "act": {"tool": "act_place",
                "args": {"x": float(t[0]) + dx, "y": float(t[1]), "yaw": float(np.asarray(cur.tcp, float)[5])}}}
    if stage == "verify":
        t = mem.get("target_pos")
        cal = _calib(cur, None)
        if t is not None and cal is not None and int(mem.get("attempts") or 0) < 4:
            c = _cube_xyz(cur, mem.get("color") or "red", cal)
            if c is not None and c[4] >= 20 and c[2] < 0.035 and \
                    (c[0] - t[0]) ** 2 + (c[1] - t[1]) ** 2 > 0.03 ** 2:
                mem["notes"] = (str(mem.get("notes")) + " | re-pick: cube off target")[-1500:]
                return _pick_cmd(mem, cur)
        mem["stage"] = "done"
    return {"memory": _mem_out(mem), "act": {"tool": "act_observe", "args": {}}}

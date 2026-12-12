"""Video analysis for VideoPlaceOrder: target slots, swap events, cube releases, goal target."""

SWAP_B = 0.16             # perpendicular semi-axis of the elliptical swap path (m), fitted on all demo swaps
SWAP_THETA = (0, 4, 7, 10, 14, 18, 22, 27, 32, 38, 43, 49, 55, 62, 69, 75, 81, 90, 97, 103, 110, 116,
              123, 129, 135, 141, 146, 152, 156, 161, 165, 169, 172, 175, 177, 180)   # degrees per frame
OFF_SLOT = 0.02           # detection farther than this from every slot = moving target
MATCH_TOL = 0.024         # predicted swap position vs detection
MIN_SWAP_SCORE = 9         # matched (frame, target) samples (of 58) needed to accept a swap; real swaps scored 31-60
OCCUPIED_VETO = 0.6        # reject a swap if one of its slots still shows a resting target in this share of mid frames
ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7,
            "eighth": 8, "ninth": 9, "tenth": 10, "1st": 1, "2nd": 2, "3rd": 3, "4th": 4, "5th": 5,
            "6th": 6, "7th": 7, "8th": 8, "9th": 9, "10th": 10, "once": 1, "twice": 2}
COLORS = ("red", "green", "blue")


def _parse_goal(goal):
    """(colour, k) from e.g. 'place the red cube on the fourth target it was previously placed on'.
    k = -1 means 'last'."""
    text = str(goal or "").lower()
    for ch in ",.;:!?()":
        text = text.replace(ch, " ")
    words = text.split()
    color = None
    for w in words:
        if w in COLORS:
            color = w
            break
    k = None
    for i, w in enumerate(words):
        if w in ORDINALS and i + 1 < len(words) and words[i + 1].startswith("target"):
            k = ORDINALS[w]
    if k is None:
        for i, w in enumerate(words):
            if w == "last" and i + 1 < len(words) and words[i + 1].startswith("target"):
                k = -1
    if k is None:
        for w in words:
            if w in ORDINALS and w not in ("once", "twice"):
                k = ORDINALS[w]
                break
    if k is None and "last" in words:
        k = -1
    return color, (k if k is not None else 1)


def _assign(cost):
    """Small exact/greedy assignment: returns list of (row, col) pairs minimising total cost (greedy)."""
    c = np.array(cost, float)
    pairs = []
    if c.size == 0:
        return pairs
    used_r, used_c = set(), set()
    order = np.argsort(c, axis=None)
    for flat in order:
        r, k = divmod(int(flat), c.shape[1])
        if r in used_r or k in used_c:
            continue
        pairs.append((r, k))
        used_r.add(r)
        used_c.add(k)
    return pairs


def _slots_from(det_lists):
    """Rest slots: the mode-count, mutually consistent detection layout among the given frames.
    det_lists: list of detection lists (late, unoccluded frames first)."""
    counts = [len(d) for d in det_lists]
    if not counts:
        return np.zeros((0, 2))
    n = max(set(counts), key=lambda c: (counts.count(c), c))
    ref = None
    acc = None
    m = 0
    for d in det_lists:
        if len(d) != n:
            continue
        p = np.array([q[:2] for q in d], float)
        if ref is None:
            ref = p
            acc = p.copy()
            m = 1
            continue
        dist = np.sqrt(np.sum((p[:, None, :] - ref[None, :, :]) ** 2, 2))
        pr = _assign(dist)
        if len(pr) == n and max(dist[a, b] for a, b in pr) < 0.01:
            for a, b in pr:
                acc[b] += p[a]
            m += 1
    return acc / max(m, 1) if ref is not None else np.zeros((0, 2))


def _offslot_array(dets, slots):
    """Per-frame array [F, maxd, 2] of off-slot detections (far points fill unused entries)."""
    F = len(dets)
    rows = []
    md = 1
    for d in dets:
        if d:
            p = np.array([q[:2] for q in d], float)
            if len(slots):
                dd = np.sqrt(np.sum((p[:, None, :] - slots[None, :, :]) ** 2, 2)).min(1)
                p = p[dd > OFF_SLOT]
        else:
            p = np.zeros((0, 2))
        rows.append(p)
        md = max(md, len(p))
    arr = np.full((F, md, 2), 50.0)
    for i, p in enumerate(rows):
        if len(p):
            arr[i, :len(p)] = p
    return arr


def _swap_path(Pi, Pj, sigma):
    """Positions [K,2] of the target leaving slot Pi over the swap profile (target from Pj = mirror)."""
    M = (Pi + Pj) / 2.0
    a = float(np.linalg.norm(Pi - M))
    u = (Pi - M) / max(a, 1e-9)
    w = np.array([-u[1], u[0]])
    th = np.radians(np.array(SWAP_THETA, float))
    return M[None, :] + (a * np.cos(th))[:, None] * u[None, :] + (sigma * SWAP_B * np.sin(th))[:, None] * w[None, :], M


def _swap_hits(arr, T0, ks, qi, qj):
    """Matched (frame, target) samples of one swap hypothesis for every start frame in T0."""
    F = arr.shape[0]
    idx = T0[:, None] + ks[None, :]
    valid = (idx >= 0) & (idx < F)
    D = arr[np.clip(idx, 0, F - 1)]
    di = np.sum((D - qi[None, :, None, :]) ** 2, 3).min(2)
    dj = np.sum((D - qj[None, :, None, :]) ** 2, 3).min(2)
    return ((di < MATCH_TOL ** 2) & valid).sum(1) + ((dj < MATCH_TOL ** 2) & valid).sum(1)


def _detect_swaps(dets, slots):
    """Swap events [t_mid, slot_i, slot_j, score] explaining the off-slot detections of a video.
    Each swap moves the two targets along opposite halves of an ellipse centred between their slots
    (semi-axes |Pi-Pj|/2 and SWAP_B) with the SWAP_THETA timing. Hypotheses (pair, side, start frame)
    are accepted greedily by matched samples; accepted samples are consumed."""
    n = len(slots)
    F = len(dets)
    if n < 2 or F == 0:
        return []
    arr = _offslot_array(dets, slots)
    K = len(SWAP_THETA)
    ks = np.arange(3, K - 3)
    off = np.any(arr[:, :, 0] < 10, axis=1)
    near = np.zeros(F + 2 * K, bool)
    for f in np.flatnonzero(off):
        near[int(f):int(f) + K] = True
    T0 = np.flatnonzero(near) - (K - 3)
    if len(T0) == 0:
        return []
    hyps = []
    for i in range(n):
        for j in range(i + 1, n):
            for sg in (1.0, -1.0):
                q, M = _swap_path(slots[i], slots[j], sg)
                qi = q[ks]
                hyps.append((i, j, qi, 2 * M[None, :] - qi))
    H = np.zeros((len(hyps), len(T0)), int)
    for h, (i, j, qi, qj) in enumerate(hyps):
        H[h] = _swap_hits(arr, T0, ks, qi, qj)
    occ = np.zeros((F, n), bool)                   # a resting target is seen on the slot
    for f, d in enumerate(dets):
        if d:
            p = np.array([q[:2] for q in d], float)
            dd = np.sqrt(np.sum((p[:, None, :] - slots[None, :, :]) ** 2, 2))
            occ[f] = (dd < 0.012).any(0)
    mid = np.arange(10, K - 9)
    blocked = np.zeros_like(H, bool)
    found = []
    for _ in range(800):
        Hm = np.where(blocked, -1, H)
        flat = int(np.argmax(Hm))
        h, m = divmod(flat, Hm.shape[1])
        sc = int(Hm[h, m])
        if sc < MIN_SWAP_SCORE:
            break
        i, j, qi, qj = hyps[h]
        t0 = int(T0[m])
        fm = t0 + mid
        fm = fm[(fm >= 0) & (fm < F)]
        if len(fm) and max(float(occ[fm, i].mean()), float(occ[fm, j].mean())) > OCCUPIED_VETO:
            blocked[h, m] = True                       # a slot of this pair never emptied: not a swap
            continue
        found.append([t0 + K // 2, i, j, sc])
        # consume the explained samples (slightly generous radius) and block conflicting hypotheses
        for kk, k in enumerate(ks):
            f = t0 + int(k)
            if 0 <= f < F:
                for q in (qi[kk], qj[kk]):
                    dd = np.sum((arr[f] - q[None, :]) ** 2, 1)
                    arr[f, dd < (1.4 * MATCH_TOL) ** 2] = 50.0
        win = np.abs(T0 - t0) < K - 4
        for g, (a, b, _qa, _qb) in enumerate(hyps):
            if a in (i, j) or b in (i, j):
                blocked[g, win] = True
        upd = np.abs(T0 - t0) < K + 1
        for g, (a, b, qa, qb) in enumerate(hyps):
            H[g, upd] = _swap_hits(arr, T0[upd], ks, qa, qb)
    found.sort()
    return found


def _release_events(frames):
    """Robot-state releases of a held object near the table: list of [frame_index, x, y]; None if no state."""
    out = []
    prev = None
    for i, f in enumerate(frames):
        fg = getattr(f, "fingers", None)
        tcp = getattr(f, "tcp", None)
        if fg is None or tcp is None:
            return None
        w = float(np.mean(np.asarray(fg, float)))
        tcp = np.asarray(tcp, float)
        if prev is not None:
            pw = prev
            if 0.008 < pw < 0.03 and w > pw + 0.003 and float(tcp[2]) < 0.07:
                if not out or i - out[-1][0] > 15:
                    out.append([i, float(tcp[0]), float(tcp[1])])
        prev = w
    return out


def _grasp_events(frames):
    """Robot-state grasps (fingers closing on an object at table height): list of [frame_index, x, y]."""
    out = []
    prev = None
    for i, f in enumerate(frames):
        fg = getattr(f, "fingers", None)
        tcp = getattr(f, "tcp", None)
        if fg is None or tcp is None:
            return None
        w = float(np.mean(np.asarray(fg, float)))
        tcp = np.asarray(tcp, float)
        if prev is not None and prev > 0.03 and w < 0.03 and float(tcp[2]) < 0.07:
            if not out or i - out[-1][0] > 15:
                out.append([i, float(tcp[0]), float(tcp[1])])
        prev = w
    return out


def _slot_of(slots, x, y, tol=0.05):
    if len(slots) == 0:
        return None
    d = np.sqrt(np.sum((slots - np.array([x, y])[None, :]) ** 2, 1))
    j = int(np.argmin(d))
    return j if d[j] < tol else None


def _goal_cube_released(frames, rel, nxt, color, calib_of):
    """True when the goal-colour cube rests at the release point after release `rel` (before index nxt)."""
    i0, x, y = rel
    hits, seen = 0, 0
    for i in range(i0 + 4, min(nxt, i0 + 70, len(frames)), 3):
        f = frames[i]
        c = _cube_xyz(f, color, calib_of(f), near=[x, y], radius=0.045)
        seen += 1
        if c is not None and c[4] >= 10 and math.hypot(c[0] - x, c[1] - y) < 0.035 and c[2] < 0.05:
            hits += 1
    return hits >= 2, hits, seen


def _analyze_video(frames, goal):
    """Full video analysis. Returns a dict with colour, k, slots, swaps, goal-cube placements and the
    final world XY of the k-th target the goal cube was placed on (after all later swaps)."""
    color, k = _parse_goal(goal)
    color = color or "red"
    demo_idx = [i for i, f in enumerate(frames) if getattr(f, "phase", "exec") == "demo"]
    info = {"color": color, "k": k, "n_demo": len(demo_idx)}
    cur = frames[-1]
    base = _calib(cur, None)
    if base is None:
        for f in frames:
            base = _calib(f, None)
            if base is not None:
                break
    if base is None:
        info["error"] = "no calibration"
        return info

    def calib_of(f):
        return _calib(f, base)

    video = [frames[i] for i in demo_idx]
    dets = [_target_dets(f, calib_of(f)) for f in video]
    cur_dets = _target_dets(cur, calib_of(cur))
    late = [cur_dets] + [dets[i] for i in range(len(dets) - 1, max(-1, len(dets) - 120), -1)]
    slots = _slots_from(late)
    info["slots"] = [[round(float(p[0]), 4), round(float(p[1]), 4)] for p in slots]
    if not video or len(slots) == 0:
        info["error"] = "no video or no targets"
        return info
    swaps = _detect_swaps(dets, slots)
    info["swaps"] = swaps
    rels = _release_events(video)
    grs = _grasp_events(video) or []
    placements = []
    allrel = []
    if rels is not None:
        info["release_source"] = "robot_state"
        for r in rels:
            s = _slot_of(slots, r[1], r[2])
            nxt = len(video)
            for g in grs:
                if g[0] > r[0]:
                    nxt = g[0]
                    break
            ok, hits, seen = _goal_cube_released(video, r, nxt, color, calib_of)
            allrel.append([r[0], round(r[1], 3), round(r[2], 3), s, bool(ok), hits])
            if s is not None and ok:
                placements.append([r[0], s])
        if not placements:
            # colour check failed everywhere: fall back to every release onto a target
            placements = [[q[0], q[3]] for q in allrel if q[3] is not None]
            info["colour_filter"] = "failed"
    if not placements:
        info["release_source"] = "visual"
        for r in _visual_placements(video, color, calib_of):
            s = _slot_of(slots, r[1], r[2])
            allrel.append([r[0], round(r[1], 3), round(r[2], 3), s, True, -1])
            if s is not None:
                placements.append([r[0], s])
    info["releases"] = allrel
    info["placements"] = placements
    if not placements:
        return info
    kk = (k - 1) if k > 0 else len(placements) - 1
    kk = max(0, min(kk, len(placements) - 1))
    t_rel, s = placements[kk]
    trace = [s]
    for (tm, i, j, sc) in swaps:
        if tm > t_rel:
            if s == i:
                s = j
                trace.append(s)
            elif s == j:
                s = i
                trace.append(s)
    info["chosen_index"] = kk
    info["slot_trace"] = trace
    info["target_slot"] = s
    tx, ty = float(slots[s][0]), float(slots[s][1])
    if cur_dets:
        p = np.array([q[:2] for q in cur_dets], float)
        d = np.sqrt(np.sum((p - np.array([tx, ty])[None, :]) ** 2, 1))
        j = int(np.argmin(d))
        if d[j] < 0.02:
            tx, ty = float(p[j][0]), float(p[j][1])
    txy = _debias([tx, ty], base[1])
    info["target"] = [float(txy[0]), float(txy[1])]
    return info


def _visual_placements(frames, color, calib_of, stride=2):
    """Fallback without robot state: places where the goal cube came to rest on the table.
    Returns [[frame_index, x, y], ...] excluding the initial resting pose."""
    rests = []
    run = []
    for i in range(0, len(frames), stride):
        f = frames[i]
        c = _cube_xyz(f, color, calib_of(f))
        if c is None or c[2] > 0.04 or c[4] < 15:
            run = []
            continue
        if run and math.hypot(c[0] - run[-1][1], c[1] - run[-1][2]) > 0.01:
            run = []
        run.append([i, c[0], c[1]])
        if len(run) == 6:
            x = float(np.mean([q[1] for q in run]))
            y = float(np.mean([q[2] for q in run]))
            if not rests or math.hypot(rests[-1][1] - x, rests[-1][2] - y) > 0.03:
                rests.append([run[0][0], x, y])
    return rests[1:]

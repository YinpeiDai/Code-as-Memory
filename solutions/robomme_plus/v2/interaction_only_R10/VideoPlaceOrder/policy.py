"""VideoPlaceOrder (RoboMME-Plus) policy: watch the video, follow pairwise target swaps, place the cube on the
k-th target (by identity) that the cube visited in the video."""

TARGET_Z = 0.008          # table-top height of the flat target discs (m)
CUBE_HALF = 0.02          # half edge of the cubes (m)
GRASP_Z = 0.019           # TCP height used by the expert to grasp / release a cube
SAFE_Z = 0.15             # transit height
TARGET_MATCH = 0.05       # max distance between a release point and a target centre
CUBE_BIAS = 0.007          # measured top-centroid bias toward the front camera (m)
TRACK_GATE = 0.055        # pixel-to-target association radius while tracking
ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6,
            "seventh": 7, "eighth": 8, "1st": 1, "2nd": 2, "3rd": 3, "4th": 4, "5th": 5}
COLORS = ("red", "green", "blue")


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


def _purple(rgb):
    """Target ring pixels (purple/lilac). Chroma-relative so it survives coloured/bright lighting
    (RoboMME-Plus perceptual variation); excludes the blue cube (r~g) and the lilac-white button (g high)."""
    r = rgb[..., 0].astype(np.int32)
    g = rgb[..., 1].astype(np.int32)
    b = rgb[..., 2].astype(np.int32)
    return (b - g > 45) & (r - g > 20) & (b > r - 30) & (g * 100 < 68 * b)


def _color_mask(rgb, color):
    """Cube colour masks relative to the other channels (robust to the pink/yellow spotlights)."""
    r = rgb[..., 0].astype(np.int32)
    g = rgb[..., 1].astype(np.int32)
    b = rgb[..., 2].astype(np.int32)
    if color == "red":
        m = np.maximum(g, b)
        return (r > 80) & (r - m > 60) & (m * 100 < 35 * r)
    if color == "green":
        m = np.maximum(r, b)
        return (g > 70) & (g - m > 45) & (m * 100 < 60 * g)
    m = np.maximum(r, g)
    return (b > 70) & (b - m > 50) & (m * 100 < 50 * b)


def _calib(frame, fallback):
    K = getattr(frame, "front_K", None)
    E = getattr(frame, "front_extrinsic", None)
    if K is None or E is None:
        return fallback
    return (np.asarray(K, float), np.asarray(E, float))


def _plane_points(vs, us, K, E, z0):
    """World XY of pixels (rows vs, cols us) intersected with plane z=z0."""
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
    vs, us = np.nonzero(mask & (d > 0))
    if len(vs) == 0:
        return np.zeros((0, 3))
    z = d[vs, us].astype(float) / 1000.0
    pc = np.stack([(us - K[0, 2]) * z / K[0, 0], (vs - K[1, 2]) * z / K[1, 1], z], 1)
    return (pc - E[:, 3]) @ E[:, :3]


def _purple_xy(frame, calib):
    """World XY (plane z=TARGET_Z) of target-coloured pixels that lie on the table according to depth
    (lilac-lit robot links / cubes above the table are rejected)."""
    K, E = calib
    mask = _purple(np.asarray(frame.front_rgb))
    d = getattr(frame, "front_depth", None)
    if d is not None:
        d = np.asarray(d)
        mask = mask & (d > 0)
    vs, us = np.nonzero(mask)
    if len(vs) == 0:
        return np.zeros((0, 2))
    if d is not None:
        z = d[vs, us].astype(float) / 1000.0
        pc = np.stack([(us - K[0, 2]) * z / K[0, 0], (vs - K[1, 2]) * z / K[1, 1], z], 1)
        pw = (pc - E[:, 3]) @ E[:, :3]
        onp = np.abs(pw[:, 2] - TARGET_Z) < 0.015
        vs, us = vs[onp], us[onp]
        if len(vs) == 0:
            return np.zeros((0, 2))
    xy, ok = _plane_points(vs.astype(float), us.astype(float), K, E, TARGET_Z)
    xy = xy[ok]
    keep = (np.abs(xy[:, 0]) < 0.6) & (np.abs(xy[:, 1]) < 0.6)
    return xy[keep]


def _cluster(pts, radius=0.05, min_n=30):
    out = []
    pts = np.asarray(pts)
    left = np.ones(len(pts), bool)
    while left.any():
        idx = np.flatnonzero(left)
        # seed at the densest remaining point (approximately)
        c = pts[idx[0]]
        for _ in range(8):
            sel = left & (np.sum((pts - c) ** 2, 1) < radius * radius)
            if not sel.any():
                break
            c = pts[sel].mean(0)
        sel = left & (np.sum((pts - c) ** 2, 1) < radius * radius)
        left = left & ~sel
        left[idx[0]] = False
        if sel.sum() >= min_n:
            out.append([float(c[0]), float(c[1]), int(sel.sum())])
    # merge near duplicates
    merged = []
    for c in sorted(out, key=lambda q: -q[2]):
        if all((c[0] - m[0]) ** 2 + (c[1] - m[1]) ** 2 > (0.6 * radius) ** 2 for m in merged):
            merged.append(c)
    return merged


def _detect_targets(frame, calib):
    return _cluster(_purple_xy(frame, calib))


def _release_events(frames):
    """Places in the video where the gripper released a held cube near the table: list of (index, x, y)."""
    out = []
    prev = None
    for i, f in enumerate(frames):
        fg = getattr(f, "fingers", None)
        tcp = getattr(f, "tcp", None)
        if fg is None or tcp is None:
            return None
        w = float(np.mean(np.asarray(fg, float)))
        if prev is not None:
            pw, ptcp = prev
            if 0.008 < pw < 0.03 and w > pw + 0.004 and float(tcp[2]) < 0.08:
                if not out or i - out[-1][0] > 15:
                    out.append((i, float(tcp[0]), float(tcp[1])))
        prev = (w, tcp)
    return out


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


def _visual_releases(frames, color, calib_of):
    """Fallback when robot state is missing: cube comes to rest (low) and stays >= 8 frames."""
    out = []
    track = []
    for i, f in enumerate(frames):
        c = _cube_xyz(f, color, calib_of(f))
        if c is None or c[2] > 0.035:
            track = []
            continue
        if track and (c[0] - track[-1][1]) ** 2 + (c[1] - track[-1][2]) ** 2 > 0.01 ** 2:
            track = []
        track.append((i, c[0], c[1]))
        if len(track) == 8:
            if not out or (out[-1][1] - c[0]) ** 2 + (out[-1][2] - c[1]) ** 2 > 0.03 ** 2:
                out.append((i, c[0], c[1]))
    return out[1:] if out else out   # first rest is the cube's initial pose


DISC_R = 0.042            # measured radius of a target disc on the table plane (m)
N_ANG = 40                # angle samples of a swap path
MOVE_FRAC = 0.03          # fraction of purple pixels off every slot that marks target motion


def _matchings(n):
    """Every set of disjoint index pairs on range(n), including the empty set."""
    out = [[]]
    stack = [(0, [], [])]
    while stack:
        start, used, cur = stack.pop()
        for i in range(start, n):
            if i in used:
                continue
            for j in range(i + 1, n):
                if j in used:
                    continue
                m = cur + [(i, j)]
                out.append(m)
                stack.append((i + 1, used + [i, j], m))
    return out


def _pair_path(S, i, j):
    """Candidate disc centres of a swapping pair: rotation about the pair midpoint. The observed path
    radius goes from half the separation (r0) at the ends to about 0.16 m mid-swap, so radii span
    [min(r0, 0.13), max(r0, 0.19)]."""
    m = (S[i] + S[j]) / 2.0
    v = S[i] - m
    r0 = float(np.sqrt((v ** 2).sum()))
    radii = list(np.linspace(min(r0, 0.13), max(r0, 0.19), 6))
    ang = np.arange(N_ANG) * (2 * math.pi / N_ANG)
    c, s = np.cos(ang), np.sin(ang)
    out = []
    for r in radii:
        w = v * (r / max(r0, 1e-6))
        out.append(np.stack([m[0] + c * w[0] - s * w[1], m[1] + s * w[0] + c * w[1]], 1))
    a = np.concatenate(out, 0)
    return a, 2 * m - a


def _within(Q, C, r2):
    """Boolean [len(C), len(Q)]: point Q[m] within sqrt(r2) of centre C[k] (matrix-product form)."""
    d = (C ** 2).sum(1)[:, None] + (Q ** 2).sum(1)[None, :] - 2.0 * (C @ Q.T)
    return d < r2


def _swap_frames(pts_seq, S):
    """Per-frame precomputation for swap scoring: off-slot pixels and, per pair, which candidate disc
    placements cover them and how many of the pair's own slot pixels each placement leaves uncovered."""
    N = len(S)
    R2 = (DISC_R * 1.15) ** 2
    pairs = [(i, j) for i in range(N) for j in range(i + 1, N)]
    paths = {}
    for p in pairs:
        paths[p] = _pair_path(S, p[0], p[1])
    frames = []
    for fi, P in enumerate(pts_seq):
        if len(P) < 10 or fi % 2 == 1:
            continue
        P = np.asarray(P, float)
        d = ((P[:, None, :] - S[None, :, :]) ** 2).sum(2)
        near = d < R2
        offm = ~near.any(1)
        off = P[offm]
        if len(off) < 3:
            continue
        w_off = 1.0
        if len(off) > 200:
            st = int(math.ceil(len(off) / 200.0))
            w_off = len(off) / float(len(off[::st]))
            off = off[::st]
        fr = {"n": float(len(P)), "noff": len(off), "w": w_off, "cov": {}, "miss": {}}
        for p in pairs:
            a, b = paths[p]
            fr["cov"][p] = _within(off, a, R2) | _within(off, b, R2)
            own = P[near[:, p[0]] | near[:, p[1]]]
            if len(own):
                w = 1.0
                if len(own) > 120:
                    st = int(math.ceil(len(own) / 120.0))
                    w = len(own) / float(len(own[::st]))
                    own = own[::st]
                cv = _within(own, a, R2) | _within(own, b, R2)
                fr["miss"][p] = (len(own) - cv.sum(1)).astype(float) * w
            else:
                fr["miss"][p] = np.zeros(len(a))
        frames.append(fr)
    return frames, pairs


def _hyp_cost(frames, h):
    """Unexplained-pixel cost (sum over frames of fractions) of a set of disjoint swapping pairs."""
    tot = 0.0
    for fr in frames:
        if not h:
            tot += fr["noff"] * fr["w"] / fr["n"]
            continue
        covs = [fr["cov"][p] for p in h]
        miss = [fr["miss"][p] for p in h]
        sel = [0] * len(h)
        for it in range(3 if len(h) > 1 else 1):
            for q in range(len(h)):
                other = np.zeros(fr["noff"], bool)
                for r in range(len(h)):
                    if r != q and (it > 0 or r < q):
                        other |= covs[r][sel[r]]
                unc = (~(covs[q] | other[None, :])).sum(1) * fr["w"] + miss[q]
                sel[q] = int(np.argmin(unc))
        c = np.zeros(fr["noff"], bool)
        m = 0.0
        for q in range(len(h)):
            c |= covs[q][sel[q]]
            m += miss[q][sel[q]]
        tot += (float((~c).sum()) * fr["w"] + m) / fr["n"]
    return 2.0 * tot


def _score_swaps(pts_seq, S):
    """Best set of disjoint pair swaps explaining one motion segment.
    Exhaustive over pair matchings for small target counts, greedy + local search otherwise.
    Returns [(cost, cost_identity, pairs)] best first."""
    frames, pairs = _swap_frames(pts_seq, S)
    N = len(S)
    c0 = _hyp_cost(frames, [])
    if N <= 6:
        hyps = [[]]
        stack = [(0, [], [])]
        while stack:
            start, used, cur = stack.pop()
            for q in range(start, len(pairs)):
                p = pairs[q]
                if p[0] in used or p[1] in used:
                    continue
                h = cur + [p]
                hyps.append(h)
                stack.append((q + 1, used + [p[0], p[1]], h))
        res = [(_hyp_cost(frames, h), c0, h) for h in hyps]
        res.sort(key=lambda r: r[0])
        best = res[0][0]
        ok = [r for r in res if r[0] <= best + 0.2 + 0.05 * best]
        ok.sort(key=lambda r: (len(r[2]), r[0]))
        return [ok[0]] + res
    h, ch = [], c0
    for _ in range(N // 2):
        used = [x for p in h for x in p]
        cand = [(_hyp_cost(frames, h + [p]), p) for p in pairs if p[0] not in used and p[1] not in used]
        if not cand:
            break
        cand.sort(key=lambda q: q[0])
        if cand[0][0] < ch - 0.1 - 0.05 * ch:
            h, ch = h + [cand[0][1]], cand[0][0]
        else:
            break
    improved = True
    while improved and h:
        improved = False
        for q in range(len(h)):
            used = [x for k, p in enumerate(h) if k != q for x in p]
            for p in pairs:
                if p in h or p[0] in used or p[1] in used:
                    continue
                h2 = h[:q] + [p] + h[q + 1:]
                c2 = _hyp_cost(frames, h2)
                if c2 < ch - 1e-6:
                    h, ch, improved = h2, c2, True
                    break
            if improved:
                break
    best = ch
    for q in range(len(h) - 1, -1, -1):
        h2 = h[:q] + h[q + 1:]
        c2 = _hyp_cost(frames, h2)
        if c2 <= best + 0.2 + 0.05 * best:
            h, ch = h2, c2
    return [(ch, c0, h)]


def _choose_swaps(res):
    """Accept a swap set only if it explains most of the off-slot pixels (true swaps: identity cost
    4-26 vs 0.1-2; gripper/lighting artefacts: identity cost < 2 and little gain)."""
    ch, c0, h = res[0]
    if h and (c0 - ch < 1.0 or ch > 0.5 * c0):
        return (c0, c0, [])
    return res[0]


def _off_slot_frac(P, S):
    if len(P) == 0:
        return 0.0
    d = ((P[:, None, :] - S[None, :, :]) ** 2).sum(2).min(1)
    return float((d > (DISC_R * 1.2) ** 2).mean())


def _motion_segments(pts_seq, S):
    """(start, end) index ranges (inclusive, padded) where targets are off their slots."""
    fl = [_off_slot_frac(P, S) > MOVE_FRAC for P in pts_seq]
    segs = []
    s = None
    gap = 0
    for i, m in enumerate(fl):
        if m:
            if s is None:
                s = i
            gap = 0
            e = i
        elif s is not None:
            gap += 1
            if gap >= 3:
                segs.append((s, e))
                s = None
    if s is not None:
        segs.append((s, e))
    n = len(pts_seq)
    return [(max(0, a - 3), min(n - 1, b + 5)) for (a, b) in segs if b - a >= 3]


def _apply_swaps(occ, pairs):
    occ = list(occ)
    for (i, j) in pairs:
        occ[i], occ[j] = occ[j], occ[i]
    return occ


def _slots_from(frames, calib_of):
    """Target slot centres from the cleanest recent frame (most targets, robot usually at home)."""
    best = None
    for f in frames:
        c = _detect_targets(f, calib_of(f))
        c = [q for q in c if q[2] >= 40]
        if best is None or len(c) > len(best):
            best = c
    return [[float(q[0]), float(q[1])] for q in (best or [])]


def _track_occupancy(frames, calib_of, S, occ0):
    """Follow which target identity sits in each slot through `frames`.
    Returns (per-frame occupancy list, list of swap records)."""
    pts = [_purple_xy(f, calib_of(f)) for f in frames]
    segs = _motion_segments(pts, S)
    occ_at = []
    occ = list(occ0)
    events = []
    k = 0
    for i in range(len(frames)):
        while k < len(segs) and segs[k][1] < i:
            k += 1
        if k < len(segs) and segs[k][1] == i:
            a, b = segs[k]
            res = _score_swaps(pts[a:b + 1], S)
            ch = _choose_swaps(res)
            occ = _apply_swaps(occ, ch[2])
            events.append([a, b, [list(p) for p in ch[2]], round(ch[0], 2), round(ch[1], 2)])
        occ_at.append(list(occ))
    return occ_at, events


def _cube_near(frames, i, color, calib_of, x, y):
    """Max number of goal-colour depth points within 3.5 cm (xy) of (x, y), low on the table, over the
    frames shortly after release i (the gripper is lifting, so the released cube becomes visible)."""
    best = 0
    for di in (4, 10, 16, 22, 30, 40):
        k = i + di
        if k >= len(frames):
            break
        f = frames[k]
        K, E = calib_of(f)
        m = _color_mask(np.asarray(f.front_rgb), color)
        if m.sum() < 5:
            continue
        pts = _depth_points(f, m, K, E)
        if pts is None or len(pts) == 0:
            continue
        sel = (((pts[:, 0] - x) ** 2 + (pts[:, 1] - y) ** 2) < 0.035 ** 2) & (pts[:, 2] < 0.07)
        best = max(best, int(sel.sum()))
    return best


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
    cands = [frames[-1]] + ([frames[-2]] if len(frames) > 1 else []) + ([demo[-1], demo[0]] if demo else [])
    S = _slots_from(cands, calib_of)
    info["slots"] = [[round(p[0], 4), round(p[1], 4)] for p in S]
    if not demo or not S:
        return info
    Sa = np.array(S, float)
    occ_at, events = _track_occupancy(demo, calib_of, Sa, [str(i) for i in range(len(S))])
    info["events"] = events
    rel = _release_events(demo)
    if rel is None:
        rel = _visual_releases(demo, color, calib_of)
        info["release_source"] = "visual"
    else:
        info["release_source"] = "robot_state"
    seq = []
    allseq = []
    rels = []
    for (i, x, y) in rel:
        d = np.sqrt(((Sa - np.array([x, y])) ** 2).sum(1))
        j = int(np.argmin(d))
        n = _cube_near(demo, i, color, calib_of, x, y)
        rels.append([i, round(x, 3), round(y, 3), n])
        if d[j] < TARGET_MATCH:
            allseq.append([i, j, occ_at[i][j]])
            if n >= 8:
                seq.append([i, j, occ_at[i][j]])
    info["releases"] = rels
    if not seq:
        seq = allseq    # colour attribution failed: assume every release was the goal cube
        info["attribution"] = "none"
    info["sequence"] = seq
    info["occ_final"] = occ_at[-1]
    if seq:
        kk = k - 1 if k > 0 else len(seq) - 1
        kk = max(0, min(kk, len(seq) - 1))
        tid = seq[kk][2]
        info["target_id"] = tid
        info["occ"] = occ_at[-1]
        j = occ_at[-1].index(tid)
        info["target"] = [S[j][0], S[j][1]]
    return info


def _update_target(mem, frames):
    """Follow swaps that happened during execution frames; refresh target_pos from the occupancy."""
    S = mem.get("slots")
    occ = mem.get("occ")
    tid = mem.get("target_id")
    if not S or not occ or tid is None or not frames:
        return mem
    cal = None
    for f in frames:
        cal = _calib(f, None)
        if cal is not None:
            break
    if cal is None:
        return mem

    def calib_of(f):
        return _calib(f, cal)

    Sa = np.array(S, float)
    occ_at, events = _track_occupancy(frames, calib_of, Sa, occ)
    if events:
        mem["notes"] = str(mem.get("notes")) + " | exec swaps " + str(events)
    occ = occ_at[-1]
    mem["occ"] = occ
    if tid in occ:
        j = occ.index(tid)
        mem["target_pos"] = [float(S[j][0]), float(S[j][1])]
    return mem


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


def perceive_decide(obs, goal, memory, last):
    """Stage machine: analyse the video once (release order + target swaps -> identity of the k-th
    visited target and its current slot), pick the goal-colour cube, follow any swaps seen during
    execution, then place the cube on that target; retry the pick if the grasp is empty."""
    mem = dict(memory)
    stage = mem.get("stage") or "analyse"
    cur = obs.current
    frames = list(obs.frames)
    tcp = np.asarray(cur.tcp, float)
    if stage == "analyse":
        info = _analyze_video(frames, goal)
        mem["color"] = info.get("color") or "red"
        mem["slots"] = info.get("slots") or []
        mem["occ"] = info.get("occ")
        mem["target_id"] = info.get("target_id")
        mem["order"] = [str(q[2]) for q in info.get("sequence", [])]
        mem["target_pos"] = info.get("target")
        mem["notes"] = str({k: info[k] for k in info if k in ("k", "release_source", "sequence", "events",
                                                               "releases", "slots", "occ_final", "target_id",
                                                               "target", "n_demo")})
        mem["attempts"] = 0
        stage = "pick"
        execf = [f for f in frames if getattr(f, "phase", "exec") != "demo"]
        if len(execf) > 5:
            mem = _update_target(mem, execf)
    else:
        mem = _update_target(mem, frames)
    color = mem.get("color") or "red"
    cal = _calib(cur, None)
    if stage == "pick" and last is not None and mem.get("attempts", 0) > 0:
        held = float(np.mean(np.asarray(cur.fingers, float))) > 0.006
        if held:
            stage = "place"
    if stage == "pick":
        if mem.get("attempts", 0) >= 4:
            stage = "done"
        else:
            c = _cube_xyz(cur, color, cal) if cal is not None else None
            if c is None:
                c = mem.get("cube_pos") or [-0.1, 0.0, CUBE_HALF]
                cy = None
            else:
                cy = c[3]
            mem["cube_pos"] = [float(c[0]), float(c[1]), float(c[2])]
            yaw = _grasp_yaw(cy, float(tcp[5]))
            mem["attempts"] = int(mem.get("attempts", 0)) + 1
            mem["stage"] = "pick"
            return {"memory": _mem_out(mem), "act": {"tool": "act_pick",
                    "args": {"x": float(c[0]), "y": float(c[1]), "yaw": float(yaw)}}}
    if stage == "place":
        held = float(np.mean(np.asarray(cur.fingers, float))) > 0.006
        if not held:
            mem["stage"] = "pick"
            return _retry(obs, goal, mem, last)
        t = mem.get("target_pos")
        if t is None:
            now = _detect_targets(cur, cal) if cal is not None else []
            t = [now[0][0], now[0][1]] if now else [0.0, 0.0]   # no usable video: guess
        mem["stage"] = "done"
        return {"memory": _mem_out(mem), "act": {"tool": "act_place",
                "args": {"x": float(t[0]), "y": float(t[1]), "yaw": float(tcp[5])}}}
    t = mem.get("target_pos")
    if t is not None and cal is not None and int(mem.get("attempts", 0)) < 4 and float(tcp[2]) > 0.08:
        c = _cube_xyz(cur, color, cal)
        if c is not None and c[4] >= 20 and c[2] < 0.035 and \
                (c[0] - t[0]) ** 2 + (c[1] - t[1]) ** 2 > 0.035 ** 2:
            mem["notes"] = str(mem.get("notes")) + " | re-pick: cube off target"
            return _retry(obs, goal, mem, last)
    mem["stage"] = "done"
    return {"memory": _mem_out(mem), "act": {"tool": "act_observe", "args": {}}}


def _retry(obs, goal, memory, last):
    """Re-enter the pick stage after a lost grasp."""
    mem = dict(memory)
    cur = obs.current
    color = mem.get("color") or "red"
    cal = _calib(cur, None)
    c = _cube_xyz(cur, color, cal) if cal is not None else None
    if c is None or int(mem.get("attempts", 0)) >= 4:
        mem["stage"] = "done"
        return {"memory": _mem_out(mem), "act": {"tool": "act_observe", "args": {}}}
    mem["cube_pos"] = [float(c[0]), float(c[1]), float(c[2])]
    mem["attempts"] = int(mem.get("attempts", 0)) + 1
    mem["stage"] = "pick"
    yaw = _grasp_yaw(c[3], float(np.asarray(cur.tcp, float)[5]))
    return {"memory": _mem_out(mem), "act": {"tool": "act_pick",
            "args": {"x": float(c[0]), "y": float(c[1]), "yaw": float(yaw)}}}


MEMORY_FIELDS = ("stage", "color", "order", "slots", "occ", "target_id", "target_pos", "cube_pos",
                 "attempts", "notes")


def _mem_out(mem):
    return {k: mem.get(k) for k in MEMORY_FIELDS}

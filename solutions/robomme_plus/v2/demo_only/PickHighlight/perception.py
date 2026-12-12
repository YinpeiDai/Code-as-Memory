"""Perception helpers for PickHighlight (RoboMME-Plus): RGB-D cube top faces, highlight discs,
button, and multi-cube tracking through position swaps. Pure numpy; no imports."""

TOP_ZMIN = 0.031        # cube top faces lie at z ~0.040 (4 cm cubes)
TOP_ZMAX = 0.049
SAT_MIN = 25            # cubes are saturated colours; robot, button, discs are grey/white
WS_X = (-0.45, 0.20)    # table workspace in world metres
WS_Y = (-0.36, 0.36)
TRACK_R = 0.030         # point-to-track association radius (cube top half-diagonal ~0.028)
MIN_PTS = 12            # min points to update a track in one frame
DISC_ZMIN = 0.006       # highlight discs are thin white plates at z ~0.012
DISC_ZMAX = 0.020
RING_IN = 0.031
RING_OUT = 0.050


def _backproject(depth, K, E):
    """HxWx3 world points (nan where depth unknown)."""
    H, W = depth.shape
    z = np.asarray(depth, dtype=np.float64) / 1000.0
    K = np.asarray(K, dtype=np.float64)
    v, u = np.mgrid[0:H, 0:W].astype(np.float64)
    x = (u - K[0][2]) / K[0][0] * z
    y = (v - K[1][2]) / K[1][1] * z
    pc = np.stack([x, y, z], -1)
    E = np.asarray(E, dtype=np.float64)
    R = E[:, :3]
    t = E[:, 3]
    pw = (pc - t) @ R
    pw[z <= 0] = np.nan
    return pw


def _cam(frame, name):
    """(rgb, depth, K, E) for camera `name` ('front' or 'wrist') or None when absent."""
    rgb = getattr(frame, name + '_rgb', None)
    depth = getattr(frame, name + '_depth', None)
    K = getattr(frame, name + '_K', None)
    E = getattr(frame, name + '_extrinsic', None)
    if rgb is None or depth is None or K is None or E is None:
        return None
    return rgb, depth, K, E


def _frame_points(frame, cams=('front', 'wrist'), want_disc=False, want_top3=False):
    """World points of cube top faces (N x 2 xy) and optionally highlight-disc points (M x 2)."""
    tops = []
    discs = []
    for name in cams:
        c = _cam(frame, name)
        if c is None:
            continue
        rgb, depth, K, E = c
        pw = _backproject(depth, K, E)
        im = np.asarray(rgb).astype(np.int32)
        mx = im.max(-1)
        mn = im.min(-1)
        sat = mx - mn
        x = pw[..., 0]
        y = pw[..., 1]
        z = pw[..., 2]
        fin = np.isfinite(z)
        z0 = np.where(fin, z, -1.0)
        x0 = np.where(fin, x, 99.0)
        y0 = np.where(fin, y, 99.0)
        ws = (x0 > WS_X[0]) & (x0 < WS_X[1]) & (y0 > WS_Y[0]) & (y0 < WS_Y[1])
        m = ws & (z0 > TOP_ZMIN) & (z0 < TOP_ZMAX) & (sat > SAT_MIN)
        if want_top3:
            tops.append(pw[m])
        else:
            tops.append(pw[m][:, :2])
        if want_disc:
            d = ws & (z0 > DISC_ZMIN) & (z0 < DISC_ZMAX) & (mn > 180) & (sat < 35)
            discs.append(pw[d][:, :2])
    k = 3 if want_top3 else 2
    T = np.concatenate(tops, 0) if tops else np.zeros((0, k))
    D = np.concatenate(discs, 0) if discs else np.zeros((0, 2))
    return T, D


def _label(mask, max_iter=200):
    """4-connected component labels (0 = background) by min-propagation."""
    H, W = mask.shape
    big = H * W + 10
    lab = np.where(mask, np.arange(1, H * W + 1).reshape(H, W), big).astype(np.int64)
    for _ in range(max_iter):
        old = lab
        m = lab.copy()
        m[1:, :] = np.minimum(m[1:, :], lab[:-1, :])
        m[:-1, :] = np.minimum(m[:-1, :], lab[1:, :])
        m[:, 1:] = np.minimum(m[:, 1:], lab[:, :-1])
        m[:, :-1] = np.minimum(m[:, :-1], lab[:, 1:])
        lab = np.where(mask, m, big)
        if np.array_equal(lab, old):
            break
    lab[~mask] = 0
    return lab


def _detect_cubes_cam(frame, name, min_pix=30):
    """Cube top-face centres [[x, y, npix], ...] from one camera by connected components."""
    c = _cam(frame, name)
    if c is None:
        return []
    rgb, depth, K, E = c
    pw = _backproject(depth, K, E)
    im = np.asarray(rgb).astype(np.int32)
    sat = im.max(-1) - im.min(-1)
    z = pw[..., 2]
    fin = np.isfinite(z)
    z0 = np.where(fin, z, -1.0)
    x0 = np.where(fin, pw[..., 0], 99.0)
    y0 = np.where(fin, pw[..., 1], 99.0)
    ws = (x0 > WS_X[0]) & (x0 < WS_X[1]) & (y0 > WS_Y[0]) & (y0 < WS_Y[1])
    m = ws & (z0 > TOP_ZMIN) & (z0 < TOP_ZMAX) & (sat > SAT_MIN)
    if m.sum() < min_pix:
        return []
    lab = _label(m)
    ids, counts = np.unique(lab[lab > 0], return_counts=True)
    out = []
    for i, n in zip(ids.tolist(), counts.tolist()):
        if n < min_pix:
            continue
        p = pw[lab == i]
        ext = np.ptp(p[:, :2], 0)
        if ext.max() > 0.075:
            continue  # merged or not a cube top
        c2 = (p[:, :2].min(0) + p[:, :2].max(0)) / 2.0
        out.append([float(c2[0]), float(c2[1]), int(n)])
    return out


def _detect_cubes(frame):
    """Merge wrist and front cube detections (wrist preferred) into a list of [x, y]."""
    dets = _detect_cubes_cam(frame, 'wrist') + _detect_cubes_cam(frame, 'front')
    out = []
    for d in dets:
        dup = False
        for o in out:
            if math.hypot(o[0] - d[0], o[1] - d[1]) < 0.025:
                dup = True
                break
        if not dup:
            out.append([d[0], d[1]])
    # cubes rejected as merged blobs (touching cubes) show up as unclaimed top-face points
    P, _ = _frame_points(frame)
    for _ in range(4):
        orph = _orphans(P, out, [True] * len(out), max_n=1) if out else []
        if not orph:
            break
        out.append(orph[0])
    return out


def _detect_button(frame, name='wrist'):
    """Button cap (grey disc on a white base): world [x, y] of the cap top centre, or None."""
    c = _cam(frame, name)
    if c is None:
        return None
    rgb, depth, K, E = c
    pw = _backproject(depth, K, E)
    im = np.asarray(rgb).astype(np.int32)
    mx = im.max(-1)
    sat = mx - im.min(-1)
    z = pw[..., 2]
    fin = np.isfinite(z)
    z0 = np.where(fin, z, -1.0)
    x0 = np.where(fin, pw[..., 0], 99.0)
    y0 = np.where(fin, pw[..., 1], 99.0)
    ws = (x0 > WS_X[0]) & (x0 < WS_X[1]) & (y0 > WS_Y[0]) & (y0 < WS_Y[1])
    cap = ws & (sat < 14) & (mx > 100) & (mx < 210) & (z0 > 0.026) & (z0 < 0.045)
    if cap.sum() < 8:
        return None
    lab = _label(cap)
    ids, counts = np.unique(lab[lab > 0], return_counts=True)
    best = None
    for i, n in zip(ids.tolist(), counts.tolist()):
        p = pw[lab == i]
        ext = np.ptp(p[:, :2], 0)
        if ext.max() > 0.06 or n < 8:
            continue
        if best is None or n > best[0]:
            best = (n, p)
    if best is None:
        return None
    p = best[1]
    c2 = (p[:, :2].min(0) + p[:, :2].max(0)) / 2.0
    return [float(c2[0]), float(c2[1])]


def _track_update(tracks, P, active=None, iters=2):
    """One frame of multi-cube tracking. tracks: list of [x, y]; P: N x 2 top-face points.
    Points go to the nearest active track (Voronoi); a track moves to the centre of its points
    within TRACK_R when it has at least MIN_PTS. Inactive tracks (a cube held in the gripper)
    are frozen and take no points. Returns (new tracks, per-track point counts)."""
    C = np.array(tracks, dtype=np.float64).reshape(-1, 2)
    n = len(C)
    counts = [0] * n
    act = [True] * n if active is None else [bool(a) for a in active]
    idx = [k for k in range(n) if act[k]]
    if not idx or len(P) == 0:
        return [[float(c[0]), float(c[1])] for c in C], counts
    for _ in range(iters):
        A = C[idx]
        d = np.hypot(P[:, None, 0] - A[None, :, 0], P[:, None, 1] - A[None, :, 1])
        nn = d.argmin(1)
        dmin = d.min(1)
        newC = C.copy()
        for j, k in enumerate(idx):
            sel = (nn == j) & (dmin < TRACK_R)
            cnt = int(sel.sum())
            counts[k] = cnt
            if cnt >= MIN_PTS:
                q = P[sel]
                newC[k] = (q.min(0) + q.max(0)) / 2.0 * 0.5 + q.mean(0) * 0.5
        C = newC
    return [[float(c[0]), float(c[1])] for c in C], counts


def _disc_count(frame, button=None, cams=('front',)):
    """Highlight-disc pixels (thin white plates near the table) away from the button base."""
    _, D = _frame_points(frame, cams=cams, want_disc=True)
    if len(D) and button is not None:
        D = D[np.hypot(D[:, 0] - button[0], D[:, 1] - button[1]) > 0.07]
    return int(len(D))


def _highlight_scores(tracks, D):
    """Per track: (ring points, angular coverage of 16 sectors) of highlight-disc points."""
    out = []
    for c in tracks:
        if len(D) == 0:
            out.append((0, 0))
            continue
        dd = np.hypot(D[:, 0] - c[0], D[:, 1] - c[1])
        sel = (dd > RING_IN) & (dd < RING_OUT)
        ring = int(sel.sum())
        cover = 0
        if ring:
            ang = np.arctan2(D[sel, 1] - c[1], D[sel, 0] - c[0])
            bins = np.floor((ang + math.pi) / (2 * math.pi) * 16).astype(int) % 16
            cover = len(set(bins.tolist()))
        out.append((ring, cover))
    return out


def _white_count(frame):
    """Number of white highlight-disc pixels in the static front camera (cheap)."""
    c = _cam(frame, 'front')
    if c is None:
        return 0
    rgb, depth, K, E = c
    im = np.asarray(rgb).astype(np.int32)
    w = (im.min(-1) > 200) & ((im.max(-1) - im.min(-1)) < 30)
    return int(w.sum())


def _yaw_of(points_xy):
    """Edge angle of a square footprint in [-pi/4, pi/4) via the minimum-area bounding box."""
    p = points_xy - points_xy.mean(0)
    best, best_a = None, 0.0
    for k in range(45):
        a = k * 2 * math.pi / 180.0
        c, s = math.cos(a), math.sin(a)
        x = p[:, 0] * c + p[:, 1] * s
        y = -p[:, 0] * s + p[:, 1] * c
        area = (np.percentile(x, 98) - np.percentile(x, 2)) * (np.percentile(y, 98) - np.percentile(y, 2))
        if best is None or area < best:
            best, best_a = area, a
    if best_a >= math.pi / 4:
        best_a -= math.pi / 2
    return best_a


SWAP_V = 0.0035     # m/frame over 3 frames: a cube is being swapped
SWAP_GAP = 15       # frames without motion before a new swap start is recorded
SWAP_LEN = 37       # observed swap duration in frames (demos: 35-39)


def _new_track_state(tracks, idx=0, swaps=None, last_motion=None):
    tr = [[float(p[0]), float(p[1])] for p in (tracks or [])]
    return {'tracks': tr, 'active': [True] * len(tr), 'vel': [[0.0, 0.0] for _ in tr],
            'hist': [], 'idx': int(idx or 0),
            'swaps': [int(s) for s in (swaps or [])],
            'last_motion': -999 if last_motion is None else int(last_motion),
            'run': 0, 'runstart': 0, 'gap': 999,
            'in_swap': False, 'slots': None, 'vis': [0] * len(tr), 'swap_len': 0, 'quiet': 0,
            'fixes': 0}


VEL_MAX = 0.015     # m/frame cap of the constant-velocity prediction


def _track_step(st, frame, P=None):
    """Advance the tracker by one frame: constant-velocity prediction, Voronoi point update of
    every cube track, and detection of swap starts (>= 2 tracks moving fast together)."""
    if P is None:
        P, _ = _frame_points(frame)
    old = st['tracks']
    vel = st.get('vel') or [[0.0, 0.0] for _ in old]
    act = st['active']
    pred = []
    for k, p in enumerate(old):
        if act[k]:
            pred.append([p[0] + vel[k][0], p[1] + vel[k][1]])
        else:
            pred.append([p[0], p[1]])
    tr, cnt = _track_update(pred, P, active=act)
    st['cnt'] = cnt
    newvel = []
    for k in range(len(tr)):
        if not act[k]:
            newvel.append([0.0, 0.0])
            continue
        if cnt[k] >= MIN_PTS:
            vx, vy = tr[k][0] - old[k][0], tr[k][1] - old[k][1]
        elif math.hypot(vel[k][0], vel[k][1]) > 0.003:
            vx, vy = vel[k][0] * 0.7, vel[k][1] * 0.7   # coasting while unseen (moving cubes only)
        else:
            vx, vy = 0.0, 0.0
        n = math.hypot(vx, vy)
        if n > VEL_MAX:
            vx, vy = vx * VEL_MAX / n, vy * VEL_MAX / n
        newvel.append([vx, vy])
    st['vel'] = newvel
    st['tracks'] = tr
    _resolve_duplicates(st, P)
    tr = st['tracks']
    st['hist'].append([list(p) for p in tr])
    if len(st['hist']) > 8:
        st['hist'] = st['hist'][-8:]
    st['idx'] += 1
    h = st['hist']
    if len(h) >= 4 and len(tr):
        a = np.array(h[-1])
        b = np.array(h[-4])
        sp = np.hypot(a[:, 0] - b[:, 0], a[:, 1] - b[:, 1]) / 3.0
        tcp = getattr(frame, 'tcp', None)
        if tcp is not None and float(tcp[2]) < 0.08:
            far = np.hypot(a[:, 0] - float(tcp[0]), a[:, 1] - float(tcp[1])) > 0.07
        else:
            far = np.ones(len(a), dtype=bool)
        actm = np.array(act, dtype=bool)
        nm = int(((sp > SWAP_V) & far & actm).sum())
        if nm >= 2:
            if st['run'] == 0:
                st['runstart'] = st['idx']
                st['gap'] = st['idx'] - st['last_motion']
            st['run'] += 1
            if st['run'] == 3 and st['gap'] >= SWAP_GAP:
                st['swaps'].append(int(st['runstart'] - 3))
                if len(st['swaps']) > 40:
                    st['swaps'] = st['swaps'][-40:]
            st['last_motion'] = st['idx']
        else:
            st['run'] = 0
        _swap_bookkeeping(st, sp, cnt)
    return st


SLOT_R = 0.025      # a track this close to a pre-swap position occupies it
DUP_R = 0.03        # two tracks this close share one cube (cubes are 4 cm wide)
ORPHAN_MIN = 20     # top-face points forming a cube that no track claims


def _orphans(P, tracks, active, max_n=3):
    """Centres of clusters of cube top-face points that are not claimed by any active track."""
    idx = [k for k in range(len(tracks)) if active[k]]
    if len(P) < ORPHAN_MIN or not idx:
        return []
    C = np.array([tracks[k] for k in idx], dtype=np.float64)
    d = np.hypot(P[:, None, 0] - C[None, :, 0], P[:, None, 1] - C[None, :, 1]).min(1)
    U = P[d > TRACK_R + 0.005]
    if len(U) > 600:
        U = U[::int(math.ceil(len(U) / 600.0))]
    out = []
    for _ in range(max_n):
        if len(U) < ORPHAN_MIN:
            break
        dd = np.hypot(U[:, None, 0] - U[None, :, 0], U[:, None, 1] - U[None, :, 1])
        nb = (dd < 0.02).sum(1)
        s = int(nb.argmax())
        sel = dd[s] < 0.025
        if int(sel.sum()) < ORPHAN_MIN:
            break
        q = U[sel]
        c = (q.min(0) + q.max(0)) / 2.0 * 0.5 + q.mean(0) * 0.5
        out.append([float(c[0]), float(c[1])])
        U = U[~sel]
    return out


def _resolve_duplicates(st, P):
    """Two active tracks on one cube means one lost its cube: move one of them to an unclaimed
    cube cluster. With a pre-swap snapshot, the track still sitting on its own old slot is the
    one that missed the exchange, and its cube is expected at the partner's old slot."""
    tr = st['tracks']
    act = st['active']
    n = len(tr)
    dups = []
    for a in range(n):
        if not act[a]:
            continue
        for b in range(a + 1, n):
            if act[b] and math.hypot(tr[a][0] - tr[b][0], tr[a][1] - tr[b][1]) < DUP_R:
                dups.append((a, b))
    if not dups:
        return
    orph = _orphans(P, tr, act)
    slots = st.get('slots')
    for a, b in dups:
        if not orph:
            break
        jumper, other = b, a
        if slots is not None and len(slots) == n:
            da = math.hypot(tr[a][0] - slots[a][0], tr[a][1] - slots[a][1])
            db = math.hypot(tr[b][0] - slots[b][0], tr[b][1] - slots[b][1])
            jumper, other = (a, b) if da < db else (b, a)
            ref = slots[other]
        else:
            ref = tr[jumper]
        j = min(range(len(orph)), key=lambda i: math.hypot(orph[i][0] - ref[0], orph[i][1] - ref[1]))
        tr[jumper] = list(orph[j])
        st['vel'][jumper] = [0.0, 0.0]
        st['fixes'] += 1
        orph.pop(j)
    st['tracks'] = tr


def _swap_bookkeeping(st, sp, cnt):
    """Swaps exchange the positions of cube pairs, so the set of occupied positions ('slots')
    is the same before and after a swap. While cubes move, count per track how often it was
    seen; when motion stops, tracks that lost their cube (unseen, or duplicating another track)
    are moved to the slots left free by the exchange."""
    act = st['active']
    n = len(st['tracks'])
    if len(st.get('vis') or []) != n:
        st['vis'] = [0] * n
    moving = bool(np.any((sp > 0.003) & np.array(act, dtype=bool)))
    if not st['in_swap']:
        if moving:
            h = st['hist']
            st['in_swap'] = True
            # the pre-swap snapshot is only trusted with enough quiet history in this state
            st['slots_ok'] = len(h) >= 5
            st['slots'] = [list(p) for p in h[-4]] if st['slots_ok'] else None
            st['slot_act'] = [bool(a) for a in act]
            st['vis'] = [0] * n
            st['swap_len'] = 0
            st['quiet'] = 0
        else:
            return
    st['swap_len'] += 1
    for k in range(n):
        if cnt[k] >= MIN_PTS:
            st['vis'][k] += 1
    st['quiet'] = 0 if moving else st['quiet'] + 1
    if st['quiet'] < 6 and st['swap_len'] < 120:
        return
    st['in_swap'] = False
    if st['swap_len'] < 12 or not st.get('slots_ok') or st['slots'] is None:
        return  # a short jitter (gripper contact), or no trusted pre-swap snapshot
    L = float(st['swap_len'])
    idx = [k for k in range(n) if act[k] and st['slot_act'][k]]
    slots = st['slots']
    tr = st['tracks']
    stale = {}
    for k in idx:
        stale[k] = (st['vis'][k] / L < 0.6) or cnt[k] < MIN_PTS
    occupied = {}
    for k in idx:
        if stale[k]:
            continue
        best = None
        for s in idx:
            q = slots[s]
            d = math.hypot(tr[k][0] - q[0], tr[k][1] - q[1])
            if d < SLOT_R and s not in occupied and (best is None or d < best[0]):
                best = (d, s)
        if best is not None:
            occupied[best[1]] = k
    # stale tracks keep their own slot when nobody else took it (undoing coasting drift);
    # a stale track whose slot was taken by another cube follows the exchange to a free slot
    order = sorted([k for k in idx if stale[k]], key=lambda k: 0 if k not in occupied else 1)
    for k in order:
        if k not in occupied:
            occupied[k] = k
            q = slots[k]
            if math.hypot(tr[k][0] - q[0], tr[k][1] - q[1]) > 0.012:
                tr[k] = [float(q[0]), float(q[1])]
                st['vel'][k] = [0.0, 0.0]
                st['fixes'] += 1
            continue
        best = None
        for s in idx:
            if s in occupied:
                continue
            q = slots[s]
            d = math.hypot(slots[k][0] - q[0], slots[k][1] - q[1]) + math.hypot(tr[k][0] - q[0], tr[k][1] - q[1])
            if best is None or d < best[0]:
                best = (d, s)
        if best is None:
            continue
        occupied[best[1]] = k
        q = slots[best[1]]
        tr[k] = [float(q[0]), float(q[1])]
        st['vel'][k] = [0.0, 0.0]
        st['fixes'] += 1
    st['tracks'] = tr


def _swap_period(swaps):
    """Swap period (frames) fitted to the observed swap starts, or None with < 2 starts.
    Score = starts within 5 frames of the lattice s0 + kP; among the best-scoring periods take
    the largest cluster (not a sub-harmonic) and, inside it, the smallest residual."""
    if len(swaps) < 2:
        return None
    s0 = swaps[-1]
    rows = []
    for P in range(60, 181):
        score = 0
        res = 0.0
        for s in swaps:
            r = (s - s0) % P
            r = min(r, P - r)
            if r <= 5:
                score += 1
                res += r
        rows.append((score, P, res))
    top = max(r[0] for r in rows)
    if top < 2:
        return None
    cand = [r for r in rows if r[0] == top]
    pmax = max(r[1] for r in cand)
    cluster = [r for r in cand if r[1] >= pmax - 12]
    best = min(cluster, key=lambda r: (r[2], -r[1]))
    return best[1]


def _next_swap(swaps, now, lookback=8):
    """Predicted start frame of the next swap at or after now-lookback (None when unknown)."""
    if not swaps:
        return None
    P = _swap_period(swaps)
    s = swaps[-1]
    if P is None:
        P = 80  # shortest period seen in the demos (hard)
    while s < now - lookback:
        s += P
    return s

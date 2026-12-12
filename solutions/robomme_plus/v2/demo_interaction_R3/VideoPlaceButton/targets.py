"""Target (disc) perception and identity tracking for VideoPlaceButton (no imports).

Targets are flat discs with a coloured/white ring pattern. The colour varies between
episodes (pink, purple, ...), so it is estimated from the first frame. Coloured pixels
are back-projected to the table plane, splatted on a world grid weighted by their
footprint area and correlated with a disc kernel; peaks are disc centres.
During the instruction video targets swap places: two targets at sites a and b move
simultaneously, point-symmetrically about the midpoint m, along an ellipse with
semi-axis |b-a|/2 along a->b and ~0.16 m across (observed in all demo swaps). A swap
window is a run of frames with target peaks away from every site; inside a window
the pairs whose ellipse explains the off-site peaks (and their point-symmetric
partners) are chosen greedily, one pair per site."""

GX0 = -0.52
GX1 = 0.32
GY0 = -0.52
GY1 = 0.52
GCELL = 0.005
DISC_R = 0.042
TGT_PLANE_Z = 0.003
SWAP_MINOR = 0.16   # m, cross-axis semi-axis of the swap ellipse
MIN_SWAP_PERIOD = 34  # frames; window starts closer than this belong to one swap


def _grid_shape():
    return (int(round((GX1 - GX0) / GCELL)), int(round((GY1 - GY0) / GCELL)))


def _plane_geom(K, E, H, W, z=TGT_PLANE_Z):
    """Per-pixel table-plane XY (H x W x 2), footprint area (H x W) and validity mask."""
    R = E[:, :3]
    t = E[:, 3]
    cc = -R.T @ t
    vs, us = np.mgrid[0:H, 0:W]
    rays = np.stack([(us + 0.5 - K[0, 2]) / K[0, 0], (vs + 0.5 - K[1, 2]) / K[1, 1],
                     np.ones((H, W))], -1)
    d = rays @ R
    dz = np.where(np.abs(d[..., 2]) < 1e-9, -1e-9, d[..., 2])
    s = (z - cc[2]) / dz
    P = cc[None, None, :] + d * s[..., None]
    dx = np.zeros_like(P)
    dy = np.zeros_like(P)
    dx[:, :-1] = P[:, 1:] - P[:, :-1]
    dx[:, -1] = dx[:, -2]
    dy[:-1] = P[1:] - P[:-1]
    dy[-1] = dy[-2]
    A = np.abs(dx[..., 0] * dy[..., 1] - dx[..., 1] * dy[..., 0])
    valid = (s > 0) & (A < 1e-4)
    return {'xy': P[..., :2], 'area': A, 'valid': valid}


def _target_color(rgb):
    """Dominant saturated colour that is neither wood (r>=g>=b) nor a primary cube colour."""
    im = np.asarray(rgb).astype(float)
    mx = im.max(2)
    mn = im.min(2)
    sat = (mx - mn) / np.maximum(mx, 1.0)
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    wood = (r >= g) & (g >= b) & ((g - b) < 0.6 * (r - b) + 1.0)
    prim = (mn < 0.3 * mx) & (((r > 1.8 * g) & (r > 1.8 * b)) | ((g > 1.8 * r) & (g > 1.8 * b))
                              | ((b > 1.8 * r) & (b > 1.8 * g)))
    cand = (sat > 0.3) & (mx > 90) & ~wood & ~prim
    if cand.sum() < 30:
        return None
    px = im[cand]
    ch = px / px.sum(1, keepdims=True)
    q = np.round(ch[:, :2] * 40).astype(int)
    keys = q[:, 0] * 100 + q[:, 1]
    u, c = np.unique(keys, return_counts=True)
    c = np.where(c > 0.15 * cand.size, 0, c)    # a background-sized colour is not a target
    if c.max() < 30:
        return None
    sel = keys == u[int(np.argmax(c))]
    return [float(v) for v in np.median(px[sel], 0)]


def _color_mask(rgb, col):
    im = np.asarray(rgb).astype(float)
    s = im.sum(2) + 1e-6
    cc = np.asarray(col, float)
    cs = cc.sum()
    ch = im / s[..., None]
    return (np.abs(ch - cc / cs).max(2) < 0.04) & (s > 0.35 * cs)


def _disc_kernel_fft(shape):
    H, W = shape
    yy = np.arange(H)
    yy = np.where(yy > H // 2, yy - H, yy) * GCELL
    xx = np.arange(W)
    xx = np.where(xx > W // 2, xx - W, xx) * GCELL
    D = np.sqrt(yy[:, None] ** 2 + xx[None, :] ** 2)
    return np.fft.rfft2((D <= DISC_R).astype(float))


def _score_map(rgb, col, geom, KF, shape):
    m = _color_mask(rgb, col) & geom['valid']
    xy = geom['xy'][m]
    w = geom['area'][m]
    H, W = shape
    ix = np.floor((xy[:, 0] - GX0) / GCELL).astype(int)
    iy = np.floor((xy[:, 1] - GY0) / GCELL).astype(int)
    ok = (ix >= 0) & (ix < H) & (iy >= 0) & (iy < W)
    G = np.bincount(ix[ok] * W + iy[ok], weights=w[ok], minlength=H * W).reshape(H, W)
    S = np.fft.irfft2(np.fft.rfft2(G) * KF, s=shape)
    return S, G


def _peaks(S, thr, min_sep=0.035):
    """Local maxima of the disc score above thr as [x, y, score], strongest first."""
    c = S[1:-1, 1:-1]
    lm = ((c >= S[:-2, 1:-1]) & (c >= S[2:, 1:-1]) & (c >= S[1:-1, :-2]) & (c >= S[1:-1, 2:])
          & (c > thr))
    ii, jj = np.nonzero(lm)
    vals = c[ii, jj]
    out = []
    for o in np.argsort(-vals):
        x = GX0 + (ii[o] + 1.5) * GCELL
        y = GY0 + (jj[o] + 1.5) * GCELL
        ok = True
        for p in out:
            if (x - p[0]) ** 2 + (y - p[1]) ** 2 < min_sep ** 2:
                ok = False
                break
        if ok:
            out.append([float(x), float(y), float(vals[o])])
    return out


def _refine(G, p, r=0.045):
    """Area-weighted centroid of target pixels within r of p."""
    H, W = G.shape
    i0 = int((p[0] - GX0) / GCELL)
    j0 = int((p[1] - GY0) / GCELL)
    k = int(r / GCELL) + 1
    a0, a1 = max(0, i0 - k), min(H, i0 + k + 1)
    b0, b1 = max(0, j0 - k), min(W, j0 + k + 1)
    if a1 <= a0 or b1 <= b0:
        return [p[0], p[1]]
    sub = G[a0:a1, b0:b1]
    xs = GX0 + (np.arange(a0, a1) + 0.5) * GCELL
    ys = GY0 + (np.arange(b0, b1) + 0.5) * GCELL
    X, Y = np.meshgrid(xs, ys, indexing='ij')
    w = sub * (((X - p[0]) ** 2 + (Y - p[1]) ** 2) < r * r)
    sw = w.sum()
    if sw <= 0:
        return [p[0], p[1]]
    return [float((w * X).sum() / sw), float((w * Y).sum() / sw)]


def _target_setup(frame, col=None):
    """Calibration, geometry, colour, sites and reference score from one frame, or None."""
    K, E = _cam(frame)
    if K is None or E is None:
        return None
    rgb = frame.front_rgb
    H, W = rgb.shape[0], rgb.shape[1]
    if col is None:
        col = _target_color(rgb)
    if col is None:
        return None
    geom = _plane_geom(K, E, H, W)
    shape = _grid_shape()
    KF = _disc_kernel_fft(shape)
    S, G = _score_map(rgb, col, geom, KF, shape)
    if S.max() <= 0:
        return None
    pk = _peaks(S, 0.6 * S.max(), 0.04)
    ref = float(np.median([p[2] for p in pk]))
    sites = [_refine(G, p) for p in pk if p[2] > 0.6 * ref]
    return {'K': K, 'E': E, 'geom': geom, 'shape': shape, 'KF': KF, 'col': col,
            'ref': ref, 'sites': sites}


def _detect_targets_frame(frame, setup, thr=0.6):
    """Target centres [x, y, rel_score] in one frame using a prepared setup."""
    S, G = _score_map(frame.front_rgb, setup['col'], setup['geom'], setup['KF'], setup['shape'])
    out = []
    for p in _peaks(S, thr * setup['ref'], 0.04):
        q = _refine(G, p)
        out.append([q[0], q[1], p[2] / setup['ref']])
    return out


def _frame_peaks(frames, setup, stride=1):
    """Per-frame target peaks [x, y, rel_score] (frames not sampled get [])."""
    out = []
    for k in range(len(frames)):
        if k % stride == 0 or k == len(frames) - 1:
            out.append(_detect_targets_frame(frames[k], setup, 0.5))
        else:
            out.append([])
    return out


def _offsite(sites, P, thr=0.6, off=0.045):
    S = np.asarray(sites, float)
    out = []
    for pk in P:
        keep = []
        for p in pk:
            if p[2] < thr:
                continue
            d = np.sqrt(((S - np.asarray(p[:2])) ** 2).sum(1))
            if d.min() > off:
                keep.append(p)
        out.append(keep)
    return out


def _swap_windows(OP, gap=8, minlen=4, thr=0.7):
    """Frame windows [start, end] containing strong off-site target peaks."""
    W = []
    s = None
    last = None
    for k in range(len(OP)):
        strong = False
        for p in OP[k]:
            if p[2] >= thr:
                strong = True
        if strong:
            if s is None:
                s = k
            elif k - last > gap:
                W.append([s, last])
                s = k
            last = k
    if s is not None:
        W.append([s, last])
    # one swap lasts ~36 frames and swaps start >= 40 frames apart (all demos): pieces of
    # a window split by occlusion are merged so a swap is never counted twice
    M = []
    for w in W:
        if M and w[0] - M[-1][0] < MIN_SWAP_PERIOD:
            M[-1][1] = w[1]
        else:
            M.append(list(w))
    return [w for w in M if w[1] - w[0] + 1 >= minlen]


def _resolve_window(sites, OP, w, minor=SWAP_MINOR):
    """Site pairs that swapped inside window w. Returns list of [a, b, hits, sym, span]."""
    S = np.asarray(sites, float)
    n = len(S)
    nk = w[1] - w[0] + 1
    used = [set() for _ in range(nk)]
    taken = set()
    chosen = []
    while True:
        best = None
        for a in range(n):
            if a in taken:
                continue
            for b in range(a + 1, n):
                if b in taken:
                    continue
                A, B = S[a], S[b]
                m = 0.5 * (A + B)
                r = 0.5 * float(np.hypot(B[0] - A[0], B[1] - A[1]))
                if r < 1e-3:
                    continue
                ux = (B - A) / (2 * r)
                vx = np.array([-ux[1], ux[0]])
                hits = 0
                sym = 0
                us = []
                expl = []
                for kk in range(nk):
                    pk = OP[w[0] + kk]
                    hit = False
                    hs = False
                    ex = []
                    for j in range(len(pk)):
                        if j in used[kk]:
                            continue
                        q = np.asarray(pk[j][:2])
                        d = q - m
                        uu = float(d @ ux) / r
                        ww = float(d @ vx) / minor
                        if abs(uu) > 0.95 or abs(uu * uu + ww * ww - 1.0) > 0.25:
                            continue
                        hit = True
                        ex.append(j)
                        us.append(uu)
                        q2 = 2 * m - q
                        for j2 in range(len(pk)):
                            if j2 != j and math.hypot(pk[j2][0] - q2[0], pk[j2][1] - q2[1]) < 0.025:
                                hs = True
                    hits += int(hit)
                    sym += int(hs)
                    expl.append(ex)
                span = (max(us) - min(us)) if us else 0.0
                score = hits + sym
                if hits >= 5 and span > 0.6 and (best is None or score > best[0]):
                    best = (score, a, b, hits, sym, span, expl)
        if best is None:
            break
        score, a, b, hits, sym, span, expl = best
        chosen.append([a, b, hits, sym, round(span, 2)])
        taken.add(a)
        taken.add(b)
        for kk in range(nk):
            for j in expl[kk]:
                used[kk].add(j)
    return chosen


def _swap_history(frames, setup, stride=1):
    """Swap windows of the video and the site->identity map after each one.

    Returns {'sites', 'swaps': [{'start', 'end', 'pairs', 'owner'}], 'final'} where
    owner[s] is the identity (initial site index) at site s after the window."""
    sites = setup['sites']
    P = _frame_peaks(frames, setup, stride)
    OP = _offsite(sites, P)
    owner = list(range(len(sites)))
    swaps = []
    for w in _swap_windows(OP, max(8, 2 * stride)):
        pairs = _resolve_window(sites, OP, w)
        if not pairs:
            # unexplained motion: try other cross-axis sizes (0.16 m in every demo swap)
            for mn in (0.12, 0.20, 0.24, 0.09):
                pairs = _resolve_window(sites, OP, w, mn)
                if pairs:
                    break
        for pr in pairs:
            a, b = pr[0], pr[1]
            owner[a], owner[b] = owner[b], owner[a]
        swaps.append({'start': int(w[0]), 'end': int(w[1]), 'pairs': pairs, 'owner': list(owner)})
    return {'sites': sites, 'swaps': swaps, 'final': list(owner)}


def _owner_at(hist, k):
    """site->identity map in force at frame k."""
    own = list(range(len(hist['sites'])))
    for sw in hist['swaps']:
        if sw['end'] < k:
            own = sw['owner']
    return own

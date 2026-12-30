"""Identity tracking of the (identical) targets through the conditioning video.

Targets are shuffled many times: they glide along smooth paths between slots, sometimes
overlap (merged blob) or are hidden by the arm/cube.  We track in world xy (front-camera
blob centroid projected to the table plane).

track(dets, n=4) -> positions array [T, n, 2], flags [T, n] (0 seen alone, 1 merged, 2 coasting)
"""
import numpy as np
from itertools import permutations

GATE = 0.05        # m, max association distance from prediction
MERGE_GATE = 0.06


def _assign(tracks_pred, tracks_dir, tracks_merged, dets, gates=None, areas=None):
    """Return list det index (or -1) per track; detections may take 2 tracks (merge)."""
    n = len(tracks_pred)
    m = len(dets)
    if m == 0:
        return [-1] * n
    D = np.array([[d[0], d[1]] for d in dets])
    best = None
    # brute force over assignments: each track -> det index or -1. n=4, m<=6 -> <= 7^4 = 2401
    opts = list(range(m)) + [-1]
    import itertools
    for combo in itertools.product(opts, repeat=n):
        cost = 0.0
        ok = True
        cnt = {}
        for t, j in enumerate(combo):
            if j < 0:
                cost += 0.07            # coasting penalty
                continue
            cnt[j] = cnt.get(j, 0) + 1
            dv = D[j] - tracks_pred[t]
            dist = float(np.linalg.norm(dv))
            g = gates[t] if gates is not None else (MERGE_GATE if tracks_merged[t] else GATE)
            if dist > g:
                ok = False
                break
            c = dist
            if tracks_merged[t] and tracks_dir[t] is not None:
                # leaving a merge: prefer the detection along the track's pre-merge heading
                r = D[j] - tracks_pred[t]
                nr = np.linalg.norm(r)
                if nr > 0.008:
                    c = 0.5 * dist + 0.03 * (1.0 - float(np.dot(r / nr, tracks_dir[t])))
            cost += c
        if not ok:
            continue
        for j, k in cnt.items():
            if k > 2:
                ok = False
            elif k == 2:
                big = True
                if areas is not None:
                    ts = [t for t, jj in enumerate(combo) if jj == j]
                    single = max(areas[t] for t in ts)
                    big = dets[j][2] >= 1.35 * single
                cost += 0.006 if big else 0.05   # sharing penalty
        # unexplained detections
        cost += 0.02 * sum(1 for j in range(m) if j not in cnt)
        if ok and (best is None or cost < best[0]):
            best = (cost, combo)
    if best is None:
        return [-1] * n
    return list(best[1])


def track(dets, init=None, n=4):
    """dets: list over frames of lists of (x, y, area) world detections."""
    T = len(dets)
    if init is None:
        init = None
        for f in range(min(T, 10)):
            if len(dets[f]) == n:
                init = np.array([[d[0], d[1]] for d in dets[f]])
                break
        if init is None:
            init = np.array([[d[0], d[1]] for d in max(dets[:10], key=len)])
    n = len(init)
    pos = init.astype(float).copy()
    vel = np.zeros((n, 2))
    mdir = [None] * n          # heading frozen at merge entry
    merged = [False] * n
    coast = np.zeros(n)
    area = np.zeros(n)
    for t in range(n):
        dj = [d for d in dets[0]]
        if dj:
            k = int(np.argmin([np.hypot(d[0] - init[t][0], d[1] - init[t][1]) for d in dj]))
            area[t] = dj[k][2]
    P = np.zeros((T, n, 2))
    F = np.zeros((T, n), int)
    for f in range(T):
        dd = [d for d in dets[f]]
        pred = pos + vel
        for t in range(n):
            if merged[t]:
                pred[t] = pos[t]
        gates = [min(0.16, (MERGE_GATE if merged[t] else GATE) + 0.015 * coast[t]) for t in range(n)]
        a = _assign(pred, mdir, merged, dd, gates, area)
        cnt = {}
        for j in a:
            if j >= 0:
                cnt[j] = cnt.get(j, 0) + 1
        for t, j in enumerate(a):
            if j < 0:
                # coast; slow down
                pos[t] = pos[t] + vel[t] * 0.5
                vel[t] *= 0.5
                F[f, t] = 2
                coast[t] += 1
                continue
            coast[t] = 0
            z = np.array(dd[j][:2])
            if cnt[j] >= 2:
                if not merged[t]:
                    sp = np.linalg.norm(vel[t])
                    mdir[t] = vel[t] / sp if sp > 1e-3 else None
                merged[t] = True
                pos[t] = z
                F[f, t] = 1
                continue
            newv = z - pos[t]
            area[t] = 0.8 * area[t] + 0.2 * dd[j][2]
            if merged[t]:
                vel[t] = newv
                merged[t] = False
                mdir[t] = None
            else:
                vel[t] = 0.6 * newv + 0.4 * vel[t]
            pos[t] = z
        P[f] = pos
    return P, F


def slots_from(P0):
    return np.array(P0, float)


def slot_of(p, slots, tol=0.03):
    d = np.linalg.norm(slots - p, axis=1)
    j = int(np.argmin(d))
    return j if d[j] < tol else -1


# ---------------------------------------------------------------- world-plane detection
_PLANE = {}


def _plane_maps(z=0.0):
    """World xy of every front pixel on plane z, and each pixel's world footprint (m^2)."""
    if z in _PLANE:
        return _PLANE[z]
    import perception as pc
    K, E = pc.FRONT_K, pc.FRONT_E
    R, t = E[:, :3], E[:, 3]
    C = -R.T @ t
    Ki = np.linalg.inv(K)

    def inter(uu, vv):
        P = np.stack([uu, vv, np.ones_like(uu)], -1) @ Ki.T @ R   # rows: R^T d_cam
        s = (z - C[2]) / P[..., 2]
        return C[None, None, :2] + s[..., None] * P[..., :2], s
    vv, uu = np.mgrid[0:256, 0:256].astype(float)
    XY, s = inter(uu, vv)
    A, _ = inter(uu - 0.5, vv - 0.5)
    B, _ = inter(uu + 0.5, vv - 0.5)
    Cc, _ = inter(uu - 0.5, vv + 0.5)
    e1, e2 = B - A, Cc - A
    area = np.abs(e1[..., 0] * e2[..., 1] - e1[..., 1] * e2[..., 0])
    valid = s > 0
    _PLANE[z] = (XY, area, valid)
    return _PLANE[z]


SINGLE_AREA = None   # world area (m^2) of one fully visible target's purple pixels


def purple_mask(img):
    im = img.astype(np.int16)
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    return (b > 100) & (r > 90) & (b - g > 70) & (r - g > 40) & (b >= r)


def detect_world(img, single_area=None, cell=0.006, max_k=4):
    """Purple target detections clustered on the table plane.
    Returns list of (x, y, k_area_ratio) - one entry per estimated target."""
    from scipy import ndimage
    XY, area, valid = _plane_maps(0.0)
    m = purple_mask(img) & valid
    if m.sum() < 5:
        return []
    pts = XY[m]
    w = area[m]
    lo = np.array([-0.6, -0.6])
    ij = np.floor((pts - lo) / cell).astype(int)
    ij = np.clip(ij, 0, int(1.2 / cell) - 1)
    G = np.zeros((int(1.2 / cell),) * 2, bool)
    G[ij[:, 0], ij[:, 1]] = True
    G = ndimage.binary_closing(G, iterations=2) | G
    lab, n = ndimage.label(G)
    pl = lab[ij[:, 0], ij[:, 1]]
    out = []
    comps = []
    for c in range(1, n + 1):
        sel = pl == c
        if not sel.any():
            continue
        comps.append((pts[sel], w[sel], float(w[sel].sum())))
    if not comps:
        return []
    sa = single_area or SINGLE_AREA or max(c[2] for c in comps)
    for P, W, A in comps:
        if A < 0.12 * sa:
            continue
        k = int(np.clip(round(A / sa), 1, max_k))
        if k == 1:
            out.append((float(np.average(P[:, 0], weights=W)), float(np.average(P[:, 1], weights=W)), A / sa))
            continue
        cents = _kmeans(P, W, k)
        lab2 = np.argmin(((P[:, None, :] - cents[None]) ** 2).sum(-1), 1)
        for j in range(k):
            s = lab2 == j
            if s.any():
                out.append((float(cents[j, 0]), float(cents[j, 1]), float(W[s].sum()) / sa))
    return out


def _kmeans(P, W, k, iters=20):
    # farthest-point init
    c = [P[np.argmax(W)]]
    for _ in range(1, k):
        d = np.min(((P[:, None, :] - np.array(c)[None]) ** 2).sum(-1), 1)
        c.append(P[np.argmax(d)])
    c = np.array(c, float)
    for _ in range(iters):
        lab = np.argmin(((P[:, None, :] - c[None]) ** 2).sum(-1), 1)
        for j in range(k):
            s = lab == j
            if s.any():
                c[j] = np.average(P[s], axis=0, weights=W[s])
    return c


def calibrate_single_area(img):
    """From an initial frame with 4 separated targets: median component area."""
    global SINGLE_AREA
    d = detect_world(img, single_area=1e-9, max_k=1)   # k forced to 1 for every component
    areas = sorted(x[2] * 1e-9 for x in d)
    if len(areas) >= 3:
        SINGLE_AREA = float(np.median(areas[-4:]))
    return SINGLE_AREA, d


# ---------------------------------------------------------------- rectified bullseye detection
RECT_RES = 0.002            # m per rectified pixel
RECT_X = (-0.45, 0.25)      # world x range
RECT_Y = (-0.45, 0.35)      # world y range
_RECT = {}


def _rect_map():
    if 'm' in _RECT:
        return _RECT['m']
    import perception as pc
    xs = np.arange(RECT_X[0], RECT_X[1], RECT_RES)
    ys = np.arange(RECT_Y[0], RECT_Y[1], RECT_RES)
    X, Y = np.meshgrid(xs, ys, indexing='ij')          # rows = x, cols = y
    P = np.stack([X, Y, np.zeros_like(X)], -1).reshape(-1, 3)
    K, E = pc.FRONT_K, pc.FRONT_E
    c = P @ E[:, :3].T + E[:, 3]
    uv = c @ K.T
    u = uv[:, 0] / uv[:, 2]
    v = uv[:, 1] / uv[:, 2]
    _RECT['m'] = (u.reshape(X.shape), v.reshape(X.shape), xs, ys)
    return _RECT['m']


def rectify(img):
    """Bilinear resample of the front image onto the table plane (rows x, cols y)."""
    from scipy import ndimage
    u, v, xs, ys = _rect_map()
    out = np.zeros(u.shape + (3,), np.float32)
    for ch in range(3):
        out[..., ch] = ndimage.map_coordinates(img[..., ch].astype(np.float32), [v, u], order=1, mode='constant')
    return out, xs, ys


_TPL = {}


def _template():
    if 't' in _TPL:
        return _TPL['t']
    R = 0.050
    n = int(round(R / RECT_RES))
    g = np.arange(-n, n + 1) * RECT_RES
    rr = np.hypot(g[:, None], g[None, :])
    # measured mean purple fraction vs radius (2 mm bins), see memory/PROGRESS.md
    prof = np.array([1.0, 1.0, .82, .44, .24, .12, .16, .38, .62, .85, .82, .64, .38, .14, .15, .29,
                     .58, .80, .89, .74, .37, .10, .01, 0, 0, 0])
    k = np.clip((rr / RECT_RES).astype(int), 0, len(prof) - 1)
    t = prof[k]
    inside = rr <= 0.046
    t = np.where(inside, t - t[inside].mean(), -0.15 * (rr <= R))
    t = t / np.abs(t).sum()
    _TPL['t'] = t
    return t


def detect_bullseyes(img, thresh=0.12, nms=0.016):
    """Bullseye centres on the table plane.  Returns list of (x, y, score) sorted by score."""
    from scipy.signal import fftconvolve
    from scipy import ndimage
    r, xs, ys = rectify(img)
    m = purple_mask(np.clip(r, 0, 255).astype(np.uint8)).astype(np.float32)
    t = _template()
    s = fftconvolve(m, t[::-1, ::-1], mode='same')
    k = max(1, int(round(nms / RECT_RES)))
    mx = ndimage.maximum_filter(s, size=2 * k + 1)
    pk = np.argwhere((s >= mx - 1e-9) & (s > thresh))
    out = []
    for i, j in pk:
        # sub-pixel refinement (parabolic)
        di = dj = 0.0
        if 0 < i < s.shape[0] - 1:
            a, b, c = s[i - 1, j], s[i, j], s[i + 1, j]
            den = a - 2 * b + c
            di = 0.5 * (a - c) / den if den < 0 else 0.0
        if 0 < j < s.shape[1] - 1:
            a, b, c = s[i, j - 1], s[i, j], s[i, j + 1]
            den = a - 2 * b + c
            dj = 0.5 * (a - c) / den if den < 0 else 0.0
        out.append((float(xs[0] + (i + di) * RECT_RES), float(ys[0] + (j + dj) * RECT_RES), float(s[i, j])))
    out.sort(key=lambda x: -x[2])
    return out


def track_points(dets, init=None, gate=0.035, coast_cost=0.03, det_thresh=0.07, init_thresh=0.1, reacq_gate=0.3):
    """dets: per frame list of (x, y, score) bullseye centres. One detection per track (no sharing);
    hidden tracks coast with their velocity.  Returns P [T,n,2], F [T,n] (0 seen, 2 coasting).
    Number of targets n = max detection count over the first frames (or len(init))."""
    from scipy.optimize import linear_sum_assignment
    T = len(dets)
    first = [[d for d in fr if d[2] >= init_thresh] for fr in dets[:15]]
    raw = dets
    rest_run = 0
    dets = [[d for d in fr if d[2] >= det_thresh] for fr in dets]
    if init is None:
        nmax = max(len(f) for f in first)
        f0 = next(f for f in first if len(f) == nmax)
        init = np.array([[d[0], d[1]] for d in f0])
    n = len(init)
    pos = np.array(init, float)
    slots = pos.copy()
    heal = [0]
    vel = np.zeros((n, 2))
    coast = np.zeros(n)
    P = np.zeros((T, n, 2))
    F = np.zeros((T, n), int)
    BIG = 1e6
    for f in range(T):
        dd = dets[f][:n + 3]
        m = len(dd)
        pred = pos + vel
        D = np.array([[d[0], d[1]] for d in dd]) if m else np.zeros((0, 2))
        C = np.full((n + m, m + n), BIG)
        if m:
            dist = np.linalg.norm(pred[:, None, :] - D[None], axis=2)
            g = gate + 0.012 * np.minimum(coast, 6)
            C[:n, :m] = np.where(dist <= g[:, None], dist, BIG)
            for j in range(m):
                C[n + j, j] = 0.02 * min(1.0, dd[j][2] / 0.3)     # detection left unexplained
            C[n:, m:] = 0.0
        for t in range(n):
            C[t, m + t] = coast_cost
        r, c = linear_sum_assignment(C)
        assign = [-1] * n
        for i, j in zip(r, c):
            if i < n and j < m and C[i, j] < BIG:
                assign[i] = j
        # re-acquire lost tracks with confident unexplained detections (targets stop at slots)
        lost = [t for t in range(n) if assign[t] < 0 and coast[t] >= 2]
        free = [j for j in range(m) if j not in assign and dd[j][2] >= 0.12]
        if lost and free:
            C2 = np.array([[np.linalg.norm(pred[t] - D[j]) for j in free] for t in lost])
            r2, c2 = linear_sum_assignment(C2)
            for i, j in zip(r2, c2):
                if C2[i, j] < reacq_gate:
                    assign[lost[i]] = free[j]
        for t, j in enumerate(assign):
            if j < 0:
                pos[t] = pred[t]
                if coast[t] >= 3:
                    vel[t] *= 0.85
                coast[t] += 1
                F[f, t] = 2
            else:
                z = D[j]
                nv = z - pos[t]
                if coast[t] == 0:
                    vel[t] = 0.6 * nv + 0.4 * vel[t]
                elif coast[t] == 1:
                    vel[t] = 0.5 * nv
                else:
                    vel[t] = np.zeros(2)
                pos[t] = z
                coast[t] = 0
        # rest-frame healing: every confident detection on a known slot -> off-slot tracks snap to free slots
        conf = [d for d in dd if d[2] >= 0.12]
        anyd = [d for d in raw[f] if d[2] >= 0.05]
        quiet = len(conf) >= n - 2 and all(np.min(np.linalg.norm(slots - np.array(d[:2]), axis=1)) < 0.015 for d in anyd)
        rest_run = rest_run + 1 if quiet else 0
        if rest_run >= 5:
            ds = np.linalg.norm(pos[:, None, :] - slots[None], axis=2)
            on = ds.min(1) < 0.02
            occ = set(int(ds[t].argmin()) for t in range(n) if on[t])
            off = [t for t in range(n) if not on[t] and coast[t] >= 8]
            freeslots = [k for k in range(n) if k not in occ]
            if off and len(off) <= len(freeslots):
                C3 = ds[np.ix_(off, freeslots)]
                r3, c3 = linear_sum_assignment(C3)
                for i3, j3 in zip(r3, c3):
                    t = off[i3]
                    pos[t] = slots[freeslots[j3]]
                    vel[t] = 0.0
                    heal[0] += 1
        P[f] = pos
    track_points.heals = heal[0]
    return P, F

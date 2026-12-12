"""Perception helpers for VideoRepick (RoboMME-Plus): height-band object segmentation in world space."""

OBJ_ZMIN = 0.035        # object top faces sit at ~0.041 m; the button cap tops out at ~0.034 m
OBJ_ZMAX = 0.065
WS_X = (-0.42, 0.22)
WS_Y = (-0.42, 0.42)
CELL = 0.004
MERGE_R = 0.022         # fragments closer than this belong to the same object (objects are ~3.5 cm wide)


def _backproject(depth, K, E):
    H, W = depth.shape
    v, u = np.mgrid[0:H, 0:W]
    z = depth.astype(float) / 1000.0
    x = (u - K[0][2]) * z / K[0][0]
    y = (v - K[1][2]) * z / K[1][1]
    pc = np.stack([x, y, z], -1).reshape(-1, 3)
    E = np.asarray(E, float)
    pw = (pc - E[:, 3]) @ E[:, :3]
    return pw.reshape(H, W, 3), z > 0


def _cam_points(frame, cam):
    d = getattr(frame, cam + "_depth", None)
    if d is None:
        return None, None, None
    K = np.asarray(getattr(frame, cam + "_K"), float)
    E = np.asarray(getattr(frame, cam + "_extrinsic"), float)
    P, ok = _backproject(np.asarray(d), K, E)
    return np.asarray(getattr(frame, cam + "_rgb")), P, ok


def _top_points(frame, cams=("front", "wrist"), zmin=OBJ_ZMIN, zmax=OBJ_ZMAX, tcp_excl=True):
    """World xyz of object top-face points from the requested cameras (fingers near a low TCP removed)."""
    tcp = getattr(frame, "tcp", None)
    out = []
    for cam in cams:
        rgb, P, ok = _cam_points(frame, cam)
        if P is None:
            continue
        m = ok & (P[..., 2] > zmin) & (P[..., 2] < zmax)
        m = m & (P[..., 0] > WS_X[0]) & (P[..., 0] < WS_X[1]) & (P[..., 1] > WS_Y[0]) & (P[..., 1] < WS_Y[1])
        p = P[m]
        if tcp_excl and tcp is not None and float(tcp[2]) < 0.14 and len(p):
            # gripper fingers / grasped object near a low TCP are not table objects
            d = np.hypot(p[:, 0] - float(tcp[0]), p[:, 1] - float(tcp[1]))
            p = p[d > 0.05]
        out.append(p)
    if not out:
        return np.zeros((0, 3))
    return np.concatenate(out, 0)


def _cluster(p, minpts=6):
    """Cluster xy points: occupied 4 mm cells joined within 2 cells, then fragments merged within MERGE_R.
    Returns list of [x, y, npts]."""
    if len(p) == 0:
        return []
    ci = np.floor((p[:, 0] - WS_X[0]) / CELL).astype(int)
    cj = np.floor((p[:, 1] - WS_Y[0]) / CELL).astype(int)
    key = ci * 1000 + cj
    uk, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    n = len(uk)
    sx = np.bincount(inv, weights=p[:, 0], minlength=n)
    sy = np.bincount(inv, weights=p[:, 1], minlength=n)
    idx = {int(k): i for i, k in enumerate(uk)}
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i, k in enumerate(uk):
        a, b = int(k) // 1000, int(k) % 1000
        for da in (0, 1):
            for db in (-1, 0, 1):
                if da == 0 and db <= 0:
                    continue
                j = idx.get((a + da) * 1000 + (b + db))
                if j is not None:
                    ri, rj = find(i), find(j)
                    if ri != rj:
                        parent[rj] = ri
    groups = {}
    for i in range(n):
        r = find(i)
        g = groups.setdefault(r, [0.0, 0.0, 0])
        g[0] += sx[i]
        g[1] += sy[i]
        g[2] += int(cnt[i])
    cl = [[g[0] / g[2], g[1] / g[2], g[2]] for g in groups.values()]
    # merge fragments of one object (sparse oblique front-camera views break up)
    merged = True
    while merged and len(cl) > 1:
        merged = False
        best = None
        for i in range(len(cl)):
            for j in range(i + 1, len(cl)):
                d = math.hypot(cl[i][0] - cl[j][0], cl[i][1] - cl[j][1])
                if d < MERGE_R and (best is None or d < best[0]):
                    best = (d, i, j)
        if best is not None:
            _, i, j = best
            a, b = cl[i], cl[j]
            w = a[2] + b[2]
            cl[i] = [(a[0] * a[2] + b[0] * b[2]) / w, (a[1] * a[2] + b[1] * b[2]) / w, w]
            cl.pop(j)
            merged = True
    return [c for c in cl if c[2] >= minpts]


def _detect_objects(frame, cams=("front", "wrist"), minpts=6, band=None):
    return _cluster(_scene_points(frame, cams, band), minpts)


TALL_ZMIN = 0.07
TALL_ZMAX = 0.16


def _scene_points(frame, cams=("front", "wrist"), band=None):
    """Object top-face points with tall static structures (pillars/occluders) removed.
    band: None (default 3.5-6.5 cm object-top band) or [zlo, zhi, bx, by] for objects of another height, with an
    optional button centre (bx, by) whose 4 cm surroundings are excluded."""
    zlo, zhi = OBJ_ZMIN, OBJ_ZMAX
    if band:
        zlo, zhi = float(band[0]), float(band[1])
    p = _top_points(frame, cams, zlo, zhi)
    if band and len(band) >= 4 and band[2] is not None and len(p):
        p = p[np.hypot(p[:, 0] - float(band[2]), p[:, 1] - float(band[3])) > 0.04]
    if len(p) == 0:
        return p
    tall = _top_points(frame, cams, max(TALL_ZMIN, zhi + 0.005), max(TALL_ZMAX, zhi + 0.1), tcp_excl=False)
    tcp = getattr(frame, "tcp", None)
    if len(tall) and tcp is not None:
        d = np.hypot(tall[:, 0] - float(tcp[0]), tall[:, 1] - float(tcp[1]))
        tall = tall[d > 0.07]
    if len(tall):
        # occupancy grid of tall structure footprints (8 mm cells, dilated by one cell)
        g = 0.008
        ti = np.floor((tall[:, 0] - WS_X[0]) / g).astype(int)
        tj = np.floor((tall[:, 1] - WS_Y[0]) / g).astype(int)
        H = int((WS_X[1] - WS_X[0]) / g) + 3
        W = int((WS_Y[1] - WS_Y[0]) / g) + 3
        occ = np.zeros((H, W), bool)
        occ[np.clip(ti, 0, H - 1), np.clip(tj, 0, W - 1)] = True
        dil = occ.copy()
        dil[1:, :] |= occ[:-1, :]
        dil[:-1, :] |= occ[1:, :]
        d2 = dil.copy()
        d2[:, 1:] |= dil[:, :-1]
        d2[:, :-1] |= dil[:, 1:]
        pi = np.clip(np.floor((p[:, 0] - WS_X[0]) / g).astype(int), 0, H - 1)
        pj = np.clip(np.floor((p[:, 1] - WS_Y[0]) / g).astype(int), 0, W - 1)
        p = p[~d2[pi, pj]]
    return p


def _track_step(tracks, p, gap=1, radius=0.03, minpts=4):
    """One k-means style update of all tracks [x, y, vx, vy, miss] from points p (nearest-track assignment)."""
    if len(tracks) == 0:
        return tracks
    pred = np.array([[t[0] + t[2] * gap, t[1] + t[3] * gap] for t in tracks], float)
    cen = pred.copy()
    found = np.zeros(len(tracks), bool)
    if len(p):
        xy = p[:, :2]
        for it in range(3):
            d = np.hypot(xy[:, None, 0] - cen[None, :, 0], xy[:, None, 1] - cen[None, :, 1])
            a = np.argmin(d, 1)
            dm = d[np.arange(len(xy)), a]
            for k in range(len(tracks)):
                s = (a == k) & (dm < radius)
                if s.sum() >= minpts:
                    cen[k] = xy[s].mean(0)
                    found[k] = True
                else:
                    cen[k] = pred[k]
                    found[k] = False
    out = []
    for k, t in enumerate(tracks):
        if found[k]:
            vx = (cen[k][0] - t[0]) / gap
            vy = (cen[k][1] - t[1]) / gap
            out.append([float(cen[k][0]), float(cen[k][1]), 0.5 * t[2] + 0.5 * vx, 0.5 * t[3] + 0.5 * vy, 0])
        else:
            out.append([float(pred[k][0]), float(pred[k][1]), 0.8 * t[2], 0.8 * t[3], t[4] + 1])
    return out


def _detect_button(frame, cams=("wrist", "front")):
    """Button housing top face (~3.4 cm high box, away from object tops); returns its extent centre [x, y] or None.
    The press point (grey cap) lies BUTTON_DX from this centre (see policy)."""
    band = _top_points(frame, cams, 0.0305, 0.0368)
    if len(band) == 0:
        return None
    tops = _top_points(frame, cams)
    if len(tops):
        tops = tops[::max(1, len(tops) // 600)]
        keep = np.ones(len(band), bool)
        for k in range(0, len(tops), 150):
            t = tops[k:k + 150]
            d = np.hypot(band[:, None, 0] - t[None, :, 0], band[:, None, 1] - t[None, :, 1])
            keep &= d.min(1) > 0.025
        band = band[keep]
    cl = _cluster(band, 8)
    if not cl:
        return None
    best = max(cl, key=lambda c: c[2])
    d = np.hypot(band[:, 0] - best[0], band[:, 1] - best[1])
    s = band[d < 0.03]
    if len(s) < 8:
        return None
    lo = np.percentile(s[:, :2], 5, axis=0)
    hi = np.percentile(s[:, :2], 95, axis=0)
    return [float((lo[0] + hi[0]) / 2), float((lo[1] + hi[1]) / 2)]

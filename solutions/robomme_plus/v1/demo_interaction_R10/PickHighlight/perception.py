"""Perception for PickHighlight (RoboMME-Plus): depth-based cube/button/highlight detection
from the static front camera and the wrist camera, fused in world coordinates. Colour-free for
cubes (cube colours and table textures vary); highlights are raised white discs (~z 0.011 m)."""

CUBE_ZLO = 0.036      # cube top band (cube tops ~0.040 m, button disc top ~0.033 m)
CUBE_ZHI = 0.058
BTN_ZLO = 0.026
BTN_ZHI = 0.0355
DISC_ZLO = 0.006      # highlight discs ~0.011-0.012 m; button base ~0.015-0.016 m; table ~0
DISC_ZHI = 0.0145
TABLE_X = (-0.47, 0.20)
TABLE_Y = (-0.36, 0.36)
CELL = 0.005
GATE = 0.032
HL_RIN = 0.024
HL_ROUT = 0.050


def _fget(f, name):
    return getattr(f, name, None)


def _world_points(depth, K, E):
    """HxWx3 world points (z=nan where depth unknown)."""
    K = np.asarray(K, dtype=np.float64)
    E = np.asarray(E, dtype=np.float64)
    H, W = depth.shape
    z = depth.astype(np.float64) / 1000.0
    v, u = np.mgrid[0:H, 0:W].astype(np.float64)
    pc = np.stack([(u - K[0][2]) / K[0][0] * z, (v - K[1][2]) / K[1][1] * z, z], -1)
    pw = (pc - E[:, 3]) @ E[:, :3]
    pw[z <= 0] = np.nan
    return pw


def _cam_sets(rgb, depth, K, E, tcp=None, excl_r=0.0):
    """Return (cube_xy, button_xy, disc_xy) point sets from one camera image (rgb unused)."""
    if depth is None or rgb is None or K is None or E is None:
        e = np.zeros((0, 2))
        return e, e, e
    pw = _world_points(depth, K, E)
    x, y, z = pw[..., 0], pw[..., 1], pw[..., 2]
    ok = np.isfinite(z) & (x > TABLE_X[0]) & (x < TABLE_X[1]) & (y > TABLE_Y[0]) & (y < TABLE_Y[1])
    if tcp is not None and excl_r > 0:
        ok = ok & (np.hypot(x - tcp[0], y - tcp[1]) > excl_r)
    zz = np.where(ok, z, -1.0)
    cube = (zz > CUBE_ZLO) & (zz < CUBE_ZHI)
    btn = (zz > BTN_ZLO) & (zz < BTN_ZHI)
    # highlight discs are found geometrically (raised ~1.1 cm above the table), independent of
    # colour/lighting; cube side points fall inside the cube footprint, inside HL_RIN
    disc = (zz > DISC_ZLO) & (zz < DISC_ZHI)
    return pw[cube][:, :2], pw[btn][:, :2], pw[disc][:, :2]


def _frame_sets(f, use_front=True, use_wrist=True):
    """Fuse front+wrist point sets for one frame; excludes the gripper region when the TCP is low."""
    tcp = _fget(f, 'tcp')
    tcp = None if tcp is None else [float(v) for v in tcp]
    low = tcp is not None and tcp[2] < 0.13
    excl = GRIP_EXCL if low else 0.0
    out = [[], [], []]
    if use_front:
        s = _cam_sets(_fget(f, 'front_rgb'), _fget(f, 'front_depth'), _fget(f, 'front_K'),
                      _fget(f, 'front_extrinsic'), tcp, excl)
        for i in range(3):
            out[i].append(s[i])
    if use_wrist:
        s = _cam_sets(_fget(f, 'wrist_rgb'), _fget(f, 'wrist_depth'), _fget(f, 'wrist_K'),
                      _fget(f, 'wrist_extrinsic'), tcp, excl)
        for i in range(3):
            out[i].append(s[i])
    res = []
    for i in range(3):
        a = [p for p in out[i] if len(p)]
        res.append(np.concatenate(a, 0) if a else np.zeros((0, 2)))
    return res


def _grid_clusters(pts, min_pts=4, dilate=1):
    """Cluster xy points on a CELL grid (occupancy dilated by `dilate` cells, 8-connected).
    Returns list of (median centre, npts, points)."""
    if len(pts) == 0:
        return []
    W = int((TABLE_X[1] - TABLE_X[0]) / CELL) + 2
    Hh = int((TABLE_Y[1] - TABLE_Y[0]) / CELL) + 2
    gx = np.clip(np.floor((pts[:, 0] - TABLE_X[0]) / CELL).astype(int), 0, W - 1)
    gy = np.clip(np.floor((pts[:, 1] - TABLE_Y[0]) / CELL).astype(int), 0, Hh - 1)
    occ = np.zeros((W, Hh), dtype=bool)
    occ[gx, gy] = True
    mask = occ.copy()
    for _ in range(dilate):
        m = mask.copy()
        m[1:, :] |= mask[:-1, :]
        m[:-1, :] |= mask[1:, :]
        m[:, 1:] |= mask[:, :-1]
        m[:, :-1] |= mask[:, 1:]
        mask = m
    big = W * Hh + 10
    lab = np.where(mask, np.arange(1, W * Hh + 1).reshape(W, Hh), big)
    for _ in range(300):
        m = lab.copy()
        m[1:, :] = np.minimum(m[1:, :], lab[:-1, :])
        m[:-1, :] = np.minimum(m[:-1, :], lab[1:, :])
        m[:, 1:] = np.minimum(m[:, 1:], lab[:, :-1])
        m[:, :-1] = np.minimum(m[:, :-1], lab[:, 1:])
        m[1:, 1:] = np.minimum(m[1:, 1:], lab[:-1, :-1])
        m[:-1, :-1] = np.minimum(m[:-1, :-1], lab[1:, 1:])
        m[1:, :-1] = np.minimum(m[1:, :-1], lab[:-1, 1:])
        m[:-1, 1:] = np.minimum(m[:-1, 1:], lab[1:, :-1])
        m = np.where(mask, m, big)
        if np.array_equal(m, lab):
            break
        lab = m
    pl = lab[gx, gy]
    out = []
    for l in np.unique(pl):
        sel = pl == l
        if sel.sum() < min_pts:
            continue
        p = pts[sel]
        out.append((np.median(p, 0), int(sel.sum()), p))
    return out


def _split_cluster(p, n):
    """Split a merged blob into n cubes by k-means seeded along the principal axis."""
    q = p - p.mean(0)
    w, V = np.linalg.eigh(q.T @ q)
    proj = q @ V[:, -1]
    order = np.argsort(proj)
    c = np.zeros((n, 2))
    for k in range(n):
        seg = order[int(k * len(p) / n):int((k + 1) * len(p) / n)]
        c[k] = p[seg].mean(0)
    for _ in range(10):
        d = np.linalg.norm(p[:, None, :] - c[None], axis=2)
        a = d.argmin(1)
        for k in range(n):
            if (a == k).any():
                c[k] = p[a == k].mean(0)
    return c


def _detect_cubes_xy(pts, min_pts=6):
    """Cube centres from fused top-band points; blobs longer than one cube are split."""
    out = []
    for c, n, p in _grid_clusters(pts, min_pts):
        q = p - p.mean(0)
        w, V = np.linalg.eigh(q.T @ q)
        proj = q @ V[:, -1]
        ext = float(np.percentile(proj, 98) - np.percentile(proj, 2))
        k = 1 if ext < 0.068 else int(min(4, round(ext / 0.045)))
        if k <= 1:
            out.append([float(c[0]), float(c[1])])
        else:
            for r in _split_cluster(p, k):
                out.append([float(r[0]), float(r[1])])
    return out


def _detect_button_xy(bpts, cubes):
    """Button disc centre: points in the button height band away from every cube."""
    if len(bpts) == 0:
        return None
    keep = np.ones(len(bpts), dtype=bool)
    for c in cubes:
        keep &= np.hypot(bpts[:, 0] - c[0], bpts[:, 1] - c[1]) > 0.035
    p = bpts[keep]
    best = None
    for c, n, _p in _grid_clusters(p, 3):
        if best is None or n > best[1]:
            best = (c, n)
    if best is None:
        return None
    return [float(best[0][0]), float(best[0][1])]


def _ring_scores(dpts, cubes, button):
    """Per cube: number of highlight-disc points in an annulus around it, and angular coverage (of 12)."""
    sc = []
    if button is not None and len(dpts):
        dpts = dpts[np.hypot(dpts[:, 0] - button[0], dpts[:, 1] - button[1]) > 0.05]
    for c in cubes:
        if len(dpts) == 0:
            sc.append((0, 0))
            continue
        d = np.hypot(dpts[:, 0] - c[0], dpts[:, 1] - c[1])
        sel = (d > HL_RIN) & (d < HL_ROUT)
        n = int(sel.sum())
        cov = 0
        if n:
            ang = np.arctan2(dpts[sel, 1] - c[1], dpts[sel, 0] - c[0])
            b = np.floor((ang + math.pi) / (2 * math.pi) * 12).astype(int) % 12
            cov = len(set(b.tolist()))
        sc.append((n, cov))
    return sc

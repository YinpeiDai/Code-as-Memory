"""Perception helpers for SwingXtimes (RoboMME-Plus): RGB-D back-projection, colour cube, button and the two
(possibly moving) targets, plus the red 'visited' indicator of a target."""

CUBE_TOP_Z = 0.04
TGT_ZLO = 0.004
TGT_ZHI = 0.013
WS_XMIN = -0.45


def _world_points(depth, K, E):
    """Back-project an aligned depth image (int16 mm, optical axis) to world XYZ (H,W,3) and validity mask."""
    depth = np.asarray(depth)
    K = np.asarray(K, dtype=float)
    H, W = depth.shape
    v, u = np.mgrid[0:H, 0:W]
    z = depth.astype(float) / 1000.0
    x = (u + 0.5 - K[0][2]) / K[0][0] * z
    y = (v + 0.5 - K[1][2]) / K[1][1] * z
    c = np.stack([x, y, z], -1)
    E = np.asarray(E, dtype=float)
    R = E[:, :3]
    t = E[:, 3]
    w = (c - t) @ R
    return w, depth > 0


def _front_world(frame):
    return _world_points(frame.front_depth, frame.front_K, frame.front_extrinsic)


def _components(mask, min_pixels=3):
    """8-connected components of a boolean image; list of (rows, cols) arrays, largest first."""
    H, W = mask.shape
    seen = np.zeros(mask.shape, dtype=bool)
    pts = np.argwhere(mask)
    comps = []
    for r0, c0 in pts:
        if seen[r0, c0]:
            continue
        stack = [(int(r0), int(c0))]
        seen[r0, c0] = True
        rows, cols = [], []
        while stack:
            r, c = stack.pop()
            rows.append(r)
            cols.append(c)
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < H and 0 <= cc < W and mask[rr, cc] and not seen[rr, cc]:
                        seen[rr, cc] = True
                        stack.append((rr, cc))
        if len(rows) >= min_pixels:
            comps.append((np.array(rows), np.array(cols)))
    comps.sort(key=lambda rc: -len(rc[0]))
    return comps


def _color_mask(rgb, color):
    """Dominant-channel colour test; tolerant to dim / tinted lighting."""
    r = rgb[..., 0].astype(int)
    g = rgb[..., 1].astype(int)
    b = rgb[..., 2].astype(int)
    if color == 'red':
        return (r > 50) & (r > 2 * g + 15) & (r > 2 * b + 15)
    if color == 'green':
        return (g > 50) & (g > 2 * r + 15) & (g > 2 * b + 15)
    if color == 'blue':
        return (b > 50) & (b > 2 * r + 15) & (b > 2 * g + 15)
    return np.zeros(r.shape, dtype=bool)


def _red_mask(rgb):
    r = rgb[..., 0].astype(int)
    g = rgb[..., 1].astype(int)
    b = rgb[..., 2].astype(int)
    return (r > 70) & (r > 2 * g + 10) & (r > 2 * b + 10)


def _square_yaw(xy):
    """Yaw (rad, in [-pi/4, pi/4)) of a square from planar points via minimal bounding-square search."""
    if len(xy) < 4:
        return 0.0
    c = xy - xy.mean(0)
    best, best_a = None, 0.0
    for k in range(90):
        a = math.radians(k) - math.pi / 4
        ca, sa = math.cos(a), math.sin(a)
        p = c[:, 0] * ca + c[:, 1] * sa
        q = -c[:, 0] * sa + c[:, 1] * ca
        s = max(p.max() - p.min(), q.max() - q.min())
        if best is None or s < best - 1e-9:
            best, best_a = s, a
    return float(best_a)


def _find_cube(w, ok, rgb, color, region=None):
    """Top face of the goal-coloured cube: dict(xy, z, yaw, n) or None. region=(x,y,r) limits the search."""
    z = w[..., 2]
    m = ok & _color_mask(rgb, color) & (z > CUBE_TOP_Z - 0.012) & (z < CUBE_TOP_Z + 0.02)
    m &= (w[..., 0] > WS_XMIN) & (w[..., 0] < 0.35) & (np.abs(w[..., 1]) < 0.5)
    if region is not None:
        m &= np.hypot(w[..., 0] - region[0], w[..., 1] - region[1]) < region[2]
    comps = _components(m, 3)
    if not comps:
        return None
    rows, cols = comps[0]
    pts = w[rows, cols]
    xy = pts[:, :2]
    return {'xy': [float(v) for v in xy.mean(0)], 'z': float(np.median(pts[:, 2])),
            'yaw': _square_yaw(xy), 'n': int(len(rows))}


def _find_button(w, ok, rgb, region=None):
    """Button cap top: unsaturated pixels at cap height (~0.033 m). Returns [x, y] or None.
    region=(x,y,r) limits the search (used for the wrist-camera refinement)."""
    r = rgb[..., 0].astype(int)
    g = rgb[..., 1].astype(int)
    b = rgb[..., 2].astype(int)
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    sat = (mx - mn) / (mx + 1.0)
    z = w[..., 2]
    m = ok & (z > 0.029) & (z < 0.037) & (sat < 0.35)
    m &= (w[..., 0] > WS_XMIN) & (w[..., 0] < 0.35) & (np.abs(w[..., 1]) < 0.5)
    if region is not None:
        m &= np.hypot(w[..., 0] - region[0], w[..., 1] - region[1]) < region[2]
    comps = _components(m, 6)
    best = None
    for rows, cols in comps:
        p = w[rows, cols]
        ext = p[:, :2].max(0) - p[:, :2].min(0)
        if float(ext.min()) < 0.012:
            continue
        if best is None or len(rows) > best[1]:
            best = ([float(v) for v in p[:, :2].mean(0)], len(rows))
    return None if best is None else best[0]


def _target_mask(w, ok):
    z = w[..., 2]
    m = ok & (z > TGT_ZLO) & (z < TGT_ZHI)
    m &= (w[..., 0] > WS_XMIN) & (w[..., 0] < 0.35) & (np.abs(w[..., 1]) < 0.55)
    return m


def _find_targets(w, ok, rgb, exclude=None):
    """Flat target discs (z ~0.008). Returns list of dict(xy, n, red) sorted by size (largest first)."""
    m = _target_mask(w, ok)
    if exclude is not None:
        m &= np.hypot(w[..., 0] - exclude[0], w[..., 1] - exclude[1]) > 0.045
    red = _red_mask(rgb)
    out = []
    for rows, cols in _components(m, 20):
        p = w[rows, cols]
        ext = p[:, :2].max(0) - p[:, :2].min(0)
        if float(ext.min()) < 0.03 or float(ext.max()) > 0.12:
            continue
        out.append({'xy': [float(v) for v in p[:, :2].mean(0)], 'n': int(len(rows)),
                    'red': float(red[rows, cols].mean())})
    return out


def _disc_center(q, prev, radius=0.041):
    """Centre of a (possibly partly occluded) disc of known radius from its visible points q (N,2): the
    candidate nearest to `prev` that contains >=97% of the points. Full views reduce to ~the centroid."""
    mean = q.mean(0)
    if len(q) >= 170:
        return mean
    offs = np.arange(-0.03, 0.0301, 0.003)
    gx, gy = np.meshgrid(offs, offs)
    cand = np.stack([mean[0] + gx.ravel(), mean[1] + gy.ravel()], -1)
    d = np.hypot(q[None, :, 0] - cand[:, None, 0], q[None, :, 1] - cand[:, None, 1])
    frac = (d < radius).mean(1)
    feas = frac >= 0.97
    if not feas.any():
        return mean
    cf = cand[feas]
    k = int(np.argmin(np.hypot(cf[:, 0] - prev[0], cf[:, 1] - prev[1])))
    return cf[k]


def _track_targets(w, ok, rgb, centers, exclude=None):
    """Update known target centres (list of [x,y]) from one front frame. Each band pixel within 0.075 m of a
    centre is assigned to the nearest centre. Returns list of dict(xy, n, red, moved)."""
    m = _target_mask(w, ok)
    if exclude is not None:
        m &= np.hypot(w[..., 0] - exclude[0], w[..., 1] - exclude[1]) > 0.045
    pts = w[m]
    redp = _red_mask(rgb)[m]
    res = []
    if len(centers) == 0:
        return res
    C = np.asarray(centers, dtype=float)
    if len(pts):
        d = np.hypot(pts[:, None, 0] - C[None, :, 0], pts[:, None, 1] - C[None, :, 1])
        nearest = np.argmin(d, axis=1)
        dmin = d[np.arange(len(pts)), nearest]
    for k in range(len(C)):
        c = C[k]
        if len(pts):
            sel = (nearest == k) & (dmin < 0.075)
        else:
            sel = np.zeros(0, dtype=bool)
        n = int(sel.sum())
        if n < 12:
            res.append({'xy': [float(c[0]), float(c[1])], 'n': n, 'red': 0.0, 'moved': False})
            continue
        q = pts[sel][:, :2]
        new = _disc_center(q, c)
        shift = float(np.hypot(*(new - c)))
        res.append({'xy': [float(new[0]), float(new[1])], 'n': n, 'red': float(redp[sel].mean()),
                    'moved': bool(shift > 0.01)})
    return res


def _reacquire(w, ok, rgb, centers, res, exclude=None, reach=0.3):
    """For tracks with too few pixels, search the whole view for an unclaimed target disc nearest to the lost
    centre (within 0.3 m and >0.12 m from the other tracks). Updates res in place; returns res."""
    lost = [k for k in range(len(res)) if res[k]['n'] < 12]
    if not lost:
        return res
    cands = _find_targets(w, ok, rgb, exclude)
    for k in lost:
        best = None
        for c in cands:
            far = True
            for j in range(len(res)):
                if j != k and math.hypot(c['xy'][0] - res[j]['xy'][0], c['xy'][1] - res[j]['xy'][1]) < 0.12:
                    far = False
            if not far or c['n'] < 60:
                continue
            dd = math.hypot(c['xy'][0] - centers[k][0], c['xy'][1] - centers[k][1])
            if dd < reach and (best is None or dd < best[0]):
                best = (dd, c)
        if best is not None:
            c = best[1]
            res[k] = {'xy': c['xy'], 'n': c['n'], 'red': c['red'], 'moved': bool(best[0] > 0.01)}
    return res


def _parse_goal(goal):
    """Colour, number of swings and which side is visited first, from the goal sentence."""
    g = (goal or '').lower().replace('-', ' ')
    color = 'red'
    best = None
    for c in ('red', 'green', 'blue'):
        i = g.find(c + ' cube')
        if i < 0:
            i = g.find(c)
        if i >= 0 and (best is None or i < best):
            best, color = i, c
    il = g.find('left')
    ir = g.find('right')
    if il >= 0 and (ir < 0 or il < ir):
        first = 'left'
    else:
        first = 'right'
    words = {'one': 1, 'once': 1, 'two': 2, 'twice': 2, 'three': 3, 'thrice': 3, 'four': 4, 'five': 5,
             'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10}
    count = None
    toks = g.replace(',', ' ').replace('.', ' ').split()
    for j, tok in enumerate(toks):
        nxt = toks[j + 1] if j + 1 < len(toks) else ''
        val = None
        if tok in ('once', 'twice', 'thrice'):
            val = words[tok]
        elif nxt in ('times', 'time'):
            if tok in words:
                val = words[tok]
            elif tok.isdigit():
                val = int(tok)
        elif tok.endswith('x') and tok[:-1].isdigit():
            val = int(tok[:-1])
        if val is not None:
            count = val
    if count is None:
        i = g.find('repeat')
        if i >= 0:
            for tok in g[i:].replace(',', ' ').split()[:14]:
                if tok in words:
                    count = words[tok]
                    break
                if tok.isdigit():
                    count = int(tok)
                    break
    if count is None:
        count = 1
    return {'color': color, 'count': max(1, min(int(count), 10)), 'first': first}

"""Perception helpers for SwingXtimes: RGB-D back-projection, geometric+chromatic cube detection,
flat target disks (moving in RoboMME-Plus), activation (red) state and the button."""

TABLE_X = (-0.45, 0.3)
TABLE_Y = 0.45
CUBE_TOP_MIN = 0.036      # cube top face is ~0.040 m, button cap ~0.033 m
DISK_Z = (0.004, 0.0125)  # target disk top ~0.008 m (white) / ~0.0093 m (activated red overlay)
DISK_R = 0.04             # disk radius (m) measured from full front-view blobs
RED_Z = 0.0087            # median disk height above which the red activation overlay is present


def _world_points(depth, K, E):
    """Back-project an aligned depth image (int16 mm, optical axis) to world XYZ (H,W,3) and validity mask."""
    H, W = depth.shape
    v, u = np.mgrid[0:H, 0:W]
    z = depth.astype(float) / 1000.0
    K = np.asarray(K, dtype=float)
    x = (u + 0.5 - K[0][2]) / K[0][0] * z
    y = (v + 0.5 - K[1][2]) / K[1][1] * z
    c = np.stack([x, y, z], -1)
    E = np.asarray(E, dtype=float)
    R = E[:, :3]
    t = E[:, 3]
    w = (c - t) @ R
    return w, depth > 0


def _cam_points(frame, cam):
    return _world_points(np.asarray(getattr(frame, cam + '_depth')), getattr(frame, cam + '_K'),
                         getattr(frame, cam + '_extrinsic'))


def _in_table(w):
    return (w[..., 0] > TABLE_X[0]) & (w[..., 0] < TABLE_X[1]) & (np.abs(w[..., 1]) < TABLE_Y)


def _components(mask, min_pixels=3):
    """4-connected components of a boolean image; list of (rows, cols) arrays, largest first."""
    H, W = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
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
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                rr, cc = r + dr, c + dc
                if 0 <= rr < H and 0 <= cc < W and mask[rr, cc] and not seen[rr, cc]:
                    seen[rr, cc] = True
                    stack.append((rr, cc))
        if len(rows) >= min_pixels:
            comps.append((np.array(rows), np.array(cols)))
    comps.sort(key=lambda rc: -len(rc[0]))
    return comps


def _chroma(rgb_mean):
    r, g, b = [float(v) for v in rgb_mean]
    if r > 1.6 * max(g, b) + 8:
        return 'red'
    if g > 1.4 * max(r, b) + 8:
        return 'green'
    if b > 1.4 * max(r, g) + 8:
        return 'blue'
    return 'other'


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


def _cubes(frame, cam, region=None):
    """All cube top faces seen by one camera: list of dict(xy, yaw, n, color, z)."""
    w, ok = _cam_points(frame, cam)
    z = w[..., 2]
    m = ok & _in_table(w) & (z > 0.028) & (z < 0.06)
    if region is not None:
        m &= np.hypot(w[..., 0] - region[0], w[..., 1] - region[1]) < region[2]
    rgb = np.asarray(getattr(frame, cam + '_rgb'))
    out = []
    for rows, cols in _components(m, 4):
        pts = w[rows, cols]
        zmax = float(pts[:, 2].max())
        if zmax < CUBE_TOP_MIN or zmax > 0.056:
            continue
        top = pts[:, 2] > zmax - 0.004
        col = _chroma(rgb[rows, cols][top].astype(float).mean(0))
        xy = pts[top][:, :2]
        out.append({'xy': [float(v) for v in xy.mean(0)], 'yaw': _square_yaw(xy), 'n': int(top.sum()),
                    'color': col, 'z': zmax})
    return out


def _find_cube(frame, color, region=None, cams=('wrist', 'front')):
    """Goal-coloured cube top face: dict(xy, yaw, n, cam) from the first camera that sees it, else None."""
    for cam in cams:
        cs = [c for c in _cubes(frame, cam, region) if c['color'] == color and c['n'] >= 6]
        if cs:
            c = max(cs, key=lambda d: d['n'])
            c['cam'] = cam
            return c
    return None


def _disk_blobs(frame, cam):
    """Flat target disks seen by one camera: list of dict(xy, n, z) (z = median top height)."""
    w, ok = _cam_points(frame, cam)
    z = w[..., 2]
    m = ok & _in_table(w) & (z > DISK_Z[0]) & (z < DISK_Z[1])
    out = []
    for rows, cols in _components(m, 25):
        pts = w[rows, cols]
        out.append({'xy': [float(v) for v in pts[:, :2].mean(0)], 'n': int(len(rows)),
                    'z': float(np.median(pts[:, 2]))})
    return out


def _button(frame, cam):
    """Button cap centre (grey raised part at ~0.033 m on a ~0.015 m base) or None."""
    w, ok = _cam_points(frame, cam)
    z = w[..., 2]
    m = ok & _in_table(w) & (z > 0.028) & (z < 0.06)
    best = None
    for rows, cols in _components(m, 8):
        pts = w[rows, cols]
        zmax = float(pts[:, 2].max())
        if zmax < 0.028 or zmax >= CUBE_TOP_MIN:
            continue
        top = pts[:, 2] > zmax - 0.004
        if best is None or top.sum() > best[1]:
            best = ([float(v) for v in pts[top][:, :2].mean(0)], int(top.sum()))
    return None if best is None else best[0]


def _scan_scene(frame, color):
    """Cube, the two targets (sorted by y: right=-y first) and button, preferring the wrist camera when it
    sees the table from the high home pose, else the front camera."""
    cube = _find_cube(frame, color)
    disks = []
    for cam in ('wrist', 'front'):
        ds = [d for d in _disk_blobs(frame, cam) if d['n'] >= 60]
        if len(ds) >= 2:
            disks = sorted(ds, key=lambda d: -d['n'])[:2]
            break
        if not disks and ds:
            disks = ds
    disks = sorted(disks, key=lambda d: d['xy'][1])
    button = _button(frame, 'wrist')
    if button is None:
        button = _button(frame, 'front')
    return {'cube': cube, 'targets': [d['xy'] for d in disks], 'button': button}


def _band_points(frame, cam):
    """World xy and z of pixels in the disk-height band (for tracking)."""
    w, ok = _cam_points(frame, cam)
    z = w[..., 2]
    m = ok & _in_table(w) & (z > DISK_Z[0]) & (z < DISK_Z[1])
    p = w[m]
    return p


def _track_disk(frame, est, win=0.05):
    """Mean-shift a disk estimate on front+wrist band points. Returns (xy, n_front, n_wrist, red_flag)."""
    pf = _band_points(frame, 'front')
    pw = _band_points(frame, 'wrist')
    c = np.asarray(est, dtype=float)
    nf = nw = 0
    for it in range(4):
        sf = pf[np.hypot(pf[:, 0] - c[0], pf[:, 1] - c[1]) < (win if it == 0 else DISK_R + 0.005)]
        sw = pw[np.hypot(pw[:, 0] - c[0], pw[:, 1] - c[1]) < (win if it == 0 else DISK_R + 0.005)]
        nf, nw = len(sf), len(sw)
        if nf >= 120:
            new = sf[:, :2].mean(0)
        elif nw >= 150:
            new = sw[:, :2].mean(0)
        elif nf >= 8:
            new = sf[:, :2].mean(0)
        else:
            break
        if float(np.hypot(*(new - c))) < 0.001:
            c = new
            break
        c = new
    red = bool(nf >= 25 and float(np.median(sf[:, 2])) > RED_Z)
    return [float(c[0]), float(c[1])], int(nf), int(nw), red


def _parse_goal(goal):
    """Colour, number of swings and the first side ('right' or 'left') from the goal sentence."""
    g = (goal or '').lower().replace('-', ' ')
    color = 'red'
    best = None
    for c in ('red', 'green', 'blue'):
        i = g.find(c + ' cube')
        if i < 0:
            i = g.find(c)
        if i >= 0 and (best is None or i < best):
            best, color = i, c
    words = {'one': 1, 'once': 1, 'two': 2, 'twice': 2, 'three': 3, 'thrice': 3, 'four': 4, 'five': 5,
             'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10}
    toks = g.replace(',', ' ').replace('.', ' ').split()
    count = None
    for k, tok in enumerate(toks):
        if tok in ('times', 'time') and k > 0:
            p = toks[k - 1]
            if p in words:
                count = words[p]
            elif p.isdigit():
                count = int(p)
        elif tok in ('once', 'twice', 'thrice') and count is None:
            count = words[tok]
        if count is not None:
            break
    if count is None:
        i = g.find('repeat')
        for tok in (toks if i < 0 else g[i:].split())[:40]:
            if tok in words:
                count = words[tok]
                break
            if tok.isdigit():
                count = int(tok)
                break
    if count is None:
        count = 1
    ir = g.find('right side target')
    il = g.find('left side target')
    if ir < 0:
        ir = g.find('right')
    if il < 0:
        il = g.find('left')
    first = 'right'
    if il >= 0 and (ir < 0 or il < ir):
        first = 'left'
    return {'color': color, 'count': max(1, min(count, 10)), 'first': first}

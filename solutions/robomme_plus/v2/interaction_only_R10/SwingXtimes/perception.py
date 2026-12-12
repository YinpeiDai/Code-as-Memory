"""Perception helpers for SwingXtimes: RGB-D back-projection, colour cube, targets and button."""

CUBE_TOP_Z = 0.04


def _world_points(depth, K, E):
    """Back-project an aligned depth image (int16 mm, optical axis) to world XYZ (H,W,3) and validity mask."""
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


def _color_mask(rgb, color):
    r = rgb[..., 0].astype(int)
    g = rgb[..., 1].astype(int)
    b = rgb[..., 2].astype(int)
    if color == 'red':
        return (r > 90) & (g < 50) & (b < 50) & (r > 3 * (g + 5))
    if color == 'green':
        return (g > 90) & (r < 60) & (b < 60) & (g > 3 * (r + 5))
    if color == 'blue':
        return (b > 90) & (r < 60) & (g < 60) & (b > 3 * (r + 5))
    return np.zeros(r.shape, dtype=bool)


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


HUES = {'red': 0.0, 'orange': 30.0, 'yellow': 60.0, 'green': 120.0, 'cyan': 180.0, 'blue': 240.0,
        'purple': 280.0, 'pink': 320.0}


def _hue_mask(rgb, color, tol=25.0, min_sat=0.35):
    """Saturated pixels whose hue is within tol degrees of the colour's hue (tolerant to tinted lighting)."""
    if color not in HUES:
        return np.zeros(rgb.shape[:2], dtype=bool)
    c = rgb.astype(float)
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    mx = c.max(-1)
    mn = c.min(-1)
    sat = (mx - mn) / (mx + 1e-6)
    hue = np.degrees(np.arctan2(math.sqrt(3.0) * (g - b), 2 * r - g - b)) % 360.0
    dh = np.abs((hue - HUES[color] + 180.0) % 360.0 - 180.0)
    return (sat > min_sat) & (mx > 40) & (dh < tol)


def _find_cube(w, ok, rgb, color, region=None):
    """Top face of the goal-coloured cube: dict(xy, yaw, n) or None. region=(x,y,r) limits the search.
    Colour = strict RGB rule OR hue rule (the hue rule only on the cube-top band above the button cap)."""
    z = w[..., 2]
    band = (z > CUBE_TOP_Z - 0.012) & (z < CUBE_TOP_Z + 0.02)
    hband = (z > 0.036) & (z < CUBE_TOP_Z + 0.015)
    m = ok & ((_color_mask(rgb, color) & band) | (_hue_mask(rgb, color) & hband))
    m &= (w[..., 0] > -0.45) & (w[..., 0] < 0.3) & (np.abs(w[..., 1]) < 0.45)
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


def _find_fixtures(w, ok, rgb):
    """Grey/white flat targets and the button. Returns dict(targets=[[x,y],...], button=[x,y] or None)."""
    r = rgb[..., 0].astype(int)
    g = rgb[..., 1].astype(int)
    b = rgb[..., 2].astype(int)
    z = w[..., 2]
    grey = (np.abs(r - g) < 14) & (np.abs(g - b) < 14) & (r > 85)
    # activated targets turn red/white; include saturated red at target height
    redring = (r > 150) & (g < 80) & (b < 80) & (z < 0.02)
    m = ok & (grey | redring) & (z > 0.003) & (z < 0.05)
    m &= (w[..., 0] > -0.45) & (w[..., 0] < 0.3) & (np.abs(w[..., 1]) < 0.45)
    comps = _components(m, 6)
    blobs = []
    for rows, cols in comps:
        pts = w[rows, cols]
        blobs.append({'xy': pts[:, :2].mean(0), 'zmax': float(np.percentile(pts[:, 2], 95)),
                      'n': len(rows), 'pts': pts})
    # merge blobs closer than 4 cm (occlusion splits)
    merged = []
    for bl in blobs:
        for mg in merged:
            if np.hypot(*(mg['xy'] - bl['xy'])) < 0.04:
                allp = np.concatenate([mg['pts'], bl['pts']])
                mg['pts'] = allp
                mg['xy'] = allp[:, :2].mean(0)
                mg['zmax'] = max(mg['zmax'], bl['zmax'])
                mg['n'] += bl['n']
                break
        else:
            merged.append(dict(bl))
    buttons = [m_ for m_ in merged if m_['zmax'] > 0.022 and m_['n'] >= 10]
    flats = [m_ for m_ in merged if m_['zmax'] <= 0.022 and m_['n'] >= 10]
    button = None
    if buttons:
        bt = max(buttons, key=lambda d: d['n'])
        # the button cap (raised part) gives the press point
        p = bt['pts']
        top = p[p[:, 2] > bt['zmax'] - 0.006]
        button = [float(v) for v in (top[:, :2].mean(0) if len(top) >= 3 else bt['xy'])]
    flats.sort(key=lambda d: -d['n'])
    targets = [[float(v) for v in d['xy']] for d in flats[:2]]
    return {'targets': targets, 'button': button,
            'blobs': [[round(float(d['xy'][0]), 3), round(float(d['xy'][1]), 3), round(d['zmax'], 3), d['n']] for d in merged]}


def _parse_goal(goal):
    """Colour, repetition count and side order (first, second) from the goal sentence.
    e.g. 'move it to the left-side target and then to the right-side target, repeating ... four times'."""
    g = (goal or '').lower().replace('-', ' ')
    colors = ('red', 'green', 'blue', 'yellow', 'purple', 'orange', 'white', 'black', 'pink', 'cyan')
    color = 'red'
    best = None
    for c in colors:
        i = g.find(c + ' cube')
        if i < 0:
            i = g.find(c)
        if i >= 0 and (best is None or i < best):
            best, color = i, c
    # side order: first side word mentioned after 'move'/'target' context
    order = ['right', 'left']
    il, ir = g.find('left'), g.find('right')
    if il >= 0 and (ir < 0 or il < ir):
        order = ['left', 'right']
    words = {'one': 1, 'once': 1, 'two': 2, 'twice': 2, 'three': 3, 'thrice': 3, 'four': 4, 'five': 5,
             'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10, 'eleven': 11, 'twelve': 12}
    count = None
    toks = g.replace(',', ' ').replace('.', ' ').split()
    i0 = 0
    for k, tok in enumerate(toks):
        if tok.startswith('repeat'):
            i0 = k
            break
    for tok in toks[i0:] + toks[:i0]:
        if tok in words:
            count = words[tok]
            break
        if tok.isdigit():
            count = int(tok)
            break
        if tok.endswith('x') and tok[:-1].isdigit():
            count = int(tok[:-1])
            break
    if count is None:
        count = 1
    return {'color': color, 'count': max(1, min(count, 15)), 'order': order}


def _ws_mask(w, ok):
    return ok & (w[..., 0] > -0.45) & (w[..., 0] < 0.3) & (np.abs(w[..., 1]) < 0.45)


def _flat_targets(w, ok, min_n=25):
    """Target discs by height only (top ~8 mm above table, no colour): list of dict(xy, n), largest first.
    Blobs with taller points (>13 mm) within 2.5 cm (cube sides, button base) are rejected."""
    z = w[..., 2]
    base = _ws_mask(w, ok)
    m = base & (z > 0.004) & (z < 0.013)
    tall = base & (z > 0.013) & (z < 0.08)
    txy = w[tall][:, :2] if np.any(tall) else np.zeros((0, 2))
    out = []
    for rows, cols in _components(m, min_n):
        pts = w[rows, cols]
        c = pts[:, :2].mean(0)
        ext = float(np.max(np.hypot(pts[:, 0] - c[0], pts[:, 1] - c[1])))
        if ext > 0.06:
            continue
        if len(txy) and int(np.sum(np.hypot(txy[:, 0] - c[0], txy[:, 1] - c[1]) < 0.025)) > 5:
            continue
        out.append({'xy': [float(c[0]), float(c[1])], 'n': int(len(rows))})
    return out


def _button_geo(w, ok):
    """Button by height: cluster with points 13-36 mm high and no cube-top points (>36 mm) nearby.
    Returns press xy (mean of cap points above 27 mm) or None."""
    z = w[..., 2]
    base = _ws_mask(w, ok)
    m = base & (z > 0.013) & (z < 0.036)
    hi = base & (z >= 0.036) & (z < 0.08)
    hxy = w[hi][:, :2] if np.any(hi) else np.zeros((0, 2))
    best = None
    for rows, cols in _components(m, 30):
        pts = w[rows, cols]
        c = pts[:, :2].mean(0)
        if len(hxy) and int(np.sum(np.hypot(hxy[:, 0] - c[0], hxy[:, 1] - c[1]) < 0.03)) > 5:
            continue
        cap = pts[pts[:, 2] > 0.027]
        p = cap[:, :2].mean(0) if len(cap) >= 5 else c
        if best is None or len(rows) > best[1]:
            best = ([float(p[0]), float(p[1])], int(len(rows)))
    return None if best is None else best[0]


def _detect_fixtures(frame, cams=('front', 'wrist')):
    """Height-based targets and button from the listed cameras. dict(targets=[...], button=xy|None)."""
    targets = []
    button = None
    for cam in cams:
        w, ok = _world_points(getattr(frame, cam + '_depth'), getattr(frame, cam + '_K'),
                              getattr(frame, cam + '_extrinsic'))
        for t in _flat_targets(w, ok):
            t['cam'] = cam
            targets.append(t)
        if button is None and cam == 'front':
            button = _button_geo(w, ok)
    return {'targets': targets, 'button': button}


def _side_pick(targets, side):
    """Among >=2 big target blobs, the one on the given side (right = min y, left = max y)."""
    big = [t for t in targets if t['n'] >= 60]
    if len(big) < 2:
        return None
    big.sort(key=lambda t: t['xy'][1])
    return big[0] if side == 'right' else big[-1]


def _track_target(frame, est, radius=0.12, cams=('front', 'wrist'), side=None):
    """Current xy of the target nearest to est (within radius), preferring the front camera. If none is near
    and side is given, falls back to the side-extreme blob of the front view (targets keep their side)."""
    best = None
    if side is not None:
        w, ok = _world_points(frame.front_depth, frame.front_K, frame.front_extrinsic)
        allt = _flat_targets(w, ok, 20)
        for t in allt:
            d = math.hypot(t['xy'][0] - est[0], t['xy'][1] - est[1])
            if d < radius and t['n'] >= 20 and (best is None or d < best[0]):
                best = (d, t['xy'], t['n'], 'front')
        if best is not None and best[2] >= 60:
            return {'xy': best[1], 'n': best[2], 'cam': 'front'}
        if best is None:
            sp = _side_pick(allt, side)
            if sp is not None:
                return {'xy': sp['xy'], 'n': sp['n'], 'cam': 'front-side'}
        cams = tuple(c for c in cams if c != 'front')
    for cam in cams:
        w, ok = _world_points(getattr(frame, cam + '_depth'), getattr(frame, cam + '_K'),
                              getattr(frame, cam + '_extrinsic'))
        for t in _flat_targets(w, ok, 20 if cam == 'front' else 60):
            d = math.hypot(t['xy'][0] - est[0], t['xy'][1] - est[1])
            if d < radius and (best is None or d < best[0]):
                best = (d, t['xy'], t['n'], cam)
        if best is not None and best[2] >= 60:
            break
    return None if best is None else {'xy': best[1], 'n': best[2], 'cam': best[3]}

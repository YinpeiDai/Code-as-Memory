"""Perception helpers for SwingXtimes (RoboMME-Plus): RGB-D back-projection, depth-first geometric detection of
the goal cube, the two flat targets (rim circle fit, red-activation flag) and the button; goal parsing."""

CUBE_TOP_Z = 0.04
DISC_R = 0.0385          # fitted top-rim radius of a target disc (m), measured on all three demos
DISC_ZLO = 0.0035        # target disc top surface is at z~0.007
DISC_ZHI = 0.0115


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


def _components(mask, min_pixels=3):
    """4-connected components of a boolean image; list of (rows, cols) arrays, largest first."""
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
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                rr, cc = r + dr, c + dc
                if 0 <= rr < H and 0 <= cc < W and mask[rr, cc] and not seen[rr, cc]:
                    seen[rr, cc] = True
                    stack.append((rr, cc))
        if len(rows) >= min_pixels:
            comps.append((np.array(rows), np.array(cols)))
    comps.sort(key=lambda rc: -len(rc[0]))
    return comps


def _workspace_mask(w):
    return (w[..., 0] > -0.5) & (w[..., 0] < 0.3) & (np.abs(w[..., 1]) < 0.5)


def _neighbour_of(T):
    nb = np.zeros(T.shape, dtype=bool)
    nb[1:, :] |= T[:-1, :]
    nb[:-1, :] |= T[1:, :]
    nb[:, 1:] |= T[:, :-1]
    nb[:, :-1] |= T[:, 1:]
    return nb


def _fit_circle_fixed(q, c0, r):
    """Gauss-Newton fit of a circle with known radius r to rim points q (N,2) from start c0."""
    c = np.array(c0, dtype=float)
    for _ in range(12):
        d = q - c
        dist = np.sqrt((d ** 2).sum(1)) + 1e-9
        res = dist - r
        J = -d / dist[:, None]
        step = np.linalg.lstsq(J, -res, rcond=None)[0]
        c = c + step
        if float(np.hypot(step[0], step[1])) < 1e-5:
            break
    return c


def _red_fraction(c):
    """Fraction of pixels (N,3 int) that are the saturated red of an activated target ring.
    Ring pixels measure r~140-170, g,b<10; coloured lights tint white to pink/yellow (g,b stay high)."""
    if len(c) == 0:
        return 0.0
    r, g, b = c[:, 0], c[:, 1], c[:, 2]
    return float(((r > 80) & (r > 2 * g + 40) & (r > 2 * b + 40)).mean())


def _discs_cam(depth, K, E, rgb):
    """Target discs seen by one camera: list of dict(xy, red, rim, n). Uses only depth for segmentation
    (disc top z in [3.5, 11.5] mm) and a fixed-radius fit to rim pixels that border bare table, so partial
    occlusion by the arm/cube does not bias the centre."""
    if depth is None:
        return []
    w, ok = _world_points(depth, K, E)
    z = w[..., 2]
    m = ok & (z > DISC_ZLO) & (z < DISC_ZHI) & _workspace_mask(w)
    T = ok & (z < 0.002) & (z > -0.004)
    nb = _neighbour_of(T)
    rgb = np.asarray(rgb).astype(int)
    out = []
    for rows, cols in _components(m, 40):
        p = w[rows, cols][:, :2]
        ext = p.max(0) - p.min(0)
        if float(ext.min()) < 0.02 or float(ext.max()) > 0.1:
            continue
        rim = nb[rows, cols]
        q = p[rim]
        cen = p.mean(0)
        if len(q) >= 8:
            c = _fit_circle_fixed(q, cen, DISC_R)
            rr = np.sqrt(((q - c) ** 2).sum(1))
            fit_err = float(np.median(np.abs(rr - DISC_R)))
            if float(np.hypot(*(c - cen))) > 0.05 or fit_err > 0.008:
                c = cen
        else:
            c = cen
        # all disc pixels must lie inside the fitted circle (rejects fixtures that are not targets)
        inside = float((np.sqrt(((p - c) ** 2).sum(1)) < DISC_R + 0.008).mean())
        if inside < 0.85:
            continue
        out.append({'xy': [float(c[0]), float(c[1])], 'red': _red_fraction(rgb[rows, cols]),
                    'rim': int(len(q)), 'n': int(len(rows))})
    return out


def _detect_targets(frame, use_wrist=True):
    """Merged disc detections from front (and wrist) cameras: list of dict(xy, red, w)."""
    dets = []
    for d in _discs_cam(frame.front_depth, frame.front_K, frame.front_extrinsic, frame.front_rgb):
        dets.append(dict(d, cam='front'))
    if use_wrist:
        for d in _discs_cam(frame.wrist_depth, frame.wrist_K, frame.wrist_extrinsic, frame.wrist_rgb):
            dets.append(dict(d, cam='wrist'))
    merged = []
    for d in dets:
        wgt = float(max(d['rim'], 1))
        for mg in merged:
            if math.hypot(mg['xy'][0] - d['xy'][0], mg['xy'][1] - d['xy'][1]) < 0.035:
                tot = mg['w'] + wgt
                mg['xy'] = [(mg['xy'][0] * mg['w'] + d['xy'][0] * wgt) / tot,
                            (mg['xy'][1] * mg['w'] + d['xy'][1] * wgt) / tot]
                mg['w'] = tot
                mg['red'] = max(mg['red'], d['red'])
                break
        else:
            merged.append({'xy': list(d['xy']), 'red': d['red'], 'w': wgt})
    return merged


def _assign_targets(dets, prev_r, prev_l):
    """Label detections as right (-y) / left (+y) target. Returns dict(R=det|None, L=det|None)."""
    out = {'R': None, 'L': None}
    if not dets:
        return out
    dets = sorted(dets, key=lambda d: -d['w'])[:4]
    if prev_r is None or prev_l is None:
        ds = sorted(dets[:2], key=lambda d: d['xy'][1])
        if len(ds) >= 2:
            out['R'], out['L'] = ds[0], ds[-1]
        elif ds:
            out['R' if ds[0]['xy'][1] < 0 else 'L'] = ds[0]
        return out
    best = None
    for i, a in enumerate(dets):
        for j, b in enumerate(dets):
            if i == j:
                continue
            cost = math.hypot(a['xy'][0] - prev_r[0], a['xy'][1] - prev_r[1]) + \
                math.hypot(b['xy'][0] - prev_l[0], b['xy'][1] - prev_l[1])
            if a['xy'][1] > b['xy'][1]:
                cost += 0.3
            if best is None or cost < best[0]:
                best = (cost, a, b)
    if best is not None and best[0] < 0.6:
        out['R'], out['L'] = best[1], best[2]
        return out
    # a single (or poorly matching) detection: give it to the nearer previous target
    d = dets[0]
    dr = math.hypot(d['xy'][0] - prev_r[0], d['xy'][1] - prev_r[1])
    dl = math.hypot(d['xy'][0] - prev_l[0], d['xy'][1] - prev_l[1])
    if min(dr, dl) < 0.2:
        out['R' if dr < dl else 'L'] = d
    return out


def _color_score(c, color):
    """Mean-colour dominance of the goal colour channel over the other two (N,3 int pixels)."""
    m = c.mean(0)
    idx = {'red': 0, 'green': 1, 'blue': 2}.get(color, 0)
    others = [m[k] for k in range(3) if k != idx]
    return float(m[idx] - max(others))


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


def _find_cube(w, ok, rgb, color, region=None, min_px=8):
    """Top face of the goal-coloured cube: dict(xy, yaw, n, score) or None. Pixels at the cube-top height whose
    goal-colour channel dominates the other two form the candidates (touching cubes of other colours are
    split off); if none qualify, height-only components are ranked by mean colour (tinted lighting)."""
    z = w[..., 2]
    m = ok & (z > CUBE_TOP_Z - 0.006) & (z < CUBE_TOP_Z + 0.007) & _workspace_mask(w)
    if region is not None:
        m &= np.hypot(w[..., 0] - region[0], w[..., 1] - region[1]) < region[2]
    rgb = np.asarray(rgb).astype(int)
    idx = {'red': 0, 'green': 1, 'blue': 2}.get(color, 0)
    oth = [k for k in range(3) if k != idx]
    dom = rgb[..., idx] - np.maximum(rgb[..., oth[0]], rgb[..., oth[1]])
    best = None
    for mask, strict in ((m & (dom > 30), True), (m, False)):
        for rows, cols in _components(mask, min_px):
            pts = w[rows, cols]
            xy = pts[:, :2]
            ext = xy.max(0) - xy.min(0)
            if float(ext.max()) > 0.075 or float(ext.min()) < 0.01:
                continue
            s = _color_score(rgb[rows, cols], color)
            if s < 25:
                continue
            cand = {'xy': [float(v) for v in xy.mean(0)], 'z': float(np.median(pts[:, 2])),
                    'yaw': _square_yaw(xy), 'n': int(len(rows)), 'score': s}
            if best is None or s * math.sqrt(len(rows)) > best['score'] * math.sqrt(best['n']):
                best = cand
        if best is not None:
            return best
    return best


def _find_button(w, ok, near=None, radius=0.08):
    """Button top face (square ~44 mm at z~0.033): [x, y] or None."""
    z = w[..., 2]
    m = ok & (z > 0.028) & (z < 0.037) & _workspace_mask(w)
    if near is not None:
        m &= np.hypot(w[..., 0] - near[0], w[..., 1] - near[1]) < radius
    best = None
    for rows, cols in _components(m, 15):
        pts = w[rows, cols]
        xy = pts[:, :2]
        ext = xy.max(0) - xy.min(0)
        if float(ext.min()) < 0.02 or float(ext.max()) > 0.07:
            continue
        mz = float(np.median(pts[:, 2]))
        if mz < 0.029 or mz > 0.036:
            continue
        c = (xy.max(0) + xy.min(0)) / 2.0
        if best is None or len(rows) > best[0]:
            best = (len(rows), [float(c[0]), float(c[1])])
    return None if best is None else best[1]


def _parse_goal(goal):
    """Colour, number of swings and which side is visited first from the goal sentence."""
    g = (goal or '').lower()
    color = 'red'
    best = None
    for c in ('red', 'green', 'blue'):
        i = g.find(c + ' cube')
        if i < 0:
            i = g.find(c)
        if i >= 0 and (best is None or i < best):
            best, color = i, c
    words = {'one': 1, 'once': 1, 'two': 2, 'twice': 2, 'three': 3, 'thrice': 3, 'four': 4, 'five': 5,
             'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10, 'eleven': 11, 'twelve': 12}
    count = 1
    i = g.find('repeat')
    tail = (g[i:] if i >= 0 else g).replace(',', ' ').replace('.', ' ').split()
    for tok in tail[:14]:
        if tok in words:
            count = words[tok]
            break
        if tok.isdigit():
            count = int(tok)
            break
        if tok.endswith('x') and tok[:-1].isdigit():
            count = int(tok[:-1])
            break
    ir = g.find('right-side')
    il = g.find('left-side')
    if ir < 0:
        ir = g.find('right')
    if il < 0:
        il = g.find('left')
    first = 'R'
    if il >= 0 and (ir < 0 or il < ir):
        first = 'L'
    return {'color': color, 'count': max(1, min(count, 15)), 'first': first}

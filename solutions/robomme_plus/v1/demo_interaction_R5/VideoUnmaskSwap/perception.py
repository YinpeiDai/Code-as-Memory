"""Perception helpers for VideoUnmaskSwap (RoboMME-Plus): fused front+wrist depth point clouds, cube detection and
container tracking in world xy."""

WS_X = (-0.45, 0.25)
WS_Y = (-0.30, 0.30)
TOP_Z = (0.045, 0.085)      # container upper band (top face at ~0.073 m, inner step ~0.052 m)
CUBE_Z = (0.006, 0.040)     # cube band above the table
TALL_Z = (0.09, 0.17)       # static occluders (pillar) below the parked gripper
CELL = 0.004                # m, point de-duplication grid
ASSIGN_R = 0.030            # m, max point-to-container distance (0.034 failed stress tests, see CHANGELOG)
MIN_PTS = 6                 # cells needed to update a container
WHITE_MIN = 150            # min channel of white containers (lit faces 203-231, shaded faces ~147)


def _bp(depth, K, E):
    d = np.asarray(depth).astype(float) / 1000.0
    H, W = d.shape
    v, u = np.mgrid[0:H, 0:W]
    K = np.asarray(K, dtype=float)
    E = np.asarray(E, dtype=float)
    x = (u + 0.5 - K[0, 2]) * d / K[0, 0]
    y = (v + 0.5 - K[1, 2]) * d / K[1, 1]
    P = np.stack([x, y, d], -1)
    return (P - E[:, 3]) @ E[:, :3]


def _white_mask(im):
    im = np.asarray(im).astype(int)
    return (im.min(-1) > WHITE_MIN) & (im.max(-1) - im.min(-1) < 40)


def _view_cloud(frame, view):
    depth = getattr(frame, view + "_depth", None)
    rgb = getattr(frame, view + "_rgb", None)
    if depth is None or rgb is None:
        return None
    d = np.asarray(depth)
    W = _bp(d, getattr(frame, view + "_K"), getattr(frame, view + "_extrinsic"))
    valid = (d > 0) & (W[..., 0] > WS_X[0]) & (W[..., 0] < WS_X[1]) & (W[..., 1] > WS_Y[0]) & (W[..., 1] < WS_Y[1])
    return W, valid, np.asarray(rgb)


def _dedup(P):
    if len(P) == 0:
        return P
    key = np.floor(P / CELL).astype(np.int64)
    k = key[:, 0] * 100003 + key[:, 1]
    _, idx = np.unique(k, return_index=True)
    return P[idx]


def _tall_cells(clouds):
    """Set of 1 cm cells (as int keys) occupied by static tall objects (z in TALL_Z)."""
    keys = []
    for c in clouds:
        if c is None:
            continue
        W, valid, rgb = c
        m = valid & (W[..., 2] > TALL_Z[0]) & (W[..., 2] < TALL_Z[1])
        Q = W[m]
        if len(Q):
            g = np.floor(Q[:, :2] / 0.01).astype(np.int64)
            for dx in (-2, -1, 0, 1, 2):
                for dy in (-2, -1, 0, 1, 2):
                    keys.append((g[:, 0] + dx) * 1000 + (g[:, 1] + dy))
    if not keys:
        return np.zeros(0, dtype=np.int64)
    return np.unique(np.concatenate(keys))


def _top_points(frame, views=("front", "wrist")):
    """De-duplicated world xy of white container top-face points from the given views."""
    clouds = [_view_cloud(frame, v) for v in views]
    tall = _tall_cells(clouds)
    out = []
    for c in clouds:
        if c is None:
            continue
        W, valid, rgb = c
        m = valid & _white_mask(rgb) & (W[..., 2] > TOP_Z[0]) & (W[..., 2] < TOP_Z[1])
        Q = W[m][:, :2]
        if len(Q) and len(tall):
            g = np.floor(Q / 0.01).astype(np.int64)
            Q = Q[~np.isin(g[:, 0] * 1000 + g[:, 1], tall)]
        out.append(Q)
    if not out:
        return np.zeros((0, 2))
    return _dedup(np.concatenate(out))


def _hue_class(rgb):
    """Per-pixel colour names for saturated cube pixels; returns an int array (-1 none) and the name list."""
    names = ["red", "green", "blue", "yellow", "purple", "orange"]
    im = np.asarray(rgb).astype(float)
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    mx = im.max(-1)
    mn = im.min(-1)
    sat = (mx - mn) / np.maximum(mx, 1)
    lab = np.full(r.shape, -1)
    ok = (sat > 0.55) & (mx > 60)
    lab[ok & (r >= g) & (r >= b) & (g < 0.35 * r) & (b < 0.45 * r)] = 0
    lab[ok & (g > r) & (g >= b)] = 1
    lab[ok & (b > r) & (b > g) & (r < 0.6 * b)] = 2
    lab[ok & (r > b) & (g > b) & (g >= 0.75 * r)] = 3
    lab[ok & (b > g) & (r > g) & (r >= 0.6 * b)] = 4
    lab[ok & (r > g) & (g > b) & (g >= 0.35 * r) & (g < 0.75 * r)] = 5
    return lab, names


def _cube_points(frame, views=("front", "wrist")):
    """World xy of saturated coloured points just above the table, by colour name."""
    res = {}
    for v in views:
        c = _view_cloud(frame, v)
        if c is None:
            continue
        W, valid, rgb = c
        lab, names = _hue_class(rgb)
        m = valid & (W[..., 2] > CUBE_Z[0]) & (W[..., 2] < CUBE_Z[1]) & (lab >= 0)
        for k, n in enumerate(names):
            Q = W[m & (lab == k)][:, :2]
            if len(Q):
                res.setdefault(n, []).append(Q)
    return {n: np.concatenate(v) for n, v in res.items()}


def _grid_components(P, cell=0.006, min_cells=3):
    """Connected components of occupied xy cells; returns list of point arrays."""
    if len(P) == 0:
        return []
    g = np.floor(P / cell).astype(np.int64)
    g0 = g.min(0)
    g = g - g0 + 1
    H, W = int(g[:, 0].max()) + 2, int(g[:, 1].max()) + 2
    occ = np.zeros((H, W), bool)
    occ[g[:, 0], g[:, 1]] = True
    big = H * W + 1
    lab = np.where(occ, np.arange(H * W).reshape(H, W), big)
    for _ in range(400):
        p = np.pad(lab, 1, constant_values=big)
        nb = np.minimum(np.minimum(p[:-2, 1:-1], p[2:, 1:-1]), np.minimum(p[1:-1, :-2], p[1:-1, 2:]))
        nb = np.minimum(nb, np.minimum(np.minimum(p[:-2, :-2], p[2:, 2:]), np.minimum(p[:-2, 2:], p[2:, :-2])))
        new = np.where(occ, np.minimum(lab, nb), big)
        if (new == lab).all():
            break
        lab = new
    ids = lab[g[:, 0], g[:, 1]]
    out = []
    for i in np.unique(ids):
        sel = ids == i
        cells = len(np.unique(g[sel][:, 0] * W + g[sel][:, 1]))
        if cells >= min_cells:
            out.append(P[sel])
    return out


def _kmeans(P, cent, iters=8):
    c = np.array(cent, dtype=float).copy()
    for _ in range(iters):
        lab = np.argmin(((P[:, None, :] - c[None]) ** 2).sum(-1), 1)
        for k in range(len(c)):
            if (lab == k).sum() > 2:
                c[k] = P[lab == k].mean(0)
    return c


def _split_components(comps, unit):
    cents = []
    for c in comps:
        k = int(round(len(c) / unit)) if unit > 0 else 1
        k = max(1, min(k, 4))
        if k == 1:
            cents.append(c.mean(0))
            continue
        mu = c.mean(0)
        _, _, vt = np.linalg.svd(c - mu, full_matrices=False)
        proj = (c - mu) @ vt[0]
        seeds = np.array([mu + vt[0] * q for q in np.linspace(proj.min(), proj.max(), k + 2)[1:-1]])
        for x in _kmeans(c, seeds):
            cents.append(x)
    return cents


def _cubes_from_points(cp):
    """Cluster coloured cube points into cubes: list of [name, x, y, n]."""
    cubes = []
    for n, Q in cp.items():
        for comp in _grid_components(Q, cell=0.006, min_cells=2):
            if len(comp) >= 6:
                xy = comp.mean(0)
                cubes.append([n, float(xy[0]), float(xy[1]), int(len(comp))])
    return cubes


def _merge_cubes(cubes, r=0.03):
    out = []
    for c in sorted(cubes, key=lambda c: -c[3]):
        for o in out:
            if o[0] == c[0] and math.hypot(o[1] - c[1], o[2] - c[2]) < r:
                w = o[3] + c[3]
                o[1] = (o[1] * o[3] + c[1] * c[3]) / w
                o[2] = (o[2] * o[3] + c[2] * c[3]) / w
                o[3] = w
                break
        else:
            out.append(list(c))
    return out


def _init_containers(P):
    comps = _grid_components(P, cell=0.006, min_cells=4)
    if not comps:
        return []
    unit = float(np.median([len(c) for c in comps]))
    cents = _split_components(comps, unit)
    return [np.asarray(c, dtype=float) for c in cents]


def _track_step(P, pos, vel, miss):
    """One tracking update. pos/vel: (N,2). Returns new pos, vel, miss counts, per-container point counts."""
    N = len(pos)
    pred = pos + vel
    new = pred.copy()
    cnt = np.zeros(N, dtype=int)
    if len(P):
        c = pred.copy()
        for _ in range(3):
            D = np.sqrt(((P[:, None, :] - c[None]) ** 2).sum(-1))
            lab = np.argmin(D, 1)
            near = D[np.arange(len(P)), lab] < ASSIGN_R
            for k in range(N):
                sel = near & (lab == k)
                cnt[k] = int(sel.sum())
                if cnt[k] >= MIN_PTS:
                    c[k] = P[sel].mean(0)
                else:
                    c[k] = pred[k]
        new = c
    nv = vel.copy()
    nm = miss.copy()
    for k in range(N):
        if cnt[k] >= MIN_PTS:
            nv[k] = 0.5 * vel[k] + 0.5 * (new[k] - pos[k])
            nm[k] = 0
        else:
            nv[k] = 0.8 * vel[k]
            nm[k] = miss[k] + 1
    return new, nv, nm, cnt


def _all_cubes(frame, views=("front", "wrist")):
    """Every object in the cube height band (any colour), as [name, x, y, n]; name from the majority hue class
    ('white'/'dark'/'other' when unsaturated)."""
    clouds = [_view_cloud(frame, v) for v in views]
    tall = _tall_cells(clouds)
    P = []
    L = []
    for c in clouds:
        if c is None:
            continue
        W, valid, rgb = c
        m = valid & (W[..., 2] > CUBE_Z[0]) & (W[..., 2] < CUBE_Z[1])
        lab, names = _hue_class(rgb)
        im = rgb.astype(int)
        lab = np.where((lab < 0) & (im.min(-1) > 150) & (im.max(-1) - im.min(-1) < 40), 6, lab)
        lab = np.where((lab < 0) & (im.max(-1) < 60), 7, lab)
        Q = W[m][:, :2]
        lq = lab[m]
        if len(Q) and len(tall):
            g = np.floor(Q / 0.01).astype(np.int64)
            keep = ~np.isin(g[:, 0] * 1000 + g[:, 1], tall)
            Q = Q[keep]
            lq = lq[keep]
        P.append(Q)
        L.append(lq)
    if not P:
        return []
    P = np.concatenate(P)
    L = np.concatenate(L)
    names = ["red", "green", "blue", "yellow", "purple", "orange", "white", "dark"]
    out = []
    for comp_idx in _grid_component_index(P, cell=0.005):
        if len(comp_idx) < 8:
            continue
        lab = L[comp_idx]
        lab = lab[lab >= 0]
        if len(lab) < 5:
            name = "other"
        else:
            cnt = np.bincount(lab, minlength=8)
            name = names[int(np.argmax(cnt))]
        xy = P[comp_idx].mean(0)
        out.append([name, float(xy[0]), float(xy[1]), int(len(comp_idx))])
    return out


def _grid_component_index(P, cell=0.006):
    """Connected components (8-neighbour) of occupied xy cells; returns index arrays into P."""
    if len(P) == 0:
        return []
    g = np.floor(P / cell).astype(np.int64)
    g = g - g.min(0) + 1
    H, W = int(g[:, 0].max()) + 2, int(g[:, 1].max()) + 2
    occ = np.zeros((H, W), bool)
    occ[g[:, 0], g[:, 1]] = True
    big = H * W + 1
    lab = np.where(occ, np.arange(H * W).reshape(H, W), big)
    for _ in range(400):
        p = np.pad(lab, 1, constant_values=big)
        nb = np.minimum(np.minimum(p[:-2, 1:-1], p[2:, 1:-1]), np.minimum(p[1:-1, :-2], p[1:-1, 2:]))
        nb = np.minimum(nb, np.minimum(np.minimum(p[:-2, :-2], p[2:, 2:]), np.minimum(p[:-2, 2:], p[2:, :-2])))
        new = np.where(occ, np.minimum(lab, nb), big)
        if (new == lab).all():
            break
        lab = new
    ids = lab[g[:, 0], g[:, 1]]
    return [np.flatnonzero(ids == i) for i in np.unique(ids)]


def _merge_close(cubes, r=0.04):
    """Merge cube fragments closer than r (occlusion splits one cube); keeps the label of the larger fragment
    unless it is 'other'."""
    out = []
    for c in sorted(cubes, key=lambda c: -c[3]):
        for o in out:
            if math.hypot(o[1] - c[1], o[2] - c[2]) < r:
                w = o[3] + c[3]
                o[1] = (o[1] * o[3] + c[1] * c[3]) / w
                o[2] = (o[2] * o[3] + c[2] * c[3]) / w
                o[3] = w
                if o[0] == "other":
                    o[0] = c[0]
                break
        else:
            out.append(list(c))
    return out


def _track_step2(P, pos, vel, miss, age):
    """Tracking update with loss handling.
    1) Supported trackers (miss == 0 last frame) take nearby points (nearest-prediction, iterated means).
    2) Two trackers closer than COLLIDE m cannot both be right: the one with the shorter support history is
       marked lost.
    3) Points farther than CLAIM_R from every supported tracker form blobs; each blob with enough cells re-acquires
       the nearest lost tracker (gate grows with time lost).
    Returns pos, vel, miss, age."""
    N = len(pos)
    pred = pos + vel
    new = pred.copy()
    nv = np.where((miss < LOST_COAST)[:, None], vel, vel * 0.9)
    nm = miss + 1
    na = np.zeros(N, dtype=int)
    active = miss == 0
    sup = np.zeros(N, dtype=int)
    if len(P) and active.any():
        idx = np.flatnonzero(active)
        c = pred[idx].copy()
        for _ in range(3):
            D = np.sqrt(((P[:, None, :] - c[None]) ** 2).sum(-1))
            lab = np.argmin(D, 1)
            near = D[np.arange(len(P)), lab] < ASSIGN_R
            for j in range(len(idx)):
                sel = near & (lab == j)
                sup[idx[j]] = int(sel.sum())
                c[j] = P[sel].mean(0) if sel.sum() >= MIN_PTS else pred[idx[j]]
        for j, k in enumerate(idx):
            if sup[k] >= MIN_PTS:
                step = c[j] - pred[k]
                dn = float(np.linalg.norm(step))
                if dn > JUMP_MAX:
                    step = step * (JUMP_MAX / dn)
                new[k] = pred[k] + step
                nv[k] = (1 - VEL_ALPHA) * vel[k] + VEL_ALPHA * (new[k] - pos[k])
                nm[k] = 0
                na[k] = age[k] + 1
    # collisions among supported trackers
    for _ in range(N):
        ok = np.flatnonzero(nm == 0)
        worst = None
        for a in range(len(ok)):
            for b in range(a + 1, len(ok)):
                i, j = ok[a], ok[b]
                if np.linalg.norm(new[i] - new[j]) < COLLIDE:
                    loser = i if (age[i], sup[i]) < (age[j], sup[j]) else j
                    worst = (loser, j if loser == i else i)
                    break
            if worst:
                break
        if not worst:
            break
        lo, win = worst
        nm[lo] = 1
        na[lo] = 0
        new[lo] = pred[lo]
        nv[lo] = 0.0 * vel[lo]
        # the winner takes the merged blob's points
        if len(P):
            sel = np.linalg.norm(P - new[win], axis=1) < ASSIGN_R
            if sel.sum() >= MIN_PTS:
                new[win] = P[sel].mean(0)
    # re-acquire lost trackers on unclaimed blobs
    lost = list(np.flatnonzero(nm > 0))
    if len(P) and lost:
        ok = np.flatnonzero(nm == 0)
        if len(ok):
            D = np.sqrt(((P[:, None, :] - new[ok][None]) ** 2).sum(-1)).min(1)
            U = P[D > CLAIM_R]
        else:
            U = P
        blobs = [b for b in _grid_components(U, cell=0.006, min_cells=4) if len(b) >= REACQ_PTS]
        blobs.sort(key=lambda b: -len(b))
        for b in blobs:
            if not lost:
                break
            m = b.mean(0)
            gates = [np.linalg.norm(pred[k] - m) - (0.06 + 0.006 * miss[k]) for k in lost]
            j = int(np.argmin(gates))
            if gates[j] > 0:
                continue
            k = lost.pop(j)
            new[k] = m
            nv[k] = np.zeros(2)
            nm[k] = 0
            na[k] = 1
    return new, nv, nm, na
COLLIDE = 0.03
CLAIM_R = 0.04
REACQ_PTS = 15


def _top_face(frame, x, y, radius=0.04, views=("wrist",)):
    """Top-face (z in [0.064, 0.082]) white points near (x, y): returns [cx, cy, yaw, n] or None.
    yaw in (-pi/4, pi/4] from a minimum-area square fit."""
    pts = []
    for v in views:
        c = _view_cloud(frame, v)
        if c is None:
            continue
        W, valid, rgb = c
        m = valid & _white_mask(rgb) & (W[..., 2] > 0.064) & (W[..., 2] < 0.082)
        Q = W[m][:, :2]
        Q = Q[np.linalg.norm(Q - np.array([x, y]), axis=1) < radius]
        pts.append(Q)
    if not pts:
        return None
    Q = np.concatenate(pts)
    if len(Q) < 20:
        return None
    c = Q.mean(0)
    for _ in range(3):
        Q2 = Q[np.linalg.norm(Q - c, axis=1) < 0.032]
        if len(Q2) < 20:
            break
        c = Q2.mean(0)
    Q2 = Q[np.linalg.norm(Q - c, axis=1) < 0.032]
    yaw = _square_yaw(Q2) if len(Q2) >= 20 else 0.0
    # centre of the fitted square (robust to partial views): mid-range along the box axes
    r = yaw
    R = np.array([[math.cos(r), math.sin(r)], [-math.sin(r), math.cos(r)]])
    q = (Q2 - c) @ R.T
    mid = (q.max(0) + q.min(0)) / 2.0
    cen = c + mid @ R
    return [float(cen[0]), float(cen[1]), float(yaw), int(len(Q2)), float(c[0]), float(c[1])]


def _square_yaw(P2):
    best = None
    for a in range(0, 90, 2):
        r = math.radians(a)
        R = np.array([[math.cos(r), math.sin(r)], [-math.sin(r), math.cos(r)]])
        Q = P2 @ R.T
        ext = Q.max(0) - Q.min(0)
        area = ext[0] * ext[1]
        if best is None or area < best[0]:
            best = (area, a)
    a = best[1]
    if a > 45:
        a -= 90
    return math.radians(a)
LOST_COAST = 0
JUMP_MAX = 1.0
VEL_ALPHA = 0.5

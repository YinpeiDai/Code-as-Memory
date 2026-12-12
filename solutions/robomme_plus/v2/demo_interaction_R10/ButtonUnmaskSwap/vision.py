"""Perception helpers for ButtonUnmaskSwap (RoboMME-Plus): RGB-D -> world points, cube colours,
button detection, occluder masking and multi-container tracking from the front and wrist cameras."""

COLORS = ("red", "green", "blue", "yellow", "orange", "purple", "black", "white")
# normalised (by max channel) prototype colours measured in demo frame 0
_PROTO = {"red": (1.0, 0.02, 0.02), "green": (0.03, 1.0, 0.03), "blue": (0.03, 0.03, 1.0),
          "yellow": (1.0, 1.0, 0.02), "orange": (1.0, 0.69, 0.035), "purple": (0.82, 0.38, 1.0)}
XR = (-0.36, 0.175)        # container working area (world x)
YR = (-0.34, 0.34)
ZBAND = (0.055, 0.12)      # upper part of the containers (cube and button tops ~0.035 are below)
FRONT_BIAS = (0.009, -0.003)  # front-camera centroid of the upper part minus the container centre
GRID = 0.01


def _cloud(depth, K, E, stride=1):
    z = np.asarray(depth, dtype=np.float64)[::stride, ::stride] / 1000.0
    H, W = z.shape
    v, u = np.mgrid[0:H, 0:W]
    u = u * stride
    v = v * stride
    K = np.asarray(K, dtype=np.float64)
    x = (u - K[0][2]) * z / K[0][0]
    y = (v - K[1][2]) * z / K[1][1]
    P = np.stack([x, y, z], -1)
    E = np.asarray(E, dtype=np.float64)
    return (P - E[:, 3]) @ E[:, :3], z > 0


def _cam(f, name):
    d = getattr(f, name + "_depth", None)
    K = getattr(f, name + "_K", None)
    E = getattr(f, name + "_extrinsic", None)
    if d is None or K is None or E is None:
        return None
    return d, K, E


def _classify(rgb):
    """Index into COLORS (or -1) for an Nx3 uint8 array."""
    c = np.asarray(rgb, dtype=np.float64)
    mx = c.max(1)
    mn = c.min(1)
    n = c / np.maximum(mx, 1.0)[:, None]
    out = np.full(len(c), -1, dtype=np.int64)
    best = np.full(len(c), 1e9)
    for name, p in _PROTO.items():
        d = ((n - np.array(p)) ** 2).sum(1)
        ok = (d < 0.04) & (mx > 90) & (d < best)
        out[ok] = COLORS.index(name)
        best = np.where(ok, d, best)
    gray = (mx - mn) < 18
    out[gray & (mx < 75) & (mx > 15)] = COLORS.index("black")
    out[gray & (mn > 125)] = COLORS.index("white")
    return out


def _scene_points(f, cam, stride=1):
    """World points of one camera in the container band, inside the work area, with the robot hand removed."""
    c = _cam(f, cam)
    if c is None:
        return np.zeros((0, 3))
    W, ok = _cloud(c[0], c[1], c[2], stride)
    x0, x1 = XR
    y0, y1 = YR
    m = ok & (W[..., 2] > ZBAND[0]) & (W[..., 2] < ZBAND[1]) & (W[..., 0] > x0) & (W[..., 0] < x1)
    m = m & (W[..., 1] > y0) & (W[..., 1] < y1)
    P = W[m]
    if len(P):
        tcp = np.asarray(f.tcp, dtype=np.float64)
        d = np.hypot(P[:, 0] - tcp[0], P[:, 1] - tcp[1])
        rob = ((d < 0.12) & (P[:, 2] > tcp[2] - 0.015)) | ((d < 0.06) & (P[:, 2] > tcp[2] - 0.06))
        P = P[~rob]
    return P


def _mask_cells(P, cells):
    if len(P) == 0 or not cells:
        return P
    C = np.asarray(cells, dtype=np.float64)
    ix = np.floor((P[:, 0] - XR[0]) / 0.02).astype(int)
    iy = np.floor((P[:, 1] - YR[0]) / 0.02).astype(int)
    key = ix * 1000 + iy
    bad = np.isin(key, (C[:, 0] * 1000 + C[:, 1]).astype(int))
    return P[~bad]


def _occluder_cells(f):
    """2 cm grid cells (dilated) under tall static structures seen by the front camera (e.g. a pillar)."""
    c = _cam(f, "front")
    if c is None:
        return []
    W, ok = _cloud(c[0], c[1], c[2], 2)
    tcp = np.asarray(f.tcp, dtype=np.float64)
    m = ok & (W[..., 2] > 0.14) & (W[..., 2] < 0.45) & (W[..., 0] > XR[0]) & (W[..., 0] < XR[1] + 0.1)
    m = m & (np.abs(W[..., 1]) < 0.4)
    P = W[m]
    if len(P):
        P = P[np.hypot(P[:, 0] - tcp[0], P[:, 1] - tcp[1]) > 0.2]
    if len(P) < 20:
        return []
    ix = np.floor((P[:, 0] - XR[0]) / 0.02).astype(int)
    iy = np.floor((P[:, 1] - YR[0]) / 0.02).astype(int)
    cells = set()
    for a, b in set(zip(ix.tolist(), iy.tolist())):
        for da in (-1, 0, 1):
            for db in (-1, 0, 1):
                cells.add((a + da, b + db))
    return [[a, b] for a, b in sorted(cells)]


def _components(P, min_pts=40, cell=GRID):
    """Connected blobs of an XY occupancy grid; list of [x, y, npts]."""
    if len(P) == 0:
        return []
    x0, x1 = XR
    y0, y1 = YR
    nx = int(round((x1 - x0) / cell)) + 2
    ny = int(round((y1 - y0) / cell)) + 2
    ix = np.clip(((P[:, 0] - x0) / cell).astype(int), 0, nx - 1)
    iy = np.clip(((P[:, 1] - y0) / cell).astype(int), 0, ny - 1)
    G = np.zeros((nx, ny), dtype=np.int32)
    np.add.at(G, (ix, iy), 1)
    occ = G >= 2
    lab = -np.ones((nx, ny), dtype=np.int32)
    k = 0
    for c in np.argwhere(occ):
        a, b = int(c[0]), int(c[1])
        if lab[a, b] >= 0:
            continue
        stack = [(a, b)]
        lab[a, b] = k
        while stack:
            p, q = stack.pop()
            for dp in (-1, 0, 1):
                for dq in (-1, 0, 1):
                    pp, qq = p + dp, q + dq
                    if 0 <= pp < nx and 0 <= qq < ny and occ[pp, qq] and lab[pp, qq] < 0:
                        lab[pp, qq] = k
                        stack.append((pp, qq))
        k += 1
    cid = lab[ix, iy]
    out = []
    for j in range(k):
        s = cid == j
        n = int(s.sum())
        if n >= min_pts:
            out.append([float(P[s, 0].mean()), float(P[s, 1].mean()), n])
    return out


def _cubes(f, buttons):
    """Coloured cubes (before covering): list of [colour, x, y] from front and wrist cameras."""
    found = []
    for cam in ("wrist", "front"):
        c = _cam(f, cam)
        if c is None:
            continue
        W, ok = _cloud(c[0], c[1], c[2])
        rgb = np.asarray(getattr(f, cam + "_rgb"))
        m = ok & (W[..., 2] > 0.008) & (W[..., 2] < 0.06) & (W[..., 0] > XR[0]) & (W[..., 0] < XR[1])
        m = m & (W[..., 1] > YR[0]) & (W[..., 1] < YR[1])
        P = W[m]
        if len(P) == 0:
            continue
        lab = _classify(rgb[m].reshape(-1, 3))
        for b in buttons:
            near = np.hypot(P[:, 0] - b[0], P[:, 1] - b[1]) < 0.045
            lab[near] = -1
        for ci, name in enumerate(COLORS):
            s = lab == ci
            if int(s.sum()) < 12:
                continue
            for r in _components(P[s], min_pts=12):
                dup = False
                for g in found:
                    if g[0] == name and math.hypot(g[1] - r[0], g[2] - r[1]) < 0.03:
                        dup = True
                if not dup:
                    found.append([name, r[0], r[1]])
    return found


def _buttons(f):
    """Button bodies: low (2-4.5 cm) compact blobs behind the cube area, sorted by descending y."""
    c = _cam(f, "front")
    if c is None:
        return []
    W, ok = _cloud(c[0], c[1], c[2])
    m = ok & (W[..., 2] > 0.02) & (W[..., 2] < 0.045) & (W[..., 0] > -0.30) & (W[..., 0] < -0.10)
    m = m & (np.abs(W[..., 1]) < 0.3)
    rgb = np.asarray(f.front_rgb).astype(np.int32)
    gray = (rgb.max(-1) - rgb.min(-1)) < 20
    P = W[m & gray]
    out = []
    for r in _components(P, min_pts=25):
        sel = np.hypot(P[:, 0] - r[0], P[:, 1] - r[1]) < 0.03
        out.append([r[0], r[1], float(np.percentile(P[sel, 2], 95)), r[2]])
    out.sort(key=lambda b: -b[1])
    return out


R_ASSIGN = 0.04
VMAX = 0.007         # m per frame
VDECAY = 0.85
GATE_MAX = 0.35
GATE_GROW = 0.01
ROBOT_R = 0.09


def _frame_points(f, occ):
    """(front, wrist) container-band points; the front set is shifted by -FRONT_BIAS so both estimate centres."""
    Pf = _mask_cells(_scene_points(f, "front"), occ)
    if len(Pf):
        Pf = Pf - np.array([FRONT_BIAS[0], FRONT_BIAS[1], 0.0])
    Pw = _mask_cells(_scene_points(f, "wrist"), occ)
    return Pf, Pw


def _assign(P, pred, skip, minpts):
    n = len(pred)
    out = [None] * n
    if len(P) == 0:
        return out
    d = ((P[:, None, :2] - pred[None]) ** 2).sum(-1)
    a = d.argmin(1)
    dist = np.sqrt(d[np.arange(len(P)), a])
    for k in range(n):
        if k == skip:
            continue
        s = (a == k) & (dist < R_ASSIGN)
        if int(s.sum()) >= minpts:
            out[k] = P[s, :2].mean(0)
    return out


def _track_update(T, PP, held=-1, tcp=None):
    """One tracking step. T: list of [x, y, vx, vy, miss]; PP: (front, wrist) points. Returns new T.
    Front-camera measurements are preferred; the wrist camera fills in tracks the front camera misses."""
    n = len(T)
    if n == 0:
        return T
    Pf, Pw = PP
    A = np.array(T, dtype=np.float64)
    pred = A[:, :2] + A[:, 2:4]
    newpos = pred.copy()
    seen = np.zeros(n, dtype=bool)
    mf = _assign(Pf, pred, held, 20)
    mw = _assign(Pw, pred, held, 30)
    for k in range(n):
        if mf[k] is not None:
            newpos[k] = mf[k]
            seen[k] = True
        elif mw[k] is not None:
            newpos[k] = mw[k]
            seen[k] = True
    left = []
    for P in (Pf, Pw):
        if len(P) == 0:
            continue
        dmin = np.full(len(P), 1e9)
        for k in range(n):
            if seen[k] or k == held:
                dk = np.hypot(P[:, 0] - newpos[k, 0], P[:, 1] - newpos[k, 1])
                dmin = np.minimum(dmin, dk)
        left.append(P[dmin > 0.045])
    left = np.concatenate(left, 0) if left else np.zeros((0, 3))
    miss_idx = [k for k in range(n) if not seen[k] and k != held]
    if miss_idx and len(left) >= 30:
        blobs = _components(left, min_pts=30)
        if tcp is not None:
            blobs = [b for b in blobs if math.hypot(b[0] - tcp[0], b[1] - tcp[1]) > ROBOT_R]
        blobs = [b for b in blobs if b[2] >= 40]
        pairs = []
        for bi, b in enumerate(blobs):
            for k in miss_idx:
                gate = min(GATE_MAX, 0.05 + GATE_GROW * A[k, 4])
                dd = math.hypot(b[0] - pred[k, 0], b[1] - pred[k, 1])
                if dd < gate:
                    pairs.append((dd, bi, k))
        pairs.sort()
        ub, uk = set(), set()
        for dd, bi, k in pairs:
            if bi in ub or k in uk:
                continue
            ub.add(bi)
            uk.add(k)
            newpos[k] = [blobs[bi][0], blobs[bi][1]]
            seen[k] = True
            A[k, 2:4] = 0.0
            A[k, :2] = newpos[k]
    under = np.zeros(n, dtype=bool)
    if tcp is not None and tcp[2] < 0.11:
        under = np.hypot(A[:, 0] - tcp[0], A[:, 1] - tcp[1]) < 0.06
    out = []
    for k in range(n):
        if under[k] and k != held:
            out.append([float(A[k, 0]), float(A[k, 1]), 0.0, 0.0, 0.0])
        elif k == held and tcp is not None:
            out.append([float(tcp[0]), float(tcp[1]), 0.0, 0.0, 0.0])
        elif seen[k]:
            v = 0.5 * A[k, 2:4] + 0.5 * (newpos[k] - A[k, :2])
            sp = float(np.hypot(v[0], v[1]))
            if sp > VMAX:
                v = v * (VMAX / sp)
            out.append([float(newpos[k, 0]), float(newpos[k, 1]), float(v[0]), float(v[1]), 0.0])
        else:
            v = A[k, 2:4] * VDECAY
            out.append([float(pred[k, 0]), float(pred[k, 1]), float(v[0]), float(v[1]), float(A[k, 4] + 1)])
    return out


def _box_yaw(P, center, radius=0.04):
    """Yaw (mod pi/2, in [-pi/4, pi/4)) and centre of the box footprint around `center` from Nx3 points."""
    if len(P) == 0:
        return None
    d = np.hypot(P[:, 0] - center[0], P[:, 1] - center[1])
    Q = P[d < radius]
    if len(Q) < 30:
        return None
    best = None
    for k in range(45):
        a = -math.pi / 4 + k * (math.pi / 2) / 45
        c, s = math.cos(a), math.sin(a)
        u = Q[:, 0] * c + Q[:, 1] * s
        v = -Q[:, 0] * s + Q[:, 1] * c
        lo_u, hi_u = np.percentile(u, [2, 98])
        lo_v, hi_v = np.percentile(v, [2, 98])
        area = (hi_u - lo_u) * (hi_v - lo_v)
        if best is None or area < best[0]:
            cu, cv = (lo_u + hi_u) / 2, (lo_v + hi_v) / 2
            best = (area, a, cu * c - cv * s, cu * s + cv * c, hi_u - lo_u, hi_v - lo_v)
    return {"yaw": float(best[1]), "x": float(best[2]), "y": float(best[3]),
            "size": [float(best[4]), float(best[5])], "n": int(len(Q))}


STATIC_TOL = 0.001          # m per frame: below this every seen track counts as still
FREEZE_STATIC = 30         # still frames after which the containers are taken to have stopped for good


def _held_now(f):
    """True when the fingers are partly closed on an object (not fully open, not fully closed)."""
    w = float(np.sum(np.asarray(f.fingers, dtype=np.float64)))
    return 0.012 < w < 0.075 and float(f.tcp[2]) > 0.045


def _label_tracks(T, cubes):
    labels = ["none"] * len(T)
    pairs = []
    for i, r in enumerate(T):
        for j, c in enumerate(cubes):
            pairs.append((math.hypot(r[0] - c[1], r[1] - c[2]), i, j))
    pairs.sort()
    used = set()
    for d, i, j in pairs:
        if d < 0.05 and labels[i] == "none" and j not in used:
            labels[i] = cubes[j][0]
            used.add(j)
    return labels


def _scene_step(st, f):
    """Consume one frame into the scene state dict `st` (buttons, occluder, cubes, tracks, labels,
    held, static, moving, nframes, prev_n)."""
    st["nframes"] += 1
    if st["occ"] is None:
        st["occ"] = _occluder_cells(f)
    if not st["buttons"]:
        st["buttons"] = [b[:2] for b in _buttons(f) if b[3] >= 25][:2]
    PP = _frame_points(f, st["occ"])
    if not st["tracks"]:
        allp = np.concatenate([PP[0], PP[1]], 0)
        comps = _components(allp, min_pts=100)
        n = len(comps)
        if n == 0 and len(allp) < 100:
            cubes = _cubes(f, st["buttons"])
            if len(cubes) >= len(st["cubes"]):
                st["cubes"] = cubes
        if n >= 3 and n == st["prev_n"] and st["cubes"]:
            st["tracks"] = [[c[0], c[1], 0.0, 0.0, 0.0] for c in comps]
            st["labels"] = _label_tracks(st["tracks"], st["cubes"])
            st["static"] = 0
        st["prev_n"] = n
        return
    tcp = np.asarray(f.tcp, dtype=np.float64)
    if _held_now(f):
        if st["held"] < 0 and tcp[2] < 0.12:
            d = [math.hypot(r[0] - tcp[0], r[1] - tcp[1]) for r in st["tracks"]]
            k = int(np.argmin(d))
            if d[k] < 0.05:
                st["held"] = k
    else:
        st["held"] = -1
    if st["frozen"]:
        # containers stopped for good: only the one in the gripper moves (with the TCP)
        if st["held"] >= 0:
            st["tracks"][st["held"]] = [float(tcp[0]), float(tcp[1]), 0.0, 0.0, 0.0]
        return
    old = st["tracks"]
    new = _track_update(old, PP, st["held"], tcp)
    mv = 0.0
    for a, b, k in zip(old, new, range(len(new))):
        if b[4] == 0 and a[4] == 0 and k != st["held"]:
            mv = max(mv, math.hypot(a[0] - b[0], a[1] - b[1]))
    if mv < STATIC_TOL:
        st["static"] += 1
    else:
        st["static"] = 0
        st["moving"] = st["moving"] + 1
    st["tracks"] = new
    if st["static"] >= FREEZE_STATIC:
        st["frozen"] = True
        st["tracks"] = [[r[0], r[1], 0.0, 0.0, 0.0] for r in new]

"""Perception helpers: front + wrist RGB-D -> world points, cube colours, buttons, occluder, container tracking.

World frame: x towards the camera side (robot base at x~-0.6), y left/right, z up; table at z=0.
"""

SCENE = (-0.40, 0.24, -0.36, 0.36)     # x0, x1, y0, y1 of the table area that can hold containers
CELL = 0.01
BODY_Z = (0.042, 0.095)                # container body slice (container top ~0.078; cubes/buttons lower)
COLOR_NAMES = ("red", "orange", "yellow", "green", "blue", "purple", "black", "white")
MAX_PTS = 9000


def _cloud(depth, K, E):
    """World XYZ (HxWx3) of every pixel and valid-depth mask."""
    z = np.asarray(depth, dtype=np.float64) / 1000.0
    K = np.asarray(K, dtype=np.float64)
    H, W = z.shape
    v, u = np.mgrid[0:H, 0:W]
    x = (u - K[0][2]) * z / K[0][0]
    y = (v - K[1][2]) * z / K[1][1]
    P = np.stack([x, y, z], -1)
    E = np.asarray(E, dtype=np.float64)
    R = E[:, :3]
    t = E[:, 3]
    return (P - t) @ R, z > 0


def _cam_cloud(f, cam):
    d = getattr(f, cam + "_depth", None)
    K = getattr(f, cam + "_K", None)
    E = getattr(f, cam + "_extrinsic", None)
    if d is None or K is None or E is None:
        return None, None
    return _cloud(d, K, E)


def _in_scene(W):
    x0, x1, y0, y1 = SCENE
    return (W[..., 0] > x0) & (W[..., 0] < x1) & (W[..., 1] > y0) & (W[..., 1] < y1)


def _in_box(P, box):
    if not box:
        return np.zeros(len(P), dtype=bool)
    return (P[:, 0] > box[0]) & (P[:, 0] < box[1]) & (P[:, 1] > box[2]) & (P[:, 1] < box[3])


def _occluder_box(f, prev=None):
    """XY box [x0,x1,y0,y1] (2.5 cm margin) of a tall object standing in front of the scene (z 0.12-0.4, x>0.14),
    re-measured every frame (it can slide sideways); `prev` is kept when the arm hides it or it is absent."""
    W, ok = _cam_cloud(f, "front")
    if W is None:
        return prev or []
    tcp = np.asarray(f.tcp, dtype=np.float64)
    m = ok & _in_scene(W) & (W[..., 2] > 0.12) & (W[..., 2] < 0.40) & (W[..., 0] > 0.14)
    P = W[m]
    if len(P):
        d = np.hypot(P[:, 0] - tcp[0], P[:, 1] - tcp[1])
        P = P[d > 0.15]
    if len(P) < 40:
        return prev or []
    lo = np.percentile(P[:, :2], 1, axis=0)
    hi = np.percentile(P[:, :2], 99, axis=0)
    return [float(lo[0] - 0.025), float(hi[0] + 0.025), float(lo[1] - 0.025), float(hi[1] + 0.025)]


def _body_points(f, box, cams=("front", "wrist")):
    """XY of container-body points (z slice) from both cameras; gripper/occluder points removed.
    Front camera: everything above the fingertip plane within 11 cm of the TCP (hand) is dropped.
    Wrist camera: only the fingers (within 5 cm of the TCP) are dropped."""
    tcp = np.asarray(f.tcp, dtype=np.float64)
    out = []
    for cam in cams:
        W, ok = _cam_cloud(f, cam)
        if W is None:
            continue
        m = ok & _in_scene(W) & (W[..., 2] > BODY_Z[0]) & (W[..., 2] < BODY_Z[1])
        P = W[m]
        if len(P) == 0:
            continue
        d = np.hypot(P[:, 0] - tcp[0], P[:, 1] - tcp[1])
        rad = 0.11 if cam == "front" else 0.05
        keep = ~((d < rad) & (P[:, 2] > tcp[2] - 0.015))
        keep = keep & ~_in_box(P, box)
        P = P[keep]
        if len(P) > MAX_PTS // 2:
            P = P[:: int(math.ceil(len(P) / (MAX_PTS // 2)))]
        out.append(P[:, :2])
    if not out:
        return np.zeros((0, 2))
    return np.concatenate(out, 0)


def _components(P, min_pts=40, cell=CELL, with_points=False):
    """Connected blobs of an XY occupancy grid; returns list of [x, y, npts] (and member points if asked)."""
    if len(P) == 0:
        return []
    x0, x1, y0, y1 = SCENE
    nx = int(round((x1 - x0) / cell)) + 1
    ny = int(round((y1 - y0) / cell)) + 1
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
    out = []
    cid = lab[ix, iy]
    for j in range(k):
        sel = cid == j
        n = int(sel.sum())
        if n >= min_pts:
            item = [float(P[sel, 0].mean()), float(P[sel, 1].mean()), n]
            if with_points:
                item.append(P[sel])
            out.append(item)
    return out


def _split_blobs(comps, size=0.10):
    """Split blobs too elongated to be one container (touching containers) with 2-means; drops member points."""
    out = []
    for c in comps:
        Q = c[3]
        ext = np.percentile(Q, 97, axis=0) - np.percentile(Q, 3, axis=0)
        if max(ext) < size or len(Q) < 40:
            out.append(c[:3])
            continue
        ax = 0 if ext[0] > ext[1] else 1
        A = np.array([c[0], c[1]]); B = np.array([c[0], c[1]])
        A[ax] -= ext[ax] / 4; B[ax] += ext[ax] / 4
        for _ in range(6):
            da = ((Q - A) ** 2).sum(1); db = ((Q - B) ** 2).sum(1)
            sa = da < db
            if sa.sum() < 5 or (~sa).sum() < 5:
                break
            A = Q[sa].mean(0); B = Q[~sa].mean(0)
        out.append([float(A[0]), float(A[1]), int(sa.sum())])
        out.append([float(B[0]), float(B[1]), int((~sa).sum())])
    return out


def _detect_containers(f, box):
    """Container XY centres in one frame (used to initialise tracking)."""
    P = _body_points(f, box)
    return _split_blobs(_components(P, 40, with_points=True))


def _frame_blobs(f, box):
    """Container blob centres [x, y, npts] in one frame (front + wrist body points)."""
    P = _body_points(f, box)
    return _split_blobs(_components(P, 30, with_points=True))


def _track_step(blobs, tracks, vels, miss, held=-1, gate=0.025):
    """Associate this frame's blobs to tracks and update them.
    Stage 1: recently seen tracks (unseen <= 4 frames) take the nearest blob to their constant-velocity prediction
    within a small gate. Stage 2: longer-lost tracks take leftover blobs near their last position (gate grows with
    time unseen, max 15 cm). Unmatched tracks coast briefly, then stay put. Returns tracks, vels, miss."""
    n = len(tracks)
    if n == 0:
        return [], [], []
    T = np.array(tracks, dtype=np.float64).reshape(-1, 2)
    V = np.array(vels, dtype=np.float64).reshape(-1, 2)
    M = [int(m) for m in miss]
    pred = T + V
    B = np.array([[b[0], b[1]] for b in blobs], dtype=np.float64).reshape(-1, 2)
    used_t = set()
    used_b = set()
    newT = T.copy()
    newV = V.copy()
    for stage in (1, 2):
        pairs = []
        for k in range(n):
            if k == held or k in used_t:
                continue
            if stage == 1 and M[k] > 4:
                continue
            if stage == 1:
                gk = gate + 0.006 * M[k]
            else:
                gk = min(0.15, 0.05 + 0.004 * M[k])
            for j in range(len(B)):
                if j in used_b:
                    continue
                d = math.hypot(B[j, 0] - pred[k, 0], B[j, 1] - pred[k, 1])
                if d < gk:
                    pairs.append((d, k, j))
        pairs.sort()
        for d, k, j in pairs:
            if k in used_t or j in used_b:
                continue
            used_t.add(k)
            used_b.add(j)
            newT[k] = B[j]
            if M[k] == 0:
                newV[k] = 0.6 * V[k] + 0.4 * (B[j] - T[k])
            else:
                newV[k] = [0.0, 0.0]
            M[k] = 0
    for k in range(n):
        if k in used_t:
            continue
        if k == held:
            newV[k] = [0.0, 0.0]
            continue
        M[k] += 1
        if M[k] <= 6:
            newT[k] = pred[k]
            newV[k] = 0.8 * V[k]
        else:
            newV[k] = [0.0, 0.0]
    for k in range(n):
        sp = float(math.hypot(newV[k][0], newV[k][1]))
        if sp > 0.015:
            newV[k] = newV[k] * (0.015 / sp)
    return ([[float(x), float(y)] for x, y in newT], [[float(x), float(y)] for x, y in newV], M)


def _hue_class(rgb):
    """Colour name for an Nx3 int array of pixels (None where unsaturated table-like or unknown)."""
    r = rgb[:, 0].astype(np.float64); g = rgb[:, 1].astype(np.float64); b = rgb[:, 2].astype(np.float64)
    mx = np.maximum(np.maximum(r, g), b); mn = np.minimum(np.minimum(r, g), b)
    sat = (mx - mn) / np.maximum(mx, 1)
    delta = np.maximum(mx - mn, 1e-6)
    h = np.where(mx == r, ((g - b) / delta) % 6, np.where(mx == g, (b - r) / delta + 2, (r - g) / delta + 4)) * 60.0
    out = np.full(len(rgb), -1)
    colorful = (sat > 0.55) & (mx > 70)
    out[colorful & ((h < 12) | (h >= 330))] = 0                    # red
    out[colorful & (h >= 30) & (h < 48)] = 1                       # orange
    out[colorful & (h >= 52) & (h < 75)] = 2                       # yellow
    out[colorful & (h >= 90) & (h < 160)] = 3                      # green
    out[colorful & (h >= 210) & (h < 255)] = 4                     # blue
    out[(sat > 0.4) & (mx > 70) & (h >= 265) & (h < 320)] = 5      # purple
    out[(mx < 75) & (sat < 0.25)] = 6                              # black
    out[(mn > 185) & (sat < 0.12)] = 7                             # white
    return out


def _cube_obs(f, box):
    """Coloured cube blobs on the table (z 0.008-0.055): list of [colour, x, y, npix] from both cameras."""
    found = []
    for cam in ("wrist", "front"):
        W, ok = _cam_cloud(f, cam)
        if W is None:
            continue
        rgb = np.asarray(getattr(f, cam + "_rgb")).astype(np.int32)
        m = ok & _in_scene(W) & (W[..., 2] > 0.008) & (W[..., 2] < 0.055)
        P = W[m]
        C = rgb[m]
        if len(P) == 0:
            continue
        keep = ~_in_box(P, box)
        P = P[keep]; C = C[keep]
        cls = _hue_class(C)
        for ci, name in enumerate(COLOR_NAMES):
            Q = P[cls == ci]
            if name in ("white", "black"):
                continue  # white/grey also matches buttons; black matches shadows -> handled separately below
            if len(Q) < 6:
                continue
            for b in _components(Q[:, :2], 6, cell=0.01):
                found.append([name, b[0], b[1], b[2], cam])
    return found


def _merge_cube_obs(obs_list):
    """Merge per-camera cube blobs into unique cubes (same colour within 3 cm)."""
    cubes = []
    for o in obs_list:
        hit = False
        for c in cubes:
            if c[0] == o[0] and math.hypot(c[1] - o[1], c[2] - o[2]) < 0.03:
                w = c[3] + o[3]
                c[1] = (c[1] * c[3] + o[1] * o[3]) / w
                c[2] = (c[2] * c[3] + o[2] * o[3]) / w
                c[3] = w
                hit = True
                break
        if not hit:
            cubes.append([o[0], float(o[1]), float(o[2]), int(o[3])])
    return cubes


BUTTON_REGION = (-0.34, -0.12, -0.3, 0.3)
BUTTON_TOP_Z = (0.0315, 0.040)    # button cap tops are at z~0.034 (cubes have colour, containers are not yet down)
BUTTON_BIAS = (-0.005, 0.0)       # expert press TCP minus cap-top centroid (6 presses, std ~2 mm)


def _buttons(f):
    """Press XY of the (up to two) buttons from the cap-top slice of both cameras, sorted by descending y.
    Returns [[x, y, npts], ...] with the press bias already applied."""
    x0, x1, y0, y1 = BUTTON_REGION
    pts = []
    for cam in ("wrist", "front"):
        W, ok = _cam_cloud(f, cam)
        if W is None:
            continue
        rgb = np.asarray(getattr(f, cam + "_rgb")).astype(np.int32)
        chroma = rgb.max(-1) - rgb.min(-1)
        m = ok & (W[..., 2] > BUTTON_TOP_Z[0]) & (W[..., 2] < BUTTON_TOP_Z[1]) & (chroma < 18) & (rgb.max(-1) > 80)
        m = m & (W[..., 0] > x0) & (W[..., 0] < x1) & (W[..., 1] > y0) & (W[..., 1] < y1)
        P = W[m]
        if len(P):
            pts.append(P[:, :2])
    if not pts:
        return []
    P = np.concatenate(pts, 0)
    comps = _components(P, 15, cell=0.01, with_points=True)
    out = []
    for c in comps:
        ext = np.ptp(c[3], axis=0)
        if max(ext) < 0.025 or max(ext) > 0.07:
            continue
        out.append([c[0] + BUTTON_BIAS[0], c[1] + BUTTON_BIAS[1], c[2]])
    out = sorted(out, key=lambda b: -b[2])[:2]
    out.sort(key=lambda b: -b[1])
    return out


def _container_top(f, center, box, radius=0.04, cams=("front", "wrist")):
    """Centre XY and yaw (mod pi/2) of the container top near `center` from points above 6 cm."""
    tcp = np.asarray(f.tcp, dtype=np.float64)
    Ps = []
    for cam in cams:
        W, ok = _cam_cloud(f, cam)
        if W is None:
            continue
        m = ok & (W[..., 2] > 0.06) & (W[..., 2] < 0.095)
        P = W[m]
        if len(P) == 0:
            continue
        d = np.hypot(P[:, 0] - center[0], P[:, 1] - center[1])
        P = P[d < radius]
        dt = np.hypot(P[:, 0] - tcp[0], P[:, 1] - tcp[1])
        P = P[~((dt < 0.075) & (P[:, 2] > tcp[2] - 0.015))]
        P = P[~_in_box(P, box)]
        Ps.append(P)
    if not Ps:
        return None
    P = np.concatenate(Ps, 0)
    if len(P) < 20:
        return None
    ztop = float(np.percentile(P[:, 2], 90))
    T = P[P[:, 2] > ztop - 0.01]
    if len(T) < 15:
        T = P
    best = None
    for k in range(45):
        a = k * (math.pi / 2) / 45
        c, s = math.cos(a), math.sin(a)
        u = T[:, 0] * c + T[:, 1] * s
        v = -T[:, 0] * s + T[:, 1] * c
        lo_u, hi_u = np.percentile(u, [3, 97])
        lo_v, hi_v = np.percentile(v, [3, 97])
        area = (hi_u - lo_u) * (hi_v - lo_v)
        if best is None or area < best[0]:
            cu, cv = (lo_u + hi_u) / 2, (lo_v + hi_v) / 2
            best = (area, a, cu * c - cv * s, cu * s + cv * c, hi_u - lo_u, hi_v - lo_v)
    return {"x": float(best[2]), "y": float(best[3]), "yaw": float(best[1]), "ztop": ztop,
            "size": [float(best[4]), float(best[5])], "n": int(len(T))}

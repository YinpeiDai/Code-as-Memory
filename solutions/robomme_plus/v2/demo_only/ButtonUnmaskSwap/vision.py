"""Perception for ButtonUnmaskSwap (RoboMME-Plus): fused front + wrist RGB-D -> world points,
cube colours before covering, static occluder boxes, button caps and a multi-container tracker."""

COLOR_NAMES = ("red", "green", "blue", "yellow", "orange", "purple", "black", "white")
WORK = (-0.36, 0.20, -0.36, 0.36)       # x0, x1, y0, y1 of the container area (world metres)
CUBE_WORK = (-0.13, 0.20, -0.36, 0.36)  # cubes start in front of the buttons
BAND = (0.040, 0.085)                   # container walls / top (tops measured at z = 0.073)
R_ASSIGN = 0.045       # points within this of a predicted centre may support it
N_MIN = 10             # minimum point support for a measurement
FREEZE_R = 0.05        # a container under a TCP lower than FREEZE_Z is held fixed (its points are hidden)
FREEZE_Z = 0.09
SEP_MIN = 0.04         # two containers (5.6 cm bodies) cannot be closer than this
REACQ_MIN = 25         # unexplained blob size handed to a lost container
REACQ_R = 0.25
V_MAX = 0.009          # m/frame (observed 3-8 mm/frame)
STILL_SPEED = 0.0015   # mean speed (all but the 2 fastest) below which a frame counts as still
CLASH_DECAY = 1.0      # velocity kept by a container that lost a blob to a better-matching one
MS_R = 0.025           # mean-shift radius (smaller than the 2.8 cm half body: less pull from neighbours)
DOMINANT = False       # (off) use only the camera with most support
SUPPORT_FULL = 60      # fewer points while the predicted centre is unseen = only a fringe: coast
PARTIAL_GAIN = 0.25    # update gain when part of the footprint is not visible
PARK_MAX = 0.08        # max jump when parking a lost container in an unseen area
PARTIAL_CHECK = True
DEBIAS = True          # push points away from their camera by the expected wall-visibility shift
TRACK_BIAS_V = (-0.010, 0.0)   # grasp point minus tracked centroid (same as motion.TRACK_BIAS)
BOX_W = 0.056          # container body width
BOX_H = 0.033          # visible wall height inside BAND
FRONT_OFF = (0.007, -0.003)   # used only if DEBIAS is off: front minus high-wrist centroid (demo frames 11-12)


def _cloud(depth, K, E):
    """World XYZ (HxWx3) of every pixel, the optical-axis depth (m) and the valid mask."""
    z = np.asarray(depth, dtype=np.float64) / 1000.0
    H, W = z.shape
    K = np.asarray(K, dtype=np.float64)
    v, u = np.mgrid[0:H, 0:W]
    x = (u - K[0][2]) * z / K[0][0]
    y = (v - K[1][2]) * z / K[1][1]
    P = np.stack([x, y, z], -1)
    E = np.asarray(E, dtype=np.float64)
    R = E[:, :3]
    t = E[:, 3]
    return (P - t) @ R, z, z > 0


def _cam(f, name):
    """(world points, depth, valid, rgb) for camera `name` ('front' or 'wrist'), or None."""
    d = getattr(f, name + "_depth", None)
    K = getattr(f, name + "_K", None)
    E = getattr(f, name + "_extrinsic", None)
    if d is None or K is None or E is None:
        return None
    Wp, z, ok = _cloud(d, K, E)
    rgb = getattr(f, name + "_rgb", None)
    return Wp, z, ok, rgb


def _wrist_center(f):
    E = getattr(f, "wrist_extrinsic", None)
    if E is None:
        return None
    E = np.asarray(E, dtype=np.float64)
    return -E[:, :3].T @ E[:, 3]


def _in_boxes(P, boxes):
    m = np.zeros(len(P), dtype=bool)
    for b in boxes or []:
        m |= (P[:, 0] > b[0]) & (P[:, 0] < b[1]) & (P[:, 1] > b[2]) & (P[:, 1] < b[3])
    return m


def _grid_components(P, cell, min_pts, region):
    """Connected blobs of an XY occupancy grid -> list of (member index array)."""
    if len(P) == 0:
        return []
    x0, x1, y0, y1 = region
    nx = int(round((x1 - x0) / cell)) + 2
    ny = int(round((y1 - y0) / cell)) + 2
    ix = np.clip(((P[:, 0] - x0) / cell).astype(int), 0, nx - 1)
    iy = np.clip(((P[:, 1] - y0) / cell).astype(int), 0, ny - 1)
    G = np.zeros((nx, ny), dtype=np.int32)
    np.add.at(G, (ix, iy), 1)
    occ = G >= 1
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
        idx = np.flatnonzero(cid == j)
        if len(idx) >= min_pts:
            out.append(idx)
    return out


def _classify(rgb):
    """Per-pixel colour label index into COLOR_NAMES (-1 = none)."""
    c = np.asarray(rgb).astype(np.float64)
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    lab = -np.ones(r.shape, dtype=np.int32)
    sat = (mx - mn) / np.maximum(mx, 1.0)
    vivid = (mx > 70) & (sat > 0.55)
    lab[vivid & (r >= g) & (r >= b) & (g < 0.3 * r) & (b < 0.35 * r)] = 0              # red
    lab[vivid & (g >= r) & (g >= b) & (r < 0.45 * g) & (b < 0.45 * g)] = 1             # green
    lab[vivid & (b >= r) & (b >= g) & (r < 0.45 * b) & (g < 0.45 * b)] = 2             # blue
    lab[vivid & (r >= b) & (g >= 0.82 * r) & (b < 0.35 * r)] = 3                       # yellow
    lab[vivid & (r >= g) & (g >= 0.5 * r) & (g < 0.82 * r) & (b < 0.3 * r)] = 4        # orange
    lab[(mx > 60) & (b > 0.9 * g) & (r > 0.5 * b) & (g < 0.75 * r) & (g < 0.75 * b) & (sat > 0.35)] = 5  # purple
    lab[(mx < 85) & (mx > 15) & (sat < 0.2)] = 6                                     # black
    lab[(mn > 200) & (sat < 0.1)] = 7                                                # white
    return lab


def _detect_obstacles(f):
    """XY boxes [x0, x1, y0, y1, ztop] of tall static objects (> 10 cm) in front of the robot, robot excluded."""
    tcp = np.asarray(f.tcp, dtype=np.float64)
    pts = []
    for name in ("front", "wrist"):
        c = _cam(f, name)
        if c is None:
            continue
        Wp, z, ok, rgb = c
        m = ok & (z > 0.12) & (Wp[..., 2] > 0.10) & (Wp[..., 2] < 0.45)
        m &= (Wp[..., 0] > -0.15) & (Wp[..., 0] < 0.40) & (np.abs(Wp[..., 1]) < 0.40)
        P = Wp[m]
        if len(P):
            P = P[np.hypot(P[:, 0] - tcp[0], P[:, 1] - tcp[1]) > 0.15]
            pts.append(P)
    if not pts:
        return []
    P = np.concatenate(pts, 0)
    out = []
    for idx in _grid_components(P, 0.01, 40, (-0.16, 0.41, -0.41, 0.41)):
        Q = P[idx]
        if float(np.ptp(Q[:, 0])) > 0.15 or float(np.ptp(Q[:, 1])) > 0.15 or float(Q[:, 2].min()) > 0.2:
            continue   # not a compact pillar standing in the work area (e.g. part of the arm)
        out.append([float(Q[:, 0].min()) - 0.015, float(Q[:, 0].max()) + 0.015,
                    float(Q[:, 1].min()) - 0.015, float(Q[:, 1].max()) + 0.015, float(Q[:, 2].max())])
    return out


def _detect_cubes(f, boxes):
    """Coloured cubes on the table: list of [colour, x, y, npix] from front and wrist cameras."""
    dets = []
    for name in ("front", "wrist"):
        c = _cam(f, name)
        if c is None or c[3] is None:
            continue
        Wp, z, ok, rgb = c
        x0, x1, y0, y1 = CUBE_WORK
        m = ok & (z > 0.1) & (Wp[..., 2] > 0.006) & (Wp[..., 2] < 0.05)
        m &= (Wp[..., 0] > x0) & (Wp[..., 0] < x1) & (Wp[..., 1] > y0) & (Wp[..., 1] < y1)
        lab = _classify(rgb)
        for ci in range(len(COLOR_NAMES)):
            mm = m & (lab == ci)
            if int(mm.sum()) < 5:
                continue
            P = Wp[mm]
            P = P[~_in_boxes(P, boxes)]
            for idx in _grid_components(P, 0.006, 5, CUBE_WORK):
                Q = P[idx]
                if float(Q[:, 0].max() - Q[:, 0].min()) > 0.06 or float(Q[:, 1].max() - Q[:, 1].min()) > 0.06:
                    continue
                dets.append([COLOR_NAMES[ci], float(Q[:, 0].mean()), float(Q[:, 1].mean()), int(len(idx))])
    # merge detections of the same colour closer than 3 cm (two cameras, split blobs)
    dets.sort(key=lambda d: -d[3])
    merged = []
    for d in dets:
        hit = None
        for m_ in merged:
            if m_[0] == d[0] and math.hypot(m_[1] - d[1], m_[2] - d[2]) < 0.03:
                hit = m_
                break
        if hit is None:
            merged.append(list(d))
        else:
            n = hit[3] + d[3]
            hit[1] = (hit[1] * hit[3] + d[1] * d[3]) / n
            hit[2] = (hit[2] * hit[3] + d[2] * d[3]) / n
            hit[3] = n
    # two colours at one place: keep the larger
    out = []
    for d in merged:
        if all(math.hypot(o[1] - d[1], o[2] - d[2]) > 0.02 for o in out):
            out.append(d)
    return out


def _band_points(f, boxes, held=False, with_cam=False):
    """XY of fused points at container height in the work area; gripper, hand and held container removed."""
    tcp = np.asarray(f.tcp, dtype=np.float64)
    pts = []
    x0, x1, y0, y1 = WORK
    for name in ("front", "wrist"):
        c = _cam(f, name)
        if c is None:
            continue
        Wp, z, ok, rgb = c
        m = ok & (z > 0.03) & (Wp[..., 2] > BAND[0]) & (Wp[..., 2] < BAND[1])
        m &= (Wp[..., 0] > x0) & (Wp[..., 0] < x1) & (Wp[..., 1] > y0) & (Wp[..., 1] < y1)
        P = Wp[m]
        if name == "wrist" and len(P) > 1500:
            P = P[:: int(math.ceil(len(P) / 1500.0))]
        cam_id = 1.0 if name == "wrist" else 0.0
        if DEBIAS and len(P):
            # visible walls pull a box centroid towards the camera; push each point away by the expected shift
            E = np.asarray(getattr(f, name + "_extrinsic"), dtype=np.float64)
            cc = -E[:, :3].T @ E[:, 3]
            dx = P[:, 0] - cc[0]
            dy = P[:, 1] - cc[1]
            hd = np.maximum(np.hypot(dx, dy), 1e-6)
            el = np.arctan2(cc[2] - P[:, 2], hd)
            se, ce = np.sin(el), np.cos(el)
            sh = (BOX_H * ce * BOX_W * 0.5) / (BOX_W * se + BOX_H * ce)
            P = P.copy()
            P[:, 0] += sh * dx / hd
            P[:, 1] += sh * dy / hd
        elif name == "front" and len(P):
            P = P.copy()
            P[:, 0] -= FRONT_OFF[0]
            P[:, 1] -= FRONT_OFF[1]
        pts.append(np.concatenate([P, np.full((len(P), 1), cam_id)], 1))
    P = np.concatenate(pts, 0) if pts else np.zeros((0, 4))
    if len(P):
        d = np.hypot(P[:, 0] - tcp[0], P[:, 1] - tcp[1])
        if held:
            keep = ~((d < 0.065) & (P[:, 2] > tcp[2] - 0.075))
        else:
            keep = ~((d < 0.06) & (P[:, 2] > tcp[2] - 0.012))
        keep &= ~((d < 0.13) & (P[:, 2] > tcp[2] + 0.02))
        keep &= ~_in_boxes(P, boxes)
        P = P[keep]
    if with_cam:
        return P[:, [0, 1, 3]]
    return P[:, :2]


def _init_containers(P, cubes):
    """Container centres from the first covered frame: k-means seeded by cube positions, extra blobs added."""
    C = [[c[1], c[2]] for c in cubes]
    labels = [c[0] for c in cubes]
    if len(C) == 0 and len(P) == 0:
        return [], []
    if len(C):
        C = np.array(C, dtype=np.float64)
        for _ in range(5):
            d2 = ((P[:, None, :] - C[None, :, :]) ** 2).sum(-1)
            a = d2.argmin(1)
            dist = np.sqrt(d2[np.arange(len(P)), a])
            for k in range(len(C)):
                sel = (a == k) & (dist < 0.05)
                if int(sel.sum()) >= N_MIN:
                    C[k] = P[sel].mean(0)
        C = C.tolist()
    # blobs far from every centre are empty containers
    if len(P):
        for idx in _grid_components(np.concatenate([P, np.zeros((len(P), 1))], 1), 0.01, 40, WORK):
            q = P[idx].mean(0)
            if all(math.hypot(q[0] - c[0], q[1] - c[1]) > 0.06 for c in C):
                C.append([float(q[0]), float(q[1])])
                labels.append("none")
    return [[float(a), float(b)] for a, b in C], labels


def _mean_shift(P, c, r, it=3):
    """Mean of the points within r of c, iterated; returns (centre, support count)."""
    c = np.array(c, dtype=np.float64)
    n = 0
    for _ in range(it):
        d = np.hypot(P[:, 0] - c[0], P[:, 1] - c[1])
        sel = d < r
        n = int(sel.sum())
        if n < N_MIN:
            return c, n
        c = P[sel].mean(0)
    return c, n


def _seen(f, XY, zq=0.072):
    """Whether world points (x, y, zq) are seen unoccluded by the front or wrist depth camera."""
    XY = np.asarray(XY, dtype=np.float64).reshape(-1, 2)
    out = np.zeros(len(XY), dtype=bool)
    if len(XY) == 0:
        return out
    Pw = np.concatenate([XY, np.full((len(XY), 1), zq)], 1)
    for name in ("front", "wrist"):
        D = getattr(f, name + "_depth", None)
        K = getattr(f, name + "_K", None)
        E = getattr(f, name + "_extrinsic", None)
        if D is None or K is None or E is None:
            continue
        D = np.asarray(D, dtype=np.float64) / 1000.0
        K = np.asarray(K, dtype=np.float64)
        E = np.asarray(E, dtype=np.float64)
        pc = Pw @ E[:, :3].T + E[:, 3]
        zc = pc[:, 2]
        okz = zc > 0.05
        u = np.where(okz, K[0][0] * pc[:, 0] / np.maximum(zc, 1e-6) + K[0][2], -1.0)
        v = np.where(okz, K[1][1] * pc[:, 1] / np.maximum(zc, 1e-6) + K[1][2], -1.0)
        H, W = D.shape
        inb = okz & (u >= 2) & (u < W - 2) & (v >= 2) & (v < H - 2)
        ui = np.clip(u.astype(int), 0, W - 1)
        vi = np.clip(v.astype(int), 0, H - 1)
        dm = D[vi, ui]
        out |= inb & (dm > 0) & (dm > zc - 0.02)
    return out


def _grid_xy(step=0.02):
    x0, x1, y0, y1 = WORK
    gx, gy = np.meshgrid(np.arange(x0 + 0.03, x1 - 0.01, step), np.arange(y0 + 0.03, y1 - 0.02, step), indexing="ij")
    return np.stack([gx.ravel(), gy.ravel()], 1)


def _track(f, P, C, V, miss, held_k, boxes, dbg=None):
    """One tracking step for all containers.

    Constant-velocity prediction; each container takes the mean of nearby points (points split by nearest
    prediction, then a short mean-shift); two containers may not sit on one blob (the one closer to its
    prediction keeps it); a container predicted where a camera sees nothing is lost; blobs nobody explains
    are handed to lost / hidden containers; lost ones not re-found are parked in the nearest unseen area."""
    tcp = np.asarray(f.tcp, dtype=np.float64)
    C = np.array(C, dtype=np.float64).reshape(-1, 2)
    V = np.array(V, dtype=np.float64).reshape(-1, 2)
    miss = [int(m) for m in miss]
    K = len(C)
    if K == 0:
        return C, V, miss
    P = np.asarray(P, dtype=np.float64)
    if P.ndim == 2 and P.shape[1] >= 3:
        cam = P[:, 2]
        P = P[:, :2]
    else:
        P = P.reshape(-1, 2)
        cam = np.zeros(len(P))
    pred = C + V
    hk = held_k if (held_k is not None and 0 <= held_k < K) else -1
    if hk >= 0:
        pred[hk] = [tcp[0], tcp[1]]
    near = np.hypot(pred[:, 0] - tcp[0], pred[:, 1] - tcp[1]) < FREEZE_R
    frozen = [bool(near[k] and tcp[2] < FREEZE_Z and k != hk) for k in range(K)]
    meas = pred.copy()
    got = [False] * K
    err = np.full(K, 1e9)
    seen_pred = _seen(f, pred) if PARTIAL_CHECK else np.ones(K, dtype=bool)
    # footprint visibility: centre and 4 points 2 cm out; any unseen -> the container is only partly visible
    offs = np.array([[0.02, 0.0], [-0.02, 0.0], [0.0, 0.02], [0.0, -0.02]])
    fp = _seen(f, (pred[:, None, :] + offs[None, :, :]).reshape(-1, 2)).reshape(K, 4)
    full_view = seen_pred & fp.all(1)
    if len(P):
        d2 = ((P[:, None, :] - pred[None, :, :]) ** 2).sum(-1)
        if hk >= 0:
            d2[:, hk] = 1e9
        a = d2.argmin(1)
        dist = np.sqrt(d2[np.arange(len(P)), a])
        for k in range(K):
            if k == hk or frozen[k]:
                continue
            sel = (a == k) & (dist < R_ASSIGN)
            if int(sel.sum()) < N_MIN:
                continue
            nw = int((sel & (cam > 0.5)).sum())
            nf = int(sel.sum()) - nw
            if DOMINANT and nw >= N_MIN and nw >= 2 * nf:
                sel = sel & (cam > 0.5)
            elif DOMINANT and nf >= N_MIN and nf >= 2 * nw:
                sel = sel & (cam < 0.5)
            c0 = P[sel].mean(0)
            c1, n = _mean_shift(P[sel], c0, MS_R, 4)
            if n < SUPPORT_FULL and not bool(seen_pred[k]):
                continue   # only a fringe is visible while the predicted centre is hidden: coast
            if n >= N_MIN:
                meas[k] = c1
                got[k] = True
                err[k] = float(np.hypot(c1[0] - pred[k, 0], c1[1] - pred[k, 1]))
    # exclusivity: two containers cannot share one blob
    order = [k for k in np.argsort(err) if got[k]]
    kept = [k for k in range(K) if frozen[k] or k == hk]
    clashed = set()
    for k in order:
        clash = any(math.hypot(meas[k, 0] - meas[j, 0], meas[k, 1] - meas[j, 1]) < SEP_MIN for j in kept)
        if clash:
            if dbg is not None:
                dbg.append(("clash", k))
            got[k] = False
            meas[k] = pred[k]
            clashed.add(k)
        else:
            kept.append(k)
    free_k = [k for k in range(K) if not got[k] and not frozen[k] and k != hk]
    lost = []
    if free_k:
        vis = _seen(f, pred[free_k])
        for i, k in enumerate(free_k):
            crowd = any(math.hypot(pred[k, 0] - meas[j, 0], pred[k, 1] - meas[j, 1]) < SEP_MIN for j in kept)
            if bool(vis[i]) or crowd:
                lost.append(k)
    # unexplained blobs -> lost / hidden containers
    found = set()
    if free_k and len(P) >= REACQ_MIN:
        free = np.ones(len(P), dtype=bool)
        for j in kept:
            free &= np.hypot(P[:, 0] - meas[j, 0], P[:, 1] - meas[j, 1]) > 0.06
        Q = P[free]
        blobs = []
        if len(Q) >= REACQ_MIN:
            Q3 = np.concatenate([Q, np.zeros((len(Q), 1))], 1)
            for idx in _grid_components(Q3, 0.01, REACQ_MIN, WORK):
                q, n = _mean_shift(Q[idx], Q[idx].mean(0), 0.035)
                ext = max(float(np.ptp(Q[idx, 0])), float(np.ptp(Q[idx, 1])))
                sep = all(math.hypot(q[0] - meas[j, 0], q[1] - meas[j, 1]) > SEP_MIN + 0.012 for j in kept)
                if n >= REACQ_MIN and ext > 0.025 and sep and math.hypot(q[0] - tcp[0], q[1] - tcp[1]) > 0.08:
                    if n >= SUPPORT_FULL or not PARTIAL_CHECK or bool(_seen(f, [q])[0]):
                        blobs.append(q)
        pairs = []
        for bi, q in enumerate(blobs):
            for k in free_k:
                dd = math.hypot(q[0] - pred[k, 0], q[1] - pred[k, 1])
                lim = min(REACQ_R, 0.08 + 0.012 * miss[k]) if k in lost else min(0.12, 0.06 + 0.006 * miss[k])
                if dd < lim:
                    pairs.append((dd, bi, k))
        pairs.sort()
        ub = set()
        for dd, bi, k in pairs:
            if bi in ub or k in found:
                continue
            ub.add(bi)
            found.add(k)
            if dbg is not None:
                dbg.append(("reacq", k, round(float(pred[k, 0]), 3), round(float(pred[k, 1]), 3), round(float(blobs[bi][0]), 3), round(float(blobs[bi][1]), 3)))
            meas[k] = blobs[bi]
            C[k] = blobs[bi]
            V[k] = 0.0
    # lost and not re-found: park in the nearest area no camera sees (a hidden container is somewhere there)
    park = [k for k in lost if k not in found]
    if park:
        G = _grid_xy()
        G = G[~_seen(f, G)]
        if len(G):
            G = G[~_in_boxes(G, boxes)] if boxes else G
        for k in park:
            if len(G):
                dd = np.hypot(G[:, 0] - pred[k, 0], G[:, 1] - pred[k, 1])
                if len(kept):
                    for j in kept:
                        dd = dd + 1.0 * (np.hypot(G[:, 0] - meas[j, 0], G[:, 1] - meas[j, 1]) < SEP_MIN)
                g = int(dd.argmin())
                if dd[g] < PARK_MAX:
                    if dbg is not None:
                        dbg.append(("park", k, round(float(pred[k, 0]), 3), round(float(pred[k, 1]), 3), round(float(G[g][0]), 3), round(float(G[g][1]), 3)))
                    pred[k] = G[g]
            V[k] = 0.0
    for k in range(K):
        if k in found:
            miss[k] = 0
            continue
        if frozen[k]:
            V[k] = 0.0
            miss[k] = 0
        elif k == hk:
            V[k] = 0.0
            C[k] = pred[k]
            miss[k] = 0
        elif got[k]:
            step = meas[k] - C[k]
            sp = float(np.hypot(step[0], step[1]))
            if sp > 0.03:
                step = step * (0.03 / sp)
            if PARTIAL_CHECK and not bool(full_view[k]):
                # part of the footprint is hidden (occluder, arm, image border): the centroid is biased
                C[k] = pred[k] + PARTIAL_GAIN * (meas[k] - pred[k])
                V[k] = 0.95 * V[k]
                miss[k] = 0
                continue
            V[k] = 0.5 * V[k] + 0.5 * step
            sv = float(np.hypot(V[k, 0], V[k, 1]))
            if sv > V_MAX:
                V[k] = V[k] * (V_MAX / sv)
            C[k] = C[k] + step
            miss[k] = 0
        else:
            C[k] = pred[k]
            V[k] = (CLASH_DECAY if k in clashed else 0.9) * V[k]
            miss[k] = miss[k] + 1
    return C, V, miss


def _buttons(f, boxes):
    """[x, y, cap_top_z, npts] of button caps (low objects behind the cubes, x -0.30..-0.12), fused front + wrist
    points; components closer than 5 cm are one button; sorted by descending y."""
    pts = []
    for name in ("front", "wrist"):
        c = _cam(f, name)
        if c is None:
            continue
        Wp, z, ok, rgb = c
        m = ok & (z > 0.1) & (Wp[..., 2] > 0.004) & (Wp[..., 2] < 0.05)
        m &= (Wp[..., 0] > -0.30) & (Wp[..., 0] < -0.12) & (np.abs(Wp[..., 1]) < 0.3)
        P = Wp[m]
        if len(P):
            pts.append(P)
    if not pts:
        return []
    P = np.concatenate(pts, 0)
    P = P[~_in_boxes(P, boxes)]
    groups = []
    for idx in _grid_components(P, 0.006, 30, (-0.31, -0.11, -0.31, 0.31)):
        Q = P[idx]
        cx, cy = float(Q[:, 0].mean()), float(Q[:, 1].mean())
        hit = None
        for g in groups:
            if math.hypot(g[0] - cx, g[1] - cy) < 0.05:
                hit = g
                break
        if hit is None:
            groups.append([cx, cy, Q])
        else:
            hit[2] = np.concatenate([hit[2], Q], 0)
    out = []
    for cx, cy, Q in groups:
        ex = float(np.ptp(Q[:, 0]))
        ey = float(np.ptp(Q[:, 1]))
        top = float(np.percentile(Q[:, 2], 97))
        if ex > 0.10 or ey > 0.10 or top < 0.022:
            continue
        cap = Q[Q[:, 2] > top - 0.006]
        out.append([float(cap[:, 0].mean()), float(cap[:, 1].mean()), top, int(len(Q))])
    out.sort(key=lambda b: -b[3])
    out = out[:2]
    out.sort(key=lambda b: -b[1])
    return out


def _held_rule(f):
    """Gripper state from fingers: 'grip' (closed on an object near the table), 'open', 'closed' (empty) or 'mid'."""
    fs = float(np.sum(np.asarray(getattr(f, "fingers", [0.04, 0.04]), dtype=np.float64)))
    if fs >= 0.075:
        return "open"
    if fs < 0.006:
        return "closed"
    if 0.010 < fs < 0.072:
        return "grip"
    return "mid"


def _replay(frames, mem, dbg=None):
    """Consume new execution frames: record cubes, initialise containers when they appear, then track them,
    following the held container with the TCP; updates motion statistics."""
    for f in frames:
        if getattr(f, "phase", "exec") == "demo":
            continue
        st = int(getattr(f, "step", 0))
        if mem["last_step"] is not None and mem["last_step"] >= 0 and st <= mem["last_step"]:
            continue
        mem["last_step"] = st
        mem["frames_seen"] += 1
        if mem["boxes"] is None:
            mem["boxes"] = _detect_obstacles(f)
        boxes = mem["boxes"]
        if len(mem["buttons"]) < 2 and mem["frames_seen"] <= 3:
            bs = _buttons(f, boxes)
            if len(bs) > len(mem["buttons"]):
                mem["buttons"] = [[b[0], b[1], b[2]] for b in bs[:2]]
        tcp = np.asarray(f.tcp, dtype=np.float64)
        if not mem["tracks"]:
            P = _band_points(f, boxes)
            if len(P) < 150:
                cu = _detect_cubes(f, boxes)
                cu = [c for c in cu if all(math.hypot(c[1] - b[0], c[2] - b[1]) > 0.05 for b in mem["buttons"])]
                if len(cu) >= len(mem["cubes"]) and len(cu) > 0:
                    mem["cubes"] = [[c[0], c[1], c[2]] for c in cu]
                continue
            cubes = mem["cubes"] if mem["cubes"] else mem["demo_cubes"]
            C, L = _init_containers(P, cubes or [])
            mem["tracks"] = C
            mem["labels"] = L
            mem["vels"] = [[0.0, 0.0] for _ in C]
            mem["miss"] = [0 for _ in C]
            mem["still_frames"] = 0
            continue
        # held container bookkeeping: a grasp is a finger closure that stalls part-way near the table
        g = _held_rule(f)
        fs = float(np.sum(np.asarray(getattr(f, "fingers", [0.04, 0.04]), dtype=np.float64)))
        prev = mem["grip_prev"]
        mem["grip_prev"] = fs
        hk = mem["held"]
        if hk is None:
            hk = -1
        if hk < 0 and g == "grip" and tcp[2] < 0.11 and prev is not None and prev >= 0 and abs(fs - prev) < 0.0015:
            best, bd = -1, 0.07
            pk = mem["pick_track"]
            for k, c in enumerate(mem["tracks"]):
                d = math.hypot(c[0] - tcp[0], c[1] - tcp[1])
                if pk is not None and k == pk and d < 0.07:
                    best, bd = k, -1.0
                    break
                if d < bd:
                    best, bd = k, d
            hk = best
        elif hk >= 0 and g == "closed":
            hk = -1
        elif hk >= 0 and g == "open":
            # released where the gripper is (tracker centroid convention: grasp point - TRACK_BIAS_V)
            mem["tracks"][hk] = [float(tcp[0]) - TRACK_BIAS_V[0], float(tcp[1]) - TRACK_BIAS_V[1]]
            mem["vels"][hk] = [0.0, 0.0]
            hk = -1
        mem["held"] = hk
        P = _band_points(f, boxes, hk >= 0, True)
        C0 = np.array(mem["tracks"], dtype=np.float64)
        ev = [] if dbg is not None else None
        C, V, miss = _track(f, P, mem["tracks"], mem["vels"], mem["miss"], hk if hk >= 0 else None, boxes, ev)
        if dbg is not None:
            for e in ev:
                dbg.append((st,) + tuple(e))
        sp = np.hypot(C[:, 0] - C0[:, 0], C[:, 1] - C0[:, 1])
        if hk >= 0:
            sp = np.delete(sp, hk)
        sp = np.sort(sp)
        stat = float(sp[:-2].mean()) if len(sp) > 3 else float(sp.mean()) if len(sp) else 0.0
        if stat < STILL_SPEED:
            mem["still_frames"] += 1
        else:
            mem["still_frames"] = 0
        mem["tracks"] = [[float(a), float(b)] for a, b in C]
        mem["vels"] = [[float(a), float(b)] for a, b in V]
        mem["miss"] = [int(m) for m in miss]


def _container_top(f, xy, radius=0.032):
    """Centre XY and yaw (mod pi/2) of the container top face near xy from points at 6.2-8.5 cm
    (wrist + front cameras, gripper excluded); None if too few points."""
    tcp = np.asarray(f.tcp, dtype=np.float64)
    pts = []
    for name in ("wrist", "front"):
        c = _cam(f, name)
        if c is None:
            continue
        Wp, z, ok, rgb = c
        m = ok & (z > 0.03) & (Wp[..., 2] > 0.062) & (Wp[..., 2] < 0.085)
        P = Wp[m]
        if len(P):
            P = P[np.hypot(P[:, 0] - xy[0], P[:, 1] - xy[1]) < radius]
            if len(P):
                d = np.hypot(P[:, 0] - tcp[0], P[:, 1] - tcp[1])
                P = P[~((d < 0.06) & (P[:, 2] > tcp[2] - 0.012))]
            pts.append(P)
    if not pts:
        return None
    T = np.concatenate(pts, 0)
    if len(T) < 25:
        return None
    best = None
    for i in range(30):
        a = i * (math.pi / 2) / 30
        c, s = math.cos(a), math.sin(a)
        u = T[:, 0] * c + T[:, 1] * s
        v = -T[:, 0] * s + T[:, 1] * c
        lu, hu = np.percentile(u, [3, 97])
        lv, hv = np.percentile(v, [3, 97])
        area = (hu - lu) * (hv - lv)
        if best is None or area < best[0]:
            cu, cv = 0.5 * (lu + hu), 0.5 * (lv + hv)
            best = (area, a, cu * c - cv * s, cu * s + cv * c)
    return [float(best[2]), float(best[3]), float(best[1]), int(len(T))]


def _container_yaw(f, xy):
    top = _container_top(f, xy)
    return None if top is None else top[2]


def _revealed(f, x, y, boxes):
    """Colour pixel counts of a cube on the table within 3.5 cm of (x, y) (front + wrist cameras)."""
    counts = {}
    for name in ("front", "wrist"):
        c = _cam(f, name)
        if c is None or c[3] is None:
            continue
        Wp, z, ok, rgb = c
        m = ok & (z > 0.03) & (Wp[..., 2] > 0.004) & (Wp[..., 2] < 0.045)
        m &= np.hypot(Wp[..., 0] - x, Wp[..., 1] - y) < 0.035
        if int(m.sum()) == 0:
            continue
        lab = _classify(rgb)[m]
        for ci in range(len(COLOR_NAMES) - 1):   # white is never trusted (containers are white)
            n = int((lab == ci).sum())
            if n:
                counts[COLOR_NAMES[ci]] = counts.get(COLOR_NAMES[ci], 0) + n
    return counts

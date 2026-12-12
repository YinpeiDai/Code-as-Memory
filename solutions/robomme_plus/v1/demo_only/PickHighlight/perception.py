"""Perception for PickHighlight (RoboMME-Plus): colour-agnostic RGB-D cube detection,
white highlight-disc detection and multi-cube tracking across frames.

All geometry is in world metres (table plane z ~ 0).  Cubes are found by height
(top face z ~ 0.04), not by colour classes, because cube/table colours vary per episode; each
cube's own chromaticity is only used as an identity signature while tracking.
"""

TOP_LO = 0.028        # top-face band of a 4 cm cube (world z, metres)
TOP_HI = 0.055
ROBOT_Z = 0.065       # anything above this is robot (or a lifted cube)
DISC_LO = 0.006       # highlight discs are thin white plates, z ~ 0.012
DISC_HI = 0.0175
DISC_R = 0.05         # disc pixels counted within this radius of a cube centre
TRACK_R = 0.03        # point-to-track assignment radius
X_MIN, X_MAX = -0.42, 0.16     # workspace window (table area in front of the robot)
Y_MIN, Y_MAX = -0.33, 0.33


def _backproject(depth, K, E):
    """Return HxWx3 world points (nan where depth unknown)."""
    H, W = depth.shape
    z = np.asarray(depth).astype(np.float64) / 1000.0
    v, u = np.mgrid[0:H, 0:W].astype(np.float64)
    K = np.asarray(K, dtype=np.float64)
    x = (u - K[0][2]) / K[0][0] * z
    y = (v - K[1][2]) / K[1][1] * z
    pc = np.stack([x, y, z], -1)
    E = np.asarray(E, dtype=np.float64)
    R = E[:, :3]
    t = E[:, 3]
    pw = (pc - t) @ R
    pw[z <= 0] = np.nan
    return pw


def _dilate(mask, r):
    out = mask.copy()
    for _ in range(int(r)):
        m = out.copy()
        m[1:, :] |= out[:-1, :]
        m[:-1, :] |= out[1:, :]
        m[:, 1:] |= out[:, :-1]
        m[:, :-1] |= out[:, 1:]
        out = m
    return out


def _label(mask, max_iter=300):
    """4-connected component labels (0 = background) by min-propagation."""
    H, W = mask.shape
    big = H * W + 10
    lab = np.where(mask, np.arange(1, H * W + 1).reshape(H, W), big).astype(np.int64)
    for _ in range(max_iter):
        old = lab
        m = lab.copy()
        m[1:, :] = np.minimum(m[1:, :], lab[:-1, :])
        m[:-1, :] = np.minimum(m[:-1, :], lab[1:, :])
        m[:, 1:] = np.minimum(m[:, 1:], lab[:, :-1])
        m[:, :-1] = np.minimum(m[:, :-1], lab[:, 1:])
        lab = np.where(mask, m, big)
        if np.array_equal(lab, old):
            break
    lab[~mask] = 0
    return lab


def _cam(frame, cam):
    rgb = getattr(frame, cam + '_rgb', None)
    depth = getattr(frame, cam + '_depth', None)
    K = getattr(frame, cam + '_K', None)
    E = getattr(frame, cam + '_extrinsic', None)
    if rgb is None or depth is None or K is None or E is None:
        return None
    return rgb, depth, K, E


def _top_points(frame, cam, tcp_excl=True, excl=None):
    """Cube top-face pixels seen by `cam` as rows [x, y, cr, cg] (world xy, chromaticity
    r/(r+g+b), g/(r+g+b)), robot pixels removed.  None if the camera is missing."""
    c = _cam(frame, cam)
    if c is None:
        return None
    rgb, depth, K, E = c
    pw = _backproject(depth, K, E)
    z = np.nan_to_num(pw[..., 2], nan=-1.0)
    x = np.nan_to_num(pw[..., 0], nan=9.0)
    y = np.nan_to_num(pw[..., 1], nan=9.0)
    robot = _dilate(z > ROBOT_Z, 3 if cam == 'front' else 2)
    m = (z > TOP_LO) & (z < TOP_HI) & ~robot
    if excl is not None:
        m &= np.hypot(x - excl[0], y - excl[1]) > 0.04
    m &= (x > X_MIN) & (x < X_MAX) & (y > Y_MIN) & (y < Y_MAX)
    if tcp_excl:
        tcp = np.asarray(frame.tcp, dtype=float)
        if tcp[2] < 0.1:
            m &= np.hypot(x - tcp[0], y - tcp[1]) > 0.065
    col = np.asarray(rgb)[m].astype(np.float64)
    tot = np.maximum(col.sum(1), 1.0)
    return np.stack([x[m], y[m], col[:, 0] / tot, col[:, 1] / tot], -1)


def _disc_points(frame, cam):
    """World xy of white highlight-disc pixels (thin raised white plates)."""
    c = _cam(frame, cam)
    if c is None:
        return np.zeros((0, 2))
    rgb, depth, K, E = c
    pw = _backproject(depth, K, E)
    z = np.nan_to_num(pw[..., 2], nan=-1.0)
    im = np.asarray(rgb).astype(np.int32)
    w = (im.min(-1) > 140) & ((im.max(-1) - im.min(-1)) < 50) & (z > DISC_LO) & (z < DISC_HI)
    return np.stack([pw[..., 0][w], pw[..., 1][w]], -1)


def _kmeans2(p, iters=8):
    """Split a point set into two clusters along its main axis (touching cubes)."""
    c = p[:, :2].mean(0)
    q = p[:, :2] - c
    cov = q.T @ q / max(len(q), 1)
    w, v = np.linalg.eigh(cov)
    ax = v[:, -1]
    proj = q @ ax
    a = p[proj < 0].mean(0) if (proj < 0).any() else c
    b = p[proj >= 0].mean(0) if (proj >= 0).any() else c
    a = a[:2]
    b = b[:2]
    for _ in range(iters):
        da = np.hypot(p[:, 0] - a[0], p[:, 1] - a[1])
        db = np.hypot(p[:, 0] - b[0], p[:, 1] - b[1])
        s = da <= db
        if s.all() or (~s).all():
            break
        a = p[s, :2].mean(0)
        b = p[~s, :2].mean(0)
    return [p[s], p[~s]]


def _cluster(pts, min_pts=8, res=0.004):
    """Cluster top-face points into cubes: rasterise at `res` metres and label 4-connected cells.
    Over-long clusters (two touching cubes) are split in two; returns [x, y, npts, cr, cg] per
    cube (chromaticity -1 when the points carry no colour)."""
    if len(pts) == 0:
        return []
    gx = np.floor((pts[:, 0] - X_MIN) / res).astype(int)
    gy = np.floor((pts[:, 1] - Y_MIN) / res).astype(int)
    H = int((X_MAX - X_MIN) / res) + 2
    W = int((Y_MAX - Y_MIN) / res) + 2
    occ = np.zeros((H, W), dtype=bool)
    gx = np.clip(gx, 0, H - 1)
    gy = np.clip(gy, 0, W - 1)
    occ[gx, gy] = True
    lab = _label(occ)
    pl = lab[gx, gy]
    out = []
    for i in np.unique(pl):
        if i == 0:
            continue
        p = pts[pl == i]
        if len(p) < min_pts:
            continue
        ext = max(np.ptp(p[:, 0]), np.ptp(p[:, 1]))
        parts = [p]
        if 0.058 < ext <= 0.115:
            parts = _kmeans2(p)
        elif ext > 0.115:
            continue
        for q in parts:
            if len(q) < min_pts:
                continue
            if q.shape[1] >= 4:
                cr, cg = float(np.median(q[:, 2])), float(np.median(q[:, 3]))
            else:
                cr, cg = -1.0, -1.0
            out.append([float(np.median(q[:, 0])), float(np.median(q[:, 1])), int(len(q)), cr, cg])
    return out


def _merge_close(cubes, dmin=0.028):
    """Merge cluster centres closer than a cube width (one cube split by sparse sampling)."""
    out = []
    for c in sorted(cubes, key=lambda q: -q[2]):
        hit = None
        for o in out:
            if math.hypot(c[0] - o[0], c[1] - o[1]) < dmin:
                hit = o
                break
        if hit is None:
            out.append(list(c))
        else:
            w = hit[2] + c[2]
            hit[0] = (hit[0] * hit[2] + c[0] * c[2]) / w
            hit[1] = (hit[1] * hit[2] + c[1] * c[2]) / w
            hit[2] = w
    return out


def _button_of(frame):
    """Button: grey unsaturated disc, z 0.02-0.045, inside a white square. World xyz or None (wrist then front)."""
    for cam in ('wrist', 'front'):
        c = _cam(frame, cam)
        if c is None:
            continue
        rgb, depth, K, E = c
        pw = _backproject(depth, K, E)
        z = np.nan_to_num(pw[..., 2], nan=-1.0)
        x = np.nan_to_num(pw[..., 0], nan=9.0)
        y = np.nan_to_num(pw[..., 1], nan=9.0)
        im = np.asarray(rgb).astype(np.int32)
        grey = ((im.max(-1) - im.min(-1)) < 18) & (im.min(-1) > 90) & (im.max(-1) < 205)
        m = grey & (z > 0.018) & (z < 0.05) & (x > X_MIN) & (x < X_MAX) & (y > Y_MIN) & (y < Y_MAX)
        if m.sum() < 6:
            continue
        pts = np.stack([x[m], y[m], z[m]], -1)
        cl = _cluster(pts[:, :2], min_pts=6)
        if not cl:
            continue
        best = max(cl, key=lambda q: q[2])
        sel = np.hypot(pts[:, 0] - best[0], pts[:, 1] - best[1]) < 0.025
        p = pts[sel]
        return [float(np.mean(p[:, 0])), float(np.mean(p[:, 1])), float(np.percentile(p[:, 2], 90)), cam]
    return None


def _highlight_scores(frame, cubes, cam, button=None):
    """For each cube [x, y, n], white-disc pixel count and angular cover (of 12 sectors) around it.
    Pixels of the button's white base (within 4.5 cm of the button centre) are ignored."""
    d = _disc_points(frame, cam)
    if len(d) and button is not None:
        d = d[np.hypot(d[:, 0] - button[0], d[:, 1] - button[1]) > 0.045]
    out = []
    for c in cubes:
        if len(d) == 0:
            out.append((0, 0))
            continue
        dd = np.hypot(d[:, 0] - c[0], d[:, 1] - c[1])
        sel = dd < DISC_R
        n = int(sel.sum())
        cover = 0
        if n:
            ang = np.arctan2(d[sel, 1] - c[1], d[sel, 0] - c[0])
            cover = len(set((np.floor((ang + math.pi) / (2 * math.pi) * 12).astype(int) % 12).tolist()))
        out.append((n, cover))
    return out


FRONT_BIAS = (-0.005, 0.002)   # added to front-camera xy: front centroid is ~(+5, -2) mm off the expert grasp point


def _frame_points(frame, cams, excl=None):
    """Top-face points [x, y, cr, cg] from the given cameras, front-camera xy bias removed."""
    pts = []
    for cam in cams:
        p = _top_points(frame, cam, excl=excl)
        if p is None or not len(p):
            continue
        if cam == 'front':
            p = p.copy()
            p[:, 0] += FRONT_BIAS[0]
            p[:, 1] += FRONT_BIAS[1]
        pts.append(p)
    return np.concatenate(pts, 0) if pts else np.zeros((0, 4))


def _visible(frame, pts_xy, cams=('front', 'wrist')):
    """For each world xy (cube top at z=0.04), True if some camera sees that spot with nothing
    raised (robot, lifted cube) anywhere in a window around it, i.e. a cube there would be detected."""
    out = np.zeros(len(pts_xy), dtype=bool)
    if len(pts_xy) == 0:
        return out
    for cam in cams:
        c = _cam(frame, cam)
        if c is None:
            continue
        rgb, depth, K, E = c
        K = np.asarray(K, dtype=float)
        E = np.asarray(E, dtype=float)
        dep = np.asarray(depth)
        H, W = dep.shape
        tcp = np.asarray(frame.tcp, dtype=float)
        for i, p in enumerate(pts_xy):
            if out[i]:
                continue
            if tcp[2] < 0.1 and math.hypot(p[0] - tcp[0], p[1] - tcp[1]) < 0.075:
                continue
            pc = E[:, :3] @ np.array([p[0], p[1], 0.04]) + E[:, 3]
            if pc[2] <= 0.05:
                continue
            u = int(round(K[0][0] * pc[0] / pc[2] + K[0][2]))
            v = int(round(K[1][1] * pc[1] / pc[2] + K[1][2]))
            r = int(max(4, min(25, 0.03 * K[0][0] / pc[2])))
            if u < r or v < r or u >= W - r or v >= H - r:
                continue
            win = dep[v - r:v + r + 1, u - r:u + r + 1].astype(float) / 1000.0
            if (win <= 0).mean() > 0.2:
                continue
            vv, uu = np.mgrid[v - r:v + r + 1, u - r:u + r + 1].astype(float)
            xc = (uu - K[0][2]) / K[0][0] * win
            yc = (vv - K[1][2]) / K[1][1] * win
            pcw = np.stack([xc, yc, win], -1)
            pw = (pcw - E[:, 3]) @ E[:, :3]
            if np.max(pw[..., 2][win > 0]) < ROBOT_Z:
                out[i] = True
    return out


CH_TOL = 0.02        # per-point chromaticity tolerance to a track's colour signature
CH_CLUSTER = 0.015   # cluster-median chromaticity tolerance for re-acquisition


def _norm_track(t):
    t = list(t) + [0] * max(0, 6 - len(t))
    if len(t) < 8:
        t = t[:6] + [-1.0, -1.0]
    return t[:8]


def _track_update(tracks, frame, cams=('front', 'wrist'), excl=None, hold=None):
    """Advance every track one frame.  tracks: list of [x, y, vx, vy, miss, gone, cr, cg]
    (miss = frames since the cube was last clearly seen; gone = unseen frames in which its spot
    was visibly empty; cr, cg = colour signature, -1 unknown).  Points are assigned to the nearest
    predicted centre within TRACK_R among tracks with a compatible colour; a seen track moves to the
    mean of its points (step capped).  An unseen track coasts for a few frames, then freezes.  Two
    tracks closer than a cube width share one cube: the less recently seen one is marked unseen.
    Tracks unseen for >= 4 frames with a visibly empty spot may re-acquire an unclaimed same-colour
    cluster within a radius that grows with the unseen time.  `hold` = index of a cube held by
    the gripper (left unchanged).  Returns (tracks, number of tracks seen)."""
    n = len(tracks)
    if n == 0:
        return tracks, 0
    tracks = [_norm_track(t) for t in tracks]
    P = _frame_points(frame, cams, excl)
    pred = []
    for t in tracks:
        if t[4] <= 3:
            pred.append([t[0] + t[2], t[1] + t[3]])
        else:
            pred.append([t[0], t[1]])
    pred = np.array(pred, dtype=float)
    sig = np.array([[t[6], t[7]] for t in tracks], dtype=float)
    cen = pred.copy()
    cnt = np.zeros(n)
    claimed = np.zeros(len(P), dtype=bool)
    active = [k for k in range(n) if k != hold]
    if len(P) and active:
        S = sig[active]
        CD = np.hypot(P[:, None, 2] - S[None, :, 0], P[:, None, 3] - S[None, :, 1])
        bad = (CD > CH_TOL) & (S[None, :, 0] >= 0)
        for _ in range(2):
            C = cen[active]
            D = np.hypot(P[:, None, 0] - C[None, :, 0], P[:, None, 1] - C[None, :, 1])
            D = np.where(bad, 9.0, D)
            a = np.argmin(D, 1)
            ok = D[np.arange(len(P)), a] < TRACK_R
            # points of a cube with no compatible track still block nearby tracks (no capture)
            claimed = ok
            newc = cen.copy()
            for j, k in enumerate(active):
                s = ok & (a == j)
                cnt[k] = s.sum()
                if cnt[k] >= 4:
                    m = P[s, :2].mean(0)
                    dv = m - pred[k]
                    dn = math.hypot(dv[0], dv[1])
                    if dn > 0.012:
                        m = pred[k] + dv * 0.012 / dn
                    newc[k] = m
            cen = newc
    out = []
    seen = 0
    for k, t in enumerate(tracks):
        c6 = [float(t[6]), float(t[7])]
        if k == hold:
            out.append([float(t[0]), float(t[1]), 0.0, 0.0, 0, 0] + c6)
        elif cnt[k] >= 12:
            vx = 0.5 * (cen[k][0] - t[0]) + 0.5 * (t[2] if t[4] == 0 else 0.0)
            vy = 0.5 * (cen[k][1] - t[1]) + 0.5 * (t[3] if t[4] == 0 else 0.0)
            sp = math.hypot(vx, vy)
            if sp > 0.008:
                vx, vy = vx * 0.008 / sp, vy * 0.008 / sp
            out.append([float(cen[k][0]), float(cen[k][1]), float(vx), float(vy), 0, 0] + c6)
            seen += 1
        elif cnt[k] >= 4 and t[4] <= 3:
            x = 0.6 * pred[k][0] + 0.4 * cen[k][0]
            y = 0.6 * pred[k][1] + 0.4 * cen[k][1]
            out.append([float(x), float(y), float(t[2]) * 0.5, float(t[3]) * 0.5, int(t[4]) + 1, int(t[5])] + c6)
        elif t[4] <= 3:
            out.append([float(pred[k][0]), float(pred[k][1]), float(t[2]) * 0.5, float(t[3]) * 0.5,
                        int(t[4]) + 1, int(t[5])] + c6)
        else:
            out.append([float(t[0]), float(t[1]), 0.0, 0.0, int(t[4]) + 1, int(t[5])] + c6)
    unseen = [k for k in range(n) if out[k][4] > 0 and k != hold]
    if unseen:
        vis = _visible(frame, [out[k][:2] for k in unseen], cams)
        for k, v in zip(unseen, vis):
            if v:
                out[k][5] += 1
    # identity collisions: two tracks on one cube
    for a in range(n):
        for b in range(a + 1, n):
            if a == hold or b == hold:
                continue
            if math.hypot(out[a][0] - out[b][0], out[a][1] - out[b][1]) < 0.024:
                ka, kb = tracks[a][4], tracks[b][4]
                drop = b if ka <= kb else a
                t = tracks[drop]
                out[drop] = [float(t[0]), float(t[1]), 0.0, 0.0, max(int(t[4]) + 1, 4), max(int(t[5]), 3),
                             float(t[6]), float(t[7])]
    # re-acquire unseen tracks with unclaimed same-colour clusters
    cand = [k for k in range(n) if out[k][4] >= 4 and out[k][5] >= 3 and k != hold]
    if cand and len(P):
        rest = P[~claimed]
        if len(rest) >= 15:
            cl = _cluster(rest, min_pts=15, res=0.006)
            for c in sorted(cl, key=lambda q: -q[2]):
                if any(math.hypot(c[0] - out[k][0], c[1] - out[k][1]) < 0.03
                       for k in range(n) if out[k][4] < 4):
                    continue
                best = None
                for k in cand:
                    if out[k][6] >= 0 and c[3] >= 0 and math.hypot(c[3] - out[k][6], c[4] - out[k][7]) > CH_CLUSTER:
                        continue
                    d = math.hypot(c[0] - out[k][0], c[1] - out[k][1])
                    lim = min(0.25, 0.03 + 0.006 * out[k][4])
                    if d < lim and (best is None or d < best[0]):
                        best = (d, k)
                if best is not None:
                    k = best[1]
                    out[k] = [float(c[0]), float(c[1]), 0.0, 0.0, 0, 0, float(out[k][6]), float(out[k][7])]
                    cand.remove(k)
                    if not cand:
                        break
    return out, seen


def _init_cubes(frame, button=None):
    """Initial cube list [x, y, npts, disc_pixels, cover, cr, cg] from wrist + front views."""
    bx = button[:2] if button is not None else None
    P = _frame_points(frame, ('wrist', 'front'), bx)
    cubes = _merge_close(_cluster(P, min_pts=20, res=0.007))
    hw = _highlight_scores(frame, cubes, 'wrist', bx)
    hf = _highlight_scores(frame, cubes, 'front', bx)
    out = []
    for c, a, b in zip(cubes, hw, hf):
        n = a[0] if a[1] >= b[1] else b[0]
        cov = max(a[1], b[1])
        out.append([c[0], c[1], c[2], int(n), int(cov), c[3], c[4]])
    return out


def _tracks_from(cubes):
    """Fresh tracks [x, y, vx, vy, miss, gone, cr, cg] from an _init_cubes list."""
    return [[c[0], c[1], 0.0, 0.0, 0, 0, c[5], c[6]] for c in cubes]


def _is_highlighted(c):
    """Cube [x, y, npts, disc_pixels, cover] stands on a white disc: disc pixels surround it
    (>= 9 of 12 sectors) and there are enough of them.  Demos: highlighted 80-770 px / 10-12 sectors,
    others <= 55 px / <= 4 sectors."""
    return c[4] >= 9 and c[3] >= 40

"""Perception and multi-cube tracking for PickHighlight (RoboMME-Plus).

Cubes (4 cm, any saturated colour) are found as saturated pixels whose back-projected
height is the cube top (~0.04 m).  Both cameras (fixed front + moving wrist) are fused in
world XY.  Highlights are white table discs (~9.5 cm, top z ~0.012) around a cube.
Cubes are shuffled periodically (shell game), so every frame is tracked by mean shift.
"""

TOP_ZMIN = 0.033
TOP_ZMAX = 0.048
SAT_MIN = 30
X_MIN = -0.45          # exclude robot base region
TRACK_R = 0.024        # mean-shift window radius (cube centres stay >= 5.5 cm apart)
MIN_SUPPORT = 6
ANN_IN = 0.027
ANN_OUT = 0.050
HL_COUNT = 25
HL_SECTORS = 8
HL_OFFSET = 0.013
CUBE_OFFSET = (-0.006, -0.001)   # gripper command = perceived cube centre + offset (demo hover->grasp)


def _bp(depth, K, E):
    """World XYZ (H*W x 3) of a depth image, nan where unknown."""
    d = np.asarray(depth).astype(np.float64) / 1000.0
    H, W = d.shape
    K = np.asarray(K, dtype=np.float64)
    E = np.asarray(E, dtype=np.float64)
    v, u = np.mgrid[0:H, 0:W].astype(np.float64)
    x = (u - K[0][2]) / K[0][0] * d
    y = (v - K[1][2]) / K[1][1] * d
    pc = np.stack([x, y, d], -1).reshape(-1, 3)
    pw = (pc - E[:, 3]) @ E[:, :3]
    pw[d.reshape(-1) <= 0] = np.nan
    return pw


def _cam_points(f, cam):
    rgb = getattr(f, cam + '_rgb', None)
    depth = getattr(f, cam + '_depth', None)
    K = getattr(f, cam + '_K', None)
    E = getattr(f, cam + '_extrinsic', None)
    if rgb is None or depth is None or K is None or E is None:
        return None
    pw = _bp(depth, K, E)
    im = np.asarray(rgb).astype(np.int32).reshape(-1, 3)
    mx = im.max(-1)
    mn = im.min(-1)
    sat = mx - mn
    z = pw[:, 2]
    ok = np.isfinite(z) & (pw[:, 0] > X_MIN)
    zz = np.where(ok, z, -1.0)
    cube = ok & (zz > TOP_ZMIN) & (zz < TOP_ZMAX) & (sat > SAT_MIN) & ~((mn > 200) & (sat < 40))
    white = ok & (zz > 0.005) & (zz < 0.022) & (mn > 200) & (sat < 40)
    grey = ok & (zz > 0.024) & (zz < 0.04) & (sat < 20) & (mn > 110) & (mx < 200)
    return pw[cube][:, :2], pw[white][:, :2], pw[grey]


def _frame_points(f, cams=('front', 'wrist')):
    """Fused cube-top XY, white-disc XY and grey (button cap) XYZ points of one frame."""
    cs, ws, gs = [], [], []
    for cam in cams:
        r = _cam_points(f, cam)
        if r is None:
            continue
        cs.append(r[0])
        ws.append(r[1])
        gs.append(r[2])
    if not cs:
        return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros((0, 3))
    return np.concatenate(cs, 0), np.concatenate(ws, 0), np.concatenate(gs, 0)


def _cluster(P, min_n=10):
    """Greedy mean-shift clustering of cube-top XY points into cube centres."""
    out = []
    if len(P) == 0:
        return out
    free = np.ones(len(P), dtype=bool)
    for _ in range(60):
        idx = np.flatnonzero(free)
        if len(idx) == 0:
            break
        c = P[idx[0]].copy()
        for _ in range(6):
            sel = np.hypot(P[:, 0] - c[0], P[:, 1] - c[1]) < TRACK_R
            if sel.sum() == 0:
                break
            c = P[sel].mean(0)
        near = np.hypot(P[:, 0] - c[0], P[:, 1] - c[1]) < 0.030
        n = int((near & free).sum())
        free[near] = False
        free[idx[0]] = False
        if n >= min_n and all(math.hypot(c[0] - o[0], c[1] - o[1]) > 0.025 for o in out):
            out.append([float(c[0]), float(c[1])])
    return out


def _shift(P, c, iters=4, r=TRACK_R):
    """Mean-shift a centre estimate onto the cube top points near it; returns (centre, support)."""
    c = np.array(c, dtype=np.float64)
    n = 0
    for _ in range(iters):
        sel = np.hypot(P[:, 0] - c[0], P[:, 1] - c[1]) < r
        n = int(sel.sum())
        if n < MIN_SUPPORT:
            return c, n
        nc = P[sel].mean(0)
        if math.hypot(nc[0] - c[0], nc[1] - c[1]) < 0.0003:
            c = nc
            break
        c = nc
    return c, n


def _held_now(f):
    fing = getattr(f, 'fingers', None)
    if fing is None:
        return False
    w = float(min(fing))
    return 0.008 < w < 0.034


def _track_step(tracks, vel, P, f, held):
    """Update every track with one frame. held = index of cube in the gripper or -1.
    Returns (tracks, vel, moved) where moved = max displacement of supported free tracks."""
    new = []
    nv = []
    sup = []
    moved = 0.0
    tcp = getattr(f, 'tcp', None)
    for i, t in enumerate(tracks):
        if i == held and tcp is not None:
            c = [float(tcp[0]) - CUBE_OFFSET[0], float(tcp[1]) - CUBE_OFFSET[1]]
            new.append(c)
            nv.append([0.0, 0.0])
            sup.append(True)
            continue
        pred = [t[0] + vel[i][0], t[1] + vel[i][1]]
        c, n = _shift(P, pred)
        if n < MIN_SUPPORT:
            c, n = _shift(P, t)
        if n >= MIN_SUPPORT:
            d = [float(c[0]) - t[0], float(c[1]) - t[1]]
            moved = max(moved, math.hypot(d[0], d[1]))
            new.append([float(c[0]), float(c[1])])
            nv.append([0.6 * d[0], 0.6 * d[1]])
            sup.append(True)
        else:
            new.append([t[0], t[1]])
            nv.append([0.0, 0.0])
            sup.append(False)
    # resolve merged tracks: the one that moved more is re-seeded on unexplained points
    for i in range(len(new)):
        for j in range(i + 1, len(new)):
            if math.hypot(new[i][0] - new[j][0], new[i][1] - new[j][1]) < 0.03:
                di = math.hypot(new[i][0] - tracks[i][0], new[i][1] - tracks[i][1])
                dj = math.hypot(new[j][0] - tracks[j][0], new[j][1] - tracks[j][1])
                k = i if di > dj else j
                if k == held:
                    k = j if k == i else i
                new[k] = [tracks[k][0], tracks[k][1]]
                nv[k] = [0.0, 0.0]
    return new, nv, moved


def _highlight_flags(tracks, W):
    """Per track: True when a full white disc surrounds it in this frame."""
    out = []
    for t in tracks:
        if len(W) == 0:
            out.append(False)
            continue
        dx = W[:, 0] - t[0]
        dy = W[:, 1] - t[1]
        d = np.hypot(dx, dy)
        sel = (d > ANN_IN) & (d < ANN_OUT)
        n = int(sel.sum())
        if n < HL_COUNT:
            out.append(False)
            continue
        ang = np.arctan2(dy[sel], dx[sel])
        bins = np.floor((ang + math.pi) / (2 * math.pi) * 12).astype(int) % 12
        cnt = np.bincount(bins, minlength=12)
        sectors = int((cnt >= 2).sum())
        off = math.hypot(float(dx[sel].mean()), float(dy[sel].mean()))
        out.append(sectors >= HL_SECTORS and off < HL_OFFSET)
    return out


def _button_from(G):
    """Button cap centre from grey points (top z ~0.034)."""
    if len(G) < 8:
        return None
    c = np.median(G[:, :2], 0)
    for _ in range(3):
        sel = np.hypot(G[:, 0] - c[0], G[:, 1] - c[1]) < 0.03
        if sel.sum() < 8:
            return None
        c = np.median(G[sel][:, :2], 0)
    return [float(c[0]), float(c[1])]


def _yaw_of(pts):
    """Edge angle of a square footprint in [-pi/4, pi/4) by minimum-area box over 2-degree steps."""
    p = pts - pts.mean(0)
    best, best_a = None, 0.0
    for k in range(45):
        a = k * math.pi / 90.0
        c, s = math.cos(a), math.sin(a)
        x = p[:, 0] * c + p[:, 1] * s
        y = -p[:, 0] * s + p[:, 1] * c
        area = float(np.ptp(x) * np.ptp(y))
        if best is None or area < best:
            best, best_a = area, a
    # refine at 0.5 degree
    base = best_a
    for k in range(-4, 5):
        a = base + k * math.pi / 360.0
        c, s = math.cos(a), math.sin(a)
        x = p[:, 0] * c + p[:, 1] * s
        y = -p[:, 0] * s + p[:, 1] * c
        area = float(np.ptp(x) * np.ptp(y))
        if area < best:
            best, best_a = area, a
    best_a = (best_a + math.pi / 4) % (math.pi / 2) - math.pi / 4
    return best_a


def _cube_yaw(P, c):
    sel = np.hypot(P[:, 0] - c[0], P[:, 1] - c[1]) < 0.03
    if sel.sum() < 15:
        return None
    return _yaw_of(P[sel])


def _run_frames(frames, st):
    """Advance tracking state `st` (dict: tracks, vel, held, votes, hlframes, still, onsets,
    last_step, button) through `frames` in order. Mutates and returns st."""
    for f in frames:
        stp = int(getattr(f, 'step', 0))
        ph = str(getattr(f, 'phase', ''))
        if st.get('last_step') is not None and ph == st.get('last_phase', ph) and stp <= st['last_step'] and st['tracks']:
            continue
        st['last_phase'] = ph
        P, W, G = _frame_points(f)
        st['_P'] = P
        if not st['tracks']:
            st['tracks'] = _cluster(P)
            st['vel'] = [[0.0, 0.0] for _ in st['tracks']]
            st['votes'] = [0 for _ in st['tracks']]
        if st.get('button') is None:
            st['button'] = _button_from(G)
        held = st.get('held', -1)
        tcp = getattr(f, 'tcp', None)
        if _held_now(f) and tcp is not None:
            if held < 0 and float(tcp[2]) < 0.06:
                gx = float(tcp[0]) - CUBE_OFFSET[0]
                gy = float(tcp[1]) - CUBE_OFFSET[1]
                best = None
                for i, t in enumerate(st['tracks']):
                    d = math.hypot(t[0] - gx, t[1] - gy)
                    if d < 0.03 and (best is None or d < best[0]):
                        best = (d, i)
                if best is not None:
                    held = best[1]
        else:
            held = -1
        st['held'] = held
        tr, vel, moved = _track_step(st['tracks'], st['vel'], P, f, held)
        st['tracks'], st['vel'] = tr, vel
        flags = _highlight_flags(tr, W)
        if any(flags):
            st['hlframes'] = st.get('hlframes', 0) + 1
            st['hl_last'] = stp
            for i, fl in enumerate(flags):
                if fl:
                    st['votes'][i] += 1
        if moved > 0.002:
            if st.get('still', 0) >= 8:
                st.setdefault('onsets', []).append(stp)
            st['still'] = 0
            st['moving_last'] = stp
        else:
            st['still'] = st.get('still', 0) + 1
        st['last_step'] = stp
    return st

"""Perception for PickHighlight (RoboMME-Plus): colour-agnostic, height-based cube detection
from the static front RGB-D camera, multi-cube tracking through shuffles, highlight-disc detection."""

TOP_LO = 0.0375      # cube top faces sit at z ~0.041 (4 cm cubes)
TOP_HI = 0.047
DISC_LO = 0.0105     # highlight discs are flat 1.2 cm-high plates around a cube
DISC_HI = 0.0145
CAP_LO = 0.026       # button cap top z ~0.033
CAP_HI = 0.0365
WS_X = (-0.50, 0.22)
WS_Y = (-0.40, 0.40)
GATE = 0.035
RING_IN = 0.031
RING_OUT = 0.068
BUTTON_EXCL = 0.06
LOW_TCP_Z = 0.22     # gripper below this height may enter the top band / occlude cubes
TCP_EXCL = 0.065     # drop top-band points this close to a low gripper
FREEZE_R = 0.075     # tracks this close to a low gripper are held, not updated
OCC_FRAC = 0.7       # fewer assigned points than this fraction of the usual count = occluded, hold
SHADOW_R = 0.11      # m; ray-to-arm clearance below which a track counts as occluded
REACQ_MIN = 20       # points in an unexplained cube-sized blob to re-acquire a lost track
REACQ_R = 0.20       # m; max jump for re-acquisition
MIN_SHUFFLE = 12     # frames; shorter motion bursts are treated as perception jitter
MOVE_EPS = 0.002     # per-frame displacement counted as cube motion


def _backproject(depth, K, E):
    """HxWx3 world points (nan where depth unknown)."""
    H, W = depth.shape
    z = depth.astype(np.float64) / 1000.0
    v, u = np.mgrid[0:H, 0:W].astype(np.float64)
    x = (u - K[0][2]) / K[0][0] * z
    y = (v - K[1][2]) / K[1][1] * z
    pc = np.stack([x, y, z], -1)
    R = np.asarray(E, dtype=np.float64)[:, :3]
    t = np.asarray(E, dtype=np.float64)[:, 3]
    pw = (pc - t) @ R
    pw[z <= 0] = np.nan
    return pw


def _world(frame, cam):
    return _backproject(getattr(frame, cam + '_depth'), getattr(frame, cam + '_K'),
                        getattr(frame, cam + '_extrinsic'))


def _band(pw, lo, hi):
    z = pw[..., 2]
    ok = np.isfinite(z)
    zz = np.where(ok, z, -1.0)
    x = np.where(ok, pw[..., 0], 9.0)
    y = np.where(ok, pw[..., 1], 9.0)
    m = (zz > lo) & (zz < hi) & (x > WS_X[0]) & (x < WS_X[1]) & (y > WS_Y[0]) & (y < WS_Y[1])
    return pw[m][:, :2]


def _grid_components(xy, cell=0.008):
    """Connected components of occupied XY cells; returns list of index arrays into xy."""
    if len(xy) == 0:
        return []
    ix = np.floor((xy[:, 0] - WS_X[0]) / cell).astype(int)
    iy = np.floor((xy[:, 1] - WS_Y[0]) / cell).astype(int)
    H = int((WS_X[1] - WS_X[0]) / cell) + 3
    W = int((WS_Y[1] - WS_Y[0]) / cell) + 3
    ix = np.clip(ix, 0, H - 3) + 1
    iy = np.clip(iy, 0, W - 3) + 1
    occ = np.zeros((H, W), bool)
    occ[ix, iy] = True
    big = H * W + 10
    lab = np.where(occ, np.arange(H * W).reshape(H, W), big)
    for _ in range(300):
        m = lab.copy()
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                sh = np.full((H, W), big)
                xs0, xs1 = max(dx, 0), H + min(dx, 0)
                ys0, ys1 = max(dy, 0), W + min(dy, 0)
                sh[xs0:xs1, ys0:ys1] = lab[xs0 - dx:xs1 - dx, ys0 - dy:ys1 - dy]
                m = np.minimum(m, sh)
        m = np.where(occ, m, big)
        if np.array_equal(m, lab):
            break
        lab = m
    pl = lab[ix, iy]
    out = []
    for v in np.unique(pl):
        out.append(np.nonzero(pl == v)[0])
    return out


def _kmeans(xy, k, iters=15):
    # farthest-point init
    c = [xy[0]]
    for _ in range(1, k):
        d = np.min(np.stack([np.hypot(*(xy - cc).T) for cc in c]), 0)
        c.append(xy[int(np.argmax(d))])
    c = np.array(c, dtype=float)
    for _ in range(iters):
        d = np.stack([np.hypot(*(xy - cc).T) for cc in c], 1)
        a = d.argmin(1)
        for j in range(k):
            if (a == j).any():
                c[j] = xy[a == j].mean(0)
    return c, a


def _extent(p):
    if len(p) < 2:
        return 0.0
    c = p - p.mean(0)
    return float(2.0 * np.max(np.hypot(c[:, 0], c[:, 1])))


def _detect_tops(xy, min_pix=12):
    """Cube top-face centres from top-band pixels: grid components, split oversize blobs by k-means."""
    cubes = []
    for idx in _grid_components(xy):
        p = xy[idx]
        if len(p) < min_pix:
            continue
        if _extent(p) <= 0.066:
            cubes.append([float(p[:, 0].mean()), float(p[:, 1].mean()), int(len(p))])
            continue
        for k in range(2, 6):
            c, a = _kmeans(p, k)
            if all(_extent(p[a == j]) <= 0.066 for j in range(k)):
                break
        for j in range(k):
            q = p[a == j]
            if len(q) >= min_pix // 2:
                cubes.append([float(q[:, 0].mean()), float(q[:, 1].mean()), int(len(q))])
    return cubes


def _detect_button(pw, tops):
    """Button cap: points at cap height away from cube tops; returns [x, y] or None."""
    p = _band(pw, CAP_LO, CAP_HI)
    if len(p) == 0:
        return None
    keep = np.ones(len(p), bool)
    for c in tops:
        keep &= np.hypot(p[:, 0] - c[0], p[:, 1] - c[1]) > 0.034
    p = p[keep]
    if len(p) < 6:
        return None
    best = None
    for idx in _grid_components(p):
        q = p[idx]
        if len(q) < 6 or _extent(q) > 0.06:
            continue
        if best is None or len(q) > len(best):
            best = q
    if best is None:
        return None
    return [float(np.median(best[:, 0])), float(np.median(best[:, 1]))]


def _cam_center(E):
    E = np.asarray(E, dtype=np.float64)
    return -E[:, :3].T @ E[:, 3]


def _shadowed(px, py, tcp, cam):
    """True if the front-camera ray to a cube top at (px, py) passes near the gripper/forearm,
    modelled as a vertical segment from the TCP up 0.3 m."""
    if tcp is None or cam is None:
        return False
    P = np.array([px, py, 0.041])
    C = np.asarray(cam, dtype=np.float64)
    d = P - C
    L = float(d @ d)
    for s in (0.0, 0.04, 0.08, 0.12, 0.17, 0.23, 0.30):
        G = np.array([float(tcp[0]), float(tcp[1]), float(tcp[2]) + s])
        u = min(1.0, max(0.0, float((G - C) @ d) / L))
        if float(np.linalg.norm(C + u * d - G)) < SHADOW_R:
            return True
    return False


def _track_step(tracks, xy, tcp=None, cam=None):
    """Update tracks in place-like fashion; tracks: list of [x, y, vx, vy, npix_ref].
    Returns (new_tracks, max_move, n_moving) where n_moving counts tracks displaced > MOVE_EPS."""
    if not tracks:
        return tracks, 0.0, 0
    P = np.array([[t[0] + t[2], t[1] + t[3]] for t in tracks])
    C = P.copy()
    if len(xy) == 0:
        return [[t[0], t[1], 0.0, 0.0, t[4]] for t in tracks], 0.0, 0
    cnt = np.zeros(len(tracks))
    for _ in range(3):
        d = np.stack([np.hypot(xy[:, 0] - c[0], xy[:, 1] - c[1]) for c in C], 1)
        a = d.argmin(1)
        dm = d.min(1)
        newC = C.copy()
        for j in range(len(tracks)):
            sel = (a == j) & (dm < GATE)
            cnt[j] = sel.sum()
            if cnt[j] > 0:
                newC[j] = xy[sel].mean(0)
        C = newC
    out = []
    idle = []
    mv = 0.0
    nu = 0
    for j, t in enumerate(tracks):
        ref = t[4]
        old = np.array([t[0], t[1]])
        frozen = tcp is not None and float(tcp[2]) < LOW_TCP_Z and math.hypot(t[0] - tcp[0], t[1] - tcp[1]) < FREEZE_R
        frozen = frozen or _shadowed(t[0], t[1], tcp, cam)
        if (not frozen) and cnt[j] >= max(10.0, OCC_FRAC * ref):
            new = C[j]
            step = new - old
            n = float(np.hypot(step[0], step[1]))
            if n > 0.025:
                step = step * (0.025 / n)
                new = old + step
            v = 0.5 * np.array([t[2], t[3]]) + 0.5 * step
            if float(np.hypot(step[0], step[1])) > MOVE_EPS:
                nu += 1
            mv = max(mv, float(np.hypot(step[0], step[1])))
            nref = 0.8 * ref + 0.2 * cnt[j]
            out.append([float(new[0]), float(new[1]), float(v[0]), float(v[1]), float(nref)])
        else:
            # occluded / lifted: hold position, decay velocity
            out.append([float(t[0]), float(t[1]), 0.0, 0.0, float(ref)])
            idle.append(j)
    if idle:
        _reacquire(out, idle, xy, C, tcp)
    return out, mv, nu


def _reacquire(out, idle, xy, C, tcp):
    """Cube-sized blobs of top points far from every track are re-assigned to the nearest
    track that received no update this frame (a lost track)."""
    d = np.stack([np.hypot(xy[:, 0] - c[0], xy[:, 1] - c[1]) for c in C], 1).min(1)
    orphan = xy[d >= GATE]
    if len(orphan) < REACQ_MIN:
        return
    blobs = []
    for idx in _grid_components(orphan):
        p = orphan[idx]
        ext = _extent(p)
        if len(p) >= REACQ_MIN and 0.02 <= ext <= 0.066:
            blobs.append(p)
    used = set()
    for p in blobs:
        c = p.mean(0)
        best = None
        for j in idle:
            if j in used:
                continue
            dd = math.hypot(out[j][0] - c[0], out[j][1] - c[1])
            if dd < REACQ_R and (best is None or dd < best[0]):
                best = (dd, j)
        if best is not None:
            j = best[1]
            used.add(j)
            out[j] = [float(c[0]), float(c[1]), 0.0, 0.0, float(len(p))]


def _ring_counts(pw, tracks, button):
    """Highlight-disc points (flat plate around a cube) assigned to each track."""
    p = _band(pw, DISC_LO, DISC_HI)
    res = [0] * len(tracks)
    if len(p) == 0 or not tracks:
        return res
    if button is not None:
        p = p[np.hypot(p[:, 0] - button[0], p[:, 1] - button[1]) > BUTTON_EXCL]
    if len(p) == 0:
        return res
    C = np.array([[t[0], t[1]] for t in tracks])
    d = np.stack([np.hypot(p[:, 0] - c[0], p[:, 1] - c[1]) for c in C], 1)
    a = d.argmin(1)
    dm = d.min(1)
    for j in range(len(tracks)):
        res[j] = int(((a == j) & (dm > RING_IN) & (dm < RING_OUT)).sum())
    return res


def _front_tops(frame):
    """Front-camera world points and cube-top-band XY, with the region under a low gripper removed."""
    pw = _world(frame, 'front')
    xy = _band(pw, TOP_LO, TOP_HI)
    t = frame.tcp
    if len(xy) and float(t[2]) < LOW_TCP_Z:
        xy = xy[np.hypot(xy[:, 0] - t[0], xy[:, 1] - t[1]) > TCP_EXCL]
    return pw, xy


def _init_scene(frame):
    pw, xy = _front_tops(frame)
    tops = _detect_tops(xy)
    button = _detect_button(pw, tops)
    if button is not None:
        tops = [c for c in tops if math.hypot(c[0] - button[0], c[1] - button[1]) > 0.03]
    tracks = [[c[0], c[1], 0.0, 0.0, float(c[2])] for c in tops]
    return tracks, button, pw


def _new_state(tracks, button, hl, starts, ends, moving, quiet, last_step):
    return {'tracks': tracks, 'button': button, 'hl': hl, 'starts': list(starts), 'ends': list(ends),
            'moving': bool(moving), 'quiet': int(quiet), 'active': 0, 'last_step': int(last_step)}


def _feed(st, frame, watch_hl=False):
    """Advance tracking state by one exec frame: tracks, motion (shuffle) start/end, highlight votes."""
    if frame.phase != 'exec' or int(frame.step) <= st['last_step']:
        return
    st['last_step'] = int(frame.step)
    pw, xy = _front_tops(frame)
    if not st['tracks']:
        tr, b, pw0 = _init_scene(frame)
        st['tracks'] = tr
        if st['button'] is None:
            st['button'] = b
        st['hl'] = [0] * len(tr)
    else:
        st['tracks'], mv, nm = _track_step(st['tracks'], xy, frame.tcp, _cam_center(frame.front_extrinsic))
        if nm > 0:
            st['active'] += 1
            st['quiet'] = 0
        else:
            st['active'] = 0
            st['quiet'] += 1
        if not st['moving'] and st['active'] >= 3:
            st['moving'] = True
            st['starts'].append(int(frame.step) - 3)
        elif st['moving'] and st['quiet'] >= 4:
            st['moving'] = False
            if int(frame.step) - 4 - st['starts'][-1] >= MIN_SHUFFLE:
                st['ends'].append(int(frame.step) - 4)
            else:
                st['starts'].pop()   # brief jitter (e.g. arm occlusion), not a shuffle
    if watch_hl and float(frame.tcp[2]) > LOW_TCP_Z:
        rc = _ring_counts(pw, st['tracks'], st['button'])
        st['hl'] = [max(int(a), int(b)) for a, b in zip(st['hl'], rc)]


def _timing(st, default_period=140, default_dur=40):
    """Return (period, duration, next_start_estimate or None) from observed shuffle intervals."""
    s = st['starts']
    e = st['ends']
    per = default_period
    if len(s) >= 2:
        d = [b - a for a, b in zip(s[:-1], s[1:]) if b - a > 40]
        if d:
            per = float(min(d))
    dur = default_dur
    pairs = [b - a for a, b in zip(s, e) if b >= a]
    if pairs:
        dur = float(max(pairs))
    if not s:
        return per, dur, None
    return per, dur, s[-1] + per

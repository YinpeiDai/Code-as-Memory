"""Multi-cube tracker. Cubes swap places periodically (all swapping cubes move together for
~37 steps), so every observed frame (front + wrist) updates every track: prediction ->
nearest-prediction point assignment -> median of assigned points. Motion is only accepted while
a swap is under way (>=2 cubes visibly moving); in quiet periods tracks are static, which makes
them robust to partial occlusion by the arm.
A track is [x, y, vx, vy, hl_score, flags, miss, occluded, npts_ref]; flags bit set:
1 = highlighted, 2 = done (picked and released), 4 = held."""

HL_FLAG = 1
DONE_FLAG = 2
HELD_FLAG = 4
MIN_PTS = 5
REACQ_BASE = 0.05
REACQ_GROW = 0.008
REACQ_MAX = 0.12
REACQ_MIN_PTS = 20
MOVE_EPS = 0.0025
GRIP_EXCL = 0.065     # gripper fingers reach ~0.06 m from the TCP axis when open
ORPHAN_FRAMES = 3
DUP_R = 0.036
FULL_EXT = 0.024


def _tracks_init(cube_xy):
    return [[float(c[0]), float(c[1]), 0.0, 0.0, 0.0, 0, 0, 0, 0.0] for c in cube_xy]


def _visibility(f, xy, cam):
    """For each xy (cube top at z=0.04): 1 = cube-top depth seen, 0 = table seen (cube absent),
    -1 = occluded / out of view / unknown."""
    D = getattr(f, cam + '_depth', None)
    K = getattr(f, cam + '_K', None)
    E = getattr(f, cam + '_extrinsic', None)
    out = -np.ones(len(xy), dtype=int)
    if D is None or K is None or E is None or len(xy) == 0:
        return out
    K = np.asarray(K, dtype=float)
    E = np.asarray(E, dtype=float)
    H, W = D.shape
    for j, p in enumerate(xy):
        pw = np.array([p[0], p[1], 0.04])
        pc = E[:, :3] @ pw + E[:, 3]
        if pc[2] <= 0.05:
            continue
        u = int(round(K[0][0] * pc[0] / pc[2] + K[0][2]))
        v = int(round(K[1][1] * pc[1] / pc[2] + K[1][2]))
        if u < 2 or v < 2 or u >= W - 2 or v >= H - 2:
            continue
        patch = D[v - 1:v + 2, u - 1:u + 2].astype(float) / 1000.0
        patch = patch[patch > 0]
        if len(patch) == 0:
            continue
        m = float(np.median(patch))
        if m < pc[2] - 0.025:
            continue
        out[j] = 1 if m < pc[2] + 0.015 else 0
    return out


def _track_update(tracks, pts, tcp=None, frame=None, excl=0.0, motion=None):
    """Update tracks in place with one frame's fused cube-top points.
    motion: dict {'active': frames since last swap motion (big = quiet)} updated in place.
    Returns number of tracks with a full observation."""
    n = len(tracks)
    if n == 0:
        return 0
    if motion is None:
        motion = {'quiet': 0}
    moving_mode = motion['quiet'] <= 3
    P = np.array([[t[0] + t[2], t[1] + t[3]] for t in tracks], dtype=float)
    active = np.array([not (t[5] & HELD_FLAG) for t in tracks])
    if len(pts):
        Pa = np.where(active[:, None], P, 1e3)
        d = np.linalg.norm(pts[:, None, :] - Pa[None, :, :], axis=2)
        a = d.argmin(1)
        dm = d[np.arange(len(pts)), a]
    else:
        a = np.zeros(0, dtype=int)
        dm = np.zeros(0)
    used = np.zeros(len(pts), dtype=bool)
    unseen = []
    meas = {}
    for i, t in enumerate(tracks):
        if not active[i]:
            if tcp is not None:
                t[0], t[1], t[2], t[3] = float(tcp[0]), float(tcp[1]), 0.0, 0.0
            continue
        ingrip = tcp is not None and excl > 0 and math.hypot(P[i, 0] - tcp[0], P[i, 1] - tcp[1]) < excl + 0.02
        gate = GATE + 0.004 * min(t[6], 5)
        sel = (a == i) & (dm < gate)
        cnt = int(sel.sum())
        if cnt >= MIN_PTS and not ingrip:
            used |= sel
            q = pts[sel]
            m = np.median(q, 0)
            ex = np.percentile(q, 95, axis=0) - np.percentile(q, 5, axis=0)
            full = bool(ex[0] > FULL_EXT and ex[1] > FULL_EXT and abs(m[0] - (q[:, 0].min() + q[:, 0].max()) / 2) < 0.008
                        and abs(m[1] - (q[:, 1].min() + q[:, 1].max()) / 2) < 0.008)
            meas[i] = (m, cnt, full)
        else:
            unseen.append(i)
    # global motion detection from full observations
    nmov = 0
    for i, (m, cnt, full) in meas.items():
        t = tracks[i]
        if full and math.hypot(m[0] - t[0], m[1] - t[1]) > MOVE_EPS:
            nmov += 1
    prev_mov = motion.get('nmov', 0)
    motion['nmov'] = nmov
    if nmov >= 2 and (prev_mov >= 2 or motion['quiet'] == 0):
        motion['quiet'] = 0
        moving_mode = True
    else:
        motion['quiet'] = motion['quiet'] + 1
    nfull = 0
    for i, (m, cnt, full) in meas.items():
        t = tracks[i]
        if moving_mode:
            if full:
                vx = 0.5 * t[2] + 0.5 * (m[0] - t[0])
                vy = 0.5 * t[3] + 0.5 * (m[1] - t[1])
            else:
                vx, vy = t[2], t[3]
            sp = math.hypot(vx, vy)
            if sp > 0.012:
                vx, vy = vx * 0.012 / sp, vy * 0.012 / sp
            t[0], t[1], t[2], t[3] = float(m[0]), float(m[1]), float(vx), float(vy)
        else:
            if full:
                w = 0.5 if math.hypot(m[0] - t[0], m[1] - t[1]) < 0.01 else 1.0
                t[0] = float((1 - w) * t[0] + w * m[0])
                t[1] = float((1 - w) * t[1] + w * m[1])
            t[2], t[3] = 0.0, 0.0
        if full:
            nfull += 1
            t[8] = float(cnt) if t[8] <= 0 else float(0.8 * t[8] + 0.2 * cnt)
        t[6] = 0
    for i in unseen:
        t = tracks[i]
        if moving_mode:
            t[0], t[1] = float(P[i, 0]), float(P[i, 1])
            t[2], t[3] = t[2] * 0.8, t[3] * 0.8
        else:
            t[2], t[3] = 0.0, 0.0
    # duplicate check: two tracks on one cube -> the one that jumped more is wrong
    ids = [i for i in meas]
    for ii in range(len(ids)):
        for jj in range(ii + 1, len(ids)):
            i, j = ids[ii], ids[jj]
            if math.hypot(tracks[i][0] - tracks[j][0], tracks[i][1] - tracks[j][1]) < 0.026:
                ei = math.hypot(tracks[i][0] - P[i, 0], tracks[i][1] - P[i, 1])
                ej = math.hypot(tracks[j][0] - P[j, 0], tracks[j][1] - P[j, 1])
                k = i if ei > ej else j
                tracks[k][0], tracks[k][1] = float(P[k, 0] - tracks[k][2]), float(P[k, 1] - tracks[k][3])
                tracks[k][2], tracks[k][3] = 0.0, 0.0
                if k not in unseen:
                    unseen.append(k)
    if unseen:
        for i in unseen:
            t = tracks[i]
            for j, u in enumerate(tracks):
                if j == i or not active[j]:
                    continue
                if math.hypot(t[0] - u[0], t[1] - u[1]) < 0.036:
                    t[0], t[1] = float(t[0] - t[2]), float(t[1] - t[3])
                    t[2], t[3] = 0.0, 0.0
                    break
        xy = [[tracks[i][0], tracks[i][1]] for i in unseen]
        if frame is not None:
            vf = _visibility(frame, xy, 'front')
            vw = _visibility(frame, xy, 'wrist')
        else:
            vf = np.zeros(len(xy), dtype=int)
            vw = vf
        for j, i in enumerate(unseen):
            t = tracks[i]
            ingrip = tcp is not None and excl > 0 and math.hypot(t[0] - tcp[0], t[1] - tcp[1]) < excl + 0.02
            if ingrip or (vf[j] != 0 and vw[j] != 0):
                t[7] = t[7] + 1
            else:
                t[6] = t[6] + 1
    # re-acquire lost tracks from unexplained blobs
    lost = [i for i, t in enumerate(tracks) if active[i] and t[6] >= 2]
    if lost and len(pts) and (~used).sum() >= REACQ_MIN_PTS:
        rest = pts[~used & (dm > 0.025)]
        for c, cnt, _p in _grid_clusters(rest, REACQ_MIN_PTS):
            near = min(math.hypot(c[0] - t[0], c[1] - t[1]) for t in tracks)
            best = None
            for i in lost:
                t = tracks[i]
                dd = math.hypot(c[0] - t[0], c[1] - t[1])
                lim = min(REACQ_BASE + REACQ_GROW * t[6], REACQ_MAX)
                if dd < lim and (best is None or dd < best[0]):
                    best = (dd, i)
            if best is not None and (near > 0.035 or near >= best[0] - 1e-9):
                t = tracks[best[1]]
                t[0], t[1], t[2], t[3], t[6] = float(c[0]), float(c[1]), 0.0, 0.0, 0
                lost.remove(best[1])
                if not lost:
                    break
    return nfull


def _consistency(state, pts):
    """Quiet-period one-to-one check of tracks against full-frame cube detections. A detection
    that no track explains (orphan) for ORPHAN_FRAMES consecutive frames is given to an unmatched
    track that is a duplicate (another track within DUP_R) or lost."""
    tracks = state['tracks']
    dets = _detect_cubes_xy(pts, REACQ_MIN_PTS)
    if not dets or not tracks:
        state['orphan'] = None
        return
    act = [i for i, q in enumerate(tracks) if not (q[5] & HELD_FLAG)]
    pairs = []
    for i in act:
        for j, dd in enumerate(dets):
            d = math.hypot(tracks[i][0] - dd[0], tracks[i][1] - dd[1])
            if d < 0.03:
                pairs.append((d, i, j))
    pairs.sort()
    mt, md = set(), set()
    for d, i, j in pairs:
        if i in mt or j in md:
            continue
        mt.add(i)
        md.add(j)
    orphans = [dets[j] for j in range(len(dets)) if j not in md
               and min(math.hypot(tracks[i][0] - dets[j][0], tracks[i][1] - dets[j][1]) for i in act) > 0.035]
    if not orphans:
        state['orphan'] = None
        return
    o = orphans[0]
    prev = state.get('orphan')
    if prev is not None and math.hypot(prev[0] - o[0], prev[1] - o[1]) < 0.02:
        cnt = prev[2] + 1
    else:
        cnt = 1
    state['orphan'] = [float(o[0]), float(o[1]), cnt]
    if cnt < ORPHAN_FRAMES:
        return
    cand = []
    for i in act:
        if i in mt and tracks[i][6] < 2:
            continue
        q = tracks[i]
        dup = any(math.hypot(q[0] - tracks[k][0], q[1] - tracks[k][1]) < DUP_R for k in act if k != i)
        if dup or q[6] >= 2:
            cand.append((math.hypot(q[0] - o[0], q[1] - o[1]), i))
    if cand:
        cand.sort()
        q = tracks[cand[0][1]]
        q[0], q[1], q[2], q[3], q[6] = float(o[0]), float(o[1]), 0.0, 0.0, 0
        state['fixes'] = state.get('fixes', 0) + 1
    state['orphan'] = None


def _accumulate_highlight(tracks, dpts, button):
    """Add ring evidence of this frame to each track's hl_score; returns #cubes with a clear ring."""
    if len(dpts) == 0:
        return 0
    cubes = [[t[0], t[1]] for t in tracks]
    sc = _ring_scores(dpts, cubes, button)
    ringed = 0
    for t, s in zip(tracks, sc):
        if s[1] >= 6:
            t[4] = t[4] + float(s[0])
            if s[0] >= 100:
                ringed += 1
    return ringed


def _new_state():
    return {'tracks': [], 'button': None, 'last_key': -1, 'hl_frames': 0, 'hl_gone': 0,
            'hl_done': False, 'frames': 0, 'quiet': 99, 'swaps': [], 'step': 0}


def _process_frames(state, frames):
    """Run perception+tracking over new frames (list of Frame); mutates state."""
    for f in frames:
        st = int(getattr(f, 'step', 0))
        ph = getattr(f, 'phase', 'exec')
        key = (0 if ph == 'demo' else 1) * 100000 + st
        if key <= state['last_key']:
            continue
        state['last_key'] = key
        state['step'] = st
        tcp = getattr(f, 'tcp', None)
        tcp = None if tcp is None else [float(v) for v in tcp]
        c, b, d = _frame_sets(f)
        if not state['tracks']:
            cubes = _detect_cubes_xy(c)
            if len(cubes) >= 2:
                state['tracks'] = _tracks_init(cubes)
                if state['button'] is None:
                    state['button'] = _detect_button_xy(b, cubes)
            continue
        if state['button'] is None:
            state['button'] = _detect_button_xy(b, [[t[0], t[1]] for t in state['tracks']])
        excl = GRIP_EXCL if (tcp is not None and tcp[2] < 0.13) else 0.0
        before = state['quiet']
        mo = {'quiet': state['quiet']}
        mo['nmov'] = state.get('nmov', 0)
        _track_update(state['tracks'], c, tcp, f, excl, mo)
        state['quiet'] = mo['quiet']
        state['nmov'] = mo['nmov']
        if tcp is not None and tcp[2] >= 0.12 and state['quiet'] >= 5 and state['hl_done']:
            _consistency(state, c)
        if state['quiet'] == 0 and before > 10:
            state['swaps'] = (state['swaps'] + [st])[-6:]
        if not state['hl_done']:
            ringed = _accumulate_highlight(state['tracks'], d, state['button'])
            if ringed >= 1:
                state['hl_frames'] += 1
            elif state['hl_frames'] > 0:
                state['hl_gone'] += 1
        state['frames'] += 1


def _finalize_highlight(state, min_avg=120.0):
    nf = max(state['hl_frames'], 1)
    k = 0
    for t in state['tracks']:
        if t[4] / nf >= min_avg:
            t[5] = t[5] | HL_FLAG
            k += 1
    state['hl_done'] = True
    return k

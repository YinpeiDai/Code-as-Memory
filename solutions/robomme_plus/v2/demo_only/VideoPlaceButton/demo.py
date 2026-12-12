"""Instruction-video analysis for VideoPlaceButton on RoboMME-Plus (no imports).

Evidence (assigned demos 0-2): the target discs keep their static sites except during
swap events, in which two discs rotate ~180 deg (clockwise seen from above) about the
midpoint of their sites over ~33 frames and exchange sites; two swaps can run at once.
Other cubes may also be moved in the video (demo 2), so placements are attributed to
the goal-coloured cube by vision. The expert's execution target equals the final site
of the disc on which the goal cube was first placed after the button press.
"""

OPEN_W = 0.032      # per-finger width above which the gripper is open
EMPTY_W = 0.008     # closed with nothing between the fingers (button press)
VAC_FRAC = 0.35     # site support below this fraction of its reference counts as vacant
SUP_IN = 0.025
SUP_OUT = 0.045
OFF_R = 0.05        # target pixels farther than this from every site are 'off-site'
OFF_MIN = 8


def _parse_goal(goal):
    """Return (colour, 'before'|'after') from the goal text."""
    g = (goal or '').lower()
    color = 'red'
    best = 10 ** 9
    for c in ('red', 'green', 'blue'):
        k = g.find(c + ' cube')
        if k < 0:
            k = g.find(c)
        if 0 <= k < best:
            best, color = k, c
    when = 'before' if 'before' in g else 'after'
    return color, when


def _ordinal(goal, when):
    """'first' or 'last' placement relative to the press, from the goal wording."""
    g = (goal or '').lower()
    if 'last' in g or 'final' in g:
        return 'last'
    if 'first' in g:
        return 'first'
    return 'last' if when == 'before' else 'first'


def _finger_w(frame):
    f = getattr(frame, 'fingers', None)
    if f is None:
        return None
    f = np.asarray(f, float).ravel()
    if len(f) == 0 or not np.all(np.isfinite(f)):
        return None
    return float(f.mean())


def _robot_events(frames):
    """Grasp/release pairs and the button press from proprioception, or None."""
    ws, ps = [], []
    for fr in frames:
        w = _finger_w(fr)
        p = getattr(fr, 'tcp', None)
        if w is None or p is None:
            return None
        ws.append(w)
        ps.append(np.asarray(p, float)[:3])
    ws = np.asarray(ws)
    ps = np.asarray(ps)
    if len(ws) < 10 or ws.max() - ws.min() < 0.01:
        return None
    moves = []          # (grasp_index, grasp_xy, release_index, release_xy)
    press = None
    holding = None
    for i in range(len(ws)):
        w = ws[i]
        if holding is None and EMPTY_W <= w < OPEN_W - 0.004 and ps[i][2] < 0.08:
            holding = (i, ps[i][:2].tolist())
        if w < EMPTY_W:
            if press is None and ps[i][2] < 0.08:
                press = i
            holding = None
        if w >= OPEN_W and holding is not None:
            j = i
            while j > 0 and ws[j] >= OPEN_W - 0.004:
                j -= 1
            moves.append((holding[0], holding[1], i, ps[j][:2].tolist()))
            holding = None
    return {'moves': moves, 'press': press, 'ws': ws, 'ps': ps}


def _goal_moved(frames, ev, mv, color, calib):
    """Score (>0 yes, <0 no, 0 unknown) whether move mv carried the goal-colour cube:
    after the release, is the goal cube resting at the release point (gripper lifted)?
    Before the grasp, was it resting at the grasp point?"""
    ws, ps = ev['ws'], ev['ps']
    n = len(frames)
    score = 0
    for lo, hi, xy in ((mv[2] + 3, mv[2] + 140, mv[3]), (mv[0] - 140, mv[0] - 3, mv[1])):
        near = far = 0
        for k in range(max(0, lo), min(n, hi), 6):
            if ps[k][2] < 0.07:
                continue
            c = _detect_cube(frames[k], color, calib)
            if c is None or c[2] > 0.06:
                continue
            d = float(np.hypot(c[0] - CUBE_X_BIAS - xy[0], c[1] - xy[1]))
            if d < 0.035:
                near += 1
            elif d > 0.06:
                far += 1
        if near + far > 0:
            score += 1 if near > far else -1
    return score


def _swap_windows(off_flags, max_gap=4, min_len=3):
    """Group sample indices with off-site target pixels into windows [(start, end)]."""
    wins = []
    start, last = None, None
    for k, f in enumerate(off_flags):
        if f:
            if start is None:
                start = k
            elif k - last > max_gap:
                wins.append((start, last))
                start = k
            last = k
    if start is not None:
        wins.append((start, last))
    return [w for w in wins if w[1] - w[0] + 1 >= min_len]


def _antipodal(offs, si, sj):
    """Per-sample evidence that two discs sit diametrically opposite on the circle through
    sites si, sj (centre = their midpoint). Returns a list of scores (0 = none)."""
    m = (si + sj) / 2.0
    R = float(np.hypot(*(si - sj))) / 2.0
    out = []
    for o in offs:
        if len(o) < 4:
            out.append(0.0)
            continue
        v = o - m
        d = np.sqrt((v ** 2).sum(1))
        ok = np.abs(d - R) < 0.025
        if ok.sum() < 4:
            out.append(0.0)
            continue
        th = np.arctan2(v[ok, 1], v[ok, 0])
        b = ((th + math.pi) / (2 * math.pi) * 36).astype(int) % 36
        h = np.bincount(b, minlength=36)[:36].astype(float)
        h = h + np.roll(h, 1) + np.roll(h, -1)
        out.append(float(np.minimum(h, np.roll(h, 18)).max()))
    return out


def _pair_window(sites, vac, offs, stride):
    """Swap pairs [(i, j, t_mid)] explaining one window. vac: samples x sites booleans."""
    n = len(sites)
    frac = vac.mean(0)
    cand = [i for i in range(n) if frac[i] >= 0.2]
    min_nf = max(3, int(math.ceil(8.0 / stride)))
    scored = []
    for a in range(len(cand)):
        for b in range(a + 1, len(cand)):
            i, j = cand[a], cand[b]
            ev = _antipodal(offs, sites[i], sites[j])
            hit = [k for k, s in enumerate(ev) if s >= 4]
            if len(hit) >= min_nf:
                scored.append((len(hit), sum(ev), i, j, hit[0], hit[-1]))
    scored.sort(key=lambda s: (-s[0], -s[1]))
    chosen = []
    for nf, tot, i, j, t0, t1 in scored:
        ok = True
        for c in chosen:
            share = i in c[:2] or j in c[:2]
            overlap = not (t1 < c[3] - 2 or t0 > c[4] + 2)
            if share and overlap:
                ok = False
        if ok and (not chosen or nf >= 0.3 * chosen[0][5]):
            chosen.append((i, j, (t0 + t1) / 2.0, t0, t1, nf))
    if not chosen:
        strong = [i for i in range(n) if 0.45 <= frac[i] <= 0.95]
        if len(strong) == 2:
            chosen.append((strong[0], strong[1], len(vac) / 2.0, 0, len(vac) - 1, 0))
    chosen.sort(key=lambda c: c[2])
    return [(c[0], c[1], c[2], c[5]) for c in chosen]


def _analyse_video(frames, goal, stride=1):
    """Find the goal target from the instruction video, following target swaps.

    frames: the video frames followed by the current execution frame (static scene).
    Returns a dict with target_xy (current site of the goal target) and diagnostics."""
    color, when = _parse_goal(goal)
    order = _ordinal(goal, when)
    frames = list(frames)
    if len(frames) < 2:
        return None
    calib = None
    for fr in reversed(frames):
        K, E = _cam(fr)
        if K is not None and E is not None:
            calib = (K, E)
            break
    if calib is None:
        return None
    hue_c = _target_hue(frames[-1].front_rgb)
    p_end = _target_points(frames[-1], 1, calib, hue_c)
    sites = [_ring_fit(p_end, c, 0.01)[0] for c, n in _cluster(p_end, CLUSTER_R, 15)]
    if not sites:
        return None
    S = np.asarray(sites, float)
    vid = frames[:-1]
    sel = list(range(0, len(vid), max(1, stride)))

    def stats(fr):
        P = _target_points(fr, 1, calib, hue_c)
        if len(P) == 0:
            return np.zeros(len(S)), P
        d = np.sqrt(((P[:, None, :] - S[None, :, :]) ** 2).sum(2))
        sup = ((d > SUP_IN) & (d < SUP_OUT)).sum(0)
        return sup, P[d.min(1) > OFF_R]

    ref, _ = stats(frames[-1])
    sups, offs = [], []
    for k in sel:
        s, o = stats(vid[k])
        sups.append(s)
        offs.append(o)
    if sups:
        ref = np.maximum(ref, np.percentile(np.asarray(sups), 75, axis=0))
    ref = np.maximum(ref, 10)
    vac = np.asarray([s < VAC_FRAC * ref for s in sups]) if sups else np.zeros((0, len(S)), bool)
    flags = [len(o) >= OFF_MIN for o in offs]
    gap = max(1, int(round(4.0 / max(1, stride))))
    wins = _swap_windows(flags, gap, max(2, int(round(6.0 / max(1, stride)))))
    swaps = []          # (video_frame_index, site_i, site_j)
    for a, b in wins:
        for i, j, tm, nf in _pair_window(S, vac[a:b + 1], offs[a:b + 1], max(1, stride)):
            swaps.append((sel[min(b, a + int(round(tm)))], int(i), int(j), sel[a], sel[b], nf))
    swaps.sort(key=lambda s: s[0])

    ev = _robot_events(vid)
    chosen = None
    method = 'none'
    moves_info = []
    if ev is not None and ev['moves']:
        goal_moves = []
        for mv in ev['moves']:
            sc = _goal_moved(vid, ev, mv, color, calib)
            moves_info.append([mv[0], mv[2], [round(mv[3][0], 3), round(mv[3][1], 3)], sc])
            if sc >= 0:
                goal_moves.append((mv, sc))
        conf = [m for m, sc in goal_moves if sc > 0]
        pool = conf if conf else [m for m, sc in goal_moves]
        press = ev['press']
        if press is not None:
            if when == 'before':
                cand = [m for m in pool if m[2] < press]
            else:
                cand = [m for m in pool if m[2] > press]
        else:
            cand = list(pool)
        if cand:
            m = cand[-1] if order == 'last' else cand[0]
            chosen = (m[2], m[3])
            method = 'proprioception'
    if chosen is None:
        # vision fallback: rests of the goal cube on sites; 'after' -> second rest, 'before' -> first
        rests = []
        for k in sel:
            c = _detect_cube(vid[k], color, calib)
            if c is None or c[2] > 0.06:
                continue
            xy = [c[0] - CUBE_X_BIAS, c[1]]
            d = np.hypot(S[:, 0] - xy[0], S[:, 1] - xy[1])
            j = int(np.argmin(d))
            if d[j] < 0.04 and (not rests or rests[-1][2] != j):
                rests.append((k, xy, j))
        want = 0 if when == 'before' else 1
        if len(rests) > want:
            chosen = (rests[want][0], rests[want][1])
            method = 'vision'
    out = {'color': color, 'when': when, 'order': order, 'hue': hue_c,
           'sites': [[round(float(x), 4) for x in s] for s in S],
           'swaps': [list(s[:3]) for s in swaps], 'moves': moves_info,
           'press': None if ev is None else ev['press']}
    if chosen is None:
        out.update({'target_xy': None, 'method': 'none'})
        return out
    idx, xy = chosen
    d = np.hypot(S[:, 0] - xy[0], S[:, 1] - xy[1])
    site = int(np.argmin(d))
    site0 = site
    for sw in swaps:
        if sw[0] <= idx or sw[4] <= idx:
            continue
        if site == sw[1]:
            site = sw[2]
        elif site == sw[2]:
            site = sw[1]
    out.update({'target_xy': [float(S[site][0]), float(S[site][1])], 'place_xy': xy,
                'place_idx': int(idx), 'site0': site0, 'final_site': site,
                'match_err': float(d[site0]), 'method': method})
    return out

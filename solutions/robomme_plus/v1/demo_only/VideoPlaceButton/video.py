"""Task-video analysis for VideoPlaceButton (no imports).

Evidence (3 assigned demos, see task_analysis.md):
  * The video robot moves cubes between targets and presses a button. Several
    cubes may be moved (demo 2 moves green and red cubes).
  * Target discs are identical and swap places in pairs during the video:
    the two discs travel on an ellipse centred at the pair midpoint, semi-axis
    R = half the pair distance along the pair line and H ~= 0.16 m across it.
    Several pairs may swap simultaneously. The scene at the end of the video
    equals the execution start scene, so only identities are permuted.
  * The expert execution places the goal cube on the disc that held the goal
    cube at its first on-target release after the press, followed through all
    later swaps (matches all 3 demos).
"""

OPEN_W = 0.03        # mean finger width above which the gripper is open
EMPTY_W = 0.008      # closed on nothing (button press)
LOW_Z = 0.08         # TCP height below which a grasp / press happens
SWAP_H = (0.16, 0.14, 0.18, 0.12, 0.20, 0.10, 0.22)   # candidate cross semi-axes, measured value first
ELL_TOL = 0.015      # point-to-ellipse distance for a ring detection to support a swap
WIN_GAP = 6.0        # native steps without off-site discs that end a swap window (observed gaps >= 12)
MERGE_SPAN = 34.0    # one swap keeps discs off-site ~27 steps; repeats of a pair need >= 66 steps
ON_TARGET = 0.045    # a release counts as "on a target" within this distance of a site
ORDINALS = (('first', 0), ('second', 1), ('third', 2), ('fourth', 3), ('last', -1), ('final', -1))


def _parse_goal(goal):
    """Return (colour, relation 'before'|'after', ordinal index or None) from the goal text."""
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
    ordinal = None
    pos = 10 ** 9
    for word, idx in ORDINALS:
        k = g.find(word)
        if 0 <= k < pos:
            pos, ordinal = k, idx
    return color, when, ordinal


def _finger_w(frame):
    f = getattr(frame, 'fingers', None)
    if f is None:
        return None
    f = np.asarray(f, float).ravel()
    if len(f) == 0 or not np.all(np.isfinite(f)):
        return None
    return float(f.mean())


def _robot_events(frames):
    """Releases of held cubes and button presses from proprioception.

    Returns {'releases': [[index, [x, y], colour_or_None]], 'presses': [index]} or None."""
    ws, ps = [], []
    for fr in frames:
        w = _finger_w(fr)
        p = getattr(fr, 'tcp', None)
        if w is None or p is None:
            return None
        ws.append(w)
        ps.append(np.asarray(p, float).ravel()[:3])
    if len(ws) < 10 or max(ws) - min(ws) < 0.01:
        return None
    releases, presses = [], []
    holding = False
    pressed = False
    for i in range(len(ws)):
        w = ws[i]
        z = ps[i][2]
        if EMPTY_W <= w < OPEN_W - 0.002 and z < LOW_Z:
            holding = True
        if w < EMPTY_W:
            if z < LOW_Z and not pressed:
                presses.append(i)
                pressed = True
        if w >= OPEN_W:
            if holding:
                j = i
                while j > 0 and ws[j] >= OPEN_W - 0.002:
                    j -= 1
                col = None
                for k in range(max(0, j - 2), max(-1, j - 15), -1):
                    col = _held_color(frames[k])
                    if col is not None:
                        break
                releases.append([i, [float(ps[j][0]), float(ps[j][1])], col])
            holding = False
            pressed = False
    return {'releases': releases, 'presses': presses}


def _ellipse_dist(S, a, b, P, h):
    """Distance of points P (Nx2) to the swap ellipse of sites a, b with cross semi-axis h."""
    M = (S[a] + S[b]) / 2.0
    d = S[a] - M
    R = float(np.hypot(d[0], d[1]))
    if R < 1e-6:
        return np.full(len(P), 1e9)
    u = d / R
    n = np.array([-u[1], u[0]])
    th = np.linspace(0.0, 2.0 * math.pi, 181)
    curve = M[None, :] + np.cos(th)[:, None] * R * u[None, :] + np.sin(th)[:, None] * h * n[None, :]
    return np.sqrt(((P[:, None, :] - curve[None, :, :]) ** 2).sum(2)).min(1)


def _offsite_rings(pts, S, min_n=15, r=MEANSHIFT_R):
    """Mean-shift modes of disc points seeded only away from every site (moving discs)."""
    pts = np.asarray(pts, float).reshape(-1, 2)
    if len(pts) == 0:
        return []
    dmin = np.sqrt(((pts[:, None, :] - S[None, :, :]) ** 2).sum(2)).min(1)
    seeds = dmin > 0.05
    if int(seeds.sum()) < 5:
        return []
    out = []
    r2 = r * r
    for _ in range(40):
        idx = np.flatnonzero(seeds)
        if len(idx) == 0:
            break
        c0 = pts[int(idx[0])]
        c = c0
        for _ in range(15):
            m = ((pts - c) ** 2).sum(1) < r2
            c2 = pts[m].mean(0)
            if float(np.hypot(c2[0] - c[0], c2[1] - c[1])) < 1e-4:
                c = c2
                break
            c = c2
        m = ((pts - c) ** 2).sum(1) < r2
        seeds[int(idx[0])] = False
        seeds &= ~m
        seeds &= ((pts - c0) ** 2).sum(1) >= (0.5 * r) ** 2
        if int(m.sum()) < min_n:
            continue
        if float(np.hypot(S[:, 0] - c[0], S[:, 1] - c[1]).min()) <= SITE_OFF:
            continue
        if any(float(np.hypot(o[0] - c[0], o[1] - c[1])) < 0.03 for o in out):
            continue
        out.append([float(c[0]), float(c[1])])
    return out


def _frame_times(frames):
    """Native step of every frame (strictly increasing), else the frame index."""
    ts = []
    for k, fr in enumerate(frames):
        v = getattr(fr, 'step', None)
        if not isinstance(v, (int, float)) or isinstance(v, bool):
            return [float(i) for i in range(len(frames))]
        ts.append(float(v))
    for i in range(1, len(ts)):
        if ts[i] <= ts[i - 1]:
            return [float(i) for i in range(len(frames))]
    return ts


def _ring_track(frames, calib, stride=1):
    """Sites from the first frame and off-site ring detections [(index, [x, y])] of the video."""
    p0 = _target_points(frames[0], calib)
    sites = [c for c, n in _detect_rings(p0, 25)]
    mode = 'color'
    if len(sites) < 2:
        # fallback for unexpected target colours: white rings on the table plane
        p0 = _target_points(frames[0], calib, 'white')
        sites = [c for c, n in _detect_rings(p0, 25)]
        mode = 'white'
    S = np.asarray(sites, float).reshape(-1, 2)
    off = []
    if len(S) == 0:
        return S, off, mode
    for k in range(0, len(frames), max(1, stride)):
        for c in _offsite_rings(_target_points(frames[k], calib, mode), S):
            off.append((k, c))
    return S, off, mode


def _swap_windows(off, times, gap):
    """Group off-site detections into windows separated by more than `gap` native steps."""
    wins = []
    for k, c in off:
        tk = times[k]
        if wins and tk - wins[-1][1] <= gap:
            wins[-1][1] = tk
            wins[-1][2].append((tk, c))
        else:
            wins.append([tk, tk, [(tk, c)]])
    return wins


def _select_pairs(S, wins, h, dt=1.0):
    """Greedy per-window choice of disjoint swapping pairs; returns (swaps, explained points).

    A swap is [median time, site a, site b, support, window start, window end] (native steps)."""
    N = len(S)
    pairs = [(a, b) for a in range(N) for b in range(a + 1, N)]
    need1 = max(3.0, 8.0 / dt)
    need2 = max(4.0, 12.0 / dt)
    swaps = []
    total = 0
    for w0, w1, lst in wins:
        fr = np.array([k for k, c in lst], float)
        P = np.array([c for k, c in lst], float).reshape(-1, 2)
        left = np.ones(len(P), bool)
        D = {p: _ellipse_dist(S, p[0], p[1], P, h) < ELL_TOL for p in pairs}
        chosen = []
        while left.sum() >= 3:
            best, bk = None, 0
            for p in pairs:
                if any(p[0] in q or p[1] in q for q in chosen):
                    continue
                k = int((D[p] & left).sum())
                if k > bk:
                    best, bk = p, k
            need = max(need1, 0.3 * float(left.sum())) if not chosen else max(need2, 0.3 * float(left.sum()))
            if best is None or bk < need:
                break
            m = D[best] & left
            chosen.append(best)
            swaps.append([float(np.median(fr[m])), int(best[0]), int(best[1]), bk,
                          float(fr[m].min()), float(fr[m].max())])
            total += bk
            left &= ~m
    swaps.sort(key=lambda s: s[0])
    # an occlusion can split one swap into two windows: merge same-pair fragments spanning <= MERGE_SPAN
    out = []
    for s in swaps:
        dup = None
        for o in out:
            if (o[1], o[2]) == (s[1], s[2]) and s[5] - o[4] <= MERGE_SPAN:
                dup = o
        if dup is not None:
            dup[3] += s[3]
            dup[5] = max(dup[5], s[5])
            dup[0] = 0.5 * (dup[4] + dup[5])
        else:
            out.append(list(s))
    out.sort(key=lambda s: s[0])
    return out, total


def _analyse_swaps(frames, calib, stride=1):
    """Sites (first video frame) and the time-ordered list of pair swaps in the video."""
    S, off, mode = _ring_track(frames, calib, stride)
    times = _frame_times(frames)
    diffs = [times[i + 1] - times[i] for i in range(len(times) - 1)]
    dt = float(np.median(diffs)) * max(1, stride) if diffs else 1.0
    if len(S) < 2:
        return {'sites': S.tolist(), 'swaps': [], 'h': None, 'mode': mode, 'n_off': len(off), 'times': times}
    wins = _swap_windows(off, times, max(WIN_GAP, 1.5 * dt))
    best = None
    for h in SWAP_H:
        sw, tot = _select_pairs(S, wins, h, dt)
        if best is None or tot > best[1] + 2:
            best = (sw, tot, h)
    return {'sites': S.tolist(), 'swaps': best[0], 'h': best[2], 'mode': mode, 'times': times,
            'n_off': len(off), 'explained': best[1], 'n_windows': len(wins), 'dt': dt}


def _follow(site, swaps, after):
    """Site holding, at the end of the video, the disc that was at `site` at frame `after`."""
    cur = int(site)
    for s in swaps:
        if s[0] <= after:
            continue
        if cur == s[1]:
            cur = s[2]
        elif cur == s[2]:
            cur = s[1]
    return cur


def _pick_release(ev, S, color, when, ordinal):
    """The goal release [index, xy, colour, site] chosen by the instruction, or None."""
    if ev is None or len(S) == 0:
        return None, 'no-events'
    rel = []
    for r in ev['releases']:
        d = np.hypot(S[:, 0] - r[1][0], S[:, 1] - r[1][1])
        j = int(np.argmin(d))
        rel.append([r[0], r[1], r[2], j, float(d[j])])
    on = [r for r in rel if r[4] < ON_TARGET]
    mine = [r for r in on if r[2] == color]
    note = 'colour'
    if not mine:
        mine = [r for r in on if r[2] is None]
        note = 'colour-unknown'
    if not mine:
        mine = on
        note = 'any-colour'
    if not mine:
        return None, 'no-on-target-release'
    press = ev['presses'][0] if ev['presses'] else None
    if press is None:
        cand = mine
        note += ' no-press'
    elif when == 'before':
        cand = [r for r in mine if r[0] < press]
    else:
        cand = [r for r in mine if r[0] > press]
    if not cand:
        cand = mine
        note += ' relation-fallback'
    if ordinal is None:
        ordinal = -1 if when == 'before' else 0
    k = ordinal if ordinal < 0 else min(ordinal, len(cand) - 1)
    return cand[k], note


def _analyse_video(frames, goal, stride=1):
    """Goal target from the task video. Returns a dict with target_xy (or None) and diagnostics."""
    color, when, ordinal = _parse_goal(goal)
    frames = list(frames)
    out = {'color': color, 'when': when, 'ordinal': ordinal, 'target_xy': None, 'method': 'none'}
    if len(frames) < 10:
        return out
    calib = None
    for fr in reversed(frames):
        K, E = _cam(fr)
        if K is not None:
            calib = (K, E)
            break
    if calib is None:
        return out
    sw = _analyse_swaps(frames, calib, stride)
    S = np.asarray(sw['sites'], float).reshape(-1, 2)
    out.update({'sites': sw['sites'], 'n_swaps': len(sw['swaps']), 'h': sw['h'], 'mode': sw['mode']})
    if len(S) == 0:
        return out
    ev = _robot_events(frames)
    r, note = _pick_release(ev, S, color, when, ordinal)
    out['note'] = note
    if ev is not None:
        out['press'] = ev['presses'][:1]
        out['releases'] = [[x[0], x[2]] for x in ev['releases']]
    if r is None:
        return out
    times = sw.get('times') or list(range(len(frames)))
    final = _follow(r[3], sw['swaps'], times[r[0]])
    out.update({'release': r[0], 'site0': r[3], 'final_site': final,
                'target_xy': [float(S[final][0]), float(S[final][1])], 'method': 'swap-model'})
    return out

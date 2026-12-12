"""Instruction-video analysis for VideoPlaceButton (no imports).

Proprioception gives grasps, releases and the button press; the front camera gives
cube colours at grasps and target identities (tracked through swaps)."""

OPEN_W = 0.030      # mean finger width above which the gripper is open
EMPTY_W = 0.008     # closed with nothing between the fingers (button press)


def _parse_goal(goal):
    """Return (colour, 'before'|'after', 'first'|'last') from the goal text."""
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
    which = 'last' if ' last' in g else ('first' if 'first' in g else 'any')
    return color, when, which


def _finger_w(frame):
    f = getattr(frame, 'fingers', None)
    if f is None:
        return None
    f = np.asarray(f, float).ravel()
    if len(f) == 0 or not np.all(np.isfinite(f)):
        return None
    return float(f.mean())


def _robot_events(frames):
    """Grasps, releases and button press from proprioception, or None when unavailable.

    grasp: gripper closes on an object (settled width between EMPTY_W and OPEN_W);
    release: gripper opens after holding; press: gripper fully closed (empty)."""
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
    n = len(ws)
    if n < 10 or ws.max() - ws.min() < 0.01:
        return None
    is_open = ws >= OPEN_W
    grasps, releases, presses = [], [], []
    i = 0
    while i < n:
        if not is_open[i] and (i == 0 or is_open[i - 1]):
            j = i
            while j < n and not is_open[j]:
                j += 1
            seg = ws[i:j]
            settle = float(np.median(seg[len(seg) // 2:])) if len(seg) else 0.0
            if settle < EMPTY_W:
                k = i + int(np.argmin(ps[i:j, 2]))
                presses.append({'idx': int(k), 'xy': ps[k, :2].tolist()})
            else:
                grasps.append({'idx': int(i), 'xy': ps[i, :2].tolist(), 'z': float(ps[i, 2])})
                if j < n:
                    releases.append({'idx': int(j), 'xy': ps[j - 1, :2].tolist(), 'z': float(ps[j - 1, 2]),
                                     'grasp': len(grasps) - 1})
            i = j
        else:
            i += 1
    return {'grasps': grasps, 'releases': releases, 'presses': presses}


def _grasp_color(frames, gidx, gxy, calib):
    """Colour of the cube resting near gxy shortly before frame gidx (None if unseen)."""
    best = None
    for back in range(5, 200, 6):
        k = gidx - back
        if k < 0:
            break
        for c in ('red', 'green', 'blue'):
            d = _detect_cube(frames[k], c, calib)
            if d is None or d[2] > 0.06:
                continue
            dist = math.hypot(d[0] - CUBE_X_BIAS - gxy[0], d[1] - gxy[1])
            if dist < 0.035 and (best is None or dist < best[1]):
                best = (c, dist)
        if best is not None:
            return best[0]
    return None


def _vision_rests(cubes, min_run=4):
    """Rest locations (index, xy) of the cube on the table from per-frame detections."""
    rests = []
    run = []
    for i, c in enumerate(cubes):
        ok = c is not None and c[2] < 0.06
        if ok and run and np.hypot(c[0] - cubes[run[-1]][0], c[1] - cubes[run[-1]][1]) < 0.006:
            run.append(i)
        else:
            if len(run) >= min_run:
                rests.append(run)
            run = [i] if ok else []
    if len(run) >= min_run:
        rests.append(run)
    out = []
    for r in rests:
        xy = np.mean([cubes[k][:2] for k in r], 0)
        if out and np.hypot(*(xy - np.asarray(out[-1][1]))) < 0.03:
            continue
        out.append((r[0], xy.tolist()))
    return out


def _pick_release(pool, which, when):
    if not pool:
        return None
    if which == 'last':
        return pool[-1]
    if which == 'first':
        return pool[0]
    return pool[-1] if when == 'before' else pool[0]


def _analyse_video(frames, goal, stride=1):
    """Goal target from the instruction video.

    Finds the release of the goal-coloured cube that the goal refers to (relative to
    the button press), the target identity under it, and that identity's site at the
    end of the video (following every pairwise target swap)."""
    color, when, which = _parse_goal(goal)
    frames = list(frames)
    if not frames:
        return None
    setup = _target_setup(frames[0])
    if setup is None or not setup['sites']:
        return None
    calib = (setup['K'], setup['E'])
    hist = _swap_history(frames, setup, stride)
    sites = hist['sites']
    S = np.asarray(sites)
    out = {'color': color, 'when': when, 'which': which, 'sites': sites, 'tcol': setup['col'],
           'final_owner': hist['final'],
           'swaps': [[sw['start'], [p[:2] for p in sw['pairs']]] for sw in hist['swaps']]}
    ev = _robot_events(frames)
    rel = []
    press = None
    if ev is not None and ev['presses']:
        press = ev['presses'][0]['idx']
        gcols = [_grasp_color(frames, g['idx'], g['xy'], calib) for g in ev['grasps']]
        out['grasp_colors'] = gcols
        for r in ev['releases']:
            c = gcols[r['grasp']]
            if c is not None and c != color:
                continue
            d = np.sqrt(((S - np.asarray(r['xy'])) ** 2).sum(1))
            s = int(np.argmin(d))
            if d[s] > 0.05:
                continue
            rel.append((r['idx'], s))
        out['method'] = 'proprioception'
    else:
        # vision fallback: rests of the goal cube on a site; the press is unknown, so
        # assume one placement precedes it
        cubes = []
        step = max(1, stride * 3)
        idx = list(range(0, len(frames), step))
        for k in idx:
            cubes.append(_detect_cube(frames[k], color, calib))
        for i0, xy in _vision_rests(cubes, max(3, int(round(12.0 / step))))[1:]:
            d = np.sqrt(((S - np.asarray(xy)) ** 2).sum(1))
            s = int(np.argmin(d))
            if d[s] < 0.04 and (not rel or rel[-1][1] != s):
                rel.append((idx[i0], s))
        if rel:
            press = rel[0][0] + 1
        out['method'] = 'vision'
    out['releases'] = rel
    out['press'] = press
    if press is None:
        out['target_xy'] = None
        return out
    pool = [r for r in rel if r[0] < press] if when == 'before' else [r for r in rel if r[0] > press]
    r = _pick_release(pool, which, when)
    if r is None:
        out['target_xy'] = None
        return out
    k, s = r
    ident = _owner_at(hist, k)[s]
    final_site = hist['final'].index(ident)
    out.update({'target_xy': sites[final_site], 'place_site': s, 'ident': ident,
                'final_site': final_site, 'release_idx': k})
    return out

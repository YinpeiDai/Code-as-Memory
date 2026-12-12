"""Instruction-video analysis for VideoPlaceButton (no imports)."""

OPEN_W = 0.032      # per-finger width above which the gripper is open
EMPTY_W = 0.008     # closed with nothing between the fingers (button press)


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


def _finger_w(frame):
    f = getattr(frame, 'fingers', None)
    if f is None:
        return None
    f = np.asarray(f, float).ravel()
    if len(f) == 0 or not np.all(np.isfinite(f)):
        return None
    return float(f.mean())


def _held_color(frame):
    """Colour of the cube between the fingers from the wrist camera (bottom-centre region), or None."""
    rgb = getattr(frame, 'wrist_rgb', None)
    if rgb is None:
        return None
    im = np.asarray(rgb)
    h, w = im.shape[0], im.shape[1]
    roi = im[h // 2:, w // 4:]
    best, bn = None, 0
    for c in ('red', 'green', 'blue'):
        n = int(_cube_mask(roi, c).sum())
        if n > bn:
            best, bn = c, n
    if bn < 0.03 * roi.shape[0] * roi.shape[1]:
        return None
    return best


def _robot_events(frames):
    """Placements and press from proprioception. Returns dict or None when unavailable."""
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
    releases = []          # (index, xy) where a held cube is let go
    press = None
    holding = False
    empty_closed = False
    for i in range(len(ws)):
        w = ws[i]
        if EMPTY_W <= w < OPEN_W - 0.004 and ps[i][2] < 0.08:
            holding = True
        if w < EMPTY_W and press is None:
            empty_closed = True
        if empty_closed and press is None and w < EMPTY_W and ps[i][2] < 0.08:
            press = i
        if w >= OPEN_W:
            if holding:
                j = i
                while j > 0 and ws[j] >= OPEN_W - 0.004:
                    j -= 1
                releases.append((i, ps[j][:2].tolist(), float(ps[j][2]), _held_color(frames[max(0, j - 2)])))
            holding = False
            empty_closed = False
    if press is None:
        return None
    return {'releases': releases, 'press': press}


def _vision_rests(cubes, min_run=4):
    """Rest locations (index, xy) of the cube on the table from per-frame detections.

    A rest is a run of at least min_run samples with the cube still (< 6 mm)."""
    rests = []
    run = []
    for i, c in enumerate(cubes):
        ok = c is not None and c[2] < 0.05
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


def _swap_windows(off_flags, max_gap=6, min_len=3):
    """Group frame indices with off-site purple blobs into windows [(start, end)]."""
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



def _near_target(r, sites, tpos, sel, tol=0.045):
    """True when release r=(index, xy, ...) is within tol of a resting site or a tracked ring."""
    xy = np.asarray(r[1], float)
    if float(np.hypot(*(sites - xy).T).min()) < tol:
        return True
    k = 0
    while k + 1 < len(sel) and sel[k + 1] <= r[0]:
        k += 1
    if 0 < k <= len(tpos):
        Tk = np.asarray(tpos[k - 1][0])
        return float(np.hypot(*(Tk - xy).T).min()) < tol
    return False


def _analyse_video(frames, goal, stride=1):
    """Find the goal target from the instruction video, following the target permutations.

    Sites = ring centres in the first video frame. Every target is tracked through the video
    (tools/tracking.py). The goal placement (cube release before/after the button press, from
    proprioception, else vision) picks the site, hence the target identity resting there; the
    answer is the site where that target rests at the end of the video."""
    color, when = _parse_goal(goal)
    frames = list(frames)
    if not frames:
        return None
    calib = None
    for fr in reversed(frames):
        K, E = _cam(fr)
        if K is not None and E is not None:
            calib = (K, E)
            break
    if calib is None:
        return None
    sel = list(range(0, len(frames), max(1, stride)))
    if sel[-1] != len(frames) - 1:
        sel.append(len(frames) - 1)
    P = _video_peaks([frames[k] for k in sel], calib)
    sites = [[float(p[0]), float(p[1])] for p in P[0] if p[2] >= 0.18]
    if not sites:
        return None
    tpos = []
    out, tlog = _track_targets(P, sites, dbg=tpos)

    ev = _robot_events(frames)
    chosen_idx, chosen_xy, method = None, None, None
    if ev is not None:
        rel = ev['releases']
        if any(r[3] is not None for r in rel):
            rel = [r for r in rel if r[3] == color or r[3] is None]
        before = [r for r in rel if r[0] < ev['press']]
        after = [r for r in rel if r[0] > ev['press']]
        # a placement counts only if it was released onto a target (a site or a travelling ring)
        S0 = np.asarray(sites)
        on_t = [r for r in rel if _near_target(r, S0, tpos, sel)]
        if on_t:
            before = [r for r in on_t if r[0] < ev['press']] or before
            after = [r for r in on_t if r[0] > ev['press']] or after
        r = before[-1] if (when == 'before' and before) else (after[0] if after else None)
        if r is not None:
            chosen_idx, chosen_xy, method = r[0], r[1], 'proprioception'
    if chosen_xy is None:
        cubes = []
        for k in sel:
            cubes.append(_detect_cube(frames[k], color, calib))
        steps = [getattr(fr, 'step', None) for fr in frames[:50]]
        gaps = [b - a for a, b in zip(steps[:-1], steps[1:])
                if isinstance(a, (int, float)) and isinstance(b, (int, float)) and b > a]
        native = float(np.median(gaps)) if gaps else 1.0
        rests = _vision_rests(cubes, max(3, int(round(20.0 / (max(1, stride) * max(1.0, native))))))
        S0 = np.asarray(sites)
        on_site = []
        for k, xy in rests[1:]:
            dd = np.hypot(S0[:, 0] - xy[0], S0[:, 1] - xy[1])
            j = int(np.argmin(dd))
            if dd[j] < 0.04 and (not on_site or on_site[-1][2] != j):
                on_site.append((k, xy, j))
        want = 0 if when == 'before' else 1
        if len(on_site) > want:
            chosen_idx, chosen_xy, method = sel[on_site[want][0]], on_site[want][1], 'vision'
    out_d = {'color': color, 'when': when, 'sites': sites, 'n_targets': len(sites),
             'n_resolved': len(tlog)}
    if chosen_xy is None:
        out_d.update({'target_xy': None, 'method': 'none'})
        return out_d
    S = np.asarray(sites)
    d = np.hypot(S[:, 0] - chosen_xy[0], S[:, 1] - chosen_xy[1])
    site0 = int(np.argmin(d))
    k_sel = 0
    while k_sel + 1 < len(sel) and sel[k_sel + 1] <= chosen_idx:
        k_sel += 1
    trk = None
    if 0 < k_sel <= len(tpos):
        Tk = np.asarray(tpos[k_sel - 1][0])
        dk = np.hypot(Tk[:, 0] - chosen_xy[0], Tk[:, 1] - chosen_xy[1])
        if dk.min() < 0.03 and d[site0] > 0.02:
            trk = int(np.argmin(dk))      # released onto a ring away from any resting site
    if trk is None:
        trk = _track_at_site(out, k_sel, site0)
    final_site = site0
    if trk is not None and out[-1][trk] >= 0:
        final_site = out[-1][trk]
    out_d.update({'target_xy': sites[final_site], 'place_xy': chosen_xy, 'site0': site0,
                  'final_site': final_site, 'track': trk, 'match_err': float(d[site0]),
                  'method': method, 'final_perm': out[-1]})
    return out_d

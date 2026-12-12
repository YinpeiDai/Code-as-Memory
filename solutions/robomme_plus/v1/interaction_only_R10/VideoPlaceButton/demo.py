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


def _parse_ordinal(goal, when):
    """Which placement relative to the button: 0 first, 1 second, 2 third, -1 last.

    Defaults: 'before' -> last placement before the press, 'after' -> first after it."""
    g = ' ' + (goal or '').lower().replace(',', ' ') + ' '
    for word, k in ((' last ', -1), (' final ', -1), (' first ', 0), (' second ', 1), (' third ', 2)):
        if word in g:
            return k
    return -1 if when == 'before' else 0


def _finger_w(frame):
    f = getattr(frame, 'fingers', None)
    if f is None:
        return None
    f = np.asarray(f, float).ravel()
    if len(f) == 0 or not np.all(np.isfinite(f)):
        return None
    return float(f.mean())


def _held_color(frames, i0, i1):
    """Colour of the cube between the fingers, from the wrist camera over frames i0..i1-1.

    The held cube fills the bottom-centre of the wrist image. Returns 'red'/'green'/'blue' or None."""
    cnt = {'red': 0, 'green': 0, 'blue': 0}
    ks = list(range(max(0, i0), max(i0 + 1, i1)))
    if len(ks) > 8:
        ks = ks[::max(1, len(ks) // 8)][:8]
    for k in ks:
        if k >= len(frames):
            break
        im = getattr(frames[k], 'wrist_rgb', None)
        if im is None:
            return None
        im = np.asarray(im)
        h, w = im.shape[0], im.shape[1]
        roi = im[int(0.55 * h):, int(0.3 * w):int(0.8 * w)]
        for c in cnt:
            cnt[c] += int(_cube_mask(roi, c).sum())
    best = max(cnt, key=lambda c: cnt[c])
    return best if cnt[best] > 50 else None


def _robot_events(frames):
    """Placements and press from proprioception. Returns dict or None when unavailable.

    releases: [(index, tcp_xy, z, colour)] where colour is the held cube's colour
    (wrist camera at the grasp; None if unknown); press: index of the button press."""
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
    releases = []          # (index, xy, z, grasp index) where a held cube is let go
    press = None
    holding = False
    grasp_i = None
    empty_closed = False
    for i in range(len(ws)):
        w = ws[i]
        if EMPTY_W <= w < OPEN_W - 0.004 and ps[i][2] < 0.08:
            if not holding:
                grasp_i = i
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
                releases.append((i, ps[j][:2].tolist(), float(ps[j][2]), grasp_i))
            holding = False
            empty_closed = False
    if press is None:
        return None
    out = []
    for i, xy, z, g in releases:
        col = _held_color(frames, g + 3, min(i - 3, g + 40)) if g is not None else None
        out.append((i, xy, z, col))
    return {'releases': out, 'press': press}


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


def _window_tracks(blob_lists, max_jump=0.045, max_gap=3):
    """Link per-frame blob centroids of one window into tracks [[(k, xy), ...], ...]."""
    tracks = []
    active = []
    for k, bl in enumerate(blob_lists):
        cand = []
        for ti in active:
            lk, lc = tracks[ti][-1]
            for ci, c in enumerate(bl):
                d = float(np.hypot(c[0] - lc[0], c[1] - lc[1]))
                if d < max_jump * (k - lk):
                    cand.append((d, ti, ci))
        cand.sort()
        used_t, used_c = set(), set()
        for d, ti, ci in cand:
            if ti in used_t or ci in used_c:
                continue
            tracks[ti].append((k, np.asarray(bl[ci], float)))
            used_t.add(ti)
            used_c.add(ci)
        for ci, c in enumerate(bl):
            if ci not in used_c:
                tracks.append([(k, np.asarray(c, float))])
                active.append(len(tracks) - 1)
        active = [ti for ti in active if k - tracks[ti][-1][0] <= max_gap]
    return [t for t in tracks if len(t) >= 3]


def _pair_window(sites, frac, score, blob_lists, stride=1):
    """Pairs of sites that swap during one window -> [(i, j, how)].

    Candidates are sites vacant for > 30 % of the window. Evidence, strongest first:
    1. a blob track that starts next to candidate i and ends next to candidate j
       (a target travelling from i to j);
    2. blob centroids on the circle centred at the midpoint of i and j with radius half
       their distance (path seen in clean swaps);
    3. the two highest vacancy scores (only when nothing else was found).
    Each site is used once per window."""
    S = np.asarray(sites, float)
    n = len(S)
    cand = [i for i in range(n) if frac[i] > 0.3]
    near = 0.085

    def _site_of(c):
        d = np.hypot(S[:, 0] - c[0], S[:, 1] - c[1])
        i = int(np.argmin(d))
        return i if (d[i] < near and i in cand) else None

    # 1. point symmetry: the two targets of a swap rotate about the pair midpoint, so in a
    #    frame where both are visible their centroids' midpoint is that midpoint
    votes = {}
    for bl in blob_lists:
        for p in range(len(bl)):
            for q in range(p + 1, len(bl)):
                c1 = np.asarray(bl[p], float)
                c2 = np.asarray(bl[q], float)
                m = (c1 + c2) / 2.0
                sep = float(np.hypot(*(c1 - c2)))
                for x in range(len(cand)):
                    for y in range(x + 1, len(cand)):
                        i, j = cand[x], cand[y]
                        mij = (S[i] + S[j]) / 2.0
                        dij = float(np.hypot(*(S[i] - S[j])))
                        if float(np.hypot(*(m - mij))) < 0.015 and sep > 0.5 * dij:
                            votes[(i, j)] = votes.get((i, j), 0) + 1
    out = []
    taken = set()
    for key, v in sorted(votes.items(), key=lambda kv: -kv[1]):
        if key[0] in taken or key[1] in taken or v < 4.0 / max(1, stride):
            continue
        out.append((key[0], key[1], 'sym%d' % v))
        taken.update(key)
    B = np.asarray([c for bl in blob_lists for c in bl], float).reshape(-1, 2)
    used = np.zeros(len(B), bool)
    while len(B):
        best = None
        for x in range(len(cand)):
            for y in range(x + 1, len(cand)):
                i, j = cand[x], cand[y]
                if i in taken or j in taken:
                    continue
                m = (S[i] + S[j]) / 2.0
                r = float(np.hypot(*(S[i] - S[j]))) / 2.0
                dev = np.abs(np.sqrt(((B - m) ** 2).sum(1)) - r)
                ok = (~used) & (dev < max(0.02, 0.15 * r))
                cnt = float(ok.sum()) + 0.01 * (score[i] + score[j])
                if best is None or cnt > best[0]:
                    best = (cnt, i, j, ok)
        need = 3 if not out else max(3, 10.0 / max(1, stride))
        if best is None or best[0] < need:
            break
        out.append((best[1], best[2], 'circle%d' % int(best[0])))
        taken.update([best[1], best[2]])
        used |= best[3]
        if (~used).sum() < 3:
            break
    if not out:
        order = [int(i) for i in np.argsort(-np.asarray(score))]
        if len(order) >= 2 and score[order[1]] > 0.2:
            out.append((order[0], order[1], 'vacancy'))
    return out


def _analyse_video(frames, goal, stride=1):
    """Find the goal target from the instruction video, following target swaps.

    Sites are the ring centres in the first video frame. A swap shows up as purple
    blobs away from every site while two sites are vacant; those two sites exchange
    their target identities. Returns a dict with target_xy (final site of the goal
    target) and diagnostics."""
    color, when = _parse_goal(goal)
    frames = list(frames)
    if not frames:
        return None
    sel = list(range(0, len(frames), max(1, stride)))
    if sel[-1] != len(frames) - 1:
        sel.append(len(frames) - 1)
    calib = None
    for fr in reversed(frames):
        K, E = _cam(fr)
        if K is not None and E is not None:
            calib = (K, E)
            break
    if calib is None:
        return None
    p0 = _target_points(frames[0], 2, calib)
    sites = [_ring_fit(p0, s, 0.01)[0].tolist() for s in _detect_targets(frames[0], calib)]
    if not sites:
        return None
    ref, _ = _site_support(p0, sites)
    ref = np.maximum(ref, 10)
    off_flags, vac, blobs = [], [], []
    for k in sel:
        pts = _target_points(frames[k], 2, calib)
        sup, off = _site_support(pts, sites)
        off_flags.append(len(off) >= 8)
        vac.append(sup < 0.35 * ref)
        if len(off) >= 6:
            blobs.append([c for c, n in _cluster(off, 0.04, 8)])
        else:
            blobs.append([])
    vac = np.asarray(vac)
    wins = _swap_windows(off_flags, max(1, int(round(3.0 / max(1, stride)))), 3)
    swaps = []
    for a, b in wins:
        frac = vac[a:b + 1].mean(0)
        # a site that was already vacant just before the window is occluded (e.g. by the arm), not swapping
        pre = vac[max(0, a - 6):a].mean(0) if a > 0 else np.zeros(len(sites))
        post = vac[b + 1:b + 7].mean(0) if b + 1 < len(sel) else np.zeros(len(sites))
        score = frac - 0.5 * pre - 0.5 * post
        bl = [blobs[k] for k in range(max(0, a - 2), min(len(sel), b + 3))]
        for s1, s2, how in _pair_window(sites, frac, score, bl, stride):
            swaps.append([sel[a], sel[b], s1, s2, how, [round(float(x), 2) for x in score]])

    ev = _robot_events(frames)
    chosen_idx, chosen_xy, method = None, None, None
    if ev is not None:
        rel = ev['releases']
        mine = [r for r in rel if r[3] == color]
        if mine:
            rel = mine
        before = [r for r in rel if r[0] < ev['press']]
        after = [r for r in rel if r[0] > ev['press']]
        group = before if when == 'before' else after
        k = _parse_ordinal(goal, when)
        r = None
        if group:
            r = group[k] if -len(group) <= k < len(group) else group[-1 if k < 0 else len(group) - 1]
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
    out = {'color': color, 'when': when, 'sites': sites, 'swaps': swaps, 'n_targets': len(sites)}
    if chosen_xy is None:
        out.update({'target_xy': None, 'method': 'none'})
        return out
    S = np.asarray(sites)
    d = np.hypot(S[:, 0] - chosen_xy[0], S[:, 1] - chosen_xy[1])
    site0 = int(np.argmin(d))
    # identity of the chosen target is the one at site0 at the time of placement (swaps happen later,
    # but apply only swaps that end after the placement)
    ident = list(range(len(sites)))
    for sw in swaps:
        if sw[1] < chosen_idx:
            ident[sw[2]], ident[sw[3]] = ident[sw[3]], ident[sw[2]]
    target_ident = ident[site0]
    final_site = None
    cur = list(range(len(sites)))
    for sw in swaps:
        cur[sw[2]], cur[sw[3]] = cur[sw[3]], cur[sw[2]]
    for s_i, idn in enumerate(cur):
        if idn == target_ident:
            final_site = s_i
    out.update({'target_xy': sites[final_site], 'place_xy': chosen_xy, 'site0': site0,
                'final_site': final_site, 'match_err': float(d[site0]), 'method': method})
    return out

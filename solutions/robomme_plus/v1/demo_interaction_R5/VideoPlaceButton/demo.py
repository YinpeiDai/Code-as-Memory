"""Instruction-video analysis for VideoPlaceButton (no imports; np and math are supplied).

The video shows cubes being picked and placed on flat ring targets, a button press,
and target pairs exchanging places (each pair moves point-symmetrically about its
midpoint along an ellipse whose lateral half-axis is ~0.16 m). The goal names a cube
colour and which placement relative to the press; the answer is the target identity
that received that placement, followed through every later exchange."""

OPEN_W = 0.032      # per-finger width above which the gripper is open
EMPTY_W = 0.008     # closed with nothing between the fingers (button press)
SWAP_W = 0.16       # lateral half-axis of the exchange path (m), measured on demos 0/1/2
SWAP_PHI = 13       # phase samples per side in (0.5, pi-0.5)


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
    if 'last' in g:
        which = 'last'
    elif 'first' in g:
        which = 'first'
    else:
        which = 'last' if when == 'before' else 'first'
    return color, when, which


def _finger_w(frame):
    f = getattr(frame, 'fingers', None)
    if f is None:
        return None
    f = np.asarray(f, float).ravel()
    if len(f) == 0 or not np.all(np.isfinite(f)):
        return None
    return float(f.mean())


def _gripper_events(frames):
    """Grasp/release segments and the button press from proprioception, or None.

    Returns {'segments': [(grasp_i, release_i, release_xy)], 'press': i}."""
    ws, ps = [], []
    for fr in frames:
        w = _finger_w(fr)
        p = getattr(fr, 'tcp', None)
        if w is None or p is None:
            return None
        ws.append(w)
        ps.append(np.asarray(p, float).ravel()[:3])
    ws = np.asarray(ws)
    ps = np.asarray(ps)
    if len(ws) < 10 or ws.max() - ws.min() < 0.01:
        return None
    segs = []
    press = None
    grasp = None
    empty_closed = False
    for i in range(len(ws)):
        w = ws[i]
        if EMPTY_W <= w < OPEN_W - 0.004 and ps[i][2] < 0.08 and grasp is None:
            grasp = i
        if w < EMPTY_W:
            empty_closed = True
            grasp = None
            if press is None and ps[i][2] < 0.08:
                press = i
        if w >= OPEN_W:
            if grasp is not None:
                j = i
                while j > grasp and ws[j] >= OPEN_W - 0.004:
                    j -= 1
                segs.append((grasp, i, ps[j][:2].tolist()))
            grasp = None
            empty_closed = False
    return {'segments': segs, 'press': press}


def _color_count_near(frame, color, xy, calib, radius=0.035):
    """Pixels of the cube colour whose cube-height back-projection lies within radius of xy."""
    mask = _cube_mask(frame.front_rgb, color)
    vs, us = np.nonzero(mask)
    if len(us) == 0:
        return 0
    K, E = calib
    p = _plane_pts(K, E, us, vs, 0.02)
    return int((((p[:, :2] - np.asarray(xy, float)) ** 2).sum(1) < radius ** 2).sum())


def _segment_color(frames, seg, nxt, calib, colors=('red', 'green', 'blue')):
    """Colour of the cube left at a release: the colour seen most at the release point
    after the arm withdraws (before the next grasp)."""
    g, r, xy = seg
    end = min(len(frames) - 1, nxt if nxt is not None else len(frames) - 1, r + 150)
    best = {c: 0 for c in colors}
    ks = list(range(r + 5, end + 1, 3)) or [min(len(frames) - 1, r)]
    for k in ks:
        for c in colors:
            n = _color_count_near(frames[k], c, xy, calib)
            if n > best[c]:
                best[c] = n
    col = max(colors, key=lambda c: best[c])
    return col if best[col] >= 10 else None, best


def _pair_paths(S, s, p):
    m = (S[s] + S[p]) / 2.0
    a = S[s] - m
    h = float(np.sqrt((a ** 2).sum()))
    nn = np.array([-a[1], a[0]]) / max(h, 1e-6)
    X = []
    for sg in (1.0, -1.0):
        for f in np.linspace(0.5, math.pi - 0.5, SWAP_PHI):
            X.append(m + a * math.cos(f) + sg * SWAP_W * nn * math.sin(f))
    X = np.asarray(X)
    return X, 2 * m - X


def _swap_events(frames, calib, sites, refs, stride=1, rc=None):
    """Detect pairwise exchanges. Returns a list of [start, end, s, p, score] (frame indices
    into `frames`), conflicts resolved per overlapping group by maximum total score."""
    S = np.asarray(sites, float)
    ref = np.asarray(refs, float)
    n = len(S)
    H = {}
    for s in range(n):
        for p in range(s + 1, n):
            H[(s, p)] = _pair_paths(S, s, p)
    runs = {}
    for k in range(0, len(frames), stride):
        P = _ring_points(frames[k], calib, rc)
        if len(P) == 0:
            continue
        d = np.sqrt(((P[:, None, :] - S[None, :, :]) ** 2).sum(2))
        sup = ((d > RING_IN) & (d < RING_OUT)).sum(0)
        vac = sup < 0.35 * ref
        if vac.sum() < 2:
            continue
        off = P[d.min(1) > RING_OUT + 0.004]
        if len(off) < 6:
            continue
        for (s, p), (X1, X2) in H.items():
            if not (vac[s] and vac[p]):
                continue
            c1 = (((off[None, :, :] - X1[:, None, :]) ** 2).sum(2) < 0.045 ** 2).sum(1)
            c2 = (((off[None, :, :] - X2[:, None, :]) ** 2).sum(2) < 0.045 ** 2).sum(1)
            r = (ref[s] + ref[p]) / 2.0
            sc = np.maximum(c1, c2) / r + 0.5 * np.minimum(c1, c2) / r
            j = int(np.argmax(sc))
            if sc[j] > 0.6:
                runs.setdefault((s, p), []).append((k, float(sc[j])))
    cands = []
    gap = 6 * max(1, stride)
    for pr, ks in runs.items():
        cur = [ks[0]]
        for item in ks[1:] + [(10 ** 9, 0.0)]:
            if item[0] - cur[-1][0] > gap:
                cnt = len(cur) * max(1, stride)
                score = sum(c[1] for c in cur) * max(1, stride)
                if cnt >= 8 and score >= 8.0:
                    cands.append([cur[0][0], cur[-1][0], pr[0], pr[1], round(score, 1)])
                cur = [item]
            else:
                cur.append(item)
    cands.sort()
    # group candidates overlapping in time, then pick disjoint pairs with max total score
    groups = []
    for c in cands:
        if groups and c[0] <= max(x[1] for x in groups[-1]):
            groups[-1].append(c)
        else:
            groups.append([c])
    chosen = []
    for gr in groups:
        chosen += _best_subset(gr)
    chosen.sort(key=lambda c: (c[0] + c[1]) / 2.0)
    return chosen


def _conflict(a, b):
    share = len({a[2], a[3]} & {b[2], b[3]}) > 0
    overlap = a[0] <= b[1] and b[0] <= a[1]
    return share and overlap


def _best_subset(gr):
    if len(gr) == 1:
        return gr
    gr = sorted(gr, key=lambda c: -c[4])
    if len(gr) > 14:
        out = []
        for c in gr:
            if all(not _conflict(c, o) for o in out):
                out.append(c)
        return out
    best, best_s = [], -1.0
    m = len(gr)
    for mask in range(1, 1 << m):
        sel = [gr[i] for i in range(m) if mask >> i & 1]
        ok = True
        for i in range(len(sel)):
            for j in range(i + 1, len(sel)):
                if _conflict(sel[i], sel[j]):
                    ok = False
                    break
            if not ok:
                break
        if not ok:
            continue
        s = sum(c[4] for c in sel)
        if s > best_s:
            best, best_s = sel, s
    return best


def _analyse_video(frames, goal, stride=1):
    """Find the goal target from the instruction video, following target exchanges.

    Returns a dict with target_xy (final site of the goal target) and diagnostics."""
    color, when, which = _parse_goal(goal)
    frames = list(frames)
    if len(frames) < 5:
        return None
    calib = None
    for fr in reversed(frames):
        K, E = _cam(fr)
        if K is not None and E is not None:
            calib = (K, E)
            break
    if calib is None:
        return None
    sites, refs, rc = _sites_auto(frames[0], calib)
    if not sites:
        return None
    out = {'color': color, 'when': when, 'which': which, 'n_targets': len(sites),
           'sites': [[round(v, 4) for v in s] for s in sites], 'ring_color': rc}
    events = _swap_events(frames, calib, sites, refs, stride, rc)
    out['swaps'] = [[int(e[0]), int(e[1]), int(e[2]), int(e[3])] for e in events]
    ev = _gripper_events(frames)
    chosen = None
    method = 'none'
    if ev is not None and ev['press'] is not None:
        segs = ev['segments']
        info = []
        cand = []
        for k, sg in enumerate(segs):
            nxt = segs[k + 1][0] if k + 1 < len(segs) else None
            col, _ = _segment_color(frames, sg, nxt, calib)
            info.append([int(sg[0]), int(sg[1]), [round(v, 3) for v in sg[2]], col])
            if col == color or col is None:
                cand.append((sg, col))
        out['segments'] = info
        out['press'] = int(ev['press'])
        pool = [c for c in cand if c[1] == color]
        if not pool:
            pool = cand
        # a placement counts only when it lands on a target site (returns to the cube's
        # start position are not placements on a target)
        S0 = np.asarray(sites, float)
        on = [c for c in pool if float(np.sqrt(((S0 - np.asarray(c[0][2], float)) ** 2).sum(1)).min()) < 0.035]
        if on:
            pool = on
        if when == 'after':
            pool = [c for c in pool if c[0][1] > ev['press']]
        else:
            pool = [c for c in pool if c[0][1] < ev['press']]
        if pool:
            sg = pool[0][0] if which == 'first' else pool[-1][0]
            chosen = (sg[1], sg[2])
            method = 'proprioception'
    out['method'] = method
    if chosen is None:
        out['target_xy'] = None
        return out
    idx, xy = chosen
    S = np.asarray(sites, float)
    d = np.sqrt(((S - np.asarray(xy, float)) ** 2).sum(1))
    site0 = int(np.argmin(d))
    cur = site0
    path = [site0]
    for e in events:
        if (e[0] + e[1]) / 2.0 <= idx:
            continue
        if cur == e[2]:
            cur = e[3]
            path.append(cur)
        elif cur == e[3]:
            cur = e[2]
            path.append(cur)
    out.update({'target_xy': [float(S[cur][0]), float(S[cur][1])], 'place_xy': [round(v, 3) for v in xy],
                'place_idx': int(idx), 'site0': site0, 'final_site': int(cur), 'path': path,
                'match_err': round(float(d[site0]), 4)})
    return out

"""Conditioning-video analysis for VideoPlaceButton (v3 environment).

Targets are concentric rings (colour varies per episode). During the video, pairs of targets
swap places by rotating 180 deg about their common midpoint on the table plane; swaps happen
at any time. The answer is a target *identity*: the target the named cube was placed on
(first after / last before the button press), followed through all swaps to its final slot.
Robot events (grasp / release / press) come from the per-frame proprioceptive state.
"""
import numpy as np
import cv2
from scipy.optimize import linear_sum_assignment

import perception as P

WOOD_H = (5, 24)


def ring_mask(im):
    h = cv2.cvtColor(im, cv2.COLOR_RGB2HSV)
    H, S, V = h[..., 0].astype(int), h[..., 1].astype(int), h[..., 2].astype(int)
    m = (S >= 60) & (S <= 215) & ~((H >= WOOD_H[0]) & (H <= WOOD_H[1])) & (V >= 70)
    m[:20] = False
    return m.astype(np.uint8)


def ring_blobs(im, min_area=25, mask=None):
    m = ring_mask(im) if mask is None else mask
    m = cv2.dilate(m, np.ones((3, 3), np.uint8), iterations=1)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    return np.array([(cen[i][0], cen[i][1], st[i][4]) for i in range(1, n)
                     if st[i][4] >= min_area]).reshape(-1, 3)


def find_slots(im, min_area=100):
    b = ring_blobs(im, min_area)
    return b[:, :2].copy(), b[:, 2].copy()


def w2(u, v):
    return P.pix2world(u, v, 0.0)[:2]


def motion_intervals(masks, ref_mask, thr=30, gap=6):
    big = cv2.dilate(ref_mask, np.ones((7, 7), np.uint8)) > 0
    extra = np.array([int((m.astype(bool) & ~big).sum()) for m in masks])
    mov = extra > thr
    iv = []
    k, N = 0, len(masks)
    while k < N:
        if mov[k]:
            a = k
            last = k
            while k < N and (k - last) <= gap:
                if mov[k]:
                    last = k
                k += 1
            iv.append((a, last))
            k = last + 1
        else:
            k += 1
    return iv, extra


SWAP_B = 0.163  # perpendicular half-excursion of a swap path (m), measured on the demos


def _pair_score(dets, A, B, b, tol):
    M = (A + B) / 2
    r = np.linalg.norm(A - M)
    ax = (A - M) / r
    pe = np.array([-ax[1], ax[0]])
    bins = set()
    used = []
    pts = []
    for k, (t, w) in enumerate(dets):
        q = w - M
        al, pp = float(q @ ax), float(q @ pe)
        rho = np.hypot(al / r, pp / b)
        if abs(rho - 1.0) * min(r, b) < tol:
            ang = np.degrees(np.arctan2(pp / b, al / r)) % 360.0
            bins.add(int(ang // 30))
            used.append(k)
            pts.append((t, ang))
    c = 0.0
    if len(pts) >= 4:
        ts = np.array([p[0] for p in pts], float)
        ph = np.array([(360.0 - p[1]) % 180.0 for p in pts])
        ph2 = np.array([p[1] % 180.0 for p in pts])
        if np.std(ts) > 0 and np.std(ph) > 0:
            c = max(np.corrcoef(ts, ph)[0, 1], np.corrcoef(ts, ph2)[0, 1])
    return len(bins) + 3.0 * c, used


def pair_evidence(dets, slots_w, i, j, tol=0.012):
    """dets: list of (t, world xy). Score of hypothesis 'slots i and j swap': the moving targets
    travel on an ellipse through both slots (semi-axis r along the pair, SWAP_B across)."""
    A, B = slots_w[i], slots_w[j]
    r = np.linalg.norm(A - B) / 2
    if r < 0.02:
        return 0, []
    best = (0, [])
    for b in (SWAP_B, r):
        sc = _pair_score(dets, A, B, b, tol)
        if sc[0] > best[0]:
            best = sc
    return best


def analyse(frames, log=print):
    """frames: list of RGB front images (whole conditioning video, stride 1 preferred).
    Returns dict with slots (pixel), slot world xy, swap list [(t_end, [(i,j),...])]."""
    masks = [ring_mask(im) for im in frames]
    slots, areas = find_slots(frames[0])
    n = len(slots)
    slots_w = np.array([w2(u, v) for u, v in slots]) if n else np.zeros((0, 2))
    log(f'vidan: {len(frames)} frames, {n} slots {np.round(slots).astype(int).tolist()}')
    iv, extra = motion_intervals(masks, masks[0])
    swaps = []
    for a, b in iv:
        dets = []
        for k in range(max(0, a - 2), min(len(frames), b + 3)):
            bl = ring_blobs(None, 25, mask=masks[k])
            for u, v, ar in bl:
                ds = np.hypot(slots[:, 0] - u, slots[:, 1] - v)
                if ds.min() < 5.0:
                    continue  # at rest on a slot (or merged ambiguity)
                dets.append((k, w2(u, v)))
        cands = []
        for i in range(n):
            for j in range(i + 1, n):
                s, used = pair_evidence(dets, slots_w, i, j)
                cands.append((s, i, j, used))
        cands.sort(key=lambda c: -c[0])
        chosen = []
        taken = set()
        covered = set()
        for s, i, j, used in cands:
            if s < 8.5 or i in taken or j in taken:
                continue
            new = [u for u in used if u not in covered]
            if chosen and len(new) < max(4, 0.25 * len(used)):
                continue
            chosen.append((i, j, round(s, 1)))
            taken |= {i, j}
            covered |= set(used)
        unexplained = len(dets) - len(covered)
        log(f'vidan: motion {a}-{b} dets={len(dets)} swaps={chosen} unexplained={unexplained} '
            f'top={[(round(c[0],1), c[1], c[2]) for c in cands[:4]]}')
        if chosen:
            swaps.append((a, b, [(i, j) for i, j, _ in chosen]))
    return {'slots': slots, 'slots_w': slots_w, 'swaps': swaps, 'intervals': iv, 'n_frames': len(frames)}


def identity_perm(info, t):
    """perm[slot] = identity resting at slot after all swaps that ended before frame t.
    Identity k = the target that rested at slot k in frame 0."""
    p = np.arange(len(info['slots']))
    for a, b, pairs in info['swaps']:
        if b < t:
            for i, j in pairs:
                p[i], p[j] = p[j], p[i]
    return p


def final_slot_of(info, ident):
    p = identity_perm(info, 10 ** 9)
    return int(np.nonzero(p == ident)[0][0])


# ---------------- robot events from state sequence ----------------

def robot_events(states, open_w=0.07, low_z=0.07):
    """states: list of 8-D [x,y,z,rx,ry,rz,f1,f2] (or None). Returns list of dict events:
    grasp(t,xy), release(t,xy), press(t,xy)."""
    ev = []
    closed = False
    t_close = None
    for t, s in enumerate(states):
        if s is None:
            continue
        w = float(s[6] + s[7])
        if not closed and w < open_w - 0.01:
            closed = True
            t_close = t
        elif closed and w > open_w:
            closed = False
            ev.append({'t': t, 'kind': 'open', 'xyz': np.array(s[:3], float), 'w': w})
        if closed and t == t_close:
            ev.append({'t': t, 'kind': 'close', 'xyz': np.array(s[:3], float), 'w': w})
    # classify closes: grasp if fingers stop on an object (width settles > 0.02), press otherwise
    out = []
    for k, e in enumerate(ev):
        if e['kind'] == 'close':
            # width a few steps later
            t2 = None
            nxt = ev[k + 1]['t'] if k + 1 < len(ev) else len(states)
            ws = [float(states[q][6] + states[q][7]) for q in range(e['t'], nxt) if states[q] is not None]
            zs = [float(states[q][2]) for q in range(e['t'], nxt) if states[q] is not None]
            wmin = min(ws) if ws else 0.0
            if wmin > 0.02 and e['xyz'][2] < low_z:
                out.append({'t': e['t'], 'kind': 'grasp', 'xyz': e['xyz']})
            elif wmin < 0.015:
                # empty closed gripper: press if it descended low
                if zs and min(zs) < low_z:
                    q = int(np.argmin(zs))
                    tt = [qq for qq in range(e['t'], nxt) if states[qq] is not None][q]
                    out.append({'t': tt, 'kind': 'press', 'xyz': np.array(states[tt][:3], float)})
        else:
            prev_grasp = any(o['kind'] == 'grasp' for o in out[-1:])
            if e['xyz'][2] < low_z and prev_grasp:
                out.append({'t': e['t'], 'kind': 'release', 'xyz': e['xyz']})
    return out


def cube_colour_at(im, xy, max_d=0.035):
    best, bc = max_d, None
    for c in P.all_cubes(im):
        d = float(np.linalg.norm(c['world'] - xy))
        if d < best:
            best, bc = d, c['col']
    return bc


def answer(frames, states, col, when, order=None, log=print):
    """Returns (final slot pixel (u,v), info, why) or (None, info, why)."""
    info = analyse(frames, log=log)
    ev = robot_events(states)
    # attach colours: grasp colour from frame just before grasp; release inherits
    cur = None
    for e in ev:
        if e['kind'] == 'grasp':
            k = max(0, min(len(frames) - 1, e['t'] - 3))
            cur = cube_colour_at(frames[k], e['xyz'][:2])
            e['col'] = cur
        elif e['kind'] == 'release':
            e['col'] = cur
            cur = None
    log('vidan events:', [(e['kind'], e['t'], e.get('col'), np.round(e['xyz'][:2], 3).tolist()) for e in ev])
    presses = [e['t'] for e in ev if e['kind'] == 'press']
    slots = info['slots']
    rel = []
    for e in ev:
        if e['kind'] != 'release':
            continue
        uv = P.world2pix(np.r_[e['xyz'][:2], 0.0])
        d = np.hypot(slots[:, 0] - uv[0], slots[:, 1] - uv[1]) if len(slots) else np.array([1e9])
        j = int(np.argmin(d))
        if d[j] > 12:
            continue  # not on a target
        ident = int(identity_perm(info, e['t'])[j])
        rel.append(dict(e, slot=j, ident=ident))
    log('vidan releases on targets:', [(r['t'], r.get('col'), r['slot'], r['ident']) for r in rel])
    cand = [r for r in rel if col is None or r.get('col') in (col, None)]
    strict = [r for r in rel if r.get('col') == col]
    if strict:
        cand = strict
    if not cand:
        return None, info, 'no releases on targets'
    tp = presses[0] if presses else None
    if when == 'before':
        side = [r for r in cand if tp is None or r['t'] < tp]
        if order is None:
            order = 'last'
    else:
        side = [r for r in cand if tp is None or r['t'] > tp]
        if order is None:
            order = 'first'
    if not side:
        side = cand
    pick = side[0] if order == 'first' else side[-1]
    fs = final_slot_of(info, pick['ident'])
    why = f'press={tp} pick release t={pick["t"]} slot={pick["slot"]} ident={pick["ident"]} -> final slot {fs}'
    log('vidan answer:', why, np.round(slots[fs]).astype(int).tolist())
    return (float(slots[fs][0]), float(slots[fs][1])), info, why

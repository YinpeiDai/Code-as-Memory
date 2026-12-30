"""Conditioning-video analysis from the frame manifest (robot state per frame + front RGB).

Events come from the gripper finger widths in the per-frame state:
  closed interval with a cube between the fingers (width ~0.037) = carry; its end = a place
  closed interval with empty fingers (width ~0)                    = button press
Targets are tracked frame by frame in the front view (they can swap places, orbiting each other),
so a place on target k is mapped to where target k is at the end of the video.
"""
import glob
import json
import os
import re

import cv2
import numpy as np

import perception as P

try:
    from scipy.optimize import linear_sum_assignment
except Exception:  # pragma: no cover
    linear_sum_assignment = None

WS = '/workspace'


def _abs(p):
    return p if os.path.isabs(p) else os.path.join(WS, p)


def find_manifests(hint=None):
    out = []
    if hint:
        out.append(_abs(hint))
    pats = [os.path.join(WS, 'runtime/autonomous_controller/runs/*/frames/sequence_*/manifest.json')]
    cands = []
    for pat in pats:
        cands += glob.glob(pat)
    cands.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    for c in cands:
        if c not in out:
            out.append(c)
    return out


def load_video(manifest_path, log=print):
    """Return (front_images[RGB], states[N,8], frame_indices) of the demo (conditioning) phase."""
    m = json.load(open(manifest_path))
    frames = m.get('frames', [])
    demo = [f for f in frames if str(f.get('phase', '')).lower() in ('demo', 'video', 'conditioning')]
    if not demo:
        demo = frames[:-1] if len(frames) > 1 else frames
    ims, sts, idx = [], [], []
    base = os.path.dirname(manifest_path)
    for f in demo:
        p = None
        for x in f.get('files', []):
            if x.get('camera') == 'front' and x.get('kind') == 'rgb':
                p = x.get('path')
        if p is None:
            p = os.path.join(base, 'frame_%06d_front_rgb.png' % f.get('frame_index', 0))
        p = _abs(p)
        if not os.path.exists(p):
            alt = os.path.join(base, os.path.basename(p))
            p = alt if os.path.exists(alt) else None
        if p is None:
            continue
        im = cv2.imread(p, cv2.IMREAD_COLOR)
        if im is None:
            continue
        ims.append(im[:, :, ::-1].copy())
        sts.append(f.get('state') or [np.nan] * 8)
        idx.append(int(f.get('frame_index', len(idx))))
    log(f'video: {len(ims)} demo frames from {manifest_path} (manifest frames {len(frames)})')
    return ims, np.array(sts, float), idx


def gripper_events(st, log=print):
    """Places and presses from per-frame state [x,y,z,rx,ry,rz,f1,f2]."""
    n = len(st)
    w = st[:, 6] + st[:, 7]
    closed = w < 0.070
    ev = []
    k = 0
    while k < n:
        if not closed[k]:
            k += 1
            continue
        a = k
        while k + 1 < n and closed[k + 1]:
            k += 1
        b = k
        seg = w[a:b + 1]
        # settled width: ignore the closing/opening transients
        core = seg[len(seg) // 4: max(len(seg) // 4 + 1, 3 * len(seg) // 4)]
        wm = float(np.median(core))
        zmin_i = a + int(np.argmin(st[a:b + 1, 2]))
        if b - a < 3:
            k += 1
            continue
        if wm > 0.015:
            ev.append({'type': 'carry', 'start': a, 'end': b, 'width': wm,
                       'pick_xy': st[a, :2].copy(), 'place_xy': st[b, :2].copy(),
                       'place_z': float(st[b, 2])})
        else:
            ev.append({'type': 'press', 'start': a, 'end': b, 'width': wm,
                       'xy': st[zmin_i, :2].copy(), 'zmin': float(st[zmin_i, 2]), 'frame': zmin_i})
        k += 1
    log('events: ' + '; '.join(
        f"{e['type']}[{e['start']}-{e['end']}] " +
        (f"pick {np.round(e['pick_xy'], 3).tolist()} place {np.round(e['place_xy'], 3).tolist()}"
         if e['type'] == 'carry' else f"at {np.round(e['xy'], 3).tolist()} z {e['zmin']:.3f}")
        for e in ev))
    return ev


def track_targets(ims, stride=1, log=print):
    """Track target pixel positions through the video. Returns tracks[T][N,2] and ref list."""
    ref = None
    k0 = 0
    for k0 in range(min(len(ims), 30)):
        ref = P.detect_targets(ims[k0])
        if ref:
            break
    if not ref:
        return None
    nt = len(ref)
    pos = np.array([[t['u'], t['v']] for t in ref], float)
    vel = np.zeros_like(pos)
    miss = np.zeros(nt, int)
    hist = np.zeros((len(ims), nt, 2))
    for k, im in enumerate(ims):
        if k > k0:
            dets = P.detect_targets(im)
            pred = pos + vel * stride
            got = set()
            if dets:
                D = np.array([[t['u'], t['v']] for t in dets], float)
                C = np.linalg.norm(pred[:, None, :] - D[None, :, :], axis=2)
                spd = np.linalg.norm(vel, axis=1)
                moving = spd > 1.0
                gate = np.where(moving, 14.0 + 3.0 * spd + 3.0 * np.minimum(miss, 6), 6.0 + 4.0 * spd)
                gate = np.minimum(60.0, gate * stride ** 0.5)
                # a long-occluded resting target must not steal a passing moving target's detection
                pen = np.where((~moving) & (miss > 3), 4.0, 0.0)
                Cg = np.where(C < gate[:, None], C + pen[:, None], 1e3)
                if linear_sum_assignment is not None:
                    ri, ci = linear_sum_assignment(Cg)
                    pairs = list(zip(ri, ci))
                else:
                    pairs, used, usedr = [], set(), set()
                    for flat in np.argsort(Cg, axis=None):
                        i, j = np.unravel_index(flat, Cg.shape)
                        if i in usedr or j in used:
                            continue
                        pairs.append((i, j))
                        used.add(j)
                        usedr.add(i)
                for i, j in pairs:
                    if Cg[i, j] < 1e3:
                        nv = (D[j] - pos[i]) / (stride * (1 + miss[i]))
                        vel[i] = 0.4 * vel[i] + 0.6 * nv
                        pos[i] = D[j]
                        miss[i] = 0
                        got.add(i)
            for i in range(nt):
                if i not in got:
                    miss[i] += 1
                    if miss[i] <= 6 and np.linalg.norm(vel[i]) > 1.0:
                        pos[i] = pos[i] + vel[i] * stride  # coast through short occlusions
                    else:
                        vel[i] *= 0.5
        hist[k] = pos
    # summary of motion
    fin = hist[-1]
    perm = []
    for i in range(nt):
        d = np.linalg.norm(pos[None, i] - np.array([[t['u'], t['v']] for t in ref]), axis=1)
        perm.append(int(np.argmin(d)) if d.min() < 6 else -1)
    moved = [i for i in range(nt) if np.linalg.norm(hist[:, i] - hist[0, i], axis=1).max() > 8]
    log(f'targets: ref {[(round(t["u"]), round(t["v"])) for t in ref]}; moved {moved}; '
        f'final slot of each target {perm}')
    return hist, ref


def slot_swaps(ims, slots_uv, stride=1, log=print):
    """Pairwise target swaps from moving (off-slot) ring detections.

    Returns list of (t_start, t_end, i, j) slot exchanges in time order."""
    S = np.asarray(slots_uv, float)
    off = []  # per frame: list of off-slot detection positions
    for k, im in enumerate(ims):
        dets = P.detect_targets(im)
        pts = []
        for t in dets:
            p = np.array([t['u'], t['v']])
            if np.linalg.norm(S - p, axis=1).min() > 4.5:
                pts.append(p)
        off.append(pts)
    # link off-slot detections into chains
    chains = []   # each: list of (k, p)
    active = []
    link = 22.0 * stride ** 0.5
    for k, pts in enumerate(off):
        used = set()
        new_active = []
        for ch in active:
            kl, pl = ch[-1]
            gap = k - kl
            if gap > 4:
                continue
            pred = pl
            if len(ch) >= 2:
                k2, p2 = ch[-2]
                pred = pl + (pl - p2) / max(1, kl - k2) * gap
            best, bd = None, link * (1 + 0.5 * (gap - 1))
            for q, p in enumerate(pts):
                if q in used:
                    continue
                d = np.linalg.norm(p - pred)
                if d < bd:
                    best, bd = q, d
            if best is not None:
                ch.append((k, pts[best]))
                used.add(best)
            new_active.append(ch)
        for q, p in enumerate(pts):
            if q not in used:
                ch = [(k, p)]
                chains.append(ch)
                new_active.append(ch)
        active = new_active
    cands = []
    for ch in chains:
        P0, P1 = ch[0][1], ch[-1][1]
        path = sum(np.linalg.norm(ch[q + 1][1] - ch[q][1]) for q in range(len(ch) - 1))
        if len(ch) < 4 or path < 25:
            continue
        d0 = np.linalg.norm(S - P0, axis=1)
        d1 = np.linalg.norm(S - P1, axis=1)
        i, j = int(np.argmin(d0)), int(np.argmin(d1))
        cands.append({'t0': ch[0][0], 't1': ch[-1][0], 'i': i if d0[i] < 16 else None,
                      'j': j if d1[j] < 16 else None, 'path': path, 'n': len(ch)})
    cands.sort(key=lambda c: c['t0'])
    # group chains that overlap in time into one swap event
    events_ = []
    for c in cands:
        if events_ and c['t0'] <= events_[-1]['t1'] - 5:
            ev = events_[-1]
            ev['chains'].append(c)
            ev['t1'] = max(ev['t1'], c['t1'])
        else:
            events_.append({'t0': c['t0'], 't1': c['t1'], 'chains': [c]})
    swaps = []
    for ev in events_:
        votes = {}
        ends = []
        for c in ev['chains']:
            if c['i'] is not None and c['j'] is not None and c['i'] != c['j']:
                key = tuple(sorted((c['i'], c['j'])))
                votes[key] = votes.get(key, 0) + c['path']
            ends += [x for x in (c['i'], c['j']) if x is not None]
        if votes:
            pair = max(votes, key=votes.get)
        else:
            u = sorted(set(ends))
            pair = tuple(u[:2]) if len(u) >= 2 else None
        desc = [(c['t0'], c['t1'], c['i'], c['j'], int(c['path'])) for c in ev['chains']]
        if pair is None:
            log(f'swap event {ev["t0"]}-{ev["t1"]}: unresolved {desc}')
            continue
        swaps.append((ev['t0'], ev['t1'], int(pair[0]), int(pair[1])))
        log(f'swap {ev["t0"]}-{ev["t1"]}: slots {pair} chains {desc}')
    return swaps


MID_R = 0.16  # observed mid-swap distance of each target from the pair midpoint (m)


def arc_swaps(ims, slots_uv, stride=1, log=print, ratio_tol=0.5, min_span=0.5, min_pts=4, need_anti=True,
              offw=None, quiet=False):
    """Pairwise swaps modelled as a half-turn of both targets about the pair midpoint (world xy).

    For every slot pair (i, j) and turn direction, each off-slot ring detection lying on the pair's
    circle gives a progress value s in [0, 1); a swap is a run of detections with s increasing
    steadily over time. Handles simultaneous swaps, crossings and partial occlusion.
    Returns list of (t_start, t_end, i, j) with t in frame-list indices, sorted by t_end."""
    S = np.array([P.pix2world(u, v, 0.0)[:2] for u, v in slots_uv])
    n = len(S)
    if offw is not None:
        ims = []
    else:
        offw = []
    for k, im in enumerate(ims):
        pts = []
        for t in P.detect_targets(im):
            w = np.asarray(t['world'], float)
            if np.linalg.norm(S - w, axis=1).min() > 0.006:
                pts.append(w)
        offw.append(pts)
    found = []
    max_ds = 0.16 * stride
    for i in range(n):
        for j in range(i + 1, n):
            m = (S[i] + S[j]) / 2
            r = np.linalg.norm(S[i] - S[j]) / 2
            if r < 0.01:
                continue
            a0 = np.arctan2(S[i][1] - m[1], S[i][0] - m[0])
            for dirn in (1, -1):
                pts = []
                for k, W in enumerate(offw):
                    for qa, w in enumerate(W):
                        v = w - m
                        # distance from the midpoint goes from r (at the slots) towards ~0.16 m mid-swap
                        dv = np.linalg.norm(v)
                        if dv < 0.75 * min(r, MID_R) or dv > 1.25 * max(r, MID_R):
                            continue
                        # the partner target sits diametrically opposite (antipode about m)
                        anti = 2 * m - w
                        partner = None
                        if need_anti:
                            for qb, w2 in enumerate(W):
                                if qb != qa and np.linalg.norm(w2 - anti) < max(0.03, 0.12 * r):
                                    partner = qb
                                    break
                            if partner is None:
                                continue
                        ph = (np.arctan2(v[1], v[0]) - a0) * dirn
                        sv = (ph % np.pi) / np.pi
                        if 0.02 < sv < 0.98:
                            pts.append((k, sv, qa, partner))
                if len(pts) < min_pts:
                    continue
                # longest steadily increasing chain (DP)
                best_len = [1] * len(pts)
                prev = [-1] * len(pts)
                start_s = [p[1] for p in pts]
                for q in range(len(pts)):
                    kq, sq = pts[q][:2]
                    for p in range(q - 1, -1, -1):
                        kp, sp = pts[p][:2]
                        if kq - kp > 12:
                            break
                        if kq == kp:
                            continue
                        if sp < sq <= sp + max_ds * (kq - kp) and best_len[p] + 1 > best_len[q]:
                            best_len[q] = best_len[p] + 1
                            prev[q] = p
                used = set()
                order = sorted(range(len(pts)), key=lambda q: -best_len[q])
                for q in order:
                    if q in used or best_len[q] < min_pts:
                        continue
                    chain = []
                    c = q
                    while c >= 0:
                        chain.append(c)
                        c = prev[c]
                    chain = chain[::-1]
                    if any(c in used for c in chain):
                        continue
                    used.update(chain)
                    k0, s0 = pts[chain[0]][:2]
                    k1, s1 = pts[chain[-1]][:2]
                    if s1 - s0 < min_span:
                        continue
                    # extrapolate the start/end with ~30 frames per half-turn
                    rate = (s1 - s0) / max(1, k1 - k0)
                    ts = int(round(k0 - s0 / max(rate, 1e-3)))
                    te = int(round(k1 + (1 - s1) / max(rate, 1e-3)))
                    if not (18 <= (te - ts) / stride <= 60):
                        continue
                    found.append({'i': i, 'j': j, 'dir': dirn, 't0': ts, 't1': te, 'k0': k0, 'k1': k1,
                                  's0': s0, 's1': s1, 'n': len(chain),
                                  'dets': {(pts[c][0], x) for c in chain for x in pts[c][2:] if x is not None}})
    # one swap per (pair, time): merge duplicates (both directions can't both be real)
    found.sort(key=lambda f: -f['n'])
    keep = []
    for f in found:
        dup = False
        for g in keep:
            same_pair = (f['i'], f['j']) == (g['i'], g['j'])
            overlap = min(f['t1'], g['t1']) - max(f['t0'], g['t0'])
            if same_pair and overlap > -3:
                dup = True
                break
            # a slot can take part in only one swap at a time
            shares = len({f['i'], f['j']} & {g['i'], g['j']}) > 0
            if shares and overlap > 0:
                dup = True
                break
        if not dup:
            keep.append(f)
    keep.sort(key=lambda f: f['t1'])
    if quiet:
        return keep, offw
    for f in keep:
        log(f"arc swap slots ({f['i']},{f['j']}) frames ~{f['t0']}-{f['t1']} dir {f['dir']} "
            f"s {f['s0']:.2f}->{f['s1']:.2f} pts {f['n']}")
    return [(f['t0'], f['t1'], f['i'], f['j']) for f in keep]


def find_swaps(ims, slots_uv, stride=1, log=print):
    """Strong pass (both swapping targets visible, antipodal) + weak pass (one target visible) for
    time windows the strong pass leaves unexplained."""
    strong, offw = arc_swaps(ims, slots_uv, stride=stride, log=log, quiet=True)
    S = np.array([P.pix2world(u, v, 0.0)[:2] for u, v in slots_uv])
    used = set()
    for f in strong:
        used |= f['dets']
    # (detections keep their index; explained or near-slot ones are moved far away so they never match)
    far = [[w if ((k, q) not in used and np.linalg.norm(S - w, axis=1).min() > 0.025) else w + 100.0
            for q, w in enumerate(W)] for k, W in enumerate(offw)]
    weak, _ = arc_swaps(None, slots_uv, stride=stride, log=log, quiet=True, need_anti=False, min_pts=8,
                        offw=far)
    keep = list(strong)
    for f in strong:
        f['kind'] = 'strong'
    for f in sorted(weak, key=lambda f: -f['n']):
        clash = False
        for g in keep:
            overlap = min(f['t1'], g['t1']) - max(f['t0'], g['t0'])
            if overlap > -2 and len({f['i'], f['j']} & {g['i'], g['j']}) > 0:
                clash = True
                break
        if not clash:
            f['kind'] = 'weak'
            keep.append(f)
    keep.sort(key=lambda f: f['t1'])
    for f in keep:
        log(f"swap[{f['kind']}] slots ({f['i']},{f['j']}) frames ~{f['t0']}-{f['t1']} dir {f['dir']} "
            f"s {f['s0']:.2f}->{f['s1']:.2f} pts {f['n']}")
    return [(f['t0'], f['t1'], f['i'], f['j']) for f in keep]


ORD = {'first': 1, 'second': 2, 'third': 3, 'fourth': 4, '1st': 1, '2nd': 2, '3rd': 3, '4th': 4,
       'last': -1, 'final': -1, 'once': 1, 'twice': 2}


def parse_instruction(text):
    t = (text or '').lower()
    col = None
    best = 10 ** 9
    for c in list(P.HUE.keys()):
        for pat in (c + ' cube', c):
            kk = t.find(pat)
            if 0 <= kk < best:
                best, col = kk, c
    bpos = t.find('button')
    when = None
    cands = [(m.start(), m.group(0)) for m in re.finditer(r'\b(before|after|prior to|until|following)\b', t)]
    if cands:
        if bpos >= 0:
            # the relation word closest before "button"
            pre = [c for c in cands if c[0] < bpos]
            pick = pre[-1] if pre else cands[0]
        else:
            pick = cands[0]
        when = 'before' if pick[1] in ('before', 'prior to', 'until') else 'after'
    ordn = None
    for m in re.finditer(r'\b(first|second|third|fourth|1st|2nd|3rd|4th|last|final)\b', t):
        ordn = ORD[m.group(1)]
        break
    return col, when, ordn


def analyse(manifest_path, instruction, log=print):
    """Full analysis. Returns dict with answer target pixel at end of video, etc."""
    col, when, ordn = parse_instruction(instruction)
    log(f'instruction parse: colour={col} when={when} ordinal={ordn}')
    ims, st, idx = load_video(manifest_path, log=log)
    if len(ims) < 5:
        return {'ok': False, 'why': 'no video frames', 'col': col}
    stride = int(np.median(np.diff(idx))) if len(idx) > 1 else 1
    ev = gripper_events(st, log=log)
    ref = []
    for k0 in range(min(len(ims), 40)):
        ref = P.detect_targets(ims[k0])
        if ref:
            break
    if not ref:
        return {'ok': False, 'why': 'no targets in video', 'col': col}
    slots = np.array([[t['u'], t['v']] for t in ref], float)
    slots_w = np.array([P.pix2world(u, v, 0.0)[:2] for u, v in slots])
    nt = len(slots)
    log(f'slots px {np.round(slots).astype(int).tolist()} world {np.round(slots_w, 3).tolist()}')
    swaps = find_swaps(ims, slots, stride=stride, log=log)
    presses = [e for e in ev if e['type'] == 'press']

    def occupants_at(frame):
        occ = list(range(nt))
        for (t0, t1, i, j) in swaps:
            if t1 <= frame:
                occ[i], occ[j] = occ[j], occ[i]
        return occ

    # colour of the cube moved in each carry (seen before the gripper hides it)
    for e in ev:
        if e['type'] != 'carry':
            continue
        votes = {}
        for back in (25, 18, 12, 6):
            f = max(0, e['start'] - back)
            try:
                cs = P.all_cubes(ims[f])
            except Exception:
                cs = []
            if not cs:
                continue
            c = min(cs, key=lambda c: np.linalg.norm(c['world'] - e['pick_xy']))
            if np.linalg.norm(c['world'] - e['pick_xy']) < 0.03:
                votes[c['col']] = votes.get(c['col'], 0) + 1
        e['col'] = max(votes, key=votes.get) if votes else None
    carries = [e for e in ev if e['type'] == 'carry']
    log('carry colours: ' + ', '.join(f"{e['start']}:{e['col']}" for e in carries))
    if col is not None and any(e['col'] == col for e in carries):
        carries = [e for e in carries if e['col'] == col]
    elif col is not None:
        log(f'WARNING: no carry of a {col} cube recognised; using all carries')
    places = []
    for e in carries:
        f = e['end']
        d = np.linalg.norm(slots_w - e['place_xy'][None], axis=1)
        j = int(np.argmin(d))
        on = d[j] < 0.035
        places.append({'frame': f, 'xy': e['place_xy'], 'slot': j if on else -1,
                       'target': occupants_at(f)[j] if on else -1, 'dist': float(d[j])})
    log('places: ' + '; '.join(f"f{p['frame']} slot {p['slot']} id {p['target']} d={p['dist'] * 1000:.0f}mm"
                              for p in places))
    # colour sanity: which cube was carried first
    try:
        e0 = next(e for e in ev if e['type'] == 'carry')
        cubes = P.all_cubes(ims[max(0, e0['start'] - 60)])
        if cubes:
            c = min(cubes, key=lambda c: np.linalg.norm(c['world'] - e0['pick_xy']))
            log(f"video carried cube colour {c['col']} (d={np.linalg.norm(c['world'] - e0['pick_xy']) * 1000:.0f}mm)")
            if col is None:
                col = c['col']
    except Exception as ex:
        log('colour check failed', repr(ex))
    onp = [p for p in places if p['target'] >= 0]
    if not onp:
        return {'ok': False, 'why': 'no place on a target', 'col': col}
    if presses:
        pf = presses[0]['frame']
        before = [p for p in onp if p['frame'] < pf]
        after = [p for p in onp if p['frame'] > pf]
    else:
        before, after = onp, []
    if when is None:
        when = 'after'
    if when == 'before':
        lst = before if before else onp
        if ordn is None or ordn == -1:
            ans = lst[-1]
        else:
            ans = lst[min(ordn, len(lst)) - 1]
    else:
        lst = after if after else onp
        if ordn is None:
            ans = lst[0]
        elif ordn == -1:
            ans = lst[-1]
        else:
            ans = lst[min(ordn, len(lst)) - 1]
    tid = ans['target']
    occ_end = occupants_at(10 ** 9)
    j = occ_end.index(tid)
    uv_end = slots[j]
    log(f"answer: place f{ans['frame']} on slot {ans['slot']} (target id {tid}) -> end-of-video slot {j} "
        f"px {np.round(uv_end, 1).tolist()} world {np.round(slots_w[j], 3).tolist()}")
    return {'ok': True, 'col': col, 'when': when, 'ordinal': ordn, 'slot': j, 'uv_end': uv_end,
            'world_end': slots_w[j], 'places': places, 'presses': presses, 'n_targets': nt,
            'slots': slots, 'swaps': swaps}

"""Conditioning-video reasoning for VideoPlaceButton (v3, multi-swap layouts).

Video model (from demos): targets (concentric rings, colour varies per layout) rest at a fixed
set of home positions; repeatedly two of them swap by rotating 180 deg about their midpoint.
The robot picks/places cubes on targets and presses a button (gripper descends onto it).
Instruction: "... place the <col> cube on the target where it was <first|last> placed
<after|before> the button was pressed". Answer = identity of that target, followed through all
later swaps to its final home position.
"""
import numpy as np
import cv2
import perception as P
import swapfit as SF

OFF_HOME = 0.025     # detection farther than this from every home = moving target
CIRCLE_TOL = 0.016   # allowed |dist to pair midpoint - half separation|


def find_button(im):
    hsv = cv2.cvtColor(im, cv2.COLOR_RGB2HSV)
    m = ((hsv[..., 1] < 60) & (hsv[..., 2] > 150)).astype(np.uint8)
    m[:60] = 0
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    best = None
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if 80 < a < 1500 and 0.5 < w / max(h, 1) < 2.5 and a > 0.4 * w * h:
            if best is None or a > best[4]:
                best = st[i]
    return None if best is None else [int(v) for v in best]


def press_time(frames, steps, log=print):
    """Step of the button press: the button patch differs strongly from the first frame."""
    b = find_button(frames[0])
    if b is None:
        log('press: no button found')
        return None, []
    x, y, w, h, _ = b
    ref = frames[0][y:y + h, x:x + w].astype(int)
    diffs = [float(np.abs(im[y:y + h, x:x + w].astype(int) - ref).mean()) for im in frames]
    runs = []
    k = 0
    while k < len(diffs):
        if diffs[k] > 15:
            a = k
            while k + 1 < len(diffs) and diffs[k + 1] > 12:
                k += 1
            runs.append((a, k, max(diffs[a:k + 1])))
        k += 1
    log(f'press: button {b} runs {[(steps[a], steps[c], round(m)) for a, c, m in runs]}')
    if not runs:
        return None, diffs
    # the press is the strongest run (button cap occluded by the descending gripper)
    a, c, _ = max(runs, key=lambda r: (r[2] + 2 * (steps[r[1]] - steps[r[0]]) ** 0.5))
    return 0.5 * (steps[a] + steps[c]), diffs


def homes_from(frames):
    """Home positions = places where targets rest most of the time (robust to a first frame taken
    mid-swap or partly occluded). Refined with the last frame (arm at home, targets at rest)."""
    idx = np.linspace(0, len(frames) - 1, min(len(frames), 120)).round().astype(int)
    idx = sorted(set(idx.tolist()))
    dets = []
    for k in idx:
        for t in P.detect_targets(frames[k]):
            dets.append(t['world'])
    if not dets:
        return np.zeros((0, 2)), []
    D = np.array(dets)
    left = np.ones(len(D), bool)
    clusters = []
    while left.any():
        cnt = np.array([(np.linalg.norm(D[left] - d, axis=1) < 0.015).sum() if l else 0
                        for d, l in zip(D, left)])
        q = int(np.argmax(cnt))
        if cnt[q] < max(2, 0.25 * len(idx)):
            break
        mem = left & (np.linalg.norm(D - D[q], axis=1) < 0.015)
        clusters.append((np.median(D[mem], axis=0), int(mem.sum())))
        left &= np.linalg.norm(D - D[q], axis=1) >= 0.03
    H = np.array([c for c, _ in clusters]) if clusters else np.zeros((0, 2))
    last = P.detect_targets(frames[-1])
    for t in last:
        if len(H):
            d = np.linalg.norm(H - t['world'], axis=1)
            j = int(np.argmin(d))
            if d[j] < 0.015:
                H[j] = t['world']
    ref = []
    for h in H:
        best = min(last, key=lambda t: np.linalg.norm(t['world'] - h)) if last else None
        if best is not None and np.linalg.norm(best['world'] - h) < 0.015:
            ref.append(best)
        else:
            uv = P.world2pix(np.array([h[0], h[1], 0.0]))
            ref.append({'u': float(uv[0]), 'v': float(uv[1]), 'world': h})
    return H, ref


def _beta(d, hi, m):
    a = np.arctan2(*(d - m)[::-1]) - np.arctan2(*(hi - m)[::-1])
    return float(a % np.pi)


def _wood_visible(im, p):
    """True if the table (wood) is clearly visible at world point p (z=0): a target there would show."""
    uv = P.world2pix(np.array([p[0], p[1], 0.0]))
    u, v = int(round(uv[0])), int(round(uv[1]))
    if not (4 <= u < im.shape[1] - 4 and 24 <= v < im.shape[0] - 4):
        return False
    patch = cv2.cvtColor(im[v - 3:v + 4, u - 3:u + 4], cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(int)
    wood = (patch[:, 0] >= 3) & (patch[:, 0] <= 25) & (patch[:, 1] >= 110) & (patch[:, 1] <= 215)
    return wood.mean() > 0.85


def frame_swaps(im, H, pairs):
    """Explain off-home target detections by pairs (i, j) rotating about their midpoint.
    Returns list of (pair, beta, strength) with strength 2 = both partners seen, 1 = one seen."""
    T = P.detect_targets(im)
    if not T:
        return []
    W = np.array([t['world'] for t in T])
    dh = np.linalg.norm(W[:, None] - H[None], axis=2)
    athome = set(int(j) for j in np.nonzero(dh.min(0) < 0.012)[0])
    offi = [q for q in range(len(W)) if dh[q].min() > OFF_HOME]
    used = set()
    out = []
    cands = []
    for q in offi:
        d = W[q]
        for (i, j) in pairs:
            if i in athome or j in athome:
                continue
            m = 0.5 * (H[i] + H[j])
            r = 0.5 * np.linalg.norm(H[i] - H[j])
            e = abs(np.linalg.norm(d - m) - r)
            if e > CIRCLE_TOL:
                continue
            partner = 2 * m - d
            dp = np.linalg.norm(W - partner, axis=1)
            dp[q] = 9
            qp = int(np.argmin(dp))
            if dp[qp] < 0.02 and qp in offi:
                cands.append((0, e + dp[qp], q, qp, (i, j), _beta(d, H[i], m)))
            elif not _wood_visible(im, partner):
                cands.append((1, e, q, None, (i, j), _beta(d, H[i], m)))
    cands.sort(key=lambda c: (c[0], c[1]))
    # strong (both partners) first; a detection with several weak explanations is ambiguous
    for c in cands:
        lvl, e, q, qp, pr, beta = c
        if q in used or (qp is not None and qp in used):
            continue
        if any(pr[0] in o[0] or pr[1] in o[0] for o in out):
            continue
        if lvl == 1:
            alts = [o for o in cands if o[2] == q and o[0] == 1 and o[4] != pr]
            if alts:
                continue
        used.add(q)
        if qp is not None:
            used.add(qp)
        out.append((pr, beta, 2 - lvl))
    return out


def swap_events(frames, steps, H, log=print):
    nh = len(H)
    pairs = [(i, j) for i in range(nh) for j in range(i + 1, nh)]
    g = float(np.median(np.diff(steps))) if len(steps) > 1 else 1.0
    events = []
    openev = {}
    for k, im in enumerate(frames):
        for pr, beta, strength in frame_swaps(im, H, pairs):
            ev = openev.get(pr)
            new = ev is None or steps[k] - ev['last'] > 25 + g
            if ev is not None and not new:
                db = beta - ev['beta']
                if ev['dir'] != 0 and db * ev['dir'] < -0.35:
                    new = True          # phase went backwards: back-to-back swap of the same pair
                elif ev['dir'] == 0 and 0.02 < abs(db) < 0.6 * np.pi and steps[k] - ev['last'] <= 6:
                    ev['dir'] = float(np.sign(db))
            if new:
                ev = {'pair': pr, 'start': steps[k], 'last': steps[k], 'n': 0, 'beta': beta,
                      'dir': 0, 'score': 0}
                events.append(ev)
                openev[pr] = ev
            ev['last'] = steps[k]
            ev['n'] += 1
            ev['score'] += strength
            ev['beta'] = beta
    good = []
    for ev in events:
        span = ev['last'] - ev['start'] + g
        # dense frames: a real swap is seen in several frames; sparse: accept a strong frame
        need = min(6.0, max(2.0, 12.0 / g))
        if ev['score'] >= need:
            good.append(ev)
    log(f'swaps: {[(e["pair"], e["start"], e["last"], e["n"], e["score"]) for e in good]} '
        f'dropped {[(e["pair"], e["start"], e["score"]) for e in events if e not in good]}')
    return good


def cube_placements(frames, steps, col, H, log=print):
    """Stationary segments of the coloured cube; each tagged with the home it sits on (or -1)."""
    pos = []
    tops = []
    prev = None
    for k, im in enumerate(frames):
        cb = P.find_cube(im, col, near=prev)
        if cb is None:
            pos.append(None)
            tops.append(False)
            continue
        prev = (cb['u'], cb['v'])
        pos.append(np.array(cb['world']))
        tops.append(bool(cb['top_ok']) and cb['area'] >= 60)
    g = float(np.median(np.diff(steps))) if len(steps) > 1 else 1.0
    segs = []
    k = 0
    n = len(frames)
    while k < n:
        if pos[k] is None:
            k += 1
            continue
        a = k
        anchor = pos[k]
        members = [k]
        q = k + 1
        miss = 0
        while q < n:
            if pos[q] is None:
                miss += 1
                if steps[q] - steps[members[-1]] > 25:
                    break
                q += 1
                continue
            if np.linalg.norm(pos[q] - anchor) < 0.012:
                members.append(q)
                q += 1
            else:
                break
        dur = steps[members[-1]] - steps[a]
        if dur >= 12 or (g > 8 and len(members) >= 2) or (g > 20):
            c = np.median(np.array([pos[m] for m in members]), axis=0)
            dh = np.linalg.norm(H - c, axis=1) if len(H) else np.array([1.0])
            j = int(np.argmin(dh))
            segs.append({'start': steps[a], 'end': steps[members[-1]], 'pos': c,
                         'home': j if dh[j] < 0.03 else -1, 'dist': float(dh[j])})
        k = members[-1] + 1
    # merge consecutive segments at the same spot (brief occlusion)
    # merge consecutive segments at the same spot when the cube was never seen elsewhere in between
    # (it was only hidden, e.g. behind the arm); a lift-and-replace shows the cube displaced
    def moved_between(a, b, c):
        for q in range(n):
            if a < steps[q] < b and pos[q] is not None and \
                    np.linalg.norm(pos[q] - c) > (0.03 if tops[q] else 0.07):
                return True
        return False
    merged = []
    for s in segs:
        same = np.linalg.norm(merged[-1]['pos'] - s['pos']) < 0.012 or \
            (s['home'] >= 0 and merged[-1]['home'] == s['home']) if merged else False
        if merged and same and \
                not moved_between(merged[-1]['end'], s['start'], merged[-1]['pos']):
            merged[-1]['end'] = s['end']
        else:
            merged.append(s)
    log(f'cube {col} segments: {[(s["home"], s["start"], s["end"], [round(float(x),3) for x in s["pos"]]) for s in merged]}')
    return merged


def parse_query(text):
    t = (text or '').lower()
    col, _ = P.parse_instruction(t)
    rel = 'after' if 'after' in t else ('before' if 'before' in t else 'after')
    if 'before' in t and 'after' in t:
        rel = 'before' if t.find('before') < t.find('after') else 'after'
    ordn = None
    for w, o in (('first', 0), ('second', 1), ('third', 2), ('last', -1), ('final', -1)):
        if w in t:
            ordn = o
            break
    if ordn is None:
        ordn = 0 if rel == 'after' else -1     # "right after" / "right before"
    return col, rel, ordn


def decide(frames, steps, instruction, log=print):
    """Returns dict with answer home index, final world xy, homes, details."""
    if len(frames) > 1100:      # bound memory/time; swap fitting is accurate up to stride ~10
        q = int(np.ceil(len(frames) / 1000.0))
        idx = list(range(0, len(frames) - 1, q)) + [len(frames) - 1]
        frames = [frames[i] for i in idx]
        steps = [steps[i] for i in idx]
        log(f'video subsampled by {q} -> {len(frames)} frames')
    col, rel, ordn = parse_query(instruction)
    log(f'query: col={col} rel={rel} ord={ordn}')
    H, Tref = homes_from(frames)
    log(f'homes: {np.round(H, 3).tolist()}')
    if len(H) == 0:
        return None
    tp, _ = press_time(frames, steps, log=log)
    ev = SF.fit_swaps(frames, steps, H, log=log)
    segs = cube_placements(frames, steps, col, H, log=log)
    on = [s for s in segs if s['home'] >= 0]
    # a placement is a new arrival: skip a segment that only continues the previous on-target stay
    if tp is None:
        log('press time unknown; guessing it from the placement sequence')
        tp = on[len(on) // 2 - 1]['end'] + 1 if len(on) >= 2 else (steps[0] + steps[-1]) / 2
    cand = [s for s in on if (s['start'] > tp if rel == 'after' else s['start'] < tp)]
    why = f'press={tp} placements={[(s["home"], s["start"]) for s in on]}'
    if not cand:
        cand = on[-1:] if rel == 'before' else on
        why += ' (no candidate on requested side; fallback)'
    if not cand:
        log('decide: no placement found')
        return {'home': None, 'H': H, 'why': why}
    try:
        s = cand[ordn]
    except IndexError:
        s = cand[-1] if ordn > 0 else cand[0]
    k = s['home']
    k0 = k
    for e in sorted(ev, key=lambda e: e['start']):
        if e['start'] >= s['start'] - 5:
            i, j = e['pair']
            if k == i:
                k = j
            elif k == j:
                k = i
    why += f'; chosen placement home {k0}@{s["start"]} -> final home {k}'
    log('decide:', why)
    return {'home': k, 'world': H[k], 'H': H, 'why': why, 'targets': Tref, 'col': col}

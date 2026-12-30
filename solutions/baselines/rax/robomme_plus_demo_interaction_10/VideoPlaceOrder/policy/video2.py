"""Conditioning-video analysis using per-frame robot state (manifest) + front images.

placements: gripper release (closed->open) near the table, attributed to the cube grasped at the
preceding close event (colour checked in the front image), mapped to the nearest target slot.
swaps: in the final window after the last gripper event (arm parked), two slots vacate while
purple appears off-slot -> exchange identities.
"""
import numpy as np
import swaps as SWP
from perception import color_masks, detect_targets, blobs, pixel_to_plane, project

H = W = 256
_vv, _uu = np.mgrid[0:H, 0:W]
ORD = ['first', 'second', 'third', 'fourth', 'fifth', 'sixth', 'seventh', 'eighth']


def gripper_events(S, zmax=0.07, thr=0.07):
    """S: (T, >=8) states [x y z rx ry rz f1 f2]. Returns list of (t, kind, xyz)."""
    S = np.asarray(S, float)
    g = S[:, 6] + S[:, 7]
    closed = g < thr
    ev = []
    for t in range(1, len(S)):
        if closed[t] != closed[t - 1]:
            kind = 'close' if closed[t] else 'open'
            low = S[t, 2] < zmax
            ev.append((t, kind if low else kind + '_high', S[t, :3].copy()))
    return ev


def find_slots(frames, idx=(0, 1, 2, 3, 4, 5)):
    best = None
    for i in idx:
        if i >= len(frames) or frames[i] is None:
            continue
        t = [b for b in detect_targets(frames[i]) if b['area'] >= 40]
        if best is None or len(t) > len(best[1]):
            best = (i, t)
    slots = []
    for b in best[1]:
        r = max(b['umax'] - b['umin'], b['vmax'] - b['vmin']) / 2.0 + 3
        w = pixel_to_plane(b['u'], b['v'], 0.006)
        slots.append(dict(u=b['u'], v=b['v'], r=r, area=b['area'], world=[float(w[0]), float(w[1])]))
    return slots


def cube_color_at(frames, t, xy, log=None):
    """Colour of the cube at world xy around frame t (front images)."""
    score = {'red': 0, 'green': 0, 'blue': 0}
    u, v = project([xy[0], xy[1], 0.02])
    disk = ((_uu - u) ** 2 + (_vv - v) ** 2) <= 12 ** 2
    for dt in (-30, -20, -12, -6, 0, 4):
        j = t + dt
        if 0 <= j < len(frames) and frames[j] is not None:
            m = color_masks(frames[j])
            for c in score:
                score[c] += int((m[c] & disk).sum())
    c = max(score, key=score.get)
    return c if score[c] > 0 else None, score


def detect_swaps(frames, slots, t0, t1, log=None):
    n = len(slots)
    disks = [((_uu - s['u']) ** 2 + (_vv - s['v']) ** 2) <= s['r'] ** 2 for s in slots]
    allslot = np.zeros((H, W), bool)
    for d in disks:
        allslot |= d
    ref = frames[t0]
    pm0 = color_masks(ref)['purple']
    base = [max(1, int((pm0 & d).sum())) for d in disks]
    pres, off, idx = [], [], []
    for t in range(t0, t1):
        if frames[t] is None:
            continue
        pm = color_masks(frames[t])['purple']
        pres.append([(pm & d).sum() / bs for d, bs in zip(disks, base)])
        off.append(int((pm & ~allslot).sum()))
        idx.append(t)
    pres = np.array(pres).reshape(-1, n)
    off = np.array(off)
    swaps = []
    i, T = 0, len(idx)
    while i < T:
        empty = np.nonzero(pres[i] < 0.35)[0]
        if off[i] > 60 and len(empty) >= 2:
            i2 = i
            while i2 + 1 < T and off[i2 + 1] > 30:
                i2 += 1
            seg = pres[i:i2 + 1].min(axis=0)
            order = np.argsort(seg)
            pair = sorted(int(x) for x in order[:2])
            swaps.append(dict(start=idx[i], end=idx[i2], pair=pair, minpres=np.round(seg, 2).tolist()))
            i = i2 + 1
        else:
            i += 1
    return swaps


def analyse(frames, S, color, nth, log=print, depths=None):
    """frames: list of front RGB (None allowed) aligned with states S (video part incl. final frame)."""
    S = np.asarray(S, float)
    slots = find_slots(frames)
    ev = gripper_events(S)
    picks = []  # (t_close, xy, color)
    places = []  # (t_open, xy, cube_color, slot)
    cur = None
    for t, kind, p in ev:
        if kind == 'close':
            c, sc = cube_color_at(frames, t, p[:2])
            cur = (t, p[:2], c)
            picks.append(cur)
        elif kind == 'open' and cur is not None:
            d = [np.hypot(p[0] - s['world'][0], p[1] - s['world'][1]) for s in slots]
            k = int(np.argmin(d)) if d else -1
            k = k if (k >= 0 and d[k] < 0.045) else -1
            places.append((t, p[:2], cur[2], k))
            cur = None
    t0 = 0
    use_v3 = depths is not None and sum(d is not None for d in depths) >= 0.9 * len(frames)
    if len(slots) < 2:
        swaps = []
    elif use_v3:
        swaps = SWP.detect_swaps_v3(frames, depths, slots, log=log)
    else:
        swaps = SWP.detect_swaps_v2(frames, slots)
        for sw in swaps:
            sw['end'] = sw['start'] + 28
    mine = [pl for pl in places if pl[2] == color and pl[3] >= 0]
    ans = None
    if 1 <= nth <= len(mine):
        tp, _, _, k = mine[nth - 1]
        for s in swaps:
            if (s['start'] + s['end']) / 2.0 <= tp:   # swap (mid-time) before the placement: irrelevant
                continue
            a, b = s['pair']
            if k == a:
                k = b
            elif k == b:
                k = a
        ans = k
    if log:
        log('slots', [(i, s['world'], s['area']) for i, s in enumerate(slots)])
        log('picks', [(t, np.round(xy, 3).tolist(), c) for t, xy, c in picks])
        log('places', [(t, np.round(xy, 3).tolist(), c, k) for t, xy, c, k in places])
        log('swap window', t0, len(frames), 'swaps', swaps)
        log('mine', [m[3] for m in mine], 'answer', ans)
    return dict(slots=slots, places=places, picks=picks, swaps=swaps, mine=mine, answer=ans,
                answer_world=(slots[ans]['world'] if ans is not None else None))


def parse_instruction(text):
    text = (text or '').lower()
    color = next((c for c in ('red', 'green', 'blue') if c in text), None)
    nth = None
    for i, w in enumerate(ORD):
        if w + ' target' in text or (' ' + w + ' ') in text:
            nth = i + 1
            break
    return color, nth

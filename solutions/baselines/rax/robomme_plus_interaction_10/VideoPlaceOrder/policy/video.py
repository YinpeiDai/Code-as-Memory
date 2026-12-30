"""Parse the conditioning video: placement order of the instructed cube over target slots,
plus target swaps (identical targets exchanging positions)."""
import numpy as np
from perception import color_masks, detect_targets, blobs, pixel_to_plane

H = W = 256
_vv, _uu = np.mgrid[0:H, 0:W]


def find_slots(frames):
    """Target slots from the earliest frames with a consistent target count."""
    best = None
    for i, img in enumerate(frames[:6]):
        t = [b for b in detect_targets(img) if b['area'] >= 40]
        if best is None or len(t) > len(best[1]):
            best = (i, t, img)
        if len(t) == 4:
            break
    i, t, img = best
    slots = []
    for b in t:
        r = max(b['umax'] - b['umin'], b['vmax'] - b['vmin']) / 2.0 + 3
        slots.append(dict(u=b['u'], v=b['v'], r=r, area=b['area'], world=b['world']))
    return slots, img


def analyse(frames, color, nth, steps=None, min_rest=None, log=print):
    """frames: list of HxWx3 uint8 front images in time order (conditioning video).
    Returns dict with slot list, visit order, swaps, answer slot index."""
    if steps is None:
        steps = list(range(0, 5 * len(frames), 5))
    steps = np.asarray(steps, float)
    dts = np.diff(steps) if len(steps) > 1 else np.array([5.0])
    med_dt = float(np.median(dts)) if len(dts) else 5.0
    if min_rest is None:
        min_rest = 24.0 if med_dt <= 8 else (2.0 * med_dt if med_dt <= 12 else 0.0)
    slots, img0 = find_slots(frames)
    n = len(slots)
    disks = [((_uu - s['u']) ** 2 + (_vv - s['v']) ** 2) <= s['r'] ** 2 for s in slots]
    allslot = np.zeros((H, W), bool)
    for d in disks:
        allslot |= d
    pm0 = color_masks(img0)['purple']
    base = [max(1, int((pm0 & d).sum())) for d in disks]

    cube_pos = []
    pres = []
    off = []
    for img in frames:
        m = color_masks(img)
        bl = blobs(m[color], 12, dilate=1)
        if bl:
            b = max(bl, key=lambda x: x['area'])
            cube_pos.append((b['u'], b['v'], b['area']))
        else:
            cube_pos.append(None)
        pm = m['purple']
        pres.append([(pm & d).sum() / bs for d, bs in zip(disks, base)])
        off.append(int((pm & ~allslot).sum()))
    pres = np.array(pres)
    off = np.array(off)

    # --- cube visits: cube resting near a slot centre ---
    near = []
    for t, p in enumerate(cube_pos):
        if p is None:
            near.append(-1)
            continue
        d = [np.hypot(p[0] - s['u'], p[1] - s['v']) for s in slots]
        k = int(np.argmin(d))
        near.append(k if d[k] <= max(6.0, 0.6 * slots[k]['r']) else -1)
    still = []
    for t in range(len(cube_pos)):
        p = cube_pos[t]
        ok = p is not None
        for dt in (-1, 1):
            j = t + dt
            # compare with a neighbour about >=5 steps away (stride-independent)
            while 0 <= j < len(cube_pos) and abs(steps[j] - steps[t]) < 5 and 0 < j < len(cube_pos) - 1:
                j += dt
            q = cube_pos[j] if 0 <= j < len(cube_pos) else None
            if ok and q is not None and np.hypot(p[0] - q[0], p[1] - q[1]) > 2.0:
                ok = False
        still.append(ok)
    # initial rest location
    init_slot = near[0] if still[0] else -1
    visits = []  # (slot, first_frame)
    t = 0
    T = len(frames)
    while t < T:
        if near[t] >= 0 and still[t]:
            k = near[t]
            t2 = t
            while t2 + 1 < T and near[t2 + 1] in (k, -1) and (cube_pos[t2 + 1] is None or near[t2 + 1] == k):
                t2 += 1
            dur = steps[t2] - steps[t]
            if dur >= min_rest and (not visits or visits[-1][0] != k):
                visits.append((k, t, t2))
            t = t2 + 1
        else:
            t += 1
    if visits and visits[0][0] == init_slot and visits[0][1] == 0:
        visits = visits[1:]

    # --- swaps: two slots vacated while purple appears off-slot ---
    swaps = []
    t = 0
    while t < T:
        empty = np.nonzero(pres[t] < 0.35)[0]
        if off[t] > 60 and len(empty) >= 2:
            t2 = t
            while t2 + 1 < T and off[t2 + 1] > 30:
                t2 += 1
            seg = pres[t:t2 + 1].min(axis=0)
            order = np.argsort(seg)
            pair = sorted(int(x) for x in order[:2])
            swaps.append(dict(start=t, end=t2, pair=pair, minpres=np.round(seg, 2).tolist()))
            t = t2 + 1
        else:
            t += 1

    # apply: identity of each target followed through swaps occurring after its visit
    seq = [v[0] for v in visits]
    ans = None
    if 1 <= nth <= len(visits):
        k, tv, _ = visits[nth - 1]
        for s in swaps:
            if s['start'] > tv:
                a, b = s['pair']
                if k == a:
                    k = b
                elif k == b:
                    k = a
        ans = k
    return dict(med_dt=med_dt, min_rest=min_rest, slots=slots, visits=visits, seq=seq, swaps=swaps, answer=ans, init_slot=init_slot,
                n_frames=T)

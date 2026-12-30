"""Conditioning-video parser v2: many target swaps during the whole video.
Targets are identical purple bullseyes sitting on fixed slots; a swap moves two of them
simultaneously along a circle whose diameter joins their slots.  We track target identity
through swaps, record which target the instructed cube rested on (in order), and map the
nth target to its final slot."""
import numpy as np
from scipy import ndimage
from perception import pixel_to_plane, color_masks, blobs

H = W = 256
PLANE = 0.005
PATH_B = 0.16   # perpendicular semi-axis of the swap path (m), independent of slot distance


def purple_mask(img):
    im = img[..., :3].astype(np.int16)
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    return (b - g > 45) & (r - g > 20) & (b > 90)


def arm_mask(img):
    """Large low-saturation bright regions (robot arm / gripper), holes filled, dilated."""
    im = img[..., :3].astype(np.int16)
    mx, mn = im.max(-1), im.min(-1)
    grey = ((mx - mn) < 45) & (mx > 110)
    lab, n = ndimage.label(grey)
    if n == 0:
        return np.zeros(grey.shape, bool)
    areas = ndimage.sum(grey, lab, np.arange(1, n + 1))
    keep = np.isin(lab, 1 + np.nonzero(areas >= 350)[0])
    if not keep.any():
        return keep
    keep = ndimage.binary_closing(keep, iterations=3)
    keep = ndimage.binary_fill_holes(keep)
    return ndimage.binary_dilation(keep, iterations=3)


def comps(mask, min_area=12, avoid=None, gch=None):
    lab, n = ndimage.label(ndimage.binary_dilation(mask, iterations=1))
    out = []
    if n == 0:
        return out
    idx = np.arange(1, n + 1)
    areas = ndimage.sum(mask, lab, idx)
    cms = ndimage.center_of_mass(mask, lab, idx)
    sl = ndimage.find_objects(lab)
    av = ndimage.sum(avoid & mask, lab, idx) if avoid is not None else None
    gmed = ndimage.median(gch, lab, idx) if (avoid is not None and gch is not None) else None
    for k in range(n):
        if areas[k] < min_area:
            continue
        if av is not None and av[k] > 0.6 * areas[k] and gmed is not None and gmed[k] > 112:
            continue   # lavender stripe on the (tinted) robot arm, not a target
        v, u = cms[k]
        s = sl[k]
        out.append(dict(u=float(u), v=float(v), area=int(areas[k]),
                        h=s[0].stop - s[0].start, w=s[1].stop - s[1].start))
    return out


def find_slots(frames, log=print):
    """Slots from the first frames: take the frame (among the first 8) with the most
    target-like blobs, prefer counts that repeat."""
    cands = []
    for i, img in enumerate(frames[:8]):
        bl = [b for b in comps(purple_mask(img), 25) if b['area'] <= 600 and max(b['h'], b['w']) <= 40]
        cands.append((i, bl))
    counts = [len(b) for _, b in cands]
    best_n = max(set(counts), key=lambda n: (counts.count(n) >= 2, n))
    i, bl = next(c for c in cands if len(c[1]) == best_n)
    slots = []
    for b in bl:
        w = pixel_to_plane(b['u'], b['v'], PLANE)
        r = max(b['h'], b['w']) / 2.0
        slots.append(dict(u=b['u'], v=b['v'], r=r, area=b['area'], world=np.array(w[:2])))
    return slots, i


def _cube_blob(img, color, prev=None):
    m = color_masks(img)[color]
    bl = blobs(m, 12, dilate=1)
    if not bl:
        return None
    if prev is not None:
        b = min(bl, key=lambda x: np.hypot(x['u'] - prev[0], x['v'] - prev[1]) - 0.05 * x['area'])
    else:
        b = max(bl, key=lambda x: x['area'])
    return (b['u'], b['v'], b['area'])


def analyse(frames, color, nth, steps=None, log=print, min_rest=None, gap_steps=12, strong_min=10.0):
    T = len(frames)
    if steps is None:
        steps = list(range(0, 5 * T, 5))
    steps = np.asarray(steps, float)
    med_dt = float(np.median(np.diff(steps))) if T > 1 else 5.0
    if min_rest is None:
        min_rest = 20.0 if med_dt <= 8 else (2.0 * med_dt if med_dt <= 12 else 0.0)
    slots, i0 = find_slots(frames, log)
    dsteps = np.diff(steps)
    steps_w = np.minimum(np.concatenate([[dsteps[0] if len(dsteps) else 5.0], dsteps]), 12.0)
    n = len(slots)
    S = np.array([s['world'] for s in slots])
    uv = np.array([[s['u'], s['v']] for s in slots])
    # world-size of a target (radius)
    r_w = 0.022
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    mids = {p: (S[p[0]] + S[p[1]]) / 2 for p in pairs}
    rads = {p: np.linalg.norm(S[p[0]] - S[p[1]]) / 2 for p in pairs}
    axes = {p: (S[p[1]] - S[p[0]]) / max(1e-6, 2 * rads[p]) for p in pairs}

    pres = np.zeros((T, n))
    base = np.zeros(n)
    yy, xx = np.mgrid[0:H, 0:W]
    disks = [((xx - s['u']) ** 2 + (yy - s['v']) ** 2) <= (s['r'] + 1) ** 2 for s in slots]
    m0 = purple_mask(frames[i0])
    base = np.array([max(1, int((m0 & d).sum())) for d in disks])
    score = np.zeros((T, len(pairs)))
    vac2 = np.zeros((T, len(pairs)), bool)
    offpts = []
    cube = []
    prev = None
    for t, img in enumerate(frames):
        m = purple_mask(img)
        pres[t] = [(m & d).sum() / b for d, b in zip(disks, base)]
        pts = []
        occ_mask = np.zeros_like(m)
        for q, d in enumerate(disks):
            if pres[t, q] >= 0.45:
                occ_mask |= d
        arm = arm_mask(img)
        for b in comps(m & ~occ_mask, 15, avoid=arm, gch=np.where(m, img[..., 1], 0).astype(float)):
            if b['area'] > 700:
                continue
            w = np.array(pixel_to_plane(b['u'], b['v'], PLANE)[:2])
            dmin = np.min(np.linalg.norm(S - w, axis=1))
            if dmin < 0.6 * r_w:
                continue
            pts.append(w)
        offpts.append(pts)
        for k, p in enumerate(pairs):
            R, M = rads[p], mids[p]
            nvac = sum(1 for q in p if pres[t, q] < 0.45 or base[q] < 25)
            vac2[t, k] = nvac == 2
            if nvac == 0:
                score[t, k] = 0.0
                continue
            ex = axes[p]
            on = []
            for w in pts:
                d = w - M
                a_ = (d @ ex) / R
                b_ = (d[0] * -ex[1] + d[1] * ex[0]) / PATH_B
                rr = np.hypot(a_, b_)
                if 0.7 < rr < 1.3:
                    on.append(w)
            sc = float(min(2, len(on))) if nvac == 2 else 0.0
            if len(on) >= 2:
                best = min(np.linalg.norm(a + b - 2 * M) for ai, a in enumerate(on) for b in on[ai + 1:])
                if best < 0.03:
                    sc = 3.0
            score[t, k] = sc
        c = _cube_blob(img, color, prev)
        cube.append(c)
        if c is not None:
            prev = c
    # ---- swap events: per pair, runs of supporting frames ----
    cand = []
    for k, p in enumerate(pairs):
        sc = score[:, k]
        t = 0
        while t < T:
            if sc[t] >= 1.5:
                t2 = t
                while True:
                    nxt = [u for u in range(t2 + 1, T) if steps[u] - steps[t2] <= gap_steps and sc[u] >= 1.5]
                    if not nxt:
                        break
                    t2 = nxt[0]
                seg = sc[t:t2 + 1]
                strong = float(np.sum(steps_w[t:t2 + 1] * (seg >= 3.0)) + 0.5 * np.sum(steps_w[t:t2 + 1] * ((seg >= 2.0) & (seg < 3.0))))
                tot = float(np.sum(steps_w[t:t2 + 1] * seg))
                cand.append(dict(pair=p, start=t, end=t2, step=float(steps[t]), end_step=float(steps[t2]),
                                 strong=strong, score=tot, dur=float(steps[t2] - steps[t])))
                t = t2 + 1
            else:
                t += 1
    smin = min(strong_min, max(5.0, med_dt))
    # merge fragments of one physical swap (same pair, starts < 28 steps apart)
    cand.sort(key=lambda c: (c['pair'], c['step']))
    mg = []
    for c in cand:
        if mg and mg[-1]['pair'] == c['pair'] and c['step'] - mg[-1]['step'] < 28:
            m_ = mg[-1]
            m_['end'] = max(m_['end'], c['end']); m_['end_step'] = max(m_['end_step'], c['end_step'])
            m_['strong'] += c['strong']; m_['score'] += c['score']; m_['dur'] = m_['end_step'] - m_['step']
        else:
            mg.append(dict(c))
    cand = mg
    cand = [c for c in cand if c['strong'] >= smin and vac2[c['start']:c['end'] + 1, pairs.index(c['pair'])].any()]
    # conflicts: overlapping events sharing a slot -> keep the stronger
    cand.sort(key=lambda c: -c['score'])
    swaps = []
    for c in cand:
        clash = False
        for s in swaps:
            if set(c['pair']) & set(s['pair']) and c['step'] <= s['end_step'] + 5 and s['step'] <= c['end_step'] + 5:
                clash = True
                break
        if not clash:
            swaps.append(c)
    swaps.sort(key=lambda c: c['step'])
    # ---- cube visits ----
    near = []
    for c in cube:
        if c is None:
            near.append(-1)
            continue
        d = np.hypot(uv[:, 0] - c[0], uv[:, 1] - c[1])
        k = int(np.argmin(d))
        near.append(k if d[k] <= max(8.0, 0.75 * slots[k]['r']) else -1)
    still = []
    for t in range(T):
        p = cube[t]
        ok = p is not None
        for dt in (-1, 1):
            j = t + dt
            while 0 <= j < T and abs(steps[j] - steps[t]) < 5 and 0 < j < T - 1:
                j += dt
            q = cube[j] if 0 <= j < T else None
            if ok and q is not None and np.hypot(p[0] - q[0], p[1] - q[1]) > 2.0:
                ok = False
        still.append(ok)
    visits = []
    t = 0
    while t < T:
        if near[t] >= 0 and still[t]:
            k = near[t]
            t2 = t
            while t2 + 1 < T and (near[t2 + 1] == k or cube[t2 + 1] is None):
                t2 += 1
            if steps[t2] - steps[t] >= min_rest and (not visits or visits[-1][0] != k or
                                                      any(visits[-1][2] < s['start'] <= t for s in swaps if k in s['pair'])):
                visits.append((k, t, t2))
            t = t2 + 1
        else:
            t += 1
    if visits and visits[0][1] == 0:
        visits = visits[1:]
    # ---- identity through swaps ----
    events = sorted([('v', v[1], v) for v in visits] + [('s', s['start'], s) for s in swaps], key=lambda e: (e[1], e[0] == 'v'))
    occ = list(range(n))          # occ[slot] = target id
    vis_ids = []
    for kind, _, e in events:
        if kind == 's':
            a, b = e['pair']
            occ[a], occ[b] = occ[b], occ[a]
        else:
            vis_ids.append(occ[e[0]])
    ans = None
    ans_partial = None
    if 1 <= nth <= len(vis_ids):
        tid = vis_ids[nth - 1]
        ans = occ.index(tid)
    elif vis_ids:
        ans_partial = occ.index(vis_ids[min(len(vis_ids), max(1, nth)) - 1])
    return dict(slots=slots, visits=visits, seq=[v[0] for v in visits], vis_ids=vis_ids, swaps=swaps,
                answer=ans, answer_partial=ans_partial, occ=occ, med_dt=med_dt, min_rest=min_rest, n_frames=T, score=score, pairs=pairs, pres=pres)

"""Perception for VideoPlaceButton: front-camera geometry, targets, cubes, video analysis."""
import numpy as np
import cv2

# Fixed front camera (identical in all 25 demos); OpenCV convention, world->camera.
K = np.array([[128., 0, 128], [0, 128., 128], [0, 0, 1]])
E = np.array([[0, 1, 0, 0],
              [0.8944272, 0, -0.44721365, -0.08944264],
              [-0.44721377, 0, -0.8944272, 0.491935]])
R = E[:, :3]
T = E[:, 3]
C = -R.T @ T
KINV = np.linalg.inv(K)
CUBE_TOP = 0.04
# Systematic offset of top-face centroid vs. true cube centre (measured over 25 demos).
CUBE_BIAS = np.array([0.0033, -0.0023])
HUE = {'red': 0, 'green': 60, 'blue': 120}


def set_calibration(Kn, En):
    global K, E, R, T, C, KINV
    K = np.asarray(Kn, float).reshape(3, 3)
    E = np.asarray(En, float).reshape(3, 4)
    R, T = E[:, :3], E[:, 3]
    C = -R.T @ T
    KINV = np.linalg.inv(K)


def pix2world(u, v, h=0.0):
    d = R.T @ KINV @ np.array([u, v, 1.0])
    s = (h - C[2]) / d[2]
    return C + s * d


def world2pix(p):
    pc = R @ np.asarray(p, float) + T
    uv = K @ pc
    return uv[:2] / uv[2]


RING_HUE = [143]   # mutable: learned from the first video frame (ring colours vary per episode)


def learn_ring_hue(im):
    """Mode hue of moderately saturated, non-wood pixels (ring colour varies per layout)."""
    hsv = cv2.cvtColor(im, cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(int)
    h, s, v = hsv.T
    m = (s >= 70) & (s <= 210) & (v >= 100) & ~((h >= 3) & (h <= 25))
    m &= np.arange(len(h)) >= 20 * im.shape[1]
    if m.sum() < 50:
        return None
    hist = np.bincount(h[m], minlength=181)[:180].astype(float)
    k = np.convolve(np.r_[hist[-5:], hist, hist[:5]], np.ones(5), 'same')[5:-5]
    return int(np.argmax(k))


def ring_hue_candidates(im, k=4):
    hsv = cv2.cvtColor(im, cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(int)
    h, s, v = hsv.T
    m = (s >= 60) & (s <= 215) & (v >= 90)
    m &= np.arange(len(h)) >= 20 * im.shape[1]
    hist = np.bincount(h[m], minlength=181)[:180].astype(float)
    sm = np.convolve(np.r_[hist[-5:], hist, hist[:5]], np.ones(5), 'same')[5:-5]
    out = []
    for _ in range(k):
        j = int(np.argmax(sm))
        if sm[j] < 20:
            break
        out.append(j)
        for d in range(-12, 13):
            sm[(j + d) % 180] = 0
    return out


def choose_ring_hue(ims, log=print):
    """Pick the ring hue giving the most ring-shaped targets (consistent over the given frames)."""
    cands = []
    h0 = learn_ring_hue(ims[0])
    if h0 is not None:
        cands.append(h0)
    for h in ring_hue_candidates(ims[0]):
        if all(min(abs(h - c), 180 - abs(h - c)) > 6 for c in cands):
            cands.append(h)
    best = None
    for h in cands:
        old = RING_HUE[0]
        RING_HUE[0] = h
        try:
            n = [len(detect_targets(im)) for im in ims]
        finally:
            RING_HUE[0] = old
        score = min(n) + 0.1 * sum(n) + (0.5 if h == h0 else 0)
        log(f'ring hue candidate {h}: targets {n}')
        if min(n) >= 2 and (best is None or score > best[0]):
            best = (score, h)
    if best is not None:
        RING_HUE[0] = best[1]
    elif h0 is not None:
        RING_HUE[0] = h0
    return RING_HUE[0]


def purple_mask(im, hue=None):
    hue = RING_HUE[0] if hue is None else hue
    hsv = cv2.cvtColor(im, cv2.COLOR_RGB2HSV)
    h = hsv[..., 0].astype(int)
    dh = np.abs(h - hue)
    dh = np.minimum(dh, 180 - dh)
    return ((dh <= 15) & (hsv[..., 1] >= 60) & (hsv[..., 1] <= 215)
            & (hsv[..., 2] >= 80)).astype(np.uint8)


def detect_targets(im, min_top=20):
    """Targets = clusters of concentric purple components. Returns list of dicts."""
    m = purple_mask(im)
    m[:min_top] = 0
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, connectivity=4)
    comps = [(cen[i], st[i]) for i in range(1, n) if st[i][4] >= 3]
    comps.sort(key=lambda c: -c[1][4])
    used = [False] * len(comps)
    targets = []
    for i, (c, s) in enumerate(comps):
        if used[i]:
            continue
        group = [i]
        used[i] = True
        for j, (c2, s2) in enumerate(comps):
            if not used[j] and np.hypot(*(c2 - c)) <= 4.0:
                group.append(j)
                used[j] = True
        outer = comps[group[0]]
        area = sum(comps[g][1][4] for g in group)
        w, h = outer[1][2], outer[1][3]
        if area < 40 or w < 9 or h < 7 or w > 40 or h > 36:
            continue
        if len(group) < 2 and area < 80:
            continue
        u, v = outer[0]
        targets.append({'u': float(u), 'v': float(v), 'area': int(area), 'w': int(w), 'h': int(h)})
    # pixel masks of outer components for occupancy tests
    for t in targets:
        t['world'] = pix2world(t['u'], t['v'], 0.0)[:2]
    return targets


def target_masks(im, targets, rad_scale=1.0):
    """Reference purple pixels belonging to each target (ellipse around its centre)."""
    m = purple_mask(im)
    out = []
    H, W = m.shape
    yy, xx = np.mgrid[0:H, 0:W]
    for t in targets:
        a = t['w'] / 2.0 * rad_scale + 0.5
        b = t['h'] / 2.0 * rad_scale + 0.5
        ell = ((xx - t['u']) / a) ** 2 + ((yy - t['v']) / b) ** 2 <= 1.0
        out.append(ell & (m > 0))
    return out


def cube_mask(im, col):
    hsv = cv2.cvtColor(im, cv2.COLOR_RGB2HSV)
    h = hsv[..., 0].astype(int)
    dh = np.minimum(np.abs(h - HUE[col]), 180 - np.abs(h - HUE[col]))
    return ((dh < 12) & (hsv[..., 1] > 200) & (hsv[..., 2] > 90)).astype(np.uint8), hsv[..., 2]


def find_cube(im, col, min_top=30, min_area=40, near=None):
    """Largest cube-coloured blob. Returns dict with world xy (centre), yaw, pixel stats."""
    m, v = cube_mask(im, col)
    m[:min_top] = 0
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return None
    cands = [i for i in range(1, n) if st[i][4] >= min_area]
    if not cands:
        return None
    if near is not None:
        i = min(cands, key=lambda i: np.hypot(cen[i][0] - near[0], cen[i][1] - near[1]))
    else:
        i = max(cands, key=lambda i: st[i][4])
    comp = lab == i
    top = comp & (v > 200)
    ys, xs = np.nonzero(top)
    if len(xs) < 8:
        ys, xs = np.nonzero(comp)
        topok = False
    else:
        topok = True
    u, vv = xs.mean(), ys.mean()
    w = pix2world(u, vv, CUBE_TOP)[:2] - CUBE_BIAS
    yaw = 0.0
    if topok and len(xs) >= 12:
        pts = np.array([pix2world(x, y, CUBE_TOP)[:2] for x, y in zip(xs, ys)], np.float32) * 1000.0
        rect = cv2.minAreaRect(pts)
        ang = float(rect[2])
        yaw = ((ang + 45.0) % 90.0) - 45.0
        yaw = np.radians(yaw)
    return {'u': float(u), 'v': float(vv), 'area': int(st[i][4]), 'world': w, 'yaw': float(yaw),
            'top_ok': topok, 'bbox': [int(x) for x in st[i][:4]]}


def parse_instruction(text):
    t = (text or '').lower()
    col = None
    best = 10 ** 9
    for c in HUE:
        k = t.find(c + ' cube')
        if k < 0:
            k = t.find(c)
        if 0 <= k < best:
            best, col = k, c
    when = None
    if 'before' in t and 'after' in t:
        when = 'before' if t.find('before') < t.find('after') else 'after'
    elif 'before' in t:
        when = 'before'
    elif 'after' in t:
        when = 'after'
    return col, when


def analyze_video(frames, steps, col, log=print):
    """frames: list of front RGB uint8 images in order (video), steps: list of step indices.
    Returns dict: targets (reference from first frame), dwell sequence, swap pair."""
    ref = frames[0]
    targets = detect_targets(ref)
    log(f'video: {len(frames)} frames, ref targets {[(round(t["u"]), round(t["v"])) for t in targets]}')
    if not targets:
        return {'targets': [], 'dwells': [], 'swap': None}
    tw = np.array([t['world'] for t in targets])
    # cube trajectory
    seq = []
    prev = None
    for k, im in enumerate(frames):
        cb = find_cube(im, col, near=prev)
        if cb is None:
            seq.append(None)
            continue
        prev = (cb['u'], cb['v'])
        d = np.hypot(*(tw - cb['world']).T)
        j = int(np.argmin(d))
        seq.append((j if d[j] < 0.03 else -1, cb['u'], cb['v'], float(d[j])))
    # stationary-on-target segments
    dwells = []
    k = 0
    n = len(frames)
    while k < n:
        s = seq[k]
        if s is None or s[0] < 0:
            k += 1
            continue
        j = s[0]
        a = k
        while k + 1 < n and seq[k + 1] is not None and seq[k + 1][0] == j \
                and np.hypot(seq[k + 1][1] - seq[a][1], seq[k + 1][2] - seq[a][2]) < 3.0:
            k += 1
        dur = steps[k] - steps[a]
        cnt = k - a + 1
        dist = float(np.mean([seq[q][3] for q in range(a, k + 1)]))
        dwells.append({'target': j, 'start': steps[a], 'end': steps[k], 'frames': cnt, 'dur': dur,
                       'dist': dist})
        k += 1
    # keep long dwells (threshold adapts to frame spacing), merge consecutive same-target dwells
    gaps = np.diff(steps) if len(steps) > 1 else np.array([1])
    g = float(np.median(gaps)) if len(gaps) else 1.0
    min_dur = 20 if g <= 6 else max(0, min(20, 20 - g))
    good = []
    for d in dwells:
        if d['dur'] >= min_dur and (g <= 6 or d['frames'] >= 1):
            if good and good[-1]['target'] == d['target']:
                good[-1]['end'] = d['end']; good[-1]['frames'] += d['frames']; good[-1]['dur'] = good[-1]['end'] - good[-1]['start']
                good[-1]['dist'] = min(good[-1]['dist'], d['dist'])
            else:
                good.append(dict(d))
    for d in good:
        d['eff'] = d['dur'] + g
    log(f'video dwells: {[(d["target"], d["start"], d["end"], round(d["dist"]*1000)) for d in good]}')
    # swap detection: frames with new purple pixels outside reference target areas
    refm = cv2.dilate(purple_mask(ref), np.ones((5, 5), np.uint8))
    tmasks = target_masks(ref, targets)
    last_dwell_end = good[-1]['end'] if good else steps[0]
    nt = len(targets)
    score = np.zeros((nt, nt))
    nmov = 0
    for k, im in enumerate(frames):
        pm = purple_mask(im)
        pm[:20] = 0
        new = int((pm & (1 - refm)).sum())
        if new < 25:
            continue
        occ = np.array([pm[m].mean() if m.sum() else 1.0 for m in tmasks])
        nmov += 1
        vac = 1.0 - occ
        for i in range(nt):
            for j in range(i + 1, nt):
                score[i, j] += vac[i] + vac[j] - 0.5 * (vac.sum() - vac[i] - vac[j])
    swap = None
    if nmov:
        i, j = np.unravel_index(np.argmax(score), score.shape)
        if score[i, j] > 0.3:
            swap = (int(i), int(j))
    log(f'video swap: frames_with_motion={nmov} pair={swap} score={score.max() if nt>1 else 0:.2f}')
    return {'targets': targets, 'dwells': good, 'swap': swap, 'seq': seq}


def choose_target(info, when, log=print):
    """Index (into info['targets']) of the answer target after applying the swap."""
    dw = info['dwells']
    if not dw:
        return None, 'no dwells'
    # A (placed before the press) = longest dwell; B (after the press) = longest later dwell
    # on another target. Ties (sparse frames) are broken by how centred the cube was.
    def key(d):
        return (d['eff'], -d['dist'])
    ia = max(range(len(dw)), key=lambda i: key(dw[i]))
    A = dw[ia]['target']
    later = [d for d in dw[ia + 1:] if d['target'] != A]
    B = max(later, key=key)['target'] if later else None
    if when == 'before':
        ans = A
    else:
        ans = B if B is not None else A
    why = f'{when}: A={A} B={B} dwells={[(d["target"], d["eff"]) for d in dw]}'
    sw = info.get('swap')
    if sw and ans in sw:
        ans2 = sw[1] if ans == sw[0] else sw[0]
        why += f'; swapped {ans}->{ans2}'
        ans = ans2
    return ans, why


def all_cubes(im, min_top=30, min_area=40):
    """World xy of every cube-coloured blob (any colour)."""
    out = []
    for col in HUE:
        m, v = cube_mask(im, col)
        m[:min_top] = 0
        n, lab, st, cen = cv2.connectedComponentsWithStats(m)
        for i in range(1, n):
            if st[i][4] < min_area:
                continue
            comp = lab == i
            top = comp & (v > 200)
            ys, xs = np.nonzero(top)
            if len(xs) < 5:
                ys, xs = np.nonzero(comp)
            w = pix2world(xs.mean(), ys.mean(), CUBE_TOP)[:2] - CUBE_BIAS
            out.append({'col': col, 'world': w, 'u': float(xs.mean()), 'v': float(ys.mean())})
    return out


def finger_clearance(center, yaw, others, reach=0.05):
    """Min distance from the two finger positions (closing axis at gripper yaw) to other cubes."""
    ax = np.array([-np.sin(yaw), np.cos(yaw)])
    best = 1.0
    for o in others:
        for sgn in (-1, 1):
            fp = np.asarray(center) + sgn * reach * ax
            best = min(best, float(np.linalg.norm(fp - o['world'])))
    return best

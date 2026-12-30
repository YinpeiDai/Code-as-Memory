"""Pixel-space container tracker for the conditioning video (front camera RGB only)."""
import numpy as np

COLORS = ('red', 'green', 'blue')


def _label(mask):
    try:
        from scipy import ndimage
        return ndimage.label(mask)
    except Exception:  # simple BFS fallback
        H, W = mask.shape
        lab = np.zeros((H, W), int); n = 0
        for v in range(H):
            for u in range(W):
                if mask[v, u] and not lab[v, u]:
                    n += 1; st = [(v, u)]; lab[v, u] = n
                    while st:
                        a, b = st.pop()
                        for c, d in ((a+1, b), (a-1, b), (a, b+1), (a, b-1)):
                            if 0 <= c < H and 0 <= d < W and mask[c, d] and not lab[c, d]:
                                lab[c, d] = n; st.append((c, d))
        return lab, n


def white_mask(rgb, vmin=32):
    rgb = np.asarray(rgb)[..., :3].astype(int)
    mx = rgb.max(-1); mn = rgb.min(-1)
    m = (mx - mn < 40) & (mx > 110)
    m[:vmin, :] = False
    return m


def white_blobs(rgb, minpix=40, vmin=32):
    m = white_mask(rgb, vmin)
    lab, n = _label(m)
    out = []
    for i in range(1, n + 1):
        vs, us = np.nonzero(lab == i)
        if len(us) < minpix:
            continue
        out.append(dict(n=len(us), u=float(us.mean()), v=float(vs.mean())))
    return out


def color_blobs(rgb, minpix=8):
    rgb = np.asarray(rgb)[..., :3].astype(int)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    masks = {'red': (r > 120) & (g < 70) & (b < 70) & (r - g > 80),
             'green': (g > 100) & (r < 90) & (b < 90) & (g - r > 50),
             'blue': (b > 100) & (r < 70) & (g < 90) & (b - r > 50)}
    out = {}
    for k, m in masks.items():
        m[:20, :] = False
        lab, n = _label(m)
        best = None
        for i in range(1, n + 1):
            vs, us = np.nonzero(lab == i)
            if len(us) >= minpix and (best is None or len(us) > best['n']):
                best = dict(n=len(us), u=float(us.mean()), v=float(vs.mean()))
        out[k] = best
    return out


def kmeans_step(rgb, cents, iters=6):
    m = white_mask(rgb)
    vs, us = np.nonzero(m)
    if len(us) < 20:
        return cents, False
    P = np.stack([us, vs], 1).astype(float)
    C = np.array(cents, float)
    for _ in range(iters):
        d = ((P[:, None, :] - C[None]) ** 2).sum(-1)
        a = d.argmin(1)
        newC = C.copy()
        for k in range(len(C)):
            sel = a == k
            if sel.sum() >= 5:
                newC[k] = P[sel].mean(0)
        if np.abs(newC - C).max() < 0.05:
            C = newC; break
        C = newC
    return C, True


def analyse_video(frames, log=print):
    """frames: list of HxWx3 front RGB arrays in temporal order.
    Returns dict(cube_px={color:(u,v)}, n=N, final=[(u,v)...], owner={color: idx}, ok=bool)."""
    res = dict(ok=False)
    # 1. cube colours before containers appear
    cube_px = {}
    start = None
    for i, fr in enumerate(frames):
        wb = white_blobs(fr)
        if len(wb) == 0:
            cb = color_blobs(fr)
            for c, b in cb.items():
                if b is not None:
                    cube_px[c] = (b['u'], b['v'])
        else:
            start = i
            break
    if start is None:
        log('analyse_video: containers never appeared'); return res
    if not cube_px:
        log('analyse_video: WARNING no cube-only frames; trying colours in first frame')
        for c, b in color_blobs(frames[0]).items():
            if b is not None:
                cube_px[c] = (b['u'], b['v'])
    # 2. count containers: blobs (area-aware, merges count double) and max over whole video
    areas = []
    for j in range(start, min(len(frames), start + 4)):
        areas += [b['n'] for b in white_blobs(frames[j])]
    unit = float(np.median([a for a in areas if a > 150])) if any(a > 150 for a in areas) else 420.0
    unit = min(max(unit, 250.0), 600.0)
    j0 = start
    wb = white_blobs(frames[j0])
    n_area = int(sum(max(1, int(round(b['n'] / unit))) for b in wb))
    n_max = max(len(white_blobs(fr)) for fr in frames[start:])
    N = max(n_area, n_max, len(cube_px))
    # init centres: cube positions, then farthest white pixels
    m = white_mask(frames[j0]); vs, us = np.nonzero(m)
    P = np.stack([us, vs], 1).astype(float)
    cols = [c for c in COLORS if c in cube_px]
    C = [[cube_px[c][0], cube_px[c][1] - 4.0] for c in cols]
    while len(C) < N and len(P):
        d = np.min(((P[:, None, :] - np.array(C)[None]) ** 2).sum(-1), 1) if C else np.zeros(len(P))
        C.append(P[int(d.argmax())].tolist())
    cents, _ = kmeans_step(frames[j0], np.array(C, float), iters=10)
    owner = {}
    for c in cols:
        d = ((cents - np.array([cube_px[c][0], cube_px[c][1] - 4.0])) ** 2).sum(1)
        owner[c] = int(d.argmin())
    log(f'analyse_video: start={start} j0={j0} N={N} n_area={n_area} n_max={n_max} unit={unit:.0f} cubes={ {k:(round(a),round(b)) for k,(a,b) in cube_px.items()} } owner={owner}')
    # 3. track: detect N blobs per frame, Hungarian-assign, then enforce CCW-swap prior
    traj = [cents.copy()]
    nfix = 0
    for j in range(j0 + 1, len(frames)):
        det = detect_n(frames[j], N, unit, cents)
        if det is None:
            traj.append(cents.copy()); continue
        new = assign(cents, det)
        new, fixed = ccw_fix(cents, new)
        nfix += fixed
        cents = new
        traj.append(cents.copy())
    log(f'analyse_video: tracked {len(frames)-j0-1} frames, ccw fixes={nfix}')
    res.update(ok=True, cube_px=cube_px, n=N, final=[tuple(map(float, c)) for c in cents], owner=owner,
               traj=np.array(traj), j0=j0)
    return res


def detect_n(rgb, N, unit, prev):
    """Return N container centroids (u,v) in this frame or None."""
    m = white_mask(rgb)
    lab, n = _label(m)
    blobs = []
    for i in range(1, n + 1):
        vs, us = np.nonzero(lab == i)
        if len(us) < 40:
            continue
        blobs.append(np.stack([us, vs], 1).astype(float))
    if not blobs:
        return None
    k = [max(1, int(round(len(b) / unit))) for b in blobs]
    # adjust counts to sum N: add to the blobs with largest area per count / remove from smallest
    while sum(k) < N:
        i = int(np.argmax([len(b) / kk for b, kk in zip(blobs, k)])); k[i] += 1
    while sum(k) > N:
        cand = [i for i in range(len(k)) if k[i] > 1]
        if cand:
            i = min(cand, key=lambda i: len(blobs[i]) / k[i]); k[i] -= 1
        else:  # more blobs than containers: drop smallest
            i = int(np.argmin([len(b) for b in blobs])); blobs.pop(i); k.pop(i)
    out = []
    for b, kk in zip(blobs, k):
        if kk == 1:
            out.append(b.mean(0)); continue
        # init along principal axis, or from previous centroids inside bbox
        mu = b.mean(0); c = np.cov((b - mu).T); w, V = np.linalg.eigh(c); ax = V[:, -1]
        proj = (b - mu) @ ax
        C = np.array([mu + ax * q for q in np.quantile(proj, (np.arange(kk) + 0.5) / kk)])
        for _ in range(10):
            a = ((b[:, None] - C[None]) ** 2).sum(-1).argmin(1)
            C = np.array([b[a == i].mean(0) if (a == i).sum() > 3 else C[i] for i in range(kk)])
        out += list(C)
    return np.array(out[:N]) if len(out) >= N else None


def assign(prev, det):
    from itertools import permutations
    N = len(prev)
    try:
        from scipy.optimize import linear_sum_assignment
        cost = ((prev[:, None] - det[None]) ** 2).sum(-1)
        r, c = linear_sum_assignment(cost)
        new = prev.copy(); new[r] = det[c]; return new
    except Exception:
        best = None
        for p in permutations(range(N)):
            cst = sum(((prev[i] - det[p[i]]) ** 2).sum() for i in range(N))
            if best is None or cst < best[0]:
                best = (cst, p)
        return np.array([det[best[1][i]] for i in range(N)])


def ccw_fix(prev, new, move_thr=2.0, ang_thr=8.0):
    """Swaps always rotate the pair counter-clockwise in image (u right, v down) coords
    (cross(d0,d1) > 0). If the nearest assignment implies a clockwise rotation, the true
    motion was CCW past 90 degrees: exchange the pair's labels."""
    disp = np.linalg.norm(new - prev, axis=1)
    mv = [i for i in range(len(prev)) if disp[i] > move_thr]
    if len(mv) != 2:
        return new, 0
    i, j = mv
    d0 = prev[j] - prev[i]; d1 = new[j] - new[i]
    ang = np.degrees(np.arctan2(d0[0] * d1[1] - d0[1] * d1[0], d0 @ d1))
    if ang < -ang_thr:
        new = new.copy(); new[[i, j]] = new[[j, i]]
        return new, 1
    return new, 0

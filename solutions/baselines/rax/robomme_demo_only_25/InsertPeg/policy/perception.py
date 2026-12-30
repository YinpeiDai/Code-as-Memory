"""Scene + conditioning-video perception for InsertPeg (front camera)."""
import numpy as np
from scipy import ndimage

# Fixed front camera calibration observed in all demonstrations (fallback only).
FRONT_K = np.array([[128., 0., 128.], [0., 128., 128.], [0., 0., 1.]])
FRONT_E = np.array([[0., 1., 0., 0.],
                    [0.894427, 0., -0.447214, -0.0894427],
                    [-0.447214, 0., -0.894427, 0.491935]])
BOX_LONG, BOX_SHORT, BOX_H = 0.100, 0.080, 0.081
PEG_LEN, PEG_W = 0.100, 0.020


def backproject(depth_m, K, E):
    H, Wd = depth_m.shape
    v, u = np.mgrid[0:H, 0:Wd]
    x = (u + 0.5 - K[0, 2]) / K[0, 0] * depth_m
    y = (v + 0.5 - K[1, 2]) / K[1, 1] * depth_m
    C = np.stack([x, y, depth_m], -1)
    return (C - E[:, 3]) @ E[:, :3]


def plane_points(K, E, zplane, H=256, Wd=256):
    """World points of each pixel's ray intersected with plane z=zplane."""
    v, u = np.mgrid[0:H, 0:Wd]
    d = np.stack([(u + 0.5 - K[0, 2]) / K[0, 0], (v + 0.5 - K[1, 2]) / K[1, 1], np.ones_like(u, float)], -1)
    R, t = E[:, :3], E[:, 3]
    cam = -R.T @ t
    dw = d @ R  # R^T d
    s = (zplane - cam[2]) / dw[..., 2]
    return cam + s[..., None] * dw


def project(K, E, P):
    P = np.atleast_2d(P)
    c = P @ E[:, :3].T + E[:, 3]
    uv = c @ K.T
    return uv[:, :2] / uv[:, 2:3]


def min_area_rect(pts):
    import cv2
    (cx, cy), (w, h), ang = cv2.minAreaRect(pts.astype(np.float32))
    return np.array([cx, cy]), w, h, ang


def segment_scene(W, rgb, valid=None):
    """W: HxWx3 world points, rgb: HxWx3. Returns dict with box and pegs."""
    z = W[..., 2]
    ok = np.isfinite(z)
    if valid is not None:
        ok &= valid
    inside = ok & (W[..., 0] > -0.45) & (W[..., 0] < 0.35) & (np.abs(W[..., 1]) < 0.45)
    mb = inside & (z > 0.03) & (z < 0.14)
    lab, n = ndimage.label(mb)
    if n == 0:
        raise RuntimeError('no box found')
    sizes = ndimage.sum(mb, lab, range(1, n + 1))
    bi = int(np.argmax(sizes)) + 1
    P = W[lab == bi]
    ztop = np.percentile(P[:, 2], 98)
    top = P[np.abs(P[:, 2] - ztop) < 0.006]
    c, w, h, ang = min_area_rect(top[:, :2])
    a = np.deg2rad(ang) if w >= h else np.deg2rad(ang + 90)
    ax = np.array([np.cos(a), np.sin(a)])
    box = dict(center=c, axis=ax, dims=(max(w, h), min(w, h)), ztop=float(ztop), mask=(lab == bi), npts=len(P))
    # pegs
    rel = W[..., :2] - c
    al = rel @ ax
    pe = rel @ np.array([-ax[1], ax[0]])
    near_box = (np.abs(al) < BOX_LONG / 2 + 0.012) & (np.abs(pe) < BOX_SHORT / 2 + 0.012)
    mp = inside & (z > 0.004) & (z < 0.035) & ~near_box
    mp = ndimage.binary_opening(mp, iterations=1) | (mp & ndimage.binary_erosion(mp, iterations=0))
    lab2, n2 = ndimage.label(mp)
    pegs = []
    for j in range(1, n2 + 1):
        m = lab2 == j
        if m.sum() < 12:
            continue
        pegs.extend(_fit_pegs(W, rgb, m))
    return dict(box=box, pegs=pegs)


def _fit_pegs(W, rgb, m, depth=0):
    Q = W[m]
    topm = m & (W[..., 2] > 0.013)
    T = W[topm] if topm.sum() >= 8 else Q
    c0 = T[:, :2].mean(0)
    U, S, Vt = np.linalg.svd(T[:, :2] - c0, full_matrices=False)
    ax = Vt[0]
    t = (T[:, :2] - c0) @ ax
    lo, hi = np.percentile(t, 1), np.percentile(t, 99)
    length = hi - lo
    if length > 0.135 and depth < 2:
        # merged pegs: split by k-means along all pixels (2 clusters)
        ys, xs = np.where(m)
        pts = W[ys, xs, :2]
        from scipy.cluster.vq import kmeans2
        try:
            _, labels = kmeans2(pts, 2, minit='++', seed=0)
        except Exception:
            labels = None
        if labels is not None and len(set(labels)) == 2:
            out = []
            for L in (0, 1):
                mm = np.zeros_like(m)
                mm[ys[labels == L], xs[labels == L]] = True
                if mm.sum() >= 12:
                    out.extend(_fit_pegs(W, rgb, mm, depth + 1))
            return out
    center = c0 + ax * (lo + hi) / 2
    # end colours: pixels of the whole mask by along coordinate
    ys, xs = np.where(m)
    tt = (W[ys, xs, :2] - center) @ ax
    cols = rgb[ys, xs].astype(float)
    selA = tt > 0.012
    selB = tt < -0.012
    colA = np.median(cols[selA], 0) if selA.sum() >= 3 else None
    colB = np.median(cols[selB], 0) if selB.sum() >= 3 else None
    return [dict(center=center, axis=ax, length=float(length), mask=m, colA=colA, colB=colB, npix=int(m.sum()))]


# ---------------------------------------------------------------- video
def analyse_video(frames, init_rgb, scene, K=FRONT_K, E=FRONT_E, log=print):
    """frames: list of HxWx3 front images in video order (may include reset frames).
    Returns dict(peg_index, grasp_sign (+1: grasp half along +axis), side (+1/-1 along box axis), confidences)."""
    pegs, box = scene['pegs'], scene['box']
    init = init_rgb.astype(np.int16)
    F = [f.astype(np.int16) for f in frames]
    nF = len(F)
    # --- grasped peg: fraction of mask pixels changed, per frame
    changed = [np.abs(f - init).max(-1) > 35 for f in F]
    score = np.zeros((len(pegs), nF))
    for i, p in enumerate(pegs):
        core = ndimage.binary_erosion(p['mask'], iterations=1)
        if core.sum() < 5:
            core = p['mask']
        for k in range(nF):
            score[i, k] = changed[k][core].mean()
    gone = score > 0.6
    frac = gone.mean(1)
    order = np.argsort(-frac)
    pi = int(order[0])
    conf_peg = float(frac[order[0]] - (frac[order[1]] if len(pegs) > 1 else 0))
    log(f'video: peg gone-fraction {np.round(frac, 2).tolist()} -> peg {pi}')
    peg = pegs[pi]
    # frames where the target peg is gone (after lift, before reset)
    gone_idx = [k for k in range(nF) if gone[pi, k]]
    # --- colour models
    cA, cB = peg['colA'], peg['colB']
    Pz = plane_points(K, E, 0.04)
    rel = Pz[..., :2] - box['center']
    bax = box['axis']
    al = rel @ bax
    pe = rel @ np.array([-bax[1], bax[0]])
    allpeg = np.zeros(init.shape[:2], bool)
    for p in pegs:
        allpeg |= p['mask']
    allpeg = ndimage.binary_dilation(allpeg, iterations=2)
    votes_side, votes_head = 0.0, 0.0
    used = 0
    details = []
    for k in gone_idx:
        f = F[k]
        ch = changed[k] & ~allpeg
        res = {}
        for name, c in (('A', cA), ('B', cB)):
            if c is None:
                continue
            dA = np.abs(f - np.asarray(c)).sum(-1)
            other = cB if name == 'A' else cA
            dO = np.abs(f - np.asarray(other)).sum(-1) if other is not None else 1e9
            m = ch & (dA < 60) & (dA < dO)
            m = ndimage.binary_opening(m)
            if m.sum() >= 4:
                res[name] = (m.sum(), np.median(al[m]), np.median(pe[m]))
        if not res:
            continue
        # accept only frames where the peg lies near the box axis line
        near = {n: r for n, r in res.items() if abs(r[2]) < 0.05 and 0.03 < abs(r[1]) < 0.35}
        if not near:
            continue
        sgn = np.sign(np.mean([r[1] for r in near.values()]))
        w = sum(r[0] for r in near.values())
        votes_side += sgn * w
        if 'A' in near and 'B' in near:
            # head = colour closer to box centre
            h = 1.0 if abs(near['A'][1]) < abs(near['B'][1]) else -1.0
            votes_head += h * min(near['A'][0], near['B'][0])
        details.append((k, {n: (int(r[0]), round(float(r[1]), 3), round(float(r[2]), 3)) for n, r in near.items()}))
        used += 1
    side = 1 if votes_side >= 0 else -1
    # head A => grasped half is B (negative axis direction)
    head_sign = 1 if votes_head >= 0 else -1  # +1: head is A (along +peg axis)
    grasp_sign = -head_sign
    log(f'video: used {used} frames; side votes {votes_side:.0f}, head votes {votes_head:.0f}; details {details[:12]}')
    return dict(peg_index=pi, grasp_sign=grasp_sign, side=side, conf_peg=conf_peg,
                votes_side=float(votes_side), votes_head=float(votes_head), used=used)


# ---------------------------------------------------------------- simple gripper renderer
def _box_points(center, half, R, n=7):
    g = np.linspace(-1, 1, n)
    pts = []
    for ax in range(3):
        for s in (-1, 1):
            a, b = [i for i in range(3) if i != ax]
            A, B = np.meshgrid(g, g)
            P = np.zeros((A.size, 3))
            P[:, ax] = s
            P[:, a] = A.ravel()
            P[:, b] = B.ravel()
            pts.append(P)
    P = np.concatenate(pts) * np.asarray(half)
    return P @ R.T + center


def gripper_boxes(tcp, yaw, opening=0.02, peg_dir=0, peg_offset=0.025, hand_only=False):
    """List of (center, half, R) boxes in world frame. peg_dir=+1/-1 adds a held peg whose head
    points along +/- gripper x; 0: no peg."""
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
    tcp = np.asarray(tcp, float)
    loc = [((0, opening / 2 + 0.009, 0.026), (0.011, 0.009, 0.027)),
           ((0, -opening / 2 - 0.009, 0.026), (0.011, 0.009, 0.027)),
           ((0, 0, 0.083), (0.03, 0.1, 0.032)),
           ((0, 0, 0.16), (0.045, 0.045, 0.045))]
    out = [(tcp + R @ np.array(p), h, R) for p, h in loc]
    if peg_dir:
        out.append((tcp + R @ np.array([peg_dir * peg_offset, 0, 0]), (PEG_LEN / 2, PEG_W / 2, PEG_W / 2), R))
    return out


def render_mask(boxes, K=FRONT_K, E=FRONT_E, H=256, Wd=256, n=9):
    m = np.zeros((H, Wd), bool)
    for c, h, R in boxes:
        P = _box_points(c, h, R, n)
        uv = project(K, E, P)
        u = np.round(uv[:, 0]).astype(int)
        v = np.round(uv[:, 1]).astype(int)
        ok = (u >= 0) & (u < Wd) & (v >= 0) & (v < H)
        m[v[ok], u[ok]] = True
    m = ndimage.binary_closing(m, iterations=2)
    return ndimage.binary_fill_holes(m)


def _iou(a, b):
    i = (a & b).sum()
    u = (a | b).sum()
    return i / u if u else 0.0


def infer_grasp_end(pre_ch, peg, K=FRONT_K, E=FRONT_E, post_ch=(), zs=(0.01, 0.03, 0.06, 0.1, 0.15, 0.2)):
    """pre_ch: changed masks before the peg disappears; post_ch: masks soon after it disappears
    (lift above its original place). Returns (sign, score_plus, score_minus)."""
    yaw = np.arctan2(peg['axis'][1], peg['axis'][0])
    best = {}
    for sgn in (1, -1):
        G = peg['center'] + sgn * 0.025 * peg['axis']
        sc = 0.0
        if pre_ch:
            masks = [render_mask(gripper_boxes((G[0], G[1], z), yaw, opening=0.08), K, E) for z in zs]
            sc = max(sc, max(_iou(m, c) for m in masks for c in pre_ch))
        if post_ch:
            masks = [render_mask(gripper_boxes((G[0], G[1], z), yaw, opening=0.02, peg_dir=-sgn), K, E)
                     for z in zs]
            sc = max(sc, max(_iou(m, c) for m in masks for c in post_ch))
        best[sgn] = sc
    return (1 if best[1] >= best[-1] else -1), best[1], best[-1]


def infer_side(frames_ch, box, K=FRONT_K, E=FRONT_E, alongs=(0.07, 0.1, 0.13, 0.16, 0.2), zs=(0.04, 0.1, 0.19)):
    ax = box['axis']
    best = {}
    for sgn in (1, -1):
        u = -sgn * ax  # insertion direction (towards box)
        yaw = np.arctan2(u[1], u[0])
        sc = 0.0
        for a in alongs:
            P = box['center'] + sgn * a * ax
            for z in zs:
                m = render_mask(gripper_boxes((P[0], P[1], z), yaw, opening=0.02, peg_dir=1), K, E)
                for c in frames_ch:
                    sc = max(sc, _iou(m, c))
        best[sgn] = sc
    return (1 if best[1] >= best[-1] else -1), best[1], best[-1]


def analyse_video2(frames, init_rgb, scene, K=FRONT_K, E=FRONT_E, log=print, thr=35):
    pegs, box = scene['pegs'], scene['box']
    init = init_rgb.astype(np.int16)
    ref = init
    if len(frames) >= 4:
        f0 = frames[0].astype(np.int16)
        # use the video's own first frame as reference when it matches the scene closely
        if np.mean(np.abs(f0 - init).max(-1) > thr) < 0.02:
            ref = f0
    changed = [np.abs(f.astype(np.int16) - ref).max(-1) > thr for f in frames]
    changed = [ndimage.binary_opening(c) for c in changed]
    nF = len(frames)
    score = np.zeros((len(pegs), nF))
    for i, p in enumerate(pegs):
        core = ndimage.binary_erosion(p['mask'], iterations=1)
        if core.sum() < 5:
            core = p['mask']
        for k in range(nF):
            score[i, k] = changed[k][core].mean()
    gone = score > 0.6
    frac = gone.mean(1)
    order = np.argsort(-frac)
    pi = int(order[0])
    conf_peg = float(frac[order[0]] - (frac[order[1]] if len(pegs) > 1 else 0))
    peg = pegs[pi]
    gidx = [k for k in range(nF) if gone[pi, k]]
    first_gone = gidx[0] if gidx else nF
    # long run of gone frames: frames from first_gone up to the last gone frame
    last_gone = gidx[-1] if gidx else nF - 1
    pre = [changed[k] for k in range(0, first_gone) if score[pi, k] > 0.02]
    post = [changed[k] for k in range(first_gone, last_gone + 1)]
    gs, sp, sm = infer_grasp_end(pre, peg, K, E, post_ch=post[:max(3, len(post) // 3)])
    sd, s1, s2 = infer_side(post, box, K, E)
    cA, cB = scene.get('colors', {}).get(pi, (peg.get('colA'), peg.get('colB')))
    pidx = list(range(first_gone, last_gone + 1))
    hc = {s_: infer_head_color(frames, changed, pidx, init_rgb, box, s_, cA, cB, K, E, log) for s_ in (1, -1)}
    v1, v2 = abs(hc[1][1]), abs(hc[-1][1])
    side_src = 'iou'
    # colour corridor evidence (demos: true side |vote| >= 6x the other) overrides the render IoU
    if max(v1, v2) > 20 and max(v1, v2) > 2.5 * min(v1, v2):
        sd = 1 if v1 > v2 else -1
        side_src = 'colour'
    hv, hs = hc[sd]
    log(f'side from {side_src}: colour |votes| +1={v1:.1f} -1={v2:.1f} iou {s1:.2f}/{s2:.2f} -> side={sd}')
    if hv != 0:
        gs = -hv  # head on +axis half (A) -> grasped half is -axis
    log(f'video2: frames={nF} peg-gone-frac={np.round(frac, 2).tolist()} peg={pi} pre={len(pre)} post={len(post)} '
        f'grasp_sign={gs} ({sp:.2f} vs {sm:.2f}) side={sd} ({s1:.2f} vs {s2:.2f})')
    return dict(peg_index=pi, grasp_sign=gs, side=sd, conf_peg=conf_peg, end_scores=(sp, sm), side_scores=(s1, s2),
                n_pre=len(pre), n_post=len(post))


def _chroma(c):
    c = np.asarray(c, float)
    s = c.sum(-1, keepdims=True) + 1e-6
    return c / s, s[..., 0] / 3


def peg_half_colors(W, rgb, peg):
    """Median colours of the +axis half (A) and -axis half (B) from top-face pixels."""
    m = peg['mask'] & (W[..., 2] > 0.012)
    if m.sum() < 10:
        m = peg['mask']
    ys, xs = np.where(m)
    tt = (W[ys, xs, :2] - peg['center']) @ peg['axis']
    cols = rgb[ys, xs].astype(float)
    a, b = tt > 0.01, tt < -0.01
    cA = np.median(cols[a], 0) if a.sum() >= 3 else None
    cB = np.median(cols[b], 0) if b.sum() >= 3 else None
    return cA, cB


def infer_head_color(frames, changed, idxs, init_rgb, box, side, cA, cB, K=FRONT_K, E=FRONT_E, log=print, single_w=0.02):
    """In frames idxs (peg held), find A/B coloured changed pixels in the insertion corridor.
    Returns +1 if head (end closer to box) is A, -1 if B, 0 unknown; and a score."""
    if cA is None or cB is None:
        return 0, 0.0
    Pz = plane_points(K, E, 0.04)
    rel = Pz[..., :2] - box['center']
    ax = box['axis']
    al = side * (rel @ ax)
    pe = rel @ np.array([-ax[1], ax[0]])
    corridor = (al > 0.03) & (al < 0.32) & (np.abs(pe) < 0.03)
    chA, bA = _chroma(cA)
    chB, bB = _chroma(cB)
    sep = np.abs(chA - chB).sum()
    nA0 = np.abs(chA - 1.0 / 3).sum()
    nB0 = np.abs(chB - 1.0 / 3).sum()
    vote = 0.0
    info = []
    tot = 0
    for k in idxs:
        f = frames[k].astype(float)
        ch, br = _chroma(f)
        dA = np.abs(ch - chA).sum(-1)
        dB = np.abs(ch - chB).sum(-1)
        dn = np.abs(ch - 1.0 / 3).sum(-1)
        okb = lambda b0: (br > 0.55 * b0) & (br < 1.7 * b0)
        mA = corridor & changed[k] & (dA < min(0.5 * sep, 0.6 * nA0)) & (dA < 0.5 * dB) & (dn > 0.5 * nA0) & okb(bA)
        mB = corridor & changed[k] & (dB < min(0.5 * sep, 0.6 * nB0)) & (dB < 0.5 * dA) & (dn > 0.5 * nB0) & okb(bB)
        nA, nB = int(mA.sum()), int(mB.sum())
        tot += nA + nB
        if nA + nB < 4:
            continue
        if nA >= 3 and nB >= 3:
            aA, aB = np.median(al[mA]), np.median(al[mB])
            v = (1.0 if aA < aB else -1.0) * min(nA, nB) * 2
        else:
            v = (1.0 if nA > nB else -1.0) * single_w * max(nA, nB)
        vote += v
        info.append((k, nA, nB, round(v, 1)))
    log(f'head-colour: side={side} sep={sep:.3f} votes={vote:.1f} npix={tot} frames={info[:10]}')
    infer_head_color.last_total = tot
    return (1 if vote > 0 else -1 if vote < 0 else 0), vote

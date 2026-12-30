"""Agentview colour segmentation + 3D localisation (fixed camera)."""
import numpy as np

# Fixed agentview calibration (identical in all 50 demonstrations).
AV_K = np.array([[231.76450199, 0., 127.5], [0., 309.01933598, 127.5], [0., 0., 1.]])
AV_E = np.array([[-7.26818450e-08, 1.00000000e+00, -1.52115266e-07, 3.39354405e-07],
                 [6.28266450e-01, -7.26818450e-08, -7.77998244e-01, 4.47718863e-01],
                 [-7.77998244e-01, -1.52115266e-07, -6.28266450e-01, 2.01697949e+00]])
TABLE_Z = 0.430
ROI = (135, 196, 55, 205)  # v0, v1, u0, u1 : table top region in agentview

# Offsets (detected - expert grasp/release point), medians over 50 demos.
BIAS_DEPTH = {'butter': (0.0176, 0.0008), 'cream': (0.0040, 0.0009)}
BIAS_RAY = {'butter': (0.0158, 0.0001), 'cream': (-0.0018, 0.0001), 'plate': (0.0014, 0.0035)}
RAY_H = {'butter': 0.45, 'cream': 0.45, 'plate': 0.432}


def rgb_to_hsv(rgb):
    """OpenCV-compatible HSV for uint8 RGB: H in [0,180), S,V in [0,255]."""
    x = rgb.astype(np.float32)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    mx = x.max(-1); mn = x.min(-1); d = mx - mn
    s = np.where(mx > 0, d / np.maximum(mx, 1e-6) * 255.0, 0)
    h = np.zeros_like(mx)
    dd = np.maximum(d, 1e-6)
    hr = 60 * (g - b) / dd
    hg = 120 + 60 * (b - r) / dd
    hb = 240 + 60 * (r - g) / dd
    h = np.where(mx == r, hr, np.where(mx == g, hg, hb))
    h = np.where(d == 0, 0, h)
    h = np.mod(h, 360) / 2.0
    return np.stack([np.round(h) % 180, np.round(s), mx], -1).astype(np.int32)


def color_masks(rgb):
    hsv = rgb_to_hsv(rgb)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    roi = np.zeros(rgb.shape[:2], bool)
    v0, v1, u0, u1 = ROI
    roi[v0:v1, u0:u1] = True
    butter = roi & (s > 110) & ((h < 30) | (h > 170)) & (v > 40)
    cream = roi & (h >= 95) & (h <= 135) & (s > 35) & (v > 40)
    white = roi & (s < 28) & (v > 178)
    return dict(butter=butter, cream=cream, white=white)


def label(mask):
    try:
        from scipy import ndimage
        lab, n = ndimage.label(mask, structure=np.ones((3, 3), int))
        return lab, n
    except Exception:
        pass
    H, W = mask.shape
    lab = np.zeros((H, W), np.int32); n = 0
    ys, xs = np.nonzero(mask)
    for y0, x0 in zip(ys, xs):
        if lab[y0, x0]:
            continue
        n += 1; stack = [(y0, x0)]; lab[y0, x0] = n
        while stack:
            y, x = stack.pop()
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    yy, xx = y + dy, x + dx
                    if 0 <= yy < H and 0 <= xx < W and mask[yy, xx] and not lab[yy, xx]:
                        lab[yy, xx] = n; stack.append((yy, xx))
    return lab, n


def components(mask, min_area=3):
    lab, n = label(mask)
    out = []
    for i in range(1, n + 1):
        m = lab == i
        a = int(m.sum())
        if a >= min_area:
            vs, us = np.nonzero(m)
            out.append(dict(area=a, centroid=np.array([us.mean(), vs.mean()]), mask=m))
    out.sort(key=lambda c: -c['area'])
    return out


def dilate(mask, r=1):
    out = mask.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            out |= np.roll(np.roll(mask, dy, 0), dx, 1)
    return out


def ray_plane(us, vs, h, K=AV_K, E=AV_E):
    R = E[:, :3]; t = E[:, 3]; C = -R.T @ t
    d = np.stack([(np.asarray(us, float) - K[0, 2]) / K[0, 0], (np.asarray(vs, float) - K[1, 2]) / K[1, 1],
                  np.ones(len(us))], -1) @ R
    s = (h - C[2]) / d[:, 2]
    return C + d * s[:, None]


def project(p, K=AV_K, E=AV_E):
    q = K @ (E[:, :3] @ np.asarray(p, float) + E[:, 3])
    return q[:2] / q[2]


def sample_pixels(mask, n=32):
    vs, us = np.nonzero(mask)
    if len(us) == 0:
        return []
    idx = np.unique(np.linspace(0, len(us) - 1, min(n, len(us))).astype(int))
    return [(int(us[i]), int(vs[i])) for i in idx]


def localize(name, comp, locate=None, log=None):
    """Return dict(xy=grasp/release xy, top=z or None, method)."""
    vs, us = np.nonzero(comp['mask'])
    rp = ray_plane(us, vs, RAY_H[name])
    ray_xy = np.median(rp[:, :2], 0) - np.array(BIAS_RAY[name])
    res = dict(xy=ray_xy, top=None, method='ray', ray_xy=ray_xy, area=comp['area'])
    if name == 'plate' or locate is None:
        return res
    try:
        pix = sample_pixels(comp['mask'], 32)
        pts = locate(pix)
        good = []
        if pts:
            for p in pts:
                if p is None:
                    continue
                p = np.asarray(p, float)
                if np.all(np.isfinite(p)) and 0.40 < p[2] < 0.60 and np.linalg.norm(p[:2] - ray_xy) < 0.08:
                    good.append(p)
        if len(good) >= max(3, len(pix) // 4):
            g = np.array(good)
            dxy = np.median(g[:, :2], 0) - np.array(BIAS_DEPTH[name])
            if np.linalg.norm(dxy - ray_xy) < 0.05:
                res.update(xy=dxy, top=float(np.percentile(g[:, 2], 90)), method='depth', n=len(good))
            elif log:
                log('depth/ray disagree for %s: %s vs %s' % (name, dxy, ray_xy))
        elif log:
            log('too few depth points for %s: %d/%d' % (name, len(good), len(pix)))
    except Exception as ex:  # keep ray estimate
        if log:
            log('locate failed for %s: %r' % (name, ex))
    return res


def detect(rgb, locate=None, log=None, want=('butter', 'cream', 'plate2')):
    m = color_masks(rgb)
    out = {}
    bcs = components(m['butter'], 6)
    bc = bcs[0] if bcs else None
    cream_mask = m['cream']
    if bc is not None:
        cream_mask = cream_mask & ~dilate(bc['mask'], 1)
    ccs = components(cream_mask, 6)
    cc = ccs[0] if ccs else None
    if 'butter' in want and bc is not None:
        out['butter'] = localize('butter', bc, locate, log)
    if 'cream' in want and cc is not None:
        out['cream'] = localize('cream', cc, locate, log)
    if 'plate2' in want:
        wc = [c for c in components(m['white'], 20)]
        ref = bc['centroid'] if bc is not None else (cc['centroid'] if cc is not None else None)
        if wc and ref is not None:
            # plate2 = white blob farthest from the objects (plate1 holds / is next to them)
            p2 = max(wc[:4], key=lambda c: np.linalg.norm(c['centroid'] - ref))
            out['plate2'] = localize('plate', p2, None, log)
            out['plate2']['n_white'] = len(wc)
    out['_masks'] = dict(butter=bc, cream=cc)
    return out


def object_near(rgb, name, xy, radius, locate=None):
    """Is the named object's colour blob centred within radius of xy (world)?"""
    m = color_masks(rgb)
    cs = components(m[name], 6)
    for c in cs[:3]:
        loc = localize(name, c, None)
        if np.linalg.norm(loc['xy'] - np.asarray(xy)) < radius:
            return True, loc
    return False, (localize(name, cs[0], None) if cs else None)

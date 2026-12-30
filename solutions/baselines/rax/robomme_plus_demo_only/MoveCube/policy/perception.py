"""Front-camera colour segmentation against a fixed table background."""
import numpy as np
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
_BG = None


def background():
    global _BG
    if _BG is None:
        _BG = np.load(os.path.join(_HERE, 'bg_front.npy')).astype(np.int16)
    return _BG


def foreground(img, thr=35):
    im = img.astype(np.int16)
    diff = np.abs(im - background()).max(-1)
    fg = diff > thr
    fg[:14, :] = False  # back wall / robot base strip
    return fg


def bg_match(img):
    """Fraction of pixels that equal the stored background (sanity check)."""
    im = img.astype(np.int16)
    diff = np.abs(im - background()).max(-1)
    return float((diff < 8).mean())


def hsv(img):
    import cv2
    h = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_RGB2HSV)
    return h[..., 0].astype(np.int16) * 2, h[..., 1].astype(np.int16), h[..., 2].astype(np.int16)


def class_masks(img, fg=None):
    """Return dict of boolean masks for object colour classes."""
    if fg is None:
        fg = foreground(img)
    im = img.astype(np.int16)
    R, G, B = im[..., 0], im[..., 1], im[..., 2]
    H, S, V = hsv(img)
    m = {}
    m['red'] = fg & (R > 90) & (G < 50) & (B < 50)
    m['purple'] = fg & (B > 150) & (R > 120) & (G < 150) & (B > G + 50)
    m['yellow'] = fg & (R > 150) & (G > 130) & (B < 110) & (R - B > 90) & (G - B > 60)
    m['blue'] = fg & (B > R + 40) & (B > 90) & (G > R + 20) & (B >= G + 12) & ~m['purple']
    m['teal'] = fg & (G > R + 25) & (B > R + 20) & (np.abs(G - B) < 11) & (B < 175) & (G < 175) & ~m['blue']
    m['salmon'] = fg & (R > 190) & (G > 110) & (G < 185) & (B > 95) & (B < 170) & (R - G > 45) & (R - B > 60) & (B < G)
    m['tan'] = fg & (R > 150) & (G > 120) & (B > 70) & (R - G > 20) & (R - G < 60) & (G - B > 15) & (G - B < 60) & ~m['salmon'] & ~m['yellow']
    m['gray'] = fg & (np.abs(R - G) < 20) & (np.abs(G - B) < 25) & (V > 40)
    return m


def components(mask, min_area=4):
    import cv2
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        a = stats[i, cv2.CC_STAT_AREA]
        if a >= min_area:
            out.append({'mask': lab == i, 'area': int(a), 'centroid': (float(cent[i][0]), float(cent[i][1])),
                        'bbox': [int(stats[i, 0]), int(stats[i, 1]), int(stats[i, 2]), int(stats[i, 3])]})
    out.sort(key=lambda c: -c['area'])
    return out


def shape_stats(mask):
    ys, xs = np.nonzero(mask)
    pts = np.stack([xs, ys], 1).astype(np.float64)
    c = pts.mean(0)
    if len(pts) < 3:
        return {'centroid': c, 'axis': np.array([1.0, 0.0]), 'l1': 0.0, 'l2': 0.0, 'n': len(pts)}
    cov = np.cov((pts - c).T)
    w, v = np.linalg.eigh(cov)
    return {'centroid': c, 'axis': v[:, 1], 'l1': float(np.sqrt(max(w[1], 0))), 'l2': float(np.sqrt(max(w[0], 0))), 'n': len(pts)}


def detect_objects(img):
    """Detect scene objects in a front image. Returns dict name -> info (pixel-space)."""
    import cv2
    fg = foreground(img)
    ms = class_masks(img, fg)
    res = {}
    for name, cls, mina in [('cube', 'red', 15), ('target', 'purple', 10), ('ball', 'yellow', 15)]:
        comps = components(ms[cls], mina)
        res[name] = comps[0] if comps else None
        res[name + '_all'] = comps
    blue = components(ms['blue'], 30)
    res['ramp'] = blue[0] if blue and blue[0]['area'] > 600 else None
    res['tan'] = components(ms['tan'], 15)
    sal = components(cv2.dilate(ms['salmon'].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0, 6)
    res['salmon'] = sal
    return res, ms, fg


def _world(mask, z, off=0.5):
    import geometry as G
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return np.zeros((0, 3))
    return G.pixels_to_plane(xs + off, ys + off, z)


def _pca2(pts):
    c = pts.mean(0)
    if len(pts) < 3:
        return c, np.array([1.0, 0.0]), 0.0, 0.0
    w, v = np.linalg.eigh(np.cov((pts - c).T))
    return c, v[:, 1], float(np.sqrt(max(w[1], 0))), float(np.sqrt(max(w[0], 0)))


def detect_tools(img, ms=None):
    """Handheld tools: teal handle + salmon head. Returns list of dicts (world xy)."""
    import cv2
    if ms is None:
        ms = class_masks(img)
    handles = []
    for c in components(ms['teal'], 6):
        W = _world(c['mask'], 0.018)[:, :2]
        cen, ax, l1, l2 = _pca2(W)
        handles.append({'xy': cen, 'pca_axis': ax, 'area': c['area'], 'mask': c['mask']})
    sal = cv2.dilate(ms['salmon'].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    heads = []
    for c in components(sal & (cv2.dilate(ms['salmon'].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0), 4):
        m = c['mask'] & ms['salmon']
        if m.sum() < 3:
            continue
        W = _world(m, 0.018)[:, :2]
        heads.append({'pts': W, 'xy': W.mean(0), 'area_px': int(m.sum()), 'mask': m})
    tools = []
    fgd = foreground(img, thr=12)
    pairs = []
    for i, h in enumerate(handles):
        for j, hd in enumerate(heads):
            dist = np.linalg.norm(hd['xy'] - h['xy'])
            if not (0.06 < dist < 0.5):
                continue
            pairs.append((_line_score(fgd, h['mask'], hd['mask']), i, j))
    pairs.sort(key=lambda x: -x[0])
    hu, du, assign = set(), set(), []
    for thr in (0.45, 0.1):
        for sc, i, j in pairs:
            if sc < thr or i in hu or j in du:
                continue
            hu.add(i); du.add(j); assign.append((i, j))
    for i, best in assign:
        h = handles[i]
        hd = heads[best]
        axis = hd['xy'] - h['xy']
        axis = axis / np.linalg.norm(axis)
        # refine axis with gray shaft pixels in corridor
        G_ = _world(ms['gray'], 0.018)[:, :2]
        if len(G_):
            rel = G_ - h['xy']
            a = rel @ axis
            b = rel @ np.array([-axis[1], axis[0]])
            L = np.linalg.norm(hd['xy'] - h['xy'])
            sel = (a > 0.04) & (a < L - 0.03) & (np.abs(b) < 0.03)
            if sel.sum() >= 5:
                pts = np.vstack([G_[sel], h['xy'][None]])
                c0, ax2, _, _ = _pca2(pts)
                if np.dot(ax2, axis) < 0:
                    ax2 = -ax2
                if np.dot(ax2, axis) > 0.9:
                    axis = ax2
        yt = np.array([-axis[1], axis[0]])
        rel = hd['pts'] - h['xy']
        a = rel @ axis
        b = rel @ yt
        ext_a = float(np.percentile(a, 95) - np.percentile(a, 5))
        ext_b = float(np.percentile(b, 95) - np.percentile(b, 5))
        t = {'handle': h['xy'], 'axis': axis, 'heading': float(np.arctan2(axis[1], axis[0])),
             'head_xy': hd['xy'], 'head_area_px': hd['area_px'], 'a': a, 'b': b,
             'ext_a': ext_a, 'ext_b': ext_b, 'length': float(np.percentile(a, 98)),
             'head_mask': hd['mask'], 'handle_mask': h['mask']}
        t['type'] = classify_head(t)
        tools.append(t)
    return tools


def _line_score(fg, m1, m2, n=60):
    import cv2
    y1, x1 = [v.mean() for v in np.nonzero(m1)]
    ys, xs = np.nonzero(m2)
    d2 = (ys - y1) ** 2 + (xs - x1) ** 2
    order = np.argsort(d2)
    cand = order[:max(1, len(order) // 3)]
    if len(cand) > 25:
        cand = cand[np.linspace(0, len(cand) - 1, 25).astype(int)]
    fgd = cv2.dilate(fg.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    ts = np.linspace(0.2, 0.9, n)
    best = 0.0
    for k in cand:
        y2, x2 = ys[k], xs[k]
        us = np.clip(np.round(x1 + (x2 - x1) * ts).astype(int), 0, 255)
        vs = np.clip(np.round(y1 + (y2 - y1) * ts).astype(int), 0, 255)
        best = max(best, float(fgd[vs, us].mean()))
    return best


def classify_head(t):
    ea, eb = t['ext_a'], t['ext_b']
    big = max(ea, eb)
    # fraction of head points near the centre line vs spread
    t['bmean'] = float(np.mean(t['b']))
    if big < 0.05:
        return 'poke'
    if eb > 1.45 * ea or abs(t['bmean']) > 0.03:
        return 'hook'
    return 'scoop'
    # pan: filled square; hook: U-shape (lateral offset to one side, hollow)
    b = t['b']
    a = t['a']
    # hollowness: occupancy of a grid over bounding box
    ga = np.clip(((a - a.min()) / max(ea, 1e-3) * 6).astype(int), 0, 6)
    gb = np.clip(((b - b.min()) / max(eb, 1e-3) * 6).astype(int), 0, 6)
    occ = len(set(zip(ga.tolist(), gb.tolist()))) / 49.0
    t['occ'] = occ
    return 'scoop' if occ > 0.55 else 'hook'


def head_type_noaxis(mask):
    """Classify a salmon head blob without knowing the tool axis."""
    W = _world(mask, 0.018)[:, :2]
    if len(W) < 3:
        return 'unknown', {}
    c, ax, l1, l2 = _pca2(W)
    rel = W - c
    a = rel @ ax
    b = rel @ np.array([-ax[1], ax[0]])
    ea = float(np.percentile(a, 97) - np.percentile(a, 3))
    eb = float(np.percentile(b, 97) - np.percentile(b, 3))
    f = {'ea': ea, 'eb': eb, 'l1': l1, 'l2': l2, 'n': len(W)}
    if ea < 0.05:
        return 'poke', f
    if l1 > 1.6 * l2:
        return 'hook', f
    return 'scoop', f

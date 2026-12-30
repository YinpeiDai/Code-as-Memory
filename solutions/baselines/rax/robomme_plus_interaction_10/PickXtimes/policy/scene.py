"""Scene perception from front/wrist RGB-D using provided calibration."""
import numpy as np
import perception as P
from lib import backproject

COLORS = ('red', 'green', 'blue')


def cloud(meta, imgs, cam):
    d = imgs.get(cam + '_depth')
    if d is None:
        return None
    H, W = d.shape
    vv, uu = np.mgrid[0:H, 0:W]
    return backproject(meta, cam, np.stack([uu.ravel(), vv.ravel()], 1), d).reshape(H, W, 3)


def color_objects(meta, imgs, cam, color, min_size=15, exclude=None):
    """List of dicts for blobs of a colour: xy (top-face), ztop, yaw, n, pix."""
    rgb = imgs.get(cam + '_rgb')
    pts = cloud(meta, imgs, cam)
    if rgb is None or pts is None:
        return []
    M = P.masks(rgb)
    m = M[color].copy()
    if exclude is not None:
        m &= ~exclude
    out = []
    for c in P.components(m, min_size):
        p = pts[c[:, 0], c[:, 1]]
        ok = np.isfinite(p).all(1)
        p = p[ok]
        if len(p) < min_size:
            continue
        zt = np.percentile(p[:, 2], 90)
        top = p[p[:, 2] > zt - 0.006]
        if len(top) < 5:
            top = p
        yaw = P.square_yaw(top[:, :2]) if len(top) >= 8 else 0.0
        out.append(dict(xy=top[:, :2].mean(0), ztop=float(zt), yaw=float(yaw), n=len(c),
                        pix=c.mean(0), zmin=float(p[:, 2].min())))
    return out


def robot_mask_front(shape):
    m = np.zeros(shape, bool)
    m[:28, 100:156] = True
    return m


def find_button(meta, imgs, cam='front', exclude=None):
    """Raised (z 6mm..6cm) non-coloured blob: the button."""
    rgb = imgs.get(cam + '_rgb')
    pts = cloud(meta, imgs, cam)
    if rgb is None or pts is None:
        return None
    z = pts[..., 2]
    M = P.masks(rgb)
    im = rgb.astype(np.float32)
    mx, mn = im.max(2), im.min(2)
    sat = (mx - mn) / np.maximum(mx, 1)
    colored = P.dilate(M['red'] | M['green'] | M['blue'] | M['purple'] | (sat > 0.3), 2)
    raised = np.isfinite(z) & (z > 0.006) & (z < 0.06) & ~colored
    if exclude is not None:
        raised &= ~exclude
    best = None
    for c in P.components(raised, 8):
        p = pts[c[:, 0], c[:, 1]]
        zt = np.percentile(p[:, 2], 95)
        if zt < 0.024 or zt > 0.039:
            continue
        ext = np.ptp(p[:, :2], 0).max()
        if ext > 0.12:
            continue
        # top face = cap
        top = p[p[:, 2] > zt - 0.006]
        cand = dict(xy=top[:, :2].mean(0), ztop=float(zt), n=len(c), pix=c.mean(0))
        if best is None or cand['n'] > best['n']:
            best = cand
    return best


def find_target(meta, imgs, cam='front', exclude=None):
    rgb = imgs.get(cam + '_rgb')
    pts = cloud(meta, imgs, cam)
    if rgb is None or pts is None:
        return None
    M = P.masks(rgb)
    m = M['purple']
    if exclude is not None:
        m = m & ~exclude
    comps = P.components(P.dilate(m, 1), 4)
    if not comps:
        return None
    c = comps[0]
    p = pts[c[:, 0], c[:, 1]]
    p = p[np.isfinite(p).all(1)]
    if len(p) == 0:
        return None
    return dict(xy=np.median(p[:, :2], 0), z=float(np.median(p[:, 2])), n=len(c), pix=c.mean(0))

"""Depth-based perception: containers (white boxes, top at z~0.072) and coloured cubes."""
import math
import numpy as np
from scipy import ndimage

TOP_Z_MIN = 0.064
TOP_Z_MAX = 0.095


def rect_yaw(xy):
    """Yaw (mod 90 deg, in [-pi/4, pi/4)) of the min-area bounding square of points."""
    best = (1e9, 0.0)
    c = xy.mean(0)
    d = xy - c
    for a in np.radians(np.arange(-45, 45, 1.0)):
        ca, sa = math.cos(a), math.sin(a)
        u = d[:, 0] * ca + d[:, 1] * sa
        v = -d[:, 0] * sa + d[:, 1] * ca
        area = (np.percentile(u, 98) - np.percentile(u, 2)) * (np.percentile(v, 98) - np.percentile(v, 2))
        if area < best[0]:
            best = (area, a)
    return best[1]


def containers(obs, cam='front', min_px=25, zmin=TOP_Z_MIN, white_only=True):
    P = obs.points(cam)
    rgb = obs.imgs[cam + '_rgb'].astype(int)
    if P is None:
        return []
    z = P[..., 2]
    whiteish = (rgb.min(-1) > 110) & ((rgb.max(-1) - rgb.min(-1)) < 45)
    m = (z > zmin) & (z < TOP_Z_MAX)
    if white_only:
        m &= whiteish
    m &= (P[..., 0] > -0.45) & (P[..., 0] < 0.35) & (np.abs(P[..., 1]) < 0.45)
    lab, n = ndimage.label(m)
    out = []
    for k in range(1, n + 1):
        sel = lab == k
        if sel.sum() < min_px:
            continue
        pts = P[sel]
        ext = pts.max(0) - pts.min(0)
        if ext[0] > 0.09 or ext[1] > 0.09:
            continue
        ys, xs = np.nonzero(sel)
        out.append({'xy': pts[:, :2].mean(0), 'z': float(np.median(pts[:, 2])), 'n': int(sel.sum()),
                    'yaw': rect_yaw(pts[:, :2]) if sel.sum() > 80 else None, 'ext': ext,
                    'uv': (float(xs.mean()), float(ys.mean()))})
    # merge fragments closer than 3 cm
    merged = []
    for c in sorted(out, key=lambda c: -c['n']):
        for mc in merged:
            if np.linalg.norm(mc['xy'] - c['xy']) < 0.03:
                break
        else:
            merged.append(c)
    return merged


COLORS = [('red', 0), ('orange', 40), ('yellow', 60), ('green', 120), ('cyan', 180),
          ('blue', 240), ('purple', 283), ('magenta', 310), ('pink', 335)]
SYNONYMS = {'violet': 'purple', 'lime': 'green', 'gold': 'yellow', 'grey': 'gray', 'teal': 'cyan'}


def hue_sat(rgb):
    a = rgb.astype(float)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    mx = a.max(-1)
    mn = a.min(-1)
    c = mx - mn + 1e-6
    h = np.where(mx == r, ((g - b) / c) % 6, np.where(mx == g, (b - r) / c + 2, (r - g) / c + 4)) * 60
    return h, c / (mx + 1e-6), mx


def hue_name(h):
    best, bd = None, 1e9
    for name, hh in COLORS:
        d = abs((h - hh + 180) % 360 - 180)
        if d < bd:
            best, bd = name, d
    return best


def cubes(rgb, P=None, min_px=6):
    """Saturated blobs -> list of dict(color, hue, uv, n, xyz)."""
    h, s, v = hue_sat(rgb)
    table = (h > 8) & (h < 38) & (s < 0.85)
    m = (s > 0.45) & (v > 80) & ~table
    lab, n = ndimage.label(m)
    out = []
    for k in range(1, n + 1):
        sel = lab == k
        if sel.sum() < min_px:
            continue
        ys, xs = np.nonzero(sel)
        hh = float(np.median(h[sel]))
        d = {'hue': hh, 'color': hue_name(hh), 'uv': (float(xs.mean()), float(ys.mean())), 'n': int(sel.sum())}
        if P is not None:
            pts = P[sel]
            ok = (pts[:, 2] > -0.01) & (pts[:, 2] < 0.08)
            if ok.sum() >= 3:
                d['xyz'] = np.median(pts[ok], 0)
        out.append(d)
    return out

"""Current-observation object detection and grasp-yaw estimation."""
import math
import numpy as np
import track as T


def detect(view, button=None, min_px=15):
    P, rgb = view['P'], view['rgb']
    m = T.object_points(P, rgb, button)
    return T.components(P, m, min_px=min_px)


def nearest(comps, xy, max_d=0.08):
    best = None
    for c in comps:
        d = float(np.hypot(*(c['xy'] - xy)))
        if d < max_d and (best is None or d < best[0]):
            best = (d, c)
    return best


def footprint_axes(pts, zfrac=0.5):
    """Principal axes of the object's upper points (world xy). Returns (centre, major_angle, widths)."""
    z = pts[:, 2]
    top = pts[z > z.max() * zfrac] if (z > z.max() * zfrac).sum() >= 10 else pts
    xy = top[:, :2]
    c = xy.mean(0)
    cov = np.cov((xy - c).T) + 1e-12 * np.eye(2)
    w, V = np.linalg.eigh(cov)
    maj = V[:, 1]
    ang = math.atan2(maj[1], maj[0])
    # widths along major/minor from extents
    pm = (xy - c) @ V
    widths = pm.max(0) - pm.min(0)
    return c, ang, widths[::-1], top


def min_width_angle(xy, n=36):
    """Direction (rad, mod pi) along which the point set's extent is smallest, and that extent."""
    best = None
    c = xy.mean(0)
    for k in range(n):
        a = math.pi * k / n
        d = (xy - c) @ np.array([math.cos(a), math.sin(a)])
        w = d.max() - d.min()
        if best is None or w < best[1]:
            best = (a, w)
    return best


def grasp_yaw(close_dir, cur_yaw):
    """TCP yaw such that the fingers (tool y axis) close along close_dir; choose the equivalent
    (mod pi) closest to cur_yaw."""
    base = close_dir - math.pi / 2
    y = (base + math.pi / 2) % math.pi - math.pi / 2   # in [-pi/2, pi/2)
    return y

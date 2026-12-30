"""Container detection from depth: top-surface blobs at z ~0.072."""
import numpy as np
try:
    from scipy import ndimage as ndi
except Exception:
    ndi = None
from cubes import _label

TOP_ZMIN, TOP_ZMAX = 0.060, 0.090

def top_blobs(depth_m, cam, min_px=15, zmin=TOP_ZMIN, zmax=TOP_ZMAX, xy_limit=None):
    P = cam.cloud(depth_m)
    z = P[..., 2]
    m = (depth_m > 0) & (z > zmin) & (z < zmax)
    lab, n = _label(m)
    out = []
    for k in range(1, n + 1):
        mk = lab == k
        npx = int(mk.sum())
        if npx < min_px:
            continue
        pts = P[mk]
        ext = pts.max(0) - pts.min(0)
        if ext[0] > 0.09 or ext[1] > 0.09:   # too large: not a single container top (robot, pillar...)
            continue
        c = np.median(pts, 0)
        out.append({'xy': c[:2], 'z': float(c[2]), 'px': npx, 'pts': pts[:, :2], 'ext': ext})
    return out

def rect_yaw(pts):
    """Yaw (rad, in [-pi/4, pi/4)) of the minimum-area bounding square of 2-D points."""
    p = pts - pts.mean(0)
    best = None
    for a in np.deg2rad(np.arange(-45, 45, 1.0)):
        c, s = np.cos(a), np.sin(a)
        q = p @ np.array([[c, -s], [s, c]])
        area = np.ptp(q[:, 0]) * np.ptp(q[:, 1])
        if best is None or area < best[0]:
            best = (area, a)
    return float(best[1])

def nearest(blobs, xy, max_dist=0.05):
    best = None
    for b in blobs:
        d = float(np.linalg.norm(b['xy'] - np.asarray(xy)))
        if d < max_dist and (best is None or d < best[0]):
            best = (d, b)
    return best

import numpy as np
from geom import backproject

def world_points(rgb, depth, K, E):
    pw, valid = backproject(depth, K, E)
    return pw, valid

def white_mask(rgb):
    rgb = rgb.astype(np.int32)
    mn = rgb.min(-1); mx = rgb.max(-1)
    return (mn > 140) & (mx - mn < 45)

COLORS = {
    'red':   lambda r, g, b: (r > 120) & (g < 60) & (b < 60),
    'green': lambda r, g, b: (g > 110) & (r < 90) & (b < 90),
    'blue':  lambda r, g, b: (b > 110) & (r < 70) & (g < 70),
}

def cube_positions(rgb, pw, valid, region):
    out = {}
    r, g, b = [rgb[..., i].astype(np.int32) for i in range(3)]
    for name, fn in COLORS.items():
        m = fn(r, g, b) & valid & in_region(pw, region)
        if m.sum() >= 8:
            out[name] = (pw[m].mean(0), int(m.sum()))
    return out

def in_region(pw, region):
    x0, x1, y0, y1, z0, z1 = region
    return (pw[..., 0] > x0) & (pw[..., 0] < x1) & (pw[..., 1] > y0) & (pw[..., 1] < y1) & (pw[..., 2] > z0) & (pw[..., 2] < z1)

def square_yaw(xy):
    """min-area bounding square orientation of 2D points; returns yaw in [-pi/4, pi/4), side."""
    xy = xy - xy.mean(0)
    best = None
    for th in np.radians(np.arange(-45, 45, 1.0)):
        c, s = np.cos(th), np.sin(th)
        r = xy @ np.array([[c, -s], [s, c]])
        lo = np.percentile(r, 3, axis=0); hi = np.percentile(r, 97, axis=0)
        a = (hi - lo).prod()
        if best is None or a < best[0]:
            best = (a, th, hi - lo)
    return best[1], best[2]

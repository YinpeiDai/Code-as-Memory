"""Colour-cube perception for RememberColor9 (pure numpy, no scipy needed)."""
import numpy as np

PALETTE = {
    'red': (231, 5, 5), 'darkred': (169, 5, 5), 'orange': (231, 169, 5),
    'yellow': (231, 231, 5), 'green': (5, 231, 5), 'cyan': (5, 231, 231),
    'teal': (5, 169, 169), 'blue': (5, 5, 231), 'magenta': (231, 5, 231),
}
NAMES = list(PALETTE)
SHADES = (1.0, 183.0 / 231.0, 147.0 / 231.0)
_T = []
_TL = []
for i, n in enumerate(NAMES):
    for s in SHADES:
        _T.append(np.array(PALETTE[n], float) * s)
        _TL.append(i)
_T = np.array(_T)
_TL = np.array(_TL)

# front camera calibration (constant over all 246 demos)
FRONT_K = np.array([[128., 0, 128.], [0, 128., 128.], [0, 0, 1]])
FRONT_EXT = np.array([[0., 1., 0., 0.],
                      [0.7809, 0., -0.6247, 0.1406],
                      [-0.6247, 0., -0.7809, 0.6559]])


def classify_pixels(img, max_dist=22.0):
    """Return HxW int array: palette index or -1."""
    x = np.asarray(img)[..., :3].astype(np.float32)
    h, w, _ = x.shape
    mn = x.min(2)
    mx = x.max(2)
    cand = (mn < 30) & (mx - mn > 60)
    out = -np.ones((h, w), np.int32)
    if not cand.any():
        return out
    px = x[cand]
    d = ((px[:, None, :] - _T[None, :, :]) ** 2).sum(2)
    j = d.argmin(1)
    ok = d[np.arange(len(j)), j] < max_dist ** 2
    lab = np.where(ok, _TL[j], -1)
    out[cand] = lab
    return out


def components(mask):
    """4-connected components; returns list of (N,2) arrays of (row, col)."""
    mask = mask.copy()
    h, w = mask.shape
    comps = []
    ys, xs = np.nonzero(mask)
    for y0, x0 in zip(ys, xs):
        if not mask[y0, x0]:
            continue
        stack = [(y0, x0)]
        mask[y0, x0] = False
        pts = []
        while stack:
            y, x = stack.pop()
            pts.append((y, x))
            for yy, xx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if 0 <= yy < h and 0 <= xx < w and mask[yy, xx]:
                    mask[yy, xx] = False
                    stack.append((yy, xx))
        comps.append(np.array(pts))
    return comps


def detect_cubes(img, min_px=6):
    """Return dict name -> list of (pixel_count, centroid_rc, pts) sorted large first."""
    lab = classify_pixels(img)
    res = {}
    for i, n in enumerate(NAMES):
        m = lab == i
        if m.sum() < min_px:
            continue
        cs = [c for c in components(m) if len(c) >= min_px]
        if cs:
            cs.sort(key=len, reverse=True)
            res[n] = [(len(c), c.mean(0), c) for c in cs]
    return res


def pixel_ray_to_plane(u, v, z_plane, K=FRONT_K, ext=FRONT_EXT):
    """Intersect the camera ray through pixel (u=col, v=row) with world plane z=z_plane."""
    R = ext[:, :3]
    t = ext[:, 3]
    c = -R.T @ t
    d = R.T @ (np.linalg.inv(K) @ np.array([u, v, 1.0]))
    s = (z_plane - c[2]) / d[2]
    return c + s * d


def backproject(u, v, depth_m, K, ext):
    R = ext[:, :3]
    t = ext[:, 3]
    p = depth_m * (np.linalg.inv(K) @ np.array([u, v, 1.0]))
    return R.T @ (p - t)

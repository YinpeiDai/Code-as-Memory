"""RGB-only perception for T12 (fixed agentview camera)."""
import numpy as np

def _label(mask):
    try:
        from scipy import ndimage
        lab, n = ndimage.label(mask)
        return lab, n
    except Exception:
        pass
    h, w = mask.shape
    lab = np.zeros((h, w), int); n = 0
    for y0 in range(h):
        for x0 in range(w):
            if mask[y0, x0] and lab[y0, x0] == 0:
                n += 1; stack = [(y0, x0)]; lab[y0, x0] = n
                while stack:
                    y, x = stack.pop()
                    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        yy, xx = y + dy, x + dx
                        if 0 <= yy < h and 0 <= xx < w and mask[yy, xx] and lab[yy, xx] == 0:
                            lab[yy, xx] = n; stack.append((yy, xx))
    return lab, n

def _largest(mask):
    lab, n = _label(mask)
    if n == 0:
        return None
    sizes = np.bincount(lab.ravel())[1:]
    return lab == (int(np.argmax(sizes)) + 1)

def cab_features(im, thr=45):
    im = np.asarray(im).astype(int); mx = im.max(2)
    m = np.zeros(mx.shape, bool); m[95:205, 150:256] = (mx < thr)[95:205, 150:256]
    c = _largest(m)
    if c is None:
        return None
    vs, us = np.nonzero(c)
    return np.array([us.mean(), vs.mean(), float(len(us))])

def obj_features(im, u0, v0, r=10):
    im = np.asarray(im).astype(int)
    c = im[v0 - r:v0 + r + 1, u0 - r:u0 + r + 1]
    br = c.mean(2); m = (br < 95) | ((c[..., 0] - c[..., 2]) > 45)
    cc = _largest(m)
    if cc is None:
        return None
    vs, us = np.nonzero(cc)
    return np.array([us.mean() + u0 - r, vs.mean() + v0 - r, float(len(us))])

def ray_plane(K, E, u, v, z):
    R = np.asarray(E)[:, :3]; t = np.asarray(E)[:, 3]
    C = -R.T @ t
    d = R.T @ np.linalg.solve(np.asarray(K), np.array([u, v, 1.0]))
    s = (z - C[2]) / d[2]
    return C + s * d

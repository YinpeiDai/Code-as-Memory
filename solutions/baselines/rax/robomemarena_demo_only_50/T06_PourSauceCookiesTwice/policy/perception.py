"""Perception for T06 pour task: bottle / cookie blobs in the fixed agentview camera.

Pure numpy (no scipy / cv2). Images are HxWx3 uint8, upright, 256x256.
"""
import numpy as np

# ROIs (row0, row1, col0, col1) in 256x256 agentview, chosen from 50 demos with margin.
BOTTLE_ROI = (113, 168, 85, 150)
BOTTLE_DARK = 200          # sum(RGB) below this = bottle pixel (table is ~ 330-400)
COOKIE_ROI = (160, 195, 55, 105)
COOKIE_DARK = 250


def _components(mask):
    """4-connected components of a small boolean mask -> list of (rows, cols) arrays."""
    h, w = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    comps = []
    ys, xs = np.nonzero(mask)
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if seen[y0, x0]:
            continue
        stack = [(y0, x0)]
        seen[y0, x0] = True
        rr, cc = [], []
        while stack:
            y, x = stack.pop()
            rr.append(y)
            cc.append(x)
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    stack.append((ny, nx))
        comps.append((np.array(rr), np.array(cc)))
    return comps


def _blob(img, roi, thresh, min_px, max_px):
    img = np.asarray(img)
    r0, r1, c0, c1 = roi
    sub = img[r0:r1, c0:c1, :3].astype(np.int32)
    mask = sub.sum(axis=2) < thresh
    comps = _components(mask)
    if not comps:
        return None
    comps.sort(key=lambda c: -len(c[0]))
    rr, cc = comps[0]
    n = len(rr)
    out = {
        'n': int(n), 'u': float(cc.mean() + c0), 'v': float(rr.mean() + r0),
        'vmin': int(rr.min() + r0), 'vmax': int(rr.max() + r0),
        'umin': int(cc.min() + c0), 'umax': int(cc.max() + c0),
        'pixels': [(int(c + c0), int(r + r0)) for r, c in zip(rr, cc)],
        'ncomp': len(comps), 'second': int(len(comps[1][0])) if len(comps) > 1 else 0,
        'ok': bool(min_px <= n <= max_px),
    }
    return out


def bottle_blob(img):
    # demos: 110..129 px
    return _blob(img, BOTTLE_ROI, BOTTLE_DARK, 60, 260)


def cookie_blob(img):
    return _blob(img, COOKIE_ROI, COOKIE_DARK, 15, 300)


def ray_plane(K, E, u, v, z_plane):
    """Intersect the camera ray through pixel (u, v) with world plane z = z_plane.

    E is world->camera [R|t] (3x4)."""
    K = np.asarray(K, float)
    E = np.asarray(E, float)
    R, t = E[:, :3], E[:, 3]
    d_cam = np.linalg.inv(K) @ np.array([u, v, 1.0])
    o = -R.T @ t
    d = R.T @ d_cam
    s = (z_plane - o[2]) / d[2]
    return o + s * d


def project(K, E, X):
    K = np.asarray(K, float)
    E = np.asarray(E, float)
    c = E[:, :3] @ np.asarray(X, float) + E[:, 3]
    p = K @ c
    return p[:2] / p[2], c[2]


def backproject(K, E, u, v, zc):
    K = np.asarray(K, float)
    E = np.asarray(E, float)
    c = np.linalg.inv(K) @ np.array([u, v, 1.0]) * zc
    return E[:, :3].T @ (c - E[:, 3])


def image_diff(a, b):
    a = np.asarray(a)[:, :, :3].astype(np.float32)
    b = np.asarray(b)[:, :, :3].astype(np.float32)
    if a.shape != b.shape:
        return 1e9
    return float(np.abs(a - b).mean())

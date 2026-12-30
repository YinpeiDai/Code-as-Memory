import numpy as np

def backproject(depth_m, K, E):
    """depth_m HxW metres, K 3x3, E 3x4 world->cam (OpenCV). returns HxWx3 world points."""
    H, W = depth_m.shape
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    x = (u - K[0, 2]) / K[0, 0] * depth_m
    y = (v - K[1, 2]) / K[1, 1] * depth_m
    pc = np.stack([x, y, depth_m], -1).reshape(-1, 3)
    R, t = E[:, :3], E[:, 3]
    pw = (pc - t) @ R  # R^T (pc - t)
    return pw.reshape(H, W, 3)

def find_bottle(pw, valid=None, zmin=0.475, zmax=0.62):
    """Bottle top: points well above table (z~0.43). Returns (x,y,ztop) or None."""
    z = pw[..., 2]
    m = (z > zmin) & (z < zmax)
    if valid is not None:
        m &= valid
    if m.sum() < 15:
        return None
    pts = pw[m]
    # cluster around highest-density point: iterate median
    c = np.median(pts[:, :2], 0)
    for _ in range(5):
        d = np.linalg.norm(pts[:, :2] - c, axis=1)
        sel = pts[d < 0.03]
        if len(sel) < 10:
            break
        c = np.median(sel[:, :2], 0)
    d = np.linalg.norm(pts[:, :2] - c, axis=1)
    sel = pts[d < 0.03]
    return np.array([c[0], c[1], np.percentile(sel[:, 2], 90)]), len(sel)

def find_pan(rgb, pw):
    """Frypan: dark pixels on the table at +y side. Returns centroid xy (estimator, biased by handle) or None."""
    rgb = rgb.astype(int)
    m = (rgb.max(-1) < 70) & (pw[..., 1] > 0.1) & (pw[..., 2] > 0.425) & (pw[..., 2] < 0.5) \
        & (pw[..., 0] > -0.3) & (pw[..., 0] < 0.3)
    if m.sum() < 50:
        return None, int(m.sum())
    return pw[m][:, :2].mean(0), int(m.sum())

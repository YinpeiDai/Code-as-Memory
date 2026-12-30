"""Perception helpers: back-projection and object detection in the top-down wrist view."""
import numpy as np
from scipy import ndimage


def quat_wxyz_to_R(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def extrinsic_from_pose(pos, quat_wxyz):
    """OpenGL camera pose (camera-to-world) -> OpenCV world-to-camera [R|t]."""
    R_wc = quat_wxyz_to_R(quat_wxyz) @ np.diag([1, -1, -1])  # GL->CV axes
    R = R_wc.T
    t = -R @ np.asarray(pos)
    return np.concatenate([R, t[:, None]], 1)


def backproject(depth_m, K, E):
    """depth (H,W) metres z-depth -> world points (H,W,3)."""
    H, W = depth_m.shape
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    x = (u - K[0, 2]) / K[0, 0] * depth_m
    y = (v - K[1, 2]) / K[1, 1] * depth_m
    pc = np.stack([x, y, depth_m], -1)
    R, t = E[:, :3], E[:, 3]
    return (pc - t) @ R  # R^T (p - t)


BASKET_ZONE = (-0.12, 0.29, 0.10, 0.31)  # x0,x1,y0,y1 covering both baskets (demo layouts)


def detect_objects(rgb, depth_m, K, E, table_z=None, exclude_baskets=True):
    """Return dict name -> {xy, z_top, n} for 'cream', 'choc', and basket mask stats."""
    P = backproject(depth_m, K, E)
    valid = depth_m > 0
    Z = P[..., 2]
    if table_z is None:
        table_z = float(np.median(Z[valid]))  # table dominates view
    h = Z - table_z
    rgbi = rgb.astype(int)
    r, g, b = rgbi[..., 0], rgbi[..., 1], rgbi[..., 2]
    fg = valid & (h > 0.006) & (h < 0.08)
    if exclude_baskets:
        x0, x1, y0, y1 = BASKET_ZONE
        inb = (P[..., 0] > x0) & (P[..., 0] < x1) & (P[..., 1] > y0) & (P[..., 1] < y1)
        fg &= ~inb
    out = {'table_z': table_z, 'components': []}
    lab, nlab = ndimage.label(ndimage.binary_opening(fg, iterations=1))
    blue = (b > r + 5)
    red = (r > b + 30) & (r + g + b < 420)
    cands = {'cream': [], 'choc': []}
    for i in range(1, nlab + 1):
        m = lab == i
        n = int(m.sum())
        if n < 20:
            continue
        pts = P[m]
        ext = np.ptp(pts[:, :2], 0)
        if ext.max() > 0.15:   # too large to be a box (table edge / basket remnants)
            continue
        fb = float(blue[m].mean()); fr = float(red[m].mean())
        out['components'].append((n, round(fb, 2), round(fr, 2), np.round(pts[:, :2].mean(0), 3).tolist()))
        if fb > 0.75 and fb > fr:   # full cream 0.91-0.99; partial choc label edge up to ~0.6
            cands['cream'].append((n, m, pts))
        elif fr > 0.25 and fr > fb:
            cands['choc'].append((n, m, pts))
    for name in ('cream', 'choc'):
        if not cands[name]:
            out[name] = None
            continue
        n, m, pts = max(cands[name], key=lambda c: c[0])
        vs, us = np.nonzero(m)
        xy = pts[:, :2] - pts[:, :2].mean(0)
        w, V = np.linalg.eigh(np.cov(xy.T))
        major = V[:, 1]
        theta = float(np.arctan2(major[1], major[0]))
        if theta > np.pi / 2: theta -= np.pi
        if theta < -np.pi / 2: theta += np.pi
        elong = float(np.sqrt(w[1] / max(w[0], 1e-9)))
        out[name] = {'xy': pts[:, :2].mean(0), 'z_top': float(np.percentile(pts[:, 2], 90)),
                     'n': n, 'uv': (float(us.mean()), float(vs.mean())),
                     'theta': theta, 'elong': elong, 'ext': np.ptp(pts[:, :2], 0)}
    return out


def detect_basket(depth_m, K, E):
    """Near (robot-side) basket centre from agentview depth. Returns (x, y, rim_z) or None."""
    P = backproject(depth_m, K, E)
    m = (depth_m > 0) & (P[..., 2] > 0.47) & (P[..., 2] < 0.62) & (P[..., 1] > 0.05) & \
        (P[..., 1] < 0.4) & (P[..., 0] > -0.2) & (P[..., 0] < 0.07)
    pts = P[m]
    if len(pts) < 100:
        return None
    lo = np.percentile(pts[:, :2], 2, 0); hi = np.percentile(pts[:, :2], 98, 0)
    c = (lo + hi) / 2
    return float(c[0]), float(c[1]), float(np.percentile(pts[:, 2], 98)), int(len(pts))

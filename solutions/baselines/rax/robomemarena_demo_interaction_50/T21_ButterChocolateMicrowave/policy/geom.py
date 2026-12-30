"""Depth back-projection utilities (OpenGL camera convention)."""
import numpy as np


def quat_to_R(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def backproject(depth_m, K, pos, quat):
    """depth_m HxW (z-depth metres) -> HxWx3 world points. Invalid (0) -> nan."""
    H, W = depth_m.shape
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    fx, fy, cx, cy = K[0][0], K[1][1], K[0][2], K[1][2]
    d = depth_m.astype(np.float64)
    xc = (u - cx) / fx * d
    yc = -(v - cy) / fy * d
    zc = -d
    P = np.stack([xc, yc, zc], -1)
    R = quat_to_R(quat)
    Wp = P @ R.T + np.asarray(pos)
    Wp[d <= 0] = np.nan
    return Wp


def project(pt, K, pos, quat):
    """world point -> (u, v, depth)."""
    R = quat_to_R(quat)
    pc = R.T @ (np.asarray(pt) - np.asarray(pos))
    d = -pc[2]
    u = K[0][0] * pc[0] / d + K[0][2]
    v = -K[1][1] * pc[1] / d + K[1][2]
    return u, v, d

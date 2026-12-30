import numpy as np

def backproject(depth_mm, K, E):
    """depth HxW int (mm, optical axis). E: 3x4 world->camera. returns HxWx3 world pts, valid mask."""
    H, W = depth_mm.shape
    z = depth_mm.astype(np.float64) / 1000.0
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    xc = (u - cx) / fx * z
    yc = (v - cy) / fy * z
    pc = np.stack([xc, yc, z], -1)
    R = np.asarray(E)[:, :3]; t = np.asarray(E)[:, 3]
    pw = (pc - t) @ R  # R^T (pc - t)
    return pw, z > 0

def project(pw, K, E):
    R = np.asarray(E)[:, :3]; t = np.asarray(E)[:, 3]
    pc = np.asarray(pw) @ R.T + t
    u = K[0, 0] * pc[..., 0] / pc[..., 2] + K[0, 2]
    v = K[1, 1] * pc[..., 1] / pc[..., 2] + K[1, 2]
    return np.stack([u, v], -1)

def plane_project(K, E, h, W=256, H=256):
    """world points of each pixel ray intersected with plane z=h. returns HxWx3"""
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    d_c = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1)
    R = np.asarray(E)[:, :3]; t = np.asarray(E)[:, 3]
    C = -R.T @ t
    d_w = d_c @ R  # R^T d
    s = (h - C[2]) / d_w[..., 2]
    return C + d_w * s[..., None]

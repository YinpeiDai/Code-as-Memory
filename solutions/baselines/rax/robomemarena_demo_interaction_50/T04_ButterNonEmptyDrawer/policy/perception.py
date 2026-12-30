import numpy as np

def backproject(depth_m, K, E, ray=False):
    """depth_m HxW metres; K 3x3; E 3x4 world->camera (OpenCV). Returns HxWx3 world points."""
    H, W = depth_m.shape
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    x = (u - K[0, 2]) / K[0, 0]
    y = (v - K[1, 2]) / K[1, 1]
    d = depth_m
    if ray:
        d = d / np.sqrt(1 + x * x + y * y)
    pc = np.stack([x * d, y * d, d], -1).reshape(-1, 3)
    R, t = E[:, :3], E[:, 3]
    return ((pc - t) @ R).reshape(H, W, 3)

def drawer_content_score(depth_m, rgb, K, E, handle_xy, handle_z):
    """Count non-dark pixels inside the open drawer's interior volume.
    handle_xy: closed-drawer handle (x,y); handle_z: this drawer's handle height."""
    p = backproject(depth_m, K, E)
    rel = p - np.array([handle_xy[0], handle_xy[1], handle_z])
    box = ((np.abs(rel[..., 0]) < 0.10) & (rel[..., 1] > -0.15) & (rel[..., 1] < -0.01)
           & (rel[..., 2] > -0.09) & (rel[..., 2] < -0.005))
    rgb = rgb.astype(int)
    bright = (rgb.mean(-1) > 75) | (rgb[..., 2] > rgb[..., 0] + 30)
    return int((box & bright).sum()), int(box.sum())

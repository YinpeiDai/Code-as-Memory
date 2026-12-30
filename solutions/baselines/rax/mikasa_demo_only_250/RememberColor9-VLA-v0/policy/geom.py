"""Pure-numpy geometry: rotations and wrist-camera model learned from the demos."""
import numpy as np

WRIST_K = np.array([[128., 0, 128.], [0, 128., 128.], [0, 0, 1]])
# camera pose in TCP frame (exact across all demo frames, std<1e-6)
R_TCP_CAM = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
P_TCP_CAM = np.array([0.0465, -0.0200, -0.0674])
NOMINAL_RESET_TCP = np.array([-0.059, -0.007, 0.338])
R_DOWN = np.array([[1., 0, 0], [0, -1., 0], [0, 0, -1.]])  # roll=pi


def rotvec_to_mat(v):
    v = np.asarray(v, float)
    th = np.linalg.norm(v)
    if th < 1e-9:
        return np.eye(3)
    k = v / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def euler_xyz_to_mat(r, p, y):
    cx, sx, cy, sy, cz, sz = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def wrist_pixel_to_rel(u, v, tcp_z, R_tcp, z_plane):
    """World xy of the plane point seen at wrist pixel (u=col+0.5, v=row+0.5), relative to TCP xy."""
    c = R_tcp @ P_TCP_CAM  # camera centre relative to TCP
    c = c + np.array([0, 0, tcp_z])
    R_wc = R_tcp @ R_TCP_CAM
    d = R_wc @ (np.linalg.inv(WRIST_K) @ np.array([u, v, 1.0]))
    if abs(d[2]) < 1e-6:
        return None
    s = (z_plane - c[2]) / d[2]
    if s <= 0:
        return None
    return (c + s * d)[:2]

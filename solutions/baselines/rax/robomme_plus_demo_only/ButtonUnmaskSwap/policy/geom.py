"""Camera geometry (front camera fixed; wrist camera rigidly mounted on the TCP)."""
import numpy as np

FRONT_E = np.array([[0.0, 1.0, 0.0, 0.0],
                    [0.894427, 0.0, -0.447214, -0.0894427],
                    [-0.447214, 0.0, -0.894427, 0.491935]])
K_DEFAULT = np.array([[128.0, 0, 128.0], [0, 128.0, 128.0], [0, 0, 1.0]])
R_REL = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])   # wrist cam axes in TCP frame
P_REL = np.array([0.0465, -0.02, -0.0674])                              # wrist cam origin in TCP frame
_UU, _VV = np.meshgrid(np.arange(256, dtype=float), np.arange(256, dtype=float))


def rpy_to_R(rx, ry, rz):
    cx, sx, cy, sy, cz, sz = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry), np.cos(rz), np.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def axang_to_R(v):
    v = np.asarray(v, float)
    th = np.linalg.norm(v)
    if th < 1e-9:
        return np.eye(3)
    k = v / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def R_to_axang(R):
    c = (np.trace(R) - 1) / 2
    c = min(1.0, max(-1.0, c))
    th = np.arccos(c)
    if th < 1e-6:
        return np.zeros(3)
    if abs(np.pi - th) < 1e-3:
        # near pi: use the diagonal
        k = np.sqrt(np.maximum((np.diag(R) + 1) / 2, 0))
        i = int(np.argmax(k))
        if i == 0:
            k[1] = np.copysign(k[1], R[0, 1]); k[2] = np.copysign(k[2], R[0, 2])
        elif i == 1:
            k[0] = np.copysign(k[0], R[0, 1]); k[2] = np.copysign(k[2], R[1, 2])
        else:
            k[0] = np.copysign(k[0], R[0, 2]); k[1] = np.copysign(k[1], R[1, 2])
        return k / np.linalg.norm(k) * th
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return w / (2 * np.sin(th)) * th


def yaw_of_R(R):
    """Gripper yaw for a downward-pointing gripper (rpy rz)."""
    return float(np.arctan2(R[1, 0], R[0, 0]))


def cloud_from_depth(depth_m, E, K=K_DEFAULT):
    """World points (256x256x3) from a depth image in metres; E = world->camera [R|t]."""
    R, t = E[:, :3], E[:, 3]
    d = depth_m
    c = np.stack([(_UU - K[0, 2]) / K[0, 0] * d, (_VV - K[1, 2]) / K[1, 1] * d, d], -1)
    return (c - t) @ R


def cloud_from_plane(z, E, K=K_DEFAULT):
    """World points of each pixel's ray intersected with plane Z=z (depth-free fallback)."""
    R, t = E[:, :3], E[:, 3]
    C = -R.T @ t
    rays = np.stack([(_UU - K[0, 2]) / K[0, 0], (_VV - K[1, 2]) / K[1, 1], np.ones_like(_UU)], -1) @ R
    s = (z - C[2]) / rays[..., 2]
    return C + s[..., None] * rays


def project(p, E, K=K_DEFAULT):
    c = E[:, :3] @ np.asarray(p, float) + E[:, 3]
    uv = K @ c
    return uv[:2] / uv[2], c[2]


def wrist_E(tcp_pos, tcp_R):
    """World->camera extrinsic of the wrist camera for a TCP pose."""
    Rc = tcp_R @ R_REL                  # camera axes in world
    C = np.asarray(tcp_pos) + tcp_R @ P_REL
    return np.hstack([Rc.T, (-Rc.T @ C)[:, None]])

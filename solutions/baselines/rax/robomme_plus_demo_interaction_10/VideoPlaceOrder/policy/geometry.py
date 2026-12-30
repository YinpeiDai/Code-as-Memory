"""Robot geometry: Panda FK fallback, wrist-camera model, rotation helpers."""
import numpy as np

# wrist camera rigidly attached to TCP (from all 25 demos, constant)
WRIST_POS_IN_TCP = np.array([0.0465, -0.02, -0.0674])
WRIST_R_TCP_CAM = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
WRIST_K = np.array([[128.0, 0, 128.0], [0, 128.0, 128.0], [0, 0, 1.0]])


def rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def euler_xyz_to_R(r, p, y):
    # scipy 'xyz' (extrinsic) == Rz(y) Ry(p) Rx(r)
    return rz(y) @ ry(p) @ rx(r)


def quat_wxyz_to_R(q):
    w, x, y, z = [float(v) for v in q]
    n = np.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def yaw_of(R):
    """Gripper yaw for a top-down grasp (TCP x axis heading in world xy)."""
    return float(np.arctan2(R[1, 0], R[0, 0]))


def wrap(a):
    return float((a + np.pi) % (2 * np.pi) - np.pi)


def wrist_extrinsic(tcp_pos, R_tcp):
    """world->camera [R|t] of the wrist camera."""
    Rcw = R_tcp @ WRIST_R_TCP_CAM            # cam->world
    C = np.asarray(tcp_pos, float) + R_tcp @ WRIST_POS_IN_TCP
    R = Rcw.T
    return np.hstack([R, (-R @ C)[:, None]])


def wrist_pixel_to_plane(u, v, z, tcp_pos, R_tcp):
    E = wrist_extrinsic(tcp_pos, R_tcp)
    R, t = E[:, :3], E[:, 3]
    d = R.T @ (np.linalg.inv(WRIST_K) @ np.array([u, v, 1.0]))
    C = -R.T @ t
    if abs(d[2]) < 1e-6:
        return None
    s = (z - C[2]) / d[2]
    if s <= 0:
        return None
    return C + s * d


def wrist_project(X, tcp_pos, R_tcp):
    E = wrist_extrinsic(tcp_pos, R_tcp)
    c = E[:, :3] @ np.asarray(X, float) + E[:, 3]
    if c[2] <= 1e-6:
        return None
    p = WRIST_K @ c
    return p[:2] / p[2]


# ---- Panda forward kinematics (fallback when the state carries joints only) ----
_DH = [  # a, d, alpha (Craig / modified DH)
    (0.0, 0.333, 0.0), (0.0, 0.0, -np.pi / 2), (0.0, 0.316, np.pi / 2), (0.0825, 0.0, np.pi / 2),
    (-0.0825, 0.384, -np.pi / 2), (0.0, 0.0, np.pi / 2), (0.088, 0.0, np.pi / 2)]
PANDA_BASE = np.array([-0.615, 0.0, 0.0])
TCP_OFFSET = 0.107 + 0.1034


def _mdh(a, d, alpha, theta):
    ca, sa, ct, st = np.cos(alpha), np.sin(alpha), np.cos(theta), np.sin(theta)
    return np.array([[ct, -st, 0, a], [st * ca, ct * ca, -sa, -d * sa], [st * sa, ct * sa, ca, d * ca], [0, 0, 0, 1]])


def panda_fk(q, base=None, tcp_offset=None):
    base = PANDA_BASE if base is None else base
    off = TCP_OFFSET if tcp_offset is None else tcp_offset
    T = np.eye(4)
    T[:3, 3] = base
    for (a, d, al), th in zip(_DH, q[:7]):
        T = T @ _mdh(a, d, al, th)
    F = np.eye(4)
    F[:3, :3] = rz(-np.pi / 4)
    F[2, 3] = off
    T = T @ F
    return T[:3, 3].copy(), T[:3, :3].copy()

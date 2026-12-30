"""Robot geometry: Panda FK (fitted to the demonstrations) and the wrist camera model."""
import numpy as np

BASE = np.array([-0.615, 0.0, 0.0])          # fitted: FK residual 0 on 25 demos
TCP_OFFSET = 0.1034 + 0.107
START_Q = np.array([0.0, 0.0, 0.0, -1.5708, 0.0, 1.5708, 0.7854])
START_TCP = np.array([-0.0605, 0.0, 0.5211])
# TCP position expressed in the wrist camera (OpenCV) frame; constant in all demos
TCP_IN_CAM = np.array([0.02, 0.0465, 0.0674])
WRIST_F = 128.0
WRIST_C = 128.0
_DH = [(0, 0.333, 0), (0, 0, -np.pi / 2), (0, 0.316, np.pi / 2), (0.0825, 0, np.pi / 2),
       (-0.0825, 0.384, -np.pi / 2), (0, 0, np.pi / 2), (0.088, 0, np.pi / 2)]


def _tf(a, d, al, th):
    ca, sa, ct, st = np.cos(al), np.sin(al), np.cos(th), np.sin(th)
    return np.array([[ct, -st, 0, a], [st * ca, ct * ca, -sa, -d * sa],
                     [st * sa, ct * sa, ca, d * ca], [0, 0, 0, 1.0]])


def fk(q):
    """4x4 world pose of the TCP for 7 joint angles."""
    T = np.eye(4)
    for (a, d, al), th in zip(_DH, q[:7]):
        T = T @ _tf(a, d, al, th)
    T = T @ _tf(0, TCP_OFFSET, 0, -np.pi / 4)
    T[:3, 3] += BASE
    return T


def yaw_of(R):
    """Gripper yaw theta: finger axis (TCP y) = (sin th, -cos th)."""
    y = R[:, 1]
    return float(np.arctan2(y[1], y[0]) + np.pi / 2)


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def down_rot(yaw):
    """Desired TCP rotation: pointing down with gripper yaw."""
    return rot_z(yaw) @ np.diag([1.0, -1.0, -1.0])


def euler_sxyz_to_R(rx, ry, rz):
    cx, sx, cy, sy, cz, sz = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry), np.cos(rz), np.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def quat_wxyz_to_R(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def rot_to_axis_angle(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    ang = np.arccos(c)
    if ang < 1e-6:
        return np.zeros(3)
    if np.pi - ang < 1e-4:
        # 180 degrees: axis from diagonal
        ax = np.sqrt(np.maximum((np.diag(R) + 1) / 2, 0))
        i = int(np.argmax(ax))
        ax[(i + 1) % 3] *= np.sign(R[i, (i + 1) % 3] + 1e-12)
        ax[(i + 2) % 3] *= np.sign(R[i, (i + 2) % 3] + 1e-12)
        return ax / np.linalg.norm(ax) * ang
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(ang))
    return v * ang


def wrist_cam_pose(T_tcp):
    """Camera->world rotation and camera centre from the TCP pose."""
    R = T_tcp[:3, :3]
    Rwc = np.stack([R[:, 1], -R[:, 0], R[:, 2]], 1)
    C = T_tcp[:3, 3] - Rwc @ TCP_IN_CAM
    return Rwc, C


def wrist_pixel_to_plane(T_tcp, u, v, z_plane):
    Rwc, C = wrist_cam_pose(T_tcp)
    d = Rwc @ np.array([(u + 0.5 - WRIST_C) / WRIST_F, (v + 0.5 - WRIST_C) / WRIST_F, 1.0])
    if abs(d[2]) < 1e-6:
        return None
    s = (z_plane - C[2]) / d[2]
    if s <= 0:
        return None
    return C + s * d


def wrist_project(T_tcp, p):
    Rwc, C = wrist_cam_pose(T_tcp)
    pc = Rwc.T @ (np.asarray(p) - C)
    return WRIST_F * pc[0] / pc[2] + WRIST_C - 0.5, WRIST_F * pc[1] / pc[2] + WRIST_C - 0.5


# Fixed front camera (identical in all 25 demos): world->camera (OpenCV), K f=128 c=128
FRONT_E = np.array([[0.0, 1.0, 0.0, 0.0],
                    [0.89442718, 0.0, -0.44721365, -0.08944264],
                    [-0.44721377, 0.0, -0.89442718, 0.49193501]])


def front_pixel_to_plane(u, v, z_plane, E=FRONT_E, f=128.0, c=128.0):
    R, t = E[:, :3], E[:, 3]
    C = -R.T @ t
    d = R.T @ np.array([(u + 0.5 - c) / f, (v + 0.5 - c) / f, 1.0])
    s = (z_plane - C[2]) / d[2]
    return C + s * d

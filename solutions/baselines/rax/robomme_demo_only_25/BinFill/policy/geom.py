"""Geometry helpers: rotations, fixed front camera, wrist hand-eye (from demos)."""
import math
import numpy as np

# Front camera (fixed in all 25 demos; std 2e-7). world->camera extrinsic, OpenCV pinhole.
FRONT_K = np.array([[128., 0, 128.], [0, 128., 128.], [0, 0, 1]])
FRONT_E = np.array([[0., 1., 0., 0.],
                    [0.894427, 0., -0.447214, -0.089443],
                    [-0.447214, 0., -0.894427, 0.491935]])
WRIST_K = FRONT_K.copy()
# Wrist camera pose in TCP frame (constant across all demos, std 0).
HE_R = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
HE_T = np.array([0.0465, -0.0200, -0.0674])


def rotvec_to_mat(r):
    r = np.asarray(r, float)
    th = np.linalg.norm(r)
    if th < 1e-9:
        return np.eye(3)
    k = r / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * Kx + (1 - math.cos(th)) * Kx @ Kx


def mat_to_rotvec(R):
    R = np.asarray(R, float)
    c = (np.trace(R) - 1) / 2
    c = max(-1.0, min(1.0, c))
    th = math.acos(c)
    if th < 1e-6:
        return np.zeros(3)
    if th > math.pi - 1e-3:
        # near pi: axis from diagonal
        M = (R + np.eye(3)) / 2
        i = int(np.argmax(np.diag(M)))
        ax = M[:, i] / math.sqrt(max(M[i, i], 1e-12))
        # fix sign consistency using off-diagonal skew part if possible
        w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
        if np.dot(w, ax) < 0:
            ax = -ax
        return ax / np.linalg.norm(ax) * th
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return w / (2 * math.sin(th)) * th


def euler_xyz_to_mat(e):
    rx, ry, rz = e
    cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def orient_to_mat(o):
    """State orientation is documented as axis-angle; demos store euler xyz.
    Pick the interpretation whose tool axis points most downward (gripper is kept pointing down)."""
    R1 = rotvec_to_mat(o)
    R2 = euler_xyz_to_mat(o)
    return R1 if R1[2, 2] <= R2[2, 2] else R2


def down_yaw_mat(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
    Rx = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1.]])
    return Rz @ Rx


def yaw_of(R):
    return math.atan2(R[1, 0], R[0, 0])


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def wrap90(a):
    """Wrap to (-pi/4, pi/4]."""
    return (a + math.pi / 4) % (math.pi / 2) - math.pi / 4


def wrist_cam_pose(p_tcp, R_tcp):
    Rc = R_tcp @ HE_R
    c = np.asarray(p_tcp, float) + R_tcp @ HE_T
    return Rc, c          # camera->world rotation, camera centre


def front_cam_pose():
    R = FRONT_E[:, :3]
    t = FRONT_E[:, 3]
    return R.T, -R.T @ t


def pix_ray(u, v, K, Rc):
    d = np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0])
    return Rc @ d


def pix_to_plane(u, v, K, Rc, c, z):
    d = pix_ray(u, v, K, Rc)
    if abs(d[2]) < 1e-6:
        return None
    s = (z - c[2]) / d[2]
    if s <= 0:
        return None
    return c + s * d


def world_to_pix(P, K, Rc, c):
    pc = Rc.T @ (np.asarray(P, float) - c)
    if pc[2] <= 1e-6:
        return None
    return np.array([K[0, 0] * pc[0] / pc[2] + K[0, 2], K[1, 1] * pc[1] / pc[2] + K[1, 2]])


def backproject_depth(u, v, z_m, K, Rc, c):
    p = np.array([(u - K[0, 2]) * z_m / K[0, 0], (v - K[1, 2]) * z_m / K[1, 1], z_m])
    return Rc @ p + c

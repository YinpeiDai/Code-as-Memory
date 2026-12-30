import numpy as np


def rotvec_to_mat(v):
    v = np.asarray(v, float); th = np.linalg.norm(v)
    if th < 1e-9:
        return np.eye(3)
    k = v / th; Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def mat_to_rotvec(R):
    c = (np.trace(R) - 1) / 2; c = min(1.0, max(-1.0, c)); th = np.arccos(c)
    if th < 1e-6:
        return np.zeros(3)
    if np.pi - th < 1e-4:
        # near pi: axis from diagonal
        A = (R + np.eye(3)) / 2
        k = np.sqrt(np.clip(np.diag(A), 0, None))
        i = int(np.argmax(k))
        k = A[:, i] / max(np.sqrt(A[i, i]), 1e-9)
        return k / np.linalg.norm(k) * th
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(th))
    return w * th


def Rx(a):
    c, s = np.cos(a), np.sin(a); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def Ry(a):
    c, s = np.cos(a), np.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def Rz(a):
    c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def euler_xyz_to_mat(e):
    return Rz(e[2]) @ Ry(e[1]) @ Rx(e[0])


def interpret(o):
    """State orientation may be axis-angle (documented) or euler xyz (as in the demo files).
    Pick the interpretation whose tool z-axis points most nearly down."""
    Ra = rotvec_to_mat(o); Re = euler_xyz_to_mat(o)
    da = -Ra[2, 2]; de = -Re[2, 2]
    return (Ra, 'rotvec') if da >= de - 1e-6 else (Re, 'euler')


def yaw_of(R):
    return float(np.arctan2(R[1, 0], R[0, 0]))


def down_yaw(yaw):
    return Rz(yaw) @ Rx(np.pi)


def wrap_pi(a):
    return (a + np.pi) % (2 * np.pi) - np.pi

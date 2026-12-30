"""Rotation helpers (axis-angle <-> matrix) for orientation hold / yaw control."""
import numpy as np


def rotvec_to_mat(r):
    r = np.asarray(r, float)
    th = np.linalg.norm(r)
    if th < 1e-9:
        return np.eye(3)
    k = r / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def mat_to_rotvec(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    th = np.arccos(c)
    if th < 1e-9:
        return np.zeros(3)
    if th > np.pi - 1e-4:
        # near pi: axis from the largest diagonal
        A = (R + np.eye(3)) / 2
        i = int(np.argmax(np.diag(A)))
        k = A[:, i] / np.sqrt(max(A[i, i], 1e-12))
        return k * th
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(th))
    return w * th


def rz(psi):
    c, s = np.cos(psi), np.sin(psi)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def rot_error(cur_rotvec, R_target):
    """World-frame axis-angle that takes the current orientation to R_target."""
    R = rotvec_to_mat(cur_rotvec)
    return mat_to_rotvec(R_target @ R.T)


def yaw_of(rotvec):
    R = rotvec_to_mat(rotvec)
    return float(np.arctan2(R[1, 0], R[0, 0]))

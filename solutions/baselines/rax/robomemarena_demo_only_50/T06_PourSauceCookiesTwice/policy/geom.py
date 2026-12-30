"""Minimal rotation helpers (numpy only). Quaternions are (x, y, z, w)."""
import numpy as np


def quat_from_rotvec(rv):
    rv = np.asarray(rv, float)
    th = float(np.linalg.norm(rv))
    if th < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0])
    ax = rv / th
    s = np.sin(th / 2.0)
    return np.array([ax[0] * s, ax[1] * s, ax[2] * s, np.cos(th / 2.0)])


def quat_mul(a, b):
    x1, y1, z1, w1 = a
    x2, y2, z2, w2 = b
    return np.array([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ])


def quat_inv(q):
    q = np.asarray(q, float)
    return np.array([-q[0], -q[1], -q[2], q[3]]) / float(np.dot(q, q))


def rotvec_from_quat(q):
    q = np.asarray(q, float)
    q = q / np.linalg.norm(q)
    if q[3] < 0:
        q = -q
    s = float(np.linalg.norm(q[:3]))
    if s < 1e-12:
        return np.zeros(3)
    th = 2.0 * np.arctan2(s, q[3])
    return q[:3] / s * th


def rot_error(q_target, rv_current):
    """World-frame rotation vector taking the current orientation to the target."""
    qc = quat_from_rotvec(rv_current)
    return rotvec_from_quat(quat_mul(q_target, quat_inv(qc)))


def angle_between(q_a, rv_b):
    return float(np.linalg.norm(rot_error(q_a, rv_b)))

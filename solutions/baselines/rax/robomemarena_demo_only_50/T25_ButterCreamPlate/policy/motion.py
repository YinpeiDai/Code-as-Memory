"""Pose servo for delta-EEF control (0.05 m / 0.5 rad per unit action)."""
import numpy as np

# Response model fitted on demos: d_t = A*d_{t-1} + B*a_t   (metres per step)
A_POS, B_POS = 0.53, 0.00613
B_ROT = 0.098  # rad per step per unit rotation action (fitted on demos)


def rotvec_to_mat(r):
    r = np.asarray(r, float); th = np.linalg.norm(r)
    if th < 1e-12:
        return np.eye(3)
    k = r / th; Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def mat_to_rotvec(R):
    c = (np.trace(R) - 1) / 2; c = min(1.0, max(-1.0, c)); th = np.arccos(c)
    if th < 1e-9:
        return np.zeros(3)
    if th > np.pi - 1e-4:
        # near pi: use eigen-decomposition
        w, v = np.linalg.eigh((R + R.T) / 2 + np.eye(3) * 0)
        k = v[:, np.argmax(w)]
        return k * th
    return th / (2 * np.sin(th)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def yaw_of(aa):
    R = rotvec_to_mat(aa)
    return float(np.arctan2(R[1, 0], R[0, 0]))


def target_R(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
    Rx = np.diag([1., -1., -1.])  # 180 deg about x : gripper pointing down
    return Rz @ Rx


def rot_error(aa, yaw):
    """World-frame rotation vector taking current orientation to target."""
    return mat_to_rotvec(target_R(yaw) @ rotvec_to_mat(aa).T)


def plan_rows(pos, vel, aa, target, yaw, grip, n, kp=12.0, vmax=1.0, kr=2.5, rmax=0.5, vmax_xyz=None):
    """Plan n action rows with the fitted response model (open loop between observations)."""
    pos = np.array(pos, float); vel = np.array(vel, float)
    target = np.asarray(target, float)
    e_rot = rot_error(aa, yaw)
    rows = []
    vm = np.full(3, vmax) if vmax_xyz is None else np.asarray(vmax_xyz, float)
    for i in range(n):
        err = target - pos
        # anticipate the motion still "in flight" (lag) to avoid overshoot
        err_eff = err - vel * A_POS / (1 - A_POS)
        a = np.clip(kp * err_eff, -vm, vm)
        r = np.clip(kr * e_rot, -rmax, rmax)
        rows.append([float(a[0]), float(a[1]), float(a[2]), float(r[0]), float(r[1]), float(r[2]), float(grip)])
        vel = A_POS * vel + B_POS * a
        pos = pos + vel
        e_rot = e_rot - r * B_ROT  # predicted rotation progress
    return rows, pos, vel

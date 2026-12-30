import numpy as np

def quat_to_R(q):
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])

def backproject(depth_m, K, pos, quat, mask=None):
    """OpenGL-convention camera pose (cam looks along -z, y up). depth = z-depth.
    Returns world points for masked pixels (N,3) and their (v,u)."""
    H, W = depth_m.shape
    if mask is None:
        mask = depth_m > 0
    vs, us = np.nonzero(mask & (depth_m > 0))
    d = depth_m[vs, us]
    fx, fy, cx, cy = K[0][0], K[1][1], K[0][2], K[1][2]
    xc = (us + 0.5 - cx) / fx * d
    yc = -(vs + 0.5 - cy) / fy * d
    zc = -d
    Pc = np.stack([xc, yc, zc], 1)
    R = quat_to_R(quat)
    Pw = Pc @ R.T + np.asarray(pos)
    return Pw, vs, us

def project(Pw, K, pos, quat):
    R = quat_to_R(quat)
    Pc = (np.asarray(Pw) - np.asarray(pos)) @ R
    d = -Pc[..., 2]
    u = K[0][0] * Pc[..., 0] / d + K[0][2] - 0.5
    v = -K[1][1] * Pc[..., 1] / d + K[1][2] - 0.5
    return u, v, d

def pose_from_cv_extrinsic(E):
    E = np.asarray(E); Rcv = E[:, :3]; t = E[:, 3]
    Rgl = Rcv.T @ np.diag([1.0, -1.0, -1.0])
    pos = -Rcv.T @ t
    # convert to quaternion wxyz
    return pos, R_to_quat(Rgl)

def R_to_quat(R):
    tr = np.trace(R)
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2; w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s; y = (R[0, 2] - R[2, 0]) / s; z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w = (R[2, 1] - R[1, 2]) / s; x = 0.25 * s; y = (R[0, 1] + R[1, 0]) / s; z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w = (R[0, 2] - R[2, 0]) / s; x = (R[0, 1] + R[1, 0]) / s; y = 0.25 * s; z = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w = (R[1, 0] - R[0, 1]) / s; x = (R[0, 2] + R[2, 0]) / s; y = (R[1, 2] + R[2, 1]) / s; z = 0.25 * s
    return np.array([w, x, y, z])

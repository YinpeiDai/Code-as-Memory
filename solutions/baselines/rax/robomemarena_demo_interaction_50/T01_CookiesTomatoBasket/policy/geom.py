import numpy as np

def quat_to_R(q):
    w, x, y, z = q
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])

def backproject(depth_m, K, pose):
    """depth_m HxW (metres, z-depth). Returns HxWx3 world points (OpenGL cam)."""
    H, W = depth_m.shape
    fx, fy, cx, cy = K[0][0], K[1][1], K[0][2], K[1][2]
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    xc = (u - cx) / fx * depth_m
    yc = -(v - cy) / fy * depth_m
    zc = -depth_m
    P = np.stack([xc, yc, zc], -1)
    R = quat_to_R(pose["quaternion_wxyz"])
    t = np.array(pose["position_m"])
    return P @ R.T + t

def project(pts, K, pose):
    """world pts Nx3 -> (u,v,depth)"""
    R = quat_to_R(pose["quaternion_wxyz"]); t = np.array(pose["position_m"])
    pc = (np.asarray(pts) - t) @ R
    d = -pc[:, 2]
    u = K[0][0] * pc[:, 0] / d + K[0][2]
    v = -K[1][1] * pc[:, 1] / d + K[1][2]
    return u, v, d

def rotvec_to_R(r):
    r = np.asarray(r, float); th = np.linalg.norm(r)
    if th < 1e-9:
        return np.eye(3)
    k = r / th; Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx

def R_to_rotvec(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1); th = np.arccos(c)
    if th < 1e-6:
        return np.zeros(3)
    if th > np.pi - 1e-3:
        # near pi: use eigenvector
        w, v = np.linalg.eigh((R + R.T) / 2)
        k = v[:, np.argmax(w)]
        # fix sign using off-diagonal
        r = k * th
        if np.linalg.norm(rotvec_to_R(r) - R) > np.linalg.norm(rotvec_to_R(-r) - R):
            r = -r
        return r
    k = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(th))
    return k * th

def Rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

import numpy as np

def quat_to_R(q):
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])

class Cam:
    """OpenGL-convention camera pose (camera looks along -z, y up)."""
    def __init__(self, K, pos, quat):
        self.K = np.asarray(K, float); self.p = np.asarray(pos, float); self.R = quat_to_R(quat)
    def backproject(self, depth_m, us=None, vs=None):
        if us is None:
            vs, us = np.mgrid[0:depth_m.shape[0], 0:depth_m.shape[1]]
            d = depth_m
        else:
            d = depth_m[vs, us]
        fx, fy, cx, cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]
        xc = (us + 0.5 - cx) / fx * d
        yc = -(vs + 0.5 - cy) / fy * d
        zc = -d
        P = np.stack([xc, yc, zc], -1)
        return P @ self.R.T + self.p
    def project(self, X):
        X = np.atleast_2d(X)
        c = (X - self.p) @ self.R  # world->cam
        d = -c[:, 2]
        u = c[:, 0] / d * self.K[0, 0] + self.K[0, 2] - 0.5
        v = -c[:, 1] / d * self.K[1, 1] + self.K[1, 2] - 0.5
        return np.stack([u, v], -1), d

def cam_from_cv_extrinsic(K, E):
    """Build Cam from OpenCV world->cam [R|t] extrinsic."""
    E = np.asarray(E, float); R = E[:, :3]; t = E[:, 3]
    pos = -R.T @ t
    Rgl = R.T @ np.diag([1, -1, -1])  # cam(GL)->world
    c = Cam(K, pos, [1, 0, 0, 0]); c.R = Rgl
    return c

def rect_yaw(xy):
    """Yaw (mod 90deg, in [-pi/4, pi/4)) of a square point cloud via min-area box search."""
    xy = xy - xy.mean(0)
    best = None
    for a in np.deg2rad(np.arange(-45, 45, 1.0)):
        c, s = np.cos(a), np.sin(a)
        p = xy @ np.array([[c, -s], [s, c]])
        area = np.ptp(p[:, 0]) * np.ptp(p[:, 1])
        if best is None or area < best[0]:
            best = (area, a)
    return best[1]

def yaw_from_axisangle(r):
    import math
    r = np.asarray(r, float); th = np.linalg.norm(r)
    if th < 1e-9:
        return 0.0
    k = r / th; Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    R = np.eye(3) + math.sin(th) * Kx + (1 - math.cos(th)) * Kx @ Kx
    return math.atan2(R[1, 0], R[0, 0])

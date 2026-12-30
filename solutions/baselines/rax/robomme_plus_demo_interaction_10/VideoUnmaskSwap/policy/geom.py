import numpy as np
# Front camera defaults (verified identical in live calibration and demos)
W2C = np.array([[0., 1., 0., 0.],
                [0.8944272, 0., -0.44721365, -0.08944264],
                [-0.44721377, 0., -0.8944272, 0.491935]])
K = np.array([[128., 0, 128.], [0, 128., 128.], [0, 0, 1.]])

def quat_to_R(q):
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])

def w2c_from_pose(pos, quat_wxyz):
    """OpenGL camera pose (world) -> OpenCV world-to-camera 3x4."""
    Rgl = quat_to_R(quat_wxyz)
    Rcv = Rgl @ np.diag([1., -1., -1.])
    Rw2c = Rcv.T
    t = -Rw2c @ np.asarray(pos, float)
    return np.hstack([Rw2c, t[:, None]])

class Cam:
    def __init__(self, w2c=W2C, K=K, H=256, W=256):
        self.w2c = np.asarray(w2c, float); self.K = np.asarray(K, float)
        self.R = self.w2c[:, :3]; self.t = self.w2c[:, 3]
        self.C = -self.R.T @ self.t
        vv, uu = np.mgrid[0:H, 0:W]
        self.rx = (uu + 0.5 - self.K[0, 2]) / self.K[0, 0]
        self.ry = (vv + 0.5 - self.K[1, 2]) / self.K[1, 1]
    def backproject(self, depth_m):
        z = depth_m
        pc = np.stack([self.rx * z, self.ry * z, z], -1)
        return pc @ self.R + self.C   # R^T pc + C  (row form)
    def project(self, P):
        P = np.atleast_2d(np.asarray(P, float))
        pc = P @ self.R.T + self.t
        u = self.K[0, 0] * pc[:, 0] / pc[:, 2] + self.K[0, 2]
        v = self.K[1, 1] * pc[:, 1] / pc[:, 2] + self.K[1, 2]
        return np.stack([u, v], -1)
    def pix_ray_plane(self, u, v, zp):
        d = np.array([(u - self.K[0, 2]) / self.K[0, 0], (v - self.K[1, 2]) / self.K[1, 1], 1.0])
        dw = self.R.T @ d
        s = (zp - self.C[2]) / dw[2]
        return self.C + s * dw

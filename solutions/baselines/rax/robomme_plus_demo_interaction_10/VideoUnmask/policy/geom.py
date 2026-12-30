"""Camera geometry from the MCP observation metadata (OpenGL camera poses, z-depth in mm)."""
import numpy as np

def quat_to_R(q):
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])

class Cam:
    def __init__(self, pose, K):
        self.R = quat_to_R(pose['quaternion_wxyz'])
        self.t = np.array(pose['position_m'], float)
        K = np.array(K['matrix'] if isinstance(K, dict) else K, float)
        self.f, self.fy, self.cx, self.cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

    def backproject(self, u, v, d):
        """u,v pixel arrays (col,row), d depth metres -> world points Nx3."""
        u = np.asarray(u, float); v = np.asarray(v, float); d = np.asarray(d, float)
        pc = np.stack([(u - self.cx) / self.f * d, -(v - self.cy) / self.fy * d, -d], -1)
        return pc @ self.R.T + self.t

    def project(self, P):
        pc = (np.asarray(P, float) - self.t) @ self.R
        d = -pc[..., 2]
        u = pc[..., 0] / d * self.f + self.cx
        v = -pc[..., 1] / d * self.fy + self.cy
        return u, v, d

    def cloud(self, depth_m):
        H, W = depth_m.shape
        vv, uu = np.mgrid[0:H, 0:W]
        return self.backproject(uu, vv, depth_m)

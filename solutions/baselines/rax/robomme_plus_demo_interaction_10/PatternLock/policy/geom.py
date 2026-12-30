"""Camera geometry from MCP camera_poses (OpenGL convention, camera-to-world)."""
import numpy as np


def quat_wxyz_to_R(q):
    w, x, y, z = q
    n = np.sqrt(w*w + x*x + y*y + z*z); w, x, y, z = w/n, x/n, y/n, z/n
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


class Cam:
    def __init__(self, pose, K):
        self.R = quat_wxyz_to_R(pose['quaternion_wxyz'])   # cam(GL) -> world
        self.t = np.asarray(pose['position_m'], float)
        K = np.asarray(K, float)
        self.fx, self.fy, self.cx, self.cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

    def project(self, P):
        P = np.atleast_2d(np.asarray(P, float))
        c = (P - self.t) @ self.R          # world -> cam GL
        d = -c[:, 2]
        u = self.cx + self.fx * c[:, 0] / d
        v = self.cy - self.fy * c[:, 1] / d
        return np.stack([u, v], -1), d

    def backproject(self, u, v, d):
        u = np.asarray(u, float); v = np.asarray(v, float); d = np.asarray(d, float)
        x = (u - self.cx) / self.fx * d
        y = -(v - self.cy) / self.fy * d
        c = np.stack([x, y, -d], -1)
        return c @ self.R.T + self.t


def cams_from_meta(meta):
    poses = meta.get('camera_poses') or {}
    Ks = meta.get('camera_intrinsics') or {}
    out = {}
    for name in ('front', 'wrist'):
        if name in poses and name in Ks:
            out[name] = Cam(poses[name], Ks[name]['matrix'])
    return out

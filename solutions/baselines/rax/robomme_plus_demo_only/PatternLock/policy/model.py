"""Stick-angle dependent touch pose, interpolated from the three demonstrations.

Feature f = tool-frame z (down positive at home) of the lowest visible stick point in the wrist
camera at the home pose.  Anchors (f -> oracle touch pose relative to target cell):
  stick 0 deg   : f=-0.006, tcp offset (0, 0),          z 0.070, rot (pi,0,0)
  stick 13.7 deg: f=-0.033, tcp offset (0.0144,0.0183), z 0.042, rot (-2.9524,-0.1474,-0.0142)
  stick 29.35deg: f=-0.059, tcp offset (0.0146,0.0464), z 0.0272, rot (-2.647,-0.1497,-0.0366)
"""
import numpy as np
from scipy.spatial.transform import Rotation as Rot

R0 = Rot.from_rotvec([np.pi, 0, 0])
ANCH_F = np.array([-0.006, -0.033, -0.059])
ANCH_THETA = np.array([0.0, 13.705, 29.35])
ANCH_OFF = np.array([[0.0, 0.0], [0.0144, 0.0183], [0.0146, 0.0464]])
ANCH_Z = np.array([0.070, 0.042, 0.0272])
_ROT = [[np.pi, 0, 0], [-2.9524, -0.1474, -0.0142], [-2.647, -0.1497, -0.0366]]
ANCH_REL = np.array([(Rot.from_rotvec(r) * R0.inv()).as_rotvec() for r in _ROT])
Z_MIN = 0.024


def theta_from_feature(f):
    if f is None:
        return None
    return float(_interp(f, ANCH_F[::-1], ANCH_THETA[::-1]))


def _interp(x, xs, ys):
    """Piecewise-linear with linear extrapolation (xs ascending)."""
    xs = np.asarray(xs, float); ys = np.asarray(ys, float)
    if x <= xs[0]:
        return ys[0] + (x - xs[0]) * (ys[1] - ys[0]) / (xs[1] - xs[0])
    if x >= xs[-1]:
        return ys[-1] + (x - xs[-1]) * (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])
    return np.interp(x, xs, ys)


def pose_for_theta(theta):
    """(offset_xy, z, Rotation) of the tcp relative to a target cell for stick angle theta (deg)."""
    th = float(np.clip(theta, -2.0, 40.0))
    th = max(th, 0.0)
    off = np.array([_interp(th, ANCH_THETA, ANCH_OFF[:, k]) for k in range(2)])
    z = max(Z_MIN, float(_interp(th, ANCH_THETA, ANCH_Z)))
    rel = np.array([_interp(th, ANCH_THETA, ANCH_REL[:, k]) for k in range(3)])
    if th < ANCH_THETA[1]:
        # x offset and yaw are ~constant whenever the stick is angled (13.7 vs 29.35 deg demos);
        # ramp them in quickly above 0 deg instead of linearly up to 13.7 deg.
        w = float(np.clip((th - 1.0) / 3.0, 0.0, 1.0))
        off[0] = w * ANCH_OFF[1, 0]
        rel[2] = w * ANCH_REL[1, 2]
    R = Rot.from_rotvec(rel) * R0
    return off, z, R

import math
import numpy as np
from scipy.spatial.transform import Rotation as Rot

HOME = Rot.from_rotvec([-math.pi, 0, 0])
DOWN = np.array([0, 0, -1.0])


def down_rot(yaw):
    """Pointing down, closing axis c=(sin yaw, -cos yaw, 0)."""
    return Rot.from_euler("z", yaw) * HOME


def closing_axis(R):
    return R.apply([0, 1, 0])


def approach_axis(R):
    return R.apply([0, 0, 1])


def tilt_toward(R, horiz_dir, phi):
    """Tilt a down-pointing rotation so its approach turns by phi toward horiz_dir."""
    h = np.array([horiz_dir[0], horiz_dir[1], 0.0])
    h /= np.linalg.norm(h)
    axis = np.cross(DOWN, h)
    axis /= np.linalg.norm(axis)
    return Rot.from_rotvec(axis * phi) * R


def yaw_for_closing(dir_xy, ref_yaw=0.0):
    """Yaw so closing axis is parallel to dir_xy; picks solution closest to ref_yaw."""
    # c = (sin y, -cos y) parallel to d  ->  y = atan2(d0, -d1)
    y = math.atan2(dir_xy[0], -dir_xy[1])
    cands = [y + k * math.pi for k in (-2, -1, 0, 1, 2)]
    return min(cands, key=lambda v: abs(v - ref_yaw))


def nearest_equiv(R, Rref, flips=True):
    """Among R and R rotated 180deg about its approach axis (same grasp, fingers swapped), pick closest to Rref."""
    cands = [R]
    if flips:
        cands.append(R * Rot.from_euler("z", math.pi))
    return min(cands, key=lambda c: (c * Rref.inv()).magnitude())


def down_near(Rref, yaws=None):
    """Down-pointing orientation with the yaw closest to Rref (yaw limited to +-100deg)."""
    yaws = np.radians(np.arange(-100, 101, 10)) if yaws is None else yaws
    return min((down_rot(y) for y in yaws), key=lambda c: (c * Rref.inv()).magnitude())

"""Stick model: the re-attached stick is the nominal stick rotated about the hand-frame origin
Q (0.1034 m above the tcp along the gripper axis). Fit the rotation (axis perpendicular to the
gripper z) to the wrist-depth cloud of the visible stick, then predict the tip in the gripper frame.
Calibrated from demo ep0 (nominal stick); validated on demos ep1/ep2 (angle within 7%, tip within 1.5 mm)."""
import numpy as np, cv2
from scipy.spatial.transform import Rotation as Rot
from scipy.optimize import least_squares

Q = np.array([0.0, 0.0, -0.1034])
C0 = np.array([0.0006, -0.0005, 0.0])          # nominal stick axis point (gripper frame)
A0 = np.array([-0.001, -0.002, 1.0]); A0 /= np.linalg.norm(A0)
RAD = 0.0079                                    # visible-surface radius of the stick
TIP0 = np.array([-0.0016, 0.0022, 0.0538])      # nominal tip (gripper frame) from demo ep0 touch poses
# expert tcp z at contact vs stick angle (deg), from the 3 demos
Z_TAB = ([0.0, 13.7, 29.35], [0.070, 0.042, 0.027])
ANG_SCALE = 1.075   # cylinder fit underestimates the angle by ~7% (demo ep1 12.8 vs 13.7, ep2 27.2 vs 29.5)


def stick_cloud(depth_m, cam, p, R, max_depth=0.25):
    d = np.asarray(depth_m, float)
    m = ((d > 0) & (d < max_depth)).astype(np.uint8)
    if m.sum() < 30:
        return None
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    k = 1 + int(np.argmax(st[1:, 4]))
    vs, us = np.nonzero(lab == k)
    P = cam.backproject(us.astype(float), vs.astype(float), d[vs, us])
    return R.inv().apply(P - p)


def _linedist(P, c, a):
    v = P - c
    return np.linalg.norm(v - np.outer(v @ a, a), axis=1)


def fit_stick(G):
    """Return (rotvec of the stick rotation in gripper frame, rms)."""
    def res(x):
        Rr = Rot.from_rotvec([x[0], x[1], 0.0])
        c = Q + Rr.apply(C0 - Q); a = Rr.apply(A0)
        return _linedist(G, c, a) - RAD
    best = None
    guesses = [(0.0, 0.0)] + [(r * np.cos(a), r * np.sin(a)) for r in (0.25, 0.5)
                              for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)]
    for g in guesses:
        s = least_squares(res, g, loss='soft_l1', f_scale=0.001)
        if best is None or s.cost < best.cost:
            best = s
    rv = np.array([best.x[0], best.x[1], 0.0])
    return rv, float(np.sqrt(np.mean(best.fun ** 2)))


def plan_from_stick(rv, R_home):
    """Given the stick rotation, return (Rt target orientation, Tg tip in gripper frame, angle deg, tcp z)."""
    Rs = Rot.from_rotvec(rv)
    Tg = Q + Rs.apply(TIP0 - Q)
    Rt = R_home * Rs.inv()
    ang = float(np.degrees(np.linalg.norm(rv)))
    z = float(np.interp(ang, *Z_TAB))
    return Rt, Tg, ang, z

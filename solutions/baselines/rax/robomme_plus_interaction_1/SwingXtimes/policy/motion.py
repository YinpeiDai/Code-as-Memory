"""Closed-loop Cartesian motion on top of plus_step (delta EE pose rows)."""
import math

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from robot import POS_SCALE, ROT_SCALE


def rot_err(R_t, R):
    return Rot.from_matrix(R_t @ R.T).as_rotvec()


def yaw_rot(dpsi):
    return Rot.from_euler("z", dpsi).as_matrix()


def move_to(rb, p_t, R_t, grip, tol=0.004, rtol=0.03, max_iter=40, vmax=0.04, wmax=0.25,
            chunk_max=4, stall_stop=False, label=""):
    """Servo the measured EE pose to (p_t, R_t). Returns 'ok', 'stalled' or 'timeout'."""
    p_t = np.asarray(p_t, dtype=float)
    rb.grip_cmd = grip
    stall = 0
    for it in range(max_iter):
        p = rb.pos
        R = rb.rotm
        e = p_t - p
        rv = rot_err(R_t, R) if R_t is not None else np.zeros(3)
        en, rn = float(np.linalg.norm(e)), float(np.linalg.norm(rv))
        if en < tol and rn < rtol:
            return "ok"
        n = int(np.clip(math.ceil(max(np.abs(e).max() / vmax, rn / wmax, 1e-9)), 1, chunk_max))
        d = e / n
        # limit per-row translation magnitude
        dn = np.abs(d).max()
        if dn > vmax:
            d = d * (vmax / dn)
        w = rv / n
        wn = np.linalg.norm(w)
        if wn > wmax:
            w = w * (wmax / wn)
        row = list(d / POS_SCALE) + list(w / ROT_SCALE) + [grip]
        p_before = p.copy()
        rb.step([row] * n)
        moved = rb.pos - p_before
        cmd = d * n
        cn = float(np.linalg.norm(cmd))
        if cn > 1e-4:
            prog = float(np.dot(moved, cmd) / cn)
            hist = getattr(rb, "track_hist", None)
            if hist is None:
                hist = rb.track_hist = []
            if not stall_stop and cn > 0.01:
                hist.append(prog / cn)
                del hist[:-30]
            track = float(np.clip(np.median(hist), 0.2, 1.2)) if len(hist) >= 3 else 1.0
            if prog < 0.35 * track * cn and cn > 0.004:
                stall += 1
            else:
                stall = 0
            if stall_stop and stall >= 2:
                rb.log("move_to[%s] stalled at %s (err %.4f)" % (label, np.round(rb.pos, 4).tolist(), en))
                return "stalled"
            if stall >= 8:
                rb.log("move_to[%s] persistent stall, giving up (err %.4f)" % (label, en))
                return "stalled"
    rb.log("move_to[%s] timeout err=%.4f rot=%.3f" % (label, float(np.linalg.norm(p_t - rb.pos)),
                                                       float(np.linalg.norm(rot_err(R_t, rb.rotm))) if R_t is not None else 0))
    return "timeout"


def gripper(rb, close, n_min=6, n_max=20):
    """Actuate the gripper with zero motion until the fingers stop moving."""
    g = 1.0 if close else -1.0
    rb.grip_cmd = g
    last = None
    total = 0
    while total < n_max:
        k = n_min if total == 0 else 2
        rb.step([[0, 0, 0, 0, 0, 0, g]] * k)
        total += k
        f = rb.fingers
        if not np.all(np.isfinite(f)):
            if total >= n_min + 4:
                break
            continue
        s = float(np.sum(f))
        if last is not None and abs(s - last) < 5e-4:
            break
        last = s
    return float(np.nansum(rb.fingers)) if np.any(np.isfinite(rb.fingers)) else float("nan")

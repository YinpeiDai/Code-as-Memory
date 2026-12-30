import numpy as np
import robo


def Rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


RX_PI = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], float)


def target_R(yaw):
    return Rz(yaw) @ RX_PI


def cur_yaw(R):
    # gripper x-axis projected; R = Rz(yaw) Rx(pi) => R[:,0] = (cos, sin, 0)
    return float(np.arctan2(R[1, 0], R[0, 0]))


def move_to(rb, p, yaw=None, grip=-1.0, tol=0.004, rtol=0.03, max_calls=60, vmax=1.0,
            gain=0.9, settle=True, log=None):
    """Closed-loop Cartesian move. Returns (ok, n_steps)."""
    p = np.asarray(p, float); n0 = rb.nsteps
    best = 1e9; stall = 0
    for k in range(max_calls):
        if rb.ended:
            return False, rb.nsteps-n0
        e = p-rb.pos
        Rc = rb.rot
        if yaw is None:
            Rt = target_R(cur_yaw(Rc))
        else:
            Rt = target_R(yaw)
        er = robo.R_to_axang(Rt @ Rc.T)
        en, ern = np.linalg.norm(e), np.linalg.norm(er)
        if en < tol and ern < rtol:
            return True, rb.nsteps-n0
        if en < best-0.001:
            best = en; stall = 0
        else:
            stall += 1
            if stall > 8:
                return False, rb.nsteps-n0
        a = e/0.05*gain
        nrm = np.abs(a).max()
        if nrm > vmax:
            a = a*vmax/nrm
        ar = np.clip(er/0.5*0.8, -0.6, 0.6)
        nrows = int(np.clip(en//0.04, 1, 4))
        if ern > 0.3:
            nrows = min(nrows, 2)
        row = list(a)+list(ar)+[grip]
        rb.step([row]*nrows)
    return False, rb.nsteps-n0


def hold(rb, n, grip):
    return rb.step([[0, 0, 0, 0, 0, 0, grip]]*n)

import numpy as np
# Franka Panda modified-DH (Craig): a, d, alpha per joint
DH = [(0, 0.333, 0), (0, 0, -np.pi/2), (0, 0.316, np.pi/2), (0.0825, 0, np.pi/2),
      (-0.0825, 0.384, -np.pi/2), (0, 0, np.pi/2), (0.088, 0, np.pi/2)]
QLO = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
QHI = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])
BASE = np.array([-0.615, 0., 0.])
TCP_D = 0.107 + 0.1034
def _T(a, d, al, th):
    ca, sa, ct, st = np.cos(al), np.sin(al), np.cos(th), np.sin(th)
    return np.array([[ct, -st, 0, a], [st*ca, ct*ca, -sa, -sa*d], [st*sa, ct*sa, ca, ca*d], [0, 0, 0, 1]])
def fk(q, base=None, tcp_d=None):
    base = BASE if base is None else base; tcp_d = TCP_D if tcp_d is None else tcp_d
    T = np.eye(4); T[:3, 3] = base
    for (a, d, al), th in zip(DH, q): T = T @ _T(a, d, al, th)
    Tf = np.eye(4); Tf[2, 3] = tcp_d
    c, s = np.cos(-np.pi/4), np.sin(-np.pi/4)
    Tf[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    T = T @ Tf
    return T[:3, 3], T[:3, :3]
def _err(q, p, R):
    p1, R1 = fk(q)
    from rot import R2aa
    return np.concatenate([p - p1, R2aa(R @ R1.T)])
def ik(p, R, q0, iters=200, tol=1e-4):
    """damped least squares with joint-limit clamping; returns (q, ok, margin)"""
    q = np.array(q0, float)
    for it in range(iters):
        e = _err(q, p, R)
        if np.linalg.norm(e[:3]) < tol and np.linalg.norm(e[3:]) < 1e-3: break
        J = np.zeros((6, 7)); h = 1e-6
        for i in range(7):
            dq = np.zeros(7); dq[i] = h
            J[:, i] = -(_err(q + dq, p, R) - e) / h
        lam = 1e-2
        dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), e)
        n = np.abs(dq).max()
        if n > 0.3: dq *= 0.3 / n
        q = np.clip(q + dq, QLO + 1e-3, QHI - 1e-3)
    e = _err(q, p, R)
    ok = np.linalg.norm(e[:3]) < 2e-3 and np.linalg.norm(e[3:]) < 2e-2
    margin = float(np.min(np.minimum(q - QLO, QHI - q)))
    return q, bool(ok), margin
Q_REST = np.array([0.0, np.pi/8, 0, -np.pi*5/8, 0, np.pi*3/4, np.pi/4])

def path_ok(q0, p0, R0, p1, R1, n=12, margin=0.03):
    """simulate a straight pose interpolation with local IK; returns (ok, q_end, min_margin)"""
    from rot import R2aa, aa2R
    d = R2aa(R1 @ R0.T); q = np.array(q0, float); mm = 9.0
    for k in range(1, n + 1):
        a = k / n
        p = p0 + (p1 - p0) * a; R = aa2R(d * a) @ R0
        q, ok, m = ik(p, R, q, iters=60)
        mm = min(mm, m)
        if not ok or m < margin: return False, q, mm
    return True, q, mm

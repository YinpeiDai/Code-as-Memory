"""Ramp model from front-camera ramp points: plane fit (RANSAC), downhill heading, grade, toe, centre line."""
import math
import numpy as np


def fit_ramp(Q, iters=300, thr=0.004, seed=0):
    Q = np.asarray(Q, float)
    if len(Q) < 50:
        return None
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(iters):
        i = rng.choice(len(Q), 3, replace=False)
        A = np.c_[Q[i, :2], np.ones(3)]
        try:
            co = np.linalg.solve(A, Q[i, 2])
        except np.linalg.LinAlgError:
            continue
        g = math.hypot(co[0], co[1])
        if g < 0.1 or g > 1.2:  # grade between ~6 and ~50 deg
            continue
        res = np.abs(Q[:, :2] @ co[:2] + co[2] - Q[:, 2])
        n = int((res < thr).sum())
        if best is None or n > best[0]:
            best = (n, co)
    if best is None:
        return None
    co = best[1]
    inl = np.abs(Q[:, :2] @ co[:2] + co[2] - Q[:, 2]) < thr
    A = np.c_[Q[inl, :2], np.ones(inl.sum())]
    co = np.linalg.lstsq(A, Q[inl, 2], rcond=None)[0]
    S = Q[inl]
    grad = co[:2]; g = np.linalg.norm(grad)
    h = -grad / g  # downhill direction
    lat = np.array([-h[1], h[0]])
    grade = math.atan(g)
    along = S[:, :2] @ h; side = S[:, :2] @ lat
    # toe: line where plane z = 0, i.e. along value a0 s.t. plane(a0)=0
    # plane z = grad . xy + c ; along h: z decreases by g per metre
    lo, hi = np.percentile(side, 3), np.percentile(side, 97)
    sc = 0.5 * (lo + hi)
    # point on centre line at z = 0
    # xy = a*h + sc*lat ; z = grad.(a h + sc lat) + c = -g a + grad.lat*sc + c = 0
    a0 = (co[2] + (grad @ lat) * sc) / g
    toe = a0 * h + sc * lat
    a_top = np.percentile(along, 3)  # uphill end (smallest along)
    length = (a0 - a_top) / math.cos(grade)
    return dict(coef=co, h=h, lat=lat, heading=math.atan2(h[1], h[0]), grade=grade, toe=toe,
                width=hi - lo, length=float(length), side_c=sc, n_inl=int(inl.sum()), along_top=float(a_top), a0=float(a0))


def ramp_point(rm, frac, lateral=0.0):
    """xy on the ramp at fraction frac of the slope length from the toe, lateral offset from centre (+ = left of downhill)."""
    d = frac * rm['length'] * math.cos(rm['grade'])
    xy = rm['toe'] - rm['h'] * d + rm['lat'] * lateral
    z = float(rm['coef'][:2] @ xy + rm['coef'][2])
    return xy, z

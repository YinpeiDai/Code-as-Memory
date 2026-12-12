"""Geometry helpers: planar rotations, reachability, wrist-joint (j7) model."""

_BASE = (-0.615, 0.0)
_J7_LIM = 2.55


def _rot(a, v):
    c, s = math.cos(a), math.sin(a)
    return [c * v[0] - s * v[1], s * v[0] + c * v[1]]


def _wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _unit(v):
    n = math.hypot(v[0], v[1])
    if n < 1e-9:
        return [1.0, 0.0]
    return [v[0] / n, v[1] / n]


def _ang(v):
    return math.atan2(v[1], v[0])


def _add(a, b, k=1.0):
    return [a[0] + k * b[0], a[1] + k * b[1]]


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _to_local(p, tcp_xy, yaw):
    return _rot(-yaw, [p[0] - tcp_xy[0], p[1] - tcp_xy[1]])


def _tcp_for(point, local, yaw):
    """TCP xy that puts a tool point with TCP-local coords `local` at world `point`."""
    w = _rot(yaw, local)
    return [point[0] - w[0], point[1] - w[1]]


def _azimuth(xy):
    return math.atan2(xy[1] - _BASE[1], xy[0] - _BASE[0])


def _radius(xy):
    return math.hypot(xy[0] - _BASE[0], xy[1] - _BASE[1])


def _reach_cost(xy, z=0.03):
    """0 inside a comfortable low-height workspace; grows outside."""
    r = _radius(xy)
    c = 0.0
    lo, hi = 0.23, 0.74 if z < 0.15 else 0.70
    if r < lo:
        c += (lo - r) * 20.0
    if r > hi:
        c += (r - hi) * 20.0
    if xy[0] < -0.50:
        c += (-0.50 - xy[0]) * 20.0
    if abs(xy[1]) > 0.55:
        c += (abs(xy[1]) - 0.55) * 20.0
    return c


def _j7_const(frame):
    """c in the empirical model j7 ~= c + azimuth(tcp) - yaw (top-down grasps)."""
    tcp = np.asarray(frame.tcp, dtype=float)
    j = np.asarray(frame.joints, dtype=float)
    return float(j[6]) + float(tcp[5]) - _azimuth([float(tcp[0]), float(tcp[1])])


def _j7_pred(c, xy, yaw):
    return c + _azimuth(xy) - yaw


def _yaw_options(yaw_goal, yaw_now, period):
    """Equivalent yaw values (mod period) near the current yaw."""
    base = yaw_goal + period * round((yaw_now - yaw_goal) / period)
    return [base + k * period for k in (-2, -1, 0, 1, 2)]


def _choose_yaw(yaw_goal, yaw_now, period, c, xys):
    """Pick the representative of yaw_goal (mod period) with the smallest
    rotation whose predicted j7 stays within limits at every xy in xys."""
    best, bestc = None, 1e9
    for y in _yaw_options(yaw_goal, yaw_now, period):
        cost = abs(y - yaw_now)
        for xy in xys:
            j = _j7_pred(c, xy, y)
            if abs(j) > _J7_LIM:
                cost += 10.0 + 5.0 * (abs(j) - _J7_LIM)
        if cost < bestc:
            best, bestc = y, cost
    return best, bestc


def _seg_point_dist(p, a, b):
    ab = [b[0] - a[0], b[1] - a[1]]
    L2 = ab[0] ** 2 + ab[1] ** 2
    if L2 < 1e-12:
        return _dist(p, a)
    t = max(0.0, min(1.0, ((p[0] - a[0]) * ab[0] + (p[1] - a[1]) * ab[1]) / L2))
    return _dist(p, [a[0] + t * ab[0], a[1] + t * ab[1]])

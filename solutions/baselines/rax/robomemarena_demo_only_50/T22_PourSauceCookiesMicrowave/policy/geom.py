"""Pure-python rotation helpers (no numpy/scipy dependency)."""
import math


def clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def quat_from_rotvec(r):
    th = math.sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2])
    if th < 1e-12:
        return (0.5 * r[0], 0.5 * r[1], 0.5 * r[2], 1.0)
    s = math.sin(th / 2) / th
    return (r[0] * s, r[1] * s, r[2] * s, math.cos(th / 2))


def quat_mul(a, b):  # xyzw, a*b
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz)


def quat_inv(q):
    return (-q[0], -q[1], -q[2], q[3])


def rotvec_from_quat(q):
    x, y, z, w = q
    if w < 0:
        x, y, z, w = -x, -y, -z, -w
    s = math.sqrt(x * x + y * y + z * z)
    if s < 1e-12:
        return [2 * x, 2 * y, 2 * z]
    th = 2 * math.atan2(s, w)
    return [x / s * th, y / s * th, z / s * th]


def rot_error(target_rv, current_rv):
    """World-frame rotation vector of R_target * R_current^T."""
    qt = quat_from_rotvec(target_rv)
    qc = quat_from_rotvec(current_rv)
    return rotvec_from_quat(quat_mul(qt, quat_inv(qc)))


def quat_to_rotvec_xyzw(q):
    n = math.sqrt(sum(v * v for v in q)) or 1.0
    return rotvec_from_quat(tuple(v / n for v in q))


def mat_from_rotvec(r):
    x, y, z, w = quat_from_rotvec(r)
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]


# Orientation targets identified from the demonstrations (world-frame rotation vectors)
DOWN = [math.pi, 0.0, 0.0]
POUR = [-0.75 * math.pi, 0.0, 0.0]                       # Rx(+45deg) * DOWN
_d = 2.0 * math.pi / 3.0 / math.sqrt(3.0)
DOOR = [-_d, _d, _d]                                      # 120deg about (-1,1,1)/sqrt3
ROTS = {'DOWN': DOWN, 'POUR': POUR, 'DOOR': DOOR}

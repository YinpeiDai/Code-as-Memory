import math


def aa_to_R(a):
    th = math.sqrt(sum(x * x for x in a))
    if th < 1e-9:
        return [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    x, y, z = (v / th for v in a)
    c, s, C = math.cos(th), math.sin(th), 1 - math.cos(th)
    return [[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, c + z * z * C]]


def matmul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def T(A):
    return [[A[j][i] for j in range(3)] for i in range(3)]


def R_to_rotvec(R):
    tr = R[0][0] + R[1][1] + R[2][2]
    c = max(-1.0, min(1.0, (tr - 1) / 2))
    th = math.acos(c)
    v = [R[2][1] - R[1][2], R[0][2] - R[2][0], R[1][0] - R[0][1]]
    s = math.sin(th)
    if th < 1e-6:
        return [x / 2 for x in v]
    if s > 1e-4:
        return [x * th / (2 * s) for x in v]
    # th close to pi
    d = [math.sqrt(max(0.0, (R[i][i] + 1) / 2)) for i in range(3)]
    i = max(range(3), key=lambda k: d[k])
    ax = [0, 0, 0]; ax[i] = d[i]
    for j in range(3):
        if j != i:
            ax[j] = (R[i][j] + R[j][i]) / (4 * d[i])
    n = math.sqrt(sum(x * x for x in ax))
    sign = 1.0 if (v[0] * ax[0] + v[1] * ax[1] + v[2] * ax[2]) >= 0 else -1.0
    return [sign * x / n * th for x in ax]


def rot_err(aa_target, aa_cur):
    """World-frame rotation vector taking current orientation to target."""
    return R_to_rotvec(matmul(aa_to_R(aa_target), T(aa_to_R(aa_cur))))


def clip(x, lo=-1.0, hi=1.0):
    return lo if x < lo else hi if x > hi else x

"""Pure-python 3D rotation helpers (no numpy dependency)."""
import math


def norm(v):
    return math.sqrt(sum(x * x for x in v))


def add(a, b):
    return [x + y for x, y in zip(a, b)]


def sub(a, b):
    return [x - y for x, y in zip(a, b)]


def scale(a, s):
    return [x * s for x in a]


def matmul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def matvec(A, v):
    return [sum(A[i][k] * v[k] for k in range(3)) for i in range(3)]


def transpose(A):
    return [[A[j][i] for j in range(3)] for i in range(3)]


def rotvec_to_mat(v):
    th = norm(v)
    if th < 1e-12:
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    x, y, z = (c / th for c in v)
    c, s, C = math.cos(th), math.sin(th), 1 - math.cos(th)
    return [[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, c + z * z * C]]


def mat_to_rotvec(R):
    tr = R[0][0] + R[1][1] + R[2][2]
    cos_th = max(-1.0, min(1.0, (tr - 1) / 2))
    th = math.acos(cos_th)
    if th < 1e-9:
        return [0.0, 0.0, 0.0]
    if th > math.pi - 1e-4:
        # near pi: axis from the diagonal
        xx = math.sqrt(max(0.0, (R[0][0] + 1) / 2))
        yy = math.sqrt(max(0.0, (R[1][1] + 1) / 2))
        zz = math.sqrt(max(0.0, (R[2][2] + 1) / 2))
        if xx >= yy and xx >= zz:
            ax = [xx, (R[0][1]) / (2 * xx), (R[0][2]) / (2 * xx)]
        elif yy >= zz:
            ax = [(R[0][1]) / (2 * yy), yy, (R[1][2]) / (2 * yy)]
        else:
            ax = [(R[0][2]) / (2 * zz), (R[1][2]) / (2 * zz), zz]
        n = norm(ax)
        return [a / n * th for a in ax]
    s = 2 * math.sin(th)
    ax = [(R[2][1] - R[1][2]) / s, (R[0][2] - R[2][0]) / s, (R[1][0] - R[0][1]) / s]
    return [a * th for a in ax]


def quat_wxyz_to_mat(q):
    w, x, y, z = q
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]


def rot_err_world(R_target, R_cur):
    """Rotation vector w (world frame) with exp(w) @ R_cur = R_target."""
    return mat_to_rotvec(matmul(R_target, transpose(R_cur)))


def rot_err_body(R_target, R_cur):
    """Rotation vector w (body frame) with R_cur @ exp(w) = R_target."""
    return mat_to_rotvec(matmul(transpose(R_cur), R_target))


def rot_angle(R_a, R_b):
    return norm(rot_err_world(R_a, R_b))

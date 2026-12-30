"""Pure-python rotation helpers (no numpy dependency). Quaternions are (w, x, y, z)."""
import math


def quat_to_mat(q):
    w, x, y, z = q
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]


def rotvec_to_mat(v):
    th = math.sqrt(sum(c * c for c in v))
    if th < 1e-12:
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    kx, ky, kz = (c / th for c in v)
    c, s, C = math.cos(th), math.sin(th), 1 - math.cos(th)
    return [
        [c + kx * kx * C, kx * ky * C - kz * s, kx * kz * C + ky * s],
        [ky * kx * C + kz * s, c + ky * ky * C, ky * kz * C - kx * s],
        [kz * kx * C - ky * s, kz * ky * C + kx * s, c + kz * kz * C],
    ]


def mat_to_rotvec(R):
    tr = R[0][0] + R[1][1] + R[2][2]
    cos_t = max(-1.0, min(1.0, (tr - 1) / 2))
    th = math.acos(cos_t)
    if th < 1e-9:
        return [0.0, 0.0, 0.0]
    if math.pi - th < 1e-4:
        # near 180 deg: axis from the diagonal
        xx = math.sqrt(max(0.0, (R[0][0] + 1) / 2))
        yy = math.sqrt(max(0.0, (R[1][1] + 1) / 2))
        zz = math.sqrt(max(0.0, (R[2][2] + 1) / 2))
        if xx >= yy and xx >= zz:
            ax = [xx, (R[0][1]) / (2 * xx), (R[0][2]) / (2 * xx)]
        elif yy >= zz:
            ax = [(R[0][1]) / (2 * yy), yy, (R[1][2]) / (2 * yy)]
        else:
            ax = [(R[0][2]) / (2 * zz), (R[1][2]) / (2 * zz), zz]
        n = math.sqrt(sum(a * a for a in ax)) or 1.0
        return [a / n * th for a in ax]
    s = 2 * math.sin(th)
    ax = [(R[2][1] - R[1][2]) / s, (R[0][2] - R[2][0]) / s, (R[1][0] - R[0][1]) / s]
    return [a * th for a in ax]


def matmul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def transpose(A):
    return [[A[j][i] for j in range(3)] for i in range(3)]


def rot_err(R_target, R_cur):
    """World-frame axis-angle e such that exp(e) * R_cur = R_target."""
    return mat_to_rotvec(matmul(R_target, transpose(R_cur)))


def norm(v):
    return math.sqrt(sum(c * c for c in v))

"""Geometry helpers (numpy only)."""
import math
import numpy as np


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]], dtype=float)


def rotvec_to_mat(v):
    v = np.asarray(v, dtype=float)
    th = np.linalg.norm(v)
    if th < 1e-12:
        return np.eye(3) + skew(v)
    k = v / th
    K = skew(k)
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * (K @ K)


def mat_to_rotvec(R):
    R = np.asarray(R, dtype=float)
    c = (np.trace(R) - 1) / 2
    c = max(-1.0, min(1.0, c))
    th = math.acos(c)
    if th < 1e-9:
        return np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2
    if th > math.pi - 1e-4:
        # near pi: axis from diagonal
        M = (R + np.eye(3)) / 2
        i = int(np.argmax(np.diag(M)))
        k = M[:, i] / math.sqrt(max(M[i, i], 1e-12))
        k = k / np.linalg.norm(k)
        # fix sign using off-diagonal
        v = k * th
        if np.linalg.norm(rotvec_to_mat(v) - R) > np.linalg.norm(rotvec_to_mat(-v) - R):
            v = -v
        return v
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * math.sin(th))
    return w * th


def rot_axis(axis, ang):
    a = np.asarray(axis, dtype=float)
    a = a / np.linalg.norm(a)
    return rotvec_to_mat(a * ang)


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def unit(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def topdown_R(yaw):
    """Top-down gripper: TCP x = (cos,sin,0), z = -world z, y = z cross x."""
    x = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    z = np.array([0.0, 0.0, -1.0])
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=1)


def yaw_of_R(R):
    x = R[:, 0]
    return math.atan2(x[1], x[0])


def fit_plane(P):
    P = np.asarray(P, dtype=float)
    c = P.mean(axis=0)
    _, _, vt = np.linalg.svd(P - c, full_matrices=False)
    n = vt[-1]
    return c, n / np.linalg.norm(n)


def min_area_rect(xy, step_deg=0.25):
    """Return (center(2), (w,h) along (u1,u2), angle of u1) for points xy (N,2)."""
    xy = np.asarray(xy, dtype=float)
    best = None
    for a in np.arange(0, 90, step_deg):
        t = math.radians(a)
        u1 = np.array([math.cos(t), math.sin(t)])
        u2 = np.array([-math.sin(t), math.cos(t)])
        p1 = xy @ u1
        p2 = xy @ u2
        lo1, hi1 = np.percentile(p1, [1, 99])
        lo2, hi2 = np.percentile(p2, [1, 99])
        area = (hi1 - lo1) * (hi2 - lo2)
        if best is None or area < best[0]:
            c = u1 * (lo1 + hi1) / 2 + u2 * (lo2 + hi2) / 2
            best = (area, c, (hi1 - lo1, hi2 - lo2), t)
    return best[1], best[2], best[3]


def voxel_clusters(P, voxel=0.01, min_pts=5):
    """Connected components of occupied voxels (26-neighbourhood). Returns list of index arrays."""
    P = np.asarray(P, dtype=float)
    if len(P) == 0:
        return []
    keys = np.floor(P / voxel).astype(np.int64)
    vox = {}
    for i, k in enumerate(map(tuple, keys)):
        vox.setdefault(k, []).append(i)
    seen = set()
    clusters = []
    offs = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) != (0, 0, 0)]
    for k in vox:
        if k in seen:
            continue
        stack = [k]
        seen.add(k)
        idx = []
        while stack:
            q = stack.pop()
            idx.extend(vox[q])
            for o in offs:
                nb = (q[0] + o[0], q[1] + o[1], q[2] + o[2])
                if nb in vox and nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
        if len(idx) >= min_pts:
            clusters.append(np.array(idx))
    clusters.sort(key=len, reverse=True)
    return clusters


def dlt_fit(X, uv):
    """Fit 3x4 projection matrix from world points X (N,3) and pixels uv (N,2). Returns P, rms px."""
    X = np.asarray(X, float)
    uv = np.asarray(uv, float)
    if len(X) < 12:
        return None, None
    mx = X.mean(0)
    sx = np.sqrt(((X - mx) ** 2).sum(1).mean()) / math.sqrt(3) + 1e-9
    mu = uv.mean(0)
    su = np.sqrt(((uv - mu) ** 2).sum(1).mean()) / math.sqrt(2) + 1e-9
    T3 = np.diag([1 / sx] * 3 + [1.0])
    T3[:3, 3] = -mx / sx
    T2 = np.diag([1 / su] * 2 + [1.0])
    T2[:2, 2] = -mu / su
    Xh = np.c_[X, np.ones(len(X))] @ T3.T
    uh = np.c_[uv, np.ones(len(uv))] @ T2.T
    A = []
    for (x, u) in zip(Xh, uh):
        A.append(np.r_[np.zeros(4), -u[2] * x, u[1] * x])
        A.append(np.r_[u[2] * x, np.zeros(4), -u[0] * x])
    A = np.array(A)
    _, _, vt = np.linalg.svd(A)
    Pn = vt[-1].reshape(3, 4)
    P = np.linalg.inv(T2) @ Pn @ T3
    pr = project(P, X)
    rms = float(np.sqrt(((pr - uv) ** 2).sum(1).mean()))
    return P, rms


def project(P, X):
    X = np.atleast_2d(np.asarray(X, float))
    h = np.c_[X, np.ones(len(X))] @ P.T
    return h[:, :2] / h[:, 2:3]

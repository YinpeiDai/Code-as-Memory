import numpy as np

def backproject(dep_m, K, E):
    """dep_m: HxW depth in metres along optical axis; E: 3x4 world->camera."""
    H, W = dep_m.shape
    v, u = np.mgrid[0:H, 0:W]
    z = dep_m.astype(float)
    x = (u - K[0, 2]) * z / K[0, 0]
    y = (v - K[1, 2]) * z / K[1, 1]
    Pc = np.stack([x, y, z], -1)
    R = E[:, :3]; t = E[:, 3]
    return (Pc - t) @ R


def fit_circle3(p):
    (x1, y1), (x2, y2), (x3, y3) = p
    A = np.array([[x2 - x1, y2 - y1], [x3 - x1, y3 - y1]]) * 2
    b = np.array([x2**2 - x1**2 + y2**2 - y1**2, x3**2 - x1**2 + y3**2 - y1**2])
    if abs(np.linalg.det(A)) < 1e-9:
        return None
    c = np.linalg.solve(A, b)
    return c, np.hypot(*(p[0] - c))


def fit_circle_ls(pts):
    x, y = pts[:, 0], pts[:, 1]
    A = np.stack([2 * x, 2 * y, np.ones_like(x)], 1)
    b = x**2 + y**2
    s, *_ = np.linalg.lstsq(A, b, rcond=None)
    c = s[:2]; r = np.sqrt(max(s[2] + c @ c, 1e-9))
    return c, r


def find_pan(P, table_z=0.430, region=((-0.25, 0.25), (-0.10, 0.40)), rmin=0.07, rmax=0.12,
             iters=600, tol=0.006, seed=0, exclude=()):
    """RANSAC circle on rim points of the pan in world xy. Returns (center_xy, r, n_inliers)."""
    Q = P.reshape(-1, 3)
    m = ((Q[:, 2] > table_z + 0.005) & (Q[:, 2] < table_z + 0.055) &
         (Q[:, 0] > region[0][0]) & (Q[:, 0] < region[0][1]) &
         (Q[:, 1] > region[1][0]) & (Q[:, 1] < region[1][1]))
    for (ex, ey, er) in exclude:
        m &= np.hypot(Q[:, 0] - ex, Q[:, 1] - ey) > er
    pts = Q[m][:, :2]
    if len(pts) < 20:
        return None
    rng = np.random.default_rng(seed)
    best = (0, None, None)
    for _ in range(iters):
        idx = rng.choice(len(pts), 3, replace=False)
        f = fit_circle3(pts[idx])
        if f is None:
            continue
        c, r = f
        if not (rmin < r < rmax):
            continue
        inl = np.abs(np.hypot(*(pts - c).T) - r) < tol
        n = int(inl.sum())
        if n > best[0]:
            best = (n, c, r, inl)
    if best[1] is None:
        return None
    n, c, r, inl = best
    c, r = fit_circle_ls(pts[inl])
    inl = np.abs(np.hypot(*(pts - c).T) - r) < tol
    c, r = fit_circle_ls(pts[inl])
    return c, r, int(inl.sum())

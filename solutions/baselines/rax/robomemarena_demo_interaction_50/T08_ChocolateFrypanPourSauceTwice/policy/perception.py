import numpy as np

def backproject(depth_m, K, E):
    """depth in metres (256x256), K 3x3, E world->cam OpenCV 3x4 -> world points HxWx3"""
    H, W = depth_m.shape
    v, u = np.mgrid[0:H, 0:W]
    d = depth_m
    x = (u - K[0, 2]) * d / K[0, 0]
    y = (v - K[1, 2]) * d / K[1, 1]
    pc = np.stack([x, y, d], -1).reshape(-1, 3)
    R = E[:, :3]; t = E[:, 3]
    return ((pc - t) @ R).reshape(H, W, 3)

def extrinsic_from_pose(pos, quat_wxyz):
    """OpenGL camera pose (cam->world) -> OpenCV world->cam 3x4"""
    w, x, y, z = quat_wxyz
    Rgl = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                    [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                    [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
    Rcv = Rgl @ np.diag([1, -1, -1])  # cam(cv)->world
    Rwc = Rcv.T
    t = -Rwc @ np.asarray(pos)
    return np.concatenate([Rwc, t[:, None]], 1)

def _components(mask):
    from scipy import ndimage
    lab, n = ndimage.label(mask)
    return lab, n

def pan_points(rgb, P):
    rgb = rgb.astype(int); mx = rgb.max(-1); mn = rgb.min(-1)
    m = (mx < 80) & ((mx - mn) < 25) & (P[..., 2] > 0.425) & (P[..., 2] < 0.5) & \
        (P[..., 1] > -0.1) & (P[..., 1] < 0.45) & (np.abs(P[..., 0]) < 0.3)
    lab, n = _components(m)
    if n == 0:
        return None, m
    sizes = np.bincount(lab.ravel())[1:]
    k = 1 + int(np.argmax(sizes))
    return P[lab == k], (lab == k)

def fit_circle_ransac(xy, rmin=0.035, rmax=0.09, iters=400, tol=0.006, seed=0):
    rng = np.random.default_rng(seed)
    best = None; bestn = -1
    n = len(xy)
    if n < 10:
        return None
    for _ in range(iters):
        i = rng.choice(n, 3, replace=False)
        p = xy[i]
        A = np.c_[2*(p[1]-p[0]), 2*(p[2]-p[0])].T
        b = np.array([p[1]@p[1]-p[0]@p[0], p[2]@p[2]-p[0]@p[0]])
        if abs(np.linalg.det(A)) < 1e-9:
            continue
        c = np.linalg.solve(A, b); r = np.linalg.norm(p[0]-c)
        if not (rmin < r < rmax):
            continue
        inl = np.abs(np.linalg.norm(xy-c, axis=1) - r) < tol
        if inl.sum() > bestn:
            bestn = inl.sum(); best = (c, r, inl)
    if best is None:
        return None
    c, r, inl = best
    # refine with algebraic fit on inliers
    q = xy[inl]
    A = np.c_[2*q, np.ones(len(q))]; b = (q**2).sum(1)
    sol = np.linalg.lstsq(A, b, rcond=None)[0]
    c = sol[:2]; r = np.sqrt(sol[2] + c@c)
    return c, r, int(inl.sum()), n

def locate_pan(rgb, P):
    pts, m = pan_points(rgb, P)
    if pts is None:
        return None
    rim = pts[pts[:, 2] > 0.44]
    res = fit_circle_ransac(rim[:, :2])
    return res

def object_blobs(P, zmin=0.437, ylo=-0.45, yhi=-0.03, xabs=0.3, min_px=8):
    """Above-table blobs on the left (y<0) half: returns list of dicts sorted by x."""
    from scipy import ndimage
    m = (P[..., 2] > zmin) & (P[..., 2] < 0.62) & (P[..., 1] > ylo) & (P[..., 1] < yhi) & (np.abs(P[..., 0]) < xabs)
    lab, n = ndimage.label(m)
    out = []
    for k in range(1, n + 1):
        pts = P[lab == k]
        if len(pts) < min_px:
            continue
        out.append(dict(n=len(pts), xy=np.median(pts[:, :2], 0), ztop=float(np.percentile(pts[:, 2], 95)),
                        lo=pts.min(0), hi=pts.max(0)))
    return out

def wrist_top_blob(w, zlo=0.442, zhi=0.47, center=None, radius=0.08):
    """Back-project wrist depth; return points of an object top between zlo..zhi near center."""
    P = backproject(w['depth'], w['K'], extrinsic_from_pose(*w['pose']))
    m = (P[..., 2] > zlo) & (P[..., 2] < zhi)
    m[205:] = False  # gripper fingers region
    if center is not None:
        m &= np.linalg.norm(P[..., :2] - np.asarray(center)[None, None], axis=-1) < radius
    pts = P[m]
    if len(pts) < 20:
        return None
    xy = pts[:, :2]; c = xy.mean(0)
    cov = np.cov((xy - c).T); ev, evec = np.linalg.eigh(cov)
    major = evec[:, 1]; yaw = float(np.arctan2(major[1], major[0]))
    lo = np.percentile(xy, 2, 0); hi = np.percentile(xy, 98, 0)
    return dict(n=len(pts), center=(lo + hi) / 2, mean=c, yaw=yaw, lo=lo, hi=hi, ztop=float(np.percentile(pts[:, 2], 90)))

def pan_content_count(rgb, P, pan_c, r=0.075):
    """number of colourful above-floor pixels inside the pan circle (chocolate in pan)."""
    rgbi = rgb.astype(int); sat = rgbi.max(-1) - rgbi.min(-1)
    d = np.linalg.norm(P[..., :2] - np.asarray(pan_c)[None, None], axis=-1)
    m = (d < r) & (sat > 45) & (P[..., 2] > 0.435) & (P[..., 2] < 0.52)
    return int(m.sum())

def pan_raised_count(P, pan_c, r=0.065, zlo=0.445, zhi=0.49):
    d = np.linalg.norm(P[..., :2] - np.asarray(pan_c)[None, None], axis=-1)
    m = (d < r) & (P[..., 2] > zlo) & (P[..., 2] < zhi)
    return int(m.sum())

def find_box(P, zlo=0.445, zhi=0.47, exclude=(), xlim=(-0.35, 0.33), ylim=(-0.42, 0.40), rects=()):
    """find chocolate-like low box blobs on the table (top ~0.453). exclude: list of (xy, radius)."""
    from scipy import ndimage
    m = (P[..., 2] > zlo) & (P[..., 2] < zhi) & (P[..., 0] > xlim[0]) & (P[..., 0] < xlim[1]) & \
        (P[..., 1] > ylim[0]) & (P[..., 1] < ylim[1])
    for c, r in exclude:
        m &= np.linalg.norm(P[..., :2] - np.asarray(c)[None, None], axis=-1) > r
    for (x0, x1, y0, y1) in rects:
        m &= ~((P[..., 0] > x0) & (P[..., 0] < x1) & (P[..., 1] > y0) & (P[..., 1] < y1))
    lab, n = ndimage.label(m)
    out = []
    for k in range(1, n + 1):
        pts = P[lab == k]
        if len(pts) < 6:
            continue
        lo = pts.min(0); hi = pts.max(0)
        out.append(dict(n=len(pts), center=(lo[:2] + hi[:2]) / 2, lo=lo, hi=hi, ztop=float(np.percentile(pts[:, 2], 90))))
    out.sort(key=lambda b: -b['n'])
    return out

"""Perception helpers for VideoPlaceButton (no imports; np and math are supplied)."""

TABLE_Z = 0.0
TARGET_TOP_Z = 0.002
CUBE_CENTER_Z = 0.02
CLUSTER_R = 0.055


def _cam(frame):
    """Return (K, E) of the front camera, or (None, None)."""
    K = getattr(frame, 'front_K', None)
    E = getattr(frame, 'front_extrinsic', None)
    if K is None or E is None:
        return None, None
    return np.asarray(K, float), np.asarray(E, float)


def _pix_to_world(frame, us, vs, plane_z, K=None, E=None):
    """Back-project pixels to world using depth when valid, else intersect with z=plane_z."""
    if K is None or E is None:
        K, E = _cam(frame)
    if K is None or E is None:
        raise ValueError('no front-camera calibration')
    R = E[:, :3]
    t = E[:, 3]
    us = np.asarray(us, float)
    vs = np.asarray(vs, float)
    rays = np.stack([(us + 0.5 - K[0, 2]) / K[0, 0], (vs + 0.5 - K[1, 2]) / K[1, 1], np.ones_like(us)], 0)
    cc = -R.T @ t
    dirs = R.T @ rays
    s = (plane_z - cc[2]) / dirs[2]
    pts = (cc[:, None] + dirs * s[None, :]).T
    depth = getattr(frame, 'front_depth', None)
    if depth is not None:
        d = np.asarray(depth)[vs.astype(int), us.astype(int)].astype(float) / 1000.0
        ok = d > 0
        if ok.any():
            cam = rays[:, ok] * d[ok][None, :]
            w = (R.T @ (cam - t[:, None])).T
            pts[ok] = w
    return pts


def _proj(K, E, p):
    c = E[:, :3] @ np.asarray(p, float) + E[:, 3]
    u = K @ c
    return u[:2] / u[2]


def _cube_mask(rgb, color):
    im = np.asarray(rgb).astype(np.int16)
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    if color == 'red':
        return (r > 120) & (g < 60) & (b < 60)
    if color == 'green':
        return (g > 120) & (r < 80) & (b < 80)
    return (b > 120) & (r < 60) & (g < 60)


def _cluster(pts, radius=CLUSTER_R, min_n=6):
    """Greedy mean-shift-like clustering of Nx2 points; returns list of (center, count)."""
    pts = np.asarray(pts, float)
    left = np.ones(len(pts), bool)
    out = []
    while left.any():
        i = int(np.flatnonzero(left)[0])
        c = pts[i]
        for _ in range(6):
            m = left & (np.sum((pts - c) ** 2, 1) < radius ** 2)
            if not m.any():
                break
            c = pts[m].mean(0)
        m = left & (np.sum((pts - c) ** 2, 1) < radius ** 2)
        m[i] = True
        left &= ~m
        if m.sum() >= min_n:
            out.append((c, int(m.sum())))
    return out


def _above_table(pts):
    """Drop colour pixels lying at table/target height (a ring of a cube-like colour);
    cube faces reach 0.04 m. Plane-intersected points (no depth) sit at 0.02 and pass."""
    keep = pts[:, 2] > 0.012
    if keep.sum() < 4:
        return pts
    return pts[keep]


def _detect_cube(frame, color, calib=None):
    """World [x, y, z, n_pixels] of the largest blob of the cube colour (top-face centroid), or None."""
    mask = _cube_mask(frame.front_rgb, color)
    vs, us = np.nonzero(mask)
    if len(us) < 4:
        return None
    K, E = calib if calib is not None else (None, None)
    pts = _pix_to_world(frame, us, vs, CUBE_CENTER_Z, K, E)
    pts = _above_table(pts)
    if len(pts) < 4:
        return None
    cl = _cluster(pts[:, :2], 0.03, 4)
    if not cl:
        return None
    c, n = max(cl, key=lambda a: a[1])
    m = np.sum((pts[:, :2] - c) ** 2, 1) < 0.03 ** 2
    p = pts[m]
    top = p[p[:, 2] > p[:, 2].max() - 0.003]
    if len(top) >= 3:
        c = top[:, :2].mean(0)
        z = float(np.median(top[:, 2]))
    else:
        z = float(np.median(p[:, 2]))
    return [float(c[0]), float(c[1]), z, int(n)]


def _square_yaw(xy):
    """Yaw (mod pi/2, in [-pi/4, pi/4)) of a square from its top-face points, by min bounding-box area."""
    xy = np.asarray(xy, float)
    if len(xy) < 6:
        return 0.0
    xy = xy - xy.mean(0)
    best, ba = 0.0, 1e9
    for k in range(90):
        a = -math.pi / 4 + k * math.pi / 180
        c, s = math.cos(a), math.sin(a)
        u = xy[:, 0] * c + xy[:, 1] * s
        v = -xy[:, 0] * s + xy[:, 1] * c
        area = (u.max() - u.min()) * (v.max() - v.min())
        if area < ba:
            ba, best = area, a
    return best


def _cube_top_points(frame, color):
    """World points on the top face of the cube colour blob (largest blob), or None."""
    mask = _cube_mask(frame.front_rgb, color)
    vs, us = np.nonzero(mask)
    if len(us) < 4:
        return None
    pts = _above_table(_pix_to_world(frame, us, vs, CUBE_CENTER_Z))
    if len(pts) < 4:
        return None
    cl = _cluster(pts[:, :2], 0.03, 4)
    if not cl:
        return None
    c, n = max(cl, key=lambda a: a[1])
    p = pts[np.sum((pts[:, :2] - c) ** 2, 1) < 0.03 ** 2]
    return p[p[:, 2] > p[:, 2].max() - 0.003]



RING_IN = 0.025
RING_OUT = 0.043

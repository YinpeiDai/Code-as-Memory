"""Perception helpers for VideoPlaceOrder (targets, cubes, geometry). Private helpers only."""

TARGET_Z = 0.009          # height of the flat target discs' top surface (m), measured from depth
TABLE_X = (-0.45, 0.32)   # table region (world x) where targets may appear, incl. swap excursions
TABLE_Y = (-0.50, 0.50)


def _calib(frame, fallback=None):
    K = getattr(frame, "front_K", None)
    E = getattr(frame, "front_extrinsic", None)
    if K is None or E is None:
        return fallback
    return (np.asarray(K, float), np.asarray(E, float))


def _plane_xy(vs, us, K, E, z0):
    """World XY where pixel rays (rows vs, cols us) cross the plane z = z0."""
    R = E[:, :3]
    t = E[:, 3]
    C = -R.T @ t
    dc = np.stack([(us - K[0, 2]) / K[0, 0], (vs - K[1, 2]) / K[1, 1], np.ones(len(us))], 1)
    dw = dc @ R
    dz = np.where(np.abs(dw[:, 2]) < 1e-9, -1e-9, dw[:, 2])
    s = (z0 - C[2]) / dz
    p = C[None, :] + s[:, None] * dw
    return p[:, :2], s > 0


def _world_pts(depth, vs, us, K, E):
    """World XYZ of pixels from optical-axis depth (mm)."""
    z = depth[vs, us].astype(float) / 1000.0
    pc = np.stack([(us - K[0, 2]) * z / K[0, 0], (vs - K[1, 2]) * z / K[1, 1], z], 1)
    return (pc - E[:, 3]) @ E[:, :3]


def _debias(xy, E, amount=0.004):
    """Front-camera estimates sat ~4 mm toward the camera relative to expert TCP positions in all demos
    (targets and cubes); shift by `amount` along the camera's horizontal viewing direction."""
    f = np.asarray(E, float)[2, :3]
    h = np.array([f[0], f[1]])
    n = float(np.linalg.norm(h))
    if n < 1e-6:
        return np.asarray(xy, float)
    return np.asarray(xy, float) + amount * h / n


def _depth_of(frame):
    """Front depth (mm) as a 2-D array aligned with front_rgb, or None."""
    d = getattr(frame, "front_depth", None)
    if d is None:
        return None
    d = np.asarray(d)
    if d.ndim == 3:
        d = d[..., 0]
    rgb = getattr(frame, "front_rgb", None)
    if rgb is None or d.shape[:2] != np.asarray(rgb).shape[:2]:
        return None
    return d


def _rgb_int(frame):
    rgb = np.asarray(frame.front_rgb)
    return rgb[..., 0].astype(np.int32), rgb[..., 1].astype(np.int32), rgb[..., 2].astype(np.int32)


def _purple_mask(frame):
    """Target discs: purple / lilac rings. Table is orange (b < g), robot grey, cubes saturated RGB."""
    r, g, b = _rgb_int(frame)
    return ((b - g) > 30) & ((r - g) > 10)


def _cube_mask(frame, color):
    """Cube faces are saturated primaries (other channels < ~10 in all demos, incl. tinted lighting)."""
    r, g, b = _rgb_int(frame)
    if color == "red":
        return (r > 90) & (g < 50) & (b < 50)
    if color == "green":
        return (g > 90) & (r < 50) & (b < 50)
    return (b > 90) & (r < 50) & (g < 50)


def _label(mask):
    """Connected components (8-neighbour) of a boolean image by min-label propagation; 0 = background."""
    H, W = mask.shape
    big = H * W + 10
    idx = np.arange(1, H * W + 1).reshape(H, W)
    lab = np.where(mask, idx, big)
    for _ in range(400):
        P = np.pad(lab, 1, mode="constant", constant_values=big)
        m = lab
        for dy in (0, 1, 2):
            for dx in (0, 1, 2):
                m = np.minimum(m, P[dy:dy + H, dx:dx + W])
        m = np.where(mask, m, big)
        # pointer jumping: follow labels to their root pixel's label
        flat = m.reshape(-1)
        mm = np.where(mask, flat[np.clip(m - 1, 0, H * W - 1)].reshape(H, W), big)
        mm = np.minimum(m, mm)
        if np.array_equal(mm, lab):
            break
        lab = mm
    return np.where(mask, lab, 0)


def _dilate(mask, r=1):
    H, W = mask.shape
    P = np.pad(mask, r, mode="constant", constant_values=False)
    out = np.zeros_like(mask)
    for dy in range(2 * r + 1):
        for dx in range(2 * r + 1):
            out = out | P[dy:dy + H, dx:dx + W]
    return out


def _blobs(mask, min_pix):
    """List of (rows, cols) pixel index arrays per connected blob of `mask` (after 1-px dilation)."""
    vs, us = np.nonzero(mask)
    if len(vs) < min_pix:
        return []
    v0, v1 = max(0, int(vs.min()) - 2), int(vs.max()) + 3
    u0, u1 = max(0, int(us.min()) - 2), int(us.max()) + 3
    sub = mask[v0:v1, u0:u1]
    lab = _label(_dilate(sub, 1))
    lv = lab[sub]
    sv, su = vs - v0, us - u0
    out = []
    if len(lv) == 0:
        return out
    order = np.argsort(lv, kind="stable")
    lv_s = lv[order]
    cuts = np.flatnonzero(np.diff(lv_s)) + 1
    for grp in np.split(order, cuts):
        if len(grp) >= min_pix:
            out.append((sv[grp] + v0, su[grp] + u0))
    return out


def _target_dets(frame, calib, min_pix=12):
    """Purple target blobs on the table plane: list of [x, y, n_pixels] (world metres)."""
    if calib is None:
        return []
    K, E = calib
    mask = _purple_mask(frame)
    d = _depth_of(frame)
    if d is not None:
        vs, us = np.nonzero(mask)
        if len(vs):
            ok = d[vs, us] > 0
            pw = _world_pts(d, vs, us, K, E)
            good = ok & (pw[:, 2] < 0.022) & (pw[:, 2] > -0.015)
            mask = np.zeros_like(mask)
            mask[vs[good], us[good]] = True
    out = []
    for (bv, bu) in _blobs(mask, min_pix):
        xy, ok = _plane_xy(bv.astype(float), bu.astype(float), K, E, TARGET_Z)
        xy = xy[ok]
        if len(xy) < min_pix:
            continue
        c = xy.mean(0)
        if TABLE_X[0] < c[0] < TABLE_X[1] and TABLE_Y[0] < c[1] < TABLE_Y[1]:
            out.append([float(c[0]), float(c[1]), int(len(xy))])
    return out


def _cube_xyz(frame, color, calib, near=None, radius=0.06):
    """Goal-cube estimate [x, y, z_centre, yaw, n] from the front camera (depth when present), or None.
    `near` restricts the search to pixels whose table-plane XY is within `radius` of a point."""
    if calib is None:
        return None
    K, E = calib
    mask = _cube_mask(frame, color)
    vs, us = np.nonzero(mask)
    if len(vs) < 8:
        return None
    d = _depth_of(frame)
    if d is not None:
        ok = d[vs, us] > 0
        vs, us = vs[ok], us[ok]
        if len(vs) < 8:
            return None
        pts = _world_pts(d, vs, us, K, E)
        pts = pts[pts[:, 2] > 0.012]          # cube faces only (table / target pixels lie below 0.01)
        if len(pts) < 8:
            return None
        if near is not None:
            sel = np.sum((pts[:, :2] - np.asarray(near[:2], float)) ** 2, 1) < radius ** 2
            pts = pts[sel]
            if len(pts) < 8:
                return None
        c = np.median(pts[:, :2], 0)
        pts = pts[np.sum((pts[:, :2] - c) ** 2, 1) < 0.035 ** 2]
        if len(pts) < 8:
            return None
        zmax = float(np.percentile(pts[:, 2], 95))
        top = pts[pts[:, 2] > zmax - 0.006]
        if len(top) < 4:
            top = pts
        yaw = _square_yaw(top[:, :2])
        xy = top[:, :2].mean(0)
        if yaw is not None:
            # centre of the minimal oriented bounding box of the top face (less biased than the mean)
            ca, sa = math.cos(yaw), math.sin(yaw)
            u = top[:, 0] * ca + top[:, 1] * sa
            v = -top[:, 0] * sa + top[:, 1] * ca
            cu, cv = (u.max() + u.min()) / 2, (v.max() + v.min()) / 2
            xy = np.array([cu * ca - cv * sa, cu * sa + cv * ca])
        xy = _debias(xy, E)
        return [float(xy[0]), float(xy[1]), zmax - 0.02, yaw, int(len(pts))]
    xy, ok = _plane_xy(vs.astype(float), us.astype(float), K, E, 0.04)
    xy = xy[ok]
    if near is not None and len(xy):
        xy = xy[np.sum((xy - np.asarray(near[:2], float)) ** 2, 1) < radius ** 2]
    if len(xy) < 8:
        return None
    c = np.median(xy, 0)
    return [float(c[0]), float(c[1]), 0.02, None, int(len(xy))]


def _square_yaw(xy):
    """Yaw (mod pi/2, in [-pi/4, pi/4)) of a square from its top-face points: minimal bounding-box area."""
    if len(xy) < 6:
        return None
    p = xy - xy.mean(0)
    best, by = None, 0.0
    for k in range(45):
        a = (k * 2.0 - 45.0) * math.pi / 180.0
        ca, sa = math.cos(a), math.sin(a)
        u = p[:, 0] * ca + p[:, 1] * sa
        v = -p[:, 0] * sa + p[:, 1] * ca
        area = (u.max() - u.min()) * (v.max() - v.min())
        if best is None or area < best:
            best, by = area, a
    return float(by)

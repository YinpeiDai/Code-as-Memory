"""Perception helpers for PickHighlight (RoboMME-Plus): colour-agnostic RGB-D cube detection,
temporal white-highlight detection and button detection."""

CUBE_MIN_PIX = 10
RING_R_IN = 0.022
RING_R_OUT = 0.045
HL_MIN = 25            # white ring pixels (above per-cube baseline) that mark a highlight
MERGE_R = 0.035        # metres; same cube across cameras / frames


def _backproject(depth, K, E):
    """Return HxWx3 world points (nan where depth unknown)."""
    H, W = depth.shape
    z = depth.astype(np.float64) / 1000.0
    v, u = np.mgrid[0:H, 0:W].astype(np.float64)
    x = (u - K[0][2]) / K[0][0] * z
    y = (v - K[1][2]) / K[1][1] * z
    pc = np.stack([x, y, z], -1)
    R = np.asarray(E, dtype=np.float64)[:, :3]
    t = np.asarray(E, dtype=np.float64)[:, 3]
    pw = (pc - t) @ R
    pw[z <= 0] = np.nan
    return pw


def _label(mask, max_iter=400, pw=None, link=0.012):
    """4-connected component labels (0 = background) by min-propagation.
    With world points pw, neighbours join only when their 3-D distance is below `link`
    (splits cubes that overlap in the image but are apart in depth)."""
    H, W = mask.shape
    big = H * W + 10
    if pw is None:
        okv = np.ones((H - 1, W), dtype=bool)
        okh = np.ones((H, W - 1), dtype=bool)
    else:
        p = np.where(np.isfinite(pw), pw, 1e3)
        okv = np.linalg.norm(p[1:, :] - p[:-1, :], axis=-1) < link
        okh = np.linalg.norm(p[:, 1:] - p[:, :-1], axis=-1) < link
    lab = np.where(mask, np.arange(1, H * W + 1).reshape(H, W), big).astype(np.int64)
    for _ in range(max_iter):
        old = lab
        m = lab.copy()
        m[1:, :] = np.where(okv, np.minimum(m[1:, :], lab[:-1, :]), m[1:, :])
        m[:-1, :] = np.where(okv, np.minimum(m[:-1, :], lab[1:, :]), m[:-1, :])
        m[:, 1:] = np.where(okh, np.minimum(m[:, 1:], lab[:, :-1]), m[:, 1:])
        m[:, :-1] = np.where(okh, np.minimum(m[:, :-1], lab[:, 1:]), m[:, :-1])
        lab = np.where(mask, m, big)
        if np.array_equal(lab, old):
            break
    lab[~mask] = 0
    return lab


def _cam(f, cam):
    """(rgb, depth, K, E) of camera 'front' or 'wrist' for a frame, or None."""
    d = getattr(f, cam + '_depth', None)
    if d is None:
        return None
    return (getattr(f, cam + '_rgb'), d, np.asarray(getattr(f, cam + '_K'), dtype=float),
            np.asarray(getattr(f, cam + '_extrinsic'), dtype=float))


def _white_mask(rgb):
    im = rgb.astype(np.int32)
    return (im.min(-1) > 190) & ((im.max(-1) - im.min(-1)) < 40)


def _yaw_of(points_xy):
    """Edge angle of a square footprint, in [-pi/4, pi/4), via min bounding box."""
    p = points_xy - points_xy.mean(0)
    best, best_a = None, 0.0
    for k in range(0, 90, 2):
        a = k * math.pi / 180.0
        c, s = math.cos(a), math.sin(a)
        x = p[:, 0] * c + p[:, 1] * s
        y = -p[:, 0] * s + p[:, 1] * c
        area = (np.percentile(x, 97) - np.percentile(x, 3)) * (np.percentile(y, 97) - np.percentile(y, 3))
        if best is None or area < best:
            best, best_a = area, a
    if best_a >= math.pi / 4:
        best_a -= math.pi / 2
    return best_a


def _cube_mask(rgb, pw):
    """Coloured (saturated) pixels 2-7 cm above the table: cube bodies, any hue."""
    im = rgb.astype(np.int32)
    sat = im.max(-1) - im.min(-1)
    z = pw[..., 2]
    valid = np.isfinite(z)
    zz = np.where(valid, z, -1.0)
    return valid & (zz > 0.02) & (zz < 0.07) & (sat > 30)


def _detect_cubes(rgb, depth, K, E, want_yaw=True):
    """List of cube dicts: xyz (top centre), yaw, npix, mean colour. Colour agnostic."""
    pw = _backproject(depth, K, E)
    m = _cube_mask(rgb, pw)
    cubes = []
    if m.sum() < CUBE_MIN_PIX:
        return cubes
    rows = np.where(m.any(1))[0]
    cols = np.where(m.any(0))[0]
    r0, r1 = int(rows[0]), int(rows[-1]) + 1
    c0, c1 = int(cols[0]), int(cols[-1]) + 1
    m = m[r0:r1, c0:c1]
    pw = pw[r0:r1, c0:c1]
    rgb = rgb[r0:r1, c0:c1]
    lab = _label(m, pw=pw)
    ids, counts = np.unique(lab[lab > 0], return_counts=True)
    im = rgb.astype(np.float64)
    for i, n in zip(ids, counts):
        if n < CUBE_MIN_PIX:
            continue
        sel = lab == i
        pts = pw[sel]
        ext = max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1]))
        if ext > 0.12:
            continue
        ztop = np.percentile(pts[:, 2], 90)
        top = pts[pts[:, 2] > ztop - 0.008]
        if len(top) < 5:
            top = pts
        c = np.median(top[:, :2], 0)
        yaw = _yaw_of(top[:, :2]) if (want_yaw and len(top) >= 8) else 0.0
        col = im[sel].mean(0)
        cubes.append({'xyz': [float(c[0]), float(c[1]), float(ztop)], 'yaw': float(yaw),
                      'npix': int(n), 'ext': float(ext), 'rgb': [float(v) for v in col]})
    return cubes


def _ring_counts(rgb, depth, K, E, centres):
    """White pixels 0.5-3 cm above the table in an annulus around each world (x, y) centre."""
    pw = _backproject(depth, K, E)
    z = pw[..., 2]
    zz = np.where(np.isfinite(z), z, -1.0)
    w = _white_mask(rgb) & (zz > 0.005) & (zz < 0.03)
    wxy = pw[w][:, :2]
    out = []
    for c in centres:
        if len(wxy) == 0:
            out.append(0)
            continue
        d = np.hypot(wxy[:, 0] - c[0], wxy[:, 1] - c[1])
        out.append(int(((d > RING_R_IN) & (d < RING_R_OUT)).sum()))
    return out


def _detect_button(rgb, depth, K, E):
    """Button: grey disc inside a white square base. Returns world xyz of grey disc centre or None."""
    pw = _backproject(depth, K, E)
    im = rgb.astype(np.int32)
    grey = (im.max(-1) - im.min(-1) < 20) & (im.min(-1) > 110) & (im.max(-1) < 200)
    z = pw[..., 2]
    valid = np.isfinite(z)
    zz = np.where(valid, z, -1.0)
    xx = np.where(valid, pw[..., 0], 9.0)
    yy = np.where(valid, pw[..., 1], 9.0)
    m = grey & valid & (zz > 0.0) & (zz < 0.08) & (np.hypot(xx, yy) < 0.6) & (xx < 0.25)
    if m.sum() < 5:
        return None
    lab = _label(m)
    ids, counts = np.unique(lab[lab > 0], return_counts=True)
    best = None
    for i, n in zip(ids, counts):
        pts = pw[lab == i]
        sx = np.ptp(pts[:, 0]); sy = np.ptp(pts[:, 1])
        if sx > 0.08 or sy > 0.08:
            continue
        if best is None or n > best[0]:
            best = (n, pts)
    if best is None:
        return None
    pts = best[1]
    c = np.median(pts, 0)
    return [float(c[0]), float(c[1]), float(np.percentile(pts[:, 2], 90))]

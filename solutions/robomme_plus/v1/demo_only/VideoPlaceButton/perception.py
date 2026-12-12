"""Perception helpers for VideoPlaceButton (no imports; np and math are supplied).

World frame: metres, table top at z = 0. The front camera is static; its
intrinsics/extrinsics come from each frame (front_K, front_extrinsic).
"""

TARGET_TOP_Z = 0.002     # target discs are thin; their top sits ~2 mm above the table
CUBE_CENTER_Z = 0.02
RING_R = 0.045           # outer radius of a target disc (measured: max point radius 0.044-0.048 m)
MEANSHIFT_R = 0.045      # flat mean-shift kernel radius (one disc)
SITE_OFF = 0.035         # a ring further than this from every site is "off-site" (moving)


def _cam(frame):
    """Return (K, E) of the front camera, or (None, None)."""
    K = getattr(frame, 'front_K', None)
    E = getattr(frame, 'front_extrinsic', None)
    if K is None or E is None:
        return None, None
    return np.asarray(K, float), np.asarray(E, float)


def _plane_points(us, vs, plane_z, K, E):
    """Intersect pixel rays with the world plane z = plane_z. Returns Nx3."""
    R = E[:, :3]
    t = E[:, 3]
    us = np.asarray(us, float)
    vs = np.asarray(vs, float)
    rays = np.stack([(us + 0.5 - K[0, 2]) / K[0, 0], (vs + 0.5 - K[1, 2]) / K[1, 1], np.ones_like(us)], 0)
    cc = -R.T @ t
    dirs = R.T @ rays
    s = (plane_z - cc[2]) / dirs[2]
    return (cc[:, None] + dirs * s[None, :]).T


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
    pts = _plane_points(us, vs, plane_z, K, E)
    depth = getattr(frame, 'front_depth', None)
    if depth is not None:
        d = np.asarray(depth)[vs.astype(int), us.astype(int)].astype(float) / 1000.0
        ok = d > 0
        if ok.any():
            cam = rays[:, ok] * d[ok][None, :]
            w = (R.T @ (cam - t[:, None])).T
            pts[ok] = w
    return pts


def _hsv(rgb):
    """Hue (deg), saturation and value (0..1) arrays of an RGB uint8 image."""
    im = np.asarray(rgb).astype(np.float32) / 255.0
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    mx = im.max(-1)
    mn = im.min(-1)
    d = mx - mn + 1e-6
    h = np.where(mx == r, ((g - b) / d) % 6.0, np.where(mx == g, (b - r) / d + 2.0, (r - g) / d + 4.0)) * 60.0
    s = d / (mx + 1e-6)
    return h, s, mx


def _target_mask(rgb):
    """Coloured parts of the target discs: pink (ep0, hue ~330) or purple (ep1/2, hue ~270).

    Wood (hue ~20), red (0), green (120) and blue (240) cubes are outside 250-350 deg."""
    h, s, v = _hsv(rgb)
    return (h > 250) & (h < 350) & (s > 0.25) & (v > 0.35)


def _white_mask(rgb):
    """Fallback: the white rings of the target discs (low saturation, bright)."""
    h, s, v = _hsv(rgb)
    return (s < 0.12) & (v > 0.85)


def _target_points(frame, calib=None, mode='color'):
    """World XY of target-disc pixels (plane intersection). calib=(K, E) overrides the frame's."""
    rgb = getattr(frame, 'front_rgb', None)
    if rgb is None:
        return np.zeros((0, 2))
    mask = _target_mask(rgb) if mode == 'color' else _white_mask(rgb)
    vs, us = np.nonzero(mask)
    if len(us) == 0:
        return np.zeros((0, 2))
    if calib is not None:
        K, E = calib
    else:
        K, E = _cam(frame)
    if K is None:
        return np.zeros((0, 2))
    pts = _plane_points(us, vs, TARGET_TOP_Z, K, E)
    if mode != 'color':
        # keep only pixels that really lie on the table plane (depth), excluding the robot and the button
        depth = getattr(frame, 'front_depth', None)
        if depth is not None:
            wp = _pix_to_world(frame, us, vs, TARGET_TOP_Z, K, E)
            # disc tops measure z ~ 8 mm in depth; button top ~ 15 mm, table 0, robot higher
            pts = wp[np.abs(wp[:, 2] - 0.008) < 0.0035]
    keep = (np.abs(pts[:, 0]) < 0.45) & (np.abs(pts[:, 1]) < 0.45)
    return pts[keep, :2]


def _detect_rings(pts, min_n=25, r=MEANSHIFT_R):
    """Target-disc centres from world XY points: flat-kernel mean-shift modes.

    Returns a list of (centre [x, y] array, support count)."""
    pts = np.asarray(pts, float).reshape(-1, 2)
    out = []
    if len(pts) == 0:
        return out
    left = np.ones(len(pts), bool)
    r2 = r * r
    while left.any():
        i = int(np.flatnonzero(left)[0])
        c = pts[i]
        for _ in range(15):
            m = ((pts - c) ** 2).sum(1) < r2
            c2 = pts[m].mean(0)
            if float(np.hypot(c2[0] - c[0], c2[1] - c[1])) < 1e-4:
                c = c2
                break
            c = c2
        m = ((pts - c) ** 2).sum(1) < r2
        left &= ~m
        left[i] = False
        n = int(m.sum())
        if n >= min_n:
            dup = False
            for k in range(len(out)):
                c0, n0 = out[k]
                if float(np.hypot(c0[0] - c[0], c0[1] - c[1])) < 0.03:
                    dup = True
                    if n > n0:
                        out[k] = (c, n)
            if not dup:
                out.append((c, n))
    return out


def _detect_targets(frame, calib=None, min_n=25):
    """List of target centres [x, y] (world metres) in one frame."""
    return [[float(c[0]), float(c[1])] for c, n in _detect_rings(_target_points(frame, calib), min_n)]


def _cube_mask(rgb, color):
    im = np.asarray(rgb).astype(np.int16)
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    if color == 'red':
        return (r > 120) & (g < 60) & (b < 60)
    if color == 'green':
        return (g > 120) & (r < 80) & (b < 80)
    return (b > 120) & (r < 60) & (g < 60)


def _cluster(pts, radius=0.03, min_n=4):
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


def _detect_cube(frame, color, calib=None):
    """World [x, y, z, n_pixels] of the largest blob of the cube colour (top-face centroid), or None."""
    rgb = getattr(frame, 'front_rgb', None)
    if rgb is None:
        return None
    mask = _cube_mask(rgb, color)
    vs, us = np.nonzero(mask)
    if len(us) < 4:
        return None
    K, E = calib if calib is not None else (None, None)
    pts = _pix_to_world(frame, us, vs, CUBE_CENTER_Z, K, E)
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
    rgb = getattr(frame, 'front_rgb', None)
    if rgb is None:
        return None
    mask = _cube_mask(rgb, color)
    vs, us = np.nonzero(mask)
    if len(us) < 4:
        return None
    pts = _pix_to_world(frame, us, vs, CUBE_CENTER_Z)
    cl = _cluster(pts[:, :2], 0.03, 4)
    if not cl:
        return None
    c, n = max(cl, key=lambda a: a[1])
    p = pts[np.sum((pts[:, :2] - c) ** 2, 1) < 0.03 ** 2]
    return p[p[:, 2] > p[:, 2].max() - 0.003]


def _held_color(frame):
    """Colour of the cube between the fingers from the wrist camera (bottom-centre region), or None."""
    rgb = getattr(frame, 'wrist_rgb', None)
    if rgb is None:
        return None
    im = np.asarray(rgb)
    H, W = im.shape[0], im.shape[1]
    roi = im[int(0.55 * H):, int(0.35 * W):int(0.95 * W)]
    best, bn = None, 0
    for c in ('red', 'green', 'blue'):
        n = int(_cube_mask(roi, c).sum())
        if n > bn:
            best, bn = c, n
    if bn < 0.05 * roi.shape[0] * roi.shape[1]:
        return None
    return best

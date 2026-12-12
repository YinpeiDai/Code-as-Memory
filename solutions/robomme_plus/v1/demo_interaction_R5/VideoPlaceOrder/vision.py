"""Perception helpers for VideoPlaceOrder (sandbox style: np, math only)."""

GX0, GX1, GY0, GY1, GCELL = -0.5, 0.3, -0.55, 0.55, 0.005
TARGET_Z = 0.008
ZMIN_T, ZMAX_T = 0.003, 0.0135   # measured target-ring top height ~0.009 m; button top 0.016, floor 0.001


def _purple(rgb):
    """Target-ring purple: brightness-normalised chroma (b > g and r > g), robust to lighting changes."""
    r = rgb[..., 0].astype(np.float32)
    g = rgb[..., 1].astype(np.float32)
    b = rgb[..., 2].astype(np.float32)
    mx = np.maximum(np.maximum(r, g), b) + 1e-3
    return ((b - g) / mx > 0.22) & ((r - g) / mx > 0.12) & (mx > 40)


def _cube_mask(rgb, color):
    r = rgb[..., 0].astype(np.float32)
    g = rgb[..., 1].astype(np.float32)
    b = rgb[..., 2].astype(np.float32)
    if color == "red":
        return (r > 40) & (g < 0.35 * r) & (b < 0.35 * r)
    if color == "green":
        return (g > 40) & (r < 0.6 * g) & (b < 0.6 * g)
    return (b > 40) & (r < 0.5 * b) & (g < 0.5 * b)


def _plane_points(vs, us, K, E, z0):
    R = E[:, :3]
    t = E[:, 3]
    C = -R.T @ t
    dc = np.stack([(us - K[0, 2]) / K[0, 0], (vs - K[1, 2]) / K[1, 1], np.ones(len(us))], 1)
    dw = dc @ R
    s = (z0 - C[2]) / np.where(np.abs(dw[:, 2]) < 1e-9, -1e-9, dw[:, 2])
    p = C[None, :] + s[:, None] * dw
    return p[:, :2], s > 0


def _calib(frame):
    K = getattr(frame, "front_K", None)
    E = getattr(frame, "front_extrinsic", None)
    if K is None or E is None:
        return None
    return (np.asarray(K, float), np.asarray(E, float))


def _purple_xy(frame, cal):
    """World XY (table plane) of target-coloured pixels lying near the table (depth-gated)."""
    K, E = cal
    rgb = np.asarray(frame.front_rgb)
    vs, us = np.nonzero(_purple(rgb))
    if len(vs) == 0:
        return np.zeros((0, 2))
    d = getattr(frame, "front_depth", None)
    if d is not None:
        d = np.asarray(d)
        z = d[vs, us].astype(float) / 1000.0
        pc = np.stack([(us - K[0, 2]) * z / K[0, 0], (vs - K[1, 2]) * z / K[1, 1], z], 1)
        pw = (pc - E[:, 3]) @ E[:, :3]
        keep = (z <= 0) | ((pw[:, 2] > ZMIN_T) & (pw[:, 2] < ZMAX_T))
        vs, us = vs[keep], us[keep]
    xy, ok = _plane_points(vs.astype(float), us.astype(float), K, E, TARGET_Z)
    xy = xy[ok]
    keep = (xy[:, 0] > GX0) & (xy[:, 0] < GX1) & (xy[:, 1] > GY0) & (xy[:, 1] < GY1)
    return xy[keep]


def _boxsum(H, r):
    c = np.cumsum(np.cumsum(np.pad(H, ((r + 1, r), (r + 1, r))), 0), 1)
    n = 2 * r + 1
    return c[n:, n:] - c[:-n, n:] - c[n:, :-n] + c[:-n, :-n]


def _blobs(xy, thr=15, box=6, nms=8, rad=0.042):
    """Target-sized blobs [x, y, n] from table-plane points (one peak per ring target)."""
    nx = int(round((GX1 - GX0) / GCELL))
    ny = int(round((GY1 - GY0) / GCELL))
    if len(xy) == 0:
        return []
    ix = np.clip(((xy[:, 0] - GX0) / GCELL).astype(int), 0, nx - 1)
    iy = np.clip(((xy[:, 1] - GY0) / GCELL).astype(int), 0, ny - 1)
    H = np.zeros((nx, ny))
    np.add.at(H, (ix, iy), 1)
    S = _boxsum(H, box)
    pad = np.pad(S, nms, constant_values=-1)
    mx = np.full_like(S, -1)
    for dx in range(-nms, nms + 1, 2):
        for dy in range(-nms, nms + 1, 2):
            mx = np.maximum(mx, pad[nms + dx:nms + dx + nx, nms + dy:nms + dy + ny])
    pk = np.argwhere((S >= mx) & (S >= thr))
    if len(pk) == 0:
        return []
    order = np.argsort(-S[pk[:, 0], pk[:, 1]])
    out = []
    for k in order:
        a, b = pk[k]
        c = np.array([GX0 + (a + 0.5) * GCELL, GY0 + (b + 0.5) * GCELL])
        for _ in range(3):
            sel = ((xy - c) ** 2).sum(1) < rad * rad
            if sel.sum() == 0:
                break
            c = xy[sel].mean(0)
        n = int((((xy - c) ** 2).sum(1) < rad * rad).sum())
        if all((c[0] - o[0]) ** 2 + (c[1] - o[1]) ** 2 > 0.04 ** 2 for o in out):
            out.append([float(c[0]), float(c[1]), n])
    return out


def _held_color(frame):
    """Colour of a cube held between the fingers, from the wrist camera (None if unknown)."""
    w = getattr(frame, "wrist_rgb", None)
    if w is None:
        return None, {}
    reg = np.asarray(w)[120:256, 60:200]
    cnt = {c: int(_cube_mask(reg, c).sum()) for c in ("red", "green", "blue")}
    best = max(cnt, key=lambda c: cnt[c])
    if cnt[best] < 800:
        return None, cnt
    return best, cnt
CUBE_HALF = 0.02
CUBE_BIAS = 0.007


def _square_yaw(xy):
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


def _cube_xyz(frame, color, cal, near=None):
    """Goal cube centre [x, y, z, yaw, n] from the front camera RGB-D, or None."""
    K, E = cal
    mask = _cube_mask(np.asarray(frame.front_rgb), color)
    if mask.sum() < 8:
        return None
    d = getattr(frame, "front_depth", None)
    if d is None:
        return None
    d = np.asarray(d)
    vs, us = np.nonzero(mask & (d > 0))
    if len(vs) < 8:
        return None
    z = d[vs, us].astype(float) / 1000.0
    pc = np.stack([(us - K[0, 2]) * z / K[0, 0], (vs - K[1, 2]) * z / K[1, 1], z], 1)
    pts = (pc - E[:, 3]) @ E[:, :3]
    pts = pts[(pts[:, 2] > 0.0) & (pts[:, 2] < 0.08)]
    if len(pts) < 8:
        return None
    c = np.median(pts[:, :2], 0) if near is None else np.asarray(near[:2], float)
    for _ in range(3):
        sel = np.sum((pts[:, :2] - c) ** 2, 1) < 0.035 ** 2
        if sel.sum() < 4:
            return None
        c = np.median(pts[sel, :2], 0)
    pts = pts[np.sum((pts[:, :2] - c) ** 2, 1) < 0.035 ** 2]
    top = pts[pts[:, 2] > pts[:, 2].max() - 0.006]
    if len(top) < 4:
        return None
    xy = top[:, :2].mean(0)
    yaw = _square_yaw(top[:, :2])
    cam = -E[:, :3].T @ E[:, 3]
    dv = cam[:2] - xy
    nv = float(np.linalg.norm(dv))
    if nv > 1e-6:
        xy = xy - CUBE_BIAS * dv / nv
    return [float(xy[0]), float(xy[1]), float(pts[:, 2].max()) - CUBE_HALF, yaw, int(len(pts))]

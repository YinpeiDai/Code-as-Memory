"""Agentview / wrist RGB-D perception for chocolate, cream and plates."""
import numpy as np

TABLE_Z = 0.43


def backproject(depth_m, K, R, t):
    """depth_m HxW (z-depth, metres). R,t world->camera (OpenCV). Returns HxWx3 world points."""
    H, W = depth_m.shape
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    xc = (u - K[0, 2]) / K[0, 0] * depth_m
    yc = (v - K[1, 2]) / K[1, 1] * depth_m
    P = np.stack([xc, yc, depth_m], -1) - t
    return P @ R  # (R^T p) for row vectors


def pose_from_gl(position, quat_wxyz):
    """Camera pose given in OpenGL convention (world frame) -> world->camera OpenCV R,t."""
    w, x, y, z = quat_wxyz
    Rwc = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                    [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                    [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    Rwc = Rwc @ np.diag([1, -1, -1])  # GL -> CV camera axes
    R = Rwc.T
    t = -R @ np.asarray(position)
    return R, t


def hsv(rgb):
    rgb = rgb.astype(np.float32) / 255.0
    mx = rgb.max(-1); mn = rgb.min(-1); d = mx - mn
    s = np.where(mx > 0, d / np.maximum(mx, 1e-6), 0)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    h = np.zeros_like(mx)
    m = d > 1e-6
    rm = m & (mx == r); gm = m & (mx == g) & ~rm; bm = m & ~rm & ~gm
    h[rm] = ((g - b)[rm] / d[rm]) % 6
    h[gm] = ((b - r)[gm] / d[gm]) + 2
    h[bm] = ((r - g)[bm] / d[bm]) + 4
    return h * 60, s, mx


def components(mask):
    """Simple 4-connected components; returns list of (N,2) arrays of (v,u)."""
    H, W = mask.shape
    lab = -np.ones((H, W), int)
    comps = []
    ys, xs = np.nonzero(mask)
    for y0, x0 in zip(ys, xs):
        if lab[y0, x0] >= 0:
            continue
        idx = len(comps); stack = [(y0, x0)]; lab[y0, x0] = idx; pts = []
        while stack:
            y, x = stack.pop(); pts.append((y, x))
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                yy, xx = y + dy, x + dx
                if 0 <= yy < H and 0 <= xx < W and mask[yy, xx] and lab[yy, xx] < 0:
                    lab[yy, xx] = idx; stack.append((yy, xx))
        comps.append(np.array(pts))
    return comps


def detect_scene(rgb, depth_m, K, R, t, table_region=((-0.25, 0.45), (-0.45, 0.45))):
    """Return dict with chocolate, cream, plates (world xyz) from one RGB-D view."""
    P = backproject(depth_m, K, R, t)
    h, s, v = hsv(rgb)
    (x0, x1), (y0, y1) = table_region
    inreg = (P[..., 0] > x0) & (P[..., 0] < x1) & (P[..., 1] > y0) & (P[..., 1] < y1) & (depth_m > 0)
    height = P[..., 2] - TABLE_Z
    out = {}
    # plates: white, low
    white = inreg & (s < 0.09) & (v > 0.6) & (height < 0.03) & (height > -0.01)
    plates = []
    for c in components(white):
        if len(c) < 6:
            continue
        pts = P[c[:, 0], c[:, 1]]
        plates.append({'xyz': pts.mean(0), 'n': len(c), 'pix': c.mean(0)[::-1]})
    out['plates'] = sorted(plates, key=lambda p: -p['n'])
    tall = inreg & (height > 0.02) & (height < 0.25)
    # chocolate: brown/dark red-orange
    choc = tall & (((h < 40) | (h > 340)) & (s > 0.35) & (v < 0.75) & (v > 0.12))
    # cream: blue
    cream = tall & (h > 190) & (h < 260) & (s > 0.2)
    for name, m in (('chocolate', choc), ('cream', cream)):
        cs = [c for c in components(m) if len(c) >= 3]
        if not cs:
            out[name] = None
            continue
        c = max(cs, key=len)
        pts = P[c[:, 0], c[:, 1]]
        top = np.percentile(pts[:, 2], 90)
        tp = pts[pts[:, 2] > top - 0.006]
        out[name] = {'xyz': pts.mean(0), 'top': pts[:, 2].max(), 'n': len(c), 'pix': c.mean(0)[::-1],
                     'xy_top': tp[:, :2].mean(0) if len(tp) >= 2 else pts[:, :2].mean(0)}
    return out


def top_face(P, valid, z_top, xy_hint, ztol=0.007, max_r=0.06):
    """Segment the top face of a box whose top is near z_top around xy_hint in a world
    point map P (HxWx3). Returns dict(center, yaw_long, long, short, n) or None."""
    m = valid & (np.abs(P[..., 2] - z_top) < ztol) & \
        (np.linalg.norm(P[..., :2] - xy_hint, axis=-1) < max_r)
    cs = [c for c in components(m) if len(c) >= 30]
    if not cs:
        return None
    def score(c):
        pts = P[c[:, 0], c[:, 1]]
        return np.linalg.norm(pts[:, :2].mean(0) - xy_hint) - 0.0001 * len(c)
    c = min(cs, key=score)
    pts = P[c[:, 0], c[:, 1]]
    xy = pts[:, :2]
    best = None
    for ang in np.radians(np.arange(0, 180, 2.0)):
        u = np.array([np.cos(ang), np.sin(ang)]); w = np.array([-u[1], u[0]])
        a = xy @ u; b = xy @ w
        lo_a, hi_a = np.percentile(a, [2, 98]); lo_b, hi_b = np.percentile(b, [2, 98])
        area = (hi_a - lo_a) * (hi_b - lo_b)
        if best is None or area < best[0]:
            best = (area, ang, hi_a - lo_a, hi_b - lo_b, (lo_a + hi_a) / 2 * u + (lo_b + hi_b) / 2 * w)
    _, ang, la, lb, ctr = best
    if la >= lb:
        yaw_long, L, S = ang, la, lb
    else:
        yaw_long, L, S = ang + np.pi / 2, lb, la
    return {'center': ctr, 'yaw_long': float(np.mod(yaw_long, np.pi)), 'long': float(L), 'short': float(S),
            'n': len(c), 'z': float(np.median(pts[:, 2]))}

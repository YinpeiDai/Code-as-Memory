import numpy as np

def ball_mask(rgb):
    im = rgb.astype(np.int16)
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    return (r > 110) & (g < 45) & (b < 45) & (r - g > 90)

def ring_mask(rgb):
    im = rgb.astype(np.int16)
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    return (r > 160) & (g > 40) & (g < 110) & (b > 40) & (b < 110) & (np.abs(g - b) < 18) & (r - g > 90)

def backproject(us, vs, depth_m, K, E):
    """us, vs pixel coords, depth along optical axis (m). E = world->cam [R|t]."""
    x = (us - K[0, 2]) / K[0, 0] * depth_m
    y = (vs - K[1, 2]) / K[1, 1] * depth_m
    pc = np.stack([x, y, depth_m], -1)
    R, t = E[:, :3], E[:, 3]
    return (pc - t) @ R  # R^T (pc - t)

def ray_plane(us, vs, K, E, z):
    """Intersect camera rays through pixels with world plane Z=z."""
    R, t = E[:, :3], E[:, 3]
    C = -R.T @ t
    d = np.stack([(us - K[0, 2]) / K[0, 0], (vs - K[1, 2]) / K[1, 1], np.ones_like(us, dtype=float)], -1) @ R
    s = (z - C[2]) / d[..., 2]
    return C + s[..., None] * d

def largest_blob(mask):
    """Return (ys, xs) of the largest 4-connected component (simple BFS)."""
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return ys, xs
    H, W = mask.shape
    lab = -np.ones(mask.shape, np.int32)
    best = None; best_n = 0; cur = 0
    for y0, x0 in zip(ys, xs):
        if lab[y0, x0] >= 0:
            continue
        stack = [(y0, x0)]; lab[y0, x0] = cur; pts = []
        while stack:
            y, x = stack.pop(); pts.append((y, x))
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                yy, xx = y + dy, x + dx
                if 0 <= yy < H and 0 <= xx < W and mask[yy, xx] and lab[yy, xx] < 0:
                    lab[yy, xx] = cur; stack.append((yy, xx))
        if len(pts) > best_n:
            best_n = len(pts); best = pts
        cur += 1
    p = np.array(best)
    return p[:, 0], p[:, 1]

def locate_ball(rgb, depth_mm, K, E, min_px=3):
    m = ball_mask(rgb)
    ys, xs = largest_blob(m)
    if len(ys) < min_px:
        return None
    d = depth_mm[ys, xs].astype(float) / 1000.0
    ok = d > 0
    if ok.sum() < 2:
        return None
    P = backproject(xs[ok].astype(float), ys[ok].astype(float), d[ok], K, E)
    # visible surface points; ball centre is ~radius behind surface; use mean xy, and report n
    return dict(xy=P[:, :2].mean(0), z=float(P[:, 2].mean()), zmax=float(P[:, 2].max()), n=int(len(ys)),
                uv=(float(xs.mean()), float(ys.mean())))

def locate_target(rgb, K, E, table_z=0.0):
    m = ring_mask(rgb)
    ys, xs = np.nonzero(m)
    if len(ys) < 20:
        return None
    P = ray_plane(xs.astype(float), ys.astype(float), K, E, table_z)
    c = np.median(P[:, :2], 0)
    # robust: keep points within 0.2 of median, recompute centre as mean of ring points
    keep = np.linalg.norm(P[:, :2] - c, axis=1) < 0.2
    P = P[keep]
    c = (P[:, :2].max(0) + P[:, :2].min(0)) / 2
    r = float(np.median(np.linalg.norm(P[:, :2] - c, axis=1)))
    return dict(xy=c, r_med=r, rmax=float(np.max(np.linalg.norm(P[:, :2] - c, axis=1))), n=int(len(P)))

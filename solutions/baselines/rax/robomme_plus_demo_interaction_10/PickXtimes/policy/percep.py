"""Scene perception from RGB-D (numpy only)."""
import numpy as np


def colour_masks(rgb):
    im = rgb.astype(np.int32)
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    mx = np.maximum(np.maximum(r, g), b); mn = np.minimum(np.minimum(r, g), b)
    return {
        'red': (r > 80) & (g < 0.35 * r) & (b < 0.35 * r),
        'green': (g > r + 40) & (g > b + 40),
        'blue': (b > r + 40) & (b > g + 20) & (r < 0.5 * b),
        'yellow': (r > 100) & (g > 100) & (b < 0.5 * np.minimum(r, g)) & (np.abs(r - g) < 60),
        'purple': (r > 110) & (b > 140) & (g < 0.8 * b) & (b > r - 40) & (g < r),
        'lowsat': (mx - mn < 45) & (mx > 70),
    }


def components(mask, min_size=1):
    H, W = mask.shape
    lab = np.zeros((H, W), np.int32)
    comps = []
    n = 0
    for v0, u0 in np.argwhere(mask):
        if lab[v0, u0]:
            continue
        n += 1
        stack = [(v0, u0)]; lab[v0, u0] = n; cur = []
        while stack:
            v, u = stack.pop(); cur.append((v, u))
            for dv, du in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                a, c = v + dv, u + du
                if 0 <= a < H and 0 <= c < W and mask[a, c] and not lab[a, c]:
                    lab[a, c] = n; stack.append((a, c))
        if len(cur) >= min_size:
            comps.append(np.array(cur))
    comps.sort(key=len, reverse=True)
    return comps


def square_yaw(xy):
    P = np.asarray(xy, float); P = P - P.mean(0)
    best, ba = 0.0, 1e9
    for a in np.linspace(0, np.pi / 2, 91)[:-1]:
        c, s = np.cos(a), np.sin(a)
        x = P @ np.array([c, s]); y = P @ np.array([-s, c])
        area = (x.max() - x.min()) * (y.max() - y.min())
        if area < ba:
            ba, best = area, a
    if best > np.pi / 4:
        best -= np.pi / 2
    return best


def find_cube(rgb, cloud, colour, zmin=0.012, zmax=0.075, xy_hint=None):
    """Cube of the colour resting below zmax: dict(xy, ztop, yaw, n) or None."""
    M = colour_masks(rgb)[colour]
    z = cloud[..., 2]
    m = M & np.isfinite(z) & (z > zmin) & (z < zmax)
    comps = components(m, 6)
    best = None
    for c in comps[:6]:
        P = cloud[c[:, 0], c[:, 1]]
        zt = np.percentile(P[:, 2], 95)
        top = P[P[:, 2] > zt - 0.006]
        xy = top[:, :2].mean(0)
        ext = np.ptp(P[:, :2], 0)
        if ext.max() > 0.09:   # not a cube-sized object
            continue
        score = len(c)
        if xy_hint is not None:
            score -= 2000 * np.linalg.norm(xy - xy_hint)
        if best is None or score > best[0]:
            yaw = square_yaw(top[:, :2]) if len(top) >= 8 else None
            best = (score, dict(xy=xy, ztop=float(zt), yaw=yaw, n=len(c)))
    return best[1] if best else None


def purple_points(rgb, cloud):
    M = colour_masks(rgb)['purple']
    z = cloud[..., 2]
    m = M & np.isfinite(z) & (z > -0.01) & (z < 0.025)
    P = cloud[m]
    return P


TARGET_R = 0.042


def find_target(points_list, xy_hint=None, radius=0.07):
    """Target centre from purple world points of one or more cameras.

    Feasible-centre estimate: the centre must lie within TARGET_R of (nearly) every visible
    purple point, which is robust to one-sided occlusion.  Returns xy, spread (m) and n."""
    good = [p for p in points_list if p is not None and len(p)]
    if not good:
        return None
    P = np.concatenate(good, 0)
    if len(P) < 4:
        return None
    xy = P[:, :2]
    c = np.median(xy, 0) if xy_hint is None else np.asarray(xy_hint, float)
    for _ in range(3):
        sel = xy[np.linalg.norm(xy - c, axis=1) < radius]
        if len(sel) < 4:
            sel = xy
        c = np.median(sel, 0)
    if len(sel) > 600:
        sel = sel[np.linspace(0, len(sel) - 1, 600).astype(int)]
    g = np.arange(-0.05, 0.0501, 0.002)
    GX, GY = np.meshgrid(c[0] + g, c[1] + g)
    G = np.stack([GX.ravel(), GY.ravel()], 1)
    D = np.linalg.norm(G[:, None, :] - sel[None, :, :], axis=2)
    frac = (D < TARGET_R).mean(1)
    best = frac.max()
    feas = G[frac >= best - 0.01]
    ctr = feas.mean(0)
    spread = float(np.sqrt(np.mean(np.sum((feas - ctr) ** 2, 1))))
    return dict(xy=ctr, spread=spread, n=len(sel), frac=float(best), centroid=sel.mean(0))


def find_button(rgb, cloud, exclude_xy=()):
    """Raised, unsaturated object (white base + grey cap)."""
    M = colour_masks(rgb)
    z = cloud[..., 2]
    m = M['lowsat'] & np.isfinite(z) & (z > 0.012) & (z < 0.06)
    comps = components(m, 10)
    best = None
    for c in comps[:8]:
        P = cloud[c[:, 0], c[:, 1]]
        ext = np.ptp(P[:, :2], 0)
        if ext.max() > 0.12:
            continue
        zt = np.percentile(P[:, 2], 95)
        top = P[P[:, 2] > zt - 0.006]
        xy = top[:, :2].mean(0)
        if any(np.linalg.norm(xy - np.asarray(e)) < 0.03 for e in exclude_xy):
            continue
        if best is None or len(c) > best[0]:
            best = (len(c), dict(xy=xy, ztop=float(zt), n=len(c), centroid=P[:, :2].mean(0)))
    return best[1] if best else None

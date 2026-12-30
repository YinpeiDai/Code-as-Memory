"""Wrist-camera object detection for T19 (sauce / milk / juice on cabinet tops)."""
import numpy as np

CAB_TOP_Z = 0.662


def backproject(depth_m, K, E):
    """depth_m: HxW optical-axis metres; K 3x3; E 3x4 world->camera. Returns HxWx3 world, NaN where invalid."""
    H, W = depth_m.shape
    v, u = np.mgrid[0:H, 0:W]
    z = depth_m.astype(np.float64)
    x = (u - K[0, 2]) * z / K[0, 0]
    y = (v - K[1, 2]) * z / K[1, 1]
    pc = np.stack([x, y, z], -1)
    R = E[:, :3]; t = E[:, 3]
    pw = (pc - t) @ R
    bad = ~(z > 0.02) | ~np.isfinite(z)
    pw[bad] = np.nan
    return pw


def rgb_to_hsv(rgb):
    a = rgb.astype(np.float64) / 255.0
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    mx = a.max(-1); mn = a.min(-1); d = mx - mn
    h = np.zeros_like(mx)
    nz = d > 1e-6
    rm = nz & (mx == r); gm = nz & (mx == g) & ~rm; bm = nz & ~rm & ~gm
    h[rm] = ((g - b)[rm] / d[rm]) % 6
    h[gm] = (b - r)[gm] / d[gm] + 2
    h[bm] = (r - g)[bm] / d[bm] + 4
    h = h * 60.0
    s = np.where(mx > 1e-6, d / np.maximum(mx, 1e-6), 0)
    return h, s, mx


# Per-class correction (expert grasp point minus detected centre), fitted on demos.
TRIM_RADIUS = {'sauce': 0.033, 'milk': 0.035, 'juice': 0.035}
OFFSETS = {'sauce': (0.0, 0.0), 'milk': (0.0, 0.0), 'juice': (0.0, 0.0)}


def detect_objects(rgb, P, cam_depth, region=None, top_z=CAB_TOP_Z, debug=None, min_z=None,
                   gripper_row=0.82):
    """Detect sauce, milk, juice standing on a cabinet top.

    rgb HxWx3 uint8, P HxWx3 world points, cam_depth HxW metres (to mask the gripper).
    Returns dict name -> dict(xy, top_z, n).
    """
    from scipy import ndimage
    H, W = cam_depth.shape
    z = P[..., 2]
    valid = np.isfinite(z) & (cam_depth > 0.15)
    valid[int(H * gripper_row):, :] = False
    if min_z is None:
        min_z = top_z + 0.043
    M = valid & (z > min_z) & (z < top_z + 0.25)
    if region is not None:
        x0, x1, y0, y1 = region
        M &= (P[..., 0] > x0) & (P[..., 0] < x1) & (P[..., 1] > y0) & (P[..., 1] < y1)
    M = ndimage.binary_opening(M, iterations=1)
    h, s, v = rgb_to_hsv(rgb)
    Y = M & (h >= 38) & (h <= 75) & (s > 0.4)
    R = M & ((h < 10) | (h > 340)) & (s > 0.5)
    G = M & (s < 0.3)

    def largest(mask, min_px):
        L, n = ndimage.label(mask)
        if n == 0:
            return None
        sizes = ndimage.sum(mask, L, index=range(1, n + 1))
        k = int(np.argmax(sizes)) + 1
        if sizes[k - 1] < min_px:
            return None
        return L == k

    seeds = {}
    # sauce: largest gray blob (lid), opened to drop text specks
    sg = largest(ndimage.binary_opening(G, iterations=2), 60)
    if sg is not None:
        seeds['sauce'] = sg
    yb = largest(ndimage.binary_closing(Y, iterations=2) & M, 12)
    if yb is not None:
        seeds['juice'] = yb
    excl = np.zeros_like(M)
    if 'juice' in seeds:
        excl |= ndimage.binary_dilation(seeds['juice'], iterations=3)
    rb = largest(ndimage.binary_closing(R & ~excl, iterations=2) & M & ~excl, 12)
    if rb is not None:
        seeds['milk'] = rb
    if not seeds:
        return {}
    names = list(seeds)
    dists = np.stack([ndimage.distance_transform_edt(~seeds[n]) for n in names])
    owner = np.argmin(dists, 0)
    dmin = dists.min(0)
    out = {}
    regions = {}
    for idx, n in enumerate(names):
        reg = M & (owner == idx) & (dmin < 22)
        # keep the connected part touching the seed
        L, nl = ndimage.label(reg | seeds[n])
        labs = np.unique(L[seeds[n]]); labs = labs[labs > 0]
        reg = np.isin(L, labs) & M
        regions[n] = reg
        pts = P[reg]
        pts = pts[np.isfinite(pts[:, 2])]
        if len(pts) < 10:
            continue
        zt = float(np.percentile(pts[:, 2], 90))
        rad = TRIM_RADIUS.get(n, 0.035)
        q = pts
        for _ in range(3):
            med = np.median(q[:, :2], 0)
            keep = np.linalg.norm(pts[:, :2] - med, axis=1) < rad
            if keep.sum() < 10:
                break
            q = pts[keep]
        med = np.median(q[:, :2], 0)
        lo = np.percentile(q[:, :2], 5, 0); hi = np.percentile(q[:, :2], 95, 0)
        c = (lo + hi) / 2.0
        off = OFFSETS.get(n, (0, 0))
        out[n] = dict(xy=[float(c[0] + off[0]), float(c[1] + off[1])], med=[float(med[0]), float(med[1])],
                      ext=[float(hi[0] - lo[0]), float(hi[1] - lo[1])], top_z=zt, n=int(reg.sum()),
                      seed=int(seeds[n].sum()))
    if debug is not None:
        debug.update(M=M, regions=regions, seeds=seeds)
    return out


def detect_cabinet_tops(P, cam_depth=None, top_z=CAB_TOP_Z, tol=0.008, res=0.01):
    """Find cabinet top rectangles from world points. Returns list of dict(x0,x1,y0,y1,cx,cy,n), sorted by cy."""
    from scipy import ndimage
    pts = P.reshape(-1, 3)
    m = np.isfinite(pts[:, 2]) & (np.abs(pts[:, 2] - top_z) < tol) & (np.abs(pts[:, 0]) < 0.6) & (np.abs(pts[:, 1]) < 0.9)
    S = pts[m]
    if len(S) < 20:
        return []
    ox, oy = -0.6, -0.9
    gx = ((S[:, 0] - ox) / res).astype(int); gy = ((S[:, 1] - oy) / res).astype(int)
    G = np.zeros((int(1.2 / res) + 1, int(1.8 / res) + 1), bool)
    G[gx, gy] = True
    G = ndimage.binary_closing(G, iterations=2)
    L, n = ndimage.label(G)
    out = []
    for i in range(1, n + 1):
        xs, ys = np.where(L == i)
        if len(xs) < 40:
            continue
        x0 = xs.min() * res + ox; x1 = (xs.max() + 1) * res + ox
        y0 = ys.min() * res + oy; y1 = (ys.max() + 1) * res + oy
        out.append(dict(x0=x0, x1=x1, y0=y0, y1=y1, cx=(x0 + x1) / 2, cy=(y0 + y1) / 2, n=int(len(xs))))
    out.sort(key=lambda c: c['cy'])
    return out

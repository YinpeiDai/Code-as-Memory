"""Depth + colour perception for observe_and_pickup (head camera).

All functions are pure (numpy arrays in, python values out) so they can be
regression-tested offline on the expert demonstrations.
"""
import os
import numpy as np
import nd

HERE = os.path.dirname(os.path.abspath(__file__))

# Head camera calibration, constant in all 48 demonstrations (max diff 0).
HEAD_K = np.array([[257.3408, 0, 160.0], [0, 257.3408, 120.0], [0, 0, 1.0]])
HEAD_E = np.array([[1, 0, 0, 0.032], [0, -0.8, -0.6, 0.45], [0, 0.6, -0.8, 1.35]])
TABLE_Z = 0.741          # table surface, all demos
SHELF_Z_DEFAULT = 0.877  # shelf top, all demos

try:
    STATIC_MASK = np.load(os.path.join(HERE, 'static_mask.npy'))
except Exception:  # pragma: no cover
    STATIC_MASK = np.zeros((240, 320), bool)


def backproject(depth_m, K=HEAD_K, E=HEAD_E):
    """depth (metres, optical-axis) -> world points HxWx3, NaN where invalid."""
    H, W = depth_m.shape
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    z = np.asarray(depth_m, float)
    x = (u - K[0, 2]) / K[0, 0] * z
    y = (v - K[1, 2]) / K[1, 1] * z
    pc = np.stack([x, y, z], -1)
    R = E[:, :3]
    t = E[:, 3]
    pw = (pc - t) @ R
    pw[~(z > 0.05)] = np.nan
    return pw


def _components(mask, minpix):
    lab, n = nd.label(mask)
    out = []
    if n == 0:
        return out
    sizes = nd.label_sizes(lab, n)
    for i, s in enumerate(sizes, start=1):
        if s >= minpix:
            out.append(lab == i)
    return out


def rgb_to_hsv(rgb):
    rgb = np.asarray(rgb, float) / 255.0
    mx = rgb.max(-1)
    mn = rgb.min(-1)
    d = mx - mn
    h = np.zeros_like(mx)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    nz = d > 1e-6
    rm = nz & (mx == r)
    gm = nz & (mx == g) & ~rm
    bm = nz & ~rm & ~gm
    h[rm] = ((g - b)[rm] / d[rm]) % 6
    h[gm] = ((b - r)[gm] / d[gm]) + 2
    h[bm] = ((r - g)[bm] / d[bm]) + 4
    h = h / 6.0
    s = np.where(mx > 1e-6, d / np.maximum(mx, 1e-6), 0)
    return np.stack([h, s, mx], -1)


def object_features(mask, P, rgb, plane_z):
    pts = P[mask]
    ok = np.all(np.isfinite(pts), axis=1)
    pts = pts[ok]
    if len(pts) < 5:
        return None
    inner = nd.binary_erosion(mask, iterations=1)
    if inner.sum() < 0.3 * mask.sum() or inner.sum() < 6:
        inner = mask
    cols = rgb[inner].astype(float)
    hgt = float(np.percentile(pts[:, 2], 97) - plane_z)
    xy = pts[:, :2]
    c = np.median(xy, axis=0)
    cov = np.cov((xy - c).T) if len(xy) > 2 else np.eye(2) * 1e-6
    w, V = np.linalg.eigh(cov)
    major = V[:, 1]
    proj1 = (xy - c) @ major
    proj2 = (xy - c) @ V[:, 0]
    L = float(np.percentile(proj1, 98) - np.percentile(proj1, 2))
    Wd = float(np.percentile(proj2, 98) - np.percentile(proj2, 2))
    hsv = rgb_to_hsv(cols)
    # colour histogram: 12 hue bins weighted by saturation*value, + 4 grey-value bins
    sat_w = np.clip((hsv[:, 1] - 0.15) / 0.25, 0, 1) * np.clip(hsv[:, 2] / 0.3, 0, 1)
    hh = np.histogram(hsv[:, 0], bins=12, range=(0, 1), weights=sat_w)[0]
    vh = np.histogram(hsv[:, 2], bins=4, range=(0, 1.0001), weights=1 - sat_w)[0]
    hist = np.concatenate([hh, vh])
    hist = hist / max(hist.sum(), 1e-6)
    top = pts[:, 2] > plane_z + 0.4 * hgt
    yaw = float(np.arctan2(major[1], major[0]))
    return dict(
        n=int(len(pts)), h=hgt, L=L, W=Wd,
        cx=float(c[0]), cy=float(c[1]),
        ztop=float(np.percentile(pts[:, 2], 97)),
        mean_rgb=[float(x) for x in np.median(cols, axis=0)],
        hist=[float(x) for x in hist],
        sat=float(np.mean(sat_w)),
        yaw=yaw, elong=float(np.sqrt(w[1] / max(w[0], 1e-9))),
        top_frac=float(top.mean()),
    )


def tan_mask(reg):
    reg = reg.astype(int)
    r, g, b = reg[..., 0], reg[..., 1], reg[..., 2]
    return (r > 215) & (r - b > 30) & (g - b > 8) & (r - g > 12) & (r - g < 45)


def wall_mask(reg):
    reg = reg.astype(int)
    r, g, b = reg[..., 0], reg[..., 1], reg[..., 2]
    return (r > 190) & (g > 180) & (b > 180) & (r - b < 28) & (r - b > -10)


def shelf_visible(rgb):
    """Tan shelf board pixels visible in the head image (before the screen comes down)."""
    return int(tan_mask(rgb[30:100, 60:260]).sum())


def screen_present(rgb):
    """Screen covers the shelf: the shelf board (tan) disappears and the area turns
    uniform pinkish grey."""
    return shelf_visible(rgb) < 200


def find_shelf_object(P, rgb):
    X, Y, Z = P[..., 0], P[..., 1], P[..., 2]
    sh = (Y > 0.12) & (Y < 0.45) & (Z > 0.8) & (Z < 1.05) & (np.abs(X) < 0.6)
    if sh.sum() < 50:
        return None, 'no shelf points'
    zs = Z[sh]
    hh, bb = np.histogram(zs, bins=100, range=(0.8, 1.0))
    stop = float(bb[hh.argmax()] + 0.001)
    board = sh & (np.abs(Z - stop) < 0.004)
    if board.sum() < 50:
        return None, 'no shelf board'
    ylo, yhi = np.nanpercentile(Y[board], [1, 99])
    xlo, xhi = np.nanpercentile(X[board], [1, 99])
    m = sh & (Z > stop + 0.005) & (Z < stop + 0.2) & (Y > ylo - 0.01) & (Y < yhi - 0.005) \
        & (X > xlo - 0.01) & (X < xhi + 0.01)
    comps = _components(m, 8)
    if not comps:
        return None, 'no object above shelf (top %.3f)' % stop
    comps.sort(key=lambda c: -c.sum())
    feats = object_features(comps[0], P, rgb, stop)
    if feats is not None:
        feats['plane'] = stop
        feats['pix'] = int(comps[0].sum())
    return feats, 'ok'


def split_components(mask, minpix, erode=2):
    """Label a mask, separating blobs joined by thin bridges: label the eroded
    mask, then give every original pixel the label of its nearest seed."""
    core = nd.binary_erosion(mask, iterations=erode)
    lab, n = nd.label(core)
    if n == 0:
        return _components(mask, minpix)
    full = nd.nearest_label_fill(lab)
    full[~mask] = 0
    # keep connectivity: a pixel belongs to its seed only if connected to it
    out = []
    for i in range(1, n + 1):
        c = full == i
        if c.sum() < minpix:
            continue
        cl, cn = nd.label(c)
        if cn > 1:
            sizes = nd.label_sizes(cl, cn)
            c = cl == (int(np.argmax(sizes)) + 1)
        out.append(c)
    return out


def _kmeans2(X, iters=20, seed=0):
    rng = np.random.default_rng(seed)
    # farthest-point init
    c0 = X[rng.integers(len(X))]
    c1 = X[np.argmax(((X - c0) ** 2).sum(1))]
    c0 = X[np.argmax(((X - c1) ** 2).sum(1))]
    C = np.stack([c0, c1])
    for _ in range(iters):
        d = ((X[:, None, :] - C[None]) ** 2).sum(-1)
        a = d.argmin(1)
        for k in range(2):
            if (a == k).any():
                C[k] = X[a == k].mean(0)
    return a


SPLIT_L = 0.12   # no single object measured longer than 0.113 m (big mouse) in 48 demos


def split_oversized(c, P, rgb, depth=0):
    """Split a component that is too long for one object by 2-means on
    colour + height + position; keep the split only if both halves are
    single solid blobs."""
    pts = P[c]
    ok = np.all(np.isfinite(pts), axis=1)
    if ok.sum() < 80:
        return [c]
    xy = pts[ok, :2]
    cen = xy.mean(0)
    w, V = np.linalg.eigh(np.cov((xy - cen).T))
    pr = (xy - cen) @ V[:, 1]
    L = np.percentile(pr, 98) - np.percentile(pr, 2)
    if L < SPLIT_L or depth > 1:
        return [c]
    vs, us = np.nonzero(c)
    vs, us = vs[ok], us[ok]
    col = rgb[vs, us].astype(float) / 255.0
    feat = np.concatenate([col, (pts[ok, 2:3] - TABLE_Z) / 0.03, (xy - cen) / 0.05], 1)
    a = _kmeans2(feat)
    parts = []
    for k in range(2):
        m = np.zeros_like(c)
        m[vs[a == k], us[a == k]] = True
        m = nd.binary_opening(m, iterations=1)
        lab, n = nd.label(m)
        if n == 0:
            return [c]
        sizes = nd.label_sizes(lab, n)
        big = int(np.argmax(sizes))
        if sizes[big] < 40 or sizes[big] < 0.7 * m.sum():
            return [c]
        parts.append(lab == big + 1)
    out = []
    for m in parts:
        out.extend(split_oversized(m, P, rgb, depth + 1))
    return out


TABLE_MAX_H = 0.10   # objects are at most ~0.07 m tall (bell 0.055); robot at home > 0.10


def find_table_objects(P, rgb, static_mask=None, erode=2):
    if static_mask is None:
        static_mask = STATIC_MASK
    X, Y, Z = P[..., 0], P[..., 1], P[..., 2]
    m = (Z > TABLE_Z + 0.005) & (Z < TABLE_Z + TABLE_MAX_H) & (Y < 0.05) & (Y > -0.42) & (np.abs(X) < 0.5)
    high = (Z >= TABLE_Z + TABLE_MAX_H) & np.isfinite(Z)
    m &= ~nd.binary_dilation(high, iterations=1)
    m = nd.binary_opening(m, iterations=1)
    out = []
    comps = []
    for c in split_components(m, 40, erode=erode):
        comps.extend(split_oversized(c, P, rgb))
    for c in comps:
        if static_mask is not None and (c & static_mask).sum() > 0.5 * c.sum():
            continue
        f = object_features(c, P, rgb, TABLE_Z)
        if f is None or f['h'] < 0.008 or f['W'] < 0.006 or f['cy'] > 0.0:
            continue
        f['pix'] = int(c.sum())
        ring = nd.binary_dilation(c, iterations=2) & ~c
        f['occl'] = float((ring & (high | static_mask)).sum() / max(ring.sum(), 1))
        out.append((f, c))
    return out


W = dict(h=1.5, L=0.4, Wd=0.4, col=4.0, mean=0.0, occl_thr=0.08)  # grid-searched on 48 demos: h 1-2, L 0.25-0.5, col 3-5, mean 0 all give 45/48


def _size_term(a, b, key, tol_abs, occluded):
    da = a[key] - b[key]   # shelf - table
    if occluded and da > 0:  # an occluded table object may look smaller, not larger
        da = 0.3 * da
    return abs(da) / (tol_abs + 0.15 * max(a[key], b[key]))


def match_cost(a, b, w=None):
    """Dissimilarity between shelf object a and table object b."""
    w = W if w is None else w
    occ = b.get('occl', 0.0) > w['occl_thr']
    dh = _size_term(a, b, 'h', 0.006, False)
    dL = _size_term(a, b, 'L', 0.012, occ)
    dW = _size_term(a, b, 'W', 0.012, occ)
    ha = np.asarray(a['hist'])
    hb = np.asarray(b['hist'])
    bc = float(np.sum(np.sqrt(ha * hb)))  # Bhattacharyya coefficient
    dcol = np.sqrt(max(0.0, 1 - bc))
    dm = np.linalg.norm(np.asarray(a['mean_rgb']) - np.asarray(b['mean_rgb'])) / 40.0
    return (w['h'] * dh + w['L'] * dL + w['Wd'] * dW) / 2.0 + w['col'] * dcol + w['mean'] * dm

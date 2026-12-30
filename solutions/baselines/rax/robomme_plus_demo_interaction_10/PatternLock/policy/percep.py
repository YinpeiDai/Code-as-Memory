"""Perception: discs, 5x5 grid fit, red (lit) targets, stick tip."""
import numpy as np
import cv2

DISC_Z = (0.004, 0.045)


def red_mask(img):
    img = np.asarray(img).astype(int)
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    return (r > 110) & (g < 50) & (b < 50) & (r - g > 80)


def disc_points(img, depth_m, cam, min_area=3, max_area=400):
    """World points of candidate target discs (white or red blobs at table height)."""
    img = np.asarray(img).astype(int)
    white = img.min(axis=2) > 150
    m = (white | red_mask(img)).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    pts, areas = [], []
    for k in range(1, n):
        a = st[k, 4]
        if a < min_area or a > max_area:
            continue
        sel = lab == k
        d = depth_m[sel]
        d = d[d > 0]
        if d.size == 0:
            continue
        u, v = cen[k]
        p = cam.backproject(u, v, float(np.median(d)))
        if DISC_Z[0] < p[2] < DISC_Z[1]:
            pts.append(p); areas.append(a)
    return np.array(pts).reshape(-1, 3), np.array(areas)


def fit_grid(P, n=5):
    """Fit an n x n lattice (rotation, spacing, centre) to points P (Nx3).
    Returns dict(center, u, v, s, cells{(i,j): xyz}, resid, ninl) with i along ~+x, j along ~+y (1-based)."""
    P = np.asarray(P, float)
    if len(P) < 6:
        return None
    xy = P[:, :2]
    # nearest-neighbour vectors
    D = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
    np.fill_diagonal(D, np.inf)
    nn = D.min(1)
    s0 = float(np.median(nn))
    vecs = []
    for i in range(len(xy)):
        for j in range(len(xy)):
            if i != j and D[i, j] < 1.35 * s0:
                vecs.append(xy[j] - xy[i])
    vecs = np.array(vecs)
    ang = np.arctan2(vecs[:, 1], vecs[:, 0])
    # angle mod 90deg via circular mean of 4*angle
    th = np.angle(np.mean(np.exp(4j * ang))) / 4.0
    best = None
    for it in range(4):
        u = np.array([np.cos(th), np.sin(th)]); v = np.array([-np.sin(th), np.cos(th)])
        # inliers: points with nn distance close to s0
        Z = P[:, 2]
        # coarse centre: median of points
        c = np.median(xy, 0) if best is None else best['center'][:2]
        a = (xy - c) @ u / s0; b = (xy - c) @ v / s0
        # shift so that indices are centred: choose offset that maximises inliers
        ia = np.round(a); ib = np.round(b)
        # recentre on the index range median
        span_a = (ia.min(), ia.max()); span_b = (ib.min(), ib.max())
        ca = np.round((span_a[0] + span_a[1]) / 2) if span_a[1] - span_a[0] <= n - 1 else np.round(np.median(ia))
        cb = np.round((span_b[0] + span_b[1]) / 2) if span_b[1] - span_b[0] <= n - 1 else np.round(np.median(ib))
        ia -= ca; ib -= cb
        half = (n - 1) / 2
        ok = (np.abs(a - ca - ia) < 0.3) & (np.abs(b - cb - ib) < 0.3) & (np.abs(ia) <= half) & (np.abs(ib) <= half)
        if ok.sum() < 6:
            return None
        # least squares: xy = C + ia*U + ib*V
        A = np.zeros((2 * ok.sum(), 6)); y = np.zeros(2 * ok.sum())
        for r, (p, i_, j_) in enumerate(zip(xy[ok], ia[ok], ib[ok])):
            A[2*r] = [1, 0, i_, 0, j_, 0]; A[2*r+1] = [0, 1, 0, i_, 0, j_]
            y[2*r], y[2*r+1] = p
        sol, *_ = np.linalg.lstsq(A, y, rcond=None)
        C = sol[0:2]; U = sol[2:4]; V = sol[4:6]
        pred = C + ia[ok, None] * U + ib[ok, None] * V
        resid = float(np.sqrt(np.mean(np.sum((pred - xy[ok]) ** 2, 1))))
        z = float(np.median(Z[ok]))
        best = dict(center=np.array([C[0], C[1], z]), U=U, V=V, s=float((np.linalg.norm(U) + np.linalg.norm(V)) / 2),
                    resid=resid, ninl=int(ok.sum()), z=z)
        th = np.arctan2(U[1], U[0]); s0 = best['s']
    # orient: i axis closest to +x, j axis closest to +y
    U, V = best['U'], best['V']
    axes = [U, -U, V, -V]
    iu = max(axes, key=lambda w: w[0] / np.linalg.norm(w))
    rest = [w for w in axes if abs(np.dot(w, iu)) < 0.5 * np.linalg.norm(w) * np.linalg.norm(iu)]
    jv = max(rest, key=lambda w: w[1] / np.linalg.norm(w))
    best['U'], best['V'] = iu, jv
    half = (n - 1) // 2
    cells = {}
    for i in range(1, n + 1):
        for j in range(1, n + 1):
            xy_ = best['center'][:2] + (i - 1 - half) * iu + (j - 1 - half) * jv
            cells[(i, j)] = np.array([xy_[0], xy_[1], best['z']])
    best['cells'] = cells
    return best


def lit_cells(img, cam, cells, thresh=0.15, win=None):
    """Per-cell red fraction in a small window around the projected disc centre."""
    red = red_mask(img)
    H, W = red.shape
    keys = list(cells)
    uv, d = cam.project(np.array([cells[k] for k in keys]))
    out = {}
    for k, (u, v), dd in zip(keys, uv, d):
        r = win if win is not None else max(2, int(round(0.012 * cam.fx / max(dd, 1e-3))))
        u0, v0 = int(round(u)), int(round(v))
        w = red[max(0, v0 - r):max(0, v0 + r + 1), max(0, u0 - r):max(0, u0 + r + 1)]
        out[k] = float(w.mean()) if w.size else 0.0
    return out


def extract_pattern(front_frames, cam, cells, thresh=0.15):
    """Order of first lighting of cells over the conditioning video (debounced, no revisits)."""
    acts = []
    for img in front_frames:
        sc = lit_cells(img, cam, cells)
        acts.append({k for k, v in sc.items() if v >= thresh})
    seq = []
    dense = len(acts) > 40
    for t, act in enumerate(acts):
        if dense:
            nb = set()
            if t > 0: nb |= acts[t - 1]
            if t + 1 < len(acts): nb |= acts[t + 1]
            act = act & nb
        for c in sorted(act):
            if c not in seq and (not seq or True):
                seq.append(c)
    return seq, acts


def stick_tip(depth_m, cam, max_depth=0.2):
    """World point of the stick tip from the wrist depth: the farthest pixel of the near blob."""
    d = np.asarray(depth_m, float)
    m = ((d > 0) & (d < max_depth)).astype(np.uint8)
    if m.sum() < 20:
        return None, 0
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    k = 1 + int(np.argmax(st[1:, 4]))
    vs, us = np.nonzero(lab == k)
    dd = d[vs, us]
    # robust farthest: mean of top 1% depth pixels
    q = np.quantile(dd, 0.99)
    sel = dd >= q
    P = cam.backproject(us[sel].astype(float), vs[sel].astype(float), dd[sel])
    return P.mean(0), int(len(vs))

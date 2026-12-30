"""Height-based object segmentation in a world top-view grid fused from front and wrist depth."""
import numpy as np
from scipy import ndimage as ndi

CELL = 0.004
X0, X1, Y0, Y1 = -0.40, 0.35, -0.40, 0.40
NX, NY = int(round((X1 - X0) / CELL)), int(round((Y1 - Y0) / CELL))


GREY = [None]   # last grid of low-saturation point counts (same shape as G)


def occ_grid(point_sets, zlo=0.012, zhi=0.065, grey_sets=None):
    """point_sets: iterable of (N,3) world points (grey_sets: matching (N,) bool low-saturation flags).
    Returns count grid and max-height grid; the grey-count grid is left in GREY[0]."""
    G = np.zeros((NX, NY), np.int32); H = np.zeros((NX, NY), np.float32); Q = np.zeros((NX, NY), np.int32)
    for k, P in enumerate(point_sets):
        P = P.reshape(-1, 3)
        z = P[:, 2]
        sel = (z > zlo) & (z < zhi) & (P[:, 0] > X0) & (P[:, 0] < X1) & (P[:, 1] > Y0) & (P[:, 1] < Y1)
        p = P[sel]
        ix = ((p[:, 0] - X0) / CELL).astype(int); iy = ((p[:, 1] - Y0) / CELL).astype(int)
        np.add.at(G, (ix, iy), 1)
        np.maximum.at(H, (ix, iy), p[:, 2].astype(np.float32))
        if grey_sets is not None and grey_sets[k] is not None:
            gq = grey_sets[k].reshape(-1)[sel]
            np.add.at(Q, (ix[gq], iy[gq]), 1)
    GREY[0] = Q if grey_sets is not None else None
    return G, H


def cell_xy(ix, iy):
    return np.stack([X0 + (np.asarray(ix) + 0.5) * CELL, Y0 + (np.asarray(iy) + 0.5) * CELL], -1)


def _kmeans(pts, k, it=15):
    c = pts[np.linspace(0, len(pts) - 1, k).astype(int)].copy()
    # init: farthest-point
    c[0] = pts[0]
    for j in range(1, k):
        d = np.min(((pts[:, None] - c[None, :j]) ** 2).sum(-1), 1); c[j] = pts[np.argmax(d)]
    for _ in range(it):
        lab = np.argmin(((pts[:, None] - c[None]) ** 2).sum(-1), 1)
        for j in range(k):
            if (lab == j).any():
                c[j] = pts[lab == j].mean(0)
    return lab


def detect(G, H, minc=10, unit=None, closing=True, max_grey=0.6):
    """Blobs in the occupancy grid. Returns list of dicts: xy (cell centroid), n, cells (M,2 xy),
    hmax. If `unit` (typical cell count of one object) is given, oversized blobs are split."""
    m = G > 0
    if closing:
        m = ndi.binary_closing(m, iterations=1) | m
    lab, n = ndi.label(m)
    out = []
    for k in range(1, n + 1):
        ix, iy = np.nonzero(lab == k)
        if len(ix) < minc:
            continue
        Q = GREY[0]
        if Q is not None and max_grey is not None:
            gf = Q[ix, iy].sum() / max(1, G[ix, iy].sum())
            if gf > max_grey:
                continue
        xy = cell_xy(ix, iy); h = H[ix, iy]
        parts = [np.arange(len(ix))]
        if unit and len(ix) > 1.6 * unit:
            kk = int(min(4, max(2, round(len(ix) / unit))))
            l2 = _kmeans(xy, kk)
            parts = [np.nonzero(l2 == j)[0] for j in range(kk)]
        for sel in parts:
            if len(sel) < minc:
                continue
            out.append({'xy': xy[sel].mean(0), 'n': int(len(sel)), 'cells': xy[sel], 'h': h[sel],
                        'hmax': float(h[sel].max()), 'split': len(parts) > 1})
    return out


def lowsat_mask(rgb):
    im = rgb[..., :3].astype(np.int16)
    mx = im.max(-1); mn = im.min(-1)
    return (mx > 50) & ((mx - mn) <= np.maximum(12, 0.12 * mx))


def find_button(P, rgb, depth):
    """Grey/white button above the table: P HxWx3 world points, rgb HxWx3. Returns (xy, top_z, npts) or None."""
    m = lowsat_mask(rgb) & (depth > 0)
    p = P[m]
    p = p[(p[:, 2] > 0.008) & (p[:, 2] < 0.06) & (p[:, 0] > X0) & (p[:, 0] < X1) & (p[:, 1] > Y0) & (p[:, 1] < Y1)]
    if len(p) < 15:
        return None
    # largest cluster in a coarse grid
    ix = ((p[:, 0] - X0) / 0.01).astype(int); iy = ((p[:, 1] - Y0) / 0.01).astype(int)
    g = np.zeros((int((X1 - X0) / 0.01) + 1, int((Y1 - Y0) / 0.01) + 1), int)
    np.add.at(g, (ix, iy), 1)
    lab, n = ndi.label(ndi.binary_dilation(g > 0))
    if n == 0:
        return None
    sizes = ndi.sum(g, lab, index=np.arange(1, n + 1))
    k = int(np.argmax(sizes)) + 1
    sel = lab[ix, iy] == k
    q = p[sel]
    top = float(np.percentile(q[:, 2], 95))
    qt = q[q[:, 2] > top - 0.006]
    return np.median(qt[:, :2], 0), top, int(len(q))


def mask_button(G, H, button, half=0.042, margin=0.004):
    """Zero grid cells of the button footprint that are not taller than the button."""
    if button is None:
        return G
    (bx, by), top = button[0], button[1]
    i0 = max(0, int((bx - half - X0) / CELL)); i1 = min(NX, int((bx + half - X0) / CELL) + 1)
    j0 = max(0, int((by - half - Y0) / CELL)); j1 = min(NY, int((by + half - Y0) / CELL) + 1)
    G = G.copy()
    sub = H[i0:i1, j0:j1] <= top + margin
    G[i0:i1, j0:j1][sub] = 0
    return G

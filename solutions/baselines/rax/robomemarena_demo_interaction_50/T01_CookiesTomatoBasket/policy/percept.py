"""Depth-based scene perception: table plane, baskets, cookies box, tomato can."""
import numpy as np
from geom import backproject

try:
    from scipy import ndimage
    def label(m):
        return ndimage.label(m)
except Exception:  # pragma: no cover
    ndimage = None
    def label(m):
        H, W = m.shape; lab = np.zeros((H, W), int); n = 0
        for i in range(H):
            for j in range(W):
                if m[i, j] and lab[i, j] == 0:
                    n += 1; st = [(i, j)]; lab[i, j] = n
                    while st:
                        a, b = st.pop()
                        for da, db in ((1,0),(-1,0),(0,1),(0,-1)):
                            x, y = a+da, b+db
                            if 0 <= x < H and 0 <= y < W and m[x, y] and lab[x, y] == 0:
                                lab[x, y] = n; st.append((x, y))
        return lab, n

TABLE_X = (-0.44, 0.62)
TABLE_Y = (-0.9, 0.9)

def points(o, cam):
    return backproject(o["depth"][cam], o["K"][cam], o["pose"][cam])

def table_height(P):
    z = P[..., 2]
    sel = (z > 0.3) & (z < 0.6) & (P[..., 0] > TABLE_X[0]) & (P[..., 0] < TABLE_X[1])
    zs = z[sel]
    h, e = np.histogram(zs, bins=np.arange(0.3, 0.6, 0.002))
    i = np.argmax(h)
    c = (e[i] + e[i+1]) / 2
    near = zs[np.abs(zs - c) < 0.004]
    return float(np.median(near))

def yaw_of(xy):
    """long-axis angle of 2D point set, plus extents (long, short)."""
    c = xy.mean(0); d = xy - c
    C = d.T @ d / max(len(d), 1)
    w, v = np.linalg.eigh(C)
    ax = v[:, 1]
    a = float(np.arctan2(ax[1], ax[0]))
    pl = d @ ax; ps = d @ v[:, 0]
    return a, float(np.ptp(pl)), float(np.ptp(ps))

GRID = 0.01
GX = (-0.44, 0.62)
GY = (-0.80, 0.80)

def heightmap(P, table_z):
    nx = int(round((GX[1] - GX[0]) / GRID)); ny = int(round((GY[1] - GY[0]) / GRID))
    pts = P.reshape(-1, 3)
    ix = np.floor((pts[:, 0] - GX[0]) / GRID).astype(int)
    iy = np.floor((pts[:, 1] - GY[0]) / GRID).astype(int)
    ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & (pts[:, 2] < table_z + 0.19) & (pts[:, 2] > table_z - 0.05)
    H = np.full((nx, ny), -1.0)
    np.maximum.at(H, (ix[ok], iy[ok]), pts[ok, 2] - table_z)
    cell = np.full(len(pts), -1); cell[ok] = ix[ok] * ny + iy[ok]
    return H, cell, pts

def clusters(P, table_z, rgb=None, zmin=0.006, zmax=0.19, min_px=3, ee=None):
    H, cell, pts = heightmap(P, table_z)
    nx, ny = H.shape
    m = (H > zmin) & (H < zmax)
    lab, n = label(m)
    flat_lab = lab.reshape(-1)
    pl = np.where(cell >= 0, flat_lab[np.maximum(cell, 0)], 0)
    hz = pts[:, 2] - table_z
    pl[(hz <= zmin) | (hz >= zmax)] = 0
    rgbf = rgb.reshape(-1, 3) if rgb is not None else None
    out = []
    for i in range(1, n + 1):
        cells = int((lab == i).sum())
        if cells < min_px:
            continue
        s = pl == i
        if s.sum() < 5:
            continue
        p = pts[s]
        h = float(p[:, 2].max() - table_z)
        top = p[p[:, 2] > p[:, 2].max() - 0.008]
        c = {"n": int(s.sum()), "cells": cells, "h": h, "mean": p.mean(0), "top_xy": top[:, :2].mean(0),
             "xmin": float(p[:, 0].min()), "xmax": float(p[:, 0].max()),
             "ymin": float(p[:, 1].min()), "ymax": float(p[:, 1].max()), "pts": p}
        if rgbf is not None:
            c["rgb"] = rgbf[s].mean(0)
        out.append(c)
    return out

def classify(cl, table_z):
    """Return dict with baskets (list), can, cookies."""
    baskets, cans, cookies, other = [], [], [], []
    for c in cl:
        h = c["h"]
        ext = max(c["xmax"] - c["xmin"], c["ymax"] - c["ymin"])
        if h > 0.10 and ext > 0.09:
            rim = c["pts"][c["pts"][:, 2] > table_z + h - 0.03]
            cx = (rim[:, 0].min() + rim[:, 0].max()) / 2
            cy = (rim[:, 1].min() + rim[:, 1].max()) / 2
            c["center"] = np.array([cx, cy]); c["rim_z"] = table_z + h
            baskets.append(c)
        elif 0.045 < h < 0.10:
            c["center"] = c["top_xy"]
            cans.append(c)
        elif 0.006 < h < 0.035:
            top = c["pts"][c["pts"][:, 2] > table_z + 0.005]
            c["center"] = top[:, :2].mean(0)
            c["yaw"], c["long"], c["short"] = yaw_of(top[:, :2])
            cookies.append(c)
        else:
            other.append(c)
    cans.sort(key=lambda c: -c["n"]); cookies.sort(key=lambda c: -c["n"])
    return {"baskets": baskets, "cans": cans, "cookies": cookies, "other": other}

def describe(res):
    lines = []
    for k in ("baskets", "cans", "cookies", "other"):
        for c in res[k]:
            ctr = c.get("center", c["top_xy"])
            lines.append(f"{k}: n={c['n']} h={c['h']:.3f} center=({ctr[0]:.3f},{ctr[1]:.3f}) "
                         f"x[{c['xmin']:.3f},{c['xmax']:.3f}] y[{c['ymin']:.3f},{c['ymax']:.3f}]"
                         + (f" yaw={c['yaw']:.2f} long={c['long']:.3f} short={c['short']:.3f}" if 'yaw' in c else "")
                         + (f" rgb={np.round(c['rgb']).astype(int).tolist()}" if 'rgb' in c else ""))
    return "\n".join(lines)

def scene(o, cam="agentview"):
    P = points(o, cam)
    tz = table_height(P)
    cl = clusters(P, tz, o["rgb"].get(cam))
    return tz, classify(cl, tz)

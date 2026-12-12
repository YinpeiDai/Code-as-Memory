"""Perception helpers for MoveCube: world-grid colour segmentation from RGB-D."""

GRID = {"x0": -0.75, "y0": -0.6, "res": 0.005, "nx": 220, "ny": 240}


def _cloud(K, E, d):
    d = np.asarray(d, dtype=float) / 1000.0
    h, w = d.shape
    v, u = np.mgrid[0:h, 0:w]
    K = np.asarray(K, dtype=float)
    E = np.asarray(E, dtype=float)
    x = (u + 0.5 - K[0, 2]) * d / K[0, 0]
    y = (v + 0.5 - K[1, 2]) * d / K[1, 1]
    P = np.stack([x, y, d], -1)
    W = (P - E[:, 3]) @ E[:, :3]
    return W, d > 0


def _classes(rgb):
    c = np.asarray(rgb).astype(float)
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    rr = np.maximum(r, 1.0)
    red = (r > 110) & (g < 0.35 * rr) & (b < 0.4 * rr)
    purple = (b > 110) & (r > 90) & (g < 0.8 * b) & (b > g + 30)
    teal = (g > 55) & (g > 1.4 * rr) & (b > 1.4 * rr) & (b - g < 9)
    pink = (r > 120) & (b > 0.48 * rr) & (g > 0.6 * rr) & (g < 0.78 * rr) & (b < 0.78 * rr)
    grey = (np.abs(r - g) < 22) & (np.abs(g - b) < 22) & (b >= r - 8) & ((r + g + b) > 270)
    yellow = (r > 120) & (g > 0.75 * rr) & (b < 0.5 * g)
    slate = (b > g) & (g > r) & (b - r >= 15) & (b - r < 45) & (g - r < 30) & (r > 60) & (r < 130)
    tan = (r > 150) & (g > 0.78 * rr) & (g < 0.92 * rr) & (b > 0.5 * rr) & (b < 0.72 * rr)
    ramp = (b > 150) & (b > r + 50) & (g > r + 30)
    return {"red": red, "purple": purple, "teal": teal, "pink": pink, "grey": grey, "yellow": yellow, "ramp": ramp,
            "slate": slate, "tan": tan}


def _frame_points(frame, cams=("wrist", "front")):
    """Return dict class -> (N,3) world points from the given cameras of one frame."""
    out = {}
    for cam in cams:
        rgb = getattr(frame, cam + "_rgb", None)
        dep = getattr(frame, cam + "_depth", None)
        if rgb is None or dep is None:
            continue
        W, ok = _cloud(getattr(frame, cam + "_K"), getattr(frame, cam + "_extrinsic"), dep)
        ok = ok & (W[..., 2] > -0.01) & (W[..., 2] < 0.2)
        ok = ok & (W[..., 0] > -0.75) & (W[..., 0] < 0.35) & (W[..., 1] > -0.6) & (W[..., 1] < 0.6)
        m = _classes(rgb)
        for k, mk in m.items():
            sel = mk & ok
            if k == "grey":
                sel = sel & (W[..., 2] > 0.003) & (W[..., 2] < 0.05)
            if k in ("ramp", "slate", "tan"):
                sel = sel & (W[..., 2] > 0.004)
            pts = W[sel]
            out[k] = np.concatenate([out[k], pts], 0) if k in out else pts
    return out


def _grid_mask(pts):
    g = GRID
    m = np.zeros((g["nx"], g["ny"]), dtype=bool)
    if len(pts) == 0:
        return m
    ix = ((pts[:, 0] - g["x0"]) / g["res"]).astype(int)
    iy = ((pts[:, 1] - g["y0"]) / g["res"]).astype(int)
    ok = (ix >= 0) & (ix < g["nx"]) & (iy >= 0) & (iy < g["ny"])
    m[ix[ok], iy[ok]] = True
    return m


def _components(mask, min_cells=2):
    """8-connected components of a boolean grid; returns list of (cells_x, cells_y) arrays."""
    idx = np.argwhere(mask)
    if len(idx) == 0:
        return []
    n = len(idx)
    lab = np.full(mask.shape, -1, dtype=int)
    lab[idx[:, 0], idx[:, 1]] = np.arange(n)
    big = n + 10
    cur = np.where(mask, lab, big)
    for _ in range(400):
        p = np.pad(cur, 1, constant_values=big)
        nb = cur.copy()
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                nb = np.minimum(nb, p[1 + dx:1 + dx + mask.shape[0], 1 + dy:1 + dy + mask.shape[1]])
        nb = np.where(mask, nb, big)
        if np.array_equal(nb, cur):
            break
        cur = nb
    vals = cur[idx[:, 0], idx[:, 1]]
    comps = []
    for v in np.unique(vals):
        sel = idx[vals == v]
        if len(sel) >= min_cells:
            comps.append(sel)
    comps.sort(key=lambda s: -len(s))
    return comps


def _cells_xy(cells):
    g = GRID
    return np.stack([g["x0"] + (cells[:, 0] + 0.5) * g["res"], g["y0"] + (cells[:, 1] + 0.5) * g["res"]], 1)


def _pts_in_comp(pts, cells):
    g = GRID
    m = np.zeros((g["nx"], g["ny"]), dtype=bool)
    m[cells[:, 0], cells[:, 1]] = True
    ix = np.clip(((pts[:, 0] - g["x0"]) / g["res"]).astype(int), 0, g["nx"] - 1)
    iy = np.clip(((pts[:, 1] - g["y0"]) / g["res"]).astype(int), 0, g["ny"] - 1)
    return pts[m[ix, iy]]


def _find_cube(P):
    comps = _components(_grid_mask(P.get("red", np.zeros((0, 3)))))
    if not comps:
        return None
    pts = _pts_in_comp(P["red"], comps[0])
    ztop = float(np.percentile(pts[:, 2], 95))
    top = pts[pts[:, 2] > ztop - 0.008]
    if len(top) < 5:
        top = pts
    xy = np.median(top[:, :2], 0)
    return {"xy": [float(xy[0]), float(xy[1])], "ztop": ztop, "n": int(len(pts))}


def _find_target(P):
    comps = _components(_grid_mask(P.get("purple", np.zeros((0, 3)))))
    if not comps:
        return None
    pts = _pts_in_comp(P["purple"], comps[0])
    xy = 0.5 * (pts[:, :2].min(0) + pts[:, :2].max(0))
    return {"xy": [float(xy[0]), float(xy[1])], "n": int(len(pts))}


def _find_pegs(P):
    """Tools = teal handle + grey shaft + pink end (hook bracket, ball or scoop pan).
    Returns dicts with handle centre, axis angle (handle->end), pink geometry in the tool frame and a type."""
    teal = P.get("teal", np.zeros((0, 3)))
    pink = P.get("pink", np.zeros((0, 3)))
    grey = P.get("grey", np.zeros((0, 3)))
    tcomps = [c for c in _components(_grid_mask(teal), 3) if len(c) < 400]
    pcomps = [_cells_xy(c) for c in _components(_grid_mask(pink), 3)]
    gxy = grey[:, :2]
    pegs = []
    for tc in tcomps:
        hp = _pts_in_comp(teal, tc)
        if len(hp) < 5:
            continue
        hzt = float(np.percentile(hp[:, 2], 95))
        top = hp[hp[:, 2] > hzt - 0.006]
        if len(top) < 5:
            top = hp
        hxy = 0.5 * (np.percentile(top[:, :2], 5, axis=0) + np.percentile(top[:, :2], 95, axis=0))
        best = None
        for pxy in pcomps:
            rel = pxy - hxy
            dmin = float(np.min(np.linalg.norm(rel, axis=1)))
            if dmin < 0.015 or dmin > 0.45:
                continue
            cen = rel.mean(0)
            a0 = cen / max(1e-6, float(np.linalg.norm(cen)))
            # grey shaft support between handle and pink, refine direction by angle search
            a = a0
            ng = 0
            if len(gxy):
                g = gxy - hxy
                gd = np.linalg.norm(g, axis=1)
                g = g[(gd > 0.015) & (gd < dmin + 0.01)]
                if len(g) >= 4:
                    base = math.atan2(a0[1], a0[0])
                    bestc = -1
                    for da in np.linspace(-0.5, 0.5, 51):
                        d = np.array([math.cos(base + da), math.sin(base + da)])
                        al = g @ d
                        la = np.abs(g[:, 0] * d[1] - g[:, 1] * d[0])
                        cnt = int(((al > 0) & (la < 0.008)).sum())
                        if cnt > bestc:
                            bestc, a = cnt, d
                    ng = bestc
            pal = rel @ a
            plat = rel[:, 1] * a[0] - rel[:, 0] * a[1]
            near = int(np.argmin(np.linalg.norm(rel, axis=1)))
            if abs(float(plat[near])) > 0.035:
                continue
            score = ng - 30.0 * dmin
            if best is None or score > best[0]:
                best = (score, a, pal, plat, ng, len(pxy))
        if best is None:
            continue
        score, a, pal, plat, ng, npk = best
        if ng < 3 and float(pal.min()) > 0.06:
            continue
        lat_ext = float(plat.max() - plat.min())
        al_ext = float(pal.max() - pal.min())
        res = GRID["res"]
        fill = npk * res * res / max(1e-6, (al_ext + res) * (lat_ext + res))
        if lat_ext < 0.045 and al_ext < 0.05:
            typ = "ball"
        elif fill > 0.5:
            typ = "scoop"
        else:
            typ = "hook"
        side = 1.0 if float(np.mean(plat)) >= 0 else -1.0
        pegs.append({"handle": [float(hxy[0]), float(hxy[1])], "axis": float(math.atan2(a[1], a[0])),
                     "type": typ, "side": side, "lat_ext": lat_ext, "lat_mean": float(np.mean(plat)),
                     "tip_along": float(pal.max()), "pink_along_min": float(pal.min()), "fill": float(fill),
                     "handle_ztop": hzt, "handle_cells": int(len(tc)), "pink_cells": int(npk), "grey": int(ng)})
    return pegs


def _find_yball(P):
    comps = _components(_grid_mask(P.get("yellow", np.zeros((0, 3)))), 3)
    if not comps:
        return None
    pts = _pts_in_comp(P["yellow"], comps[0])
    zt = float(pts[:, 2].max())
    xy = 0.5 * (pts[:, :2].min(0) + pts[:, :2].max(0))
    return {"xy": [float(xy[0]), float(xy[1])], "ztop": zt, "n": int(len(pts))}


def _find_hammers(P):
    """Hammer-like objects: slate-coloured block with tan handle points attached. Returns the block (grasp part)."""
    out = []
    tan = P.get("tan", np.zeros((0, 3)))
    for c in _components(_grid_mask(P.get("slate", np.zeros((0, 3)))), 4)[:4]:
        pts = _pts_in_comp(P["slate"], c)
        if len(pts) < 8:
            continue
        zt = float(np.percentile(pts[:, 2], 95))
        top = pts[pts[:, 2] > zt - 0.01]
        xy = np.median(top[:, :2], 0)
        axis = 0.0
        if len(tan):
            d = np.linalg.norm(tan[:, :2] - xy, axis=1)
            near = tan[d < 0.35]
            if len(near) >= 5:
                v = near[:, :2].mean(0) - xy
                axis = float(math.atan2(v[1], v[0]))
        out.append({"type": "hammer", "handle": [float(xy[0]), float(xy[1])], "axis": axis, "tip_along": 0.0,
                    "side": 1.0, "handle_ztop": zt, "pink_cells": 0, "n": int(len(pts))})
    return out


def _find_ramp(P):
    """Fit a plane to the ramp's (light blue) top surface; returns low-edge centre, uphill direction, slope."""
    pts = P.get("ramp", np.zeros((0, 3)))
    if len(pts) < 50:
        return None
    comps = _components(_grid_mask(pts), 20)
    if not comps:
        return None
    pts = _pts_in_comp(pts, comps[0])
    sel = pts
    coef = None
    for _ in range(4):
        A = np.concatenate([sel[:, :2], np.ones((len(sel), 1))], 1)
        coef = np.linalg.lstsq(A, sel[:, 2], rcond=None)[0]
        res = pts[:, 2] - (pts[:, :2] @ coef[:2] + coef[2])
        sel = pts[np.abs(res) < 0.008]
        if len(sel) < 30:
            return None
    g = np.array(coef[:2])
    slope = float(np.linalg.norm(g))
    if slope < 0.05:
        return None
    up = g / slope
    perp = np.array([-up[1], up[0]])
    al = sel[:, :2] @ up
    la = sel[:, :2] @ perp
    a0 = float(np.percentile(al, 1))
    l0 = float(np.median(la))
    low = up * a0 + perp * l0
    return {"low": [float(low[0]), float(low[1])], "up": [float(up[0]), float(up[1])], "slope": slope,
            "coef": [float(c) for c in coef], "zmax": float(sel[:, 2].max()), "n": int(len(sel))}


def _scene(frame):
    P = _frame_points(frame)
    return {"cube": _find_cube(P), "target": _find_target(P), "pegs": _find_pegs(P),
            "yball": _find_yball(P), "ramp": _find_ramp(P), "hammers": _find_hammers(P)}

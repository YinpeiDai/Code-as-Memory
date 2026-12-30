"""Front-camera scene perception from RGB + tool back-projection (no Gemini).

Finds the table plane, flat coloured markers (targets) and small elevated objects
(cube, button) using colour difference to the table and per-pixel world heights from
plus_pixel_to_position.
"""
import colorsys
import math

import cv2
import numpy as np

GRID_STRIDE = 8          # coarse sampling stride (pixels) for table plane / colour model
FLAT_TOL = 0.007         # |h| below this = on the table plane (m)
TARGET_TOL = 0.013       # flat-ish markers may be a few mm thick (m)
ELEV_MIN = 0.014         # h above this = elevated object point (m)
OBJ_MAX_H = 0.12         # small objects are lower than this (m)
TALL_H = 0.13            # robot/gripper points
MIN_COMP_PX = 12         # minimum connected component (pixels, full res)


def lab(img):
    return cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)


def color_name(rgb):
    r, g, b = [float(x) / 255.0 for x in rgb]
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    hd = h * 360
    if s < 0.22 or v < 0.15:
        if v > 0.75:
            return "white"
        if v < 0.25:
            return "black"
        return "gray"
    if hd < 15 or hd >= 340:
        return "red"
    if hd < 40:
        return "orange"
    if hd < 70:
        return "yellow"
    if hd < 165:
        return "green"
    if hd < 195:
        return "cyan"
    if hd < 260:
        return "blue"
    if hd < 300:
        return "purple"
    return "pink"


def color_match(name, want):
    if want is None:
        return True
    want = {"grey": "gray", "magenta": "pink"}.get(want, want)
    if name == want:
        return True
    near = {"red": {"pink", "orange"}, "pink": {"red", "purple"}, "orange": {"red", "yellow"},
            "yellow": {"orange"}, "green": {"cyan"}, "cyan": {"green", "blue"}, "blue": {"cyan", "purple"},
            "purple": {"blue", "pink"}}
    return name in near.get(want, set())


def grid_centroid(xy, cell=0.004):
    """Centroid of the area covered by xy points (removes perspective sampling-density bias)."""
    xy = np.asarray(xy, dtype=float)
    if len(xy) == 0:
        return np.zeros(2)
    cells = np.unique(np.floor(xy / cell).astype(np.int64), axis=0)
    return (cells.astype(float) + 0.5).mean(axis=0) * cell


def _cluster_xy(pts, eps):
    """Single-linkage clustering of Nx2 points; returns label array."""
    n = len(pts)
    lab_ = -np.ones(n, dtype=int)
    c = 0
    for i in range(n):
        if lab_[i] >= 0:
            continue
        stack = [i]
        lab_[i] = c
        while stack:
            j = stack.pop()
            d = np.linalg.norm(pts - pts[j], axis=1)
            nb = np.where((d < eps) & (lab_ < 0))[0]
            lab_[nb] = c
            stack.extend(nb.tolist())
        c += 1
    return lab_


class Scene:
    pass


def perceive(rb, want_cube_color=None, tag="scene"):
    """Return Scene with table_z, targets (list of dict), objects (list of dict)."""
    rb.observe()
    img = rb.images.get("front")
    if img is None:
        rb.log("perceive: no front image")
        return None
    H, W = img.shape[:2]
    rb.save_image("%s_front.png" % tag, img)
    if "wrist" in rb.images:
        rb.save_image("%s_wrist.png" % tag, rb.images["wrist"])
    S = GRID_STRIDE
    us = np.arange(S // 2, W, S)
    vs = np.arange(S // 2, H, S)
    uv = [(int(u), int(v)) for v in vs for u in us]
    P = rb.p2p("front", uv)
    valid = np.isfinite(P).all(axis=1)
    rb.log("perceive: grid %d px, valid %d, p2p calls %d (%.2fs total)" % (len(uv), valid.sum(), rb.p2p_calls, rb.p2p_time))
    if valid.sum() < 30:
        rb.log("perceive: too few valid back-projections")
        return None
    z = P[valid, 2]
    # table plane = dominant height level
    zr = np.clip(z, np.percentile(z, 1), np.percentile(z, 99))
    hist, edges = np.histogram(zr, bins=np.arange(zr.min() - 0.005, zr.max() + 0.01, 0.005))
    # table = highest height level holding a large share of the samples (floor lies below)
    strong = np.where(hist >= 0.25 * hist.max())[0]
    k = int(strong.max()) if len(strong) else int(np.argmax(hist))
    # take the local peak around k
    lo, hi = max(0, k - 1), min(len(hist), k + 2)
    k = lo + int(np.argmax(hist[lo:hi]))
    zc = 0.5 * (edges[k] + edges[k + 1])
    near = np.abs(z - zc) < 0.01
    table_z = float(np.median(z[near]))
    sc = Scene()
    sc.table_z = table_z
    gi = np.where(valid)[0]
    Hgt = np.full(len(uv), np.nan)
    Hgt[valid] = P[valid, 2] - table_z
    table_idx = gi[np.abs(Hgt[gi]) < FLAT_TOL]
    rb.log("perceive: table_z=%.4f table grid pts=%d" % (table_z, len(table_idx)))
    if len(table_idx) < 20:
        return None
    L = lab(img)
    tuv = np.array([uv[i] for i in table_idx])
    tcol = L[tuv[:, 1], tuv[:, 0]]
    tmed = np.median(tcol, axis=0)
    wts = np.array([0.3, 1.0, 1.0], dtype=np.float32)

    def cdist(arr):
        return np.sqrt((((arr - tmed) * wts) ** 2).sum(axis=-1))

    td = cdist(tcol)
    thr = float(max(18.0, 1.6 * np.percentile(td, 90)))
    D = cdist(L)
    # table region in image: convex hull of table-plane grid pixels (dilated a bit)
    hull = cv2.convexHull(tuv.astype(np.int32).reshape(-1, 1, 2))
    region = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(region, hull, 1)
    region = cv2.dilate(region, np.ones((2 * S + 1, 2 * S + 1), np.uint8))
    mask = ((D > thr) & (region > 0)).astype(np.uint8)
    # (no morphological opening: it erodes thin far-side ring edges)
    ncomp, labels, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    rb.log("perceive: colour thr=%.1f table Lab=%s comps=%d" % (thr, np.round(tmed, 1).tolist(), ncomp - 1))
    # homography pixel -> table xy from table-plane grid points
    Hm = None
    try:
        src = tuv.astype(np.float32)
        dst = P[table_idx, :2].astype(np.float32)
        Hm, _ = cv2.findHomography(src, dst, cv2.RANSAC, 0.01)
    except Exception as e:
        rb.log("homography failed", e)
    sc.H = Hm
    flat_parts = []   # (xy points Nx2, weight, rgb mean, u mean, pix coords)
    elev_pts = []     # list of (xyz, u, v, comp)
    rng = np.random.RandomState(0)
    comp_order = np.argsort(-stats[1:, cv2.CC_STAT_AREA]) + 1
    for ci in comp_order[:40]:
        area = int(stats[ci, cv2.CC_STAT_AREA])
        if area < MIN_COMP_PX:
            continue
        ys, xs = np.where(labels == ci)
        m = min(len(xs), 48 if area < 2000 else 64)
        sel = rng.choice(len(xs), m, replace=False)
        suv = [(int(xs[i]), int(ys[i])) for i in sel]
        Q = rb.p2p("front", suv)
        ok = np.isfinite(Q).all(axis=1)
        if ok.sum() < 3:
            continue
        h = Q[ok, 2] - table_z
        flat_frac = float(np.mean(np.abs(h) < TARGET_TOL))
        rgb = img[ys, xs].mean(axis=0)
        if flat_frac > 0.8 and Hm is not None:
            pix = np.stack([xs, ys], 1).astype(np.float32).reshape(-1, 1, 2)
            xy = cv2.perspectiveTransform(pix, Hm).reshape(-1, 2)
            flat_parts.append(dict(xy=xy, n=area, rgb=rgb, u=float(xs.mean()), v=float(ys.mean()), comp=int(ci)))
        else:
            okq = Q[ok]
            su = np.array(suv)[ok]
            fl = np.abs(h) < TARGET_TOL
            if fl.sum() >= 3:
                flat_parts.append(dict(xy=okq[fl, :2], n=area * float(fl.mean()), rgb=rgb,
                                       u=float(su[fl, 0].mean()), v=float(su[fl, 1].mean()), comp=int(ci)))
            ev = (h > ELEV_MIN) & (h < OBJ_MAX_H)
            for j in np.where(ev)[0]:
                elev_pts.append((okq[j], su[j][0], su[j][1], int(ci)))
    # ---- targets: merge flat parts that are close (ring pieces)
    targets = []
    if flat_parts:
        cxy = np.array([fp["xy"].mean(axis=0) for fp in flat_parts])
        labs = _cluster_xy(cxy, 0.045)
        for c in range(labs.max() + 1):
            idx = np.where(labs == c)[0]
            xy = np.concatenate([flat_parts[i]["xy"] for i in idx])
            n = sum(flat_parts[i]["n"] for i in idx)
            w = np.array([flat_parts[i]["n"] for i in idx], dtype=float)
            rgb = (np.array([flat_parts[i]["rgb"] for i in idx]) * w[:, None]).sum(0) / w.sum()
            u = float((np.array([flat_parts[i]["u"] for i in idx]) * w).sum() / w.sum())
            v = float((np.array([flat_parts[i]["v"] for i in idx]) * w).sum() / w.sum())
            ctr = grid_centroid(xy)
            rad = float(np.percentile(np.linalg.norm(xy - ctr, axis=1), 95))
            cname = color_name(rgb)
            Lm = float(cv2.cvtColor(np.uint8([[np.clip(rgb, 0, 255)]]), cv2.COLOR_RGB2LAB)[0, 0, 0])
            shadow = cname in ("black", "gray") and Lm < tmed[0]
            targets.append(dict(xy=ctr, n=float(n) * (0.2 if shadow else 1.0), rgb=rgb, color=cname, u=u, v=v,
                                radius=rad, shadow=shadow, comps=[flat_parts[i]["comp"] for i in idx]))
    targets.sort(key=lambda t: -t["n"])
    # ---- objects: cluster elevated points
    objects = []
    if elev_pts:
        xyz = np.array([e[0] for e in elev_pts])
        labs = _cluster_xy(xyz[:, :2], 0.03)
        for c in range(labs.max() + 1):
            idx = np.where(labs == c)[0]
            if len(idx) < 3:
                continue
            p = xyz[idx]
            ext = p[:, :2].max(0) - p[:, :2].min(0)
            comps = sorted(set(elev_pts[i][3] for i in idx))
            pix = np.concatenate([np.stack(np.where(labels == ci)[::-1], 1) for ci in comps])
            rgb = img[pix[:, 1], pix[:, 0]].mean(axis=0)
            hmax = float(np.percentile(p[:, 2] - table_z, 90))
            objects.append(dict(xy=p[:, :2].mean(0), hmax=hmax, ext=ext, n=len(idx), rgb=rgb,
                                color=color_name(rgb), comps=comps, pix=pix,
                                u=float(pix[:, 0].mean()), v=float(pix[:, 1].mean())))
    sc.targets = targets
    sc.objects = objects
    sc.img = img
    sc.labels = labels
    sc.thr = thr
    sc.tmed = tmed
    for t in targets[:6]:
        rb.log("  flat: xy=%s n=%.0f col=%s rgb=%s u=%.0f r=%.3f" % (np.round(t["xy"], 3).tolist(), t["n"], t["color"],
                                                                np.round(t["rgb"]).tolist(), t["u"], t["radius"]))
    for o in objects[:8]:
        rb.log("  elev: xy=%s hmax=%.3f ext=%s n=%d col=%s rgb=%s" % (np.round(o["xy"], 3).tolist(), o["hmax"],
                                                                  np.round(o["ext"], 3).tolist(), o["n"], o["color"],
                                                                  np.round(o["rgb"]).tolist()))
    return sc


def pick_cube(sc, want_color=None, exclude_xy=None):
    best, bs = None, -1e9
    for o in sc.objects:
        if not (0.012 < o["hmax"] < 0.10):
            continue
        if max(o["ext"]) > 0.10:
            continue
        s = 0.0
        if want_color is not None:
            s += 3.0 if color_match(o["color"], want_color) else -3.0
        s -= abs(o["hmax"] - 0.04) * 20
        s += min(o["n"], 20) * 0.05
        if exclude_xy is not None and np.linalg.norm(o["xy"] - exclude_xy) < 0.04:
            s -= 5
        if s > bs:
            best, bs = o, s
    return best


def refine_cube(rb, sc, cube):
    """Dense back-projection over the cube's pixels; returns (center_xyz, size, yaw, pix)."""
    pix = cube["pix"]
    rng = np.random.RandomState(1)
    m = min(len(pix), 160)
    sel = pix[rng.choice(len(pix), m, replace=False)]
    Q = rb.p2p("front", [(int(a), int(b)) for a, b in sel])
    ok = np.isfinite(Q).all(axis=1)
    Q = Q[ok]
    if len(Q) < 5:
        return None
    h = Q[:, 2] - sc.table_z
    keep = (h > 0.004) & (h < OBJ_MAX_H) & (np.linalg.norm(Q[:, :2] - cube["xy"], axis=1) < 0.06)
    Q, h = Q[keep], h[keep]
    if len(Q) < 5:
        return None
    hmax = float(np.percentile(h, 95))
    top = Q[h > hmax - 0.005]
    size = float(np.clip(hmax, 0.015, 0.08))
    yaw = None
    if len(top) >= 6:
        ctr = grid_centroid(top[:, :2], 0.003)
        rect = cv2.minAreaRect((top[:, :2] * 1000).astype(np.float32))
        yaw = math.radians(rect[2])
        rc = np.array(rect[0]) / 1000.0
        rw, rh = rect[1][0] / 1000.0, rect[1][1] / 1000.0
        # if the visible top face looks complete, use the rectangle centre
        if min(rw, rh) > 0.6 * size:
            ctr = rc
    else:
        ctr = Q[:, :2].mean(0)
    center = np.array([ctr[0], ctr[1], sc.table_z + size / 2.0])
    return center, size, yaw, sel


def pick_targets(sc, cube_xy=None, n_needed=2):
    cands = []
    for t in sc.targets:
        if t["n"] < 25 or t["radius"] > 0.15 or t.get("shadow"):
            continue
        if cube_xy is not None and np.linalg.norm(t["xy"] - cube_xy) < 0.045 and t["radius"] < 0.03:
            continue  # cube foot / shadow
        cands.append(t)
    return cands[:n_needed], cands

"""Depth-grid cube detection through plus_pixel_to_position, and image helpers."""
import math

import numpy as np

from util import log

MIN_H = 0.010   # object pixel must be this much above table (m)
MAX_H = 0.12    # and below this (excludes the arm)


def table_height(zs):
    zs = np.array([z for z in zs if z is not None and np.isfinite(z)])
    if len(zs) == 0:
        return None
    lo, hi = np.percentile(zs, 2), np.percentile(zs, 98)
    if hi - lo < 1e-3:
        return float(np.median(zs))
    bins = np.arange(lo - 0.0025, hi + 0.005, 0.005)
    hist, edges = np.histogram(zs, bins=bins)
    k = int(np.argmax(hist))
    sel = zs[(zs >= edges[k] - 0.004) & (zs <= edges[k + 1] + 0.004)]
    return float(np.median(sel))


def components(mask):
    import cv2
    n, lab = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    return n, lab


def detect_objects(robot, camera="front", size=256, stride=4, roi=None, label="front"):
    """Return (table_z, objs) where objs have world center, top z, height, pixels, yaw."""
    W = H = size
    us = list(range(stride // 2, W, stride))
    vs = list(range(stride // 2, H, stride))
    if roi is not None:
        u0, v0, u1, v1 = roi
        us = [u for u in us if u0 <= u <= u1]
        vs = [v for v in vs if v0 <= v <= v1]
    uvs = [(u, v) for v in vs for u in us]
    pts = robot.p2p(camera, uvs)
    nvalid = sum(p is not None for p in pts)
    log("%s grid: %d pixels, %d valid" % (label, len(uvs), nvalid))
    if nvalid < 20:
        return None, []
    zs = [p[2] for p in pts if p is not None]
    tz = table_height(zs)
    G = np.full((len(vs), len(us)), np.nan)
    P = np.full((len(vs), len(us), 3), np.nan)
    for idx, p in enumerate(pts):
        if p is None:
            continue
        i, k = divmod(idx, len(us))
        G[i, k] = p[2] - tz
        P[i, k] = p
    obj = (G > MIN_H) & (G < MAX_H)
    tall = G >= MAX_H
    n, lab = components(obj)
    import cv2
    tall_d = cv2.dilate(tall.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    cands = []
    for c in range(1, n):
        m = lab == c
        cnt = int(m.sum())
        xyz = P[m]
        ext = xyz[:, :2].max(0) - xyz[:, :2].min(0)
        touch_tall = bool((tall_d & m).any())
        ii, kk = np.nonzero(m)
        bbox = (us[kk.min()], vs[ii.min()], us[kk.max()], vs[ii.max()])
        cands.append({"cnt": cnt, "ext": ext, "touch_tall": touch_tall, "bbox": bbox,
                      "center0": xyz.mean(0)})
    log("%s: table_z=%.4f, %d raw components" % (label, tz, len(cands)))
    for c in cands:
        log("  comp cnt=%d ext=%s tall=%s bbox=%s c=%s" % (c["cnt"], np.round(c["ext"], 3), c["touch_tall"],
                                                          c["bbox"], np.round(c["center0"], 3)))
    # dense query inside (padded) candidate boxes, then cluster in world XY
    dense = {}
    for c in cands:
        if c["ext"].max() > 0.25:
            continue
        if c["touch_tall"] and c["ext"].max() > 0.07:
            continue
        u0, v0, u1, v1 = c["bbox"]
        pad = stride
        u0, v0 = max(0, u0 - pad), max(0, v0 - pad)
        u1, v1 = min(size - 1, u1 + pad), min(size - 1, v1 + pad)
        st = 1
        while ((u1 - u0) // st + 1) * ((v1 - v0) // st + 1) > 700:
            st += 1
        for v in range(v0, v1 + 1, st):
            for u in range(u0, u1 + 1, st):
                dense[(u, v)] = None
    keys = list(dense.keys())
    dpts = robot.p2p(camera, keys) if keys else []
    pts_ok, pix_ok = [], []
    for (u, v), p in zip(keys, dpts):
        if p is None:
            continue
        h = p[2] - tz
        if MIN_H < h < MAX_H:
            pts_ok.append(p)
            pix_ok.append((u, v))
    objs = cluster_xy(np.array(pts_ok) if pts_ok else np.zeros((0, 3)), pix_ok, tz)
    merged = objs
    for o in merged:
        o["touch_tall"] = False
        log("  OBJ center=%s h=%.3f ext=%s npix=%d yaw=%s" % (
            np.round(o["center"], 3), o["h"], np.round(o["ext"], 3), o["npix"],
            None if o["yaw"] is None else round(math.degrees(o["yaw"]), 1)))
    return tz, merged


def cluster_xy(pts, pix, tz, cell=0.005):
    """Connected components of point occupancy in world XY; returns object dicts."""
    import cv2
    if len(pts) < 3:
        return []
    xy = pts[:, :2]
    mn = xy.min(0) - 2 * cell
    ij = np.floor((xy - mn) / cell).astype(int)
    shape = ij.max(0) + 3
    if shape[0] * shape[1] > 4_000_000:
        return []
    occ = np.zeros((shape[0], shape[1]), np.uint8)
    occ[ij[:, 0], ij[:, 1]] = 1
    n, lab = cv2.connectedComponents(occ, connectivity=8)
    plab = lab[ij[:, 0], ij[:, 1]]
    objs = []
    for c in range(1, n):
        m = plab == c
        if m.sum() < 8:
            continue
        o = make_obj(pts[m], [pix[i] for i in np.nonzero(m)[0]], tz)
        if o is not None:
            objs.append(o)
    return objs


def make_obj(sel, pix, tz):
    hs = sel[:, 2] - tz
    top = float(np.percentile(hs, 90))
    topm = hs > top - 0.008
    toppts = sel[topm]
    center_xy = np.median(toppts[:, :2], axis=0) if len(toppts) >= 3 else np.median(sel[:, :2], axis=0)
    d = np.linalg.norm(toppts[:, :2] - center_xy, axis=1)
    keep = toppts[d < 0.05]
    if len(keep) >= 3:
        center_xy = keep[:, :2].mean(0)
    ext = sel[:, :2].max(0) - sel[:, :2].min(0)
    yaw = estimate_yaw(toppts[:, :2]) if len(toppts) >= 6 else None
    return {"center": np.array([center_xy[0], center_xy[1], tz + top / 2.0]),
            "top": tz + top, "h": top, "ext": ext, "npix": len(sel), "pix": pix,
            "yaw": yaw, "table_z": tz}


def refine_object(robot, camera, bbox, tz, size, stride, label):
    u0, v0, u1, v1 = bbox
    pad = stride
    u0, v0 = max(0, u0 - pad), max(0, v0 - pad)
    u1, v1 = min(size - 1, u1 + pad), min(size - 1, v1 + pad)
    # limit pixel count
    step = 1
    while ((u1 - u0) // step + 1) * ((v1 - v0) // step + 1) > 640:
        step += 1
    uvs = [(u, v) for v in range(v0, v1 + 1, step) for u in range(u0, u1 + 1, step)]
    pts = robot.p2p(camera, uvs)
    sel = []
    pix = []
    for (u, v), p in zip(uvs, pts):
        if p is None:
            continue
        h = p[2] - tz
        if MIN_H < h < MAX_H:
            sel.append(p)
            pix.append((u, v))
    if len(sel) < 3:
        return None
    sel = np.array(sel)
    hs = sel[:, 2] - tz
    top = float(np.percentile(hs, 90))
    topm = hs > top - 0.008
    toppts = sel[topm]
    center_xy = np.median(toppts[:, :2], axis=0) if len(toppts) >= 3 else np.median(sel[:, :2], axis=0)
    # robust: drop far outliers then mean
    d = np.linalg.norm(toppts[:, :2] - center_xy, axis=1)
    keep = toppts[d < 0.05]
    if len(keep) >= 3:
        center_xy = keep[:, :2].mean(0)
    ext = sel[:, :2].max(0) - sel[:, :2].min(0)
    yaw = estimate_yaw(toppts[:, :2]) if len(toppts) >= 6 else None
    return {"center": np.array([center_xy[0], center_xy[1], tz + top / 2.0]),
            "top": tz + top, "h": top, "ext": ext, "npix": len(sel), "pix": pix,
            "yaw": yaw, "table_z": tz, "step": step}


def estimate_yaw(xy):
    """Yaw (mod 90 deg, in [-45,45)) of a square footprint from points."""
    import cv2
    try:
        pts = (np.array(xy) * 1000.0).astype(np.float32)
        rect = cv2.minAreaRect(pts)
        ang = math.radians(rect[2])
        return (ang + math.pi / 4) % (math.pi / 2) - math.pi / 4
    except Exception:
        return None


def detect_near(robot, camera, xy_expect, tz, size=256, stride=6, radius=0.06, label="wrist"):
    """Detect objects with a camera and return the one closest to xy_expect (within radius)."""
    tz2, objs = detect_objects(robot, camera, size=size, stride=stride, label=label)
    best, bd = None, 1e9
    for o in objs:
        if abs(o["table_z"] - tz) > 0.03:
            continue
        d = float(np.linalg.norm(o["center"][:2] - np.array(xy_expect[:2])))
        if d < bd:
            best, bd = o, d
    if best is not None and bd <= radius:
        return best, bd, objs
    return None, bd, objs

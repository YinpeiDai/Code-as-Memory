"""Scene perception from the front camera: height map via pixel_to_position, components."""
import math
import numpy as np
import cv2
from scipy.spatial import cKDTree
from mcpio import log

FLAT_T = 0.010      # |h| below this = flat (table/targets)
ELEV_T = 0.014      # h above this = elevated object
ROBOT_T = 0.11      # h above this = robot (at start the arm is high)


def grid_pix(W, H, stride, roi=None, offset=None):
    u0, v0, u1, v1 = roi if roi else (0, 0, W, H)
    o = stride // 2 if offset is None else offset
    us = range(max(0, u0) + o, min(W, u1), stride)
    vs = range(max(0, v0) + o, min(H, v1), stride)
    return [(u, v) for v in vs for u in us]


def sample(robot, obs, cam, pix):
    pts = robot.p2p(obs.step_id, cam, pix)
    out = {}
    for (u, v), p in zip(pix, pts):
        if p is not None and np.all(np.isfinite(p)):
            out[(int(u), int(v))] = p
    return out


def table_z(samples):
    z = np.array([p[2] for p in samples.values()])
    if len(z) < 10:
        return 0.0, 0.0
    lo, hi = np.percentile(z, 1), np.percentile(z, 99)
    bins = np.arange(lo - 0.004, hi + 0.008, 0.004)
    if len(bins) < 3:
        return float(np.median(z)), 1.0
    hist, edges = np.histogram(z, bins)
    i = int(np.argmax(hist))
    zc = (edges[i] + edges[i + 1]) / 2
    near = z[np.abs(z - zc) < 0.01]
    zt = float(np.median(near)) if len(near) else float(zc)
    frac = float(np.mean(np.abs(z - zt) < 0.01))
    return zt, frac


def dense_from_samples(samples, W, H):
    """Nearest-neighbour fill of xyz for every pixel; also distance to nearest sample."""
    keys = np.array(list(samples.keys()), dtype=float)
    vals = np.array(list(samples.values()), dtype=float)
    tree = cKDTree(keys)
    uu, vv = np.meshgrid(np.arange(W), np.arange(H))
    q = np.stack([uu.ravel(), vv.ravel()], 1).astype(float)
    d, idx = tree.query(q)
    xyz = vals[idx].reshape(H, W, 3)
    dist = d.reshape(H, W)
    return xyz, dist


class Scene:
    pass


def lab_of(rgb):
    return cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)


def cdist(lab, ref, wl=0.5):
    d = lab - ref
    return np.sqrt((wl * d[..., 0]) ** 2 + d[..., 1] ** 2 + d[..., 2] ** 2)


def fill_holes(mask):
    m = np.pad(mask.astype(np.uint8), 1)
    h, w = m.shape
    ff = np.zeros((h + 2, w + 2), np.uint8)
    inv = m.copy()
    cv2.floodFill(inv, ff, (0, 0), 1)
    holes = (inv == 0)[1:-1, 1:-1]
    return mask | holes


def components(mask, min_area=6):
    n, lab, stats, cents = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        a = stats[i, cv2.CC_STAT_AREA]
        if a < min_area:
            continue
        x, y, w, h = stats[i, :4]
        out.append({"mask": lab == i, "area": int(a), "bbox": (int(x), int(y), int(x + w), int(y + h)),
                    "pc": (float(cents[i][0]), float(cents[i][1]))})
    return out


def perceive(robot, obs, cam="front", stride=4, prev_table=None, detail=True, cthr_scale=1.0, samples=None):
    """Build a Scene: table height, height map, flat + elevated components with world features."""
    S = Scene()
    rgb = obs.rgb.get(cam)
    if rgb is None:
        raise RuntimeError("no %s rgb" % cam)
    H, W = rgb.shape[:2]
    S.rgb, S.W, S.H = rgb, W, H
    samp = dict(samples) if samples else sample(robot, obs, cam, grid_pix(W, H, stride))
    if len(samp) < 20:
        raise RuntimeError("too few depth samples: %d" % len(samp))
    zt, frac = table_z(samp)
    if prev_table is not None and abs(zt - prev_table) > 0.03:
        log("table z jump", zt, "prev", prev_table, "-> keep prev")
        zt = prev_table
    S.zt, S.table_frac = zt, frac
    xyz, dist = dense_from_samples(samp, W, H)
    valid = dist <= stride * 1.5
    h = xyz[..., 2] - zt
    S.xyz, S.h, S.valid, S.samples = xyz, h, valid, samp
    lab = lab_of(rgb)
    S.lab = lab
    flat = valid & (np.abs(h) < FLAT_T)
    S.flat = flat
    if flat.sum() < 50:
        raise RuntimeError("no table pixels")
    ref = np.median(lab[flat], axis=0)
    d = cdist(lab, ref)
    df = d[flat]
    med = float(np.median(df))
    mad = float(np.median(np.abs(df - med))) + 1e-3
    thr = max(16.0, med + 6.0 * 1.4826 * mad) * cthr_scale
    S.table_lab, S.cthr = ref, thr
    out_mask = flat & (d > thr)
    k = np.ones((3, 3), np.uint8)
    out_mask = cv2.morphologyEx(out_mask.astype(np.uint8), cv2.MORPH_CLOSE, k).astype(bool)
    elev = valid & (h > ELEV_T) & (h < 0.6)
    high = valid & (h > ROBOT_T)
    high_d = cv2.dilate(high.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    S.elev, S.high = elev, high
    # elevated components (exclude ones touching robot)
    ecomps = []
    for c in components(elev & ~high, min_area=4):
        touch = (c["mask"] & high_d).sum()
        c["touch_robot"] = int(touch)
        c["kind"] = "elev"
        ecomps.append(c)
    # flat salient comps: outliers + holes filled; elevated comps touching outliers merge in
    od = cv2.dilate(out_mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    merged = out_mask.copy()
    for c in ecomps:
        if (c["mask"] & od).any():
            merged |= c["mask"]
    fm = fill_holes(merged)
    fm = fm & valid & ~high
    fm = cv2.morphologyEx(fm.astype(np.uint8), cv2.MORPH_OPEN, k).astype(bool)
    fcomps = []
    for c in components(fm, min_area=12):
        c["kind"] = "flat"
        # fraction of comp that is truly flat
        c["flat_frac"] = float((c["mask"] & flat).sum()) / max(1, c["area"])
        fcomps.append(c)
    S.ecomps, S.fcomps = ecomps, fcomps
    if detail:
        for c in ecomps + fcomps:
            world_features(robot, obs, S, c, cam)
    return S


def world_features(robot, obs, S, c, cam="front", max_pts=160):
    ys, xs = np.nonzero(c["mask"])
    n = len(xs)
    if n == 0:
        c["ok"] = False
        return
    idx = np.linspace(0, n - 1, min(n, max_pts)).astype(int)
    pix = [(int(xs[i]), int(ys[i])) for i in idx]
    # reuse existing exact samples if present
    need = [p for p in pix if p not in S.samples]
    if need:
        new = sample(robot, obs, cam, need)
        S.samples.update(new)
    pts = np.array([S.samples[p] for p in pix if p in S.samples])
    if len(pts) < 3:
        c["ok"] = False
        return
    hh = pts[:, 2] - S.zt
    if c["kind"] == "elev":
        keep = hh > 0.7 * ELEV_T
        if keep.sum() >= 3:
            pts, hh = pts[keep], hh[keep]
    c["pts"] = pts
    c["top_h"] = float(np.percentile(hh, 92))
    c["med_h"] = float(np.median(hh))
    if c["kind"] == "elev":
        top = pts[hh > c["top_h"] - 0.008]
        if len(top) < 3:
            top = pts
        cxy = np.median(top[:, :2], axis=0)
        c["top_pts"] = top
    else:
        sel = pts[np.abs(hh) < 0.01] if np.sum(np.abs(hh) < 0.01) >= 3 else pts
        cxy = np.mean(sel[:, :2], axis=0)
        try:
            cc = circle_center(robot, obs, S, c, cam)
            if cc is not None:
                c["circle"] = cc
                if np.linalg.norm(cc[:2] - cxy) < 0.04:
                    cxy = cc[:2]
        except Exception as e:
            log("circle fit error", e)
    c["xy"] = cxy
    r = np.linalg.norm(pts[:, :2] - cxy, axis=1)
    c["radius"] = float(np.percentile(r, 90))
    c["lab"] = np.median(S.lab[c["mask"]], axis=0)
    fm = c["mask"] & S.flat
    c["lab_flat"] = np.mean(S.lab[fm], axis=0) if fm.sum() >= 5 else c["lab"]
    c["ok"] = True


def circle_center(robot, obs, S, c, cam):
    """Fit a circle to the flat outer-contour points of a flat comp (world xy)."""
    cnts, _ = cv2.findContours(c["mask"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    cnt = max(cnts, key=len)[:, 0, :]
    if len(cnt) < 12:
        return None
    idx = np.linspace(0, len(cnt) - 1, min(len(cnt), 64)).astype(int)
    pix = [(int(cnt[i][0]), int(cnt[i][1])) for i in idx]
    need = [p for p in pix if p not in S.samples]
    if need:
        S.samples.update(sample(robot, obs, cam, need))
    pts = np.array([S.samples[p] for p in pix if p in S.samples])
    if len(pts) < 10:
        return None
    pts = pts[np.abs(pts[:, 2] - S.zt) < 0.008]
    if len(pts) < 10:
        return None
    x, y = pts[:, 0], pts[:, 1]
    A = np.stack([x, y, np.ones_like(x)], 1)
    b = x * x + y * y
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy = sol[0] / 2, sol[1] / 2
    r = math.sqrt(max(1e-9, sol[2] + cx * cx + cy * cy))
    res = np.abs(np.hypot(x - cx, y - cy) - r)
    if r < 0.01 or r > 0.2 or np.median(res) > 0.006:
        return None
    return np.array([cx, cy, r])


def cube_yaw(c):
    """Yaw (rad, mod 90deg) of a cube from its top-face points; None if unreliable."""
    top = c.get("top_pts")
    if top is None or len(top) < 8:
        return None
    xy = top[:, :2].astype(np.float32)
    (cx, cy), (w, h), ang = cv2.minAreaRect(xy * 1000.0)
    if w < 5 or h < 5:
        return None
    a = math.radians(ang)
    q = math.pi / 2
    return (a + q / 2) % q - q / 2


def describe(c):
    s = "%s area=%d pc=(%.0f,%.0f)" % (c.get("kind"), c["area"], c["pc"][0], c["pc"][1])
    if c.get("ok"):
        s += " xy=(%.3f,%.3f) r=%.3f top_h=%.3f med_h=%.3f lab=(%.0f,%.0f,%.0f)" % (
            c["xy"][0], c["xy"][1], c["radius"], c["top_h"], c["med_h"], *c["lab"])
    if "touch_robot" in c:
        s += " touch=%d" % c["touch_robot"]
    if "flat_frac" in c:
        s += " flat=%.2f" % c["flat_frac"]
    return s

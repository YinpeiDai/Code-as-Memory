"""Scene perception from RGB + back-projected depth (plus_pixel_to_position)."""
import math

import numpy as np

from util import rgb_to_lab, label_components, dilate, min_area_rect, single_linkage

OBJ_HMIN = 0.007      # m above table to count as object
OBJ_HMAX = 0.095      # above this: robot (cube/peg are lower)
FLAT_H = 0.005        # |h| below this: on table plane
COLOR_THR = 4.0       # table-colour outlier score
TCP_EXCL_R = 0.06     # exclude points around the gripper


class Thing:
    def __init__(self, kind, pts, uv, rgb, table_z):
        self.kind = kind
        self.pts = pts
        self.uv = uv
        self.rgb = rgb
        h = pts[:, 2] - table_z
        self.n = len(pts)
        self.hmax = float(np.percentile(h, 95)) if len(h) else 0.0
        if kind == "obj":
            top = h > 0.6 * self.hmax
            use = pts[top] if top.sum() >= 5 else pts
        else:
            use = pts
        c, dims, ang = min_area_rect(use[:, :2])
        self.xy = np.asarray(c, float)
        self.len, self.wid = dims
        self.angle = ang
        self.mean_xy = pts[:, :2].mean(0)
        self.color = np.median(rgb, 0) if len(rgb) else np.zeros(3)
        self.label = "unknown"

    def summary(self):
        return {"kind": self.kind, "label": self.label, "n": self.n,
                "xy": np.round(self.xy, 4).tolist(), "hmax": round(self.hmax, 4),
                "len": round(self.len, 4), "wid": round(self.wid, 4),
                "angle": round(self.angle, 3), "color": np.round(self.color).tolist(),
                "uv_mean": np.round(self.uv.mean(0), 1).tolist() if len(self.uv) else None}


def estimate_table_z(P, below_z=None):
    z = P[:, 2]
    z = z[np.isfinite(z)]
    if below_z is not None:
        z = z[z < below_z - 0.02]
    if len(z) < 10:
        return None
    lo, hi = np.percentile(z, 1), np.percentile(z, 99)
    bins = np.arange(lo - 0.003, hi + 0.006, 0.003)
    if len(bins) < 3:
        return float(np.median(z))
    hist, edges = np.histogram(z, bins)
    sm = np.convolve(hist, [1, 2, 1], "same")
    i = int(np.argmax(sm))
    zc = (edges[i] + edges[i + 1]) / 2
    sel = z[np.abs(z - zc) < 0.006]
    return float(np.median(sel)) if len(sel) else float(zc)


def classify_obj(t):
    h, L, W = t.hmax, t.len, max(t.wid, 0.004)
    if h < 0.013 and L > 0.03 and L / W < 2.0:
        return "plate"
    if L > 0.06 and L / W > 2.0 and h < 0.09:
        return "peg"
    if 0.012 < h < 0.09 and 0.01 < L < 0.10 and L / W < 1.9:
        return "cube"
    return "other"


def analyze(robot, obs, cam, table_z=None, stride=8, log=None, tag="", max_comps=18):
    """Return dict(table_z, objs, flats, grid_uv, grid_P, img) or None."""
    img = obs.front if cam == "front" else obs.wrist
    if img is None or obs.step_id is None:
        if log:
            log("analyze", cam, "no image or step_id")
        return None
    H, W = img.shape[:2]
    if getattr(robot, "bp_time", 0) > 1.0:
        stride = max(stride, 12)
    us = np.arange(stride // 2, W, stride)
    vs = np.arange(stride // 2, H, stride)
    UU, VV = np.meshgrid(us, vs)
    guv = np.stack([UU.ravel(), VV.ravel()], 1)
    P = robot.backproject(obs.step_id, cam, guv)
    valid = np.isfinite(P).all(1)
    if valid.sum() < 30:
        if log:
            log("analyze", cam, "too few valid points", int(valid.sum()))
        return None
    tcp = robot.pos if robot.state is not None else None
    if table_z is None:
        table_z = estimate_table_z(P[valid], below_z=tcp[2] if tcp is not None else None)
    if table_z is None:
        return None
    lab = rgb_to_lab(img)

    def robot_mask(Q):
        h = Q[:, 2] - table_z
        m = h > OBJ_HMAX
        if tcp is not None:
            dxy = np.linalg.norm(Q[:, :2] - tcp[:2], axis=1)
            m |= (dxy < TCP_EXCL_R) & (Q[:, 2] > tcp[2] - getattr(robot, "ee_off", 0.0) - 0.035)
        return m

    h = P[:, 2] - table_z
    on_t = valid & (np.abs(h) < 0.004)
    if on_t.sum() < 10:
        on_t = valid & (np.abs(h) < 0.01)
    tl = lab[guv[on_t, 1], guv[on_t, 0]]
    med = np.median(tl, 0)
    mad = np.median(np.abs(tl - med), 0) * 1.4826
    scale = np.maximum(mad * 1.5, np.array([10.0, 4.0, 4.0]))
    score = np.sqrt((((lab - med) / scale) ** 2).sum(-1))
    cmask = score > COLOR_THR
    # coarse elevated cells
    rob = robot_mask(np.nan_to_num(P, nan=-9))
    elev = valid & (h > OBJ_HMIN) & (h < OBJ_HMAX) & ~rob
    emask = np.zeros((H, W), bool)
    r = stride // 2
    for (u, v) in guv[elev]:
        emask[max(0, v - r):v + r, max(0, u - r):u + r] = True
    # exclude coarse cells that are surely robot/background from colour mask
    bad = valid & (rob | (h < -0.02))
    bmask = np.zeros((H, W), bool)
    for (u, v) in guv[bad]:
        bmask[max(0, v - r + 1):v + r - 1, max(0, u - r + 1):u + r - 1] = True
    cm = dilate(cmask, 1) & ~bmask
    full = cm | emask
    labs, n = label_components(full)
    comps = []
    for k in range(1, n + 1):
        ys, xs = np.nonzero(labs == k)
        if len(ys) < 6:
            continue
        has_elev = bool(emask[ys, xs].any())
        sc = float(np.mean(score[ys, xs]))
        pri = (1e6 if has_elev else 0.0) + sc * math.sqrt(len(ys))
        comps.append((pri, len(ys), xs, ys))
    comps.sort(key=lambda c: -c[0])
    comps = [(a, x, y) for _, a, x, y in comps[:max_comps]]
    all_P, all_uv = [], []
    for area, xs, ys in comps:
        s = 2 if area <= 4 * 160 else int(math.ceil(math.sqrt(area / 160.0)))
        keep = (xs % s == 0) & (ys % s == 0)
        if keep.sum() < 4:
            keep = np.ones(len(xs), bool)
        xs2, ys2 = xs[keep], ys[keep]
        if len(xs2) > 200:
            idx = np.linspace(0, len(xs2) - 1, 200).astype(int)
            xs2, ys2 = xs2[idx], ys2[idx]
        uv = np.stack([xs2, ys2], 1)
        Q = robot.backproject(obs.step_id, cam, uv)
        all_P.append(Q)
        all_uv.append(uv)
    if all_P:
        AP = np.concatenate(all_P)
        AU = np.concatenate(all_uv)
    else:
        AP = np.zeros((0, 3))
        AU = np.zeros((0, 2), int)
    ok = np.isfinite(AP).all(1)
    AP, AU = AP[ok], AU[ok]
    hh = AP[:, 2] - table_z
    rob2 = robot_mask(AP)
    is_obj = (hh > OBJ_HMIN) & (hh < OBJ_HMAX) & ~rob2
    is_flat = (np.abs(hh) < FLAT_H) & ~rob2 & cmask[AU[:, 1], AU[:, 0]] if len(AU) else np.zeros(0, bool)
    objs, flats = [], []
    allQ = np.concatenate([P[valid], AP]) if len(AP) else P[valid]
    hq = allQ[:, 2] - table_z
    tall = (hq > OBJ_HMAX) & (hq < 0.25)
    if tcp is not None:
        tall &= np.linalg.norm(allQ[:, :2] - tcp[:2], axis=1) > TCP_EXCL_R + 0.03
    tall_xy = allQ[tall, :2]
    if is_obj.sum() >= 4:
        lab_o = single_linkage(AP[is_obj], 0.02)
        Po, Uo = AP[is_obj], AU[is_obj]
        for k in range(lab_o.max() + 1):
            m = lab_o == k
            if m.sum() < 4:
                continue
            t = Thing("obj", Po[m], Uo[m], img[Uo[m, 1], Uo[m, 0]].astype(float), table_z)
            t.label = classify_obj(t)
            if len(tall_xy):
                dmin = np.min(np.linalg.norm(tall_xy[None, :, :] - Po[m][::3, None, :2], axis=2))
                if dmin < 0.015:
                    t.label = "tall_base"
            objs.append(t)
    if is_flat.sum() >= 4:
        lab_f = single_linkage(AP[is_flat, :2], 0.02)
        Pf, Uf = AP[is_flat], AU[is_flat]
        for k in range(lab_f.max() + 1):
            m = lab_f == k
            if m.sum() < 4:
                continue
            t = Thing("flat", Pf[m], Uf[m], img[Uf[m, 1], Uf[m, 0]].astype(float), table_z)
            flats.append(t)
    objs.sort(key=lambda t: -t.n)
    flats.sort(key=lambda t: -t.n)
    res = {"cam": cam, "table_z": table_z, "objs": objs, "flats": flats, "grid_uv": guv,
           "grid_P": P, "img": img, "table_lab": med, "table_scale": scale, "cmask": cmask,
           "step_id": obs.step_id}
    if log:
        log("analyze", cam, tag, "table_z=%.4f" % table_z, "valid=%d" % valid.sum(),
            "comps=%d" % len(comps), "bp_calls=%d" % robot.ncalls_bp)
        for t in objs[:8]:
            log("   obj", t.summary())
        for t in flats[:6]:
            log("   flat", t.summary())
    return res


COLOR_WORDS = {"red": (200, 30, 30), "green": (30, 170, 50), "blue": (30, 60, 200),
               "yellow": (220, 200, 30), "purple": (130, 40, 170), "orange": (230, 120, 20),
               "pink": (230, 120, 170), "cyan": (30, 200, 200), "white": (235, 235, 235),
               "black": (25, 25, 25), "brown": (120, 70, 30), "gray": (128, 128, 128),
               "grey": (128, 128, 128)}
PREFERRED_COLOR = None


def color_dist(c, ref):
    from util import rgb_to_lab
    a = rgb_to_lab(np.array([[c]], float))[0, 0]
    b = rgb_to_lab(np.array([[ref]], float))[0, 0]
    return float(np.linalg.norm((a - b) * np.array([0.5, 1, 1])))


def pick_cube(objs, near=None, max_dist=None):
    c = [t for t in objs if t.label == "cube"]
    if near is not None:
        def d(t):
            return float(np.linalg.norm(t.xy - near[:2]))
        if max_dist is not None:
            c = [t for t in c if d(t) < max_dist]
            if not c:
                c = [t for t in objs if t.label != "peg" and d(t) < max_dist and t.hmax > 0.01]
        c.sort(key=d)
        return c[0] if c else None
    if not c:
        c = [t for t in objs if t.label == "other" and t.hmax > 0.012 and t.len < 0.12]
    if not c:
        return None

    def score(t):
        side = t.hmax
        sq = abs(t.len - t.wid) + abs(t.len - side)
        sat = float(np.max(t.color) - np.min(t.color)) / 255.0
        sc = t.n * 0.002 - sq * 10 + sat
        if PREFERRED_COLOR is not None:
            sc -= color_dist(t.color, PREFERRED_COLOR) / 20.0
        return sc
    c.sort(key=lambda t: -score(t))
    return c[0]


def pick_peg(objs, near=None, max_dist=None):
    c = [t for t in objs if t.label == "peg"]
    if near is not None:
        c = [t for t in c if max_dist is None or np.linalg.norm(t.xy - near[:2]) < max_dist]
        c.sort(key=lambda t: np.linalg.norm(t.xy - near[:2]))
        return c[0] if c else None
    c.sort(key=lambda t: -t.n)
    return c[0] if c else None


def pick_goal(flats, objs=None, cube=None):
    c = [t for t in flats if 0.015 <= t.len <= 0.4 and t.n >= 5]
    if objs:
        c += [t for t in objs if t.label == "plate" and t.len <= 0.4]
    if not c:
        return None
    best = max(c, key=lambda t: t.n)
    if best.kind != "flat":
        return best
    # merge fragments of the same target (grazing views split rings into arcs)
    parts = [best]
    for t in flats:
        if t is best or t.kind != "flat" or t.n < 3:
            continue
        if np.linalg.norm(t.xy - best.xy) < 0.06 and color_dist(t.color, best.color) < 60:
            parts.append(t)
    if len(parts) == 1:
        return best
    try:
        m = Thing("flat", np.concatenate([p.pts for p in parts]), np.concatenate([p.uv for p in parts]),
                  np.concatenate([p.rgb for p in parts]), float(np.median(best.pts[:, 2]) - best.hmax * 0))
        m.hmax = best.hmax
        m.label = best.label
        if m.len <= 0.4:
            return m
    except Exception:
        pass
    return best


def fit_projection(uv, P):
    """DLT 3x4 projection from correspondences; returns (M, rms_px) or (None, inf)."""
    ok = np.isfinite(P).all(1)
    uv, P = np.asarray(uv, float)[ok], P[ok]
    if len(P) < 12:
        return None, float("inf")
    if np.linalg.matrix_rank(np.c_[P, np.ones(len(P))] - 0, tol=1e-3) < 4:
        return None, float("inf")
    mu, sd = P.mean(0), P.std() + 1e-9
    Pn = (P - mu) / sd
    mu2, sd2 = uv.mean(0), uv.std() + 1e-9
    un = (uv - mu2) / sd2
    A = []
    for (u, v), (X, Y, Z) in zip(un, Pn):
        A.append([X, Y, Z, 1, 0, 0, 0, 0, -u * X, -u * Y, -u * Z, -u])
        A.append([0, 0, 0, 0, X, Y, Z, 1, -v * X, -v * Y, -v * Z, -v])
    A = np.array(A)
    _, _, Vt = np.linalg.svd(A)
    Mn = Vt[-1].reshape(3, 4)
    T = np.array([[1 / sd, 0, 0, -mu[0] / sd], [0, 1 / sd, 0, -mu[1] / sd],
                  [0, 0, 1 / sd, -mu[2] / sd], [0, 0, 0, 1]])
    Ti = np.array([[sd2, 0, mu2[0]], [0, sd2, mu2[1]], [0, 0, 1]])
    M = Ti @ Mn @ T
    pr = project(M, P)
    rms = float(np.sqrt(np.nanmean(((pr - uv) ** 2).sum(1))))
    return M, rms


def project(M, X):
    X = np.atleast_2d(X)
    h = np.c_[X, np.ones(len(X))] @ M.T
    return h[:, :2] / h[:, 2:3]

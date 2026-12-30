"""Scene perception from front/wrist RGB + world points (depth fit or pixel_to_position samples)."""
import math
import time

import numpy as np

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None

from mcpio import log, log_exc

# ---------------------------------------------------------------- tunables (untested blind guesses)
ELEV_MIN = 0.007      # m above table to call a point "elevated"
ELEV_MAX = 0.11       # m above table; higher is robot
FLAT_TOL = 0.005      # |h| below this is table-level
EE_EXCL = 0.085       # m: exclude points this close to the EE (the gripper)
SAT_MIN = 80          # saturation (0-255) to call a pixel coloured

COLOR_HUES = {  # OpenCV hue (0-180)
    "red": 0, "orange": 14, "yellow": 28, "green": 60, "cyan": 92, "blue": 115,
    "purple": 140, "pink": 163,
}
SYNONYM = {"violet": "purple", "magenta": "pink", "teal": "cyan", "lime": "green", "navy": "blue",
           "grey": "gray", "golden": "yellow", "gold": "yellow", "brown": "orange"}


def rgb2hsv(rgb):
    rgb = np.asarray(rgb, dtype=np.uint8)
    if cv2 is not None:
        return cv2.cvtColor(rgb.reshape(-1, 1, 3) if rgb.ndim == 2 else rgb, cv2.COLOR_RGB2HSV).reshape(rgb.shape).astype(float)
    r, g, b = [rgb[..., i].astype(float) / 255 for i in range(3)]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    d = mx - mn + 1e-9
    h = np.where(mx == r, (g - b) / d % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 30
    s = np.where(mx > 0, (mx - mn) / (mx + 1e-9), 0) * 255
    return np.stack([h, s, mx * 255], -1)


def rgb2lab(rgb):
    rgb = np.asarray(rgb, dtype=np.uint8)
    if cv2 is not None:
        shp = rgb.shape
        return cv2.cvtColor(rgb.reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(shp).astype(float)
    return rgb.astype(float)


def hue_dist(a, b):
    d = abs(a - b) % 180
    return min(d, 180 - d)


def color_name(h, s, v):
    if v < 45:
        return "black"
    if s < 55:
        return "white" if v > 165 else "gray"
    best, bd = None, 1e9
    for n, hh in COLOR_HUES.items():
        d = hue_dist(h, hh)
        if d < bd:
            best, bd = n, d
    return best


def circ_median_hue(hs):
    hs = np.asarray(hs, dtype=float)
    if hs.size == 0:
        return 0.0
    ang = hs / 180.0 * 2 * math.pi
    m = math.atan2(np.mean(np.sin(ang)), np.mean(np.cos(ang)))
    return (m / (2 * math.pi) * 180.0) % 180.0


# ---------------------------------------------------------------- dense points

class PointSource:
    """Obtains world points for camera pixels (u=column, v=row) via the MCP tool, with optional
    linear depth model X = C + d * A @ [u, v, 1] fitted to tool samples."""

    def __init__(self, robot):
        self.robot = robot
        self.models = {}

    def fit_depth_model(self, obs, cam):
        dep = obs.depth.get(cam)
        rgb = obs.rgb.get(cam)
        if dep is None or rgb is None:
            return None
        dep = np.squeeze(dep)
        if dep.ndim != 2:
            return None
        H, W = dep.shape
        good = np.isfinite(dep) & (dep > 0)
        if good.mean() < 0.3:
            return None
        rng = np.random.default_rng(0)
        vs, us = np.nonzero(good)
        idx = rng.choice(len(us), size=min(64, len(us)), replace=False)
        pix = [(float(us[i]), float(vs[i])) for i in idx]
        pts = self.robot.p2w(obs, cam, pix, radius=0)
        rows, X = [], []
        for (u, v), p in zip(pix, pts):
            if p is not None:
                rows.append((u, v, dep[int(v), int(u)]))
                X.append(p)
        if len(rows) < 16:
            return None
        rows = np.array(rows)
        X = np.array(X)
        best = None
        for swap in (False, True):
            u = rows[:, 1] if swap else rows[:, 0]
            v = rows[:, 0] if swap else rows[:, 1]
            d = rows[:, 2]
            # X = C + d*(a0*u + a1*v + a2)  -> unknowns C(3), A(3x3)
            M = np.stack([np.ones_like(d), d * u, d * v, d], 1)  # per axis: X_k = c_k + A_k0 du + A_k1 dv + A_k2 d
            coef, *_ = np.linalg.lstsq(M, X, rcond=None)
            res = np.linalg.norm(M @ coef - X, axis=1)
            score = np.median(res)
            if best is None or score < best[0]:
                best = (score, np.percentile(res, 90), swap, coef)
        med, p90, swap, coef = best
        log("depth model fit cam=%s med_res=%.4f p90=%.4f swap=%s" % (cam, med, p90, swap))
        if med < 0.004 and p90 < 0.012:
            return (swap, coef)
        return None

    def dense_from_model(self, dep, model):
        swap, coef = model
        dep = np.squeeze(dep)
        H, W = dep.shape
        vv, uu = np.mgrid[0:H, 0:W].astype(float)
        if swap:
            uu, vv = vv, uu
        d = dep
        M = np.stack([np.ones_like(d), d * uu, d * vv, d], -1)
        P = M @ coef
        bad = ~(np.isfinite(dep) & (dep > 0))
        P[bad] = np.nan
        return P

    def points(self, obs, cam, step=4, use_model=True):
        """Return (P_s HxWx3, U_s, V_s, rgb_s, mode). Grid sampled when no depth model."""
        rgb = obs.rgb.get(cam)
        if rgb is None:
            return None
        H, W = rgb.shape[:2]
        if use_model:
            try:
                key = cam
                if cam == "front" and key in self.models:
                    model = self.models[key]
                else:
                    model = self.fit_depth_model(obs, cam)
                    if cam == "front":
                        self.models[key] = model
                if model is not None and obs.depth.get(cam) is not None:
                    P = self.dense_from_model(obs.depth[cam], model)
                    if P.shape[:2] == (H, W):
                        vv, uu = np.mgrid[0:H, 0:W]
                        return P, uu, vv, rgb, "dense"
            except Exception:
                log_exc("depth model")
        vs = np.arange(step // 2, H, step)
        us = np.arange(step // 2, W, step)
        VV, UU = np.meshgrid(vs, us, indexing="ij")
        pix = [(float(u), float(v)) for u, v in zip(UU.ravel(), VV.ravel())]
        pts = self.robot.p2w(obs, cam, pix, radius=0)
        P = np.full((len(vs), len(us), 3), np.nan)
        for i, p in enumerate(pts):
            if p is not None:
                P[i // len(us), i % len(us)] = p
        return P, UU, VV, rgb[VV, UU], "grid%d" % step


# ---------------------------------------------------------------- scene analysis

def estimate_table_z(P):
    z = P[..., 2].ravel()
    z = z[np.isfinite(z)]
    if z.size < 20:
        return None
    lo, hi = np.percentile(z, 1), np.percentile(z, 99)
    bins = np.arange(lo - 0.002, hi + 0.004, 0.002)
    if len(bins) < 3:
        return float(np.median(z))
    hist, edges = np.histogram(z, bins=bins)
    mx = hist.max()
    # table = highest strong horizontal plane (floor may also be visible far below)
    strong = np.nonzero(hist >= max(0.25 * mx, 20))[0]
    i = int(strong.max()) if strong.size else int(np.argmax(hist))
    # step to the local maximum near i
    lo_i, hi_i = max(0, i - 2), min(len(hist), i + 3)
    i = lo_i + int(np.argmax(hist[lo_i:hi_i]))
    c = 0.5 * (edges[i] + edges[i + 1])
    sel = z[np.abs(z - c) < 0.004]
    return float(np.median(sel)) if sel.size else float(c)


def min_area_rect(xy):
    if xy.shape[0] < 3:
        return (0.0, 0.0, 0.0)
    if cv2 is not None:
        (cx, cy), (w, l), ang = cv2.minAreaRect((xy * 1000).astype(np.float32))
        return (w / 1000.0, l / 1000.0, math.radians(ang))
    c = xy - xy.mean(0)
    u, s, vt = np.linalg.svd(c, full_matrices=False)
    ang = math.atan2(vt[0, 1], vt[0, 0])
    proj = c @ vt.T
    return (float(np.ptp(proj[:, 0])), float(np.ptp(proj[:, 1])), ang)


def components(mask, min_area):
    mask = mask.astype(np.uint8)
    if cv2 is not None:
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        out = []
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] >= min_area:
                out.append(lab == i)
        return out
    # simple BFS fallback
    H, W = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    out = []
    for y in range(H):
        for x in range(W):
            if mask[y, x] and not seen[y, x]:
                stack = [(y, x)]
                seen[y, x] = True
                comp = []
                while stack:
                    a, b = stack.pop()
                    comp.append((a, b))
                    for da in (-1, 0, 1):
                        for db in (-1, 0, 1):
                            aa, bb = a + da, b + db
                            if 0 <= aa < H and 0 <= bb < W and mask[aa, bb] and not seen[aa, bb]:
                                seen[aa, bb] = True
                                stack.append((aa, bb))
                if len(comp) >= min_area:
                    m = np.zeros((H, W), bool)
                    for a, b in comp:
                        m[a, b] = True
                    out.append(m)
    return out


def dilate(mask, r=1):
    if cv2 is not None:
        k = np.ones((2 * r + 1, 2 * r + 1), np.uint8)
        return cv2.dilate(mask.astype(np.uint8), k) > 0
    m = mask.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            m |= np.roll(np.roll(mask, dy, 0), dx, 1)
    return m


def describe_points(pts, hsv_pix, table_z):
    """Object descriptor from its elevated points (N,3) and their HSV (N,3)."""
    z = pts[:, 2]
    top = float(np.percentile(z, 95))
    topm = z > top - 0.008
    tp = pts[topm]
    cxy = np.median(tp[:, :2], 0)
    w, l, ang = min_area_rect(tp[:, :2])
    hs = hsv_pix[topm] if hsv_pix is not None and len(hsv_pix) == len(pts) else hsv_pix
    if hs is None or len(hs) == 0:
        hs = hsv_pix
    sat = hs[:, 1] > SAT_MIN
    if sat.sum() >= max(2, 0.3 * len(hs)):
        h = circ_median_hue(hs[sat, 0])
        s = float(np.median(hs[sat, 1]))
        v = float(np.median(hs[sat, 2]))
    else:
        h = circ_median_hue(hs[:, 0])
        s = float(np.median(hs[:, 1]))
        v = float(np.median(hs[:, 2]))
    allxy = pts[:, :2]
    W2, L2, _ = min_area_rect(allxy)
    return {
        "top_z": top, "height": top - table_z, "center": np.array([cxy[0], cxy[1], top]),
        "top_dims": (w, l), "yaw": ang, "foot_dims": (W2, L2), "hsv": (h, s, v),
        "color": color_name(h, s, v), "n": int(len(pts)), "sat_frac": float(sat.mean()),
    }


class Scene:
    def __init__(self):
        self.table_z = None
        self.objects = []    # elevated
        self.flats = []      # flat coloured
        self.mode = None
        self.ee_near = None  # min distance of any point to EE (frame check)
        self.P = None


def analyze(src, obs, ee_pos, cam="front", step=4, refine=True, table_z=None):
    t0 = time.time()
    sc = Scene()
    res = src.points(obs, cam, step=step)
    if res is None:
        log("analyze: no rgb for", cam)
        return sc
    P, UU, VV, rgb_s, mode = res
    sc.mode = mode
    sc.P = P
    valid = np.all(np.isfinite(P), -1)
    if valid.sum() < 30:
        log("analyze: too few valid points", int(valid.sum()))
        return sc
    tz = estimate_table_z(P) if table_z is None else table_z
    sc.table_z = tz
    h = P[..., 2] - tz
    h = np.where(valid, h, np.nan)
    ee = np.asarray(ee_pos, float)
    dee = np.linalg.norm(np.where(valid[..., None], P, 1e3) - ee, axis=-1)
    # also exclude a vertical column under the EE (fingers when EE is the hand frame)
    with np.errstate(invalid="ignore"):
        dxy = np.linalg.norm(np.where(valid[..., None], P, 1e3)[..., :2] - ee[:2], axis=-1)
        col_bot = max(tz + 0.05, ee[2] - 0.13)
        incol = (dxy < 0.055) & (P[..., 2] > col_bot) & (P[..., 2] < ee[2] + 0.1)
    dee = np.where(incol, 0.0, dee)
    sc.ee_near = float(np.nanmin(dee)) if np.isfinite(dee).any() else None
    hsv_s = rgb2hsv(rgb_s)
    lab_s = rgb2lab(rgb_s)
    with np.errstate(invalid="ignore"):
        flat = valid & (np.abs(h) < FLAT_TOL)
        elev = valid & (h > ELEV_MIN) & (h < ELEV_MAX) & (dee > EE_EXCL)
        high = valid & ((h >= ELEV_MAX) | (dee <= EE_EXCL))
    if flat.sum() > 10:
        tab_lab = np.median(lab_s[flat], 0)
        tab_hsv = np.median(hsv_s[flat], 0)
    else:
        tab_lab = np.median(lab_s.reshape(-1, 3), 0)
        tab_hsv = np.median(hsv_s.reshape(-1, 3), 0)
    labd = np.linalg.norm(lab_s - tab_lab, axis=-1)
    dense = mode == "dense"
    min_area = 10 if dense else 1
    # --- elevated objects
    comps = components(elev, min_area)
    comps.sort(key=lambda m: -m.sum())
    for m in comps[:12]:
        border = dilate(m, 1) & ~m
        hf = float((border & high).sum()) / max(1, border.sum())
        pts = P[m]
        hs = hsv_s[m]
        if not dense and refine:
            try:
                pts, hs = refine_component(src, obs, cam, m, UU, VV, tz, ee)
            except Exception:
                log_exc("refine")
                pts, hs = P[m], hsv_s[m]
        if pts is None or len(pts) < 2:
            continue
        d = describe_points(pts, hs, tz)
        d["high_border"] = hf
        d["pix"] = (float(np.mean(UU[m])), float(np.mean(VV[m])))
        d["area"] = int(m.sum())
        if hf > 0.35 and d["height"] > 0.05:
            d["robotlike"] = True
        else:
            d["robotlike"] = False
        sc.objects.append(d)
    # --- flat coloured regions (target)
    with np.errstate(invalid="ignore"):
        fc = flat & (hsv_s[..., 1] > SAT_MIN) & (labd > 22)
        fc |= flat & (labd > 45)
    fcomps = components(fc, 6 if dense else 1)
    fcomps.sort(key=lambda m: -m.sum())
    for m in fcomps[:8]:
        pts = P[m]
        hs = hsv_s[m]
        nred = int(sum(1 for x in hs if x[1] > SAT_MIN and hue_dist(x[0], 0) < 10))
        nsat = int((hs[:, 1] > SAT_MIN).sum())
        cxy = np.median(pts[:, :2], 0)
        ext = np.ptp(pts[:, :2], 0) if len(pts) > 1 else np.zeros(2)
        hh = circ_median_hue(hs[hs[:, 1] > SAT_MIN, 0]) if nsat else 0.0
        sc.flats.append({"center": np.array([cxy[0], cxy[1], tz]), "n": int(m.sum()), "nred": nred,
                         "nsat": nsat, "ext": ext, "hue": hh, "color": color_name(hh, 200, 200) if nsat else "white",
                         "pix": (float(np.mean(UU[m])), float(np.mean(VV[m])))})
    log("analyze cam=%s mode=%s table_z=%.4f ee_near=%s nobj=%d nflat=%d dt=%.1fs tab_hsv=%s" % (
        cam, mode, tz, None if sc.ee_near is None else round(sc.ee_near, 3), len(sc.objects), len(sc.flats),
        time.time() - t0, np.round(tab_hsv, 0).tolist()))
    for d in sc.objects:
        log("  obj color=%s hsv=%s h=%.3f top=%s foot=%s c=%s n=%d area=%d hb=%.2f robot=%s pix=%s" % (
            d["color"], np.round(d["hsv"], 0).tolist(), d["height"], np.round(d["top_dims"], 3).tolist(),
            np.round(d["foot_dims"], 3).tolist(), np.round(d["center"], 3).tolist(), d["n"], d["area"],
            d["high_border"], d["robotlike"], np.round(d["pix"], 0).tolist()))
    for f in sc.flats:
        log("  flat color=%s n=%d nred=%d nsat=%d ext=%s c=%s pix=%s" % (
            f["color"], f["n"], f["nred"], f["nsat"], np.round(f["ext"], 3).tolist(),
            np.round(f["center"], 3).tolist(), np.round(f["pix"], 0).tolist()))
    return sc


def refine_component(src, obs, cam, m, UU, VV, tz, ee):
    """Sample full-resolution pixels around a grid component."""
    us = UU[m]
    vs = VV[m]
    gstep = int(UU[0, 1] - UU[0, 0]) if UU.shape[1] > 1 else 4
    u0, u1 = int(us.min()) - gstep, int(us.max()) + gstep
    v0, v1 = int(vs.min()) - gstep, int(vs.max()) + gstep
    rgb = obs.rgb[cam]
    H, W = rgb.shape[:2]
    u0, v0 = max(0, u0), max(0, v0)
    u1, v1 = min(W - 1, u1), min(H - 1, v1)
    area = (u1 - u0 + 1) * (v1 - v0 + 1)
    st = 1 if area <= 700 else (2 if area <= 2800 else 3)
    pix = [(float(u), float(v)) for v in range(v0, v1 + 1, st) for u in range(u0, u1 + 1, st)]
    pix = pix[:1600]
    pts = src.robot.p2w(obs, cam, pix, radius=0)
    keep, hsvl = [], []
    hsv = rgb2hsv(rgb)
    for (u, v), p in zip(pix, pts):
        if p is None:
            continue
        hh = p[2] - tz
        if ELEV_MIN < hh < ELEV_MAX and np.linalg.norm(p - ee) > EE_EXCL:
            keep.append(p)
            hsvl.append(hsv[int(v), int(u)])
    if len(keep) < 2:
        return P_fallback(m, UU, VV)
    return np.array(keep), np.array(hsvl)


def P_fallback(m, UU, VV):
    return None, None


def norm_color(word):
    w = word.lower()
    return SYNONYM.get(w, w)


def cube_like(d):
    hgt = d["height"]
    tw, tl = d["top_dims"]
    fw, fl = d["foot_dims"]
    big = max(tw, tl)
    fbig = max(fw, fl)
    return 0.012 < hgt < 0.075 and big < 0.085 and fbig <= 1.35 * big + 0.012


def match_color(d, cname):
    if cname is None:
        return 0.0
    cname = norm_color(cname)
    if d["color"] == cname:
        return 1.0
    if cname in COLOR_HUES and d["hsv"][1] > 60:
        hd = hue_dist(d["hsv"][0], COLOR_HUES[cname])
        return max(0.0, 1.0 - hd / 30.0) * 0.8
    if cname in ("white", "gray", "black") and d["color"] in ("white", "gray", "black"):
        return 0.5
    return 0.0


def pick_cube(sc, cname, near=None, blacklist=()):
    cands = []
    for d in sc.objects:
        if d.get("robotlike"):
            continue
        if any(np.linalg.norm(d["center"][:2] - np.asarray(b)[:2]) < 0.02 for b in blacklist):
            continue
        s = match_color(d, cname) * 3.0 + (1.5 if cube_like(d) else 0.0) + min(d["n"], 60) / 1200.0
        if near is not None:
            s -= min(1.0, np.linalg.norm(d["center"][:2] - np.asarray(near)[:2]) / 0.3) * 0.3
        cands.append((s, d))
    cands.sort(key=lambda x: -x[0])
    if not cands:
        return None
    s, d = cands[0]
    if cname is not None and match_color(d, cname) < 0.3:
        log("pick_cube: best candidate has weak colour match", d["color"], "wanted", cname)
    return d


def pick_target(sc, cube=None):
    best, bs = None, -1
    for f in sc.flats:
        if cube is not None and np.linalg.norm(f["center"][:2] - cube["center"][:2]) < 0.025 and f["n"] < 30:
            continue  # likely the cube's own base / reflection
        s = f["nred"] * 1.0 + f["nsat"] * 0.3 + f["n"] * 0.1
        if s > bs:
            best, bs = f, s
    return best


def pick_button(sc, cube, cname, target=None):
    best, bs = None, -1e9
    if cube is None:
        ref_h = 0.04
    else:
        ref_h = cube["height"]
    for d in sc.objects:
        if d.get("robotlike"):
            continue
        if cube is not None and np.linalg.norm(d["center"][:2] - cube["center"][:2]) < 0.03:
            continue
        s = 0.0
        cl = cube_like(d)
        same_size = abs(d["height"] - ref_h) < 0.008 and max(d["top_dims"]) < 0.06
        if not cl or not same_size:
            s += 2.0
        if match_color(d, cname) < 0.3:
            s += 0.5
        s += min(d["n"], 100) / 1000.0
        if s > bs:
            best, bs = d, s
    if bs < 2.0:
        # no clearly non-cube object: maybe a flat button; prefer a flat coloured region that is not the target
        fb, fs = None, 0
        for f in sc.flats:
            if target is not None and np.linalg.norm(f["center"][:2] - target["center"][:2]) < 0.06:
                continue
            if cube is not None and np.linalg.norm(f["center"][:2] - cube["center"][:2]) < 0.04:
                continue
            if any(np.linalg.norm(f["center"][:2] - d["center"][:2]) < 0.04 for d in sc.objects):
                continue
            if f["nsat"] >= 8 and f["nsat"] > fs:
                fb, fs = f, f["nsat"]
        if fb is not None:
            log("pick_button: using flat region as button", np.round(fb["center"], 3).tolist())
            return {"center": np.array(fb["center"], float), "color": fb["color"], "height": 0.0, "flat": True}
    return best

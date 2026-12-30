"""RGB-D perception without known calibration format.

World points per pixel come from a linear model X = C + d * M [u, v, 1] fitted to
plus_pixel_to_position samples (d = decoded depth image value), or, if no depth image
fits, from a sparse grid of plus_pixel_to_position queries.
"""
import colorsys
import math
import time

import numpy as np

from mcpio import log

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None
try:
    from scipy import ndimage
except Exception:  # pragma: no cover
    ndimage = None

CELL = 0.005          # top-down grid cell (m)
OBJ_MIN_H = 0.007     # min height above table for object points
OBJ_MAX_H = 0.20      # max height above table for object points

COLOR_WORDS = ["red", "green", "blue", "yellow", "orange", "purple", "pink", "cyan", "magenta",
               "white", "black", "gray", "grey", "brown", "violet", "teal"]


# ----------------------------------------------------------------------------- colors
def color_name(rgb):
    r, g, b = [float(x) / 255.0 for x in rgb[:3]]
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    h *= 360
    if v < 0.18:
        return "black"
    if s < 0.28:
        if v > 0.75:
            return "white"
        return "gray"
    if h < 14 or h >= 340:
        if v < 0.45 and s < 0.7:
            return "brown"
        return "red"
    if h < 40:
        if v < 0.55:
            return "brown"
        return "orange"
    if h < 70:
        return "yellow"
    if h < 160:
        return "green"
    if h < 195:
        return "cyan"
    if h < 255:
        return "blue"
    if h < 290:
        return "purple"
    return "pink"


SYNONYM = {"grey": "gray", "violet": "purple", "magenta": "pink", "teal": "cyan"}


def norm_color(c):
    return SYNONYM.get(c, c)


def color_match(name, want):
    want = norm_color(want)
    if name == want:
        return 1.0
    close = {("pink", "purple"), ("purple", "pink"), ("red", "pink"), ("pink", "red"),
             ("orange", "red"), ("red", "orange"), ("orange", "yellow"), ("yellow", "orange"),
             ("cyan", "blue"), ("blue", "cyan"), ("cyan", "green"), ("green", "cyan"),
             ("purple", "blue"), ("blue", "purple"), ("brown", "red"), ("brown", "orange")}
    return 0.35 if (name, want) in close else 0.0


# ----------------------------------------------------------------------------- camera models
def fit_depth_model(robot, cam, depth, n_side=8, swap=False):
    """Fit X = C + d * M [u,v,1] to tool samples. Returns (params, median_residual) or None."""
    H, W = depth.shape[:2]
    us = np.linspace(W * 0.06, W * 0.94, n_side)
    vs = np.linspace(H * 0.06, H * 0.94, n_side)
    uv = [(float(u), float(v)) for v in vs for u in us]
    # nudge to integer pixels
    uv = [(round(u), round(v)) for u, v in uv]
    X = robot.pixels_to_world(cam, uv)
    return _fit_from_samples(depth, uv, X, swap)


def _fit_from_samples(depth, uv, X, swap=False):
    H, W = depth.shape[:2]
    rows, tg = [], []
    for (u, v), x in zip(uv, X):
        if not np.all(np.isfinite(x)):
            continue
        uu, vv = (v, u) if swap else (u, v)
        ui, vi = int(min(W - 1, max(0, round(uu)))), int(min(H - 1, max(0, round(vv))))
        d = float(depth[vi, ui])
        if not np.isfinite(d) or d <= 0:
            continue
        rows.append([1.0, d * u, d * v, d])
        tg.append(x)
    if len(rows) < 12:
        return None
    A = np.array(rows)
    T = np.array(tg)
    P, *_ = np.linalg.lstsq(A, T, rcond=None)
    res = np.linalg.norm(A @ P - T, axis=1)
    # refit without outliers
    keep = res < max(0.01, np.median(res) * 3)
    if keep.sum() >= 12:
        P, *_ = np.linalg.lstsq(A[keep], T[keep], rcond=None)
        res = np.linalg.norm(A @ P - T, axis=1)
    return P, float(np.median(res)), int(len(rows))


def apply_depth_model(P, depth):
    H, W = depth.shape[:2]
    v, u = np.mgrid[0:H, 0:W].astype(float)
    d = depth.astype(float)
    F = np.stack([np.ones_like(d), d * u, d * v, d], axis=-1)
    X = F @ P
    bad = ~np.isfinite(d) | (d <= 0)
    X[bad] = np.nan
    return X


class CloudSource:
    """Gives per-pixel world points for a camera at the robot's current observation."""

    def __init__(self, robot):
        self.robot = robot
        self.models = {}   # cam -> (depth index hint)

    def cloud(self, cam, images, grid_stride=5):
        """Returns (XYZ HxWx3 with NaN, rgb HxWx3) or (None, None)."""
        rgb = images["rgb"].get(cam)
        if rgb is None:
            if images["all_rgb"]:
                rgb = images["all_rgb"][0 if cam == "front" else min(1, len(images["all_rgb"]) - 1)]
            else:
                return None, None
        H, W = rgb.shape[:2]
        cands = []
        for c, arr in images.get("all_depth", []):
            if arr is None or arr.ndim != 2:
                continue
            if c is not None and c != cam:
                continue
            cands.append(arr)
        # also unnamed depth candidates of same size (order guess)
        best = None
        if cands:
            # sample tool once, reuse for all candidates
            n_side = 8
            us = np.linspace(W * 0.06, W * 0.94, n_side)
            vs = np.linspace(H * 0.06, H * 0.94, n_side)
            uv = [(int(round(u)), int(round(v))) for v in vs for u in us]
            X = self.robot.pixels_to_world(cam, uv)
            nvalid = int(np.isfinite(X).all(axis=1).sum())
            for ci, arr in enumerate(cands):
                if arr.shape[:2] != (H, W):
                    try:
                        if cv2 is None:
                            continue
                        arr = cv2.resize(arr.astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST).astype(float)
                    except Exception:
                        continue
                for swap in (False, True):
                    r = _fit_from_samples(arr, uv, X, swap)
                    if r is None:
                        continue
                    P, med, n = r
                    if best is None or med < best[1]:
                        best = (P, med, n, arr, swap, ci)
            if best is not None:
                log("depth model cam=%s cand=%d swap=%s median_res=%.4f n=%d valid=%d" % (
                    cam, best[5], best[4], best[1], best[2], nvalid))
        if best is not None and best[1] < 0.006:
            if best[4] and not getattr(self, "_swapped", False):
                # tool uses (u=row, v=col): switch convention and refit once
                log("pixel convention swapped (u=row); refitting")
                self.robot.uv_swap = not self.robot.uv_swap
                self._swapped = True
                return self.cloud(cam, images, grid_stride)
            if not best[4]:
                XYZ = apply_depth_model(best[0], best[3])
                return XYZ, rgb
        # fallback: coarse grid of tool queries, then dense sampling around raised pixels
        return self.sparse_cloud(cam, rgb, H, W), rgb

    def sparse_cloud(self, cam, rgb, H, W, coarse=6, fine=2):
        t0 = time.time()
        XYZ = np.full((H, W, 3), np.nan)
        uv = [(u, v) for v in range(coarse // 2, H, coarse) for u in range(coarse // 2, W, coarse)]
        X = self.robot.pixels_to_world(cam, uv)
        for (u, v), x in zip(uv, X):
            XYZ[v, u] = x
        zt = table_height(XYZ, self.robot.pos[2] if self.robot.pos is not None else None)
        raised = np.zeros((H, W), bool)
        for (u, v), x in zip(uv, X):
            if np.all(np.isfinite(x)) and OBJ_MIN_H * 0.7 < x[2] - zt < OBJ_MAX_H:
                raised[max(0, v - coarse):v + coarse + 1, max(0, u - coarse):u + coarse + 1] = True
        # also densify saturated pixels whose colour differs from the table's dominant colour
        try:
            tab = [color_name(rgb[v, u]) for (u, v), x in zip(uv, X)
                   if np.all(np.isfinite(x)) and abs(x[2] - zt) < 0.006]
            if tab:
                tcol = max(set(tab), key=tab.count)
                odd = np.zeros((H, W), bool)
                for nm in ["red", "orange", "yellow", "green", "cyan", "blue", "purple", "pink"]:
                    if nm != tcol:
                        odd |= color_mask(rgb, nm)
                if odd.mean() < 0.25:
                    raised |= ndimage.binary_dilation(odd, iterations=2)
        except Exception as e:
            log("sparse colour densify failed", repr(e)[:200])
        uv2 = [(u, v) for v in range(0, H, fine) for u in range(0, W, fine)
               if raised[v, u] and not np.isfinite(XYZ[v, u, 0])]
        if len(uv2) > 6000:
            uv2 = uv2[:: int(math.ceil(len(uv2) / 6000))]
        if uv2:
            X2 = self.robot.pixels_to_world(cam, uv2)
            for (u, v), x in zip(uv2, X2):
                XYZ[v, u] = x
        # nearest fill within the raised region (<= fine px)
        try:
            have = np.isfinite(XYZ[..., 0])
            dist, (iv, iu) = ndimage.distance_transform_edt(~have, return_indices=True)
            fill = (~have) & raised & (dist <= fine)
            XYZ[fill] = XYZ[iv[fill], iu[fill]]
        except Exception as e:
            log("fill failed", repr(e)[:200])
        log("sparse cloud cam=%s coarse=%d fine_pts=%d t=%.1fs" % (cam, len(uv), len(uv2), time.time() - t0))
        return XYZ


# ----------------------------------------------------------------------------- scene analysis
def table_height(XYZ, tcp_z=None):
    """Dominant horizontal plane height. With tcp_z, search only 2..70 cm below the gripper."""
    z = XYZ[..., 2]
    z = z[np.isfinite(z)]
    if tcp_z is not None and np.isfinite(tcp_z):
        lo, hi = tcp_z - 0.70, tcp_z - 0.02
    else:
        lo, hi = -0.3, 0.5
    z = z[(z > lo) & (z < hi)]
    if z.size < 50:
        return 0.0 if tcp_z is None else float(tcp_z - 0.2)
    hist, edges = np.histogram(z, bins=np.arange(lo, hi + 0.002, 0.002))
    i = int(np.argmax(hist))
    sel = z[(z >= edges[i] - 0.002) & (z <= edges[i + 1] + 0.002)]
    return float(np.median(sel))


def flat_patches(XYZ, rgb, z_table, min_cells=10):
    """Saturated colour patches lying on the table plane (flat buttons/markers), excluding the
    table's own dominant colour. Returns list of dicts {cx, cy, color, n}."""
    out = []
    try:
        if rgb is None or rgb.shape[:2] != XYZ.shape[:2] or ndimage is None:
            return out
        P = XYZ.reshape(-1, 3)
        C = rgb.reshape(-1, 3)
        ok = np.isfinite(P).all(axis=1)
        hz = np.where(ok, P[:, 2] - z_table, np.nan)
        on = ok & (np.abs(hz) < 0.006)
        if on.sum() < 50:
            return out
        names = {}
        for nm in ["red", "orange", "yellow", "green", "cyan", "blue", "purple", "pink", "brown", "white", "black", "gray"]:
            names[nm] = color_mask(rgb, nm).reshape(-1)
        counts = {nm: int((m & on).sum()) for nm, m in names.items()}
        table_col = max(counts.items(), key=lambda kv: kv[1])[0]
        for nm in ["red", "orange", "yellow", "green", "cyan", "blue", "purple", "pink", "white", "black"]:
            if nm == table_col:
                continue
            m = names[nm] & on
            if m.sum() < min_cells:
                continue
            Q = P[m]
            x0, y0 = Q[:, 0].min() - 2 * CELL, Q[:, 1].min() - 2 * CELL
            gi = ((Q[:, 0] - x0) / CELL).astype(int)
            gj = ((Q[:, 1] - y0) / CELL).astype(int)
            nx, ny = gi.max() + 3, gj.max() + 3
            if nx * ny > 4_000_000:
                continue
            occ = np.zeros((nx, ny), bool)
            occ[gi, gj] = True
            lab, nl = ndimage.label(ndimage.binary_closing(occ, np.ones((3, 3))) | occ, structure=np.ones((3, 3)))
            for li in range(1, nl + 1):
                ii, jj = np.nonzero((lab == li) & occ)
                if ii.size < min_cells:
                    continue
                xs, ys = x0 + (ii + 0.5) * CELL, y0 + (jj + 0.5) * CELL
                ext = max(np.ptp(xs), np.ptp(ys)) + CELL
                if ext > 0.15:
                    continue
                out.append({"cx": float(xs.mean()), "cy": float(ys.mean()), "color": nm, "n": int(ii.size),
                            "ext": float(ext)})
        out.sort(key=lambda d: -d["n"])
    except Exception as e:
        log("flat_patches error", repr(e)[:200])
    return out


class Comp:
    def __init__(self, **kw):
        self.__dict__.update(kw)

    def brief(self):
        return ("comp#%d c=(%.3f,%.3f) h=%.3f all=%.3fx%.3f top=%.3fx%.3f ang=%.0f col=%s(%.2f) n=%d cube=%.2f" % (
            self.idx, self.cx, self.cy, self.h, self.all_w, self.all_l, self.top_w, self.top_l,
            self.top_ang, self.color, self.color_frac, self.ncells, self.cube_score))


def _min_rect(xy):
    """(cx, cy, w, l, angle_deg, dir_of_w(unit 2d)) of points (N,2) in metres, w <= l."""
    if xy.shape[0] < 3 or cv2 is None:
        c = xy.mean(axis=0) if xy.shape[0] else np.zeros(2)
        return float(c[0]), float(c[1]), CELL, CELL, 0.0, np.array([1.0, 0.0])
    pts = (xy * 1000.0).astype(np.float32)
    (cx, cy), (a, b), ang = cv2.minAreaRect(pts)
    # cv2: side 'a' along direction ang
    t = math.radians(ang)
    da = np.array([math.cos(t), math.sin(t)])
    db = np.array([-math.sin(t), math.cos(t)])
    a, b = a / 1000.0 + CELL, b / 1000.0 + CELL
    if a <= b:
        w, l, dw = a, b, da
    else:
        w, l, dw = b, a, db
    return cx / 1000.0, cy / 1000.0, w, l, ang, dw


def analyze(XYZ, rgb, exclude=None, roi=None, z_table=None, tcp_z=None):
    """Top-down components of objects above the table.

    exclude: list of (center xyz, radius_xy, z_above) regions to drop (robot hand).
    Returns (z_table, comps, grid dict)."""
    if z_table is None:
        z_table = table_height(XYZ, tcp_z)
    H, W = XYZ.shape[:2]
    P = XYZ.reshape(-1, 3)
    C = rgb.reshape(-1, 3)[: P.shape[0]] if rgb.shape[:2] == (H, W) else np.zeros_like(P)
    ok = np.isfinite(P).all(axis=1)
    hz = P[:, 2] - z_table
    near = ok & (np.abs(hz) < 0.012)
    min_h = OBJ_MIN_H
    if near.sum() > 100:
        sig = 1.4826 * float(np.median(np.abs(hz[near] - np.median(hz[near]))))
        min_h = float(min(0.016, max(OBJ_MIN_H, 3.5 * sig)))
        if min_h > OBJ_MIN_H + 1e-4:
            log("table noise sigma=%.4f -> object min height %.4f" % (sig, min_h))
    ok &= (hz > min_h) & (hz < OBJ_MAX_H)
    if roi is not None:
        x0, x1, y0, y1 = roi
        ok &= (P[:, 0] > x0) & (P[:, 0] < x1) & (P[:, 1] > y0) & (P[:, 1] < y1)
    if exclude:
        for (c, r, zabove) in exclude:
            dxy = np.hypot(P[:, 0] - c[0], P[:, 1] - c[1])
            ok &= ~((dxy < r) & (P[:, 2] > c[2] - zabove))
    P = P[ok]
    C = C[ok]
    hz = hz[ok]
    if P.shape[0] < 5:
        return z_table, [], None
    x0, y0 = P[:, 0].min() - 2 * CELL, P[:, 1].min() - 2 * CELL
    gi = ((P[:, 0] - x0) / CELL).astype(int)
    gj = ((P[:, 1] - y0) / CELL).astype(int)
    nx, ny = gi.max() + 3, gj.max() + 3
    if nx * ny > 4_000_000:
        return z_table, [], None
    hmax = np.full((nx, ny), -1.0)
    cnt = np.zeros((nx, ny), dtype=int)
    order = np.argsort(hz)   # later (higher) overwrite
    cidx = np.full((nx, ny), -1, dtype=int)
    hmax[gi[order], gj[order]] = hz[order]
    cidx[gi[order], gj[order]] = order
    np.add.at(cnt, (gi, gj), 1)
    occ = cnt > 0
    if ndimage is None:
        return z_table, [], None
    occ_c = ndimage.binary_closing(occ, structure=np.ones((3, 3)), iterations=1) | occ
    lab, nl = ndimage.label(occ_c, structure=np.ones((3, 3)))
    comps = []
    for li in range(1, nl + 1):
        m = (lab == li) & occ
        ncells = int(m.sum())
        if ncells < 6:
            continue
        ii, jj = np.nonzero(m)
        hs = hmax[ii, jj]
        h = float(np.percentile(hs, 95))
        xy = np.stack([x0 + (ii + 0.5) * CELL, y0 + (jj + 0.5) * CELL], axis=1)
        top = hs > h - 0.008
        if top.sum() < 3:
            top = hs >= np.percentile(hs, 70)
        acx, acy, aw, al, _aang, _adw = _min_rect(xy)
        tcx, tcy, tw, tl, tang, tdw = _min_rect(xy[top])
        cols = C[cidx[ii[top], jj[top]]]
        names = [color_name(c) for c in cols]
        uniq = {}
        for nm in names:
            uniq[nm] = uniq.get(nm, 0) + 1
        best = max(uniq.items(), key=lambda kv: kv[1])
        med = np.median(cols, axis=0)
        s_all = max(aw, al)
        ratio_top = max(tw, tl) / max(s_all, 1e-6)
        cube = (math.exp(-((h - s_all) / 0.015) ** 2) * math.exp(-((aw - al) / 0.015) ** 2)
                * (1.0 if 0.018 < s_all < 0.075 else 0.2) * min(1.0, ratio_top / 0.6))
        comps.append(Comp(idx=len(comps), label=li, cx=float(np.mean(xy[:, 0])), cy=float(np.mean(xy[:, 1])),
                          tcx=tcx, tcy=tcy, h=h, all_w=aw, all_l=al, top_w=tw, top_l=tl, top_ang=tang,
                          top_dir_w=tdw, color=best[0], color_frac=best[1] / max(1, len(names)),
                          color_hist=uniq, median_rgb=[int(x) for x in med], ncells=ncells, cube_score=cube,
                          cells_xy=xy, cells_h=hs))
    return z_table, comps, {"x0": x0, "y0": y0, "hmax": hmax, "occ": occ}


def color_fraction(comp, want):
    tot = sum(comp.color_hist.values())
    s = 0.0
    for nm, n in comp.color_hist.items():
        s += n * color_match(nm, want)
    return s / max(1, tot)


def local_top(comp_list_or_cells, center, radius=0.06):
    """Top-surface rectangle of grid cells within radius of center (xy)."""
    xy = comp_list_or_cells["xy"]
    hs = comp_list_or_cells["h"]
    d = np.hypot(xy[:, 0] - center[0], xy[:, 1] - center[1])
    m = d < radius
    if m.sum() < 4:
        return None
    xy, hs = xy[m], hs[m]
    h = float(np.percentile(hs, 95))
    top = hs > h - 0.008
    cx, cy, w, l, ang, dw = _min_rect(xy[top])
    return {"cx": cx, "cy": cy, "w": w, "l": l, "ang": ang, "dir_w": dw, "h": h, "n": int(m.sum()),
            "ntop": int(top.sum())}


def color_mask(rgb, want):
    """Boolean HxW mask of pixels whose colour name matches `want` (vectorised HSV)."""
    want = norm_color(want)
    a = rgb.astype(float) / 255.0
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    mx = a.max(axis=-1)
    mn = a.min(axis=-1)
    v = mx
    s = np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0)
    d = np.maximum(mx - mn, 1e-6)
    h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60.0
    sat = (s >= 0.28) & (v >= 0.18)
    if want == "red":
        return sat & ((h < 14) | (h >= 340)) & ~((v < 0.45) & (s < 0.7))
    if want == "orange":
        return sat & (h >= 14) & (h < 40) & (v >= 0.55)
    if want == "yellow":
        return sat & (h >= 40) & (h < 70)
    if want == "green":
        return sat & (h >= 70) & (h < 160)
    if want == "cyan":
        return sat & (h >= 160) & (h < 195)
    if want == "blue":
        return sat & (h >= 195) & (h < 255)
    if want == "purple":
        return sat & (h >= 255) & (h < 290)
    if want == "pink":
        return sat & (h >= 290) & (h < 340)
    if want == "brown":
        return sat & (((h < 40) & (v < 0.55)) | (((h < 14) | (h >= 340)) & (v < 0.45)))
    if want == "white":
        return (s < 0.28) & (v > 0.75)
    if want == "black":
        return v < 0.18
    if want == "gray":
        return (s < 0.28) & (v >= 0.18) & (v <= 0.75)
    return np.zeros(rgb.shape[:2], bool)


def color_clusters(XYZ, rgb, z_table, want, exclude=None, max_h=0.12):
    """3D clusters of `want`-coloured points above the table. Returns list of dicts sorted by score."""
    if rgb is None or XYZ is None or rgb.shape[:2] != XYZ.shape[:2]:
        return []
    m = color_mask(rgb, want)
    P = XYZ[m]
    ok = np.isfinite(P).all(axis=1)
    P = P[ok]
    if P.shape[0] < 4:
        return []
    hz = P[:, 2] - z_table
    keep = (hz > 0.003) & (hz < max_h)
    if exclude:
        for (c, r, zabove) in exclude:
            dxy = np.hypot(P[:, 0] - c[0], P[:, 1] - c[1])
            keep &= ~((dxy < r) & (P[:, 2] > c[2] - zabove))
    P, hz = P[keep], hz[keep]
    if P.shape[0] < 4 or ndimage is None:
        return []
    x0, y0 = P[:, 0].min() - 2 * CELL, P[:, 1].min() - 2 * CELL
    gi = ((P[:, 0] - x0) / CELL).astype(int)
    gj = ((P[:, 1] - y0) / CELL).astype(int)
    nx, ny = gi.max() + 3, gj.max() + 3
    if nx * ny > 4_000_000:
        return []
    occ = np.zeros((nx, ny), bool)
    occ[gi, gj] = True
    occ_c = ndimage.binary_dilation(occ, structure=np.ones((3, 3)))
    lab, nl = ndimage.label(occ_c, structure=np.ones((3, 3)))
    pl = lab[gi, gj]
    out = []
    for li in range(1, nl + 1):
        sel = pl == li
        n = int(sel.sum())
        if n < 4:
            continue
        Q, hq = P[sel], hz[sel]
        top = float(np.percentile(hq, 95))
        tsel = hq > top - 0.008
        if tsel.sum() >= 4:
            cx, cy = np.median(Q[tsel, 0]), np.median(Q[tsel, 1])
        else:
            cx, cy = np.median(Q[:, 0]), np.median(Q[:, 1])
        ext = float(max(np.ptp(Q[:, 0]), np.ptp(Q[:, 1])))
        cubeish = math.exp(-((ext - top) / 0.025) ** 2)
        score = n * (0.4 + 0.6 * cubeish) * (1.0 if 0.012 < top < 0.09 else 0.3)
        out.append({"cx": float(cx), "cy": float(cy), "top": top, "n": n, "ext": ext, "score": score})
    out.sort(key=lambda d: -d["score"])
    return out


def pixel_clusters(rgb, want, min_px=6):
    """2D connected components of a colour in an image: list of (area, (u, v) centroid)."""
    m = color_mask(rgb, want)
    if ndimage is None or m.sum() < min_px:
        return []
    lab, nl = ndimage.label(m)
    out = []
    for li in range(1, nl + 1):
        vv, uu = np.nonzero(lab == li)
        if vv.size >= min_px:
            out.append((int(vv.size), (float(uu.mean()), float(vv.mean()))))
    out.sort(key=lambda t: -t[0])
    return out

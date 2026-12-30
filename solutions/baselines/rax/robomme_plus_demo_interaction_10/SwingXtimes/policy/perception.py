"""Pure-numpy perception helpers for SwingXtimes (front + wrist RGB)."""
import numpy as np

COLORS = ("red", "green", "blue")


def color_mask(rgb, color):
    rgb = rgb.astype(np.int32)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    if color == "red":
        return (r > 90) & (g < 0.35 * r) & (b < 0.35 * r)
    if color == "green":
        return (g > 90) & (r < 0.45 * g) & (b < 0.45 * g)
    if color == "blue":
        return (b > 90) & (r < 0.45 * b) & (g < 0.45 * b)
    raise ValueError(color)


def white_mask(rgb, vmin=120, smax=40):
    rgb = rgb.astype(np.int32)
    mx = rgb.max(-1)
    mn = rgb.min(-1)
    return (mx - mn < smax) & (mx > vmin)


def label(mask):
    """4-connected components; returns list of (ys, xs) arrays sorted by size desc."""
    H, W = mask.shape
    lab = np.zeros((H, W), np.int32)
    comps = []
    ys0, xs0 = np.nonzero(mask)
    n = 0
    for y0, x0 in zip(ys0.tolist(), xs0.tolist()):
        if lab[y0, x0]:
            continue
        n += 1
        stack = [(y0, x0)]
        lab[y0, x0] = n
        py, px = [], []
        while stack:
            y, x = stack.pop()
            py.append(y); px.append(x)
            if y > 0 and mask[y - 1, x] and not lab[y - 1, x]:
                lab[y - 1, x] = n; stack.append((y - 1, x))
            if y < H - 1 and mask[y + 1, x] and not lab[y + 1, x]:
                lab[y + 1, x] = n; stack.append((y + 1, x))
            if x > 0 and mask[y, x - 1] and not lab[y, x - 1]:
                lab[y, x - 1] = n; stack.append((y, x - 1))
            if x < W - 1 and mask[y, x + 1] and not lab[y, x + 1]:
                lab[y, x + 1] = n; stack.append((y, x + 1))
        comps.append((np.array(py), np.array(px)))
    comps.sort(key=lambda c: -len(c[0]))
    return comps


def dilate(mask, r=1):
    out = mask.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            sh = np.zeros_like(mask)
            ys = slice(max(dy, 0), mask.shape[0] + min(dy, 0))
            yd = slice(max(-dy, 0), mask.shape[0] + min(-dy, 0))
            xs = slice(max(dx, 0), mask.shape[1] + min(dx, 0))
            xd = slice(max(-dx, 0), mask.shape[1] + min(-dx, 0))
            sh[yd, xd] = mask[ys, xs]
            out |= sh
    return out


def square_angle(xs, ys):
    """Orientation (deg, in (-45,45]) of a square-ish point set via min-area bbox."""
    pts = np.stack([np.asarray(xs, float), np.asarray(ys, float)], 1)
    pts = pts - pts.mean(0)
    best, besta = None, 0.0
    for a in np.arange(0.0, 90.0, 1.0):
        t = np.deg2rad(a)
        c, s = np.cos(t), np.sin(t)
        u = pts[:, 0] * c + pts[:, 1] * s
        v = -pts[:, 0] * s + pts[:, 1] * c
        area = (u.max() - u.min() + 1) * (v.max() - v.min() + 1)
        if best is None or area < best:
            best, besta = area, a
    # refine
    for a in np.arange(besta - 1.0, besta + 1.0, 0.1):
        t = np.deg2rad(a)
        c, s = np.cos(t), np.sin(t)
        u = pts[:, 0] * c + pts[:, 1] * s
        v = -pts[:, 0] * s + pts[:, 1] * c
        area = (u.max() - u.min() + 1) * (v.max() - v.min() + 1)
        if area < best:
            best, besta = area, a
    a = (besta + 45.0) % 90.0 - 45.0
    return float(a)


def sample_pixels(ys, xs, n=32, rng_seed=0):
    k = len(ys)
    if k <= n:
        idx = np.arange(k)
    else:
        idx = np.linspace(0, k - 1, n).astype(int)
    return [(float(xs[i]), float(ys[i])) for i in idx]


def detect_scene(front_rgb, color, backproject):
    """backproject(list of (u,v)) -> np.array (N,3) world points (nan allowed).

    Returns dict with cube (xyz), targets list [(xyz, npx)], button xyz, plus diagnostics.
    """
    out = {"cube": None, "cubes_all": [], "targets": [], "button": None, "whites": []}
    H, W = front_rgb.shape[:2]
    # ---- cube of requested color
    m = color_mask(front_rgb, color)
    comps = [c for c in label(m) if len(c[0]) >= 15]
    cands = []
    for ys, xs in comps[:4]:
        P = backproject(sample_pixels(ys, xs, 32))
        P = P[np.isfinite(P).all(1)]
        if len(P) < 3:
            continue
        # keep on-table objects (exclude anything held high or off table)
        zmax = P[:, 2].max()
        top = P[P[:, 2] > zmax - 0.008]
        xyz = np.array([top[:, 0].mean(), top[:, 1].mean(), zmax])
        cands.append((len(ys), xyz, (float(xs.mean()), float(ys.mean()))))
    out["cubes_all"] = cands
    if cands:
        out["cube"] = cands[0][1]
        out["cube_px"] = cands[0][2]
    # ---- whites: targets + button
    wm = white_mask(front_rgb)
    comps = [c for c in label(wm) if len(c[0]) >= 12]
    whites = []
    for ys, xs in comps[:12]:
        P = backproject(sample_pixels(ys, xs, 32))
        ok = np.isfinite(P).all(1)
        P = P[ok]
        if len(P) < 3:
            continue
        med = np.median(P, 0)
        # table region filter: exclude robot (base near x=-0.6, high z) and far stuff
        if med[0] < -0.42 or med[0] > 0.35 or abs(med[1]) > 0.45 or med[2] > 0.08 or med[2] < -0.03:
            continue
        zmax = np.percentile(P[:, 2], 90)
        top = P[P[:, 2] > max(zmax - 0.006, 0.02)]
        topxy = top.mean(0) if len(top) >= 2 else med
        whites.append({"n": len(ys), "xyz": med, "top": topxy, "zmax": float(zmax), "zmed": float(med[2]),
                       "px": (float(xs.mean()), float(ys.mean())),
                       "bbox": (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))})
    out["whites"] = whites
    flat = [w for w in whites if w["zmax"] < 0.012]
    tall = [w for w in whites if w["zmax"] >= 0.012]
    flat.sort(key=lambda w: -w["n"])
    tall.sort(key=lambda w: -w["n"])
    out["targets"] = flat[:2]
    if tall:
        b = dict(tall[0])
        b["xyz"] = np.array([b["top"][0], b["top"][1], b["zmax"]])
        out["button"] = b
    return out


# ---------------------------------------------------------------- v2: point-cloud based scene parsing
def cloud_from_depth(depth_m, K, cam_pos, cam_R, opengl=True):
    """Full-image world point cloud (H,W,3); invalid depth -> nan."""
    H, W = depth_m.shape
    u, v = np.meshgrid(np.arange(W) + 0.0, np.arange(H) + 0.0)
    d = depth_m.astype(np.float64)
    x = (u - K[0, 2]) / K[0, 0] * d
    y = (v - K[1, 2]) / K[1, 1] * d
    if opengl:
        pc = np.stack([x, -y, -d], -1)
    else:
        pc = np.stack([x, y, d], -1)
    P = pc @ np.asarray(cam_R).T + np.asarray(cam_pos)
    P[~(d > 0)] = np.nan
    return P


def _comp_stats(P, ys, xs):
    pts = P[ys, xs]
    pts = pts[np.isfinite(pts).all(1)]
    return pts


TABLE_X = (-0.45, 0.30)
TABLE_Y = (-0.45, 0.45)


def in_table(p):
    return TABLE_X[0] < p[0] < TABLE_X[1] and TABLE_Y[0] < p[1] < TABLE_Y[1]


def find_button(rgb, P):
    """Button = white component with tall points (z90 > 0.02). Returns dict or None."""
    wm = white_mask(rgb)
    best = None
    for ys, xs in label(wm)[:12]:
        if len(ys) < 25:
            continue
        pts = _comp_stats(P, ys, xs)
        if len(pts) < 10:
            continue
        med = np.median(pts, 0)
        if not in_table(med) or med[2] > 0.08:
            continue
        z90 = np.percentile(pts[:, 2], 90)
        if z90 < 0.02:
            continue
        top = pts[pts[:, 2] > z90 - 0.006]
        c = top[:, :2].mean(0)
        if best is None or len(ys) > best["n"]:
            best = {"xy": c, "ztop": float(z90), "n": len(ys), "px": (float(xs.mean()), float(ys.mean()))}
    return best


def find_targets(rgb, P, button_xy=None, exclude_xy=None):
    """Flat white/red disks on the table. Returns list of dicts {xy, n, red, nred, px}."""
    Z = P[..., 2]
    flat = np.isfinite(Z) & (Z > -0.01) & (Z < 0.016)
    wm = white_mask(rgb)
    rm = color_mask(rgb, "red")
    m = (wm | rm) & flat
    out = []
    for ys, xs in label(m)[:16]:
        if len(ys) < 25:
            continue
        nw = int(wm[ys, xs].sum())
        nr = int(rm[ys, xs].sum())
        if nw < 6:
            continue
        pts = _comp_stats(P, ys, xs)
        if len(pts) < 10:
            continue
        c = np.median(pts[:, :2], 0)
        if not in_table(c):
            continue
        if button_xy is not None and np.linalg.norm(c - button_xy) < 0.05:
            continue
        ext = np.ptp(pts[:, :2], 0)
        if ext.max() > 0.12:
            continue
        out.append({"xy": c, "n": len(ys), "nred": nr, "red": nr > 0.25 * len(ys), "px": (float(xs.mean()), float(ys.mean()))})
    # merge fragments closer than 4 cm (red/white rings split by occlusion)
    merged = []
    for t in sorted(out, key=lambda t: -t["n"]):
        for mt in merged:
            if np.linalg.norm(mt["xy"] - t["xy"]) < 0.04:
                tot = mt["n"] + t["n"]
                mt["xy"] = (mt["xy"] * mt["n"] + t["xy"] * t["n"]) / tot
                mt["nred"] += t["nred"]
                mt["n"] = tot
                mt["red"] = mt["nred"] > 0.25 * tot
                break
        else:
            merged.append(dict(t))
    return merged


def find_cubes(rgb, P, color, min_px=12):
    """Cubes of a colour: list of dicts {xy, ztop, n, px} sorted by size."""
    m = color_mask(rgb, color)
    out = []
    for ys, xs in label(m)[:6]:
        if len(ys) < min_px:
            continue
        pts = _comp_stats(P, ys, xs)
        if len(pts) < 5:
            continue
        zmax = np.percentile(pts[:, 2], 95)
        top = pts[pts[:, 2] > zmax - 0.008]
        c = top[:, :2].mean(0)
        out.append({"xy": c, "ztop": float(zmax), "n": len(ys), "px": (float(xs.mean()), float(ys.mean())),
                    "ys": ys, "xs": xs})
    return out

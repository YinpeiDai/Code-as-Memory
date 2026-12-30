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
    comps = [c for c in label(m) if 15 <= len(c[0]) <= 900]
    cands = []
    for ys, xs in comps[:6]:
        if (xs.max() - xs.min()) > 40 or (ys.max() - ys.min()) > 40:
            continue   # coloured light patches are large and diffuse; the cube is ~12-18 px
        P = backproject(sample_pixels(ys, xs, 32))
        P = P[np.isfinite(P).all(1)]
        if len(P) < 3:
            continue
        zmax = np.percentile(P[:, 2], 90)
        top = P[P[:, 2] > zmax - 0.008]
        xyz = np.array([top[:, 0].mean(), top[:, 1].mean(), zmax])
        # a resting cube has its top face at ~0.04 m; flat light patches sit at ~0
        good = 0.025 < zmax < 0.07 and -0.45 < xyz[0] < 0.3 and abs(xyz[1]) < 0.42
        cands.append((len(ys), xyz, (float(xs.mean()), float(ys.mean())), good))
    out["cubes_all"] = cands
    goods = [c for c in cands if c[3]]
    if goods:
        out["cube"] = goods[0][1]
        out["cube_px"] = goods[0][2]
    elif cands:
        out["cube_unverified"] = cands[0][1]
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
    if tall:
        b = dict(tall[0])
        b["xyz"] = np.array([b["top"][0], b["top"][1], b["zmax"]])
        out["button"] = b
        flat = [w for w in flat if np.linalg.norm(np.asarray(w["xyz"][:2]) - b["xyz"][:2]) > 0.04]
    out["targets"] = select_target_pair(flat)
    return out


def merge_blobs(ws, r=0.03):
    """Merge ring fragments of one disk (same xy within r)."""
    merged = []
    for w in sorted(ws, key=lambda w: -w["n"]):
        for m in merged:
            if np.linalg.norm(np.asarray(m["xyz"][:2]) - np.asarray(w["xyz"][:2])) < r:
                tot = m["n"] + w["n"]
                m["xyz"] = (np.asarray(m["xyz"]) * m["n"] + np.asarray(w["xyz"]) * w["n"]) / tot
                m["n"] = tot
                b, cb = m["bbox"], w["bbox"]
                m["bbox"] = (min(b[0], cb[0]), min(b[1], cb[1]), max(b[2], cb[2]), max(b[3], cb[3]))
                break
        else:
            m = dict(w)
            m["xyz"] = np.asarray(w["xyz"], float).copy()
            merged.append(m)
    return merged


def select_target_pair(flat):
    """Two target disks: merged flat white blobs, preferring a well separated right/left pair."""
    ws = [w for w in merge_blobs(flat) if w["n"] >= 10]
    if len(ws) <= 2:
        return ws
    best = None
    for i in range(len(ws)):
        for j in range(i + 1, len(ws)):
            dy = abs(ws[i]["xyz"][1] - ws[j]["xyz"][1])
            opp = ws[i]["xyz"][1] * ws[j]["xyz"][1] < 0
            score = (1.0 if opp else 0.0) + (1.0 if dy > 0.15 else 0.0) + dy + 0.0005 * min(ws[i]["n"], ws[j]["n"])
            if best is None or score > best[0]:
                best = (score, i, j)
    return [ws[best[1]], ws[best[2]]]

"""Depth/colour perception for BinFill (cubes, bin, button). Pure functions on arrays."""
import math

import numpy as np

try:
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
except Exception:  # pragma: no cover
    coo_matrix = None

# ---- tunables (blind guesses; ManiSkill-like scene, metres) ----
ABOVE_MIN = 0.006        # point counts as "above table" if z > table + this
ABOVE_MAX = 0.32
ARM_Z = 0.17             # component reaching above table+ARM_Z is robot
SAT_MIN = 0.42
VAL_MIN = 0.12
CUBE_H = (0.012, 0.09)   # cube top above table
CUBE_EXT_MAX = 0.095     # cube visible-point XY extent
BIN_EXT_MIN = 0.075
ELEVATED = 0.010         # colour blob whose lowest visible point is this far above table sits on something

COLOR_HUES = {  # degree ranges
    "red": [(340, 360), (0, 16)],
    "orange": [(16, 40)],
    "yellow": [(40, 72)],
    "green": [(72, 165)],
    "cyan": [(165, 195)],
    "blue": [(195, 258)],
    "purple": [(258, 292)],
    "pink": [(292, 340)],
}
COLOR_ALIASES = {"magenta": "pink", "violet": "purple", "teal": "cyan", "lime": "green", "navy": "blue",
                 "gold": "yellow", "crimson": "red", "scarlet": "red", "turquoise": "cyan"}
COLOR_LIST = list(COLOR_HUES.keys())


def hsv(rgb):
    a = rgb.astype(np.float64) / 255.0
    mx = a.max(-1)
    mn = a.min(-1)
    d = mx - mn
    s = np.where(mx > 1e-6, d / np.maximum(mx, 1e-6), 0.0)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    h = np.zeros_like(mx)
    dd = np.maximum(d, 1e-9)
    m = (mx == r) & (d > 0)
    h[m] = (60 * ((g - b) / dd) % 360)[m]
    m = (mx == g) & (d > 0) & ~(mx == r)
    h[m] = (60 * ((b - r) / dd) + 120)[m]
    m = (mx == b) & (d > 0) & ~(mx == r) & ~(mx == g)
    h[m] = (60 * ((r - g) / dd) + 240)[m]
    return h % 360, s, mx


def color_labels(rgb):
    """int label per pixel: -1 unsaturated, else index into COLOR_LIST."""
    h, s, v = hsv(rgb)
    lab = -np.ones(h.shape, dtype=np.int32)
    sat = (s > SAT_MIN) & (v > VAL_MIN)
    for i, c in enumerate(COLOR_LIST):
        m = np.zeros(h.shape, dtype=bool)
        for lo, hi in COLOR_HUES[c]:
            m |= (h >= lo) & (h < hi)
        lab[m & sat] = i
    return lab


def table_height(P):
    z = P[..., 2]
    zz = z[np.isfinite(z)]
    zz = zz[(zz > -0.3) & (zz < 0.6)]
    if zz.size < 50:
        return None
    hist, edges = np.histogram(zz, bins=np.arange(-0.3, 0.6, 0.003))
    i = int(np.argmax(hist))
    c = 0.5 * (edges[i] + edges[i + 1])
    near = zz[np.abs(zz - c) < 0.006]
    return float(np.median(near)) if near.size else float(c)


def label3d(P, mask, thr):
    """Connected components over 8-neighbour pixels whose 3D distance < thr. Returns label img (-1 = none)."""
    h, w = mask.shape
    idx = -np.ones((h, w), dtype=np.int64)
    ys, xs = np.nonzero(mask)
    n = ys.size
    lab = -np.ones((h, w), dtype=np.int32)
    if n == 0:
        return lab, 0
    idx[ys, xs] = np.arange(n)
    rows, cols = [], []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        y0, y1 = max(0, -dy), h - max(0, dy)
        x0, x1 = max(0, -dx), w - max(0, dx)
        a = mask[y0:y1, x0:x1] & mask[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
        if not a.any():
            continue
        pa = P[y0:y1, x0:x1][a]
        pb = P[y0 + dy:y1 + dy, x0 + dx:x1 + dx][a]
        ok = np.linalg.norm(pa - pb, axis=-1) < thr
        ia = idx[y0:y1, x0:x1][a][ok]
        ib = idx[y0 + dy:y1 + dy, x0 + dx:x1 + dx][a][ok]
        rows.append(ia)
        cols.append(ib)
    if rows:
        r = np.concatenate(rows)
        c = np.concatenate(cols)
    else:
        r = c = np.zeros(0, dtype=np.int64)
    if coo_matrix is not None:
        g = coo_matrix((np.ones(r.size), (r, c)), shape=(n, n))
        ncomp, labels = connected_components(g, directed=False)
    else:
        parent = list(range(n))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a
        for a, b in zip(r.tolist(), c.tolist()):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb
        roots = {}
        labels = np.array([roots.setdefault(find(i), len(roots)) for i in range(n)])
        ncomp = len(roots)
    lab[ys, xs] = labels
    return lab, ncomp


def min_area_yaw(xy):
    """Yaw (rad, in [0, pi/2)) of the min-area bounding rectangle of 2D points."""
    if xy.shape[0] < 5:
        return None, None
    best = None
    c = xy.mean(0)
    q = xy - c
    for deg in np.arange(0, 90, 2.0):
        t = math.radians(deg)
        R = np.array([[math.cos(t), math.sin(t)], [-math.sin(t), math.cos(t)]])
        r = q @ R.T
        lo = np.percentile(r, 3, axis=0)
        hi = np.percentile(r, 97, axis=0)
        area = float(np.prod(hi - lo))
        if best is None or area < best[0]:
            best = (area, t, hi - lo)
    return best[1], best[2]


def analyze(P, rgb, ee_pos=None, table_z=None, stride=1, log=None, ee_down=0.12):
    """Detect cubes, bin, button in a point map P (HxWx3, NaN invalid) aligned with rgb (HxWx3)."""
    res = {"table_z": None, "cubes": [], "bin": None, "buttons": [], "comps": []}
    valid = np.all(np.isfinite(P), axis=-1)
    if valid.sum() < 100 / (stride * stride):
        return res
    if table_z is None:
        table_z = table_height(P)
    if table_z is None:
        return res
    res["table_z"] = table_z
    z = np.where(valid, P[..., 2], -9)
    above = valid & (z > table_z + ABOVE_MIN) & (z < table_z + ABOVE_MAX)
    thr = 0.012 * max(1, stride)
    lab, n = label3d(P, above, thr)
    clab = color_labels(rgb)
    minpx = max(3, int(12 / (stride * stride)))
    comps = []
    for i in range(n):
        m = lab == i
        cnt = int(m.sum())
        if cnt < minpx:
            continue
        pts = P[m]
        zt = float(np.percentile(pts[:, 2], 97))
        zmax = float(pts[:, 2].max())
        lo = np.percentile(pts[:, :2], 3, axis=0)
        hi = np.percentile(pts[:, :2], 97, axis=0)
        ext = hi - lo
        near_ee = False
        if ee_pos is not None:
            e = np.asarray(ee_pos)
            d = np.linalg.norm(pts - e[None, :], axis=1)
            dxy = np.linalg.norm(pts[:, :2] - e[None, :2], axis=1)
            cyl = (dxy < 0.06) & (pts[:, 2] > e[2] - ee_down) & (pts[:, 2] < e[2] + 0.15)
            near_ee = bool(d.min() < 0.06 or cyl.any())
        arm = (zmax > table_z + ARM_Z) or near_ee
        cl = clab[m]
        counts = np.bincount(cl[cl >= 0], minlength=len(COLOR_LIST)) if (cl >= 0).any() else np.zeros(len(COLOR_LIST), int)
        dom = int(np.argmax(counts)) if counts.sum() else -1
        comps.append({"id": i, "mask": m, "n": cnt, "pts": pts, "top": zt, "h": zt - table_z, "lo": lo, "hi": hi,
                      "ext": ext, "arm": arm, "counts": counts, "dom": dom,
                      "domfrac": float(counts[dom] / cnt) if dom >= 0 else 0.0})
    # ---- cube candidates: saturated colour blobs inside non-arm components ----
    cubes = []
    for c in comps:
        if c["arm"]:
            continue
        for ci in np.nonzero(c["counts"] >= minpx)[0]:
            sub = c["mask"] & (clab == ci)
            sl, sn = label3d(P, sub, thr)
            for j in range(sn):
                sm = sl == j
                k = int(sm.sum())
                if k < minpx:
                    continue
                pts = P[sm]
                top = float(np.percentile(pts[:, 2], 95))
                hgt = top - table_z
                lo = np.percentile(pts[:, :2], 5, axis=0)
                hi = np.percentile(pts[:, :2], 95, axis=0)
                ext = hi - lo
                if not (CUBE_H[0] <= hgt <= CUBE_H[1]):
                    continue
                if ext.max() > CUBE_EXT_MAX:
                    continue
                topm = pts[:, 2] > top - max(0.008, 0.25 * hgt)
                tp = pts[topm]
                cxy = np.median(tp[:, :2], axis=0) if tp.shape[0] >= 3 else 0.5 * (lo + hi)
                yaw, dims = min_area_yaw(tp[:, :2]) if tp.shape[0] >= 8 else (None, None)
                ys, xs = np.nonzero(sm)
                zlo = float(np.percentile(pts[:, 2], 5)) - table_z
                frac = k / c["n"]
                cubes.append({"color": COLOR_LIST[ci], "xy": cxy, "top": top, "h": hgt, "n": k,
                              "ext": ext, "yaw": yaw, "comp": c["id"], "frac": frac, "zlo": zlo,
                              "cap": bool(zlo > ELEVATED and frac < 0.6), "dims": dims, "ntop": int(tp.shape[0]),
                              "px": (float(xs.mean() * stride), float(ys.mean() * stride))})
    caps = [q for q in cubes if q["cap"]]
    cubes = [q for q in cubes if not q["cap"]]
    # size consistency: flag outliers (could be a button cap)
    if cubes:
        medh = float(np.median([q["h"] for q in cubes]))
        for q in cubes:
            q["odd"] = not (0.6 * medh <= q["h"] <= 1.6 * medh)
    res["cubes"] = cubes
    # ---- bin: largest non-arm component with large footprint ----
    cand = []
    for c in comps:
        if c["arm"] or c["ext"].max() < BIN_EXT_MIN or c["h"] < 0.015:
            continue
        lo, hi = c["lo"], c["hi"]
        ctr = 0.5 * (lo + hi)
        half = 0.25 * (hi - lo)
        inner = np.all(np.abs(c["pts"][:, :2] - ctr) < half, axis=1)
        hollow = float(np.mean(c["pts"][inner, 2] < c["top"] - 0.02)) if inner.any() else 0.0
        area = float(np.prod(np.maximum(hi - lo, 0.01)))
        score = area * (1.0 + hollow)
        cand.append((score, c, hollow))
    if cand:
        cand.sort(key=lambda t: -t[0])
        score, c, hollow = cand[0]
        res["bin"] = {"center": 0.5 * (c["lo"] + c["hi"]), "lo": c["lo"], "hi": c["hi"], "top": c["top"],
                      "h": c["h"], "hollow": hollow, "comp": c["id"], "n": c["n"]}
    # ---- in-bin flag for cubes ----
    b = res["bin"]
    for q in cubes:
        q["in_bin"] = False
        if b is not None:
            if np.all(q["xy"] > b["lo"] + 0.003) and np.all(q["xy"] < b["hi"] - 0.003):
                q["in_bin"] = True
        if b is not None and q["comp"] == b["comp"] and not q["in_bin"]:
            # merged with bin geometry but outside its footprint: keep (adjacent cube)
            pass
    # ---- button candidates ----
    pure = {}
    for q in cubes:
        pure[q["comp"]] = max(pure.get(q["comp"], 0.0), q["frac"])
    buttons = []
    for c in comps:
        if c["arm"] or (b is not None and c["id"] == b["comp"]):
            continue
        if pure.get(c["id"], 0.0) >= 0.72:
            continue
        if not (0.006 <= c["h"] <= 0.12) or c["ext"].max() > 0.2 or c["ext"].max() < 0.012:
            continue
        pts = c["pts"]
        top = c["top"]
        tp = pts[pts[:, 2] > top - 0.006]
        cxy = np.median(tp[:, :2], axis=0) if tp.shape[0] >= 3 else 0.5 * (c["lo"] + c["hi"])
        buttons.append({"xy": cxy, "top": top, "h": c["h"], "n": c["n"], "ext": c["ext"], "comp": c["id"],
                        "kind": "comp", "dom": COLOR_LIST[c["dom"]] if c["dom"] >= 0 else None})
    for q in cubes:
        if q.get("odd") and not q["in_bin"]:
            buttons.append({"xy": q["xy"], "top": q["top"], "h": q["h"], "n": q["n"], "ext": q["ext"],
                            "comp": q["comp"], "kind": "oddcube", "dom": q["color"]})
    buttons.sort(key=lambda t: -t["n"])
    capb = []
    for q in caps:
        if b is not None and (q["comp"] == b["comp"] or (np.all(q["xy"] > b["lo"]) and np.all(q["xy"] < b["hi"]))):
            continue
        capb.append({"xy": q["xy"], "top": q["top"], "h": q["h"], "n": q["n"], "ext": q["ext"], "comp": q["comp"],
                     "kind": "cap", "dom": q["color"]})
    capb.sort(key=lambda t: -t["n"])
    buttons = capb + buttons
    res["buttons"] = buttons
    res["comps"] = [{k: (v.tolist() if isinstance(v, np.ndarray) and k not in ("mask", "pts") else v)
                     for k, v in c.items() if k not in ("mask", "pts")} for c in comps]
    return res


def summarize(res):
    out = {"table_z": res.get("table_z")}
    out["cubes"] = [{"color": q["color"], "xy": [round(float(v), 4) for v in q["xy"]], "top": round(q["top"], 4),
                     "h": round(q["h"], 4), "zlo": round(q["zlo"], 4), "n": q["n"], "in_bin": q.get("in_bin"), "odd": q.get("odd"),
                     "frac": round(q["frac"], 2), "yaw": None if q["yaw"] is None else round(math.degrees(q["yaw"]), 1),
                     "ext": [round(float(v), 3) for v in q["ext"]], "px": [round(v) for v in q["px"]]}
                    for q in res.get("cubes", [])]
    b = res.get("bin")
    if b:
        out["bin"] = {"center": [round(float(v), 4) for v in b["center"]], "lo": [round(float(v), 4) for v in b["lo"]],
                      "hi": [round(float(v), 4) for v in b["hi"]], "top": round(b["top"], 4), "hollow": round(b["hollow"], 2),
                      "n": b["n"]}
    out["buttons"] = [{"xy": [round(float(v), 4) for v in t["xy"]], "top": round(t["top"], 4), "n": t["n"],
                       "kind": t["kind"], "dom": t["dom"], "ext": [round(float(v), 3) for v in t["ext"]]}
                      for t in res.get("buttons", [])]
    out["comps"] = [{"n": c["n"], "h": round(c["h"], 3), "ext": [round(float(v), 3) for v in c["ext"]],
                     "lo": [round(float(v), 3) for v in c["lo"]], "arm": c["arm"],
                     "dom": COLOR_LIST[c["dom"]] if c["dom"] >= 0 else None, "domfrac": round(c["domfrac"], 2)}
                    for c in res.get("comps", []) if c["n"] >= 5]
    return out

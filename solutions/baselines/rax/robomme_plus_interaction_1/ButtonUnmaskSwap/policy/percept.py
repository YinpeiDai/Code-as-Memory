"""Height-above-table segmentation and blob features."""
import numpy as np

try:
    from scipy import ndimage as ndi
except Exception:  # pragma: no cover
    ndi = None

COLOR_NAMES = ["red", "orange", "yellow", "green", "cyan", "blue", "purple", "pink", "white", "gray", "black", "brown"]
SYN = {"grey": "gray", "violet": "purple", "magenta": "pink", "teal": "cyan", "lime": "green", "navy": "blue",
       "golden": "yellow", "gold": "yellow", "silver": "gray", "maroon": "red", "crimson": "red", "azure": "blue"}


def rgb_to_hsv(c):
    c = np.asarray(c, float) / 255.0
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    mx = np.max(c, -1); mn = np.min(c, -1); d = mx - mn
    h = np.zeros_like(mx)
    m = d > 1e-6
    rr = m & (mx == r); gg = m & (mx == g) & ~rr; bb = m & ~rr & ~gg
    h[rr] = ((g - b)[rr] / d[rr]) % 6
    h[gg] = (b - r)[gg] / d[gg] + 2
    h[bb] = (r - g)[bb] / d[bb] + 4
    h = h * 60.0
    s = np.where(mx > 1e-6, d / np.maximum(mx, 1e-6), 0)
    return np.stack([h, s, mx], -1)


def name_color(rgb):
    h, s, v = rgb_to_hsv(np.asarray(rgb, float))
    if v < 0.18:
        return "black"
    if s < 0.22:
        return "white" if v > 0.72 else "gray"
    if (h < 14 or h >= 340):
        return "red"
    if h < 40:
        return "brown" if v < 0.45 else "orange"
    if h < 70:
        return "yellow"
    if h < 165:
        return "green"
    if h < 195:
        return "cyan"
    if h < 258:
        return "blue"
    if h < 290:
        return "purple"
    return "pink"


def color_score(rgb, name):
    """Score how well a pixel colour (..., 3) matches a colour name (0..1)."""
    hsv = rgb_to_hsv(np.asarray(rgb, float))
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    centers = {"red": 0, "orange": 27, "yellow": 55, "green": 120, "cyan": 180, "blue": 225, "purple": 272, "pink": 315, "brown": 27}
    if name in centers:
        c = centers[name]
        dh = np.abs(((h - c) + 180) % 360 - 180)
        width = {"red": 18, "orange": 14, "yellow": 16, "green": 45, "cyan": 16, "blue": 33, "purple": 18, "pink": 25, "brown": 14}[name]
        sc = np.clip(1 - dh / (2 * width), 0, 1) * np.clip((s - 0.25) / 0.25, 0, 1) * np.clip((v - 0.15) / 0.15, 0, 1)
        if name == "brown":
            sc = sc * (v < 0.5)
        return sc
    if name == "white":
        return np.clip((0.3 - s) / 0.1, 0, 1) * np.clip((v - 0.7) / 0.1, 0, 1)
    if name == "gray":
        return np.clip((0.25 - s) / 0.1, 0, 1) * np.clip((v - 0.2) / 0.1, 0, 1) * np.clip((0.8 - v) / 0.1, 0, 1)
    if name == "black":
        return np.clip((0.2 - v) / 0.1, 0, 1)
    return np.zeros_like(h)


def lab(rgb):
    c = np.asarray(rgb, float) / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = c @ M.T / np.array([0.9505, 1.0, 1.089])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    L = 116 * f[..., 1] - 16
    a = 500 * (f[..., 0] - f[..., 1])
    b = 200 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], -1)


def table_height(P):
    z = P[..., 2]
    z = z[np.isfinite(z)]
    if z.size < 50:
        return 0.0
    lo, hi = np.percentile(z, 1), np.percentile(z, 99)
    hist, edges = np.histogram(z, bins=np.arange(lo - 0.002, hi + 0.004, 0.003))
    k = int(np.argmax(hist))
    zc = 0.5 * (edges[k] + edges[k + 1])
    near = z[np.abs(z - zc) < 0.006]
    return float(np.median(near)) if near.size else float(zc)


def label(mask):
    if ndi is not None:
        lab_, n = ndi.label(mask)
        return lab_, n
    import cv2
    n, lab_ = cv2.connectedComponents(mask.astype(np.uint8), connectivity=4)
    return lab_, n - 1


def segment(P, rgb, U, V, z_table, ee=None, stride=1, hmin=0.007, robot_r=0.075, min_px=None, ignore_robot=False):
    """Return list of blob dicts. P: HxWx3 world, rgb: HxWx3 sampled at same grid, U,V full-res pixel coords."""
    h = P[..., 2] - z_table
    valid = np.isfinite(h)
    hh = np.where(valid, h, -1)
    mask = valid & (hh > hmin) & (hh < 0.45)
    # depth-discontinuity edges
    thr = 0.012 * stride if stride <= 2 else 1e9
    edge = np.zeros_like(mask)
    if thr < 1e8:
        d1 = np.linalg.norm(np.nan_to_num(P[:, 1:] - P[:, :-1], nan=1.0), axis=-1)
        d2 = np.linalg.norm(np.nan_to_num(P[1:, :] - P[:-1, :], nan=1.0), axis=-1)
        e = np.zeros(mask.shape, bool)
        e[:, 1:] |= d1 > thr
        e[1:, :] |= d2 > thr
        # mark only the farther / lower side? keep both but only when both are object pixels
        edge = e & mask
    robot = np.zeros_like(mask)
    if ee is not None and not ignore_robot:
        ee = np.asarray(ee, float)
        dxy = np.linalg.norm(np.nan_to_num(P[..., :2], nan=99) - ee[:2], axis=-1)
        robot = mask & (((dxy < robot_r) & (np.nan_to_num(P[..., 2], nan=-9) > ee[2] - 0.035)) |
                        (np.nan_to_num(P[..., 2], nan=-9) > ee[2] + 0.02) & (dxy < 0.12))
    core = mask & ~edge & ~robot
    labels, n = label(core)
    if min_px is None:
        min_px = max(3, int(14 / (stride * stride)))
    blobs = []
    tall = mask & (hh > 0.22)
    for i in range(1, n + 1):
        m = labels == i
        cnt = int(m.sum())
        if cnt < min_px:
            continue
        pts = P[m]
        hs = hh[m]
        cols = rgb[m].astype(float)
        htop = float(np.percentile(hs, 92))
        top = hs > htop - 0.012
        tpts = pts[top]
        xy = pts[:, :2]
        c = xy.mean(0)
        try:
            cov = np.cov((xy - c).T)
            w, vec = np.linalg.eigh(cov)
            ax = vec[:, ::-1]
            proj = (xy - c) @ ax
            ext = np.percentile(proj, 95, axis=0) - np.percentile(proj, 5, axis=0)
            ang = float(np.arctan2(ax[1, 0], ax[0, 0]))
        except Exception:
            ext = np.array([0.0, 0.0]); ang = 0.0
        tcol = np.median(cols[top], 0) if top.any() else np.median(cols, 0)
        hsv = rgb_to_hsv(tcol)
        uu = U[m]; vv = V[m]
        band = pts[hs > htop - 0.02]
        if len(band) >= 3:
            lo = np.percentile(band[:, :2], 3, axis=0); hi = np.percentile(band[:, :2], 97, axis=0)
            txyz = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, np.median(tpts[:, 2]) if len(tpts) else htop])
        else:
            txyz = np.median(tpts, 0) if len(tpts) else np.median(pts, 0)
        b = dict(npx=cnt, xyz=np.median(pts, 0), top_xyz=txyz,
                 htop=htop, hmax=float(hs.max()), ext=ext, ang=ang, color=tcol, allcolor=np.median(cols, 0), hsv=hsv,
                 cname=name_color(tcol), uv=np.array([uu.mean(), vv.mean()]),
                 bbox=(float(uu.min()), float(vv.min()), float(uu.max()), float(vv.max())),
                 tall=bool((tall & m).any()), xy_pts=xy[:: max(1, len(xy) // 300)])
        b["top_uv"] = np.array([uu[top].mean(), vv[top].mean()]) if top.any() else b["uv"]
        blobs.append(b)
    return blobs, dict(mask=mask, robot=robot, labels=labels, h=hh)


def blob_str(b):
    return "uv=(%.0f,%.0f) xyz=(%.3f,%.3f,%.3f) htop=%.3f ext=(%.3f,%.3f) col=%s(%d,%d,%d) s=%.2f n=%d%s" % (
        b["uv"][0], b["uv"][1], b["top_xyz"][0], b["top_xyz"][1], b["top_xyz"][2], b["htop"], b["ext"][0], b["ext"][1],
        b["cname"], b["color"][0], b["color"][1], b["color"][2], b["hsv"][1], b["npx"], " TALL" if b["tall"] else "")


def similar(a, b, cdist=28.0):
    la, lb = lab(a["color"]), lab(b["color"])
    if np.linalg.norm(la - lb) > cdist:
        return False
    if abs(a["htop"] - b["htop"]) > 0.02:
        return False
    ea, eb = max(a["ext"][0], 0.01), max(b["ext"][0], 0.01)
    if max(ea, eb) / min(ea, eb) > 1.6:
        return False
    return True


def is_cube_like(b):
    return (0.018 <= b["htop"] <= 0.056 and b["ext"][0] <= 0.075 and b["htop"] >= 0.55 * b["ext"][0] and b["hsv"][1] >= 0.28 and b["hsv"][2] > 0.15
            and b["cname"] not in ("white", "gray", "black"))


def classify(blobs, cube_names=None, log=print):
    """Split blobs into bins, cubes, button candidates. Returns dict."""
    objs = [b for b in blobs if not b["tall"]]
    # appearance groups
    n = len(objs)
    parent = list(range(n))

    def f(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in range(n):
        for j in range(i + 1, n):
            if similar(objs[i], objs[j]):
                parent[f(i)] = f(j)
    groups = {}
    for i in range(n):
        groups.setdefault(f(i), []).append(i)
    groups = [g for g in groups.values()]
    cand = [g for g in groups if len(g) >= 2]
    bins = []
    if cand:
        def gscore(g):
            hs = np.mean([objs[i]["htop"] for i in g])
            # bins must be big enough to cover a cube; prefer tall groups, then count
            return (hs > 0.045, len(g) >= 2, hs, len(g))
        cand.sort(key=gscore, reverse=True)
        g = cand[0]
        hs = np.mean([objs[i]["htop"] for i in g])
        cubeish = all(is_cube_like(objs[i]) for i in g) and hs < 0.045
        if not cubeish:
            bins = [objs[i] for i in g]
    if not bins:
        # fallback: heterogeneous containers -> all tall-enough non-cube objects of container size
        alt = [b for b in objs if b["htop"] > 0.045 and not is_cube_like(b) and b["ext"][0] < 0.16]
        if len(alt) >= 2:
            bins = alt
    rest = [b for b in objs if not any(b is x for x in bins)]
    cubes = [b for b in rest if is_cube_like(b)]
    # keep one per colour name (the most cube-like)
    byname = {}
    for b in cubes:
        k = b["cname"]
        if k not in byname or abs(byname[k]["htop"] - 0.04) > abs(b["htop"] - 0.04):
            byname[k] = b
    cubes = list(byname.values())
    others = [b for b in rest if not any(b is x for x in cubes)]
    return dict(bins=bins, cubes=cubes, others=others, tall=[b for b in blobs if b["tall"]])


def choose_button(others, cubes, bins, color=None, log=print):
    cands = list(others)
    if not cands:
        return None
    def score(b):
        s = 0.0
        if color is not None and b["cname"] == color:
            s += 3
        if b["htop"] < 0.045:
            s += 1.5
        if b["htop"] < 0.07:
            s += 0.5
        s += min(b["npx"], 400) / 400.0  # prefer real objects over specks
        if b["ext"][0] > 0.25:
            s -= 3
        return s
    cands.sort(key=score, reverse=True)
    return cands[0]

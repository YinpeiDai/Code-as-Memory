"""Pure-numpy perception for PickHighlight (no simulator dependencies)."""
import numpy as np

try:
    from scipy import ndimage as _ndi
except Exception:  # pragma: no cover
    _ndi = None


def rgb_to_hsv(im):
    """im uint8 HxWx3 -> H (0..180 like OpenCV), S (0..255), V (0..255) as float arrays."""
    x = im.astype(np.float32) / 255.0
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    mx = x.max(-1); mn = x.min(-1); d = mx - mn
    h = np.zeros_like(mx)
    m = d > 1e-6
    rm = m & (mx == r); gm = m & (mx == g) & ~rm; bm = m & ~rm & ~gm
    h[rm] = ((g - b)[rm] / d[rm]) % 6
    h[gm] = ((b - r)[gm] / d[gm]) + 2
    h[bm] = ((r - g)[bm] / d[bm]) + 4
    h = h * 30.0  # 0..180
    s = np.where(mx > 1e-6, d / np.maximum(mx, 1e-6), 0) * 255
    return h, s, mx * 255


def color_masks(im):
    h, s, v = rgb_to_hsv(im)
    sat = (s > 140) & (v > 50)
    red = sat & ((h < 6) | (h > 170))
    green = sat & (h > 40) & (h < 85)
    blue = sat & (h > 100) & (h < 140)
    white = (s < 40) & (v > 215)
    return {"red": red, "green": green, "blue": blue}, white


def label(mask):
    if _ndi is not None:
        lab, n = _ndi.label(mask)
        return lab, n
    # simple BFS fallback
    lab = np.zeros(mask.shape, np.int32); n = 0
    H, W = mask.shape
    for y0 in range(H):
        for x0 in range(W):
            if mask[y0, x0] and not lab[y0, x0]:
                n += 1; stack = [(y0, x0)]; lab[y0, x0] = n
                while stack:
                    y, x = stack.pop()
                    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        yy, xx = y + dy, x + dx
                        if 0 <= yy < H and 0 <= xx < W and mask[yy, xx] and not lab[yy, xx]:
                            lab[yy, xx] = n; stack.append((yy, xx))
    return lab, n


def dilate(mask, r):
    if _ndi is not None:
        st = np.zeros((2 * r + 1, 2 * r + 1), bool)
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        st[(yy ** 2 + xx ** 2) <= r * r] = True
        return _ndi.binary_dilation(mask, structure=st)
    out = mask.copy()
    H, W = mask.shape
    ys, xs = np.nonzero(mask)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dy * dy + dx * dx <= r * r:
                yy = np.clip(ys + dy, 0, H - 1); xx = np.clip(xs + dx, 0, W - 1)
                out[yy, xx] = True
    return out


def backproject(depth_m, K, E_w2c):
    """depth HxW metres (optical axis), K 3x3, E world->cam 3x4 (OpenCV). Returns HxWx3 world pts."""
    H, W = depth_m.shape
    v, u = np.mgrid[0:H, 0:W].astype(np.float64)
    z = depth_m.astype(np.float64)
    x = (u + 0.0 - K[0, 2]) / K[0, 0] * z
    y = (v + 0.0 - K[1, 2]) / K[1, 1] * z
    pc = np.stack([x, y, z], -1).reshape(-1, 3)
    R = E_w2c[:, :3]; t = E_w2c[:, 3]
    pw = (pc - t) @ R
    return pw.reshape(H, W, 3)


def find_cubes(im, min_area=12, max_v=None, ring=(2, 7)):
    """Return list of cube blobs with pixel stats and highlight score."""
    masks, white = color_masks(im)
    H, W = white.shape
    out = []
    for cname, m in masks.items():
        if max_v is not None:
            m = m.copy(); m[max_v:, :] = False
        lab, n = label(m)
        for i in range(1, n + 1):
            blob = lab == i
            area = int(blob.sum())
            if area < min_area:
                continue
            ys, xs = np.nonzero(blob)
            frac = 0.0
            out.append({"color": cname, "area": area, "u": float(xs.mean()), "v": float(ys.mean()),
                        "white_frac": frac, "pix": (ys, xs)})
    return out, white


def sector_score(blob_pix, white, anyc, n_sec=12, r_scale=(0.9, 2.2)):
    """Fraction of angular sectors around the cube whose annulus contains white pixels."""
    ys, xs = blob_pix
    cy, cx = ys.mean(), xs.mean()
    rad = np.sqrt(len(ys) / np.pi)  # equivalent radius
    H, W = white.shape
    r_in = rad * r_scale[0] + 1.0
    r_out = rad * r_scale[1] + 2.0
    y0, y1 = int(max(0, cy - r_out - 1)), int(min(H, cy + r_out + 2))
    x0, x1 = int(max(0, cx - r_out - 1)), int(min(W, cx + r_out + 2))
    yy, xx = np.mgrid[y0:y1, x0:x1]
    dy, dx = yy - cy, xx - cx
    rr = np.sqrt(dy ** 2 + dx ** 2)
    ann = (rr >= r_in) & (rr <= r_out) & ~anyc[y0:y1, x0:x1]
    ang = (np.arctan2(dy, dx) + np.pi) / (2 * np.pi) * n_sec
    sec = np.clip(ang.astype(int), 0, n_sec - 1)
    w = white[y0:y1, x0:x1]
    hits = 0; valid = 0; fr = []
    for s in range(n_sec):
        m = ann & (sec == s)
        if m.sum() < 2:
            continue
        valid += 1
        f = w[m].mean()
        fr.append(f)
        if f > 0.3:
            hits += 1
    return hits / max(valid, 1), float(np.mean(fr)) if fr else 0.0


def disk_membership(cubes, white, anyc):
    """For each cube, the fraction of its pixels lying inside hole-filled white components."""
    if _ndi is None:
        return [0.0] * len(cubes)
    lab, n = _ndi.label(white)
    filled = np.zeros_like(white)
    for i in range(1, n + 1):
        comp = lab == i
        if comp.sum() < 15:
            continue
        filled |= _ndi.binary_fill_holes(comp)
    res = []
    for c in cubes:
        ys, xs = c["pix"]
        res.append(float(filled[ys, xs].mean()))
    return res


def square_yaw(xy):
    """Yaw (rad, in [-pi/4, pi/4)) of a square from its 2D points via min-area bounding box."""
    c = xy - xy.mean(0)
    best = (1e9, 0.0)
    for deg in np.arange(0, 90, 1.0):
        th = np.deg2rad(deg)
        R = np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]])
        p = c @ R.T
        a = np.ptp(p[:, 0]) * np.ptp(p[:, 1])
        if a < best[0]:
            best = (a, th)
    th = best[1]
    # refine
    for deg in np.arange(-1, 1.01, 0.1):
        t2 = best[1] + np.deg2rad(deg)
        R = np.array([[np.cos(t2), np.sin(t2)], [-np.sin(t2), np.cos(t2)]])
        p = c @ R.T
        a = np.ptp(p[:, 0]) * np.ptp(p[:, 1])
        if a < best[0] - 1e-12:
            best = (a, t2)
    th = (best[1] + np.pi / 4) % (np.pi / 2) - np.pi / 4
    return float(th)


def cube_geometry(pix, pw, ztop_min=0.028):
    """Given cube pixels and world point map, return (xy center, top z, yaw, n_top)."""
    ys, xs = pix
    pts = pw[ys, xs]
    ok = np.isfinite(pts).all(1)
    pts = pts[ok]
    if len(pts) == 0:
        return None
    zmax = np.percentile(pts[:, 2], 95)
    top = pts[pts[:, 2] > max(ztop_min, zmax - 0.008)]
    if len(top) < 5:
        top = pts[pts[:, 2] > zmax - 0.012]
    if len(top) < 3:
        return {"xy": np.median(pts[:, :2], 0), "ztop": float(zmax), "yaw": None, "n_top": len(top)}
    xy = (top[:, :2].min(0) + top[:, :2].max(0)) / 2 if len(top) < 8 else None
    yaw = square_yaw(top[:, :2]) if len(top) >= 8 else None
    if yaw is not None:
        R = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
        p = top[:, :2] @ R.T
        cen = (p.min(0) + p.max(0)) / 2
        xy = cen @ R
    return {"xy": np.asarray(xy, float), "ztop": float(zmax), "yaw": yaw, "n_top": int(len(top))}


def find_button(im, pw=None, exclude_cubes=None, max_v=200):
    """Button: white (square base) component with a grey interior, not surrounding a cube.
    Returns dict with pixel centre and (if pw) world xy/z of the grey cap."""
    if _ndi is None:
        return None
    masks, white = color_masks(im)
    h, s, v = rgb_to_hsv(im)
    grey = (s < 40) & (v > 90) & (v <= 215)
    anyc = masks["red"] | masks["green"] | masks["blue"]
    lab, n = _ndi.label(white)
    best = None
    for i in range(1, n + 1):
        comp = lab == i
        a = int(comp.sum())
        if a < 15:
            continue
        ys, xs = np.nonzero(comp)
        if ys.mean() > max_v:
            continue
        filled = _ndi.binary_fill_holes(comp)
        inner = filled & ~comp
        n_col = int((inner & anyc).sum())
        n_grey = int((inner & grey).sum())
        if n_col > 3:
            continue  # highlight disk around a cube
        h0, w0 = np.ptp(ys) + 1, np.ptp(xs) + 1
        fill_ratio = filled.sum() / float(h0 * w0)
        score = n_grey + 0.2 * a + 50 * fill_ratio
        if n_grey < 3:
            score -= 100
        if best is None or score > best["score"]:
            fy, fx = np.nonzero(filled)
            best = {"score": score, "u": float(fx.mean()), "v": float(fy.mean()), "area": a,
                    "n_grey": n_grey, "fill": float(fill_ratio), "pix": (fy, fx),
                    "grey_pix": np.nonzero(inner & grey)}
    if best is not None and pw is not None:
        fy, fx = best["pix"]
        pts = pw[fy, fx]
        pts = pts[np.isfinite(pts).all(1)]
        if len(pts):
            best["xy"] = np.median(pts[:, :2], 0)
            # centre of bounding box of base in world
            best["xy_box"] = (np.percentile(pts[:, :2], 5, 0) + np.percentile(pts[:, :2], 95, 0)) / 2
            best["ztop"] = float(np.percentile(pts[:, 2], 95))
    return best


# ---------------------------------------------------------------- v3: depth-based cube tops
def detect_tops(rgb, pw, depth, f=128.0, zlo=0.028, zhi=0.052, smin=50, min_frac=0.45,
                border=2, check_occl=True):
    """Cube top faces as connected components of saturated pixels at cube-top height.
    Returns list of dicts {xy, area, exp, z, occl, edge, rgb}."""
    if _ndi is None:
        return []
    z = pw[..., 2]
    h, s, v = rgb_to_hsv(rgb)
    m = (z > zlo) & (z < zhi) & (s > smin) & np.isfinite(z)
    m = _ndi.binary_opening(m, iterations=1)
    lab, n = _ndi.label(m)
    H, W = m.shape
    out = []
    if n == 0:
        return out
    objs = _ndi.find_objects(lab)
    for i in range(1, n + 1):
        sl = objs[i - 1]
        if sl is None:
            continue
        y0, y1 = max(0, sl[0].start - 3), min(H, sl[0].stop + 3)
        x0, x1 = max(0, sl[1].start - 3), min(W, sl[1].stop + 3)
        mm = lab[y0:y1, x0:x1] == i
        a = int(mm.sum())
        if a < 5:
            continue
        dd = depth[y0:y1, x0:x1][mm]
        dmed = float(np.median(dd))
        exp = (f * 0.04 / max(dmed, 0.05)) ** 2
        edge = (sl[0].start <= border or sl[1].start <= border or sl[0].stop >= H - border or
                sl[1].stop >= W - border)
        occl = False
        if check_occl:
            ring = _ndi.binary_dilation(mm, iterations=2) & ~mm
            dr = depth[y0:y1, x0:x1][ring]
            if dr.size and np.any(dr < dmed - 0.03):
                occl = True
        pts = pw[y0:y1, x0:x1][mm]
        out.append({"xy": pts[:, :2].mean(0), "area": a, "exp": exp, "z": float(np.median(pts[:, 2])),
                    "edge": bool(edge), "occl": bool(occl), "frac": a / exp,
                    "rgb": rgb[y0:y1, x0:x1][mm].mean(0), "pts": pts[:, :2]})
    return out


def good_tops(dets, min_frac=0.45, max_frac=2.2):
    return [d for d in dets if not d["edge"] and min_frac <= d["frac"] <= max_frac and
            not (d["occl"] and d["frac"] < 0.8)]


def detect_button_v3(rgb, pw):
    """Button = low-saturation component at 0.012..0.05 m height (grey cap on white base),
    away from the robot base. Returns xy of the cap (highest points) or None."""
    if _ndi is None:
        return None
    z = pw[..., 2]
    h, s, v = rgb_to_hsv(rgb)
    m = (z > 0.012) & (z < 0.05) & (s < 45) & np.isfinite(z)
    m = _ndi.binary_opening(m, iterations=1)
    lab, n = _ndi.label(m)
    best = None
    for i in range(1, n + 1):
        mm = lab == i
        a = int(mm.sum())
        if a < 8:
            continue
        pts = pw[mm]
        xy = np.median(pts[:, :2], 0)
        if xy[0] < -0.45 or abs(xy[1]) > 0.4 or xy[0] > 0.25:
            continue
        zt = float(np.percentile(pts[:, 2], 95))
        if zt > 0.045 or zt < 0.025:
            continue
        if best is None or a > best[0]:
            top = pts[pts[:, 2] > zt - 0.006]
            cxy = (top[:, :2].min(0) + top[:, :2].max(0)) / 2
            best = (a, cxy, zt)
    if best is None:
        return None
    return {"xy": best[1], "ztop": best[2], "area": best[0]}


def detect_hl_disks(rgb, pw):
    """Highlighted cubes: cube components (0.012..0.075 m high, mostly saturated) lying inside a
    hole-filled white highlight disk.  Validated on wrist views (demos): returns list of xy."""
    if _ndi is None:
        return []
    z = pw[..., 2]
    h, s, v = rgb_to_hsv(rgb)
    white = (s < 45) & (v > 200)
    grey = (s < 40)
    obj = (z > 0.012) & (z < 0.075) & np.isfinite(z)
    lab, n = _ndi.label(obj)
    wl, wn = _ndi.label(white & ~obj)
    filled = np.zeros_like(white)
    for i in range(1, wn + 1):
        c = wl == i
        if c.sum() < 10:
            continue
        filled |= _ndi.binary_fill_holes(c | obj) & _ndi.binary_fill_holes(_ndi.binary_closing(c, iterations=2) | c)
    out = []
    for i in range(1, n + 1):
        m = lab == i
        if m.sum() < 4:
            continue
        if grey[m].mean() >= 0.5:
            continue
        pts = pw[m]
        pts = pts[np.isfinite(pts).all(1)]
        if len(pts) < 4:
            continue
        ztop = float(np.percentile(pts[:, 2], 95))
        if not (0.03 < ztop < 0.06):
            continue
        if filled[m].mean() > 0.5:
            top = pts[pts[:, 2] > np.percentile(pts[:, 2], 90) - 0.008]
            out.append(np.median(top[:, :2], 0))
    return out


def rgb_hl_pixels(rgb):
    """Depth-free highlight candidates (for saved RGB frames): saturated blobs enclosed by white
    disks.  Returns list of (u, v)."""
    if _ndi is None:
        return []
    h, s, v = rgb_to_hsv(rgb)
    white = (s < 45) & (v > 200)
    sat = (s > 50)
    wl, wn = _ndi.label(white)
    out = []
    for i in range(1, wn + 1):
        c = wl == i
        if c.sum() < 10:
            continue
        inner = _ndi.binary_fill_holes(c) & ~c & sat
        if inner.sum() >= 6:
            ys, xs = np.nonzero(inner)
            out.append((float(xs.mean()), float(ys.mean())))
    return out

"""Colour segmentation of cubes, bin and button (numpy + cv2)."""
import math
import numpy as np
try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None

COLORS = ("red", "green", "blue")


def hsv(rgb):
    return cv2.cvtColor(np.ascontiguousarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2HSV)


def color_mask(H, color):
    h, s, v = H[..., 0].astype(int), H[..., 1].astype(int), H[..., 2].astype(int)
    sat = (s > 215) & (v > 40)
    if color == "red":
        return sat & ((h <= 8) | (h >= 172))
    if color == "green":
        return sat & (h >= 45) & (h <= 75)
    if color == "blue":
        return sat & (h >= 105) & (h <= 135)
    raise ValueError(color)


def blobs(mask, min_area=4):
    m = mask.astype(np.uint8)
    n, lab, stats, cents = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = []
    for i in range(1, n):
        a = int(stats[i, cv2.CC_STAT_AREA])
        if a < min_area:
            continue
        ys, xs = np.nonzero(lab == i)
        out.append({"area": a, "u": float(xs.mean()), "v": float(ys.mean()),
                    "xs": xs, "ys": ys,
                    "bbox": [int(stats[i, 0]), int(stats[i, 1]), int(stats[i, 2]), int(stats[i, 3])]})
    return out


def top_face(rgb_or_H, blob, H=None):
    """Brightest part of a blob (top face under overhead light)."""
    if H is None:
        H = hsv(rgb_or_H)
    v = H[blob["ys"], blob["xs"], 2].astype(int)
    thr = max(v.max() - 25, int(np.percentile(v, 40)))
    sel = v >= thr
    return blob["xs"][sel], blob["ys"][sel]


def rect_angle(xs, ys):
    """Orientation (radians, mod pi/2) of a square-ish point set via minAreaRect."""
    if len(xs) < 5:
        return None
    pts = np.stack([xs, ys], 1).astype(np.float32)
    (cx, cy), (w, h), ang = cv2.minAreaRect(pts)
    return math.radians(ang) % (math.pi / 2), (cx, cy), (w, h)


def dark_mask(H):
    return (H[..., 2].astype(int) < 45)


def bin_blob(rgb, H=None, exclude=None):
    """Bin = biggest near-black blob (its interior). exclude: optional boolean mask to ignore."""
    if H is None:
        H = hsv(rgb)
    m = dark_mask(H)
    if exclude is not None:
        m &= ~exclude
    bs = blobs(m, min_area=15)
    if not bs:
        return None
    # prefer compact square-ish blobs
    def score(b):
        x, y, w, h = b["bbox"]
        fill = b["area"] / float(max(w * h, 1))
        return b["area"] * (fill if fill > 0.5 else 0.2)
    bs.sort(key=score, reverse=True)
    return bs[0]


def white_mask(H):
    return (H[..., 1].astype(int) < 40) & (H[..., 2].astype(int) > 200)


def button_blob(rgb, H=None, exclude=None, min_area=6):
    if H is None:
        H = hsv(rgb)
    m = white_mask(H)
    if exclude is not None:
        m &= ~exclude
    bs = blobs(m, min_area=min_area)
    return bs


def rim_mask(H):
    h, s, v = H[..., 0].astype(int), H[..., 1].astype(int), H[..., 2].astype(int)
    return (h >= 13) & (h <= 22) & (s >= 50) & (s <= 90) & (v >= 175)


def bin_rim_pixels(H, exclude=None):
    """Lit rim-top pixels of the bin, restricted to the component touching the black interior."""
    m = rim_mask(H)
    if exclude is not None:
        m &= ~exclude
    bb = bin_blob(None, H, exclude=exclude)
    if bb is None or not m.any():
        return None, bb
    x, y, w, hh = bb["bbox"]
    pad = max(w, hh) // 2 + 4
    box = np.zeros_like(m)
    box[max(0, y - pad):y + hh + pad, max(0, x - pad):x + w + pad] = True
    m &= box
    ys, xs = np.nonzero(m)
    if len(xs) < 10:
        return None, bb
    return (xs, ys), bb


def button_detect(H, exclude=None):
    """Button = achromatic blob containing bright base (V>215) and darker cap (V 95-185).
    Returns dict with cap pixels (xs, ys) and whole-blob pixels, or None."""
    s, v = H[..., 1].astype(int), H[..., 2].astype(int)
    m = (s < 20) & (v > 90)
    if exclude is not None:
        m &= ~exclude
    best = None
    for b in blobs(m, min_area=12):
        vv = v[b["ys"], b["xs"]]
        nb = int((vv > 215).sum())
        nc = int(((vv >= 95) & (vv <= 185)).sum())
        x, y, w, h = b["bbox"]
        if nb < 4 or nc < 3 or max(w, h) > 60:
            continue
        fill = b["area"] / float(w * h)
        score = min(nb, 3 * nc) * fill
        if best is None or score > best[0]:
            best = (score, b)
    if best is None:
        return None
    b = best[1]
    vv = v[b["ys"], b["xs"]]
    cap = (vv >= 95) & (vv <= 185)
    return {"blob": b, "cap_xs": b["xs"][cap], "cap_ys": b["ys"][cap], "base_n": int((vv > 215).sum())}

"""Image-domain perception for ButtonUnmask (numpy only).

Images are HxWx3 uint8 arrays. Pixel coordinates: u = column, v = row.
"""
import numpy as np

try:
    from scipy import ndimage as _ndi
except Exception:  # pragma: no cover
    _ndi = None


def label(mask):
    """Connected components (8-connectivity). Returns (labels, n)."""
    if _ndi is not None:
        lab, n = _ndi.label(mask, structure=np.ones((3, 3), int))
        return lab, n
    H, W = mask.shape
    lab = np.zeros((H, W), np.int32)
    n = 0
    for sv, su in zip(*np.nonzero(mask)):
        if lab[sv, su]:
            continue
        n += 1
        stack = [(sv, su)]
        lab[sv, su] = n
        while stack:
            v, u = stack.pop()
            for dv in (-1, 0, 1):
                for du in (-1, 0, 1):
                    vv, uu = v + dv, u + du
                    if 0 <= vv < H and 0 <= uu < W and mask[vv, uu] and not lab[vv, uu]:
                        lab[vv, uu] = n
                        stack.append((vv, uu))
    return lab, n


def color_masks(rgb):
    im = rgb.astype(np.int32)
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    rf = np.maximum(r, 1)
    gf = np.maximum(g, 1)
    bf = np.maximum(b, 1)
    red = (r > 80) & (g < 0.35 * rf) & (b < 0.45 * rf)
    green = (g > 80) & (r < 0.6 * gf) & (b < 0.75 * gf)
    blue = (b > 80) & (r < 0.6 * bf) & (g < 0.75 * bf)
    mx = im.max(-1)
    mn = im.min(-1)
    gray = (mx - mn < 28) & (mx > 110)          # bins, button (bright, unsaturated)
    white = (mx - mn < 22) & (mx > 200)         # top faces
    return {"red": red, "green": green, "blue": blue, "gray": gray, "white": white}


def blobs(mask, min_px=4):
    lab, n = label(mask)
    out = []
    for i in range(1, n + 1):
        vs, us = np.nonzero(lab == i)
        if len(vs) < min_px:
            continue
        out.append({"n": int(len(vs)), "u": float(us.mean()), "v": float(vs.mean()),
                    "us": us, "vs": vs,
                    "umin": int(us.min()), "umax": int(us.max()),
                    "vmin": int(vs.min()), "vmax": int(vs.max())})
    out.sort(key=lambda b: -b["n"])
    return out


def find_cubes(rgb, min_px=4):
    """Largest blob per cube colour: {colour: blob}."""
    m = color_masks(rgb)
    res = {}
    for c in ("red", "green", "blue"):
        bl = blobs(m[c], min_px)
        if bl:
            res[c] = bl[0]
    return res


def min_area_angle(us, vs):
    """Orientation (radians, in [-pi/4, pi/4)) of the min-area bounding square/rect of points,
    measured in image coordinates as atan2(dv, du) of an edge. Returns (angle, w, h)."""
    pts = np.stack([us, vs], 1).astype(np.float64)
    pts = pts - pts.mean(0)
    best = None
    for deg in np.arange(-45.0, 45.0, 1.0):
        a = np.deg2rad(deg)
        c, s = np.cos(a), np.sin(a)
        x = pts[:, 0] * c + pts[:, 1] * s
        y = -pts[:, 0] * s + pts[:, 1] * c
        w = x.max() - x.min() + 1
        h = y.max() - y.min() + 1
        area = w * h
        if best is None or area < best[0] - 1e-9:
            best = (area, a, w, h)
    # refine
    a0 = best[1]
    for a in np.linspace(a0 - np.deg2rad(1), a0 + np.deg2rad(1), 21):
        c, s = np.cos(a), np.sin(a)
        x = pts[:, 0] * c + pts[:, 1] * s
        y = -pts[:, 0] * s + pts[:, 1] * c
        w = x.max() - x.min() + 1
        h = y.max() - y.min() + 1
        if w * h < best[0] - 1e-9:
            best = (w * h, a, w, h)
    ang = (best[1] + np.pi / 4) % (np.pi / 2) - np.pi / 4
    return float(ang), float(best[2]), float(best[3])


def wrap_quarter(a):
    """Wrap an angle to [-pi/4, pi/4)."""
    return (a + np.pi / 4) % (np.pi / 2) - np.pi / 4


def wrap_pi(a):
    return (a + np.pi) % (2 * np.pi) - np.pi

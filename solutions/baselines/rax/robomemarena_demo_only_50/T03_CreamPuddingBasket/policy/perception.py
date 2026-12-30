"""Agentview colour-blob localisation of the cream (blue) and chocolate (red-brown).

Calibrated offline on 50 demonstrations: the blob centroid's camera ray intersected
with the plane z=0.433 plus a per-object offset reproduces the expert grasp xy with
max error 4 mm (cream) / 7 mm (chocolate, along x) on all demos.
"""
import json
import os

try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None

HERE = os.path.dirname(os.path.abspath(__file__))

# demo means of the expert grasp / place points
CREAM_MEAN = (-0.0188, -0.0168)
CHOC_MEAN = (-0.0191, -0.2377)
BASKET_MEAN = (-0.0197, 0.1985)
# ray-plane offsets (fitted on demos, plane z=0.433)
PLANE_Z = 0.433
OFFSETS = {"cream": (0.0049, 0.0016), "choc": (0.0134, 0.0044)}
ROIS = {"cream": (118, 178, 104, 152), "choc": (118, 178, 66, 116)}  # v0, v1, u0, u1
TRUST_RADIUS = 0.045


def _load(name):
    with open(os.path.join(HERE, name)) as fh:
        return json.load(fh)


_CAL = _load("agentview_calib.json")
_REF = _load("ref_agentview64.json")["ref64"]

TRANSFORMS = {
    "id": lambda a: a,
    "flipud": lambda a: a[::-1],
    "fliplr": lambda a: a[:, ::-1],
    "rot180": lambda a: a[::-1, ::-1],
}


def _gray64(img):
    g = img.astype(np.float64).mean(axis=2)
    h, w = g.shape
    if h % 64 or w % 64:
        ys = (np.arange(64) * h // 64)
        xs = (np.arange(64) * w // 64)
        return g[ys][:, xs]
    return g.reshape(64, h // 64, 64, w // 64).mean(axis=(1, 3))


def select_agentview(images, prefer_transform=None):
    """Pick the image (and orientation) best matching the reference agentview.

    Returns (img_in_canonical_orientation, transform_name, score, label) or None.
    """
    if np is None or not images:
        return None
    ref = np.array(_REF, dtype=np.float64)
    best = None
    for label, img in images:
        if img.ndim != 3 or img.shape[0] < 64 or img.shape[1] < 64:
            continue
        for tname, fn in TRANSFORMS.items():
            if prefer_transform and tname != prefer_transform:
                continue
            can = fn(img)
            if can.shape[0] != 256 or can.shape[1] != 256:
                continue
            score = float(np.abs(_gray64(can) - ref).mean())
            if best is None or score < best[2]:
                best = (np.ascontiguousarray(can), tname, score, label)
    return best


def _mask(img, kind):
    im = img.astype(np.int32)
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    if kind == "cream":
        return (b > r + 25) & (b > g + 5)
    return (r > b + 25) & (r > g + 15) & (r + g + b < 330)


def blob(img, kind):
    v0, v1, u0, u1 = ROIS[kind]
    m = _mask(img, kind)[v0:v1, u0:u1]
    vs, us = np.nonzero(m)
    n = len(us)
    if n == 0:
        return None
    return dict(u=float(us.mean() + u0), v=float(vs.mean() + v0), n=int(n),
                su=float(us.std()), sv=float(vs.std()))


def ray_plane(u, v, zp=PLANE_Z):
    K = np.array(_CAL["K"], dtype=np.float64)
    X = np.array(_CAL["extrinsic"], dtype=np.float64)
    R, t = X[:, :3], X[:, 3]
    C = -R.T @ t
    d = R.T @ np.linalg.solve(K, np.array([u, v, 1.0]))
    s = (zp - C[2]) / d[2]
    p = C + s * d
    return float(p[0]), float(p[1])


def locate(img, kind):
    """Return (x, y, info) of the grasp point for `kind`, or (None, None, info)."""
    mean = CREAM_MEAN if kind == "cream" else CHOC_MEAN
    info = {"kind": kind}
    if np is None or img is None:
        info["reason"] = "no image"
        return None, None, info
    b = blob(img, kind)
    info["blob"] = b
    if b is None or b["n"] < 8 or b["n"] > 150 or b["su"] > 6 or b["sv"] > 8:
        info["reason"] = "blob rejected"
        return None, None, info
    x, y = ray_plane(b["u"], b["v"])
    ox, oy = OFFSETS[kind]
    x, y = x + ox, y + oy
    info["raw"] = (x, y)
    if ((x - mean[0]) ** 2 + (y - mean[1]) ** 2) ** 0.5 > TRUST_RADIUS:
        info["reason"] = "outside trust radius"
        return None, None, info
    return x, y, info

"""Bottle localisation from the start-pose wrist camera via a pixel -> world lookup.

lookup(selections) takes a list of (camera, u, v) and returns a list of world points
(x, y, z) or None per selection. Offline it is depth back-projection of the demo
frames; online it is the arena_pixel_to_position tool.
"""
import numpy as np

# Region where the bottle may stand (world, metres). Demo grasp xy spans +-0.025.
X_RANGE = (-0.10, 0.10)
Y_RANGE = (-0.10, 0.10)
Z_RANGE = (0.455, 0.60)      # table ~0.431, bottle top ~0.504, gripper fingers ~0.71
COARSE_STRIDE = 12
FINE_STRIDE = 3
FINE_HALF = 27


def _bottle_mask(pts):
    out = []
    for p in pts:
        if p is None:
            out.append(False)
            continue
        x, y, z = p
        out.append(X_RANGE[0] < x < X_RANGE[1] and Y_RANGE[0] < y < Y_RANGE[1]
                   and Z_RANGE[0] < z < Z_RANGE[1])
    return out


def estimate_bottle(lookup, camera="wrist", size=256, log=print):
    """Returns dict(xy=np.array or None, n=points, top=z) using a coarse then fine pixel grid."""
    coarse = [(camera, u, v) for v in range(COARSE_STRIDE // 2, size, COARSE_STRIDE)
              for u in range(COARSE_STRIDE // 2, size, COARSE_STRIDE)]
    pts = lookup(coarse)
    m = _bottle_mask(pts)
    hits = [(s[1], s[2]) for s, ok in zip(coarse, m) if ok]
    log(f"perception coarse {camera}: {len(hits)} hits of {len(coarse)}")
    if not hits:
        return dict(xy=None, n=0, top=None)
    # Robust centre in pixel space: median of hits.
    uc = float(np.median([h[0] for h in hits]))
    vc = float(np.median([h[1] for h in hits]))
    fine = []
    for dv in range(-FINE_HALF, FINE_HALF + 1, FINE_STRIDE):
        for du in range(-FINE_HALF, FINE_HALF + 1, FINE_STRIDE):
            u, v = int(round(uc + du)), int(round(vc + dv))
            if 0 <= u < size and 0 <= v < size:
                fine.append((camera, u, v))
    fpts = lookup(fine)
    fm = _bottle_mask(fpts)
    good = np.array([p for p, ok in zip(fpts, fm) if ok], dtype=float)
    log(f"perception fine {camera}: {len(good)} hits of {len(fine)} around u={uc:.0f} v={vc:.0f}")
    if len(good) < 5:
        good = np.array([p for p, ok in zip(pts, m) if ok], dtype=float)
    # Use the top part of the bottle (within 2 cm of the highest point) to avoid side faces.
    ztop = np.percentile(good[:, 2], 90)
    top = good[good[:, 2] > ztop - 0.02]
    xy = np.median(top[:, :2], axis=0) if len(top) >= 3 else np.median(good[:, :2], axis=0)
    # Second pass: reject outliers > 4 cm from the median.
    d = np.linalg.norm(top[:, :2] - xy, axis=1)
    top2 = top[d < 0.04]
    if len(top2) >= 3:
        xy = top2[:, :2].mean(axis=0)
    return dict(xy=np.asarray(xy, float), n=int(len(good)), top=float(ztop))

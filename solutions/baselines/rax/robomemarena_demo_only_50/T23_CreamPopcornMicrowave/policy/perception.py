"""RGB-only perception for the fixed agentview camera (256x256, upright).

Features are pixel statistics; world positions come from linear maps fitted on the
50 expert demonstrations (calib.json, produced by experiments/fit_calib.py).
"""
import numpy as np

# Regions of interest (rows v, cols u) in the 256x256 agentview image.
MW_ROWS = (88, 200)
MW_COLS = (150, 256)
OBJ_ROWS = (135, 200)
OBJ_COLS = (60, 160)


def microwave_mask(img):
    im = img.astype(np.int16)
    mx = im.max(-1)
    mn = im.min(-1)
    m = (mx < 52) & ((mx - mn) < 14)
    out = np.zeros(m.shape, bool)
    r0, r1 = MW_ROWS
    c0, c1 = MW_COLS
    out[r0:r1, c0:c1] = m[r0:r1, c0:c1]
    return out


def largest_component(mask):
    """4-connected largest component (simple BFS, no scipy dependency)."""
    h, w = mask.shape
    lab = np.zeros((h, w), np.int32)
    best, best_n, cur = None, 0, 0
    ys, xs = np.nonzero(mask)
    for y0, x0 in zip(ys, xs):
        if lab[y0, x0]:
            continue
        cur += 1
        stack = [(y0, x0)]
        lab[y0, x0] = cur
        pts = []
        while stack:
            y, x = stack.pop()
            pts.append((y, x))
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                yy, xx = y + dy, x + dx
                if 0 <= yy < h and 0 <= xx < w and mask[yy, xx] and not lab[yy, xx]:
                    lab[yy, xx] = cur
                    stack.append((yy, xx))
        if len(pts) > best_n:
            best_n, best = len(pts), pts
    out = np.zeros_like(mask)
    if best:
        p = np.array(best)
        out[p[:, 0], p[:, 1]] = True
    return out


def microwave_features(img):
    m = largest_component(microwave_mask(img))
    n = int(m.sum())
    if n < 300:
        return None, {"mw_pixels": n}
    vs, us = np.nonzero(m)
    # per-row leftmost column (the door/handle face) and bottom edge
    rows = np.unique(vs)
    left = np.array([us[vs == r].min() for r in rows])
    right = np.array([us[vs == r].max() for r in rows])
    bottom = vs.max()
    # bottom-left: leftmost column among the lowest 10 rows
    low = vs >= bottom - 10
    feat = np.array([
        us.mean(), vs.mean(), float(bottom), float(np.median(left)), float(np.median(right)),
        float(us[low].min()), float(vs.min()),
    ])
    return feat, {"mw_pixels": n}


def object_blobs(img):
    """Return list of (u, v, n, redness) for colourful blobs on the table, left to right."""
    im = img.astype(np.int16)
    r0, r1 = OBJ_ROWS
    c0, c1 = OBJ_COLS
    sub = im[r0:r1, c0:c1]
    mx = sub.max(-1)
    mn = sub.min(-1)
    m = ((mx - mn) > 40) | (mx < 95)
    # column projection split
    cols = m.sum(0)
    occupied = cols > 0
    blobs = []
    u = 0
    W = len(cols)
    while u < W:
        if occupied[u]:
            s = u
            while u < W and occupied[u]:
                u += 1
            e = u
            mm = np.zeros_like(m)
            mm[:, s:e] = m[:, s:e]
            n = int(mm.sum())
            if n >= 8:
                vs, us = np.nonzero(mm)
                px = sub[vs, us]
                red = float(((px[:, 0] - px[:, 2]) > 30).mean())
                blobs.append((us.mean() + c0, vs.mean() + r0, n, red))
        else:
            u += 1
    return blobs


def object_features(img):
    blobs = object_blobs(img)
    info = {"blobs": [[round(float(x), 2) for x in b] for b in blobs]}
    if len(blobs) < 2:
        return None, None, info
    # keep the two largest blobs, order left-to-right
    two = sorted(sorted(blobs, key=lambda b: -b[2])[:2], key=lambda b: b[0])
    left, right = two
    # popcorn has red/orange pixels; cream is blue. Default: left popcorn, right cream.
    pop, cream = left, right
    # Swap only on a strong colour signal (all 50 demos: popcorn left, red frac ~0.3 vs cream 0.0).
    if right[3] > 0.15 and left[3] < 0.05:
        pop, cream = right, left
    info["swapped"] = pop is right
    return np.array(cream[:2]), np.array(pop[:2]), info


def apply_linear(coef, feat):
    """coef: list of rows, each [w..., b]; returns coef @ [feat, 1]."""
    c = np.asarray(coef, float)
    return c @ np.append(np.asarray(feat, float), 1.0)

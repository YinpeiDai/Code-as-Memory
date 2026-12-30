"""Pure-numpy RGB perception for the initial (home-pose) views."""
import numpy as np

TABLE_RGB = np.array([163.0, 148.0, 130.0])

def popcorn_pixel(wrist_rgb):
    """Centroid (u, v) of the popcorn box in the home-pose wrist image, or None.
    The box sits in the right part of the image on the beige table."""
    w = np.asarray(wrist_rgb, dtype=np.float64)
    roi = w[40:200, 165:256]
    dist = np.abs(roi - TABLE_RGB).sum(-1)
    m = dist > 60
    n = int(m.sum())
    if n < 80 or n > 2500:
        return None, n
    vs, us = np.nonzero(m)
    # robust: keep pixels near the median
    mu, mv = np.median(us), np.median(vs)
    keep = (np.abs(us - mu) < 25) & (np.abs(vs - mv) < 35)
    if keep.sum() < 60:
        return None, n
    us, vs = us[keep], vs[keep]
    u = 0.5 * (us.min() + us.max()) + 165
    v = 0.5 * (vs.min() + vs.max()) + 40
    return (float(u), float(v)), int(keep.sum())


def _mask(rgb):
    return np.abs(np.asarray(rgb, dtype=np.float64) - TABLE_RGB).sum(-1) > 60


def basket_features(wrist_rgb):
    """Edges of the target (near-centre-left) basket in the home-pose wrist image.
    Returns (u_right, v_top, v_bottom) or None."""
    m = _mask(wrist_rgb)
    # right edge: per row in the basket's middle band, rightmost basket column
    rights = []
    for v in range(95, 170):
        row = m[v, :140]
        # first column from left where a run of 6 table pixels starts after basket
        run = 0
        edge = None
        for u in range(0, 140):
            if not row[u]:
                run += 1
                if run >= 6:
                    edge = u - 6
                    break
            else:
                run = 0
        if edge is not None and edge > 20:
            rights.append(edge)
    if len(rights) < 20:
        return None
    ur = float(np.median(rights))
    # vertical profile over columns well inside the basket
    c0, c1 = 8, int(max(12, ur - 25))
    frac = m[:, c0:c1].mean(1)
    # gap between the two baskets: lowest fraction in rows 30..100
    seg = frac[30:100]
    gap = int(np.argmin(seg)) + 30
    v = gap
    while v < 140 and frac[v] < 0.6:
        v += 1
    vt = v
    v = 160
    while v < 230 and frac[v] > 0.4:
        v += 1
    vb = v
    return ur, float(vt), float(vb)


def box_pixel(wrist_rgb, u0, u1, v0, v1):
    """Bounding-box centre (u, v) of a coloured box on the table inside a ROI, or None."""
    m = _mask(wrist_rgb)[v0:v1, u0:u1]
    n = int(m.sum())
    if n < 80 or n > 2500:
        return None, n
    vs, us = np.nonzero(m)
    mu, mv = np.median(us), np.median(vs)
    keep = (np.abs(us - mu) < 25) & (np.abs(vs - mv) < 35)
    if keep.sum() < 60:
        return None, n
    us, vs = us[keep], vs[keep]
    return (float(0.5 * (us.min() + us.max()) + u0), float(0.5 * (vs.min() + vs.max()) + v0)), int(keep.sum())


def butter_pixel(wrist_rgb):
    return box_pixel(wrist_rgb, 100, 165, 60, 190)

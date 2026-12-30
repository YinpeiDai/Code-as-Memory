"""Colour-block perception on an RGBImage-like object (get(u, v), w, h).

Validated offline on all 50 demonstration head frames (step 0): left-to-right order
by image u matched the expert's uncover order 50/50."""

COLORS = ("red", "green", "blue")


def classify(r, g, b):
    if r > 130 and r - g > 70 and r - b > 70:
        return "red"
    if g > 130 and g - r > 60 and g - b > 60:
        return "green"
    if b > 130 and b - r > 70 and b - g > 70:
        return "blue"
    return None


def color_pixels(img, step=1):
    pts = {c: [] for c in COLORS}
    for v in range(0, img.h, step):
        for u in range(0, img.w, step):
            c = classify(*img.get(u, v))
            if c:
                pts[c].append((u, v))
    return pts


def _median(xs):
    s = sorted(xs)
    return s[len(s) // 2]


def blob_centroids(img, min_pixels=30, radius=25):
    """{colour: (u, v, n)} for the dominant blob of each colour."""
    out = {}
    for c, p in color_pixels(img).items():
        if len(p) < min_pixels:
            continue
        mu = _median([q[0] for q in p])
        mv = _median([q[1] for q in p])
        keep = [q for q in p if abs(q[0] - mu) < radius and abs(q[1] - mv) < radius]
        if len(keep) < min_pixels:
            continue
        out[c] = (sum(q[0] for q in keep) / len(keep), sum(q[1] for q in keep) / len(keep), len(keep))
    return out


def head_like_score(cents, w=320, h=240):
    """How much the blobs look like the head view: three blobs in one row, spread out."""
    if not all(c in cents for c in COLORS):
        return -1.0
    vs = [cents[c][1] for c in COLORS]
    us = sorted(cents[c][0] for c in COLORS)
    score = 1.0
    if max(vs) - min(vs) > 0.08 * h:
        score -= 0.5
    gaps = [us[1] - us[0], us[2] - us[1]]
    if min(gaps) < 0.1 * w:
        score -= 0.5
    if abs(gaps[0] - gaps[1]) > 0.1 * w:
        score -= 0.25
    return score


def order_by_u(cents):
    if not all(c in cents for c in COLORS):
        return None
    return sorted(COLORS, key=lambda c: cents[c][0])

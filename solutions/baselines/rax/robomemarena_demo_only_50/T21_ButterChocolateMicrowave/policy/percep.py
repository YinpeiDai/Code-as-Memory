"""Microwave handle and chocolate grasp localisation from agentview depth via
arena_pixel_to_position samples. Pure Python."""

MW_PIX = [(u, v) for v in range(88, 181, 2) for u in range(168, 246, 2)]
CH_PIX = [(u, v) for v in range(150, 187) for u in range(84, 114)]


def _pct(vals, q):
    s = sorted(vals)
    if not s:
        return None
    k = (len(s) - 1) * q / 100.0
    lo = int(k); hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def mw_features(points):
    P = [p for p in points if p is not None and 0.45 < p[2] < 0.9 and 0.25 < p[1] < 0.8 and -0.25 < p[0] < 0.5]
    if len(P) < 150:
        return None
    xs = [p[0] for p in P]
    thr = _pct(xs, 85)
    front = _pct([x for x in xs if x > thr], 50)
    ymean = sum(p[1] for p in P) / len(P)
    return [front, ymean, len(P)]


def ch_features(points):
    P = [p for p in points if p is not None and 0.44 < p[2] < 0.6 and -0.30 < p[1] < -0.142 and 0.0 < p[0] < 0.35]
    if len(P) < 25:
        return None
    return [sum(p[0] for p in P) / len(P), sum(p[1] for p in P) / len(P), len(P)]


def apply(coef, f):
    # coef: 3x2 (rows: feat0, feat1, bias)
    return [coef[0][j] * f[0] + coef[1][j] * f[1] + coef[2][j] for j in range(2)]

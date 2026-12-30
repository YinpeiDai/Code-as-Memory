"""Scene perception from sampled world points (pixel -> world xyz) and RGB.

All functions take numpy arrays only so they can be tested offline on demonstrations.
"""
import numpy as np
from geometry import AGENT_K, AGENT_E, WRIST_K, project

CAB_TOP_Z = 0.663
CAB_HALF_Y = 0.092
CAB_HALF_X = 0.125
CHOC_TOP_Z = 0.692
BUTTER_TOP_Z = 0.682
SPLIT_Z = 0.6865      # chocolate top above, butter top below
OBJ_MIN_Z = 0.675


def agent_sample_pixels(rgb, step=2, rows=(82, 156), dark=95, cap=1400):
    """Dark pixels in the band where cabinet tops project in agentview."""
    lum = rgb[..., :3].astype(float).mean(-1)
    vs, us = np.mgrid[rows[0]:rows[1]:step, 0:256:step]
    vs = vs.ravel(); us = us.ravel()
    keep = lum[vs, us] < dark
    uv = np.stack([us[keep], vs[keep]], 1)
    if len(uv) > cap:
        idx = np.linspace(0, len(uv) - 1, cap).astype(int)
        uv = uv[idx]
    return uv


def _largest_run(vals, bin_w=0.01, gap=2):
    """Indices of values in the largest contiguous histogram run."""
    if len(vals) == 0:
        return np.zeros(0, bool)
    lo, hi = vals.min(), vals.max()
    nb = max(1, int(np.ceil((hi - lo) / bin_w)) + 1)
    b = ((vals - lo) / bin_w).astype(int)
    h = np.bincount(b, minlength=nb)
    occ = h > 0
    runs = []; s = None; last = -10
    for i in range(nb):
        if occ[i]:
            if s is None or i - last > gap:
                if s is not None:
                    runs.append((s, last))
                s = i
            last = i
    if s is not None:
        runs.append((s, last))
    best = max(runs, key=lambda r: h[r[0]:r[1] + 1].sum())
    return (b >= best[0]) & (b <= best[1])


def cabinets_from_points(P):
    """P: Nx3 world points (nan allowed). Returns dict side->(cx, cy, info)."""
    P = P[np.all(np.isfinite(P), 1)]
    top = P[(np.abs(P[:, 2] - CAB_TOP_Z) < 0.011) & (np.abs(P[:, 0]) < 0.4)]
    out = {}
    for side, sel in (('c1', top[:, 1] < -0.03), ('c2', top[:, 1] > 0.03)):
        Q = top[sel]
        if len(Q) < 15:
            continue
        Q = Q[_largest_run(Q[:, 1])]
        Q = Q[_largest_run(Q[:, 0])]
        if len(Q) < 15:
            continue
        y2, y98 = np.percentile(Q[:, 1], [2, 98])
        x2, x98 = np.percentile(Q[:, 0], [2, 98])
        width = y98 - y2
        cy = 0.5 * (y2 + y98)
        # If the measured width is too small (occlusion), anchor on the outer edge.
        if width < 2 * CAB_HALF_Y - 0.03:
            cy = (y2 + CAB_HALF_Y) if side == 'c1' else (y98 - CAB_HALF_Y)
        cx = 0.5 * (x2 + x98)
        if x98 - x2 < 2 * CAB_HALF_X - 0.05:
            cx = x2 + CAB_HALF_X  # far (base side) edge is the least occluded in agentview
        out[side] = dict(cx=float(cx), cy=float(cy), n=int(len(Q)), width=float(width),
                         xlen=float(x98 - x2), y=(float(y2), float(y98)), x=(float(x2), float(x98)))
    return out


def wrist_sample_pixels(E, cab, step=3, margin=0.03):
    """Grid of wrist pixels covering cabinet top footprint (cab: dict cx, cy)."""
    cx, cy = cab['cx'], cab['cy']
    corners = np.array([[cx + sx * (CAB_HALF_X + margin), cy + sy * (CAB_HALF_Y + margin), CAB_TOP_Z]
                        for sx in (-1, 1) for sy in (-1, 1)])
    uv, _ = project(WRIST_K, E, corners)
    u0, v0 = np.clip(np.floor(uv.min(0)), 0, 255).astype(int)
    u1, v1 = np.clip(np.ceil(uv.max(0)), 0, 255).astype(int)
    vs, us = np.mgrid[v0:v1 + 1:step, u0:u1 + 1:step]
    return np.stack([us.ravel(), vs.ravel()], 1)


def objects_from_points(P, cab, rgb_vals=None):
    """Return dict with 'choc' and/or 'butter' centers (x, y) from wrist points."""
    ok = np.all(np.isfinite(P), 1)
    P = P[ok]
    cx, cy = cab['cx'], cab['cy']
    inside = (np.abs(P[:, 0] - cx) < CAB_HALF_X + 0.015) & (np.abs(P[:, 1] - cy) < CAB_HALF_Y + 0.015)
    O = P[inside & (P[:, 2] > OBJ_MIN_Z) & (P[:, 2] < 0.80)]
    res = {'n_obj_pts': int(len(O))}
    hi = O[O[:, 2] >= SPLIT_Z]
    lo = O[O[:, 2] < SPLIT_Z]
    if len(hi) >= 8:
        hi = hi[_largest_run(hi[:, 0], 0.01, 1)]
        hi = hi[_largest_run(hi[:, 1], 0.01, 1)]
    if len(hi) >= 8:
        res['choc'] = _center(hi, (0.080, 0.046))
        res['choc_n'] = int(len(hi))
        # remove chocolate side pixels from the low set
        if len(lo):
            d = np.min(np.abs(lo[:, None, 0] - hi[None, :, 0]) + np.abs(lo[:, None, 1] - hi[None, :, 1]), 1)
            lo = lo[d > 0.012]
    if len(lo) >= 8:
        lo = lo[_largest_run(lo[:, 0], 0.01, 1)]
        lo = lo[_largest_run(lo[:, 1], 0.01, 1)]
    if len(lo) >= 8:
        res['butter'] = _center(lo, (0.075, 0.038))
        res['butter_n'] = int(len(lo))
    return res


def _center(Q, size):
    c = []
    for ax in (0, 1):
        a, b = np.percentile(Q[:, ax], [3, 97])
        ext = b - a
        mid = 0.5 * (a + b)
        c.append(float(mid))
    return np.array(c)

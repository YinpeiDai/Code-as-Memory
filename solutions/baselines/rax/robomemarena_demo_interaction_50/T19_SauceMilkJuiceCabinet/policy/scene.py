import numpy as np
from scipy import ndimage


def find_cabinets(o, cam="agentview"):
    """Return (top_z, [cabinet dicts sorted by y]) from top-surface points."""
    P = o.points(cam).reshape(-1, 3)
    with np.errstate(invalid='ignore'):
        ok = (np.abs(P[:, 0]) < 0.45) & (np.abs(P[:, 1]) < 0.7) & (P[:, 2] > 0.5) & (P[:, 2] < 0.85)
    Z = P[ok, 2]
    hist, edges = np.histogram(Z, bins=np.arange(0.5, 0.85, 0.004))
    k = int(np.argmax(hist))
    top_z = float(np.median(Z[(Z >= edges[k] - 0.004) & (Z < edges[k + 1] + 0.004)]))
    sel = ok & (np.abs(P[:, 2] - top_z) < 0.006)
    Q = P[sel][:, :2]
    # 1-D clustering along y with gaps
    ys = np.sort(Q[:, 1])
    gaps = np.where(np.diff(ys) > 0.04)[0]
    bounds = [ys[0]] + [ys[g] + 1e-6 for g in gaps] + [ys[-1] + 1e-6]
    splits = [-1e9] + [(ys[g] + ys[g + 1]) / 2 for g in gaps] + [1e9]
    cabs = []
    for lo, hi in zip(splits[:-1], splits[1:]):
        q = Q[(Q[:, 1] > lo) & (Q[:, 1] <= hi)]
        if len(q) < 60:
            continue
        lo_p, hi_p = np.percentile(q, 2, 0), np.percentile(q, 98, 0)
        cabs.append(dict(n=len(q), box=(lo_p[0], hi_p[0], lo_p[1], hi_p[1]), center=(lo_p + hi_p) / 2))
    cabs.sort(key=lambda c: c["center"][1])
    return top_z, cabs

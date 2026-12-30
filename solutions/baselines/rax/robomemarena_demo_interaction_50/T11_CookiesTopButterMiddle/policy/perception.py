import numpy as np

CAB_TOP_Z = 0.714
OBJ_PRIOR = {'cookies': (0.222, -0.325), 'butter': (0.115, -0.201)}


def detect_cabinet(P):
    """Return dict with top handle grasp point and middle handle grasp point from agentview points."""
    m = (P[..., 1] > 0.25) & (P[..., 1] < 0.9) & (P[..., 0] > -0.05) & (P[..., 0] < 0.5) & (P[..., 2] > 0.5) & (P[..., 2] < 1.2)
    pts = P[m]
    pts = pts[np.isfinite(pts).all(1)]
    if len(pts) < 200:
        return None
    ztop = np.percentile(pts[:, 2], 99)
    top = pts[np.abs(pts[:, 2] - ztop) < 0.015]
    if len(top) < 200:
        return None
    x0, x1 = np.percentile(top[:, 0], 1), np.percentile(top[:, 0], 99)
    y0, y1 = np.percentile(top[:, 1], 1), np.percentile(top[:, 1], 99)
    xc = (x0 + x1) / 2
    res = dict(ztop=float(ztop), x0=float(x0), x1=float(x1), y0=float(y0), y1=float(y1), n=int(len(top)),
               top_handle=np.array([xc - 0.003, y0 - 0.018, 0.675]),
               mid_handle=np.array([xc - 0.002, y0 - 0.015, 0.607]))
    res['ok'] = bool(abs(ztop - CAB_TOP_Z) < 0.02 and 0.22 < (x1 - x0) < 0.28)
    return res


def detect_object(P, name, r=0.05):
    prior = OBJ_PRIOR[name]
    m = (P[..., 2] > 0.418) & (P[..., 2] < 0.55) & (np.hypot(P[..., 0] - prior[0], P[..., 1] - prior[1]) < r)
    pts = P[m]
    pts = pts[np.isfinite(pts).all(1)]
    if len(pts) < 20:
        return None
    xy = np.median(pts[:, :2], 0)
    return dict(xy=xy, ztop=float(np.percentile(pts[:, 2], 95)), n=int(len(pts)))

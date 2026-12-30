"""Pure-numpy perception shared by the controller and the offline data builder."""
import numpy as np

MILK_ROI = (88, 122, 122, 145)   # u0, u1, v0, v1 (agentview 256x256, upright)
MUG_ROI = (104, 134, 143, 180)
TABLE_REF = (140, 190, 50, 90)    # v0, v1, u0, u1 region of plain table
TABLE_CHECK_PX = [(60, 150), (75, 185), (180, 150), (160, 186)]  # (u, v) plain-table pixels
TABLE_Z = 0.430


def table_mask(rgb):
    im = np.asarray(rgb).astype(int)
    v0, v1, u0, u1 = TABLE_REF
    tab = np.median(im[v0:v1, u0:u1].reshape(-1, 3), axis=0)
    return np.abs(im - tab).sum(-1) > 60


def roi_pixels(mask, roi):
    u0, u1, v0, v1 = roi
    sub = mask[v0:v1, u0:u1]
    vs, us = np.where(sub)
    return us + u0, vs + v0


def select_pixels(rgb, roi, n):
    """Deterministic, evenly spaced subset of the object's mask pixels (u, v)."""
    us, vs = roi_pixels(table_mask(rgb), roi)
    if len(us) == 0:
        return []
    idx = np.unique(np.linspace(0, len(us) - 1, min(n, len(us))).round().astype(int))
    return [(int(us[i]), int(vs[i])) for i in idx]


def robust_xy(points, zmin=0.445, zmax=0.70):
    P = np.asarray(points, float).reshape(-1, 3)
    ok = np.isfinite(P).all(1) & (P[:, 2] > zmin) & (P[:, 2] < zmax)
    if ok.sum() < 4:
        return None
    return np.median(P[ok], axis=0)


def rgb_features(rgb):
    """[milk_u, milk_v, milk_n, mug_u, mug_v, mug_n] from mask centroids."""
    m = table_mask(rgb)
    out = []
    for roi in (MILK_ROI, MUG_ROI):
        us, vs = roi_pixels(m, roi)
        if len(us) < 5:
            out += [np.nan, np.nan, len(us)]
        else:
            out += [us.mean(), vs.mean(), len(us)]
    return np.array(out, float)

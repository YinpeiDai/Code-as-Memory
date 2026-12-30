"""RGB-only perception for T24 (fixed agentview camera). Pure numpy."""
import numpy as np

MW_ROI = (80, 180, 150, 256)   # rows, cols of microwave search region
MW_THR = 50                    # max-channel threshold for the dark microwave body
BOX_ROI = (148, 190, 85, 132)  # region holding popcorn (left) and cookies (right)
BOX_THR = 70                   # |rgb - table median| L1 threshold


def microwave_features(im):
    r0, r1, c0, c1 = MW_ROI
    r = im[r0:r1, c0:c1].astype(int)
    m = r.max(2) < MW_THR
    vs, us = np.nonzero(m)
    if len(us) < 500:
        raise ValueError("microwave mask too small: %d" % len(us))
    return np.array([us.mean() + c0, vs.mean() + r0, float(len(us))])


def box_features(im):
    r0, r1, c0, c1 = BOX_ROI
    r = im[r0:r1, c0:c1].astype(int)
    med = np.median(r.reshape(-1, 3), 0)
    m = np.abs(r - med).sum(2) > BOX_THR
    vs, us = np.nonzero(m)
    if len(us) < 40:
        raise ValueError("box mask too small: %d" % len(us))
    cols = np.unique(us)
    gaps = np.diff(cols)
    if len(gaps) == 0:
        raise ValueError("single box column")
    k = int(np.argmax(gaps))
    if gaps[k] < 3:
        raise ValueError("boxes not separated")
    split = cols[k] + gaps[k] / 2.0
    L = us < split
    R = ~L
    if L.sum() < 20 or R.sum() < 20:
        raise ValueError("box blob too small %d %d" % (L.sum(), R.sum()))
    # popcorn = left (smaller world y), cookies = right
    return (np.array([us[L].mean() + c0, vs[L].mean() + r0, float(L.sum())]),
            np.array([us[R].mean() + c0, vs[R].mean() + r0, float(R.sum())]))

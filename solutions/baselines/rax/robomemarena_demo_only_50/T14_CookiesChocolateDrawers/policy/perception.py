"""Pure-numpy image features for the cabinet and the two target boxes (agentview frame 0)."""
import numpy as np

ROIS = {'cookie': (160, 195, 62, 100), 'choc': (112, 135, 78, 100)}  # v0, v1, u0, u1


def cabinet_feats(im):
    im = np.asarray(im, dtype=float)
    g = im.mean(2)
    roi = np.zeros(g.shape, bool)
    roi[85:200, 150:250] = True
    m = (g < 55) & roi & (np.abs(im[..., 0] - im[..., 2]) < 25)
    vs, us = np.nonzero(m)
    if len(vs) < 500:
        return None
    return [float(us.mean()), float(vs.mean()), float(len(vs))]


def blob(im, name):
    v0, v1, u0, u1 = ROIS[name]
    c = np.asarray(im, dtype=float)[v0:v1, u0:u1]
    tab = np.median(c.reshape(-1, 3), 0)
    d = np.abs(c - tab).sum(2)
    m = d > 60
    vs, us = np.nonzero(m)
    if len(vs) < 5:
        return None
    return [float(us.mean() + u0), float(vs.mean() + v0), float(len(vs))]

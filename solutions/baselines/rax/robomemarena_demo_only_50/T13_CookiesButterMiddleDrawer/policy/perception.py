"""Image features from the frame-0 agentview image (fixed camera)."""
import numpy as np

CAB_BOX = (95, 200, 165, 256)   # v0, v1, u0, u1
CAB_THR = 55
COOKIE_BOX = (166, 188, 68, 92)

def cabinet_mask(im):
    im = np.asarray(im)[..., :3].astype(int)
    v0, v1, u0, u1 = CAB_BOX
    m = np.zeros(im.shape[:2], bool)
    m[v0:v1, u0:u1] = im[v0:v1, u0:u1].max(2) < CAB_THR
    return m

def cabinet_feat(im):
    """(u_mean, v_mean, pixel_count) of the dark cabinet pixels."""
    m = cabinet_mask(im)
    vs, us = np.nonzero(m)
    if len(us) == 0:
        return np.array([np.nan, np.nan, 0.0])
    return np.array([us.mean(), vs.mean(), float(len(us))])

def cookie_feat(im):
    v0, v1, u0, u1 = COOKIE_BOX
    c = np.asarray(im)[v0:v1, u0:u1, :3].astype(float)
    sat = c.max(2) - c.min(2)
    w = (sat > 60) | (c.mean(2) < 110)
    vs, us = np.nonzero(w)
    if len(us) == 0:
        return np.array([np.nan, np.nan, 0.0])
    return np.array([us.mean() + u0, vs.mean() + v0, float(len(us))])

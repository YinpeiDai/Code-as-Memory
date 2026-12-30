"""Frame-0 perception: image features for microwave (agentview) and cookie/chocolate (wrist)."""
import numpy as np

TABLE = np.array([172.0, 156.0, 135.0])


def _blob_stats(mask):
    vs, us = np.nonzero(mask)
    if len(us) < 5:
        return None
    return [us.mean(), vs.mean(), np.percentile(us, 5), np.percentile(us, 95),
            np.percentile(vs, 5), np.percentile(vs, 95), float(len(us))]


def wrist_features(wr):
    """Cookie (left) and chocolate (right) boxes in the initial wrist image."""
    img = wr.astype(float)
    diff = np.abs(img - TABLE).sum(2)
    roi = np.zeros(diff.shape, bool)
    roi[0:110, 60:250] = True
    mask = (diff > 90) & roi
    # split columns: find gap between the two boxes via column histogram
    cols = mask.sum(0).astype(float)
    on = np.nonzero(cols > 1)[0]
    if len(on) < 4:
        return None
    # largest gap between occupied columns
    gaps = np.diff(on)
    k = int(np.argmax(gaps))
    if gaps[k] < 3:
        return None
    split = (on[k] + on[k + 1]) / 2.0
    uu = np.arange(mask.shape[1])[None, :]
    left = _blob_stats(mask & (uu < split))
    right = _blob_stats(mask & (uu >= split))
    if left is None or right is None:
        return None
    return left, right


def microwave_features(av):
    img = av.astype(float)
    mx = img.max(2)
    roi = np.zeros(mx.shape, bool)
    roi[85:185, 160:245] = True
    mask = (mx < 55) & roi
    s = _blob_stats(mask)
    # handle: light grey, low saturation pixels left of the dark body
    sat = img.max(2) - img.min(2)
    hroi = np.zeros(mx.shape, bool)
    hroi[110:165, 165:200] = True
    hmask = hroi & (sat < 20) & (mx > 110) & (mx < 230)
    h = _blob_stats(hmask)
    return s, h


def features(av, wr):
    w = wrist_features(wr)
    m, h = microwave_features(av)
    if w is None or m is None:
        return None
    left, right = w
    vec = list(m[:6]) + left[:6] + right[:6]
    return np.array(vec, float), (h is not None)

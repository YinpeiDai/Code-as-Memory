import os
import numpy as np
from vision import gray, match_template
from policy import PAN_DEFAULT

_HERE = os.path.dirname(os.path.abspath(__file__))
REF = np.load(os.path.join(_HERE, 'agentview_ref0.npy'))
WREF = np.load(os.path.join(_HERE, 'wrist_ref0.npy'))
PAN_FIT = np.load(os.path.join(_HERE, 'pan_fit.npy'))   # rows: dv, du, 1 -> (x, y)
TOP, LEFT, H, W = 122, 122, 52, 66
TMPL = gray(REF)[TOP:TOP + H, LEFT:LEFT + W]


def pan_from_rgb(img, min_score=0.6):
    """Returns (pan_xy, score, used_default)."""
    g = gray(img)
    if g.shape != REF.shape[:2]:
        return PAN_DEFAULT.copy(), -1.0, True
    dv, du, s = match_template(g, TMPL, TOP, LEFT, search=14)
    xy = np.array([dv, du, 1.0]) @ PAN_FIT
    if s < min_score or np.linalg.norm(xy - PAN_DEFAULT) > 0.06:
        return PAN_DEFAULT.copy(), s, True
    return xy, s, False


def agentview_similarity(img):
    """Correlation with the reference agentview frame 0 (to pick camera / orientation)."""
    a = gray(img); b = gray(REF)
    if a.shape != b.shape:
        return -1.0
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-9))

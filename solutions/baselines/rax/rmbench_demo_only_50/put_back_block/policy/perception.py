"""Head-camera perception of the red block (fixed head calibration from demos)."""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_cal = json.load(open(os.path.join(HERE, 'calib.json')))
K = np.array(_cal['head_K'], float)
E = np.array(_cal['head_extrinsic'], float)
TEMPLATES = {n: np.load(os.path.join(HERE, f'{n}_template.npy')).astype(float)
             for n in ('head', 'lw', 'rw')}

BUTTON_XY = np.array([-0.251, -0.100])
BLOCK_TOP = 0.782


def set_calib(Kn, En):
    global K, E
    K = np.array(Kn, float)
    E = np.array(En, float)


def red_mask(img):
    im = img[..., :3].astype(int)
    return (im[..., 0] > 140) & (im[..., 1] < 100) & (im[..., 2] < 100)


def components(mask, min_px=15):
    """Simple 4-connected components; returns list of (us, vs)."""
    H, W = mask.shape
    lab = np.zeros(mask.shape, dtype=np.int32)
    comps = []
    ys, xs = np.nonzero(mask)
    for y0, x0 in zip(ys, xs):
        if lab[y0, x0]:
            continue
        n = len(comps) + 1
        stack = [(y0, x0)]
        lab[y0, x0] = n
        pu, pv = [], []
        while stack:
            y, x = stack.pop()
            pu.append(x)
            pv.append(y)
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                yy, xx = y + dy, x + dx
                if 0 <= yy < H and 0 <= xx < W and mask[yy, xx] and not lab[yy, xx]:
                    lab[yy, xx] = n
                    stack.append((yy, xx))
        comps.append((np.array(pu, float), np.array(pv, float)))
    return [c for c in comps if len(c[0]) >= min_px]


def ray_plane(us, vs, h):
    Rw, t = E[:, :3], E[:, 3]
    C = -Rw.T @ t
    d = (Rw.T @ (np.linalg.inv(K) @ np.stack([us, vs, np.ones_like(us)]))).T
    s = (h - C[2]) / d[:, 2]
    return C + s[:, None] * d


def project(p):
    Rw, t = E[:, :3], E[:, 3]
    pc = Rw @ np.asarray(p, float) + t
    uv = K @ pc
    return uv[:2] / uv[2]


def comp_xy(us, vs):
    """Block centre estimate (in ee-grasp coordinates) from a red component.

    Calibrated on demo frames: x = median of top-plane projection (+0.006),
    y = 98th percentile (far edge of top face) - 0.018.
    """
    P = ray_plane(us, vs, BLOCK_TOP)
    x = float(np.median(P[:, 0])) + 0.006
    y = float(np.percentile(P[:, 1], 98)) - 0.018
    return np.array([x, y])


def locate_blocks(img):
    """List of (xy, npix) red non-button components sorted by size."""
    if img is None or img.ndim != 3:
        return []
    m = red_mask(img)
    out = []
    for us, vs in components(m):
        xy = comp_xy(us, vs)
        if np.linalg.norm(xy - BUTTON_XY) < 0.09:
            continue
        out.append((xy, len(us), (float(us.mean()), float(vs.mean()))))
    out.sort(key=lambda c: -c[1])
    return out


def template_score(img, name):
    """Negative mean abs difference vs a 60x80 template (higher = more similar)."""
    if img is None or img.ndim != 3 or img.shape[2] < 3:
        return -1e9
    H, W = img.shape[:2]
    if (H, W) != (240, 320):
        ys = (np.arange(60) * H / 60).astype(int)
        xs = (np.arange(80) * W / 80).astype(int)
        small = img[ys][:, xs, :3].astype(float)
    else:
        small = img[::4, ::4, :3].astype(float)
    return -float(np.abs(small - TEMPLATES[name]).mean())


def pick_head(images):
    """images: list of arrays (RGB). Return index of head image or None."""
    rgb = [(i, im) for i, im in enumerate(images) if im is not None and im.ndim == 3 and im.shape[2] >= 3]
    if not rgb:
        return None
    best = max(rgb, key=lambda t: template_score(t[1], 'head'))
    return best[0]

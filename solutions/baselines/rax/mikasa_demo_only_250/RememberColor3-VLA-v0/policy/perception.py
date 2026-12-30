"""Pure-numpy perception for RememberColor3: cube blobs in the front camera."""
import json, math, os
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(_HERE, 'front_map.json')) as _fh:
    _MAP = json.load(_fh)
_W = np.array(_MAP['W'])


def _feats(u, v):
    u = (u - 128.0) / 128.0
    v = (v - 128.0) / 128.0
    return np.array([1.0, u, v, u * u, u * v, v * v, u ** 3, v ** 3, u * u * v, u * v * v])


def front_pixel_to_xy(u, v):
    """Map front-camera cube-blob centroid to cube centre xy (world, metres)."""
    return _feats(u, v) @ _W


def is_front_image(img):
    """Front camera: top rows show grey floor/background; wrist sees mostly wood."""
    top = img[:40].astype(int)
    gray = (np.abs(top[..., 0] - top[..., 2]) < 25) & (np.abs(top[..., 0] - top[..., 1]) < 25)
    return gray.mean() > 0.6


def _pixel_hue(im):
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    mx = im.max(-1)
    mn = im.min(-1)
    d = np.maximum(mx - mn, 1e-6)
    h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4))
    return h * 60.0


def _label(mask, hue=None, hue_tol=20.0):
    """4-connected components; neighbours join only when their hues agree."""
    h, w = mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    ys, xs = np.nonzero(mask)
    cur = 0
    comps = []
    for y0, x0 in zip(ys, xs):
        if labels[y0, x0]:
            continue
        cur += 1
        stack = [(y0, x0)]
        labels[y0, x0] = cur
        pix = []
        while stack:
            y, x = stack.pop()
            pix.append((y, x))
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not labels[ny, nx]:
                    if hue is not None:
                        dh = abs(hue[ny, nx] - hue[y, x]) % 360.0
                        if min(dh, 360.0 - dh) > hue_tol:
                            continue
                    labels[ny, nx] = cur
                    stack.append((ny, nx))
        comps.append(np.array(pix))
    return comps


def hue_of(rgb):
    r, g, b = [float(c) for c in rgb]
    mx, mn = max(r, g, b), min(r, g, b)
    if mx - mn < 1e-6:
        return 0.0
    if mx == r:
        h = ((g - b) / (mx - mn)) % 6
    elif mx == g:
        h = (b - r) / (mx - mn) + 2
    else:
        h = (r - g) / (mx - mn) + 4
    return h * 60.0


def find_blobs(img, min_pixels=12, row_min=30):
    """Return list of saturated colour blobs: dict(u, v, n, rgb, hue)."""
    im = img[..., :3].astype(float)
    mx = im.max(-1)
    mn = im.min(-1)
    sat = (mx - mn) / np.maximum(mx, 1e-6)
    mask = (sat > 0.85) & (mx > 60)
    mask[:row_min] = False
    blobs = []
    if mask.sum() > 20000:
        return blobs
    hue = _pixel_hue(im)
    for pix in _label(mask, hue):
        if len(pix) < min_pixels:
            continue
        vs, us = pix[:, 0], pix[:, 1]
        cols = im[vs, us]
        rgb = cols.mean(0)
        blobs.append(dict(u=float(us.mean()), v=float(vs.mean()), n=int(len(pix)),
                          rgb=[float(c) for c in rgb], hue=hue_of(rgb),
                          umin=int(us.min()), umax=int(us.max()), vmin=int(vs.min()), vmax=int(vs.max())))
    return blobs


def merge_same_color(blobs, hue_tol=25.0, dist_tol=12.0):
    """Merge fragments of one cube (faces split by shading) that share hue and are adjacent."""
    out = []
    for b in sorted(blobs, key=lambda b: -b['n']):
        for o in out:
            if hue_dist(o['hue'], b['hue']) < hue_tol and math.hypot(o['u'] - b['u'], o['v'] - b['v']) < dist_tol:
                n = o['n'] + b['n']
                o['u'] = (o['u'] * o['n'] + b['u'] * b['n']) / n
                o['v'] = (o['v'] * o['n'] + b['v'] * b['n']) / n
                o['rgb'] = [(x * o['n'] + y * b['n']) / n for x, y in zip(o['rgb'], b['rgb'])]
                o['n'] = n
                o['hue'] = hue_of(o['rgb'])
                break
        else:
            out.append(dict(b))
    return out


def hue_dist(a, b):
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


def cubes_in(img):
    """Cube blobs (merged) with at least a cube-sized pixel count."""
    return [b for b in merge_same_color(find_blobs(img)) if b['n'] >= 25]

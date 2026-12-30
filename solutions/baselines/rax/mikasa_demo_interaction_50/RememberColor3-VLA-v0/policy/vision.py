import json, base64, io
import numpy as np
from PIL import Image
from scipy import ndimage

COLORS = ('red', 'green', 'blue')


def parse(res):
    meta = json.loads(res['content'][0]['text'])
    blocks = res['content']
    out = {}
    for a in meta.get('attachments', []):
        try:
            b = blocks[a['content_index']]
            arr = np.array(Image.open(io.BytesIO(base64.b64decode(b['data']))))
            out[(a['camera'], a['kind'])] = arr
        except Exception:
            pass
    return meta, out


def color_masks(rgb):
    im = rgb[..., :3].astype(int)
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    return {
        'red': (r > 110) & (g < 60) & (b < 60) & (r > 2.2 * g + 20),
        'green': (g > r + 40) & (g > b + 40),
        'blue': (b > r + 40) & (b > g + 40),
    }


def largest_component(m):
    lab, n = ndimage.label(m)
    if n == 0:
        return m
    sizes = ndimage.sum(m, lab, range(1, n + 1))
    return lab == (1 + int(np.argmax(sizes)))


def blobs(rgb, min_px=4):
    res = {}
    for name, m in color_masks(rgb).items():
        m = largest_component(m)
        n = int(m.sum())
        if n >= min_px:
            vs, us = np.nonzero(m)
            res[name] = dict(n=n, u=float(us.mean()), v=float(vs.mean()))
    return res


def q2R(w, x, y, z):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def backproject(meta, depth_mm, cam, us, vs):
    K = np.array(meta['camera_intrinsics'][cam]['matrix'])
    pose = meta['camera_poses'][cam]
    R = q2R(*pose['quaternion_wxyz'])
    t = np.array(pose['position_m'])
    d = depth_mm[vs, us].astype(float) * 0.001
    ok = d > 0
    us, vs, d = us[ok], vs[ok], d[ok]
    pc = np.stack([(us - K[0, 2]) / K[0, 0] * d, -(vs - K[1, 2]) / K[1, 1] * d, -d], 1)
    return pc @ R.T + t


def locate(meta, ims, cam, color):
    """Return (center_xy_top, top_z, npix) of the largest blob of `color`, or None."""
    rgb = ims.get((cam, 'rgb'))
    dep = ims.get((cam, 'depth'))
    if rgb is None or dep is None:
        return None
    m = largest_component(color_masks(rgb)[color])
    if m.sum() < 4:
        return None
    vs, us = np.nonzero(m)
    P = backproject(meta, dep, cam, us, vs)
    if len(P) < 4:
        return None
    ztop = np.percentile(P[:, 2], 90)
    top = P[P[:, 2] > ztop - 0.006]
    if len(top) < 3:
        top = P
    return np.array([top[:, 0].mean(), top[:, 1].mean()]), float(ztop), int(m.sum())

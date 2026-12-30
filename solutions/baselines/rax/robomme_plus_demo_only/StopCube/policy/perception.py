"""Front-camera perception for StopCube (pure numpy; scipy optional).

The front camera is static and the empty-table background is pixel-identical across all 25
demos, so foreground = |frame - background| > FG_THRESH. Foreground blobs are classified:
  target: purple+white rings (purple frac high, white frac > 0)
  button: white base + grey cap (purple frac ~0, white frac ~0.4)
  cube:   anything else compact (white frac ~0), any colour.
World xy is obtained by intersecting the pixel ray with a horizontal plane (camera calibration
is constant across demos; live calibration is used when it parses and agrees).
"""
import os
import json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FG_THRESH = 25          # max-channel abs diff; demos: background diff exactly 0 off-objects
CUBE_PLANE_Z = 0.02     # plane for cube centroid back-projection (cube top ~0.03)
BTN_GREY_PLANE_Z = 0.034
BTN_WHITE_PLANE_Z = 0.02
TGT_PLANE_Z = 0.0155

try:
    from scipy import ndimage as _ndi
except Exception:  # pragma: no cover
    _ndi = None


def load_bg():
    try:
        return np.load(os.path.join(HERE, 'bg_front.npy')).astype(np.int16)
    except Exception:
        return None


def load_calib():
    with open(os.path.join(HERE, 'front_calib.json')) as fh:
        c = json.load(fh)
    return np.array(c['K'], float), np.array(c['E'], float)


def label(mask):
    if _ndi is not None:
        lab, n = _ndi.label(mask)
        return lab, n
    # fallback BFS labelling (4-connectivity)
    h, w = mask.shape
    lab = np.zeros((h, w), np.int32)
    n = 0
    ys, xs = np.nonzero(mask)
    for y0, x0 in zip(ys, xs):
        if lab[y0, x0]:
            continue
        n += 1
        stack = [(y0, x0)]
        lab[y0, x0] = n
        while stack:
            y, x = stack.pop()
            for yy, xx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if 0 <= yy < h and 0 <= xx < w and mask[yy, xx] and not lab[yy, xx]:
                    lab[yy, xx] = n
                    stack.append((yy, xx))
    return lab, n


def pixel_to_plane(u, v, z, K, E):
    """Intersect the ray through pixel (u,v) with the world plane Z=z. E: world->cam [R|t]."""
    R, t = E[:, :3], E[:, 3]
    cam_c = -R.T @ t
    d_cam = np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0])
    d_w = R.T @ d_cam
    if abs(d_w[2]) < 1e-9:
        return None
    s = (z - cam_c[2]) / d_w[2]
    return cam_c + s * d_w


def world_to_pixel(p, K, E):
    R, t = E[:, :3], E[:, 3]
    pc = R @ np.asarray(p, float) + t
    if pc[2] <= 1e-6:
        return None
    return np.array([K[0, 0] * pc[0] / pc[2] + K[0, 2], K[1, 1] * pc[1] / pc[2] + K[1, 2]])


def color_masks(im):
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    white = (r > 185) & (g > 185) & (b > 185)
    purple = (b > g + 40) & (r > g + 30)
    grey = (np.abs(r - g) < 20) & (np.abs(g - b) < 20) & (r <= 185) & (r > 60)
    return white, purple, grey


def blobs(im, bg, min_px=8, exclude=None):
    """Return list of blob dicts from the foreground of `im` (HxWx3 uint8)."""
    im = im.astype(np.int16)
    fg = np.abs(im - bg).max(-1) > FG_THRESH
    if exclude is not None:
        fg &= ~exclude
    lab, n = label(fg)
    white, purple, grey = color_masks(im)
    out = []
    if n == 0:
        return out, lab
    idx = np.arange(1, n + 1)
    for i in idx:
        m = lab == i
        cnt = int(m.sum())
        if cnt < min_px:
            continue
        ys, xs = np.nonzero(m)
        out.append(dict(id=int(i), n=cnt, u=float(xs.mean()), v=float(ys.mean()),
                        umin=int(xs.min()), umax=int(xs.max()), vmin=int(ys.min()), vmax=int(ys.max()),
                        white=float(white[m].mean()), purple=float(purple[m].mean()),
                        grey=float(grey[m].mean()), mask=m))
    return out, lab


def find_static(im, bg, K, E):
    """Detect target and button in a frame (ideally the first, robot out of view).

    Returns dict with target_px, target_xy, button_px, button_xy, cube candidates, notes."""
    res = dict(ok=False, notes=[])
    bl, lab = blobs(im, bg)
    imi = im.astype(np.int16)
    white, purple, grey = color_masks(imi)
    # Target: blob(s) with purple and some white (rings). Use purple pixels inside them.
    tcands = [b for b in bl if b['purple'] > 0.2 and b['white'] > 0.08]
    bcands = [b for b in bl if b['white'] > 0.15 and b['grey'] > 0.2]
    if tcands:
        tb = max(tcands, key=lambda b: b['n'] * b['purple'])
        pm = tb['mask'] & purple
        ys, xs = np.nonzero(pm)
        tpx = np.array([xs.mean(), ys.mean()])
        res['target_px'] = tpx
        res['target_xy'] = pixel_to_plane(tpx[0], tpx[1], TGT_PLANE_Z, K, E)[:2]
        res['target_blob'] = tb['id']
        res['target_mask'] = tb['mask']
    else:
        res['notes'].append('no target blob')
    if bcands:
        # Prefer a blob that has grey (cap) pixels; if merged with target, use only grey pixels
        bb = max(bcands, key=lambda b: b['n'] * b['grey'])
        gm = bb['mask'] & grey
        ys, xs = np.nonzero(gm)
        gpx = np.array([xs.mean(), ys.mean()])
        res['button_grey_px'] = gpx
        bxy_grey = pixel_to_plane(gpx[0], gpx[1], BTN_GREY_PLANE_Z, K, E)[:2]
        res['button_xy'] = bxy_grey
        res['button_blob'] = bb['id']
        res['button_mask'] = bb['mask']
        res['merged'] = bool(tcands) and bb['id'] == res.get('target_blob')
        if not res['merged']:
            ys, xs = np.nonzero(bb['mask'])
            wpx = np.array([xs.mean(), ys.mean()])
            bxy_all = pixel_to_plane(wpx[0], wpx[1], BTN_WHITE_PLANE_Z, K, E)[:2]
            res['button_xy_blob'] = bxy_all
    else:
        res['notes'].append('no button blob')
    used = {res.get('target_blob'), res.get('button_blob')}
    res['cube_cands'] = [b for b in bl if b['id'] not in used and b['white'] < 0.1]
    res['ok'] = 'target_xy' in res and 'button_xy' in res
    return res


def static_exclusion(shape, centers_px, radius_px):
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w]
    m = np.zeros((h, w), bool)
    for (cu, cv), r in zip(centers_px, radius_px):
        m |= (xx - cu) ** 2 + (yy - cv) ** 2 <= r * r
    return m


def robot_exclusion(shape, K, E, tcp_xyz, base_xyz=(-0.615, 0.0, 0.35), width_px=22):
    """Mask a thick band from the robot base to the gripper, plus a disc around the gripper."""
    h, w = shape
    m = np.zeros((h, w), bool)
    if tcp_xyz is None:
        return m
    yy, xx = np.mgrid[0:h, 0:w]
    pts = []
    tcp = np.asarray(tcp_xyz, float)
    for z_off in (0.0, 0.05, 0.10):
        p = world_to_pixel(tcp + np.array([0, 0, z_off]), K, E)
        if p is not None:
            pts.append(p)
    pb = world_to_pixel(np.asarray(base_xyz, float), K, E)
    pg = world_to_pixel(tcp, K, E)
    if pg is None:
        return m
    # disc around gripper projection and column above it
    for p in pts:
        m |= (xx - p[0]) ** 2 + (yy - p[1]) ** 2 <= (width_px) ** 2
    if pb is not None:
        a, b = pb, pg
        ab = b - a
        L2 = float(ab @ ab) + 1e-9
        tt = np.clip(((xx - a[0]) * ab[0] + (yy - a[1]) * ab[1]) / L2, 0, 1)
        px = a[0] + tt * ab[0]
        py = a[1] + tt * ab[1]
        m |= (xx - px) ** 2 + (yy - py) ** 2 <= width_px ** 2
    return m


def scene_background(bg, frame0, static):
    """Bundled empty-table background with the static objects (target, button) pasted from
    frame 0, so that only the cube and the robot remain foreground."""
    sb = bg.copy()
    m = np.zeros(bg.shape[:2], bool)
    for key in ('target_mask', 'button_mask'):
        if static.get(key) is not None:
            m |= static[key]
    if _ndi is not None:
        m = _ndi.binary_dilation(m, iterations=1)
    sb[m] = frame0.astype(np.int16)[m]
    return sb


def detect_cube(im, bg, K, E, exclude, prev_px=None, max_jump_px=40, white_max=0.1):
    """Return (u, v, xy, n) of the cube blob or None."""
    bl, _ = blobs(im, bg, min_px=10, exclude=exclude)
    cands = [b for b in bl if b['white'] < white_max and 10 <= b['n'] <= 900]
    if not cands:
        return None
    if prev_px is not None:
        def score(b):
            return np.hypot(b['u'] - prev_px[0], b['v'] - prev_px[1])
        cands = [b for b in cands if score(b) <= max_jump_px] or []
        if not cands:
            return None
        b = min(cands, key=score)
    else:
        b = max(cands, key=lambda b: b['n'])
    xy = pixel_to_plane(b['u'], b['v'], CUBE_PLANE_Z, K, E)[:2]
    return dict(u=b['u'], v=b['v'], xy=xy, n=b['n'])


_AFF = None


def button_xy_affine(static, im):
    """Refine the button xy with the demo-fitted affine map from blob pixel centroid (LOO max
    err 2-7 mm on 24 demos). Falls back to the plane intersection."""
    global _AFF
    try:
        if _AFF is None:
            with open(os.path.join(HERE, 'button_affine.json')) as fh:
                _AFF = {k: np.array(v, float) for k, v in json.load(fh).items()}
        m = static.get('button_mask')
        if m is None:
            return static.get('button_xy')
        if not static.get('merged'):
            ys, xs = np.nonzero(m)
            W = _AFF['blob']
        else:
            _, _, grey = color_masks(im.astype(np.int16))
            ys, xs = np.nonzero(m & grey)
            W = _AFF['grey']
        if len(xs) < 5:
            return static.get('button_xy')
        xy = np.array([xs.mean(), ys.mean(), 1.0]) @ W
        base = static.get('button_xy')
        if base is not None and np.linalg.norm(xy - base) > 0.06:
            return base
        return xy
    except Exception:
        return static.get('button_xy')

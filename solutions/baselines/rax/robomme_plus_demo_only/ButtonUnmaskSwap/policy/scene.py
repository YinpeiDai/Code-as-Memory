"""Scene parsing at reset: cubes (colour + xy) and buttons, from a world point cloud."""
import colorsys
import numpy as np

try:
    from scipy import ndimage as _ndi
except Exception:      # pragma: no cover
    _ndi = None


def label_components(mask):
    if _ndi is not None:
        lab, n = _ndi.label(mask)
        return lab, n
    H, W = mask.shape
    lab = np.zeros((H, W), np.int32)
    n = 0
    for y0, x0 in zip(*np.nonzero(mask)):
        if lab[y0, x0]:
            continue
        n += 1
        st = [(y0, x0)]
        lab[y0, x0] = n
        while st:
            y, x = st.pop()
            for yy, xx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if 0 <= yy < H and 0 <= xx < W and mask[yy, xx] and not lab[yy, xx]:
                    lab[yy, xx] = n
                    st.append((yy, xx))
    return lab, n


def colour_name(rgb_mean):
    r, g, b = [float(c) / 255 for c in rgb_mean]
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    h *= 360
    if v < 0.32:
        return 'black'
    if s < 0.2:
        return 'white' if v > 0.55 else 'gray'
    if h < 15 or h >= 340:
        return 'red'
    if h < 50:
        return 'orange'
    if h < 75:
        return 'yellow'
    if h < 165:
        return 'green'
    if h < 200:
        return 'cyan'
    if h < 258:
        return 'blue'
    if h < 340:
        return 'purple'
    return 'unknown'


COLOUR_ALIASES = {'violet': 'purple', 'magenta': 'purple', 'pink': 'purple', 'grey': 'gray',
                  'brown': 'orange', 'gold': 'yellow'}


def blobs(cloud, rgb, zmin, zmax, min_px=6, extra=None):
    z = cloud[..., 2]
    x = cloud[..., 0]
    y = cloud[..., 1]
    m = (z > zmin) & (z < zmax) & (x > -0.47) & (x < 0.26) & (np.abs(y) < 0.36)
    if extra is not None:
        m &= extra
    lab, n = label_components(m)
    out = []
    im = rgb.astype(float)
    for i in range(1, n + 1):
        sel = lab == i
        k = int(sel.sum())
        if k < min_px:
            continue
        P = cloud[sel]
        c = im[sel].mean(0)
        out.append(dict(n=k, xy=P[:, :2].mean(0), zmax=float(P[:, 2].max()), rgb=c,
                        colour=colour_name(c), P=P, pix=np.argwhere(sel)))
    return out


def detect_buttons(cloud, rgb):
    """Two buttons: low-saturation blobs (top ~0.034 m) nearest the robot.
    Returns list of press xy (sorted +y first)."""
    im = rgb.astype(np.int16)
    sat = im.max(-1) - im.min(-1)
    bl = blobs(cloud, rgb, 0.006, 0.045, 40, extra=(sat < 30) & (im.min(-1) > 60))
    cands = []
    for b in bl:
        P = b['P']
        top = P[P[:, 2] > 0.029]
        if len(top) < 15:
            continue
        cx = 0.5 * (top[:, 0].min() + top[:, 0].max()) - 0.006
        cy = 0.5 * (top[:, 1].min() + top[:, 1].max())
        ext = max(top[:, 0].max() - top[:, 0].min(), top[:, 1].max() - top[:, 1].min())
        cands.append(dict(xy=np.array([cx, cy]), n=b['n'], ext=ext))
    cands = [c for c in cands if c['xy'][0] < -0.08]
    cands.sort(key=lambda c: -c['n'])
    return cands[:2]


def detect_cubes(cloud, rgb, buttons_xy=()):
    """Cubes: blobs with top ~0.035 m that are not buttons."""
    bl = blobs(cloud, rgb, 0.006, 0.045, 6)
    out = []
    for b in bl:
        if any(np.hypot(*(b['xy'] - np.asarray(bx))) < 0.04 for bx in buttons_xy):
            continue
        if b['zmax'] < 0.02:
            continue
        # top-face xy (less biased by the visible side faces)
        P = b['P']
        top = P[P[:, 2] > b['zmax'] - 0.006]
        xy = top[:, :2].mean(0) if len(top) >= 3 else b['xy']
        out.append(dict(colour=b['colour'], xy=xy, n=b['n'], rgb=b['rgb']))
    return out

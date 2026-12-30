"""Depth-based scene perception for StopCube (front camera, world frame)."""
import numpy as np

try:
    from scipy import ndimage as _ndi
except Exception:  # pragma: no cover
    _ndi = None

TALL_LO, TALL_HI = 0.022, 0.05      # cube top ~0.030, button cap ~0.033
PLAT_LO, PLAT_HI = 0.010, 0.022     # target disc / button base top ~0.016
ROBOT_X_MIN = -0.42                 # robot base region excluded


def label(mask):
    if _ndi is not None:
        return _ndi.label(mask)
    lab = np.zeros(mask.shape, np.int32)
    n = 0
    H, W = mask.shape
    for v0, u0 in zip(*np.nonzero(mask)):
        if lab[v0, u0]:
            continue
        n += 1
        st = [(v0, u0)]
        lab[v0, u0] = n
        while st:
            v, u = st.pop()
            for dv, du in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                a, b = v + dv, u + du
                if 0 <= a < H and 0 <= b < W and mask[a, b] and not lab[a, b]:
                    lab[a, b] = n
                    st.append((a, b))
    return lab, n


def blobs(W, mask, min_px=8):
    lab, n = label(mask)
    out = []
    for k in range(1, n + 1):
        s = lab == k
        c = int(s.sum())
        if c < min_px:
            continue
        p = W[s]
        p = p[np.isfinite(p).all(1)]
        if len(p) == 0:
            continue
        out.append(dict(n=c, xyz=np.median(p, 0), mask=s))
    return out


def tall_blobs(W):
    z = W[..., 2]
    with np.errstate(invalid='ignore'):
        m = (z > TALL_LO) & (z < TALL_HI) & (W[..., 0] > ROBOT_X_MIN)
    return blobs(W, m)


def detect_target(W, rgb, exclude_xy=(), use_color=True):
    """Largest purple-containing plateau component at z~0.016 (target disc).
    use_color=False: largest plateau component (fallback)."""
    z = W[..., 2]
    r, g, b = [rgb[..., i].astype(int) for i in range(3)]
    purple = (b > r + 15) & (b > g + 60)
    white = (r > 190) & (g > 190) & (b > 190)
    with np.errstate(invalid='ignore'):
        plat = (z > PLAT_LO) & (z < PLAT_HI) & (W[..., 0] > ROBOT_X_MIN)
    best = None
    base = plat & (purple | white) if use_color else plat
    for bl in blobs(W, base, min_px=10):
        xy = bl['xyz'][:2]
        if any(np.linalg.norm(xy - np.asarray(e)) < 0.06 for e in exclude_xy):
            continue
        npur = int((bl['mask'] & purple).sum())
        if use_color and npur < 5:
            continue
        sc = npur + 0.3 * bl['n']
        if best is None or sc > best[0]:
            best = (sc, bl)
    if best is None:
        return None
    bl = best[1]
    # centre: mean of purple+white plateau pixels
    p = W[bl['mask']]
    return dict(xy=p[:, :2].mean(0), n=bl['n'], npur=int((bl['mask'] & purple).sum()))


def greyness(rgb, mask):
    px = rgb[mask].astype(int)
    if len(px) == 0:
        return 999.0
    return float(np.median(px.max(1) - px.min(1)))

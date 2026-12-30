"""scipy.ndimage subset with a pure-numpy fallback (insurance if scipy is missing)."""
import numpy as np

try:  # pragma: no cover - normal path
    from scipy import ndimage as _nd
    HAVE_SCIPY = True
except Exception:  # pragma: no cover
    _nd = None
    HAVE_SCIPY = False


def _shift_or(m, dy, dx):
    out = np.zeros_like(m)
    H, W = m.shape
    ys = slice(max(dy, 0), H + min(dy, 0))
    yd = slice(max(-dy, 0), H + min(-dy, 0))
    xs = slice(max(dx, 0), W + min(dx, 0))
    xd = slice(max(-dx, 0), W + min(-dx, 0))
    out[ys, xs] = m[yd, xd]
    return out


_CROSS = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]


def binary_dilation(m, iterations=1):
    if HAVE_SCIPY:
        return _nd.binary_dilation(m, iterations=iterations)
    m = m.astype(bool)
    for _ in range(iterations):
        acc = np.zeros_like(m)
        for dy, dx in _CROSS:
            acc |= _shift_or(m, dy, dx)
        m = acc
    return m


def binary_erosion(m, iterations=1):
    if HAVE_SCIPY:
        return _nd.binary_erosion(m, iterations=iterations)
    m = m.astype(bool)
    for _ in range(iterations):
        acc = np.ones_like(m)
        for dy, dx in _CROSS:
            s = np.zeros_like(m)
            H, W = m.shape
            # erosion treats outside as False (scipy default border_value=0)
            s = _shift_or(m, dy, dx)
            acc &= s
        m = acc
    return m


def binary_opening(m, iterations=1):
    if HAVE_SCIPY:
        return _nd.binary_opening(m, iterations=iterations)
    return binary_dilation(binary_erosion(m, iterations), iterations)


def label(m):
    if HAVE_SCIPY:
        return _nd.label(m)
    m = m.astype(bool)
    H, W = m.shape
    lab = np.zeros((H, W), np.int32)
    n = 0
    for y0, x0 in zip(*np.nonzero(m)):
        if lab[y0, x0]:
            continue
        n += 1
        stack = [(y0, x0)]
        lab[y0, x0] = n
        while stack:
            y, x = stack.pop()
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                yy, xx = y + dy, x + dx
                if 0 <= yy < H and 0 <= xx < W and m[yy, xx] and not lab[yy, xx]:
                    lab[yy, xx] = n
                    stack.append((yy, xx))
    return lab, n


def label_sizes(lab, n):
    return np.bincount(lab.ravel(), minlength=n + 1)[1:n + 1]


def nearest_label_fill(lab):
    """Give every pixel the label of its nearest labelled pixel."""
    if HAVE_SCIPY:
        _, (iy, ix) = _nd.distance_transform_edt(lab == 0, return_indices=True)
        return lab[iy, ix]
    out = lab.copy()
    for _ in range(64):
        if (out > 0).all():
            break
        grown = out.copy()
        for dy, dx in _CROSS[1:]:
            sh = np.zeros_like(out)
            H, W = out.shape
            ys = slice(max(dy, 0), H + min(dy, 0))
            yd = slice(max(-dy, 0), H + min(-dy, 0))
            xs = slice(max(dx, 0), W + min(dx, 0))
            xd = slice(max(-dx, 0), W + min(-dx, 0))
            sh[ys, xs] = out[yd, xd]
            take = (grown == 0) & (sh > 0)
            grown[take] = sh[take]
        out = grown
    return out


def nearest_fill_values(valid, values):
    """Fill invalid entries of values (HxWxC) from the nearest valid pixel."""
    if HAVE_SCIPY:
        _, (iy, ix) = _nd.distance_transform_edt(~valid, return_indices=True)
        return values[iy, ix]
    lab = np.zeros(valid.shape, np.int64)
    idx = np.flatnonzero(valid.ravel()) + 1
    lab.ravel()[idx - 1] = idx
    filled = nearest_label_fill(lab)
    flat = values.reshape(-1, values.shape[-1])
    f = np.clip(filled.ravel() - 1, 0, len(flat) - 1)
    return flat[f].reshape(values.shape)

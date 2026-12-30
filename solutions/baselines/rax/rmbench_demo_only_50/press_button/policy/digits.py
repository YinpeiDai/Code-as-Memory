"""Digit-card reading from the head camera image (numpy only, no scipy needed)."""
import numpy as np

def _components(mask):
    """4-connected components; returns list of (ys, xs) arrays."""
    h, w = mask.shape
    lab = np.zeros((h, w), np.int32)
    comps = []
    cur = 0
    ys, xs = np.nonzero(mask)
    for y0, x0 in zip(ys, xs):
        if lab[y0, x0]:
            continue
        cur += 1
        stack = [(y0, x0)]
        lab[y0, x0] = cur
        py, px = [], []
        while stack:
            y, x = stack.pop()
            py.append(y); px.append(x)
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not lab[ny, nx]:
                    lab[ny, nx] = cur
                    stack.append((ny, nx))
        comps.append((np.array(py), np.array(px)))
    return comps

def find_cards(img, ymax=150):
    """Return list of card bboxes (x0,y0,x1,y1) sorted left->right (tan regions)."""
    im = img[:ymax].astype(np.int32)
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    tan = (r > 150) & (r - b > 22) & (r - b < 90) & (g - b > 8) & (r < 252)
    comps = [c for c in _components(tan) if len(c[0]) > 150]
    boxes = []
    for ys, xs in comps:
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        wdt, hgt = x1 - x0 + 1, y1 - y0 + 1
        if 15 <= wdt <= 90 and 20 <= hgt <= 90:
            boxes.append((int(x0), int(y0), int(x1), int(y1), len(ys)))
    boxes.sort(key=lambda b: -b[4])
    boxes = sorted(boxes[:2], key=lambda b: b[0])
    return [b[:4] for b in boxes]

def digit_mask(img, box):
    x0, y0, x1, y1 = box
    w, h = x1 - x0 + 1, y1 - y0 + 1
    mx, my = int(round(w * 0.14)), int(round(h * 0.12))
    sub = img[y0 + my:y1 - my + 1, x0 + mx:x1 - mx + 1].astype(np.float32)
    gray = sub.mean(-1)
    # adaptive threshold between card colour and ink
    bg = np.percentile(gray, 80)
    dark = gray < min(bg - 45, 0.55 * bg)
    comps = _components(dark)
    if not comps:
        return None
    # keep components near the centre with reasonable size
    hh, ww = dark.shape
    best = []
    for ys, xs in comps:
        if len(ys) < 8:
            continue
        cy, cx = ys.mean(), xs.mean()
        # reject thin border-line pieces hugging the edges
        if (xs.max() - xs.min() > 0.9 * ww) or (ys.max() - ys.min() > 0.95 * hh and xs.max() - xs.min() < 3):
            continue
        best.append((len(ys), ys, xs))
    if not best:
        return None
    best.sort(key=lambda t: -t[0])
    n0 = best[0][0]
    keep = [t for t in best if t[0] > 0.15 * n0]
    m = np.zeros_like(dark)
    for _, ys, xs in keep:
        m[ys, xs] = True
    return m, gray

def features(img, box, size=(16, 24)):
    r = digit_mask(img, box)
    if r is None:
        return None
    m, gray = r
    ys, xs = np.nonzero(m)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    crop = m[y0:y1, x0:x1].astype(np.float32)
    # pad to fixed aspect (w/h = size ratio) keeping centre
    th = crop.shape[0]; tw = max(crop.shape[1], int(round(th * size[0] / size[1])))
    pad = np.zeros((th, tw), np.float32)
    off = (tw - crop.shape[1]) // 2
    pad[:, off:off + crop.shape[1]] = crop
    out = _resize(pad, size)
    aspect = (x1 - x0) / float(y1 - y0)
    holes = _holes(m[y0:y1, x0:x1])
    return out, aspect, holes

def _resize(a, size):
    W, H = size
    h, w = a.shape
    # area-ish resampling via bilinear on supersampled grid
    yy = (np.arange(H * 4) + 0.5) * h / (H * 4) - 0.5
    xx = (np.arange(W * 4) + 0.5) * w / (W * 4) - 0.5
    yy = np.clip(yy, 0, h - 1); xx = np.clip(xx, 0, w - 1)
    y0 = np.floor(yy).astype(int); x0 = np.floor(xx).astype(int)
    y1 = np.minimum(y0 + 1, h - 1); x1 = np.minimum(x0 + 1, w - 1)
    wy = (yy - y0)[:, None]; wx = (xx - x0)[None, :]
    v = (a[y0][:, x0] * (1 - wy) * (1 - wx) + a[y1][:, x0] * wy * (1 - wx)
         + a[y0][:, x1] * (1 - wy) * wx + a[y1][:, x1] * wy * wx)
    return v.reshape(H, 4, W, 4).mean((1, 3))

def _holes(m):
    """count enclosed background regions"""
    pad = np.pad(~m, 1, constant_values=True)
    comps = _components(pad)
    return max(0, len([c for c in comps if len(c[0]) >= 3]) - 1)

def hole_cy(img, box):
    """mean relative y (0 top..1 bottom) of enclosed holes, or None"""
    r = digit_mask(img, box)
    if r is None:
        return None
    m = r[0]
    ys, xs = np.nonzero(m)
    m = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    pad = np.pad(~m, 1, constant_values=True)
    comps = _components(pad)
    comps = [c for c in comps if len(c[0]) >= 3]
    if len(comps) < 2:
        return None
    # the outside component contains (0,0)
    inner = [c for c in comps if not np.any((c[0] == 0) & (c[1] == 0))]
    yy = np.concatenate([c[0] for c in inner]) - 1
    return float(yy.mean() / max(1, m.shape[0] - 1))

def topo_class(img, box):
    """allowed digit set from hole topology"""
    f = features(img, box)
    if f is None:
        return None
    h = f[2]
    if h == 0:
        return {1, 2, 3, 5, 7}
    if h >= 2:
        return {8}
    cy = hole_cy(img, box)
    if cy is None:
        return {4, 6, 9}
    if cy < 0.40:
        return {9}
    if cy > 0.585:
        return {6}
    return {4}

class Reader:
    def __init__(self, path):
        z = np.load(path)
        self.X, self.Y = z['X'], z['Y']

    def classify(self, img, box):
        f = features(img, box)
        if f is None:
            return None, 1e9
        x = f[0].ravel()
        allowed = topo_class(img, box) or set(range(1, 10))
        dd = ((self.X - x) ** 2).sum(1)
        mask = np.isin(self.Y, list(allowed))
        if not mask.any():
            mask[:] = True
        j = np.argmin(np.where(mask, dd, np.inf))
        return int(self.Y[j]), float(dd[j])

    def read(self, img):
        boxes = find_cards(img)
        if len(boxes) != 2:
            return None, boxes
        res = [self.classify(img, b) for b in boxes]
        return res, boxes

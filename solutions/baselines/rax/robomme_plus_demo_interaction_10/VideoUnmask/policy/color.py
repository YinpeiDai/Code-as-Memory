import numpy as np
def rgb_to_hsv(rgb):
    """rgb uint8 HxWx3 -> h in degrees [0,360), s, v in [0,1]."""
    a = rgb.astype(np.float32) / 255.0
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    mx = a.max(-1); mn = a.min(-1); d = mx - mn
    s = np.where(mx > 0, d / np.maximum(mx, 1e-6), 0)
    h = np.zeros_like(mx)
    dd = np.maximum(d, 1e-6)
    hr = ((g - b) / dd) % 6; hg = (b - r) / dd + 2; hb = (r - g) / dd + 4
    h = np.where(mx == r, hr, np.where(mx == g, hg, hb)) * 60.0
    h = np.where(d > 0, h, 0)
    return h, s, mx

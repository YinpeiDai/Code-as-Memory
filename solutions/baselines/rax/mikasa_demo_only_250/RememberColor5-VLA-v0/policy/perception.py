"""Colour-cube perception on 256x256 RGB images (pure numpy)."""
import numpy as np

# hue centres in degrees for the saturated cube palette
PALETTE = {"red": 0.0, "yellow": 60.0, "green": 120.0, "cyan": 180.0, "blue": 240.0, "magenta": 300.0}


def rgb_to_hsv(img):
    x = img.astype(np.float32) / 255.0
    mx = x.max(-1); mn = x.min(-1); d = mx - mn
    s = np.where(mx > 1e-6, d / np.maximum(mx, 1e-6), 0)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    dd = np.maximum(d, 1e-6)
    h = np.where(mx == r, ((g - b) / dd) % 6, np.where(mx == g, (b - r) / dd + 2, (r - g) / dd + 4)) * 60.0
    h = np.where(d < 1e-6, 0, h)
    return h, s, mx


def components(mask, min_px=3):
    """4-connected components; returns list of arrays of (y,x)."""
    H, W = mask.shape
    lab = np.zeros((H, W), np.int32)
    out = []
    ys, xs = np.nonzero(mask)
    cur = 0
    for y0, x0 in zip(ys, xs):
        if lab[y0, x0]:
            continue
        cur += 1
        stack = [(y0, x0)]; lab[y0, x0] = cur; pts = []
        while stack:
            y, x = stack.pop(); pts.append((y, x))
            for yy, xx in ((y+1, x), (y-1, x), (y, x+1), (y, x-1)):
                if 0 <= yy < H and 0 <= xx < W and mask[yy, xx] and not lab[yy, xx]:
                    lab[yy, xx] = cur; stack.append((yy, xx))
        if len(pts) >= min_px:
            out.append(np.array(pts))
    return out


def hue_dist(a, b):
    d = abs(a - b) % 360
    return min(d, 360 - d)


def detect_cubes(img, sat_thr=0.85, val_thr=0.25, min_px=3, hue_tol=12.0):
    """Return list of dicts {u,v,n,hue,color,top_v} for saturated blobs.

    Pixels are split by colour class first so adjacent cubes of different
    colours do not merge."""
    h, s, v = rgb_to_hsv(img)
    base = (s > sat_thr) & (v > val_thr)
    res = []
    for name, hc in PALETTE.items():
        dh = np.abs(((h - hc + 180) % 360) - 180)
        m = base & (dh < 30)
        for pts in components(m, min_px):
            hy = h[pts[:, 0], pts[:, 1]]
            hm = np.degrees(np.angle(np.mean(np.exp(1j * np.radians(hy))))) % 360
            res.append({"u": float(pts[:, 1].mean()), "v": float(pts[:, 0].mean()), "n": int(len(pts)),
                        "hue": float(hm), "color": name,
                        "rgb": [float(c) for c in img[pts[:, 0], pts[:, 1]].mean(0)],
                        "pts": pts})
    res.sort(key=lambda c: -c["n"])
    return res


# ---------------------------------------------------------------- images
def decode_png(data):
    """Decode PNG bytes to HxWxC uint8 (PIL if present, else pure numpy/zlib)."""
    try:
        import io
        from PIL import Image
        im = Image.open(io.BytesIO(data))
        if im.mode not in ("RGB", "RGBA", "L", "I;16", "I"):
            im = im.convert("RGB")
        return np.array(im)
    except ImportError:
        pass
    import struct, zlib
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos = 8; idat = b""; w = h = bd = ct = None
    while pos < len(data):
        ln, = struct.unpack(">I", data[pos:pos+4]); typ = data[pos+4:pos+8]
        body = data[pos+8:pos+8+ln]; pos += 12 + ln
        if typ == b"IHDR":
            w, h, bd, ct, _, _, il = struct.unpack(">IIBBBBB", body)
        elif typ == b"IDAT":
            idat += body
        elif typ == b"IEND":
            break
    ch = {0: 1, 2: 3, 4: 2, 6: 4}[ct]
    bpp = ch * (bd // 8)
    raw = zlib.decompress(idat)
    stride = w * bpp
    out = np.zeros((h, stride), np.uint8)
    prev = np.zeros(stride, np.int32)
    p = 0
    for y in range(h):
        ft = raw[p]; line = np.frombuffer(raw[p+1:p+1+stride], np.uint8).astype(np.int32); p += 1 + stride
        if ft == 0:
            cur = line
        elif ft == 2:
            cur = (line + prev) & 255
        else:
            cur = np.zeros(stride, np.int32)
            for i in range(stride):
                a = cur[i-bpp] if i >= bpp else 0
                b = prev[i]; c = prev[i-bpp] if i >= bpp else 0
                if ft == 1:
                    pr = a
                elif ft == 3:
                    pr = (a + b) // 2
                else:
                    pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2*c)
                    pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                cur[i] = (line[i] + pr) & 255
        out[y] = cur; prev = cur
    if bd == 16:
        return out.view(">u2").reshape(h, w, ch).astype(np.uint16).squeeze()
    return out.reshape(h, w, ch).squeeze()


def front_score(img):
    """High (~1) for the third-person front view (grey backdrop on top rows)."""
    if img.ndim != 3 or img.shape[2] < 3:
        return -1.0
    img = img[..., :3]
    h, s, v = rgb_to_hsv(img)
    n = max(1, img.shape[0] // 10)
    gray = float((s[:n] < 0.15).mean())
    lo = img.shape[0] * 2 // 5
    wood = float(((h[lo:] > 5) & (h[lo:] < 45) & (s[lo:] > 0.4) & (s[lo:] < 0.8)).mean())
    return gray + 0.5 * wood


# ---------------------------------------------------------------- geometry
FRONT_K = np.array([[128.0, 0, 128.0], [0, 128.0, 128.0], [0, 0, 1]])
FRONT_EXT = np.array([[0.0, 1.0, 0.0, 0.0],
                      [0.7809, 0.0, -0.6247, 0.1406],
                      [-0.6247, 0.0, -0.7809, 0.6559]])
CUBE_CENTER_Z = 0.02


def pixel_to_plane(u, v, zw=CUBE_CENTER_Z, K=FRONT_K, ext=FRONT_EXT):
    R = ext[:, :3]; t = ext[:, 3]
    c = -R.T @ t
    ray = R.T @ np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0])
    s = (zw - c[2]) / ray[2]
    return c + s * ray

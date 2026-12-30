"""Image decoding and colour-mask perception for the start-pose wrist image.

Only numpy and the standard library are required (PIL used when present).
"""
import base64
import io
import struct
import zlib

import numpy as np

try:  # optional
    from PIL import Image as _PILImage
except Exception:  # pragma: no cover
    _PILImage = None


# ----------------------------------------------------------------------------- PNG
def _png_decode_stdlib(data):
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a png")
    pos = 8
    idat = []
    width = height = bitdepth = ctype = interlace = None
    while pos < len(data):
        length = struct.unpack(">I", data[pos:pos + 4])[0]
        tag = data[pos + 4:pos + 8]
        body = data[pos + 8:pos + 8 + length]
        pos += 12 + length
        if tag == b"IHDR":
            width, height, bitdepth, ctype, _, _, interlace = struct.unpack(">IIBBBBB", body)
        elif tag == b"IDAT":
            idat.append(body)
        elif tag == b"IEND":
            break
    if bitdepth != 8 or interlace != 0 or ctype not in (0, 2, 4, 6):
        raise ValueError("unsupported png %s %s %s" % (bitdepth, ctype, interlace))
    ch = {0: 1, 2: 3, 4: 2, 6: 4}[ctype]
    raw = zlib.decompress(b"".join(idat))
    stride = width * ch
    out = np.zeros((height, stride), dtype=np.uint8)
    prev = np.zeros(stride, dtype=np.int32)
    p = 0
    for y in range(height):
        ft = raw[p]
        line = np.frombuffer(raw, dtype=np.uint8, count=stride, offset=p + 1).astype(np.int32)
        p += 1 + stride
        if ft == 0:
            cur = line
        elif ft == 2:
            cur = (line + prev) & 255
        else:
            cur = np.zeros(stride, dtype=np.int32)
            for x in range(stride):
                a = cur[x - ch] if x >= ch else 0
                b = prev[x]
                if ft == 1:
                    v = line[x] + a
                elif ft == 3:
                    v = line[x] + ((a + b) >> 1)
                else:  # paeth
                    c = prev[x - ch] if x >= ch else 0
                    pp = a + b - c
                    pa, pb, pc = abs(pp - a), abs(pp - b), abs(pp - c)
                    pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                    v = line[x] + pr
                cur[x] = v & 255
        out[y] = cur
        prev = cur
    img = out.reshape(height, width, ch)
    if ch == 1:
        img = np.repeat(img, 3, axis=2)
    elif ch == 2:
        img = np.repeat(img[..., :1], 3, axis=2)
    elif ch == 4:
        img = img[..., :3]
    return img


def decode_image(data_bytes):
    """Return HxWx3 uint8 or None."""
    if _PILImage is not None:
        try:
            im = _PILImage.open(io.BytesIO(data_bytes))
            if im.mode not in ("RGB", "RGBA", "L", "P"):
                return None
            arr = np.array(im.convert("RGB"))
            return arr
        except Exception:
            pass
    try:
        return _png_decode_stdlib(data_bytes)
    except Exception:
        return None


def b64_to_image(s):
    try:
        return decode_image(base64.b64decode(s))
    except Exception:
        return None


# ----------------------------------------------------------------------------- features
def small_gray(im, n=64):
    im = np.asarray(im, dtype=np.float64)
    g = im.mean(axis=2)
    h, w = g.shape
    g = g[: (h // n) * n, : (w // n) * n]
    return g.reshape(n, g.shape[0] // n, n, g.shape[1] // n).mean(axis=(1, 3))


def template_mae(im, template):
    if im is None or im.ndim != 3 or im.shape[0] < 64 or im.shape[1] < 64:
        return 1e9
    return float(np.abs(small_gray(im) - np.asarray(template)).mean())


_V, _U = np.mgrid[0:256, 0:256]


def features(im):
    """Cookie / sauce pixel centroids (u, v, count) in a 256x256 start-pose wrist image."""
    im = np.asarray(im).astype(np.int32)
    mx = im.max(axis=2)
    mn = im.min(axis=2)
    sat = mx - mn
    uu, vv = _U, _V
    ck = (sat > 70) & (uu > 45) & (uu < 155) & (vv > 115) & (vv < 228)
    sc = (mx < 120) & (uu > 112) & (uu < 220) & (vv > 85) & (vv < 192)
    out = {}
    for name, m in (("cookie", ck), ("sauce", sc)):
        n = int(m.sum())
        if n == 0:
            out[name] = (float("nan"), float("nan"), 0)
        else:
            out[name] = (float(uu[m].mean()), float(vv[m].mean()), n)
    return out


def pick_wrist(images, params):
    """images: list of HxWx3 arrays. Returns (image, mae, flipped) of the best wrist match."""
    best = (None, 1e9, None)
    for im in images:
        if im is None or im.shape[:2] != (256, 256):
            continue
        for flipped in ("none", "v", "h", "vh"):
            cand = {"none": im, "v": im[::-1], "h": im[:, ::-1], "vh": im[::-1, ::-1]}[flipped]
            mae = template_mae(cand, params["wrist_template"])
            if mae < best[1]:
                best = (cand, mae, flipped)
    return best


def locate(im, params, log=print):
    """Return dict name -> (x, y) demo-frame grasp xy, or None for that object."""
    ft = features(im)
    reg = params["reg"]
    res = {}
    fm, fs = params["feat_mean"], params["feat_std"]
    counts = {"cookie": (200, 800), "sauce": (600, 1800)}
    for name, idx in (("cookie", 0), ("sauce", 2)):
        u, v, n = ft[name]
        lo, hi = counts[name]
        ok = lo <= n <= hi and np.isfinite(u) and np.isfinite(v)
        if ok:
            x = reg[name + "_x"][0] * u + reg[name + "_x"][1] * v + reg[name + "_x"][2]
            y = reg[name + "_y"][0] * u + reg[name + "_y"][1] * v + reg[name + "_y"][2]
            nom = params["nominal"][name]
            if abs(x - nom[0]) > 0.04 or abs(y - nom[1]) > 0.04:
                ok = False
        log("perception %s: u=%.1f v=%.1f n=%d ok=%s demo-range u=%.1f+-%.1f v=%.1f+-%.1f" % (
            name, u, v, n, ok, fm[idx], fs[idx], fm[idx + 1], fs[idx + 1]))
        res[name] = (float(x), float(y)) if ok else None
    return res

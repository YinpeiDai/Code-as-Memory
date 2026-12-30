"""Minimal image decoding and colour tests for the head camera (no hard numpy/PIL dependency)."""
import base64
import io
import struct
import zlib


class Img:
    def __init__(self, w, h, rgb):
        self.w, self.h, self.rgb = w, h, rgb  # rgb: bytes, row-major, 3 per pixel

    def px(self, u, v):
        i = (v * self.w + u) * 3
        return self.rgb[i], self.rgb[i + 1], self.rgb[i + 2]


def _png_decode(data):
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not png")
    pos, idat, w = 8, [], None
    while pos < len(data):
        ln = struct.unpack(">I", data[pos:pos + 4])[0]
        typ = data[pos + 4:pos + 8]
        body = data[pos + 8:pos + 8 + ln]
        pos += 12 + ln
        if typ == b"IHDR":
            w, h, bd, ct, _, _, il = struct.unpack(">IIBBBBB", body)
            if bd != 8 or ct not in (2, 6) or il:
                raise ValueError("unsupported png %s %s %s" % (bd, ct, il))
            bpp = 3 if ct == 2 else 4
        elif typ == b"IDAT":
            idat.append(body)
        elif typ == b"IEND":
            break
    raw = zlib.decompress(b"".join(idat))
    stride = w * bpp
    out = bytearray(h * stride)
    prev = bytearray(stride)
    p = 0
    for y in range(h):
        f = raw[p]
        line = bytearray(raw[p + 1:p + 1 + stride])
        p += 1 + stride
        if f == 1:
            for i in range(bpp, stride):
                line[i] = (line[i] + line[i - bpp]) & 255
        elif f == 2:
            for i in range(stride):
                line[i] = (line[i] + prev[i]) & 255
        elif f == 3:
            for i in range(stride):
                a = line[i - bpp] if i >= bpp else 0
                line[i] = (line[i] + ((a + prev[i]) >> 1)) & 255
        elif f == 4:
            for i in range(stride):
                a = line[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                line[i] = (line[i] + pr) & 255
        out[y * stride:(y + 1) * stride] = line
        prev = line
    if bpp == 4:
        rgb = bytearray(w * h * 3)
        rgb[0::3], rgb[1::3], rgb[2::3] = out[0::4], out[1::4], out[2::4]
        out = rgb
    return Img(w, h, bytes(out))


def decode(b64):
    data = base64.b64decode(b64)
    try:
        from PIL import Image
        im = Image.open(io.BytesIO(data))
        if im.mode not in ("RGB", "RGBA", "P", "L"):
            raise ValueError("non-rgb mode " + im.mode)
        if im.mode == "L":
            raise ValueError("grayscale")
        im = im.convert("RGB")
        return Img(im.width, im.height, im.tobytes())
    except ImportError:
        return _png_decode(data)


def is_red(r, g, b):
    return r > 150 and g < 90 and b < 90


def is_blue(r, g, b):
    return b > 180 and r < 80


def count(img, u0, u1, v0, v1, test, step=1):
    """Count pixels passing `test` in [u0,u1) x [v0,v1), coordinates in 320x240 units."""
    sx, sy = img.w / 320.0, img.h / 240.0
    U0, U1 = max(0, int(u0 * sx)), min(img.w, int(u1 * sx))
    V0, V1 = max(0, int(v0 * sy)), min(img.h, int(v1 * sy))
    n = 0
    rgb, w = img.rgb, img.w
    for v in range(V0, V1, step):
        base = v * w * 3
        for u in range(U0, U1, step):
            i = base + u * 3
            if test(rgb[i], rgb[i + 1], rgb[i + 2]):
                n += 1
    # normalise to 320x240 pixel units
    return n * step * step / (sx * sy)


def head_score(img):
    """How much this looks like the head camera: blue mats in the band v=130..170."""
    return count(img, 0, 320, 125, 175, is_blue, step=2)


def red_blobs(img, min_px=40):
    """Connected red components: list of (n_pixels, u_mean, v_mean) in 320x240 units."""
    w, h, rgb = img.w, img.h, img.rgb
    mask = bytearray(w * h)
    for v in range(h):
        base = v * w
        for u in range(w):
            i = (base + u) * 3
            if rgb[i] > 150 and rgb[i + 1] < 90 and rgb[i + 2] < 90:
                mask[base + u] = 1
    sx, sy = w / 320.0, h / 240.0
    blobs = []
    for start in range(w * h):
        if mask[start] != 1:
            continue
        stack = [start]
        mask[start] = 2
        n = su = sv = 0
        while stack:
            k = stack.pop()
            v, u = divmod(k, w)
            n += 1
            su += u
            sv += v
            for kk in (k - 1 if u > 0 else -1, k + 1 if u < w - 1 else -1, k - w, k + w):
                if 0 <= kk < w * h and mask[kk] == 1:
                    mask[kk] = 2
                    stack.append(kk)
        n_norm = n / (sx * sy)
        if n_norm >= min_px:
            blobs.append((n_norm, su / n / sx, sv / n / sy))
    blobs.sort(reverse=True)
    return blobs

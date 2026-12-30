"""Pure-python perception for the start wrist image (no numpy needed).

img: list of rows, each row a list of (r,g,b) tuples, 256x256, upright.
"""
import base64, io, struct, zlib

H = W = 256


def decode_png(data):
    """Minimal PNG decoder (8-bit RGB/RGBA/Gray, non-interlaced). Returns rows of (r,g,b)."""
    if data[:8] != b'\x89PNG\r\n\x1a\n':
        raise ValueError('not png')
    pos = 8; idat = b''; w = h = None; ctype = None; depth = None; interlace = 0
    while pos < len(data):
        ln = struct.unpack('>I', data[pos:pos + 4])[0]; typ = data[pos + 4:pos + 8]
        body = data[pos + 8:pos + 8 + ln]; pos += 12 + ln
        if typ == b'IHDR':
            w, h, depth, ctype, _, _, interlace = struct.unpack('>IIBBBBB', body)
        elif typ == b'IDAT':
            idat += body
        elif typ == b'IEND':
            break
    if depth != 8 or interlace:
        raise ValueError('unsupported png depth=%s interlace=%s' % (depth, interlace))
    bpp = {0: 1, 2: 3, 4: 2, 6: 4}.get(ctype)
    if bpp is None:
        raise ValueError('unsupported color type %s' % ctype)
    raw = zlib.decompress(idat); stride = w * bpp
    prev = bytearray(stride); rows = []; i = 0
    for _ in range(h):
        ft = raw[i]; line = bytearray(raw[i + 1:i + 1 + stride]); i += 1 + stride
        if ft == 1:
            for x in range(bpp, stride):
                line[x] = (line[x] + line[x - bpp]) & 255
        elif ft == 2:
            for x in range(stride):
                line[x] = (line[x] + prev[x]) & 255
        elif ft == 3:
            for x in range(stride):
                left = line[x - bpp] if x >= bpp else 0
                line[x] = (line[x] + ((left + prev[x]) >> 1)) & 255
        elif ft == 4:
            for x in range(stride):
                a = line[x - bpp] if x >= bpp else 0; b = prev[x]; c = prev[x - bpp] if x >= bpp else 0
                p = a + b - c; pa = abs(p - a); pb = abs(p - b); pc = abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                line[x] = (line[x] + pr) & 255
        if bpp >= 3:
            rows.append([(line[x], line[x + 1], line[x + 2]) for x in range(0, stride, bpp)])
        else:
            rows.append([(line[x], line[x], line[x]) for x in range(0, stride, bpp)])
        prev = line
    return rows


def decode_image(data):
    """Decode bytes to rows of (r,g,b). Prefer PIL when present (handles JPEG too)."""
    try:
        from PIL import Image
        im = Image.open(io.BytesIO(data))
        if im.mode not in ('RGB',):
            if im.mode in ('I', 'I;16', 'I;16B', 'F'):
                raise ValueError('non-rgb image mode %s' % im.mode)
            im = im.convert('RGB')
        w, h = im.size
        px = list(im.getdata())
        return [px[r * w:(r + 1) * w] for r in range(h)]
    except ImportError:
        return decode_png(data)


def thumb(img, n=16):
    """Block-mean thumbnail, flat list of n*n*3 floats."""
    h = len(img); w = len(img[0]); bh = h // n; bw = w // n; out = []
    for by in range(n):
        for bx in range(n):
            s = [0, 0, 0]; c = 0
            for y in range(by * bh, (by + 1) * bh, 2):
                row = img[y]
                for x in range(bx * bw, (bx + 1) * bw, 2):
                    p = row[x]; s[0] += p[0]; s[1] += p[1]; s[2] += p[2]; c += 1
            out.extend([s[0] / c, s[1] / c, s[2] / c])
    return out


def mad(a, b):
    return sum(abs(x - y) for x, y in zip(a, b)) / len(a)


def flip(img, mode):
    if mode == 'none':
        return img
    if mode == 'v':
        return img[::-1]
    if mode == 'h':
        return [r[::-1] for r in img]
    if mode == 'vh':
        return [r[::-1] for r in img[::-1]]
    raise ValueError(mode)


def _largest_component(mask, h, w):
    """mask: set of (y,x). Returns list of pixels of largest 4-connected component."""
    seen = set(); best = []
    for p in mask:
        if p in seen:
            continue
        comp = []; stack = [p]; seen.add(p)
        while stack:
            y, x = stack.pop(); comp.append((y, x))
            for q in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if q in mask and q not in seen:
                    seen.add(q); stack.append(q)
        if len(comp) > len(best):
            best = comp
    return best


def wrist_features(img, red_thr=50, dark_thr=150):
    """Features from the start wrist image.

    Milk: largest red blob in rows>=120, cols>=150.  Pan: largest dark blob in rows<190, cols<150.
    Returns dict with milk (v,u,size) and pan (v,u,size).
    """
    h = len(img); w = len(img[0])
    red = set(); dark = set()
    for y in range(h):
        row = img[y]
        for x in range(w):
            r, g, b = row[x]
            if y >= 120 and x >= 150 and r - g > red_thr and r - b > red_thr:
                red.add((y, x))
            if y < 190 and x < 150 and r + g + b < dark_thr:
                dark.add((y, x))
    out = {}
    m = _largest_component(red, h, w)
    if m:
        out['milk'] = (sum(p[0] for p in m) / len(m), sum(p[1] for p in m) / len(m), len(m))
    d = _largest_component(dark, h, w)
    if d:
        out['pan'] = (sum(p[0] for p in d) / len(d), sum(p[1] for p in d) / len(d), len(d))
    return out

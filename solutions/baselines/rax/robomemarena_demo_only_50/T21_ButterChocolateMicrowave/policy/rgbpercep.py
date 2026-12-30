"""Fallback perception from the agentview RGB image block (pixel-space regression)."""
import base64
import struct
import zlib


def decode_png(data):
    """Return (w, h, rows) with rows[v][u] = (r, g, b). PIL if available, else pure Python."""
    try:
        import io
        from PIL import Image
        im = Image.open(io.BytesIO(data)).convert('RGB')
        w, h = im.size
        px = list(im.getdata())
        return w, h, [px[v * w:(v + 1) * w] for v in range(h)]
    except Exception:
        pass
    assert data[:8] == b'\x89PNG\r\n\x1a\n'
    pos = 8; idat = b''; w = h = None; ctype = 2; depth = 8
    while pos < len(data):
        ln, = struct.unpack('>I', data[pos:pos + 4]); typ = data[pos + 4:pos + 8]
        body = data[pos + 8:pos + 8 + ln]; pos += 12 + ln
        if typ == b'IHDR':
            w, h, depth, ctype = struct.unpack('>IIBB', body[:10])
        elif typ == b'IDAT':
            idat += body
        elif typ == b'IEND':
            break
    assert depth == 8 and ctype in (0, 2, 4, 6)
    bpp = {0: 1, 2: 3, 4: 2, 6: 4}[ctype]
    raw = zlib.decompress(idat)
    stride = w * bpp
    prev = bytearray(stride); rows = []; i = 0
    for _ in range(h):
        ft = raw[i]; line = bytearray(raw[i + 1:i + 1 + stride]); i += 1 + stride
        for x in range(stride):
            a = line[x - bpp] if x >= bpp else 0
            b = prev[x]; c = prev[x - bpp] if x >= bpp else 0
            if ft == 1:
                line[x] = (line[x] + a) & 255
            elif ft == 2:
                line[x] = (line[x] + b) & 255
            elif ft == 3:
                line[x] = (line[x] + ((a + b) >> 1)) & 255
            elif ft == 4:
                p = a + b - c; pa = abs(p - a); pb = abs(p - b); pc = abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                line[x] = (line[x] + pr) & 255
        prev = line
        if ctype in (2, 6):
            rows.append([(line[k], line[k + 1], line[k + 2]) for k in range(0, stride, bpp)])
        else:
            rows.append([(line[k], line[k], line[k]) for k in range(0, stride, bpp)])
    return w, h, rows


def thumb(rows, n=16):
    h = len(rows); w = len(rows[0]); out = []
    for j in range(n):
        for i in range(n):
            r = rows[int((j + 0.5) * h / n)][int((i + 0.5) * w / n)]
            out.append(sum(r) / 3.0)
    return out


def images_from(result):
    out = []
    for b in result.get('content', []) or []:
        if isinstance(b, dict) and b.get('type') == 'image' and b.get('data'):
            try:
                w, h, rows = decode_png(base64.b64decode(b['data']))
                out.append((w, h, rows))
            except Exception:
                pass
    return out


def pick_agentview(imgs, ref_thumb):
    best = None
    for w, h, rows in imgs:
        if (w, h) != (256, 256):
            continue
        t = thumb(rows)
        mad = sum(abs(a - b) for a, b in zip(t, ref_thumb)) / len(t)
        if best is None or mad < best[0]:
            best = (mad, rows)
    return best


def features(rows):
    us = vs = 0.0; n = 0
    for v in range(85, 186):
        r = rows[v]
        for u in range(160, 251):
            if max(r[u]) < 60:
                us += u; vs += v; n += 1
    mw = [us / n, vs / n, n] if n > 1500 else None
    us = vs = 0.0; n = 0
    for v in range(150, 187):
        r = rows[v]
        for u in range(84, 114):
            if sum(r[u]) / 3.0 < 110:
                us += u; vs += v; n += 1
    ch = [us / n, vs / n, n] if n > 60 else None
    return mw, ch

"""Minimal PNG decoding (PIL if present, else pure-python zlib decoder).

decode_png(bytes) -> (width, height, channels, pixels) where pixels is a flat list/bytes
of 8-bit samples (16-bit samples are reduced to their high byte), row-major.
"""
import struct
import zlib


def _decode_pure(data):
    if data[:8] != b'\x89PNG\r\n\x1a\n':
        raise ValueError('not a png')
    pos = 8
    idat = []
    width = height = depth = ctype = None
    interlace = 0
    while pos < len(data):
        length = struct.unpack('>I', data[pos:pos + 4])[0]
        kind = data[pos + 4:pos + 8]
        chunk = data[pos + 8:pos + 8 + length]
        pos += 12 + length
        if kind == b'IHDR':
            width, height, depth, ctype, _, _, interlace = struct.unpack('>IIBBBBB', chunk)
        elif kind == b'IDAT':
            idat.append(chunk)
        elif kind == b'IEND':
            break
    if interlace:
        raise ValueError('interlaced png unsupported')
    channels = {0: 1, 2: 3, 4: 2, 6: 4}.get(ctype)
    if channels is None or depth not in (8, 16):
        raise ValueError('unsupported png type %s/%s' % (ctype, depth))
    bpp = channels * depth // 8
    stride = width * bpp
    raw = zlib.decompress(b''.join(idat))
    out = bytearray(height * stride)
    prev = bytearray(stride)
    i = 0
    for y in range(height):
        ftype = raw[i]
        i += 1
        line = bytearray(raw[i:i + stride])
        i += stride
        if ftype == 1:
            for x in range(bpp, stride):
                line[x] = (line[x] + line[x - bpp]) & 255
        elif ftype == 2:
            for x in range(stride):
                line[x] = (line[x] + prev[x]) & 255
        elif ftype == 3:
            for x in range(stride):
                left = line[x - bpp] if x >= bpp else 0
                line[x] = (line[x] + ((left + prev[x]) >> 1)) & 255
        elif ftype == 4:
            for x in range(stride):
                a = line[x - bpp] if x >= bpp else 0
                b = prev[x]
                c = prev[x - bpp] if x >= bpp else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                if pa <= pb and pa <= pc:
                    pr = a
                elif pb <= pc:
                    pr = b
                else:
                    pr = c
                line[x] = (line[x] + pr) & 255
        out[y * stride:(y + 1) * stride] = line
        prev = line
    if depth == 16:
        out = bytes(out[0::2])
    return width, height, channels, bytes(out)


def decode_png(data):
    try:
        from PIL import Image
        import io
        im = Image.open(io.BytesIO(data))
        im.load()
        if im.mode in ('I;16', 'I;16B', 'I', 'F'):
            raise ValueError('depth image')
        if im.mode not in ('RGB', 'RGBA', 'L'):
            im = im.convert('RGB')
        ch = {'RGB': 3, 'RGBA': 4, 'L': 1}[im.mode]
        return im.width, im.height, ch, im.tobytes()
    except ImportError:
        pass
    except ValueError:
        raise
    except Exception:
        pass
    return _decode_pure(data)


def to_rgb_rows(width, height, channels, pix):
    """Return accessor function rgb(u, v) -> (r, g, b)."""
    if channels < 3:
        raise ValueError('not rgb')

    def rgb(u, v):
        k = (v * width + u) * channels
        return pix[k], pix[k + 1], pix[k + 2]
    return rgb

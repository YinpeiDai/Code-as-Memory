"""Defensive parsing of MCP replies (formats were not observable offline)."""
import base64
import json
import struct
import zlib


def reply_json(reply):
    """All JSON objects found in text blocks (first is usually the metadata)."""
    out = []
    try:
        for b in reply.get("content", []) or []:
            if isinstance(b, dict) and b.get("type") == "text":
                t = b.get("text", "")
                try:
                    out.append(json.loads(t))
                except Exception:
                    pass
        sc = reply.get("structuredContent")
        if isinstance(sc, (dict, list)):
            out.append(sc)
    except Exception:
        pass
    return out


def first_json(reply):
    js = reply_json(reply)
    for j in js:
        if isinstance(j, dict):
            return j
    return js[0] if js else {}


def image_blocks(reply):
    out = []
    try:
        for i, b in enumerate(reply.get("content", []) or []):
            if isinstance(b, dict) and b.get("type") == "image" and b.get("data"):
                out.append(b)
    except Exception:
        pass
    return out


def walk(obj, path=()):
    """Yield (path, value) for every node."""
    yield path, obj
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from walk(v, path + (str(k),))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from walk(v, path + (i,))


def is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def find_key(obj, names, kind=None):
    """First value whose last key (lower-case) is in names."""
    names = [n.lower() for n in names]
    for path, v in walk(obj):
        if path and isinstance(path[-1], str) and path[-1].lower() in names:
            if kind is None or isinstance(v, kind):
                return v
    return None


def find_bool(obj, names):
    v = find_key(obj, names)
    return bool(v) if isinstance(v, bool) else None


# ---------------------------------------------------------------- images
def _png_decode_pure(data):
    """Minimal PNG decoder -> (w, h, channels, bytes-like rows flat, bitdepth)."""
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not png")
    pos = 8
    idat = b""
    w = h = bd = ct = None
    while pos < len(data):
        ln = struct.unpack(">I", data[pos:pos + 4])[0]
        typ = data[pos + 4:pos + 8]
        chunk = data[pos + 8:pos + 8 + ln]
        pos += 12 + ln
        if typ == b"IHDR":
            w, h, bd, ct, _, _, il = struct.unpack(">IIBBBBB", chunk)
            if il:
                raise ValueError("interlaced png")
        elif typ == b"IDAT":
            idat += chunk
        elif typ == b"IEND":
            break
    ch = {0: 1, 2: 3, 4: 2, 6: 4}.get(ct)
    if ch is None or bd not in (8, 16):
        raise ValueError("unsupported png")
    bpp = ch * bd // 8
    raw = zlib.decompress(idat)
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
    return w, h, ch, bd, bytes(out)


class RGBImage:
    """Simple RGB image: width, height, get(u, v) -> (r, g, b)."""

    def __init__(self, w, h, rgb_bytes):
        self.w, self.h, self.buf = w, h, rgb_bytes

    def get(self, u, v):
        i = (v * self.w + u) * 3
        b = self.buf
        return b[i], b[i + 1], b[i + 2]


def decode_rgb(block):
    """Decode an MCP image block into RGBImage, or None if it is not 8-bit colour."""
    try:
        data = base64.b64decode(block["data"])
    except Exception:
        return None
    try:
        from PIL import Image
        import io
        im = Image.open(io.BytesIO(data))
        if im.mode not in ("RGB", "RGBA", "P"):
            return None
        im = im.convert("RGB")
        return RGBImage(im.width, im.height, im.tobytes())
    except ImportError:
        pass
    except Exception:
        return None
    try:
        w, h, ch, bd, buf = _png_decode_pure(data)
    except Exception:
        return None
    if bd != 8 or ch not in (3, 4):
        return None
    if ch == 4:
        rgb = bytearray(w * h * 3)
        rgb[0::3] = buf[0::4]
        rgb[1::3] = buf[1::4]
        rgb[2::3] = buf[2::4]
        buf = bytes(rgb)
    return RGBImage(w, h, buf)


def camera_names_for_images(meta, n_images):
    """Best-effort camera name per image block, from metadata."""
    names = [None] * n_images
    cams = ("head", "left_wrist", "right_wrist")
    # explicit lists of camera names
    for path, v in walk(meta):
        if isinstance(v, list) and len(v) >= 1 and all(isinstance(x, str) for x in v):
            if all(any(c == x.lower() or c in x.lower() for c in cams) for x in v):
                seq = []
                for x in v:
                    xl = x.lower()
                    seq.append(next(c for c in ("left_wrist", "right_wrist", "head") if c in xl))
                if len(seq) == n_images:
                    return seq
                if len(seq) * 2 == n_images:  # rgb + depth per camera?
                    return None
        if isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
            seq = []
            for x in v:
                nm = x.get("camera") or x.get("name") or x.get("camera_name")
                kind = str(x.get("kind", x.get("type", x.get("modality", "")))).lower()
                if isinstance(nm, str) and "depth" not in kind:
                    seq.append(nm.lower())
            if len(seq) == n_images and all(any(c in s for c in cams) for s in seq):
                return seq
    return names

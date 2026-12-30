"""Defensive parsing of MCP tool replies (format not observed live; see memory/PROGRESS.md)."""
import base64
import io
import json
import re
import zlib
import struct

import numpy as np

try:
    from PIL import Image as _PIL
except Exception:  # pragma: no cover
    _PIL = None


# ---------------------------------------------------------------- images
def _png_decode_fallback(data):
    """Minimal PNG decoder (8/16-bit, gray/RGB/RGBA, non-interlaced)."""
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not png")
    pos = 8
    idat = b""
    w = h = depth = ctype = None
    while pos < len(data):
        ln, = struct.unpack(">I", data[pos:pos + 4])
        typ = data[pos + 4:pos + 8]
        body = data[pos + 8:pos + 8 + ln]
        pos += 12 + ln
        if typ == b"IHDR":
            w, h, depth, ctype, _, _, inter = struct.unpack(">IIBBBBB", body)
            if inter:
                raise ValueError("interlaced")
        elif typ == b"IDAT":
            idat += body
        elif typ == b"IEND":
            break
    ch = {0: 1, 2: 3, 4: 2, 6: 4}[ctype]
    bpp = ch * depth // 8
    raw = zlib.decompress(idat)
    stride = w * bpp
    out = np.zeros((h, stride), np.uint8)
    prev = np.zeros(stride, np.int32)
    p = 0
    for y in range(h):
        ft = raw[p]
        line = np.frombuffer(raw[p + 1:p + 1 + stride], np.uint8).astype(np.int32)
        p += 1 + stride
        cur = np.zeros(stride, np.int32)
        if ft == 0:
            cur = line
        elif ft == 2:
            cur = (line + prev) & 255
        else:
            for i in range(stride):
                a = cur[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                if ft == 1:
                    pr = a
                elif ft == 3:
                    pr = (a + b) // 2
                else:
                    pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
                    pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                cur[i] = (line[i] + pr) & 255
        out[y] = cur
        prev = cur
    if depth == 16:
        arr = out.view(">u2").reshape(h, w, ch).astype(np.uint16)
    else:
        arr = out.reshape(h, w, ch)
    if ch == 1:
        arr = arr[..., 0]
    return arr


def decode_image_bytes(data):
    if _PIL is not None:
        im = _PIL.open(io.BytesIO(data))
        if im.mode in ("I;16", "I;16B", "I", "F"):
            return np.array(im)
        if im.mode == "L":
            return np.array(im)
        return np.array(im.convert("RGB"))
    return _png_decode_fallback(data)


# ---------------------------------------------------------------- replies
def parse_reply(result):
    """Return dict(meta=<first JSON text>, texts=[...], images=[{arr, mime, block_index}])."""
    out = {"meta": None, "jsons": [], "texts": [], "images": []}
    if not isinstance(result, dict):
        return out
    content = result.get("content") or []
    sc = result.get("structuredContent")
    if isinstance(sc, dict):
        out["jsons"].append(sc)
    for i, b in enumerate(content):
        if not isinstance(b, dict):
            continue
        t = b.get("type")
        if t == "text":
            txt = b.get("text", "")
            out["texts"].append(txt)
            try:
                out["jsons"].append(json.loads(txt))
            except Exception:
                pass
        elif t == "image":
            try:
                arr = decode_image_bytes(base64.b64decode(b.get("data", "")))
                out["images"].append({"arr": arr, "mime": b.get("mimeType"), "index": i,
                                      "annotations": b.get("annotations"),
                                      "meta": {k: v for k, v in b.items() if k not in ("data",)}})
            except Exception as e:  # keep going
                out["images"].append({"arr": None, "error": repr(e), "index": i})
        elif t == "resource":
            res = b.get("resource") or {}
            if isinstance(res, dict) and res.get("text"):
                try:
                    out["jsons"].append(json.loads(res["text"]))
                except Exception:
                    pass
    if not out["images"]:
        # fallback: base64 PNG/JPEG strings embedded in JSON
        k = 0
        for j in out["jsons"]:
            for path, v in walk(j):
                if isinstance(v, str) and len(v) > 2000:
                    try:
                        data = v.split(",", 1)[1] if v.startswith("data:") else v
                        raw = base64.b64decode(data[:8] + "=" * 0) if False else base64.b64decode(data)
                        if raw[:4] in (b"\x89PNG", b"\xff\xd8\xff\xe0", b"\xff\xd8\xff\xe1") or raw[:3] == b"\xff\xd8\xff":
                            arr = decode_image_bytes(raw)
                            out["images"].append({"arr": arr, "mime": None, "index": 1000 + k,
                                                  "meta": {"json_path": "/".join(map(str, path))}})
                            k += 1
                    except Exception:
                        pass
    out["meta"] = out["jsons"][0] if out["jsons"] else None
    return out


def strip_big(obj, maxlen=400):
    """Copy of a JSON object with long strings / long lists shortened (for logs)."""
    if isinstance(obj, dict):
        return {k: strip_big(v, maxlen) for k, v in obj.items()}
    if isinstance(obj, list):
        if len(obj) > 40:
            return [strip_big(v, maxlen) for v in obj[:12]] + ["...(%d items)" % len(obj)]
        return [strip_big(v, maxlen) for v in obj]
    if isinstance(obj, str) and len(obj) > maxlen:
        return obj[:120] + "...(%d chars)" % len(obj)
    return obj


def walk(obj, path=()):
    yield path, obj
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from walk(v, path + (str(k),))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from walk(v, path + (i,))


def get_path(obj, path):
    for p in path:
        if isinstance(obj, dict):
            obj = obj.get(p)
        elif isinstance(obj, list) and isinstance(p, int) and p < len(obj):
            obj = obj[p]
        else:
            return None
        if obj is None:
            return None
    return obj


def is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def numeric_lists(obj):
    """All (path, flat float list) for lists of numbers (any nesting of a uniform numeric list)."""
    res = []
    for path, v in walk(obj):
        if isinstance(v, list) and v and all(is_num(x) for x in v):
            res.append((path, [float(x) for x in v]))
        elif isinstance(v, dict) and len(v) >= 2 and all(is_num(x) for x in v.values()):
            res.append((path, [float(x) for x in v.values()]))
    return res


def find_key_values(obj, pattern):
    rx = re.compile(pattern, re.I)
    res = []
    for path, v in walk(obj):
        if path and isinstance(path[-1], str) and rx.search(path[-1]):
            res.append((path, v))
    return res


def find_flag(objs, names):
    """True/False/None for the first boolean found under any key in names."""
    for obj in objs:
        for path, v in walk(obj):
            if path and isinstance(path[-1], str) and path[-1] in names and isinstance(v, bool):
                return v
    return None


def find_strings(objs, pattern):
    rx = re.compile(pattern, re.I)
    res = []
    for obj in objs:
        for path, v in walk(obj):
            if isinstance(v, str) and rx.search(v):
                res.append((path, v))
    return res


def match_window(values, target, tol):
    """Offsets where values[o:o+len(target)] matches target within tol."""
    n = len(target)
    out = []
    for o in range(0, len(values) - n + 1):
        if all(abs(values[o + i] - target[i]) <= tol for i in range(n)):
            out.append(o)
    return out

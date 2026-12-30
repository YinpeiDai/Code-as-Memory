"""MCP I/O and robust reply parsing."""
import base64
import io
import json
import os
import struct
import time
import traceback
import zlib

import numpy as np

OUT_DIR = "/workspace/output"
LOG_PATH = os.path.join(OUT_DIR, "insertpeg_log.txt")
_saved_kinds = {}


def log(*args):
    msg = " ".join(str(a) for a in args)
    line = "[%.1f] %s" % (time.time() % 100000, msg)
    try:
        print(line, flush=True)
    except Exception:
        pass
    try:
        os.makedirs(OUT_DIR, exist_ok=True)
        with open(LOG_PATH, "a") as f:
            f.write(line + "\n")
    except Exception:
        pass


def save_raw(kind, text, limit=3):
    """Save first few raw text replies of each kind for post-hoc inspection."""
    try:
        n = _saved_kinds.get(kind, 0)
        if n >= limit:
            return
        _saved_kinds[kind] = n + 1
        os.makedirs(OUT_DIR, exist_ok=True)
        with open(os.path.join(OUT_DIR, "raw_%s_%d.txt" % (kind, n)), "w") as f:
            f.write(text[:200000])
    except Exception:
        pass


# ---------------------------------------------------------------- PNG decode
def _png_decode_py(data):
    """Minimal PNG decoder (8/16-bit, gray/RGB/RGBA, non-interlaced)."""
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
            w, h, bd, ct = struct.unpack(">IIBB", chunk[:10])
        elif typ == b"IDAT":
            idat += chunk
        elif typ == b"IEND":
            break
    ch = {0: 1, 2: 3, 4: 2, 6: 4}[ct]
    bpp = ch * (bd // 8)
    raw = zlib.decompress(idat)
    stride = w * bpp
    out = np.zeros((h, stride), dtype=np.uint8)
    prev = np.zeros(stride, dtype=np.int32)
    p = 0
    for y in range(h):
        f = raw[p]
        line = np.frombuffer(raw[p + 1:p + 1 + stride], dtype=np.uint8).astype(np.int32)
        p += 1 + stride
        if f == 0:
            cur = line
        elif f == 2:
            cur = (line + prev) & 255
        else:
            cur = np.zeros(stride, dtype=np.int32)
            for i in range(stride):
                a = cur[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                if f == 1:
                    pr = a
                elif f == 3:
                    pr = (a + b) // 2
                else:
                    pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
                    pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                cur[i] = (line[i] + pr) & 255
        out[y] = cur
        prev = cur
    if bd == 16:
        arr = out.reshape(h, w * ch, 2)
        arr = (arr[:, :, 0].astype(np.uint16) << 8) | arr[:, :, 1]
        return arr.reshape(h, w, ch) if ch > 1 else arr.reshape(h, w)
    arr = out.reshape(h, w, ch)
    return arr if ch > 1 else arr[:, :, 0]


def decode_image(b64):
    data = base64.b64decode(b64)
    try:
        from PIL import Image
        im = Image.open(io.BytesIO(data))
        im.load()
        return np.array(im)
    except Exception:
        pass
    try:
        import cv2
        arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
        if arr is not None:
            if arr.ndim == 3 and arr.shape[2] >= 3:
                arr = arr[:, :, [2, 1, 0] + ([3] if arr.shape[2] == 4 else [])]
            return arr
    except Exception:
        pass
    return _png_decode_py(data)


# ---------------------------------------------------------------- JSON search
def walk(obj, path=()):
    yield path, obj
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from walk(v, path + (str(k).lower(),))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from walk(v, path + (i,))


def is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def numlist(x, n=None):
    if isinstance(x, list) and x and all(is_num(v) for v in x):
        if n is None or len(x) == n:
            return [float(v) for v in x]
    return None


def find_key(obj, names, types=None):
    """First value whose key matches, trying names in priority order."""
    items = [(p, v) for p, v in walk(obj) if p and isinstance(p[-1], str)]
    for n in names:
        n = n.lower()
        for path, v in items:
            if path[-1] == n and (types is None or isinstance(v, types)):
                return v
    return None


def _pathstr(path):
    return "/".join(str(p) for p in path)


def extract_state(meta):
    """Return dict(pos, aa, grip) or None."""
    if not isinstance(meta, (dict, list)):
        return None
    best = None
    # 1. an 8-vector under a state-like path
    for path, v in walk(meta):
        nl = numlist(v, 8)
        if nl is None:
            continue
        ps = _pathstr(path)
        if "action" in ps and "state" not in ps:
            continue
        score = 0
        if "state" in ps or "proprio" in ps:
            score += 2
        if "prev" in ps or "initial" in ps or "start" in ps:
            score -= 1
        if best is None or score > best[0]:
            best = (score, nl)
    if best is not None and best[0] >= 2:
        nl = best[1]
        return {"pos": np.array(nl[0:3]), "aa": np.array(nl[3:6]), "grip": np.array(nl[6:8])}
    # 2. named sub-keys
    pos = aa = grip = None
    for path, v in walk(meta):
        if not path or not isinstance(path[-1], str):
            continue
        k = path[-1]
        ps = _pathstr(path)
        if "action" in ps and "state" not in ps:
            continue
        nl3 = numlist(v, 3)
        if nl3 is not None:
            if pos is None and ("pos" in k or k in ("xyz", "position", "translation", "p")):
                pos = nl3
                continue
            if aa is None and ("axis" in k or "rot" in k or "ori" in k or k in ("aa", "angle")):
                aa = nl3
                continue
        if grip is None and ("grip" in k or "finger" in k):
            g = numlist(v)
            if g is not None and 1 <= len(g) <= 2:
                grip = g if len(g) == 2 else [g[0] / 2, g[0] / 2]
            elif is_num(v):
                grip = [float(v) / 2, float(v) / 2]
    if pos is not None and aa is not None:
        return {"pos": np.array(pos), "aa": np.array(aa),
                "grip": np.array(grip if grip is not None else [np.nan, np.nan])}
    if best is not None:
        nl = best[1]
        return {"pos": np.array(nl[0:3]), "aa": np.array(nl[3:6]), "grip": np.array(nl[6:8])}
    return None


def extract_flags(meta):
    ended = find_key(meta, ["episode_ended"], (bool,))
    complete = find_key(meta, ["task_complete", "task_success"], (bool,))
    remaining = None
    lim = find_key(meta, ["episode_limits", "limits"])
    src = lim if lim is not None else meta
    mx = used = None
    for path, v in walk(src):
        if path and isinstance(path[-1], str) and is_num(v):
            k = path[-1]
            if "second" in k or "time" in k or "wall" in k:
                continue
            if "remaining" in k or k == "steps_left":
                if remaining is None:
                    remaining = int(v)
            elif ("max" in k or "limit" in k) and "step" in k and mx is None:
                mx = int(v)
            elif ("used" in k or "elapsed" in k or "taken" in k or k in ("steps", "step_count", "elapsed_steps")) and used is None:
                used = int(v)
    if remaining is None and mx is not None and used is not None and lim is not None:
        remaining = mx - used
    return bool(ended) if ended is not None else False, bool(complete) if complete is not None else False, remaining


class Reply:
    def __init__(self, result):
        self.result = result
        self.text = ""
        self.meta = None
        self.images = []  # list of (b64, mime)
        content = result.get("content", []) if isinstance(result, dict) else []
        texts = []
        for b in content:
            if b.get("type") == "text":
                texts.append(b.get("text", ""))
            elif b.get("type") == "image":
                self.images.append((b.get("data", ""), b.get("mimeType", "")))
        self.text = texts[0] if texts else ""
        for t in texts:
            try:
                self.meta = json.loads(t)
                break
            except Exception:
                continue
        if self.meta is None and isinstance(result, dict) and isinstance(result.get("structuredContent"), dict):
            self.meta = result["structuredContent"]
        if self.meta is None:
            self.meta = {}
        self.all_text = "\n".join(texts)

"""Defensive parsing of MCP tool results (observation / step / status / pixel_to_position).

The exact JSON layout of the live replies was never observed (0 exploration episodes),
so every accessor searches the reply generically and degrades gracefully.
"""
import base64
import io
import json
import re
import struct
import zlib

import numpy as np

try:
    from PIL import Image  # noqa
    HAVE_PIL = True
except Exception:  # pragma: no cover
    HAVE_PIL = False


# ----------------------------------------------------------------------------- PNG decode
def _png_decode_pure(data):
    """Minimal PNG decoder (8/16-bit gray, gray+alpha, RGB, RGBA; non-interlaced)."""
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not png")
    pos = 8
    idat = []
    w = h = bd = ct = None
    while pos < len(data):
        ln = struct.unpack(">I", data[pos:pos + 4])[0]
        typ = data[pos + 4:pos + 8]
        body = data[pos + 8:pos + 8 + ln]
        pos += 12 + ln
        if typ == b"IHDR":
            w, h, bd, ct, _, _, il = struct.unpack(">IIBBBBB", body)
            if il:
                raise ValueError("interlaced")
        elif typ == b"IDAT":
            idat.append(body)
        elif typ == b"IEND":
            break
    ch = {0: 1, 2: 3, 4: 2, 6: 4}[ct]
    bpp = ch * (bd // 8)
    raw = zlib.decompress(b"".join(idat))
    stride = w * bpp
    out = np.zeros((h, stride), np.uint8)
    prev = np.zeros(stride, np.int32)
    p = 0
    for y in range(h):
        ft = raw[p]
        line = np.frombuffer(raw, np.uint8, stride, p + 1).astype(np.int32)
        p += 1 + stride
        if ft == 0:
            cur = line
        elif ft == 1:
            cur = line.copy()
            for i in range(bpp, stride):
                cur[i] = (cur[i] + cur[i - bpp]) & 255
        elif ft == 2:
            cur = (line + prev) & 255
        elif ft == 3:
            cur = line.copy()
            for i in range(stride):
                a = cur[i - bpp] if i >= bpp else 0
                cur[i] = (cur[i] + ((a + prev[i]) >> 1)) & 255
        else:
            cur = line.copy()
            for i in range(stride):
                a = cur[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                cur[i] = (cur[i] + pr) & 255
        out[y] = cur
        prev = cur
    if bd == 16:
        arr = out.reshape(h, w * ch, 2)
        arr = (arr[..., 0].astype(np.uint16) << 8) | arr[..., 1]
        return arr.reshape(h, w, ch) if ch > 1 else arr.reshape(h, w)
    return out.reshape(h, w, ch) if ch > 1 else out.reshape(h, w)


def decode_image(b64):
    data = base64.b64decode(b64)
    if HAVE_PIL:
        try:
            im = Image.open(io.BytesIO(data))
            im.load()
            if im.mode in ("RGB", "RGBA", "P", "L", "LA"):
                if im.mode in ("P", "LA"):
                    im = im.convert("RGB")
                arr = np.array(im)
                if arr.ndim == 3 and arr.shape[2] == 4:
                    arr = arr[..., :3]
                return arr
            return np.array(im)  # I;16, I, F ...
        except Exception:
            pass
    arr = _png_decode_pure(data)
    if arr.ndim == 3 and arr.shape[2] in (2, 4):
        arr = arr[..., :-1] if arr.shape[2] == 4 else arr[..., 0]
    return arr


# ----------------------------------------------------------------------------- generic JSON search
def text_json(result):
    """All JSON objects in the text blocks of an MCP result (first first)."""
    out = []
    for b in (result or {}).get("content", []) or []:
        if b.get("type") == "text":
            t = b.get("text", "")
            try:
                out.append(json.loads(t))
            except Exception:
                pass
    sc = (result or {}).get("structuredContent")
    if isinstance(sc, dict):
        out.append(sc)
    return out


def walk(obj, path=()):
    """Yield (path, value) for every node."""
    yield path, obj
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from walk(v, path + (str(k),))
    elif isinstance(obj, list) and len(obj) < 2000:
        for i, v in enumerate(obj):
            yield from walk(v, path + (str(i),))


def is_num_list(v, n=None):
    if not isinstance(v, (list, tuple)):
        return False
    if n is not None and len(v) != n:
        return False
    return len(v) > 0 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v)


def find_key(metas, pattern, pred=None):
    rx = re.compile(pattern, re.I)
    for m in metas:
        for path, v in walk(m):
            if path and rx.search(path[-1]) and (pred is None or pred(v)):
                return v
    return None


def find_bool(metas, pattern):
    v = find_key(metas, pattern, lambda x: isinstance(x, bool))
    return bool(v) if v is not None else False


# ----------------------------------------------------------------------------- state
def parse_state(metas):
    """Return dict(pos, rotvec, fingers) or None."""
    # 1) an 8-vector under a state-ish key
    for pat in [r"^(state|proprio|proprioception|robot_state|proprio_state|observation_state)$",
                r"state|proprio"]:
        rx = re.compile(pat, re.I)
        for m in metas:
            for path, v in walk(m):
                if path and rx.search(path[-1]):
                    if is_num_list(v, 8):
                        return {"pos": np.array(v[:3], float), "rotvec": np.array(v[3:6], float),
                                "fingers": np.array(v[6:8], float)}
                    if isinstance(v, dict):
                        st = _state_from_dict(v)
                        if st is not None:
                            return st
    # 2) separate keys anywhere
    for m in metas:
        st = _state_from_dict(m)
        if st is not None:
            return st
    return None


def _state_from_dict(d):
    pos = rot = fing = None
    for path, v in walk(d):
        if not path:
            continue
        k = path[-1].lower()
        if pos is None and is_num_list(v, 3) and re.search(r"(eef|ee|tcp|end_effector|hand).*(pos)|^pos(ition)?$|eef_pos|ee_pos", k):
            pos = v
        elif pos is None and is_num_list(v, 6) and re.search(r"tcp|eef|ee_pose|pose", k):
            pos, rot = v[:3], v[3:]
        elif rot is None and is_num_list(v, 3) and re.search(r"axis|rotvec|rot|ori|quat", k):
            rot = v
        elif fing is None and is_num_list(v, 2) and re.search(r"finger|grip", k):
            fing = v
    if pos is not None and rot is not None:
        return {"pos": np.array(pos, float), "rotvec": np.array(rot, float),
                "fingers": np.array(fing, float) if fing is not None else None}
    return None


def parse_step_id(metas):
    for pat in [r"^step_id$", r"^observation_step_id$", r"step_id", r"^step$", r"^step_index$"]:
        v = find_key(metas, pat, lambda x: isinstance(x, int) and not isinstance(x, bool))
        if v is not None:
            return v
    return None


def episode_over(metas):
    return find_bool(metas, r"^episode_ended$") or find_bool(metas, r"^task_complete$")


def task_complete(metas):
    return find_bool(metas, r"^task_complete$") or find_bool(metas, r"^success$")


# ----------------------------------------------------------------------------- images
def images(result):
    """List of (index, array, label_hint) for image blocks."""
    out = []
    idx = 0
    for b in (result or {}).get("content", []) or []:
        if b.get("type") == "image" and b.get("data"):
            try:
                arr = decode_image(b["data"])
            except Exception:
                arr = None
            hint = ""
            for key in ("annotations", "_meta", "meta", "name", "title", "uri"):
                if key in b:
                    hint += json.dumps(b[key]) if not isinstance(b[key], str) else b[key]
            out.append((idx, arr, hint))
            idx += 1
        elif b.get("type") == "resource":
            r = b.get("resource", {})
            if r.get("blob") and str(r.get("mimeType", "")).startswith("image"):
                try:
                    arr = decode_image(r["blob"])
                except Exception:
                    arr = None
                out.append((idx, arr, str(r.get("uri", ""))))
                idx += 1
    return out


# ----------------------------------------------------------------------------- value-based path learning
def get_path(obj, path):
    for p in path:
        if isinstance(obj, dict):
            obj = obj[p]
        else:
            obj = obj[int(p)]
    return obj


def learn_state_paths(metas, tcp0, fingers0=(0.0387, -0.0387), rot_close=None):
    """Find the JSON paths of the state by matching known initial values.

    Returns dict with keys 'state8' (meta_index, path) or 'pos','rot','fing' paths, or {}.
    rot_close(v)->bool tells whether a 3-vector is the start orientation.
    """
    found = {}
    p0 = np.array(tcp0[:3])
    for mi, m in enumerate(metas):
        for path, v in walk(m):
            if is_num_list(v) and len(v) >= 8 and "state8" not in found:
                a = np.array(v[:8], float)
                if np.abs(a[:3] - p0).max() < 0.03 and (rot_close is None or rot_close(a[3:6])):
                    found["state8"] = (mi, path)
            if is_num_list(v, 3):
                a = np.array(v, float)
                if "pos" not in found and np.abs(a - p0).max() < 0.03:
                    found["pos"] = (mi, path)
                elif "rot" not in found and rot_close is not None and rot_close(a):
                    found["rot"] = (mi, path)
            if is_num_list(v, 2) and "fing" not in found:
                a = np.abs(np.array(v, float))
                if np.abs(a - np.abs(np.array(fingers0))).max() < 0.006:
                    found["fing"] = (mi, path)
    return found


def state_from_paths(metas, paths):
    try:
        if "state8" in paths:
            mi, p = paths["state8"]
            v = get_path(metas[mi], p)
            return {"pos": np.array(v[:3], float), "rotvec": np.array(v[3:6], float),
                    "fingers": np.array(v[6:8], float)}
        if "pos" in paths and "rot" in paths:
            mi, p = paths["pos"]
            pos = np.array(get_path(metas[mi], p), float)
            mi, p = paths["rot"]
            rot = np.array(get_path(metas[mi], p), float)
            fing = None
            if "fing" in paths:
                mi, p = paths["fing"]
                fing = np.array(get_path(metas[mi], p), float)
            return {"pos": pos, "rotvec": rot, "fingers": fing}
    except Exception:
        return None
    return None

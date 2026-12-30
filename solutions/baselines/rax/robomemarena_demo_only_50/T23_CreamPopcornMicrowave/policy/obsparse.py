"""Robust parsing of MCP replies: JSON metadata, images and the proprioceptive state."""
import base64
import io
import json
import struct
import zlib

import numpy as np


def text_json(reply):
    """First parseable JSON text block (dict) of an MCP reply, else {}."""
    for b in reply.get("content", []) if isinstance(reply, dict) else []:
        if b.get("type") == "text":
            try:
                v = json.loads(b.get("text", ""))
                if isinstance(v, dict):
                    return v
            except Exception:
                continue
    sc = reply.get("structuredContent") if isinstance(reply, dict) else None
    return sc if isinstance(sc, dict) else {}


def image_blocks(reply):
    out = []
    for b in reply.get("content", []) if isinstance(reply, dict) else []:
        if b.get("type") == "image" and b.get("data"):
            out.append(b)
    return out


# ---------------------------------------------------------------- image decode
def _png_decode(data):
    """Minimal PNG decoder (8-bit, non-interlaced, colour types 0/2/4/6)."""
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not png")
    pos = 8
    idat = []
    w = h = None
    while pos < len(data):
        ln = struct.unpack(">I", data[pos:pos + 4])[0]
        typ = data[pos + 4:pos + 8]
        chunk = data[pos + 8:pos + 8 + ln]
        pos += 12 + ln
        if typ == b"IHDR":
            w, h, bd, ct, _, _, il = struct.unpack(">IIBBBBB", chunk)
            if bd != 8 or il != 0:
                raise ValueError("unsupported png bitdepth/interlace %s %s" % (bd, il))
        elif typ == b"IDAT":
            idat.append(chunk)
        elif typ == b"IEND":
            break
    nch = {0: 1, 2: 3, 4: 2, 6: 4}[ct]
    raw = zlib.decompress(b"".join(idat))
    stride = w * nch
    img = np.zeros((h, stride), np.uint8)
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
            for x in range(nch, stride):
                cur[x] = (cur[x] + cur[x - nch]) & 255
        elif ft == 2:
            cur = (line + prev) & 255
        elif ft == 3:
            cur = line.copy()
            for x in range(stride):
                left = cur[x - nch] if x >= nch else 0
                cur[x] = (cur[x] + ((left + prev[x]) >> 1)) & 255
        elif ft == 4:
            cur = line.copy()
            for x in range(stride):
                a = cur[x - nch] if x >= nch else 0
                b = prev[x]
                c = prev[x - nch] if x >= nch else 0
                pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                cur[x] = (cur[x] + pr) & 255
        else:
            raise ValueError("bad filter")
        img[y] = cur
        prev = cur
    return img.reshape(h, w, nch)


def decode_image(block):
    data = base64.b64decode(block["data"])
    try:
        from PIL import Image
        im = Image.open(io.BytesIO(data))
        if im.mode not in ("RGB", "RGBA", "L"):
            im = im.convert("RGB")
        arr = np.array(im)
    except Exception:
        arr = _png_decode(data)
    if arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    return arr


# ---------------------------------------------------------------- state
POS_KEYS = ("eef_pos", "ee_pos", "position", "pos", "tcp_pos", "eef_position", "xyz")
ROT_KEYS = ("eef_axis_angle", "axis_angle", "eef_rot", "rotvec", "orientation", "eef_aa", "ee_axis_angle", "rot")
STATE_KEYS = ("state", "proprio", "proprioception", "robot_state", "observation_state", "proprioceptive_state")


def _numlist(v, n=None):
    if isinstance(v, (list, tuple)) and v and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
        if n is None or len(v) == n:
            return [float(x) for x in v]
    return None


def _plausible(pos, rv):
    return (pos is not None and rv is not None and max(abs(x) for x in pos) < 3.0
            and float(np.linalg.norm(rv)) < 3.3)


def find_state(obj, depth=0):
    """Return (pos3, rotvec3, fingers or None) or None. Searches nested JSON."""
    if depth > 6:
        return None
    if isinstance(obj, dict):
        # 1) explicit state vector
        for k, v in obj.items():
            kl = str(k).lower()
            if any(s == kl or kl.endswith(s) for s in STATE_KEYS):
                lst = _numlist(v)
                if lst is not None and len(lst) >= 6:
                    if _plausible(lst[:3], lst[3:6]):
                        return lst[:3], lst[3:6], lst[6:8] if len(lst) >= 8 else None
                if isinstance(v, dict):
                    r = find_state(v, depth + 1)
                    if r:
                        return r
        # 2) separate pos / axis-angle fields
        pos = rv = None
        fing = None
        for k, v in obj.items():
            kl = str(k).lower()
            l3 = _numlist(v, 3)
            if l3 is not None:
                if pos is None and any(kl == s or kl.endswith(s) for s in POS_KEYS) and "joint" not in kl:
                    pos = l3
                elif rv is None and any(kl == s or kl.endswith(s) for s in ROT_KEYS) and "quat" not in kl:
                    rv = l3
            if ("finger" in kl or "gripper" in kl) and _numlist(v, 2) is not None:
                fing = _numlist(v, 2)
        if _plausible(pos, rv):
            return pos, rv, fing
        for v in obj.values():
            if isinstance(v, (dict, list)):
                r = find_state(v, depth + 1)
                if r:
                    return r
    elif isinstance(obj, list):
        for v in obj[:20]:
            if isinstance(v, (dict, list)):
                r = find_state(v, depth + 1)
                if r:
                    return r
    return None


def all_state_candidates(obj, path=(), depth=0, out=None):
    """All plausible (path, kind, pos, rotvec) candidates in nested JSON.

    kind 'vec': path points to a numeric list (pos = [0:3], rotvec = [3:6]).
    kind 'split': path points to a dict holding separate pos / rotvec keys (pk, rk).
    """
    if out is None:
        out = []
    if depth > 7:
        return out
    if isinstance(obj, dict):
        pos_k = rot_k = None
        for k, v in obj.items():
            kl = str(k).lower()
            if "joint" in kl or "quat" in kl or "target" in kl or "action" in kl:
                continue
            lst = _numlist(v)
            if lst is not None and len(lst) in (6, 7, 8) and _plausible(lst[:3], lst[3:6]):
                out.append((path + (k,), "vec", lst[:3], lst[3:6]))
            if lst is not None and len(lst) == 3:
                if pos_k is None and any(kl == s or kl.endswith(s) for s in POS_KEYS):
                    pos_k = k
                elif rot_k is None and any(kl == s or kl.endswith(s) for s in ROT_KEYS):
                    rot_k = k
            if isinstance(v, (dict, list)):
                all_state_candidates(v, path + (k,), depth + 1, out)
        if pos_k is not None and rot_k is not None and _plausible(obj[pos_k], obj[rot_k]):
            out.append((path, "split:%s:%s" % (pos_k, rot_k), [float(x) for x in obj[pos_k]],
                        [float(x) for x in obj[rot_k]]))
    elif isinstance(obj, list):
        for i, v in enumerate(obj[:20]):
            if isinstance(v, (dict, list)):
                all_state_candidates(v, path + (i,), depth + 1, out)
    return out


def get_by_path(obj, path, kind):
    try:
        for k in path:
            obj = obj[k]
        if kind == "vec":
            lst = _numlist(obj)
            if lst is not None and len(lst) >= 6:
                return lst[:3], lst[3:6], None
            return None
        _, pk, rk = kind.split(":", 2)
        return [float(x) for x in obj[pk]], [float(x) for x in obj[rk]], None
    except Exception:
        return None


def find_flag(obj, names, depth=0):
    """True if any key in names is truthy anywhere in nested JSON."""
    if depth > 6:
        return False
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).lower() in names and v is True:
                return True
            if isinstance(v, (dict, list)) and find_flag(v, names, depth + 1):
                return True
    elif isinstance(obj, list):
        for v in obj[:50]:
            if isinstance(v, (dict, list)) and find_flag(v, names, depth + 1):
                return True
    return False

"""Defensive parsing of MCP observation / step replies.

The exact reply layout was never observed live (zero simulator attempts), so every
accessor searches the reply for plausible structures and returns None on failure.
"""
import base64
import io
import json
import math
import os
import struct
import zlib

try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None

try:
    from PIL import Image
except Exception:  # pragma: no cover
    Image = None


def text_meta(reply):
    """First JSON text block of an MCP result (dict) or {}."""
    if not isinstance(reply, dict):
        return {}
    sc = reply.get("structuredContent")
    for block in reply.get("content", []) or []:
        if isinstance(block, dict) and block.get("type") == "text":
            try:
                val = json.loads(block.get("text", ""))
                if isinstance(val, dict):
                    if isinstance(sc, dict):
                        merged = dict(sc)
                        merged.update(val)
                        return merged
                    return val
            except Exception:
                continue
    return sc if isinstance(sc, dict) else {}


def _is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _numlist(x, n=None):
    if isinstance(x, (list, tuple)) and x and all(_is_num(v) for v in x):
        if n is None or len(x) == n:
            return [float(v) for v in x]
    return None


STATE_KEYS = ("state", "proprio", "proprioception", "robot_state", "proprioceptive_state",
              "observation_state", "obs_state", "state_vector", "proprio_state")
POS_KEYS = ("eef_pos", "ee_pos", "eef_position", "ee_position", "position", "pos", "tcp_pos",
            "robot0_eef_pos", "end_effector_position", "xyz")
ROT_KEYS = ("eef_axis_angle", "axis_angle", "eef_rot", "ee_axis_angle", "orientation",
            "rotation", "rotvec", "eef_orientation", "robot0_eef_axis_angle", "aa", "eef_aa")
GRIP_KEYS = ("gripper", "fingers", "finger_positions", "gripper_qpos", "robot0_gripper_qpos",
             "gripper_fingers", "finger", "gripper_state")


def _plausible_state(v):
    if v is None or len(v) != 8:
        return False
    rn = math.sqrt(v[3] ** 2 + v[4] ** 2 + v[5] ** 2)
    return (abs(v[0]) < 2 and abs(v[1]) < 2 and -0.5 < v[2] < 2.5 and rn < 3.3
            and abs(v[6]) < 1.5 and abs(v[7]) < 1.5)


def _from_dict(d):
    pos = rot = grip = None
    for k, v in d.items():
        lk = str(k).lower()
        if pos is None and lk in POS_KEYS:
            pos = _numlist(v, 3)
        elif rot is None and lk in ROT_KEYS:
            rot = _numlist(v, 3)
        elif grip is None and lk in GRIP_KEYS:
            grip = _numlist(v, 2)
            if grip is None:
                g1 = _numlist(v, 1)
                if g1 is not None:
                    grip = [g1[0], -g1[0]]
    if pos is not None and rot is not None:
        return pos + rot + (grip if grip is not None else [float("nan"), float("nan")])
    vals = list(d.values())
    if len(vals) == 8 and all(_is_num(v) for v in vals):
        lst = [float(v) for v in vals]
        if _plausible_state(lst):
            return lst
    return None


def find_state(meta, depth=0):
    """Return the 8-D state [x,y,z,rx,ry,rz,f0,f1] or None."""
    if depth > 6:
        return None
    if isinstance(meta, dict):
        for k in STATE_KEYS:
            if k in meta:
                v = meta[k]
                lst = _numlist(v, 8)
                if lst is not None and _plausible_state(lst):
                    return lst
                if isinstance(v, dict):
                    s = _from_dict(v)
                    if s is not None:
                        return s
                    for vv in v.values():
                        lst = _numlist(vv, 8)
                        if lst is not None and _plausible_state(lst):
                            return lst
        s = _from_dict(meta)
        if s is not None:
            return s
        for k, v in meta.items():
            if str(k).lower() in ("action", "actions", "last_action", "action_layout", "commanded"):
                continue
            r = find_state(v, depth + 1)
            if r is not None:
                return r
    elif isinstance(meta, list):
        lst = _numlist(meta, 8)
        if lst is not None and _plausible_state(lst):
            return lst
        for v in meta[:50]:
            r = find_state(v, depth + 1)
            if r is not None:
                return r
    return None


def find_flag(meta, names, depth=0):
    if depth > 6:
        return None
    if isinstance(meta, dict):
        for k, v in meta.items():
            if str(k).lower() in names and isinstance(v, bool):
                return v
        for v in meta.values():
            r = find_flag(v, names, depth + 1)
            if r is not None:
                return r
    elif isinstance(meta, list):
        for v in meta[:50]:
            r = find_flag(v, names, depth + 1)
            if r is not None:
                return r
    return None


def episode_ended(meta):
    return bool(find_flag(meta, ("episode_ended", "done", "ended", "terminated")))


def task_complete(meta):
    return bool(find_flag(meta, ("task_complete", "success", "task_success")))


def find_int(meta, names, depth=0):
    if depth > 6:
        return None
    if isinstance(meta, dict):
        for k, v in meta.items():
            if str(k).lower() in names and isinstance(v, int) and not isinstance(v, bool):
                return v
        for v in meta.values():
            r = find_int(v, names, depth + 1)
            if r is not None:
                return r
    elif isinstance(meta, list):
        for v in meta[:50]:
            r = find_int(v, names, depth + 1)
            if r is not None:
                return r
    return None


# ---------------------------------------------------------------- images

def _png_decode_pure(data):
    """Minimal PNG decoder (8-bit gray/RGB/RGBA, non-interlaced) -> numpy array."""
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    pos = 8
    idat = b""
    w = h = None
    bitdepth = ctype = None
    while pos < len(data):
        ln = struct.unpack(">I", data[pos:pos + 4])[0]
        typ = data[pos + 4:pos + 8]
        chunk = data[pos + 8:pos + 8 + ln]
        pos += 12 + ln
        if typ == b"IHDR":
            w, h, bitdepth, ctype, _, _, interlace = struct.unpack(">IIBBBBB", chunk)
            if interlace:
                return None
        elif typ == b"IDAT":
            idat += chunk
        elif typ == b"IEND":
            break
    chans = {0: 1, 2: 3, 4: 2, 6: 4}.get(ctype)
    if chans is None or bitdepth not in (8, 16):
        return None
    bpp = chans * (bitdepth // 8)
    raw = zlib.decompress(idat)
    stride = w * bpp
    out = bytearray(h * stride)
    prev = bytearray(stride)
    i = 0
    for y in range(h):
        ft = raw[i]
        i += 1
        line = bytearray(raw[i:i + stride])
        i += stride
        if ft == 1:
            for x in range(bpp, stride):
                line[x] = (line[x] + line[x - bpp]) & 255
        elif ft == 2:
            for x in range(stride):
                line[x] = (line[x] + prev[x]) & 255
        elif ft == 3:
            for x in range(stride):
                a = line[x - bpp] if x >= bpp else 0
                line[x] = (line[x] + ((a + prev[x]) >> 1)) & 255
        elif ft == 4:
            for x in range(stride):
                a = line[x - bpp] if x >= bpp else 0
                b = prev[x]
                c = prev[x - bpp] if x >= bpp else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                line[x] = (line[x] + pr) & 255
        out[y * stride:(y + 1) * stride] = line
        prev = line
    if np is None:
        return None
    if bitdepth == 8:
        arr = np.frombuffer(bytes(out), dtype=np.uint8).reshape(h, w, chans)
    else:
        arr = np.frombuffer(bytes(out), dtype=">u2").reshape(h, w, chans).astype(np.uint16)
    return arr


def decode_image_bytes(data):
    if np is None:
        return None
    if Image is not None:
        try:
            im = Image.open(io.BytesIO(data))
            im.load()
            arr = np.array(im)
            if arr.ndim == 2:
                arr = arr[..., None]
            return arr
        except Exception:
            pass
    try:
        return _png_decode_pure(data)
    except Exception:
        return None


def rgb_images(reply, meta=None):
    """List of (label, HxWx3 uint8 array) for every RGB image in the reply."""
    out = []
    if np is None:
        return out
    blocks = reply.get("content", []) if isinstance(reply, dict) else []
    k = 0
    for block in blocks or []:
        if not isinstance(block, dict) or block.get("type") != "image":
            continue
        try:
            data = base64.b64decode(block.get("data", ""))
            arr = decode_image_bytes(data)
        except Exception:
            arr = None
        k += 1
        if arr is None or arr.ndim != 3 or arr.shape[2] < 3 or arr.dtype != np.uint8:
            continue
        out.append(("block%d" % k, np.ascontiguousarray(arr[..., :3])))
    # file-path fallback
    if not out and meta:
        for p in _png_paths(meta):
            for base in ("", "/workspace"):
                fp = os.path.join(base, p) if base else p
                if os.path.isfile(fp):
                    try:
                        with open(fp, "rb") as fh:
                            arr = decode_image_bytes(fh.read())
                        if arr is not None and arr.ndim == 3 and arr.shape[2] >= 3 and arr.dtype == np.uint8:
                            out.append((p, np.ascontiguousarray(arr[..., :3])))
                    except Exception:
                        pass
                    break
    return out


def _png_paths(meta, depth=0, acc=None):
    if acc is None:
        acc = []
    if depth > 6 or len(acc) > 20:
        return acc
    if isinstance(meta, dict):
        for v in meta.values():
            _png_paths(v, depth + 1, acc)
    elif isinstance(meta, list):
        for v in meta[:50]:
            _png_paths(v, depth + 1, acc)
    elif isinstance(meta, str) and meta.lower().endswith(".png") and "agentview" in meta.lower() \
            and "depth" not in meta.lower():
        acc.append(meta)
    return acc

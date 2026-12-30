"""Defensive MCP I/O helpers: parse observations, states, images, pixel->world replies.

Everything here is written without having seen the live reply format, so every
parser searches generically and validates what it finds.
"""
import base64
import io
import json
import math
import os
import time
import traceback

import numpy as np

try:
    from PIL import Image
except Exception:  # pragma: no cover
    Image = None

OUT_DIR = "/workspace/output"
LOG_PATH = os.path.join(OUT_DIR, "pickx_log.txt")
_log_bytes = [0]
LOG_CAP = 3_000_000


def log(*parts):
    msg = " ".join(str(p) for p in parts)
    line = "[%7.1f] %s" % (time.time() % 100000, msg)
    try:
        print(line, flush=True)
    except Exception:
        pass
    try:
        if _log_bytes[0] < LOG_CAP:
            os.makedirs(OUT_DIR, exist_ok=True)
            with open(LOG_PATH, "a") as f:
                f.write(line + "\n")
            _log_bytes[0] += len(line) + 1
    except Exception:
        pass


def log_exc(where):
    log("EXC in", where, traceback.format_exc()[-1500:])


def save_text(name, text, cap=400_000):
    try:
        os.makedirs(OUT_DIR, exist_ok=True)
        with open(os.path.join(OUT_DIR, name), "w") as f:
            f.write(text[:cap])
    except Exception:
        pass


def save_png(name, arr):
    try:
        if Image is None:
            return
        os.makedirs(OUT_DIR, exist_ok=True)
        Image.fromarray(np.asarray(arr).astype(np.uint8)).save(os.path.join(OUT_DIR, name))
    except Exception:
        pass


# ----------------------------------------------------------------------------- JSON helpers

def first_json(reply):
    """First text block parsed as JSON (dict) or {}."""
    try:
        for b in reply.get("content", []):
            if b.get("type") == "text":
                t = b.get("text", "")
                try:
                    v = json.loads(t)
                    if isinstance(v, dict):
                        return v
                    return {"_value": v}
                except Exception:
                    continue
    except Exception:
        pass
    try:
        sc = reply.get("structuredContent")
        if isinstance(sc, dict):
            return sc
    except Exception:
        pass
    return {}


def walk(obj, path=()):
    """Yield (path, key, value) for all dict items recursively."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield path, k, v
            yield from walk(v, path + (k,))
    elif isinstance(obj, list):
        for i, v in enumerate(obj[:200]):
            yield from walk(v, path + (i,))


def find_key(obj, names, types=None):
    names = [n.lower() for n in names]
    for _, k, v in walk(obj):
        if isinstance(k, str) and k.lower() in names:
            if types is None or isinstance(v, types):
                return v
    return None


def is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def num_list(v, n=None):
    if isinstance(v, (list, tuple)) and v and all(is_num(x) for x in v):
        if n is None or len(v) == n:
            return [float(x) for x in v]
    return None


def summarize(obj, depth=0, maxd=5):
    """Short structural summary for logs (no big payloads)."""
    if depth > maxd:
        return "..."
    if isinstance(obj, dict):
        return {k: summarize(v, depth + 1, maxd) for k, v in list(obj.items())[:40]}
    if isinstance(obj, list):
        if len(obj) > 12 and all(is_num(x) for x in obj[:12]):
            return "list[%d] num" % len(obj)
        return [summarize(v, depth + 1, maxd) for v in obj[:12]] + (["...%d" % len(obj)] if len(obj) > 12 else [])
    if isinstance(obj, str) and len(obj) > 300:
        return "str[%d]" % len(obj)
    return obj


# ----------------------------------------------------------------------------- flags

def episode_flags(js):
    ended = False
    complete = False
    for _, k, v in walk(js):
        if not isinstance(k, str):
            continue
        kl = k.lower()
        if kl in ("episode_ended",) and v is True:
            ended = True
        if kl in ("task_complete", "task_completed") and v is True:
            complete = True
    return ended, complete


def remaining_steps(js):
    lim = find_key(js, ["episode_limits"])
    if isinstance(lim, dict):
        for k in ("remaining_steps", "steps_remaining", "remaining", "remaining_native_steps"):
            if is_num(lim.get(k)):
                return int(lim[k])
        mx = None
        used = None
        for k, v in lim.items():
            kl = k.lower()
            if is_num(v):
                if "remain" in kl:
                    return int(v)
                if "max" in kl or "limit" in kl or "budget" in kl:
                    mx = v
                if "used" in kl or "elapsed" in kl or kl in ("step", "steps", "step_count"):
                    used = v
        if mx is not None and used is not None:
            return int(mx - used)
    for k in ("remaining_steps", "steps_remaining", "remaining_native_steps"):
        v = find_key(js, [k])
        if is_num(v):
            return int(v)
    return None


def find_instruction(js):
    v = find_key(js, ["instruction", "task_instruction", "language_instruction", "prompt", "goal"], str)
    if isinstance(v, str) and v.strip():
        return v
    best = None
    for _, k, v in walk(js):
        if isinstance(v, str) and 10 < len(v) < 600:
            vl = v.lower()
            if "cube" in vl or "pick" in vl or "button" in vl:
                if best is None or len(v) > len(best):
                    best = v
    return best or ""


def find_step_id(js):
    for name in ("step_id", "observation_step_id", "obs_step_id"):
        v = find_key(js, [name])
        if is_num(v):
            return int(v)
    return None


# ----------------------------------------------------------------------------- state

class State:
    def __init__(self, pos, aa, grip, raw=None):
        self.pos = np.array(pos, dtype=float)
        self.aa = np.array(aa, dtype=float)
        self.grip = np.array(grip, dtype=float)
        self.raw = raw

    @property
    def width(self):
        return float(np.sum(np.abs(self.grip)))

    def __repr__(self):
        return "pos=%s aa=%s grip=%s" % (np.round(self.pos, 4).tolist(), np.round(self.aa, 3).tolist(),
                                         np.round(self.grip, 4).tolist())


def _state_from_dict(d):
    pos = aa = grip = None
    for k, v in d.items():
        kl = str(k).lower()
        lv = num_list(v)
        if lv is None:
            continue
        if pos is None and len(lv) == 3 and ("pos" in kl or "xyz" in kl or "translation" in kl) and "grip" not in kl and "finger" not in kl:
            pos = lv
        elif aa is None and len(lv) == 3 and ("axis" in kl or "rot" in kl or "orient" in kl or "aa" == kl):
            aa = lv
        elif grip is None and ("grip" in kl or "finger" in kl) and len(lv) in (1, 2):
            grip = lv if len(lv) == 2 else [lv[0] / 2, lv[0] / 2]
    if pos is not None and aa is not None and grip is not None:
        return State(pos, aa, grip, d)
    return None


def parse_state(js, layout=None):
    # 1) explicit 8-vectors under state-like keys
    names = ["state", "proprio", "proprioception", "robot_state", "proprioceptive_state", "observation_state",
             "agent_state", "state_vector", "proprio_state"]
    for _, k, v in walk(js):
        if isinstance(k, str) and k.lower() in names:
            lv = num_list(v)
            if lv is not None and len(lv) >= 8:
                return _state_with_layout(lv, layout)
            if isinstance(v, dict):
                s = _state_from_dict(v)
                if s is not None:
                    return s
                for kk, vv in v.items():
                    lv = num_list(vv)
                    if lv is not None and len(lv) == 8:
                        return _state_with_layout(lv, layout)
    # 2) any dict that has pos/rot/grip fields
    for _, k, v in walk(js):
        if isinstance(v, dict):
            s = _state_from_dict(v)
            if s is not None:
                return s
    s = _state_from_dict(js) if isinstance(js, dict) else None
    if s is not None:
        return s
    # 3) any 8-vector anywhere
    for _, k, v in walk(js):
        lv = num_list(v, 8)
        if lv is not None:
            return _state_with_layout(lv, layout)
    return None


def _state_with_layout(lv, layout):
    idx_pos, idx_aa, idx_g = [0, 1, 2], [3, 4, 5], [6, 7]
    try:
        if isinstance(layout, list) and len(layout) >= 8 and all(isinstance(x, str) for x in layout[:8]):
            low = [x.lower() for x in layout]
            p = [i for i, x in enumerate(low) if ("pos" in x or x in ("x", "y", "z") or x.endswith("_x") or x.endswith("_y") or x.endswith("_z")) and "grip" not in x and "finger" not in x and "rot" not in x and "aa" not in x]
            g = [i for i, x in enumerate(low) if "grip" in x or "finger" in x]
            r = [i for i in range(len(low)) if i not in p and i not in g]
            if len(p) == 3 and len(g) == 2 and len(r) >= 3:
                idx_pos, idx_g, idx_aa = p, g, r[:3]
    except Exception:
        pass
    return State([lv[i] for i in idx_pos], [lv[i] for i in idx_aa], [lv[i] for i in idx_g], lv)


# ----------------------------------------------------------------------------- images

def decode_image_block(b):
    if Image is None:
        return None
    data = b.get("data")
    if not isinstance(data, str):
        return None
    try:
        im = Image.open(io.BytesIO(base64.b64decode(data)))
        im.load()
        return im
    except Exception:
        return None


def image_blocks(reply):
    out = []
    try:
        for b in reply.get("content", []):
            if b.get("type") == "image":
                out.append(b)
    except Exception:
        pass
    return out


def _labels_from_meta(js, n):
    """Try to find a list describing image order: returns list of (camera, kind) or None."""
    cands = []
    for _, k, v in walk(js):
        if isinstance(v, list) and len(v) == n and n > 0:
            labs = []
            ok = True
            for it in v:
                s = json.dumps(it).lower() if not isinstance(it, str) else it.lower()
                cam = "front" if "front" in s else ("wrist" if ("wrist" in s or "hand" in s) else None)
                if cam is None:
                    ok = False
                    break
                kind = "depth" if "depth" in s and "rgb" not in s.replace("rgbd", "") else "rgb"
                labs.append((cam, kind))
            if ok:
                cands.append(labs)
    for labs in cands:
        if len(set(labs)) == len(labs):
            return labs
    return None


class Obs:
    def __init__(self, reply, layout=None):
        self.reply = reply
        self.js = first_json(reply)
        self.state = parse_state(self.js, layout)
        self.step_id = find_step_id(self.js)
        self.instruction = find_instruction(self.js)
        self.ended, self.complete = episode_flags(self.js)
        self.remaining = remaining_steps(self.js)
        self.rgb = {}
        self.depth = {}
        self._parse_images()

    def _parse_images(self):
        blocks = image_blocks(self.reply)
        ims = [decode_image_block(b) for b in blocks]
        n = len(ims)
        labs = _labels_from_meta(self.js, n)
        if labs is not None:
            for (cam, kind), im in zip(labs, ims):
                if im is None:
                    continue
                if kind == "rgb" and im.mode in ("RGB", "RGBA", "P", "L") and cam not in self.rgb:
                    self.rgb[cam] = np.asarray(im.convert("RGB"))
                elif kind == "depth":
                    self.depth[cam] = np.asarray(im).astype(np.float64)
        if "front" not in self.rgb:
            rgbs, deps = [], []
            for im in ims:
                if im is None:
                    continue
                if im.mode in ("RGB", "RGBA", "P"):
                    rgbs.append(np.asarray(im.convert("RGB")))
                elif im.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
                    deps.append(np.asarray(im).astype(np.float64))
                elif im.mode == "L":
                    deps.append(None)
            if rgbs:
                self.rgb["front"] = rgbs[0]
            if len(rgbs) > 1:
                self.rgb["wrist"] = rgbs[1]
            deps = [d for d in deps if d is not None]
            if deps:
                self.depth.setdefault("front", deps[0])
            if len(deps) > 1:
                self.depth.setdefault("wrist", deps[1])
        # depth possibly embedded as base64 strings in JSON
        if "front" not in self.depth:
            try:
                self._json_depth()
            except Exception:
                pass

    def _json_depth(self):
        for path, k, v in walk(self.js):
            if isinstance(v, str) and len(v) > 5000 and isinstance(k, str) and "depth" in (k.lower() + json.dumps(path).lower()):
                cam = "wrist" if "wrist" in json.dumps(path).lower() + k.lower() else "front"
                if cam in self.depth:
                    continue
                try:
                    raw = base64.b64decode(v)
                except Exception:
                    continue
                arr = None
                try:
                    im = Image.open(io.BytesIO(raw))
                    im.load()
                    arr = np.asarray(im).astype(np.float64)
                except Exception:
                    try:
                        arr = np.load(io.BytesIO(raw), allow_pickle=False).astype(np.float64)
                    except Exception:
                        for dt in (np.float32, np.uint16, np.int16):
                            a = np.frombuffer(raw, dtype=dt)
                            if a.size == 256 * 256:
                                arr = a.reshape(256, 256).astype(np.float64)
                                break
                if arr is not None:
                    arr = np.squeeze(arr)
                    if arr.ndim == 2:
                        self.depth[cam] = arr


# ----------------------------------------------------------------------------- pixel to world

def parse_points(js, n):
    """Return list of (xyz or None, spread or None) of length n."""
    lst = None
    for _, k, v in walk(js):
        if isinstance(v, list) and len(v) == n and all(isinstance(it, dict) for it in v):
            lst = v
            break
    if lst is None and isinstance(js.get("_value"), list) and len(js["_value"]) == n:
        lst = js["_value"]
    if lst is None:
        # maybe a list of 3-vectors
        for _, k, v in walk(js):
            if isinstance(v, list) and len(v) == n and all(num_list(it, 3) is not None or it is None for it in v):
                return [(np.array(it) if it is not None else None, None) for it in v]
        return [(None, None)] * n
    out = []
    for it in lst:
        xyz = None
        spread = None
        valid = True
        for kk, vv in it.items():
            kl = str(kk).lower()
            if kl in ("valid", "ok", "is_valid") and vv is False:
                valid = False
            if "spread" in kl and is_num(vv):
                spread = float(vv)
        for key in ("position", "world", "world_position", "point", "xyz", "position_m", "world_m",
                    "world_point", "world_xyz", "point_world", "position_world"):
            if key in it:
                lv = num_list(it[key], 3)
                if lv is None and isinstance(it[key], dict):
                    d = it[key]
                    if all(is_num(d.get(c)) for c in "xyz"):
                        lv = [d["x"], d["y"], d["z"]]
                if lv is not None:
                    xyz = lv
                    break
        if xyz is None:
            for kk, vv in it.items():
                kl = str(kk).lower()
                if "pix" in kl or kl in ("uv", "u", "v") or "cam" in kl:
                    continue
                lv = num_list(vv, 3)
                if lv is not None:
                    xyz = lv
                    break
        if xyz is None and all(is_num(it.get(c)) for c in "xyz"):
            xyz = [it["x"], it["y"], it["z"]]
        out.append((np.array(xyz, dtype=float) if (xyz is not None and valid) else None, spread))
    return out

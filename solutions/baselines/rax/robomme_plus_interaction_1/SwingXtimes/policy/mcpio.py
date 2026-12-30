"""Generic parsing of MCP replies whose exact JSON layout is not known in advance."""
import base64
import io
import json
import math
import re

import numpy as np

try:
    from PIL import Image
except Exception:  # pragma: no cover
    Image = None


def meta_of(reply):
    """First text block parsed as JSON (or {} on failure)."""
    try:
        for b in reply.get("content", []):
            if b.get("type") == "text":
                try:
                    return json.loads(b.get("text", ""))
                except Exception:
                    return {"_text": b.get("text", "")}
    except Exception:
        pass
    sc = reply.get("structuredContent") if isinstance(reply, dict) else None
    return sc if isinstance(sc, dict) else {}


def walk(obj, path=()):
    """Yield (path, value) for every node."""
    yield path, obj
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from walk(v, path + (str(k),))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            yield from walk(v, path + (i,))


def _is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def _numlist(v, n=None):
    if isinstance(v, (list, tuple)) and v and all(_is_num(x) for x in v):
        if n is None or len(v) == n:
            return [float(x) for x in v]
    return None


def find_key(meta, names, types=None):
    """First value whose key (lower) equals one of names."""
    names = [n.lower() for n in names]
    for path, v in walk(meta):
        if path and isinstance(path[-1], str) and path[-1].lower() in names:
            if types is None or isinstance(v, types):
                return v
    return None


def find_key_contains(meta, subs, types=None):
    subs = [s.lower() for s in subs]
    for path, v in walk(meta):
        if path and isinstance(path[-1], str):
            k = path[-1].lower()
            if any(s in k for s in subs):
                if types is None or isinstance(v, types):
                    return v
    return None


def get_instruction(meta):
    v = find_key(meta, ["instruction", "language_instruction", "task_instruction", "lang", "language"], str)
    if v:
        return v
    v = find_key_contains(meta, ["instruction"], str)
    return v or ""


def get_step_id(meta):
    for names in (["step_id", "observation_step_id", "obs_step_id"],):
        v = find_key(meta, names)
        if _is_num(v):
            return int(v)
    v = find_key_contains(meta, ["step_id"])
    if _is_num(v):
        return int(v)
    v = find_key(meta, ["step", "steps", "elapsed_steps"])
    if _is_num(v):
        return int(v)
    return None


def get_bool(meta, names):
    for path, v in walk(meta):
        if path and isinstance(path[-1], str) and path[-1].lower() in names and isinstance(v, bool):
            return v
    return False


def episode_ended(meta):
    return get_bool(meta, ["episode_ended", "ended", "done", "terminated_episode"])


def task_complete(meta):
    return get_bool(meta, ["task_complete", "success", "task_success"])


def remaining_steps(meta):
    lim = find_key(meta, ["episode_limits", "limits"])
    src = lim if isinstance(lim, dict) else meta
    for k in ["remaining_steps", "steps_remaining", "remaining", "remaining_native_steps",
              "native_steps_remaining", "step_budget_remaining"]:
        v = find_key(src, [k])
        if _is_num(v):
            return int(v)
    v = find_key_contains(src, ["remaining"])
    if _is_num(v):
        return int(v)
    if isinstance(v, dict):
        for kk, vv in v.items():
            if _is_num(vv) and "step" in kk.lower():
                return int(vv)
    # max - used
    mx = find_key(src, ["max_steps", "step_limit", "max_episode_steps"])
    used = find_key(src, ["steps_used", "elapsed_steps", "used_steps", "steps"])
    if _is_num(mx) and _is_num(used):
        return int(mx) - int(used)
    return None


def get_state(meta):
    """Return (pos3, rotvec3, fingers2) or None."""
    best = None
    for path, v in walk(meta):
        lst = _numlist(v)
        if lst is None:
            continue
        p = "/".join(str(x) for x in path).lower()
        if len(lst) == 8 and ("state" in p or "proprio" in p):
            return np.array(lst[0:3]), np.array(lst[3:6]), np.array(lst[6:8])
        if len(lst) == 8 and best is None and "action" not in p and "layout" not in p:
            best = lst
    # dict form
    st = find_key(meta, ["state", "proprio", "proprioception", "robot_state", "proprioceptive_state"])
    if isinstance(st, dict):
        pos = rot = fin = None
        for k, v in st.items():
            kl = k.lower()
            l3 = _numlist(v, 3)
            if l3 and pos is None and ("pos" in kl or "xyz" in kl or "translation" in kl):
                pos = l3
            elif l3 and rot is None and ("rot" in kl or "axis" in kl or "ori" in kl or "angle" in kl):
                rot = l3
            l2 = _numlist(v, 2)
            if l2 and ("grip" in kl or "finger" in kl):
                fin = l2
            l1 = v if _is_num(v) else None
            if l1 is not None and fin is None and ("grip" in kl or "finger" in kl):
                fin = [float(l1) / 2, float(l1) / 2]
        if pos is not None and rot is not None:
            return np.array(pos), np.array(rot), np.array(fin if fin else [np.nan, np.nan])
    if best is not None:
        return np.array(best[0:3]), np.array(best[3:6]), np.array(best[6:8])
    return None


def decode_image(block):
    try:
        data = base64.b64decode(block.get("data", ""))
        im = Image.open(io.BytesIO(data))
        im.load()
        return im
    except Exception:
        return None


def get_images(reply, meta):
    """Return dict camera -> RGB uint8 array (front, wrist)."""
    blocks = [b for b in reply.get("content", []) if b.get("type") == "image"]
    ims = [decode_image(b) for b in blocks]
    out = {}
    # metadata list describing attachments in order?
    labels = [None] * len(blocks)
    for path, v in walk(meta):
        if isinstance(v, list) and len(v) == len(blocks) and len(blocks) > 0 and all(isinstance(x, dict) for x in v):
            cand = []
            for x in v:
                cam = None
                kind = ""
                for k, vv in x.items():
                    if isinstance(vv, str):
                        kl, vl = k.lower(), vv.lower()
                        if kl in ("camera", "cam", "camera_name", "name", "view") and cam is None:
                            cam = vl
                        if kl in ("kind", "type", "modality", "channel", "role", "attachment"):
                            kind += vl
                cand.append((cam, kind))
            if any(c[0] for c in cand):
                labels = cand
                break
    for i, im in enumerate(ims):
        if im is None:
            continue
        lab = labels[i] if labels[i] else (None, "")
        cam, kind = lab
        is_rgb = im.mode in ("RGB", "RGBA", "P")
        if "depth" in (kind or "") or "depth" in (cam or ""):
            continue
        if not is_rgb:
            continue
        arr = np.asarray(im.convert("RGB"))
        if cam:
            key = "front" if "front" in cam else ("wrist" if ("wrist" in cam or "hand" in cam) else cam)
            if key not in out:
                out[key] = arr
        else:
            if "front" not in out:
                out["front"] = arr
            elif "wrist" not in out:
                out["wrist"] = arr
    return out


_PKEYS = ["position", "world", "world_position", "world_point", "point", "xyz", "p", "pos", "point_world", "world_xyz"]


def _pt_from(x):
    l3 = _numlist(x, 3)
    if l3:
        return l3
    if isinstance(x, dict):
        for k in _PKEYS:
            for kk, v in x.items():
                if kk.lower() == k:
                    l3 = _numlist(v, 3)
                    if l3:
                        return l3
                    if isinstance(v, dict):
                        r = _pt_from(v)
                        if r:
                            return r
        if all(k in x for k in ("x", "y", "z")) and all(_is_num(x[k]) for k in ("x", "y", "z")):
            return [float(x["x"]), float(x["y"]), float(x["z"])]
        for kk, v in x.items():
            if kk.lower() in ("u", "v", "pixel", "uv"):
                continue
            l3 = _numlist(v, 3)
            if l3 and "cam" not in kk.lower():
                return l3
    return None


def parse_points(meta, n):
    """Extract n world points (NaN where invalid) from a pixel_to_position reply."""
    out = np.full((n, 3), np.nan)
    for path, v in walk(meta):
        if isinstance(v, list) and len(v) == n and n > 0:
            if all((_pt_from(x) is not None) or x is None or isinstance(x, dict) for x in v):
                got = [_pt_from(x) if x is not None else None for x in v]
                if sum(g is not None for g in got) == 0:
                    continue
                for i, g in enumerate(got):
                    if g is not None:
                        out[i] = g
                return out
    if n == 1:
        for path, v in walk(meta):
            l3 = _numlist(v, 3)
            if l3:
                out[0] = l3
                return out
    return out


_WORDNUM = {"once": 1, "twice": 2, "thrice": 3, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
            "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "single": 1, "double": 2, "triple": 3}


def parse_count(text):
    t = text.lower()
    m = re.search(r"(\d+)\s*(?:x\s*)?(?:times|time|rounds|round|cycles|swings|repetitions)", t)
    if m:
        return int(m.group(1)), "digit-times"
    for w in ("once", "twice", "thrice"):
        if re.search(r"\b" + w + r"\b", t):
            return _WORDNUM[w], "word"
    m = re.search(r"\b(one|two|three|four|five|six|seven|eight|nine|ten)\s+(?:more\s+)?(?:times|time|rounds|round|cycles|swings|repetitions)", t)
    if m:
        return _WORDNUM[m.group(1)], "word-times"
    m = re.search(r"\b(\d+)\b", t)
    if m and 0 < int(m.group(1)) < 11:
        return int(m.group(1)), "bare-digit"
    m = re.search(r"\b(one|two|three|four|five|six|seven|eight|nine|ten)\b", t)
    if m:
        return _WORDNUM[m.group(1)], "bare-word"
    return None, "none"


COLORS = ["red", "green", "blue", "yellow", "orange", "purple", "pink", "cyan", "white", "black", "brown", "gray", "grey", "magenta"]


def parse_colors(text):
    t = text.lower()
    found = []
    for c in COLORS:
        for m in re.finditer(r"\b" + c + r"\b", t):
            found.append((m.start(), c))
    found.sort()
    return found

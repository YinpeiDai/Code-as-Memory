"""Defensive parsing of MCP replies (formats unknown ahead of time)."""
import base64
import io
import json
import math
import re

import numpy as np

NUM = (int, float)


def reply_json(reply):
    """JSON metadata from the first parseable text block of an MCP reply."""
    if not isinstance(reply, dict):
        return {}
    for block in reply.get("content", []) or []:
        if isinstance(block, dict) and block.get("type") == "text":
            text = block.get("text", "")
            try:
                val = json.loads(text)
                if isinstance(val, dict):
                    return val
                return {"_value": val}
            except Exception:
                m = re.search(r"\{.*\}", text, re.S)
                if m:
                    try:
                        return json.loads(m.group(0))
                    except Exception:
                        pass
    sc = reply.get("structuredContent")
    if isinstance(sc, dict):
        return sc
    return {}


def image_blocks(reply):
    out = []
    if not isinstance(reply, dict):
        return out
    for i, block in enumerate(reply.get("content", []) or []):
        if not isinstance(block, dict):
            continue
        if block.get("type") == "image" and block.get("data"):
            out.append((i, block.get("mimeType", ""), block["data"]))
        elif block.get("type") == "resource":
            res = block.get("resource") or {}
            if res.get("blob"):
                out.append((i, res.get("mimeType", "") + "|" + str(res.get("uri", "")), res["blob"]))
    return out


def decode_image_bytes(raw):
    try:
        from PIL import Image
        im = Image.open(io.BytesIO(raw))
        return np.array(im)
    except Exception:
        pass
    try:
        import cv2
        arr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
        if arr is not None and arr.ndim == 3:
            arr = arr[..., ::-1]
        return arr
    except Exception:
        return None


def decode_b64(data):
    try:
        raw = base64.b64decode(data)
    except Exception:
        return None
    if raw[:6] == b"\x93NUMPY":
        try:
            return np.load(io.BytesIO(raw), allow_pickle=False)
        except Exception:
            return None
    return decode_image_bytes(raw)


def walk(obj, path=()):
    """Yield (path, value) for every node."""
    yield path, obj
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from walk(v, path + (str(k),))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from walk(v, path + (i,))


def is_numlist(v, n=None):
    if not isinstance(v, list) or not v:
        return False
    if n is not None and len(v) != n:
        return False
    return all(isinstance(x, NUM) and not isinstance(x, bool) and math.isfinite(x) for x in v)


def path_str(path):
    return "/".join(str(p) for p in path if not isinstance(p, int)).lower()


def find_key(js, names, types=None):
    """First value whose key (case-insensitive) equals one of names."""
    names = [n.lower() for n in names]
    for path, v in walk(js):
        if path and isinstance(path[-1], str) and path[-1].lower() in names:
            if types is None or isinstance(v, types):
                return v
    return None


def episode_flags(js):
    ended = False
    complete = False
    for path, v in walk(js):
        if not path or not isinstance(path[-1], str):
            continue
        k = path[-1].lower()
        if k == "episode_ended" and v is True:
            ended = True
        if k in ("task_complete", "task_success") and v is True:
            complete = True
    return ended, complete


def remaining_steps(js):
    lim = find_key(js, ["episode_limits"])
    cand = lim if isinstance(lim, dict) else js
    rem = None
    mx = None
    used = None
    for path, v in walk(cand):
        if not path or not isinstance(path[-1], str) or not isinstance(v, NUM) or isinstance(v, bool):
            continue
        k = path[-1].lower()
        if "remain" in k and "second" not in k and "time" not in k:
            rem = v if rem is None else rem
        elif k in ("max_steps", "step_limit", "max_episode_steps", "steps_limit", "limit"):
            mx = v
        elif k in ("steps", "elapsed_steps", "steps_used", "step", "steps_taken", "used"):
            used = v
    if rem is None and mx is not None and used is not None:
        rem = mx - used
    return rem


GOOD_STATE_WORDS = ("state", "proprio", "robot", "tcp", "ee", "end_effector", "eef", "obs")
BAD_WORDS = ("action", "command", "delta", "intrinsic", "extrinsic", "calib", "layout", "limit", "bound",
             "camera", "distort", "pixel", "selection")


def _plausible_pos(p):
    return all(abs(x) < 3.0 for x in p)


# index layout of the flat 8-D state: (pos idx, rot idx, grip idx); may be set from plus_status
STATE_LAYOUT = ([0, 1, 2], [3, 4, 5], [6, 7])


def set_layout_from_status(js, log=None):
    """Use an 8-name state layout from plus_status if one is found."""
    global STATE_LAYOUT
    for path, v in walk(js):
        ps = path_str(path)
        if "state" not in ps or not isinstance(v, list) or len(v) != 8:
            continue
        names = []
        for x in v:
            if isinstance(x, str):
                names.append(x.lower())
            elif isinstance(x, dict):
                names.append(str(x.get("name", x.get("label", ""))).lower())
            else:
                names = None
                break
        if not names or not all(names):
            continue
        grip = [i for i, n in enumerate(names) if "grip" in n or "finger" in n]
        rot = [i for i, n in enumerate(names) if i not in grip and any(w in n for w in ("rot", "axis", "angle", "orient", "rx", "ry", "rz", "ax", "ay", "az"))]
        pos = [i for i in range(8) if i not in grip and i not in rot]
        if len(grip) == 2 and len(rot) == 3 and len(pos) == 3:
            STATE_LAYOUT = (pos, rot, grip)
            if log:
                log("state layout from status: %s -> %s" % (names, STATE_LAYOUT))
            return True
    return False


def state_from_vec(v):
    v = [float(x) for x in v]
    pi, ri, gi = STATE_LAYOUT
    pos = np.array([v[i] for i in pi])
    rot = np.array([v[i] for i in ri])
    grip = np.array([v[i] for i in gi])
    if not _plausible_pos(pos) or np.linalg.norm(rot) > 2 * math.pi + 0.1:
        return None
    return {"pos": pos, "rot": rot, "grip": grip}


def find_state(js):
    """Return {'pos','rot','grip'} (np arrays) or None from an arbitrary JSON object."""
    if js is None:
        return None
    best = None
    best_score = -1e9
    for path, v in walk(js):
        ps = path_str(path)
        if any(b in ps for b in BAD_WORDS):
            continue
        # pattern 1: flat 8-vector
        if is_numlist(v, 8):
            st = state_from_vec(v)
            if st is None:
                continue
            score = 1
            if any(w in ps for w in ("state", "proprio")):
                score += 5
            if "video" in ps or "frames" in ps:
                score -= 2
            score -= 0.01 * len(path)
            if score > best_score:
                best, best_score = st, score
        # pattern 2: dict with position / orientation / gripper
        if isinstance(v, dict):
            pos = rot = grip = None
            for k, x in v.items():
                kl = str(k).lower()
                if pos is None and is_numlist(x, 3) and any(w in kl for w in ("pos", "xyz", "translation")):
                    pos = x
                elif rot is None and is_numlist(x, 3) and any(w in kl for w in ("axis", "rot", "orient", "angle")):
                    rot = x
                elif grip is None and any(w in kl for w in ("grip", "finger")):
                    if is_numlist(x) and len(x) <= 2:
                        grip = x
                    elif isinstance(x, NUM) and not isinstance(x, bool):
                        grip = [x / 2.0, x / 2.0] if "width" in kl else [x, x]
            if pos is not None and rot is not None and _plausible_pos(pos):
                g = grip if grip is not None else [float("nan"), float("nan")]
                if len(g) == 1:
                    g = [g[0], g[0]]
                st = {"pos": np.array(pos, float), "rot": np.array(rot, float), "grip": np.array(g, float)}
                score = 4 + (2 if any(w in ps for w in ("state", "proprio")) else 0) - 0.01 * len(path)
                if score > best_score:
                    best, best_score = st, score
    return best


def collect_strings(js, pred):
    out = []
    for path, v in walk(js):
        if isinstance(v, str) and pred(v):
            out.append((path, v))
    return out


def step_id(js):
    v = find_key(js, ["step_id", "observation_step_id"])
    if isinstance(v, NUM) and not isinstance(v, bool):
        return int(v)
    return None


def summarize(js, maxlen=4000):
    """Compact JSON summary for logs (long lists truncated)."""
    def trunc(o, depth=0):
        if depth > 6:
            return "..."
        if isinstance(o, dict):
            return {k: trunc(v, depth + 1) for k, v in list(o.items())[:40]}
        if isinstance(o, list):
            if len(o) > 12:
                return [trunc(x, depth + 1) for x in o[:6]] + ["...(%d)" % len(o)]
            return [trunc(x, depth + 1) for x in o]
        if isinstance(o, str) and len(o) > 200:
            return o[:200] + "..."
        return o
    try:
        s = json.dumps(trunc(js), default=str)
    except Exception as e:
        s = "<unserializable %s>" % e
    return s[:maxlen]

"""Format-agnostic helpers: reply parsing, image decoding, logging."""
import base64
import io
import json
import math
import os
import re
import time

import numpy as np

OUT_DIR = "/workspace/output"
_LOG_FH = None
_T0 = time.time()
_LOG_BYTES = 0
LOG_CAP = 1_500_000


def log(*parts):
    global _LOG_FH, _LOG_BYTES
    msg = "[%7.1fs] " % (time.time() - _T0) + " ".join(str(p) for p in parts)
    try:
        print(msg, flush=True)
    except Exception:
        pass
    try:
        if _LOG_FH is None:
            os.makedirs(OUT_DIR, exist_ok=True)
            _LOG_FH = open(os.path.join(OUT_DIR, "controller_log.txt"), "a")
        if _LOG_BYTES < LOG_CAP:
            _LOG_FH.write(msg + "\n")
            _LOG_FH.flush()
            _LOG_BYTES += len(msg) + 1
    except Exception:
        pass


def short(obj, n=1500):
    try:
        s = json.dumps(obj, default=str)
    except Exception:
        s = str(obj)
    return s if len(s) <= n else s[:n] + "...(%d chars)" % len(s)


def save_json(name, obj):
    try:
        os.makedirs(OUT_DIR, exist_ok=True)
        s = json.dumps(obj, default=str)
        if len(s) > 150_000:
            s = s[:150_000]
        with open(os.path.join(OUT_DIR, name), "w") as f:
            f.write(s)
    except Exception as e:
        log("save_json failed", name, e)


def save_png(name, img):
    try:
        import cv2
        os.makedirs(OUT_DIR, exist_ok=True)
        if img.ndim == 3:
            cv2.imwrite(os.path.join(OUT_DIR, name), img[:, :, ::-1])
        else:
            cv2.imwrite(os.path.join(OUT_DIR, name), img)
    except Exception as e:
        log("save_png failed", name, e)


# ---------------------------------------------------------------- reply parsing
def reply_json(result):
    """First JSON text block of an MCP result (dict); {} if none."""
    if not isinstance(result, dict):
        return {}
    for b in result.get("content", []) or []:
        if isinstance(b, dict) and b.get("type") == "text":
            t = b.get("text", "")
            try:
                j = json.loads(t)
                if isinstance(j, dict):
                    return j
                return {"_value": j}
            except Exception:
                continue
    sc = result.get("structuredContent")
    if isinstance(sc, dict):
        return sc
    return {}


def walk(obj, path=()):
    """Yield (path, key, value) for all nested dict entries / list items."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield path, k, v
            yield from walk(v, path + (k,))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield path, i, v
            yield from walk(v, path + (i,))


def find_key(obj, names, types=None):
    """First value whose key (case-insensitive) is in names."""
    names = [n.lower() for n in names]
    for _, k, v in walk(obj):
        if isinstance(k, str) and k.lower() in names:
            if types is None or isinstance(v, types):
                return v
    return None


def is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def numlist(v, n=None):
    if isinstance(v, (list, tuple)) and v and all(is_num(x) for x in v):
        if n is None or len(v) == n:
            return [float(x) for x in v]
    return None


def any_true(obj, names):
    names = [n.lower() for n in names]
    for _, k, v in walk(obj):
        if isinstance(k, str) and k.lower() in names and v is True:
            return True
    return False


def episode_ended(j):
    return any_true(j, ["episode_ended", "terminated"])


def task_complete(j):
    return any_true(j, ["task_complete", "task_success"])


def get_step_id(j):
    for names in (["step_id"], ["observation_step_id"], ["step"]):
        v = find_key(j, names)
        if isinstance(v, int) and not isinstance(v, bool):
            return v
    return None


def get_instruction(j):
    for names in (["instruction"], ["language_instruction", "task_instruction", "prompt", "goal"]):
        v = find_key(j, names)
        if isinstance(v, str) and v.strip():
            return v
    return ""


STATE_KEYS = ["state", "proprio", "proprioception", "proprioceptive_state", "robot_state", "proprio_state",
              "observation_state", "ee_state"]


def _sane(st):
    try:
        p, r, f = st["pos"], st["rot"], st["fing"]
        if not (np.all(np.isfinite(p)) and np.all(np.isfinite(r)) and np.all(np.isfinite(f))):
            return False
        if np.max(np.abs(p)) > 3.0 or np.linalg.norm(r) > 2 * math.pi + 0.1:
            return False
        return True
    except Exception:
        return False


def _from_named(d):
    """Dict with named components -> state or None."""
    p = r = g = None
    vec = None
    for kk, vv in d.items():
        kl = str(kk).lower()
        if numlist(vv, 3) and p is None and ("pos" in kl or kl in ("xyz", "p", "translation")) and "rot" not in kl:
            p = numlist(vv, 3)
        elif numlist(vv, 3) and r is None and ("rot" in kl or "axis" in kl or "ori" in kl or "aa" == kl):
            r = numlist(vv, 3)
        elif numlist(vv, 2) and ("grip" in kl or "finger" in kl):
            g = numlist(vv, 2)
        elif is_num(vv) and ("grip" in kl or "finger" in kl) and g is None:
            g = [float(vv) / 2.0, float(vv) / 2.0]
        elif numlist(vv, 8) and vec is None:
            vec = numlist(vv, 8)
    if p is not None and r is not None:
        return {"pos": np.array(p), "rot": np.array(r), "fing": np.array(g if g is not None else [0.04, 0.04])}
    if vec is not None:
        return {"pos": np.array(vec[0:3]), "rot": np.array(vec[3:6]), "fing": np.array(vec[6:8])}
    return None


def get_state(j, layout=None):
    """Return dict pos(3), rotvec(3), fingers(2) or None."""
    # 1. 8-vectors under state-like keys
    for k in STATE_KEYS:
        for _, kk, v in walk(j):
            if not (isinstance(kk, str) and kk.lower() == k):
                continue
            nl = numlist(v, 8)
            if nl:
                st = {"pos": np.array(nl[0:3]), "rot": np.array(nl[3:6]), "fing": np.array(nl[6:8])}
                if _sane(st):
                    return st
            if isinstance(v, dict):
                st = _from_named(v)
                if st is not None and _sane(st):
                    return st
                # {"names": [...], "values": [...]} style
                for vv in v.values():
                    nl = numlist(vv, 8)
                    if nl:
                        st = {"pos": np.array(nl[0:3]), "rot": np.array(nl[3:6]), "fing": np.array(nl[6:8])}
                        if _sane(st):
                            return st
    # 2. any dict with named pos/rot components
    for _, kk, v in walk(j):
        if isinstance(v, dict):
            st = _from_named(v)
            if st is not None and _sane(st):
                return st
    if isinstance(j, dict):
        st = _from_named(j)
        if st is not None and _sane(st):
            return st
    # 3. any 8-vector anywhere
    for _, k, v in walk(j):
        nl = numlist(v, 8)
        if nl:
            st = {"pos": np.array(nl[0:3]), "rot": np.array(nl[3:6]), "fing": np.array(nl[6:8])}
            if _sane(st):
                return st
    return None


# ---------------------------------------------------------------- images
def decode_image_bytes(data):
    from PIL import Image
    im = Image.open(io.BytesIO(data))
    im.load()
    return im


def image_blocks(result):
    """List of dicts {label, img(np), mode} for image blocks in order."""
    out = []
    if not isinstance(result, dict):
        return out
    last_text = ""
    for b in result.get("content", []) or []:
        if not isinstance(b, dict):
            continue
        if b.get("type") == "text":
            t = b.get("text", "")
            last_text = t if len(t) < 300 else ""
            continue
        if b.get("type") == "image":
            try:
                raw = base64.b64decode(b.get("data", ""))
                im = decode_image_bytes(raw)
                mode = im.mode
                arr = np.array(im)
                label = last_text
                for key in ("annotations", "_meta", "meta", "name", "title"):
                    if key in b:
                        label += " " + short(b[key], 200)
                out.append({"label": label.lower(), "img": arr, "mode": mode})
            except Exception as e:
                out.append({"label": "error " + str(e), "img": None, "mode": None})
            last_text = ""
    return out


def camera_order_hint(j):
    """Try to find the camera order of image attachments from JSON."""
    for _, k, v in walk(j):
        if isinstance(v, list) and v and all(isinstance(x, str) for x in v):
            low = [x.lower() for x in v]
            if any("front" in x for x in low) and any("wrist" in x for x in low):
                return low
    return None


def pick_rgb(result, j, camera="front"):
    """Return the RGB uint8 array for the camera (best effort)."""
    blocks = image_blocks(result)
    rgbs = []
    for b in blocks:
        a = b["img"]
        if a is None:
            continue
        if a.ndim == 3 and a.shape[2] >= 3 and a.dtype == np.uint8 and "depth" not in b["label"]:
            rgbs.append((b["label"], a[:, :, :3]))
    if not rgbs:
        return None
    for lab, a in rgbs:
        if camera in lab:
            return a
    other = "wrist" if camera == "front" else "front"
    rest = [a for lab, a in rgbs if other not in lab]
    hint = camera_order_hint(j)
    if hint:
        cams = [h for h in hint if "depth" not in h and ("front" in h or "wrist" in h)]
        for i, h in enumerate(cams):
            if camera in h and i < len(rgbs):
                return rgbs[i][1]
    if camera == "front":
        return (rest or [rgbs[0][1]])[0]
    return rgbs[1][1] if len(rgbs) > 1 else rgbs[0][1]


# ---------------------------------------------------------------- pixel_to_position parsing
def parse_points(j, n):
    """Extract n world points (np.array or None each) from a pixel_to_position reply."""
    best = None
    for _, k, v in walk(j):
        if isinstance(v, list) and len(v) == n and all(isinstance(x, dict) for x in v):
            best = v
            break
    if best is None and n == 1:
        best = [j]
    pts = [None] * n
    if best is None:
        # maybe list of lists
        for _, k, v in walk(j):
            if isinstance(v, list) and len(v) == n and all((x is None or numlist(x, 3)) for x in v):
                return [None if x is None else np.array(x, float) for x in v], [None] * n
        return pts, [None] * n
    spreads = [None] * n
    pref = ["world", "position", "point", "xyz", "world_position", "position_m", "world_point"]
    for i, d in enumerate(best):
        cand = None
        for key in list(d.keys()):
            kl = str(key).lower()
            v = d[key]
            if numlist(v, 3) and any(p in kl for p in pref) and "pixel" not in kl and "cam" not in kl:
                cand = numlist(v, 3)
                break
        if cand is None:
            for key, v in d.items():
                if isinstance(v, dict):
                    for kk, vv in v.items():
                        if numlist(vv, 3):
                            cand = numlist(vv, 3)
                            break
                    if cand is None and all(c in v for c in ("x", "y", "z")) and all(is_num(v[c]) for c in "xyz"):
                        cand = [float(v["x"]), float(v["y"]), float(v["z"])]
                if cand is not None:
                    break
        if cand is None:
            for key, v in d.items():
                if numlist(v, 3) and "cam" not in str(key).lower():
                    cand = numlist(v, 3)
                    break
        if cand is None and all(c in d for c in ("x", "y", "z")) and all(is_num(d[c]) for c in "xyz"):
            cand = [float(d["x"]), float(d["y"]), float(d["z"])]
        valid = d.get("valid", True)
        if cand is not None and valid is not False:
            pts[i] = np.array(cand, float)
        for key, v in d.items():
            if "spread" in str(key).lower() and is_num(v):
                spreads[i] = float(v)
    return pts, spreads


def wrap_pi(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def wrap_half_pi(a):
    """wrap to [-pi/4, pi/4) (mod 90 deg)."""
    return (a + math.pi / 4) % (math.pi / 2) - math.pi / 4


def parse_count(text):
    t = text.lower()
    words = {"once": 1, "one time": 1, "twice": 2, "two times": 2, "thrice": 3, "three times": 3,
             "four times": 4, "five times": 5}
    m = re.search(r"(\d+)\s*(times|x\b)", t)
    if m:
        return int(m.group(1))
    for w, n in words.items():
        if w in t:
            return n
    return 1

"""Defensive parsing of MCP replies (format not observed offline).

A reply is {"content": [blocks...]}; the first text block is JSON metadata, images are
image blocks (base64).  We search recursively for the fields we need and log what we found.
"""
import base64
import io
import json
import math
import os
import re

import numpy as np

try:
    from PIL import Image
except Exception:  # pragma: no cover
    Image = None


def _walk(o, path=()):
    yield path, o
    if isinstance(o, dict):
        for k, v in o.items():
            yield from _walk(v, path + (str(k),))
    elif isinstance(o, (list, tuple)):
        for i, v in enumerate(o):
            yield from _walk(v, path + (i,))


def _is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _numlist(o, n=None):
    if isinstance(o, (list, tuple)) and o and all(_is_num(x) for x in o):
        if n is None or len(o) == n:
            return [float(x) for x in o]
    return None


def text_json(reply):
    """All JSON objects from text blocks, plus raw texts."""
    objs, texts = [], []
    for b in (reply or {}).get("content", []) or []:
        if b.get("type") == "text":
            t = b.get("text", "")
            texts.append(t)
            try:
                objs.append(json.loads(t))
            except Exception:
                pass
    sc = (reply or {}).get("structuredContent")
    if isinstance(sc, dict):
        objs.append(sc)
    return objs, texts


def find_key(objs, names, pred=None):
    """First value whose key (last path element, lowercased) is in names and satisfies pred."""
    names = [n.lower() for n in names]
    for o in objs:
        for path, v in _walk(o):
            if path and isinstance(path[-1], str) and path[-1].lower() in names:
                if pred is None or pred(v):
                    return v
    return None


def find_bool(objs, name):
    v = find_key(objs, [name], lambda x: isinstance(x, bool))
    return v


def find_instruction(objs, texts):
    v = find_key(objs, ["instruction", "language_instruction", "task_instruction", "goal", "prompt", "lang"],
                 lambda x: isinstance(x, str) and len(x) > 5)
    if v:
        return v
    for o in objs:
        for _, s in _walk(o):
            if isinstance(s, str) and "bin" in s.lower() and "cube" in s.lower():
                return s
    for t in texts:
        m = re.search(r"(put [^\n\"]*?button[^\n\"]*)", t, re.I)
        if m:
            return m.group(1)
    return None


def find_state(objs):
    """Return dict(pos[3], orient[3], fingers[2]) or None."""
    # 1) an 8-vector under a state-like key
    for o in objs:
        for path, v in _walk(o):
            key = str(path[-1]).lower() if path and isinstance(path[-1], str) else ""
            if any(s in key for s in ("state", "proprio")):
                l = _numlist(v, 8)
                if l:
                    return {"pos": l[0:3], "orient": l[3:6], "fingers": l[6:8], "src": "/".join(map(str, path))}
                if isinstance(v, dict):
                    st = _state_from_dict(v)
                    if st:
                        st["src"] = "/".join(map(str, path))
                        return st
    # 2) named fields anywhere
    for o in objs:
        if isinstance(o, dict):
            for path, v in _walk(o):
                if isinstance(v, dict):
                    st = _state_from_dict(v)
                    if st:
                        st["src"] = "/".join(map(str, path)) or "<root>"
                        return st
    # 3) any 8-vector whose 3rd element looks like a height and last two like fingers
    for o in objs:
        for path, v in _walk(o):
            l = _numlist(v, 8)
            if l and -0.1 < l[2] < 1.0 and all(-0.01 <= x <= 0.1 for x in l[6:8]):
                return {"pos": l[0:3], "orient": l[3:6], "fingers": l[6:8], "src": "/".join(map(str, path))}
    return None


def _state_from_dict(d):
    pos = orient = fing = None
    for k, v in d.items():
        kl = str(k).lower()
        l3 = _numlist(v, 3)
        l2 = _numlist(v, 2)
        if l3 and pos is None and ("pos" in kl or "xyz" in kl or "translation" in kl) and "quat" not in kl:
            pos = l3
        elif l3 and orient is None and any(s in kl for s in ("axis", "rot", "orient", "angle", "aa")):
            orient = l3
        elif l2 and fing is None and any(s in kl for s in ("finger", "grip")):
            fing = l2
        elif fing is None and any(s in kl for s in ("finger", "grip")) and _is_num(v):
            fing = [float(v) / 2, float(v) / 2]
    if pos is None or orient is None:
        for k, v in d.items():
            kl = str(k).lower()
            l6 = _numlist(v, 6)
            if l6 and any(s in kl for s in ("pose", "eef", "tcp", "ee")):
                pos, orient = l6[:3], l6[3:]
                break
    if pos and orient:
        return {"pos": pos, "orient": orient, "fingers": fing or [0.04, 0.04]}
    return None


def find_step_id(objs):
    v = find_key(objs, ["step_id", "observation_step_id", "obs_step_id"], lambda x: isinstance(x, int) and not isinstance(x, bool))
    if v is None:
        v = find_key(objs, ["step", "elapsed_steps", "steps"], lambda x: isinstance(x, int) and not isinstance(x, bool))
    return v


def find_remaining(objs):
    """Remaining native steps, or None.  Only step-like keys are trusted (not seconds)."""
    def steplike(kl):
        return not any(x in kl for x in ("sec", "time", "wall", "call", "token", "episode_count", "exploration"))
    lim = find_key(objs, ["episode_limits", "limits"], lambda x: isinstance(x, dict))
    if isinstance(lim, dict):
        for k, v in lim.items():
            kl = k.lower()
            if "remain" in kl and "step" in kl and _is_num(v):
                return int(v)
        for k, v in lim.items():
            kl = k.lower()
            if "remain" in kl and steplike(kl) and _is_num(v):
                return int(v)
        ms = el = None
        for k, v in lim.items():
            kl = k.lower()
            if _is_num(v) and steplike(kl) and ("max" in kl or "limit" in kl or "budget" in kl):
                ms = v
            if _is_num(v) and steplike(kl) and ("elapsed" in kl or "used" in kl or kl in ("step", "steps", "step_count")):
                el = v
        if ms is not None and el is not None:
            return int(ms - el)
    v = find_key(objs, ["remaining_steps", "steps_remaining", "remaining_native_steps"], _is_num)
    return int(v) if v is not None else None


# ---------------------------------------------------------------- images
def _decode(data):
    raw = base64.b64decode(data)
    im = Image.open(io.BytesIO(raw))
    im.load()
    return im


def images(reply):
    """List of (label_hint, PIL image) for each image block; label from neighbouring text."""
    out = []
    last_text = ""
    for b in (reply or {}).get("content", []) or []:
        t = b.get("type")
        if t == "text":
            last_text = b.get("text", "")[-300:]
        elif t == "image":
            try:
                im = _decode(b.get("data", ""))
            except Exception:
                continue
            hint = " ".join(str(b.get(k, "")) for k in ("name", "title", "annotations", "uri", "_meta"))
            out.append((hint + " " + last_text, im))
            last_text = ""
        elif t == "resource":
            r = b.get("resource", {}) or {}
            if r.get("blob") and "image" in str(r.get("mimeType", "")):
                try:
                    im = _decode(r["blob"])
                    out.append((str(r.get("uri", "")), im))
                except Exception:
                    pass
    return out


def _label_from_json(objs, n_images):
    """Look for a list of n_images descriptors naming cameras/kinds."""
    for o in objs:
        for path, v in _walk(o):
            if isinstance(v, list) and len(v) == n_images and n_images > 0:
                labels = []
                for e in v:
                    s = json.dumps(e).lower() if not isinstance(e, str) else e.lower()
                    labels.append(s)
                if all(("front" in s or "wrist" in s) for s in labels):
                    return labels
    return None


def _is_depth_image(im):
    return im.mode in ("I;16", "I;16B", "I;16L", "I", "F", "L", "LA") or len(im.getbands()) == 1


def classify_images(reply, objs, mask_open=None):
    """Return dict with 'front' and 'wrist' RGB arrays (uint8 HxWx3) when found."""
    ims = images(reply)
    res = {}
    labels = _label_from_json(objs, len(ims))
    rgb_unl = []
    for idx, (hint, im) in enumerate(ims):
        lab = (labels[idx] if labels else "") + " " + hint.lower()
        depth = _is_depth_image(im) or "depth" in lab
        if depth and "rgb" not in lab.split("depth")[0][-10:]:
            if "wrist" in lab:
                res.setdefault("wrist_depth_im", im)
            elif "front" in lab:
                res.setdefault("front_depth_im", im)
            continue
        arr = np.asarray(im.convert("RGB"))
        if "wrist" in lab and "front" not in lab:
            res.setdefault("wrist", arr)
        elif "front" in lab and "wrist" not in lab:
            res.setdefault("front", arr)
        else:
            rgb_unl.append(arr)
    # heuristics for unlabeled RGB images: wrist image shows gripper fingers at the bottom corners
    if len(rgb_unl) > 2:
        woody = [a for a in rgb_unl if wood_fraction(a) > 0.2]
        if len(woody) >= 2:
            rgb_unl = woody
    if rgb_unl:
        scored = sorted(rgb_unl, key=lambda a: wrist_score(a, mask_open), reverse=True)
        if "wrist" not in res and "front" not in res:
            if len(scored) >= 2:
                res["wrist"], res["front"] = scored[0], scored[-1]
            elif wrist_score(scored[0], mask_open) > 0.02:
                res["wrist"] = scored[0]
            else:
                res["front"] = scored[0]
        elif "wrist" not in res:
            res["wrist"] = scored[0]
        elif "front" not in res:
            res["front"] = scored[-1]
    return res


def wrist_score(arr, mask_open=None):
    """Fraction of non-wood, low-saturation pixels in the finger regions."""
    try:
        import cv2
        H = cv2.cvtColor(np.ascontiguousarray(arr), cv2.COLOR_RGB2HSV)
    except Exception:
        return 0.0
    if arr.shape[0] != 256 or arr.shape[1] != 256:
        return 0.0
    if mask_open is None:
        m = np.zeros((256, 256), bool)
        m[215:, :40] = True
        m[215:, 225:] = True
    else:
        m = mask_open
    s = H[..., 1][m].astype(int)
    return float((s < 90).mean())


def wood_fraction(arr):
    try:
        import cv2
        H = cv2.cvtColor(np.ascontiguousarray(arr), cv2.COLOR_RGB2HSV)
    except Exception:
        return 1.0
    h, s = H[..., 0].astype(int), H[..., 1].astype(int)
    return float(((h >= 3) & (h <= 30) & (s > 90) & (s <= 215)).mean())

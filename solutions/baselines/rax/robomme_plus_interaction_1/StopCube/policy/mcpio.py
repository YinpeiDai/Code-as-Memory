"""Defensive parsing of MCP replies whose exact layout was never observed.

Every extractor searches the reply JSON generically and records which path it used, so
logs reveal the real format.  Nothing here raises on malformed data.
"""
import base64
import io
import json
import math

import numpy as np
from PIL import Image


def walk(o, path=(), depth=0):
    yield path, o
    if depth > 12:
        return
    if isinstance(o, dict):
        for k, v in o.items():
            yield from walk(v, path + (str(k),), depth + 1)
    elif isinstance(o, list):
        if len(o) > 2000:
            return
        for i, v in enumerate(o):
            yield from walk(v, path + (i,), depth + 1)


def is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def is_numlist(v, n=None):
    return (isinstance(v, list) and len(v) > 0 and all(is_num(e) for e in v)
            and (n is None or len(v) == n))


def path_str(path):
    return "/".join(str(p) for p in path).lower()


def find_key(meta, names, types=None):
    names = [n.lower() for n in names]
    for path, v in walk(meta):
        if path and isinstance(path[-1], str) and path[-1].lower() in names:
            if types is None or isinstance(v, types):
                return v, path
    return None, None


def result_texts(res):
    out = []
    for b in (res or {}).get("content", []) or []:
        if isinstance(b, dict) and b.get("type") == "text":
            out.append(b.get("text", ""))
    return out


def result_meta(res):
    meta = {}
    for t in result_texts(res):
        try:
            j = json.loads(t)
        except Exception:
            continue
        if isinstance(j, dict):
            if not meta:
                meta = j
            else:
                meta.setdefault("_extra", []).append(j)
    sc = (res or {}).get("structuredContent")
    if isinstance(sc, dict):
        if not meta:
            meta = sc
        else:
            meta.setdefault("_structured", sc)
    return meta


def decode_image(data):
    raw = base64.b64decode(data)
    img = Image.open(io.BytesIO(raw))
    img.load()
    return img


class Obs:
    pass


def _image_label(block, prev_text):
    d = {k: v for k, v in block.items() if k != "data"}
    lab = json.dumps(d, default=str).lower()
    if prev_text is not None and len(prev_text) < 300:
        lab += " " + prev_text.lower()
    return lab


def _descriptor_list(meta):
    """A list of dicts naming cameras/kinds in order (if the reply carries one)."""
    for path, v in walk(meta):
        if isinstance(v, list) and len(v) >= 2 and all(isinstance(e, dict) for e in v):
            names = []
            ok = True
            for e in v:
                s = json.dumps({k: e[k] for k in e if not isinstance(e[k], (list, dict))},
                               default=str).lower()
                if "front" in s or "wrist" in s:
                    names.append(s)
                else:
                    ok = False
                    break
            if ok:
                return names, path
    return None, None


def parse_obs(res):
    o = Obs()
    o.meta = result_meta(res)
    o.texts = result_texts(res)
    o.images = []
    prev_text = None
    for i, b in enumerate((res or {}).get("content", []) or []):
        if not isinstance(b, dict):
            continue
        if b.get("type") == "text":
            prev_text = b.get("text", "")
            continue
        if b.get("type") != "image" or not b.get("data"):
            continue
        try:
            img = decode_image(b["data"])
            arr = np.array(img)
        except Exception as e:  # undecodable image
            o.images.append({"ok": False, "err": repr(e), "label": _image_label(b, prev_text)})
            continue
        o.images.append({"ok": True, "mode": img.mode, "arr": arr, "shape": arr.shape,
                         "label": _image_label(b, prev_text), "block": b})
        prev_text = None
    _assign_cameras(o)
    _extract_scalars(o)
    return o


def _is_colour(im):
    a = im["arr"]
    if im["mode"] not in ("RGB", "RGBA") or a.ndim != 3 or a.shape[2] < 3:
        return False
    a = a[..., :3].astype(np.int16)
    # depth rendered as grey RGB has identical channels
    return float(np.mean(np.abs(a[..., 0] - a[..., 1]) + np.abs(a[..., 1] - a[..., 2]))) > 1.0


def _assign_cameras(o):
    o.front = None
    o.wrist = None
    o.cam_method = None
    good = [im for im in o.images if im.get("ok")]
    for im in good:
        lab = im["label"]
        im["cam"] = "front" if "front" in lab and "wrist" not in lab else (
            "wrist" if "wrist" in lab and "front" not in lab else None)
        im["depth"] = "depth" in lab
        im["colour"] = _is_colour(im)
    # 1) explicit per-image labels
    for im in good:
        if im["cam"] == "front" and not im["depth"] and im["colour"] and o.front is None:
            o.front = im["arr"][..., :3].copy()
            o.cam_method = "label"
        if im["cam"] == "wrist" and not im["depth"] and im["colour"] and o.wrist is None:
            o.wrist = im["arr"][..., :3].copy()
    if o.front is not None:
        return
    # 2) descriptor list in metadata with the same count as images
    names, _ = _descriptor_list(o.meta)
    if names and len(names) == len(good):
        for s, im in zip(names, good):
            if "depth" in s or not im["colour"]:
                continue
            if "front" in s and o.front is None:
                o.front = im["arr"][..., :3].copy()
                o.cam_method = "descriptor"
            elif "wrist" in s and o.wrist is None:
                o.wrist = im["arr"][..., :3].copy()
        if o.front is not None:
            return
    # 3) order: first colour image is front, second wrist
    col = [im for im in good if im["colour"]]
    if col:
        o.front = col[0]["arr"][..., :3].copy()
        o.cam_method = "order"
        if len(col) > 1:
            o.wrist = col[1]["arr"][..., :3].copy()


def _extract_state(meta):
    # 1) 8-vector under a key path containing state/proprio
    for path, v in walk(meta):
        if is_numlist(v, 8):
            ps = path_str(path)
            if ("state" in ps or "proprio" in ps) and "action" not in ps and "calib" not in ps:
                return np.array(v[:3], float), np.array(v[6:8], float), "state8:" + ps
    # 2) named end-effector position
    pos = None
    ppath = None
    for path, v in walk(meta):
        if is_numlist(v, 3) and path and isinstance(path[-1], str):
            ps = path_str(path)
            k = path[-1].lower()
            if "cam" in ps or "calib" in ps or "intrin" in ps or "extrin" in ps or "action" in ps:
                continue
            if any(s in k for s in ("ee_pos", "eef_pos", "tcp_pos", "end_effector_pos",
                                    "ee_position", "eef_position", "tcp_position",
                                    "end_effector_position")):
                pos, ppath = v, ps
                break
    if pos is None:
        for path, v in walk(meta):
            if is_numlist(v, 3) and path and isinstance(path[-1], str):
                ps = path_str(path)
                if "cam" in ps or "calib" in ps or "action" in ps or "target" in ps:
                    continue
                if path[-1].lower() in ("position", "pos", "xyz") and (
                        "state" in ps or "proprio" in ps or "ee" in ps or "effector" in ps
                        or "tcp" in ps or "robot" in ps):
                    pos, ppath = v, ps
                    break
    if pos is not None:
        grip = None
        for path, v in walk(meta):
            ps = path_str(path)
            if ("gripper" in ps or "finger" in ps) and "action" not in ps:
                if is_numlist(v, 2):
                    grip = v
                    break
        return (np.array(pos, float), None if grip is None else np.array(grip, float),
                "named:" + ppath)
    # 3) any 8-vector
    for path, v in walk(meta):
        if is_numlist(v, 8):
            ps = path_str(path)
            if "action" in ps or "calib" in ps or "intrin" in ps or "extrin" in ps:
                continue
            return np.array(v[:3], float), np.array(v[6:8], float), "any8:" + ps
    return None, None, None


def _extract_scalars(o):
    m = o.meta
    o.ee, o.grip, o.state_path = _extract_state(m)
    v, _ = find_key(m, ["step_id", "observation_step_id"])
    o.step_id = v if isinstance(v, int) and not isinstance(v, bool) else None
    v, _ = find_key(m, ["instruction", "task_instruction", "language_instruction"], str)
    o.instruction = v
    v, _ = find_key(m, ["episode_ended"], bool)
    o.ended = bool(v) if v is not None else False
    v, _ = find_key(m, ["task_complete"], bool)
    o.complete = bool(v) if v is not None else False
    lim, _ = find_key(m, ["episode_limits"], dict)
    o.limits = lim
    o.remaining = None
    if isinstance(lim, dict):
        for k, val in lim.items():
            if "remain" in k.lower() and is_num(val):
                o.remaining = int(val)
                break
        if o.remaining is None:
            mx = None
            used = None
            for k, val in lim.items():
                kl = k.lower()
                if is_num(val) and ("max" in kl or "limit" in kl) and "sec" not in kl:
                    mx = val
                if is_num(val) and ("used" in kl or "elapsed" in kl or kl in ("steps", "step")):
                    used = val
            if mx is not None and used is not None:
                o.remaining = int(mx - used)
    if o.remaining is None:
        for path, val in walk(m):
            if path and isinstance(path[-1], str) and "remaining" in path[-1].lower() \
                    and "step" in path_str(path) and is_num(val):
                o.remaining = int(val)
                break


def _xyz_from(e):
    if e is None:
        return None
    if is_numlist(e, 3):
        return e
    if isinstance(e, dict):
        for flag in ("valid", "ok"):
            if flag in e and e[flag] is False:
                return None
        if e.get("error"):
            return None
        keys = list(e.keys())
        order = [k for k in keys if "world" in k.lower()] + \
                [k for k in keys if any(s in k.lower() for s in ("position", "point", "xyz", "pos"))
                 and "pixel" not in k.lower() and "cam" not in k.lower()]
        for k in order:
            v = e[k]
            if is_numlist(v, 3):
                return v
            if isinstance(v, dict) and all(c in v and is_num(v[c]) for c in "xyz"):
                return [v["x"], v["y"], v["z"]]
        if all(c in e and is_num(e[c]) for c in "xyz"):
            return [e["x"], e["y"], e["z"]]
        for path, v in walk(e):
            ps = path_str(path)
            if is_numlist(v, 3) and not any(s in ps for s in ("pixel", "uv", "cam", "ray", "origin",
                                                               "normal", "rgb", "color")):
                return v
    return None


def parse_points(res, n):
    """World xyz for n selections; NaN rows where invalid.  Returns (array, info)."""
    meta = result_meta(res)
    cands = []
    for path, v in walk(meta):
        if isinstance(v, list) and len(v) == n and all(
                isinstance(e, (dict, list)) or e is None for e in v):
            if all(isinstance(e, list) and not is_numlist(e, 3) for e in v if e is not None) and \
                    any(e is not None for e in v):
                continue
            cands.append((path, v))
    out = np.full((n, 3), np.nan)
    if not cands:
        return out, "no-list"
    hints = ("point", "result", "position", "selection", "world")
    best = None
    for path, v in cands:
        if any(h in path_str(path) for h in hints):
            best = (path, v)
            break
    if best is None:
        best = cands[0]
    for i, e in enumerate(best[1]):
        xyz = _xyz_from(e)
        if xyz is not None:
            out[i] = xyz
    return out, path_str(best[0])


def strip_images(res):
    """JSON-serialisable copy of a reply without image bytes (for format logs)."""
    out = {}
    try:
        content = []
        for b in (res or {}).get("content", []) or []:
            if isinstance(b, dict) and b.get("type") == "image":
                content.append({k: (v if k != "data" else "<%d b64 chars>" % len(v or ""))
                                for k, v in b.items()})
            elif isinstance(b, dict) and b.get("type") == "text":
                t = b.get("text", "")
                content.append({"type": "text", "text": t if len(t) < 20000 else t[:20000] + "..."})
            else:
                content.append(str(b)[:500])
        out["content"] = content
        for k, v in (res or {}).items():
            if k != "content":
                s = json.dumps(v, default=str)
                out[k] = v if len(s) < 20000 else s[:20000]
    except Exception as e:
        out["strip_error"] = repr(e)
    return out

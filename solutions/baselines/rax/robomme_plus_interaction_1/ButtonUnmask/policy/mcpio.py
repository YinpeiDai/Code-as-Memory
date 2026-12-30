"""Defensive MCP I/O helpers: parse replies whose exact layout is not known in advance.

Every parser is heuristic and never raises on unexpected structure; it returns None
or empty values instead, and the caller falls back.
"""
import base64
import io
import json
import os
import re
import time

import numpy as np

try:
    from PIL import Image
except Exception:  # pragma: no cover
    Image = None


def log(*args):
    try:
        print("[%.1f]" % (time.time() % 100000), *args, flush=True)
    except Exception:
        pass


# ----------------------------------------------------------------------------- JSON
def reply_meta(result):
    """First JSON-decodable text block of an MCP result (dict), else {}."""
    if not isinstance(result, dict):
        return {}
    texts = []
    for b in result.get("content", []) or []:
        if isinstance(b, dict) and b.get("type") == "text":
            texts.append(b.get("text", ""))
    for t in texts:
        try:
            v = json.loads(t)
            if isinstance(v, dict):
                return v
            return {"_value": v}
        except Exception:
            continue
    sc = result.get("structuredContent")
    if isinstance(sc, dict):
        return sc
    if texts:
        return {"_text": "\n".join(texts)}
    return {}


def walk(obj, path=()):
    """Yield (path, key, value) for every dict entry, recursively (lists included)."""
    stack = [(obj, path)]
    n = 0
    while stack and n < 200000:
        n += 1
        o, p = stack.pop(0)
        if isinstance(o, dict):
            for k, v in o.items():
                yield p, k, v
                if isinstance(v, (dict, list)):
                    stack.append((v, p + (k,)))
        elif isinstance(o, list):
            for i, v in enumerate(o[:5000]):
                if isinstance(v, (dict, list)):
                    stack.append((v, p + (i,)))


def find_key(obj, names, types=None):
    names = [n.lower() for n in names]
    for want in names:  # priority order
        for _p, k, v in walk(obj):
            if isinstance(k, str) and k.lower() == want:
                if types is None or isinstance(v, types):
                    return v
    return None


def structure(obj, depth=0, maxdepth=4):
    """Compact description of JSON structure for logs (no big data)."""
    if depth > maxdepth:
        return "..."
    if isinstance(obj, dict):
        return {k: structure(v, depth + 1, maxdepth) for k, v in list(obj.items())[:40]}
    if isinstance(obj, list):
        if len(obj) == 0:
            return []
        if all(isinstance(x, (int, float)) for x in obj[:20]):
            return "list[%d num] %s" % (len(obj), [round(x, 4) if isinstance(x, float) else x for x in obj[:8]])
        return ["len=%d" % len(obj), structure(obj[0], depth + 1, maxdepth)]
    if isinstance(obj, str):
        return "str[%d] %s" % (len(obj), obj[:120])
    return obj


def is_num_list(v, n=None):
    return (isinstance(v, (list, tuple)) and len(v) > 0 and (n is None or len(v) == n)
            and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v))


# ----------------------------------------------------------------------------- fields
def get_state(meta):
    """8-D proprio: ee pos(3), axis-angle(3), fingers(2)."""
    for names in (["state", "proprio", "proprioception", "robot_state", "proprioceptive_state",
                   "agent_state", "qpos_state"],):
        for want in names:
            for _p, k, v in walk(meta):
                if isinstance(k, str) and k.lower() == want:
                    if is_num_list(v) and len(v) >= 8:
                        return np.array(v[:8], dtype=float)
                    if isinstance(v, dict):
                        vals = find_flat_state(v)
                        if vals is not None:
                            return vals
    # any 8-number list under a key containing 'state'
    for _p, k, v in walk(meta):
        if isinstance(k, str) and "state" in k.lower() and is_num_list(v, 8):
            return np.array(v, dtype=float)
    # assemble from pieces
    pos = find_key(meta, ["ee_pos", "eef_pos", "tcp_pos", "end_effector_position", "position", "pos"])
    aa = find_key(meta, ["ee_axis_angle", "axis_angle", "orientation", "eef_axis_angle", "rotation", "rotvec"])
    gr = find_key(meta, ["gripper", "fingers", "gripper_qpos", "finger_positions", "gripper_finger_positions"])
    if is_num_list(pos, 3) and is_num_list(aa, 3):
        g = gr if is_num_list(gr, 2) else [0.0, 0.0]
        return np.array(list(pos) + list(aa) + list(g), dtype=float)
    return None


def find_flat_state(d):
    vals = []
    for k in ("position", "pos", "ee_pos", "eef_pos"):
        if is_num_list(d.get(k), 3):
            vals += list(d[k])
            break
    for k in ("axis_angle", "orientation", "rotation", "ee_axis_angle", "rotvec"):
        if is_num_list(d.get(k), 3):
            vals += list(d[k])
            break
    for k in ("gripper", "fingers", "gripper_finger_positions", "finger_positions"):
        if is_num_list(d.get(k), 2):
            vals += list(d[k])
            break
    if len(vals) == 8:
        return np.array(vals, dtype=float)
    return None


def get_step_id(meta):
    for want in ["observation_step_id", "step_id", "obs_step_id", "step", "steps", "elapsed_steps", "step_index"]:
        for _p, k, v in walk(meta):
            if isinstance(k, str) and k.lower() == want and isinstance(v, int) and not isinstance(v, bool):
                return v
    return None


def get_instruction(meta):
    v = find_key(meta, ["instruction", "task_instruction", "language_instruction", "prompt", "goal", "task_description"], str)
    if isinstance(v, str) and v.strip():
        return v
    return ""


def get_bool(meta, names):
    for want in names:
        for _p, k, v in walk(meta):
            if isinstance(k, str) and k.lower() == want and isinstance(v, bool):
                return v
    return None


def episode_ended(meta):
    v = get_bool(meta, ["episode_ended", "ended", "done", "terminated"])
    return bool(v)


def task_complete(meta):
    v = get_bool(meta, ["task_complete", "success", "task_success"])
    return bool(v)


def remaining_steps(meta):
    lim = find_key(meta, ["episode_limits", "limits"])
    if isinstance(lim, dict):
        for k in ("remaining_steps", "steps_remaining", "remaining", "remaining_native_steps",
                  "native_steps_remaining", "step_budget_remaining"):
            v = lim.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                return int(v)
        mx = None
        used = None
        for k, v in lim.items():
            if not isinstance(v, (int, float)) or isinstance(v, bool):
                continue
            kl = k.lower()
            if "remain" in kl and "step" in kl:
                return int(v)
            if "second" in kl or "wall" in kl or "time" in kl:
                continue
            if "max" in kl or "limit" in kl or "budget" in kl or "total" in kl:
                mx = v
            if "used" in kl or "elapsed" in kl or "taken" in kl or kl in ("steps", "step"):
                used = v
        if mx is not None and used is not None:
            return int(mx - used)
    for k in ("remaining_steps", "steps_remaining", "remaining_native_steps"):
        v = find_key(meta, [k])
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return int(v)
    return None


# ----------------------------------------------------------------------------- images
def _decode_image_bytes(raw):
    if Image is None:
        return None
    try:
        im = Image.open(io.BytesIO(raw))
        im.load()
    except Exception:
        return None
    try:
        mode = im.mode
        if mode in ("RGB", "RGBA", "P", "LA", "CMYK", "YCbCr"):
            arr = np.asarray(im.convert("RGB"))
            return {"kind_guess": "rgb", "arr": arr, "mode": mode}
        if mode in ("I;16", "I;16B", "I;16L", "I;16N"):
            arr = np.asarray(im, dtype=np.uint16).astype(np.float64)
            return {"kind_guess": "depth", "arr": arr, "mode": mode}
        if mode in ("I", "F"):
            arr = np.asarray(im).astype(np.float64)
            return {"kind_guess": "depth", "arr": arr, "mode": mode}
        if mode == "L":
            arr = np.asarray(im).astype(np.float64)
            return {"kind_guess": "gray", "arr": arr, "mode": mode}
        arr = np.asarray(im.convert("RGB"))
        return {"kind_guess": "rgb", "arr": arr, "mode": mode}
    except Exception:
        return None


def _decode_array_blob(raw, shape=None, dtype=None):
    """npy / npz / png / raw float32|uint16 bytes -> ndarray."""
    try:
        if dtype and shape:
            return np.frombuffer(raw, dtype=np.dtype(dtype)).reshape(shape).astype(float)
    except Exception:
        pass
    try:
        if raw[:6] == b"\x93NUMPY":
            return np.load(io.BytesIO(raw), allow_pickle=False)
        if raw[:2] == b"PK":
            z = np.load(io.BytesIO(raw), allow_pickle=False)
            for k in z.files:
                return z[k]
    except Exception:
        pass
    d = _decode_image_bytes(raw)
    if d is not None:
        return d["arr"]
    n = len(raw)
    for side in (256, 128, 224, 512, 480, 640):
        if n == side * side * 4:
            return np.frombuffer(raw, dtype=np.float32).reshape(side, side).astype(float)
        if n == side * side * 2:
            return np.frombuffer(raw, dtype=np.uint16).reshape(side, side).astype(float)
    return None


def _load_path(p):
    try:
        cands = [p, os.path.join("/workspace", p)]
        for c in cands:
            if os.path.isfile(c):
                if c.endswith(".npy"):
                    return np.load(c, allow_pickle=False)
                if c.endswith(".npz"):
                    z = np.load(c, allow_pickle=False)
                    for k in z.files:
                        return z[k]
                with open(c, "rb") as f:
                    return _decode_array_blob(f.read())
    except Exception:
        return None
    return None


def _cam_of(s):
    s = s.lower()
    if "wrist" in s or "hand" in s or "eye_in_hand" in s or "gripper" in s:
        return "wrist"
    if "front" in s or "base" in s or "third" in s or "agentview" in s or "scene" in s or "static" in s:
        return "front"
    return None


def parse_images(result, meta):
    """Return dict: {'rgb': {cam: arr}, 'depth': {cam: [arr candidates]}, 'all_rgb': [arr], 'desc': [...]}."""
    out = {"rgb": {}, "depth": {}, "all_rgb": [], "desc": [], "all_depth": []}
    blocks = []
    for b in (result.get("content", []) if isinstance(result, dict) else []) or []:
        if isinstance(b, dict) and b.get("type") == "image" and isinstance(b.get("data"), str):
            try:
                raw = base64.b64decode(b["data"])
            except Exception:
                continue
            d = _decode_image_bytes(raw)
            if d is None:
                continue
            extra = {k: v for k, v in b.items() if k not in ("data",)}
            d["block_desc"] = json.dumps(extra, default=str).lower()
            blocks.append(d)
    n = len(blocks)
    # descriptor list in meta with same length as image blocks
    desc = None
    if n:
        for _p, k, v in walk(meta):
            if isinstance(v, list) and len(v) == n and all(isinstance(x, (dict, str)) for x in v):
                ss = [json.dumps(x, default=str).lower() for x in v]
                if any(_cam_of(s) for s in ss) or any("depth" in s or "rgb" in s for s in ss):
                    desc = ss
                    break
    for i, d in enumerate(blocks):
        s = d["block_desc"] + " " + (desc[i] if desc else "")
        cam = _cam_of(s)
        if "depth" in s and d["kind_guess"] != "rgb":
            kind = "depth"
        elif "depth" in s and d["kind_guess"] == "rgb":
            kind = "depth_vis"
        else:
            kind = "depth" if d["kind_guess"] == "depth" else ("rgb" if d["kind_guess"] == "rgb" else "gray")
        d["cam"] = cam
        d["kind"] = kind
        out["desc"].append((i, cam, kind, d["mode"], tuple(d["arr"].shape)))
    # assign rgb
    rgbs = [d for d in blocks if d["kind"] == "rgb"]
    out["all_rgb"] = [d["arr"] for d in rgbs]
    order = ["front", "wrist"]
    unnamed = [d for d in rgbs if d["cam"] is None]
    for d in rgbs:
        if d["cam"] and d["cam"] not in out["rgb"]:
            out["rgb"][d["cam"]] = d["arr"]
    for cam in order:
        if cam not in out["rgb"] and unnamed:
            out["rgb"][cam] = unnamed.pop(0)["arr"]
    # depth candidates (from image blocks)
    deps = [d for d in blocks if d["kind"] in ("depth", "gray")]
    for d in deps:
        out["all_depth"].append((d["cam"], d["arr"]))
    # depth from meta fields
    seen_ids = set()
    for _p, k, v in walk(meta):
        in_depth = (isinstance(k, str) and "depth" in k.lower()) or any(
            isinstance(x, str) and "depth" in x.lower() for x in _p)
        if not in_depth or id(v) in seen_ids:
            continue
        arr = None
        if isinstance(v, str) and len(v) > 0:
            if len(v) < 400 and ("/" in v or v.endswith((".npy", ".png", ".npz"))):
                arr = _load_path(v)
            elif len(v) > 400:
                try:
                    shape, dtype = None, None
                    par = meta
                    for x in _p:
                        par = par[x]
                    if isinstance(par, dict):
                        shape = par.get("shape") if is_num_list(par.get("shape")) else None
                        dtype = par.get("dtype") if isinstance(par.get("dtype"), str) else None
                    arr = _decode_array_blob(base64.b64decode(v), shape=shape, dtype=dtype)
                except Exception:
                    arr = None
        elif isinstance(v, list) and len(v) > 10 and isinstance(v[0], list):
            try:
                arr = np.array(v, dtype=float)
            except Exception:
                arr = None
        if arr is not None and getattr(arr, "ndim", 0) >= 2:
            seen_ids.add(id(v))
            arr = np.asarray(arr, dtype=float)
            if arr.ndim == 3:
                arr = arr[..., 0]
            pathstr = " ".join(str(x) for x in _p) + " " + k
            out["all_depth"].append((_cam_of(pathstr), arr))
    return out


# ----------------------------------------------------------------------------- pixel->world
def parse_points(meta, n):
    """Find n world points in a pixel_to_position reply. Returns list of (xyz or None, spread)."""
    cand = None
    for _p, k, v in walk(meta):
        if isinstance(v, list) and len(v) == n and all(isinstance(x, (dict, list)) or x is None for x in v):
            cand = v
            break
    if cand is None and isinstance(meta.get("_value"), list) and len(meta["_value"]) == n:
        cand = meta["_value"]
    if cand is None:
        return None
    out = []
    for e in cand:
        xyz, spread = None, None
        if isinstance(e, list) and is_num_list(e, 3):
            xyz = e
        elif isinstance(e, dict):
            for key in ("position", "world_position", "world", "xyz", "point", "position_m", "world_xyz", "point_world", "world_point"):
                v = e.get(key)
                if is_num_list(v, 3):
                    xyz = v
                    break
                if isinstance(v, dict) and all(a in v for a in ("x", "y", "z")):
                    xyz = [v["x"], v["y"], v["z"]]
                    break
            if xyz is None and all(a in e for a in ("x", "y", "z")) and all(isinstance(e[a], (int, float)) for a in "xyz"):
                xyz = [e["x"], e["y"], e["z"]]
            if xyz is None:
                for _pp, kk, vv in walk(e):
                    if is_num_list(vv, 3) and isinstance(kk, str) and kk.lower() not in ("pixel", "uv", "camera_position"):
                        xyz = vv
                        break
            for key in ("depth_spread_m", "spread", "depth_spread"):
                if isinstance(e.get(key), (int, float)):
                    spread = float(e[key])
            if e.get("valid") is False or e.get("ok") is False:
                xyz = None
        if xyz is not None:
            try:
                xyz = [float(a) for a in xyz]
                if not all(np.isfinite(xyz)):
                    xyz = None
            except Exception:
                xyz = None
        out.append((xyz, spread))
    return out

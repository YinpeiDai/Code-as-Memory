"""Defensive parsing of MCP replies (format not testable offline)."""
import base64
import io
import json
import os

import numpy as np

try:
    from PIL import Image
except Exception:  # pragma: no cover
    Image = None


def content_blocks(reply):
    if isinstance(reply, dict):
        c = reply.get("content")
        if isinstance(c, list):
            return c
    if isinstance(reply, list):
        return reply
    return []


def text_jsons(reply):
    out = []
    for b in content_blocks(reply):
        if isinstance(b, dict) and b.get("type") == "text":
            try:
                out.append(json.loads(b.get("text", "")))
            except Exception:
                pass
    if isinstance(reply, dict) and isinstance(reply.get("structuredContent"), (dict, list)):
        out.append(reply["structuredContent"])
    return out


def walk(obj, path=()):
    """Yield (path, key, value) for every dict entry, recursively."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield path, str(k), v
            yield from walk(v, path + (str(k),))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from walk(v, path + (str(i),))


def find_bool(jsons, names):
    hit = None
    for j in jsons:
        for _, k, v in walk(j):
            if k.lower() in names and isinstance(v, bool):
                hit = bool(hit) or v
    return hit


def find_int(jsons, names):
    for j in jsons:
        for _, k, v in walk(j):
            if k.lower() in names and isinstance(v, int) and not isinstance(v, bool):
                return v
    return None


def _is_num_list(v, n):
    return isinstance(v, list) and len(v) == n and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v)


def find_state(jsons):
    """Return dict(pos, aa, fingers) or None."""
    for j in jsons:
        cands8 = []
        pos = aa = fing = None
        for path, k, v in walk(j):
            kl = k.lower()
            ctx = " ".join(path).lower() + " " + kl
            if _is_num_list(v, 8) and any(s in ctx for s in ("state", "proprio", "robot", "obs")):
                cands8.append(v)
            if _is_num_list(v, 3):
                if pos is None and any(s in kl for s in ("eef_pos", "ee_pos", "tcp_pos", "eef_position", "end_effector_pos")) or (pos is None and kl in ("pos", "position", "eef", "tcp") and "camera" not in ctx):
                    pos = v
                if aa is None and any(s in kl for s in ("axis", "aa", "rotvec", "orient", "rot")) and "camera" not in ctx and "calib" not in ctx:
                    aa = v
            if _is_num_list(v, 2) and fing is None and any(s in kl for s in ("finger", "gripper")):
                fing = v
        if cands8:
            v = cands8[0]
            return dict(pos=np.array(v[0:3], float), aa=np.array(v[3:6], float), fingers=np.array(v[6:8], float))
        if pos is not None:
            return dict(pos=np.array(pos, float), aa=None if aa is None else np.array(aa, float),
                        fingers=None if fing is None else np.array(fing, float))
    return None


def decode_images(reply):
    """List of (label, ndarray) for image blocks; label from nearby metadata if any."""
    imgs = []
    if Image is None:
        return imgs
    for b in content_blocks(reply):
        if not isinstance(b, dict):
            continue
        data = None
        if b.get("type") == "image" and isinstance(b.get("data"), str):
            data = b["data"]
        elif b.get("type") == "resource" and isinstance(b.get("resource"), dict) and isinstance(b["resource"].get("blob"), str):
            data = b["resource"]["blob"]
        if data is None:
            continue
        try:
            im = Image.open(io.BytesIO(base64.b64decode(data)))
            label = str(b.get("annotations") or b.get("name") or b.get("uri") or "")
            imgs.append((label, im))
        except Exception:
            pass
    # Fall back to saved image paths mentioned in the JSON.
    if not imgs:
        for j in text_jsons(reply):
            for _, k, v in walk(j):
                if isinstance(v, str) and v.lower().endswith(".png") and "rgb" in v.lower():
                    for base in ("/workspace", os.getcwd()):
                        p = v if os.path.isabs(v) else os.path.join(base, v)
                        if os.path.exists(p):
                            try:
                                imgs.append((v, Image.open(p)))
                            except Exception:
                                pass
                            break
    out = []
    for label, im in imgs:
        try:
            if im.mode in ("RGB", "RGBA", "P"):
                out.append((label, np.asarray(im.convert("RGB"))))
            else:
                out.append((label + " [nonrgb:%s]" % im.mode, None))
        except Exception:
            pass
    return out


TRANSFORMS = {
    "id": lambda a: a,
    "flipud": lambda a: a[::-1],
    "fliplr": lambda a: a[:, ::-1],
    "rot180": lambda a: a[::-1, ::-1],
}


def pick_agentview(images, agent_ref, wrist_ref):
    """Return (rgb_upright, transform_name, index, score) of the best agentview match, or None."""
    best = None
    ref = agent_ref.astype(np.float32)
    for i, (label, arr) in enumerate(images):
        if arr is None or arr.ndim != 3:
            continue
        a = arr
        if a.shape[:2] != ref.shape[:2]:
            try:
                a = np.asarray(Image.fromarray(a).resize((ref.shape[1], ref.shape[0])))
            except Exception:
                continue
        for name, fn in TRANSFORMS.items():
            t = fn(a).astype(np.float32)
            score = float(np.abs(t - ref).mean())
            wscore = float(np.abs(t - wrist_ref.astype(np.float32)).mean())
            if score < wscore and (best is None or score < best[3]):
                best = (np.ascontiguousarray(fn(a)), name, i, score, a.shape != arr.shape)
    return best


def extract_points(reply, n):
    """Parse pixel_to_position reply into an (n,3) array (nan where missing) or None."""
    for j in text_jsons(reply):
        # find the first list with n entries, each giving 3 numbers
        for _, k, v in list(walk(j)) + [((), "", j)]:
            if isinstance(v, list) and len(v) == n:
                pts = []
                for e in v:
                    p = _point_of(e)
                    pts.append(p if p is not None else [np.nan] * 3)
                P = np.array(pts, float)
                if np.isfinite(P).any():
                    return P
    return None


def _point_of(e):
    if _is_num_list(e, 3):
        return e
    if isinstance(e, dict):
        for key in ("position", "world", "point", "xyz", "world_position", "position_m", "world_point", "p"):
            if key in e and _is_num_list(e[key], 3):
                return e[key]
        if all(c in e for c in ("x", "y", "z")):
            try:
                return [float(e["x"]), float(e["y"]), float(e["z"])]
            except Exception:
                return None
        for _, k, v in walk(e):
            if _is_num_list(v, 3) and "pix" not in k.lower() and "uv" not in k.lower() and "cam" not in k.lower():
                return v
    return None

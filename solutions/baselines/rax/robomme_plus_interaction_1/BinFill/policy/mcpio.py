"""Format-agnostic parsing of RoboMME-Plus MCP replies (written blind: no sample reply seen).

Every function tolerates missing keys and returns None instead of raising.
"""
import base64
import io
import json
import os
import re

import numpy as np

try:
    from PIL import Image
except Exception:  # pragma: no cover
    Image = None

NUM = (int, float)


def is_num(x):
    return isinstance(x, NUM) and not isinstance(x, bool)


def is_numlist(x, n=None):
    return isinstance(x, (list, tuple)) and len(x) > 0 and (n is None or len(x) == n) and all(is_num(v) for v in x)


def walk(obj, path=()):
    """Yield (path_tuple_of_keys, value) for every node."""
    yield path, obj
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from walk(v, path + (str(k),))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            yield from walk(v, path + (i,))


def keyname(path):
    for p in reversed(path):
        if isinstance(p, str):
            return p.lower()
    return ""


def path_str(path):
    return "/".join(str(p) for p in path).lower()


def truncate(obj, maxlen=200, maxlist=24):
    """Copy of obj safe to log (long strings/lists shortened)."""
    if isinstance(obj, dict):
        return {k: truncate(v, maxlen, maxlist) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        if len(obj) > maxlist:
            return [truncate(v, maxlen, maxlist) for v in obj[:maxlist]] + [f"...({len(obj)} items)"]
        return [truncate(v, maxlen, maxlist) for v in obj]
    if isinstance(obj, str) and len(obj) > maxlen:
        return obj[:maxlen] + f"...({len(obj)} chars)"
    return obj


def decode_image_bytes(raw):
    """bytes -> numpy array (PNG/JPEG/NPY), or None."""
    if raw is None:
        return None
    if raw[:6] == b"\x93NUMPY":
        try:
            return np.load(io.BytesIO(raw), allow_pickle=False)
        except Exception:
            return None
    if raw[:2] == b"PK":
        try:
            z = np.load(io.BytesIO(raw), allow_pickle=False)
            return z[list(z.keys())[0]]
        except Exception:
            return None
    if Image is None:
        return None
    try:
        im = Image.open(io.BytesIO(raw))
        im.load()
        mode = im.mode
        if mode in ("RGBA", "P", "LA", "CMYK", "YCbCr"):
            if mode == "LA":
                im = im.convert("L")
            else:
                im = im.convert("RGB")
        arr = np.array(im)
        return arr
    except Exception:
        return None


def load_path(p):
    for cand in (p, os.path.join("/workspace", p)):
        try:
            if os.path.isfile(cand):
                with open(cand, "rb") as f:
                    return decode_image_bytes(f.read())
        except Exception:
            pass
    return None


class Reply:
    """Parsed MCP tool reply."""

    def __init__(self, raw):
        self.raw = raw
        self.meta = {}
        self.texts = []
        self.images = []  # list of dict(arr, mime, extra)
        content = raw.get("content", []) if isinstance(raw, dict) else []
        sc = raw.get("structuredContent") if isinstance(raw, dict) else None
        if isinstance(sc, dict):
            self.meta.update(sc)
        for b in content:
            try:
                t = b.get("type")
                if t == "text":
                    txt = b.get("text", "")
                    try:
                        j = json.loads(txt)
                        if isinstance(j, dict):
                            for k, v in j.items():
                                self.meta.setdefault(k, v)
                        else:
                            self.texts.append(txt)
                    except Exception:
                        self.texts.append(txt)
                elif t == "image":
                    raw_b = base64.b64decode(b.get("data", ""))
                    arr = decode_image_bytes(raw_b)
                    extra = {k: v for k, v in b.items() if k not in ("data",)}
                    self.images.append({"arr": arr, "mime": b.get("mimeType"), "extra": extra})
                elif t == "resource":
                    res = b.get("resource", {}) or {}
                    arr = None
                    if "blob" in res:
                        arr = decode_image_bytes(base64.b64decode(res["blob"]))
                    elif res.get("uri", "").startswith("file://"):
                        arr = load_path(res["uri"][7:])
                    extra = {k: v for k, v in res.items() if k not in ("blob", "text")}
                    if arr is not None:
                        self.images.append({"arr": arr, "mime": res.get("mimeType"), "extra": extra})
            except Exception:
                continue

    # ---------------- generic lookups ----------------
    def find_key(self, names, types=None):
        names = [n.lower() for n in names]
        for path, v in walk(self.meta):
            k = keyname(path)
            if path and isinstance(path[-1], str) and k in names:
                if types is None or isinstance(v, types):
                    return v
        return None

    def flag(self, name):
        v = self.find_key([name])
        if isinstance(v, bool):
            return v
        return None

    def instruction(self):
        for n in ("instruction", "task_instruction", "language_instruction", "lang", "goal", "prompt", "task_description"):
            v = self.find_key([n], str)
            if v and len(v) > 3:
                return v
        for path, v in walk(self.meta):
            if isinstance(v, str) and "instruction" in path_str(path) and len(v) > 3:
                return v
        for t in self.texts:
            if "cube" in t.lower() or "bin" in t.lower():
                return t
        return None

    def step_id(self):
        for n in ("step_id", "observation_step_id", "obs_step_id"):
            v = self.find_key([n])
            if is_num(v):
                return int(v)
        for path, v in walk(self.meta):
            if is_num(v) and "step_id" in keyname(path):
                return int(v)
        return None

    def state(self):
        """8-D state [x,y,z,rx,ry,rz,f1,f2] or None."""
        best = None
        for path, v in walk(self.meta):
            if is_numlist(v, 8):
                ps = path_str(path)
                if any(s in ps for s in ("state", "proprio", "robot", "agent")):
                    return [float(a) for a in v]
                if best is None and not any(s in ps for s in ("action", "limit", "layout", "calib", "intrin", "extrin")):
                    best = [float(a) for a in v]
        if best is not None:
            return best
        # composite dict form
        pos = rot = grip = None
        for path, v in walk(self.meta):
            k = keyname(path)
            ps = path_str(path)
            if "action" in ps or "calib" in ps or "camera" in ps:
                continue
            if is_numlist(v, 3) and pos is None and ("pos" in k or "xyz" in k or "translation" in k):
                pos = v
            elif is_numlist(v, 3) and rot is None and ("axis" in k or "rot" in k or "ori" in k or "angle" in k):
                rot = v
            elif is_numlist(v, 2) and grip is None and ("grip" in k or "finger" in k):
                grip = v
        if pos is not None and rot is not None:
            if grip is None:
                grip = [0.0, 0.0]
            return [float(a) for a in list(pos) + list(rot) + list(grip)]
        return None

    def remaining_steps(self):
        lim = self.find_key(["episode_limits", "limits"], dict)
        if isinstance(lim, dict):
            for k, v in lim.items():
                if "remain" in k.lower() and is_num(v):
                    return int(v)
            mx = None
            used = None
            for k, v in lim.items():
                kl = k.lower()
                if is_num(v) and ("max" in kl or "limit" in kl):
                    mx = v
                if is_num(v) and ("used" in kl or "elapsed" in kl or kl in ("steps", "step", "step_count")):
                    used = v
            if mx is not None and used is not None:
                return int(mx - used)
        for path, v in walk(self.meta):
            if is_num(v) and "remaining" in keyname(path) and "step" in path_str(path):
                return int(v)
        return None

    def ended(self):
        for n in ("episode_ended", "done", "terminated"):
            v = self.flag(n)
            if v:
                return True
        return False

    def task_complete(self):
        for n in ("task_complete", "success", "task_success"):
            v = self.flag(n)
            if v:
                return True
        return False

    # ---------------- images ----------------
    def camera_names_hint(self):
        """Ordered labels for image blocks if meta describes them."""
        n = len(self.images)
        labels = [None] * n
        # labels inside block extras (annotations, _meta, name)
        for i, im in enumerate(self.images):
            s = json.dumps(im["extra"], default=str).lower()
            cam = "wrist" if ("wrist" in s or "hand" in s) else ("front" if ("front" in s or "base" in s) else None)
            kind = "depth" if "depth" in s else ("rgb" if ("rgb" in s or "color" in s) else None)
            if cam or kind:
                labels[i] = (cam, kind)
        # a list of n dicts or strings in meta describing attachments
        for path, v in walk(self.meta):
            if isinstance(v, list) and len(v) == n and n > 0:
                ok = True
                cand = []
                for e in v:
                    s = json.dumps(e, default=str).lower()
                    cam = "wrist" if ("wrist" in s or "hand" in s) else ("front" if ("front" in s or "base" in s) else None)
                    kind = "depth" if "depth" in s else ("rgb" if ("rgb" in s or "color" in s or "image" in s) else None)
                    if cam is None:
                        ok = False
                        break
                    cand.append((cam, kind))
                if ok:
                    for i in range(n):
                        if labels[i] is None or labels[i][0] is None:
                            labels[i] = cand[i]
                    break
        return labels

    def rgb_images(self):
        """dict camera -> HxWx3 uint8"""
        out = {}
        labels = self.camera_names_hint()
        rgbs = []
        for i, im in enumerate(self.images):
            a = im["arr"]
            if a is None:
                continue
            if a.ndim == 3 and a.shape[2] >= 3 and a.dtype == np.uint8:
                lab = labels[i]
                if lab is not None and lab[1] == "depth":
                    continue
                rgbs.append((lab[0] if lab else None, a[..., :3]))
        default = ["front", "wrist"]
        used = set()
        for cam, a in rgbs:
            if cam and cam not in out:
                out[cam] = a
                used.add(cam)
        j = 0
        for cam, a in rgbs:
            if cam and out.get(cam) is a:
                continue
            while j < len(default) and default[j] in out:
                j += 1
            if j < len(default):
                out[default[j]] = a
                j += 1
        return out

    def depth_candidates(self):
        """List of (camera_hint_or_None, HxW float array) for everything that could be depth."""
        cands = []
        labels = self.camera_names_hint()
        for i, im in enumerate(self.images):
            a = im["arr"]
            if a is None:
                continue
            lab = labels[i]
            if a.ndim == 3 and a.shape[2] == 1:
                a = a[..., 0]
            if a.ndim == 2:
                cands.append((lab[0] if lab else None, a.astype(np.float64)))
            elif a.ndim == 3 and lab is not None and lab[1] == "depth":
                cands.append((lab[0], a[..., 0].astype(np.float64)))
        # depth in meta
        for path, v in walk(self.meta):
            ps = path_str(path)
            if "depth" not in ps:
                continue
            cam = "wrist" if "wrist" in ps or "hand" in ps else ("front" if "front" in ps or "base" in ps else None)
            arr = None
            try:
                if isinstance(v, str) and len(v) < 500 and re.search(r"\.(npy|npz|png|tif|tiff)$", v.lower()):
                    arr = load_path(v)
                elif isinstance(v, str) and len(v) > 1000:
                    arr = decode_image_bytes(base64.b64decode(v))
                elif isinstance(v, dict):
                    data = v.get("data") or v.get("b64") or v.get("base64")
                    if isinstance(data, str):
                        raw = base64.b64decode(data)
                        arr = decode_image_bytes(raw)
                        if arr is None and "shape" in v:
                            dt = np.dtype(v.get("dtype", "float32"))
                            arr = np.frombuffer(raw, dtype=dt).reshape(v["shape"])
                    for pk in ("path", "file", "uri"):
                        if arr is None and isinstance(v.get(pk), str):
                            pth = v[pk][7:] if v[pk].startswith("file://") else v[pk]
                            arr = load_path(pth)
                elif isinstance(v, list) and len(v) > 8 and isinstance(v[0], list):
                    arr = np.array(v, dtype=np.float64)
            except Exception:
                arr = None
            if arr is not None:
                arr = np.asarray(arr)
                if arr.ndim == 3 and arr.shape[2] == 1:
                    arr = arr[..., 0]
                if arr.ndim == 2 and arr.shape[0] >= 16 and arr.shape[1] >= 16:
                    cands.append((cam, arr.astype(np.float64)))
        return cands


def parse_points(reply, n):
    """Parse plus_pixel_to_position reply into list of n entries (xyz np.array or None)."""
    r = Reply(reply)
    lists = []
    for path, v in walk(r.meta):
        if isinstance(v, list) and len(v) == n and n > 0:
            lists.append((path, v))
    # prefer lists whose elements are dicts or 3-lists
    for path, v in lists:
        out = []
        good = 0
        for e in v:
            p = _point_of(e)
            out.append(p)
            if p is not None:
                good += 1
        if good > 0:
            return out
    # maybe a single point
    return [None] * n


def _point_of(e):
    if is_numlist(e, 3):
        return np.array(e, dtype=np.float64)
    if isinstance(e, dict):
        if e.get("valid") is False or e.get("ok") is False:
            return None
        pri = None
        sec = None
        for path, v in walk(e):
            k = keyname(path)
            if is_numlist(v, 3):
                if any(s in k for s in ("world", "position", "xyz", "point", "pos")) and "pixel" not in k and "camera_pos" not in k:
                    pri = pri if pri is not None else v
                elif sec is None:
                    sec = v
        if pri is None and all(k in e for k in ("x", "y", "z")) and all(is_num(e[k]) for k in ("x", "y", "z")):
            pri = [e["x"], e["y"], e["z"]]
        p = pri if pri is not None else sec
        if p is not None:
            return np.array(p, dtype=np.float64)
    return None

"""Generic, defensive parsing of MCP robot replies (format not known in advance)."""
import base64, io, json, os, re, glob
import numpy as np

try:
    from PIL import Image
except Exception:  # pragma: no cover
    Image = None

WS = "/workspace"


def _jload(t):
    try:
        return json.loads(t)
    except Exception:
        return None


def walk(o, path=()):
    """Yield (path, value) for every node of a JSON-like structure."""
    yield path, o
    if isinstance(o, dict):
        for k, v in o.items():
            yield from walk(v, path + (str(k),))
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from walk(v, path + (i,))


def find_key(o, names, types=None):
    """First value whose key (lowercase) is in names."""
    names = [n.lower() for n in names]
    for p, v in walk(o):
        if p and isinstance(p[-1], str) and p[-1].lower() in names:
            if types is None or isinstance(v, types):
                return v
    return None


def decode_image_bytes(raw):
    if Image is None:
        return None
    try:
        im = Image.open(io.BytesIO(raw))
        im.load()
        return im
    except Exception:
        pass
    try:
        arr = np.load(io.BytesIO(raw), allow_pickle=False)
        return arr
    except Exception:
        return None


def im_to_array(im):
    if isinstance(im, np.ndarray):
        return im
    mode = im.mode
    if mode in ("I;16", "I;16B", "I;16L", "I", "F", "L", "LA", "P"):
        if mode == "P":
            im = im.convert("RGB")
            return np.asarray(im)
        if mode == "LA":
            return np.asarray(im)[..., 0]
        return np.asarray(im)
    if mode == "RGBA":
        return np.asarray(im.convert("RGB"))
    if mode == "RGB":
        return np.asarray(im)
    try:
        return np.asarray(im.convert("RGB"))
    except Exception:
        return None


def load_path(s):
    """Load an image / npy from a path string (relative to /workspace or absolute)."""
    cands = [s] if os.path.isabs(s) else [os.path.join(WS, s), s]
    for c in cands:
        try:
            if os.path.isfile(c):
                if c.endswith(".npy"):
                    return np.load(c, allow_pickle=False)
                if c.endswith(".npz"):
                    z = np.load(c, allow_pickle=False)
                    return z[list(z.keys())[0]]
                with open(c, "rb") as f:
                    im = decode_image_bytes(f.read())
                if im is not None:
                    return im_to_array(im)
        except Exception:
            pass
    return None


class Obs:
    def __init__(self):
        self.meta = {}
        self.texts = []
        self.rgb = {}      # camera -> HxWx3 uint8
        self.depth = {}    # camera -> list of (name, HxW array)
        self.calib = {}
        self.state = None
        self.step_id = None
        self.ended = False
        self.complete = False
        self.instruction = None
        self.remaining = None
        self.raw_images = []  # (label, array)
        self.cands = []
        self.n_images = 0

    @property
    def ee_pos(self):
        if self.state is None or len(self.state) < 3:
            return None
        return np.asarray(self.state[:3], float)

    @property
    def ee_rotvec(self):
        if self.state is None or len(self.state) < 6:
            return None
        return np.asarray(self.state[3:6], float)

    @property
    def fingers(self):
        if self.state is None or len(self.state) < 8:
            return None
        return np.asarray(self.state[6:8], float)


STATE_KEYS = ["state", "proprio", "proprioception", "robot_state", "agent_state", "proprioceptive_state", "obs_state"]


def _as_floats(v):
    try:
        a = np.asarray(v, float).ravel()
        if a.size >= 3 and np.all(np.isfinite(a)):
            return a
    except Exception:
        pass
    return None


def extract_state(meta):
    # direct vectors
    for p, v in walk(meta):
        if p and isinstance(p[-1], str) and p[-1].lower() in STATE_KEYS:
            if isinstance(v, list):
                a = _as_floats(v)
                if a is not None and a.size >= 8:
                    return a[:8]
            if isinstance(v, dict):
                # dict with named parts
                pos = find_key(v, ["ee_pos", "eef_pos", "position", "pos", "tcp_pos", "end_effector_position", "xyz"])
                rot = find_key(v, ["ee_axis_angle", "axis_angle", "rotvec", "orientation", "eef_axis_angle", "rot", "end_effector_axis_angle"])
                grip = find_key(v, ["gripper", "fingers", "gripper_qpos", "finger_positions", "gripper_finger_positions", "finger"])
                vec = find_key(v, ["values", "vector", "data", "flat"])
                if vec is not None:
                    a = _as_floats(vec)
                    if a is not None and a.size >= 8:
                        return a[:8]
                if pos is not None:
                    pa = _as_floats(pos)
                    ra = _as_floats(rot) if rot is not None else None
                    ga = None
                    if grip is not None:
                        try:
                            ga = np.asarray(grip, float).ravel()
                        except Exception:
                            ga = None
                    if pa is not None:
                        out = list(pa[:3]) + (list(ra[:3]) if ra is not None else [0, 0, 0])
                        if ga is not None and ga.size >= 2:
                            out += list(ga[:2])
                        elif ga is not None and ga.size == 1:
                            out += [ga[0] / 2, ga[0] / 2]
                        else:
                            out += [0.0, 0.0]
                        return np.asarray(out, float)
                # dict values that are a list of 8 numbers
                for kk, vv in v.items():
                    a = _as_floats(vv) if isinstance(vv, list) else None
                    if a is not None and a.size == 8:
                        return a
    # fallback: any list of exactly 8 floats
    for p, v in walk(meta):
        if isinstance(v, list) and len(v) == 8 and all(isinstance(x, (int, float)) for x in v):
            return np.asarray(v, float)
    return None


def extract_step_id(meta):
    for names in (["step_id", "observation_step_id", "obs_step_id"], ["step", "step_index"]):
        v = find_key(meta, names, (int,))
        if v is not None and not isinstance(v, bool):
            return v
    return None


def extract_bool(meta, names):
    for p, v in walk(meta):
        if p and isinstance(p[-1], str) and p[-1].lower() in names and isinstance(v, bool):
            if v:
                return True
    return False


def extract_remaining(meta):
    lim = find_key(meta, ["episode_limits", "limits"])
    src = lim if lim is not None else meta
    for p, v in walk(src):
        if p and isinstance(p[-1], str) and "remain" in p[-1].lower() and "step" in "/".join(map(str, p)).lower():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                return int(v)
    if isinstance(lim, dict):
        mx = None; used = None
        for k, v in lim.items():
            kl = k.lower()
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                if "max" in kl or "limit" in kl or "budget" in kl:
                    mx = v
                if "used" in kl or "taken" in kl or "elapsed" in kl or kl in ("steps", "step"):
                    used = v
        if mx is not None and used is not None:
            return int(mx - used)
    return None


def extract_instruction(meta):
    for names in (["instruction", "language_instruction", "task_instruction", "goal", "task_description", "prompt"],):
        for p, v in walk(meta):
            if p and isinstance(p[-1], str) and p[-1].lower() in names and isinstance(v, str) and len(v) > 5:
                return v
    return None


def _label_camera(label, default):
    l = (label or "").lower()
    if "wrist" in l or "hand" in l:
        return "wrist"
    if "front" in l or "base" in l or "third" in l:
        return "front"
    return default


def parse_reply(reply):
    o = Obs()
    if reply is None:
        return o
    blocks = reply.get("content", []) if isinstance(reply, dict) else []
    sc = reply.get("structuredContent") if isinstance(reply, dict) else None
    last_label = ""
    img_list = []
    for b in blocks:
        t = b.get("type")
        if t == "text":
            txt = b.get("text", "")
            j = _jload(txt)
            if isinstance(j, dict) and not o.meta:
                o.meta = j
            elif isinstance(j, dict):
                o.meta.setdefault("_extra", []).append(j)
            else:
                o.texts.append(txt)
            last_label = txt if len(txt) < 300 else ""
        elif t == "image":
            data = b.get("data")
            try:
                raw = base64.b64decode(data)
            except Exception:
                continue
            im = decode_image_bytes(raw)
            if im is None:
                continue
            mode = getattr(im, "mode", "array")
            arr = im_to_array(im)
            ann = b.get("annotations") or {}
            lab = " ".join([str(last_label), json.dumps(b.get("_meta", {})), json.dumps(ann), str(b.get("name", ""))])
            img_list.append((lab, mode, arr))
            last_label = ""
        elif t == "resource":
            res = b.get("resource", {})
            uri = str(res.get("uri", ""))
            if "blob" in res:
                try:
                    im = decode_image_bytes(base64.b64decode(res["blob"]))
                    if im is not None:
                        img_list.append((uri + " " + str(res.get("mimeType", "")), getattr(im, "mode", "array"), im_to_array(im)))
                except Exception:
                    pass
    if isinstance(sc, dict) and not o.meta:
        o.meta = sc
    meta = o.meta
    # describe images from meta if it has an ordered list of attachments
    descs = None
    for p, v in walk(meta):
        if isinstance(v, list) and len(v) == len(img_list) and len(v) > 0 and all(isinstance(x, dict) for x in v):
            descs = v
            break
    rgb_order = []
    depth_order = []
    for i, (lab, mode, arr) in enumerate(img_list):
        if arr is None:
            continue
        if descs is not None:
            lab = lab + " " + json.dumps(descs[i])
        o.raw_images.append((lab, arr))
        is_depth = ("depth" in lab.lower()) or (arr.ndim == 2) or (mode in ("I;16", "I", "F", "L", "I;16B", "I;16L"))
        if arr.ndim == 3 and arr.shape[-1] == 3 and "depth" not in lab.lower():
            is_depth = False
        if is_depth:
            depth_order.append((lab, arr))
        else:
            rgb_order.append((lab, arr))
    defaults = ["front", "wrist"]
    for k, (lab, arr) in enumerate(rgb_order):
        cam = _label_camera(lab, defaults[k] if k < 2 else "extra%d" % k)
        if cam in o.rgb:
            cam = "wrist" if cam == "front" and "wrist" not in o.rgb else cam + "_%d" % k
        o.rgb[cam] = arr
    for k, (lab, arr) in enumerate(depth_order):
        cam = _label_camera(lab, defaults[k] if k < 2 else "extra%d" % k)
        o.depth.setdefault(cam, []).append(("img%d" % k, arr))
    # depth / images referenced inside meta
    try:
        for p, v in walk(meta):
            if isinstance(v, str) and len(v) < 400 and re.search(r"\.(npy|npz|png|tif|tiff|exr)$", v):
                ps = "/".join(map(str, p)).lower() + " " + v.lower()
                if "depth" in ps:
                    arr = load_path(v)
                    if arr is not None:
                        cam = _label_camera(ps, "front")
                        o.depth.setdefault(cam, []).append(("path:" + v, arr))
                elif ("rgb" in ps or "color" in ps or "image" in ps) and not o.rgb.get(_label_camera(ps, "front")) is not None:
                    arr = load_path(v)
                    if arr is not None and arr.ndim == 3:
                        o.rgb.setdefault(_label_camera(ps, "front"), arr[..., :3])
            elif isinstance(v, list) and p and "depth" in "/".join(map(str, p)).lower():
                if len(v) >= 16 and isinstance(v[0], list) and len(v[0]) >= 16:
                    try:
                        arr = np.asarray(v, float)
                        if arr.ndim == 2:
                            cam = _label_camera("/".join(map(str, p)), "front")
                            o.depth.setdefault(cam, []).append(("list", arr))
                    except Exception:
                        pass
            elif isinstance(v, str) and len(v) > 1000 and p and "depth" in "/".join(map(str, p)).lower():
                try:
                    im = decode_image_bytes(base64.b64decode(v))
                    if im is not None:
                        cam = _label_camera("/".join(map(str, p)), "front")
                        o.depth.setdefault(cam, []).append(("b64", im_to_array(im)))
                except Exception:
                    pass
    except Exception:
        pass
    # every decoded image is a candidate source for front depth (labels may be missing or misleading)
    cands = []
    for cam in ["front", "wrist"] + [k for k in o.depth if k not in ("front", "wrist")]:
        for k, (nm, arr) in enumerate(o.depth.get(cam, [])):
            cands.append(("depth:%s:%d" % (cam, k), arr))
    for cam, arr in o.rgb.items():
        if cam != "front":
            cands.append(("rgb:%s" % cam, arr))
    o.cands = cands
    o.n_images = len(img_list)
    o.calib = find_key(meta, ["calibration", "calib", "cameras", "camera_params", "camera"]) or {}
    o.state = extract_state(meta)
    o.step_id = extract_step_id(meta)
    o.ended = extract_bool(meta, ["episode_ended", "ended", "done", "terminated", "truncated"])
    o.complete = extract_bool(meta, ["task_complete", "success", "task_success"])
    o.instruction = extract_instruction(meta)
    o.remaining = extract_remaining(meta)
    return o


def describe(reply, maxlen=3000):
    """Compact structural description of a reply for logs."""
    out = []
    try:
        for b in reply.get("content", []):
            t = b.get("type")
            if t == "text":
                out.append("TEXT:" + b.get("text", "")[:maxlen])
            elif t == "image":
                out.append("IMAGE mime=%s len=%d keys=%s" % (b.get("mimeType"), len(b.get("data", "")), list(b.keys())))
            else:
                out.append("BLOCK %s keys=%s" % (t, list(b.keys())))
        if reply.get("structuredContent"):
            out.append("STRUCT:" + json.dumps(reply["structuredContent"])[:maxlen])
    except Exception as e:
        out.append("describe-error %r" % e)
    return "\n".join(out)


def parse_points(reply, n):
    """Parse plus_pixel_to_position reply -> list of xyz (or None) of length n."""
    meta = {}
    for b in reply.get("content", []):
        if b.get("type") == "text":
            j = _jload(b.get("text", ""))
            if isinstance(j, (dict, list)):
                meta = j
                break
    if not meta and reply.get("structuredContent"):
        meta = reply["structuredContent"]
    best = None; bestc = -1
    for p, v in walk(meta):
        if isinstance(v, list) and len(v) == n and not all(isinstance(x, (int, float)) for x in v):
            pts = [_point_of(item) for item in v]
            c = sum(q is not None for q in pts)
            if c > bestc:
                best, bestc = pts, c
    if best is None:
        return [None] * n, meta
    return best, meta


def _point_of(item):
    if item is None:
        return None
    if isinstance(item, list):
        a = _as_floats(item)
        return a[:3] if a is not None else None
    if isinstance(item, dict):
        for k in ["world", "position", "world_position", "xyz", "point", "world_point", "position_world", "p", "pos", "world_xyz"]:
            if k in item and item[k] is not None:
                v = item[k]
                if isinstance(v, dict):
                    if all(c in v for c in "xyz"):
                        try:
                            return np.array([float(v["x"]), float(v["y"]), float(v["z"])])
                        except Exception:
                            return None
                    r = _point_of(v)
                    if r is not None:
                        return r
                else:
                    a = _as_floats(v)
                    if a is not None:
                        return a[:3]
        if all(c in item for c in "xyz"):
            try:
                return np.array([float(item["x"]), float(item["y"]), float(item["z"])])
            except Exception:
                return None
        # any 3-float list value not named u/v/pixel
        for k, v in item.items():
            if isinstance(v, list) and len(v) == 3 and "pix" not in k.lower() and "uv" not in k.lower() and "cam" not in k.lower():
                a = _as_floats(v)
                if a is not None:
                    return a
    return None


def point_depth(item):
    if isinstance(item, dict):
        for k in ["depth", "depth_m", "z_cam", "depth_value"]:
            if k in item and isinstance(item[k], (int, float)):
                return float(item[k])
    return None

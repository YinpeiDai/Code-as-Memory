"""Defensive MCP I/O helpers: call tools, decode images, find state in unknown JSON.

Nothing here may raise into the controller's main loop without being caught by the caller.
"""
import base64
import io
import json
import math
import os
import re
import time

import numpy as np

try:
    from PIL import Image
except Exception:  # pragma: no cover
    Image = None

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = "/workspace/output"
_LOG = None
_T0 = time.time()

HOME_XYZ = np.array([-0.0605, 0.0, 0.5211])


def log(*args):
    global _LOG
    msg = "[%7.1fs] " % (time.time() - _T0) + " ".join(str(a) for a in args)
    try:
        print(msg, flush=True)
    except Exception:
        pass
    try:
        if _LOG is None:
            os.makedirs(OUT_DIR, exist_ok=True)
            _LOG = open(os.path.join(OUT_DIR, "controller_log.txt"), "a")
        _LOG.write(msg + "\n")
        _LOG.flush()
    except Exception:
        pass


def dump_json(name, obj, limit=200000):
    try:
        os.makedirs(OUT_DIR, exist_ok=True)
        s = json.dumps(obj, default=str)
        with open(os.path.join(OUT_DIR, name), "w") as fh:
            fh.write(s[:limit])
    except Exception as exc:
        log("dump_json failed", name, exc)


# ----------------------------------------------------------------- reply parsing

def split_reply(reply):
    """Return (meta_dict, list_of_image_blocks, list_of_texts)."""
    meta = {}
    images = []
    texts = []
    if reply is None:
        return meta, images, texts
    content = reply.get("content", []) if isinstance(reply, dict) else []
    for b in content:
        if not isinstance(b, dict):
            continue
        if b.get("type") == "text":
            t = b.get("text", "")
            texts.append(t)
            try:
                j = json.loads(t)
                if isinstance(j, dict):
                    if not meta:
                        meta = j
                    else:
                        meta.setdefault("_extra", []).append(j)
            except Exception:
                pass
        elif b.get("type") == "image":
            images.append(b)
        elif b.get("type") == "resource":
            r = b.get("resource", {})
            if isinstance(r, dict) and r.get("blob"):
                images.append({"type": "image", "data": r.get("blob"), "mimeType": r.get("mimeType", ""),
                               "_uri": r.get("uri", "")})
    sc = reply.get("structuredContent") if isinstance(reply, dict) else None
    if isinstance(sc, dict):
        if not meta:
            meta = sc
        else:
            meta.setdefault("_structured", sc)
    return meta, images, texts


def decode_image(block):
    """Decode an MCP image block to a numpy array (H,W,3 uint8 or H,W numeric)."""
    data = block.get("data")
    if not data or Image is None:
        return None
    try:
        raw = base64.b64decode(data)
        im = Image.open(io.BytesIO(raw))
        im.load()
        if im.mode in ("RGB",):
            return np.asarray(im, dtype=np.uint8)
        if im.mode == "RGBA":
            return np.asarray(im.convert("RGB"), dtype=np.uint8)
        if im.mode == "P":
            return np.asarray(im.convert("RGB"), dtype=np.uint8)
        return np.asarray(im)
    except Exception as exc:
        log("decode_image failed", exc)
        return None


_FRONT_REF = None


def _front_ref():
    global _FRONT_REF
    if _FRONT_REF is None:
        try:
            _FRONT_REF = np.load(os.path.join(HERE, "front_ref_rows.npy")).astype(np.int32)
        except Exception:
            _FRONT_REF = False
    return _FRONT_REF


def front_score(img):
    """Mean abs diff of the always-empty bottom rows vs the stored front reference (lower = front)."""
    ref = _front_ref()
    if ref is False or img is None or img.ndim != 3 or img.shape[:2] != (256, 256):
        return 1e9, None
    best = (1e9, None)
    for name, im in (("id", img), ("flipud", img[::-1]), ("fliplr", img[:, ::-1]), ("rot180", img[::-1, ::-1])):
        d = float(np.abs(im[232:256].astype(np.int32) - ref).mean())
        if d < best[0]:
            best = (d, name)
    return best


def apply_flip(img, name):
    if name == "flipud":
        return img[::-1].copy()
    if name == "fliplr":
        return img[:, ::-1].copy()
    if name == "rot180":
        return img[::-1, ::-1].copy()
    return img


def walk(obj, path=()):
    """Yield (path_tuple, value) for every node."""
    yield path, obj
    if isinstance(obj, dict):
        for k, v in obj.items():
            for x in walk(v, path + (str(k),)):
                yield x
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            for x in walk(v, path + (i,)):
                yield x


def get_path(obj, path):
    try:
        for p in path:
            obj = obj[p]
        return obj
    except Exception:
        return None


def is_num_list(v, n=None):
    if not isinstance(v, list) or not v:
        return False
    if not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
        return False
    return n is None or len(v) == n


def find_key(meta, names, kind=None):
    """First value whose last key (lowercased) is in names."""
    for path, v in walk(meta):
        if path and isinstance(path[-1], str) and path[-1].lower() in names:
            if kind is None or isinstance(v, kind):
                return v
    return None


def find_instruction(meta, texts=()):
    for path, v in walk(meta):
        if isinstance(v, str) and "cube" in v.lower() and "bin" in v.lower() and len(v) < 400:
            return v
    for t in texts:
        m = re.search(r"(put [^\"\n]*?button to stop)", t, re.I)
        if m:
            return m.group(1)
    return None


def find_step_id(meta):
    for key in ("step_id", "observation_step_id", "obs_step_id"):
        v = find_key(meta, {key})
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return int(v)
    return None


def find_bool(meta, names):
    v = find_key(meta, names)
    if isinstance(v, bool):
        return v
    return None


# ----------------------------------------------------------------- state extraction

def quat_wxyz_to_R(q):
    w, x, y, z = q
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def rpy_to_R(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return Rz @ Ry @ Rx


def rotvec_to_R(v):
    v = np.asarray(v, float)
    th = np.linalg.norm(v)
    if th < 1e-9:
        return np.eye(3)
    k = v / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * Kx + (1 - math.cos(th)) * Kx @ Kx


def R_to_rotvec(R):
    c = (np.trace(R) - 1) / 2.0
    c = max(-1.0, min(1.0, c))
    th = math.acos(c)
    if th < 1e-6:
        return np.zeros(3)
    if th > math.pi - 1e-3:
        # near pi: axis from the diagonal
        A = (R + np.eye(3)) / 2.0
        k = np.sqrt(np.clip(np.diag(A), 0, None))
        i = int(np.argmax(k))
        if k[i] < 1e-9:
            return np.zeros(3)
        axis = A[:, i] / k[i]
        axis = axis / np.linalg.norm(axis)
        return axis * th
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * math.sin(th))
    return v * th


def _rot_from_tail(tail, hint=""):
    """Interpret the orientation numbers that follow a position."""
    hint = hint.lower()
    if len(tail) >= 4:
        q = tail[:4]
        nq = math.sqrt(sum(x * x for x in q))
        if abs(nq - 1.0) < 0.02:
            if "xyzw" in hint:
                return quat_wxyz_to_R([q[3], q[0], q[1], q[2]]), "quat_xyzw"
            return quat_wxyz_to_R(q), "quat_wxyz"
    if len(tail) >= 3:
        r = tail[:3]
        if "rotvec" in hint or "axis" in hint:
            return rotvec_to_R(r), "rotvec"
        # rpy for a downward gripper has |roll| ~ pi
        return rpy_to_R(*r), "rpy"
    return None, None


def R_from(tail, kind):
    if kind == "quat_wxyz":
        return quat_wxyz_to_R(tail[:4])
    if kind == "quat_xyzw":
        return quat_wxyz_to_R([tail[3], tail[0], tail[1], tail[2]])
    if kind == "rotvec":
        return rotvec_to_R(tail[:3])
    return rpy_to_R(*tail[:3])


def alt_kinds(kind):
    if kind in ("quat_wxyz", "quat_xyzw"):
        return ["quat_wxyz", "quat_xyzw"]
    return ["rpy", "rotvec"]


class StateReader:
    """Locates TCP position / orientation / gripper opening in observation metadata.

    The first observation is used to calibrate: the robot starts at its home pose
    (tcp ~ (-0.06, 0, 0.52), gripper open), which identifies the right fields.
    """

    def __init__(self):
        self.pos_path = None   # path to list, index offset of xyz
        self.pos_idx = 0
        self.rot_kind = None
        self.rot_path = None
        self.rot_idx = None
        self.grip_path = None
        self.grip_idx = None
        self.grip_scale = None   # multiply raw -> per-finger opening metres
        self.offset = np.zeros(3)
        self.layout = None
        self.ok = False
        self.M = np.eye(2)      # measured_xy = M @ world_xy (after offset)
        self.rot_alt = None     # candidate alternative orientation interpretation

    # -- layouts reported by plus_status
    def set_layout(self, status_meta):
        try:
            sl = status_meta.get("state_layout") if isinstance(status_meta, dict) else None
            if sl is not None and "axis_angle" in json.dumps(sl):
                self.force_rot = "rotvec"
                log("state layout says axis-angle")
        except Exception:
            pass
        try:
            for path, v in walk(status_meta):
                if isinstance(v, list) and v and all(isinstance(x, str) for x in v):
                    key = " ".join(str(p) for p in path).lower()
                    if "state" in key:
                        self.layout = v
                        log("state layout", path, v)
                        return
        except Exception as exc:
            log("set_layout failed", exc)

    def calibrate(self, meta):
        st = meta.get("state") if isinstance(meta, dict) else None
        if getattr(self, "force_rot", None) and is_num_list(st) and len(st) == 8:
            # documented layout: [x y z, axis-angle(3), finger1 finger2]
            self.pos_path, self.pos_idx = ("state",), 0
            self.offset = np.zeros(3)
            self.rot_path, self.rot_idx, self.rot_kind = ("state",), 3, "rotvec"
            self.grip_path, self.grip_idx, self.grip_scale = ("state",), 6, 1.0
            self.ok = True
            log("StateReader: documented 8-D state layout", st)
            return True
        cands = []
        for path, v in walk(meta):
            if is_num_list(v) and 3 <= len(v) <= 64:
                key = "/".join(str(p) for p in path).lower()
                for i in range(0, len(v) - 2):
                    p = np.array(v[i:i + 3], float)
                    dz = abs(p[2] - HOME_XYZ[2]); dy = abs(p[1] - HOME_XYZ[1])
                    if dz < 0.06 and dy < 0.03:
                        score = abs(p[0] - HOME_XYZ[0]) + dz + dy
                        bonus = 0.0
                        if any(s in key for s in ("tcp", "eef", "ee_", "ee/", "end_effector", "pose", "position")):
                            bonus -= 0.5
                        if "joint" in key or "qpos" in key:
                            bonus += 1.0
                        if "target" in key or "action" in key or "goal" in key:
                            bonus += 0.6
                        cands.append((score + bonus, path, i, v))
        if not cands:
            # fallback: a named pose field with a plausible height
            for path, v in walk(meta):
                key = "/".join(str(p) for p in path).lower()
                if is_num_list(v) and 3 <= len(v) <= 16 and any(s in key for s in ("tcp", "eef", "ee_pose", "end_effector")) \
                        and not any(s in key for s in ("target", "action", "goal")) and 0.0 < v[2] < 0.9:
                    cands.append((1.0, path, 0, v))
                    break
        if not cands:
            log("StateReader: no tcp candidate found")
            return False
        cands.sort(key=lambda c: c[0])
        _, path, i, v = cands[0]
        self.pos_path, self.pos_idx = path, i
        p = np.array(v[i:i + 3], float)
        off = p - HOME_XYZ
        # allow a pure x/y base offset (e.g. pose reported in robot base frame)
        self.offset = np.array([off[0] if abs(off[0]) > 0.05 else 0.0, 0.0, 0.0])
        key = "/".join(str(x) for x in path)
        log("StateReader: tcp at", key, "idx", i, "value", v[:12], "offset", self.offset)
        # orientation: numbers after the position in the same list, else a sibling key
        tail = v[i + 3:i + 7]
        R, kind = _rot_from_tail(tail, key)
        if R is not None and abs(R[2, 2] + 1) < 0.15:
            self.rot_path, self.rot_idx, self.rot_kind = path, i + 3, kind
        else:
            for p2, v2 in walk(meta):
                if p2 == path or not is_num_list(v2):
                    continue
                k2 = "/".join(str(x) for x in p2).lower()
                if not any(s in k2 for s in ("quat", "rot", "orient", "rpy", "euler")):
                    continue
                if "target" in k2 or "action" in k2:
                    continue
                R, kind = _rot_from_tail(v2, k2)
                if R is not None and abs(R[2, 2] + 1) < 0.15:
                    self.rot_path, self.rot_idx, self.rot_kind = p2, 0, kind
                    break
        if getattr(self, "force_rot", None) and self.rot_kind in ("rpy", "rotvec"):
            self.rot_kind = self.force_rot
        log("StateReader: rotation", self.rot_path, self.rot_idx, self.rot_kind)
        # gripper opening
        self._find_gripper(meta, path, i)
        self.ok = True
        return True

    def _find_gripper(self, meta, pos_path, pos_i):
        best = None
        for path, v in walk(meta):
            key = "/".join(str(x) for x in path).lower()
            if "target" in key or "action" in key:
                continue
            named = any(s in key for s in ("grip", "finger"))
            if isinstance(v, (int, float)) and not isinstance(v, bool) and named:
                cand = (0, path, None, float(v))
            elif is_num_list(v) and named and len(v) <= 4:
                cand = (0, path, 0, float(v[0]))
            else:
                continue
            val = cand[3]
            if best is None:
                best = cand
        if best is None:
            # unnamed: value after the pose in the same list (e.g. [x y z qw qx qy qz g])
            v = get_path(meta, pos_path)
            if is_num_list(v):
                j = pos_i + 3 + (4 if self.rot_kind and self.rot_kind.startswith("quat") else 3)
                if j < len(v):
                    best = (1, pos_path, j, float(v[j]))
        if best is None:
            log("StateReader: no gripper field")
            return
        _, path, idx, val = best
        self.grip_path, self.grip_idx = path, idx
        # initial gripper is open: per-finger 0.04, width 0.08, or normalised 1.0
        if 0.03 <= val <= 0.05:
            self.grip_scale = 1.0
        elif 0.06 <= val <= 0.1:
            self.grip_scale = 0.5
        elif 0.5 <= val <= 1.5:
            self.grip_scale = 0.04 / val
        else:
            self.grip_scale = None  # unknown semantics (e.g. -1/+1 command echo)
        log("StateReader: gripper at", path, idx, "value", val, "scale", self.grip_scale)

    def read(self, meta):
        """Return dict(pos, R, yaw, finger) with None for unknown parts."""
        out = dict(pos=None, R=None, yaw=None, finger=None)
        if not meta:
            return out
        try:
            v = get_path(meta, self.pos_path) if self.pos_path is not None else None
            if is_num_list(v) and len(v) >= self.pos_idx + 3:
                p = np.array(v[self.pos_idx:self.pos_idx + 3], float) - self.offset
                p[:2] = np.linalg.solve(self.M, p[:2])
                out["pos"] = p
        except Exception:
            pass
        try:
            if self.rot_path is not None:
                v = get_path(meta, self.rot_path)
                if is_num_list(v):
                    tail = v[self.rot_idx:self.rot_idx + 4]
                    out["rot_raw"] = list(tail)
                    R = R_from(tail, self.rot_kind)
                    out["R"] = R
                    out["yaw"] = math.atan2(R[1, 0], R[0, 0])
        except Exception:
            pass
        try:
            if self.grip_path is not None and self.grip_scale is not None:
                v = get_path(meta, self.grip_path)
                if self.grip_idx is not None and isinstance(v, list):
                    v = v[self.grip_idx]
                if isinstance(v, (int, float)):
                    out["finger"] = float(v) * self.grip_scale
        except Exception:
            pass
        return out

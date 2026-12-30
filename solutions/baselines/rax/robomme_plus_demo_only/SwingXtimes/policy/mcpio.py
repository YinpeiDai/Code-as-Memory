"""Defensive MCP reply parsing for RoboMME tools (observation format not known in advance)."""
import base64
import io
import json
import math
import re
import struct
import zlib

import numpy as np

# ---------------------------------------------------------------- constants (from demonstrations)
HOME_TCP = np.array([-0.0605, 0.0, 0.5211])
ROBOT_BASE = np.array([-0.615, 0.0, 0.0])
HOME_WRIST_CAM_CENTER = np.array([-0.014, 0.02, 0.5885])
TCP_IN_WRIST_CAM = np.array([0.02, 0.0465, 0.0674])
R_CAM_TCP = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
FRONT_K = np.array([[128.0, 0, 128.0], [0, 128.0, 128.0], [0, 0, 1]])
FRONT_E = np.array([[0.0, 1.0, 0.0, 0.0],
                    [0.894427, 0.0, -0.447214, -0.0894427],
                    [-0.447214, 0.0, -0.894427, 0.491935],
                    [0, 0, 0, 1.0]])
WRIST_K = FRONT_K.copy()


# ---------------------------------------------------------------- PNG decode
def _png_decode_pure(data):
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not png")
    pos = 8
    idat = b""
    w = h = bd = ct = None
    while pos < len(data):
        ln = struct.unpack(">I", data[pos:pos + 4])[0]
        typ = data[pos + 4:pos + 8]
        body = data[pos + 8:pos + 8 + ln]
        pos += 12 + ln
        if typ == b"IHDR":
            w, h, bd, ct, _, _, il = struct.unpack(">IIBBBBB", body)
            if il:
                raise ValueError("interlaced")
        elif typ == b"IDAT":
            idat += body
        elif typ == b"IEND":
            break
    ch = {0: 1, 2: 3, 4: 2, 6: 4}[ct]
    bpp = ch * (bd // 8)
    raw = zlib.decompress(idat)
    stride = w * bpp
    out = np.zeros((h, stride), np.uint8)
    prev = np.zeros(stride, np.int32)
    p = 0
    for y in range(h):
        ft = raw[p]; p += 1
        line = np.frombuffer(raw[p:p + stride], np.uint8).astype(np.int32); p += stride
        if ft == 0:
            cur = line
        elif ft == 2:
            cur = (line + prev) & 255
        else:
            cur = np.zeros(stride, np.int32)
            for i in range(stride):
                a = cur[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                if ft == 1:
                    pr = a
                elif ft == 3:
                    pr = (a + b) >> 1
                else:
                    pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
                    pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                cur[i] = (line[i] + pr) & 255
        out[y] = cur
        prev = cur
    if bd == 16:
        arr = out.reshape(h, w * ch, 2)
        arr = (arr[..., 0].astype(np.uint16) << 8) | arr[..., 1]
        arr = arr.reshape(h, w, ch)
    else:
        arr = out.reshape(h, w, ch)
    if ch == 1:
        arr = arr[..., 0]
    return arr


def decode_image(b64, mime="image/png"):
    raw = base64.b64decode(b64)
    try:
        from PIL import Image
        im = Image.open(io.BytesIO(raw))
        if im.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
            return np.array(im)
        if im.mode not in ("RGB", "L", "RGBA"):
            im = im.convert("RGB")
        return np.array(im)
    except ImportError:
        return _png_decode_pure(raw)


# ---------------------------------------------------------------- generic JSON helpers
def flatten(obj, path=()):
    """Yield (path tuple, value) for all leaves and lists."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from flatten(v, path + (str(k),))
    elif isinstance(obj, (list, tuple)):
        yield path, obj
        for i, v in enumerate(obj):
            if isinstance(v, (dict, list, tuple)):
                yield from flatten(v, path + (i,))
    else:
        yield path, obj


def get_path(obj, path):
    for p in path:
        if isinstance(obj, dict):
            obj = obj[p]
        else:
            obj = obj[int(p)]
    return obj


def numeric_list(v):
    if isinstance(v, (list, tuple)) and v and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
        return [float(x) for x in v]
    return None


def find_keys(obj, names):
    """All values whose key (lowercase) is in names; DFS order."""
    names = [n.lower() for n in names]
    out = []

    def rec(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if str(k).lower() in names:
                    out.append(v)
                rec(v)
        elif isinstance(o, (list, tuple)):
            for v in o:
                rec(v)
    rec(obj)
    return out


def all_strings(obj):
    out = []

    def rec(o):
        if isinstance(o, dict):
            for v in o.values():
                rec(v)
        elif isinstance(o, (list, tuple)):
            for v in o:
                rec(v)
        elif isinstance(o, str):
            out.append(o)
    rec(obj)
    return out


# ---------------------------------------------------------------- reply parsing
class Reply:
    def __init__(self, raw):
        self.raw = raw
        self.meta = {}
        self.texts = []
        self.images = []   # list of dict(arr, label, index)
        content = raw.get("content", []) if isinstance(raw, dict) else []
        last_text = ""
        first_json = None
        for i, b in enumerate(content):
            t = b.get("type")
            if t == "text":
                txt = b.get("text", "")
                self.texts.append(txt)
                last_text = txt
                if first_json is None:
                    try:
                        first_json = json.loads(txt)
                    except Exception:
                        pass
            elif t == "image":
                lab = ""
                ann = b.get("annotations") or b.get("_meta") or b.get("meta") or {}
                try:
                    lab = json.dumps(ann)
                except Exception:
                    lab = str(ann)
                for key in ("name", "title", "uri", "label", "camera"):
                    if key in b:
                        lab += " " + str(b[key])
                if len(last_text) < 200:
                    lab += " " + last_text
                try:
                    arr = decode_image(b.get("data", ""), b.get("mimeType", "image/png"))
                except Exception as ex:  # noqa
                    arr = None
                self.images.append({"arr": arr, "label": lab.lower(), "index": len(self.images)})
                last_text = ""
        extra_json = []
        for txt in self.texts:
            try:
                j = json.loads(txt)
            except Exception:
                continue
            if j is not first_json and isinstance(j, dict):
                extra_json.append(j)
        sc = raw.get("structuredContent") if isinstance(raw, dict) else None
        if isinstance(first_json, dict):
            self.meta = first_json
        elif isinstance(sc, dict):
            self.meta = sc
        elif first_json is not None:
            self.meta = {"value": first_json}
        if isinstance(sc, dict) and sc is not self.meta:
            self.meta.setdefault("_structured", sc)
        for k, j in enumerate(extra_json[1:] if first_json is not None and extra_json and extra_json[0] == first_json else extra_json):
            if j != self.meta:
                self.meta.setdefault("_extra_%d" % k, j)

    # ---- common fields
    def episode_ended(self):
        for k in ("episode_ended", "ended", "done", "terminated", "truncated"):
            for v in find_keys(self.meta, [k]):
                if isinstance(v, bool) and v:
                    return True
        return False

    def task_complete(self):
        for v in find_keys(self.meta, ["task_complete", "success", "is_success"]):
            if isinstance(v, bool) and v:
                return True
        return False

    def step_id(self):
        for k in ("observation_step_id", "step_id", "obs_step_id"):
            for v in find_keys(self.meta, [k]):
                if isinstance(v, int) and not isinstance(v, bool):
                    return v
        for k in ("step", "elapsed_steps", "steps", "step_index", "native_step"):
            for v in find_keys(self.meta, [k]):
                if isinstance(v, int) and not isinstance(v, bool):
                    return v
        return None

    def instruction(self):
        for k in ("instruction", "task_instruction", "language_instruction", "goal", "prompt", "task_goal"):
            for v in find_keys(self.meta, [k]):
                if isinstance(v, str) and "cube" in v.lower():
                    return v
        for s in all_strings(self.meta) + self.texts:
            if "cube" in s.lower() and "button" in s.lower():
                m = re.search(r"pick up the[^\"\n]*?button to stop", s, re.I)
                return m.group(0) if m else s
        return None


# ---------------------------------------------------------------- pose discovery
def _name_score(path):
    s = "/".join(str(p) for p in path).lower()
    sc = 0
    for w, val in (("tcp", 5), ("eef", 4), ("ee_", 3), ("end_effector", 4), ("pose", 2), ("position", 2),
                   ("pos", 1), ("state", 1), ("proprio", 1), ("measured", 2), ("current", 1)):
        if w in s:
            sc += val
    for w, val in (("target", -4), ("action", -5), ("command", -4), ("goal", -3), ("desired", -3),
                   ("joint", -3), ("qpos", -3), ("camera", -4), ("extrinsic", -5), ("calib", -4),
                   ("limit", -5), ("bound", -5), ("delta", -5)):
        if w in s:
            sc += val
    return sc


class PoseLocator:
    """Learns where the TCP position lives in the observation JSON (by matching the home pose)."""

    def __init__(self, log):
        self.log = log
        self.spec = None    # (kind, path, offset_index, frame_offset)

    def discover(self, meta):
        cands = []
        refs = [("world", HOME_TCP, np.zeros(3)), ("base", HOME_TCP - ROBOT_BASE, ROBOT_BASE)]
        for path, v in flatten(meta):
            nl = numeric_list(v)
            if nl is not None and len(nl) >= 3:
                for off in range(0, len(nl) - 2):
                    tri = np.array(nl[off:off + 3])
                    for fname, ref, fo in refs:
                        err = np.abs(tri - ref).max()
                        if err < 0.03:
                            cands.append((-(_name_score(path)) + (2 if off else 0) + (1 if fname == "base" else 0) + err * 10,
                                          ("list", path, off, fo)))
            if isinstance(v, (list, tuple)):
                continue
        # dict form {x:,y:,z:}
        for path, v in flatten(meta):
            pass

        def rec(o, path):
            if isinstance(o, dict):
                ks = {str(k).lower(): k for k in o}
                if all(c in ks for c in ("x", "y", "z")):
                    try:
                        tri = np.array([float(o[ks["x"]]), float(o[ks["y"]]), float(o[ks["z"]])])
                        for fname, ref, fo in refs:
                            if np.abs(tri - ref).max() < 0.03:
                                cands.append((-(_name_score(path)) + 0.5, ("xyz", path, 0, fo)))
                    except Exception:
                        pass
                for k, v in o.items():
                    rec(v, path + (str(k),))
            elif isinstance(o, (list, tuple)):
                for i, v in enumerate(o):
                    rec(v, path + (i,))
        rec(meta, ())
        if cands:
            cands.sort(key=lambda c: c[0])
            self.spec = cands[0][1]
            self.log("pose locator: %s (of %d candidates; next %s)" % (
                str(self.spec), len(cands), [str(c[1]) for c in cands[1:4]]))
            return True
        # name-based fallback
        best = None
        for path, v in flatten(meta):
            nl = numeric_list(v)
            if nl is not None and len(nl) >= 3:
                sc = _name_score(path)
                tri = np.array(nl[:3])
                if sc >= 4 and np.all(np.abs(tri) < 1.5):
                    if best is None or sc > best[0]:
                        best = (sc, ("list", path, 0, np.zeros(3)))
        if best:
            self.spec = best[1]
            self.log("pose locator (name fallback): %s" % str(self.spec))
            return True
        self.log("pose locator: FAILED")
        return False

    def read(self, meta):
        if self.spec is None:
            return None
        kind, path, off, fo = self.spec
        try:
            v = get_path(meta, path)
            if kind == "list":
                nl = numeric_list(v)
                p = np.array(nl[off:off + 3])
            else:
                ks = {str(k).lower(): k for k in v}
                p = np.array([float(v[ks["x"]]), float(v[ks["y"]]), float(v[ks["z"]])])
            p = p + fo
            if np.all(np.isfinite(p)) and np.all(np.abs(p) < 2.0):
                return p
        except Exception:
            return None
        return None


def find_matrices(meta):
    """Yield (path, 4x4 matrix) for 3x4/4x4 matrices (nested or flat 12/16)."""
    out = []
    for path, v in flatten(meta):
        if isinstance(v, (list, tuple)) and v:
            M = None
            if all(numeric_list(r) is not None and len(r) == 4 for r in v) and len(v) in (3, 4):
                M = np.array([[float(x) for x in r] for r in v])
            else:
                nl = numeric_list(v)
                if nl is not None and len(nl) in (12, 16):
                    M = np.array(nl).reshape(-1, 4)
            if M is not None:
                T = np.eye(4)
                T[:M.shape[0]] = M[:4] if M.shape[0] == 4 else M
                out.append((path, T))
    return out


class WristCamPoseLocator:
    """Fallback: TCP from the wrist camera extrinsic."""

    def __init__(self, log):
        self.log = log
        self.spec = None  # (path, inverse?)

    def discover(self, meta):
        best = None
        for path, T in find_matrices(meta):
            for inv in (True, False):
                try:
                    C = np.linalg.inv(T) if inv else T
                except Exception:
                    continue
                err = np.abs(C[:3, 3] - HOME_WRIST_CAM_CENTER).max()
                R = C[:3, :3]
                if err < 0.03 and abs(np.linalg.det(R) - 1) < 0.05:
                    if best is None or err < best[0]:
                        best = (err, (path, inv))
        if best:
            self.spec = best[1]
            self.log("wrist-cam pose locator: %s" % str(self.spec))
            return True
        return False

    def read_R(self, meta):
        if self.spec is None:
            return None
        path, inv = self.spec
        try:
            v = get_path(meta, path)
            nl = numeric_list(v)
            M = np.array(nl).reshape(-1, 4) if nl else np.array(v, float)
            T = np.eye(4)
            T[:M.shape[0]] = M[:4]
            C = np.linalg.inv(T) if inv else T
            return C[:3, :3] @ R_CAM_TCP
        except Exception:
            return None

    def read(self, meta):
        if self.spec is None:
            return None
        path, inv = self.spec
        try:
            v = get_path(meta, path)
            nl = numeric_list(v)
            M = np.array(nl).reshape(-1, 4) if nl else np.array(v, float)
            T = np.eye(4)
            T[:M.shape[0]] = M[:4]
            C = np.linalg.inv(T) if inv else T
            return C[:3, :3] @ TCP_IN_WRIST_CAM + C[:3, 3]
        except Exception:
            return None


class FingerLocator:
    def __init__(self, log):
        self.log = log
        self.spec = None

    def discover(self, meta, pose_spec=None):
        cands = []
        for path, v in flatten(meta):
            s = "/".join(str(p) for p in path).lower()
            nl = numeric_list(v)
            if nl is None:
                continue
            if ("finger" in s or "gripper" in s) and "action" not in s and "target" not in s:
                if len(nl) in (1, 2):
                    if all(0.03 < x < 0.05 for x in nl):
                        cands.append((0, (path, "width_half")))
                    elif all(0.06 < x < 0.1 for x in nl):
                        cands.append((1, (path, "width_full")))
        if not cands and pose_spec is not None and pose_spec[0] == "list":
            _, path, off, _ = pose_spec
            try:
                nl = numeric_list(get_path(meta, path))
                tail = nl[off + 6:off + 8]
                if len(tail) == 2 and all(0.03 < x < 0.05 for x in tail):
                    cands.append((2, (path, "state_idx", off + 6)))
            except Exception:
                pass
        if cands:
            cands.sort(key=lambda c: c[0])
            self.spec = cands[0][1]
            self.log("finger locator: %s" % str(self.spec))
            return True
        self.log("finger locator: none")
        return False

    def read(self, meta):
        """Return half-width per finger in metres (0.04 open, ~0.018 holding the cube, 0 empty-closed)."""
        if self.spec is None:
            return None
        path, kind = self.spec[0], self.spec[1]
        try:
            nl = numeric_list(get_path(meta, path))
            if kind == "state_idx":
                i = self.spec[2]
                return float(np.mean(nl[i:i + 2]))
            v = float(np.mean(nl))
            return v if kind == "width_half" else v / 2
        except Exception:
            return None


def parse_points(meta, n):
    """Extract n world points from a pixel_to_position reply. Missing -> nan."""
    def vec_of(e):
        nl = numeric_list(e)
        if nl is not None and len(nl) == 3:
            return nl
        if isinstance(e, dict):
            for k in ("world", "position", "world_position", "xyz", "point", "world_point", "position_m", "p"):
                for kk, vv in e.items():
                    if str(kk).lower() == k:
                        nl = numeric_list(vv)
                        if nl is not None and len(nl) >= 3:
                            return nl[:3]
                        if isinstance(vv, dict):
                            r = vec_of(vv)
                            if r is not None:
                                return r
            ks = {str(k).lower(): k for k in e}
            if all(c in ks for c in ("x", "y", "z")):
                try:
                    return [float(e[ks["x"]]), float(e[ks["y"]]), float(e[ks["z"]])]
                except Exception:
                    pass
            for kk, vv in e.items():
                nl = numeric_list(vv)
                if nl is not None and len(nl) == 3 and "pixel" not in str(kk).lower() and "uv" not in str(kk).lower():
                    return nl
        return None

    best = None
    for path, v in flatten(meta):
        if isinstance(v, (list, tuple)) and len(v) == n:
            vecs = [vec_of(e) for e in v]
            good = sum(1 for x in vecs if x is not None)
            if good and (best is None or good > best[0]):
                best = (good, vecs)
    if best is None:
        return np.full((n, 3), np.nan)
    return np.array([x if x is not None else [np.nan] * 3 for x in best[1]], float)


def project_front(P):
    P = np.atleast_2d(P)
    ph = np.c_[P, np.ones(len(P))] @ FRONT_E.T
    uv = ph[:, :2] / ph[:, 2:3] * 128.0 + 128.0
    return uv


def front_ray_plane(pix, z):
    """Intersect front-camera pixel rays with the plane Z=z (hard-coded calibration)."""
    Einv = np.linalg.inv(FRONT_E)
    C = Einv[:3, 3]
    out = []
    for u, v in pix:
        d_cam = np.array([(u - 128.0) / 128.0, (v - 128.0) / 128.0, 1.0])
        d = Einv[:3, :3] @ d_cam
        if abs(d[2]) < 1e-6:
            out.append([np.nan] * 3); continue
        t = (z - C[2]) / d[2]
        out.append(C + t * d)
    return np.array(out)


def backproject_depth(depth_m, K, E_world2cam, pix):
    Einv = np.linalg.inv(E_world2cam)
    out = []
    H, W = depth_m.shape
    for u, v in pix:
        ui, vi = int(round(u)), int(round(v))
        if not (0 <= ui < W and 0 <= vi < H):
            out.append([np.nan] * 3); continue
        z = depth_m[vi, ui]
        if not (z > 0) or not np.isfinite(z):
            out.append([np.nan] * 3); continue
        p = np.array([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z, 1.0])
        out.append((Einv @ p)[:3])
    return np.array(out)


# ---------------------------------------------------------------- orientation discovery
def quat_wxyz_to_R(q):
    w, x, y, z = q
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def rpy_to_R(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def rotvec_to_R(v):
    v = np.asarray(v[:3], float)
    th = float(np.linalg.norm(v))
    if th < 1e-9:
        return np.eye(3)
    k = v / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * Kx + (1 - math.cos(th)) * Kx @ Kx


def _orient_from(nl, kind):
    if kind == "rotvec":
        return rotvec_to_R(nl[:3])
    if kind == "wxyz":
        return quat_wxyz_to_R(nl[:4])
    if kind == "xyzw":
        return quat_wxyz_to_R([nl[3], nl[0], nl[1], nl[2]])
    if kind == "rpy":
        return rpy_to_R(*nl[:3])
    return None


class OrientLocator:
    """Find the TCP orientation at home (tool z-axis pointing down, x-axis along world +x)."""

    def __init__(self, log):
        self.log = log
        self.spec = None  # (path, offset, kind)

    @staticmethod
    def _home_ok(R):
        return R[:, 2] @ np.array([0, 0, -1.0]) > 0.995 and R[:, 0] @ np.array([1.0, 0, 0]) > 0.98

    def discover(self, meta, pose_spec):
        cands = []
        if pose_spec is not None and pose_spec[0] == "list":
            _, path, off, _ = pose_spec
            try:
                nl = numeric_list(get_path(meta, path))
                rest = nl[off + 3:]
                if len(rest) >= 4 and abs(math.sqrt(sum(x * x for x in rest[:4])) - 1.0) < 0.02:
                    for kind in ("wxyz", "xyzw"):
                        if self._home_ok(_orient_from(rest, kind)):
                            cands.append((0, (path, off + 3, kind)))
                if len(rest) in (3, 5, 6) or (len(rest) >= 3 and not cands):
                    # plus_observe documents an 8-D state: position, axis-angle, 2 fingers.
                    # At home rotvec and rpy coincide, so prefer the documented axis-angle.
                    pref = "rotvec" if len(rest) in (3, 5) else "rpy"
                    other = "rpy" if pref == "rotvec" else "rotvec"
                    s = "/".join(str(p) for p in path).lower()
                    if "rpy" in s or "euler" in s:
                        pref, other = "rpy", "rotvec"
                    if self._home_ok(_orient_from(rest, pref)):
                        cands.append((1, (path, off + 3, pref)))
                    elif self._home_ok(_orient_from(rest, other)):
                        cands.append((1, (path, off + 3, other)))
            except Exception:
                pass
        if not cands:
            for path, v in flatten(meta):
                s = "/".join(str(p) for p in path).lower()
                nl = numeric_list(v)
                if nl is None or any(w in s for w in ("target", "action", "camera", "extrinsic", "goal", "joint")):
                    continue
                if len(nl) == 4 and ("quat" in s or "orient" in s or "rot" in s) and abs(math.sqrt(sum(x * x for x in nl)) - 1.0) < 0.02:
                    order = ("xyzw", "wxyz") if "xyzw" in s else ("wxyz", "xyzw")
                    for kind in order:
                        if self._home_ok(_orient_from(nl, kind)):
                            cands.append((2, (path, 0, kind))); break
                if len(nl) == 3 and ("rpy" in s or "euler" in s):
                    if self._home_ok(_orient_from(nl, "rpy")):
                        cands.append((3, (path, 0, "rpy")))
                elif len(nl) == 3 and ("orient" in s or "axis" in s or "rot" in s):
                    if self._home_ok(_orient_from(nl, "rotvec")):
                        cands.append((3, (path, 0, "rotvec")))
        if cands:
            cands.sort(key=lambda c: c[0])
            self.spec = cands[0][1]
            self.log("orientation locator: %s" % str(self.spec))
            return True
        self.log("orientation locator: none")
        return False

    def read(self, meta):
        if self.spec is None:
            return None
        path, off, kind = self.spec
        try:
            nl = numeric_list(get_path(meta, path))
            R = _orient_from(nl[off:], kind)
            if R is not None and np.all(np.isfinite(R)):
                return R
        except Exception:
            return None
        return None


def tilt_correction(R):
    """World-frame rotation vector bringing tool z-axis to (0,0,-1)."""
    z = R[:, 2]
    zd = np.array([0, 0, -1.0])
    ax = np.cross(z, zd)
    s = np.linalg.norm(ax)
    c = float(np.clip(z @ zd, -1, 1))
    ang = math.atan2(s, c)
    if s < 1e-9:
        return np.zeros(3), 0.0
    return ax / s * ang, ang

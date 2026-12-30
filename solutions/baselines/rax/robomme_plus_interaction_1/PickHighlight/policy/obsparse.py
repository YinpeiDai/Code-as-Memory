"""Defensive parsing of MCP replies (observation / step / pixel_to_position).

The exact reply layout was never observed during development (demo-only setting), so
every field is searched for by name and validated against geometry known from the
demonstrations.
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

# ---------------------------------------------------------------- geometry constants
HOME_TCP = np.array([-0.0605, 0.0, 0.5211])
FRONT_CENTER = np.array([0.3, 0.0, 0.4])
FRONT_AXIS = np.array([-0.4472, 0.0, -0.8944])
# wrist camera in tcp frame (from demonstrations, constant to 1e-7)
CAM_OFF = np.array([0.0465, -0.02, -0.0674])
CAM_REL = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # R_tcp^T R_cam(c2w)
K_DEFAULT = np.array([[128.0, 0, 128.0], [0, 128.0, 128.0], [0, 0, 1.0]])
GL2CV = np.diag([1.0, -1.0, -1.0])
FRONT_E_DEFAULT = np.array([[0.0, 1.0, 0.0, 0.0], [0.8944, 0.0, -0.4472, -0.0894], [-0.4472, 0.0, -0.8944, 0.4919]])


# ---------------------------------------------------------------- rotation helpers
def euler_xyz_to_R(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def quat_wxyz_to_R(q):
    w, x, y, z = np.asarray(q, float) / max(np.linalg.norm(q), 1e-9)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def R_to_rotvec(R):
    c = (np.trace(R) - 1) / 2
    c = np.clip(c, -1, 1)
    ang = np.arccos(c)
    if ang < 1e-6:
        return np.zeros(3)
    if ang > np.pi - 1e-4:
        # 180 deg: axis from diagonal
        ax = np.sqrt(np.maximum((np.diag(R) + 1) / 2, 0))
        i = int(np.argmax(ax))
        ax2 = R[:, i] + np.eye(3)[:, i]
        ax2 = ax2 / max(np.linalg.norm(ax2), 1e-9)
        return ax2 * ang
    ax = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(ang))
    return ax * ang


def rotvec_to_R(rv):
    rv = np.asarray(rv, float)
    th = float(np.linalg.norm(rv))
    if th < 1e-9:
        return np.eye(3)
    k = rv / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * (Kx @ Kx)


def yaw_of(R):
    return float(np.arctan2(R[1, 0], R[0, 0]))


def R_down(yaw):
    """Gripper pointing down (roll=pi) with given yaw."""
    return euler_xyz_to_R(np.pi, 0.0, yaw)


# ---------------------------------------------------------------- generic tree walking
def walk(obj, path=()):
    """Yield (path tuple of lowercase keys, value) for every node."""
    yield path, obj
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from walk(v, path + (str(k).lower(),))
    elif isinstance(obj, (list, tuple)):
        if len(obj) and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in obj):
            return
        for i, v in enumerate(obj[:64]):
            yield from walk(v, path + (str(i),))


def as_array(v):
    try:
        a = np.asarray(v, dtype=float)
    except Exception:
        return None
    if a.dtype == object or a.size == 0:
        return None
    if not np.all(np.isfinite(a)):
        return None
    return a


def pathstr(p):
    return "/".join(p)


# ---------------------------------------------------------------- image decoding
def decode_b64_image(data):
    if Image is None:
        return None
    try:
        raw = base64.b64decode(data)
    except Exception:
        return None
    return decode_bytes(raw)


def decode_bytes(raw):
    # npy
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
    except Exception:
        return None
    if im.mode in ("RGB", "RGBA", "P", "CMYK"):
        return np.array(im.convert("RGB"))
    if im.mode in ("L", "LA"):
        return np.array(im.convert("L"))
    return np.array(im)  # I;16, I, F


def load_path(s):
    for base in ("", "/workspace"):
        p = os.path.join(base, s) if base else s
        if os.path.isfile(p):
            try:
                if p.endswith(".npy"):
                    return np.load(p, allow_pickle=False)
                if p.endswith(".npz"):
                    z = np.load(p, allow_pickle=False)
                    return z[list(z.keys())[0]]
                with open(p, "rb") as fh:
                    return decode_bytes(fh.read())
            except Exception:
                return None
    return None


# ---------------------------------------------------------------- reply decoding
def decode_reply(result):
    """Return (meta, images) where meta is the merged JSON content and images a list of
    dicts {arr, label, idx}."""
    meta = {}
    texts = []
    images = []
    content = []
    if isinstance(result, dict):
        content = result.get("content") or []
        sc = result.get("structuredContent")
        if isinstance(sc, dict):
            meta.update(sc)
    pending_label = None
    for i, b in enumerate(content):
        if not isinstance(b, dict):
            continue
        t = b.get("type")
        if t == "text":
            txt = b.get("text", "")
            try:
                j = json.loads(txt)
                if isinstance(j, dict):
                    for k, v in j.items():
                        if k not in meta:
                            meta[k] = v
                    pending_label = None
                else:
                    meta.setdefault("_list_%d" % i, j)
            except Exception:
                texts.append(txt)
                if len(txt) < 200:
                    pending_label = txt
        elif t == "image":
            arr = decode_b64_image(b.get("data", ""))
            lab = []
            for k, v in b.items():
                if k in ("data", "type"):
                    continue
                if isinstance(v, (str, int, float)):
                    lab.append("%s=%s" % (k, v))
                elif isinstance(v, dict):
                    lab.append(json.dumps(v)[:300])
            if pending_label:
                lab.append(pending_label)
            images.append({"arr": arr, "label": " ".join(lab).lower(), "idx": len(images),
                           "mime": b.get("mimeType", "")})
            pending_label = None
        elif t == "resource":
            r = b.get("resource") or {}
            data = r.get("blob")
            arr = None
            if data:
                try:
                    arr = decode_bytes(base64.b64decode(data))
                except Exception:
                    arr = None
            images.append({"arr": arr, "label": (str(r.get("uri", "")) + " " + str(r.get("mimeType", ""))).lower(),
                           "idx": len(images), "mime": r.get("mimeType", "")})
    meta["_texts"] = texts
    return meta, images


def is_rgb(a):
    return a is not None and a.ndim == 3 and a.shape[2] == 3 and a.dtype == np.uint8


def is_depthlike(a):
    return a is not None and (a.ndim == 2 or (a.ndim == 3 and a.shape[2] == 1)) and min(a.shape[:2]) >= 32


def wood_fraction(im):
    from perception import rgb_to_hsv
    h, s, v = rgb_to_hsv(im[::4, ::4])
    return float(((h > 6) & (h < 18) & (s > 90)).mean())


def is_gray(im):
    a = im[::4, ::4].astype(int)
    return float((a.max(-1) - a.min(-1)).mean()) < 3


def cam_of_label(lab):
    lab = lab or ""
    if "wrist" in lab or "hand" in lab or "gripper" in lab or "eye" in lab:
        return "wrist"
    if "front" in lab or "base_cam" in lab or "third" in lab or "static" in lab or "agentview" in lab:
        return "front"
    return None


def depth_to_m(a):
    a = np.asarray(a)
    if a.ndim == 3:
        a = a[..., 0]
    d = a.astype(np.float64)
    pos = d[d > 0]
    if pos.size == 0:
        return d
    med = np.median(pos)
    if np.issubdtype(a.dtype, np.integer) or med > 20:
        d = d / 1000.0  # millimetres
    d[~np.isfinite(d)] = 0
    return d


# ---------------------------------------------------------------- the observation
class Observation:
    def __init__(self):
        self.rgb = {}
        self.depth = {}
        self.K = {}
        self.E = {}  # world->cam OpenCV 3x4
        self.tcp_p = None
        self.tcp_R = None
        self.tcp_source = None
        self.fingers = None
        self.step_id = None
        self.ended = False
        self.success = None
        self.meta = {}
        self.notes = []
        self.remaining = None


def walk_ctx(obj, path=(), cam=None):
    """Like walk but also tracks a camera label inherited from keys or name fields."""
    if isinstance(obj, dict):
        for nk in ("name", "camera", "camera_name", "cam", "id", "uid", "label"):
            v = obj.get(nk)
            if isinstance(v, str) and cam_of_label(v.lower()):
                cam = cam_of_label(v.lower())
                break
    yield path, obj, cam
    if isinstance(obj, dict):
        for k, v in obj.items():
            kk = str(k).lower()
            yield from walk_ctx(v, path + (kk,), cam_of_label(kk) or cam)
    elif isinstance(obj, (list, tuple)):
        if len(obj) and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in obj):
            return
        for i, v in enumerate(obj[:64]):
            yield from walk_ctx(v, path + (str(i),), cam)


def _find_matrices(meta):
    """Collect candidate intrinsics / extrinsics: lists of (pathstr, cam, matrix)."""
    Ks, Es = [], []
    for p, v, cam in walk_ctx(meta):
        if not isinstance(v, (list, tuple)):
            continue
        a = as_array(v)
        if a is None:
            continue
        ps = pathstr(p)
        if a.shape == (9,) or a.shape == (12,) or a.shape == (16,):
            a = a.reshape(3, 3) if a.size == 9 else a.reshape(-1, 4)
        if a.shape == (3, 3):
            if abs(a[2, 2] - 1) < 1e-6 and a[0, 0] > 1 and abs(a[2, 0]) < 1e-9:
                Ks.append((ps, cam, a))
        elif a.shape in ((3, 4), (4, 4)):
            if a.shape == (4, 4) and np.abs(a[3] - np.array([0, 0, 0, 1.0])).max() > 1e-4:
                continue
            Es.append((ps, cam, a))
    return Ks, Es


def _cam_from_path(ps):
    c = cam_of_label(ps)
    return c


def extrinsic_candidates(E):
    """Interpretations of a 3x4/4x4 matrix -> list of (name, R_c2w_cv, center)."""
    R = E[:3, :3]; t = E[:3, 3]
    out = []
    out.append(("w2c_cv", R.T, -R.T @ t))
    out.append(("c2w_cv", R, t.copy()))
    out.append(("c2w_gl", R @ GL2CV, t.copy()))
    out.append(("w2c_gl", R.T @ GL2CV, -R.T @ t))
    return out


def to_w2c(Rc2w, c):
    R = Rc2w.T
    return np.concatenate([R, (-R @ c)[:, None]], 1)


def wrist_cam_from_tcp(p, Rt):
    Rc = Rt @ CAM_REL
    c = p + Rt @ CAM_OFF
    return to_w2c(Rc, c)


def tcp_from_wrist_E(E_w2c):
    R = E_w2c[:, :3]; t = E_w2c[:, 3]
    Rc = R.T; c = -R.T @ t
    Rt = Rc @ CAM_REL.T
    p = c - Rt @ CAM_OFF
    return p, Rt


class Parser:
    """Stateful parser: learns layout conventions from the first observation."""

    def __init__(self, log=print):
        self.log = log
        self.ext_conv = None      # chosen extrinsic interpretation name
        self.rgb_order = None     # mapping of unlabeled rgb order
        self.tcp_path = None
        self.tcp_kind = None
        self.state_layout = None  # from robomme_status
        self.first = True

    # ---------------------------------------------------------- state / tcp
    def set_status(self, status_meta):
        """Look for a state layout in robomme_status."""
        self.status_meta = status_meta
        try:
            for p, v in walk(status_meta):
                ps = pathstr(p)
                if "state" in ps and isinstance(v, (list, tuple)) and v and all(isinstance(x, str) for x in v):
                    self.state_layout = list(v)
                    self.log("state layout (names): %s" % v[:40])
                    break
                if "state" in ps and isinstance(v, dict) and v and all(
                        isinstance(x, (list, tuple, int, dict)) for x in v.values()):
                    self.state_layout = v
                    self.log("state layout (dict): %s" % json.dumps(v)[:400])
                    break
        except Exception as ex:
            self.log("layout parse error %r" % ex)

    def _tcp_candidates(self, meta):
        cands = []
        for p, v in walk(meta):
            if not isinstance(v, (list, tuple)):
                continue
            a = as_array(v)
            if a is None or a.ndim != 1 or a.size not in (3, 6, 7, 8):
                continue
            ps = pathstr(p)
            name = ps
            if a.size == 8:
                if any(s in name for s in ("state", "proprio", "robot", "obs")) and np.all(np.abs(a[:3]) < 2.0):
                    cands.append((ps, a))
                continue
            if any(s in name for s in ("tcp", "eef", "ee_", "end_effector", "endeffector", "ee/", "/ee", "hand_pose", "gripper_pose", "ee pose")) or name.endswith("ee"):
                if any(s in name for s in ("action", "target", "command", "delta", "goal")):
                    continue
                cands.append((ps, a))
        # flat state with layout
        if self.state_layout is not None:
            for p, v in walk(meta):
                ps = pathstr(p)
                if not ps.endswith("state") and "proprio" not in ps:
                    continue
                a = as_array(v) if isinstance(v, (list, tuple)) else None
                if a is None or a.ndim != 1:
                    continue
                lay = self.state_layout
                try:
                    if isinstance(lay, list) and len(lay) == a.size:
                        names = [s.lower() for s in lay]
                        idx = [i for i, n in enumerate(names) if any(s in n for s in ("tcp", "eef", "ee_"))]
                        if len(idx) in (3, 6, 7):
                            cands.append((ps + "[layout]", a[idx]))
                    elif isinstance(lay, dict):
                        off = 0
                        for k, spec in lay.items():
                            if isinstance(spec, (list, tuple)) and len(spec) == 2 and all(isinstance(x, int) for x in spec):
                                s0, s1 = spec
                            elif isinstance(spec, int):
                                s0, s1 = off, off + spec
                            else:
                                continue
                            off = s1
                            if any(s in k.lower() for s in ("tcp", "eef", "ee_")) and (s1 - s0) in (3, 6, 7):
                                cands.append((ps + "[%s]" % k, a[s0:s1]))
                except Exception:
                    pass
        return cands

    def _interp_tcp(self, a, kind=None, ps=""):
        """Return (p, R, kind) for vector a. Live API documents axis-angle orientation."""
        p = a[:3]
        if a.size == 3:
            return p, None, "pos"
        if a.size == 8:
            return p, rotvec_to_R(a[3:6]), "state8"
        if a.size == 6:
            if "euler" in ps or "rpy" in ps:
                return p, euler_xyz_to_R(*a[3:6]), "euler"
            return p, rotvec_to_R(a[3:6]), "rotvec"
        q = a[3:7]
        if kind == "xyzw":
            return p, quat_wxyz_to_R([q[3], q[0], q[1], q[2]]), "xyzw"
        if kind == "wxyz":
            return p, quat_wxyz_to_R(q), "wxyz"
        return p, None, "quat?"

    def _orient_sibling(self, meta, ps):
        """Orientation vector stored next to a position-only tcp entry."""
        parent = ps.split("/")[:-1]
        best = None
        for p, v in walk(meta):
            if not isinstance(v, (list, tuple)) or list(p[:-1]) != parent or not p:
                continue
            k = p[-1]
            if not any(t in k for t in ("rot", "orient", "axis", "angle", "quat", "euler", "rpy")):
                continue
            a = as_array(v)
            if a is None or a.ndim != 1:
                continue
            if a.size == 3:
                best = euler_xyz_to_R(*a) if ("euler" in k or "rpy" in k) else rotvec_to_R(a)
            elif a.size == 4:
                best = quat_wxyz_to_R(a) if "xyzw" not in k else quat_wxyz_to_R([a[3], a[0], a[1], a[2]])
            if best is not None:
                if not getattr(self, "_orient_logged", False):
                    self._orient_logged = True
                    self.log("orientation from sibling %s" % pathstr(p))
                return best
        return None

    def _parse_fingers(self, meta):
        if self.tcp_path is not None:
            for p, v in walk(meta):
                if pathstr(p) == self.tcp_path and isinstance(v, (list, tuple)) and len(v) == 8:
                    a = as_array(v)
                    if a is not None:
                        return a[6:8]
        for p, v in walk(meta):
            ps = pathstr(p)
            if not any(s in ps for s in ("finger", "gripper_width", "gripper_qpos", "gripper_state", "gripper_pos", "/gripper", "gripper")):
                continue
            if any(s in ps for s in ("action", "command", "target", "pose")):
                continue
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                return np.array([float(v)])
            if isinstance(v, (list, tuple)):
                a = as_array(v)
                if a is not None and a.ndim == 1 and 1 <= a.size <= 2 and np.all(np.abs(a) < 0.2):
                    return a
        return None

    # ---------------------------------------------------------- main
    def parse(self, result):
        ob = Observation()
        try:
            meta, images = decode_reply(result)
        except Exception as ex:
            self.log("decode_reply failed %r" % ex)
            return ob
        ob.meta = meta
        # ---- episode flags
        for p, v in walk(meta):
            if not p:
                continue
            k = p[-1]
            if isinstance(v, bool):
                # documented flags only: every robot reply reports episode_ended; task_complete on success
                if k in ("episode_ended",) and v:
                    ob.ended = True
                if k in ("task_complete",) and v:
                    ob.success = True
                if k in ("terminated", "truncated", "done") and v:
                    ob.notes.append("flag %s=true" % k)
            if k in ("step_id", "observation_step_id") and isinstance(v, int) and ob.step_id is None:
                ob.step_id = v
            if k in ("remaining_steps", "steps_remaining", "remaining") and isinstance(v, (int, float)) and not isinstance(v, bool):
                if ob.remaining is None:
                    ob.remaining = v
        # ---- images
        rgbs, depths = [], []
        for im in images:
            a = im["arr"]
            if a is None:
                continue
            lab = im["label"]
            if is_rgb(a) and "depth" not in lab:
                rgbs.append(im)
            elif is_depthlike(a) or "depth" in lab:
                depths.append(im)
        # depth arrays inside JSON (lists or base64 or paths)
        for p, v, cam in walk_ctx(meta):
            ps = pathstr(p)
            if "depth" not in ps:
                continue
            arr = None
            if isinstance(v, list) and len(v) >= 32 and isinstance(v[0], list):
                arr = as_array(v)
            elif isinstance(v, str) and len(v) > 1000:
                try:
                    arr = decode_bytes(base64.b64decode(v))
                except Exception:
                    arr = None
            elif isinstance(v, str) and re.search(r"\.(npy|npz|png|tiff?)$", v):
                arr = load_path(v)
            if arr is not None and is_depthlike(np.asarray(arr)):
                depths.append({"arr": np.asarray(arr), "label": ps + " " + (cam or ""), "idx": 100 + len(depths)})
        self._assign_rgb(rgbs, ob)
        self._assign_depth(depths, ob)
        # ---- calibration
        Ks, Es = _find_matrices(meta)
        for ps, c, K in Ks:
            if c and c not in ob.K:
                ob.K[c] = K
        unl_K = [K for ps, c, K in Ks if not c]
        for c in ("front", "wrist"):
            if c not in ob.K:
                ob.K[c] = unl_K.pop(0) if unl_K else K_DEFAULT.copy()
        camE = {}
        for ps, c, E in Es:
            if c is None or "intrinsic" in ps:
                continue
            camE.setdefault(c, []).append((ps, E))
        self._choose_extrinsics(camE, ob)
        # ---- tcp
        self._tcp(meta, ob)
        ob.fingers = self._parse_fingers(meta)
        self.first = False
        return ob

    def _assign_rgb(self, rgbs, ob):
        unl = []
        for im in rgbs:
            c = cam_of_label(im["label"])
            if c and c not in ob.rgb:
                ob.rgb[c] = im["arr"]
            else:
                unl.append(im)
        # drop obvious depth visualisations
        unl2 = [im for im in unl if not is_gray(im["arr"])]
        if len(unl2) > 2:
            # more images than cameras (depth visualisations or video frames): keep the two most
            # wood-like (camera views of the table), in their original order
            wf = [wood_fraction(im["arr"]) for im in unl2]
            keep = sorted(np.argsort(wf)[::-1][:2].tolist())
            if self.first:
                self.log("more than 2 unlabeled rgb images (%d); wood fractions %s -> keep %s" % (len(unl2), np.round(wf, 2).tolist(), keep))
            self.extra_rgb = [im["arr"] for i, im in enumerate(unl2) if i not in keep]
            unl2 = [unl2[i] for i in keep]
        if len(unl2) >= 1 and len(ob.rgb) < 2:
            if self.rgb_order is None:
                order = ["front", "wrist"]
                if len(unl2) >= 2 and self.first:
                    # front view has a grey strip at the top rows; wrist view (home) shows wood
                    def topgrey(a):
                        from perception import rgb_to_hsv
                        h, s, v = rgb_to_hsv(a[:6])
                        return float((s < 40).mean())
                    g0, g1 = topgrey(unl2[0]["arr"]), topgrey(unl2[1]["arr"])
                    if g1 > g0 + 0.5:
                        order = ["wrist", "front"]
                        self.log("rgb order swapped by heuristic (topgrey %.2f %.2f)" % (g0, g1))
                self.rgb_order = order
            free = [c for c in self.rgb_order if c not in ob.rgb]
            for c, im in zip(free, unl2):
                ob.rgb[c] = im["arr"]

    def _assign_depth(self, depths, ob):
        unl = []
        for im in depths:
            c = cam_of_label(im["label"])
            if c and c not in ob.depth:
                ob.depth[c] = depth_to_m(im["arr"])
            else:
                unl.append(im)
        free = [c for c in ("front", "wrist") if c not in ob.depth]
        for c, im in zip(free, unl):
            ob.depth[c] = depth_to_m(im["arr"])

    def _choose_extrinsics(self, camE, ob):
        # decide convention using the front camera (fixed pose in all demos)
        if self.ext_conv is None and "front" in camE:
            best = None
            for ps, E in camE["front"]:
                for name, Rc, c in extrinsic_candidates(E):
                    err = np.linalg.norm(c - FRONT_CENTER) + np.linalg.norm(Rc[:, 2] - FRONT_AXIS)
                    if best is None or err < best[0]:
                        best = (err, name, ps)
            if best is not None:
                self.log("extrinsic convention %s from %s (err %.3f)" % (best[1], best[2], best[0]))
                if best[0] < 0.3:
                    self.ext_conv = best[1]
                    self.ext_key_hint = best[2].split("/")[-1]
        if self.ext_conv is None and "wrist" in camE and self.first:
            # fall back on the wrist cam at home: centre near (-0.014,0.02,0.589), looking down
            best = None
            want_c = HOME_TCP + euler_xyz_to_R(np.pi, 0, 0) @ CAM_OFF
            for ps, E in camE["wrist"]:
                for name, Rc, c in extrinsic_candidates(E):
                    err = np.linalg.norm(c - want_c) + np.linalg.norm(Rc[:, 2] - np.array([0, 0, -1.0]))
                    if best is None or err < best[0]:
                        best = (err, name, ps)
            if best is not None and best[0] < 0.3:
                self.ext_conv = best[1]
                self.ext_key_hint = best[2].split("/")[-1]
                self.log("extrinsic convention %s from wrist %s (err %.3f)" % (best[1], best[2], best[0]))
        if self.ext_conv is None:
            return
        kw = ("extrinsic", "cam2world", "world2cam", "camera_pose", "view", "w2c", "c2w")
        for cam, lst in camE.items():
            # prefer the same key name as used to decide, then calibration-like key names
            lst2 = sorted(lst, key=lambda x: (0 if x[0].split("/")[-1] == getattr(self, "ext_key_hint", "") else 1,
                                              0 if any(k in x[0] for k in kw) else 1))
            ps, E = lst2[0]
            for name, Rc, c in extrinsic_candidates(E):
                if name == self.ext_conv:
                    ob.E[cam] = to_w2c(Rc, c)

    def _tcp(self, meta, ob):
        cands = self._tcp_candidates(meta)
        derived = None
        if "wrist" in ob.E:
            try:
                derived = tcp_from_wrist_E(ob.E["wrist"])
            except Exception:
                derived = None
        chosen = None
        if self.tcp_path is not None:
            for ps, a in cands:
                if ps == self.tcp_path:
                    chosen = (ps, a)
                    break
        if chosen is None and cands:
            # first time: rank candidates
            scored = []
            for ps, a in cands:
                p = a[:3]
                if not (np.all(np.abs(p) < 2.0)):
                    continue
                s = 0.0
                if self.first and np.linalg.norm(p - HOME_TCP) < 0.02:
                    s += np.linalg.norm(p - HOME_TCP)
                elif derived is not None:
                    s += np.linalg.norm(p - derived[0])
                elif self.first:
                    s += np.linalg.norm(p - HOME_TCP)
                if "tcp" in ps:
                    s -= 0.001
                if a.size == 3:
                    s += 0.0005
                scored.append((s, ps, a))
            scored.sort(key=lambda x: x[0])
            if scored and (scored[0][0] < 0.05 or (derived is None and not self.first)):
                chosen = (scored[0][1], scored[0][2])
                if self.tcp_path is None:
                    self.tcp_path = scored[0][1]
                    self.log("tcp path %s value %s (score %.4f)" % (scored[0][1], np.round(scored[0][2], 4).tolist(), scored[0][0]))
        if chosen is not None and derived is not None and self.first and np.linalg.norm(chosen[1][:3] - HOME_TCP) < 0.02 \
                and np.linalg.norm(derived[0] - HOME_TCP) > 0.03:
            self.wrist_E_bad = True
            self.log("wrist extrinsic inconsistent with tcp at home; deriving wrist camera from tcp")
        if getattr(self, "wrist_E_bad", False):
            ob.E.pop("wrist", None)
            derived = None
        if chosen is not None:
            ps, a = chosen
            p, R, kind = self._interp_tcp(a, self.tcp_kind, ps)
            if kind == "quat?":
                # decide quaternion order: prefer agreement with wrist-derived R, else home orientation
                ref = derived[1] if derived is not None else (euler_xyz_to_R(np.pi, 0, 0) if self.first else None)
                q = a[3:7]
                Rw = quat_wxyz_to_R(q); Rx = quat_wxyz_to_R([q[3], q[0], q[1], q[2]])
                if ref is not None:
                    ew = np.linalg.norm(Rw - ref); ex = np.linalg.norm(Rx - ref)
                    self.tcp_kind = "wxyz" if ew <= ex else "xyzw"
                else:
                    self.tcp_kind = "wxyz"
                self.log("tcp quaternion order %s" % self.tcp_kind)
                p, R, kind = self._interp_tcp(a, self.tcp_kind, ps)
            if R is None:
                R = self._orient_sibling(ob.meta, ps)
            if R is None and derived is not None:
                R = derived[1]
            if derived is not None and np.linalg.norm(p - derived[0]) > 0.03:
                ob.notes.append("tcp state %s disagrees with wrist extrinsic %s" % (np.round(p, 3), np.round(derived[0], 3)))
            ob.tcp_p, ob.tcp_R, ob.tcp_source = p, R, ps
        elif derived is not None:
            ob.tcp_p, ob.tcp_R, ob.tcp_source = derived[0], derived[1], "wrist_extrinsic"
        if ob.tcp_p is not None and ob.tcp_R is None:
            ob.tcp_R = euler_xyz_to_R(np.pi, 0, 0)
        # wrist extrinsic missing but tcp known -> derive camera
        if "wrist" not in ob.E and ob.tcp_p is not None and ob.tcp_R is not None:
            ob.E["wrist"] = wrist_cam_from_tcp(ob.tcp_p, ob.tcp_R)
            ob.notes.append("wrist extrinsic derived from tcp")
        if "front" not in ob.E:
            ob.E["front"] = FRONT_E_DEFAULT.copy()
            ob.notes.append("front extrinsic default")


def parse_points(result, n):
    """Extract n world points from a pixel_to_position reply."""
    try:
        meta, _ = decode_reply(result)
    except Exception:
        return None
    pts = []
    # look for list of dicts each with a 3-vector
    for p, v in walk(meta):
        if isinstance(v, list) and len(v) == n and all(isinstance(x, dict) for x in v):
            out = []
            for d in v:
                got = None
                for kk in ("position", "world", "point", "xyz", "world_position", "position_m", "world_point"):
                    if kk in d:
                        a = as_array(d[kk])
                        if a is not None and a.size == 3:
                            got = a
                            break
                if got is None and all(k in d for k in ("x", "y", "z")):
                    got = np.array([d["x"], d["y"], d["z"]], float)
                if got is None:
                    for k2, v2 in d.items():
                        a = as_array(v2) if isinstance(v2, (list, tuple)) else None
                        if a is not None and a.size == 3 and "pixel" not in k2 and "uv" not in k2:
                            got = a
                            break
                out.append(got)
            if all(o is not None for o in out):
                return np.array(out)
            pts = out
    # list of 3-lists
    for p, v in walk(meta):
        if isinstance(v, list) and len(v) == n and all(isinstance(x, list) and len(x) == 3 for x in v):
            a = as_array(v)
            if a is not None:
                return a
    if pts:
        return np.array([o if o is not None else [np.nan] * 3 for o in pts], float)
    return None

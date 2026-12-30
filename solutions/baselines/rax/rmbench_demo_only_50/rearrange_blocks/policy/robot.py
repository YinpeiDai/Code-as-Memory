"""MCP robot interface: defensive parsing of observations and step replies, and
closed-loop end-effector motion with the 14-D delta action."""
import base64
import io
import json
import math
import time
import zlib
import struct

import numpy as np

POS_SCALE = 0.05   # metres per unit action
ROT_SCALE = 0.5    # radians per unit action

DEMO_HOME = {
    "left": (np.array([-0.298, -0.314, 0.942]), (0.700, 0.0, 0.0, 0.714)),
    "right": (np.array([0.306, -0.313, 0.941]), (0.704, 0.0, 0.0, 0.711)),
}

LOG_PATH = "/workspace/output/controller_log.txt"
_t0 = time.time()


def log(*args):
    s = " ".join(str(a) for a in args)
    line = f"[{time.time() - _t0:7.1f}] {s}"
    try:
        print(line, flush=True)
    except Exception:
        pass
    try:
        with open(LOG_PATH, "a") as fh:
            fh.write(line + "\n")
    except Exception:
        pass


# ----------------------------------------------------------------- rotations
def quat_wxyz_to_R(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def rotvec_to_R(v):
    v = np.asarray(v, float)
    th = np.linalg.norm(v)
    if th < 1e-9:
        return np.eye(3)
    k = v / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * Kx + (1 - math.cos(th)) * Kx @ Kx


def R_to_rotvec(R):
    c = (np.trace(R) - 1) / 2
    c = min(1.0, max(-1.0, c))
    th = math.acos(c)
    if th < 1e-7:
        return np.zeros(3)
    if th > math.pi - 1e-4:
        # near pi: axis from the symmetric part
        A = (R + np.eye(3)) / 2
        i = int(np.argmax(np.diag(A)))
        k = A[:, i] / math.sqrt(max(A[i, i], 1e-12))
        return k * th
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * math.sin(th))
    return w * th


# ----------------------------------------------------------------- parsing
def _is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _num_list(x, n=None):
    return isinstance(x, list) and len(x) > 0 and all(_is_num(v) for v in x) and (n is None or len(x) == n)


def walk(obj, path=()):
    yield path, obj
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from walk(v, path + (str(k),))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from walk(v, path + (str(i),))


def find_key(obj, names, pred=None):
    names = [n.lower() for n in names]
    for path, v in walk(obj):
        if path and path[-1].lower() in names and (pred is None or pred(v)):
            return v
    return None


def decode_png_pure(data):
    """Minimal PNG decoder (8-bit, non-interlaced, gray/RGB/RGBA) without PIL."""
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not png")
    pos = 8
    idat = b""
    W = H = None
    while pos < len(data):
        ln = struct.unpack(">I", data[pos:pos + 4])[0]
        typ = data[pos + 4:pos + 8]
        body = data[pos + 8:pos + 8 + ln]
        pos += 12 + ln
        if typ == b"IHDR":
            W, H, bd, ct, _, _, il = struct.unpack(">IIBBBBB", body)
            if bd != 8 or il != 0:
                raise ValueError("unsupported png")
            ch = {0: 1, 2: 3, 6: 4, 4: 2}[ct]
        elif typ == b"IDAT":
            idat += body
        elif typ == b"IEND":
            break
    raw = zlib.decompress(idat)
    stride = W * ch
    out = np.zeros((H, stride), dtype=np.uint8)
    prev = np.zeros(stride, dtype=np.int32)
    p = 0
    for y in range(H):
        f = raw[p]; p += 1
        line = np.frombuffer(raw[p:p + stride], dtype=np.uint8).astype(np.int32); p += stride
        cur = np.zeros(stride, dtype=np.int32)
        if f == 0:
            cur = line
        elif f == 2:
            cur = (line + prev) & 255
        else:
            for i in range(stride):
                a = cur[i - ch] if i >= ch else 0
                b = prev[i]
                c = prev[i - ch] if i >= ch else 0
                if f == 1:
                    pr = a
                elif f == 3:
                    pr = (a + b) // 2
                else:
                    pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
                    pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                cur[i] = (line[i] + pr) & 255
        out[y] = cur
        prev = cur
    img = out.reshape(H, W, ch)
    if ch == 1:
        img = np.repeat(img, 3, axis=2)
    return img[..., :3]


def decode_image(b64, mime="image/png"):
    data = base64.b64decode(b64)
    try:
        from PIL import Image
        im = Image.open(io.BytesIO(data))
        mode = im.mode
        if mode not in ("RGB", "RGBA", "P", "L"):
            return None, mode  # e.g. 16-bit depth
        arr = np.asarray(im.convert("RGB"))
        return arr, mode
    except ImportError:
        return decode_png_pure(data), "RGB"


CAMS = ("head", "left_wrist", "right_wrist")


class Obs:
    def __init__(self, meta, images, raw_texts):
        self.meta = meta
        self.images = images  # list of dict(label, rgb, mode)
        self.raw_texts = raw_texts


def parse_reply(result):
    """MCP tool result -> Obs(meta json, list of images with best-guess labels)."""
    content = result.get("content", []) if isinstance(result, dict) else []
    meta = None
    texts = []
    images = []
    last_text = ""
    for blk in content:
        t = blk.get("type")
        if t == "text":
            txt = blk.get("text", "")
            texts.append(txt)
            if meta is None:
                try:
                    meta = json.loads(txt)
                except Exception:
                    pass
            last_text = txt
        elif t == "image":
            try:
                rgb, mode = decode_image(blk.get("data", ""), blk.get("mimeType", ""))
            except Exception as e:
                rgb, mode = None, f"err:{e}"
            label = None
            # label from block annotations/name or the text just before
            for key in ("name", "title", "camera", "annotations", "_meta", "meta"):
                v = blk.get(key)
                if v is not None:
                    s = json.dumps(v).lower()
                    for c in CAMS:
                        if c in s:
                            label = c
                    if "depth" in s:
                        label = (label or "") + ":depth"
            if label is None and last_text and len(last_text) < 200:
                s = last_text.lower()
                for c in CAMS:
                    if c in s:
                        label = c
                if "depth" in s:
                    label = (label or "") + ":depth"
            images.append(dict(label=label, rgb=rgb, mode=mode))
            last_text = ""
    if meta is None and isinstance(result, dict) and "structuredContent" in result:
        meta = result["structuredContent"]
    if meta is None:
        meta = {}
    if isinstance(result, dict) and isinstance(result.get("structuredContent"), dict) and not meta:
        meta = result["structuredContent"]
    return Obs(meta, images, texts)


def red_blue_score(rgb):
    if rgb is None:
        return -1
    r = rgb[..., 0].astype(int); g = rgb[..., 1].astype(int); b = rgb[..., 2].astype(int)
    red = (r > 110) & (r - g > 60) & (r - b > 60)
    blue = (b > 120) & (b - r > 70) & (g > 60)
    white = (r > 190) & (g > 190) & (b > 190)
    if white.mean() < 0.25:   # a real scene image is mostly white table/wall (rejects colourised depth)
        return int(red.sum() + blue.sum()) // 100
    return int(red.sum() + blue.sum())


class Robot:
    def __init__(self, ctx):
        self.ctx = ctx
        self.layout = None          # dict arm -> (pos_idx, rot_idx, grip_idx)
        self.home = {}              # arm -> (pos, R) live
        self.pos_offset = {"left": np.zeros(3), "right": np.zeros(3)}
        self.tcp_local = {"left": None, "right": None}
        self.R_corr = {"left": np.eye(3), "right": np.eye(3)}
        self.grip_cmd = {"left": -1.0, "right": -1.0}
        self.ended = False
        self.task_complete = False
        self.steps_used = 0
        self.step_limit = None
        self.last_obs = None
        self.state_names = None
        self.n_obs = 0
        self.head_index = None

    # ---------------------------------------------------------- MCP calls
    def call(self, tool, **kw):
        return self.ctx.call(tool, **kw)

    def status(self):
        try:
            res = self.call("rmbench_status")
            o = parse_reply(res)
            log("rmbench_status:", json.dumps(o.meta)[:3000])
            self._scan_meta(o.meta)
            names = None
            for path, v in walk(o.meta):
                if isinstance(v, list) and len(v) == 14 and all(isinstance(x, str) for x in v) \
                        and any("state" in p.lower() for p in path):
                    names = v
            if names:
                self.state_names = names
                log("state names:", names)
            return o.meta
        except Exception as e:
            log("rmbench_status failed:", repr(e))
            return {}

    def _scan_meta(self, meta):
        if not isinstance(meta, dict):
            return
        ended = find_key(meta, ["episode_ended"], lambda v: isinstance(v, bool))
        if ended:
            if not self.ended:
                log("episode_ended reported:", json.dumps(meta)[:800])
            self.ended = True
        tc = find_key(meta, ["task_complete"], lambda v: isinstance(v, bool))
        if tc:
            if not self.task_complete:
                log("task_complete reported at steps", self.steps_used)
            self.task_complete = True
        lim = find_key(meta, ["episode_limits", "limits"])
        if isinstance(lim, dict):
            for k in ("remaining_steps", "steps_remaining", "remaining"):
                if _is_num(lim.get(k)):
                    self.step_remaining = lim.get(k)
            for k in ("max_steps", "step_limit", "steps", "limit"):
                if _is_num(lim.get(k)):
                    self.step_limit = lim.get(k)

    def observe(self):
        res = self.call("rmbench_observe")
        o = parse_reply(res)
        self.n_obs += 1
        if self.n_obs == 1:
            try:
                log("first observe meta:", json.dumps(o.meta)[:4000])
                log("first observe images:", [(im["label"], im["mode"], None if im["rgb"] is None else im["rgb"].shape) for im in o.images])
                log("text blocks:", len(o.raw_texts), [t[:200] for t in o.raw_texts[1:4]])
            except Exception:
                pass
        self._scan_meta(o.meta)
        self.last_obs = o
        return o

    def step_id(self, obs):
        m = obs.meta
        for names in (["step_id", "observation_step_id"], ["step_index", "step"]):
            v = find_key(m, names, _is_num)
            if v is not None:
                return int(v)
        return self.steps_used

    # ---------------------------------------------------------- state
    def state_vec(self, obs):
        m = obs.meta
        cands = []
        for path, v in walk(m):
            if _num_list(v, 14):
                pri = 0 if any(("state" in p.lower() or "proprio" in p.lower()) for p in path) else 1
                cands.append((pri, len(path), path, v))
        if cands:
            cands.sort(key=lambda c: (c[0], c[1]))
            return np.array(cands[0][3], float), "vec14"
        return None, None

    def _named_state(self, obs):
        """Fallback: named fields like left_ee_position / left.position."""
        m = obs.meta
        out = {}
        for arm in ("left", "right"):
            pos = rot = grip = None
            for path, v in walk(m):
                p = "/".join(path).lower()
                if arm not in p:
                    continue
                if pos is None and _num_list(v, 3) and ("pos" in p or "xyz" in p or "translation" in p):
                    pos = np.array(v, float)
                elif rot is None and _num_list(v, 3) and ("rot" in p or "axis" in p or "orient" in p or "aa" in path[-1].lower()):
                    rot = rotvec_to_R(v)
                elif rot is None and _num_list(v, 4) and ("quat" in p or "orient" in p or "rot" in p):
                    rot = quat_wxyz_to_R(v)
                elif grip is None and _is_num(v) and "grip" in p:
                    grip = float(v)
            if pos is None or rot is None:
                return None
            out[arm] = (pos, rot, grip if grip is not None else 1.0)
        return out

    def resolve_layout(self, s):
        if self.state_names:
            try:
                idx = {}
                for arm in ("left", "right"):
                    ii = [i for i, n in enumerate(self.state_names) if arm in n.lower()]
                    g = [i for i in ii if "grip" in n_lower(self.state_names[i])]
                    rest = [i for i in ii if i not in g]
                    if len(rest) == 6 and len(g) == 1:
                        idx[arm] = (rest[:3], rest[3:6], g[0])
                if len(idx) == 2:
                    self.layout = idx
                    log("layout from names:", idx)
                    return
            except Exception as e:
                log("layout-from-names failed", e)
        A = {"left": ([0, 1, 2], [3, 4, 5], 6), "right": ([7, 8, 9], [10, 11, 12], 13)}
        B = {"left": ([0, 1, 2], [3, 4, 5], 12), "right": ([6, 7, 8], [9, 10, 11], 13)}
        best = None
        for name, L in (("A", A), ("B", B)):
            err = 0
            for arm in ("left", "right"):
                err += np.linalg.norm(s[L[arm][0]] - DEMO_HOME[arm][0])
                g = s[L[arm][2]]
                if not (-0.05 <= g <= 1.2):
                    err += 1.0
            if best is None or err < best[0]:
                best = (err, name, L)
        self.layout = best[2]
        log(f"layout {best[1]} chosen, home error {best[0]:.3f}")

    def arm_state(self, obs=None):
        obs = obs or self.observe()
        s, kind = self.state_vec(obs)
        if s is not None:
            if self.layout is None:
                self.resolve_layout(s)
            out = {}
            for arm in ("left", "right"):
                pi, ri, gi = self.layout[arm]
                out[arm] = (s[pi].copy(), rotvec_to_R(s[ri]), float(s[gi]))
            return out
        named = self._named_state(obs)
        if named is not None:
            return named
        raise RuntimeError("cannot parse state from observation: " + json.dumps(obs.meta)[:1500])

    def init_home(self):
        st = self.arm_state(self.observe())
        for arm in ("left", "right"):
            p, R, g = st[arm]
            self.home[arm] = (p.copy(), R.copy())
            dp, dq = DEMO_HOME[arm]
            Rd = quat_wxyz_to_R(dq)
            # constant body-frame rotation offset between live and demo conventions
            self.R_corr[arm] = Rd.T @ R
            off = p - dp
            if np.linalg.norm(off) > 0.01:
                if np.linalg.norm(off) < 0.25:
                    self.tcp_local[arm] = Rd.T @ off
                    log(f"{arm}: home offset {off.round(3)} -> TCP local offset {self.tcp_local[arm].round(3)}")
                else:
                    self.pos_offset[arm] = off
                    log(f"{arm}: home offset {off.round(3)} large -> world translation offset")
            log(f"{arm} home live p={p.round(3)} rotvec={R_to_rotvec(R).round(3)} grip={g:.3f}; R_corr angle={np.linalg.norm(R_to_rotvec(self.R_corr[arm])):.3f}")
        return st

    def demo_to_live(self, arm, p_demo, q_demo):
        """Convert a demo-frame (world pos, wxyz quat) EE target to the live state frame."""
        Rd = quat_wxyz_to_R(q_demo)
        R = Rd @ self.R_corr[arm]
        p = np.asarray(p_demo, float) + self.pos_offset[arm]
        if self.tcp_local[arm] is not None:
            p = p + Rd @ self.tcp_local[arm]
        return p, R

    # ---------------------------------------------------------- stepping
    def send(self, rows):
        if self.ended:
            return None
        rows = [[float(max(-1.0, min(1.0, x))) for x in r] for r in rows]
        res = self.call("rmbench_step", actions=rows)
        self.steps_used += len(rows)
        o = parse_reply(res)
        self._scan_meta(o.meta)
        if self.steps_used <= len(rows):
            log("first step reply meta:", json.dumps(o.meta)[:2500])
        self.last_obs = o
        return o

    def _row(self, arm_cmds):
        row = []
        for arm in ("left", "right"):
            d = arm_cmds.get(arm)
            if d is None:
                d = np.zeros(6)
            row += list(d[:3]) + list(d[3:6]) + [self.grip_cmd[arm]]
        return row

    def current(self):
        o = self.last_obs
        try:
            if o is not None:
                return self.arm_state(o)
        except Exception:
            pass
        return self.arm_state(self.observe())

    def fresh_state(self):
        return self.arm_state(self.observe())

    def move(self, targets, vmax=0.5, wmax=0.4, tol=0.004, rtol=0.04, max_iter=25, chunk=4, label=""):
        """targets: arm -> (p, R) in live frame. Closed-loop P motion. Returns final errors."""
        errs = {}
        last_err = None
        stall = 0
        for it in range(max_iter):
            if self.ended:
                break
            st = self.fresh_state()
            cmds = {}
            n_need = 1
            done = True
            errs = {}
            for arm, (pt, Rt) in targets.items():
                p, R, g = st[arm]
                dp = pt - p
                dr = R_to_rotvec(Rt @ R.T)
                errs[arm] = (float(np.linalg.norm(dp)), float(np.linalg.norm(dr)))
                if errs[arm][0] > tol or errs[arm][1] > rtol:
                    done = False
                n_pos = math.ceil(np.linalg.norm(dp) / (POS_SCALE * vmax))
                n_rot = math.ceil(np.linalg.norm(dr) / (ROT_SCALE * wmax))
                n_need = max(n_need, n_pos, n_rot)
                cmds[arm] = (dp, dr)
            if done:
                break
            tot = sum(e[0] + 0.1 * e[1] for e in errs.values())
            if last_err is not None and tot > last_err - 0.0005:
                stall += 1
            else:
                stall = 0
            last_err = tot
            if stall >= 4:
                log(f"move[{label}] stalled at errs {errs}")
                break
            n_send = max(1, min(chunk, n_need))
            rows = []
            for k in range(n_send):
                ac = {}
                for arm, (dp, dr) in cmds.items():
                    # per-step delta so that n_need steps reach the target
                    ac[arm] = np.concatenate([dp / n_need / POS_SCALE, dr / n_need / ROT_SCALE])
                rows.append(self._row(ac))
            self.send(rows)
        log(f"move[{label}] iters={it + 1} errs={ {a: (round(e[0], 4), round(e[1], 3)) for a, e in errs.items()} } steps={self.steps_used}")
        return errs

    def gripper(self, arm, close, n=10, hold_targets=None):
        self.grip_cmd[arm] = 1.0 if close else -1.0
        rows = [self._row({}) for _ in range(n)]
        self.send(rows)
        st = self.fresh_state()
        log(f"gripper {arm} {'close' if close else 'open'}: opening now {st[arm][2]:.3f} steps={self.steps_used}")
        return st[arm][2]


def n_lower(s):
    return s.lower()

"""Defensive wrapper around the MCP robot tools (reply formats are parsed generically)."""
import base64
import io
import json
import math
import os
import time

import numpy as np

HOME = np.array([-0.0605, 0.0, 0.5211])
POS_SCALE = 0.05
ROT_SCALE = 0.5


def _log_path():
    d = "/workspace/output"
    try:
        os.makedirs(d, exist_ok=True)
    except Exception:
        pass
    return os.path.join(d, "controller_log.jsonl")


class Logger:
    def __init__(self):
        self.path = _log_path()
        self.t0 = time.time()

    def __call__(self, kind, **kw):
        rec = {"t": round(time.time() - self.t0, 2), "kind": kind}
        rec.update(kw)
        try:
            line = json.dumps(rec, default=_jsonable)
        except Exception:
            line = json.dumps({"t": rec["t"], "kind": kind, "repr": repr(kw)[:2000]})
        try:
            with open(self.path, "a") as f:
                f.write(line + "\n")
        except Exception:
            pass
        try:
            print(line[:1500], flush=True)
        except Exception:
            pass


def _jsonable(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return repr(o)


def decode_image(data_b64):
    try:
        from PIL import Image
        raw = base64.b64decode(data_b64)
        im = Image.open(io.BytesIO(raw))
        if im.mode not in ("RGB", "RGBA"):
            return None, im.mode
        a = np.asarray(im.convert("RGB"))
        return a, "RGB"
    except Exception as e:  # noqa
        return None, "err:" + repr(e)[:100]


def load_image_file(path):
    try:
        from PIL import Image
        im = Image.open(path)
        if im.mode not in ("RGB", "RGBA"):
            return None
        return np.asarray(im.convert("RGB"))
    except Exception:
        return None


def wood_frac(img):
    a = img[..., :3].astype(int)
    R, G, B = a[..., 0], a[..., 1], a[..., 2]
    return float(((R > G + 20) & (G > B + 10) & (R - B > 50) & (R > 90)).mean())


def is_scene(img):
    return wood_frac(img) > 0.25


def is_wrist(img):
    a = img[..., :3].astype(int)
    sat = a.max(-1) - a.min(-1)
    return float((sat < 30)[216:].mean()) > 0.1


def _is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _walk(obj, path=()):
    yield path, obj
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _walk(v, path + (str(k),))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _walk(v, path + (str(i),))


def plausible_state(s):
    if s is None or len(s) != 8:
        return False
    p = s[:3]
    if not (abs(p[0]) < 1.5 and abs(p[1]) < 1.5 and -0.2 < p[2] < 1.5):
        return False
    if not all(-0.01 <= f <= 1.05 for f in s[6:8]):
        return False
    if not all(abs(v) < 7 for v in s[3:6]):
        return False
    return True


def find_state(obj):
    """Locate an 8-D state [x,y,z, rx,ry,rz, f1,f2] in a parsed JSON reply."""
    cands = []
    for path, v in _walk(obj):
        if isinstance(v, list) and len(v) == 8 and all(_is_num(x) for x in v):
            key = "/".join(path).lower()
            score = 0
            if "state" in key or "proprio" in key:
                score += 2
            if "action" in key or "layout" in key or "limit" in key:
                score -= 3
            if plausible_state(v):
                cands.append((score, len(path), [float(x) for x in v], key))
        if isinstance(v, dict):
            # dict form: position/orientation/gripper keys
            pos = ori = fing = None
            for k, x in v.items():
                kl = str(k).lower()
                if isinstance(x, list) and all(_is_num(y) for y in x):
                    if len(x) == 3 and pos is None and ("pos" in kl or "xyz" in kl or "translation" in kl) and "target" not in kl:
                        pos = x
                    elif len(x) == 3 and ori is None and ("ori" in kl or "axis" in kl or "rot" in kl or "aa" == kl):
                        ori = x
                    elif len(x) == 2 and fing is None and ("finger" in kl or "grip" in kl):
                        fing = x
                    elif len(x) == 1 and fing is None and ("finger" in kl or "grip" in kl):
                        fing = [x[0] / 2, x[0] / 2]
            if pos is not None and ori is not None:
                s = [float(y) for y in list(pos) + list(ori) + list(fing if fing is not None else [0.04, 0.04])]
                if plausible_state(s):
                    cands.append((1 + (fing is not None), len(path), s, "/".join(path) + "{dict}"))
    if not cands:
        return None, None
    cands.sort(key=lambda c: (-c[0], c[1]))
    return cands[0][2], cands[0][3]


def find_flag(obj, names):
    for path, v in _walk(obj):
        if path and path[-1].lower() in names and isinstance(v, bool):
            if v:
                return True
    return False


def find_number(obj, names):
    for path, v in _walk(obj):
        if path and path[-1].lower() in names and _is_num(v):
            return float(v)
    return None


def find_strings(obj, suffixes=(".png", ".jpg", ".jpeg")):
    out = []
    for path, v in _walk(obj):
        if isinstance(v, str) and v.lower().endswith(suffixes):
            out.append(v)
    return out


def rodrigues(v):
    v = np.asarray(v, float)
    th = np.linalg.norm(v)
    if th < 1e-9:
        return np.eye(3)
    k = v / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def yaw_from_orientation(v):
    """Yaw of gripper x-axis for a downward gripper. Accepts axis-angle (preferred) or rpy."""
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    # rpy-looking: roll ~ +-pi, pitch ~ 0, yaw = v[2]; axis-angle downward has |v|~pi, v[2]~0
    if abs(abs(v[0]) - math.pi) < 0.15 and abs(v[1]) < 0.15 and abs(v[2]) > 0.15 and abs(n - math.pi) > 0.05:
        return float(v[2]), "rpy"
    R = rodrigues(v)
    return float(math.atan2(R[1, 0], R[0, 0])), "aa"


def wrap(a, period=2 * math.pi):
    return (a + period / 2) % period - period / 2


class EpisodeEnded(Exception):
    pass


class Robot:
    def __init__(self, ctx, log):
        self.ctx = ctx
        self.log = log
        self.state = None
        self.state_key = None
        self.front = None
        self.wrist = None
        self.extra_images = []
        self.ended = False
        self.success = False
        self.steps = 0
        self.ncalls = 0
        self.rot_sign = 1.0
        self.grip_close = 1.0   # tool doc: +1 closes, -1 opens
        self.pos_offset = np.zeros(3)
        self.last_json = None
        self.ori_mode = None
        self.max_steps = 1000
        self.virtual = False
        self.yaw_offset = 0.0
        self.remaining = None
        self.f_open = 0.08

    # ---------------- parsing -----------------
    def _parse(self, reply, tag):
        js = None
        texts = []
        imgs = []
        for b in (reply or {}).get("content", []) or []:
            t = b.get("type")
            if t == "text":
                texts.append(b.get("text", ""))
                if js is None:
                    try:
                        js = json.loads(b.get("text", ""))
                    except Exception:
                        js = None
            elif t == "image":
                a, mode = decode_image(b.get("data", ""))
                imgs.append((a, mode))
        if js is None:
            sc = (reply or {}).get("structuredContent")
            if isinstance(sc, dict):
                js = sc
        self.last_json = js
        rgb = [a for a, m in imgs if a is not None and a.ndim == 3 and a.shape[0] >= 64 and is_scene(a)]
        info = {"n_text": len(texts), "n_img": len(imgs), "modes": [m for _, m in imgs][:12],
                "n_rgb": len(rgb)}
        if js is not None:
            st, key = find_state(js)
            if st is not None:
                self._set_state(st, key)
            if find_flag(js, {"episode_ended"}):
                self.ended = True
            if find_flag(js, {"task_complete", "success", "is_success"}):
                self.success = True
            rem = find_number(js, {"remaining_steps", "steps_remaining", "remaining", "remaining_native_steps"})
            if rem is not None:
                self.remaining = rem
        if rgb:
            fr = [a for a in rgb if not is_wrist(a)]
            wr = [a for a in rgb if is_wrist(a)]
            # The current frame is normally the last front / wrist image of the reply.
            if fr:
                self.front = fr[-1]
            if wr:
                self.wrist = wr[-1]
            if len(rgb) > 2:
                self.extra_images = rgb
        info["ended"] = self.ended
        return js, texts, info

    def _set_state(self, st, key):
        if self.virtual:
            return
        self.state = np.array(st, float)
        self.state_key = key

    def enable_virtual(self):
        """No parsable state: dead-reckon from commanded deltas starting at home."""
        self.virtual = True
        self.state = np.array([HOME[0], HOME[1], HOME[2], math.pi, 0.0, 0.0, 0.04, 0.04])
        self.state_key = "virtual"

    def _virtual_update(self, rows):
        for r in rows:
            self.state[:3] += np.array(r[:3]) * POS_SCALE
            y = yaw_from_orientation(self.state[3:6])[0] + r[5] * ROT_SCALE
            self.state[3:6] = [math.pi * math.cos(y / 2), math.pi * math.sin(y / 2), 0.0]
            if r[6] * self.grip_close > 0:
                self.state[6:8] = 0.02
            else:
                self.state[6:8] = 0.04

    # ---------------- accessors -----------------
    @property
    def pos(self):
        return self.state[:3] - self.pos_offset

    @property
    def yaw(self):
        y, mode = yaw_from_orientation(self.state[3:6])
        self.ori_mode = mode
        return wrap(y - self.yaw_offset)

    @property
    def fingers(self):
        return float(self.state[6] + self.state[7])

    # ---------------- calls -----------------
    def call(self, tool, **kw):
        self.ncalls += 1
        return self.ctx.call(tool, **kw)

    def observe(self, tag="observe"):
        r = self.call("robomme_observe")
        js, texts, info = self._parse(r, tag)
        return r, js, texts, info

    def status(self):
        try:
            r = self.call("robomme_status")
            js, texts, info = self._parse(r, "status")
            return js, texts
        except Exception as e:
            self.log("status_error", err=repr(e)[:300])
            return None, []

    def step(self, rows):
        if self.ended:
            raise EpisodeEnded()
        rows = [[float(max(-1.0, min(1.0, x))) for x in r] for r in rows]
        before = None if self.state is None else self.state.copy()
        r = self.call("robomme_step", actions=rows)
        self.steps += len(rows)
        js, texts, info = self._parse(r, "step")
        if self.virtual:
            self._virtual_update(rows)
        elif self.state is None or (before is not None and np.allclose(before, self.state) and not self.ended):
            # state may not be in the step reply; ask explicitly
            try:
                self.observe("post_step")
            except Exception as e:
                self.log("observe_error", err=repr(e)[:300])
        if self.ended or self.success:
            raise EpisodeEnded()
        return js

    # ---------------- motion -----------------
    def row(self, dpos, dyaw, grip):
        return [dpos[0] / POS_SCALE, dpos[1] / POS_SCALE, dpos[2] / POS_SCALE,
                0.0, 0.0, self.rot_sign * dyaw / ROT_SCALE, grip]

    def hold(self, grip, n):
        for _ in range(n):
            self.step([self.row(np.zeros(3), 0.0, grip)])

    def move_to(self, xyz, yaw=None, grip=-1.0, vmax=0.015, rmax=0.15, tol=0.004, ytol=0.03,
                max_iter=80, label=""):
        xyz = np.asarray(xyz, float).copy()
        xyz[2] = max(xyz[2], 0.003)
        yerr_hist = []
        flips = 0
        hist = []
        for it in range(max_iter):
            err = xyz - self.pos
            yerr = 0.0 if yaw is None else wrap(yaw - self.yaw)
            dist = float(np.linalg.norm(err))
            if dist < tol and abs(yerr) < ytol:
                return True
            hist.append(dist + 0.1 * abs(yerr))
            if len(hist) > 6 and min(hist[-6:]) > min(hist[:-6]) - 0.001:
                self.log("move_stall", label=label, target=xyz, pos=self.pos, yaw=self.yaw, want_yaw=yaw,
                         dist=dist, yerr=yerr)
                return False
            # per-step command
            if dist > vmax:
                d = err / dist * vmax
            else:
                d = err.copy()
            dr = float(np.clip(yerr, -rmax, rmax))
            if abs(yerr) < 0.01:
                dr = 0.0
            # batch several identical rows while far from the goal
            k = 1
            if dist > 4 * vmax and abs(yerr) < 3 * rmax:
                k = int(min(4, max(1, (dist * 0.6) // vmax)))
            if abs(yerr) > 3 * rmax and dist <= 4 * vmax:
                k = int(min(3, max(1, abs(yerr) * 0.6 // rmax)))
            self.step([self.row(d, dr, grip)] * k)
            # rotation-direction self check
            if yaw is not None and abs(yerr) > 0.15:
                ne = abs(wrap(yaw - self.yaw))
                yerr_hist.append(ne - abs(yerr))
                if len(yerr_hist) >= 3 and all(h > 0.02 for h in yerr_hist[-3:]) and flips < 1:
                    self.rot_sign *= -1
                    flips += 1
                    yerr_hist = []
                    self.log("rot_sign_flip", label=label, rot_sign=self.rot_sign)
        self.log("move_timeout", label=label, target=xyz, pos=self.pos, yaw=self.yaw, want_yaw=yaw)
        return False

    def gripper_wait(self, grip, n_max=12, n_min=4):
        """Hold pose while the gripper moves; stop once the fingers settle."""
        prev = None
        for i in range(n_max):
            self.step([self.row(np.zeros(3), 0.0, grip)])
            f = self.fingers
            if i + 1 >= n_min and prev is not None and abs(f - prev) < 0.0007:
                break
            prev = f
        return self.fingers

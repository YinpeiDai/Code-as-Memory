"""T02_ButterPopcornBasket controller.

Task: pick the butter into the (back) basket, then the popcorn into the same basket.

Pipeline (transition table):
  PERCEIVE   home-pose wrist image -> butter / popcorn / basket xy (clamped to nominal)
  PICK(obj)  -> ok: PLACE(obj) | miss: HOME+re-perceive then PICK(obj) (<=3 tries) | timeout: same
  PLACE(obj) -> ok: next object / DONE | dropped while carrying: HOME+re-perceive, PICK(obj)
  DONE       hold until the episode ends (task_complete) or a short timeout, then return
If the robot state cannot be parsed from the replies, FALLBACK replays a median demo open-loop.

All targets come from the current episode's home-pose images; constants are nominal
values from 50 demonstrations (object positions vary by +-5 mm there).
"""
import base64
import io
import json
import math
import os
import struct
import time
import traceback
import zlib
from pathlib import Path

import numpy as np

import vision

VERSION = "v1"
HERE = Path(__file__).resolve().parent

# ---- tunables (from 50 demos; see memory/PROGRESS.md) ----
GRASP_Z = 0.433          # tcp z at grasp, identical in all 50 demos for both objects
PREGRASP_Z = 0.475       # align xy here before the vertical descent
TRANSIT_Z = 0.80         # carry height (basket rims ~0.56, demo carried at 0.76-0.83)
RELEASE_Z = 0.655        # tcp z at release above basket, identical in all demos
NOM_BUTTER = np.array([-0.0210, -0.0180])
NOM_POP = np.array([-0.0192, -0.2377])
NOM_BASKET = np.array([-0.0196, 0.1985])
CLAMP_M = 0.030          # perception corrections beyond this are rejected (demos: <=6 mm)
TARGET_AA = np.array([math.pi, 0.0, 0.0])
HOME_POS = np.array([-0.05846, 0.0, 0.67128])
HOME_AA = np.array([3.14034, 0.00077, -0.08922])
HOLD_MIN_W, HOLD_MAX_W = 0.008, 0.070   # finger gap while holding (demo 0.039 / 0.042)
OPEN_W = 0.070

# perception maps fitted on the 50 demo home frames (LOO max error ~1.5 mm)
POP_CX = (2.88487635e-05, -1.97411095e-03, 2.24592505e-01)   # x = a*u + b*v + c
POP_CY = (-2.60184178e-03, -1.25103920e-04, 3.46957270e-01)
BUTTER_PX_NOM = (135.5, 126.5)
BASKET_CX = None  # filled from data file
BASKET_CY = None

LOG_PATH = Path("/workspace/output/controller_log.txt")
_log_fh = None


def log(*parts):
    global _log_fh
    line = "[%s %.1f] " % (VERSION, time.time() % 100000) + " ".join(str(p) for p in parts)
    try:
        print(line, flush=True)
    except Exception:
        pass
    try:
        if _log_fh is None:
            LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            _log_fh = open(LOG_PATH, "a")
        _log_fh.write(line + "\n")
        _log_fh.flush()
    except Exception:
        pass


# ---------------------------------------------------------------- rotations
def aa2R(a):
    a = np.asarray(a, dtype=float)
    th = float(np.linalg.norm(a))
    if th < 1e-9:
        return np.eye(3)
    k = a / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def R2aa(R):
    c = float(np.clip((np.trace(R) - 1) / 2, -1, 1))
    th = math.acos(c)
    if th < 1e-9:
        return np.zeros(3)
    if th > math.pi - 1e-3:
        w, v = np.linalg.eigh((R + R.T) / 2)
        ax = v[:, int(np.argmax(w))]
        # sign: align with the antisymmetric part when available
        s = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
        if float(ax @ s) < 0:
            ax = -ax
        return ax * th
    return th / (2 * math.sin(th)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def quat2aa(q):
    q = np.asarray(q, dtype=float)
    # assume xyzw (robosuite)
    x, y, z, w = q
    n = math.sqrt(x * x + y * y + z * z)
    if n < 1e-9:
        return np.zeros(3)
    ang = 2 * math.atan2(n, w)
    return np.array([x, y, z]) / n * ang


def rot_err_world(cur_aa, tgt_aa):
    return R2aa(aa2R(tgt_aa) @ aa2R(cur_aa).T)


# ---------------------------------------------------------------- PNG decode
def _png_pure(data):
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    pos = 8
    idat = b""
    w = h = bd = ct = None
    while pos < len(data):
        ln = struct.unpack(">I", data[pos:pos + 4])[0]
        typ = data[pos + 4:pos + 8]
        body = data[pos + 8:pos + 8 + ln]
        pos += 12 + ln
        if typ == b"IHDR":
            w, h, bd, ct = struct.unpack(">IIBB", body[:10])
        elif typ == b"IDAT":
            idat += body
        elif typ == b"IEND":
            break
    if bd != 8 or ct not in (0, 2, 6):
        return None
    ch = {0: 1, 2: 3, 6: 4}[ct]
    raw = zlib.decompress(idat)
    stride = w * ch
    out = np.zeros((h, stride), dtype=np.int32)
    prev = np.zeros(stride, dtype=np.int32)
    p = 0
    for r in range(h):
        ft = raw[p]
        line = np.frombuffer(raw, dtype=np.uint8, count=stride, offset=p + 1).astype(np.int32)
        p += 1 + stride
        if ft == 0:
            cur = line
        elif ft == 2:
            cur = (line + prev) & 255
        else:
            cur = np.zeros(stride, dtype=np.int32)
            lst = line.tolist()
            pv = prev.tolist()
            c = [0] * stride
            for i in range(stride):
                a = c[i - ch] if i >= ch else 0
                if ft == 1:
                    c[i] = (lst[i] + a) & 255
                elif ft == 3:
                    c[i] = (lst[i] + ((a + pv[i]) >> 1)) & 255
                else:
                    b = pv[i]
                    cc = pv[i - ch] if i >= ch else 0
                    pp = a + b - cc
                    pa, pb, pc = abs(pp - a), abs(pp - b), abs(pp - cc)
                    pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else cc)
                    c[i] = (lst[i] + pr) & 255
            cur = np.array(c, dtype=np.int32)
        out[r] = cur
        prev = cur
    img = out.reshape(h, w, ch).astype(np.uint8)
    if ch == 1:
        img = np.repeat(img, 3, axis=2)
    return img[:, :, :3]


def decode_image(b64):
    try:
        data = base64.b64decode(b64)
    except Exception:
        return None
    try:
        from PIL import Image
        im = Image.open(io.BytesIO(data))
        if im.mode not in ("RGB", "RGBA", "L", "P"):
            return None  # e.g. 16-bit depth
        return np.array(im.convert("RGB"))
    except Exception:
        pass
    try:
        return _png_pure(data)
    except Exception:
        return None


# ---------------------------------------------------------------- reply parsing
def parse_meta(result):
    meta = {}
    if isinstance(result, dict):
        sc = result.get("structuredContent")
        if isinstance(sc, dict):
            meta.update(sc)
        for blk in result.get("content", []) or []:
            if isinstance(blk, dict) and blk.get("type") == "text":
                try:
                    d = json.loads(blk.get("text", ""))
                    if isinstance(d, dict):
                        for k, v in d.items():
                            meta.setdefault(k, v)
                except Exception:
                    pass
    return meta


def image_blocks(result):
    out = []
    if isinstance(result, dict):
        for blk in result.get("content", []) or []:
            if isinstance(blk, dict) and blk.get("type") == "image" and blk.get("data"):
                out.append(blk)
    return out


def _is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def numeric_leaves(obj, path=(), depth=0):
    """Yield (path, list_of_floats) for every list of numbers in a JSON object."""
    if depth > 8:
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in ("data",) and isinstance(v, str):
                continue
            yield from numeric_leaves(v, path + (k,), depth + 1)
    elif isinstance(obj, list):
        if obj and len(obj) <= 64 and all(_is_num(x) for x in obj):
            yield path, [float(x) for x in obj]
        elif len(obj) <= 64:
            for i, v in enumerate(obj):
                yield from numeric_leaves(v, path + (i,), depth + 1)


def get_path(obj, path):
    for p in path:
        if isinstance(obj, dict):
            if p not in obj:
                return None
            obj = obj[p]
        elif isinstance(obj, list):
            if not isinstance(p, int) or p >= len(obj):
                return None
            obj = obj[p]
        else:
            return None
    return obj


def find_flag(meta, names):
    """Return True if any key in names is truthy anywhere in meta (shallow-ish search)."""
    stack = [(meta, 0)]
    while stack:
        o, d = stack.pop()
        if isinstance(o, dict):
            for k, v in o.items():
                if k in names and v is True:
                    return True
                if isinstance(v, (dict, list)) and d < 4:
                    stack.append((v, d + 1))
        elif isinstance(o, list) and d < 4:
            for v in o[:64]:
                if isinstance(v, (dict, list)):
                    stack.append((v, d + 1))
    return False


class StateLayout:
    """Discovers where the 8-D state lives in the reply, by matching the known home pose."""

    def __init__(self):
        self.kind = None
        self.paths = {}
        self.wscale = 1.0

    def discover(self, meta, at_home=True):
        leaves = list(numeric_leaves(meta))
        best = None
        for path, v in leaves:
            if len(v) >= 8:
                for off in range(0, len(v) - 7):
                    p = np.array(v[off:off + 3])
                    f = np.array(v[off + 6:off + 8])
                    dpos = np.linalg.norm(p - HOME_POS) if at_home else (0.0 if 0.2 < p[2] < 1.4 else 9)
                    fok = abs(abs(f[0]) - 0.0387) < 0.006 and abs(abs(f[1]) - 0.0387) < 0.006 if at_home else True
                    o = np.array(v[off + 3:off + 6])
                    try:
                        aok = np.linalg.norm(rot_err_world(o, HOME_AA)) < 0.1
                    except Exception:
                        aok = False
                    name_bonus = -0.01 if any("state" in str(x).lower() for x in path) else 0.0
                    if dpos < 0.03 and (fok or aok):
                        sc = dpos + name_bonus + 0.001 * off + (0 if fok else 0.005)
                        if best is None or sc < best[0]:
                            best = (sc, path, off)
        if best is not None:
            self.kind = "vec"
            self.paths = {"vec": best[1], "off": best[2]}
            v = get_path(meta, best[1])
            raw_w = abs(float(v[best[2] + 6])) + abs(float(v[best[2] + 7]))
            if at_home and raw_w > 1e-4 and abs(raw_w - 0.07746) > 0.006:
                self.wscale = 0.07746 / raw_w
                log("finger units differ; width scale", self.wscale)
            log("state layout: vector at", best[1], "offset", best[2])
            return True
        # separate fields
        pos = fing = ori = None
        for path, v in leaves:
            if len(v) == 3 and np.linalg.norm(np.array(v) - HOME_POS) < 0.03 and pos is None:
                pos = path
        for path, v in leaves:
            if len(v) == 2 and abs(abs(v[0]) - 0.0387) < 0.006 and abs(abs(v[1]) - 0.0387) < 0.006 and fing is None:
                fing = path
        for path, v in leaves:
            if path == pos:
                continue
            if len(v) == 3 and abs(np.linalg.norm(v) - math.pi) < 0.2 and ori is None:
                ori = ("aa", path)
            if len(v) == 4 and ori is None and abs(np.linalg.norm(v) - 1) < 1e-3:
                ori = ("quat", path)
        if pos is not None:
            self.kind = "fields"
            self.paths = {"pos": pos, "fing": fing, "ori": ori}
            log("state layout: fields", self.paths)
            return True
        log("state layout NOT found; leaves:", [(p, len(v)) for p, v in leaves][:40])
        return False

    def read(self, meta):
        """Return dict(pos, aa, width) or None."""
        try:
            if self.kind == "vec":
                v = get_path(meta, self.paths["vec"])
                if not isinstance(v, list):
                    return None
                o = self.paths["off"]
                v = [float(x) for x in v[o:o + 8]]
                return {"pos": np.array(v[0:3]), "aa": np.array(v[3:6]),
                        "width": (abs(v[6]) + abs(v[7])) * self.wscale}
            if self.kind == "fields":
                p = get_path(meta, self.paths["pos"])
                if not isinstance(p, list):
                    return None
                st = {"pos": np.array([float(x) for x in p[:3]]), "aa": None, "width": None}
                if self.paths.get("fing"):
                    f = get_path(meta, self.paths["fing"])
                    if isinstance(f, list) and len(f) >= 2:
                        st["width"] = abs(float(f[0])) + abs(float(f[1]))
                if self.paths.get("ori"):
                    kind, path = self.paths["ori"]
                    o = get_path(meta, path)
                    if isinstance(o, list):
                        st["aa"] = np.array(o[:3], dtype=float) if kind == "aa" else quat2aa(o[:4])
                return st
        except Exception as e:
            log("state read error", repr(e))
        return None


# ---------------------------------------------------------------- robot wrapper
class EpisodeOver(Exception):
    pass


class Robot:
    def __init__(self, ctx, t_start):
        self.ctx = ctx
        self.t_start = t_start
        self.layout = StateLayout()
        self.state = None
        self.meta = {}
        self.last_result = None
        self.ended = False
        self.success = False
        self.steps = 0
        self.calls = 0
        self.last_rows = []

    def _ingest(self, result):
        self.last_result = result
        meta = parse_meta(result)
        self.meta = meta
        if find_flag(meta, {"task_complete"}):
            self.success = True
        if find_flag(meta, {"episode_ended"}):
            self.ended = True
        st = self.layout.read(meta) if self.layout.kind else None
        if st is not None:
            self.state = st
        return st

    def observe(self):
        r = self.ctx.call("arena_observe")
        self.calls += 1
        return self._ingest(r)

    def step(self, rows):
        if self.ended:
            raise EpisodeOver()
        rows = [[float(np.clip(x, -1, 1)) for x in row] for row in rows]
        r = self.ctx.call("arena_step", actions=rows)
        self.calls += 1
        self.steps += len(rows)
        self.last_rows = rows
        st = self._ingest(r)
        if st is None and not self.ended:
            st = self.observe()
        if self.ended:
            raise EpisodeOver()
        return st

    def images(self):
        """Decode the images of the last reply and classify them as wrist / agentview."""
        refs = np.load(HERE / "refs.npz")
        out = {}
        best = {"wrist": (1e18, None), "agent": (1e18, None)}
        for blk in image_blocks(self.last_result):
            img = decode_image(blk["data"])
            if img is None or img.ndim != 3 or img.shape[0] != 256 or img.shape[1] != 256:
                continue
            th = img.reshape(32, 8, 32, 8, 3).mean((1, 3))
            for k in ("wrist", "agent"):
                d = float(np.abs(th - refs[k]).mean())
                if d < best[k][0]:
                    best[k] = (d, img)
        for k, (d, img) in best.items():
            log("image match", k, "dist %.1f" % d)
            if img is not None and d < 40:
                out[k] = img
        return out


# ---------------------------------------------------------------- motion
# ARX model of one translational axis per native step (fitted on demos, y/z axes):
# d_t = A1 d_{t-1} + A2 d_{t-2} + B0 u_t + B1 u_{t-1}, u = action * 0.05
A1, A2, B0, B1 = 0.67, -0.13, 0.108, 0.010
KR = 1.0  # rotation P gain (expert used ~4 with per-step feedback)


class Mover:
    def __init__(self, robot):
        self.rb = robot
        self.vel = np.zeros(3)
        self.rvel = np.zeros(3)

    def pos(self):
        return self.rb.state["pos"]

    def _step(self, rows):
        p0 = self.pos().copy()
        e0 = self.rot_err(TARGET_AA)
        self.rb.step(rows)
        n = len(rows)
        self.vel = (self.pos() - p0) / n
        self.rvel = np.clip((e0 - self.rot_err(TARGET_AA)) / n, -0.05, 0.05)

    def width(self):
        return self.rb.state.get("width")

    def rot_err(self, tgt_aa):
        aa = self.rb.state.get("aa")
        if aa is None or tgt_aa is None:
            return np.zeros(3)
        e = rot_err_world(aa, tgt_aa)
        if not np.all(np.isfinite(e)) or np.linalg.norm(e) > 0.6:  # implausible -> do not rotate
            return np.zeros(3)
        return e

    def plan(self, target, n, kp, vmax, grip, tgt_aa):
        """n action rows by predictive P control on the ARX model (translation and rotation)."""
        p = self.pos().copy()
        d1 = self.vel.copy()
        d2 = self.vel.copy()
        u1 = np.zeros(3)
        e = self.rot_err(tgt_aa)
        r1 = self.rvel.copy()
        r2 = self.rvel.copy()
        w1 = np.zeros(3)
        rows = []
        for _ in range(n):
            err = target - p
            a = kp * err / 0.05
            m = float(np.max(np.abs(a)))
            if m > vmax:
                a = a * (vmax / m)
            u = a * 0.05
            d = A1 * d1 + A2 * d2 + B0 * u + B1 * u1
            p = p + d
            d2, d1, u1 = d1, d, u
            ra = np.clip(KR * e / 0.5, -0.5, 0.5)
            w = ra * 0.5
            dr = A1 * r1 + A2 * r2 + B0 * w + B1 * w1
            e = e - dr
            r2, r1, w1 = r1, dr, w
            rows.append([a[0], a[1], a[2], ra[0], ra[1], ra[2], grip])
        return rows

    def move_to(self, target, grip, tol=0.004, max_steps=150, kp=1.0, vmax=1.0,
                tgt_aa=TARGET_AA, settle_v=0.004, label="", check=None):
        target = np.asarray(target, dtype=float)
        start_steps = self.rb.steps
        best = 1e9
        stall = 0
        while True:
            err = float(np.linalg.norm(target - self.pos()))
            speed = float(np.linalg.norm(self.vel))
            if err < tol and speed < settle_v:
                log("move ok", label, "err %.4f" % err, "steps", self.rb.steps - start_steps)
                return True
            if self.rb.steps - start_steps >= max_steps:
                log("move TIMEOUT", label, "err %.4f" % err, "pos", np.round(self.pos(), 4))
                return False
            if check is not None and not check():
                log("move aborted by check", label)
                return False
            n = 4 if err > 0.06 else (3 if err > 0.02 else 2)
            rows = self.plan(target, n, kp, vmax, grip, tgt_aa)
            self._step(rows)
            if err < best - 0.001:
                best = err
                stall = 0
            else:
                stall += n
            if stall > 40 and err < 3 * tol + 0.01:
                log("move stalled near target, accept", label, "err %.4f" % err)
                return True

    def hold(self, target, grip, n_steps, tgt_aa=TARGET_AA, until=None, min_steps=0):
        target = np.asarray(target, dtype=float)
        done = 0
        while done < n_steps:
            k = min(3, n_steps - done)
            rows = self.plan(target, k, 0.8, 0.5, grip, tgt_aa)
            self._step(rows)
            done += k
            if until is not None and done >= min_steps and until():
                break
        return done


# ---------------------------------------------------------------- perception
def clamp_to(nom, est, name):
    if est is None:
        log("perception", name, "missing -> nominal", nom)
        return nom.copy(), False
    est = np.asarray(est, dtype=float)
    dev = float(np.linalg.norm(est - nom))
    if not np.all(np.isfinite(est)) or dev > CLAMP_M:
        log("perception", name, "rejected", np.round(est, 4), "dev %.4f" % dev, "-> nominal")
        return nom.copy(), False
    log("perception", name, np.round(est, 4), "dev from nominal %.4f" % dev)
    return est, True


def load_basket_fit():
    global BASKET_CX, BASKET_CY
    d = json.loads((HERE / "fits.json").read_text())
    BASKET_CX = d["basket_x_from_vb"]
    BASKET_CY = d["basket_y_from_ur"]


def perceive(wrist):
    """Targets from a home-pose wrist image."""
    res = {}
    try:
        uv, n = vision.popcorn_pixel(wrist)
        est = None
        if uv is not None:
            u, v = uv
            est = (POP_CX[0] * u + POP_CX[1] * v + POP_CX[2], POP_CY[0] * u + POP_CY[1] * v + POP_CY[2])
        log("popcorn pixel", uv, n)
        res["pop"] = clamp_to(NOM_POP, est, "popcorn")[0]
    except Exception:
        log("popcorn perception error", traceback.format_exc())
        res["pop"] = NOM_POP.copy()
    try:
        uv, n = vision.butter_pixel(wrist)
        est = None
        if uv is not None:
            du, dv = uv[0] - BUTTER_PX_NOM[0], uv[1] - BUTTER_PX_NOM[1]
            est = NOM_BUTTER + np.array([POP_CX[0] * du + POP_CX[1] * dv, POP_CY[0] * du + POP_CY[1] * dv])
        log("butter pixel", uv, n)
        res["butter"] = clamp_to(NOM_BUTTER, est, "butter")[0]
    except Exception:
        log("butter perception error", traceback.format_exc())
        res["butter"] = NOM_BUTTER.copy()
    try:
        load_basket_fit()
        f = vision.basket_features(wrist)
        est = None
        if f is not None:
            ur, vt, vb = f
            est = (BASKET_CX[0] * vb + BASKET_CX[1], BASKET_CY[0] * ur + BASKET_CY[1])
        log("basket features", f)
        res["basket"] = clamp_to(NOM_BASKET, est, "basket")[0]
    except Exception:
        log("basket perception error", traceback.format_exc())
        res["basket"] = NOM_BASKET.copy()
    return res


# ---------------------------------------------------------------- task steps
class Task:
    def __init__(self, robot):
        self.rb = robot
        self.mv = Mover(robot)
        self.targets = {"butter": NOM_BUTTER.copy(), "pop": NOM_POP.copy(), "basket": NOM_BASKET.copy()}
        self.home_visits = 0

    def holding(self):
        w = self.mv.width()
        if w is None:
            return True  # cannot tell; assume held
        return HOLD_MIN_W < w < HOLD_MAX_W

    def go_home_and_perceive(self, key):
        """Return to the home pose (where the perception maps were fitted) and re-perceive."""
        self.home_visits += 1
        log("HOME for re-perception of", key, "visit", self.home_visits)
        p = self.mv.pos()
        if p[2] < 0.6:
            self.mv.move_to([p[0], p[1], 0.70], -1, tol=0.02, max_steps=60, label="up")
        self.mv.move_to(HOME_POS, -1, tol=0.003, max_steps=120, tgt_aa=HOME_AA, label="home")
        self.mv.hold(HOME_POS, -1, 6, tgt_aa=HOME_AA)
        try:
            self.rb.observe()
            imgs = self.rb.images()
            if "wrist" in imgs:
                res = perceive(imgs["wrist"])
                if key in res:
                    self.targets[key] = res[key]
                if "basket" in res:
                    self.targets["basket"] = res["basket"]
        except EpisodeOver:
            raise
        except Exception:
            log("re-perception error", traceback.format_exc())

    def pick(self, key):
        xy = self.targets[key]
        log("PICK", key, "at", np.round(xy, 4))
        mv = self.mv
        p = mv.pos()
        # if low and away from target, rise first
        if p[2] < 0.55 and np.linalg.norm(p[:2] - xy) > 0.03:
            mv.move_to([p[0], p[1], 0.62], -1, tol=0.02, max_steps=50, label="rise")
        mv.move_to([xy[0], xy[1], PREGRASP_Z], -1, tol=0.003, max_steps=160, label="pregrasp")
        # make sure the gripper is open before descending
        if mv.width() is not None and mv.width() < OPEN_W:
            mv.hold([xy[0], xy[1], PREGRASP_Z], -1, 20, until=lambda: mv.width() >= OPEN_W)
        mv.move_to([xy[0], xy[1], GRASP_Z], -1, tol=0.003, max_steps=80, kp=0.7, vmax=0.5,
                   settle_v=0.002, label="descend")
        # close
        hist = []

        def closed_stable():
            w = mv.width()
            if w is None:
                return False
            hist.append(w)
            return len(hist) >= 3 and abs(hist[-1] - hist[-3]) < 0.0008
        mv.hold([xy[0], xy[1], GRASP_Z], 1, 30, until=closed_stable, min_steps=15)
        mv.hold([xy[0], xy[1], GRASP_Z], 1, 3)  # demo waited 30 steps closed before lifting
        w = mv.width()
        log("after close width", w)
        if not self.holding():
            log("PICK MISS", key, "width", w)
            mv.hold([xy[0], xy[1], GRASP_Z], -1, 10)
            mv.move_to([xy[0], xy[1], 0.55], -1, tol=0.02, max_steps=40, label="miss-up")
            return False
        mv.move_to([xy[0], xy[1], TRANSIT_Z - 0.06], 1, tol=0.015, max_steps=80, label="lift",
                   settle_v=1.0)
        if not self.holding():
            log("PICK lost during lift", key, "width", mv.width())
            return False
        return True

    def place(self, key):
        bxy = self.targets["basket"]
        log("PLACE", key, "into basket at", np.round(bxy, 4))
        mv = self.mv
        ok = mv.move_to([bxy[0], bxy[1], TRANSIT_Z], 1, tol=0.02, max_steps=120, label="transit",
                        settle_v=1.0, check=self.holding)
        if not self.holding():
            log("DROPPED during transit", key)
            return "dropped"
        mv.move_to([bxy[0], bxy[1], RELEASE_Z], 1, tol=0.006, max_steps=100, label="lower",
                   settle_v=0.004)
        if not self.holding():
            log("DROPPED before release", key)
            return "dropped"
        log("RELEASE", key, "pos", np.round(mv.pos(), 4))
        mv.hold([bxy[0], bxy[1], RELEASE_Z], -1, 20, until=lambda: (mv.width() or 1) >= OPEN_W, min_steps=10)
        mv.hold([bxy[0], bxy[1], RELEASE_Z], -1, 3)
        mv.move_to([bxy[0], bxy[1], TRANSIT_Z], -1, tol=0.03, max_steps=40, label="retreat",
                   settle_v=1.0)
        return "ok"

    def run(self):
        order = ["butter", "pop"]
        i = 0
        tries = {"butter": 0, "pop": 0}
        while i < len(order):
            key = order[i]
            tries[key] += 1
            if tries[key] > 4:
                log("giving up on", key)
                i += 1
                continue
            if not self.pick(key):
                self.go_home_and_perceive(key)
                continue
            r = self.place(key)
            if r == "dropped":
                self.go_home_and_perceive(key)
                continue
            i += 1
        log("pipeline done; success flag", self.rb.success, "steps", self.rb.steps)


# ---------------------------------------------------------------- fallback
def fallback_openloop(rb):
    acts = np.load(HERE / "fallback_actions.npy")
    log("FALLBACK open-loop replay of", len(acts), "demo actions")
    for i in range(0, len(acts), 50):
        rb.step(acts[i:i + 50].tolist())


# ---------------------------------------------------------------- entry
def main(ctx):
    t0 = time.time()
    log("controller start", VERSION)
    rb = Robot(ctx, t0)
    try:
        try:
            st = ctx.call("arena_status")
            log("arena_status:", json.dumps(parse_meta(st))[:3000])
        except Exception as e:
            log("arena_status failed", repr(e))
        rb.observe()
        log("observe meta keys:", list(rb.meta.keys())[:50])
        log("observe meta:", json.dumps(rb.meta)[:3000])
        ok = rb.layout.discover(rb.meta, at_home=True)
        st = rb.layout.read(rb.meta) if ok else None
        if st is None:
            fallback_openloop(rb)
            return
        rb.state = st
        log("initial state", np.round(st["pos"], 4), st.get("aa"), st.get("width"))
        task = Task(rb)
        try:
            imgs = rb.images()
            if "wrist" in imgs:
                task.targets.update(perceive(imgs["wrist"]))
            else:
                log("no wrist image; using nominal targets")
        except Exception:
            log("perception failed", traceback.format_exc())
        log("targets", {k: np.round(v, 4).tolist() for k, v in task.targets.items()})
        attempts = 0
        while attempts < 3:
            attempts += 1
            try:
                task.run()
                break
            except EpisodeOver:
                raise
            except Exception:
                log("pipeline exception", traceback.format_exc())
                try:
                    rb.observe()
                except Exception:
                    pass
        # done: hold until the episode ends or a short timeout
        if rb.state is not None:
            p = rb.state["pos"].copy()
            for _ in range(10):
                if rb.ended:
                    break
                task.mv.hold(p, -1, 3)
    except EpisodeOver:
        log("episode ended; success flag", rb.success, "steps", rb.steps)
    except Exception:
        log("fatal", traceback.format_exc())
    finally:
        log("controller end steps", rb.steps, "calls", rb.calls, "wall %.1f" % (time.time() - t0),
            "ended", rb.ended, "success", rb.success)

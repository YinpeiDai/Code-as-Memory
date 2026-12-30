"""T09 ButterFrypanPourSauceTwice controller (v1).

Method: the simulator is deterministic and all 50 demos share one script whose layout varies only by
the pan (~0.5 cm) and the sauce bottle (~1.5 cm). We
  1. perceive bottle / pan pixel centroids in the first agentview frame and map them to world xy
     with linear fits learned from the demos (LOO error ~1-3 mm),
  2. pick the demo whose bottle/pan positions are nearest,
  3. replay that demo's actions as feed-forward, adding proportional xyz feedback towards the demo's
     tcp trajectory shifted by a time-varying offset (0 for butter, pan offset while over the pan,
     bottle offset while grasping the bottle).
If the proprioceptive state cannot be parsed/validated the feedback is disabled (pure replay).
After the demo's actions end, hold the pour; if the episode is still running, pour once more.

Transition table:
  PERCEIVE -> (ok|fail->defaults) SELECT -> TRACK(ref demo) -> [ended] DONE
  TRACK end -> HOLD(40) -> [ended] DONE | EXTRA_POUR -> HOLD(60) -> DONE (return)
"""
import base64
import io
import json
import math
import os
import sys
import time
import traceback
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import percep  # noqa: E402

VERSION = "pour-v1"
POS_SCALE = 0.05          # metres per unit action
KP = 1.0                  # feedback gain (offline plant model: t90 ~6 steps, no overshoot)
DEADBAND = 0.0008         # m; keeps replay bit-exact when tracking is already good
FB_CLIP = 0.4             # max |feedback| in action units
VALIDATE_STEPS = 20       # steps of pure replay used to validate the state parse
VALIDATE_TOL = 0.004      # m
MAX_OFFSET = 0.025        # m clamp on perceived offsets
WALL_LIMIT = 4500.0
LOG_PATH = "/workspace/output/pour_log.jsonl"

TCP0 = np.array([-0.058, 0.0, 0.671])


# ----------------------------------------------------------------------------- logging
_log_fh = None


def log(**kw):
    global _log_fh
    kw["t_wall"] = round(time.time(), 3)
    line = json.dumps(kw, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    try:
        if _log_fh is None:
            os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
            _log_fh = open(LOG_PATH, "a")
        _log_fh.write(line + "\n")
        _log_fh.flush()
    except Exception:
        pass
    if kw.get("ev") not in ("step",):
        print(line[:2000], flush=True)


# ----------------------------------------------------------------------------- reply parsing
def _content(reply):
    if isinstance(reply, dict):
        c = reply.get("content")
        if isinstance(c, list):
            return c
    if isinstance(reply, list):
        return reply
    return []


def reply_meta(reply):
    """Merge every JSON text block (first one takes priority)."""
    meta = {}
    for b in _content(reply):
        if isinstance(b, dict) and b.get("type") == "text":
            try:
                j = json.loads(b.get("text", ""))
            except Exception:
                continue
            if isinstance(j, dict):
                for k, v in j.items():
                    meta.setdefault(k, v)
            elif not meta:
                meta = {"_list": j}
    if isinstance(reply, dict) and isinstance(reply.get("structuredContent"), dict):
        for k, v in reply["structuredContent"].items():
            meta.setdefault(k, v)
    return meta


def _walk(obj, path=()):
    """Yield (path, value) for every node."""
    yield path, obj
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _walk(v, path + (str(k),))
    elif isinstance(obj, list) and obj and not all(isinstance(x, (int, float)) for x in obj):
        for i, v in enumerate(obj[:64]):
            yield from _walk(v, path + (i,))


def _is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def find_flag(meta, names):
    for path, v in _walk(meta):
        if path and isinstance(path[-1], str) and path[-1].lower() in names and isinstance(v, bool):
            if v:
                return True
    return False


def episode_ended(meta):
    return find_flag(meta, {"episode_ended", "task_complete", "ended"})


def task_complete(meta):
    return find_flag(meta, {"task_complete"})


GOOD_WORDS = ("state", "proprio", "eef", "tcp", "ee_", "robot", "pos")
BAD_WORDS = ("action", "target", "command", "extrinsic", "intrinsic", "calib", "_k", "matrix", "delta", "goal")


def _path_score(path):
    s = "/".join(str(p) for p in path).lower()
    sc = 0
    for w in GOOD_WORDS:
        if w in s:
            sc += 1
    for w in BAD_WORDS:
        if w in s:
            sc -= 3
    return sc


def pos_candidates(meta):
    """All (path, offset, xyz) 3-windows of flat numeric lists or x/y/z dicts."""
    out = []
    for path, v in _walk(meta):
        if isinstance(v, list) and 3 <= len(v) <= 16 and all(_is_num(x) for x in v):
            for o in range(0, len(v) - 2):
                out.append((path, o, np.array(v[o:o + 3], float)))
        elif isinstance(v, dict) and all(k in v for k in ("x", "y", "z")) and all(_is_num(v[k]) for k in "xyz"):
            out.append((path, "xyz", np.array([v["x"], v["y"], v["z"]], float)))
    return out


class StateReader:
    """Learns where the eef position lives in the reply JSON from the first observation."""

    def __init__(self):
        self.path = None
        self.offset = None
        self.last_key = None

    def learn(self, meta, expected):
        best = None
        for path, o, xyz in pos_candidates(meta):
            d = float(np.linalg.norm(xyz - expected))
            if d > 0.03:
                continue
            key = (-_path_score(path), 0 if o in (0, "xyz") else 1, d)
            if best is None or key < best[0]:
                best = (key, path, o, xyz)
        if best is None:
            for path, o, xyz in pos_candidates(meta):
                sc = _path_score(path)
                if sc < 1 or o not in (0, "xyz"):
                    continue
                key = (-sc, 0, 0.0)
                if best is None or key < best[0]:
                    best = (key, path, o, xyz)
        if best is None:
            return None
        _, self.path, self.offset, xyz = best
        self.last_key = next((p for p in reversed(self.path) if isinstance(p, str)), None)
        return xyz

    def _get(self, meta, path):
        v = meta
        for p in path:
            if isinstance(p, int):
                if not isinstance(v, list) or p >= len(v):
                    return None
                v = v[p]
            else:
                if not isinstance(v, dict) or p not in v:
                    return None
                v = v[p]
        if self.offset == "xyz":
            if isinstance(v, dict) and all(k in v for k in "xyz"):
                return np.array([v["x"], v["y"], v["z"]], float)
            return None
        if isinstance(v, list) and len(v) >= self.offset + 3 and all(_is_num(x) for x in v[self.offset:self.offset + 3]):
            return np.array(v[self.offset:self.offset + 3], float)
        return None

    def read(self, meta, expected=None, tol=0.05):
        if self.path is None:
            return None
        x = self._get(meta, self.path)
        if x is not None:
            return x
        # same last key elsewhere (e.g. nested differently in step replies)
        if self.last_key is not None:
            for path, v in _walk(meta):
                if path and path[-1] == self.last_key:
                    x = self._get_rel(v)
                    if x is not None:
                        return x
        if expected is not None:
            best = None
            for path, o, xyz in pos_candidates(meta):
                d = float(np.linalg.norm(xyz - expected))
                if d < tol and _path_score(path) >= 0 and (best is None or d < best[0]):
                    best = (d, xyz)
            if best is not None:
                return best[1]
        return None

    def _get_rel(self, v):
        if self.offset == "xyz":
            if isinstance(v, dict) and all(k in v for k in "xyz"):
                return np.array([v["x"], v["y"], v["z"]], float)
            return None
        if isinstance(v, list) and len(v) >= self.offset + 3 and all(_is_num(x) for x in v[self.offset:self.offset + 3]):
            return np.array(v[self.offset:self.offset + 3], float)
        return None


# ----------------------------------------------------------------------------- images
def _png_decode_pure(data):
    """Minimal PNG decoder (8-bit gray/RGB/RGBA, non-interlaced)."""
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    pos, idat, w = 8, b"", None
    while pos < len(data):
        ln = int.from_bytes(data[pos:pos + 4], "big")
        typ = data[pos + 4:pos + 8]
        chunk = data[pos + 8:pos + 8 + ln]
        pos += 12 + ln
        if typ == b"IHDR":
            w = int.from_bytes(chunk[0:4], "big"); h = int.from_bytes(chunk[4:8], "big")
            depth, ctype, inter = chunk[8], chunk[9], chunk[12]
        elif typ == b"IDAT":
            idat += chunk
        elif typ == b"IEND":
            break
    if w is None or depth != 8 or inter != 0 or ctype not in (0, 2, 6, 4):
        return None
    ch = {0: 1, 2: 3, 6: 4, 4: 2}[ctype]
    raw = zlib.decompress(idat)
    stride = w * ch
    out = np.zeros((h, stride), np.int32)
    prev = np.zeros(stride, np.int32)
    i = 0
    for y in range(h):
        f = raw[i]; i += 1
        line = np.frombuffer(raw[i:i + stride], np.uint8).astype(np.int32); i += stride
        if f == 0:
            cur = line
        elif f == 2:
            cur = (line + prev) & 255
        else:
            cur = np.zeros(stride, np.int32)
            for x in range(stride):
                a = cur[x - ch] if x >= ch else 0
                b = prev[x]
                c = prev[x - ch] if x >= ch else 0
                if f == 1:
                    p = a
                elif f == 3:
                    p = (a + b) >> 1
                else:
                    pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
                    p = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                cur[x] = (line[x] + p) & 255
        out[y] = cur
        prev = cur
    img = out.reshape(h, w, ch).astype(np.uint8)
    if ch == 1:
        img = np.repeat(img, 3, axis=2)
    elif ch == 2:
        img = np.repeat(img[:, :, :1], 3, axis=2)
    return img[:, :, :3]


def decode_image(data):
    try:
        from PIL import Image
        im = Image.open(io.BytesIO(data))
        if im.mode not in ("RGB", "RGBA", "L"):
            return None
        return np.array(im.convert("RGB"))
    except ImportError:
        return _png_decode_pure(data)
    except Exception:
        return None


def reply_images(reply, meta):
    imgs = []
    for b in _content(reply):
        if isinstance(b, dict) and b.get("type") == "image" and b.get("data"):
            try:
                im = decode_image(base64.b64decode(b["data"]))
            except Exception:
                im = None
            if im is not None:
                imgs.append(("block", im))
    # file paths mentioned in the metadata
    for path, v in _walk(meta):
        if isinstance(v, str) and v.lower().endswith(".png") and "agent" in v.lower() and "depth" not in v.lower():
            for p in (v, os.path.join("/workspace", v)):
                if os.path.isfile(p):
                    try:
                        with open(p, "rb") as fh:
                            im = decode_image(fh.read())
                        if im is not None:
                            imgs.append((v, im))
                    except Exception:
                        pass
                    break
    return imgs


def pick_agentview(imgs, template):
    """Return (img, mae, how) of the candidate most similar to the demo frame 0."""
    best = None
    t = template.astype(np.int16)
    for src, im in imgs:
        if im.shape[:2] != template.shape[:2]:
            continue
        for how, cand in (("id", im), ("flipud", im[::-1]), ("fliplr", im[:, ::-1]), ("rot180", im[::-1, ::-1])):
            mae = float(np.abs(cand.astype(np.int16) - t).mean())
            if best is None or mae < best[1]:
                best = (np.ascontiguousarray(cand), mae, how + ":" + str(src)[:60])
    return best


# ----------------------------------------------------------------------------- controller
class Ref:
    def __init__(self):
        d = np.load(os.path.join(HERE, "demos.npz"))
        with open(os.path.join(HERE, "demos_meta.json")) as fh:
            m = json.load(fh)
        self.fit = m["fit"]
        self.meta = m["demos"]
        self.A = [d[f"a{i}"] for i in range(len(self.meta))]
        self.T = [d[f"t{i}"] for i in range(len(self.meta))]
        self.template = d["template"]
        self.S = np.array([dm["sauce"][:2] for dm in self.meta])
        self.R = np.array([dm["release"][:2] for dm in self.meta])


def predict(ref, img):
    """Predicted bottle and pan xy (or None)."""
    fit = ref.fit
    pb = pp = None
    info = {}
    try:
        b = percep.bottle_px(img)
        info["bottle_px"] = b
        if b is not None:
            uv = np.array([b["u"], b["v"]])
            lo, hi = np.array(fit["bottle_px_lo"]), np.array(fit["bottle_px_hi"])
            if np.all(uv > lo - 8) and np.all(uv < hi + 8) and 60 <= b["n"] <= 250:
                pb = np.r_[uv, 1.0] @ np.array(fit["bottle_coef"])
    except Exception as e:
        info["bottle_err"] = repr(e)
    try:
        p = percep.pan_px(img)
        info["pan_px"] = p
        if p is not None:
            uv = np.array([p["u"], p["v"]])
            lo, hi = np.array(fit["pan_px_lo"]), np.array(fit["pan_px_hi"])
            if np.all(uv > lo - 6) and np.all(uv < hi + 6):
                pp = np.r_[uv, 1.0] @ np.array(fit["pan_coef"])
    except Exception as e:
        info["pan_err"] = repr(e)
    return pb, pp, info


def clamp_vec(v, lim):
    n = float(np.linalg.norm(v))
    return v if n <= lim else v * (lim / n)


def smooth(a, b, t, t0, t1):
    if t <= t0:
        return a
    if t >= t1:
        return b
    s = (t - t0) / float(t1 - t0)
    s = 0.5 - 0.5 * math.cos(math.pi * s)
    return a + (b - a) * s


class Offsets:
    def __init__(self, dm, ob, op):
        c1, c2, c3 = dm["ch"][:3]
        rs = dm["rotsegs"][0]
        self.k = [c1 + 30, c1 + 130, c2 + 35, c2 + 100, c3 + 35, rs - 5]
        self.ob, self.op = ob, op

    def __call__(self, t):
        k, z, ob, op = self.k, np.zeros(2), self.ob, self.op
        if t <= k[1]:
            o = smooth(z, op, t, k[0], k[1])
        elif t <= k[3]:
            o = smooth(op, ob, t, k[2], k[3])
        elif t <= k[5]:
            o = smooth(ob, op, t, k[4], k[5])
        else:
            o = op
        return np.r_[o, 0.0]


class Runner:
    def __init__(self, ctx):
        self.ctx = ctx
        self.t_start = time.time()
        self.reader = StateReader()
        self.bias = np.zeros(3)
        self.fb_ok = False
        self.ended = False
        self.steps = 0
        self.last_meas = None
        self.miss = 0
        self.chunk = 1
        self.consec_err = 0
        self.use_observe = False
        self.observe_tries = 0

    def step_rows(self, rows):
        rows = [[float(min(1.0, max(-1.0, x))) for x in r] for r in rows]
        try:
            reply = self.ctx.call("arena_step", actions=rows)
            self.consec_err = 0
        except Exception as e:
            self.consec_err += 1
            log(ev="step_error", err=repr(e)[:500], steps=self.steps, consec=self.consec_err)
            if self.consec_err >= 6:
                log(ev="too_many_step_errors_stop")
                self.ended = True
                return None
            time.sleep(0.5)
            # check whether the episode ended
            try:
                st = reply_meta(self.ctx.call("arena_status"))
                if episode_ended(st):
                    self.ended = True
                log(ev="status_after_error", meta=json.dumps(st)[:1500])
            except Exception as e2:
                log(ev="status_error", err=repr(e2)[:300])
            return None
        meta = reply_meta(reply)
        self.steps += len(rows)
        if episode_ended(meta):
            self.ended = True
            log(ev="ended", steps=self.steps, complete=task_complete(meta), meta=json.dumps(meta)[:1500])
        return meta

    def measure(self, meta, expected):
        if meta is None or self.ended or self.reader.path is None:
            return None
        exp = None if expected is None else expected + self.bias
        x = None if self.use_observe else self.reader.read(meta, expected=exp)
        if x is None and self.observe_tries < 5 or self.use_observe:
            # step replies may lack the state: read it from a (physics-free) observation instead
            try:
                om = reply_meta(self.ctx.call("arena_observe"))
                x = self.reader.read(om, expected=exp)
                if x is not None and not self.use_observe:
                    self.use_observe = True
                    log(ev="state_from_observe", steps=self.steps)
                elif x is None:
                    self.observe_tries += 1
            except Exception as e:
                self.observe_tries += 1
                log(ev="observe_state_error", err=repr(e)[:300])
        if x is None:
            self.miss += 1
            return None
        return x - self.bias


def run_reference(run, ref, j, ob, op, t_from=0, t_to=None, tag="main", allow_fb=True):
    A, T, dm = ref.A[j], ref.T[j], ref.meta[j]
    off = Offsets(dm, ob, op)
    n = len(A) if t_to is None else t_to
    t = t_from
    val_errs = []
    while t < n and not run.ended:
        # adaptive chunking against the wall limit
        elapsed = time.time() - run.t_start
        if run.steps > 30:
            per = elapsed / max(1, run.steps)
            if per * (n - t + 150) + elapsed > WALL_LIMIT - 400:
                run.chunk = 5
        k = 1 if run.chunk == 1 else min(run.chunk, n - t)
        rows = []
        fb_info = None
        for i in range(k):
            a = np.array(A[t + i], float).copy()
            if i == 0 and run.fb_ok and allow_fb and run.last_meas is not None:
                refp = T[t, :3] + off(t)
                err = refp - run.last_meas
                e2 = np.sign(err) * np.maximum(np.abs(err) - DEADBAND, 0.0)
                fb = np.clip(KP * e2 / POS_SCALE, -FB_CLIP, FB_CLIP)
                if np.linalg.norm(err) > 0.06:
                    fb = fb * 0.3  # large deviation: something unexpected, be gentle
                a[:3] += fb
                fb_info = (err, fb)
            rows.append(a.tolist())
        meta = run.step_rows(rows)
        t += k
        expected = T[min(t, len(T) - 1), :3] + off(t)
        meas = run.measure(meta, expected)
        run.last_meas = meas
        if tag == "main" and t <= VALIDATE_STEPS and meas is not None:
            val_errs.append(float(np.linalg.norm(meas - T[t, :3])))
        if tag == "main" and t == VALIDATE_STEPS:
            if len(val_errs) >= VALIDATE_STEPS - 3 and max(val_errs) < VALIDATE_TOL:
                run.fb_ok = True
            log(ev="validate", fb_ok=run.fb_ok, n=len(val_errs), max_err=max(val_errs) if val_errs else None,
                miss=run.miss)
        if run.fb_ok and meas is not None and np.linalg.norm(meas - expected) > 0.15:
            log(ev="fb_disable_large_dev", t=t, meas=meas, expected=expected)
            run.fb_ok = False
        if t % 25 == 0 or t >= n:
            log(ev="progress", tag=tag, t=t, steps=run.steps, meas=None if meas is None else meas.round(4),
                ref=expected.round(4), fb=None if fb_info is None else fb_info[1].round(3),
                chunk=run.chunk, fb_ok=run.fb_ok, wall=round(time.time() - run.t_start, 1))
    return t


def hold(run, ref, j, op, n_steps, tag):
    """Hold the current pour pose (zero motion, gripper closed) with position feedback to the last ref."""
    T = ref.T[j]
    target = T[-1, :3] + np.r_[op, 0.0]
    for i in range(n_steps):
        if run.ended:
            return
        a = np.zeros(7); a[6] = 1.0
        if run.fb_ok and run.last_meas is not None:
            err = target - run.last_meas
            e2 = np.sign(err) * np.maximum(np.abs(err) - 0.002, 0.0)
            a[:3] = np.clip(0.5 * e2 / POS_SCALE, -0.2, 0.2)
        meta = run.step_rows([a.tolist()])
        run.last_meas = run.measure(meta, target)
    log(ev="hold_done", tag=tag, steps=run.steps)


def main(ctx):
    run = Runner(ctx)
    log(ev="start", version=VERSION)
    try:
        ref = Ref()
    except Exception as e:
        log(ev="ref_load_error", err=traceback.format_exc()[-1500:])
        raise
    # ------------------------------------------------------------- observe + perceive
    meta, img_info = {}, None
    pb = pp = None
    for attempt in range(3):
        try:
            reply = ctx.call("arena_observe")
            meta = reply_meta(reply)
            try:
                os.makedirs("/workspace/output", exist_ok=True)
                with open("/workspace/output/first_observe_meta.json", "w") as fh:
                    json.dump(meta, fh, default=str)
                blocks = [{k: (v if k != "data" else len(v)) for k, v in b.items()} for b in _content(reply)
                          if isinstance(b, dict)]
                log(ev="observe_blocks", blocks=json.dumps(blocks)[:1500], meta_keys=list(meta.keys())[:40])
            except Exception:
                pass
            if episode_ended(meta):
                run.ended = True
            x0 = run.reader.learn(meta, TCP0)
            log(ev="state_learn", path=run.reader.path, offset=run.reader.offset, x0=x0)
            if x0 is not None:
                run.bias = x0 - ref.T[0][0, :3]
                run.last_meas = x0 - run.bias
            imgs = reply_images(reply, meta)
            best = pick_agentview(imgs, ref.template)
            if best is not None:
                img, mae, how = best
                log(ev="agentview_pick", mae=round(mae, 2), how=how, n_imgs=len(imgs))
                if mae < 30.0:
                    pb, pp, info = predict(ref, img)
                    log(ev="perception", pb=pb, pp=pp, info=json.dumps(info, default=str)[:800])
                    try:
                        np.save("/workspace/output/agentview0.npy", img)
                    except Exception:
                        pass
            else:
                log(ev="no_images", n_imgs=len(imgs))
            break
        except Exception:
            log(ev="observe_error", err=traceback.format_exc()[-1500:])
            time.sleep(1.0)
    if run.ended:
        log(ev="ended_before_start")
        return
    # ------------------------------------------------------------- select reference demo
    fit = ref.fit
    if pb is None:
        pb_eff = np.array(fit["bottle_mean"])
    else:
        lo, hi = np.array(fit["bottle_lo"]) - 0.015, np.array(fit["bottle_hi"]) + 0.015
        pb_eff = np.clip(pb, lo, hi)
    if pp is None:
        pp_eff = np.array(fit["pan_mean"])
    else:
        lo, hi = np.array(fit["pan_lo"]) - 0.01, np.array(fit["pan_hi"]) + 0.01
        pp_eff = np.clip(pp, lo, hi)
    cost = np.linalg.norm(ref.S - pb_eff, axis=1) + 0.3 * np.linalg.norm(ref.R - pp_eff, axis=1)
    j = int(np.argmin(cost))
    ob = clamp_vec(pb_eff - ref.S[j], MAX_OFFSET) if pb is not None else np.zeros(2)
    op = clamp_vec(pp_eff - ref.R[j], MAX_OFFSET) if pp is not None else np.zeros(2)
    log(ev="select", demo=ref.meta[j]["ep"], j=j, pb=pb_eff, pp=pp_eff, ob=ob, op=op)
    # ------------------------------------------------------------- track
    try:
        run_reference(run, ref, j, ob, op, tag="main")
    except Exception:
        log(ev="track_error", err=traceback.format_exc()[-2000:])
    if run.ended:
        log(ev="done", steps=run.steps, wall=time.time() - run.t_start)
        return
    # ------------------------------------------------------------- tail: hold, then one more pour
    try:
        hold(run, ref, j, op, 40, "hold1")
        if not run.ended:
            rs = ref.meta[j]["rotsegs"]
            run_reference(run, ref, j, ob, op, t_from=rs[1], tag="extra_pour")
        if not run.ended:
            hold(run, ref, j, op, 60, "hold2")
    except Exception:
        log(ev="tail_error", err=traceback.format_exc()[-2000:])
    log(ev="done", steps=run.steps, ended=run.ended, wall=time.time() - run.t_start)

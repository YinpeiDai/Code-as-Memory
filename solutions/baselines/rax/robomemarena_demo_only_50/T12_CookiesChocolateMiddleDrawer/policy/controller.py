"""T12 CookiesChocolateMiddleDrawer controller (demo-derived, observation-driven).

Plan (mirrors the 50 expert demos):
  open middle drawer by its handle (gripper horizontal, approach +y, pull -y 0.24 m),
  pick cookies -> drop in drawer, pick chocolate -> drop in drawer.
Perception: agentview RGB at the first frame (fixed camera); cabinet dark-blob centroid ->
handle grasp point via a linear map fitted on the demos; object blob centroids -> grasp points.
Control: closed-loop P control on the measured TCP pose, chunked with a fitted dynamics model.
"""
import base64
import io
import json
import math
import os
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from percep import cab_features, obj_features, ray_plane  # noqa: E402

OUT = "/workspace/output"
POS_SCALE = 0.05
ROT_SCALE = 0.5
DEMO_HOME = np.array([-0.0584646606, 0.0, 0.671279476])
DEMO_HOME_ROT = np.array([3.14033934, 0.000773503874, -0.0892220072])
ROT_DOWN = np.array([math.pi, 0.0, 0.0])
ROT_HANDLE = np.array([3 * math.pi / 2, 0.0, 0.0])

# fitted per-axis dynamics: v[t+1] = b0*c[t] + b1*v[t] + b2*c[t-1]  (c = commanded delta)
POS_DYN = [(0.073, 0.922, -0.053), (0.114, 0.797, -0.062), (0.105, 0.886, -0.077)]
ROT_DYN = [(0.047, 0.786), (0.018, 0.94), (0.058, 0.753)]

LOG = {"events": []}


def log(msg, **kw):
    t = time.time()
    rec = {"t": round(t, 3), "msg": msg}
    rec.update({k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in kw.items()})
    LOG["events"].append(rec)
    try:
        print(json.dumps(rec, default=str), flush=True)
    except Exception:
        pass


def save_log():
    try:
        os.makedirs(OUT, exist_ok=True)
        with open(os.path.join(OUT, "controller_log.json"), "w") as fh:
            json.dump(LOG, fh, default=str)
    except Exception:
        pass


# ---------------------------------------------------------------- rotation math
def rv2mat(r):
    r = np.asarray(r, float)
    th = np.linalg.norm(r)
    if th < 1e-12:
        return np.eye(3)
    k = r / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * Kx + (1 - math.cos(th)) * Kx @ Kx


def mat2rv(R):
    c = max(-1.0, min(1.0, (np.trace(R) - 1) / 2))
    th = math.acos(c)
    if th < 1e-9:
        return np.zeros(3)
    if th > math.pi - 1e-4:
        # near pi: axis from the diagonal
        M = (R + np.eye(3)) / 2
        i = int(np.argmax(np.diag(M)))
        ax = M[:, i] / math.sqrt(max(M[i, i], 1e-12))
        return ax / np.linalg.norm(ax) * th
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * math.sin(th))
    return w * th


def quat2rv(q, wlast=True):
    q = np.asarray(q, float)
    if wlast:
        x, y, z, w = q
    else:
        w, x, y, z = q
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    if w < 0:
        x, y, z, w = -x, -y, -z, -w
    s = math.sqrt(max(1 - w * w, 0))
    th = 2 * math.acos(min(1.0, w))
    if s < 1e-9:
        return np.zeros(3)
    return np.array([x, y, z]) / s * th


def rot_err(r_target, r_cur):
    return mat2rv(rv2mat(r_target) @ rv2mat(r_cur).T)


# ---------------------------------------------------------------- reply parsing
def blocks(reply):
    if isinstance(reply, dict):
        return reply.get("content") or []
    return []


def meta_of(reply):
    out = {}
    if isinstance(reply, dict) and isinstance(reply.get("structuredContent"), dict):
        out.update(reply["structuredContent"])
    for b in blocks(reply):
        if isinstance(b, dict) and b.get("type") == "text":
            try:
                j = json.loads(b.get("text", ""))
                if isinstance(j, dict):
                    for k, v in j.items():
                        out.setdefault(k, v)
            except Exception:
                pass
    return out


def _isnum(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _numlist(v):
    if isinstance(v, (list, tuple)) and len(v) > 0 and all(_isnum(x) for x in v):
        return [float(x) for x in v]
    return None


def _walk(obj, path=()):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _walk(v, path + (str(k).lower(),))
    elif isinstance(obj, (list, tuple)):
        nl = _numlist(obj)
        if nl is not None:
            yield path, nl
        else:
            for i, v in enumerate(obj[:64]):
                yield from _walk(v, path + (str(i),))
    else:
        yield path, obj


STATE_LAYOUT = {"names": None}


def _layout_names(meta):
    """Find a list of 8 strings describing the state layout, if any."""
    found = None
    for path, v in _walk_any(meta):
        if isinstance(v, list) and len(v) >= 6 and all(isinstance(s, str) for s in v):
            if any("state" in p or "proprio" in p for p in path):
                found = [s.lower() for s in v]
    return found


def _walk_any(obj, path=()):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _walk_any(v, path + (str(k).lower(),))
    elif isinstance(obj, list):
        yield path, obj
        for i, v in enumerate(obj[:64]):
            if isinstance(v, (dict, list)):
                yield from _walk_any(v, path + (str(i),))


def _plausible(pos, rv, fing):
    if pos is None or rv is None:
        return False
    if not (np.all(np.abs(pos) < 3.0)):
        return False
    if np.linalg.norm(rv) > 2 * math.pi + 0.2:
        return False
    return True


def parse_state(meta):
    """Return (pos, rotvec, fingers) or None."""
    pos = rv = fing = None
    cands8 = []
    named = {}
    for path, v in _walk(meta):
        if not isinstance(v, list):
            continue
        key = "/".join(path)
        last = path[-1] if path else ""
        if any(s in key for s in ("action", "limit", "calib", "intrinsic", "extrinsic", "camera", "_k", "matrix")):
            continue
        if len(v) == 8 and any(s in key for s in ("state", "proprio", "robot", "obs")):
            cands8.append((key, v))
        if len(v) == 3 and ("pos" in last or last in ("xyz", "position", "eef", "tcp")) and "rot" not in last:
            named.setdefault("pos", v)
        if len(v) == 3 and any(s in last for s in ("axis", "aa", "rotvec", "rot", "ori")):
            named.setdefault("rv", v)
        if len(v) == 4 and "quat" in last:
            named.setdefault("quat", v)
        if len(v) == 2 and any(s in last for s in ("grip", "finger", "qpos")):
            named.setdefault("fing", v)
        if len(v) == 6 and any(s in last for s in ("tcp", "eef", "pose")):
            named.setdefault("pose6", v)
    if cands8:
        # prefer paths containing 'state'/'proprio'
        cands8.sort(key=lambda kv: (0 if ("proprio" in kv[0] or "state" in kv[0]) else 1, len(kv[0])))
        v = np.array(cands8[0][1])
        p, r, g = v[:3], v[3:6], v[6:8]
        if _plausible(p, r, g):
            return p, r, g
    if "pos" in named:
        pos = np.array(named["pos"])
    if "rv" in named:
        rv = np.array(named["rv"])
    elif "quat" in named:
        rv = quat2rv(named["quat"])
    if "pose6" in named and (pos is None or rv is None):
        p6 = np.array(named["pose6"])
        pos, rv = p6[:3], p6[3:]
    if "fing" in named:
        fing = np.array(named["fing"])
    if _plausible(pos, rv, fing):
        return pos, rv, fing
    return None


def find_bool(meta, names):
    for path, v in _walk(meta):
        if path and path[-1] in names and isinstance(v, bool):
            return v
    return None


def find_step_id(meta):
    for path, v in _walk(meta):
        if path and path[-1] in ("step_id", "observation_step_id") and _isnum(v):
            return int(v)
    return None


def decode_images(reply):
    ims = []
    try:
        from PIL import Image
    except Exception:
        Image = None
    for b in blocks(reply):
        if isinstance(b, dict) and b.get("type") == "image" and b.get("data"):
            try:
                raw = base64.b64decode(b["data"])
                if Image is not None:
                    im = np.array(Image.open(io.BytesIO(raw)).convert("RGB"))
                else:
                    import cv2
                    im = cv2.imdecode(np.frombuffer(raw, np.uint8), 1)[..., ::-1]
                ims.append(im)
            except Exception as e:
                log("image decode failed", err=str(e))
    return ims


# ---------------------------------------------------------------- the robot
class Robot:
    def __init__(self, ctx):
        self.ctx = ctx
        self.pos = DEMO_HOME.copy()
        self.rv = DEMO_HOME_ROT.copy()
        self.fing = np.array([0.0387, -0.0387])
        self.offset = np.zeros(3)  # live frame = demo frame + offset
        self.have_state = False
        self.ended = False
        self.success = False
        self.steps = 0
        self.vel = np.zeros(3)
        self.wvel = np.zeros(3)
        self.last_cmd = np.zeros(3)
        self.calls = 0
        self.max_steps = None
        self.last_meta = {}
        self._last_n = 1
        self.consec_err = 0
        self.fing_disabled = False
        self.t_start = time.time()
        self.rcorr = None
        self.step_has_state = None
        self.have_fing = False

    # live <-> demo frame
    def p(self):
        return self.pos - self.offset

    def _ingest(self, reply, first=False):
        meta = meta_of(reply)
        self.last_meta = meta
        st = parse_state(meta)
        if st is not None:
            pos, rv, fing = st
            if first:
                d = pos - DEMO_HOME
                if np.linalg.norm(d) > 0.03:
                    log("state frame offset vs demo home", offset=d, pos=pos)
                    self.offset = d
                if np.linalg.norm(rot_err(DEMO_HOME_ROT, rv)) > 0.1:
                    self.rcorr = rv2mat(rv).T @ rv2mat(DEMO_HOME_ROT)
                    log("WARNING home rotation differs; applying right correction", rv=rv)
            npos = np.asarray(pos, float)
            if self.have_state:
                self.vel = 0.5 * self.vel + 0.5 * (npos - self.pos) / max(1, self._last_n)
            self.pos = npos
            rv = np.asarray(rv, float)
            if self.rcorr is not None:
                rv = mat2rv(rv2mat(rv) @ self.rcorr)
            self.rv = rv
            if fing is not None:
                self.fing = np.asarray(fing, float)
                self.have_fing = not self.fing_disabled
            self.have_state = True
        elif first:
            log("WARNING could not parse state; open-loop model mode", keys=list(meta.keys())[:30])
        ended = find_bool(meta, ("episode_ended",))
        succ = find_bool(meta, ("task_complete", "success", "task_success"))
        if succ:
            self.success = True
        if ended:
            self.ended = True
        return meta

    def observe(self, first=False):
        reply = self.ctx.call("arena_observe")
        self.calls += 1
        meta = self._ingest(reply, first=first)
        return reply, meta

    def width(self):
        return float(abs(self.fing[0]) + abs(self.fing[1]))

    def step(self, rows):
        if self.ended:
            return False
        if time.time() - self.t_start > 4100:
            log("wall-time guard: stopping")
            self.ended = True
            return False
        rows = [[float(max(-1.0, min(1.0, x))) for x in r] for r in rows]
        self._last_n = len(rows)
        # open-loop prediction in case state is unavailable
        pred_pos, pred_rv = self._predict(rows)
        try:
            reply = self.ctx.call("arena_step", actions=rows)
        except Exception as e:
            msg = str(e)
            log("arena_step error", err=msg[:500])
            self.consec_err += 1
            if self.consec_err >= 4:
                log("too many consecutive step errors; stopping")
                self.ended = True
            if "ended" in msg.lower() or "episode" in msg.lower():
                self.ended = True
            # check status before going on
            try:
                st = meta_of(self.ctx.call("arena_status"))
                if find_bool(st, ("episode_ended",)):
                    self.ended = True
            except Exception:
                pass
            return False
        self.calls += 1
        self.consec_err = 0
        self.steps += len(rows)
        had = self.have_state
        self.have_state = False
        self._ingest(reply)
        if self.step_has_state is None:
            self.step_has_state = self.have_state
            log("step reply has state", value=self.have_state, keys=list(self.last_meta.keys())[:30])
        if not self.have_state and not self.ended:
            try:
                self.observe()
            except Exception as e:
                log("observe after step failed", err=str(e)[:200])
        if not self.have_state:
            self.pos, self.rv = pred_pos, pred_rv
            self.have_state = had
        return not self.ended

    def _predict(self, rows):
        pos = self.pos.copy(); v = self.vel.copy(); lc = self.last_cmd.copy()
        R = rv2mat(self.rv); w = self.wvel.copy()
        for r in rows:
            c = np.array(r[:3]) * POS_SCALE
            for i in range(3):
                b0, b1, b2 = POS_DYN[i]
                v[i] = b0 * c[i] + b1 * v[i] + b2 * lc[i]
            lc = c
            pos = pos + v
            cr = np.array(r[3:6]) * ROT_SCALE
            for i in range(3):
                a0, a1 = ROT_DYN[i]
                w[i] = a0 * cr[i] + a1 * w[i]
            R = rv2mat(w) @ R
        self.vel, self.last_cmd, self.wvel = v, lc, w
        return pos, mat2rv(R)


# ---------------------------------------------------------------- motions
def plan_rows(rb, target, rtarget, grip, vmax, rmax, n, kp=0.5, kr=0.6):
    """Roll out n rows of P control on a model copy (target in demo frame)."""
    pos = rb.p().copy(); R = rv2mat(rb.rv); v = rb.vel.copy(); lc = rb.last_cmd.copy(); w = rb.wvel.copy()
    rows = []
    for _ in range(n):
        e = target - pos
        a = kp * e / POS_SCALE
        na = np.max(np.abs(a))
        if na > vmax:
            a = a * vmax / na
        er = mat2rv(rv2mat(rtarget) @ R.T)
        ar = kr * er / ROT_SCALE
        nr = np.max(np.abs(ar))
        if nr > rmax:
            ar = ar * rmax / nr
        rows.append([a[0], a[1], a[2], ar[0], ar[1], ar[2], grip])
        c = a * POS_SCALE
        for i in range(3):
            b0, b1, b2 = POS_DYN[i]
            v[i] = b0 * c[i] + b1 * v[i] + b2 * lc[i]
        lc = c; pos = pos + v
        cr = ar * ROT_SCALE
        for i in range(3):
            a0, a1 = ROT_DYN[i]
            w[i] = a0 * cr[i] + a1 * w[i]
        R = rv2mat(w) @ R
    return rows


def goto(rb, name, target, rtarget, grip, tol=0.01, rtol=0.06, vmax=1.0, rmax=1.0,
         max_steps=200, chunk=5, stall_steps=25):
    target = np.asarray(target, float)
    t0 = rb.steps
    best = 1e9; best_at = rb.steps
    while not rb.ended:
        e = np.linalg.norm(target - rb.p())
        er = np.linalg.norm(rot_err(rtarget, rb.rv))
        if e < tol and er < rtol:
            log("reached", phase=name, err=round(e, 4), rerr=round(er, 3), steps=rb.steps - t0, total=rb.steps, pos=rb.p())
            return True
        if rb.steps - t0 >= max_steps:
            log("goto timeout", phase=name, err=round(e, 4), rerr=round(er, 3), pos=rb.p())
            return False
        if e + 0.3 * er < best - 0.002:
            best = e + 0.3 * er; best_at = rb.steps
        elif rb.steps - best_at > stall_steps:
            log("goto stalled", phase=name, err=round(e, 4), rerr=round(er, 3), pos=rb.p())
            return False
        n = chunk if e > 0.04 or er > 0.3 else max(2, chunk // 2)
        rows = plan_rows(rb, target, rtarget, grip, vmax, rmax, n)
        rb.step(rows)
    return False


def hold(rb, name, rtarget, grip, n_min=8, n_max=30, stable=0.0006):
    """Hold the current pose while the gripper actuates; stop once the finger width settles."""
    target = rb.p().copy()
    t0 = rb.steps
    widths = [rb.width()]
    while not rb.ended and rb.steps - t0 < n_max:
        rows = plan_rows(rb, target, rtarget, grip, 0.3, 0.3, 2)
        rb.step(rows)
        widths.append(rb.width())
        if rb.steps - t0 >= n_min and len(widths) >= 3 and abs(widths[-1] - widths[-3]) < stable:
            break
    log("hold done", phase=name, width=round(rb.width(), 4), steps=rb.steps - t0, total=rb.steps)


# ---------------------------------------------------------------- perception
def load_calib():
    with open(os.path.join(HERE, "calib.json")) as fh:
        return json.load(fh)


def pick_agentview(ims):
    ref = None
    try:
        ref = np.load(os.path.join(HERE, "ref_agentview.npy")).astype(float)
    except Exception:
        pass
    best = None
    for i, im in enumerate(ims):
        if im.shape[:2] != (256, 256):
            try:
                from PIL import Image
                im = np.array(Image.fromarray(im).resize((256, 256)))
            except Exception:
                continue
        for flip in (False, True):
            cand = im[::-1] if flip else im
            d = np.abs(cand.astype(float) - ref).mean() if ref is not None else (0 if i == 0 and not flip else 1e9)
            if best is None or d < best[0]:
                best = (d, i, flip, cand)
    if best is None:
        return None, None
    log("agentview chosen", index=best[1], flipped=best[2], diff=round(float(best[0]), 2), n=len(ims))
    return best[3], best[0]


def perceive(im, cal):
    K = np.array(cal["K"]); E = np.array(cal["E"])
    hm = np.array(cal["handle_mean"])
    handle = hm[:2].copy()
    if im is not None:
        F = cab_features(im)
        if F is not None:
            fm = np.array(cal["cab_feat_mean"]); fs = np.array(cal["cab_feat_std"])
            z = np.abs(F - fm) / np.maximum(fs, 1e-6)
            coef = np.array(cal["cab_coef"])
            h = np.array([F[0], F[1], 1.0]) @ coef
            lo = np.array(cal["handle_min"]) - 0.03; hi = np.array(cal["handle_max"]) + 0.03
            ok = z[2] < 8 and z[0] < 8 and z[1] < 8 and np.all(h > lo) and np.all(h < hi)
            log("cabinet features", F=F, z=z, handle_pred=h, ok=bool(ok))
            if ok:
                handle = h
            else:
                handle = np.clip(h, np.array(cal["handle_min"]) - 0.01, np.array(cal["handle_max"]) + 0.01) \
                    if z[2] < 15 else hm[:2]
        else:
            log("cabinet features missing; using mean handle")

    def obj(pm, gm, name):
        g = np.array(gm[:2], float)
        if im is None:
            return g
        Fo = obj_features(im, int(round(pm[0])), int(round(pm[1])))
        if Fo is None:
            log("object not found; prior", obj=name)
            return g
        du = Fo[:2] - np.array(pm[:2])
        if np.linalg.norm(du) > 4.0 or abs(Fo[2] - pm[2]) > 0.5 * pm[2]:
            log("object blob off; prior", obj=name, F=Fo)
            return g
        p0 = ray_plane(K, E, pm[0], pm[1], 0.43); p1 = ray_plane(K, E, Fo[0], Fo[1], 0.43)
        out = g + (p1 - p0)[:2]
        log("object located", obj=name, F=Fo, grasp=out)
        return out

    cook = obj(cal["cook_pix_mean"], cal["cook_grasp_mean"], "cookies")
    choc = obj(cal["choc_pix_mean"], cal["choc_grasp_mean"], "chocolate")
    return handle, cook, choc


# ---------------------------------------------------------------- task
def run(ctx):
    cal = load_calib()
    rb = Robot(ctx)
    try:
        st = meta_of(ctx.call("arena_status"))
        log("arena_status", status=json.dumps(st, default=str)[:3000])
    except Exception as e:
        log("arena_status failed", err=str(e)[:300])
    reply, meta = rb.observe(first=True)
    if rb.have_fing and not (0.06 <= rb.width() <= 0.095):
        log("finger width at start implausible; disabling grasp checks", width=rb.width())
        rb.have_fing = False
        rb.fing_disabled = True
    log("first observation", meta=json.dumps({k: v for k, v in meta.items()}, default=str)[:3000],
        pos=rb.pos, rv=rb.rv, fing=rb.fing, have_state=rb.have_state)
    ims = decode_images(reply)
    im, diff = pick_agentview(ims)
    if im is not None:
        try:
            from PIL import Image
            os.makedirs(OUT, exist_ok=True)
            Image.fromarray(im.astype(np.uint8)).save(os.path.join(OUT, "agentview0.png"))
        except Exception:
            pass
    if diff is not None and diff > 40:
        log("WARNING agentview differs a lot from reference; perception may be off", diff=diff)
    handle, cook, choc = perceive(im, cal)
    hx, hy = float(handle[0]), float(handle[1])
    HZ = float(cal["handle_mean"][2])
    log("plan inputs", handle=[hx, hy, HZ], cookies=cook, chocolate=choc)
    OPEN, CLOSE = -1.0, 1.0
    ZG = float(cal["cook_grasp_mean"][2])  # 0.433
    PULL = 0.24
    cr = cal["cook_rel_release"]; chr_ = cal["choc_rel_end"]
    drop_c = np.array([hx + cr[0], hy + cr[1], HZ + cr[2]])
    drop_h = np.array([hx + chr_[0], hy + chr_[1], HZ + chr_[2]])

    def holding():
        return (not rb.have_fing) or rb.width() > 0.008

    # ---- 1. open the middle drawer
    goto(rb, "pre_handle", [hx, hy - 0.10, HZ], ROT_HANDLE, OPEN, tol=0.01, rtol=0.05, max_steps=160)
    for attempt, dy in enumerate((0.0, 0.008, -0.006)):
        if rb.ended:
            break
        goto(rb, "handle", [hx, hy + dy, HZ], ROT_HANDLE, OPEN, tol=0.003, rtol=0.03, vmax=0.5, max_steps=120)
        hold(rb, "grip_handle", ROT_HANDLE, CLOSE, n_min=15, n_max=30)
        if holding():
            break
        log("handle grasp missed", attempt=attempt, width=rb.width())
        hold(rb, "reopen_handle", ROT_HANDLE, OPEN, n_min=8, n_max=20)
        goto(rb, "handle_backoff", [hx, hy - 0.05, HZ], ROT_HANDLE, OPEN, tol=0.008, rtol=0.05, max_steps=60)
    goto(rb, "pull", [hx, hy - PULL, HZ], ROT_HANDLE, CLOSE, tol=0.006, rtol=0.08, vmax=0.8, max_steps=160)
    log("after pull", width=rb.width(), holding=holding())
    hold(rb, "release_handle", ROT_HANDLE, OPEN, n_min=10, n_max=25)
    goto(rb, "retreat", [hx, hy - PULL - 0.11, HZ], ROT_HANDLE, OPEN, tol=0.015, rtol=0.1, vmax=0.8, max_steps=80)

    def pick(name, xy, z_above):
        goto(rb, "above_" + name, [xy[0], xy[1], z_above], ROT_DOWN, OPEN, tol=0.008, rtol=0.04, max_steps=220)
        for attempt in range(3):
            if rb.ended:
                return
            goto(rb, "descend_" + name, [xy[0], xy[1], ZG], ROT_DOWN, OPEN, tol=0.004, rtol=0.04, vmax=0.6, max_steps=150)
            hold(rb, "grip_" + name, ROT_DOWN, CLOSE, n_min=15, n_max=30)
            if holding() or attempt == 2:
                goto(rb, "lift_" + name, [xy[0], xy[1], 0.74], ROT_DOWN, CLOSE, tol=0.02, rtol=0.08, max_steps=100)
                if holding() or attempt == 2:
                    return
                log("object dropped during lift", obj=name, width=rb.width())
            else:
                log("grasp missed", obj=name, attempt=attempt, width=rb.width())
            hold(rb, "reopen_" + name, ROT_DOWN, OPEN, n_min=8, n_max=20)
            goto(rb, "reabove_" + name, [xy[0], xy[1], 0.55], ROT_DOWN, OPEN, tol=0.01, rtol=0.05, max_steps=80)

    def place(name, drop, z_travel):
        goto(rb, "over_drawer_" + name, [drop[0], drop[1], z_travel], ROT_DOWN, CLOSE, tol=0.015, rtol=0.06, max_steps=220)
        goto(rb, "lower_" + name, drop, ROT_DOWN, CLOSE, tol=0.01, rtol=0.06, vmax=0.6, max_steps=120)
        log("before release", obj=name, width=rb.width(), holding=holding())
        hold(rb, "drop_" + name, ROT_DOWN, OPEN, n_min=12, n_max=25)
        goto(rb, "up_" + name, [drop[0], drop[1], 0.90], ROT_DOWN, OPEN, tol=0.02, rtol=0.1, max_steps=100)

    # ---- 2. cookies
    pick("cookies", cook, 0.63)
    place("cookies", drop_c, 0.93)
    # ---- 3. chocolate
    pick("choc", choc, 0.65)
    place("choc", drop_h, 0.90)
    log("sequence finished", steps=rb.steps, calls=rb.calls, ended=rb.ended, success=rb.success)
    if not rb.ended:
        try:
            st = meta_of(ctx.call("arena_status"))
            log("final arena_status", status=json.dumps(st, default=str)[:2000])
        except Exception as e:
            log("final status failed", err=str(e)[:300])
    return rb


def main(ctx):
    try:
        run(ctx)
    except Exception as e:
        log("controller exception", err=str(e)[:1000], tb=traceback.format_exc()[-3000:])
    finally:
        save_log()

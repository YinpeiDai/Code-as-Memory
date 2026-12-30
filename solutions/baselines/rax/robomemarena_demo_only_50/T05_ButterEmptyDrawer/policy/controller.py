"""T05_ButterEmptyDrawer controller (v1, demo-derived, offline-developed).

Task: open+close top, middle, bottom drawer in order; put butter into the empty drawer.

Pipeline / transition table
  PERCEIVE   -> estimate cabinet handle H(x,y) from agentview frame-0 (dark-mask centroid regression)
  CHECK top  -> CHECK mid -> CHECK bot      (each: approach, grasp, pull 0.18, push closed, release, retreat)
  OPEN target drawer (MIDDLE: no visual cue separates mid/bot in 50 demos; prior 40/50)
  PICK butter (fixed table pose, optional pixel-shift correction)
  PLACE butter over open drawer, descend until task_complete, release if still not complete
Every step has a step timeout; failures escalate (retry grasp with offsets) or continue to the next step.
main() never raises; it returns when the episode ends or the pipeline is done.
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

VERSION = "v1"
HERE = os.path.dirname(os.path.abspath(__file__))
LOG_PATH = "/workspace/output/controller_log.txt"

# ---------------- tunables (from 50 demos; see memory/PROGRESS.md) ----------------
POS_SCALE = 0.05          # m per unit action
ROT_SCALE = 0.5           # rad per unit action
KP = np.array([1.3, 1.3, 1.6])   # per-axis PD (experiments/pdsim3.py: xy alpha .02-.1/beta .6-.9, z alpha .06-.2/beta .4-.75)
KD = np.array([8.0, 8.0, 4.0])
KP_R, KD_R = 1.0, 1.0     # PD on rotation
ROT_CLIP = 0.25           # rad per step (expert clipped at 0.5 action)
NOM_A = np.array([0.05, 0.05, 0.125])   # nominal plant (fit on demos) for in-chunk prediction
NOM_B = np.array([0.795, 0.795, 0.52])

START_POS = np.array([-0.0585, 0.0, 0.6713])
H_DEFAULT = np.array([0.1349, 0.4629])          # mean top-handle grasp xy over demos
H_RANGE = (np.array([0.095, 0.42]), np.array([0.18, 0.51]))  # demos 0.117-0.155 / 0.444-0.483
CAB_WIN = (160, 256, 85, 200)   # u0,u1,v0,v1
CAB_DARK = 70
CAB_W = np.array([[-2.313959557455179e-05, 0.009078229470084829],
                  [0.009640643212711405, -0.0035358937303329938],
                  [-1.1338255007982498, -0.9394858008653173]])
CAB_UV_RANGE = (np.array([198.0, 126.0]), np.array([214.0, 139.0]))

Z_GRASP = {"top": 0.671, "middle": 0.605, "bottom": 0.531}
FLOOR = {"top": 0.650, "middle": 0.580, "bottom": 0.510}
GRASP_DY = 0.001          # grasp at H.y + this
PRE_DY = -0.086           # retreat / pre-grasp offset
PULL_DY = -0.190          # pull target (drawer limit ~ -0.18)
PULL_OK_DY = -0.150       # opened enough
PUSH_DY = -0.004          # push target (drawer closes at ~ -0.012); small overshoot = gentle force
PUSH_OK_DY = -0.035       # closed enough
OPEN_CHECK_DY = -0.165    # considered fully open

TARGET_DRAWER = "middle"

BUTTER_GRASP = np.array([0.1105, -0.2021, 0.4372])
BUTTER_ABOVE = np.array([0.1110, -0.1900, 0.6360])
BUTTER_UV = np.array([98.88, 160.44])
BUTTER_WIN = (85, 115, 145, 178)
LIFT_Z = 0.765
TRANSIT_Z = 0.86
PLACE_REL = {"middle": np.array([-0.010, -0.090]), "bottom": np.array([-0.005, -0.120]),
             "top": np.array([-0.010, -0.090])}
PLACE_Z_STEPS = {"middle": [0.770, 0.745, 0.720, 0.700], "bottom": [0.735, 0.70, 0.66, 0.635],
                 "top": [0.80, 0.78, 0.76]}

R_HANDLE_RV = np.array([4.71238898, 0.0, 0.0])
R_DOWN_RV = np.array([math.pi, 0.0, 0.0])

AG_K = np.array([[231.76450198781714, 0.0, 127.5], [0.0, 309.01933598375615, 127.5], [0.0, 0.0, 1.0]])
AG_E = np.array([[-7.268184498698815e-08, 0.9999999999999858, -1.521152659944569e-07, 3.3935440507953763e-07],
                 [0.6282664504107425, -7.268184498698815e-08, -0.7779982437565529, 0.4477188634947732],
                 [-0.7779982437565529, -1.521152659944569e-07, -0.6282664504107283, 2.0169794929074567]])

MAX_TOTAL_STEPS = 3000
STALL_SPEED = 0.0008       # m/step averaged over a chunk
VIA = dict(tol=0.012, vtol=0.05, rtol=0.12)   # pass-through waypoint


# ---------------- logging ----------------
def log(*a):
    msg = " ".join(str(x) for x in a)
    line = "[%s %.1f] %s" % (VERSION, time.time() % 100000, msg)
    try:
        print(line, flush=True)
    except Exception:
        pass
    try:
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
        with open(LOG_PATH, "a") as fh:
            fh.write(line + "\n")
    except Exception:
        pass


# ---------------- rotation math ----------------
def rv_to_mat(rv):
    rv = np.asarray(rv, dtype=float)
    th = float(np.linalg.norm(rv))
    if th < 1e-9:
        return np.eye(3)
    k = rv / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * Kx + (1 - math.cos(th)) * (Kx @ Kx)


def mat_to_rv(R):
    c = (np.trace(R) - 1.0) / 2.0
    c = max(-1.0, min(1.0, c))
    th = math.acos(c)
    if th < 1e-7:
        return np.zeros(3)
    if th > math.pi - 1e-4:
        # near pi: axis from the diagonal
        A = (R + np.eye(3)) / 2.0
        i = int(np.argmax(np.diag(A)))
        k = A[:, i] / math.sqrt(max(A[i, i], 1e-12))
        return k * th
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * math.sin(th))
    return w * th


def quat_to_mat(q, wlast=True):
    q = np.asarray(q, dtype=float)
    if wlast:
        x, y, z, w = q
    else:
        w, x, y, z = q
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


R_HANDLE = rv_to_mat(R_HANDLE_RV)
R_DOWN = rv_to_mat(R_DOWN_RV)


# ---------------- reply parsing ----------------
def _blocks(reply):
    if isinstance(reply, dict):
        return reply.get("content", []) or []
    return []


def reply_meta(reply):
    meta = {}
    if isinstance(reply, dict):
        sc = reply.get("structuredContent")
        if isinstance(sc, dict):
            meta.update(sc)
    for b in _blocks(reply):
        if isinstance(b, dict) and b.get("type") == "text":
            try:
                d = json.loads(b.get("text", ""))
                if isinstance(d, dict):
                    for k, v in d.items():
                        meta.setdefault(k, v)
            except Exception:
                pass
    return meta


def _walk(obj, path=()):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _walk(v, path + (str(k).lower(),))
    elif isinstance(obj, list):
        if obj and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in obj):
            yield path, obj
        elif obj and all(isinstance(x, list) for x in obj) and len(obj) <= 200:
            # list of vectors: report the last one (latest state)
            last = obj[-1]
            if last and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in last):
                yield path + ("[last]",), last
            for x in obj[-1:]:
                if isinstance(x, (dict, list)):
                    yield from _walk(x, path + ("[last]",))
        else:
            for i, x in enumerate(obj[-3:]):
                if isinstance(x, (dict, list)):
                    yield from _walk(x, path + ("[%d]" % i,))
    return


def _find_key(obj, names):
    """Recursively find first value whose key is in names."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).lower() in names:
                return v
        for v in obj.values():
            r = _find_key(v, names)
            if r is not None:
                return r
    elif isinstance(obj, list):
        for v in obj[-3:]:
            r = _find_key(v, names)
            if r is not None:
                return r
    return None


class StateReader:
    """Find (pos, R, finger_gap) in replies; locks onto a layout validated at the start pose."""

    def __init__(self):
        self.mode = None   # (kind, path or paths)
        self.rot_kind = "rv"

    @staticmethod
    def _cands(meta):
        c8, c3, c4, c2, c6, c7 = [], [], [], [], [], []
        for path, v in _walk(meta):
            n = len(v)
            d = {8: c8, 3: c3, 4: c4, 2: c2, 6: c6, 7: c7}.get(n)
            if d is not None:
                d.append((path, [float(x) for x in v]))
        return c8, c3, c4, c2, c6, c7

    @staticmethod
    def _rot(v, kind):
        if kind == "rv":
            return rv_to_mat(v)
        if kind == "quat_xyzw":
            return quat_to_mat(v, True)
        if kind == "quat_wxyz":
            return quat_to_mat(v, False)
        if kind == "euler":
            rx, ry, rz = v
            cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
            Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
            Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
            Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
            return Rz @ Ry @ Rx
        return rv_to_mat(v)

    def _score_pose(self, pos, R):
        e = float(np.linalg.norm(np.asarray(pos) - START_POS))
        down = -float(R[2, 2])  # gripper z axis pointing down -> R[2,2] ~ -1
        return e, down

    def calibrate(self, meta):
        """Choose a state layout using the known start pose. Returns True if validated."""
        c8, c3, c4, c2, c6, c7 = self._cands(meta)
        options = []
        pri = lambda p: (0 if any(("state" in s or "proprio" in s) for s in p) else 1)
        for path, v in c8:
            for kind in ("rv", "euler"):
                options.append((pri(path), ("vec8", path, kind), v[:3], self._rot(v[3:6], kind)))
        for path, v in c7:  # pos + quat ?
            for kind in ("quat_xyzw", "quat_wxyz"):
                options.append((pri(path) + 1, ("vec7", path, kind), v[:3], self._rot(v[3:7], kind)))
        for path, v in c6:
            for kind in ("rv", "euler"):
                options.append((pri(path) + 1, ("vec6", path, kind), v[:3], self._rot(v[3:6], kind)))
        # separate keys
        posc = [(p, v) for p, v in c3 if any("pos" in s for s in p)]
        rotc = [(p, v) for p, v in c3 if any(("axis" in s or "rot" in s or "ori" in s or "aa" == s) for s in p)]
        quatc = [(p, v) for p, v in c4 if any("quat" in s for s in p)]
        for pp, pv in posc:
            for rp, rvv in rotc:
                for kind in ("rv", "euler"):
                    options.append((2, ("split3", pp, rp, kind), pv, self._rot(rvv, kind)))
            for qp, qv in quatc:
                for kind in ("quat_xyzw", "quat_wxyz"):
                    options.append((2, ("splitq", pp, qp, kind), pv, self._rot(qv, kind)))
        best = None
        for pr, mode, pos, R in options:
            e, down = self._score_pose(pos, R)
            ok = e < 0.05 and down > 0.9
            key = (0 if ok else 1, pr, e - 0.01 * down)
            if best is None or key < best[0]:
                best = (key, mode, ok)
        if best is None:
            log("STATE calibrate: no candidates; meta keys", list(meta.keys())[:30])
            return False
        self.mode = best[1]
        log("STATE calibrate mode", self.mode, "validated", best[2])
        return best[2]

    def read(self, meta):
        """Return dict(pos, R, gap) or None."""
        if self.mode is None:
            self.calibrate(meta)
            if self.mode is None:
                return None
        vals = {p: v for p, v in _walk(meta)}
        m = self.mode
        try:
            gap = None
            if m[0] == "vec8":
                v = vals.get(m[1])
                if v is None:
                    raise KeyError("missing")
                pos, R = np.array(v[:3]), self._rot(v[3:6], m[2])
                gap = abs(v[6]) + abs(v[7])
            elif m[0] in ("vec7", "vec6"):
                v = vals.get(m[1])
                if v is None:
                    raise KeyError("missing")
                pos = np.array(v[:3])
                R = self._rot(v[3:7] if m[0] == "vec7" else v[3:6], m[2])
            else:
                pv, rv = vals.get(m[1]), vals.get(m[2])
                if pv is None or rv is None:
                    raise KeyError("missing")
                pos, R = np.array(pv), self._rot(rv, m[3])
            if gap is None:
                for p, v in vals.items():
                    if len(v) == 2 and any(("finger" in s or "gripper" in s) for s in p):
                        gap = abs(v[0]) + abs(v[1])
                        break
            return {"pos": pos, "R": R, "gap": gap}
        except Exception:
            # layout changed? recalibrate loosely (no start-pose validation possible now)
            old = self.mode
            self.mode = None
            self.calibrate(meta)
            if self.mode is None or self.mode == old:
                self.mode = old
                return None
            return self.read(meta)


def _strings(obj, depth=0):
    if depth > 6:
        return
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _strings(v, depth + 1)
    elif isinstance(obj, list):
        for v in obj[:8]:
            yield from _strings(v, depth + 1)
    elif isinstance(obj, str) and len(obj) > 2000:
        yield obj


def decode_images(reply, meta=None):
    out = []
    blocks = [b for b in _blocks(reply) if isinstance(b, dict) and b.get("type") == "image"]
    if not blocks and meta:
        for s in _strings(meta):
            if s.startswith("data:"):
                s = s.split(",", 1)[-1]
            blocks.append({"type": "image", "data": s})
    for b in blocks:
        if not isinstance(b, dict) or b.get("type") != "image":
            continue
        try:
            raw = base64.b64decode(b.get("data", ""))
            from PIL import Image
            im = Image.open(io.BytesIO(raw))
            if im.mode not in ("RGB", "RGBA"):
                continue
            a = np.asarray(im.convert("RGB"))
            out.append(a)
        except Exception as ex:
            log("image decode failed", repr(ex))
    return out


_REF = None


def ref_image():
    global _REF
    if _REF is None:
        try:
            _REF = np.load(os.path.join(HERE, "ref_agentview.npy")).astype(float)
        except Exception as ex:
            log("ref load failed", repr(ex))
            _REF = False
    return _REF


def pick_agentview(images):
    """Return the agentview image (upright as in demos) or None."""
    ref = ref_image()
    best = None
    for a in images:
        if a.shape[0] != 256 or a.shape[1] != 256:
            try:
                from PIL import Image
                a = np.asarray(Image.fromarray(a).resize((256, 256)))
            except Exception:
                continue
        for name, t in (("id", a), ("flipud", a[::-1]), ("rot180", a[::-1, ::-1]), ("fliplr", a[:, ::-1])):
            if ref is False:
                d = 0.0 if name == "id" else 1.0
            else:
                d = float(np.abs(t.astype(float) - ref).mean())
            if best is None or d < best[0]:
                best = (d, name, t)
    if best is None:
        return None, None
    return best[2], (best[0], best[1])


def estimate_cabinet(img):
    u0, u1, v0, v1 = CAB_WIN
    a = img[v0:v1, u0:u1].astype(float)
    m = a.max(-1) < CAB_DARK
    n = int(m.sum())
    if n < 1500 or n > 7000:
        return None, {"why": "mask size %d" % n}
    v, u = np.nonzero(m)
    uc, vc = u.mean() + u0, v.mean() + v0
    info = {"uc": round(uc, 2), "vc": round(vc, 2), "n": n}
    if not (CAB_UV_RANGE[0][0] <= uc <= CAB_UV_RANGE[1][0] and CAB_UV_RANGE[0][1] <= vc <= CAB_UV_RANGE[1][1]):
        info["why"] = "centroid outside tested range"
        return None, info
    H = np.array([uc, vc, 1.0]) @ CAB_W
    if not (np.all(H >= H_RANGE[0]) and np.all(H <= H_RANGE[1])):
        info["why"] = "H outside range %s" % H
        return None, info
    return H, info


def pixel_to_table(u, v, z):
    """Back-project agentview pixel onto horizontal plane z (world)."""
    Rm, t = AG_E[:, :3], AG_E[:, 3]
    ray_c = np.array([(u - AG_K[0, 2]) / AG_K[0, 0], (v - AG_K[1, 2]) / AG_K[1, 1], 1.0])
    cam = -Rm.T @ t
    ray_w = Rm.T @ ray_c
    s = (z - cam[2]) / ray_w[2]
    return cam + s * ray_w


def estimate_butter(img):
    u0, u1, v0, v1 = BUTTER_WIN
    w = img[v0:v1, u0:u1].astype(float)
    tab = np.median(w.reshape(-1, 3), 0)
    m = np.abs(w - tab).sum(-1) > 60
    n = int(m.sum())
    if n < 40 or n > 140:
        return None, {"why": "butter mask %d" % n}
    v, u = np.nonzero(m)
    uc, vc = u.mean() + u0, v.mean() + v0
    du, dv = uc - BUTTER_UV[0], vc - BUTTER_UV[1]
    info = {"uc": round(uc, 2), "vc": round(vc, 2), "n": n}
    if abs(du) < 1.0 and abs(dv) < 1.0:
        return np.zeros(2), info
    p_ref = pixel_to_table(BUTTER_UV[0], BUTTER_UV[1], 0.437)
    p_new = pixel_to_table(uc, vc, 0.437)
    d = (p_new - p_ref)[:2]
    if np.linalg.norm(d) > 0.03:
        info["why"] = "shift too large %s" % d
        return None, info
    return d, info


# ---------------- robot I/O ----------------
class Robot:
    def __init__(self, ctx):
        self.ctx = ctx
        self.sr = StateReader()
        self.steps = 0
        self.ended = False
        self.complete = False
        self.pos = None
        self.R = None
        self.gap = None
        self.vel = np.zeros(3)
        self.wvel = np.zeros(3)
        self.last_meta = {}
        self.last_images = []
        self.grip = -1.0
        self.remaining = None
        self.errors = 0

    def _update_flags(self, meta):
        if _find_key(meta, {"episode_ended"}) is True:
            self.ended = True
        if _find_key(meta, {"task_complete"}) is True:
            self.complete = True
            self.ended = True
        lim = _find_key(meta, {"episode_limits"})
        if isinstance(lim, dict):
            for k, v in lim.items():
                if "remaining" in str(k).lower() and isinstance(v, (int, float)):
                    self.remaining = v

    def _ingest(self, reply, nsteps):
        meta = reply_meta(reply)
        self.last_meta = meta
        self._update_flags(meta)
        imgs = decode_images(reply, meta)
        if imgs:
            self.last_images = imgs
        st = self.sr.read(meta)
        if st is not None:
            if self.pos is not None and nsteps > 0:
                self.vel = (st["pos"] - self.pos) / nsteps
                dR = st["R"] @ self.R.T
                self.wvel = mat_to_rv(dR) / nsteps
            elif nsteps == 0:
                pass
            self.pos, self.R = st["pos"], st["R"]
            if st["gap"] is not None:
                self.gap = st["gap"]
        return meta

    def observe(self):
        reply = self.ctx.call("arena_observe")
        return self._ingest(reply, 0)

    def step(self, rows):
        if self.ended:
            return False
        rows = [[float(max(-1.0, min(1.0, x))) for x in r] for r in rows]
        if self.remaining is not None and self.remaining >= 0:
            rows = rows[:max(1, int(self.remaining))]
        try:
            reply = self.ctx.call("arena_step", actions=rows)
        except Exception as ex:
            self.errors += 1
            log("arena_step error", self.errors, repr(ex)[:500])
            txt = repr(ex).lower()
            if "ended" in txt or "no interactive episode" in txt or self.errors >= 4:
                self.ended = True
                return False
            try:
                time.sleep(0.5)
                self.observe()
            except Exception as ex2:
                log("observe after error failed", repr(ex2)[:300])
            return not self.ended
        self.errors = 0
        self.steps += len(rows)
        self._ingest(reply, len(rows))
        if self.steps >= MAX_TOTAL_STEPS:
            log("MAX_TOTAL_STEPS reached")
            self.ended = True
        return not self.ended


# ---------------- motion primitives ----------------
def plan_rows(rb, tgt_pos, tgt_R, grip, n, vmax=None):
    """PD rows for n steps using nominal model prediction inside the chunk."""
    rows = []
    p = rb.pos.copy()
    v = rb.vel.copy()
    Rc = rb.R.copy()
    w = rb.wvel.copy()
    for _ in range(n):
        e = tgt_pos - p
        c = KP * e - KD * v
        mx = np.max(np.abs(c))
        lim = POS_SCALE if vmax is None else min(POS_SCALE, vmax)
        if mx > lim:
            c = c * (lim / mx)
        er = mat_to_rv(tgt_R @ Rc.T) if tgt_R is not None else np.zeros(3)
        cr = KP_R * er - KD_R * w
        mr = np.max(np.abs(cr))
        if mr > ROT_CLIP:
            cr = cr * (ROT_CLIP / mr)
        rows.append(list(c / POS_SCALE) + list(cr / ROT_SCALE) + [grip])
        v = NOM_B * v + NOM_A * c
        p = p + v
        w = 0.58 * w + 0.094 * cr
        Rc = rv_to_mat(w) @ Rc
    return rows


def move_to(rb, tgt_pos, tgt_R, grip, tol=0.004, vtol=0.0008, rtol=0.03, max_steps=150,
            name="move", vmax=None, stall_exit=False, settle_tol=0.012):
    """Drive to target; returns dict(ok, why, steps)."""
    tgt_pos = np.asarray(tgt_pos, dtype=float)
    t0 = rb.steps
    stall = 0
    while not rb.ended:
        if rb.pos is None:
            rb.observe()
            if rb.pos is None:
                return {"ok": False, "why": "no state"}
        e = float(np.linalg.norm(tgt_pos - rb.pos))
        er = float(np.linalg.norm(mat_to_rv(tgt_R @ rb.R.T))) if tgt_R is not None else 0.0
        sp = float(np.linalg.norm(rb.vel))
        if e < tol and sp < vtol and er < rtol:
            return {"ok": True, "why": "reached", "steps": rb.steps - t0, "err": e}
        if rb.steps - t0 > 6:
            stall = stall + 1 if sp < STALL_SPEED else 0
            if stall >= 4 and (stall_exit or e < settle_tol):
                return {"ok": e < settle_tol, "why": "stalled", "steps": rb.steps - t0, "err": e}
        if rb.steps - t0 >= max_steps:
            return {"ok": False, "why": "timeout", "steps": rb.steps - t0, "err": e}
        n = 4 if e > 0.03 else 2
        n = min(n, max(1, max_steps - (rb.steps - t0)))
        rows = plan_rows(rb, tgt_pos, tgt_R, grip, n, vmax=vmax)
        rb.step(rows)
    return {"ok": False, "why": "ended", "steps": rb.steps - t0}


def hold(rb, grip, n, tgt_pos=None, tgt_R=None):
    tp = rb.pos.copy() if tgt_pos is None else np.asarray(tgt_pos, dtype=float)
    tR = rb.R.copy() if tgt_R is None else tgt_R
    done = 0
    while done < n and not rb.ended:
        k = min(4, n - done)
        rb.step(plan_rows(rb, tp, tR, grip, k))
        done += k


def gripper(rb, close, tgt_pos=None, tgt_R=None, min_steps=8, max_steps=30):
    g = 1.0 if close else -1.0
    rb.grip = g
    tp = rb.pos.copy() if tgt_pos is None else np.asarray(tgt_pos, dtype=float)
    tR = rb.R.copy() if tgt_R is None else tgt_R
    t0 = rb.steps
    last = rb.gap
    still = 0
    while rb.steps - t0 < max_steps and not rb.ended:
        rb.step(plan_rows(rb, tp, tR, g, 2))
        if rb.gap is not None and last is not None:
            still = still + 1 if abs(rb.gap - last) < 0.0006 else 0
        last = rb.gap
        if rb.steps - t0 >= min_steps and still >= 2:
            break
    return rb.gap


# ---------------- task steps ----------------
class Task:
    def __init__(self, rb):
        self.rb = rb
        self.H = H_DEFAULT.copy()
        self.gap_ok = True   # finger gap readings usable
        self.open_gap = None
        self.results = {}

    def handle_pos(self, drawer, dy=GRASP_DY, dz=0.0):
        return np.array([self.H[0], self.H[1] + dy, Z_GRASP[drawer] + dz])

    def grasp_handle(self, drawer):
        """From somewhere in front of the cabinet at handle orientation: approach and close on handle."""
        rb = self.rb
        for attempt in range(3):
            dy = GRASP_DY + [0.0, 0.006, -0.006][attempt]
            dz = [0.0, 0.0, 0.004][attempt]
            pre = self.handle_pos(drawer, PRE_DY, dz)
            r = move_to(rb, pre, R_HANDLE, -1.0, tol=0.008, vtol=0.004, rtol=0.06, max_steps=120,
                        name="pre_" + drawer)
            log("pre-grasp", drawer, attempt, r, "pos", np.round(rb.pos, 4))
            tgt = self.handle_pos(drawer, dy, dz)
            r = move_to(rb, tgt, R_HANDLE, -1.0, tol=0.003, vtol=0.0012, rtol=0.04, max_steps=80,
                        name="approach_" + drawer, vmax=0.03, stall_exit=True)
            log("approach", drawer, attempt, r, "pos", np.round(rb.pos, 4))
            if rb.ended:
                return False
            gap = gripper(rb, True, tgt_pos=rb.pos.copy(), tgt_R=R_HANDLE, min_steps=10, max_steps=30)
            log("closed on handle", drawer, "gap", gap)
            if not self.gap_ok or gap is None or gap > 0.006:
                return True
            # closed on nothing: reopen and retry
            log("grasp miss", drawer, "attempt", attempt)
            gripper(rb, False, tgt_R=R_HANDLE, min_steps=6, max_steps=20)
            move_to(rb, self.handle_pos(drawer, PRE_DY), R_HANDLE, -1.0, tol=0.01, vtol=0.003,
                    max_steps=60)
        return True  # proceed anyway (pull will verify)

    def pull(self, drawer):
        rb = self.rb
        tgt = np.array([self.H[0], self.H[1] + PULL_DY, Z_GRASP[drawer]])
        r = move_to(rb, tgt, R_HANDLE, 1.0, tol=0.004, vtol=0.0008, max_steps=90, name="pull",
                    vmax=0.035, stall_exit=True)
        dy = rb.pos[1] - self.H[1]
        log("pull", drawer, r, "dy", round(float(dy), 4), "gap", rb.gap)
        hold(rb, 1.0, 4, tgt_pos=rb.pos.copy(), tgt_R=R_HANDLE)
        return dy <= PULL_OK_DY

    def push(self, drawer):
        rb = self.rb
        tgt = np.array([self.H[0], self.H[1] + PUSH_DY, Z_GRASP[drawer]])
        r = move_to(rb, tgt, R_HANDLE, 1.0, tol=0.003, vtol=0.0008, max_steps=100, name="push",
                    vmax=0.035, stall_exit=True)
        dy = rb.pos[1] - self.H[1]
        log("push", drawer, r, "dy", round(float(dy), 4))
        return dy >= PUSH_OK_DY

    def release_and_retreat(self, drawer, retreat_dy=PRE_DY):
        rb = self.rb
        gripper(rb, False, tgt_pos=rb.pos.copy(), tgt_R=R_HANDLE, min_steps=8, max_steps=20)
        tgt = np.array([self.H[0] + 0.005, self.H[1] + retreat_dy, rb.pos[2]])
        r = move_to(rb, tgt, R_HANDLE, -1.0, tol=0.012, vtol=0.05, rtol=0.12, max_steps=80,
                    name="retreat")
        log("retreat", drawer, r, "pos", np.round(rb.pos, 4))

    def check_drawer(self, drawer):
        """open fully then close; returns True if open&close were both measured."""
        rb = self.rb
        opened = closed = False
        for attempt in range(2):
            self.grasp_handle(drawer)
            if rb.ended:
                return False
            opened = self.pull(drawer)
            if rb.ended:
                return False
            if opened:
                break
            log("pull failed", drawer, "attempt", attempt, "-> release and regrasp")
            # push back whatever moved, release, retreat
            self.push(drawer)
            self.release_and_retreat(drawer)
        closed = self.push(drawer)
        if not closed and not rb.ended:
            log("push not closed; second push")
            closed = self.push(drawer)
        self.release_and_retreat(drawer)
        self.results[drawer] = (opened, closed)
        log("CHECK", drawer, "opened", opened, "closed", closed, "steps", rb.steps)
        return opened and closed

    def open_target(self, drawer):
        rb = self.rb
        ok = False
        for attempt in range(2):
            self.grasp_handle(drawer)
            if rb.ended:
                return False
            ok = self.pull(drawer)
            if ok:
                break
            self.release_and_retreat(drawer)
        gripper(rb, False, tgt_pos=rb.pos.copy(), tgt_R=R_HANDLE, min_steps=8, max_steps=20)
        log("target open", drawer, ok, "dy", round(float(rb.pos[1] - self.H[1]), 4))
        # back off away from cabinet at handle height, then up
        p = rb.pos.copy()
        move_to(rb, np.array([p[0], self.H[1] - 0.32, p[2]]), R_HANDLE, -1.0, tol=0.015, vtol=0.05,
                rtol=0.12, max_steps=60)
        move_to(rb, np.array([rb.pos[0], rb.pos[1], 0.745]), R_HANDLE, -1.0, tol=0.015, vtol=0.05,
                rtol=0.12, max_steps=50)
        return ok

    def pick_butter(self, shift):
        rb = self.rb
        above = BUTTER_ABOVE.copy()
        grasp = BUTTER_GRASP.copy()
        above[:2] += shift
        grasp[:2] += shift
        r = move_to(rb, above, R_DOWN, -1.0, tol=0.008, vtol=0.004, rtol=0.04, max_steps=150)
        log("above butter", r, np.round(rb.pos, 4))
        for attempt in range(2):
            r = move_to(rb, grasp, R_DOWN, -1.0, tol=0.003, vtol=0.0012,
                        rtol=0.03, max_steps=100, vmax=0.03, stall_exit=True)
            log("at butter", r, np.round(rb.pos, 4))
            gap = gripper(rb, True, tgt_pos=grasp, tgt_R=R_DOWN, min_steps=12, max_steps=30)
            log("butter closed gap", gap)
            r = move_to(rb, np.array([grasp[0], grasp[1], LIFT_Z]), R_DOWN, 1.0, tol=0.015, vtol=0.05,
                        rtol=0.08, max_steps=80)
            log("lifted", r, "gap", rb.gap)
            if not self.gap_ok or rb.gap is None or rb.gap > 0.01:
                return True
            log("butter grasp miss, retry")
            gripper(rb, False, min_steps=6, max_steps=15)
            move_to(rb, above, R_DOWN, -1.0, tol=0.008, vtol=0.003, max_steps=60)
        return False

    def place(self, drawer):
        rb = self.rb
        rel = PLACE_REL[drawer]
        xy = np.array([self.H[0] + rel[0], self.H[1] + rel[1]])
        # transit high, first move up, then over
        move_to(rb, np.array([rb.pos[0], rb.pos[1], TRANSIT_Z]), R_DOWN, 1.0, tol=0.03, vtol=0.05,
                rtol=0.1, max_steps=60)
        r = move_to(rb, np.array([xy[0], xy[1], TRANSIT_Z]), R_DOWN, 1.0, tol=0.008, vtol=0.003,
                    rtol=0.05, max_steps=150)
        log("over drawer", r, np.round(rb.pos, 4))
        for z in PLACE_Z_STEPS[drawer]:
            if rb.ended:
                return
            r = move_to(rb, np.array([xy[0], xy[1], z]), R_DOWN, 1.0, tol=0.004, vtol=0.002,
                        rtol=0.05, max_steps=60, vmax=0.02)
            log("descend", z, r, np.round(rb.pos, 4), "complete", rb.complete)
            if rb.ended:
                return
            hold(rb, 1.0, 4)
        if rb.ended:
            return
        log("releasing butter")
        gripper(rb, False, min_steps=10, max_steps=20)
        hold(rb, -1.0, 10)
        if not rb.ended:
            move_to(rb, np.array([rb.pos[0], rb.pos[1], TRANSIT_Z]), R_DOWN, -1.0, tol=0.01, vtol=0.003,
                    max_steps=60)
            hold(rb, -1.0, 20)


def main(ctx):
    t_start = time.time()
    rb = Robot(ctx)
    meta = {}
    log("controller", VERSION, "start")
    try:
        reply = ctx.call("arena_observe")
        meta = rb._ingest(reply, 0)
        try:
            dump = {k: v for k, v in meta.items() if k not in ("images",)}
            s = json.dumps(dump, default=str)
            log("first meta (truncated):", s[:3000])
            log("content block types:", [b.get("type") for b in _blocks(reply) if isinstance(b, dict)])
        except Exception:
            pass
    except Exception:
        log("initial observe failed", traceback.format_exc())
    task = Task(rb)

    # perception
    H_src = "default"
    shift = np.zeros(2)
    try:
        img, info = pick_agentview(rb.last_images)
        log("agentview pick", info, "n_images", len(rb.last_images))
        if img is not None:
            H, cinfo = estimate_cabinet(img)
            log("cabinet", H, cinfo)
            if H is not None:
                task.H = H
                H_src = "vision"
            b, binfo = estimate_butter(img)
            log("butter", b, binfo)
            if b is not None:
                shift = b
            try:
                from PIL import Image
                os.makedirs("/workspace/output", exist_ok=True)
                Image.fromarray(img).save("/workspace/output/agentview_start.png")
            except Exception:
                pass
    except Exception:
        log("perception error", traceback.format_exc())
    log("H", np.round(task.H, 4), "src", H_src, "butter shift", shift)

    if rb.pos is None:
        try:
            rb.observe()
        except Exception:
            log("observe failed", traceback.format_exc())
    if rb.pos is None:
        log("FATAL: no state; cannot run closed loop")
        return
    log("start pos", np.round(rb.pos, 4), "R33", round(float(rb.R[2, 2]), 3), "gap", rb.gap)
    if rb.gap is None or not (0.05 < rb.gap < 0.11):
        task.gap_ok = False
        log("finger gap checks disabled (gap", rb.gap, ")")

    def run(name, fn, *a):
        if rb.ended:
            return None
        try:
            t0 = rb.steps
            r = fn(*a)
            log("STEP", name, "->", r, "steps", rb.steps - t0, "total", rb.steps,
                "wall", round(time.time() - t_start, 1))
            return r
        except Exception:
            log("STEP", name, "EXCEPTION", traceback.format_exc())
            try:
                rb.observe()
            except Exception:
                pass
            return None

    order = ["top", "middle", "bottom"]
    try:
        instr = _find_key(meta, {"instruction", "goal", "language_instruction", "task_instruction"})
        log("instruction", instr)
        if isinstance(instr, str) and "order:" in instr.lower():
            tail = instr.lower().split("order:", 1)[1].split(".")[0]
            found = sorted(((tail.find(w), w) for w in ("top", "middle", "bottom") if tail.find(w) >= 0))
            cand = [w for _, w in found]
            if sorted(cand) == ["bottom", "middle", "top"]:
                order = cand
    except Exception:
        log("instruction parse failed", traceback.format_exc())
    log("check order", order)
    for d in order:
        run("check_" + d, task.check_drawer, d)
    target = TARGET_DRAWER
    log("target drawer", target)
    run("open_target", task.open_target, target)
    run("pick_butter", task.pick_butter, shift)
    run("place", task.place, target)
    log("DONE ended", rb.ended, "complete", rb.complete, "steps", rb.steps,
        "wall", round(time.time() - t_start, 1))

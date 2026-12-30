"""T01 CookiesTomatoBasket controller.

Plan (all targets in the demonstration frame, shifted by live_start - demo_start):
  perceive cookie / tomato-sauce grasp xy from the start-pose wrist image (linear map
  fitted on 50 demonstrations, ~1 mm LOO error), fall back to demo means;
  pick cookies -> place in the far basket -> pick sauce -> place in the same basket.
Closed-loop P control on the measured end-effector pose every call, demo-style
rotation feedback (4 * log(R_target R_current^T), world frame).
If the proprioceptive state cannot be parsed, replay the nearest demonstration.
"""
import json
import math
import os
import re
import time
import traceback
from pathlib import Path

import numpy as np

import perception as P

HERE = Path(__file__).resolve().parent
T0 = time.time()
WALL_BUDGET = 4100.0  # seconds; episode_timeout_seconds is 4500 incl. startup

# heights in demo frame (from the demonstrations)
Z_HOVER_COOKIE = 0.55
Z_HOVER_SAUCE = 0.60
Z_TRAVEL = 0.80
G_POS = 20.0     # action units per metre of error (offline sweep on demo-fitted dynamics)
KD_POS = 0.0     # action units per (metre/step) of measured velocity
ROT_GAIN = 4.0   # as in the demonstrations
CLOSE_STEPS = 30
OPEN_STEPS = 25


# ----------------------------------------------------------------------------- logging
class Log:
    def __init__(self):
        self.fh = None
        try:
            os.makedirs("/workspace/output", exist_ok=True)
            self.fh = open("/workspace/output/controller_log.txt", "a")
        except Exception:
            self.fh = None

    def __call__(self, *a):
        msg = "[%7.1fs] " % (time.time() - T0) + " ".join(str(x) for x in a)
        try:
            print(msg, flush=True)
        except Exception:
            pass
        if self.fh:
            try:
                self.fh.write(msg + "\n")
                self.fh.flush()
            except Exception:
                pass


# ----------------------------------------------------------------------------- rotations
def rotvec_to_mat(r):
    r = np.asarray(r, dtype=float)
    th = float(np.linalg.norm(r))
    if th < 1e-12:
        return np.eye(3)
    k = r / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * (K @ K)


def mat_to_rotvec(R):
    c = (np.trace(R) - 1.0) / 2.0
    c = max(-1.0, min(1.0, c))
    th = math.acos(c)
    if th < 1e-9:
        return np.zeros(3)
    if th > math.pi - 1e-4:
        # near pi: axis from the diagonal
        ax = np.sqrt(np.maximum((np.diag(R) + 1.0) / 2.0, 0.0))
        i = int(np.argmax(ax))
        a = np.zeros(3)
        a[i] = ax[i]
        for j in range(3):
            if j != i:
                a[j] = (R[i, j] + R[j, i]) / (4.0 * a[i])
        a /= np.linalg.norm(a)
        return a * th
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2.0 * math.sin(th))
    return w * th


# ----------------------------------------------------------------------------- reply parsing
_TRUE_END_KEYS = ("episode_ended", "done", "terminated", "task_complete", "truncated", "ended")


def _walk(obj, path=()):
    yield path, obj
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _walk(v, path + (str(k),))
    elif isinstance(obj, list) and len(obj) <= 64:
        for i, v in enumerate(obj):
            if isinstance(v, (dict, list)):
                yield from _walk(v, path + (str(i),))


def _numlist(v, n=None):
    if isinstance(v, list) and v and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
        if n is None or len(v) == n:
            return [float(x) for x in v]
    return None


def _text_to_meta(txt):
    """Best effort for non-JSON text: 'name: [numbers]' pairs and true/false flags."""
    meta = {}
    try:
        for m in re.finditer(r"([A-Za-z_][A-Za-z0-9_]*)\W{0,4}\[([-0-9eE.,\s]+)\]", txt):
            try:
                meta[m.group(1)] = [float(x) for x in m.group(2).replace(",", " ").split()]
            except Exception:
                pass
        for m in re.finditer(r"([A-Za-z_][A-Za-z0-9_]*)\W{0,4}(true|True)\b", txt):
            meta[m.group(1)] = True
    except Exception:
        pass
    return meta


def parse_reply(reply):
    """MCP result -> (list of json metas, list of base64 image strings, undecoded)."""
    metas, images = [], []
    if not isinstance(reply, dict):
        return metas, images
    if isinstance(reply.get("structuredContent"), (dict, list)):
        metas.append(reply["structuredContent"])
    for blk in reply.get("content", []) or []:
        if not isinstance(blk, dict):
            continue
        t = blk.get("type")
        if t == "text":
            txt = blk.get("text", "")
            try:
                metas.append(json.loads(txt))
            except Exception:
                metas.append(_text_to_meta(txt))
        elif t == "image":
            if isinstance(blk.get("data"), str):
                images.append(blk["data"])
    # base64 PNGs embedded in JSON
    for m in list(metas):
        for path, v in _walk(m):
            if isinstance(v, dict):
                for k, s in v.items():
                    if isinstance(s, str) and s.startswith("iVBORw0KGgo"):
                        images.append(s)
    return metas, images


_STATE_KEYS = ("state", "proprio", "proprioception", "robot_state", "proprio_state", "observation_state",
               "proprioceptive_state", "robot0_proprio")
_POS_KEYS = ("eef_pos", "ee_pos", "tcp_pos", "eef_position", "ee_position", "end_effector_position",
             "robot0_eef_pos", "position", "pos", "tcp_position", "xyz")
_ROT_KEYS = ("eef_axis_angle", "ee_axis_angle", "axis_angle", "eef_rotvec", "rotvec", "eef_rot",
             "orientation", "rotation", "robot0_eef_axis_angle", "tcp_axis_angle", "eef_orientation", "rot")
_GRIP_KEYS = ("gripper", "fingers", "finger_positions", "gripper_qpos", "robot0_gripper_qpos",
              "gripper_finger_positions", "gripper_fingers", "finger_qpos")
_BAD_PATH = ("cam", "calib", "intrinsic", "extrinsic", "agentview", "wrist", "object", "target", "joint",
             "action", "limit", "command", "goal", "depth", "pixel")
REF_POS = np.array([-0.0585, 0.0, 0.6713])   # demonstration start pose (deterministic)


def _path_bad(path):
    low = "/".join(path).lower()
    return any(b in low for b in _BAD_PATH)


def _get_path(metas, path):
    try:
        obj = metas[int(path[0])]
        for k in path[1:]:
            obj = obj[int(k)] if isinstance(obj, list) else obj[k]
        return obj
    except Exception:
        return None


def _candidates(metas):
    c8, c3, c2 = [], [], []
    for mi, m in enumerate(metas):
        for path, v in _walk(m, (str(mi),)):
            key = path[-1].lower() if len(path) > 1 else ""
            l8 = _numlist(v, 8)
            if l8 is not None:
                c8.append((path, l8, key))
            if isinstance(v, dict):
                vals, names = None, None
                for k2, v2 in v.items():
                    if isinstance(v2, list) and len(v2) == 8 and all(isinstance(x, str) for x in v2):
                        names = k2
                    elif _numlist(v2, 8) is not None:
                        vals = k2
                # handled through the numeric list itself
            l3 = _numlist(v, 3)
            if l3 is not None:
                c3.append((path, l3, key))
            l2 = _numlist(v, 2)
            if l2 is not None:
                c2.append((path, l2, key))
    return c8, c3, c2


def select_state(metas, ref=REF_POS):
    """Choose the proprio entries best matching the known start pose. Returns (state, spec) or (None, None)."""
    c8, c3, c2 = _candidates(metas)
    best = None
    for path, l8, key in c8:
        sc = float(np.linalg.norm(np.array(l8[:3]) - ref)) + abs(float(np.linalg.norm(l8[3:6])) - math.pi)
        sc += 0.0 if (key in _STATE_KEYS or "state" in key or "proprio" in key) else 0.05
        sc += 0.5 if _path_bad(path) else 0.0
        if best is None or sc < best[0]:
            best = (sc, ("8", path))
    pos_c = []
    for path, l3, key in c3:
        hint = 0.0 if key in _POS_KEYS or "pos" in key else 0.1
        sc = float(np.linalg.norm(np.array(l3) - ref)) + hint + (0.5 if _path_bad(path) else 0.0)
        pos_c.append((sc, path))
    rot_c = []
    for path, l3, key in c3:
        hint = 0.0 if key in _ROT_KEYS or "axis" in key or "rot" in key or "orient" in key else 0.2
        sc = abs(float(np.linalg.norm(l3)) - math.pi) + hint + (0.5 if _path_bad(path) else 0.0)
        rot_c.append((sc, path))
    grip_c = []
    for path, l2, key in c2:
        hint = 0.0 if key in _GRIP_KEYS or "grip" in key or "finger" in key else 0.2
        sc = abs(abs(l2[0]) + abs(l2[1]) - 0.08) + hint + (0.5 if _path_bad(path) else 0.0)
        grip_c.append((sc, path))
    if pos_c and rot_c:
        pos_c.sort(key=lambda x: x[0])
        rot_c = [r for r in sorted(rot_c, key=lambda x: x[0]) if r[1] != pos_c[0][1]]
        if rot_c:
            gp = min(grip_c, key=lambda x: x[0])[1] if grip_c else None
            sc = pos_c[0][0] + rot_c[0][0] + 0.02
            if best is None or sc < best[0]:
                best = (sc, ("split", pos_c[0][1], rot_c[0][1], gp))
    if best is None or best[0] > 1.5:
        return None, None
    spec = best[1]
    return extract_state(metas, spec), spec


def extract_state(metas, spec):
    try:
        if spec[0] == "8":
            v = _numlist(_get_path(metas, spec[1]), 8)
            if v is None:
                return None
            return dict(pos=np.array(v[:3]), rot=np.array(v[3:6]), fingers=np.array(v[6:8]))
        pos = _numlist(_get_path(metas, spec[1]), 3)
        rot = _numlist(_get_path(metas, spec[2]), 3)
        if pos is None or rot is None:
            return None
        grip = _numlist(_get_path(metas, spec[3]), 2) if spec[3] is not None else None
        return dict(pos=np.array(pos), rot=np.array(rot), fingers=None if grip is None else np.array(grip))
    except Exception:
        return None


def find_state(metas, spec=None):
    if spec is not None:
        st = extract_state(metas, spec)
        if st is not None:
            return st, spec
    return select_state(metas)


def find_ended(metas):
    for m in metas:
        for path, v in _walk(m):
            if isinstance(v, bool) and v and path and path[-1].lower() in _TRUE_END_KEYS:
                return True
    return False


def find_int(metas, names):
    for m in metas:
        for path, v in _walk(m):
            if path and isinstance(v, int) and not isinstance(v, bool) and path[-1].lower() in names:
                return v
    return None


def short_json(m, limit=1500):
    def strip(o):
        if isinstance(o, dict):
            return {k: strip(v) for k, v in o.items()}
        if isinstance(o, list):
            if len(o) > 20:
                return "<list %d>" % len(o)
            return [strip(x) for x in o]
        if isinstance(o, str) and len(o) > 200:
            return "<str %d>" % len(o)
        return o
    try:
        return json.dumps(strip(m))[:limit]
    except Exception:
        return str(m)[:limit]


# ----------------------------------------------------------------------------- robot wrapper
class Robot:
    def __init__(self, ctx, log):
        self.ctx, self.log = ctx, log
        self.steps = 0
        self.ended = False
        self.state = None
        self.images = []
        self.metas = []
        self.grip = -1.0
        self.call_times = []
        self.step_limit = None
        self.errors = 0
        self.spec = None

    def _absorb(self, reply):
        metas, images = parse_reply(reply)
        self.metas = metas
        if images:
            self.images = images
        st = None
        if self.spec is not None:
            st = extract_state(metas, self.spec)
        elif self.steps == 0:
            st, spec = select_state(metas)
            if st is not None:
                self.spec = spec
                self.log("state spec locked:", spec)
        if st is not None:
            self.state = st
        if find_ended(metas):
            self.ended = True
        return st

    def observe(self):
        r = self.ctx.call("arena_observe")
        return self._absorb(r)

    def status(self):
        try:
            r = self.ctx.call("arena_status")
            metas, _ = parse_reply(r)
            return metas
        except Exception as e:
            self.log("arena_status failed", e)
            return []

    def step(self, rows):
        if self.ended:
            return None
        clean = []
        for r in rows:
            clean.append([float(max(-1.0, min(1.0, round(float(x), 5)))) for x in r])
        t = time.time()
        try:
            reply = self.ctx.call("arena_step", actions=clean)
        except Exception as e:
            self.log("arena_step error:", str(e)[:300])
            self.errors += 1
            # Did the episode end?  Re-sync from a fresh observation.
            try:
                self.observe()
            except Exception as e2:
                self.log("observe after step error failed:", str(e2)[:300])
                self.ended = True
            if self.errors > 5:
                self.ended = True
            return self.state
        self.call_times.append(time.time() - t)
        self.steps += len(clean)
        st = self._absorb(reply)
        if st is None and not self.ended:
            st = self.observe()
        return st

    def gap(self):
        f = self.state.get("fingers") if self.state else None
        if f is None:
            return None
        return float(abs(f[0]) + abs(f[1]))


# ----------------------------------------------------------------------------- controller
class Controller:
    def __init__(self, robot, params, log):
        self.r, self.p, self.log = robot, params, log
        self.demo_start = np.array(params["demo_start"][:3])
        self.offset = np.zeros(3)
        self.rot_fb = True
        self.R_down = rotvec_to_mat([math.pi, 0.0, 0.0])
        self.R_start = rotvec_to_mat(params["demo_start"][3:6])
        self.finger_ok = True

    # demo-frame -> live frame
    def live(self, p):
        return np.asarray(p, dtype=float) + self.offset

    def pos(self):
        return self.r.state["pos"]

    def out_of_time(self):
        return (time.time() - T0) > WALL_BUDGET

    def rot_action(self, R_target):
        if not self.rot_fb:
            return np.zeros(3)
        try:
            Rc = rotvec_to_mat(self.r.state["rot"])
            e = mat_to_rotvec(R_target @ Rc.T)
        except Exception:
            return np.zeros(3)
        if np.linalg.norm(e) > 0.6:
            self.log("rotation error %.3f too large; disabling rotation feedback" % np.linalg.norm(e))
            self.rot_fb = False
            return np.zeros(3)
        return np.clip(ROT_GAIN * e, -1, 1)

    def goto(self, target_demo, tol=0.004, max_steps=200, vmax=1.0, stall_ok=None, R_target=None,
             name=""):
        """Move to target (demo frame). Returns True if within tol (or stalled within stall_ok)."""
        R_target = self.R_down if R_target is None else R_target
        tgt = self.live(target_demo)
        used = 0
        inside = 0
        hist = []
        prev_p, prev_n = None, 1
        while used < max_steps and not self.r.ended and not self.out_of_time():
            p = self.pos()
            err = tgt - p
            d = float(np.linalg.norm(err))
            hist.append(p.copy())
            if d < tol:
                inside += 1
                if inside >= 2:
                    self.log("goto %s reached err=%.4f in %d steps" % (name, d, used))
                    return True
            else:
                inside = 0
            if stall_ok is not None and len(hist) > 8 and d < stall_ok:
                if float(np.linalg.norm(hist[-1] - hist[-7])) < 0.0012:
                    self.log("goto %s stalled at err=%.4f (%s) after %d steps" % (name, d, np.round(err, 4), used))
                    return True
            vel = np.zeros(3) if prev_p is None else (p - prev_p) / prev_n
            u = G_POS * err - KD_POS * vel
            # per-axis limit: keeps xy correction strong while z moves
            u = np.clip(u, -vmax, vmax)
            rot = self.rot_action(R_target)
            n = 1 if d < 0.03 else (2 if d < 0.08 else 3)
            row = list(u) + list(rot) + [self.r.grip]
            prev_p, prev_n = p.copy(), n
            self.r.step([row] * n)
            used += n
        p = self.pos()
        self.log("goto %s ended without reaching: err=%s steps=%d ended=%s" % (
            name, np.round(tgt - p, 4), used, self.r.ended))
        return False

    def gripper(self, value, n):
        """Actuate the gripper for n steps while holding the current position."""
        self.r.grip = float(value)
        hold = self.pos().copy()
        left = n
        while left > 0 and not self.r.ended:
            k = min(2, left)
            err = hold - self.pos()
            u = np.clip(G_POS * err, -0.3, 0.3)
            rot = self.rot_action(self.R_down)
            self.r.step([list(u) + list(rot * 0.5) + [self.r.grip]] * k)
            left -= k

    # ---------------------------------------------------------------- perception
    def perceive(self):
        ims = [P.b64_to_image(s) for s in self.r.images]
        ims = [x for x in ims if x is not None]
        im, mae, flipped = P.pick_wrist(ims, self.p)
        self.log("perception: %d images, wrist template mae=%.1f flipped=%s" % (len(ims), mae, flipped))
        if im is None or mae > 30:
            self.log("perception: no wrist image match; using nominal positions")
            return {"cookie": None, "sauce": None}
        try:
            return P.locate(im, self.p, log=self.log)
        except Exception as e:
            self.log("perception failed", e)
            return {"cookie": None, "sauce": None}

    def reperceive_from_start(self, name):
        """Return to the deterministic start pose and re-locate `name`."""
        start = self.demo_start
        self.goto([start[0], start[1], Z_TRAVEL - 0.05], tol=0.02, max_steps=80, name="pre-start")
        ok = self.goto(start, tol=0.002, max_steps=120, R_target=self.R_start, name="start")
        # settle orientation
        for _ in range(3):
            rot = self.rot_action(self.R_start)
            self.r.step([[0, 0, 0] + list(rot) + [self.r.grip]] * 2)
        self.r.observe()
        loc = self.perceive()
        return loc.get(name)

    # ---------------------------------------------------------------- skills
    def pick(self, name, xy, z_grasp, z_hover):
        for attempt in range(3):
            if self.r.ended or self.out_of_time():
                return False
            self.log("pick %s attempt %d at xy=%s z=%.3f" % (name, attempt, np.round(xy, 4), z_grasp))
            self.r.grip = -1.0
            cur = self.pos() - self.offset
            if cur[2] < z_hover - 0.02:
                self.goto([cur[0], cur[1], z_hover], tol=0.01, max_steps=60, name="up")
            self.goto([xy[0], xy[1], z_hover], tol=0.004, max_steps=160, name=name + "-hover")
            self.goto([xy[0], xy[1], z_grasp + 0.03], tol=0.003, max_steps=100, vmax=0.6,
                      name=name + "-predescend")
            self.goto([xy[0], xy[1], z_grasp], tol=0.003, max_steps=100, stall_ok=0.015, vmax=0.4,
                      name=name + "-descend")
            self.gripper(1.0, CLOSE_STEPS)
            g = self.r.gap() if self.finger_ok else None
            self.log("grasp %s finger gap=%s" % (name, g))
            if self.r.ended:
                return True
            if g is None or g > 0.012:
                # lift and verify still holding
                self.goto([xy[0], xy[1], z_grasp + 0.08], tol=0.01, max_steps=40, name=name + "-lift")
                g2 = self.r.gap() if self.finger_ok else None
                self.log("after lift %s finger gap=%s" % (name, g2))
                if g2 is None or g2 > 0.012:
                    return True
            # missed
            self.log("grasp of %s missed; retrying" % name)
            self.gripper(-1.0, 15)
            self.goto([xy[0], xy[1], z_hover], tol=0.01, max_steps=60, name="retreat")
            budget_ok = self.r.step_limit is None or (self.r.step_limit - self.r.steps) > 400
            if budget_ok and not self.out_of_time():
                new = self.reperceive_from_start(name)
                if new is not None:
                    xy = new
        return False

    def place(self, basket):
        cur = self.pos() - self.offset
        self.goto([cur[0], cur[1], Z_TRAVEL], tol=0.015, max_steps=80, name="lift")
        self.goto([basket[0], basket[1], Z_TRAVEL], tol=0.008, max_steps=160, name="to-basket")
        self.goto([basket[0], basket[1], basket[2]], tol=0.004, max_steps=100, stall_ok=0.02, vmax=0.8,
                  name="basket-descend")
        if self.r.ended:
            return
        self.gripper(-1.0, OPEN_STEPS)
        cur = self.pos() - self.offset
        self.goto([cur[0], cur[1], Z_TRAVEL], tol=0.015, max_steps=60, name="basket-retreat")

    def run(self):
        r, p = self.r, self.p
        st = r.observe()
        self.log("first observe meta:", short_json(r.metas[0] if r.metas else {}))
        sm = r.status()
        if sm:
            self.log("arena_status:", short_json(sm[0], 3000))
            lim = find_int(sm, ("max_steps", "step_limit", "max_episode_steps", "horizon", "native_step_limit"))
            rem = find_int(sm, ("remaining_steps", "steps_remaining", "remaining_native_steps",
                                "remaining_step_budget"))
            if rem is not None:
                r.step_limit = rem
            elif lim is not None:
                r.step_limit = lim
            self.log("step limit/remaining:", lim, rem)
        loc = self.perceive() if r.images else {"cookie": None, "sauce": None}
        if st is None:
            self.log("could not parse proprio state -> demonstration replay fallback")
            return replay_fallback(r, p, loc, self.log)
        self.log("state:", np.round(st["pos"], 4), np.round(st["rot"], 4), st["fingers"])
        self.offset = st["pos"] - self.demo_start
        self.log("frame offset (live - demo start):", np.round(self.offset, 4))
        if np.linalg.norm(self.offset) > 0.05:
            self.log("WARNING: start pose differs from demonstrations by %.3f m" % np.linalg.norm(self.offset))
        g0 = r.gap()
        if g0 is None or not (0.05 < g0 < 0.11):
            self.log("finger reading %s not a plausible open gap; disabling grasp checks" % g0)
            self.finger_ok = False
        rn = float(np.linalg.norm(st["rot"]))
        if abs(rn - math.pi) > 0.35:
            self.log("rotation vector norm %.3f not ~pi; disabling rotation feedback" % rn)
            self.rot_fb = False
        else:
            # express orientation targets relative to the live start orientation (identity if frames match)
            R_live = rotvec_to_mat(st["rot"])
            R_corr = R_live @ self.R_start.T
            ang = float(np.linalg.norm(mat_to_rotvec(R_corr)))
            self.log("orientation correction vs demo start: %.4f rad" % ang)
            if ang < 0.5:
                self.R_down = R_corr @ self.R_down
                self.R_start = R_live
            else:
                self.log("start orientation far from demonstrations; disabling rotation feedback")
                self.rot_fb = False
        nom = p["nominal"]
        cookie = loc.get("cookie") or nom["cookie"][:2]
        sauce = loc.get("sauce") or nom["sauce"][:2]
        basket = nom["basket"]
        self.log("targets cookie=%s sauce=%s basket=%s" % (np.round(cookie, 4), np.round(sauce, 4), np.round(basket, 4)))

        ok = self.pick("cookie", cookie, nom["cookie"][2], Z_HOVER_COOKIE)
        self.log("cookie pick ok=%s steps=%d" % (ok, r.steps))
        self.place(basket)
        self.log("cookie placed; steps=%d ended=%s" % (r.steps, r.ended))
        if not r.ended:
            ok = self.pick("sauce", sauce, nom["sauce"][2], Z_HOVER_SAUCE)
            self.log("sauce pick ok=%s steps=%d" % (ok, r.steps))
            self.place(basket)
        # let objects settle so the native success check can fire
        k = 0
        while not r.ended and k < 20 and not self.out_of_time():
            r.step([[0, 0, 0, 0, 0, 0, -1.0]] * 5)
            k += 5
        self.log("done; steps=%d ended=%s mean call %.2fs" % (
            r.steps, r.ended, float(np.mean(r.call_times)) if r.call_times else -1))


def replay_fallback(robot, params, loc, log):
    """Open-loop replay of the demonstration whose start-image features are closest."""
    try:
        acts = json.loads((HERE / "demo_actions.json").read_text())
    except Exception as e:
        log("cannot load demo actions", e)
        return
    best, bd = None, 1e9
    feats = params["demo_feats"]
    c, s = loc.get("cookie"), loc.get("sauce")
    for k, fv in feats.items():
        if c is None and s is None:
            d = sum((fv[i] - params["feat_mean"][i]) ** 2 for i in range(4))
        else:
            d = 0.0
            # compare in grasp-xy space via regression
            reg = params["reg"]
            if c is not None:
                cx = reg["cookie_x"][0] * fv[0] + reg["cookie_x"][1] * fv[1] + reg["cookie_x"][2]
                cy = reg["cookie_y"][0] * fv[0] + reg["cookie_y"][1] * fv[1] + reg["cookie_y"][2]
                d += (cx - c[0]) ** 2 + (cy - c[1]) ** 2
            if s is not None:
                sx = reg["sauce_x"][0] * fv[2] + reg["sauce_x"][1] * fv[3] + reg["sauce_x"][2]
                sy = reg["sauce_y"][0] * fv[2] + reg["sauce_y"][1] * fv[3] + reg["sauce_y"][2]
                d += (sx - s[0]) ** 2 + (sy - s[1]) ** 2
        if d < bd:
            best, bd = k, d
    log("replaying demonstration", best)
    rows = acts[best]
    i = 0
    while i < len(rows) and not robot.ended and (time.time() - T0) < WALL_BUDGET:
        robot.step(rows[i:i + 10])
        i += 10
    log("replay finished at", i, "ended", robot.ended)


def main(ctx):
    log = Log()
    log("controller start")
    try:
        params = json.loads((HERE / "params.json").read_text())
    except Exception:
        log("FATAL cannot load params", traceback.format_exc())
        return
    robot = Robot(ctx, log)
    try:
        Controller(robot, params, log).run()
    except Exception:
        log("controller exception:", traceback.format_exc())
        # If nothing has been executed yet, try the replay fallback.
        if robot.steps == 0 and not robot.ended:
            try:
                replay_fallback(robot, params, {}, log)
            except Exception:
                log("fallback exception:", traceback.format_exc())
    log("controller end; steps=%d ended=%s" % (robot.steps, robot.ended))

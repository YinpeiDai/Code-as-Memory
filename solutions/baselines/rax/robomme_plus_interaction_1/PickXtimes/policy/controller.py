"""PickXtimes autonomous controller (written blind: no manual episode was available).

Pipeline / transition table
  INIT      -> read status/observation/instruction              -> CALIB
  CALIB     -> axis-sign calibration, gripper range, camera order -> PERCEIVE (always continues)
  PERCEIVE  -> front-camera scene (table plane, objects, target, button); frame check
  PROBE     -> touch table at a free spot: fingertip offset f    -> REP loop (fallback f=0.0)
  REP i     -> perceive cube -> hover -> descend -> close -> verify hold -> lift (counted)
               -> carry -> lower (stall-aware) -> open -> raise ; failures retry (<=4 per rep)
  BUTTON    -> (if instruction mentions button) hover -> press (stall-aware) -> raise; one deeper retry
  DONE      -> return (episode end / task_complete checked after every step)
"""
import math
import re
import time
import traceback

import numpy as np

import mcpio
from mcpio import Obs, first_json, log, log_exc, summarize, save_text, save_png, episode_flags, remaining_steps
import percept

VERSION = "pickx-v1"

POS_SCALE = 0.05
ROT_SCALE = 0.5
FREE_STEP = 0.03      # m per row in free space
CARRY_STEP = 0.022    # m per row while holding
SLOW_STEP = 0.010     # m per row near contact
HOVER_H = 0.12        # fingertip height above table when hovering
CARRY_H = 0.16        # fingertip height above table when carrying (lift for "pick")
CLOSE_STEPS = 12
OPEN_STEPS = 8


# ---------------------------------------------------------------- rotation helpers

def aa_to_R(aa):
    aa = np.asarray(aa, float)
    th = np.linalg.norm(aa)
    if th < 1e-9:
        return np.eye(3)
    k = aa / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def R_to_aa(R):
    c = (np.trace(R) - 1) / 2
    c = max(-1.0, min(1.0, c))
    th = math.acos(c)
    if th < 1e-6:
        return np.zeros(3)
    if abs(math.pi - th) < 1e-3:
        # near pi
        w, v = np.linalg.eigh((R + R.T) / 2)
        axis = v[:, np.argmax(w)]
        return axis * th
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * math.sin(th))
    return w * th


def Rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def wrap90(a):
    """wrap angle to [-pi/4, pi/4) (cube symmetry)."""
    q = math.pi / 2
    return (a + q / 2) % q - q / 2


def gripper_yaw(R):
    x = R[:, 0]
    return math.atan2(x[1], x[0])


# ---------------------------------------------------------------- instruction parsing

NUMWORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
            "ten": 10, "once": 1, "twice": 2, "thrice": 3, "single": 1, "double": 2, "triple": 3}
COLORS = ["red", "green", "blue", "yellow", "orange", "purple", "pink", "cyan", "white", "black", "gray", "grey",
          "violet", "magenta", "brown", "teal"]


def parse_instruction(text):
    t = (text or "").lower()
    color = None
    m = re.search(r"\b(" + "|".join(COLORS) + r")\b[\w\s-]{0,12}?\b(cube|block|box|object)", t)
    if m:
        color = m.group(1)
    else:
        for c in COLORS:
            if re.search(r"\b" + c + r"\b", t):
                color = c
                break
    count = None
    m = re.search(r"\b(\d+|" + "|".join(k for k in NUMWORDS if k not in ("once", "twice", "thrice")) + r")\s*(more\s+|additional\s+)?(?:times|time|x)\b", t)
    if m:
        g = m.group(1)
        count = int(g) if g.isdigit() else NUMWORDS[g]
        if m.group(2):
            count += 1
    else:
        for w in ("once", "twice", "thrice"):
            if re.search(r"\b" + w + r"\b", t):
                count = NUMWORDS[w]
                break
    if count is None:
        m = re.search(r"\b(\d+)\b", t)
        if m and 0 < int(m.group(1)) < 11:
            count = int(m.group(1))
    if count is None:
        for w, n in NUMWORDS.items():
            if re.search(r"\b" + w + r"\b", t):
                count = n
                break
    button = "button" in t
    target = any(w in t for w in ("target", "goal", "marker", "plate", "disc", "disk", "zone", "region", "area"))
    if count is None or count < 1 or count > 12:
        count = 1 if count is None else max(1, min(12, count))
    return {"color": color, "count": count, "button": button, "target": target}


# ---------------------------------------------------------------- robot wrapper

class EpisodeOver(Exception):
    pass


class Robot:
    def __init__(self, ctx):
        self.ctx = ctx
        self.layout = None
        self.ended = False
        self.complete = False
        self.steps = 0
        self.remaining = None
        self.Minv = np.eye(3)
        self.gain = 1.0       # measured fraction of a commanded delta achieved per step
        self.rot_sign = 1.0
        self.rot_ok = True
        self.R_goal = None
        self.frame_off = np.zeros(3)
        self.cam_swap = False
        self.last = None
        self.p2w_calls = 0
        self.p2w_time = 0.0
        self.n_obs = 0
        self._dumped_p2w = False

    # ---------------- raw calls
    def status(self):
        try:
            r = self.ctx.call("plus_status")
            js = first_json(r)
            save_text("plus_status.json", mcpio.json.dumps(summarize(js, maxd=7), indent=1, default=str))
            log("plus_status:", mcpio.json.dumps(summarize(js, maxd=4), default=str)[:3000])
            for _, k, v in mcpio.walk(js):
                if isinstance(k, str) and "state" in k.lower() and isinstance(v, list) and len(v) >= 8 \
                        and all(isinstance(x, str) for x in v[:8]):
                    self.layout = v
                    break
                if isinstance(k, str) and "state" in k.lower() and isinstance(v, dict):
                    for kk, vv in v.items():
                        if isinstance(vv, list) and len(vv) >= 8 and all(isinstance(x, str) for x in vv[:8]):
                            self.layout = vv
                            break
            rem = remaining_steps(js)
            if rem is not None:
                self.remaining = rem
            e, c = episode_flags(js)
            self.ended |= e
            self.complete |= c
            log("state layout:", self.layout, "remaining:", self.remaining)
            return js
        except Exception:
            log_exc("status")
            return {}

    def observe(self):
        r = self.ctx.call("plus_observe")
        o = Obs(r, self.layout)
        self.n_obs += 1
        if self.n_obs == 1:
            try:
                save_text("first_obs.json", mcpio.json.dumps(summarize(o.js, maxd=8), indent=1, default=str))
                blocks = [{k: (v if k != "data" else "len%d" % len(v)) for k, v in b.items()} for b in r.get("content", [])]
                save_text("first_obs_blocks.json", mcpio.json.dumps(blocks, indent=1, default=str))
                log("first obs json:", mcpio.json.dumps(summarize(o.js, maxd=4), default=str)[:4000])
                log("first obs blocks:", mcpio.json.dumps(blocks, default=str)[:2000])
            except Exception:
                log_exc("dump obs")
        if self.cam_swap:
            o.rgb = {("wrist" if k == "front" else "front" if k == "wrist" else k): v for k, v in o.rgb.items()}
            o.depth = {("wrist" if k == "front" else "front" if k == "wrist" else k): v for k, v in o.depth.items()}
        self.ended |= o.ended
        self.complete |= o.complete
        if o.remaining is not None:
            self.remaining = o.remaining
        if o.state is None:
            raise RuntimeError("could not parse state from observation")
        self.last = o
        return o

    def step(self, rows):
        if self.ended:
            raise EpisodeOver()
        clean = []
        for r in rows:
            r = [float(max(-1.0, min(1.0, x))) if np.isfinite(x) else 0.0 for x in r]
            clean.append(r)
        if self.remaining is not None:
            clean = clean[:max(1, self.remaining)]
        r = self.ctx.call("plus_step", actions=clean)
        js = first_json(r)
        self.steps += len(clean)
        e, c = episode_flags(js)
        rem = remaining_steps(js)
        if rem is not None:
            self.remaining = rem
        if c and not self.complete:
            log("TASK COMPLETE flag seen at step", self.steps)
        self.ended |= e
        self.complete |= c
        if self.steps <= len(clean):
            try:
                save_text("first_step.json", mcpio.json.dumps(summarize(js, maxd=8), indent=1, default=str))
                log("first step reply:", mcpio.json.dumps(summarize(js, maxd=3), default=str)[:2500])
            except Exception:
                pass
        if self.ended:
            log("episode ended at step", self.steps, "complete=", self.complete)
            raise EpisodeOver()
        return js

    def p2w(self, obs, cam, pix, radius=0):
        out = []
        base = obs.step_id if obs.step_id is not None else self.steps
        sid = base + getattr(self, "_sid_off", 0)
        for i in range(0, len(pix), 32):
            chunk = pix[i:i + 32]
            sel = [{"camera": cam, "u": float(u), "v": float(v)} for u, v in chunk]
            t0 = time.time()
            got = None
            tries = [sid] if getattr(self, "_sid_ok", False) else [sid, self.steps, self.steps - 1, base - 1, base + 1]
            if getattr(self, "_p2w_fail_streak", 0) >= 3:
                tries = tries[:1]
            for cand in tries:
                try:
                    r = self.ctx.call("plus_pixel_to_position", observation_step_id=int(cand), selections=sel,
                                      depth_window_radius=int(radius))
                    js = first_json(r)
                    if not self._dumped_p2w:
                        self._dumped_p2w = True
                        save_text("first_p2w.json", mcpio.json.dumps(summarize(js, maxd=6), indent=1, default=str))
                        log("first p2w reply:", mcpio.json.dumps(summarize(js, maxd=4), default=str)[:1500])
                    got = mcpio.parse_points(js, len(chunk))
                    if not getattr(self, "_sid_ok", False):
                        self._sid_ok = True
                        self._sid_off = int(cand) - base
                        if self._sid_off:
                            log("p2w: step id offset", self._sid_off)
                    sid = int(cand)
                    break
                except Exception as e:
                    log("p2w error (sid=%s): %s" % (cand, str(e)[:300]))
                    if getattr(self, "_sid_ok", False):
                        break
            if got is None:
                self._p2w_fail_streak = getattr(self, "_p2w_fail_streak", 0) + 1
                out.extend([None] * (len(pix) - len(out)))
                self.p2w_calls += 1
                break
            self._p2w_fail_streak = 0
            out.extend(p for p, _ in got)
            self.p2w_calls += 1
            self.p2w_time += time.time() - t0
        return out

    # ---------------- derived
    def pos(self, o=None):
        o = o or self.last
        return o.state.pos + self.frame_off

    def R(self, o=None):
        o = o or self.last
        return aa_to_R(o.state.aa)

    def width(self, o=None):
        o = o or self.last
        return o.state.width

    def rot_cmd(self, R_cur, n):
        """Per-row rotation command (action units) toward self.R_goal over n rows."""
        if self.R_goal is None or not self.rot_ok:
            return np.zeros(3)
        e = R_to_aa(self.R_goal @ R_cur.T)
        en = float(np.linalg.norm(e))
        hist = getattr(self, "_rot_hist", [])
        hist = (hist + [en])[-6:]
        self._rot_hist = hist
        if len(hist) >= 4 and hist[-1] > 0.35 and all(hist[i + 1] > hist[i] + 0.02 for i in range(len(hist) - 4, len(hist) - 1)):
            log("rotation error diverging %s -> disabling rotation control" % np.round(hist, 3).tolist())
            self.rot_ok = False
            return np.zeros(3)
        if en < 0.02:
            return np.zeros(3)
        per = e / max(1, n)
        nrm = np.linalg.norm(per)
        if nrm > 0.25:
            per = per / nrm * 0.25
        return self.rot_sign * per / ROT_SCALE

    def hold(self, n, grip):
        rows = []
        o = self.last
        rc = self.rot_cmd(self.R(o), max(1, n)) if o is not None else np.zeros(3)
        for i in range(n):
            rows.append([0, 0, 0, rc[0] if i < 2 else 0, rc[1] if i < 2 else 0, rc[2] if i < 2 else 0, grip])
        self.step(rows)
        return self.observe()

    def move_to(self, target, grip, max_step=FREE_STEP, tol=0.004, max_calls=14, rows_cap=8, stall_ok=False,
                label=""):
        """Closed-loop Cartesian move of the EE (world frame) to target. Returns (status, obs).
        status: 'ok' | 'stall' | 'timeout'."""
        target = np.asarray(target, float)
        o = self.observe()
        stall_count = 0
        for it in range(max_calls):
            p = self.pos(o)
            err = target - p
            dist = float(np.linalg.norm(err))
            if dist < tol:
                return "ok", o
            n = int(min(rows_cap, max(1, math.ceil(dist / max_step))))
            d = err / n
            boost = float(np.clip(1.0 / max(self.gain, 1e-3), 1.0, 1.6)) if dist > 0.03 else 1.0
            a = self.Minv @ (d * boost / POS_SCALE)
            if np.max(np.abs(a)) > 1:
                a = a / np.max(np.abs(a))
            rc = self.rot_cmd(self.R(o), n)
            rows = [[a[0], a[1], a[2], rc[0], rc[1], rc[2], grip] for _ in range(n)]
            self.step(rows)
            o2 = self.observe()
            p2 = self.pos(o2)
            moved = float(np.dot(p2 - p, err / max(dist, 1e-9)))
            expect = min(dist, n * max_step) * min(1.0, self.gain)
            if moved < 0.25 * expect and expect > 0.003:
                stall_count += 1
                if stall_count >= 2:
                    log("move_to[%s] stall at %s target %s (moved %.4f expect %.4f)" % (
                        label, np.round(p2, 4).tolist(), np.round(target, 4).tolist(), moved, expect))
                    return "stall", o2
            else:
                stall_count = 0
            o = o2
        p = self.pos(o)
        dist = float(np.linalg.norm(target - p))
        if dist < max(tol, 0.008):
            return "ok", o
        log("move_to[%s] timeout dist=%.4f" % (label, dist))
        return "timeout", o

    def descend_until(self, z_target, grip, step=SLOW_STEP, max_calls=20, label=""):
        """Move straight down (xy held at current measured) until z_target or contact stall.
        Returns (status, obs) with status 'ok' or 'contact'."""
        o = self.observe()
        xy = self.pos(o)[:2].copy()
        for it in range(max_calls):
            p = self.pos(o)
            dz = z_target - p[2]
            if dz > -0.003:
                return "ok", o
            n = int(min(3, max(1, math.ceil(-dz / step))))
            dvec = np.array([(xy[0] - p[0]) / n, (xy[1] - p[1]) / n, dz / n])
            dvec[2] = max(dvec[2], -step)
            a = self.Minv @ (dvec / POS_SCALE)
            a = np.clip(a, -1, 1)
            rc = self.rot_cmd(self.R(o), n)
            self.step([[a[0], a[1], a[2], rc[0], rc[1], rc[2], grip]] * n)
            o2 = self.observe()
            moved = p[2] - self.pos(o2)[2]
            expect = min(-dz, n * step) * min(1.0, self.gain)
            if moved < 0.3 * expect and expect > 0.002:
                log("descend[%s] contact at z=%.4f (target %.4f) moved %.4f" % (label, self.pos(o2)[2], z_target, moved))
                return "contact", o2
            o = o2
        return "ok", o


# ---------------------------------------------------------------- the task

class Controller:
    @property
    def steps_per_rep(self):
        return int(np.median(self.rep_steps) + 25) if self.rep_steps else 110

    def __init__(self, ctx):
        self.r = Robot(ctx)
        self.src = percept.PointSource(self.r)
        self.t0 = time.time()
        self.f = 0.0            # EE z minus fingertip-bottom z
        self.table_z = 0.0
        self.w_open = None
        self.w_closed = None
        self.home = None
        self.task = None
        self.picks_done = 0
        self.grasp_h = 0.01     # fingertip-bottom height above table used for the grasp
        self.cube_h = 0.04
        self.cube_hsv = None
        self.place_xy = None
        self.button = None
        self.target = None
        self.scene0 = None
        self.rep_steps = []

    # ---------------------------------------------------------- phases
    def init(self):
        self.r.status()
        o = self.r.observe()
        instr = o.instruction
        self.task = parse_instruction(instr)
        log(VERSION, "instruction:", repr(instr), "->", self.task)
        log("state:", o.state, "step_id:", o.step_id, "remaining:", self.r.remaining,
            "rgb:", {k: v.shape for k, v in o.rgb.items()}, "depth:", {k: v.shape for k, v in o.depth.items()})
        for k, v in o.rgb.items():
            save_png("init_%s.png" % k, v)
        self.home = self.r.pos(o).copy()
        self.R0 = self.r.R(o)
        self.r.R_goal = self.R0.copy()
        log("R0 z-axis:", np.round(self.R0[:, 2], 3).tolist(), "gripper yaw: %.3f" % gripper_yaw(self.R0))

    def calibrate(self):
        r = self.r
        o0 = r.observe()
        p0 = r.pos(o0)
        img0 = {k: v.astype(float) for k, v in o0.rgb.items()}
        cols = []
        rot_backup = r.R_goal
        # translation axes: +z first (safe), then x, y
        resp = np.eye(3)
        gains = []
        order = [2, 0, 1]
        for ax in order:
            o = r.observe()
            pa = r.pos(o)
            row = [0.0] * 7
            row[ax] = 0.4
            row[6] = -1.0
            r.step([row, row])
            o = r.hold(1, -1.0)
            pb = r.pos(o)
            disp = pb - pa
            if ax == 2:
                # camera order check: wrist image changes much more than front
                try:
                    d = {k: float(np.mean(np.abs(v.astype(float) - img0[k]))) for k, v in o.rgb.items() if k in img0}
                    log("calib image diffs after +z:", d)
                    if "front" in d and "wrist" in d and d["front"] > 1.5 * d["wrist"] and d["front"] > 3:
                        r.cam_swap = True
                        log("camera labels look swapped -> swapping front/wrist images")
                except Exception:
                    log_exc("cam order")
            back = [0.0] * 7
            back[ax] = -0.4
            back[6] = -1.0
            if ax != 2:
                r.step([back, back])
                r.hold(1, -1.0)
            nrm = np.linalg.norm(disp)
            log("calib axis %d disp=%s (|d|=%.4f expect 0.04)" % (ax, np.round(disp, 4).tolist(), nrm))
            if nrm > 0.008:
                resp[:, ax] = disp / nrm
                gains.append(nrm / 0.04)
            # keep identity column otherwise
        # sanity: accept only near signed-permutation matrices
        ok = True
        for ax in range(3):
            c = resp[:, ax]
            if np.max(np.abs(c)) < 0.75:
                ok = False
        if ok and abs(np.linalg.det(resp)) > 0.5:
            # snap to signed permutation for robustness
            S = np.zeros((3, 3))
            for ax in range(3):
                j = int(np.argmax(np.abs(resp[:, ax])))
                S[j, ax] = np.sign(resp[j, ax])
            if abs(np.linalg.det(S)) > 0.5:
                r.Minv = np.linalg.inv(S)
        if gains:
            r.gain = float(np.clip(np.median(gains), 0.25, 1.2))
        log("action map Minv:", r.Minv.tolist(), "gain=%.2f" % r.gain)
        # rotation sign check: small yaw about world z
        try:
            o = r.observe()
            y0 = gripper_yaw(r.R(o))
            r.R_goal = None
            r.step([[0, 0, 0, 0, 0, 0.3, -1.0]] * 2)
            o = r.hold(1, -1.0)
            y1 = gripper_yaw(r.R(o))
            dy = (y1 - y0 + math.pi) % (2 * math.pi) - math.pi
            log("calib yaw: commanded +0.3rad total, measured %.3f" % dy)
            if abs(dy) < 0.05:
                r.rot_ok = False
                log("rotation response weak -> rotation control disabled")
            elif dy < 0:
                r.rot_sign = -1.0
            r.R_goal = rot_backup
            # return to original orientation
            for _ in range(3):
                o = r.hold(2, -1.0)
        except EpisodeOver:
            raise
        except Exception:
            log_exc("rot calib")
            r.R_goal = rot_backup
        # gripper range (logged per 3 steps to learn the closing time)
        ws = []
        for _ in range(CLOSE_STEPS // 3):
            o = r.hold(3, 1.0)
            ws.append(round(r.width(o), 4))
        self.w_closed = r.width(o)
        wo = []
        for _ in range((OPEN_STEPS + 3) // 3):
            o = r.hold(3, -1.0)
            wo.append(round(r.width(o), 4))
        self.w_open = r.width(o)
        log("gripper close trace", ws, "open trace", wo)
        log("gripper widths: open=%.4f closed=%.4f" % (self.w_open, self.w_closed))
        if not (abs(self.w_open - self.w_closed) > 0.005):
            log("gripper width range suspicious; using defaults")
            self.w_open, self.w_closed = max(self.w_open, 0.07), min(self.w_closed, 0.002)
        # go back to start pose (+z of calibration is kept? return)
        st, o = r.move_to(p0, -1.0, label="calib-return")
        self.home = self.r.pos(o).copy()

    def holding(self, o=None):
        w = self.r.width(o)
        den = self.w_open - self.w_closed
        if abs(den) < 1e-6:
            den = 1e-6
        frac = (w - self.w_closed) / den
        return frac > 0.10, frac

    def perceive(self, tag, cam="front"):
        o = self.r.observe()
        self.n_percept = getattr(self, "n_percept", 0) + 1
        if self.n_percept <= 12:
            try:
                save_png("percept_%s_%s.png" % (tag, cam), o.rgb.get(cam))
                if o.rgb.get("wrist") is not None and self.n_percept <= 4:
                    save_png("percept_%s_wrist.png" % tag, o.rgb.get("wrist"))
            except Exception:
                pass
        sc = percept.analyze(self.src, o, self.r.pos(o), cam=cam, step=4,
                             table_z=None if self.scene0 is None else self.table_z)
        return sc

    def frame_check(self, sc):
        """Detect gross offset between EE-state frame and camera world frame."""
        if sc.P is None or sc.ee_near is None:
            return
        if sc.ee_near < 0.07:
            log("frame check OK (ee_near=%.3f)" % sc.ee_near)
            return
        P = sc.P.reshape(-1, 3)
        P = P[np.all(np.isfinite(P), 1)]
        ee = self.r.last.state.pos
        best = None
        for off in ([-0.615, 0, 0], [0.615, 0, 0], [-0.6, 0, 0], [0.6, 0, 0], [-0.56, 0, 0], [0.56, 0, 0]):
            off = np.array(off)
            dmin = float(np.min(np.linalg.norm(P - (ee + off), axis=1)))
            if best is None or dmin < best[0]:
                best = (dmin, off)
        log("frame check: identity ee_near=%.3f, best offset %s -> %.3f" % (sc.ee_near, best[1].tolist(), best[0]))
        if sc.ee_near > 0.15 and best[0] < 0.04:
            self.r.frame_off = best[1]
            log("APPLYING frame offset", best[1].tolist())

    def free_spot(self, sc, center_xy, avoid):
        """Find a table xy near center_xy with only flat points around (for the probe)."""
        P = sc.P.reshape(-1, 3)
        P = P[np.all(np.isfinite(P), 1)]
        h = P[:, 2] - self.table_z
        flat = P[np.abs(h) < 0.004]
        elev = P[(h > 0.004) & (h < 0.25)]
        best = None
        for rad in (0.0, 0.05, 0.1, 0.15):
            for k in range(12 if rad > 0 else 1):
                ang = 2 * math.pi * k / 12
                xy = np.array(center_xy) + rad * np.array([math.cos(ang), math.sin(ang)])
                nflat = int(np.sum(np.linalg.norm(flat[:, :2] - xy, axis=1) < 0.025)) if len(flat) else 0
                ne = elev[np.linalg.norm(elev[:, :2] - xy, axis=1) < 0.08] if len(elev) else elev
                # ignore elevated points that are the gripper itself (high)
                ne_low = int(np.sum(ne[:, 2] - self.table_z < 0.12)) if len(ne) else 0
                bad = any(np.linalg.norm(np.asarray(a)[:2] - xy) < 0.09 for a in avoid)
                if nflat >= 2 and ne_low == 0 and not bad:
                    s = rad
                    if best is None or s < best[0]:
                        best = (s, xy)
            if best is not None:
                break
        if best is None and len(flat) > 0:
            # anywhere on the visible table, nearest to center_xy
            rng = np.random.default_rng(1)
            idx = rng.choice(len(flat), size=min(300, len(flat)), replace=False)
            cand = flat[idx, :2]
            cand = cand[np.argsort(np.linalg.norm(cand - np.asarray(center_xy)[:2], axis=1))]
            for xy in cand:
                nflat = int(np.sum(np.linalg.norm(flat[:, :2] - xy, axis=1) < 0.025))
                ne = elev[np.linalg.norm(elev[:, :2] - xy, axis=1) < 0.08] if len(elev) else elev
                ne_low = int(np.sum(ne[:, 2] - self.table_z < 0.12)) if len(ne) else 0
                bad = any(np.linalg.norm(np.asarray(a)[:2] - xy) < 0.09 for a in avoid)
                if nflat >= 3 and ne_low == 0 and not bad and np.linalg.norm(xy - np.asarray(center_xy)[:2]) < 0.45:
                    log("free_spot: using distant table spot", np.round(xy, 3).tolist())
                    return np.array(xy)
        return None if best is None else best[1]

    def probe(self, sc):
        """Touch the table with closed fingers to measure f = EE z - fingertip z."""
        r = self.r
        avoid = [d["center"] for d in sc.objects] + [f["center"] for f in sc.flats]
        xy = self.free_spot(sc, self.home[:2], avoid)
        if xy is None:
            log("probe: no free spot found; f=0")
            return
        log("probe at xy", np.round(xy, 3).tolist())
        z_safe = max(self.home[2], self.table_z + 0.16)
        st, o = r.move_to([xy[0], xy[1], z_safe], 1.0, label="probe-hover")
        o = r.hold(6, 1.0)
        st, o = r.move_to([xy[0], xy[1], self.table_z + 0.125], 1.0, label="probe-pre")
        if st == "stall":
            z = r.pos(o)[2]
            log("probe: stalled early at z=%.3f" % z)
        st, o = r.descend_until(self.table_z - 0.03, 1.0, step=0.008, max_calls=30, label="probe")
        zc = r.pos(o)[2]
        f = zc - self.table_z
        log("probe: status=%s contact z=%.4f -> f=%.4f" % (st, zc, f))
        if st == "contact" and -0.01 < f < 0.2:
            self.f = max(0.0, f - 0.002)
        else:
            log("probe result rejected; f=0")
            self.f = 0.0
        r.move_to([xy[0], xy[1], self.table_z + self.f + HOVER_H], 1.0, label="probe-up")

    def z_for(self, tip_h):
        """EE z for fingertip-bottom at tip_h above table."""
        return self.table_z + self.f + tip_h

    def go_home_view(self):
        """Move to the viewing pose (start pose) via a safe height."""
        r = self.r
        p = r.pos(r.observe())
        zs = max(p[2], self.z_for(HOVER_H))
        if np.linalg.norm(p[:2] - self.home[:2]) > 0.02:
            r.move_to([p[0], p[1], zs], -1.0, label="up")
        r.move_to(self.home, -1.0, label="home")

    def find_cube(self, tag, near=None, blacklist=()):
        sc = self.perceive(tag)
        cube = percept.pick_cube(sc, self.task["color"], near=near, blacklist=blacklist)
        if cube is not None:
            log("cube[%s]: color=%s c=%s h=%.3f yaw=%.2f" % (tag, cube["color"], np.round(cube["center"], 3).tolist(),
                                                           cube["height"], cube["yaw"]))
        return sc, cube

    def wrist_refine(self, cube):
        """At hover, refine cube xy using wrist-camera colour + depth samples."""
        try:
            o = self.r.observe()
            rgb = o.rgb.get("wrist")
            if rgb is None or self.cube_hsv is None:
                return None
            hsv = percept.rgb2hsv(rgb)
            h0, s0, v0 = self.cube_hsv
            if s0 > 60:
                hd = np.minimum(np.abs(hsv[..., 0] - h0) % 180, 180 - np.abs(hsv[..., 0] - h0) % 180)
                m = (hd < 12) & (hsv[..., 1] > 0.5 * s0)
            else:
                m = (np.abs(hsv[..., 2] - v0) < 30) & (hsv[..., 1] < 70)
            comps = percept.components(m, 15)
            if not comps:
                log("wrist_refine: no blob")
                return None
            best = None
            for c in comps[:4]:
                vs, us = np.nonzero(c)
                idx = np.linspace(0, len(us) - 1, min(32, len(us))).astype(int)
                pix = [(float(us[i]), float(vs[i])) for i in idx]
                pts = [p for p in self.r.p2w(o, "wrist", pix) if p is not None]
                if len(pts) < 4:
                    continue
                pts = np.array(pts)
                hh = pts[:, 2] - self.table_z
                topm = hh > np.percentile(hh, 90) - 0.008
                cxy = np.median(pts[topm, :2], 0)
                top = float(np.percentile(pts[:, 2], 90))
                dd = np.linalg.norm(cxy - cube["center"][:2])
                if best is None or dd < best[0]:
                    best = (dd, cxy, top)
            if best is None:
                return None
            dd, cxy, top = best
            log("wrist_refine: xy=%s top=%.3f shift=%.3f" % (np.round(cxy, 4).tolist(), top, dd))
            if dd < 0.04 and -0.01 < top - self.table_z < 0.09:
                return np.array([cxy[0], cxy[1], top])
        except EpisodeOver:
            raise
        except Exception:
            log_exc("wrist_refine")
        return None

    def align_yaw(self, cube_yaw):
        r = self.r
        if not r.rot_ok:
            return
        cur = gripper_yaw(r.R(r.observe()))
        d = wrap90(cube_yaw - cur)
        if abs(d) < math.radians(8):
            return
        r.R_goal = Rz(d) @ self.R0_eff()
        r._rot_hist = []
        log("align yaw: cube %.2f gripper %.2f delta %.2f" % (cube_yaw, cur, d))
        for _ in range(4):
            o = r.hold(3, -1.0)
            e = R_to_aa(r.R_goal @ r.R(o).T)
            if np.linalg.norm(e) < 0.04:
                break

    def R0_eff(self):
        """Current goal orientation basis without previous yaw (vertical-tilt from R0, yaw from current)."""
        r = self.r
        R = r.R(r.last)
        y_cur = gripper_yaw(R)
        y0 = gripper_yaw(self.R0)
        return Rz(y_cur - y0) @ self.R0

    def pick_once(self, cube):
        """Grasp + lift the cube. Returns True when held at carry height."""
        r = self.r
        c = np.array(cube["center"], float)
        self.cube_h = float(np.clip(cube["height"], 0.015, 0.08))
        self.cube_hsv = cube["hsv"]
        self.grasp_h = float(np.clip(self.cube_h / 2 - 0.012, 0.006, 0.025))
        zh = self.z_for(max(HOVER_H, self.cube_h + 0.06))
        p = r.pos(r.observe())
        if p[2] < zh - 0.01:
            r.move_to([p[0], p[1], zh], -1.0, label="lift-first")
        st, o = r.move_to([c[0], c[1], zh], -1.0, label="hover-cube")
        r.hold(2, -1.0)
        ref = self.wrist_refine(cube)
        if ref is not None:
            c[:2] = ref[:2]
            st, o = r.move_to([c[0], c[1], zh], -1.0, tol=0.003, label="hover-refined")
        try:
            self.align_yaw(cube["yaw"])
        except EpisodeOver:
            raise
        except Exception:
            log_exc("align_yaw")
        st, o = r.move_to([c[0], c[1], self.z_for(0.06 + self.cube_h - 0.04 if self.cube_h > 0.04 else 0.06)], -1.0,
                          max_step=0.02, tol=0.004, label="pre-grasp")
        zg = self.z_for(self.grasp_h)
        st, o = r.descend_until(zg, -1.0, step=SLOW_STEP, label="grasp-descend")
        tip = r.pos(o)[2] - self.table_z - self.f
        if st == "contact" and tip > self.grasp_h + 0.015:
            log("grasp descent blocked at tip height %.3f (cube top collision?)" % tip)
            r.move_to(r.pos(o) + np.array([0, 0, 0.06]), -1.0, label="back-up")
            return False
        log("closing at ee=%s (cube c=%s, desc=%s)" % (np.round(r.pos(o), 4).tolist(), np.round(c, 4).tolist(), st))
        o = r.hold(CLOSE_STEPS, 1.0)
        held, frac = self.holding(o)
        log("after close: width=%.4f frac=%.2f held=%s" % (r.width(o), frac, held))
        if not held:
            r.hold(OPEN_STEPS, -1.0)
            r.move_to(r.pos(r.last) + np.array([0, 0, 0.08]), -1.0, label="miss-up")
            return False
        self.grasp_xy = c[:2].copy()
        st, o = r.move_to([c[0], c[1], self.z_for(CARRY_H)], 1.0, max_step=0.02, label="lift")
        o = r.hold(2, 1.0)
        held, frac = self.holding(o)
        log("after lift: z=%.3f width=%.4f frac=%.2f held=%s" % (r.pos(o)[2], r.width(o), frac, held))
        if not held:
            return False
        return True

    def place_once(self, dest_xy, surface_z):
        r = self.r
        zc = self.z_for(CARRY_H)
        st, o = r.move_to([dest_xy[0], dest_xy[1], zc], 1.0, max_step=CARRY_STEP, label="carry")
        held, frac = self.holding(o)
        if not held:
            log("lost cube during carry")
            return False
        # lower: cube bottom to surface + 0.008
        z_place = surface_z + self.f + self.grasp_h + 0.008
        st, o = r.move_to([dest_xy[0], dest_xy[1], z_place + 0.05], 1.0, max_step=0.02, label="pre-place")
        st, o = r.descend_until(z_place, 1.0, step=SLOW_STEP, label="place-descend")
        o = r.hold(OPEN_STEPS, -1.0)
        log("released at z=%.3f width=%.4f" % (r.pos(o)[2], r.width(o)))
        p = r.pos(o)
        r.move_to([p[0], p[1], self.z_for(HOVER_H)], -1.0, label="retreat")
        return True

    def press_button(self, btn):
        r = self.r
        c = np.array(btn["center"], float)
        top_h = c[2] - self.table_z
        o = r.hold(CLOSE_STEPS, 1.0)
        zh = self.z_for(max(HOVER_H, top_h + 0.07))
        p = r.pos(o)
        if p[2] < zh - 0.01:
            r.move_to([p[0], p[1], zh], 1.0, label="btn-up")
        r.move_to([c[0], c[1], zh], 1.0, label="btn-hover")
        r.move_to([c[0], c[1], self.z_for(top_h + 0.03)], 1.0, max_step=0.02, label="btn-pre")
        for depth in (0.02, 0.035):
            st, o = r.descend_until(self.z_for(top_h - depth), 1.0, step=0.008, max_calls=12, label="btn-press")
            o = r.hold(4, 1.0)
            log("button press depth %.3f: status=%s tip h=%.3f complete=%s" % (
                depth, st, r.pos(o)[2] - self.table_z - self.f, r.complete))
            r.move_to([c[0], c[1], self.z_for(top_h + 0.06)], 1.0, label="btn-up2")
            o = r.hold(4, 1.0)
            if r.complete:
                return True
        return r.complete

    # ---------------------------------------------------------- main flow
    def run(self):
        self.init()
        try:
            self.calibrate()
        except EpisodeOver:
            raise
        except Exception:
            log_exc("calibrate")
        sc = self.perceive("scene0")
        if sc.table_z is not None:
            self.table_z = sc.table_z
        self.scene0 = sc
        self.frame_check(sc)
        if self.r.frame_off.any():
            self.home = self.r.pos(self.r.observe()).copy()
            sc = self.perceive("scene0b")
        cube = percept.pick_cube(sc, self.task["color"])
        self.target = percept.pick_target(sc, cube)
        self.button = percept.pick_button(sc, cube, self.task["color"], self.target) if self.task["button"] else None
        log("initial: cube=%s target=%s button=%s" % (
            None if cube is None else np.round(cube["center"], 3).tolist(),
            None if self.target is None else np.round(self.target["center"], 3).tolist(),
            None if self.button is None else np.round(self.button["center"], 3).tolist()))
        try:
            self.probe(sc)
        except EpisodeOver:
            raise
        except Exception:
            log_exc("probe")
        log("f=%.4f table_z=%.4f elapsed=%.0fs steps=%d" % (self.f, self.table_z, time.time() - self.t0, self.r.steps))
        n_need = self.task["count"]
        attempts = 0
        rep_start = self.r.steps
        last_cube = cube
        fails = []        # centers of failed grasp attempts
        blacklist = []
        while self.picks_done < n_need and attempts < n_need * 4 + 2:
            attempts += 1
            rep_start = self.r.steps
            if self.r.complete:
                log("task complete flag already set; stopping reps")
                break
            tag = "rep%d_a%d" % (self.picks_done + 1, attempts)
            try:
                need = (n_need - self.picks_done) * self.steps_per_rep + (60 if self.task["button"] else 10)
                tight = self.r.remaining is not None and self.r.remaining < 1.25 * need
                cube = None
                if tight and self.picks_done > 0 and attempts > 1 and last_cube is not None:
                    log("tight step budget (remaining %s, need ~%d): perceiving in place" % (self.r.remaining, need))
                    p = self.r.pos(self.r.observe())
                    if p[2] < self.z_for(HOVER_H) - 0.01:
                        self.r.move_to([p[0], p[1], self.z_for(HOVER_H)], -1.0, label="up-inplace")
                    sc, cube = self.find_cube(tag + "_inplace", near=last_cube["center"], blacklist=blacklist)
                    if cube is not None and np.linalg.norm(cube["center"][:2] - last_cube["center"][:2]) > 0.06:
                        cube = None
                if cube is None:
                    self.go_home_view()
                    sc, cube = self.find_cube(tag, near=None if last_cube is None else last_cube["center"],
                                              blacklist=blacklist)
                if cube is None and blacklist:
                    log("no cube outside blacklist; clearing blacklist")
                    blacklist = []
                    sc, cube = self.find_cube(tag + "_nb")
                if cube is None:
                    log("no cube found; trying alternate view")
                    p = self.home + np.array([0.0, 0.0, 0.08])
                    self.r.move_to(p, -1.0, label="alt-view")
                    sc, cube = self.find_cube(tag + "_alt")
                    if cube is None:
                        continue
                last_cube = cube
                # destination
                if self.task["target"] and self.target is not None:
                    dest = self.target["center"][:2].copy()
                    surf = self.table_z
                elif self.task["target"] and self.target is None:
                    t = percept.pick_target(sc, cube)
                    if t is not None:
                        self.target = t
                        dest = t["center"][:2].copy()
                    else:
                        dest = cube["center"][:2].copy()
                    surf = self.table_z
                else:
                    dest = cube["center"][:2].copy()
                    surf = self.table_z
                ok = self.pick_once(cube)
                if not ok:
                    log("pick failed (attempt %d)" % attempts)
                    c0 = np.array(cube["center"])
                    nsame = sum(1 for f in fails if np.linalg.norm(f[:2] - c0[:2]) < 0.02)
                    fails.append(c0)
                    if nsame >= 1:
                        log("blacklisting candidate at", np.round(c0, 3).tolist())
                        blacklist.append(c0)
                    continue
                self.picks_done += 1
                log("PICK %d/%d done at step %d (%.0fs)" % (self.picks_done, n_need, self.r.steps, time.time() - self.t0))
                if self.task["target"] and self.target is not None:
                    dest = self.target["center"][:2].copy()
                self.place_once(dest, surf)
                self.rep_steps.append(self.r.steps - rep_start)
                log("rep steps:", self.rep_steps, "remaining:", self.r.remaining)
            except EpisodeOver:
                raise
            except Exception:
                log_exc("rep loop")
                try:
                    self.r.hold(OPEN_STEPS, -1.0)
                except EpisodeOver:
                    raise
                except Exception:
                    pass
        log("reps finished: picks=%d/%d steps=%d" % (self.picks_done, n_need, self.r.steps))
        if self.task["button"] and not self.r.complete:
            for attempt in range(2):
                try:
                    self.go_home_view()
                    sc = self.perceive("button%d" % attempt)
                    cube_now = percept.pick_cube(sc, self.task["color"])
                    b = percept.pick_button(sc, cube_now, self.task["color"], self.target)
                    if b is None:
                        b = self.button
                    if b is None:
                        log("no button found")
                        break
                    log("button at", np.round(b["center"], 3).tolist(), "color", b["color"])
                    if self.press_button(b):
                        break
                    if not self.r.complete:
                        # no completion signal; one more attempt only if nothing else suggests success
                        log("no completion signal after press attempt", attempt)
                        break
                except EpisodeOver:
                    raise
                except Exception:
                    log_exc("button")
        try:
            self.go_home_view()
            self.r.hold(5, -1.0)
        except EpisodeOver:
            raise
        except Exception:
            pass


def main(ctx):
    t0 = time.time()
    c = None
    try:
        c = Controller(ctx)
        c.run()
    except EpisodeOver:
        log("episode over")
    except Exception:
        log("FATAL", traceback.format_exc()[-3000:])
    finally:
        try:
            if c is not None:
                log("END: picks=%d complete=%s ended=%s steps=%d p2w_calls=%d p2w_time=%.1fs wall=%.0fs" % (
                    c.picks_done, c.r.complete, c.r.ended, c.r.steps, c.r.p2w_calls, c.r.p2w_time, time.time() - t0))
        except Exception:
            pass

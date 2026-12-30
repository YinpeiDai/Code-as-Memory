"""Thin robot wrapper: observe/step with defensive parsing, closed-loop Cartesian moves."""
import json
import math
import time

import numpy as np

import um_parse as P

POS_SCALE = 0.05   # m per unit action (tool description)
ROT_SCALE = 0.5    # rad per unit action (tool description)


class EpisodeOver(Exception):
    pass


def aa_to_mat(aa):
    aa = np.asarray(aa, float)
    th = np.linalg.norm(aa)
    if th < 1e-9:
        return np.eye(3)
    k = aa / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def mat_to_aa(R):
    c = (np.trace(R) - 1) / 2
    c = min(1.0, max(-1.0, c))
    th = math.acos(c)
    if th < 1e-7:
        return np.zeros(3)
    if math.pi - th < 1e-4:
        # near pi: use eigenvector
        w, v = np.linalg.eigh((R + R.T) / 2)
        k = v[:, np.argmax(w)]
        return k * th
    k = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * math.sin(th))
    return k * th


def rotz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


class Robot:
    def __init__(self, ctx, log):
        self.ctx = ctx
        self.log = log
        self.meta = {}
        self.state = None
        self.step_id = None
        self.ended = False
        self.complete = False
        self.remaining = None
        self.images = []
        self.nsteps = 0
        self.R_hold = None
        self.ori_ok = False
        self.grip_cmd = -1.0
        self.last_reply = None
        self.t0 = time.time()
        self._fail_logged = False
        self.grip_sign = 1.0
        self.w_empty = None
        self.w_open_ref = None
        self._rot_last = None
        self._rot_strikes = 0

    # ------------------------------------------------------------------ io
    def _update(self, reply):
        self.last_reply = reply
        meta = P.reply_meta(reply)
        self.meta = meta
        st = P.extract_state(meta)
        if st is not None:
            self.state = st
        sid = P.find_step_id(meta)
        if sid is not None:
            self.step_id = sid
        if P.find_first(meta, ["episode_ended"], lambda x: isinstance(x, bool)) is not None:
            if P.find_bool(meta, ["episode_ended"]):
                self.ended = True
        elif P.find_bool(meta, ["ended", "done", "terminated", "truncated"]):
            self.ended = True
        if P.find_first(meta, ["task_complete"], lambda x: isinstance(x, bool)) is not None:
            if P.find_bool(meta, ["task_complete"]):
                self.complete = True
        elif P.find_bool(meta, ["task_success", "is_success", "success"]):
            self.complete = True
        if P.find_bool(meta, ["task_failed", "failed", "failure"]) and not self._fail_logged:
            self._fail_logged = True
            self.log("reply reports a failure flag: %s" % json.dumps(P.strip_images(meta), default=str)[:800])
        rem = P.find_remaining_steps(meta)
        if rem is not None:
            self.remaining = rem
        try:
            res = reply.get("isError")
            if res:
                self.log("reply isError")
        except Exception:
            pass

    def observe(self, keep_images=True):
        reply = self.ctx.call("plus_observe")
        self._update(reply)
        if keep_images:
            self.images = P.reply_images(reply)
        return reply

    def check_over(self):
        if self.ended or self.complete:
            raise EpisodeOver("ended=%s complete=%s" % (self.ended, self.complete))

    def step(self, rows):
        self.check_over()
        rows = [[float(max(-1.0, min(1.0, x))) for x in r] for r in rows][:100]
        if self.grip_sign < 0:
            rows = [r[:6] + [-r[6]] for r in rows]
        try:
            reply = self.ctx.call("plus_step", actions=rows)
        except Exception as e:
            msg = str(e).lower()
            self.log("plus_step error: %s" % str(e)[:400])
            if "ended" in msg or "no interactive episode" in msg or "closed" in msg or "finished" in msg:
                self.ended = True
                raise EpisodeOver("step error: %s" % str(e)[:200])
            self.step_errors = getattr(self, "step_errors", 0) + 1
            if self.step_errors >= 4:
                self.ended = True
                raise EpisodeOver("repeated step errors")
            time.sleep(0.5)
            try:
                self.observe(keep_images=False)
            except Exception:
                pass
            self.check_over()
            reply = self.ctx.call("plus_step", actions=rows)  # one retry; a second failure propagates
        self.step_errors = 0
        self.nsteps += len(rows)
        self._update(reply)
        return reply

    # ------------------------------------------------------------------ state
    @property
    def pos(self):
        return np.array(self.state["pos"], float) if self.state else None

    @property
    def R(self):
        if self.state and self.state.get("rot") is not None:
            return aa_to_mat(self.state["rot"])
        return None

    def grip_width(self):
        g = self.state.get("grip") if self.state else None
        if not g:
            return None
        return float(sum(abs(x) for x in g)) if len(g) > 1 else float(abs(g[0]))

    def finger_yaw(self):
        R = self.R
        if R is None:
            return None
        f = R[:, 1]
        return math.atan2(f[1], f[0])

    def init_orientation(self):
        R = self.R
        if R is None:
            self.ori_ok = False
            return
        down = float(R[:, 2] @ np.array([0, 0, -1.0]))
        self.R_hold = R.copy()
        # enable orientation hold only if the parsed rotation looks like a top-down gripper
        self.ori_ok = down > 0.8
        self.log("orientation: z-axis·down=%.3f ori_hold=%s finger_yaw=%.1fdeg" %
                 (down, self.ori_ok, math.degrees(self.finger_yaw() or 0)))

    def rot_cmd(self, k=1):
        """Per-row rotation command toward R_hold, distributed over k rows."""
        if not self.ori_ok or self.R_hold is None or self.R is None:
            return [0.0, 0.0, 0.0]
        e = mat_to_aa(self.R_hold @ self.R.T)
        en = float(np.linalg.norm(e))
        # divergence detector: a correction made the error grow -> sign/convention mismatch
        if self._rot_last is not None and en < self._rot_last:
            self._rot_strikes = max(0, self._rot_strikes - 1)
        if self._rot_last is not None and en > self._rot_last + 0.01:
            self._rot_strikes += 1
            if self._rot_strikes >= 2:
                self.log("orientation hold diverging (%.3f rad) -> disabled" % en)
                self.ori_ok = False
                self._rot_last = None
                return [0.0, 0.0, 0.0]
        if en > 1.0 or en < 0.03:  # deadband / implausible
            self._rot_last = None
            return [0.0, 0.0, 0.0]
        self._rot_last = en
        c = e / ROT_SCALE / max(1, k) * 0.7
        c = np.clip(c, -0.25, 0.25)
        return [float(x) for x in c]

    # ------------------------------------------------------------------ motion
    def hold(self, n, grip=None):
        g = self.grip_cmd if grip is None else grip
        done = 0
        while done < n:
            k = min(20, n - done)
            rc = self.rot_cmd(k)
            rows = [[0, 0, 0] + rc + [g] for _ in range(k)]
            self.step(rows)
            done += k

    def grasped(self, w):
        """True/False from finger width relative to the free-air references, None if unknown."""
        if w is None:
            return None
        lo = self.w_empty if self.w_empty is not None else 0.0
        hi = self.w_open_ref if self.w_open_ref is not None else None
        if hi is None or hi - lo < 0.01:
            return w > 0.004
        return w > lo + 0.12 * (hi - lo)

    def gripper(self, close, n=12):
        self.grip_cmd = 1.0 if close else -1.0
        prev = None
        done = 0
        while done < n:
            self.step([[0, 0, 0] + self.rot_cmd(1) + [self.grip_cmd]] * 3)
            done += 3
            w = self.grip_width()
            if prev is not None and w is not None and abs(w - prev) < 0.0008 and done >= 6:
                break
            prev = w
        return self.grip_width()

    def move_to(self, target, speed=0.6, tol=0.004, max_steps=120, stall_check=False, chunk=5, label=""):
        """Closed-loop Cartesian move. Returns dict(ok, why, pos)."""
        target = np.asarray(target, float)
        steps = 0
        stalls = 0
        last_d = None
        while steps < max_steps:
            self.check_over()
            p = self.pos
            if p is None:
                return {"ok": False, "why": "no state"}
            err = target - p
            d = float(np.abs(err).max())
            if d < tol:
                return {"ok": True, "why": "reached", "pos": p.tolist(), "steps": steps}
            per_step = speed * POS_SCALE
            k = int(min(chunk, max(1, math.ceil(d / per_step))))
            if d > k * per_step:
                delta = err / d * per_step  # speed-limited per row (max-norm)
            else:
                delta = err / k
            cmd = list(delta / POS_SCALE)
            rc = self.rot_cmd(k)
            rows = [cmd + rc + [self.grip_cmd] for _ in range(k)]
            self.step(rows)
            steps += k
            newp = self.pos
            moved = float(np.linalg.norm(newp - p))
            planned = float(np.linalg.norm(delta)) * k
            if stall_check and planned > 0.004 and moved < 0.25 * planned:
                stalls += 1
                if stalls >= 2:
                    self.log("move_to[%s]: stall at %s (planned %.4f moved %.4f)" % (label, np.round(newp, 4).tolist(), planned, moved))
                    return {"ok": False, "why": "stall", "pos": newp.tolist(), "steps": steps}
            else:
                stalls = 0
            last_d = d
        p = self.pos
        ok = float(np.abs(target - p).max()) < max(tol * 3, 0.012)
        return {"ok": ok, "why": "max_steps", "pos": p.tolist(), "steps": steps}

    def rotate_yaw(self, dyaw, max_steps=30):
        """Rotate about world z by dyaw (rad), closed loop on the parsed orientation."""
        if self.R is None or abs(dyaw) < math.radians(2):
            return True
        R0 = self.R.copy()
        self.R_hold = rotz(dyaw) @ (self.R_hold if self.R_hold is not None else R0)
        yaw0 = self.finger_yaw()
        steps = 0
        best = None
        while steps < max_steps:
            self.check_over()
            e = mat_to_aa(self.R_hold @ self.R.T)
            en = float(np.linalg.norm(e))
            if en < math.radians(1.5):
                break
            if best is not None and en > best + math.radians(8):
                self.log("rotate_yaw: error growing (%.1f deg) - abort, hold current" % math.degrees(en))
                self.R_hold = self.R.copy()
                return False
            best = en if best is None else min(best, en)
            k = 3
            c = np.clip(e / ROT_SCALE / k * 0.9, -0.5, 0.5)
            p = self.pos
            rows = [[0, 0, 0] + [float(x) for x in c] + [self.grip_cmd] for _ in range(k)]
            self.step(rows)
            steps += k
        self._rot_last = None
        yaw1 = self.finger_yaw()
        self.log("rotate_yaw: requested %.1f deg, finger yaw %.1f -> %.1f in %d steps" %
                 (math.degrees(dyaw), math.degrees(yaw0 or 0), math.degrees(yaw1 or 0), steps))
        return True

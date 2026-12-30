"""Robot I/O and closed-loop motion primitives for the 7-D delta-EE action interface."""
import math
import time

import numpy as np

from mcpio import Reply, truncate

POS_SCALE = 0.05   # m per unit action
ROT_SCALE = 0.5    # rad per unit action


def rotvec_to_mat(r):
    r = np.asarray(r, dtype=np.float64)
    th = np.linalg.norm(r)
    if th < 1e-9:
        return np.eye(3)
    k = r / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def mat_to_rotvec(R):
    c = (np.trace(R) - 1) / 2
    c = min(1.0, max(-1.0, c))
    th = math.acos(c)
    if th < 1e-7:
        return np.zeros(3)
    if th > math.pi - 1e-4:
        # near pi: use eigenvector
        w, v = np.linalg.eigh((R + R.T) / 2)
        k = v[:, np.argmax(w)]
        return k * th
    k = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * math.sin(th))
    return k * th


def rotz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


class EpisodeOver(Exception):
    pass


class Robot:
    def __init__(self, ctx, log):
        self.ctx = ctx
        self.log = log
        self.state = None
        self.step_id = None
        self.ended = False
        self.complete = False
        self.remaining = None
        self.steps = 0
        self.last_reply = None
        self.grip_open_sum = None
        self.grip_cmd = -1.0
        self.R_hold = None
        self.n_logged_step = 0
        self.offset = np.zeros(3)
        self.rot_enabled = True
        self.rot_frame = "world"
        self.rot_bad = 0
        self.last_rerr = None
        self.move_e0 = None

    # ------------------------------------------------------------------ io
    def _absorb(self, rep):
        self.last_reply = rep
        st = rep.state()
        if st is not None:
            self.state = np.array(st, dtype=np.float64)
        sid = rep.step_id()
        if sid is not None:
            self.step_id = sid
        if rep.ended():
            self.ended = True
        if rep.task_complete():
            self.complete = True
        rem = rep.remaining_steps()
        if rem is not None:
            self.remaining = rem
        return st is not None

    def observe(self):
        raw = self.ctx.call("plus_observe")
        rep = Reply(raw)
        self._absorb(rep)
        return rep

    def send(self, rows):
        """Execute action rows (list of 7-lists). Updates state."""
        if self.ended:
            raise EpisodeOver()
        rows = [[float(min(1.0, max(-1.0, v))) for v in r] for r in rows]
        if self.remaining is not None and self.remaining <= 0:
            self.ended = True
            raise EpisodeOver()
        if self.remaining is not None:
            rows = rows[:max(1, self.remaining)]
        raw = self.ctx.call("plus_step", actions=rows)
        self.steps += len(rows)
        rep = Reply(raw)
        if self.n_logged_step < 2:
            self.n_logged_step += 1
            self.log("plus_step meta: " + str(truncate(rep.meta, 300, 12))[:2500])
        got = self._absorb(rep)
        if self.remaining is not None and rep.remaining_steps() is None:
            self.remaining -= len(rows)
        if not got and not self.ended:
            self.observe()
        if self.ended:
            raise EpisodeOver()
        return rep

    # ------------------------------------------------------------------ state helpers
    @property
    def pos(self):
        """EE position in WORLD frame (state + calibrated offset)."""
        return self.state[0:3].copy() + self.offset

    @property
    def R(self):
        return rotvec_to_mat(self.state[3:6])

    @property
    def grip_sum(self):
        return float(abs(self.state[6]) + abs(self.state[7]))

    def rot_action(self, R_target, frac=1.0):
        if R_target is None or not self.rot_enabled:
            return np.zeros(3)
        if self.rot_frame == "local":
            e = mat_to_rotvec(self.R.T @ R_target)
        else:
            e = mat_to_rotvec(R_target @ self.R.T)
        return np.clip(e * frac / ROT_SCALE, -0.6, 0.6)

    def calib_rotation(self):
        """Command a small +z rotation and see how the measured orientation responds."""
        Rb = self.R
        self.send([[0, 0, 0, 0, 0, 0.3, self.grip_cmd]] * 3)
        Ra = self.R
        w = mat_to_rotvec(Ra @ Rb.T)
        l = mat_to_rotvec(Rb.T @ Ra)
        self.log(f"rot calib: world-delta {np.round(w, 3).tolist()} local-delta {np.round(l, 3).tolist()}")
        if np.linalg.norm(w) < 0.05:
            self.rot_enabled = False
            self.log("rot calib: no response -> rotation control off")
        elif w[2] > 0.8 * np.linalg.norm(w):
            self.rot_frame = "world"
        elif l[2] > 0.8 * np.linalg.norm(l):
            self.rot_frame = "local"
        else:
            self.rot_enabled = False
            self.log("rot calib: ambiguous -> rotation control off")
        self.log(f"rot frame = {self.rot_frame} enabled={self.rot_enabled}")
        # undo: rotate back with the identified convention (or the inverse command)
        if self.rot_enabled:
            for _ in range(6):
                r = self.rot_action(Rb)
                if np.linalg.norm(mat_to_rotvec(Rb @ self.R.T)) < 0.03:
                    break
                self.send([[0, 0, 0, r[0], r[1], r[2], self.grip_cmd]] * 2)
        else:
            self.send([[0, 0, 0, 0, 0, -0.3, self.grip_cmd]] * 3)
        self.log(f"rot calib: residual {np.linalg.norm(mat_to_rotvec(Rb @ self.R.T)):.3f} rad")

    def rot_watch(self, R_target):
        """Disable rotation control if corrections make the error grow (frame-convention mismatch)."""
        if R_target is None or not self.rot_enabled:
            return
        e = float(np.linalg.norm(mat_to_rotvec(R_target @ self.R.T)))
        if self.last_rerr is not None and e > 0.08 and e > self.last_rerr + 0.01:
            self.rot_bad += 1
        elif self.last_rerr is not None and e < self.last_rerr - 0.005:
            self.rot_bad = 0
        self.last_rerr = e
        e0 = self.move_e0 if self.move_e0 is not None else e
        if self.rot_bad >= 3 or e > e0 + 0.3:
            self.rot_enabled = False
            self.log(f"ROTATION CONTROL DISABLED (err={e:.3f} rad, bad={self.rot_bad})")

    def hold_row(self, grip=None):
        g = self.grip_cmd if grip is None else grip
        r = self.rot_action(self.R_hold)
        return [0.0, 0.0, 0.0, r[0], r[1], r[2], g]

    # ------------------------------------------------------------------ motions
    def move_to(self, target, speed=0.5, tol=0.007, max_iter=40, chunk=5, rot_tol=0.05, label=""):
        """Closed-loop Cartesian move. Returns dict(ok, err, stalled)."""
        target = np.asarray(target, dtype=np.float64)
        hist = []
        self.last_rerr = None
        self.rot_bad = 0
        self.move_e0 = None
        if self.R_hold is not None and self.state is not None:
            self.move_e0 = float(np.linalg.norm(mat_to_rotvec(self.R_hold @ self.R.T)))
        stalled = False
        for it in range(max_iter):
            err = target - self.pos
            dist = float(np.linalg.norm(err))
            rerr = 0.0
            if self.R_hold is not None:
                rerr = float(np.linalg.norm(mat_to_rotvec(self.R_hold @ self.R.T)))
            hist.append(dist)
            if dist < tol and (rerr < rot_tol or not self.rot_enabled or it >= 12):
                return {"ok": True, "err": dist, "stalled": False, "iters": it}
            if len(hist) >= 4 and hist[-4] - hist[-1] < 0.002 and dist >= tol:
                stalled = True
                break
            vmax = speed * POS_SCALE
            k = int(min(chunk, max(1, math.ceil(dist / vmax))))
            if dist < 0.03:
                k = 1 if dist < 0.012 else min(k, 2)
            d = err / k / POS_SCALE
            rows = []
            for j in range(k):
                r = self.rot_action(self.R_hold, frac=1.0 / k)
                rows.append([d[0], d[1], d[2], r[0], r[1], r[2], self.grip_cmd])
            self.send(rows)
            self.rot_watch(self.R_hold)
        err = float(np.linalg.norm(target - self.pos))
        return {"ok": err < max(tol * 2, 0.012), "err": err, "stalled": stalled, "iters": max_iter}

    def gripper(self, close, n=8):
        self.grip_cmd = 1.0 if close else -1.0
        rows = [self.hold_row() for _ in range(n)]
        self.send(rows)
        # wait until finger reading settles
        prev = self.grip_sum
        for _ in range(3):
            self.send([self.hold_row() for _ in range(3)])
            if abs(self.grip_sum - prev) < 1e-4:
                break
            prev = self.grip_sum
        return self.grip_sum

    def hold(self, n=3):
        self.send([self.hold_row() for _ in range(n)])

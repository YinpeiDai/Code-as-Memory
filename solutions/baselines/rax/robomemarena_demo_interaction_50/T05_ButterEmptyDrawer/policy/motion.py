"""Closed-loop Cartesian motion on top of arena_step."""
import json, time
import numpy as np
import geom


def rotvec_to_mat(r):
    r = np.asarray(r, float); th = np.linalg.norm(r)
    if th < 1e-9:
        return np.eye(3)
    k = r / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def mat_to_rotvec(R):
    c = (np.trace(R) - 1) / 2
    c = min(1.0, max(-1.0, c))
    th = np.arccos(c)
    if th < 1e-6:
        return np.zeros(3)
    if th > np.pi - 1e-3:
        # near pi: use symmetric part
        A = (R + np.eye(3)) / 2
        i = int(np.argmax(np.diag(A)))
        k = A[:, i] / np.sqrt(max(A[i, i], 1e-12))
        return k * th
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(th))
    return w * th


R_DOWN = rotvec_to_mat([np.pi, 0, 0])
R_SIDE = rotvec_to_mat([np.pi / 2, 0, 0]) @ R_DOWN   # gripper axis along +y


class EpisodeOver(Exception):
    pass


class Robot:
    def __init__(self, ctx, log=print):
        self.ctx = ctx
        self.log = log
        self.steps = 0
        self.remaining = None
        self.ended = False
        self.meta = None
        self.rgb = None
        self.depth = None
        self.grip_cmd = -1.0
        self.vel = np.zeros(3); self.vel2 = np.zeros(3); self.last_a = np.zeros(3)
        self.observe()
        if self.gap < 0.06:
            self.grip_cmd = 1.0

    def _ingest(self, reply):
        meta, rgb, depth = geom.parse(reply)
        self.meta, self.rgb, self.depth = meta, rgb, depth
        st = meta["state"]
        self.pos = np.array(st[:3])
        self.R = rotvec_to_mat(st[3:6])
        self.fingers = np.array(st[6:8])
        lim = meta.get("episode_limits") or {}
        if "remaining_episode_steps" in lim:
            self.remaining = lim["remaining_episode_steps"]
        if meta.get("episode_ended"):
            self.ended = True
        return meta

    def observe(self):
        return self._ingest(self.ctx.call("arena_observe"))

    @property
    def gap(self):
        return float(self.fingers[0] - self.fingers[1])

    def step(self, rows):
        if self.ended:
            raise EpisodeOver()
        rows = [[float(np.clip(v, -1, 1)) for v in r] for r in rows]
        p0 = self.pos.copy()
        meta = self._ingest(self.ctx.call("arena_step", actions=rows))
        self.steps += len(rows)
        # default velocity estimate (overwritten by fast_move with model-based value)
        self.vel = (self.pos - p0) / len(rows); self.vel2 = self.vel.copy()
        self.last_a = np.array(rows[-1][:3])
        if self.ended:
            raise EpisodeOver()
        return meta

    def action_toward(self, target, Rt, gain=1.0, rgain=1.0, vmax=1.0):
        dp = (np.asarray(target) - self.pos) / 0.05 * gain
        n = np.linalg.norm(dp)
        if n > vmax:
            dp *= vmax / n
        a = list(dp)
        if Rt is not None:
            dr = mat_to_rotvec(Rt @ self.R.T) / 0.5 * rgain
            nr = np.linalg.norm(dr)
            if nr > 1.0:
                dr /= nr
            a += list(dr)
        else:
            a += [0, 0, 0]
        return a + [self.grip_cmd]

    def move(self, target, Rt=None, tol=0.004, rtol=0.04, max_steps=150, chunk=3,
             gain=0.6, vmax=1.0, axis_w=None, settle=True):
        """P-control toward target pose until within tolerance. Returns final error."""
        target = np.asarray(target, float)
        used = 0
        while used < max_steps:
            err = np.linalg.norm(target - self.pos)
            rerr = np.linalg.norm(mat_to_rotvec(Rt @ self.R.T)) if Rt is not None else 0.0
            if err < tol and rerr < rtol:
                break
            a = self.action_toward(target, Rt, gain=gain, vmax=vmax)
            n = chunk if err > 0.03 else 1 if err < 0.01 else 2
            self.step([a] * n)
            used += n
        err = float(np.linalg.norm(target - self.pos))
        return err, used

    # ---- model-based chunked motion -------------------------------------------------
    # Per-axis translational response fitted on 50 demos (rmse 0.3 mm/step):
    # d_t = A1 d_{t-1} + A2 d_{t-2} + B0 (0.05 a_t) + B1 (0.05 a_{t-1})
    A1, A2, B0, B1 = 1.40276623, -0.47808553, 0.11127622, -0.09544407

    def plan_rows(self, target, Rt, n, gain, vmax, rgain=0.5):
        """Simulate P-control on the fitted model for n rows (open loop)."""
        p = self.pos.copy()
        d1 = self.vel.copy(); d2 = self.vel2.copy(); a1 = self.last_a.copy()
        rows = []
        r_err = mat_to_rotvec(Rt @ self.R.T) if Rt is not None else np.zeros(3)
        for _ in range(n):
            dp = (target - p) / 0.05 * gain
            nn = np.linalg.norm(dp)
            if nn > vmax:
                dp *= vmax / nn
            dr = r_err / 0.5 * rgain
            nr = np.linalg.norm(dr)
            if nr > 1.0:
                dr /= nr
            rows.append(list(dp) + list(dr) + [self.grip_cmd])
            d = self.A1 * d1 + self.A2 * d2 + self.B0 * 0.05 * dp + self.B1 * 0.05 * a1
            p = p + d
            d2, d1, a1 = d1, d, dp
            r_err = r_err - dr * 0.5 * 0.21  # crude rotational response
        pred = dict(p=p, d1=d1, d2=d2, a1=a1)
        return rows, pred

    def fast_move(self, target, Rt=None, tol=0.004, rtol=0.04, max_steps=150, gain=0.5,
                  vmax=1.0, max_chunk=10):
        target = np.asarray(target, float)
        used = 0
        while used < max_steps:
            err = np.linalg.norm(target - self.pos)
            rerr = np.linalg.norm(mat_to_rotvec(Rt @ self.R.T)) if Rt is not None else 0.0
            if err < tol and rerr < rtol and np.linalg.norm(self.vel) < 0.002:
                break
            n = max_chunk if (err > 0.02 or rerr > 0.15) else 4
            n = min(n, max_steps - used)
            rows, pred = self.plan_rows(target, Rt, n, gain, vmax)
            p0 = self.pos.copy()
            self.step(rows)
            used += n
            # correct model state with observed endpoint
            corr = (self.pos - pred["p"]) / max(n, 1)
            self.vel = pred["d1"] + corr
            self.vel2 = pred["d2"] + corr
            self.last_a = np.asarray(pred["a1"])
        return float(np.linalg.norm(target - self.pos)), used

    def hold(self, n, grip=None):
        if grip is not None:
            self.grip_cmd = grip
        for k in range(0, n, 10):
            m = min(10, n - k)
            self.step([[0, 0, 0, 0, 0, 0, self.grip_cmd]] * m)

    def close_grip(self, first=10, max_n=22):
        self.grip_cmd = 1.0
        self.hold(first)
        used = first
        while used < max_n:
            g0 = self.gap
            self.hold(3); used += 3
            if abs(self.gap - g0) < 0.0008:
                break
        return self.gap

    def open_grip(self, n=8):
        self.grip_cmd = -1.0
        self.hold(n)
        return self.gap

    def set_grip(self, g, n=15):
        self.grip_cmd = g
        self.hold(n)

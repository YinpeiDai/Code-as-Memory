"""Closed-loop Cartesian motion on top of arena_step."""
import json
import numpy as np
from perception import Obs

POS_SCALE = 0.05
ROT_SCALE = 0.5


def aa_to_R(aa):
    aa = np.asarray(aa, float)
    th = np.linalg.norm(aa)
    if th < 1e-9:
        return np.eye(3)
    k = aa / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def R_to_aa(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    th = np.arccos(c)
    if th < 1e-6:
        return np.zeros(3)
    if np.pi - th < 1e-3:
        # near pi: use eigenvector
        w, v = np.linalg.eigh((R + np.eye(3)) / 2)
        k = v[:, np.argmax(w)]
        return k * th
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(th))
    return v * th


def down_R(yaw=0.0):
    """Gripper pointing down, rotated by yaw about world z."""
    cz, sz = np.cos(yaw), np.sin(yaw)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ aa_to_R([np.pi, 0, 0])


class EpisodeEnded(Exception):
    pass


class Robot:
    def __init__(self, ctx, log=print):
        self.ctx = ctx
        self.log = log
        self.last = None
        self.steps = 0
        self.ended = False
        self.remaining = None
        self.task_complete = False
        self.last_state = None

    def _parse(self, r):
        meta = json.loads(r["content"][0]["text"])
        self.ended = bool(meta.get("episode_ended", False))
        lim = meta.get("episode_limits") or {}
        if "remaining_episode_steps" in lim:
            self.remaining = lim["remaining_episode_steps"]
        if meta.get("task_complete"):
            self.task_complete = True
        return meta

    def observe(self):
        try:
            r = self.ctx.call("arena_observe")
        except RuntimeError as e:
            if "Episode has ended" in str(e) or "episode_ended" in str(e):
                self.ended = True
                raise EpisodeEnded() from None
            raise
        o = Obs(r)
        self._parse(r)
        self.last = o
        self.last_state = o.state
        return o

    def state(self):
        return self.observe().state

    def step(self, rows):
        rows = [[float(np.clip(x, -1, 1)) for x in row] for row in rows]
        if self.ended:
            raise EpisodeEnded()
        try:
            r = self.ctx.call("arena_step", actions=rows)
        except RuntimeError as e:
            if "Episode has ended" in str(e) or "episode_ended" in str(e):
                self.ended = True
                raise EpisodeEnded() from None
            raise
        meta = self._parse(r)
        self.steps += len(rows)
        st = meta.get("state")
        if st is not None:
            self.last_state = np.array(st)
        self.log(f"step x{len(rows)} -> {np.round(self.last_state[:3],3) if self.last_state is not None else None} rem={self.remaining}")
        return self.last_state, meta

    def move_to(self, target, grip=-1.0, R_target=None, tol=0.004, max_steps=150, gain=1.0,
                vmax=1.0, chunk=1, rot_tol=0.03):
        """Servo tcp to target xyz (and orientation). Returns final state."""
        target = np.asarray(target, float)
        if R_target is None:
            R_target = down_R(0.0)
        st = self.state()
        n = 0
        while n < max_steps and not self.ended:
            pos = st[:3]
            err = target - pos
            Rc = aa_to_R(st[3:6])
            rerr = R_to_aa(R_target @ Rc.T)
            if np.linalg.norm(err) < tol and np.linalg.norm(rerr) < rot_tol:
                break
            dp = err / POS_SCALE * gain
            nrm = np.max(np.abs(dp))
            if nrm > vmax:
                dp = dp / nrm * vmax
            dr = np.clip(rerr / ROT_SCALE, -0.5, 0.5)
            row = list(dp) + list(dr) + [grip]
            st2, meta = self.step([row] * chunk)
            n += chunk
            if st2 is not None:
                st = st2
            else:
                st = self.state()
        return st

    def hold(self, grip, n=10):
        st = self.state()
        R_target = down_R(0.0)
        rows = []
        for _ in range(n):
            rows.append([0, 0, 0, 0, 0, 0, grip])
        st2, meta = self.step(rows)
        return st2


K_ROT = 1.0  # rotation command is realised ~fully per step (measured)
K_POS = 0.0105  # metres per step per unit action (measured ~0.0083-0.011)


def _profile(n, ramp):
    """Trapezoidal weights (sum normalised to n) for n steps."""
    if n < 2 * ramp + 2 or ramp <= 0:
        return np.ones(n)
    w = np.ones(n)
    for i in range(ramp):
        w[i] = (i + 1) / (ramp + 1)
        w[n - 1 - i] = (i + 1) / (ramp + 1)
    return w * n / w.sum()


def move_fast(rb, target, grip=-1.0, tol=0.005, max_calls=5, max_chunk=40, vmax=1.0, yaw=0.0,
              settle_frac=0.92, rot_tol=0.06, ramp=3, stall=None):
    """Batched open-loop segments with re-measurement between calls.

    stall: if set (metres), stop when a correction call moves less than this.
    """
    target = np.asarray(target, float)
    R_target = down_R(yaw)
    st = rb.state() if rb.last_state is None else rb.last_state
    for _ in range(max_calls):
        if rb.ended:
            break
        err = target - st[:3]
        Rc = aa_to_R(st[3:6])
        rerr = R_to_aa(R_target @ Rc.T)
        if np.max(np.abs(err)) < tol and np.linalg.norm(rerr) < rot_tol:
            break
        n = int(np.ceil(np.max(np.abs(err)) / (K_POS * vmax)))
        n = max(2, min(max_chunk, n))
        w = _profile(n, ramp) if n > 8 else np.ones(n)
        a = err / (n * K_POS) * (settle_frac if n > 4 else 0.8)
        m = np.max(np.abs(a)) * w.max()
        if m > vmax:
            a = a / m * vmax
        rows = []
        for i in range(n):
            dr = np.clip(rerr / (ROT_SCALE * K_ROT * n), -0.3, 0.3)
            rows.append(list(a * w[i]) + list(dr) + [grip])
        prev = st[:3].copy()
        st, _ = rb.step(rows)
        if stall is not None and np.linalg.norm(st[:3] - prev) < stall:
            rb.log(f"move_fast: stalled at {np.round(st[:3],3)} (target {np.round(target,3)})")
            break
    return st

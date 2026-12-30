"""Motion primitives on top of arena_step (delta EEF control, 20 Hz)."""
import time
import numpy as np
from perception import Obs

R_DOWN = np.diag([1.0, -1.0, -1.0])  # gripper pointing down, yaw 0


def aa_to_R(aa):
    aa = np.asarray(aa, dtype=float)
    th = np.linalg.norm(aa)
    if th < 1e-9:
        return np.eye(3)
    k = aa / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def R_to_aa(R):
    c = (np.trace(R) - 1) / 2
    c = np.clip(c, -1, 1)
    th = np.arccos(c)
    if th < 1e-6:
        return np.zeros(3)
    if th > np.pi - 1e-4:
        # near pi: use eigenvector
        w, v = np.linalg.eigh((R + np.eye(3)) / 2)
        k = v[:, np.argmax(w)]
        return k * th
    k = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(th))
    return k * th


def Rz(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


class Robot:
    def __init__(self, ctx, log=print):
        self.ctx = ctx
        self.log = log
        self.obs = None
        self.steps = 0
        self.ended = False
        self.grip = -1.0
        self.last_reply_meta = None

    def observe(self):
        self.obs = Obs(self.ctx.call("arena_observe"))
        return self.obs

    @property
    def pos(self):
        return self.obs.state[:3]

    @property
    def R(self):
        return aa_to_R(self.obs.state[3:6])

    @property
    def finger(self):
        return float(self.obs.state[6] - self.obs.state[7])

    def remaining(self):
        lim = self.obs.limits or {}
        return lim.get("remaining_episode_steps", 10 ** 6)

    def step(self, rows):
        rows = [[float(np.clip(x, -1, 1)) for x in r] for r in rows]
        reply = self.ctx.call("arena_step", actions=rows)
        self.obs = Obs(reply)
        self.steps += len(rows)
        if self.obs.ended:
            self.ended = True
        return self.obs

    def action_toward(self, target, R_target=R_DOWN, gain=12.0, rgain=2.0, vmax=1.0):
        err = np.asarray(target) - self.pos
        dp = np.clip(err * gain, -vmax, vmax)
        Rerr = R_target @ self.R.T
        dr = np.clip(R_to_aa(Rerr) * rgain, -1, 1)
        return list(dp) + list(dr) + [self.grip]

    def move_to(self, target, R_target=R_DOWN, tol=0.004, max_steps=200, chunk=1,
                gain=12.0, vmax=1.0, rtol=0.03):
        target = np.asarray(target, dtype=float)
        n = 0
        while n < max_steps and not self.ended:
            err = target - self.pos
            rerr = np.linalg.norm(R_to_aa(R_target @ self.R.T))
            if np.linalg.norm(err) < tol and rerr < rtol:
                return True
            k = chunk if np.linalg.norm(err) > 0.05 else 1
            row = self.action_toward(target, R_target, gain=gain, vmax=vmax)
            self.step([row] * k)
            n += k
        return np.linalg.norm(target - self.pos) < tol * 3

    def plan_rows(self, target, R_target=R_DOWN, n=20, gain=8.0, vmax=1.0,
                  alpha=0.6, beta=0.0052):
        """Simulate first-order response to plan n rows of a P-law toward target."""
        p = self.pos.copy()
        v = np.zeros(3)
        Rerr0 = R_to_aa(R_target @ self.R.T)
        rows = []
        for i in range(n):
            err = np.asarray(target) - p
            a = np.clip(err * gain, -vmax, vmax)
            # rotation: spread correction over first steps
            dr = np.clip(Rerr0 * 2.0, -1, 1) if i < 3 else np.zeros(3)
            rows.append(list(a) + list(dr) + [self.grip])
            v = alpha * v + beta * a
            p = p + v
            if np.linalg.norm(np.asarray(target) - p) < 0.002 and np.linalg.norm(v) < 0.001:
                break
        return rows

    def goto(self, target, R_target=R_DOWN, tol=0.004, max_calls=6, n=25, vmax=1.0, rtol=0.04):
        """Chunked move: planned rows, then re-measure and correct."""
        target = np.asarray(target, dtype=float)
        for c in range(max_calls):
            if self.ended:
                return False
            err = np.linalg.norm(target - self.pos)
            rerr = np.linalg.norm(R_to_aa(R_target @ self.R.T))
            if err < tol and rerr < rtol:
                return True
            rows = self.plan_rows(target, R_target, n=n, vmax=vmax)
            # settle rows (zero motion) so the final measurement is at rest
            rows += [[0, 0, 0, 0, 0, 0, self.grip]] * 2
            self.step(rows)
        return np.linalg.norm(target - self.pos) < tol * 2

    def set_gripper(self, g, steps=12):
        self.grip = float(g)
        row = [0, 0, 0, 0, 0, 0, self.grip]
        # hold pose while actuating
        rows = []
        self.step([row] * steps)
        return self.finger

    def hold(self, steps=5):
        row = [0, 0, 0, 0, 0, 0, self.grip]
        return self.step([row] * steps)

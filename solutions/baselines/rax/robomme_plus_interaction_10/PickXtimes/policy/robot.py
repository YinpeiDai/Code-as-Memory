"""Closed-loop robot I/O on plus_* tools."""
import time
import numpy as np
from lib import parse, rotvec_to_R, R_to_rotvec

OPEN, CLOSE = -1.0, 1.0


def Rdown(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    return Rz @ np.diag([1.0, -1.0, -1.0])


def wrap_q(a):
    """wrap to (-pi/4, pi/4]"""
    return (a + np.pi / 4) % (np.pi / 2) - np.pi / 4


class EpisodeEnded(Exception):
    pass


class Robot:
    def __init__(self, ctx, log=print):
        self.ctx = ctx
        self.log = log
        self.meta = {}
        self.imgs = {}
        self.grip = OPEN
        self.steps_used = 0
        self.remaining = 10 ** 6
        self.ended = False
        self.t0 = time.time()
        self.t = 0
        self.hook = None
        self.state = np.zeros(8)

    # ------------------------------------------------------------ io
    def _upd(self, meta, imgs):
        if meta:
            self.meta = meta
            if 'state' in meta:
                self.state = np.array(meta['state'], float)
            lim = meta.get('episode_limits') or {}
            if 'remaining_episode_steps' in lim:
                self.remaining = lim['remaining_episode_steps']
            if meta.get('episode_ended'):
                self.ended = True
            if isinstance(meta.get('step_id'), int):
                self.t = meta['step_id']
        if imgs:
            self.imgs = imgs
            if self.hook is not None:
                try:
                    self.hook(meta, imgs)
                except Exception as e:
                    self.log('hook error', repr(e))

    def observe(self):
        m, im = parse(self.ctx.call('plus_observe'))
        self._upd(m, im)
        return m, im

    def step(self, rows):
        if self.ended:
            raise EpisodeEnded()
        rows = [[float(np.clip(x, -1, 1)) for x in r] for r in rows]
        m, im = parse(self.ctx.call('plus_step', actions=rows))
        self.steps_used += len(rows)
        self._upd(m, im)
        if self.ended:
            raise EpisodeEnded()
        return m

    # ------------------------------------------------------------ state
    @property
    def pos(self):
        return self.state[:3].copy()

    @property
    def R(self):
        return rotvec_to_R(self.state[3:6])

    @property
    def yaw(self):
        R = self.R
        return float(np.arctan2(R[1, 0], R[0, 0]))

    @property
    def fingers(self):
        return self.state[6:8].copy()

    # ------------------------------------------------------------ motion
    def action_to(self, target, yaw, grip, gain=1.6, vmax=1.0, ff=None):
        err = np.asarray(target, float) - self.pos
        a = err / 0.05 * gain
        if ff is not None:
            a = a + np.asarray(ff, float) / 0.05
        n = np.max(np.abs(a))
        if n > vmax:
            a = a / n * vmax
        Re = Rdown(yaw) @ self.R.T
        rv = R_to_rotvec(Re)
        r = np.clip(rv / 0.5 * gain, -1, 1)
        return [a[0], a[1], a[2], r[0], r[1], r[2], grip], err, rv

    def move_to(self, target, yaw=None, grip=None, tol=0.003, rtol=0.03, max_steps=60,
                vmax=1.0, chunk=1, stall_ok=False):
        """Closed loop to target. Returns (reached, err)."""
        if yaw is None:
            yaw = self.yaw
        if grip is None:
            grip = self.grip
        self.grip = grip
        hist = []
        n = 0
        err = np.zeros(3)
        while n < max_steps:
            row, err, rv = self.action_to(target, yaw, grip, vmax=vmax)
            if np.linalg.norm(err) < tol and np.linalg.norm(rv) < rtol:
                return True, err
            k = chunk if np.linalg.norm(err) > 0.03 else 1
            self.step([row] * k)
            n += k
            hist.append(self.pos)
            if stall_ok and len(hist) >= 4 and np.linalg.norm(hist[-1] - hist[-4]) < 0.0015:
                return False, err
        return False, err

    def hold(self, k, grip=None):
        if grip is not None:
            self.grip = grip
        for _ in range(k):
            row, _, _ = self.action_to(self.pos_hold, self._yaw_hold, self.grip, gain=1.0)
            self.step([row])

    def set_grip(self, grip, k=6):
        self.grip = grip
        p, y = self.pos, self.yaw
        for _ in range(k):
            row, _, _ = self.action_to(p, y, grip, gain=1.0)
            self.step([row])

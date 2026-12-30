"""Pose-servo motion helpers over arena_step."""
import json, time
import numpy as np

POS_SCALE = 0.05
ROT_SCALE = 0.5


def rotvec_to_mat(r):
    r = np.asarray(r, float); th = np.linalg.norm(r)
    if th < 1e-9:
        return np.eye(3)
    k = r / th; Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def mat_to_rotvec(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1); th = np.arccos(c)
    if th < 1e-6:
        return np.zeros(3)
    if th > np.pi - 1e-3:
        # near pi: axis from diagonal
        A = (R + np.eye(3)) / 2
        k = np.sqrt(np.clip(np.diag(A), 0, None))
        i = np.argmax(k)
        k = A[i] / max(k[i], 1e-9)
        k /= np.linalg.norm(k)
        return k * th
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(th))
    return w * th


def yaw_down(yaw):
    """Gripper pointing down (rotvec (pi,0,0) at yaw 0) rotated about world z by yaw."""
    Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    return Rz @ rotvec_to_mat([np.pi, 0, 0])


def parse(reply):
    for b in reply.get('content', []):
        if b.get('type') == 'text':
            try:
                return json.loads(b['text'])
            except Exception:
                pass
    return {}


class Robot:
    def __init__(self, ctx, log=print):
        self.ctx = ctx; self.log = log
        self.state = None; self.ended = False; self.remaining = None; self.last = None
        self.steps = 0

    def observe(self):
        r = self.ctx.call('arena_observe')
        m = parse(r); self._upd(m); self.last = (m, r)
        return m, r

    def _upd(self, m):
        if 'state' in m:
            self.state = np.array(m['state'], float)
        if m.get('episode_ended'):
            self.ended = True
        lim = m.get('episode_limits') or {}
        if 'remaining_episode_steps' in lim:
            self.remaining = lim['remaining_episode_steps']

    def step(self, rows):
        rows = [[float(np.clip(x, -1, 1)) for x in r] for r in rows]
        if self.ended:
            return (self.last or ({}, None))
        try:
            r = self.ctx.call('arena_step', actions=rows)
        except Exception as ex:
            if 'ended' in str(ex).lower():
                self.ended = True
                return (self.last or ({}, None))
            raise
        m = parse(r); self._upd(m); self.last = (m, r); self.steps += len(rows)
        return m, r

    @property
    def pos(self):
        return self.state[:3]

    @property
    def rot(self):
        return rotvec_to_mat(self.state[3:6])

    @property
    def fingers(self):
        return self.state[6:8]

    def servo(self, target, Rt, grip, tol=0.004, rtol=0.03, max_iter=4, vmax=1.0, rmax=1.0,
              settle=8, max_rows=100, alpha=0.27, ralpha=0.27,
              min_rows=6, corr_gain=0.7):
        """Move to target pos/orientation using open-loop segments planned from the
        measured pose, re-planned until converged. Returns True if converged."""
        target = np.asarray(target, float)
        for it in range(max_iter):
            if self.ended:
                return False
            if self.state is None:
                self.observe()
            e = target - self.pos
            er = mat_to_rotvec(Rt @ self.rot.T)
            if np.linalg.norm(e) < tol and np.linalg.norm(er) < rtol:
                return True
            n = int(np.ceil(max(np.max(np.abs(e)) / (vmax * alpha * POS_SCALE),
                                np.max(np.abs(er)) / (rmax * ralpha * ROT_SCALE), min_rows)))
            n = min(n, max_rows - settle)
            g = 1.0 if it == 0 else corr_gain
            a = g * e / n / POS_SCALE / alpha
            b = g * er / n / ROT_SCALE / ralpha
            rows = [list(a) + list(b) + [grip]] * n + [[0, 0, 0, 0, 0, 0, grip]] * settle
            self.step(rows)
        e = target - self.pos
        er = mat_to_rotvec(Rt @ self.rot.T)
        return bool(np.linalg.norm(e) < tol * 2 and np.linalg.norm(er) < rtol * 2)

    def hold(self, grip, n):
        rows = [[0, 0, 0, 0, 0, 0, grip]] * n
        return self.step(rows)

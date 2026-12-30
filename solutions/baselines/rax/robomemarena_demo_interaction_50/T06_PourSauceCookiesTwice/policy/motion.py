"""Motion primitives over the MCP robot tools."""
import time
import numpy as np
from geom import parse_reply, decode_images, rot_error

POS_SCALE = 0.05
ROT_SCALE = 0.5


class Robot:
    def __init__(self, ctx, log=print):
        self.ctx = ctx
        self.log = log
        self.meta = None
        self.imgs = None
        self.ended = False
        self.complete = False
        self.steps = 0
        self.remaining = None

    def _ingest(self, reply):
        meta, imgs = parse_reply(reply)
        self.meta, self.imgs = meta, imgs
        if meta.get('episode_ended'):
            self.ended = True
        tr = meta.get('transition') or {}
        if tr.get('episode_ended'):
            self.ended = True
        if meta.get('task_complete') or tr.get('task_complete'):
            self.complete = True
        for s in tr.get('steps', []) or []:
            if s.get('task_complete'):
                self.complete = True
            if s.get('episode_ended'):
                self.ended = True
        lim = meta.get('episode_limits') or {}
        if 'remaining_episode_steps' in lim:
            self.remaining = lim['remaining_episode_steps']
        elif 'steps_remaining' in tr:
            self.remaining = tr['steps_remaining']
        return meta

    def observe(self):
        return self._ingest(self.ctx.call('arena_observe'))

    def images(self):
        return decode_images(self.meta, self.imgs)

    @property
    def state(self):
        return np.array(self.meta['state'], dtype=float)

    def step(self, rows):
        if self.ended:
            return self.meta
        rows = [[float(np.clip(v, -1, 1)) for v in r] for r in rows]
        if self.remaining is not None:
            rows = rows[:max(0, self.remaining)]
        if not rows:
            self.ended = True
            return self.meta
        m = self._ingest(self.ctx.call('arena_step', actions=rows))
        self.steps += len(rows)
        return m

    def move_to(self, pos, rv=None, grip=-1.0, tol=0.004, rot_tol=0.03, max_calls=80,
                gain=1.0, rows_per_call=2, max_cmd=1.0):
        """Closed-loop P control of position (and optionally orientation)."""
        pos = np.asarray(pos, float)
        for i in range(max_calls):
            if self.ended:
                return False
            s = self.state
            e = pos - s[:3]
            er = rot_error(s[3:6], rv) if rv is not None else np.zeros(3)
            if np.linalg.norm(e) < tol and np.linalg.norm(er) < rot_tol:
                return True
            a = np.clip(e / POS_SCALE * gain, -max_cmd, max_cmd)
            ar = np.clip(er / ROT_SCALE * gain, -1, 1) if rv is not None else np.zeros(3)
            row = list(a) + list(ar) + [grip]
            self.step([row] * rows_per_call)
        s = self.state
        if max_calls > 3:
            self.log(f'move_to timeout target={np.round(pos,3)} at={np.round(s[:3],3)}')
        return False

    def hold(self, n, grip):
        rows = [[0, 0, 0, 0, 0, 0, grip]] * n
        while rows and not self.ended:
            self.step(rows[:50])
            rows = rows[50:]


def tilt_rv(theta_deg):
    """Gripper-down orientation tilted about world -y by theta (demo pour axis)."""
    from scipy.spatial.transform import Rotation as R
    rel = R.from_rotvec([0, -np.radians(theta_deg), 0])
    return (rel * R.from_rotvec([np.pi, 0, 0])).as_rotvec()


def tilt_of(rv):
    from scipy.spatial.transform import Rotation as R
    z = R.from_rotvec(rv).apply([0, 0, 1])
    return float(np.degrees(np.arccos(np.clip(-z[2], -1, 1))))

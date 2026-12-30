"""Motion helpers over the arena MCP tools."""
import json
import numpy as np
from scipy.spatial.transform import Rotation as R
from perception import parse_obs

POS_SCALE = 0.05
ROT_SCALE = 0.5
BASE = R.from_euler('x', np.pi)


def target_rot(yaw):
    return R.from_euler('z', yaw) * BASE


class Robot:
    def __init__(self, ctx, log=print):
        self.ctx = ctx
        self.log = log
        self.state = None
        self.ended = False
        self.remaining = None
        self.steps = 0
        self.success = False
        self.observe()

    def _update(self, meta):
        if 'state' in meta and meta['state'] is not None:
            self.state = np.array(meta['state'], float)
        self.ended = bool(meta.get('episode_ended', False))
        lim = meta.get('episode_limits') or {}
        self.remaining = lim.get('remaining_episode_steps', self.remaining)
        tr = meta.get('transition') or {}
        if meta.get('task_complete') or tr.get('task_complete'):
            self.success = True
        if tr.get('episode_ended'):
            self.ended = True
        self.meta = meta

    def observe(self):
        meta, imgs = parse_obs(self.ctx.call('arena_observe'))
        self._update(meta)
        self.imgs = imgs
        return meta, imgs

    def step(self, rows):
        rows = [[float(np.clip(x, -1, 1)) for x in r] for r in rows]
        reply = self.ctx.call('arena_step', actions=rows)
        meta = json.loads(reply['content'][0]['text'])
        self._update(meta)
        self.steps += len(rows)
        return meta

    @property
    def pos(self):
        return self.state[:3]

    @property
    def rot(self):
        return R.from_rotvec(self.state[3:6])

    @property
    def finger(self):
        return float(self.state[6] - self.state[7])  # opening width (m)

    def yaw(self):
        # yaw of gripper relative to BASE orientation
        rel = self.rot * BASE.inv()
        return rel.as_euler('xyz')[2]

    def move_to(self, xyz, yaw=0.0, grip=-1.0, tol=0.004, rot_tol=0.03, max_steps=120,
                vmax=0.6, gain=1.0, chunk=1):
        """Closed-loop move of the TCP to xyz with the given yaw. Returns True if reached."""
        xyz = np.asarray(xyz, float)
        Rt = target_rot(yaw)
        n = 0
        while n < max_steps and not self.ended and not self.success:
            err = xyz - self.pos
            rerr = (Rt * self.rot.inv()).as_rotvec()
            if np.linalg.norm(err) < tol and np.linalg.norm(rerr) < rot_tol:
                return True
            dp = np.clip(gain * err / POS_SCALE, -vmax, vmax)
            dr = np.clip(rerr / ROT_SCALE, -0.6, 0.6)
            self.step([list(dp) + list(dr) + [grip]])
            n += 1
        return False

    def set_opening(self, k_close_steps):
        """Fully open, then close for k steps and hold: width target ~ 0.08 - 0.01*k."""
        self.hold(10, -1.0)
        if k_close_steps > 0:
            self.hold(k_close_steps, 1.0)
        self.hold(4, 0.0)

    def hold(self, steps, grip):
        """Hold the current pose while commanding the gripper."""
        xyz = self.pos.copy(); Rt = self.rot
        for _ in range(steps):
            if self.ended or self.success:
                break
            err = xyz - self.pos
            rerr = (Rt * self.rot.inv()).as_rotvec()
            self.step([list(np.clip(err / POS_SCALE, -0.3, 0.3)) + list(np.clip(rerr / ROT_SCALE, -0.3, 0.3)) + [grip]])

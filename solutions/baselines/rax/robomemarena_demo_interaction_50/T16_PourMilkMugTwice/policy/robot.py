import json, time
import numpy as np
from scipy.spatial.transform import Rotation as Rot

LOG = print

class Robot:
    def __init__(self, ctx, log=print):
        self.ctx = ctx
        self.log = log
        self.state = None
        self.ended = False
        self.remaining = None
        self.last_reply = None
        self.grip = -1.0
        self.n_steps = 0
        self.complete = False

    def _upd(self, meta):
        self.state = np.array(meta["state"])
        tr = meta.get("transition") or {}
        if meta.get("episode_ended") or tr.get("episode_ended"):
            self.ended = True
        lim = meta.get("episode_limits") or {}
        if "remaining_episode_steps" in lim:
            self.remaining = lim["remaining_episode_steps"]
        elif "steps_remaining" in tr:
            self.remaining = tr["steps_remaining"]
        if meta.get("task_complete") or tr.get("task_complete"):
            if not self.complete:
                self.log("TASK COMPLETE flag seen")
            self.complete = True

    def observe(self):
        from perception import parse_obs
        r = self.ctx.call("arena_observe")
        o = parse_obs(r)
        self._upd(o["meta"])
        return o

    def step(self, rows):
        if self.ended:
            return None
        if self.remaining is not None:
            if self.remaining <= 0:
                self.ended = True
                return None
            rows = rows[:max(1, self.remaining)]
        rows = rows[:100]
        rows = [[float(np.clip(v, -1, 1)) for v in r] for r in rows]
        r = self.ctx.call("arena_step", actions=rows)
        meta = json.loads(r["content"][0]["text"])
        self.last_reply = r
        self._upd(meta)
        self.n_steps += len(rows)
        return meta

    @property
    def pos(self):
        return self.state[:3]

    @property
    def rot(self):
        return Rot.from_rotvec(self.state[3:6])

    @property
    def finger(self):
        return float(self.state[6] - self.state[7])

    def goto(self, pos, rot=None, grip=None, tol=0.005, rtol=0.03, max_steps=150, chunk=2,
             gain=1.0, max_v=1.0, max_w=1.0, settle=0):
        """Closed-loop move to world pos (and Rotation rot). Returns final position error."""
        if grip is not None:
            self.grip = grip
        pos = np.asarray(pos, float)
        steps = 0
        if self.state is None:
            self.step([[0, 0, 0, 0, 0, 0, self.grip]])
        while steps < max_steps and not self.ended:
            e = pos - self.pos
            a = np.zeros(7)
            a[:3] = np.clip(e / 0.05 * gain, -max_v, max_v)
            er = 0.0
            if rot is not None:
                rv = (rot * self.rot.inv()).as_rotvec()
                er = np.linalg.norm(rv)
                a[3:6] = np.clip(rv / 0.5 * gain, -max_w, max_w)
            a[6] = self.grip
            if np.linalg.norm(e) < tol and er < rtol:
                break
            self.step([list(a)] * chunk)
            steps += chunk
        if settle:
            self.hold(settle)
        return float(np.linalg.norm(pos - self.pos))

    def hold(self, n, grip=None):
        if grip is not None:
            self.grip = grip
        rows = [[0, 0, 0, 0, 0, 0, self.grip]] * n
        self.step(rows)

    def set_grip(self, g, n=10):
        self.grip = g
        self.hold(n)

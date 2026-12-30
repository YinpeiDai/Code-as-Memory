"""Chunked, model-predictive end-effector servoing over the arena MCP tools.

Each arena_step call costs seconds, so motions are planned as multi-row chunks
with a linear 2nd-order model of the OSC response (fitted on demos), then the
measured pose closes the loop at chunk boundaries.
"""
import json, time, base64, io, os
import numpy as np
from scipy.spatial.transform import Rotation as Rot

POS_SCALE = 0.05
ROT_SCALE = 0.5
HERE = os.path.dirname(os.path.abspath(__file__))


class EpisodeEnded(Exception):
    pass


class Robot:
    def __init__(self, ctx, log=print, deadline=None):
        self.ctx = ctx
        self.log = log
        self.meta = None
        self.steps = 0
        self.calls = 0
        self.grip = -1.0
        self.t0 = time.time()
        self.deadline = deadline
        self.task_complete = False
        self.last_content = None
        C = np.load(os.path.join(HERE, 'dyn_coefs.npy'))
        self.cp = C[:3, :4]
        self.cr = C[3:, :4]
        # model memory (per axis): last two velocities and last command
        self.v = np.zeros((2, 3)); self.w = np.zeros((2, 3))
        self.u_prev = np.zeros(3); self.r_prev = np.zeros(3)

    # ---- observation helpers
    def _parse(self, reply):
        txt = next(b['text'] for b in reply['content'] if b['type'] == 'text')
        m = json.loads(txt)
        self.meta = m
        self.last_content = reply['content']
        if m.get('task_complete') or m.get('transition', {}).get('task_complete'):
            self.task_complete = True
        return m

    def observe(self):
        return self._parse(self.ctx.call('arena_observe'))

    def images(self):
        from PIL import Image
        m = self.meta
        imgs = {}
        content = self.last_content
        for att in m.get('attachments', []):
            b = content[att['content_index']]
            if b.get('type') != 'image':
                continue
            arr = np.array(Image.open(io.BytesIO(base64.b64decode(b['data']))))
            imgs[(att['camera'], att['kind'])] = arr
        return imgs

    @property
    def state(self):
        return np.array(self.meta['state'], float)

    @property
    def pos(self):
        return self.state[:3]

    @property
    def rot(self):
        return Rot.from_rotvec(self.state[3:6])

    @property
    def fingers(self):
        s = self.state
        return s[6] - s[7]

    def ended(self):
        return bool(self.meta.get('episode_ended'))

    def remaining(self):
        return self.meta.get('episode_limits', {}).get('remaining_episode_steps', 9999)

    # ---- raw action
    def send(self, rows):
        if self.ended():
            raise EpisodeEnded('ended before send')
        if self.deadline is not None and time.time() > self.deadline:
            raise EpisodeEnded('wall deadline')
        rows = [[float(np.clip(v, -1, 1)) for v in r] for r in rows]
        rem = self.remaining()
        if rem <= 0:
            raise EpisodeEnded('no steps left')
        rows = rows[:rem]
        m = self._parse(self.ctx.call('arena_step', actions=rows))
        self.steps += len(rows)
        self.calls += 1
        if m.get('episode_ended'):
            raise EpisodeEnded('episode_ended flag')
        return m

    # ---- model
    def _model_step(self, u, r):
        nv = self.cp[:, 0] * self.v[0] + self.cp[:, 1] * self.v[1] + self.cp[:, 2] * u + self.cp[:, 3] * self.u_prev
        nw = self.cr[:, 0] * self.w[0] + self.cr[:, 1] * self.w[1] + self.cr[:, 2] * r + self.cr[:, 3] * self.r_prev
        self.v = np.stack([nv, self.v[0]]); self.w = np.stack([nw, self.w[0]])
        self.u_prev = u; self.r_prev = r
        return nv, nw

    def reset_model(self):
        self.v[:] = 0; self.w[:] = 0; self.u_prev[:] = 0; self.r_prev[:] = 0

    def plan(self, p_goal, R_goal, n, gain=0.8, rgain=0.8, vmax=1.0, rmax=1.0, tol=0.002, rtol=0.01):
        """Simulate virtual P-control on the model from the measured pose; return rows."""
        p = self.pos.copy(); R = self.rot
        rows = []
        saved = (self.v.copy(), self.w.copy(), self.u_prev.copy(), self.r_prev.copy())
        for i in range(n):
            e = np.asarray(p_goal) - p
            er = (R_goal * R.inv()).as_rotvec()
            a = e / POS_SCALE * gain
            m = np.abs(a).max()
            if m > vmax:
                a = a * vmax / m
            ar = er / ROT_SCALE * rgain
            mr = np.abs(ar).max()
            if mr > rmax:
                ar = ar * rmax / mr
            rows.append(list(a) + list(ar) + [self.grip])
            nv, nw = self._model_step(a * POS_SCALE, ar * ROT_SCALE)
            p = p + nv
            R = Rot.from_rotvec(nw) * R
            if np.linalg.norm(e) < tol and np.linalg.norm(er) < rtol and np.abs(nv).max() < 0.0005 and i >= 2:
                break
        return rows, p, R

    def move(self, p_goal, R_goal=None, tol=0.005, rtol=0.03, max_steps=150, chunk=40, fine_chunk=8,
             gain=0.8, vmax=1.0, label='', max_calls=12):
        if R_goal is None:
            R_goal = self.rot
        p_goal = np.asarray(p_goal, float)
        n_total = 0; calls = 0
        while n_total < max_steps and calls < max_calls:
            perr = np.linalg.norm(p_goal - self.pos)
            rerr = (R_goal * self.rot.inv()).magnitude()
            if perr < tol and rerr < rtol:
                break
            n = chunk if calls == 0 else fine_chunk
            n = min(n, max_steps - n_total)
            rows, pp, _ = self.plan(p_goal, R_goal, n, gain=gain, vmax=vmax, tol=tol * 0.4, rtol=rtol * 0.4)
            self.send(rows)
            n_total += len(rows); calls += 1
        perr = np.linalg.norm(p_goal - self.pos)
        rerr = (R_goal * self.rot.inv()).magnitude()
        self.log(f'[move {label}] n={n_total} calls={calls} perr={perr:.4f} rerr={rerr:.3f} pos={np.round(self.pos,3).tolist()} '
                 f'goal={np.round(p_goal,3).tolist()} steps={self.steps} t={time.time()-self.t0:.0f}s')
        return perr, rerr

    def follow(self, waypoints, R_goal, steps_per_wp=2, gain=1.0, label=''):
        """Open-loop track a list of positions using the model (one chunk)."""
        rows = []
        p = self.pos.copy(); R = self.rot
        for wp in waypoints:
            for _ in range(steps_per_wp):
                e = np.asarray(wp) - p
                a = np.clip(e / POS_SCALE * gain, -1, 1)
                er = (R_goal * R.inv()).as_rotvec()
                ar = np.clip(er / ROT_SCALE * 0.8, -1, 1)
                rows.append(list(a) + list(ar) + [self.grip])
                nv, nw = self._model_step(a * POS_SCALE, ar * ROT_SCALE)
                p = p + nv; R = Rot.from_rotvec(nw) * R
        self.send(rows)
        self.log(f'[follow {label}] n={len(rows)} pos={np.round(self.pos,3).tolist()} target_end={np.round(waypoints[-1],3).tolist()} steps={self.steps}')

    def hold(self, n, R_goal=None, p_goal=None, label='hold'):
        if R_goal is None:
            R_goal = self.rot
        if p_goal is None:
            p_goal = self.pos.copy()
        rows, _, _ = self.plan(p_goal, R_goal, n, tol=-1, rtol=-1)
        while len(rows) < n:
            rows.append([0, 0, 0, 0, 0, 0, self.grip])
        self.send(rows)

    def gripper(self, close, n=10, R_goal=None, p_goal=None):
        self.grip = 1.0 if close else -1.0
        if p_goal is None:
            p_goal = self.pos.copy()
        if R_goal is None:
            R_goal = self.rot
        rows, _, _ = self.plan(p_goal, R_goal, n, tol=-1, rtol=-1)
        self.send(rows)
        self.log(f'[gripper {"close" if close else "open"}] n={n} width={self.fingers:.4f} pos={np.round(self.pos,3).tolist()} steps={self.steps}')
        return self.fingers

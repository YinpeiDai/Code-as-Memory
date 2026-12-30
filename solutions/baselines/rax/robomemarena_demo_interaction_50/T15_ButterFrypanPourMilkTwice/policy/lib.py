import json, base64, io, time
import numpy as np
from scipy.spatial.transform import Rotation as R

LOG = []
def log(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)

class Robot:
    def __init__(self, ctx):
        self.ctx = ctx
        self.state = None
        self.ended = False
        self.complete = False
        self.remaining = None
        self.last = None
        self.grip = -1.0
        self.refresh()

    def _parse(self, r):
        meta = json.loads(r['content'][0]['text'])
        self.last = meta
        if 'state' in meta and meta['state'] is not None:
            self.state = np.array(meta['state'], float)
        if meta.get('episode_ended'):
            self.ended = True
        tr = meta.get('transition') or {}
        if meta.get('task_complete') or tr.get('task_complete'):
            self.complete = True
        if tr.get('episode_ended'):
            self.ended = True
        lim = meta.get('episode_limits') or {}
        if 'remaining_episode_steps' in lim:
            self.remaining = lim['remaining_episode_steps']
        return meta

    def refresh(self):
        r = self.ctx.call('arena_observe')
        return self._parse(r)

    def observe(self):
        """Return meta and images dict."""
        r = self.ctx.call('arena_observe')
        meta = self._parse(r)
        from PIL import Image
        imgs = [b for b in r['content'] if b.get('type') == 'image']
        names = ['agentview_rgb', 'wrist_rgb', 'agentview_depth', 'wrist_depth']
        out = {}
        for n, b in zip(names, imgs):
            out[n] = np.array(Image.open(io.BytesIO(base64.b64decode(b['data']))))
        return meta, out

    def step(self, rows):
        if self.ended:
            return None
        rows = [[float(np.clip(v, -1, 1)) for v in row] for row in rows]
        r = self.ctx.call('arena_step', actions=rows)
        return self._parse(r)

    @property
    def pos(self):
        return self.state[:3].copy()

    @property
    def rot(self):
        return R.from_rotvec(self.state[3:6])

    @property
    def finger(self):
        return float(self.state[6] - self.state[7])

    def servo(self, target_pos=None, target_rot=None, grip=None, n=1, kp=1.0, kr=1.0,
              vmax=1.0, wmax=1.0):
        """Compute and execute n rows of servoing toward target (recomputed from last state per call)."""
        if grip is not None:
            self.grip = grip
        rows = []
        p = self.pos
        rc = self.rot
        a = np.zeros(7)
        if target_pos is not None:
            d = (np.asarray(target_pos) - p) / 0.05 * kp
            nrm = np.linalg.norm(d)
            if nrm > vmax:
                d = d * vmax / nrm
            a[:3] = d
        if target_rot is not None:
            e = (target_rot * rc.inv()).as_rotvec() / 0.5 * kr
            nrm = np.linalg.norm(e)
            if nrm > wmax:
                e = e * wmax / nrm
            a[3:6] = e
        a[6] = self.grip
        return self.step([list(a)] * n)

    def move_to(self, target_pos, target_rot=None, grip=None, tol=0.005, rtol=0.03,
                max_steps=200, vmax=1.0, wmax=1.0, chunk=1, kp=1.0, kr=1.0):
        steps = 0
        while steps < max_steps and not self.ended:
            err = np.linalg.norm(np.asarray(target_pos) - self.pos) if target_pos is not None else 0
            rerr = (target_rot * self.rot.inv()).magnitude() if target_rot is not None else 0
            if err < tol and rerr < rtol:
                return True
            self.servo(target_pos, target_rot, grip, n=chunk, kp=kp, kr=kr, vmax=vmax, wmax=wmax)
            steps += chunk
        return False

    def hold(self, n, grip=None):
        if grip is not None:
            self.grip = grip
        p = self.pos; r = self.rot
        for _ in range(max(1, n // 10)):
            self.servo(p, r, n=min(10, n))

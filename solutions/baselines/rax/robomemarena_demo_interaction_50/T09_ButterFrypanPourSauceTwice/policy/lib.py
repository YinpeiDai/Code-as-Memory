"""Robot I/O, perception and motion helpers for T09 (butter, frypan, sauce x2, drainer)."""
import base64, io, json, time
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation as R

DOWN = R.from_rotvec([np.pi, 0, 0])
LOG = []


def log(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


class Obs:
    pass


def parse(reply):
    blocks = reply['content']
    meta = json.loads(blocks[0]['text'])
    o = Obs()
    o.meta = meta
    o.step_id = meta.get('step_id')
    o.state = np.array(meta['state']) if 'state' in meta else None
    o.ended = bool(meta.get('episode_ended', False))
    o.complete = bool(meta.get('task_complete', False)) or bool((meta.get('transition') or {}).get('task_complete', False))
    o.remaining = (meta.get('episode_limits') or {}).get('remaining_episode_steps')
    imgs = [b for b in blocks if b.get('type') == 'image']
    o.images = {}
    for att in meta.get('attachments', []):
        idx = att['content_index'] - 1
        if 0 <= idx < len(imgs):
            arr = np.array(Image.open(io.BytesIO(base64.b64decode(imgs[idx]['data']))))
            o.images[(att['camera'], att['kind'])] = arr
    o.K = {k: np.array(v['matrix']) for k, v in (meta.get('camera_intrinsics') or {}).items()}
    o.poses = meta.get('camera_poses') or {}
    return o


def observe(ctx):
    return parse(ctx.call('arena_observe'))


def backproject(o, cam, us, vs):
    """Pixels -> world points using depth (mm) and OpenGL camera pose."""
    d = o.images[(cam, 'depth')].astype(np.float64) * 0.001
    K = o.K[cam]
    us = np.asarray(us); vs = np.asarray(vs)
    z = d[vs.astype(int), us.astype(int)]
    x = (us - K[0, 2]) / K[0, 0] * z
    y = -(vs - K[1, 2]) / K[1, 1] * z
    pc = np.stack([x, y, -z], -1)
    p = o.poses[cam]
    q = p['quaternion_wxyz']
    rot = R.from_quat([q[1], q[2], q[3], q[0]])
    return rot.apply(pc) + np.array(p['position_m']), z


def cloud(o, cam='agentview'):
    d = o.images[(cam, 'depth')]
    H, W = d.shape
    vs, us = np.mgrid[0:H, 0:W]
    pts, z = backproject(o, cam, us.ravel(), vs.ravel())
    return pts.reshape(H, W, 3), (d > 0)


class Robot:
    def __init__(self, ctx):
        self.ctx = ctx
        self.o = None
        self.grip = -1.0
        self.steps = 0
        self.ended = False
        self.complete = False

    def observe(self):
        first = self.o is None
        self.o = observe(self.ctx)
        if first and self.o.state is not None:
            gap = self.o.state[6] - self.o.state[7]
            self.grip = 1.0 if gap < 0.07 else -1.0
        return self.o

    def step(self, rows):
        if self.ended:
            return self.o
        rows = [[float(np.clip(x, -1, 1)) for x in r] for r in rows]
        rem = self.o.remaining if self.o is not None and self.o.remaining is not None else None
        if rem is not None:
            rows = rows[:max(1, rem)]
        o = parse(self.ctx.call('arena_step', actions=rows))
        self.steps += len(rows)
        self.o = o
        if o.ended:
            self.ended = True
        if o.complete:
            self.complete = True
        return o

    @property
    def pos(self):
        return self.o.state[:3]

    @property
    def rot(self):
        return R.from_rotvec(self.o.state[3:6])

    @property
    def fingers(self):
        return self.o.state[6:8]

    def move_to(self, target, rot=None, grip=None, tol=0.006, rtol=0.03, max_steps=200, gain=1.0,
                chunk=3, vmax=1.0):
        """Closed-loop Cartesian move. rot: scipy Rotation target (None keeps DOWN)."""
        if grip is not None:
            self.grip = grip
        if rot is None:
            rot = DOWN
        target = np.asarray(target, float)
        used = 0
        if self.o is None:
            self.observe()
        while used < max_steps and not self.ended:
            err = target - self.pos
            rerr = (rot * self.rot.inv()).as_rotvec()
            if np.linalg.norm(err) < tol and np.linalg.norm(rerr) < rtol:
                return True
            a = np.clip(gain * err / 0.05, -vmax, vmax)
            ra = np.clip(gain * rerr / 0.5, -1, 1)
            row = list(a) + list(ra) + [self.grip]
            self.step([row] * chunk)
            used += chunk
        return False

    def hold(self, n, grip=None):
        if grip is not None:
            self.grip = grip
        rows = [[0, 0, 0, 0, 0, 0, self.grip]] * n
        return self.step(rows)

    def gripper(self, g, n=15):
        self.grip = g
        return self.hold(n)

"""Robot I/O for the plus_* MCP interface."""
import base64, io, json, math, time
import numpy as np
from PIL import Image

LOG = None


def log(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    if LOG:
        try:
            with open(LOG, 'a') as f:
                f.write(s + '\n')
        except Exception:
            pass


def rotvec_to_R(v):
    v = np.asarray(v, float); th = np.linalg.norm(v)
    if th < 1e-9:
        return np.eye(3)
    k = v / th; Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * Kx + (1 - math.cos(th)) * Kx @ Kx


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class Obs:
    def __init__(self, res):
        content = res.get('content', []) if isinstance(res, dict) else res
        self.meta = {}
        for c in content:
            if c.get('type') == 'text':
                try:
                    self.meta = json.loads(c['text']); break
                except Exception:
                    pass
        self.content = content
        self.state = self.meta.get('state')

    def image(self, cam, kind):
        for a in self.meta.get('attachments', []):
            if a.get('camera') == cam and a.get('kind') == kind:
                c = self.content[a['content_index']]
                data = base64.b64decode(c['data'])
                return np.asarray(Image.open(io.BytesIO(data)))
        return None

    def ended(self):
        m = self.meta
        if m.get('episode_ended'):
            return True
        tr = m.get('transition') or {}
        return any(s.get('episode_ended') for s in tr.get('steps', []))

    def remaining(self):
        return (self.meta.get('episode_limits') or {}).get('remaining_episode_steps')


class Robot:
    def __init__(self, ctx):
        self.ctx = ctx
        self.grip = -1.0
        self.obs = None
        self.ended = False
        self.task_complete = False
        self.steps = 0

    def observe(self):
        self.obs = Obs(self.ctx.call('plus_observe'))
        self._flags(self.obs)
        return self.obs

    def _flags(self, o):
        if o.ended():
            self.ended = True
        m = o.meta
        if m.get('task_complete') or (m.get('info') or {}).get('task_complete'):
            self.task_complete = True
        for s in (m.get('transition') or {}).get('steps', []):
            if s.get('task_complete'):
                self.task_complete = True
            if s.get('motion_error'):
                log('motion_error', s.get('motion_error'))

    def step(self, rows):
        if self.ended:
            return self.obs
        rows = [[float(np.clip(v, -1, 1)) for v in r] for r in rows]
        o = Obs(self.ctx.call('plus_step', actions=rows))
        self.steps += len(rows)
        if o.state is None:
            o2 = self.observe(); o.state = o2.state
        self.obs = o
        self._flags(o)
        return o

    @property
    def pos(self):
        return np.array(self.obs.state[:3], float)

    @property
    def yaw(self):
        R = rotvec_to_R(self.obs.state[3:6])
        return math.atan2(R[1, 0], R[0, 0])

    @property
    def fingers(self):
        return float(self.obs.state[6]) + float(self.obs.state[7])

    def tilt_fix(self):
        """rotation delta (world) to bring tool z-axis back to pointing down."""
        R = rotvec_to_R(self.obs.state[3:6])
        z = R[:, 2]; target = np.array([0, 0, -1.0])
        ax = np.cross(z, target); s = np.linalg.norm(ax); c = float(z @ target)
        if s < 1e-6:
            return np.zeros(3)
        return ax / s * math.atan2(s, c)

    def move_to(self, target, yaw=None, tol=0.004, ytol=0.03, vmax=0.6, max_steps=80, chunk=4):
        target = np.asarray(target, float)
        for it in range(0, max_steps, chunk):
            if self.ended:
                return False
            rows = []
            e = target - self.pos
            dist = np.linalg.norm(e)
            yerr = 0.0 if yaw is None else wrap(yaw - self.yaw)
            if dist < tol and abs(yerr) < ytol:
                return True
            n = chunk if dist > 0.03 else 2
            for k in range(n):
                v = e / 0.05
                sp = np.linalg.norm(v)
                lim = vmax if dist > 0.02 else min(vmax, 0.25)
                if sp > lim:
                    v = v * lim / sp
                tf = self.tilt_fix() / 0.5 * 0.5
                rz = float(np.clip(yerr / 0.5 * 0.8, -0.5, 0.5))
                rows.append([v[0], v[1], v[2], tf[0], tf[1], rz, self.grip])
                # only first row uses fresh error; remaining rows assume partial progress
                e = e - v * 0.05 * 0.7
                yerr = yerr - rz * 0.5 * 0.7
            self.step(rows)
        e = np.linalg.norm(target - self.pos)
        log(f'move_to timeout err {e:.4f}')
        return e < 0.01

    def set_grip(self, g, n=8):
        self.grip = g
        rows = [[0, 0, 0, 0, 0, 0, g]] * n
        return self.step(rows)


def pick(r, xy, yaw, grasp_z=0.063, hover=0.20, lift=0.20):
    """Returns True if the gripper holds something after lifting."""
    r.set_grip(-1.0, 4)
    cy = r.yaw
    # choose yaw equivalent (mod 90deg) closest to current
    k = round((cy - yaw) / (math.pi / 2)); yaw_t = yaw + k * math.pi / 2
    r.move_to([xy[0], xy[1], hover], yaw_t, vmax=0.6, max_steps=80)
    r.move_to([xy[0], xy[1], hover], yaw_t, tol=0.003, vmax=0.2, max_steps=24)
    r.move_to([xy[0], xy[1], grasp_z + 0.04], yaw_t, vmax=0.4, max_steps=40)
    r.move_to([xy[0], xy[1], grasp_z], yaw_t, tol=0.003, vmax=0.15, max_steps=40)
    r.set_grip(1.0, 12)
    f = r.fingers
    log(f'after close pos {np.round(r.pos,4).tolist()} fingers {f:.4f}')
    r.move_to([xy[0], xy[1], lift], None, vmax=0.4, max_steps=60)
    f2 = r.fingers
    log(f'after lift pos {np.round(r.pos,4).tolist()} fingers {f2:.4f}')
    return 0.01 < f2 < 0.075


def place(r, xy, z=0.075, hover=0.20):
    r.move_to([xy[0], xy[1], hover], None, vmax=0.4, max_steps=40)
    r.move_to([xy[0], xy[1], z], None, tol=0.004, vmax=0.25, max_steps=50)
    r.set_grip(-1.0, 8)
    r.move_to([xy[0], xy[1], hover], None, vmax=0.4, max_steps=40)

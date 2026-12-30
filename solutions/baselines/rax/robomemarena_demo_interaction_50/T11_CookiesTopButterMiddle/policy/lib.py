"""Motion + perception helpers for T11 (cookies->top drawer, butter->middle drawer)."""
import base64, io, json, time
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation as Rot

R_DOWN = np.diag([1.0, -1.0, -1.0])
RX90 = Rot.from_euler('x', 90, degrees=True).as_matrix()
R_HORIZ = RX90 @ R_DOWN            # approach axis +y (toward cabinet front), fingers close vertically

LOG = []
def log(*a):
    s = ' '.join(str(x) for x in a)
    LOG.append(s)
    print(s, flush=True)


class Obs:
    def __init__(self, reply):
        blocks = reply['content']
        self.meta = json.loads(blocks[0]['text'])
        m = self.meta
        self.state = np.array(m['state'], float)
        self.pos = self.state[:3]
        self.rot = Rot.from_rotvec(self.state[3:6]).as_matrix()
        self.fingers = self.state[6:8]
        self.ended = bool(m.get('episode_ended', False))
        self.remaining = m.get('episode_limits', {}).get('remaining_episode_steps')
        self.task_complete = m.get('task_complete')
        self._blocks = blocks
        self.images = {}
        self.depth = {}
        for att in m.get('attachments', []):
            b = blocks[att['content_index']]
            if b.get('type') != 'image':
                continue
            raw = base64.b64decode(b['data'])
            im = Image.open(io.BytesIO(raw))
            if att['kind'] == 'rgb':
                self.images[att['camera']] = np.array(im.convert('RGB'))
            elif att['kind'] == 'depth':
                self.depth[att['camera']] = np.array(im).astype(np.float64) * m['depth'][att['camera']].get('meters_per_unit', 0.001)

    def K(self, cam):
        return np.array(self.meta['camera_intrinsics'][cam]['matrix'], float)

    def E(self, cam):
        """world -> OpenCV camera extrinsic (3x4)."""
        p = self.meta['camera_poses'][cam]
        w, x, y, z = p['quaternion_wxyz']
        Rgl = Rot.from_quat([x, y, z, w]).as_matrix()
        Rcv = Rgl @ np.diag([1.0, -1.0, -1.0])
        t = np.array(p['position_m'], float)
        return np.concatenate([Rcv.T, (-Rcv.T @ t)[:, None]], 1)

    def points(self, cam='agentview'):
        d = self.depth[cam]
        K = self.K(cam); E = self.E(cam)
        H, W = d.shape
        u, v = np.meshgrid(np.arange(W), np.arange(H))
        x = (u - K[0, 2]) / K[0, 0] * d
        y = (v - K[1, 2]) / K[1, 1] * d
        c = np.stack([x, y, d], -1)
        P = (c - E[:, 3]) @ E[:, :3]
        P[d <= 0] = np.nan
        return P


def observe(ctx):
    return Obs(ctx.call('arena_observe'))


class Robot:
    def __init__(self, ctx):
        self.ctx = ctx
        self.obs = observe(ctx)
        self.grip = -1.0
        self.steps = 0
        self.ended = self.obs.ended

    def step(self, rows):
        if self.ended:
            return self.obs
        r = self.ctx.call('arena_step', actions=[list(map(float, a)) for a in rows])
        self.obs = Obs(r)
        self.steps += len(rows)
        if self.obs.ended:
            self.ended = True
            log('EPISODE ENDED at robot step', self.steps, 'task_complete', self.obs.task_complete)
        return self.obs

    @property
    def pos(self):
        return self.obs.pos

    @property
    def rot(self):
        return self.obs.rot

    def move_to(self, target, R=None, grip=None, tol=0.004, rtol=0.03, max_steps=200,
                vmax=1.0, chunk=4, gain=4.0, rgain=1.5):
        """Closed-loop move of the TCP to target position (and orientation R)."""
        target = np.asarray(target, float)
        if grip is not None:
            self.grip = grip
        if R is None:
            R = self.rot
        used = 0
        while used < max_steps and not self.ended:
            err = target - self.pos
            rerr = Rot.from_matrix(R @ self.rot.T).as_rotvec()
            if np.linalg.norm(err) < tol and np.linalg.norm(rerr) < rtol:
                return True
            a = np.clip(err / 0.05 * gain, -vmax, vmax)
            # scale direction-preserving
            n = np.max(np.abs(err / 0.05 * gain))
            if n > vmax:
                a = err / 0.05 * gain / n * vmax
            ra = np.clip(rerr / 0.5 * rgain, -1, 1)
            dist = np.linalg.norm(err)
            k = chunk if dist > 0.03 or np.linalg.norm(rerr) > 0.2 else 1
            k = min(k, max_steps - used)
            row = list(a) + list(ra) + [self.grip]
            self.step([row] * k)
            used += k
        ok = np.linalg.norm(target - self.pos) < tol * 2
        if not ok:
            log('move_to: not converged', np.round(target, 3), 'at', np.round(self.pos, 3))
        return ok

    def set_grip(self, g, n=12):
        self.grip = g
        rerr = np.zeros(3)
        self.step([[0, 0, 0, 0, 0, 0, g]] * n)

    def grip_adaptive(self, g, nmin, nmax, tol=0.0004, chunk=2):
        """Command gripper g; after nmin steps keep stepping (chunk at a time) until the finger
        width changes < tol over a chunk or nmax steps are used. Returns steps used."""
        self.grip = g
        row = [0, 0, 0, 0, 0, 0, g]
        nmin = max(1, min(nmin, nmax))
        self.step([row] * nmin)
        used = nmin
        w = float(self.obs.fingers[0] - self.obs.fingers[1])
        while used < nmax and not self.ended:
            k = min(chunk, nmax - used)
            self.step([row] * k)
            used += k
            w2 = float(self.obs.fingers[0] - self.obs.fingers[1])
            if abs(w2 - w) < tol:
                break
            w = w2
        return used

    def hold(self, n, R=None):
        rows = []
        for _ in range(n):
            rows.append([0, 0, 0, 0, 0, 0, self.grip])
        self.step(rows)

"""Thin robot wrapper over the plus_* MCP tools (state: pos, axis-angle, fingers)."""
import base64, io, json, math, os, time
import numpy as np
from PIL import Image

POS_SCALE = 0.05
ROT_SCALE = 0.5
OPEN, CLOSE = -1.0, 1.0
LOG_PATH = '/workspace/output/vu2_log.txt'


def log(*a):
    s = time.strftime('%H:%M:%S ') + ' '.join(str(x) for x in a)
    try:
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
        with open(LOG_PATH, 'a') as f:
            f.write(s + '\n')
    except Exception:
        pass
    print(s, flush=True)


def rotvec_to_R(rv):
    rv = np.asarray(rv, float)
    th = np.linalg.norm(rv)
    if th < 1e-12:
        return np.eye(3)
    k = rv / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * Kx + (1 - math.cos(th)) * Kx @ Kx


def R_to_rotvec(R):
    c = (np.trace(R) - 1) / 2
    c = min(1.0, max(-1.0, c))
    th = math.acos(c)
    if th < 1e-9:
        return np.zeros(3)
    if th > math.pi - 1e-4:
        # near pi: axis from diagonal
        A = (R + np.eye(3)) / 2
        k = np.sqrt(np.maximum(np.diag(A), 0))
        i = int(np.argmax(k))
        k[i] = k[i]
        for j in range(3):
            if j != i:
                k[j] = A[i, j] / k[i] * (1 if True else 1)
        k = k / np.linalg.norm(k)
        return k * th
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * math.sin(th))
    return w * th


def Rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


RX_PI = np.diag([1.0, -1.0, -1.0])


def down_R(yaw):
    return Rz(yaw) @ RX_PI


def yaw_of(R):
    # R = Rz(yaw) Rx(pi): first column = (cos, sin, 0)
    return math.atan2(R[1, 0], R[0, 0])


def quat2R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def backproject(depth_m, K, pose):
    H, W = depth_m.shape
    v, u = np.mgrid[0:H, 0:W]
    K = np.asarray(K, float)
    x = (u + 0.5 - K[0, 2]) / K[0, 0]
    y = (v + 0.5 - K[1, 2]) / K[1, 1]
    pc = np.stack([x * depth_m, -y * depth_m, -depth_m], -1)  # OpenGL camera
    R = quat2R(pose['quaternion_wxyz'])
    t = np.asarray(pose['position_m'], float)
    return pc @ R.T + t


def decode_png(b64):
    return np.array(Image.open(io.BytesIO(base64.b64decode(b64))))


class EpisodeOver(Exception):
    pass


class Obs:
    def __init__(self, reply):
        content = reply.get('content', []) if isinstance(reply, dict) else []
        self.meta = {}
        for b in content:
            if b.get('type') == 'text':
                try:
                    self.meta = json.loads(b['text'])
                    break
                except Exception:
                    continue
        if not self.meta and isinstance(reply, dict) and reply.get('structuredContent'):
            self.meta = reply['structuredContent']
        m = self.meta
        self.state = np.asarray(m.get('state', [np.nan] * 8), float)
        self.step_id = m.get('step_id')
        self.ended = bool(m.get('episode_ended', False))
        lim = m.get('episode_limits') or {}
        self.remaining = lim.get('remaining_episode_steps')
        self.imgs = {}
        for att in m.get('attachments', []) or []:
            try:
                blk = content[att['content_index']]
                arr = decode_png(blk['data'])
                key = att['camera'] + '_' + att['kind']
                if att['kind'] == 'depth':
                    arr = arr.astype(float) * float((m.get('depth', {}).get(att['camera'], {}) or {}).get('meters_per_unit', 0.001))
                elif arr.ndim == 3:
                    arr = arr[..., :3]
                self.imgs[key] = arr
            except Exception as e:
                log('attachment decode failed', att, e)
        self.K = m.get('camera_intrinsics', {})
        self.poses = m.get('camera_poses', {})

    @property
    def pos(self):
        return self.state[:3]

    @property
    def R(self):
        return rotvec_to_R(self.state[3:6])

    @property
    def fingers(self):
        return self.state[6:8]

    def points(self, cam):
        d = self.imgs.get(cam + '_depth')
        if d is None:
            return None
        return backproject(d, self.K[cam]['matrix'], self.poses[cam])


class Robot:
    def __init__(self, ctx):
        self.ctx = ctx
        self.grip = OPEN
        self.obs = None
        self.steps = 0

    def observe(self):
        self.obs = Obs(self.ctx.call('plus_observe'))
        return self.obs

    def step(self, rows):
        if self.obs is not None and self.obs.ended:
            raise EpisodeOver()
        rows = [[float(max(-1.0, min(1.0, x))) for x in r] for r in rows]
        out = None
        for i in range(0, len(rows), 100):
            out = Obs(self.ctx.call('plus_step', actions=rows[i:i + 100]))
            self.steps += len(rows[i:i + 100])
            self.obs = out
            if out.ended:
                raise EpisodeOver()
        return out

    def rot_err(self, yaw):
        if yaw is None:
            return np.zeros(3)
        return R_to_rotvec(down_R(yaw) @ self.obs.R.T)

    def move_to(self, p, yaw=None, grip=None, tol=0.003, rtol=0.02, vmax=1.0, max_iter=30, settle=0):
        if grip is not None:
            self.grip = grip
        p = np.asarray(p, float)
        if self.obs is None:
            self.observe()
        for it in range(max_iter):
            dp = p - self.obs.pos
            dr = self.rot_err(yaw)
            dist, ang = np.linalg.norm(dp), np.linalg.norm(dr)
            if dist < tol and ang < rtol:
                break
            n = int(math.ceil(max(dist / (POS_SCALE * vmax), ang / (ROT_SCALE * 0.6), 1)))
            n = min(n, 8)
            # converge: last rows small; command per-row delta = remaining/n
            row = list(dp / n / POS_SCALE) + list(dr / n / ROT_SCALE) + [self.grip]
            if dist < 0.02 and ang < 0.1:
                row[:6] = [x * 1.0 for x in row[:6]]
            self.step([row] * n)
        if settle:
            self.hold(settle)
        return np.linalg.norm(p - self.obs.pos)

    def hold(self, n, grip=None):
        if grip is not None:
            self.grip = grip
        return self.step([[0, 0, 0, 0, 0, 0, self.grip]] * n)

"""Robot I/O for the plus_* MCP tools (formats verified live 2026-12-29)."""
import base64, io, json, math, time
import numpy as np
from PIL import Image

POS_SCALE = 0.05
ROT_SCALE = 0.5


class EpisodeEnded(Exception):
    pass


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def rotvec_to_R(v):
    v = np.asarray(v, float); th = np.linalg.norm(v)
    if th < 1e-9:
        return np.eye(3)
    k = v / th; Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * Kx + (1 - math.cos(th)) * Kx @ Kx


def quat_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def world_points(depth_m, pose, K):
    """Back-project an HxW metric depth image (OpenGL camera convention) to world points."""
    K = np.asarray(K, float)
    h, w = depth_m.shape
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    x = (u - K[0, 2]) / K[0, 0] * depth_m; y = (v - K[1, 2]) / K[1, 1] * depth_m
    pc = np.stack([x, -y, -depth_m], -1)
    R = quat_R(pose['quaternion_wxyz']); t = np.asarray(pose['position_m'], float)
    return pc @ R.T + t


def project_world(p, pose, K):
    """World point -> pixel (u, v) for an OpenGL-convention camera pose."""
    K = np.asarray(K, float)
    R = quat_R(pose['quaternion_wxyz']); t = np.asarray(pose['position_m'], float)
    pc = R.T @ (np.asarray(p, float) - t)
    x, y, z = pc[0], -pc[1], -pc[2]
    return np.array([K[0, 0] * x / z + K[0, 2], K[1, 1] * y / z + K[1, 2]])


class Obs:
    def __init__(self, result):
        content = result['content'] if isinstance(result, dict) else result
        self.meta = {}
        for b in content:
            if b.get('type') == 'text':
                try:
                    self.meta = json.loads(b['text']); break
                except Exception:
                    pass
        m = self.meta
        self.state = np.array(m.get('state', [np.nan] * 8), float)
        self.step_id = m.get('step_id')
        self.ended = bool(m.get('episode_ended', False))
        self.limits = m.get('episode_limits', {}) or {}
        self.instruction = m.get('instruction', '')
        self.poses = m.get('camera_poses', {}) or {}
        self.K = {k: np.asarray(v['matrix'], float) for k, v in (m.get('camera_intrinsics', {}) or {}).items()}
        self.rgb = {}; self.depth = {}
        for a in m.get('attachments', []) or []:
            idx = a.get('content_index')
            if idx is None or idx >= len(content):
                continue
            b = content[idx]
            if b.get('type') != 'image':
                continue
            try:
                im = Image.open(io.BytesIO(base64.b64decode(b['data'])))
            except Exception:
                continue
            if a.get('kind') == 'rgb':
                self.rgb[a['camera']] = np.array(im.convert('RGB'))
            elif a.get('kind') == 'depth':
                d = np.array(im).astype(np.float32)
                mpu = ((m.get('depth') or {}).get(a['camera']) or {}).get('meters_per_unit', 0.001)
                self.depth[a['camera']] = d * mpu

    @property
    def pos(self):
        return self.state[:3].copy()

    @property
    def R(self):
        return rotvec_to_R(self.state[3:6])

    @property
    def yaw(self):
        R = self.R
        return math.atan2(R[1, 0], R[0, 0])

    @property
    def fingers(self):
        return float(self.state[6] + self.state[7])

    def points(self, cam):
        return world_points(self.depth[cam], self.poses[cam], self.K[cam])


class Robot:
    def __init__(self, ctx, log=print):
        self.ctx = ctx; self.log = log
        self.obs = None
        self.grip = -1.0
        self.steps = 0
        self.ended = False

    def observe(self):
        self.obs = Obs(self.ctx.call('plus_observe'))
        self.ended = self.ended or self.obs.ended
        return self.obs

    def step(self, rows):
        if self.ended:
            raise EpisodeEnded()
        rows = [[float(np.clip(x, -1, 1)) for x in r] for r in rows]
        try:
            r = self.ctx.call('plus_step', actions=rows)
        except RuntimeError as e:
            msg = str(e).lower()
            self.log(f'[robot] step failed: {e}')
            if 'ended' in msg or 'no interactive' in msg or 'limit' in msg or 'no active' in msg:
                self.ended = True
                raise EpisodeEnded()
            raise
        self.steps += len(rows)
        self.obs = Obs(r)
        if self.obs.ended:
            self.ended = True
            raise EpisodeEnded()
        return self.obs

    def remaining(self):
        return (self.obs.limits or {}).get('remaining_episode_steps') if self.obs else None

    def hold(self, n, grip=None):
        if grip is not None:
            self.grip = grip
        while n > 0:
            k = min(n, 50)
            self.step([[0, 0, 0, 0, 0, 0, self.grip]] * k)
            n -= k

    def move_to(self, target, yaw=None, vmax=0.02, wmax=0.15, tol=0.003, yaw_tol=0.02,
                max_steps=150, chunk=4):
        target = np.asarray(target, float).copy()
        target[2] = max(target[2], 0.005)
        used = 0
        if self.obs is None:
            self.observe()
        while used < max_steps:
            o = self.obs
            err = target - o.pos
            dist = float(np.linalg.norm(err))
            yerr = 0.0 if yaw is None else wrap(yaw - o.yaw)
            if dist < tol and abs(yerr) < yaw_tol:
                return True
            n = max(1, int(math.ceil(dist / vmax)), int(math.ceil(abs(yerr) / wmax)))
            k = min(chunk, n)
            d = err / n; dyaw = yerr / n
            row = [d[0] / POS_SCALE, d[1] / POS_SCALE, d[2] / POS_SCALE, 0, 0, dyaw / ROT_SCALE, self.grip]
            self.step([row] * k)
            used += k
        self.log(f'[robot] move_to {np.round(target, 3).tolist()} not reached: at {np.round(self.obs.pos, 3).tolist()}')
        return False


def fit_circle(xy):
    """Algebraic (Kasa) circle fit -> centre, radius."""
    x, y = xy[:, 0], xy[:, 1]
    A = np.stack([x, y, np.ones_like(x)], 1); b = x * x + y * y
    s, *_ = np.linalg.lstsq(A, b, rcond=None)
    c = np.array([s[0] / 2, s[1] / 2]); r = math.sqrt(max(s[2] + c @ c, 0))
    return c, r

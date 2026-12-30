"""Robot I/O: observation decoding and closed-loop pose servo."""
import base64, io, json, time
import numpy as np
from PIL import Image
from perception import extrinsic_from_pose

POS_SCALE = 0.05      # m per unit action
ROT_SCALE = 0.5       # rad per unit action
RESPONSE = 0.25       # measured fraction of commanded delta achieved per step (demo fit)
LOG = []


def log(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


class EpisodeEnded(Exception):
    pass


def parse(reply):
    blocks = reply['content']
    meta = json.loads(blocks[0]['text'])
    obs = {'meta': meta, 'state': np.array(meta.get('state', [np.nan] * 8), float)}
    att = meta.get('attachments') or []
    imgs = {}
    for a in att:
        idx = a['content_index']
        if idx < len(blocks) and blocks[idx].get('type') == 'image':
            imgs[(a['camera'], a['kind'])] = np.array(Image.open(io.BytesIO(base64.b64decode(blocks[idx]['data']))))
    obs['imgs'] = imgs
    cams = {}
    for cam in ('agentview', 'wrist'):
        try:
            K = np.array(meta['camera_intrinsics'][cam]['matrix'], float)
            p = meta['camera_poses'][cam]
            E = extrinsic_from_pose(p['position_m'], p['quaternion_wxyz'])
            cams[cam] = (K, E)
        except Exception:
            pass
    obs['cams'] = cams
    obs['ended'] = bool(meta.get('episode_ended', False))
    obs['complete'] = bool(meta.get('task_complete', False)) or bool((meta.get('transition') or {}).get('task_complete', False))
    lim = meta.get('episode_limits') or {}
    obs['remaining'] = lim.get('remaining_episode_steps')
    return obs


def axisangle_to_R(v):
    v = np.asarray(v, float)
    th = np.linalg.norm(v)
    if th < 1e-9:
        return np.eye(3)
    k = v / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def R_to_axisangle(R):
    c = (np.trace(R) - 1) / 2
    c = np.clip(c, -1, 1)
    th = np.arccos(c)
    if th < 1e-6:
        return np.zeros(3)
    if th > np.pi - 1e-3:
        # near pi: use eigenvector
        w, V = np.linalg.eigh((R + R.T) / 2)
        k = V[:, np.argmax(w)]
        return k * th
    k = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(th))
    return k * th


def R_target(yaw=0.0):
    """Gripper pointing down (axis-angle (pi,0,0)) rotated by yaw about world z."""
    cz, sz = np.cos(yaw), np.sin(yaw)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ axisangle_to_R([np.pi, 0, 0])


class Robot:
    def __init__(self, ctx):
        self.ctx = ctx
        self.obs = None
        self.steps = 0
        self.grip = -1.0

    def observe(self):
        self.obs = parse(self.ctx.call('arena_observe'))
        return self.obs

    def step(self, rows):
        rows = [[float(np.clip(x, -1, 1)) for x in r] for r in rows]
        rem = self.obs['remaining'] if self.obs else None
        if rem is not None and rem <= 0:
            raise EpisodeEnded('no steps left')
        if rem is not None:
            rows = rows[:max(1, rem)]
        self.obs = parse(self.ctx.call('arena_step', actions=rows))
        self.steps += len(rows)
        if self.obs['ended']:
            raise EpisodeEnded('episode ended')
        return self.obs

    @property
    def pos(self):
        return self.obs['state'][:3]

    @property
    def fingers(self):
        return self.obs['state'][6:8]

    def rot_err(self, yaw=0.0):
        Rc = axisangle_to_R(self.obs['state'][3:6])
        return R_to_axisangle(R_target(yaw) @ Rc.T)

    def move_to(self, target, tol=0.004, max_steps=200, chunk=4, gain=0.7, vmax=1.0, yaw=0.0, grip=None):
        """Closed-loop servo to target xyz with gripper held. Returns (ok, err_norm, steps)."""
        if grip is not None:
            self.grip = grip
        target = np.asarray(target, float)
        used = 0
        hist = []
        while used < max_steps:
            err = target - self.pos
            en = float(np.linalg.norm(err))
            rerr = self.rot_err(yaw)
            if en < tol and np.linalg.norm(rerr) < 0.03:
                return True, en, used
            # per-step action that would close `gain` of error in this chunk
            a = err * gain / (RESPONSE * POS_SCALE * chunk)
            n = np.max(np.abs(a))
            if n > vmax:
                a = a / n * vmax
            r = np.clip(rerr * gain / (RESPONSE * ROT_SCALE * chunk), -0.5, 0.5)
            k = chunk if en > 0.03 else max(2, chunk // 2)
            self.step([list(a) + list(r) + [self.grip]] * k)
            used += k
            hist.append(en)
            if len(hist) > 8 and hist[-8] - en < 0.001:
                log(f'  move_to stall en={en:.4f}')
                return False, en, used
        return False, float(np.linalg.norm(target - self.pos)), used

    def hold(self, n, grip=None, yaw=0.0):
        if grip is not None:
            self.grip = grip
        r = self.rot_err(yaw)
        rr = list(np.clip(r * 0.5 / (RESPONSE * ROT_SCALE), -0.3, 0.3))
        return self.step([[0, 0, 0] + rr + [self.grip]] * n)

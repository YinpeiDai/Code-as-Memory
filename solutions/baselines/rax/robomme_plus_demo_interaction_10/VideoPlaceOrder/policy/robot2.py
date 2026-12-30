"""Robot I/O for the plus_* MCP tools (format observed live 2026-12-29)."""
import base64
import io
import json
import time

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

POS_SCALE = 0.05
ROT_SCALE = 0.5
GL2CV = np.diag([1.0, -1.0, -1.0])


def rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def wrap(a):
    return float((a + np.pi) % (2 * np.pi) - np.pi)


def yaw_of(R):
    return float(np.arctan2(R[1, 0], R[0, 0]))


def rot_error_vec(R_des, R):
    return Rotation.from_matrix(R_des @ R.T).as_rotvec()


class Cam:
    def __init__(self, K, pos, quat_wxyz):
        self.K = np.asarray(K, float)
        w, x, y, z = quat_wxyz
        Rgl = Rotation.from_quat([x, y, z, w]).as_matrix()
        self.Rcw = Rgl @ GL2CV          # cam(OpenCV)->world
        self.C = np.asarray(pos, float)

    def ray(self, u, v):
        d = self.Rcw @ (np.linalg.inv(self.K) @ np.array([u, v, 1.0]))
        return d

    def to_plane(self, u, v, z):
        d = self.ray(u, v)
        if abs(d[2]) < 1e-9:
            return None
        s = (z - self.C[2]) / d[2]
        if s <= 0:
            return None
        return self.C + s * d

    def from_depth(self, u, v, depth_m):
        pc = depth_m * (np.linalg.inv(self.K) @ np.array([u, v, 1.0]))
        return self.C + self.Rcw @ pc

    def project(self, X):
        pc = self.Rcw.T @ (np.asarray(X, float) - self.C)
        if pc[2] <= 1e-6:
            return None
        p = self.K @ pc
        return p[:2] / p[2]


class Obs:
    def __init__(self, result):
        content = result.get('content', [])
        self.meta = {}
        for b in content:
            if b.get('type') == 'text':
                try:
                    self.meta = json.loads(b['text'])
                    break
                except Exception:
                    continue
        m = self.meta
        self.state = np.asarray(m.get('state', []), float) if m.get('state') is not None else None
        self.step_id = m.get('step_id')
        self.ended = bool(m.get('episode_ended', False))
        self.limits = m.get('episode_limits', {})
        self.rgb, self.depth = {}, {}
        for a in m.get('attachments', []):
            idx = a.get('content_index')
            if idx is None or idx >= len(content):
                continue
            blk = content[idx]
            if blk.get('type') != 'image':
                continue
            try:
                im = Image.open(io.BytesIO(base64.b64decode(blk['data'])))
            except Exception:
                continue
            if a.get('kind') == 'rgb':
                self.rgb[a.get('camera')] = np.array(im.convert('RGB'))
            elif a.get('kind') == 'depth':
                self.depth[a.get('camera')] = np.array(im).astype(np.float32) * float(
                    m.get('depth', {}).get(a.get('camera'), {}).get('meters_per_unit', 0.001))
        self.cams = {}
        intr = m.get('camera_intrinsics', {})
        for c, p in (m.get('camera_poses') or {}).items():
            try:
                self.cams[c] = Cam(intr[c]['matrix'], p['position_m'], p['quaternion_wxyz'])
            except Exception:
                pass

    @property
    def pos(self):
        return self.state[:3].copy()

    @property
    def R(self):
        return Rotation.from_rotvec(self.state[3:6]).as_matrix()

    @property
    def fingers(self):
        return float(self.state[6] + self.state[7]) if self.state is not None and len(self.state) >= 8 else None


class Robot:
    def __init__(self, ctx, log=print):
        self.ctx = ctx
        self.log = log
        self.obs = None
        self.steps = 0
        self.grip = -1.0
        self.ended = False

    def observe(self):
        self.obs = Obs(self.ctx.call('plus_observe'))
        if self.obs.fingers is not None and self.steps == 0:
            self.grip = 1.0 if self.obs.fingers < 0.07 else -1.0
        self.ended = self.ended or self.obs.ended
        return self.obs

    def step(self, rows):
        if self.ended:
            return self.obs
        rows = [[float(np.clip(x, -1, 1)) for x in r] for r in rows]
        res = self.ctx.call('plus_step', actions=rows)
        o = Obs(res)
        self.steps += len(rows)
        if o.state is None or len(o.state) < 8:
            o = Obs(self.ctx.call('plus_observe'))
        self.obs = o
        self.ended = self.ended or o.ended
        return o

    def remaining(self):
        try:
            return int(self.obs.limits.get('remaining_episode_steps'))
        except Exception:
            return None

    # ---------------- motion
    def move_to(self, pos, yaw=None, grip=None, tol=0.003, yaw_tol=0.03, max_steps=150, chunk=4,
                vmax=0.4, wmax=0.4, gain=1.0):
        grip = self.grip if grip is None else grip
        self.grip = grip
        pos = np.asarray(pos, float)
        used = 0
        best = 1e9
        stall = 0
        while used < max_steps and not self.ended:
            o = self.obs
            p, R = o.pos, o.R
            e = pos - p
            cy = yaw_of(R)
            ty = cy if yaw is None else yaw
            w = rot_error_vec(rz(ty) @ rx(np.pi), R)
            dist = float(np.linalg.norm(e))
            if dist < tol and abs(wrap(ty - cy)) < yaw_tol and np.linalg.norm(w) < 0.05:
                return True, dist
            kp = int(np.ceil(np.max(np.abs(e)) / (vmax * POS_SCALE))) if dist > 0 else 1
            kr = int(np.ceil(np.max(np.abs(w)) / (wmax * ROT_SCALE))) if np.linalg.norm(w) > 0 else 1
            kn = max(1, kp, kr)
            a_pos = gain * e / (kn * POS_SCALE)
            a_rot = w / (kn * ROT_SCALE)
            k = int(min(chunk, kn, max_steps - used))
            row = list(a_pos) + list(a_rot) + [grip]
            self.step([row] * k)
            used += k
            if dist < best - 0.0005:
                best = dist
                stall = 0
            else:
                stall += 1
            if stall > 12:
                self.log('move_to stall dist %.4f' % dist)
                return False, dist
        return False, float(np.linalg.norm(pos - self.obs.pos))

    def hold(self, n, grip=None):
        grip = self.grip if grip is None else grip
        self.grip = grip
        return self.step([[0, 0, 0, 0, 0, 0, grip]] * n)

"""Robot I/O, geometry and motion helpers for MoveCube."""
import base64, io, json, math, os, time
import numpy as np
from PIL import Image

POS_SCALE = 0.05
ROT_SCALE = 0.5


# ---------------- rotations ----------------
def rotvec_to_mat(r):
    r = np.asarray(r, float); th = np.linalg.norm(r)
    if th < 1e-12:
        return np.eye(3)
    k = r / th; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def mat_to_rotvec(R):
    R = np.asarray(R, float)
    c = (np.trace(R) - 1) / 2; c = min(1.0, max(-1.0, c)); th = math.acos(c)
    if th < 1e-9:
        return np.zeros(3)
    if th > math.pi - 1e-4:
        # near 180 deg: use symmetric part
        M = (R + np.eye(3)) / 2
        k = np.sqrt(np.clip(np.diag(M), 0, None))
        i = int(np.argmax(k))
        k = M[:, i] / math.sqrt(max(M[i, i], 1e-12))
        return k * th
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * math.sin(th))
    return w * th


def quat_wxyz_to_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def Rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def Rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def Ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def down_R(yaw):
    """Gripper pointing down with yaw (same convention as the expert rpy (pi,0,yaw))."""
    return Rz(yaw) @ Rx(math.pi)


def yaw_of(R):
    """Yaw of a (roughly) downward gripper: rpy = (pi, 0, yaw)."""
    M = R @ Rx(math.pi).T
    return math.atan2(M[1, 0], M[0, 0])


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


# ---------------- observation ----------------
class Obs:
    def __init__(self, reply):
        self.raw = reply
        meta = json.loads(next(b['text'] for b in reply['content'] if b['type'] == 'text'))
        self.meta = meta
        imgs = [b for b in reply['content'] if b['type'] == 'image']
        self.state = np.array(meta['state'], float)
        self.pos = self.state[:3]
        self.R = rotvec_to_mat(self.state[3:6])
        self.grip = self.state[6:8]
        self.step_id = meta.get('step_id')
        tr = meta.get('transition') or {}
        self.ended = bool(meta.get('episode_ended') or tr.get('episode_ended'))
        lim = meta.get('episode_limits') or {}
        self.remaining = lim.get('remaining_episode_steps', tr.get('steps_remaining'))
        self.rgb, self.depth = {}, {}
        for att in meta.get('attachments', []):
            ci = att['content_index']
            blk = reply['content'][ci]
            im = Image.open(io.BytesIO(base64.b64decode(blk['data'])))
            if att['kind'] == 'rgb':
                self.rgb[att['camera']] = np.array(im.convert('RGB'))
            elif att['kind'] == 'depth':
                self.depth[att['camera']] = np.array(im).astype(np.float32) * 0.001
        self.K = {c: np.array(v['matrix'], float) for c, v in meta.get('camera_intrinsics', {}).items()}
        self.cam = {}
        for c, v in meta.get('camera_poses', {}).items():
            self.cam[c] = (np.array(v['position_m'], float), quat_wxyz_to_mat(v['quaternion_wxyz']))

    def backproject(self, cam, us, vs, ds=None):
        """Pixels -> world points (OpenGL camera convention, depth = distance along view axis)."""
        us = np.asarray(us, float); vs = np.asarray(vs, float)
        if ds is None:
            D = self.depth[cam]
            ds = D[np.clip(vs.astype(int), 0, D.shape[0] - 1), np.clip(us.astype(int), 0, D.shape[1] - 1)]
        K = self.K[cam]; pos, R = self.cam[cam]
        x = (us - K[0, 2]) / K[0, 0] * ds
        y = -(vs - K[1, 2]) / K[1, 1] * ds
        z = -ds
        P = np.stack([x, y, z], -1)
        return P @ R.T + pos

    def cloud(self, cam):
        D = self.depth[cam]; H, W = D.shape
        vv, uu = np.mgrid[0:H, 0:W]
        P = self.backproject(cam, uu.ravel() + 0.0, vv.ravel() + 0.0, D.ravel())
        return P.reshape(H, W, 3)

    def project(self, cam, P):
        P = np.atleast_2d(P); K = self.K[cam]; pos, R = self.cam[cam]
        Pc = (P - pos) @ R
        d = -Pc[:, 2]
        u = K[0, 0] * Pc[:, 0] / d + K[0, 2]
        v = -K[1, 1] * Pc[:, 1] / d + K[1, 2]
        return u, v, d


# ---------------- robot ----------------
class MotionError(RuntimeError):
    pass


class ResetDetected(RuntimeError):
    pass


HOME = np.array([-0.06, 0.0, 0.521])


class TiltError(RuntimeError):
    pass


class Robot:
    def __init__(self, ctx, log=print):
        self.motion_errors = 0
        self.tilt_limit = 25.0
        self.ctx = ctx
        self.log = log
        self.obs = None
        self.gripper_cmd = -1.0
        self.steps = 0
        self.resets = 0

    def observe(self):
        self.obs = Obs(self.ctx.call('plus_observe'))
        return self.obs

    def step(self, rows):
        if self.ended:
            return self.obs
        rows = [[float(max(-1, min(1, x))) for x in r] for r in rows]
        prev = self.obs
        self.obs = Obs(self.ctx.call('plus_step', actions=rows))
        self.steps += len(rows)
        tr = self.obs.meta.get('transition') or {}
        errs = [s.get('motion_error') for s in tr.get('steps', []) if s.get('motion_error')]
        if prev is not None and np.linalg.norm(self.obs.pos - HOME) < 0.025 and np.linalg.norm(prev.pos - HOME) > 0.08 \
                and np.linalg.norm(self.obs.pos - prev.pos) > 0.03 * len(rows) + 0.03:
            self.resets += 1
            self.gripper_cmd = -1.0
            self.log(f'SCENE RESET detected at step {self.obs.step_id} (#{self.resets}), remaining {self.obs.remaining}')
            raise ResetDetected(self.obs.step_id)
        if errs:
            self.motion_errors += 1
            self.log(f'MOTION ERROR at step {self.obs.step_id}: {errs[0]} (remaining {self.obs.remaining})')
            raise MotionError(errs[0])
        if self.tilt() > self.tilt_limit:
            self.log(f'TILT {self.tilt():.1f} deg at step {self.obs.step_id} pos {np.round(self.obs.pos, 3)}')
            raise TiltError(self.tilt())
        return self.obs

    def tilt(self):
        return float(np.degrees(np.arccos(np.clip(-self.obs.R[2, 2], -1, 1))))

    @property
    def ended(self):
        return self.obs is not None and (self.obs.ended or (self.obs.remaining is not None and self.obs.remaining <= 0))

    def delta_row(self, pos, R, grip, cur_pos=None, cur_R=None, vmax=1.0, wmax=1.0):
        cur_pos = self.obs.pos if cur_pos is None else cur_pos
        cur_R = self.obs.R if cur_R is None else cur_R
        dp = (np.asarray(pos) - cur_pos) / POS_SCALE
        n = np.linalg.norm(dp)
        if n > vmax:
            dp *= vmax / n
        dr = mat_to_rotvec(R @ cur_R.T) / ROT_SCALE
        n = np.linalg.norm(dr)
        if n > wmax:
            dr *= wmax / n
        return list(dp) + list(dr) + [grip]

    def move_to(self, pos, R=None, grip=None, speed=0.01, tol=0.004, rtol=0.03, max_steps=200, chunk=5, settle=True):
        """Closed-loop straight-line move. speed in m/step. Returns final pose error."""
        if self.obs is None:
            self.observe()
        R = self.obs.R if R is None else R
        grip = self.gripper_cmd if grip is None else grip
        self.gripper_cmd = grip
        pos = np.asarray(pos, float)
        used = 0
        while used < max_steps and not self.ended:
            e = pos - self.obs.pos
            er = np.linalg.norm(mat_to_rotvec(R @ self.obs.R.T))
            if np.linalg.norm(e) < tol and er < rtol:
                break
            # plan a chunk of intermediate targets along the line (predicted)
            rows = []
            p = self.obs.pos.copy(); Rc = self.obs.R.copy()
            n = min(chunk, max_steps - used)
            for _ in range(n):
                d = pos - p; L = np.linalg.norm(d)
                pn = pos if L <= speed else p + d / L * speed
                rv = mat_to_rotvec(R @ Rc.T); th = np.linalg.norm(rv)
                wstep = 0.08
                Rn = R if th <= wstep else rotvec_to_mat(rv / th * wstep) @ Rc
                rows.append(self.delta_row(pn, Rn, grip, p, Rc))
                p, Rc = pn, Rn
                if np.linalg.norm(pos - p) < 1e-6 and np.linalg.norm(mat_to_rotvec(R @ Rc.T)) < 1e-6:
                    break
            self.step(rows)
            used += len(rows)
        return np.linalg.norm(pos - self.obs.pos)

    def hold(self, n, grip=None):
        grip = self.gripper_cmd if grip is None else grip
        self.gripper_cmd = grip
        out = None
        while n > 0 and not self.ended:
            k = min(n, 50)
            rows = [self.delta_row(self.obs.pos, self.obs.R, grip) for _ in range(k)]
            # zero motion rows keep pose
            rows = [[0, 0, 0, 0, 0, 0, grip] for _ in range(k)]
            out = self.step(rows)
            n -= k
        return out


class H5Obs(Obs):
    """Offline observation from the expert h5 (for perception development)."""
    def __init__(self, grp_t, K_front, K_wrist):
        o = grp_t['obs']
        self.raw = None; self.meta = {}
        st = o['eef_state_raw']
        self.pos = np.array(st['pose'][()], float)
        self.R = quat_wxyz_to_mat(st['quat'][()])
        self.grip = np.array(o['gripper_state'][()], float)
        self.state = np.concatenate([self.pos, mat_to_rotvec(self.R), self.grip])
        self.step_id = None; self.ended = False; self.remaining = None
        self.rgb = {'front': o['front_rgb'][()], 'wrist': o['wrist_rgb'][()]}
        self.depth = {'front': o['front_depth'][()][..., 0].astype(np.float32) * 0.001,
                      'wrist': o['wrist_depth'][()][..., 0].astype(np.float32) * 0.001}
        self.K = {'front': np.array(K_front, float), 'wrist': np.array(K_wrist, float)}
        self.cam = {}
        for c in ('front', 'wrist'):
            E = o[f'{c}_camera_extrinsic'][()]
            Rwc = E[:, :3]; t = E[:, 3]
            C = -Rwc.T @ t
            self.cam[c] = (C, Rwc.T @ np.diag([1, -1, -1]))


class FrameObs(Obs):
    """Observation built from a conditioning-video manifest frame (files on disk)."""
    def __init__(self, frame, mdir):
        self.raw = None; self.meta = frame
        self.state = np.array(frame['state'], float)
        self.pos = self.state[:3]; self.R = rotvec_to_mat(self.state[3:6]); self.grip = self.state[6:8]
        self.step_id = None; self.ended = False; self.remaining = None
        self.rgb, self.depth = {}, {}
        for fi in frame.get('files', []):
            p = os.path.join(mdir, os.path.basename(fi['path']))
            if not os.path.exists(p):
                p = os.path.join('/workspace', fi['path'])
            im = Image.open(p)
            if fi['kind'] == 'rgb':
                self.rgb[fi['camera']] = np.array(im.convert('RGB'))
            elif fi['kind'] == 'depth':
                self.depth[fi['camera']] = np.array(im).astype(np.float32) * 0.001
        self.K = {c: np.array(v['matrix'], float) for c, v in frame.get('camera_intrinsics', {}).items()}
        self.cam = {}
        for c, v in frame.get('camera_poses', {}).items():
            self.cam[c] = (np.array(v['position_m'], float), quat_wxyz_to_mat(v['quaternion_wxyz']))

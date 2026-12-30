"""VideoUnmask controller (env 2: 'permanence' variant, multi-group instructions).

Strategy (learned offline from 3 expert demonstrations; no live episode was available):
  1. Read the conditioning video (images in the first reply, paths in its metadata, or
     the run's saved frames on disk). Cubes are revealed one at a time and each is covered
     by a container dropped straight onto it. Track red/green/blue cubes in the wrist video
     (fixed pose, sees everything) and the front video (pillars may occlude).
  2. Parse the instruction into ordered colour groups ("the one hiding the X cube" /
     "all containers hiding X cubes").
  3. For each target (groups in order, nearest-first inside a group): hover above the cube
     position, localise the container top face with depth (plus_pixel_to_position grid) or
     RGB fallback, align yaw (mod 90 deg), descend to z 0.062, close, lift. Put non-final
     containers back down and release; keep the final one lifted.
"""
import glob
import json
import os
import re
import time
import traceback

import numpy as np

import mcpio
import fk as FK
import perception as P
import percep2 as Q

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = '/workspace/output'
POS_SCALE = 0.05
ROT_SCALE = 0.5
OPEN, CLOSE = -1.0, 1.0
HOVER_Z = 0.20
GRASP_Z = 0.062
LIFT_Z = 0.19
PLACE_Z = 0.069
DEPTH_OFFSET = np.array([-0.0061, -0.0002])   # expert grasp - depth top-face centroid (world)
RGB_OFFSET = np.array([-0.0094, -0.0016])     # expert grasp - rgb estimate (world)
HOME_XY = np.array([-0.0605, 0.0])
RUN_GLOB = '/workspace/runtime/autonomous_controller/runs/*'

TOOLS = {'observe': 'plus_observe', 'step': 'plus_step', 'status': 'plus_status',
         'p2p': 'plus_pixel_to_position'}
ALT_TOOLS = {'observe': 'robomme_observe', 'step': 'robomme_step', 'status': 'robomme_status',
             'p2p': 'robomme_pixel_to_position'}

_LOG = None
T0 = time.time()


def log(*a):
    global _LOG
    msg = ' '.join(str(x) for x in a)
    try:
        print(msg, flush=True)
    except Exception:
        pass
    try:
        if _LOG is None:
            os.makedirs(OUT, exist_ok=True)
            _LOG = open(os.path.join(OUT, 'controller_log.txt'), 'a')
        _LOG.write(f'{time.time() - T0:8.2f} {msg}\n')
        _LOG.flush()
    except Exception:
        pass


def save_img(name, img):
    try:
        from PIL import Image
        os.makedirs(os.path.join(OUT, 'img'), exist_ok=True)
        Image.fromarray(np.asarray(img).astype(np.uint8)).save(os.path.join(OUT, 'img', name))
    except Exception:
        pass


def short(obj, n=3000):
    try:
        s = json.dumps(obj, default=str)
    except Exception:
        s = str(obj)
    return s[:n]


# ---------------- image classification ----------------
_BG = None


def bg():
    global _BG
    if _BG is None:
        try:
            _BG = np.load(os.path.join(HERE, 'front_bg.npy')).astype(int)
        except Exception:
            _BG = False
    return _BG


TRANSFORMS = {
    'id': lambda a: a,
    'rot180': lambda a: a[::-1, ::-1],
    'flipud': lambda a: a[::-1],
    'fliplr': lambda a: a[:, ::-1],
    'rot90': lambda a: np.rot90(a, 1),
    'rot270': lambda a: np.rot90(a, 3),
    'transpose': lambda a: np.transpose(a, (1, 0, 2)),
    'antitranspose': lambda a: np.rot90(a, 2).transpose(1, 0, 2),
}
FRONT_TF = None
WRIST_TF = None


def to256(img):
    if img.shape[:2] == (256, 256):
        return img
    try:
        from PIL import Image
        return np.array(Image.fromarray(img.astype(np.uint8)).resize((256, 256), Image.BILINEAR))
    except Exception:
        return img


def _front_score(img):
    b = bg()
    if b is False:
        return 99.0
    return float(np.abs(img.astype(int) - b).mean())


def _wrist_score(img):
    g = P.gripper_mask()
    im = img.astype(int)
    lowsat = (im.max(-1) - im.min(-1)) < 30
    return float(lowsat[g].mean())


def _woodish(img):
    im = img.astype(int)
    return float(((im[..., 0] > im[..., 1]) & (im[..., 1] > im[..., 2]) & (im[..., 0] - im[..., 2] > 40)).mean())


def classify(img, kind, hint=None):
    """Return (class, image in demo orientation). class in front / wrist / other / unknown."""
    global FRONT_TF, WRIST_TF
    if kind != 'rgb' or img is None or img.ndim != 3 or img.shape[2] != 3:
        return 'other', img
    img = to256(img)
    if img.shape[:2] != (256, 256):
        return 'unknown', img
    if _woodish(img) < 0.25:
        return 'unknown', img
    if WRIST_TF is not None:
        t = TRANSFORMS[WRIST_TF](img)
        if _wrist_score(t) > 0.2:
            return 'wrist', np.ascontiguousarray(t)
    else:
        scores = sorted(((_wrist_score(TRANSFORMS[n](img)), n) for n in TRANSFORMS), reverse=True)
        if scores[0][0] > 0.25:
            name = scores[0][1]
            if scores[0][0] - scores[1][0] > 0.15 or name == 'id':
                if scores[0][0] > 0.5:
                    WRIST_TF = name
                    log('wrist image transform', name, [(round(x, 2), n) for x, n in scores[:3]])
            return 'wrist', np.ascontiguousarray(TRANSFORMS[name](img))
    if hint == 'wrist':
        return 'wrist', img
    # front
    if FRONT_TF is None:
        best = min((_front_score(TRANSFORMS[n](img)), n) for n in TRANSFORMS)
        if best[0] < 20:
            FRONT_TF = best[1]
            log('front image transform', FRONT_TF, 'score %.1f' % best[0])
        tf = best[1] if best[0] < 20 else 'id'
    else:
        tf = FRONT_TF
    return 'front', np.ascontiguousarray(TRANSFORMS[tf](img))


# ---------------- rotations ----------------
def rotvec_from_R(Rm):
    c = (np.trace(Rm) - 1) / 2
    c = min(1.0, max(-1.0, c))
    ang = np.arccos(c)
    if ang < 1e-6:
        return np.zeros(3)
    if np.pi - ang < 1e-3:
        ax = np.sqrt(np.maximum((np.diag(Rm) + 1) / 2, 0))
        i = int(np.argmax(ax))
        if ax[i] > 0:
            for j in range(3):
                if j != i:
                    ax[j] = np.copysign(ax[j], Rm[i, j] + Rm[j, i])
        return ax / (np.linalg.norm(ax) or 1) * ang
    w = np.array([Rm[2, 1] - Rm[1, 2], Rm[0, 2] - Rm[2, 0], Rm[1, 0] - Rm[0, 1]]) / (2 * np.sin(ang))
    return w * ang


def Rz(y):
    c, s = np.cos(y), np.sin(y)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


RX_PI = np.array([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]])


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class EpisodeOver(Exception):
    pass


# ---------------- robot interface ----------------
class Robot:
    def __init__(self, ctx):
        self.ctx = ctx
        self.meta = {}
        self.front = None
        self.wrist = None
        self.spec = None
        self.fspec = None
        self.jspec = None
        self.joint_ok = True
        self.est_pos = mcpio.HOME_POS.copy()
        self.est_yaw = 0.0
        self.grip = OPEN
        self.ended = False
        self.success = None
        self.nsteps = 0
        self.step_id = None
        self.readback_ok = True
        self.last_reply_images = []
        self.texts = []
        self.depth_ok = None      # None = untested, True/False after validation
        self.p2p_swap = False
        self.p2p_fail = 0
        self.p2p_calls = 0

    def call(self, key, **kw):
        name = TOOLS[key]
        try:
            return self.ctx.call(name, **kw)
        except RuntimeError as ex:
            msg = str(ex).lower()
            if key in ALT_TOOLS and ('unknown tool' in msg or 'not found' in msg or 'no such tool' in msg
                                     or 'tool not' in msg or 'unknown' in msg and 'tool' in msg):
                log('tool', name, 'unavailable; trying', ALT_TOOLS[key], '|', str(ex)[:200])
                TOOLS[key] = ALT_TOOLS[key]
                return self.ctx.call(TOOLS[key], **kw)
            raise

    # ---------------- observation ----------------
    def _ingest(self, reply):
        meta, texts, images = mcpio.split_reply(reply)
        self.meta = meta
        self.texts = texts
        decoded = []
        for im in images:
            arr, kind = mcpio.decode_image(im['data'])
            cls, arr2 = classify(arr, kind)
            decoded.append((arr2, kind, cls))
        self.last_reply_images = decoded
        fr = [a for a, k, c in decoded if c == 'front']
        wr = [a for a, k, c in decoded if c == 'wrist']
        if fr:
            self.front = fr[-1]
        if wr:
            self.wrist = wr[-1]
        sid = mcpio.find_number(meta, ('step_id', 'observation_step_id', 'obs_step_id', 'observation_id'))
        if sid is not None:
            self.step_id = sid
        e = mcpio.find_flag(meta, ('episode_ended',))
        if e:
            self.ended = True
        s = mcpio.find_flag(meta, ('task_complete', 'task_success'))
        if s is not None:
            self.success = s
        return meta, decoded

    def observe(self):
        r = self.call('observe')
        return self._ingest(r)

    def setup_pose(self):
        self.spec = mcpio.locate_pose(self.meta)
        self.fspec = mcpio.locate_fingers(self.meta)
        self.jspec = mcpio.locate_joints(self.meta)
        log('pose spec', self.spec, 'finger spec', self.fspec, 'joint spec', self.jspec)
        try:
            if self.spec is not None and self.spec.orient is not None:
                _, R = mcpio.read_pose(self.meta, self.spec)
                err = np.linalg.norm(rotvec_from_R(R @ RX_PI.T))
                log('home orientation error (tcp spec) %.3f' % err)
                if err > 0.15:
                    log('orientation readback rejected')
                    self.spec.orient = None
            if self.jspec is not None:
                jp = self.joint_pose()
                err = np.linalg.norm(rotvec_from_R(jp[1] @ RX_PI.T))
                perr = np.linalg.norm(jp[0] - mcpio.HOME_POS)
                log('home FK error rot %.3f pos %.4f' % (err, perr))
                if err > 0.15 or perr > 0.03:
                    self.jspec = None
        except Exception as ex:
            log('orientation validation error', ex)

    def joint_pose(self):
        if self.jspec is None or not self.joint_ok:
            return None
        try:
            q = mcpio.read_joints(self.meta, self.jspec)
            return FK.fk(q)
        except Exception as ex:
            log('joint read failed', ex)
            return None

    def pose(self):
        if self.spec is not None and self.readback_ok:
            try:
                pos, R = mcpio.read_pose(self.meta, self.spec)
                if R is None:
                    jp = self.joint_pose()
                    if jp is not None:
                        R = jp[1]
                if np.all(np.isfinite(pos)) and np.abs(pos).max() < 2:
                    yaw = float(np.arctan2(R[1, 0], R[0, 0])) if R is not None else self.est_yaw
                    return pos, yaw, R
            except Exception as ex:
                log('pose read failed', ex)
        jp = self.joint_pose()
        if jp is not None:
            p, R = jp
            return p, float(np.arctan2(R[1, 0], R[0, 0])), R
        return self.est_pos.copy(), self.est_yaw, None

    def pose_R(self):
        pos, yaw, R = self.pose()
        return pos, yaw, (R if R is not None else Rz(yaw) @ RX_PI)

    def fingers(self):
        if self.fspec is None:
            return None
        try:
            return mcpio.read_fingers(self.meta, self.fspec)
        except Exception:
            return None

    # ---------------- action ----------------
    def step(self, rows):
        if self.ended:
            raise EpisodeOver()
        rows = [[float(np.clip(x, -1, 1)) for x in r] for r in rows]
        r = self.call('step', actions=rows)
        self.nsteps += len(rows)
        for row in rows:
            self.est_pos = self.est_pos + np.array(row[:3]) * POS_SCALE
            self.est_yaw = wrap(self.est_yaw + row[5] * ROT_SCALE)
        meta, dec = self._ingest(r)
        if self.spec is not None or self.jspec is not None:
            try:
                if self.spec is not None:
                    mcpio.read_pose(meta, self.spec)
                else:
                    mcpio.read_joints(meta, self.jspec)
            except Exception:
                self.observe()
        if self.ended:
            log('episode ended after', self.nsteps, 'steps; success flag', self.success)
            raise EpisodeOver()

    def rot_cmd(self, yaw_t, R):
        if R is not None:
            Rt = Rz(yaw_t) @ RX_PI
            return rotvec_from_R(Rt @ R.T)
        return np.array([0.0, 0.0, wrap(yaw_t - self.est_yaw)])

    def hold(self, n, grip=None):
        if grip is not None:
            self.grip = grip
        self.step([[0, 0, 0, 0, 0, 0, self.grip]] * n)

    def move_to(self, target, yaw_t, tol=0.004, ytol=0.03, vmax=0.5, max_iter=40, label=''):
        target = np.asarray(target, float)
        best, stall = 1e9, 0
        for it in range(max_iter):
            pos, yaw, R = self.pose()
            e = target - pos
            d = float(np.linalg.norm(e))
            rv = self.rot_cmd(yaw_t, R)
            ra = float(np.linalg.norm(rv))
            if d < tol and ra < ytol:
                return True
            if d + 0.3 * ra < best - 0.001:
                best, stall = d + 0.3 * ra, 0
            else:
                stall += 1
                if stall >= 6:
                    log('move_to stall', label, 'd=%.4f rot=%.3f' % (d, ra))
                    return False
            step_len = vmax * POS_SCALE
            if d > 2 * step_len:
                n = int(min(6, d // step_len))
                dp = e / d * vmax
                rr = np.clip(rv / ROT_SCALE / n, -0.5, 0.5)
                rows = [[dp[0], dp[1], dp[2], rr[0], rr[1], rr[2], self.grip]] * n
            else:
                dp = np.clip(e / POS_SCALE, -vmax, vmax)
                rr = np.clip(rv / ROT_SCALE, -0.5, 0.5)
                rows = [[dp[0], dp[1], dp[2], rr[0], rr[1], rr[2], self.grip]]
            self.step(rows)
        pos, yaw, R = self.pose()
        log('move_to max_iter', label, 'err', np.round(target - pos, 4))
        return False

    def check_readback(self, before, label):
        if self.spec is not None:
            pos, _, _ = self.pose()
            moved = np.linalg.norm(pos - before)
            log('readback check: moved %.4f' % moved, np.round(pos, 4))
            if moved < 0.003:
                log('WARNING tcp readback did not change after', label)
                self.readback_ok = False
        if self.spec is None or not self.readback_ok:
            jp = self.joint_pose()
            if jp is not None:
                moved = np.linalg.norm(jp[0] - before)
                log('joint FK check: moved %.4f' % moved, np.round(jp[0], 4))
                if moved < 0.003:
                    self.joint_ok = False
                    log('WARNING joint readback did not change -> dead reckoning')

    # ---------------- depth via plus_pixel_to_position ----------------
    def backproject(self, uv, camera='wrist'):
        """uv: list of (u, v) pixels of the current observation. -> list of np.array(3) or None."""
        out = []
        for i in range(0, len(uv), 32):
            chunk = uv[i:i + 32]
            if self.depth_ok is False or self.p2p_fail >= 3:
                out += [None] * len(chunk)
                continue
            sel = [{'camera': camera, 'u': float(v if self.p2p_swap else u), 'v': float(u if self.p2p_swap else v)}
                   for u, v in chunk]
            try:
                args = dict(selections=sel, depth_window_radius=0)
                args['observation_step_id'] = int(self.step_id) if self.step_id is not None else 0
                rep = self.call('p2p', **args)
                self.p2p_calls += 1
                pts = parse_points(rep, len(chunk))
                if pts is None:
                    self.p2p_fail += 1
                    if self.p2p_fail <= 2:
                        meta, texts, _ = mcpio.split_reply(rep)
                        log('p2p reply unparsed:', short(meta, 1500), short(texts, 800))
                    pts = [None] * len(chunk)
                out += pts
            except Exception as ex:
                self.p2p_fail += 1
                log('p2p call failed', str(ex)[:300])
                out += [None] * len(chunk)
        return out


def _vec3(x):
    if isinstance(x, (list, tuple)) and len(x) == 3 and all(isinstance(a, (int, float)) and not isinstance(a, bool) for a in x):
        return np.array([float(a) for a in x])
    if isinstance(x, dict):
        for k in ('position', 'world', 'world_position', 'point', 'xyz', 'position_m', 'world_point', 'p', 'pos'):
            if k in x:
                v = _vec3(x[k])
                if v is not None:
                    return v
        if all(k in x for k in ('x', 'y', 'z')):
            try:
                return np.array([float(x['x']), float(x['y']), float(x['z'])])
            except Exception:
                return None
        for k, v in x.items():
            if str(k).lower() in ('u', 'v', 'pixel', 'uv', 'camera'):
                continue
            r = _vec3(v)
            if r is not None:
                return r
    return None


def parse_points(rep, n):
    meta, texts, _ = mcpio.split_reply(rep)
    # a list of n entries somewhere in the metadata
    for path, v in mcpio.walk(meta):
        if isinstance(v, list) and len(v) == n and n > 0 and not all(isinstance(a, (int, float)) for a in v):
            pts = []
            good = 0
            for e in v:
                p = _vec3(e)
                if p is not None and np.all(np.isfinite(p)):
                    good += 1
                pts.append(p)
            if good > 0:
                return pts
    if n == 1:
        p = _vec3(meta)
        if p is not None:
            return [p]
    vecs = [np.array(w) for path, w in mcpio.numeric_vectors(meta, maxlen=3, minlen=3)]
    if len(vecs) == n:
        return vecs
    # text fallback: triples of numbers
    for t in texts:
        trip = re.findall(r'[\[(]\s*(-?\d+\.?\d*(?:e-?\d+)?)\s*,\s*(-?\d+\.?\d*(?:e-?\d+)?)\s*,\s*(-?\d+\.?\d*(?:e-?\d+)?)\s*[\])]', t)
        if len(trip) == n:
            return [np.array([float(a) for a in tr]) for tr in trip]
    return None


def validate_depth(robot):
    """Check plus_pixel_to_position against the known wrist geometry (and u/v order)."""
    pos, yaw, R = robot.pose_R()
    uv = [(64.0, 64.0), (192.0, 60.0), (128.0, 128.0), (70.0, 150.0), (180.0, 140.0), (128.0, 40.0)]
    robot.p2p_swap = False
    pts = robot.backproject(uv)
    if all(p is None for p in pts):
        log('depth validation: no points -> depth disabled')
        robot.depth_ok = False
        return

    def ray_err(pts, swap):
        errs = []
        Rc = R @ P.WRIST_REL_R
        C = pos + R @ P.WRIST_REL_T
        for (u, v), p in zip(uv, pts):
            if p is None:
                continue
            uu, vv = (v, u) if swap else (u, v)
            d = Rc @ np.array([(uu + 0.5 - 128) / 128.0, (vv + 0.5 - 128) / 128.0, 1.0])
            d /= np.linalg.norm(d)
            w = p - C
            errs.append(float(np.linalg.norm(w - (w @ d) * d)))
        return errs

    e0 = ray_err(pts, False)
    e1 = ray_err(pts, True)
    log('depth validation pts', [None if p is None else np.round(p, 3).tolist() for p in pts],
        'ray err', np.round(e0, 4).tolist(), 'swapped', np.round(e1, 4).tolist())
    ok0 = sum(e < 0.012 for e in e0)
    ok1 = sum(e < 0.012 for e in e1)
    if ok0 >= max(3, len(e0) // 2) and ok0 >= ok1:
        robot.depth_ok = True
    elif ok1 >= max(3, len(e1) // 2):
        robot.depth_ok = True
        robot.p2p_swap = True
        log('depth: u/v appear swapped in the tool')
    else:
        robot.depth_ok = False
    log('depth_ok', robot.depth_ok, 'swap', robot.p2p_swap)


# ---------------- video ----------------
def _natkey(s):
    return [int(t) if t.isdigit() else t for t in re.split(r'(\d+)', s)]


def _load_file_frames(path):
    """-> list of (hint, arr, kind)."""
    name = os.path.basename(path).lower()
    hint = 'wrist' if 'wrist' in name else ('front' if 'front' in name else None)
    out = []
    try:
        if name.endswith(('.png', '.jpg', '.jpeg', '.bmp', '.webp')):
            with open(path, 'rb') as fh:
                arr, kind = mcpio.decode_image(fh.read())
            if arr is not None:
                out.append((hint, arr, kind))
        elif name.endswith(('.mp4', '.avi', '.webm', '.mkv', '.mov', '.gif')):
            import cv2
            cap = cv2.VideoCapture(path)
            k = 0
            while k < 2000:
                ok, fr = cap.read()
                if not ok:
                    break
                out.append((hint, fr[..., ::-1].copy(), 'rgb'))
                k += 1
            cap.release()
        elif name.endswith('.npy') or name.endswith('.npz'):
            data = np.load(path, allow_pickle=False)
            arrs = [data[k] for k in data.files] if name.endswith('.npz') else [data]
            for a in arrs:
                if a.ndim == 4 and a.shape[-1] == 3:
                    out += [(hint, x.astype(np.uint8), 'rgb') for x in a]
                elif a.ndim == 3 and a.shape[-1] == 3:
                    out.append((hint, a.astype(np.uint8), 'rgb'))
    except Exception as ex:
        log('frame load error', path, str(ex)[:200])
    return out


def disk_video_files():
    roots = sorted(glob.glob(RUN_GLOB), key=os.path.getmtime)
    files = []
    if roots:
        root = roots[-1]
        log('run dir', root)
        for p in glob.glob(os.path.join(root, '**', '*'), recursive=True):
            if os.path.isfile(p) and 'depth' not in os.path.basename(p).lower():
                if p.lower().endswith(('.png', '.jpg', '.jpeg', '.mp4', '.avi', '.webm', '.gif', '.npy', '.npz')):
                    files.append(p)
    files.sort(key=_natkey)
    return files


def gather_video(robot, first_dec, first_meta):
    """Ordered list of (cls, img) video frames from every available source."""
    sources = []
    reply_frames = [(c, a) for a, k, c in first_dec if c in ('front', 'wrist')]
    log('first reply images:', [(None if a is None else a.shape, k, c) for a, k, c in first_dec])
    if len(reply_frames) > 2:
        sources.append(('reply', reply_frames))
    paths = []
    for p in mcpio.png_paths(first_meta):
        paths.append(p if p.startswith('/') else os.path.join('/workspace', p))
    for path, s in mcpio.find_strings(first_meta):
        if s.lower().endswith(('.mp4', '.avi', '.webm', '.gif', '.npz', '.npy')):
            paths.append(s if s.startswith('/') else os.path.join('/workspace', s))
    try:
        paths += disk_video_files()
    except Exception as ex:
        log('disk frames error', ex)
    seen, frames = set(), []
    for p in paths:
        if p in seen or not os.path.exists(p):
            continue
        seen.add(p)
        for hint, arr, kind in _load_file_frames(p):
            cls, arr2 = classify(arr, kind, hint=hint)
            if cls in ('front', 'wrist'):
                frames.append((cls, arr2))
        if len(frames) > 3000:
            break
    log('file frames: %d (from %d paths) e.g. %s' % (len(frames), len(seen), list(seen)[:4]))
    if frames:
        sources.append(('files', frames))
    return sources


def video_cubes(robot, first_dec, first_meta):
    best = []
    for name, frames in gather_video(robot, first_dec, first_meta):
        nf = sum(1 for c, _ in frames if c == 'front')
        nw = sum(1 for c, _ in frames if c == 'wrist')
        tr = Q.video_tracks(frames)
        log('video source', name, 'front %d wrist %d' % (nf, nw), 'cubes',
            [(t['color'], np.round(t['xy'], 3).tolist(), t['src'], t['px'], t['n']) for t in tr])
        if len(tr) > len(best):
            best = tr
            for c, a in frames:
                if c == 'wrist':
                    save_img('video_wrist_example.png', a)
                    break
    return best


# ---------------- manipulation ----------------
def nearest_equiv_yaw(cyaw, cur):
    k = np.round((cur - cyaw) / (np.pi / 2))
    y = cyaw + k * np.pi / 2
    while y > 1.3:
        y -= np.pi / 2
    while y < -1.3:
        y += np.pi / 2
    return float(y)


def localise(robot, guess, max_dev=0.045):
    """At the current (hover) pose: container estimate near guess -> (xy_grasp, yaw) or None."""
    robot.hold(2)
    robot.observe()
    pos, yaw, R = robot.pose_R()
    res_d = res_r = None
    if robot.depth_ok is None:
        try:
            validate_depth(robot)
        except Exception as ex:
            log('depth validation error', ex)
            robot.depth_ok = False
    if robot.depth_ok:
        try:
            res_d = Q.locate_container_depth(robot.backproject, pos, R, np.asarray(guess), max_dev=max_dev, log=log)
        except Exception as ex:
            log('depth localisation error', ex, traceback.format_exc()[-500:])
    if robot.wrist is not None:
        try:
            res_r = Q.locate_container_rgb(robot.wrist, pos, R, np.asarray(guess), max_dev=max_dev)
        except Exception as ex:
            log('rgb localisation error', ex)
        save_img(f'wrist_hover_{robot.nsteps}.png', robot.wrist)
    log('localise guess', np.round(guess, 4), 'depth', None if res_d is None else (np.round(res_d['xy'], 4).tolist(), res_d['yaw'], res_d['n']),
        'rgb', None if res_r is None else (np.round(res_r['xy'], 4).tolist(), round(res_r['yaw'], 3), res_r['n']))
    if res_d is not None:
        xy = res_d['xy'] + DEPTH_OFFSET
        cy = res_d['yaw']
        if res_r is not None and np.linalg.norm(res_r['xy'] + RGB_OFFSET - xy) < 0.012:
            # rgb uses many more pixels: prefer its yaw when both agree (mod 90 deg)
            if cy is None or abs(wrap(4 * (res_r['yaw'] - cy)) / 4) < 0.12:
                cy = res_r['yaw']
        if res_r is not None and np.linalg.norm(res_r['xy'] + RGB_OFFSET - xy) > 0.02:
            log('depth/rgb disagree by %.3f; using depth' % np.linalg.norm(res_r['xy'] + RGB_OFFSET - xy))
        return xy, (cy if cy is not None else yaw)
    if res_r is not None:
        return res_r['xy'] + RGB_OFFSET, res_r['yaw']
    return None


def hover_and_localise(robot, guess, yaw_g):
    xy = np.asarray(guess, float)
    found = False
    for it in range(3):
        robot.move_to([xy[0], xy[1], HOVER_Z], yaw_g, tol=0.004, label='hover')
        r = localise(robot, xy, max_dev=0.045 if it == 0 else 0.03)
        if r is None:
            log('localise failed at it', it)
            break
        nxy, cyaw = r
        nyaw = nearest_equiv_yaw(cyaw, yaw_g)
        dxy = float(np.linalg.norm(nxy - xy))
        dyaw = abs(wrap(nyaw - yaw_g))
        log('hover it', it, 'xy', np.round(nxy, 4), 'yaw %.3f' % nyaw, 'dxy %.4f dyaw %.3f' % (dxy, dyaw))
        xy, yaw_g = nxy, nyaw
        found = True
        if dxy < 0.004 and dyaw < 0.04:
            break
    return xy, yaw_g, found


def grasp_at(robot, xy, yaw_g):
    global OPEN, CLOSE
    robot.grip = OPEN
    robot.move_to([xy[0], xy[1], HOVER_Z], yaw_g, tol=0.003, label='pre-descend')
    robot.move_to([xy[0], xy[1], 0.10], yaw_g, tol=0.004, vmax=0.4, label='descend1')
    robot.move_to([xy[0], xy[1], GRASP_Z], yaw_g, tol=0.003, vmax=0.2, max_iter=30, label='descend2')
    pos, _, _ = robot.pose()
    log('at grasp pose', np.round(pos, 4))
    if robot.spec is not None or robot.jspec is not None:
        if pos[2] > GRASP_Z + 0.012:
            log('descent blocked at z=%.3f -> retry' % pos[2])
            return False
    robot.hold(12, grip=CLOSE)
    robot.observe()
    w = robot.fingers()
    log('finger width after close', w)
    if w is not None and w > 0.075 and not getattr(robot, 'sign_checked', False):
        log('fingers did not move on close: flipping gripper sign')
        OPEN, CLOSE = -OPEN, -CLOSE
        robot.hold(12, grip=CLOSE)
        robot.observe()
        w = robot.fingers()
        log('finger width after flipped close', w)
        if w is not None and w > 0.075:
            log('still open; restoring sign')
            OPEN, CLOSE = -OPEN, -CLOSE
            robot.hold(12, grip=CLOSE)
    robot.sign_checked = True
    if w is not None and w < 0.006:
        log('grasp missed (fingers closed fully)')
        return False
    return True


def lift(robot, xy, yaw_g):
    robot.move_to([xy[0], xy[1], 0.10], yaw_g, tol=0.006, vmax=0.2, label='lift1')
    robot.move_to([xy[0], xy[1], LIFT_Z], yaw_g, tol=0.006, vmax=0.3, label='lift2')
    robot.hold(3)
    robot.observe()


def place_back(robot, xy, yaw_g):
    robot.move_to([xy[0], xy[1], PLACE_Z + 0.03], yaw_g, tol=0.005, vmax=0.4, label='place-descend1')
    robot.move_to([xy[0], xy[1], PLACE_Z], yaw_g, tol=0.004, vmax=0.2, max_iter=20, label='place-descend2')
    robot.hold(8, grip=OPEN)
    robot.move_to([xy[0], xy[1], HOVER_Z], yaw_g, tol=0.008, vmax=0.5, label='place-retreat')


def pick_container(robot, guess):
    _, cur_yaw, _ = robot.pose()
    yaw_g = nearest_equiv_yaw(cur_yaw, 0.0)
    xy = np.asarray(guess, float)
    for attempt in range(3):
        xy, yaw_g, found = hover_and_localise(robot, xy, yaw_g)
        ok = grasp_at(robot, xy, yaw_g)
        if ok:
            lift(robot, xy, yaw_g)
            w = robot.fingers()
            if w is not None and w < 0.006:
                log('container dropped during lift; retry')
                robot.hold(4, grip=OPEN)
                robot.move_to([xy[0], xy[1], HOVER_Z], yaw_g, label='retry-up')
                continue
            return xy, yaw_g, True
        robot.hold(6, grip=OPEN)
        robot.move_to([xy[0], xy[1], HOVER_Z], yaw_g, label='retry-up')
    return xy, yaw_g, False


def reveal_colors(robot, xy):
    """Colours visible near xy (front image ray-plane) after lifting a container."""
    near = set()
    try:
        if robot.front is not None:
            for c, u, v, k in Q.blobs(robot.front, min_px=10, top_cut=28):
                if np.linalg.norm(Q.front_ray_plane(u, v, Q.FRONT_CUBE_Z) - xy) < 0.04:
                    near.add(c)
        if robot.wrist is not None:
            pos, yaw, R = robot.pose_R()
            for c, u, v, k in Q.blobs(robot.wrist, min_px=15, exclude=P.gripper_mask()):
                p = Q.wrist_pixel_ray(u, v, pos, R, Q.WRIST_CUBE_Z)[:2]
                if np.linalg.norm(p - xy) < 0.04:
                    near.add(c)
    except Exception as ex:
        log('reveal error', ex)
    return near


def home_containers(robot):
    """Rough container list from the current wrist image (fallback when the video is missing)."""
    out = []
    if robot.wrist is None:
        return out
    pos, yaw, R = robot.pose_R()
    h, s, v = Q.hsv(robot.wrist)
    m = (s < 0.22) & (v > 60) & ~P.gripper_mask()
    lab, n = P._label(m)
    for k in range(1, n + 1):
        comp = lab == k
        if comp.sum() < 15:
            continue
        vs, us = np.nonzero(comp)
        Qp = P.wrist_ray_plane(us.astype(float) + 0.5, vs.astype(float) + 0.5, Q.CONT_TOP_Z, pos, R)[:, :2]
        ext = np.ptp(Qp, 0)
        c = Qp.mean(0)
        if ext.max() < 0.09 and -0.3 < c[0] < 0.25 and abs(c[1]) < 0.32:
            out.append(c)
    return out


# ---------------- main ----------------
def main(ctx):
    log('=== VideoUnmask controller (env2) start ===')
    robot = Robot(ctx)
    st_meta = {}
    try:
        st = robot.call('status')
        st_meta, st_texts, _ = mcpio.split_reply(st)
        robot.status_texts = st_texts
        log('status:', short(st_meta or st_texts, 3000))
    except Exception as ex:
        log('status failed', ex)
    try:
        first_meta, first_dec = robot.observe()
    except Exception as ex:
        log('observe failed', ex, traceback.format_exc())
        return
    log('observe meta:', short(first_meta, 5000))
    robot.setup_pose()
    instr = mcpio.instruction_of(first_meta, st_meta)
    if not instr:
        for t in list(robot.texts) + list(getattr(robot, 'status_texts', [])):
            if 'hiding' in t.lower():
                instr = t
                break
    groups = Q.parse_instruction(instr)
    log('instruction:', instr, 'groups', groups)
    if robot.front is not None:
        save_img('front_start.png', robot.front)
    if robot.wrist is not None:
        save_img('wrist_start.png', robot.wrist)
    try:
        run(robot, first_meta, first_dec, groups)
    except EpisodeOver:
        log('episode over; success flag', robot.success)
    except Exception as ex:
        log('controller error', ex, traceback.format_exc())
    log('done in %.1fs, steps %d, p2p calls %d, success %s' % (time.time() - T0, robot.nsteps, robot.p2p_calls, robot.success))


def plan_targets(groups, tracks, start_xy):
    plan = []
    used = set()
    cur = np.asarray(start_xy, float)
    for color, mode in groups:
        cands = [i for i, t in enumerate(tracks) if t['color'] == color and i not in used]
        if mode == 'one' and len(cands) > 1:
            cands = [max(cands, key=lambda i: (tracks[i]['n'], tracks[i]['q']))]
        if not cands:
            plan.append((color, None))
            continue
        while cands:
            j = min(cands, key=lambda i: np.linalg.norm(tracks[i]['xy'] - cur))
            cands.remove(j)
            used.add(j)
            plan.append((color, tracks[j]['xy'].copy()))
            cur = tracks[j]['xy']
    return plan


def run(robot, first_meta, first_dec, groups):
    tracks = video_cubes(robot, first_dec, first_meta)
    if not groups:
        groups = [('red', 'one')]
        log('no instruction parsed; default', groups)
    plan = plan_targets(groups, tracks, HOME_XY)
    log('plan', [(c, None if xy is None else np.round(xy, 3).tolist()) for c, xy in plan])

    # fallback container list from the start wrist image (home pose sees the whole table)
    fallback = home_containers(robot)
    log('home containers (rgb)', [np.round(c, 3).tolist() for c in fallback])

    pos0, _, _ = robot.pose()
    robot.grip = OPEN
    robot.step([[0, 0, -0.4, 0, 0, 0, OPEN]] * 3)
    robot.check_readback(pos0, 'initial descend')

    done_xy = []
    for ti, (color, xy) in enumerate(plan):
        last = ti == len(plan) - 1
        if xy is not None:
            log('--- target %d/%d %s at %s' % (ti + 1, len(plan), color, np.round(xy, 3)))
            gxy, gyaw, ok = pick_container(robot, xy)
            done_xy.append(gxy)
            if robot.success and last:
                break
            if not last:
                place_back(robot, gxy, gyaw)
            continue
        # no video evidence for this colour: probe remaining containers
        known = [p[1] for p in plan if p[1] is not None]
        cands = [c for c in fallback if all(np.linalg.norm(c - k) > 0.04 for k in known + done_xy)]
        pos, _, _ = robot.pose()
        cands.sort(key=lambda c: np.linalg.norm(c - pos[:2]))
        log('--- target %s without video: probing %d containers' % (color, len(cands)))
        for k, c in enumerate(cands[:4]):
            gxy, gyaw, ok = pick_container(robot, c)
            done_xy.append(gxy)
            near = reveal_colors(robot, gxy)
            log('probe', k, np.round(gxy, 3), 'revealed', near)
            if robot.success and last:
                break
            if color in near:
                if not last:
                    place_back(robot, gxy, gyaw)
                break
            place_back(robot, gxy, gyaw)
    for _ in range(3):
        robot.hold(5)
        if robot.success:
            break
    log('final success flag', robot.success)

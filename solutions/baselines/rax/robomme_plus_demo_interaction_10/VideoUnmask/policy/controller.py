"""VideoUnmask controller (RoboMME-Plus, plus_* tools).

1. Read the conditioning video from disk (frame_sequence manifest in the observation).
   Track red/green/blue cubes with RGB + depth back-projection (front and wrist cameras),
   cluster sightings into cubes (order = first appearance).
2. Parse the instruction into an ordered list of target colours ("the X cube" -> one,
   "all ... X cubes" -> every cube of that colour).
3. For each target: find the container top (depth blob z~0.072) nearest the cube,
   hover, refine xy/yaw from the wrist depth, descend to TCP z 0.063, close, lift to 0.2.
   If more targets follow, put the container back down at the same place and release.
"""
import json
import os
import re
import time
import traceback

import numpy as np

from geom import Cam
from cubes import detect, cluster_sightings
from containers import top_blobs, rect_yaw, nearest

OUT = '/workspace/output'
POS_SCALE, ROT_SCALE = 0.05, 0.5
OPEN, CLOSE = -1.0, 1.0
HOVER_Z = 0.20
GRASP_Z = 0.063
LIFT_Z = 0.20
PLACE_Z = 0.069
GRASP_XY_OFFSET = np.array([-0.003, 0.0])
WS = os.environ.get('VU_WORKSPACE', '/workspace')
# development-only fault injection (unset in rehearsals / formal runs)
FAULT_GRASP_OFFSET = float(os.environ.get('VU_FAULT_GRASP_OFFSET', '0') or 0)
FAULT_CUBE_OFFSET = float(os.environ.get('VU_FAULT_CUBE_OFFSET', '0') or 0)

_LOG = None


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
            _LOG = open(os.path.join(OUT, 'vu2_log.txt'), 'a')
        _LOG.write('%.2f %s\n' % (time.time(), msg))
        _LOG.flush()
    except Exception:
        pass


# ---------------------------------------------------------------- rotations
def Rz(y):
    c, s = np.cos(y), np.sin(y)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


RX_PI = np.diag([1.0, -1.0, -1.0])


def R_from_rotvec(v):
    v = np.asarray(v, float)
    th = np.linalg.norm(v)
    if th < 1e-9:
        return np.eye(3)
    k = v / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def rotvec_from_R(Rm):
    c = min(1.0, max(-1.0, (np.trace(Rm) - 1) / 2))
    ang = np.arccos(c)
    if ang < 1e-6:
        return np.zeros(3)
    if np.pi - ang < 1e-3:
        ax = np.sqrt(np.maximum((np.diag(Rm) + 1) / 2, 0))
        i = int(np.argmax(ax))
        for j in range(3):
            if j != i:
                ax[j] = np.copysign(ax[j], Rm[i, j] + Rm[j, i])
        return ax / (np.linalg.norm(ax) or 1) * ang
    w = np.array([Rm[2, 1] - Rm[1, 2], Rm[0, 2] - Rm[2, 0], Rm[1, 0] - Rm[0, 1]]) / (2 * np.sin(ang))
    return w * ang


def yaw_of(R):
    """Yaw of a gripper-down rotation R = Rz(yaw) Rx(pi)."""
    return float(np.arctan2(R[1, 0], R[0, 0]))


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def best_sym_yaw(yaw_c, cur):
    """Container yaw is 90-deg symmetric; pick the equivalent closest to the current gripper yaw."""
    cands = [yaw_c + k * np.pi / 2 for k in range(-4, 5)]
    return min(cands, key=lambda y: abs(wrap(y - cur)))


# ---------------------------------------------------------------- MCP io
def decode_png(b64):
    import base64, io
    from PIL import Image
    return np.array(Image.open(io.BytesIO(base64.b64decode(b64))))


def parse_reply(r):
    meta, imgs = {}, []
    for b in r.get('content', []):
        if b.get('type') == 'text' and not meta:
            try:
                meta = json.loads(b['text'])
            except Exception:
                meta = {'_text': b.get('text', '')}
        elif b.get('type') == 'image':
            imgs.append(b.get('data'))
    return meta, imgs


class EpisodeEnded(Exception):
    pass


class Obs:
    def __init__(self, meta, imgs):
        self.meta = meta
        self.state = np.array(meta['state'], float)
        self.rgb, self.depth, self.cams = {}, {}, {}
        for att in meta.get('attachments', []):
            i = att['content_index'] - 1
            if i < 0 or i >= len(imgs) or imgs[i] is None:
                continue
            try:
                a = decode_png(imgs[i])
            except Exception:
                continue
            if att['kind'] == 'rgb':
                self.rgb[att['camera']] = a[..., :3]
            elif att['kind'] == 'depth':
                mpu = meta.get('depth', {}).get(att['camera'], {}).get('meters_per_unit', 0.001)
                self.depth[att['camera']] = a.astype(float) * mpu
        for c, pose in meta.get('camera_poses', {}).items():
            try:
                self.cams[c] = Cam(pose, meta['camera_intrinsics'][c])
            except Exception:
                pass


class Robot:
    def __init__(self, ctx):
        self.ctx = ctx
        self.grip = OPEN
        self.ended = False
        self.steps = 0
        self.state = None
        self.last_meta = {}
        self.success = False

    def observe(self):
        meta, imgs = parse_reply(self.ctx.call('plus_observe'))
        o = Obs(meta, imgs)
        self.state = o.state
        self.last_meta = meta
        self._check_end(meta)
        return o

    def _check_end(self, meta):
        tr = meta.get('transition') or {}
        for s in tr.get('steps', []) or []:
            for k in ('task_complete', 'success', 'is_success'):
                if s.get(k):
                    self.success = True
        for k in ('task_complete', 'success'):
            if meta.get(k) or tr.get(k):
                self.success = True
        if meta.get('episode_ended') or tr.get('episode_ended'):
            self.ended = True
        lim = meta.get('episode_limits') or {}
        if lim.get('remaining_episode_steps') == 0:
            self.ended = True

    def step(self, rows):
        if self.ended:
            raise EpisodeEnded()
        rows = [[float(np.clip(x, -1, 1)) for x in r] for r in rows]
        meta, imgs = parse_reply(self.ctx.call('plus_step', actions=rows))
        self.last_meta = meta
        if 'state' in meta:
            self.state = np.array(meta['state'], float)
        self.steps += len(rows)
        self._check_end(meta)
        if self.ended:
            log('episode ended; success flag', self.success, 'meta', json.dumps(
                {k: meta.get(k) for k in meta if k not in ('camera_poses', 'camera_intrinsics', 'depth', 'attachments')},
                default=str)[:1500])
            raise EpisodeEnded()
        return meta

    # pose helpers
    def pos(self):
        return self.state[:3].copy()

    def R(self):
        return R_from_rotvec(self.state[3:6])

    def yaw(self):
        return yaw_of(self.R())

    def fingers(self):
        return float(self.state[6] + self.state[7])

    def hold(self, n, grip=None):
        if grip is not None:
            self.grip = grip
        for _ in range(max(1, n // 10)):
            self.step([[0, 0, 0, 0, 0, 0, self.grip]] * min(n, 10))

    def move_to(self, target, yaw_t, tol=0.004, ytol=0.03, vmax=1.0, max_iter=60, label='', block_abort=False):
        target = np.asarray(target, float)
        best, stall = 1e9, 0
        zhist = []
        for it in range(max_iter):
            pos = self.pos()
            if block_abort:
                zhist.append(pos[2])
                if len(zhist) >= 3 and pos[2] > target[2] + 0.008 and zhist[-3] - pos[2] < 0.002:
                    log('descent blocked at z=%.4f (%s)' % (pos[2], label))
                    return False
            e = target - pos
            d = float(np.linalg.norm(e))
            Rt = Rz(yaw_t) @ RX_PI
            rv = rotvec_from_R(Rt @ self.R().T)
            ra = float(np.linalg.norm(rv))
            if d < tol and ra < ytol:
                return True
            if d + ra * 0.05 < best - 0.0005:
                best, stall = d + ra * 0.05, 0
            else:
                stall += 1
                if stall >= 6:
                    log('move_to stall', label, 'd=%.4f ra=%.3f' % (d, ra), 'pos', pos.round(4))
                    return False
            dp = e / POS_SCALE
            n = np.linalg.norm(dp)
            if n > vmax:
                dp = dp / n * vmax
            dr = rv / ROT_SCALE
            nr = np.linalg.norm(dr)
            if nr > 1.0:
                dr = dr / nr
            k = 1
            if d > 0.06:
                k = 3
            elif d > 0.03:
                k = 2
            row = list(dp) + list(dr) + [self.grip]
            self.step([row] * k)
        log('move_to max_iter', label, 'pos', self.pos().round(4))
        return False


# ---------------------------------------------------------------- video & plan
def load_video(meta):
    """Return list of (frame_index, {cam: (rgb, depth_m, Cam)})."""
    from PIL import Image
    fs = meta.get('frame_sequence') or {}
    mpath = fs.get('manifest_path')
    full = None
    if mpath:
        full = mpath if os.path.isabs(mpath) else os.path.join(WS, mpath)
        if not os.path.exists(full):
            log('manifest missing', full)
            full = None
    if full is None:
        full = find_manifest(meta.get('episode_id'))
        if full is None:
            log('no conditioning-video manifest found')
            return []
    man = json.load(open(full))
    pattern = fs.get('frame_path_pattern') if mpath else None
    if not pattern:
        pattern = os.path.join(os.path.dirname(full), 'frame_{frame_index:06d}_{camera}_{kind}.png')
    out = []
    for fr in man.get('frames', []):
        i = fr['frame_index']
        cams = {}
        for c in ('front', 'wrist'):
            try:
                p_rgb = pattern.format(frame_index=i, camera=c, kind='rgb')
                p_dep = pattern.format(frame_index=i, camera=c, kind='depth')
                p_rgb = p_rgb if os.path.isabs(p_rgb) else os.path.join(WS, p_rgb)
                p_dep = p_dep if os.path.isabs(p_dep) else os.path.join(WS, p_dep)
                rgb = np.array(Image.open(p_rgb))[..., :3]
                mpu = fr.get('depth', {}).get(c, {}).get('meters_per_unit', 0.001)
                dep = np.array(Image.open(p_dep)).astype(float) * mpu
                cam = Cam(fr['camera_poses'][c], fr['camera_intrinsics'][c])
                cams[c] = (rgb, dep, cam)
            except Exception as ex:
                pass
        out.append((i, fr.get('phase'), cams))
    log('video frames loaded', len(out))
    return out


def find_manifest(episode_id):
    import glob
    cands = []
    for p in glob.glob(os.path.join(WS, 'runtime/autonomous_controller/runs/*/frames/*/manifest.json')):
        try:
            with open(p) as fh:
                head = fh.read(4000)
            if episode_id and episode_id not in head:
                continue
            if 'conditioning_video' not in head:
                continue
            cands.append((os.path.getmtime(p), p))
        except Exception:
            pass
    if not cands:
        return None
    cands.sort()
    log('using manifest found on disk', cands[-1][1])
    return cands[-1][1]


def track_cubes(video):
    S = []
    for i, phase, cams in video:
        for c, (rgb, dep, cam) in cams.items():
            try:
                for d in detect(rgb, dep, cam):
                    S.append((i, d, c))
            except Exception:
                pass
    cl = cluster_sightings(S, radius=0.035)
    cl = [c for c in cl if c['n'] >= 3]
    cl.sort(key=lambda c: c['first'])
    for c in cl:
        log('cube %s xy=(%.3f,%.3f) n=%d t=%d-%d cams=%s' % (c['color'], c['xy'][0], c['xy'][1], c['n'],
                                                              c['first'], c['last'], sorted(c['cams'])))
    return cl


COLOR_WORDS = 'red|green|blue|yellow|orange|purple|black|white|pink|cyan|brown|gray|grey'


def parse_instruction(text):
    """Ordered list of (color, plural)."""
    text = text.lower()
    body = text.split('then', 1)[1] if 'then' in text else text
    out = []
    for m in re.finditer(r'(%s)\s+(cubes?)\b' % COLOR_WORDS, body):
        out.append((m.group(1), m.group(2) == 'cubes'))
    return out


def plan_targets(instr, clusters):
    groups = parse_instruction(instr)
    log('instruction groups', groups)
    targets = []
    for color, plural in groups:
        cs = [c for c in clusters if c['color'] == color]
        if not cs:
            log('WARNING no cube of colour', color, 'seen in the video')
            targets.append({'color': color, 'xy': None})
            continue
        if not plural:
            cs = [max(cs, key=lambda c: c['n'])]
        for c in cs:
            xy = np.array(c['xy'], float)
            if FAULT_CUBE_OFFSET:
                xy = xy + np.array([FAULT_CUBE_OFFSET, -FAULT_CUBE_OFFSET]) / np.sqrt(2)
                log('FAULT INJECTION: cube offset', FAULT_CUBE_OFFSET)
            targets.append({'color': color, 'xy': xy})
    return targets


# ---------------------------------------------------------------- perception at execution
def container_blobs(obs, cams=('wrist', 'front'), wide=False):
    out = []
    for c in cams:
        if c in obs.depth and c in obs.cams:
            try:
                kw = {'zmin': 0.045, 'zmax': 0.10} if wide else {}
                for b in top_blobs(obs.depth[c], obs.cams[c], **kw):
                    b['cam'] = c
                    out.append(b)
            except Exception as ex:
                log('blob error', c, ex)
    return out


def locate_container(obs, guess, max_dist=0.05, cams=('wrist', 'front'), wide=False):
    for c in cams:
        bl = container_blobs(obs, (c,), wide=wide)
        nb = nearest(bl, guess, max_dist)
        if nb is not None and nb[1]['px'] >= 30:
            b = nb[1]
            return np.array(b['xy']), rect_yaw(b['pts']), c, nb[0]
    return None


# ---------------------------------------------------------------- task phases
def pick(robot, tgt, last):
    xy = tgt['xy']
    anchor = np.array(xy, float)   # cube position from the video: the container must be here
    yaw_c = 0.0
    obs = robot.observe()
    loc = locate_container(obs, xy, max_dist=0.05)
    if loc:
        xy, yaw_c, cam, dist = loc
        log('container for %s at (%.3f,%.3f) yaw=%.2f via %s (cube dist %.3f)' % (tgt['color'], xy[0], xy[1], yaw_c, cam, dist))
    else:
        log('no container blob near cube; using cube xy', xy)
    for attempt in range(3):
        yaw_t = best_sym_yaw(yaw_c, robot.yaw())
        z_h = HOVER_Z if attempt == 0 else 0.15
        robot.move_to([xy[0], xy[1], max(z_h, min(robot.pos()[2], z_h))], yaw_t, tol=0.01, ytol=0.08, label='hover')
        robot.move_to([xy[0], xy[1], z_h], yaw_t, tol=0.006, ytol=0.05, label='hover2')
        # refine with the wrist camera (top-down)
        for it in range(2):
            obs = robot.observe()
            loc = locate_container(obs, anchor, max_dist=0.045, cams=('wrist',))
            if attempt > 0 or not loc:
                # after a failed attempt the container may have been pushed: search near the last estimate
                loc2 = locate_container(obs, xy, max_dist=0.05, cams=('wrist',), wide=True)
                if loc2 and (not loc or loc2[3] < 0.02):
                    loc = loc2
            if not loc:
                log('wrist refine: no blob')
                break
            nxy, nyaw, _, adist = loc
            dist = float(np.linalg.norm(nxy - xy))
            log('wrist refine it%d: (%.3f,%.3f) yaw=%.2f shift %.3f (from cube %.3f)' % (it, nxy[0], nxy[1], nyaw, dist, adist))
            xy, yaw_c = nxy, nyaw
            yaw_t = best_sym_yaw(yaw_c, robot.yaw())
            if dist < 0.004:
                break
            robot.move_to([xy[0], xy[1], z_h], yaw_t, tol=0.004, ytol=0.04, label='refine')
        g = xy + GRASP_XY_OFFSET
        if attempt == 0 and FAULT_GRASP_OFFSET:
            g = g + np.array([0.0, FAULT_GRASP_OFFSET])
            log('FAULT INJECTION: grasp offset', FAULT_GRASP_OFFSET)
        robot.move_to([g[0], g[1], 0.10], yaw_t, tol=0.005, ytol=0.03, label='pre')
        robot.move_to([g[0], g[1], GRASP_Z], yaw_t, tol=0.003, ytol=0.03, vmax=0.4, label='descend',
                      block_abort=True)
        log('at grasp pos', robot.pos().round(4), 'yaw %.3f target %.3f' % (robot.yaw(), yaw_t))
        if robot.pos()[2] > GRASP_Z + 0.010:
            log('descent blocked (finger on container?); rise and re-localise')
            robot.move_to([g[0], g[1], 0.15], yaw_t, tol=0.01, ytol=0.1, label='unblock')
            continue
        robot.hold(10, CLOSE)
        f = robot.fingers()
        log('fingers after close %.4f' % f)
        if f < 0.008:
            log('grasp missed (closed on nothing); retry')
            robot.hold(8, OPEN)
            robot.move_to([g[0], g[1], 0.15], yaw_t, tol=0.01, ytol=0.1, label='retreat')
            continue
        robot.move_to([g[0], g[1], LIFT_Z], yaw_t, tol=0.01, ytol=0.08, vmax=0.6, label='lift')
        f2 = robot.fingers()
        log('lifted to', robot.pos().round(3), 'fingers %.4f' % f2)
        if f2 < 0.008:
            log('container dropped during lift; retry')
            robot.hold(6, OPEN)
            continue
        robot.hold(4)
        if not last:
            place(robot, g, yaw_t)
        return True
    return False


def place(robot, g, yaw_t):
    robot.move_to([g[0], g[1], PLACE_Z + 0.03], yaw_t, tol=0.006, ytol=0.05, vmax=0.6, label='place_pre')
    robot.move_to([g[0], g[1], PLACE_Z], yaw_t, tol=0.004, ytol=0.05, vmax=0.3, label='place')
    robot.hold(10, OPEN)
    robot.move_to([g[0], g[1], 0.15], yaw_t, tol=0.01, ytol=0.1, label='retreat')


def run(ctx):
    robot = Robot(ctx)
    obs = robot.observe()
    instr = obs.meta.get('instruction', '')
    log('instruction:', instr)
    log('state', obs.state.round(4).tolist())
    t0 = time.time()
    video = load_video(obs.meta)
    clusters = track_cubes(video)
    log('video processed in %.1fs' % (time.time() - t0))
    del video
    targets = plan_targets(instr, clusters)
    log('targets', [(t['color'], None if t['xy'] is None else t['xy'].round(3).tolist()) for t in targets])
    blobs = container_blobs(obs)
    log('containers visible', len(blobs))
    for i, t in enumerate(targets):
        if t['xy'] is None:
            log('skipping target without position', t['color'])
            continue
        last = i == len(targets) - 1
        ok = pick(robot, t, last)
        log('target', i, t['color'], 'ok' if ok else 'FAILED', 'steps used', robot.steps)
    robot.hold(10)


def main(ctx):
    try:
        run(ctx)
    except EpisodeEnded:
        log('episode ended')
    except Exception as ex:
        log('controller error', repr(ex), traceback.format_exc())
    log('done')

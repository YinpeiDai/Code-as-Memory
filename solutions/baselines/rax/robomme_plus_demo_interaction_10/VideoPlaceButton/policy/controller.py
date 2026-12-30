"""VideoPlaceButton controller (v3).

1. Instruction -> cube colour, before/after the button press, first/last.
2. Conditioning video (frames + per-frame robot state from the run's frame manifest):
   robot events (grasp/release/press) from the state, cube colour at each grasp from the image,
   target identities followed through all pairwise swaps (vidan.py).
3. Pick the named cube (front-camera localisation, yaw from its top face) and place it on the
   final slot of the answer target; verify from the front camera and retry if needed.
"""
import base64
import glob
import json
import os
import sys
import time
import traceback

import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import perception as P  # noqa: E402
import vidan  # noqa: E402

OUT = '/workspace/output'
RUNS = '/workspace/runtime/autonomous_controller/runs'
LOGF = None
T0 = time.time()

Z_HOVER = 0.12
Z_GRASP = 0.019
Z_CARRY = 0.14
Z_PLACE = 0.024
POS_SCALE = 0.05
ROT_SCALE = 0.5
TRACK = 0.4          # fraction of the commanded delta achieved per step (measured)
ROT_STEP = 0.04      # max rotation-target change per step (rad)
WALL_LIMIT = 3900.0
R_DOWN = np.diag([1.0, -1.0, -1.0])   # gripper pointing down, yaw 0 (Rx(pi))


def log(*a):
    global LOGF
    msg = ' '.join(str(x) for x in a)
    line = f'[{time.time() - T0:7.1f}s] {msg}'
    try:
        print(line, flush=True)
    except Exception:
        pass
    try:
        if LOGF is None:
            os.makedirs(OUT, exist_ok=True)
            LOGF = open(os.path.join(OUT, 'vpb_log.txt'), 'a')
        LOGF.write(line + '\n')
        LOGF.flush()
    except Exception:
        pass


class EpisodeOver(Exception):
    pass


def Rz(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def rpy_to_R(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rzz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rzz @ Ry @ Rx


def rotvec_to_R(v):
    v = np.asarray(v, float)
    th = float(np.linalg.norm(v))
    if th < 1e-9:
        return np.eye(3)
    k = v / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def rotvec(Rm):
    c = (np.trace(Rm) - 1) / 2
    c = min(1.0, max(-1.0, c))
    th = np.arccos(c)
    if th < 1e-6:
        return np.zeros(3)
    if th > np.pi - 1e-3:
        i = int(np.argmax(np.diag(Rm)))
        v = Rm[:, i] + np.eye(3)[i]
        v = v / (np.linalg.norm(v) + 1e-12)
        return v * th
    w = np.array([Rm[2, 1] - Rm[1, 2], Rm[0, 2] - Rm[2, 0], Rm[1, 0] - Rm[0, 1]]) / (2 * np.sin(th))
    return w * th


def wrap(a):
    return float((a + np.pi) % (2 * np.pi) - np.pi)


def decode_png(data):
    raw = base64.b64decode(data)
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)


def set_front_calibration(Kmat, C, q):
    w, x, y, z = q
    Rgl = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                    [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                    [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    Rcv = Rgl @ np.diag([1.0, -1.0, -1.0])
    Rw = Rcv.T
    T = -Rw @ np.asarray(C, float)
    P.set_calibration(Kmat, np.c_[Rw, T])


class Robot:
    def __init__(self, ctx):
        self.ctx = ctx
        self.meta = {}
        self.state = None
        self.front = None
        self.ended = False
        self.steps = 0
        self.grip = -1.0
        self.calibrated = False
        self.wrist_png = None

    def _absorb(self, reply):
        content = reply.get('content', []) if isinstance(reply, dict) else []
        meta = None
        imgs = {}
        for idx, b in enumerate(content):
            if b.get('type') == 'text' and meta is None:
                try:
                    meta = json.loads(b.get('text', ''))
                except Exception:
                    meta = None
            elif b.get('type') == 'image':
                imgs[idx] = b.get('data', '')
        if meta is None:
            sc = reply.get('structuredContent') if isinstance(reply, dict) else None
            if isinstance(sc, dict):
                meta = sc
        if not meta:
            return
        self.meta = meta
        st = meta.get('state')
        if isinstance(st, list) and len(st) >= 8:
            self.state = np.array(st[:8], float)
        if meta.get('episode_ended') or (meta.get('transition') or {}).get('episode_ended'):
            self.ended = True
        front_idx = None
        for a in meta.get('attachments', []) or []:
            if a.get('camera') == 'front' and a.get('kind') == 'rgb':
                front_idx = a.get('content_index')
        if front_idx is None and imgs:
            front_idx = min(imgs)
        wrist_idx = None
        for a in meta.get('attachments', []) or []:
            if a.get('camera') == 'wrist' and a.get('kind') == 'rgb':
                wrist_idx = a.get('content_index')
        if wrist_idx in imgs:
            self.wrist_png = imgs[wrist_idx]
        if front_idx in imgs:
            im = decode_png(imgs[front_idx])
            if im is not None and im.ndim == 3:
                self.front = cv2.cvtColor(im[..., :3], cv2.COLOR_BGR2RGB)
        if not self.calibrated:
            cal = (meta.get('camera_poses') or {}).get('front')
            Kf = (meta.get('camera_intrinsics') or {}).get('front')
            if cal and Kf:
                try:
                    set_front_calibration(Kf['matrix'], cal['position_m'], cal['quaternion_wxyz'])
                    self.calibrated = True
                except Exception as ex:
                    log('calibration update failed', repr(ex))

    def observe(self):
        self._absorb(self.ctx.call('plus_observe'))
        return self.meta

    def step(self, rows):
        if self.ended:
            raise EpisodeOver()
        if time.time() - T0 > WALL_LIMIT:
            log('wall-clock guard reached')
            raise EpisodeOver()
        rows = [[float(np.clip(x, -1, 1)) for x in r] for r in rows]
        self._absorb(self.ctx.call('plus_step', actions=rows))
        self.steps += len(rows)
        if self.ended:
            raise EpisodeOver()

    def pos(self):
        return self.state[:3].copy()

    def R(self):
        # state[3:6] is an axis-angle rotation vector (verified: sign flips near angle pi)
        return rotvec_to_R(self.state[3:6])

    def yaw(self):
        R = self.R()
        return float(np.arctan2(R[1, 0], R[0, 0]))

    def width(self):
        return float(self.state[6] + self.state[7])

    def rot_err(self, yaw_des):
        """World-frame axis-angle error from the current orientation to gripper-down at yaw_des
        (yaw_des None: keep the current yaw, only remove tilt)."""
        R = self.R()
        if yaw_des is None:
            yaw_des = float(np.arctan2(R[1, 0], R[0, 0]))
        Rd = Rz(yaw_des) @ R_DOWN
        return rotvec(Rd @ R.T)

    def move_to(self, target, yaw=None, tol=0.003, max_iter=120, vmax=0.012, name='', chunk=1,
                rot_tol=0.03):
        """Closed-loop move: world-frame translation and world-frame axis-angle rotation.
        Both channels achieve ~TRACK (0.38-0.4) of the commanded delta per step."""
        target = np.asarray(target, float)
        it = 0
        while it < max_iter:
            p = self.pos()
            e = target - p
            dist = float(np.linalg.norm(e))
            er = self.rot_err(yaw)
            rmax = float(np.linalg.norm(er))
            if dist < tol and (rmax < rot_tol or it > 40):
                return True
            d = e * 0.75
            nrm = np.linalg.norm(d)
            if nrm > vmax:
                d = d * vmax / nrm
            ra = er * 0.6
            rn = np.linalg.norm(ra)
            if rn > ROT_STEP:
                ra = ra * ROT_STEP / rn
            row = list(d / (POS_SCALE * TRACK)) + list(ra / (ROT_SCALE * TRACK)) + [self.grip]
            row = [float(np.clip(x, -1, 1)) for x in row]
            n = 1
            if chunk > 1 and dist > 4 * vmax and rmax < 0.05:
                n = int(min(chunk, dist / vmax / 2))
            self.step([row] * max(1, n))
            it += max(1, n)
        log(f'move_to {name}: not converged err={np.round(target - self.pos(), 4).tolist()} '
            f'rot_err={np.round(self.rot_err(yaw), 3).tolist()}')
        return False

    def hold(self, n, grip):
        self.grip = grip
        self.step([[0, 0, 0, 0, 0, 0, grip]] * n)


# ---------------------------------------------------------------------------- video

def find_manifest(episode_id, wait_s=30.0):
    t_end = time.time() + wait_s
    while True:
        cands = []
        for mp in glob.glob(os.path.join(RUNS, '*', 'frames', 'sequence_*', 'manifest.json')):
            try:
                cands.append((os.path.getmtime(mp), mp))
            except OSError:
                pass
        cands.sort(reverse=True)
        fallback = None
        for _, mp in cands:
            try:
                with open(mp) as f:
                    man = json.load(f)
            except Exception:
                continue
            frames = man.get('frames') or []
            if not any(fr.get('phase') == 'demo' for fr in frames):
                continue
            eid = (man.get('transition') or {}).get('episode_id')
            if episode_id and eid == episode_id:
                return mp, man
            if fallback is None:
                fallback = (mp, man)
        if fallback is not None and (time.time() > t_end or not episode_id):
            log('manifest: no episode-id match; using newest video manifest', fallback[0])
            return fallback
        if time.time() > t_end:
            return None, None
        time.sleep(1.0)


def load_video(mp, man):
    d = os.path.dirname(mp)
    frs = man.get('frames') or []
    demo = [fr for fr in frs if fr.get('phase') == 'demo']
    rest = [fr for fr in frs if fr.get('phase') != 'demo']
    seq = demo + rest[:1]
    frames, states = [], []
    for fr in seq:
        idx = fr.get('frame_index')
        p = os.path.join(d, f'frame_{idx:06d}_front_rgb.png')
        im = cv2.imread(p, cv2.IMREAD_COLOR)
        if im is None:
            continue
        frames.append(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        states.append(fr.get('state'))
    return frames, states


# ---------------------------------------------------------------------------- task logic

def locate_target(robot, slot_uv):
    """Refine the answer slot with the ring blob nearest to it in the current front image."""
    uv = np.array(slot_uv, float)
    if robot.front is not None:
        bl = vidan.ring_blobs(robot.front, 60)
        if len(bl):
            d = np.hypot(bl[:, 0] - uv[0], bl[:, 1] - uv[1])
            j = int(np.argmin(d))
            if d[j] < 10:
                uv = bl[j, :2]
    w = P.pix2world(uv[0], uv[1], 0.0)[:2]
    return w, uv


def nearest_yaw(cube_yaw, cur_yaw):
    best = None
    for k in range(-4, 5):
        y = cube_yaw + k * np.pi / 2
        if best is None or abs(wrap(y - cur_yaw)) < abs(wrap(best - cur_yaw)):
            best = y
    return wrap(best)


def go_home_view(robot):
    """Move the arm out of the front camera's way (high and back) and observe."""
    p = robot.pos()
    robot.move_to([p[0], p[1], max(p[2], Z_CARRY)], tol=0.01, name='rise', chunk=3)
    robot.move_to([-0.06, 0.0, 0.40], yaw=0.0, tol=0.015, name='home', chunk=4, vmax=0.015)
    robot.hold(2, robot.grip)


def save_wrist(robot, tag):
    try:
        if robot.wrist_png:
            with open(os.path.join(OUT, f'vpb_wrist_{tag}_{robot.steps}.png'), 'wb') as f:
                f.write(base64.b64decode(robot.wrist_png))
    except Exception:
        pass


def detect_cube(robot, col):
    cb = P.find_cube(robot.front, col) if robot.front is not None else None
    if cb is None:
        log('cube not found in front view')
        return None, []
    others = [c for c in P.all_cubes(robot.front)
              if np.linalg.norm(c['world'] - cb['world']) > 0.02]
    return cb, others


def pick(robot, col, cb, others):
    xy = cb['world']
    y0 = nearest_yaw(cb['yaw'], robot.yaw())
    yaw = y0
    c0 = P.finger_clearance(xy, y0, others)
    c1 = P.finger_clearance(xy, wrap(y0 + np.pi / 2), others)
    if c0 < 0.045 and c1 > c0 + 0.01:
        yaw = nearest_yaw(wrap(y0 + np.pi / 2), robot.yaw())
    log(f'pick {col} at {np.round(xy, 4).tolist()} cube_yaw={np.degrees(cb["yaw"]):.1f} '
        f'grip_yaw={np.degrees(yaw):.1f} clear={c0:.3f}/{c1:.3f}')
    robot.grip = -1.0
    p = robot.pos()
    if p[2] < Z_HOVER - 0.01:
        robot.move_to([p[0], p[1], Z_HOVER], tol=0.01, name='rise0')
    robot.move_to([xy[0], xy[1], Z_HOVER], yaw=yaw, tol=0.004, name='hover', chunk=3)
    robot.move_to([xy[0], xy[1], 0.06], yaw=yaw, tol=0.004, vmax=0.015, name='descend1')
    robot.move_to([xy[0], xy[1], Z_GRASP], yaw=yaw, tol=0.003, vmax=0.008, name='descend2')
    save_wrist(robot, 'pregrasp')
    robot.hold(12, 1.0)
    w = robot.width()
    robot.move_to([xy[0], xy[1], Z_CARRY], yaw=yaw, tol=0.01, vmax=0.012, name='lift')
    w2 = robot.width()
    log(f'grasp widths {w:.4f} -> {w2:.4f}')
    return w2 > 0.012


def place(robot, txy):
    yaw = robot.yaw()
    robot.move_to([txy[0], txy[1], Z_CARRY], yaw=yaw, tol=0.004, vmax=0.015, name='carry', chunk=2)
    robot.move_to([txy[0], txy[1], 0.06], yaw=yaw, tol=0.003, vmax=0.012, name='lower1')
    robot.move_to([txy[0], txy[1], Z_PLACE], yaw=yaw, tol=0.003, vmax=0.006, name='lower2')
    robot.hold(8, -1.0)
    p = robot.pos()
    robot.move_to([p[0], p[1], Z_CARRY], tol=0.01, vmax=0.015, name='retreat')


def run(ctx):
    robot = Robot(ctx)
    robot.observe()
    meta = robot.meta
    instr = meta.get('instruction', '')
    eid = meta.get('episode_id')
    log('instruction:', instr, 'episode', eid, 'state', np.round(robot.state, 4).tolist())
    log('limits', meta.get('episode_limits'))
    col, when, order = P.parse_instruction(instr)
    log('parsed:', col, when, order)
    if col is None:
        col = 'red'
    front0 = robot.front.copy() if robot.front is not None else None
    try:
        if front0 is not None:
            os.makedirs(OUT, exist_ok=True)
            cv2.imwrite(os.path.join(OUT, 'vpb_front0.png'), cv2.cvtColor(front0, cv2.COLOR_RGB2BGR))
    except Exception:
        pass

    slot_uv = None
    try:
        mp, man = None, None
        try:
            fp = (meta.get('frame_sequence') or {}).get('manifest_path')
            if fp:
                cand = fp if os.path.isabs(fp) else os.path.join('/workspace', fp)
                for _ in range(20):
                    if os.path.exists(cand):
                        break
                    time.sleep(1.0)
                with open(cand) as f:
                    m0 = json.load(f)
                if any(fr.get('phase') == 'demo' for fr in (m0.get('frames') or [])):
                    mp, man = cand, m0
        except Exception as ex:
            log('reply manifest_path unusable:', repr(ex))
        if mp is None:
            mp, man = find_manifest(eid)
        log('manifest:', mp)
        if mp:
            frames, states = load_video(mp, man)
            log(f'video: {len(frames)} frames, states {sum(s is not None for s in states)}')
            if frames:
                slot_uv, info, why = vidan.answer(frames, states, col, when, order, log=log)
                log('answer:', slot_uv, why)
    except EpisodeOver:
        raise
    except Exception as ex:
        log('video analysis failed:', repr(ex), traceback.format_exc())
    if slot_uv is None:
        bl = vidan.ring_blobs(front0, 100) if front0 is not None else []
        if len(bl):
            slot_uv = (bl[0][0], bl[0][1])
            log('NO ANSWER: guessing first ring', slot_uv)
        else:
            log('NO ANSWER and no rings; giving up')
            return
    txy, tuv = locate_target(robot, slot_uv)
    log(f'target slot uv {np.round(tuv, 1).tolist()} world {np.round(txy, 4).tolist()}')

    for attempt in range(4):
        if attempt > 0:
            go_home_view(robot)
        cb, others = detect_cube(robot, col)
        if cb is None:
            go_home_view(robot)
            cb, others = detect_cube(robot, col)
            if cb is None:
                break
        dist = float(np.linalg.norm(cb['world'] - txy))
        log(f'attempt {attempt}: cube at {np.round(cb["world"], 4).tolist()} dist to target {dist:.4f}')
        if attempt > 0 and dist < 0.012:
            log('cube already on target')
            break
        ok = pick(robot, col, cb, others)
        if not ok:
            log('grasp failed; retrying')
            robot.hold(3, -1.0)
            continue
        place(robot, txy)
        go_home_view(robot)
        cb2, _ = detect_cube(robot, col)
        if cb2 is not None:
            d2 = float(np.linalg.norm(cb2['world'] - txy))
            log(f'after place: cube at {np.round(cb2["world"], 4).tolist()} dist {d2:.4f}')
            if d2 < 0.015:
                break
    log(f'done: steps={robot.steps} ended={robot.ended}')


def main(ctx):
    try:
        run(ctx)
    except EpisodeOver:
        log('episode over')
    except Exception as ex:
        log('controller error:', repr(ex), traceback.format_exc())

"""VideoPlaceButton controller (RoboMME-Plus, plus_* tools).

1. Instruction -> cube colour, before/after the button press, ordinal ("first placed after").
2. Conditioning video (frame manifest with per-frame robot state + front RGB):
   gripper events give the cube placements and the button press; ring tracking gives the
   pairwise target swaps; the answer target is followed through the swaps to its final slot.
3. Pick the cube (front-camera localisation, yaw from its top face) and place it on that target.
"""
import base64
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
import events as EV  # noqa: E402

OUT = '/workspace/output'
LOGF = None
T0 = time.time()

Z_HOVER = 0.11
Z_GRASP = 0.018
Z_CARRY = 0.13
Z_PLACE = 0.020
MAX_STEP = 0.02      # metres per control step for empty moves
CARRY_STEP = 0.012   # metres per control step while holding the cube
POS_SCALE = 0.05
ROT_SCALE = 0.5
WALL_LIMIT = 3900.0  # seconds (episode timeout 4500 s incl. startup)
R_HOME = np.diag([1.0, -1.0, -1.0])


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


def yaw_of(R):
    return float(np.arctan2(R[1, 0], R[0, 0]))


def Rz(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def rotvec_to_R(v):
    v = np.asarray(v, float)
    th = np.linalg.norm(v)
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


def quat_wxyz_to_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def decode(reply):
    meta, images = {}, {}
    content = reply.get('content', []) if isinstance(reply, dict) else []
    for b in content:
        if isinstance(b, dict) and b.get('type') == 'text' and not meta:
            try:
                meta = json.loads(b.get('text', ''))
            except Exception:
                pass
    sc = reply.get('structuredContent') if isinstance(reply, dict) else None
    if not meta and isinstance(sc, dict):
        meta = sc
    for att in meta.get('attachments', []) or []:
        try:
            idx = att.get('content_index')
            b = content[idx]
            if b.get('type') != 'image':
                continue
            raw = base64.b64decode(b.get('data', ''))
            arr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
            if arr is None:
                continue
            if att.get('kind') == 'rgb':
                if arr.ndim == 3 and arr.shape[2] == 4:
                    arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2RGB)
                elif arr.ndim == 3:
                    arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
            images[(att.get('camera'), att.get('kind'))] = arr
        except Exception:
            pass
    if not images:  # fallback: first image block is front rgb
        imgs = [b for b in content if isinstance(b, dict) and b.get('type') == 'image']
        if imgs:
            try:
                arr = cv2.imdecode(np.frombuffer(base64.b64decode(imgs[0]['data']), np.uint8), cv2.IMREAD_COLOR)
                images[('front', 'rgb')] = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
            except Exception:
                pass
    return meta, images


class Robot:
    def __init__(self, ctx):
        self.ctx = ctx
        self.meta = {}
        self.front = None
        self.state = None
        self.ended = False
        self.steps = 0
        self.grip_cmd = -1.0
        self.remaining = None
        self.first_meta = None

    def _absorb(self, reply):
        meta, images = decode(reply)
        if meta:
            self.meta = meta
            if self.first_meta is None:
                self.first_meta = meta
            st = meta.get('state')
            if isinstance(st, list) and len(st) >= 8:
                self.state = np.array(st[:8], float)
            if meta.get('episode_ended'):
                self.ended = True
            lim = meta.get('episode_limits') or {}
            if 'remaining_episode_steps' in lim:
                self.remaining = lim['remaining_episode_steps']
            if meta.get('task_complete'):
                log('task_complete flag seen')
        if ('front', 'rgb') in images:
            self.front = images[('front', 'rgb')]
        return meta

    def observe(self):
        return self._absorb(self.ctx.call('plus_observe'))

    def calibrate(self):
        try:
            cp = self.meta['camera_poses']['front']
            Kf = np.array(self.meta['camera_intrinsics']['front']['matrix'], float)
            Rgl = quat_wxyz_to_R(cp['quaternion_wxyz'])
            p = np.array(cp['position_m'], float)
            Rcv = Rgl @ np.diag([1.0, -1.0, -1.0])
            E = np.c_[Rcv.T, -Rcv.T @ p]
            dev = np.abs(E - P.E).max()
            log(f'front calibration from reply; max deviation from default {dev:.4f}')
            P.set_calibration(Kf, E)
        except Exception as ex:
            log('calibration from reply failed, using default', repr(ex))

    def pose(self):
        p = self.state[:3].copy()
        R = rotvec_to_R(self.state[3:6])
        return p, R, yaw_of(R)

    def width(self):
        return float(self.state[6] + self.state[7])

    def step(self, rows):
        if self.ended:
            raise EpisodeOver()
        if time.time() - T0 > WALL_LIMIT:
            log('wall-clock guard reached; stopping')
            raise EpisodeOver()
        if self.remaining is not None and self.remaining <= 2:
            log('step budget exhausted')
            raise EpisodeOver()
        rows = [[float(np.clip(x, -1, 1)) for x in r] for r in rows]
        if self.remaining is not None:
            rows = rows[:max(1, int(self.remaining) - 1)]
        r = self.ctx.call('plus_step', actions=rows)
        self.steps += len(rows)
        self._absorb(r)
        if self.ended:
            raise EpisodeOver()

    def move_to(self, target, yaw=None, grip=None, tol=0.004, yaw_tol=0.03, max_iter=80, vmax=MAX_STEP,
                chunk=1, name=''):
        target = np.asarray(target, float)
        if grip is not None:
            self.grip_cmd = grip
        it = 0
        while it < max_iter:
            p, R, cy = self.pose()
            e = target - p
            dist = float(np.linalg.norm(e))
            Rd = Rz(yaw if yaw is not None else cy) @ R_HOME
            rot = rotvec(Rd @ R.T)
            if dist < tol and (np.abs(rot).max() < yaw_tol or it >= 30):
                if it >= 30 and np.abs(rot).max() >= yaw_tol:
                    log(f'move_to {name}: orientation not converged (rot err {np.round(rot, 3).tolist()})')
                return True
            gain = 1.0 if dist > 0.02 else 0.65
            d = e * gain
            nrm = np.linalg.norm(d)
            if nrm > vmax:
                d = d * vmax / nrm
            rr = np.clip(rot * 0.8, -0.25, 0.25)
            row = list(d / POS_SCALE) + list(rr / ROT_SCALE) + [self.grip_cmd]
            n = 1
            if chunk > 1 and dist > 3 * vmax:
                n = min(chunk, int(dist / vmax) - 1)
            self.step([row] * max(1, n))
            it += max(1, n)
        p, R, cy = self.pose()
        log(f'move_to {name}: not converged, err={np.round(target - p, 4).tolist()}')
        return False

    def hold(self, n, grip):
        self.grip_cmd = grip
        self.step([[0, 0, 0, 0, 0, 0, grip]] * n)


# ----------------------------------------------------------------------------
def nearest_yaw(cube_yaw, cur_yaw):
    best = None
    for k in range(-4, 5):
        y = cube_yaw + k * np.pi / 2
        d = abs((y - cur_yaw + np.pi) % (2 * np.pi) - np.pi)
        if -np.pi / 2 - 1e-6 <= y <= np.pi / 2 + 1e-6 and (best is None or d < best[0]):
            best = (d, y)
    return best[1] if best else cube_yaw


def find_cube_now(robot, col):
    robot.observe()
    return P.find_cube(robot.front, col) if robot.front is not None else None


def pick(robot, col, cb):
    cx, cy = cb['world']
    p, R, cur_yaw = robot.pose()
    gy = nearest_yaw(cb['yaw'], cur_yaw)
    try:
        others = [c for c in P.all_cubes(robot.front) if np.linalg.norm(c['world'] - cb['world']) > 0.015]
        alt = nearest_yaw(cb['yaw'] + np.pi / 2, cur_yaw + np.pi / 2)
        c0 = P.finger_clearance(cb['world'], gy, others)
        c1 = P.finger_clearance(cb['world'], alt, others)
        log(f'finger clearance yaw {np.degrees(gy):.1f}: {c0:.3f}  alt {np.degrees(alt):.1f}: {c1:.3f}')
        if c0 < 0.05 and c1 > c0 + 0.005:
            gy = alt
    except Exception as ex:
        log('clearance check failed', repr(ex))
    log(f'pick: cube world ({cx:.4f},{cy:.4f}) yaw {np.degrees(cb["yaw"]):.1f} -> gripper yaw {np.degrees(gy):.1f}')
    robot.move_to([p[0], p[1], max(p[2], Z_HOVER)], yaw=None, grip=-1.0, tol=0.01, name='rise')
    robot.move_to([cx, cy, Z_HOVER], yaw=gy, grip=-1.0, tol=0.004, chunk=3, max_iter=200, name='hover')
    robot.move_to([cx, cy, Z_HOVER - 0.05], yaw=gy, grip=-1.0, tol=0.004, vmax=0.02, name='descend1')
    robot.move_to([cx, cy, Z_GRASP], yaw=gy, grip=-1.0, tol=0.003, vmax=0.012, max_iter=40, name='descend2')
    robot.hold(12, 1.0)
    robot.move_to([cx, cy, Z_CARRY], yaw=None, grip=1.0, tol=0.008, vmax=CARRY_STEP, name='lift')
    w = robot.width()
    log(f'after lift: finger width {w:.4f}, tcp {np.round(robot.state[:3], 4).tolist()}')
    return 0.01 < w < 0.07


def place(robot, txy):
    tx, ty = txy
    log(f'place at ({tx:.4f},{ty:.4f})')
    robot.move_to([tx, ty, Z_CARRY], yaw=None, grip=1.0, tol=0.004, vmax=CARRY_STEP, chunk=2, max_iter=250,
                  name='carry')
    robot.move_to([tx, ty, Z_PLACE + 0.03], yaw=None, grip=1.0, tol=0.004, vmax=0.01, name='lower1')
    robot.move_to([tx, ty, Z_PLACE], yaw=None, grip=1.0, tol=0.003, vmax=0.008, max_iter=30, name='lower2')
    robot.hold(8, -1.0)
    robot.move_to([tx, ty, 0.15], yaw=None, grip=-1.0, tol=0.01, vmax=0.02, name='retreat')


def locate_target(robot, uv, wxy):
    cur = P.detect_targets(robot.front) if robot.front is not None else []
    best = None
    for t in cur:
        d = np.hypot(t['u'] - uv[0], t['v'] - uv[1])
        if best is None or d < best[0]:
            best = (d, t)
    if best is not None and best[0] < 8:
        log(f'answer target in current view px ({best[1]["u"]:.1f},{best[1]["v"]:.1f}) d={best[0]:.1f}')
        return np.array(best[1]['world'])
    log(f'answer target not re-detected (best {None if best is None else round(best[0], 1)}); using video slot')
    return np.asarray(wxy, float)


def get_manifest(robot):
    fs = (robot.first_meta or {}).get('frame_sequence') or (robot.meta or {}).get('frame_sequence') or {}
    hint = fs.get('manifest_path')
    for m in EV.find_manifests(hint):
        try:
            js = json.load(open(m))
            if any(str(f.get('phase')) == 'demo' for f in js.get('frames', [])):
                return m
        except Exception:
            continue
    return None


def run(ctx):
    robot = Robot(ctx)
    robot.observe()
    meta = robot.meta
    log('observe meta keys', sorted(meta.keys()))
    instr = meta.get('instruction') or ''
    log(f'instruction: {instr!r}; state {None if robot.state is None else np.round(robot.state, 4).tolist()}')
    robot.calibrate()
    man = get_manifest(robot)
    log('manifest', man)
    res = EV.analyse(man, instr, log=log) if man else {'ok': False, 'why': 'no manifest'}
    col = res.get('col') or EV.parse_instruction(instr)[0] or 'red'
    try:
        os.makedirs(OUT, exist_ok=True)
        json.dump({k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in res.items()
                   if k in ('ok', 'why', 'col', 'when', 'ordinal', 'slot', 'uv_end', 'world_end', 'swaps', 'n_targets')},
                  open(os.path.join(OUT, 'vpb_analysis.json'), 'w'), default=str)
    except Exception as ex:
        log('could not save analysis', repr(ex))
    if res.get('ok'):
        txy = locate_target(robot, res['uv_end'], res['world_end'])
    else:
        log('video analysis failed:', res.get('why'))
        cur = P.detect_targets(robot.front) if robot.front is not None else []
        if not cur:
            log('no target visible; giving up')
            return
        txy = np.array(cur[0]['world'])
        log('guessing target', np.round(txy, 3).tolist())
    log('answer target world', np.round(txy, 4).tolist(), 'colour', col)
    for attempt in range(4):
        cb = find_cube_now(robot, col)
        if cb is None:
            log('cube not visible; moving arm up/away')
            robot.move_to([-0.06, 0.0, 0.35], yaw=None, grip=-1.0, tol=0.02, chunk=3, name='away')
            cb = find_cube_now(robot, col)
            if cb is None:
                log('cube still not visible')
                return
        d = np.linalg.norm(cb['world'] - txy)
        log(f'attempt {attempt}: cube at {np.round(cb["world"], 4).tolist()} ({cb["u"]:.1f},{cb["v"]:.1f}) '
            f'dist to target {d * 1000:.1f} mm, steps used {robot.steps}, remaining {robot.remaining}')
        if attempt > 0 and d < 0.012:
            log('cube rests on the answer target')
            break
        ok = pick(robot, col, cb)
        if not ok:
            log('grasp failed; reopening and retrying')
            robot.hold(4, -1.0)
            robot.move_to([cb['world'][0], cb['world'][1], 0.25], yaw=None, grip=-1.0, tol=0.02, name='regrasp-up')
            robot.move_to([-0.06, 0.0, 0.35], yaw=None, grip=-1.0, tol=0.02, chunk=3, name='away')
            continue
        place(robot, txy)
        robot.move_to([-0.06, 0.0, 0.35], yaw=None, grip=-1.0, tol=0.03, chunk=3, name='clear')
    log('done; steps used', robot.steps)


def main(ctx):
    try:
        run(ctx)
    except EpisodeOver:
        log('episode ended')
    except Exception as ex:
        log('ERROR', repr(ex))
        log(traceback.format_exc())
    finally:
        log('controller exit')
        try:
            if LOGF:
                LOGF.flush()
        except Exception:
            pass

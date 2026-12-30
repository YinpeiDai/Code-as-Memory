"""VideoUnmask controller (v1, built offline from 25 demonstrations; never run live).

Pipeline (transition table):
  PERCEIVE_VIDEO  -> cube xy per colour from conditioning-video frames (front/wrist ray-plane)
                     fail: fall back to containers seen now (guess)          -> PLAN
  PLAN            -> target colours from instruction, target xy per colour
  for each target:
    REFINE        -> container centre + yaw from front pixel_to_position on a window
                     (fail: keep video xy, yaw 0)
    APPROACH      -> hover at HOVER_Z, aligned yaw, gripper open
    DESCEND/GRASP -> z GRASP_Z, close; fingers < MISS_F => miss -> retry (lower, re-refine), max 2
    LIFT          -> z LIFT_Z holding
    if more targets: PUT_BACK (z PLACE_Z, open, rise) -> next target
  END             -> hold, return (also return whenever episode_ended)
"""
import json
import math
import os
import time
import traceback

import numpy as np
import cv2

import percep
import obs as O
import video

VERSION = 'unmask-v1'

# Tunables (from demos; see memory/PROGRESS.md)
HOME = np.array([-0.0605, 0.0, 0.5211])
HOVER_Z = 0.16         # expert hovered at ~0.19-0.20 before descending
GRASP_Z = 0.062        # expert grasps at tcp z 0.060-0.065 (top of container 0.075); 0.084+ misses
LIFT_Z = 0.20          # expert lifts to ~0.20
PLACE_Z = 0.066        # expert put the first container back at z ~0.066
TCP_OFFSET = np.array([-0.005, 0.0015])  # expert tcp minus estimated container centre (demo mean)
MISS_F = 0.006         # finger pos when holding ~0.0183, empty close -> 0.0
POS_SCALE = 0.05
ROT_SCALE = 0.5
OPEN, CLOSE = -1.0, 1.0
OUT_DIR = '/workspace/output'


def log(*a):
    print('[%s %.1f]' % (VERSION, time.time() - T0), *a, flush=True)


T0 = time.time()


def rz(t):
    c, s = math.cos(t), math.sin(t)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


R_DOWN = np.array([[1.0, 0, 0], [0, -1, 0], [0, 0, -1]])  # rotation by pi about x (home orientation)


class Ended(Exception):
    pass


class Robot:
    def __init__(self, ctx):
        self.ctx = ctx
        self.state = None
        self.step_id = None
        self.est = None  # dead-reckoned pose when the state cannot be parsed
        self.est_rot = R_DOWN.copy()
        self.steps_used = 0
        self.ended = False
        self.complete = False
        self.last_reply = None
        self.grip_cmd = OPEN

    def _absorb(self, reply):
        objs = O.text_json(reply)
        self.last_reply = reply
        st = O.get_state(objs)
        if st is not None and np.all(np.isfinite(st[:6])):
            self.state = st
            self.est = st[:3].copy()
            self.est_rot = cv2.Rodrigues(st[3:6].reshape(3, 1))[0]
        sid = O.get_step_id(objs)
        if sid is not None:
            self.step_id = sid
        if O.ended(objs):
            self.ended = True
        if O.complete(objs):
            self.complete = True
        return objs

    def observe(self):
        r = self.ctx.call('robomme_observe')
        self._absorb(r)
        return r

    def pose(self):
        if self.state is not None:
            return self.state[:3].copy(), cv2.Rodrigues(self.state[3:6].reshape(3, 1))[0]
        if self.est is None:
            self.est = HOME.copy()
        return self.est.copy(), self.est_rot.copy()

    def fingers(self):
        if self.state is None or not np.all(np.isfinite(self.state[6:8])):
            return None
        return float(np.mean(np.abs(self.state[6:8])))

    def step(self, rows):
        if self.ended:
            raise Ended()
        rows = [[float(np.clip(x, -1, 1)) for x in r] for r in rows]
        r = self.ctx.call('robomme_step', actions=rows)
        self.steps_used += len(rows)
        old = self.state
        self.state = None
        objs = self._absorb(r)
        if self.state is None:
            # reply had no state: observe (no physics) to get it; else dead-reckon
            try:
                self.observe()
            except Exception as e:
                log('observe after step failed', e)
            if self.state is None:
                for row in rows:
                    self.est = (self.est if self.est is not None else HOME.copy()) + np.array(row[:3]) * POS_SCALE
                    self.est_rot = cv2.Rodrigues(np.array(row[3:6]).reshape(3, 1) * ROT_SCALE)[0] @ self.est_rot
        if self.ended:
            log('episode ended; complete=', self.complete)
            raise Ended()
        return r

    def move_to(self, target, yaw, grip, tol=0.004, rtol=0.03, max_step=0.03, max_rot=0.25, budget=60):
        target = np.asarray(target, float)
        Rdes = rz(yaw) @ R_DOWN
        used = 0
        while used < budget:
            if self.state is None:  # dead reckoning: keep steps small enough to be tracked
                max_step, max_rot = min(max_step, 0.008), min(max_rot, 0.08)
            p, R = self.pose()
            e = target - p
            rv = cv2.Rodrigues(Rdes @ R.T)[0].ravel()
            d, a = np.linalg.norm(e), np.linalg.norm(rv)
            if d < tol and a < rtol:
                return True
            n = int(max(1, min(4, math.ceil(max(d / max_step, a / max_rot)))))
            row = list(e / n / POS_SCALE) + list(rv / n / ROT_SCALE) + [grip]
            # near the goal use single closed-loop steps
            k = n if d > 0.02 else 1
            self.step([row] * k)
            used += k
        p, R = self.pose()
        log('move_to budget exhausted, err', np.round(target - p, 4))
        return False

    def hold(self, grip, n):
        p, R = self.pose()
        self.step([[0, 0, 0, 0, 0, 0, grip]] * n)


def wrap_yaw(y):
    return float(percep.wrap90(y))


def query_points(robot, camera, pixels):
    """World points for pixels via robomme_pixel_to_position (chunks of 32)."""
    out = []
    for i in range(0, len(pixels), 32):
        chunk = pixels[i:i + 32]
        sel = [{'camera': camera, 'u': float(u), 'v': float(v)} for (u, v) in chunk]
        args = {'selections': sel, 'depth_window_radius': 0}
        if robot.step_id is None:
            try:
                robot.step_id = O.get_step_id(O.text_json(robot.ctx.call('robomme_status')))
            except Exception:
                pass
        if robot.step_id is not None:
            args['observation_step_id'] = int(robot.step_id)
        try:
            r = robot.ctx.call('robomme_pixel_to_position', **args)
        except Exception as e:
            if 'observation_step_id' not in args:
                raise
            log('pixel_to_position error', str(e)[:300])
            raise
        pts = O.parse_points(r, len(chunk))
        if i == 0:
            try:
                log('p2p sample reply', json.dumps(O.text_json(r))[:600])
            except Exception:
                pass
        if pts is None:
            pts = [None] * len(chunk)
        out.extend(pts)
    return out


def refine_container(robot, xy):
    """Container centre and yaw near xy from the front depth. None on failure."""
    try:
        robot.observe()
        px = percep.window_pixels(xy, half=11)
        pts = query_points(robot, 'front', px)
        res = percep.container_from_points(pts, xy)
        log('refine', np.round(xy, 4), '->', None if res is None else np.round(res, 4))
        if res is None:
            return None
        cx, cy, yaw, n, w, h = res
        if np.hypot(cx - xy[0], cy - xy[1]) > 0.02 or not (0.03 < w < 0.05 and 0.03 < h < 0.05):
            log('refine rejected (offset or size)')
            # still trust yaw if the size looks right
            if 0.03 < w < 0.05 and 0.03 < h < 0.05:
                return (xy[0], xy[1], yaw)
            return None
        return (cx, cy, yaw)
    except Ended:
        raise
    except Exception as e:
        log('refine failed', e)
        return None


def detect_containers_now(robot):
    """Fallback without video: container centres from the current front image."""
    try:
        r = robot.observe()
        ims = O.split_rgb(r, classify=video.classify_cam)
        im = ims.get('front')
        if im is None:
            return []
        bl, lab = percep.find_containers_front(im, min_area=20, vmax=230)
        px = [(int(round(b['u'])), int(round(b['v']))) for b in bl][:32]
        pts = query_points(robot, 'front', px)
        cents = []
        for b, p in zip(bl, pts):
            if p is None:
                p = percep.ray_plane(b['u'], b['v'], 0.06)
            if abs(p[0]) > 0.35 or abs(p[1]) > 0.35:
                continue
            if any(np.hypot(p[0] - c[0], p[1] - c[1]) < 0.035 for c in cents):
                continue
            cents.append((float(p[0]), float(p[1])))
        log('containers now', cents)
        return cents
    except Ended:
        raise
    except Exception as e:
        log('detect containers failed', e)
        return []


def pick(robot, xy, yaw, attempt_z=GRASP_Z):
    """Approach, grasp and lift. Returns True when the fingers report a held object."""
    g = np.array(xy) + TCP_OFFSET
    robot.move_to([g[0], g[1], HOVER_Z], yaw, OPEN, tol=0.006, max_step=0.04, budget=60)
    robot.move_to([g[0], g[1], HOVER_Z], yaw, OPEN, tol=0.003, rtol=0.02, budget=20)
    robot.move_to([g[0], g[1], attempt_z + 0.03], yaw, OPEN, tol=0.004, max_step=0.025, budget=30)
    robot.move_to([g[0], g[1], attempt_z], yaw, OPEN, tol=0.003, max_step=0.01, budget=25)
    robot.hold(CLOSE, 8)
    f = robot.fingers()
    log('after close fingers', f, 'pose', np.round(robot.pose()[0], 4))
    if f is not None and f < MISS_F:
        return False
    robot.move_to([g[0], g[1], LIFT_Z], yaw, CLOSE, tol=0.01, max_step=0.02, budget=40)
    f = robot.fingers()
    log('after lift fingers', f, 'pose', np.round(robot.pose()[0], 4), 'complete', robot.complete)
    if f is not None and f < MISS_F:
        return False
    return True


def put_back(robot, xy, yaw):
    g = np.array(xy) + TCP_OFFSET
    robot.move_to([g[0], g[1], PLACE_Z + 0.03], yaw, CLOSE, tol=0.005, max_step=0.02, budget=40)
    robot.move_to([g[0], g[1], PLACE_Z], yaw, CLOSE, tol=0.004, max_step=0.01, budget=20)
    robot.hold(OPEN, 8)
    robot.move_to([g[0], g[1], HOVER_Z], yaw, OPEN, tol=0.01, max_step=0.03, budget=30)


def clear_view(robot):
    robot.move_to([HOME[0], HOME[1], 0.40], 0.0, OPEN, tol=0.02, rtol=0.1, max_step=0.04, budget=30)


def run(ctx):
    robot = Robot(ctx)
    first = None
    for i in range(4):
        try:
            first = robot.observe()
            break
        except Exception as e:
            log('initial observe failed', i, str(e)[:300])
            time.sleep(2)
    if first is None:
        first = {'content': []}
    objs = O.text_json(first)
    try:
        os.makedirs(OUT_DIR, exist_ok=True)
        with open(os.path.join(OUT_DIR, 'first_observe.json'), 'w') as fh:
            json.dump({'json': objs, 'blocks': [{k: (v if k != 'data' else len(v)) for k, v in b.items()}
                                                for b in first.get('content', []) if isinstance(b, dict)]},
                      fh, default=str)
    except Exception as e:
        log('dump failed', e)
    log('first observe keys', [list(o.keys())[:20] for o in objs if isinstance(o, dict)])
    log('state', robot.state, 'step_id', robot.step_id)
    instr = O.get_instruction(objs)
    status_objs = []
    st = None
    try:
        st = ctx.call('robomme_status')
        status_objs = O.text_json(st)
        log('robomme_status', json.dumps(status_objs)[:800])
        if not instr:
            instr = O.get_instruction(status_objs)
    except Exception as e:
        log('robomme_status failed', e)
    colors = O.parse_colors(instr)
    log('instruction', instr, 'colors', colors)

    # --- conditioning video ---
    frames = []
    try:
        frames = video.gather_frames([first, st] if st is not None else [first])
    except Exception as e:
        log('gather frames failed', e, traceback.format_exc())
    cubes = {}
    try:
        cubes = video.estimate_cubes(frames)
    except Exception as e:
        log('estimate cubes failed', e)

    if not colors:
        colors = ['red']  # nothing to go on; any guess
    targets = []
    guess_pool = None
    for c in colors[:2]:
        if c in cubes:
            targets.append((c, (cubes[c][0], cubes[c][1]), 'video'))
        else:
            if guess_pool is None:
                guess_pool = detect_containers_now(robot)
                # never re-pick a container already claimed for another colour
                known = [v for v in cubes.values()]
                guess_pool = [p for p in guess_pool
                              if all(np.hypot(p[0] - k[0], p[1] - k[1]) > 0.04 for k in known)]
            if guess_pool:
                p = guess_pool.pop(0)
                targets.append((c, p, 'guess'))
            else:
                log('no target for colour', c)
    log('targets', targets)

    # refine all targets before the arm occludes the front view
    plans = []
    for c, xy, src in targets:
        ref = refine_container(robot, xy)
        if ref is None:
            plans.append([c, np.array(xy, float), 0.0, src])
        else:
            plans.append([c, np.array(ref[:2]), wrap_yaw(ref[2]), src])
    log('plans', [(c, np.round(xy, 4).tolist(), round(y, 3), s) for c, xy, y, s in plans])

    for idx, (c, xy, yaw, src) in enumerate(plans):
        held = False
        z = GRASP_Z
        for attempt in range(3):
            try:
                held = pick(robot, xy, yaw, z)
            except Ended:
                raise
            except Exception as e:
                log('pick exception', e, traceback.format_exc())
                held = False
            if held:
                break
            log('grasp miss on', c, 'attempt', attempt)
            robot.hold(OPEN, 6)
            g = np.array(xy) + TCP_OFFSET
            robot.move_to([g[0], g[1], HOVER_Z], yaw, OPEN, tol=0.01, budget=30)
            clear_view(robot)
            ref = refine_container(robot, xy)
            if ref is not None:
                xy, yaw = np.array(ref[:2]), wrap_yaw(ref[2])
            z = GRASP_Z - 0.004 * (attempt + 1)
            if attempt == 1:
                yaw = wrap_yaw(yaw + math.pi / 4)  # change approach angle on the last try
        log('target', c, 'held', held, 'complete', robot.complete)
        if idx < len(plans) - 1:
            put_back(robot, xy, yaw)
    # final: hold the lifted container
    for _ in range(3):
        robot.hold(CLOSE, 10)
    log('done; complete', robot.complete, 'steps used', robot.steps_used)


def main(ctx):
    log('start')
    try:
        run(ctx)
    except Ended:
        log('ended')
    except Exception as e:
        log('fatal', e, traceback.format_exc())

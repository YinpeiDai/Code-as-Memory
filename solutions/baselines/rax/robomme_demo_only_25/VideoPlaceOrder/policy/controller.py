"""VideoPlaceOrder controller.

1. Read the instruction (cube colour, ordinal k).
2. Find the conditioning-video front frames; track the cube; ordered list of rings it rested on.
3. Pick the cube (left near HOME at video end) and place it on ring k.
"""
import json
import os
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import obsparse as op  # noqa: E402
import vision as vz  # noqa: E402
import video as vd  # noqa: E402

try:
    from scipy.spatial.transform import Rotation as Rot
except Exception:  # pragma: no cover
    Rot = None

OUT = '/workspace/output'
T0 = time.time()
WALL_LIMIT = 4000.0  # s, below the 4500 s episode limit

# corrections measured on 25 demonstrations (estimate - truth)
RING_BIAS = np.array([-0.0076, -0.0019])
CUBE_BIAS = np.array([0.003, -0.0015])

Z_SAFE = 0.15
Z_GRASP = 0.018
Z_PLACE = 0.025
INIT_POS = np.array([-0.06, 0.0, 0.521])


class Log:
    def __init__(self):
        os.makedirs(OUT, exist_ok=True)
        self.f = open(os.path.join(OUT, 'vpo_log.txt'), 'a')

    def __call__(self, *a):
        s = '[%7.1f] ' % (time.time() - T0) + ' '.join(str(x) for x in a)
        try:
            print(s, flush=True)
        except Exception:
            pass
        try:
            self.f.write(s + '\n'); self.f.flush()
        except Exception:
            pass


log = Log()


def save_json(name, obj):
    try:
        with open(os.path.join(OUT, name), 'w') as f:
            json.dump(obj, f, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    except Exception as e:
        log('save_json failed', name, e)


def strip_images(reply):
    out = []
    for b in op.blocks(reply):
        if isinstance(b, dict) and b.get('type') == 'text':
            out.append(b.get('text', '')[:20000])
        elif isinstance(b, dict):
            out.append({k: (v if k != 'data' else '<%d bytes>' % len(v)) for k, v in b.items()})
    return out


class EpisodeOver(Exception):
    pass


class Robot:
    def __init__(self, ctx):
        self.ctx = ctx
        self.state = None
        self.ended = False
        self.success = False
        self.grip_sign = 1.0  # multiply nominal (+1 close, -1 open) by this
        self.est_pos = INIT_POS.copy()
        self.steps = 0
        self.last_reply = None
        self.R0 = None
        self.nstate_fail = 0
        self.offset = np.zeros(3)

    # ---- low level
    def observe(self):
        r = self.ctx.call('robomme_observe')
        self.last_reply = r
        st = op.find_state(r)
        if st is not None:
            self.state = st
            self.est_pos = st['pos'].copy()
        if op.find_bool(r):
            self.ended = True
        if op.find_success(r):
            self.success = True
        return r

    def step(self, rows):
        if self.ended:
            raise EpisodeOver()
        if time.time() - T0 > WALL_LIMIT:
            raise EpisodeOver()
        rows = [[float(np.clip(x, -1, 1)) for x in r] for r in rows]
        r = self.ctx.call('robomme_step', actions=rows)
        self.steps += len(rows)
        self.last_reply = r
        st = op.find_state(r)
        if st is not None:
            self.state = st
            self.est_pos = st['pos'].copy()
        else:
            self.nstate_fail += 1
            for row in rows:
                self.est_pos = self.est_pos + 0.05 * np.array(row[:3])
            if self.nstate_fail <= 3 or self.nstate_fail % 10 == 0:
                # state missing from step reply: refresh via observe
                try:
                    self.observe()
                except Exception as e:
                    log('observe after step failed', e)
        if op.find_success(r):
            self.success = True
            log('task_complete reported')
        if op.find_bool(r):
            self.ended = True
            log('episode ended after', self.steps, 'steps')
        return r

    def pos(self):
        # world-frame position (state frame minus detected constant offset)
        return self.est_pos.copy() - self.offset

    def fingers(self):
        if self.state is None:
            return None
        f = self.state.get('fingers')
        if f is None or np.any(np.isnan(f)):
            return None
        return float(np.mean(f))

    def rot_err(self, yaw):
        """World-frame rotvec taking current orientation to Rz(yaw)*R0."""
        if Rot is None or self.state is None or self.R0 is None:
            return np.zeros(3)
        try:
            Rc = Rot.from_rotvec(self.state['rotvec'])
            Rd = Rot.from_rotvec([0, 0, yaw]) * self.R0
            e = (Rd * Rc.inv()).as_rotvec()
            return e
        except Exception:
            return np.zeros(3)

    # ---- motion primitives
    def move_to(self, target, grip, yaw=0.0, tol=0.006, max_steps=60, vmax=0.6, gain=0.8, batch=1, rtol=0.05):
        target = np.asarray(target, float)
        g = grip * self.grip_sign
        for i in range(max_steps):
            p = self.pos()
            err = target - p
            re = self.rot_err(yaw)
            if np.linalg.norm(err) < tol and np.linalg.norm(re) < rtol:
                return True
            d = np.clip(gain * err / 0.05, -vmax, vmax)
            dr = np.clip(0.8 * re / 0.5, -0.3, 0.3)
            self.step([list(d) + list(dr) + [g]] * batch)
        log('move_to: not converged', np.round(self.pos(), 3), 'target', np.round(target, 3))
        return False

    def hold(self, grip, n, yaw=0.0):
        g = grip * self.grip_sign
        p0 = self.pos()
        for i in range(n):
            err = p0 - self.pos()
            d = np.clip(0.5 * err / 0.05, -0.3, 0.3)
            dr = np.clip(0.8 * self.rot_err(yaw) / 0.5, -0.5, 0.5)
            self.step([list(d) + list(dr) + [g]])


def get_front(reply, log):
    """Pick the front RGB image among a reply's images."""
    ims = op.rgb_images(reply)
    best = None
    for idx, a in ims:
        s, t = vd.front_score(a)
        if best is None or s < best[0]:
            best = (s, t, a)
    if best is None:
        return None, None
    if best[0] > 15:
        log('warning: front image match poor', round(best[0], 1))
    return vd.to_front(best[2], best[1]), best[0]


def pixel_points(ctx, step_id, uvs, cam='front'):
    try:
        args = dict(selections=[{'camera': cam, 'u': float(u), 'v': float(v)} for u, v in uvs], depth_window_radius=1)
        if step_id is not None:
            args['observation_step_id'] = int(step_id)
        r = ctx.call('robomme_pixel_to_position', **args)
        pts = op.find_points(r)
        if len(pts) >= len(uvs):
            return pts[:len(uvs)], r
        return None, r
    except Exception as e:
        log('pixel_to_position failed', str(e)[:300])
        return None, None


def calib_check(ctx, robot, rings):
    """Compare fixed calibration with the tool's back-projection on ring pixels.
    Returns 'fixed' or 'tool' and per-ring tool points."""
    if not rings:
        return 'fixed', None
    sid = op.find_step_id(robot.last_reply)
    uvs = [(r['u'], r['v']) for r in rings]
    pts, raw = pixel_points(ctx, sid, uvs)
    if raw is not None:
        save_json('pixel_to_position_reply.json', strip_images(raw))
    if pts is None:
        return 'fixed', None
    d = [float(np.linalg.norm(p[:2] - r['xy'])) for p, r in zip(pts, rings)]
    zs = [float(p[2]) for p in pts]
    log('calib check: tool-vs-fixed xy dist', np.round(d, 3), 'z', np.round(zs, 3))
    if np.median(d) < 0.02 and all(abs(z) < 0.05 for z in zs):
        return 'fixed', pts
    if all(abs(z) < 0.05 for z in zs):
        return 'tool', pts
    return 'fixed', pts


def choose_target(order, k, rings_live, log):
    """Pick world xy of the k-th visited ring."""
    if order and k and len(order) >= k:
        t = np.array(order[k - 1])
    elif order and k:
        log('warning: only %d placements detected, k=%d; using last' % (len(order), k))
        t = np.array(order[-1])
    else:
        t = None
    return t


def main(ctx):
    try:
        _main(ctx)
    except Exception as e:
        log('FATAL', repr(e), traceback.format_exc()[-3000:])


def _main(ctx):
    log('controller start')
    t_start = time.time()
    robot = Robot(ctx)
    try:
        st = ctx.call('robomme_status')
        save_json('status_reply.json', strip_images(st))
    except Exception as e:
        st = None
        log('status failed', e)
    obs = robot.observe()
    save_json('observe0.json', strip_images(obs))
    instr = op.find_instruction(obs) or (op.find_instruction(st) if st else None)
    color, k = op.parse_instruction(instr)
    log('instruction:', instr, '->', color, k)
    if color is None:
        color = 'blue'
    if k is None:
        k = 1
    if robot.state is not None and Rot is not None:
        try:
            R = Rot.from_rotvec(robot.state['rotvec'])
            # gripper pointing down with yaw removed
            yaw0 = 0.0
            robot.R0 = Rot.from_rotvec([np.pi, 0, 0])
            ang = (robot.R0 * R.inv()).magnitude()
            log('initial state', np.round(robot.state['pos'], 3), np.round(robot.state['rotvec'], 3), 'fingers', robot.state['fingers'], 'deviation from down %.3f rad' % ang)
            off = robot.state['pos'] - INIT_POS
            if np.linalg.norm(off) > 0.2 and np.linalg.norm(robot.state['pos'] - np.array([-0.004, 0.0, 0.2])) > 0.1:
                robot.offset = off
                log('WARNING: initial position differs from demos; assuming frame offset', np.round(off, 3))
            if ang > 0.3:
                robot.R0 = R  # unexpected base orientation: keep the current one
        except Exception as e:
            log('R0 failed', e)
    else:
        log('no state parsed; open-loop position estimate')

    front0, sc = get_front(obs, log)

    # ---- video
    strings = op.find_strings(obs) + (op.find_strings(st) if st else [])
    try:
        frames, info = vd.discover_frames(log, extra_strings=strings, t_start=t_start + 5)
    except Exception as e:
        log('discover_frames failed', repr(e), traceback.format_exc()[-1500:])
        frames, info = [], {}
    if not frames:
        frames = vd.frames_from_reply(op.rgb_images(obs), log)
        info = {'source': 'observe-inline', 'n': len(frames)}
    log('video frames:', len(frames), json.dumps({k_: v for k_, v in info.items() if k_ != 'dirs'}, default=str)[:600])
    try:
        order, rings_v, dbg = vz.placement_order(frames, color) if frames else ([], [], {})
    except Exception as e:
        log('placement_order failed', repr(e), traceback.format_exc()[-1500:])
        order, rings_v, dbg = [], [], {}
    log('placement order (raw):', [np.round(o, 3).tolist() for o in order], 'dbg', dbg.get('segs'))
    save_json('video_analysis.json', dict(order=order, segs=dbg.get('segs'), seq=dbg.get('seq'), info=info,
                                          rings=[r['xy'] for r in rings_v], color=color, k=k))

    try:
        rings_live = vz.find_rings(front0) if front0 is not None else []
    except Exception as e:
        log('find_rings failed', repr(e))
        rings_live = []
    log('live rings', [np.round(r['xy'], 3).tolist() for r in rings_live])
    mode, tool_pts = calib_check(ctx, robot, rings_live)
    log('calibration mode', mode)

    def ring_xy(xy_est):
        """Refine a ring estimate with live rings (fixed calibration, bias corrected)."""
        best = None
        for i, r in enumerate(rings_live):
            d = np.linalg.norm(r['xy'] - xy_est)
            if d < 0.03 and (best is None or d < best[0]):
                best = (d, i)
        if best is None:
            return np.asarray(xy_est) - RING_BIAS
        i = best[1]
        if mode == 'tool' and tool_pts is not None:
            return np.asarray(tool_pts[i][:2])
        return rings_live[i]['xy'] - RING_BIAS

    target = choose_target(order, k, rings_live, log)
    if target is None:
        # no usable video: guess the ring with the k-th index in a fixed ordering (blind)
        rs = rings_live or rings_v
        if rs:
            rs = sorted(rs, key=lambda r: (r['xy'][0], r['xy'][1]))
            target = rs[(k - 1) % len(rs)]['xy']
            log('BLIND GUESS target (no video):', np.round(target, 3))
        else:
            target = np.array([0.1, 0.1])
            log('BLIND GUESS default target')
    target = ring_xy(target)
    log('target xy', np.round(target, 4))

    try:
        pick_and_place(ctx, robot, color, target, front0, mode)
    except EpisodeOver:
        log('episode over / wall limit')
    except Exception as e:
        log('ERROR in pick_and_place', repr(e), traceback.format_exc()[-2000:])
    log('done; steps', robot.steps, 'success flag', robot.success, 'ended', robot.ended)


def locate_cube(ctx, robot, color, front, mode, near=None):
    p = vz.cube_pose(front, color, near=near if near is not None else vz.HOME, near_tol=0.12) if front is not None else None
    if p is None and front is not None:
        p = vz.cube_pose(front, color)
    if p is None:
        return None
    xy = p['xy'] - CUBE_BIAS
    if mode == 'tool':
        pts, _ = pixel_points(ctx, op.find_step_id(robot.last_reply), [(p['u'], p['v'])])
        if pts is not None:
            xy = np.asarray(pts[0][:2])
    p['xy_c'] = xy
    return p


def gripper_selftest(robot):
    """Command 'open' briefly; if fingers close, the sign convention is inverted."""
    f0 = robot.fingers()
    robot.hold(-1, 3)
    f1 = robot.fingers()
    log('gripper test: fingers', f0, '->', f1)
    if f0 is not None and f1 is not None and f1 < f0 - 0.004 and f1 < 0.035:
        robot.grip_sign = -1.0
        log('gripper convention inverted')
        robot.hold(-1, 6)


def pick_and_place(ctx, robot, color, target, front0, mode):
    gripper_selftest(robot)
    front = front0
    cube = locate_cube(ctx, robot, color, front, mode)
    log('cube', None if cube is None else (np.round(cube['xy_c'], 4).tolist(), round(np.degrees(cube['yaw']), 1), cube['size']))
    if cube is None:
        log('cube not found; assume HOME')
        cube = dict(xy_c=vz.HOME.copy(), yaw=0.0)
    for attempt in range(4):
        cxy, yaw = cube['xy_c'], cube['yaw']
        # approach
        robot.move_to([cxy[0], cxy[1], Z_SAFE], -1, yaw=yaw, tol=0.01, max_steps=60, vmax=0.4)
        robot.move_to([cxy[0], cxy[1], 0.07], -1, yaw=yaw, tol=0.005, max_steps=30, vmax=0.3)
        robot.move_to([cxy[0], cxy[1], Z_GRASP], -1, yaw=yaw, tol=0.004, max_steps=30, vmax=0.15)
        robot.hold(+1, 12, yaw=yaw)
        f = robot.fingers()
        log('attempt', attempt, 'grasp fingers', f, 'pos', np.round(robot.pos(), 3))
        robot.move_to([cxy[0], cxy[1], Z_SAFE], +1, yaw=yaw, tol=0.01, max_steps=40, vmax=0.3)
        f2 = robot.fingers()
        held = (f2 is None) or (f2 > 0.008)
        if f2 is not None and f2 > 0.036:
            held = False
        if held and f2 is None:
            # no finger feedback: check the image for the cube left on the table
            r = robot.observe(); fr, _ = get_front(r, log)
            c2 = vz.cube_pose(fr, color, near=cxy, near_tol=0.03) if fr is not None else None
            if c2 is not None and c2['area'] > 60:
                held = False
        log('held', held, 'fingers after lift', f2)
        if held:
            break
        # missed: open, re-observe and retry
        robot.hold(-1, 6, yaw=yaw)
        r = robot.observe()
        front, _ = get_front(r, log)
        c = locate_cube(ctx, robot, color, front, mode, near=cxy)
        if c is not None:
            cube = c
            log('re-located cube', np.round(cube['xy_c'], 4).tolist())
    # transport
    robot.move_to([target[0], target[1], Z_SAFE], +1, yaw=cube['yaw'], tol=0.006, max_steps=70, vmax=0.3)
    robot.move_to([target[0], target[1], 0.07], +1, yaw=cube['yaw'], tol=0.004, max_steps=30, vmax=0.25)
    robot.move_to([target[0], target[1], Z_PLACE], +1, yaw=cube['yaw'], tol=0.004, max_steps=30, vmax=0.15)
    log('release at', np.round(robot.pos(), 4))
    robot.hold(-1, 8, yaw=cube['yaw'])
    robot.move_to([target[0], target[1], Z_SAFE], -1, yaw=cube['yaw'], tol=0.01, max_steps=20, vmax=0.4)
    r = robot.observe()
    fr, _ = get_front(r, log)
    c = vz.cube_pose(fr, color, near=target, near_tol=0.1) if fr is not None else None
    log('after place: cube', None if c is None else np.round(c['xy'] - CUBE_BIAS, 4).tolist(), 'target', np.round(target, 4).tolist(),
        'success flag', robot.success)
    # one correction attempt if cube clearly off target
    if c is not None and np.linalg.norm(c['xy'] - CUBE_BIAS - target) > 0.03 and not robot.ended and not robot.success:
        log('cube off target -> re-place')
        cube = dict(xy_c=c['xy'] - CUBE_BIAS, yaw=c['yaw'])
        robot.move_to([cube['xy_c'][0], cube['xy_c'][1], 0.07], -1, yaw=cube['yaw'], tol=0.006, max_steps=25, vmax=0.5)
        robot.move_to([cube['xy_c'][0], cube['xy_c'][1], Z_GRASP], -1, yaw=cube['yaw'], tol=0.004, max_steps=25, vmax=0.25)
        robot.hold(+1, 10, yaw=cube['yaw'])
        robot.move_to([cube['xy_c'][0], cube['xy_c'][1], 0.10], +1, yaw=cube['yaw'], tol=0.01, max_steps=20, vmax=0.4)
        robot.move_to([target[0], target[1], 0.07], +1, yaw=cube['yaw'], tol=0.005, max_steps=30, vmax=0.4)
        robot.move_to([target[0], target[1], Z_PLACE], +1, yaw=cube['yaw'], tol=0.004, max_steps=25, vmax=0.2)
        robot.hold(-1, 8, yaw=cube['yaw'])
        robot.move_to([target[0], target[1], Z_SAFE], -1, yaw=cube['yaw'], tol=0.01, max_steps=20, vmax=0.4)
    # idle a few steps so a native success check can fire
    if not robot.ended:
        try:
            robot.hold(-1, 3, yaw=cube['yaw'])
        except EpisodeOver:
            pass

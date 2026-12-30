"""VideoRepick controller: find the cube picked in the conditioning video, pick/place it N times,
then press the button. Entry point: main(ctx)."""
import json
import math
import os
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import mcpio  # noqa: E402
import perception as P  # noqa: E402
import video  # noqa: E402

OUT = '/workspace/output'
REST = np.array([-0.06, 0.0, 0.521])
POS_SCALE = 0.05
ROT_SCALE = 0.5

Z_HOVER = 0.12
Z_GRASP = 0.02
Z_LIFT = 0.15
Z_PLACE = 0.032
Z_BTN_TOP = 0.034
Z_PRESS = 0.022

T0 = time.time()
WALL_LIMIT = 4200.0


def log(msg):
    line = f'[{time.time() - T0:7.1f}s] {msg}'
    print(line, flush=True)
    try:
        os.makedirs(OUT, exist_ok=True)
        with open(os.path.join(OUT, 'controller_log.txt'), 'a') as f:
            f.write(line + '\n')
    except Exception:
        pass


class Done(Exception):
    pass


class Robot:
    def __init__(self, ctx):
        self.ctx = ctx
        self.state = None
        self.front = None
        self.wrist = None
        self.meta = None
        self.step_id = None
        self.offset = np.zeros(3)  # proprio frame = world + offset
        self.close_val = 1.0       # tool doc: +1 closes, -1 opens (verified at start)
        self.steps = 0
        self.max_steps = None
        self.ended = False
        self.success = False
        self.metas = []
        self.calib = None

    # ---------------- I/O ----------------
    def _absorb(self, result, from_observe=False):
        meta = mcpio.meta_of(result)
        self.meta = meta
        st = mcpio.find_state(meta, None)
        if st is not None:
            self.state = st
        imgs = mcpio.images_of(result)
        if imgs:
            fr, wr = mcpio.split_cameras(imgs, meta)
            if fr is not None:
                self.front = fr
            if wr is not None:
                self.wrist = wr
        sid = mcpio.find_step_id(meta)
        if sid is not None:
            self.step_id = sid
        if mcpio.task_complete(meta):
            self.success = True
        if mcpio.episode_over(meta):
            self.ended = True
        return meta, imgs

    def observe(self):
        last = None
        for k in range(3):
            try:
                r = self.ctx.call('robomme_observe')
                meta, imgs = self._absorb(r, True)
                return meta, imgs
            except Exception as e:
                last = e
                log(f'observe failed: {e}')
                time.sleep(1.0)
        raise last

    def status(self):
        try:
            r = self.ctx.call('robomme_status')
            meta = mcpio.meta_of(r)
            self.metas.append(meta)
            return meta
        except Exception as e:
            log(f'status failed: {e}')
            return {}

    def step(self, rows):
        if self.ended:
            raise Done('episode ended')
        if time.time() - T0 > WALL_LIMIT:
            raise Done('wall limit')
        rows = [[float(np.clip(x, -1, 1)) for x in r] for r in rows]
        if self.max_steps is not None and self.steps + len(rows) > self.max_steps:
            rows = rows[:max(0, self.max_steps - self.steps)]
            if not rows:
                raise Done('step budget exhausted')
        r = self.ctx.call('robomme_step', actions=rows)
        self.steps += len(rows)
        meta, imgs = self._absorb(r)
        if self.state is None or mcpio.find_state(meta) is None:
            self.observe()
        if self.success:
            log('task_complete reported')
        if self.ended:
            raise Done('episode ended')
        return meta

    # ---------------- state helpers ----------------
    def pos(self):
        """End-effector position in world frame."""
        return self.state['pos'] - self.offset

    def fingers(self):
        f = self.state['fingers']
        return float(np.sum(f)) if f is not None else None

    def grip(self, close):
        return self.close_val if close else -self.close_val

    def rot_error(self):
        rv = np.array(self.state['rot'], float)
        R = rotvec_to_mat(rv)
        Rt = rotvec_to_mat(np.array([math.pi, 0, 0]))
        return mat_to_rotvec(Rt @ R.T)

    def rot_correction(self):
        """Guarded world-frame axis-angle correction toward gripper pointing down (rotvec (pi,0,0)).
        Disabled for good if a correction ever makes the error worse."""
        try:
            if getattr(self, 'rot_disabled', False):
                return np.zeros(3)
            e = self.rot_error()
            ang = float(np.linalg.norm(e))
            prev = getattr(self, 'rot_prev', None)
            if prev is not None and ang > prev + 0.01:
                self.rot_disabled = True
                log(f'rotation correction disabled (error grew {prev:.3f} -> {ang:.3f})')
                return np.zeros(3)
            if ang < 0.08 or ang > 1.0:
                self.rot_prev = None
                return np.zeros(3)
            self.rot_prev = ang
            return np.clip(0.4 * e / ROT_SCALE, -0.15, 0.15)
        except Exception:
            return np.zeros(3)

    # ---------------- motion ----------------
    def move_to(self, target, close, tol=0.005, max_iter=60, vmax=0.025, chunk=4, label=''):
        target = np.asarray(target, float)
        g = self.grip(close)
        last_d = None
        stall = 0
        for it in range(max_iter):
            p = self.pos()
            err = target - p
            d = float(np.linalg.norm(err))
            if d <= tol:
                return True
            if last_d is not None and d > last_d - 0.0005:
                stall += 1
            else:
                stall = 0
            last_d = d
            if stall >= 6:
                log(f'move_to {label}: stalled at d={d:.4f} pos={np.round(p, 3)} target={np.round(target, 3)}')
                return False
            # number of rows and per-row delta
            per = min(vmax, d)
            n = int(max(1, min(chunk, math.floor(0.8 * d / max(per, 1e-6)))))
            dv = err / d * per
            if d < 0.03:
                dv = err * 0.7
                n = 1
            rc = self.rot_correction()
            row = list(dv / POS_SCALE) + list(rc) + [g]
            rows = [row] + [list(dv / POS_SCALE) + [0, 0, 0, g]] * (n - 1)
            self.step(rows)
        log(f'move_to {label}: max_iter, d={last_d}')
        return False

    def hold(self, close, n=1):
        g = self.grip(close)
        self.step([[0, 0, 0, 0, 0, 0, g]] * n)

    def actuate_gripper(self, close, max_rows=16):
        """Close/open in place until the finger reading settles."""
        prev = self.fingers()
        settle = 0
        for k in range(max_rows // 2):
            self.hold(close, 2)
            f = self.fingers()
            if prev is not None and f is not None and abs(f - prev) < 0.0006:
                settle += 1
                if settle >= 1 and k >= 1:
                    break
            prev = f
        return self.fingers()


def rotvec_to_mat(r):
    th = np.linalg.norm(r)
    if th < 1e-9:
        return np.eye(3)
    k = r / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * Kx + (1 - math.cos(th)) * Kx @ Kx


def mat_to_rotvec(R):
    c = (np.trace(R) - 1) / 2
    c = max(-1.0, min(1.0, c))
    th = math.acos(c)
    if th < 1e-6:
        return np.zeros(3)
    if abs(th - math.pi) < 1e-3:
        # axis from the diagonal
        ax = np.sqrt(np.maximum((np.diag(R) + 1) / 2, 0))
        return ax * th
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * math.sin(th))
    return w * th


# ---------------- perception helpers ----------------
def pixel_world(robot, u, v, z_plane):
    """World point for front pixel (u, v) on plane z: plane intersection, validated with the live tool."""
    w_plane = P.pixel_to_plane(u, v, z_plane)
    w_tool = None
    try:
        if robot.step_id is not None:
            r = robot.ctx.call('robomme_pixel_to_position', observation_step_id=int(robot.step_id),
                               selections=[{'camera': 'front', 'u': float(u), 'v': float(v)}], depth_window_radius=1)
        else:
            r = robot.ctx.call('robomme_pixel_to_position', observation_step_id=0,
                               selections=[{'camera': 'front', 'u': float(u), 'v': float(v)}], depth_window_radius=1)
        meta = mcpio.meta_of(r)
        pts = mcpio.find_points(meta, 1)
        if pts and pts[0] is not None:
            w_tool = np.asarray(pts[0], float)
    except Exception as e:
        log(f'pixel_to_position failed: {e}')
    if w_tool is not None and np.all(np.isfinite(w_tool)):
        # is the tool point on our model's camera ray?  then our calibration is right.
        cam = -P.FRONT_EXT[:, :3].T @ P.FRONT_EXT[:, 3]
        ray = w_plane - cam
        ray /= np.linalg.norm(ray)
        off = w_tool - cam
        dist = np.linalg.norm(off - ray * (off @ ray))
        log(f'pixel ({u:.1f},{v:.1f}) plane={np.round(w_plane, 3)} tool={np.round(w_tool, 3)} ray-dist={dist:.4f}')
        if dist > 0.01 and -0.05 < w_tool[2] < 0.15 and np.linalg.norm(w_tool[:2]) < 0.8:
            robot.calib_bad = getattr(robot, 'calib_bad', 0) + 1
            return np.array([w_tool[0], w_tool[1], z_plane])
    return w_plane


def locate_cubes(img):
    return P.detect_blobs(img)


def nearest_blob(blobs, color, uv, r=25.0):
    best, bd = None, r
    for b in blobs:
        if color is not None and b['color'] != color:
            continue
        d = math.hypot(b['x'] - uv[0], b['y'] - uv[1])
        if d < bd:
            best, bd = b, d
    return best, bd


def save_img(arr, name):
    try:
        from PIL import Image
        os.makedirs(OUT, exist_ok=True)
        Image.fromarray(arr).save(os.path.join(OUT, name))
    except Exception:
        pass


# ---------------- task logic ----------------
def calibrate_gripper(robot):
    f0 = robot.fingers()
    robot.hold(True, 3)
    f1 = robot.fingers()
    log(f'gripper calib: fingers {f0} -> {f1} with close_val={robot.close_val}')
    if f0 is not None and f1 is not None:
        if f1 < f0 - 0.004:
            pass  # +1 closes as documented
        elif f1 > f0 - 0.001:
            # either already closed or sign inverted: test the other sign
            robot.close_val = -robot.close_val
            robot.hold(True, 3)
            f2 = robot.fingers()
            log(f'gripper calib: flipped, fingers {f1} -> {f2}')
            if not (f2 < f1 - 0.004):
                robot.close_val = -robot.close_val  # no evidence either way: keep documented sign
    robot.actuate_gripper(False, 10)
    log(f'gripper open fingers={robot.fingers()} close_val={robot.close_val}')


def verify_motion_frame(robot):
    p = robot.state['pos']
    if np.linalg.norm(p - REST) > 0.1:
        robot.offset = p - REST
        log(f'proprio frame offset applied: {np.round(robot.offset, 3)} (pos {np.round(p, 3)})')
    else:
        log(f'proprio at rest: {np.round(p, 3)}')


def pick_cycle(robot, tgt, k, n_total):
    """One pick-up/put-down of the target. tgt: dict(world=np3, uv=(u,v), color). Returns bool success."""
    for attempt in range(3):
        x, y = tgt['world'][0], tgt['world'][1]
        log(f'pick {k + 1}/{n_total} attempt {attempt + 1}: target xy=({x:.3f},{y:.3f})')
        robot.move_to([x, y, Z_HOVER], False, tol=0.008, label='hover')
        robot.actuate_gripper(False, 4) if (robot.fingers() or 0.08) < 0.07 else None
        robot.move_to([x, y, Z_GRASP + 0.03], False, tol=0.005, vmax=0.02, label='pre-grasp')
        robot.move_to([x, y, Z_GRASP], False, tol=0.004, vmax=0.01, label='grasp')
        f = robot.actuate_gripper(True, 14)
        log(f'closed: fingers={f} pos={np.round(robot.pos(), 3)}')
        if f is not None and f < 0.008:
            log('grasp missed (fingers fully closed); reopening and relocalising')
            robot.actuate_gripper(False, 8)
            robot.move_to([x, y, Z_HOVER], False, tol=0.01, label='retreat')
            relocalise(robot, tgt)
            continue
        robot.move_to([x, y, Z_LIFT], True, tol=0.008, vmax=0.02, label='lift')
        robot.hold(True, 2)
        f = robot.fingers()
        log(f'lifted: fingers={f} pos={np.round(robot.pos(), 3)}')
        save_img(robot.front, f'lift_{k + 1}_{attempt + 1}.png') if robot.front is not None else None
        if f is not None and f < 0.006:
            log('lost the cube during lift')
            robot.actuate_gripper(False, 6)
            relocalise(robot, tgt)
            continue
        robot.move_to([x, y, Z_PLACE + 0.03], True, tol=0.006, vmax=0.02, label='lower')
        robot.move_to([x, y, Z_PLACE], True, tol=0.004, vmax=0.01, label='place')
        robot.actuate_gripper(False, 10)
        robot.move_to([x, y, Z_HOVER], False, tol=0.01, vmax=0.02, label='retreat')
        relocalise(robot, tgt)
        return True
    return False


def relocalise(robot, tgt):
    """Refresh the target cube position from the current front image (nearest same-colour blob)."""
    try:
        robot.observe()
        if robot.front is None:
            return
        blobs = locate_cubes(robot.front)
        b, d = nearest_blob(blobs, tgt['color'], tgt['uv'], r=9.0)
        a0 = tgt.get('area')
        if b is not None and a0 and b['area'] < 0.7 * a0:
            log(f'relocalise: blob partially hidden (area {b["area"]} < 0.7*{a0}); keeping previous')
            return
        if b is None:
            log(f'relocalise: target blob not found near {np.round(tgt["uv"], 1)}; keeping previous')
            return
        w = P.pixel_to_plane(b['x'], b['y'], Z_GRASP)
        moved = np.linalg.norm(w[:2] - tgt['world'][:2])
        if moved < 0.025:
            tgt['uv'] = (b['x'], b['y'])
            tgt['world'] = np.array([w[0], w[1], Z_GRASP])
            log(f'relocalise: blob at ({b["x"]:.1f},{b["y"]:.1f}) moved {moved:.4f} m')
        else:
            log(f'relocalise: candidate moved {moved:.3f} m (rejected)')
    except Exception as e:
        log(f'relocalise error: {e}')


def press_button(robot, btn):
    bx, by = btn[0], btn[1]
    log(f'button at ({bx:.3f},{by:.3f})')
    robot.move_to([bx, by, Z_HOVER], False, tol=0.01, label='btn-hover')
    robot.actuate_gripper(True, 10)
    robot.move_to([bx, by, Z_BTN_TOP + 0.025], True, tol=0.006, vmax=0.02, label='btn-above')
    for attempt in range(2):
        robot.move_to([bx, by, Z_PRESS], True, tol=0.003, vmax=0.006, max_iter=25, label='press')
        robot.hold(True, 3)
        log(f'pressed: pos={np.round(robot.pos(), 3)} success_flag={robot.success}')
        robot.move_to([bx, by, Z_BTN_TOP + 0.04], True, tol=0.01, vmax=0.02, label='btn-release')
        if robot.success:
            return True
        if attempt == 0:
            robot.hold(True, 2)
            if robot.success:
                return True
    return robot.success


def choose_target(robot, frames):
    front = robot.front
    blobs_now = locate_cubes(front)
    log(f'current cubes: {len(blobs_now)} ' + ', '.join(f'{b["color"]}({b["x"]:.0f},{b["y"]:.0f})' for b in blobs_now[:20]))
    res = None
    if frames and len(frames) >= 5:
        # make sure the last frame is the current scene
        fr = list(frames)
        d_last = float(np.abs(fr[-1].astype(int) - front.astype(int)).mean()) if fr[-1].shape == front.shape else 999
        if d_last > 6.0:
            fr.append(front)
        try:
            res = P.analyze_video(fr)
        except Exception as e:
            log(f'analyze_video error: {e}\n{traceback.format_exc()}')
            res = None
        log('video analysis: ' + json.dumps({k: v for k, v in (res or {}).items()
                                              if k in ('ok', 'method', 'method2', 'color', 'pixel', 'start_pixel', 'picked_slot',
                                                       't_up', 't_settled', 'n_slots', 'shifts', 'max_step', 'reason')}, default=str))
    if res and res.get('ok'):
        b, d = nearest_blob(blobs_now, res['color'], res['pixel'], r=20.0)
        if b is None:
            b, d = nearest_blob(blobs_now, None, res['pixel'], r=30.0)
        if b is not None:
            return {'uv': (b['x'], b['y']), 'color': b['color'], 'source': 'video', 'area': b['area']}
        return {'uv': res['pixel'], 'color': res['color'], 'source': 'video-raw'}
    # no usable video: guess (cube nearest the image centre of the dominant colour)
    if not blobs_now:
        return None
    b = min(blobs_now, key=lambda b: math.hypot(b['x'] - 128, b['y'] - 100))
    log('WARNING: no video analysis; guessing a cube')
    return {'uv': (b['x'], b['y']), 'color': b['color'], 'source': 'guess'}


def main(ctx):
    log('controller start')
    robot = Robot(ctx)
    st = robot.status()
    log('status keys: ' + json.dumps(list(st.keys()))[:500])
    try:
        log('status: ' + json.dumps({k: v for k, v in st.items() if k != '_texts'}, default=str)[:1500])
    except Exception:
        pass
    for key in ('remaining_steps', 'steps_remaining', 'remaining', 'step_budget', 'max_steps'):
        for path, v in mcpio.walk(st):
            if path and path[-1] == key and isinstance(v, int) and v > 0:
                robot.max_steps = v
                break
        if robot.max_steps:
            break
    meta, imgs = robot.observe()
    robot.metas.append(meta)
    try:
        log('observe meta: ' + json.dumps({k: v for k, v in meta.items() if k != '_texts'}, default=str)[:3000])
    except Exception:
        pass
    log(f'observe: {len(imgs)} images, shapes {[im["arr"].shape for im in imgs]}, state={robot.state and robot.state.get("key")}')
    instr = mcpio.find_instruction(meta) or mcpio.find_instruction(st)
    n_picks = mcpio.parse_count(instr)
    log(f'instruction: {instr!r} -> picks={n_picks}; max_steps={robot.max_steps}')
    if robot.front is not None:
        save_img(robot.front, 'front_start.png')
    # conditioning video
    frames = []
    try:
        extra = [im['arr'] for im in imgs if im['arr'].ndim == 3 and not mcpio.is_wrist_view(im['arr'])]
        if len(extra) > 4:
            frames = extra
            log(f'video: {len(frames)} frames from observe reply')
        else:
            frames, src = video.load_front_frames([meta, st], log)
    except Exception as e:
        log(f'video load error: {e}\n{traceback.format_exc()}')
    if robot.state is None:
        log('ERROR: no proprio state parsed; aborting motion')
        return
    try:
        verify_motion_frame(robot)
        tgt = choose_target(robot, frames)
        if tgt is None:
            log('ERROR: no cube found')
            return
        tgt['world'] = pixel_world(robot, tgt['uv'][0], tgt['uv'][1], Z_GRASP)
        tgt['world'][2] = Z_GRASP
        log(f'target {tgt["source"]}: {tgt["color"]} uv=({tgt["uv"][0]:.1f},{tgt["uv"][1]:.1f}) world={np.round(tgt["world"], 3)}')
        btn = None
        b = P.find_button(robot.front)
        if b is not None:
            bw = pixel_world(robot, b['cap_upper_uv'][0], b['cap_upper_uv'][1], Z_BTN_TOP)
            btn = bw
            log(f'button cap uv={np.round(b["cap_upper_uv"], 1)} world={np.round(bw, 3)}')
        else:
            log('WARNING: button not found at start')
        calibrate_gripper(robot)
        done = 0
        for k in range(n_picks):
            ok = pick_cycle(robot, tgt, k, n_picks)
            if ok:
                done += 1
            log(f'pick cycle {k + 1}: ok={ok}; steps used {robot.steps}')
        if btn is None:
            robot.move_to([REST[0], REST[1], 0.3], False, tol=0.02, label='view')
            robot.observe()
            b = P.find_button(robot.front)
            if b is not None:
                btn = P.pixel_to_plane(b['cap_upper_uv'][0], b['cap_upper_uv'][1], Z_BTN_TOP)
        if btn is not None:
            press_button(robot, btn)
        log(f'finished: picks done={done}/{n_picks} success_flag={robot.success} steps={robot.steps}')
    except Done as e:
        log(f'stopped: {e}; success_flag={robot.success}')
    except Exception as e:
        log(f'ERROR: {e}\n{traceback.format_exc()}')

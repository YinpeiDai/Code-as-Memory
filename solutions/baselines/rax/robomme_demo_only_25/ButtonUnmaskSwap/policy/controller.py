"""ButtonUnmaskSwap controller: press both buttons, track swapping containers, lift the
container(s) hiding the instructed cube colour(s)."""
import glob
import json
import math
import os
import re
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

from robot import Robot, EpisodeEnded, wrap  # noqa: E402
from scene import Perceiver, ContainerTracker, _P02  # noqa: E402
from obsparse import parse_reply, _similarity_cam  # noqa: E402
from percep import cube_positions  # noqa: E402

OUT = '/workspace/output'

HOVER_Z_BTN = 0.12
PRESS_Z = 0.022
HOVER_Z = 0.15
GRASP_Z = 0.064
LIFT_Z = 0.20
PUT_Z = 0.072
SETTLE_STEP = 222
DEFAULT_BUTTONS = [np.array([-0.205, 0.095]), np.array([-0.21, -0.10])]


class Logger:
    def __init__(self):
        self.t0 = time.time()
        self.f = None
        try:
            os.makedirs(OUT, exist_ok=True)
            self.f = open(os.path.join(OUT, 'bus_log.txt'), 'a')
        except Exception:
            self.f = None

    def __call__(self, msg):
        line = '[%7.1fs] %s' % (time.time() - self.t0, msg)
        try:
            print(line, flush=True)
        except Exception:
            pass
        if self.f:
            try:
                self.f.write(line + '\n'); self.f.flush()
            except Exception:
                pass


def parse_targets(text):
    if not text:
        return []
    found = re.findall(r'hiding the (red|green|blue) cube', text.lower())
    out = []
    for c in found:
        if c not in out:
            out.append(c)
    return out


def get_instruction(ctx, obs, log):
    if obs.instruction:
        return obs.instruction
    for t in obs.texts:
        if 'hiding the' in t:
            return t
    try:
        r = ctx.call('robomme_status')
        for blk in r.get('content', []):
            if blk.get('type') == 'text' and 'hiding the' in blk.get('text', ''):
                txt = blk['text']
                try:
                    j = json.loads(txt)
                    for k in ('instruction', 'goal', 'task_instruction'):
                        if isinstance(j.get(k), str):
                            return j[k]
                except Exception:
                    pass
                return txt
    except Exception as e:
        log('robomme_status failed: %s' % e)
    return None


def cubes_from_saved_frames(log):
    """Fallback: find the latest saved front frame with all three cubes visible."""
    try:
        files = glob.glob('/workspace/runtime/autonomous_controller/runs/*/frames/**/*.png', recursive=True)
        files.sort(key=lambda p: os.path.getmtime(p))
        from PIL import Image
        best = None
        for p in files[-400:]:
            if 'depth' in os.path.basename(p).lower():
                continue
            try:
                arr = np.asarray(Image.open(p).convert('RGB'))
            except Exception:
                continue
            if arr.shape != (256, 256, 3):
                continue
            cam, df, dw = _similarity_cam(arr)
            if cam != 'front':
                continue
            c = cube_positions(arr, _P02, np.ones((256, 256), bool), (-0.11, 0.32, -0.42, 0.42, -1, 1))
            if len(c) == 3:
                best = {k: np.asarray(v[0][:2]) for k, v in c.items()}
        log('saved-frame cube fallback: %d files, result %s' % (len(files), None if best is None else {k: np.round(v, 3).tolist() for k, v in best.items()}))
        return best
    except Exception as e:
        log('saved-frame fallback error %r' % e)
        return None


def main(ctx):
    log = Logger()
    log('=== ButtonUnmaskSwap controller start ===')
    perc = Perceiver(log)
    trk = ContainerTracker(log)
    rob = Robot(ctx, log, on_obs=lambda o, s: trk.update(perc, o, s))
    try:
        try:
            r = ctx.call('robomme_status')
            txt = [b.get('text', '') for b in r.get('content', []) if b.get('type') == 'text']
            log('robomme_status: %s' % (' | '.join(txt))[:1500])
        except Exception as e:
            log('robomme_status error %s' % e)
        run(ctx, rob, perc, trk, log)
    except EpisodeEnded as e:
        log('episode ended: %s' % str(e)[:300])
    except Exception as e:
        log('controller exception: %r\n%s' % (e, traceback.format_exc()))
        # keep the episode alive in a safe state: nothing more to do
    finally:
        log('final: steps=%d success=%s ended=%s' % (rob.steps, rob.success, rob.ended))
        try:
            json.dump({'tracker_hist': trk.hist[-50:], 'labels': trk.labels,
                       'centers': None if trk.centers is None else np.asarray(trk.centers).tolist()},
                      open(os.path.join(OUT, 'bus_tracker.json'), 'w'))
        except Exception:
            pass


def run(ctx, rob, perc, trk, log):
    o = rob.observe()
    if 'front' in o.rgb:
        from obsparse import REF_FRONT
        try:
            fa = o.rgb['front'].astype(np.float32)
            d0 = float(np.abs(fa - REF_FRONT).mean()); d1 = float(np.abs(fa[::-1, ::-1] - REF_FRONT).mean())
            log('front orientation check: direct %.1f flipped %.1f' % (d0, d1))
            if d1 < d0 - 8:
                import copy
                rob.flip_front = True
                o2 = copy.copy(o)
                o2.rgb = dict(o.rgb); o2.depth = dict(o.depth)
                o2.rgb['front'] = np.ascontiguousarray(o.rgb['front'][::-1, ::-1])
                if 'front' in o.depth:
                    o2.depth['front'] = np.ascontiguousarray(o.depth['front'][::-1, ::-1])
                rob.obs = o2; o = o2
                trk.cubes = None
                trk.update(perc, o2, rob.steps)
                log('front image appears rotated 180 deg; flipping all front frames')
        except Exception as e:
            log('orientation check error %r' % e)
    log('perception mode %s; cubes %s' % (perc.mode, None if trk.cubes is None else {k: np.round(v, 3).tolist() for k, v in trk.cubes.items()}))
    instr = get_instruction(ctx, o, log)
    targets = parse_targets(instr)
    log('instruction: %s -> targets %s' % (instr, targets))
    if not targets:
        targets = ['red']
        log('WARNING: no targets parsed; defaulting to red')

    btns = perc.buttons(o)
    btns = [b for b in btns if -0.30 < b[0] < -0.12 and 0.03 < abs(b[1]) < 0.22]
    pos_b = [b for b in btns if b[1] > 0]
    neg_b = [b for b in btns if b[1] < 0]
    b1 = pos_b[0] if pos_b else DEFAULT_BUTTONS[0]
    b2 = neg_b[0] if neg_b else DEFAULT_BUTTONS[1]
    log('buttons: detected %s -> b1 %s b2 %s' % ([np.round(b, 3).tolist() for b in btns], np.round(b1, 3).tolist(), np.round(b2, 3).tolist()))

    if trk.cubes is None and trk.centers is None:
        c = cubes_from_saved_frames(log)
        if c is not None:
            trk.cubes = c

    rob.calibrate_axes()
    rob.check_yaw_sign()

    # ---- buttons ----
    rob.move_to([b1[0], b1[1], HOVER_Z_BTN], yaw=0.0, tol=0.006, max_steps=60, label='b1 hover')
    close_gripper(rob, log)
    press(rob, b1, log, 'b1')
    rob.move_to([b2[0], b2[1], HOVER_Z_BTN], yaw=0.0, tol=0.006, max_steps=50, label='b2 hover')
    press(rob, b2, log, 'b2')
    rob.move_to([b2[0], b2[1], HOVER_Z], tol=0.01, max_steps=20, label='b2 up')
    open_gripper(rob, log)

    # ---- wait for swaps to finish ----
    wait_settle(rob, trk, log)
    if trk.centers is None:
        log('ERROR: containers never tracked')
        return
    # refine details for all containers now (arm parked over button 2)
    details = {}
    for lab, c in zip(trk.labels, trk.centers):
        xy, th, n, side = perc.container_detail(rob.obs, c)
        details[lab] = (xy, th)
        log('container %s tracked %s grasp %s yaw %s (n=%d side=%s)' % (lab, np.round(c, 3).tolist(), np.round(xy, 3).tolist(),
            None if th is None else round(math.degrees(th), 1), n, None if side is None else np.round(side, 3).tolist()))

    for i, col in enumerate(targets):
        if col not in details:
            log('target %s not tracked; skipping' % col)
            continue
        last = (i == len(targets) - 1)
        ok = pick(rob, perc, trk, col, details[col], log, last)
        log('pick %s result %s' % (col, ok))
        if isinstance(ok, str) and ok.startswith('wrong:') and not rob.ended:
            other = ok.split(':', 1)[1]
            if other in details:
                details[col], details[other] = details[other], details[col]
                log('swapped labels %s<->%s; retrying' % (col, other))
                ok = pick(rob, perc, trk, col, details[col], log, last)
                log('pick %s retry result %s' % (col, ok))
        if rob.ended:
            return
    # final hold
    for _ in range(15):
        if rob.ended:
            break
        rob.hold(2)
        rob.observe()


def close_gripper(rob, log, steps=8):
    f0 = rob.fingers
    for _ in range(steps // 2):
        rob.act(np.zeros(3), 0.0, 2, grip=rob.grip_close)
        rob.observe()
    f1 = rob.fingers
    log('close gripper: fingers %s -> %s' % (f0, f1))
    if f1 is not None and not getattr(rob, 'grip_verified', False):
        if f1 < 0.012:
            rob.grip_verified = True
            log('gripper convention verified (close=%+.0f)' % rob.grip_close)
    if f1 is not None and f1 > 0.03 and not getattr(rob, 'grip_verified', False):
        log('gripper did not close: flipping convention')
        rob.grip_close *= -1
        for _ in range(steps // 2):
            rob.act(np.zeros(3), 0.0, 2, grip=rob.grip_close)
            rob.observe()
        log('fingers now %s' % rob.fingers)
        if rob.fingers is not None and rob.fingers < 0.012:
            rob.grip_verified = True
    return rob.fingers


def open_gripper(rob, log, steps=8):
    for _ in range(steps // 2):
        rob.act(np.zeros(3), 0.0, 2, grip=-rob.grip_close)
        rob.observe()
    log('open gripper: fingers %s' % rob.fingers)


def press(rob, b, log, name):
    rob.move_to([b[0], b[1], HOVER_Z_BTN], tol=0.005, max_steps=30, label=name + ' align')
    rob.move_to([b[0], b[1], PRESS_Z], tol=0.003, max_steps=40, vmax=0.012, label=name + ' press',
                stop_fn=lambda r: r.pos is not None and r.pos[2] < PRESS_Z + 0.004)
    zmin = rob.pos[2]
    rob.hold(2)
    rob.observe()
    log('%s pressed: z=%.4f xy=%s (target %s)' % (name, zmin, np.round(rob.pos[:2], 3).tolist(), np.round(b, 3).tolist()))
    rob.move_to([b[0], b[1], HOVER_Z_BTN], tol=0.008, max_steps=30, label=name + ' up')


def wait_settle(rob, trk, log, max_wait=160):
    waited = 0
    while waited < max_wait:
        s = rob.steps
        quiet = (s - trk.last_move_step) if trk.last_move_step is not None else 0
        if trk.centers is not None and s >= SETTLE_STEP and quiet >= 14:
            break
        if trk.centers is not None and quiet >= 60 and s >= 150:
            break
        rob.hold(2)
        rob.observe()
        waited += 2
    log('settled at step %d (last move %s); labels %s centers %s' % (rob.steps, trk.last_move_step, trk.labels,
        None if trk.centers is None else np.round(trk.centers, 3).tolist()))


def choose_yaw(th, cur):
    if th is None:
        return None
    cands = [th + k * math.pi / 2 for k in range(-3, 4)]
    return min(cands, key=lambda a: abs(wrap(a - cur)) + 0.3 * abs(a))


def verify_reveal(rob, perc, xy, col, log):
    try:
        c = perc.cubes(rob.obs)
        near = {k: float(np.linalg.norm(v - xy)) for k, v in c.items()}
        log('reveal check near %s: %s' % (np.round(xy, 3).tolist(), {k: round(v, 3) for k, v in near.items()}))
        if near.get(col, 9) < 0.04:
            return (True, col)
        others = [k for k, d in near.items() if d < 0.03 and k != col]
        if others:
            return (False, others[0])
        return None
    except Exception as e:
        log('reveal check error %r' % e)
        return None


def pick(rob, perc, trk, col, detail, log, last):
    xy, th = detail
    xy = np.asarray(xy, float)
    cur_yaw = rob.yaw if rob.yaw is not None else 0.0
    yaw = choose_yaw(th, 0.0)
    log('pick %s at %s yaw %s' % (col, np.round(xy, 3).tolist(), None if yaw is None else round(math.degrees(yaw), 1)))
    for attempt in range(3):
        if rob.fingers is not None and rob.fingers < 0.035:
            open_gripper(rob, log)
        rob.move_to([xy[0], xy[1], HOVER_Z], yaw=yaw, tol=0.005, max_steps=70, label='hover ' + col)
        # refine with current view (arm above, filtered by height in depth mode)
        if attempt == 0 or True:
            c_xy, c_th, n, side = perc.container_detail(rob.obs, xy - np.array([-0.012, 0]))
            if c_th is not None and np.linalg.norm(c_xy - xy) < 0.025 and n >= 60:
                xy = 0.5 * (xy + c_xy)
                log('refined xy %s (n=%d)' % (np.round(xy, 3).tolist(), n))
                rob.move_to([xy[0], xy[1], HOVER_Z], yaw=yaw, tol=0.004, max_steps=20, label='hover2 ' + col)
        gz = GRASP_Z - 0.004 * attempt
        rob.move_to([xy[0], xy[1], gz], yaw=yaw, tol=0.004, max_steps=50, vmax=0.015, label='descend ' + col)
        log('at grasp pose %s yaw %s' % (np.round(rob.pos, 4).tolist(), None if rob.yaw is None else round(math.degrees(rob.yaw), 1)))
        f = close_gripper(rob, log, steps=10)
        grasped = f is None or f > 0.007
        if not grasped:
            log('grasp failed (fingers %s); retry' % f)
            open_gripper(rob, log)
            rob.move_to([xy[0], xy[1], HOVER_Z], tol=0.01, max_steps=30, label='retreat')
            c_xy, c_th, n, side = perc.container_detail(rob.obs, xy - np.array([-0.012, 0]))
            if n >= 30 and np.linalg.norm(c_xy - xy) < 0.04:
                xy = c_xy
                if c_th is not None:
                    yaw = choose_yaw(c_th, 0.0)
            continue
        rob.move_to([xy[0], xy[1], LIFT_Z], tol=0.008, max_steps=50, vmax=0.015, label='lift ' + col)
        f2 = rob.fingers
        log('lifted: z=%.3f fingers %s success_flag %s' % (rob.pos[2], f2, rob.success))
        rev = verify_reveal(rob, perc, xy, col, log)
        if rev is not None and rev[0] is False and rev[1] is not None:
            log('WRONG container lifted: revealed %s instead of %s; putting back' % (rev[1], col))
            rob.move_to([xy[0], xy[1], PUT_Z], tol=0.005, max_steps=50, vmax=0.012, label='put back wrong')
            open_gripper(rob, log)
            rob.move_to([xy[0], xy[1], HOVER_Z], tol=0.01, max_steps=30, label='rise wrong')
            return 'wrong:' + rev[1]
        if f2 is not None and f2 < 0.005:
            log('lost container during lift; retry')
            open_gripper(rob, log)
            continue
        rob.hold(4)
        rob.observe()
        if not last:
            rob.move_to([xy[0], xy[1], PUT_Z], tol=0.005, max_steps=50, vmax=0.012, label='put down ' + col)
            open_gripper(rob, log)
            rob.move_to([xy[0], xy[1], HOVER_Z], tol=0.01, max_steps=30, label='rise ' + col)
        return True
    return False

"""T11_CookiesTopButterMiddle controller.

Put cookies into the top drawer, then put butter into the middle drawer.
Sequence (mirrors the expert demonstrations, targets from perception):
  open top drawer -> cookies into top drawer -> close top drawer ->
  open middle drawer -> butter into middle drawer.
"""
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
from perception import Perception  # noqa: E402
from robot import Robot, EpisodeEnded, R_DOWN, R_HORIZ  # noqa: E402

Z_TOP = 0.676
Z_MID = 0.607
Z_TABLE_GRASP = 0.420
HOVER_Z = 0.56
CARRY_Z = 0.90
DROP_COOKIE = (0.012, -0.089, 0.72)
DROP_BUTTER = (0.015, -0.095, 0.72)
PULL = 0.25           # commanded pull beyond the closed handle position
OPEN_MIN = 0.13       # effective pull (to tcp stop or handle slip) below this is retried


class Logger:
    def __init__(self):
        self.path = None
        for d in ('/workspace/output', os.path.join(HERE, '..', '..', 'output'), '/tmp'):
            try:
                os.makedirs(d, exist_ok=True)
                p = os.path.join(d, 'controller_log.txt')
                with open(p, 'a') as fh:
                    fh.write('')
                self.path = p
                break
            except Exception:
                continue
        self.t0 = time.time()

    def __call__(self, msg):
        line = '[%7.1fs] %s' % (time.time() - self.t0, msg)
        try:
            print(line, flush=True)
        except Exception:
            pass
        if self.path:
            try:
                with open(self.path, 'a') as fh:
                    fh.write(line + '\n')
            except Exception:
                pass


class Task:
    def __init__(self, ctx, log):
        self.ctx = ctx
        self.log = log
        with open(os.path.join(HERE, 'params.json')) as fh:
            self.p = json.load(fh)
        self.per = Perception(self.p, log)
        self.rob = Robot(ctx, log, self.p['init_tcp'])
        self.hx = self.p['hx_mean']
        self.hy = self.p['hy_mean']
        self.cookie = np.array(self.p['cookie_nom'])
        self.butter = np.array(self.p['butter_nom'])
        self.y_open_top = None
        self.y_open_mid = None

    # ------------------------------------------------------------ perception
    def agent_image(self, images):
        imgs = [mcpio.decode_image(b) for b in images]
        pick = self.per.pick_agentview(imgs)
        if pick is None:
            return None, None, None
        img, tf, idx, score = pick
        if img.shape[0] != 256 or img.shape[1] != 256:
            try:
                from PIL import Image
                img = np.asarray(Image.fromarray(img).resize((256, 256), Image.BILINEAR))
                tf = None  # pixel mapping for depth queries is no longer exact
            except Exception:
                return None, None, None
        self.log('agentview pick: image %d/%d transform %s score %.1f shape %s' % (
            idx, len(imgs), tf, score, None if imgs[idx] is None else imgs[idx].shape))
        if score > 45:
            self.log('agentview match too poor; ignoring images')
            return None, None, None
        return img, tf, imgs[idx].shape

    def perceive_initial(self):
        rob = self.rob
        meta, images, ok = rob.observe()
        self.log('observe: keys %s, %d images, state ok %s, state %s' % (
            list(meta.keys())[:30], len(images), ok, np.round(np.r_[rob.pos, rob.fingers], 4).tolist()))
        init = np.array(self.p['init_tcp'][:3])
        if ok and np.linalg.norm(rob.pos - init) > 0.05:
            self.log('WARNING: initial state far from expected start %s' % init.tolist())
        try:
            lim = mcpio.find_key(meta, ['episode_limits'])
            if lim is not None:
                self.log('episode_limits %s' % json.dumps(lim)[:300])
        except Exception:
            pass
        img, tf, shape = self.agent_image(images)
        hx2d = None
        if img is not None:
            try:
                hx2d, hy2d, inrange = self.per.cabinet_from_image(img)
                if not (inrange and self.per.plausible_handle(hx2d, hy2d)):
                    self.log('2D cabinet estimate rejected')
                    hx2d = None
            except Exception as e:
                self.log('cabinet 2D failed: %r' % e)
            try:
                self.cookie, _ = self.per.object_xy(img, 'cookie')
                self.butter, _ = self.per.object_xy(img, 'butter')
            except Exception as e:
                self.log('object detection failed: %r' % e)
        hxd = self.cabinet_from_depth(meta, tf, shape)
        if hx2d is not None:
            self.hx, self.hy = hx2d, hy2d
            if hxd is not None:
                self.log('depth cross-check: dx %.4f dy %.4f' % (hxd[0] - hx2d, hxd[1] - hy2d))
        elif hxd is not None:
            self.hx, self.hy = hxd
            self.log('using depth cabinet estimate')
        else:
            self.log('using nominal cabinet position')
        self.log('PLAN handle hx %.4f hy %.4f cookie %s butter %s' % (
            self.hx, self.hy, np.round(self.cookie, 4).tolist(), np.round(self.butter, 4).tolist()))

    def cabinet_from_depth(self, meta, tf, shape):
        sid = mcpio.step_id(meta)
        if sid is None:
            self.log('no step_id in observation; skipping depth')
            return None
        grid = self.per.cabinet_grid()
        pts = []
        try:
            for i in range(0, len(grid), 32):
                chunk = grid[i:i + 32]
                sel = []
                for u, v in chunk:
                    if tf is not None and shape is not None:
                        u, v = self.per.to_raw_uv(u, v, tf, shape)
                    sel.append({'camera': 'agentview', 'u': float(u), 'v': float(v)})
                res = self.ctx.call('arena_pixel_to_position', observation_step_id=sid, selections=sel,
                                    depth_window_radius=0)
                m, _ = mcpio.split_reply(res)
                got = mcpio.points_from_reply(m, len(sel))
                if got is None:
                    if i == 0:
                        self.log('pixel_to_position reply unparsed: %s' % json.dumps(m)[:400])
                    return None
                pts += got
        except Exception as e:
            self.log('pixel_to_position failed: %r' % (str(e)[:300],))
            return None
        est = self.per.cabinet_from_points(pts)
        if est is None or not self.per.plausible_handle(*est):
            self.log('depth cabinet estimate unusable: %s' % (est,))
            return None
        self.log('depth cabinet estimate hx %.4f hy %.4f' % est)
        return est

    def redetect_butter(self):
        try:
            imgs = self.rob.images
            img, tf, shape = self.agent_image(imgs)
            if img is None:
                meta, images, ok = self.rob.observe()
                img, tf, shape = self.agent_image(images)
            if img is None:
                return
            xy, ok = self.per.object_xy(img, 'butter')
            if ok and np.linalg.norm(xy - self.butter) < 0.04:
                self.butter = xy
            else:
                self.log('butter re-detect not used (ok=%s, xy=%s)' % (ok, np.round(xy, 4).tolist()))
        except Exception as e:
            self.log('butter re-detect failed: %r' % e)

    # ------------------------------------------------------------ skills
    def open_drawer(self, z, label):
        """Grasp the handle at height z and pull. Returns the y where the pull stopped."""
        rob = self.rob
        hx, hy = self.hx, self.hy
        y_handle = hy + (0.0 if z > 0.64 else 0.002)
        best = None
        for attempt in range(3):
            rob.move((hx, y_handle - 0.10, z), R_HORIZ, tol=0.012, rtol=0.08, max_steps=90, settle=False,
                     label=label + ' pre-far')
            rob.move((hx, y_handle - 0.08, z), R_HORIZ, tol=0.004, rtol=0.03, max_steps=60, label=label + ' pre')
            rob.move((hx, y_handle + 0.001, z), R_HORIZ, tol=0.003, rtol=0.03, max_steps=60, K=0.5, stall=True,
                     label=label + ' approach', near_factor=1.5)
            rob.set_gripper(True, R_HORIZ, min_steps=12, max_steps=25, label=label + ' grasp')
            y0 = rob.pos[1]
            o_grasp = rob.opening()
            slip = {'y': None}

            def watch(r, slip=slip, o_grasp=o_grasp):
                # the fingers close fully when the handle slips out of them
                if slip['y'] is None and r.state_ok and o_grasp > 0.006 and r.opening() < 0.005:
                    slip['y'] = float(r.pos[1])
            rob.move((hx, hy - PULL, z + 0.001), R_HORIZ, tol=0.003, rtol=0.05, max_steps=110, K=0.5, stall=True,
                     stall_window=6, stall_dist=0.0012, min_steps_stall=12, label=label + ' pull', on_step=watch)
            y_end = rob.pos[1]
            if slip['y'] is not None:
                # the drawer front stops ~4 cm before the slip point (demos: slip at ~0.195, front ~0.155)
                y_end = max(y_end, slip['y'])
            pulled = hy - y_end
            self.log('%s: pulled %.3f m (from y %.3f to %.3f, tcp %.3f, slip %s, grasp open %.4f)' % (
                label, pulled, y0, y_end, rob.pos[1], slip['y'], o_grasp))
            rob.set_gripper(False, R_HORIZ, min_steps=10, max_steps=20, label=label + ' release')
            if best is None or y_end < best:
                best = y_end
            if pulled >= OPEN_MIN:
                break
            # drawer partly open: its handle is now near y_end; re-grasp from there
            self.log('%s: drawer not fully open, retrying' % label)
            rob.move((hx, y_end - 0.08, z), R_HORIZ, tol=0.006, rtol=0.05, max_steps=40, label=label + ' back off')
            y_handle = y_end
        rob.move((hx, best - 0.09, z), R_HORIZ, tol=0.01, rtol=0.06, max_steps=50, settle=False,
                 label=label + ' retreat')
        return best

    def pick(self, xy, label, min_open):
        """Top-down pick from the table at xy. Returns True when the fingers hold something."""
        rob = self.rob
        for attempt in range(2):
            x, y = float(xy[0]), float(xy[1])
            rob.move((x, y, HOVER_Z + 0.08), R_DOWN, tol=0.015, rtol=0.08, max_steps=100, settle=False,
                     label=label + ' over')
            rob.move((x, y, HOVER_Z), R_DOWN, tol=0.004, rtol=0.03, max_steps=60, label=label + ' hover')
            rob.move((x, y, Z_TABLE_GRASP), R_DOWN, tol=0.003, rtol=0.04, max_steps=90, K=0.5, stall=True,
                     stall_window=5, stall_dist=0.001, min_steps_stall=10, label=label + ' descend',
                     zfloor=0.437, near_factor=0.0)
            o = rob.set_gripper(True, R_DOWN, min_steps=12, max_steps=25, label=label + ' grasp')
            if o >= min_open or not rob.state_ok:
                return True
            self.log('%s: grasp missed (opening %.4f), retrying' % (label, o))
            rob.set_gripper(False, R_DOWN, min_steps=8, max_steps=15, label=label + ' reopen')
            rob.move((x, y, HOVER_Z), R_DOWN, tol=0.01, rtol=0.05, max_steps=50, settle=False, label=label + ' up')
        return False

    def carry_and_drop(self, drop, label, release=True):
        rob = self.rob
        x0, y0 = rob.pos[0], rob.pos[1]
        rob.move((x0, y0, CARRY_Z), R_DOWN, tol=0.02, rtol=0.06, max_steps=80, settle=False, label=label + ' lift')
        tx, ty, tz = self.hx + drop[0], self.hy + drop[1], drop[2]
        rob.move((tx, ty, CARRY_Z), R_DOWN, tol=0.01, rtol=0.05, max_steps=100, settle=False,
                 label=label + ' transport')
        rob.move((tx, ty, tz), R_DOWN, tol=0.005, rtol=0.04, max_steps=80, K=0.45, label=label + ' lower')
        if release:
            rob.set_gripper(False, R_DOWN, min_steps=10, max_steps=20, label=label + ' drop')
            rob.move((tx, ty, 0.86), R_DOWN, tol=0.015, rtol=0.06, max_steps=50, settle=False, label=label + ' up')

    def close_drawer(self, y_open, z, label):
        rob = self.rob
        hx, hy = self.hx, self.hy
        # demos: the opened drawer's handle sits at ~hy-0.15 (the tcp overshoots after the handle slips)
        y_pre = min(y_open, hy - 0.15) - 0.08
        rob.move((hx, y_pre, 0.86), R_HORIZ, tol=0.015, rtol=0.08, max_steps=90, settle=False,
                 label=label + ' over')
        rob.move((hx, y_pre, z), R_HORIZ, tol=0.004, rtol=0.03, max_steps=70, label=label + ' pre')
        # approach with the open gripper until contact (stall) or the expected handle position
        rob.move((hx, hy - 0.148, z), R_HORIZ, tol=0.003, rtol=0.03, max_steps=80, K=0.5, stall=True,
                 stall_window=5, stall_dist=0.001, min_steps_stall=10, label=label + ' approach', near_factor=1.5)
        rob.set_gripper(True, R_HORIZ, min_steps=12, max_steps=25, label=label + ' grasp')
        for attempt in range(2):
            rob.move((hx, hy + 0.02, z), R_HORIZ, tol=0.003, rtol=0.05, max_steps=110, K=0.5, stall=True,
                     stall_window=6, stall_dist=0.0012, min_steps_stall=12, label=label + ' push')
            if rob.pos[1] > hy - 0.03:
                break
            self.log('%s: push stopped early at y %.3f' % (label, rob.pos[1]))
        rob.set_gripper(False, R_HORIZ, min_steps=10, max_steps=20, label=label + ' release')
        if rob.pos[1] < hy - 0.03:
            # final attempt: push with the open gripper
            rob.move((hx, hy + 0.02, z), R_HORIZ, tol=0.003, rtol=0.05, max_steps=80, K=0.5, stall=True,
                     label=label + ' push2')
        rob.move((hx, hy - 0.08, z), R_HORIZ, tol=0.006, rtol=0.05, max_steps=60, settle=False,
                 label=label + ' retreat')

    # ------------------------------------------------------------ sequence
    def run(self):
        self.perceive_initial()
        self.y_open_top = self.open_drawer(Z_TOP, 'top')
        got = self.pick(self.cookie, 'cookies', min_open=0.012)
        self.log('cookies picked: %s' % got)
        self.carry_and_drop(DROP_COOKIE, 'cookies')
        self.close_drawer(self.y_open_top, Z_TOP, 'top-close')
        self.y_open_mid = self.open_drawer(Z_MID, 'mid')
        self.redetect_butter()
        got = self.pick(self.butter, 'butter', min_open=0.008)
        self.log('butter picked: %s' % got)
        self.carry_and_drop(DROP_BUTTER, 'butter', release=False)
        # hold briefly at the drop pose (success is usually detected while descending)
        for _ in range(10):
            self.rob.step(self.rob.action_towards(self.rob.pos, R_DOWN, K=0.0, Kr=0.3, min_cmd=0.0))
        self.rob.set_gripper(False, R_DOWN, min_steps=10, max_steps=20, label='butter drop')
        tx, ty = self.hx + DROP_BUTTER[0], self.hy + DROP_BUTTER[1]
        self.rob.move((tx, ty, 0.86), R_DOWN, tol=0.015, rtol=0.06, max_steps=60, settle=False, label='final up')
        for _ in range(20):
            self.rob.step(self.rob.action_towards(self.rob.pos, R_DOWN, K=0.0, Kr=0.3, min_cmd=0.0))
        self.log('sequence finished without episode end')


def main(ctx):
    log = Logger()
    log('controller start')
    task = None
    try:
        task = Task(ctx, log)
        task.run()
    except EpisodeEnded:
        log('episode ended')
    except Exception as e:
        log('ERROR %r\n%s' % (e, traceback.format_exc()))
    finally:
        if task is not None:
            r = task.rob
            st = r.step_times
            log('done: steps %d calls %d complete %s state_ok %s state_fail %d mean step %.3fs wall %.1fs' % (
                r.steps, r.calls, r.complete, r.state_ok, r.state_fail,
                (sum(st) / len(st)) if st else -1, time.time() - r.t0))

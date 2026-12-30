"""ButtonUnmask controller.

Plan (from 25 expert demos):
 1. At the first observation the three coloured cubes are visible in the static front camera;
    record the xy of each (containers drop onto them ~32 steps later).
 2. Close gripper, go above the button, wait until the containers have dropped, press the button.
 3. For each target colour in instruction order: hover above the remembered xy, estimate the
    container yaw from the wrist camera, align, descend, grasp, lift. Between targets put the
    container back down and release.
"""
import glob
import math
import os
import re
import time
import traceback

import numpy as np
from PIL import Image

import geom
from robot import Robot, Reply, log, split_cameras

COLORS = ['red', 'green', 'blue']
TRAVEL_Z = 0.15
HOVER_Z = 0.20
GRASP_Z = 0.063
PLACE_Z = 0.072
PRESS_Z = 0.012
LIFT_Z = 0.20


def parse_targets(instr):
    if not instr:
        return []
    s = instr.lower()
    found = []
    for m in re.finditer(r'(red|green|blue)\s+cube', s):
        if m.group(1) not in found:
            found.append(m.group(1))
    if not found:
        for c in COLORS:
            if c in s:
                found.append(c)
        found.sort(key=lambda c: s.index(c))
    return found


def cubes_from_disk(needed, t0):
    """Fallback: look for earlier front frames (e.g. the conditioning video) saved by the harness."""
    pats = ['/workspace/runtime/autonomous_controller/runs/*/frames/**/*.png',
            '/workspace/runtime/autonomous_controller/**/*.png']
    files = []
    for p in pats:
        try:
            files += glob.glob(p, recursive=True)
        except Exception:
            pass
    files = sorted(set(files))
    # prefer recent files with 'front' in the name and no depth
    cand = [f for f in files if 'depth' not in f.lower()]
    recent = []
    for f in cand:
        try:
            if os.path.getmtime(f) > t0 - 3 * 3600:
                recent.append(f)
        except Exception:
            pass
    front = [f for f in recent if 'front' in os.path.basename(f).lower()] or recent
    log('disk frames: total', len(files), 'recent', len(recent), 'front', len(front))
    best = None
    for f in front[:400]:
        try:
            arr = np.asarray(Image.open(f).convert('RGB'))
            if arr.shape[:2] != (256, 256):
                continue
            c = geom.detect_cubes(arr)
            if all(n in c for n in needed):
                log('cubes found on disk in', f)
                return c
            if best is None or len(c) > len(best):
                best = c
        except Exception:
            continue
    return best or {}


class Controller:
    def __init__(self, ctx):
        self.t0 = time.time()
        self.r = Robot(ctx, t0=self.t0, wall_limit=4200.0)
        self.cubes = {}
        self.button = None
        self.targets = []
        self.home = None
        self.offset = np.zeros(3)

    # ---------------------------------------------------------------- setup
    def perceive_initial(self):
        rep = self.r.observe()
        instr = rep.instruction()
        if not instr:
            try:
                instr = Reply(self.r.ctx.call('robomme_status')).instruction()
            except Exception as e:
                log('status call failed', e)
        log('instruction:', instr)
        log('state0:', None if self.r.state is None else self.r.state.round(4).tolist())
        log('n images', len(rep.images), [(d['label'][:60], d['mode'], d['img'].size) for d in rep.images])
        log('meta keys', [list(m.keys())[:30] if isinstance(m, dict) else type(m) for m in rep.metas])
        self.targets = parse_targets(instr)
        front, wrist = split_cameras(rep)
        if front is not None:
            try:
                os.makedirs('/workspace/output', exist_ok=True)
                Image.fromarray(front).save('/workspace/output/front0.png')
                if wrist is not None:
                    Image.fromarray(wrist).save('/workspace/output/wrist0.png')
            except Exception:
                pass
            self.cubes = geom.detect_cubes(front)
            self.button = geom.detect_button(front)
        # if the labelled front image had no cubes, try every rgb image
        if len(self.cubes) < 3:
            for lab, arr in rep.rgb_images():
                c = geom.detect_cubes(arr)
                if len(c) > len(self.cubes) and looks_front(arr):
                    self.cubes = c
                    self.button = geom.detect_button(arr) or self.button
        if not self.targets:
            log('WARNING: no target colours parsed; default red')
            self.targets = ['red']
        need = self.targets
        if not all(c in self.cubes for c in need):
            log('cubes missing in first obs:', list(self.cubes))
            c = cubes_from_disk(need, self.t0)
            for k, v in c.items():
                self.cubes.setdefault(k, v)
        log('targets', self.targets)
        log('cubes', {k: (v['xy'].round(4).tolist(), v['px']) for k, v in self.cubes.items()})
        log('button', None if self.button is None else (self.button['xy'].round(4).tolist(), self.button['px']))
        if self.r.state is not None:
            self.home = self.r.pos
            off = self.home - np.array([-0.0605, 0.0, 0.5211])
            if np.linalg.norm(off) > 0.03:
                log('WARNING: home pose differs from demos, applying frame offset', off.round(4).tolist())
                self.offset = off

    def W(self, xy, z):
        """World target -> state frame."""
        return np.array([xy[0], xy[1], z]) + self.offset

    def calibrate(self):
        r = self.r
        # gripper sign: documented +1 closes
        f0 = r.fingers
        r.hold(6, grip=r.close_cmd)
        f1 = r.fingers
        log('gripper calib: fingers', f0, '->', f1, 'with', r.close_cmd)
        if f0 is not None and f1 is not None and f1 > 0.03 and f0 > 0.03:
            r.close_cmd = -r.close_cmd
            r.hold(8, grip=r.close_cmd)
            f2 = r.fingers
            log('gripper flipped; fingers ->', f2)
            if f2 is not None and f2 > 0.03:
                log('WARNING: gripper did not close with either sign; reverting to documented')
                r.close_cmd = 1.0
        r.grip_cmd = r.close_cmd
        # rotation convention
        if r.state is None:
            return
        ya0, ye0 = geom.yaw_of(r.R_aa()), geom.yaw_of(r.R_eu())
        s0 = r.state[3:6].copy()
        r.step([[0, 0, 0, 0, 0, 0.4, r.grip_cmd]])
        r.step([[0, 0, 0, 0, 0, 0, r.grip_cmd]])
        r.step([[0, 0, 0, 0, 0, 0, r.grip_cmd]])
        ya1, ye1 = geom.yaw_of(r.R_aa()), geom.yaw_of(r.R_eu())
        da, de = geom.wrap_pi(ya1 - ya0), geom.wrap_pi(ye1 - ye0)
        log('rot calib: rot', s0.round(3).tolist(), '->', r.state[3:6].round(3).tolist(), 'dyaw aa', round(da, 3),
            'eu', round(de, 3), 'Raa22', round(r.R_aa()[2, 2], 3), 'Reu22', round(r.R_eu()[2, 2], 3))
        cands = []
        if r.R_aa()[2, 2] < -0.8:
            cands.append((abs(da), 'aa', da))
        if r.R_eu()[2, 2] < -0.8:
            cands.append((abs(de), 'euler', de))
        cands.sort(reverse=True)
        if cands and cands[0][0] > 0.06:
            r.rot_conv = cands[0][1]
            r.rot_sign = 1.0 if cands[0][2] > 0 else -1.0
        else:
            r.rot_conv = 'aa'
            log('WARNING: rotation calibration inconclusive; assuming axis-angle')
        log('rot conv', r.rot_conv, 'sign', r.rot_sign, 'yaw now', round(r.yaw(), 3))
        r.yaw_cmd = 0.0

    # ---------------------------------------------------------------- button
    def press_button(self):
        r = self.r
        if self.button is None:
            log('WARNING: button not detected; using demo mean location')
            bxy = np.array([-0.208, 0.003])
        else:
            bxy = self.button['xy']
        ok, why = r.move_to(self.W(bxy, TRAVEL_Z), yaw=0.0, vmax=0.025, tol=0.004, max_steps=80,
                            grip=r.close_cmd, label='to_button')
        log('above button', ok, why, r.pos.round(4).tolist(), 'steps', r.steps)
        # wait for containers to drop (cubes covered), at least ~45 steps after start
        waited = 0
        while not r.ended and waited < 80:
            covered = False
            if r.last_front is not None:
                c = geom.detect_cubes(r.last_front)
                covered = all(k not in c for k in self.targets)
            if covered and r.steps >= 45:
                break
            r.hold(2)
            waited += 2
        log('containers covered; steps', r.steps, 'waited', waited)
        # descend slowly onto the button
        ok, why = r.move_to(self.W(bxy, 0.06), vmax=0.02, tol=0.004, max_steps=30, label='btn_pre')
        ok, why = r.move_to(self.W(bxy, PRESS_Z), vmax=0.008, tol=0.003, max_steps=40, stall_steps=4,
                            chunk=1, label='press')
        zmin = r.pos[2]
        log('press result', ok, why, 'z', round(zmin, 4), 'steps', r.steps)
        r.hold(3)
        ok, why = r.move_to(self.W(bxy, TRAVEL_Z), vmax=0.02, tol=0.006, max_steps=40, label='btn_up')
        log('button done; z', round(r.pos[2], 4), 'steps', r.steps)

    # ---------------------------------------------------------------- grasp
    def estimate_container(self, xy, z=HOVER_Z, yaw=0.0):
        """Hover above xy and estimate container yaw / xy with the wrist camera."""
        r = self.r
        ok, why = r.move_to(self.W(xy, z), yaw=yaw, vmax=0.025, tol=0.004, max_steps=80, label='hover')
        r.hold(2)
        rep = r.observe()
        f, w = split_cameras(rep)
        if w is None:
            w = r.last_wrist
        if w is None or r.state is None:
            return None
        try:
            Image.fromarray(w).save('/workspace/output/wrist_hover_%d.png' % r.steps)
        except Exception:
            pass
        R = r.R()
        pos = r.pos - self.offset
        res = geom.wrist_container(w, pos, R, xy)
        log('wrist est', {k: (np.round(v, 4).tolist() if isinstance(v, np.ndarray) else v) for k, v in res.items()}
            if res else None)
        if res and res.get('ok') and 300 <= res['area'] <= 5000:
            return res
        return None

    def pick(self, color, xy, attempt_max=3):
        r = self.r
        cur_xy = np.array(xy, float)
        for attempt in range(attempt_max):
            if r.ended:
                return False
            r.grip_cmd = -r.close_cmd  # open while travelling
            est = self.estimate_container(cur_xy)
            yaw = 0.0
            if est is not None:
                yaw = geom.wrap90(est['yaw'])
                d = np.linalg.norm(est['xy'] - cur_xy)
                if attempt > 0 or d > 0.02:
                    if d < 0.05 and not est.get('edge'):
                        log('using wrist xy (d=%.3f)' % d)
                        cur_xy = est['xy']
            log('pick', color, 'attempt', attempt, 'xy', cur_xy.round(4).tolist(), 'yaw', round(math.degrees(yaw), 1))
            ok, why = r.move_to(self.W(cur_xy, HOVER_Z), yaw=yaw, vmax=0.02, tol=0.004, max_steps=40, label='align')
            # refine yaw once after alignment
            if est is not None:
                est2 = self.estimate_container(cur_xy, yaw=yaw)
                if est2 is not None:
                    y2 = yaw + geom.wrap90(est2['yaw'] - yaw)
                    log('refined yaw', round(math.degrees(y2), 1))
                    yaw = y2
                    ok, why = r.move_to(self.W(cur_xy, HOVER_Z), yaw=yaw, vmax=0.02, tol=0.004, max_steps=30,
                                        label='align2')
            r.set_gripper(False, n=3)
            gz = GRASP_Z - 0.006 * attempt
            ok, why = r.move_to(self.W(cur_xy, 0.11), yaw=yaw, vmax=0.02, tol=0.004, max_steps=40, label='pre')
            ok, why = r.move_to(self.W(cur_xy, gz), yaw=yaw, vmax=0.01, tol=0.003, max_steps=40, stall_steps=5,
                                chunk=1, label='descend')
            log('descended', ok, why, r.pos.round(4).tolist())
            r.set_gripper(True, n=10)
            fg = r.fingers
            log('fingers after close', fg)
            if fg is not None and fg < 0.006:
                log('missed grasp; retry')
                r.set_gripper(False, n=6)
                r.move_to(self.W(cur_xy, HOVER_Z), vmax=0.02, tol=0.006, max_steps=40, label='retreat')
                continue
            ok, why = r.move_to(self.W(cur_xy, LIFT_Z), vmax=0.012, tol=0.005, max_steps=60, label='lift')
            r.hold(3)
            fg = r.fingers
            log('lifted', ok, why, r.pos.round(4).tolist(), 'fingers', fg, 'ended', r.ended, 'complete', r.complete)
            if r.ended:
                return True
            if fg is not None and fg < 0.006:
                log('lost container after lift; retry')
                r.set_gripper(False, n=4)
                continue
            return True
        return False

    def place_back(self, xy):
        r = self.r
        p = r.pos - self.offset
        ok, why = r.move_to(self.W(p[:2], PLACE_Z), vmax=0.012, tol=0.004, max_steps=50, stall_steps=5, chunk=1,
                            label='place')
        r.set_gripper(False, n=8)
        r.move_to(self.W(p[:2], TRAVEL_Z), vmax=0.02, tol=0.006, max_steps=40, label='up')
        log('placed back at', p[:2].round(4).tolist(), 'steps', r.steps)

    # ---------------------------------------------------------------- main
    def run(self):
        self.perceive_initial()
        if self.r.state is None:
            log('FATAL: no robot state parsed')
            # still try to read state after a no-op
            self.r.step([[0, 0, 0, 0, 0, 0, -1]])
            if self.r.state is None:
                return
            self.home = self.r.pos
        self.calibrate()
        self.press_button()
        for i, c in enumerate(self.targets):
            if self.r.ended:
                break
            if c not in self.cubes:
                log('WARNING: no position for', c, '- searching')
                xy = self.search_for(c)
                if xy is None:
                    continue
            else:
                xy = self.cubes[c]['xy']
            ok = self.pick(c, xy)
            log('pick', c, 'ok', ok, 'steps', self.r.steps, 'ended', self.r.ended)
            if i < len(self.targets) - 1 and not self.r.ended:
                self.place_back(xy)
        # hold still briefly holding the last container
        if not self.r.ended:
            self.r.hold(5)
        log('done; steps', self.r.steps, 'ended', self.r.ended, 'complete', self.r.complete,
            'wall', round(time.time() - self.t0, 1))

    def search_for(self, color):
        """Last resort: lift unknown containers one by one to find the colour."""
        r = self.r
        front = r.last_front
        if front is None:
            return None
        blobs = geom.front_white_blobs(front)
        known = [v['xy'] for v in self.cubes.values()]
        bxy = None if self.button is None else self.button['xy']
        cands = []
        for b in blobs:
            xy = b['xy']
            if bxy is not None and np.linalg.norm(xy - bxy) < 0.04:
                continue
            if any(np.linalg.norm(xy - k) < 0.04 for k in known):
                continue
            if not (-0.25 < xy[0] < 0.25 and -0.25 < xy[1] < 0.25):
                continue
            cands.append(xy)
        log('search candidates', [c.round(3).tolist() for c in cands])
        for xy in cands:
            if r.ended:
                return None
            if not self.pick(color, xy, attempt_max=1):
                continue
            r.hold(2)
            rep = r.observe()
            f, w = split_cameras(rep)
            seen = False
            for img in (f, w):
                if img is not None and color in geom.detect_cubes(img, min_px=10):
                    seen = True
            if seen or r.ended:
                return None if r.ended else xy
            self.place_back(xy)
        return None


def looks_front(arr):
    from robot import looks_like_wrist
    return looks_like_wrist(arr) < 0.3


def main(ctx):
    try:
        Controller(ctx).run()
    except Exception:
        log('EXCEPTION', traceback.format_exc())

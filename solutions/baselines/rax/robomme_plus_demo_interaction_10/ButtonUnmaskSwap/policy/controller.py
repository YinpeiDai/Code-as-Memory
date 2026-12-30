"""ButtonUnmaskSwap controller: track containers in world xy from depth, press buttons, pick targets in order."""
import math
import os
import re
import sys
import time
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from geom import rect_yaw  # noqa: E402
from perception import (Tracker, detect_buttons, detect_containers, detect_cubes, fuse)  # noqa: E402
from robot import Log, Robot, wrap  # noqa: E402

HOVER_Z = 0.20
GRASP_Z = 0.063
PLACE_Z = 0.066
PRESS_Z = 0.018
PRESS_HIGH = 0.30
VIEW_POSE = np.array([-0.06, 0.0, 0.50])
FALLBACK_BUTTONS = [np.array([-0.19, 0.072]), np.array([-0.17, -0.10])]
MAX_WALL = 4000


class Task:
    def __init__(self, ctx):
        self.log = Log()
        self.r = Robot(ctx, self.log)
        self.tr = Tracker(self.log)
        self.r.on_obs.append(self.on_obs)
        self.t_start = time.time()
        self.buttons = []
        self.targets = []
        self.excluded = set()
        self.results = []
        self.robot_mask = None
        self.wrist_min_depth = 85
        self.last_wrist_dets = []

    # -------------------------------------------------------------- perception
    def on_obs(self, r):
        if r.front is None or r.fd is None or 'front' not in r.cams:
            return
        cf = r.cams['front']
        cw = r.cams.get('wrist')
        st = r.state
        if r.t <= 3 and cw is not None and r.wrist is not None:
            cubes = detect_cubes(cf, r.front, r.fd)
            if st[2] > 0.3:
                cubes = detect_cubes(cw, r.wrist, r.wd) + cubes
            if cubes:
                self.tr.add_cubes(cubes)
        ex = st[:2] if st[2] < 0.16 else None
        self.wrist_min_depth = 85 if (self.robot_mask is None or st[6] + st[7] < 0.07) else 40
        df = detect_containers(cf, r.fd, r.front, ex, 0.05)
        dw = []
        if cw is not None and r.wd is not None:
            dw = detect_containers(cw, r.wd, r.wrist, min_depth_mm=self.wrist_min_depth, pix_mask=self.robot_mask)
        dl = [dw, df] if st[2] > 0.3 else [df, dw]
        dets = fuse(dl)
        self.last_wrist_dets = dw
        self.tr.full_view = bool(st[2] > 0.4 and not any(t.held for t in self.tr.tracks))
        self.tr.update(dets, r.t, held_xy=st[:2])

    def target_xy(self, trk, lead=3):
        return trk.xy + trk.v * lead

    # -------------------------------------------------------------- phases
    def setup(self):
        self.r.observe()
        ins = self.r.instruction
        self.log('instruction:', ins)
        self.targets = re.findall(r'hiding the (\w+) cube', ins)
        if not self.targets:
            self.targets = re.findall(r'(\w+) cube', ins)
        self.log('targets', self.targets)
        r = self.r
        bl = []
        if r.wd is not None and 'wrist' in r.cams:
            bl = detect_buttons(r.cams['wrist'], r.wd, r.wrist)
        if len(bl) < 2 and 'front' in r.cams:
            bl = detect_buttons(r.cams['front'], r.fd, r.front)
        bl = sorted(bl, key=lambda b: -b['n'])[:2]
        if len(bl) == 2:
            self.buttons = sorted([b['xy'] for b in bl], key=lambda p: -p[1])
        else:
            self.log('button detection failed', len(bl))
            self.buttons = FALLBACK_BUTTONS
        self.tr.button_xy = list(self.buttons)
        if r.wd is not None:
            from scipy import ndimage
            self.robot_mask = ndimage.binary_dilation(r.wd < 110, iterations=3)
            self.wrist_min_depth = 40
            self.log('robot mask px', int(self.robot_mask.sum()))
        clutter = []
        if r.wd is not None:
            clutter += [d['xy'] for d in detect_containers(r.cams['wrist'], r.wd, r.wrist, min_depth_mm=85, pix_mask=self.robot_mask)]
        clutter += [d['xy'] for d in detect_containers(r.cams['front'], r.fd, r.front)]
        self.tr.clutter = clutter
        self.log('buttons', [b.round(3).tolist() for b in self.buttons], 'clutter', [c.round(3).tolist() for c in clutter])
        r.save('init')

    def press(self, bxy):
        r = self.r
        high = np.array([bxy[0], bxy[1], PRESS_HIGH])
        r.move_to(high, yaw_target=0.0, close=True, tol=0.012, vmax=0.05, max_steps=60)
        r.move_to(np.array([bxy[0], bxy[1], 0.07]), yaw_target=0.0, close=True, tol=0.008, vmax=0.05, max_steps=30)
        r.move_to(np.array([bxy[0], bxy[1], PRESS_Z]), yaw_target=0.0, close=True, tol=0.003, vmax=0.025, max_steps=30,
                  stop_fn=lambda: r.pos[2] < 0.026)
        self.log(f'press bottom z={r.pos[2]:.3f} xy={r.pos[:2].round(3).tolist()} t={r.t}')
        r.hold(2, True, 0.0, target=np.array([bxy[0], bxy[1], PRESS_Z]))
        r.save('press')
        r.move_to(high, yaw_target=0.0, close=True, tol=0.02, vmax=0.05, max_steps=30)

    def press_buttons(self):
        for b in self.buttons:
            self.press(b)
            if self.r.ended:
                return
        self.r.move_to(VIEW_POSE, yaw_target=0.0, close=False, tol=0.02, vmax=0.05, max_steps=40)

    def wait_motion(self):
        r = self.r
        while not r.ended:
            if self.tr.initialized and self.tr.still >= 12 and r.t > 200:
                self.log(f'motion stopped at t={r.t}; freezing tracks')
                self.tr.frozen = True
                for tk in self.tr.tracks:
                    tk.v[:] = 0
                break
            if r.t >= 330:
                self.log(f'motion wait timeout t={r.t} (continuous?) still={self.tr.still}')
                self.tr.max_gate = 0.10
                break
            r.hold(1, False, 0.0, target=VIEW_POSE)
            if r.t % 25 == 0:
                self.log('t', r.t, self.tr.summary())
        self.log('tracks after motion:', self.tr.summary())
        r.save('settled')

    def refresh_view(self, trk):
        """Continuous motion: go up to the full top-down view so the wrist re-sees every container."""
        r = self.r
        r.move_to(VIEW_POSE, yaw_target=0.0, close=False, tol=0.03, ytol=0.3, vmax=0.05, max_steps=25)
        for k in range(15):
            if r.ended or (k >= 2 and trk.miss == 0):
                break
            r.hold(1, False, 0.0, target=VIEW_POSE)
        self.log(f'refresh t={r.t} target {trk.content} miss={trk.miss} tracks {self.tr.summary()}')

    def container_yaw(self, trk):
        """Yaw of container top from the latest wrist detection near the track."""
        best = None
        for d in getattr(self, 'last_wrist_dets', []):
            dd = np.linalg.norm(d['xy'] - trk.xy)
            if dd < 0.03 and not d.get('merged') and (best is None or dd < best[0]):
                best = (dd, d)
        if best is None:
            return None
        return rect_yaw(best[1]['pts'])

    def yaw_goal(self, cyaw):
        if cyaw is None:
            return None
        cur = self.r.yaw
        cands = [cyaw + k * math.pi / 2 for k in range(-3, 4)]
        return min(cands, key=lambda a: abs(wrap(a - cur)) + 0.3 * abs(a))

    def revealed_color(self, xy, want=None):
        r = self.r
        cubes = detect_cubes(r.cams['front'], r.front, r.fd)
        near = [c for c in cubes if np.linalg.norm(c['xy'] - xy) < 0.05 and (c['color'] != 'white' or want == 'white')]
        if not near:
            return None, cubes
        c = min(near, key=lambda c: np.linalg.norm(c['xy'] - xy))
        return c['color'], cubes

    def pick(self, trk, keep):
        r = self.r
        for attempt in range(3):
            if r.ended:
                return 'ended'
            yaw_t = [self.yaw_goal(self.container_yaw(trk)) or 0.0]

            def hover_target():
                if self.tr.frozen and r.pos[2] > 0.15:
                    near = [d for d in self.last_wrist_dets if np.linalg.norm(d['xy'] - trk.xy) < 0.025 and not d.get('merged')]
                    if near:
                        trk.xy = min(near, key=lambda d: np.linalg.norm(d['xy'] - trk.xy))['xy'].copy()
                cy = self.container_yaw(trk)
                if cy is not None:
                    yaw_t[0] = self.yaw_goal(cy)
                xy = self.target_xy(trk)
                return np.array([xy[0], xy[1], HOVER_Z]), yaw_t[0]

            # approach hover with servo, until aligned
            cont = not self.tr.frozen
            ok = r.move_to(hover_target()[0], yaw_t[0], close=False, tol=0.012 if cont else 0.006, ytol=0.06 if cont else 0.04,
                           vmax=0.035, max_steps=45 if cont else 80, target_fn=hover_target)
            self.log(f'hover reached={ok} pos={r.pos.round(3).tolist()} yaw={r.yaw:.2f} trk={trk.xy.round(3).tolist()} '
                     f'v={trk.v.round(4).tolist()} miss={trk.miss}')
            r.save(f'hover_{trk.content}')
            locked = [None]

            def descend_target():
                if trk.miss == 0 and r.pos[2] > 0.085 and (locked[0] is None or np.linalg.norm(trk.xy - locked[0]) < 0.03):
                    xy = self.target_xy(trk, lead=2)
                    locked[0] = xy
                elif locked[0] is None:
                    locked[0] = trk.xy.copy()
                xy = locked[0]
                return np.array([xy[0], xy[1], GRASP_Z]), yaw_t[0]

            r.move_to(descend_target()[0], yaw_t[0], close=False, tol=0.004, ytol=0.05, vmax=0.025, max_steps=60,
                      target_fn=descend_target)
            self.log(f'descended pos={r.pos.round(3).tolist()} yaw={r.yaw:.2f}')
            r.hold(8, True, yaw_t[0], target=np.array([r.pos[0], r.pos[1], GRASP_Z]))
            fw = r.fingers
            self.log(f'grip fingers={fw:.4f}')
            r.save(f'grip_{trk.content}')
            if fw < 0.008:
                self.log('grasp missed; reopen and retry')
                r.hold(5, False, yaw_t[0])
                r.move_to(np.array([r.pos[0], r.pos[1], HOVER_Z]), yaw_t[0], close=False, tol=0.01, vmax=0.03, max_steps=30)
                continue
            gxy = r.pos[:2].copy()
            trk.held = True
            r.move_to(np.array([gxy[0], gxy[1], HOVER_Z]), yaw_t[0], close=True, tol=0.008, vmax=0.03, max_steps=50)
            r.hold(2, True, yaw_t[0])
            fw = r.fingers
            col, cubes = self.revealed_color(gxy, trk.content)
            self.log(f'lifted fingers={fw:.4f} revealed={col} cubes={[(c["color"], c["xy"].round(3).tolist()) for c in cubes]} '
                     f'complete={r.complete} ended={r.ended}')
            r.save(f'lift_{trk.content}')
            if fw < 0.008:
                self.log('lost container during lift')
                trk.held = False
                trk.xy = gxy
                trk.miss = 0
                r.hold(3, False, yaw_t[0])
                continue
            return dict(gxy=gxy, yaw=yaw_t[0], color=col)
        return None

    def put_down(self, trk, info):
        r = self.r
        g = info['gxy']
        r.move_to(np.array([g[0], g[1], PLACE_Z]), info['yaw'], close=True, tol=0.004, vmax=0.025, max_steps=50)
        r.hold(6, False, info['yaw'])
        trk.held = False
        trk.xy = g.copy()
        trk.v[:] = 0
        trk.miss = 0
        r.move_to(np.array([g[0], g[1], HOVER_Z]), info['yaw'], close=False, tol=0.01, vmax=0.03, max_steps=40)

    def run(self):
        self.setup()
        self.press_buttons()
        self.wait_motion()
        for k, color in enumerate(self.targets):
            if self.r.ended:
                break
            last = (k == len(self.targets) - 1)
            tried = set()
            for attempt in range(3):
                if self.r.ended:
                    break
                trk = self.tr.by_color(color)
                if trk is None or trk.id in tried:
                    cands = [t for t in self.tr.tracks if t.id not in tried and not t.held and t.content in (None, color)]
                    if not cands:
                        self.log(f'no candidate track for {color}; tracks {self.tr.summary()}')
                        break
                    trk = cands[0]
                tried.add(trk.id)
                if not self.tr.frozen:
                    self.refresh_view(trk)
                self.log(f'=== pick {color} track {trk.id} at {trk.xy.round(3).tolist()} t={self.r.t}')
                info = self.pick(trk, keep=last)
                if info is None:
                    self.log(f'pick failed for {color}')
                    break
                rc = info['color']
                if rc is not None and rc != color:
                    self.log(f'WRONG container: revealed {rc} expected {color}; complete={self.r.complete} ended={self.r.ended}')
                    self.put_down(trk, info)
                    other = self.tr.by_color(rc)
                    trk.content = rc
                    if other is not None and other is not trk:
                        other.content = color
                    continue
                if not last:
                    self.put_down(trk, info)
                else:
                    self.r.hold(10, True, info['yaw'])
                break
            self.log(f'after {color}: complete={self.r.complete} ended={self.r.ended} t={self.r.t}')
        self.log(f'END t={self.r.t} complete={self.r.complete} ended={self.r.ended} wall={time.time() - self.t_start:.0f}s')


def main(ctx):
    task = None
    try:
        task = Task(ctx)
        task.run()
    except Exception:
        msg = traceback.format_exc()
        if task is not None:
            task.log('FATAL', msg)
        else:
            print('FATAL', msg, flush=True)

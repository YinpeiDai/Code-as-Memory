"""T15 ButterFrypanPourMilkTwice controller.

Phases / transitions:
  SCENE   : agentview overview from home -> butter/milk/pan rough xy.  fail -> re-observe (3x) then use wrist sweep
  BUTTER  : hover over butter, wrist refine (xy, yaw, top z), descend, close, verify finger gap, lift.
            fail -> open, lift, re-perceive from agentview, retry (max 4)
  PLACE   : carry to pan centre (wrist refine circle), lower, open, lift. verify butter on pan (agentview).
            butter dropped while carrying -> back to BUTTER
  MILK    : hover over milk, wrist refine (xy, yaw, top), descend until top-0.03 or stall, close, verify gap, lift.
            fail -> open, lift, retry (max 4)
  POUR    : go to pour pose over pan, tilt -105deg, back upright, tilt again ... until task_complete (max 5 tilts)
            milk lost -> MILK
Episode end / task_complete -> return.
"""
import time, traceback
import numpy as np
from scipy.spatial.transform import Rotation as R
from lib import Robot, log
import percep as pc

VERSION = 'v1'
R0 = R.from_euler('xyz', [np.pi, 0, 0])   # top-down, fingers close along world y
SAFE_Z = 0.65             # carry height (ep1 ok)
HOVER_Z = 0.65            # wrist inspection height above objects
BUTTER_GRASP_DZ = -0.002  # EE z = butter top + this (ep1: top 0.441, EE 0.439 ok)
MILK_GRASP_DOWN = 0.033   # EE z = milk top - this (ep1: top ~0.55-0.56, EE 0.52-0.525 ok)
PLACE_Z_ABOVE_TABLE = 0.025  # EE z when releasing butter (ep1 0.455 with table 0.431)
POUR_OFFSET = 0.023       # EE offset from pan centre along swing dir (ep1)
POUR_Z = 0.65
POUR_DEG = -105.0
HOME = [-0.06, 0.0, 0.67]   # initial pose: arm clear of agentview table region
T0 = time.time()


def yaw_rot(psi):
    return R.from_euler('z', psi) * R0


def finger_gap(rb):
    return float(rb.state[6] - rb.state[7])


class Ctl:
    def __init__(self, ctx):
        self.ctx = ctx
        self.rb = Robot(ctx)
        self.scene = {}

    def done(self):
        return self.rb.ended or self.rb.complete

    def info(self, *a):
        log(f'[{VERSION} t={time.time()-T0:.0f}s rem={self.rb.remaining}]', *a)

    # ---------- motion helpers
    def goto(self, p, rot, grip, tol=0.006, max_steps=150, chunk=4, kp=0.7):
        return self.rb.move_to(p, rot, grip=grip, tol=tol, rtol=0.04, chunk=chunk, kp=kp, kr=0.7, max_steps=max_steps)

    def lift(self, z=SAFE_Z, grip=None, rot=None):
        p = self.rb.pos; p[2] = z
        return self.goto(p, rot if rot is not None else self.rb.rot, grip if grip is not None else self.rb.grip, tol=0.01, max_steps=80)

    def transit(self, xy, z, rot, grip):
        """lift to z, then move in xy at that height (rotating along the way)."""
        p = self.rb.pos
        if p[2] < z - 0.03:
            self.goto([p[0], p[1], z], self.rb.rot, grip, tol=0.015, max_steps=60)
        return self.goto([xy[0], xy[1], z], rot, grip, tol=0.008, max_steps=200, chunk=5)

    def descend(self, xy, z, rot, grip, max_steps=80):
        """slow descent with stall detection; returns final z."""
        last = []
        steps = 0
        while steps < max_steps and not self.done():
            p = self.rb.pos
            if abs(p[2] - z) < 0.003 and np.linalg.norm(p[:2] - xy) < 0.004:
                break
            self.rb.servo([xy[0], xy[1], z], rot, grip, n=2, kp=0.6, kr=0.7)
            steps += 2
            last.append(self.rb.pos[2])
            if len(last) > 4 and abs(last[-4] - last[-1]) < 0.0015 and last[-1] > z + 0.004:
                self.info('descend stall at z', round(last[-1], 4), 'target', round(z, 4))
                break
        return self.rb.pos[2]

    def close(self, n=16):
        for _ in range(n // 4):
            self.rb.servo(self.rb.pos, self.rb.rot, grip=1, n=4)
        return finger_gap(self.rb)

    def open(self, n=12):
        for _ in range(n // 4):
            self.rb.servo(self.rb.pos, self.rb.rot, grip=-1, n=4)
        return finger_gap(self.rb)

    def observe(self):
        meta, imgs = self.rb.observe()
        return meta, imgs

    # ---------- perception
    def go_home(self):
        p = self.rb.pos
        if p[2] < SAFE_Z - 0.03:
            self.goto([p[0], p[1], SAFE_Z], self.rb.rot, self.rb.grip, tol=0.015, max_steps=60)
        self.goto(HOME, R0, self.rb.grip, tol=0.02, max_steps=150, chunk=5)

    def perceive_scene(self, home=True):
        if home:
            self.go_home()
        meta, imgs = self.observe()
        tz, objs = pc.scene_objects(meta, imgs)
        b, m, p = pc.classify(objs)
        res = dict(tz=tz, butter=b[0]['xy'] if b else None, milk=m[0]['xy'] if m else None, pan=None)
        if p:
            pr = pc.refine_pan(meta, imgs, p[0]['xy'], cam='agentview')
            res['pan'] = pr['xy'] if pr else p[0]['xy']
            res['pan_r'] = pr['r'] if pr else 0.09
        self.info('scene', {k: (np.round(v, 3).tolist() if isinstance(v, np.ndarray) else v) for k, v in res.items()},
                  'nobj', len(objs))
        return res

    # ---------- phases
    def grasp_butter(self, xy0, attempt):
        rb = self.rb
        self.transit(xy0, HOVER_Z, R0, -1)
        meta, imgs = self.observe()
        br = pc.refine_butter(meta, imgs, np.asarray(xy0))
        if br is None:
            self.info('butter wrist refine failed')
            return False
        psi = pc.wrap_half(br['long_ang'])
        rot = yaw_rot(psi)
        self.info('butter', np.round(br['xy'], 4).tolist(), 'L,W', round(br['L'], 3), round(br['W'], 3),
                  'yaw', round(np.rad2deg(psi), 1), 'top', round(br['top_z'], 4))
        xy = br['xy']
        self.goto([xy[0], xy[1], br['top_z'] + 0.06], rot, -1, tol=0.004, max_steps=120, chunk=3)
        zt = max(br['top_z'] + BUTTER_GRASP_DZ - 0.002 * attempt, br['tz'] + 0.006)
        self.descend(xy, zt, rot, -1)
        gap = self.close()
        self.lift(br['top_z'] + 0.10, grip=1)
        gap2 = finger_gap(rb)
        self.info('butter grasp gap', round(gap, 4), 'after lift', round(gap2, 4))
        return gap2 > 0.012

    def place_butter(self, pan_xy):
        rb = self.rb
        self.transit(pan_xy, SAFE_Z, R0 if True else rb.rot, 1)
        if finger_gap(rb) < 0.012:
            self.info('butter lost during carry')
            return False
        meta, imgs = self.observe()
        pr = pc.refine_pan(meta, imgs, np.asarray(pan_xy))
        if pr is not None and np.linalg.norm(pr['xy'] - pan_xy) < 0.06:
            pan_xy = pr['xy']; self.scene['pan'] = pan_xy; self.scene['pan_r'] = pr['r']
            self.info('pan wrist', np.round(pan_xy, 4).tolist(), 'r', round(pr['r'], 3), 'inl', pr['inliers'])
        tz = self.scene.get('tz', 0.431)
        self.goto([pan_xy[0], pan_xy[1], tz + 0.08], rb.rot, 1, tol=0.005, max_steps=120)
        self.descend(pan_xy, tz + PLACE_Z_ABOVE_TABLE, rb.rot, 1, max_steps=40)
        self.open()
        self.lift(SAFE_Z, grip=-1)
        return True

    def butter_in_pan(self):
        s = self.perceive_scene()
        pan = s.get('pan'); b = s.get('butter')
        if pan is None:
            return None
        if b is None:
            return True   # merged into pan component -> probably in pan
        d = np.linalg.norm(np.asarray(b) - np.asarray(pan))
        self.info('butter-pan dist', round(d, 3))
        return d < s.get('pan_r', 0.09) - 0.01

    def grasp_milk(self, xy0, attempt):
        rb = self.rb
        self.transit(xy0, HOVER_Z + 0.03, R0, -1)
        meta, imgs = self.observe()
        mr = pc.refine_milk(meta, imgs, np.asarray(xy0))
        if mr is None:
            self.info('milk wrist refine failed')
            return False
        psi = pc.wrap_quarter(mr['ang'])
        rot = yaw_rot(psi)
        self.milk_psi = psi
        xy = mr['xy']
        self.info('milk', np.round(xy, 4).tolist(), 'L,W', round(mr['L'], 3), round(mr['W'], 3), 'yaw',
                  round(np.rad2deg(psi), 1), 'top', round(mr['top_z'], 4))
        self.goto([xy[0], xy[1], mr['top_z'] + 0.06], rot, -1, tol=0.004, max_steps=120, chunk=3)
        zt = mr['top_z'] - MILK_GRASP_DOWN - 0.005 * attempt
        zf = self.descend(xy, zt, rot, -1, max_steps=60)
        gap = self.close()
        self.lift(SAFE_Z, grip=1)
        gap2 = finger_gap(rb)
        self.info('milk grasp z', round(zf, 4), 'gap', round(gap, 4), 'after lift', round(gap2, 4))
        return gap2 > 0.025

    def pour(self, pan_xy, n_tilts=2, deg=POUR_DEG, offset=POUR_OFFSET):
        rb = self.rb
        psi = getattr(self, 'milk_psi', 0.0)
        rot = yaw_rot(psi)
        swing = R.from_euler('z', psi).apply([0, -1, 0])[:2]
        axis = R.from_euler('z', psi).apply([1, 0, 0])
        P = np.array([pan_xy[0] + offset * swing[0], pan_xy[1] + offset * swing[1], POUR_Z])
        self.transit(P[:2], POUR_Z, rot, 1)
        for k in range(n_tilts):
            if self.done():
                return
            for d in [-30, -60, -90, deg]:
                rt = R.from_rotvec(axis * np.deg2rad(d)) * rot
                self.goto(P, rt, 1, tol=0.008, max_steps=40, chunk=3, kp=0.6)
                if self.done():
                    return
            self.rb.hold(6)
            for d in [-60, -20, 0]:
                rt = R.from_rotvec(axis * np.deg2rad(d)) * rot
                self.goto(P, rt, 1, tol=0.008, max_steps=40, chunk=3, kp=0.6)
                if self.done():
                    return
            self.info('tilt', k + 1, 'done; gap', round(finger_gap(rb), 4), 'complete', rb.complete)

    def run(self):
        rb = self.rb
        self.info('start state', np.round(rb.state, 3).tolist())
        # SCENE
        s = None
        for i in range(3):
            s = self.perceive_scene(home=True)
            if s['butter'] is not None and s['milk'] is not None and s['pan'] is not None:
                break
        self.scene = s
        skip_butter = False
        if s['butter'] is not None and s['pan'] is not None and \
                np.linalg.norm(np.asarray(s['butter']) - np.asarray(s['pan'])) < s.get('pan_r', 0.09) - 0.015:
            self.info('butter already in pan -> skip butter phase')
            skip_butter = True
        # BUTTER + PLACE
        for attempt in range(0 if skip_butter else 4):
            if self.done(): return
            if s['butter'] is None:
                s2 = self.perceive_scene(); s['butter'] = s2['butter']
                if s['butter'] is None:
                    self.info('no butter found'); break
            ok = self.grasp_butter(s['butter'], attempt)
            if not ok:
                self.open(); self.lift(SAFE_Z, grip=-1)
                self.goto([rb.pos[0], rb.pos[1], SAFE_Z], R0, -1)
                s2 = self.perceive_scene(); s['butter'] = s2['butter'] if s2['butter'] is not None else s['butter']
                continue
            if self.place_butter(self.scene['pan']):
                inpan = self.butter_in_pan()
                self.info('butter in pan?', inpan)
                if inpan is not False:
                    break
                s2 = self.perceive_scene(); s['butter'] = s2['butter']
            else:
                s2 = self.perceive_scene(); s['butter'] = s2['butter']
        # MILK + POUR
        tilts = 0
        for attempt in range(4):
            if self.done(): return
            s2 = self.perceive_scene()
            mxy = s2['milk'] if s2['milk'] is not None else s['milk']
            if mxy is None:
                self.info('no milk found'); return
            if not self.grasp_milk(mxy, attempt):
                self.open(); self.lift(SAFE_Z, grip=-1)
                continue
            pan = self.scene['pan']
            self.pour(pan, n_tilts=2)
            tilts += 2
            if self.done(): return
            # not complete yet: extra tilts while holding
            for extra in range(3):
                if finger_gap(rb) < 0.02 or self.done():
                    break
                self.pour(pan, n_tilts=1, deg=POUR_DEG - 10 * (extra + 1), offset=POUR_OFFSET * (1 - 0.5 * extra))
            if self.done(): return
            # lost the milk? put down / retry grasp
            self.open(); self.lift(SAFE_Z, grip=-1)


def main(ctx):
    c = None
    for k in range(4):
        try:
            if c is None:
                c = Ctl(ctx)
            else:
                c.rb.refresh()
            if c.done():
                break
            c.run()
            if c.done():
                break
        except Exception:
            log('EXC', traceback.format_exc())
            time.sleep(0.5)
        if c is not None and time.time() - T0 > 3600:
            break
    if c is not None:
        c.info('END complete', c.rb.complete, 'ended', c.rb.ended)

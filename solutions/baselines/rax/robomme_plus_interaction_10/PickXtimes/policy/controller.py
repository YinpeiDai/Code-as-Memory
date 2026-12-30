"""PickXtimes controller: pick the named cube, place on target N times, press button."""
import os, re, sys, time, json, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from robot import Robot, OPEN, CLOSE, wrap_q, EpisodeEnded
import scene as S
from tracker import Tracker, detect_ring

SAFE_Z = 0.15
WORDS = {'one': 1, 'once': 1, 'two': 2, 'twice': 2, 'three': 3, 'thrice': 3, 'four': 4, 'five': 5,
         'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10, 'eleven': 11, 'twelve': 12}
LOGF = '/workspace/output/controller_log.txt'
T0 = time.time()
WALL_LIMIT = 4100


def log(*a):
    s = '[%6.1f] ' % (time.time() - T0) + ' '.join(str(x) for x in a)
    print(s, flush=True)
    try:
        os.makedirs(os.path.dirname(LOGF), exist_ok=True)
        with open(LOGF, 'a') as f:
            f.write(s + '\n')
    except Exception:
        pass


def parse_instruction(text):
    text = (text or '').lower()
    color = None
    m = re.search(r'pick up the (\w+) cube', text)
    if m and m.group(1) in S.COLORS:
        color = m.group(1)
    if color is None:
        for c in S.COLORS:
            if c in text:
                color = c
                break
    n = 1
    m = re.search(r'(\d+|' + '|'.join(WORDS) + r')\s+times', text)
    if m:
        w = m.group(1)
        n = int(w) if w.isdigit() else WORDS.get(w, 1)
    elif 'twice' in text:
        n = 2
    return color, max(1, min(12, n))


class Task:
    def __init__(self, ctx):
        self.r = Robot(ctx, log)
        self.color = None
        self.N = 1
        self.target = None
        self.button = None
        self.cube = None  # dict xy, ztop, yaw
        self.tr = Tracker(log)
        self.r.hook = self._hook

    def _hook(self, m, im):
        ring = detect_ring(m, im)
        if ring is None:
            return
        xy = ring[0]
        p = self.r.pos
        if p[2] < 0.11 and np.linalg.norm(p[:2] - xy) < 0.09:
            return  # gripper/cube may occlude part of the ring -> biased centre
        self.tr.add(m.get('step_id'), xy)

    # -------------------------------------------------------------- perception
    def front_scan(self, need_cube=True):
        """Move to a viewing pose that does not occlude, detect everything in front cam."""
        r = self.r
        r.move_to([-0.06, 0.0, 0.45], 0.0, r.grip, tol=0.02, rtol=0.2, max_steps=40, chunk=2)
        r.step([[0, 0, 0, 0, 0, 0, r.grip]])
        r.observe()
        return self.detect_front()

    def detect_front(self):
        r = self.r
        m, im = r.meta, r.imgs
        ex = S.robot_mask_front((256, 256))
        if r.pos[2] < 0.4 or abs(r.pos[0] + 0.06) > 0.05:
            ex = None
        t = S.find_target(m, im, 'front', exclude=ex)
        if t is not None and t['n'] >= 20:
            self.target = t
        b = S.find_button(m, im, 'front', exclude=ex)
        if b is not None:
            self.button = b
        cs = S.color_objects(m, im, 'front', self.color, exclude=ex) if self.color else []
        if cs:
            c = max(cs, key=lambda o: o['n'])
            if c['ztop'] < 0.09:
                self.cube = dict(xy=c['xy'], ztop=c['ztop'], yaw=c['yaw'])
                return True
        return False

    def wrist_cube(self, near_xy=None, maxd=0.06):
        r = self.r
        r.observe()
        cs = S.color_objects(r.meta, r.imgs, 'wrist', self.color, min_size=30)
        cs = [c for c in cs if c['ztop'] < 0.09]
        if near_xy is not None:
            cs = [c for c in cs if np.linalg.norm(c['xy'] - near_xy) < maxd]
        if not cs:
            return None
        return max(cs, key=lambda o: o['n'])

    # -------------------------------------------------------------- init
    def init(self):
        r = self.r
        r.observe()
        instr = r.meta.get('instruction') or ''
        self.color, self.N = parse_instruction(instr)
        log('instruction:', instr, '-> color', self.color, 'N', self.N)
        log('state', np.round(r.state, 4).tolist(), 'remaining', r.remaining)
        ok = self.detect_front()
        for _ in range(2):
            if ok and self.target is not None and self.button is not None:
                break
            ok = self.front_scan()
        self.watch_target(80)
        log('target', None if self.target is None else np.round(self.target['xy'], 4),
            'button', None if self.button is None else (np.round(self.button['xy'], 4), round(self.button['ztop'], 4)),
            'cube', None if self.cube is None else (np.round(self.cube['xy'], 4), round(self.cube['yaw'], 3)))

    def watch_target(self, max_steps=80):
        """Hold still (front camera unoccluded) until the target motion model is valid."""
        r = self.r
        p0, y0 = r.pos, r.yaw
        n = 0
        while n < max_steps and not self.tr.valid(r.t):
            row, _, _ = r.action_to(p0, y0, r.grip, gain=1.0)
            r.step([row])
            n += 1
        md = self.tr.fit()
        log('watch_target: steps', n, 'obs', len(self.tr.obs), 'valid', self.tr.valid(r.t), 'mode', self.tr.current()[0],
            None if md is None else ('w %.4f rms %.4f span %d' % (md['m'][1], md['rms'], md['span'])))
        return self.tr.valid(r.t)

    def target_xy(self, dt=0):
        p = self.tr.predict(self.r.t + dt)
        if p is None and self.target is not None:
            p = np.array(self.target['xy'])
        return p

    # -------------------------------------------------------------- pick
    def pick(self):
        r = self.r
        if self.cube is None:
            if not self.front_scan():
                log('pick: cube not found')
                return False
        xy = np.array(self.cube['xy'])
        yaw = wrap_q(self.cube['yaw'])
        r.move_to([xy[0], xy[1], SAFE_Z], yaw, OPEN, tol=0.006, rtol=0.05, chunk=2)
        # wrist refine (twice)
        for k in range(2):
            c = self.wrist_cube(xy, 0.06)
            if c is None:
                log('pick: wrist lost cube near', np.round(xy, 4))
                if k == 0:
                    if not self.front_scan():
                        return False
                    xy = np.array(self.cube['xy']); yaw = wrap_q(self.cube['yaw'])
                    r.move_to([xy[0], xy[1], SAFE_Z], yaw, OPEN, tol=0.006, rtol=0.05, chunk=2)
                    continue
                break
            xy = c['xy']; yaw = wrap_q(c['yaw']); zt = c['ztop']
            self.cube = dict(xy=xy, ztop=zt, yaw=yaw)
            r.move_to([xy[0], xy[1], SAFE_Z if k == 0 else 0.10], yaw, OPEN, tol=0.003, rtol=0.03)
        zt = self.cube.get('ztop', 0.041)
        zg = float(np.clip(zt - 0.021, 0.012, 0.04))
        log('pick at', np.round(xy, 4), 'yaw', round(yaw, 3), 'ztop', round(zt, 4), 'zg', round(zg, 4))
        r.move_to([xy[0], xy[1], zg + 0.04], yaw, OPEN, tol=0.003, rtol=0.03)
        r.move_to([xy[0], xy[1], zg], yaw, OPEN, tol=0.0025, rtol=0.03, vmax=0.5, stall_ok=True, max_steps=30)
        r.set_grip(CLOSE, 6)
        f = r.fingers
        r.move_to([xy[0], xy[1], SAFE_Z], yaw, CLOSE, tol=0.01, rtol=0.1, chunk=2)
        f2 = r.fingers
        held = bool(f2.mean() > 0.004 and f2.mean() < 0.037)
        log('pick fingers', np.round(f, 4), '->', np.round(f2, 4), 'held', held)
        if not held:
            self.cube = None
            r.set_grip(OPEN, 4)
        return held

    # -------------------------------------------------------------- place
    def track_step(self, z, grip, vmax=1.0, zgain=1.6):
        r = self.r
        p0 = self.target_xy(0); p1 = self.target_xy(1)
        v = p1 - p0
        tgt = np.array([p1[0], p1[1], z])
        ff = np.array([0.9 * v[0], 0.9 * v[1], 0.0])
        row, err, _ = r.action_to(tgt, self.place_yaw, grip, vmax=vmax, ff=ff)
        r.step([row])
        return np.linalg.norm(r.pos[:2] - self.target_xy(0))

    def place(self):
        r = self.r
        if self.target_xy(0) is None:
            log('place: no target known')
            return False
        self.place_yaw = r.yaw
        # A: approach at safe height
        e = 1.0
        mode = None
        for k in range(70):
            e = self.track_step(SAFE_Z, CLOSE)
            mode = self.tr.current()[0]
            if e < 0.006 and abs(r.pos[2] - SAFE_Z) < 0.02 and (mode in ('phase', 'static', 'linear') or self.tr.valid(r.t)):
                break
        if not (mode in ('phase', 'static', 'linear') or self.tr.valid(r.t)):
            log('place: tracker mode', mode, '-> watch from home')
            r.move_to([-0.06, 0.0, 0.45], r.yaw, CLOSE, tol=0.02, rtol=0.2, max_steps=40, chunk=2)
            self.watch_target(80)
            for k in range(70):
                e = self.track_step(SAFE_Z, CLOSE)
                mode = self.tr.current()[0]
                if e < 0.006 and abs(r.pos[2] - SAFE_Z) < 0.02 and (mode in ('phase', 'static', 'linear') or self.tr.valid(r.t)):
                    break
        log('place: approach mode', mode, 'err', round(e, 4), 'steps', r.steps_used)
        if r.fingers.mean() < 0.004:
            log('place: cube dropped during transfer')
            self.cube = None
            r.set_grip(OPEN, 4)
            return False
        # B: descend while tracking
        zs = []
        for k in range(30):
            zd = max(0.026, r.pos[2] - 0.022)
            e = self.track_step(zd, CLOSE)
            zs.append(r.pos[2])
            if r.pos[2] < 0.031 and e < 0.006:
                break
            if len(zs) > 4 and zs[-4] - zs[-1] < 0.002 and r.pos[2] < 0.05:
                break
        # C: release while tracking
        t_rel = r.t
        e_rel = e
        for k in range(3):
            e = self.track_step(0.026, OPEN)
        rel_xy = self.target_xy(0)
        r.grip = OPEN
        for k in range(3):
            row, _, _ = r.action_to(r.pos, self.place_yaw, OPEN, gain=1.0)
            r.step([row])
        p = r.pos
        r.move_to([p[0], p[1], 0.08], self.place_yaw, OPEN, tol=0.01, rtol=0.1, max_steps=12)
        r.move_to([p[0], p[1], SAFE_Z], self.place_yaw, OPEN, tol=0.01, rtol=0.1, max_steps=12, chunk=2)
        still = self.tr.is_still_since(t_rel + 3)
        if still is None:
            for _ in range(4):
                row, _, _ = r.action_to(r.pos, self.place_yaw, OPEN, gain=1.0)
                r.step([row])
            still = self.tr.is_still_since(t_rel + 3)
        c = self.wrist_cube(p[:2], 0.1)
        mode = self.tr.current()[0]
        d = None
        if c is not None:
            d = float(np.linalg.norm(c['xy'] - rel_xy))
            self.cube = dict(xy=c['xy'], ztop=c['ztop'], yaw=c['yaw'])
        else:
            self.cube = None
        log('place: t_rel', t_rel, 'track err', round(e_rel, 4), round(e, 4), 'cube',
            None if c is None else np.round(c['xy'], 4), 'dist', None if d is None else round(d, 4),
            'target still', still, 'mode', mode)
        if mode == 'static' or still is None:
            return d is not None and d < 0.03
        if still is False and d is not None and d < 0.02 and self.tr.current()[0] == 'phase':
            # target moved on after release -> cube left behind
            return False
        return bool(still)

    # -------------------------------------------------------------- button
    def press(self):
        r = self.r
        if self.button is None:
            self.front_scan(need_cube=False)
        if self.button is None:
            log('no button found')
            return False
        b = np.array(self.button['xy'])
        bz = self.button.get('ztop', 0.033)
        log('press button at', np.round(b, 4), 'ztop', round(bz, 4))
        r.move_to([b[0], b[1], SAFE_Z], 0.0, CLOSE, tol=0.004, rtol=0.05, chunk=2)
        r.move_to([b[0], b[1], 0.07], 0.0, CLOSE, tol=0.003, rtol=0.03)
        for att in range(2):
            r.move_to([b[0], b[1], bz - 0.025 - 0.005 * att], 0.0, CLOSE, tol=0.002, rtol=0.05, vmax=0.5,
                      stall_ok=True, max_steps=25)
            log('press bottom z', round(r.pos[2], 4))
            r.set_grip(CLOSE, 3)
            r.move_to([b[0], b[1], 0.08], 0.0, CLOSE, tol=0.005, rtol=0.1)
            for _ in range(4):
                r.step([[0, 0, 0, 0, 0, 0, CLOSE]])
            log('after press attempt', att, 'ended', r.ended)
        return True

    # -------------------------------------------------------------- run
    def run(self, n_override=None):
        self.init()
        if n_override is not None:
            self.N = n_override
        placed, fails = 0, 0
        while placed < self.N and fails < 8:
            if self.r.remaining < 110 or time.time() - T0 > WALL_LIMIT - 300:
                log('budget low: remaining', self.r.remaining)
                break
            if not self.pick():
                fails += 1
                continue
            if self.place():
                placed += 1
                log('PLACED', placed, '/', self.N, 'steps used', self.r.steps_used, 'remaining', self.r.remaining)
            else:
                fails += 1
        self.press()


def main(ctx, n_override=None):
    t = None
    try:
        t = Task(ctx)
        t.run(n_override)
    except EpisodeEnded:
        log('episode ended')
    except Exception as e:
        log('ERROR', repr(e), traceback.format_exc())
        try:
            if t is not None and not t.r.ended:
                t.press()
        except Exception as e2:
            log('press after error failed', repr(e2))
    log('main done')

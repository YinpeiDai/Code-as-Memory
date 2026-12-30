"""PickXtimes controller: pick the coloured cube, place it on the (possibly moving) target N times,
then press the button.  main(ctx) uses only the supplied ctx."""
import os
import re
import sys
import time
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geom import Obs  # noqa: E402
import percep as P  # noqa: E402
from track import Tracker  # noqa: E402

OPEN, CLOSE = -1.0, 1.0
POS_SCALE = 0.05 * 0.4      # metres moved per step per unit command (measured: 40 % response)
ROT_SCALE = 0.5 * 0.4       # radians per step per unit command
Z_CARRY = 0.10
Z_RETREAT = 0.13            # after release: the place registers when the gripper rises above ~0.10
LEAD = 1                    # aim the cube this many steps ahead of a moving target
Z_LIFT = 0.16               # lift every grasp this high, like the expert (pick must register)
Z_LOW = 0.042               # TCP height for release (cube bottom ~2 cm above table)
LOG_PATH = '/workspace/output/controller_log.txt'
WORDS = {'one': 1, 'once': 1, 'two': 2, 'twice': 2, 'three': 3, 'thrice': 3, 'four': 4, 'five': 5,
         'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10, 'eleven': 11, 'twelve': 12}

_logf = None


def log(*a):
    global _logf
    s = ' '.join(str(x) for x in a)
    try:
        if _logf is None:
            os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
            _logf = open(LOG_PATH, 'a')
        _logf.write('%.1f %s\n' % (time.time() % 100000, s))
        _logf.flush()
    except Exception:
        pass
    try:
        print(s, flush=True)
    except Exception:
        pass


def parse_instruction(text):
    text = (text or '').lower()
    colour = None
    m = re.search(r'pick up the (\w+) cube', text)
    if m:
        colour = m.group(1)
    if colour not in ('red', 'green', 'blue', 'yellow'):
        colour = next((c for c in ('red', 'green', 'blue', 'yellow') if c in text), 'green')
    n = 1
    m = re.search(r'(\d+|' + '|'.join(WORDS) + r')\s+times', text)
    if m:
        w = m.group(1)
        n = int(w) if w.isdigit() else WORDS[w]
    elif 'twice' in text:
        n = 2
    return colour, max(1, min(20, n))


# ------------------------------------------------------------------ rotations
def rotvec_to_R(v):
    v = np.asarray(v, float)
    th = np.linalg.norm(v)
    if th < 1e-9:
        return np.eye(3)
    k = v / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def R_to_rotvec(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    th = np.arccos(c)
    if th < 1e-6:
        return np.zeros(3)
    if th > np.pi - 1e-3:
        # near pi: axis from diagonal
        A = (R + np.eye(3)) / 2
        i = int(np.argmax(np.diag(A)))
        k = A[:, i] / np.sqrt(max(A[i, i], 1e-12))
        return k * th
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(th))
    return w * th


def Rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


DOWN = np.diag([1.0, -1.0, -1.0])


def wrap_quarter(a):
    """Map an angle to (-pi/4, pi/4]."""
    return (a + np.pi / 4) % (np.pi / 2) - np.pi / 4


# ------------------------------------------------------------------ robot
class EpisodeOver(Exception):
    pass


class Robot:
    def __init__(self, ctx):
        self.ctx = ctx
        self.o = None
        self.grip = OPEN
        self.tracker = Tracker(log)
        self.colour = 'green'
        self.t0 = time.time()
        self.n_calls = 0
        self.last_target = None
        self.offset = np.zeros(2)
        self.tgt_obs = None

    # --- io
    def observe(self):
        self.o = Obs(self.ctx.call('plus_observe'))
        self._update()
        return self.o

    def step(self, rows):
        rows = [[float(np.clip(x, -1, 1)) for x in r] for r in rows]
        try:
            rep = self.ctx.call('plus_step', actions=rows)
        except RuntimeError as e:
            log('step error', str(e)[:300])
            if 'ended' in str(e).lower():
                raise EpisodeOver()
            self.observe()
            if self.o.ended:
                raise EpisodeOver()
            return self.o
        self.n_calls += 1
        self.o = Obs(rep)
        self._update()
        try:
            s = self.o.state
            log('  T %s pos %s yaw %.3f f %.4f row %s' % (self.o.step_id, np.round(s[:3], 4), self.yaw, self.fingers,
                                                        np.round(rows[-1], 2).tolist()))
        except Exception:
            pass
        if self.o.ended:
            raise EpisodeOver()
        return self.o

    def _update(self):
        o = self.o
        try:
            pts = []
            seg = self.tracker.seg
            if seg and o.step_id is not None and o.step_id - seg[-1][0] <= 8:
                hint = self.tracker.predict(o.step_id)
            else:
                hint = None
            for cam in ('front', 'wrist'):
                if cam in o.rgb and cam in o.depth:
                    p = P.purple_points(o.rgb[cam], o.cloud(cam))
                    if hint is not None and len(p):
                        p = p[np.linalg.norm(p[:, :2] - hint, axis=1) < 0.09]
                    pts.append(p)
            tg = P.find_target(pts, xy_hint=None)
            if tg is not None and tg['n'] >= 15:
                tg['_sid'] = o.step_id
                self.tgt_obs = tg
                if tg['spread'] < 0.0045:
                    self.last_target = tg['xy']
                self.tracker.add(o.step_id, tg['xy'], tg['n'], tg['spread'])
        except Exception as e:
            log('target update error', e)

    # --- state
    @property
    def pos(self):
        return self.o.state[:3].copy()

    @property
    def R(self):
        return rotvec_to_R(self.o.state[3:6])

    @property
    def yaw(self):
        R = self.R
        return float(np.arctan2(R[1, 0], R[0, 0]))

    @property
    def fingers(self):
        return float(np.mean(self.o.state[6:8]))

    @property
    def remaining(self):
        r = self.o.remaining
        return 10 ** 6 if r is None else int(r)

    # --- commands
    def row(self, disp, yaw_des=None, grip=None):
        """Row that moves the TCP by disp (m) this step and turns toward yaw_des."""
        g = self.grip if grip is None else grip
        self.grip = g
        c = np.clip(np.asarray(disp, float) / POS_SCALE, -1, 1)
        rot = np.zeros(3)
        if yaw_des is None:
            yaw_des = self.yaw
        Rd = Rz(yaw_des) @ DOWN
        rv = R_to_rotvec(Rd @ self.R.T)
        rot = np.clip(0.8 * rv / ROT_SCALE, -1, 1)
        return [c[0], c[1], c[2], rot[0], rot[1], rot[2], g]

    def move_to(self, p, yaw=None, grip=None, tol=0.004, ytol=0.04, max_steps=40, gain=0.85,
                vmax=0.02, stall_ok=False, rows=1):
        p = np.asarray(p, float)
        last = None
        stall = 0
        for _ in range(max_steps):
            e = p - self.pos
            ye = 0 if yaw is None else abs(wrap_pi(yaw - self.yaw))
            if np.linalg.norm(e) < tol and ye < ytol:
                return True
            disp = gain * e
            n = np.linalg.norm(disp)
            if n > vmax:
                disp *= vmax / n
            k = rows if np.linalg.norm(e) > 0.06 else 1
            self.step([self.row(disp, yaw, grip)] * k)
            if last is not None and np.linalg.norm(self.pos - last) < 0.0008:
                stall += 1
                if stall >= 3 and stall_ok:
                    return False
            else:
                stall = 0
            last = self.pos
        return False

    def hold(self, n, grip=None, yaw=None):
        for _ in range(n):
            self.step([self.row(np.zeros(3), yaw, grip)])

    # --- perception helpers
    def find_cube(self, hint=None, zmax=0.075, cams=('wrist', 'front')):
        o = self.o
        res = []
        for cam in cams:
            try:
                c = P.find_cube(o.rgb[cam], o.cloud(cam), self.colour, zmax=zmax, xy_hint=hint)
            except Exception as e:
                log('find_cube error', cam, e)
                c = None
            if c is not None:
                if hint is not None and np.linalg.norm(c['xy'] - hint) > 0.08:
                    continue
                c['cam'] = cam
                res.append(c)
        if not res:
            return None
        # prefer the wrist camera when it sees a decent chunk of the cube
        for c in res:
            if c['cam'] == 'wrist' and c['n'] >= 60:
                return c
        return max(res, key=lambda c: c['n'])


def wrap_pi(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


# ------------------------------------------------------------------ skills
def grasp_yaw(rb, cube_yaw):
    if cube_yaw is None:
        return rb.yaw
    base = wrap_quarter(cube_yaw)
    # choose the equivalent yaw (mod pi/2) closest to the current yaw
    cands = [base + k * np.pi / 2 for k in (-2, -1, 0, 1, 2)]
    return min(cands, key=lambda a: abs(wrap_pi(a - rb.yaw)) + 0.3 * abs(a))


def pick(rb, cube, reset_on_lift=False):
    """Grasp the cube (dict from find_cube) and lift. Returns True when held."""
    xy = np.array(cube['xy'], float)
    yaw = grasp_yaw(rb, cube.get('yaw'))
    zc = max(rb.pos[2], 0.07)
    if np.linalg.norm(xy - rb.pos[:2]) > 0.03 and rb.pos[2] < 0.06:
        rb.move_to([rb.pos[0], rb.pos[1], 0.08], yaw, OPEN, tol=0.01, max_steps=8)
        zc = 0.08
    rb.move_to([xy[0], xy[1], min(zc, 0.10)], yaw, OPEN, tol=0.006, max_steps=30, rows=2)
    # refine with fresh detection
    for it in range(2):
        c = rb.find_cube(hint=xy)
        if c is not None and np.linalg.norm(c['xy'] - xy) < 0.05:
            xy = c['xy']
            if c.get('yaw') is not None and c['n'] >= 40:
                yaw = grasp_yaw(rb, c['yaw'])
            ztop = c['ztop']
        else:
            ztop = cube.get('ztop', 0.041)
        rb.move_to([xy[0], xy[1], 0.065], yaw, OPEN, tol=0.003, ytol=0.03, max_steps=12)
    zg = float(np.clip(ztop - 0.021, 0.014, 0.03))
    rb.move_to([xy[0], xy[1], zg], yaw, OPEN, tol=0.003, max_steps=12, stall_ok=True)
    rb.hold(1, OPEN, yaw)
    rb.hold(4, CLOSE, yaw)
    f = rb.fingers
    log('grasp fingers %.4f at %s (zg %.3f)' % (f, np.round(rb.pos, 3), zg))
    if reset_on_lift:
        rb.tracker.reset_segment()  # the target resumes moving once the cube leaves it
    rb.move_to([rb.pos[0], rb.pos[1], Z_LIFT], None, CLOSE, tol=0.01, max_steps=14)
    held = 0.006 < rb.fingers < 0.036
    rb.offset = np.zeros(2)
    if held:
        try:
            z = rb.pos[2]
            hc = P.find_cube(rb.o.rgb['wrist'], rb.o.cloud('wrist'), rb.colour, zmin=z - 0.05, zmax=z + 0.035)
            if hc is not None:
                off = hc['xy'] - rb.pos[:2]
                # wrist estimate measured +1.6 cm biased on a live run -> logged only
                log('held cube offset %s (n %d)' % (np.round(off, 4), hc['n']))
        except Exception as e:
            log('offset error', e)
    log('held=%s fingers %.4f' % (held, rb.fingers))
    return held


def place(rb, max_steps=160):
    """Carry the held cube onto the (moving) target and release. Returns release xy or None."""
    tr = rb.tracker
    yaw = rb.yaw
    start = rb.o.step_id
    released = None
    while rb.o.step_id - start < max_steps:
        t = rb.o.step_id
        if tr.model is None and (t - start) % 5 == 0:
            tr.try_fit_model()
        p_now = tr.predict(t)
        if p_now is None:
            p_now = rb.last_target
        if p_now is None:
            log('place: no target seen; rise to look')
            rb.move_to([rb.pos[0], rb.pos[1], 0.2], yaw, CLOSE, tol=0.01, max_steps=10)
            continue
        p_next = tr.predict(t + 1)
        vt = (p_next - p_now) if p_next is not None else np.zeros(2)
        if np.linalg.norm(vt) > 0.015:
            vt = vt * 0.015 / np.linalg.norm(vt)
        pos = rb.pos
        pos[:2] += rb.offset      # control the cube centre, not the TCP
        d = float(np.linalg.norm(p_now - pos[:2]))
        if d > 0.05:
            h = int(min(15, d / 0.016 + 1))
            aim = tr.predict(t + h)
            if aim is None:
                aim = p_now
            z_des = Z_CARRY if d > 0.12 else max(Z_LOW + 0.02, pos[2] - 0.02)
            disp_xy = 0.85 * (aim - pos[:2])
        else:
            z_des = Z_LOW
            p_lead = tr.predict(t + LEAD)
            if p_lead is None:
                p_lead = p_now
            disp_xy = vt + 0.85 * (p_lead - pos[:2])
        disp_z = np.clip(0.85 * (z_des - pos[2]), -0.02, 0.02)
        disp = np.array([disp_xy[0], disp_xy[1], disp_z])
        n = np.linalg.norm(disp[:2])
        if n > 0.02:
            disp[:2] *= 0.02 / n
        p_rel = tr.predict(t + LEAD)
        d_rel = float(np.linalg.norm((p_rel if p_rel is not None else p_now) - pos[:2]))
        if d_rel < 0.009 and abs(pos[2] - Z_LOW) < 0.008:
            log('release at %s target %s v %s step %d model %s' % (np.round(pos, 3), np.round(p_now, 3),
                                                                 np.round(vt, 4), t, tr.model is not None))
            # stop horizontal motion so the opening fingers do not drag the cube
            for k in range(3):
                rb.step([rb.row([0.0, 0.0, 0.0], yaw, OPEN)])
            released = rb.pos[:2] + rb.offset
            break
        rb.step([rb.row(disp, yaw, CLOSE)])
    if released is None:
        log('place: timed out without release')
        return None
    rb.move_to([rb.pos[0], rb.pos[1], Z_RETREAT], None, OPEN, tol=0.008, max_steps=10)
    return released


def verify_place(rb, rel_xy, moving):
    """Is the cube resting on the target?  Uses raw target measurements (a moving target pauses
    while the cube is on it)."""
    obs = []
    for _ in range(3):
        rb.hold(1, OPEN)
        tg = rb.tgt_obs
        if tg is not None and tg.get('_sid') == rb.o.step_id:
            obs.append(tg['xy'])
    c = rb.find_cube(hint=rel_xy)
    if c is None or not obs:
        log('verify: cube %s target obs %d' % (c is not None, len(obs)))
        return False, c
    obs = np.array(obs)
    tgt = obs.mean(0)
    motion = float(np.linalg.norm(obs[-1] - obs[0])) if len(obs) >= 2 else 0.0
    d = float(np.linalg.norm(c['xy'] - tgt))
    ok = d < 0.032 and motion < 0.006
    log('verify: cube %s target %s d=%.3f motion=%.4f (episode moving %s) -> %s' % (
        np.round(c['xy'], 3), np.round(tgt, 3), d, motion, moving, ok))
    return ok, c


def press_button(rb, btn):
    xy = np.array(btn['xy'], float)
    rb.move_to([rb.pos[0], rb.pos[1], max(rb.pos[2], 0.10)], None, OPEN, tol=0.01, max_steps=6)
    rb.move_to([xy[0], xy[1], 0.10], None, CLOSE, tol=0.005, max_steps=30, rows=2)
    try:
        o = rb.o
        b2 = P.find_button(o.rgb['front'], o.cloud('front'))
        if b2 is not None and np.linalg.norm(b2['xy'] - xy) < 0.04:
            xy = b2['xy']
        b3 = P.find_button(o.rgb['wrist'], o.cloud('wrist'))
        if b3 is not None and np.linalg.norm(b3['xy'] - xy) < 0.03:
            xy = 0.5 * (xy + b3['xy'])
    except Exception as e:
        log('button refine error', e)
    log('button at %s' % np.round(xy, 3))
    rb.move_to([xy[0], xy[1], 0.06], None, CLOSE, tol=0.003, max_steps=12)
    for attempt in range(2):
        rb.move_to([xy[0], xy[1], 0.0], None, CLOSE, tol=0.002, max_steps=14, stall_ok=True, vmax=0.012)
        log('press stalled at z=%.4f' % rb.pos[2])
        rb.hold(3, CLOSE)
        rb.move_to([xy[0], xy[1], 0.08], None, CLOSE, tol=0.01, max_steps=6)
        rb.hold(4, CLOSE)
        log('after press attempt %d ended=%s' % (attempt, rb.o.ended))


# ------------------------------------------------------------------ main
def run(ctx):
    rb = Robot(ctx)
    o = rb.observe()
    colour, N = parse_instruction(o.instruction)
    rb.colour = colour
    log('instruction: %r -> colour=%s N=%d remaining=%s' % (o.instruction, colour, N, o.remaining))
    rgb, cl = o.rgb['front'], o.cloud('front')
    cube = P.find_cube(rgb, cl, colour)
    btn = P.find_button(rgb, cl)
    log('cube', cube, 'button', btn, 'target', rb.last_target)
    placed = 0
    fails = 0
    moving_flag = None
    while placed < N and fails < 8:
        if rb.remaining < 60:
            log('step budget low; go to button')
            break
        if cube is None:
            rb.move_to([rb.pos[0], rb.pos[1], 0.25], None, OPEN, tol=0.02, max_steps=10)
            cube = rb.find_cube(cams=('front',))
            if cube is None:
                fails += 1
                rb.hold(3, OPEN)
                continue
        if not pick(rb, cube, reset_on_lift=placed > 0):
            fails += 1
            rb.move_to([rb.pos[0], rb.pos[1], 0.12], None, OPEN, tol=0.01, max_steps=8)
            cube = rb.find_cube(cams=('front', 'wrist'))
            continue
        rel = place(rb)
        if rel is None:
            fails += 1
            cube = rb.find_cube(cams=('front', 'wrist'))
            continue
        rb.tracker.try_fit_model()
        moving_flag = bool(rb.tracker.moving()) if moving_flag is None else (moving_flag or bool(rb.tracker.moving()))
        ok, c = verify_place(rb, rel, moving_flag)
        if ok:
            placed += 1
            log('PLACED %d / %d  (step %d, remaining %d, wall %.0fs)' % (placed, N, rb.o.step_id, rb.remaining,
                                                                       time.time() - rb.t0))
        else:
            fails += 1
            log('placement not verified')
        cube = c if c is not None else rb.find_cube(cams=('front', 'wrist'))
    if btn is None:
        rb.move_to([rb.pos[0], rb.pos[1], 0.3], None, CLOSE, tol=0.02, max_steps=12)
        btn = P.find_button(rb.o.rgb['front'], rb.o.cloud('front'))
    if btn is not None:
        press_button(rb, btn)
    log('done placed=%d N=%d ended=%s' % (placed, N, rb.o.ended))


def main(ctx):
    try:
        run(ctx)
    except EpisodeOver:
        log('episode ended')
    except Exception:
        log('controller exception:\n' + traceback.format_exc())

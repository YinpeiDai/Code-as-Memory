"""RememberColor9 controller.

Phases / transition table
  OBSERVE   -> WAIT
  WAIT      : zero actions, remember cue colour, until >=7 colour classes visible (choice phase)
              exits: choice -> LOCATE ; episode ended -> DONE ; wait budget spent -> LOCATE
  LOCATE    : target colour blob in front image -> world xy (ray/plane z=0.023)
              exits: found -> APPROACH ; not found -> use wrist -> APPROACH ; nothing -> touch best guess
  APPROACH  : move to hover above target (gripper open; first step tests gripper sign)
  SERVO     : wrist-camera relative estimate of target, re-centre (twice, at 0.11 and 0.08 m)
  DESCEND   : close gripper, go down until episode ends or blocked
              exits: ended -> DONE ; blocked/not ended -> ESCALATE
  ESCALATE  : lift, re-servo, try next xy offset / gripper variant, DESCEND again
"""
import json
import os
import sys
import time
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from perception import detect_cubes, pixel_ray_to_plane, NAMES  # noqa: E402
from geom import (rotvec_to_mat, wrist_pixel_to_rel, NOMINAL_RESET_TCP, R_DOWN)  # noqa: E402
import obsparse  # noqa: E402

VERSION = 'rc9-v1'
LOG_PATH = '/workspace/output/rc9_log.txt'

POS_SCALE = 0.1          # m per unit action (tool doc)
GAIN = 1.6               # demo: one step realises ~0.37 of commanded delta -> ~0.6 of error per step
MAX_A = 1.0
CUBE_PLANE_Z = 0.023     # front centroid ray plane (front_acc.py: ~1 mm bias)
WRIST_PLANE_Z = 0.030    # wrist centroid ray plane (wrist_eval2.py: <1 mm bias, 5 mm std)
HOVER_Z = 0.11           # world TCP z for first wrist servo
SERVO2_Z = 0.08
DESCEND_FAST_Z = 0.075
MAX_WAIT_STEPS = 45
CHOICE_MIN_CLASSES = 7

# frame-offset candidates: state = world + offset (world TCP, base frame, hand link)
OFFSET_CANDIDATES = [np.array(v) for v in (
    (0, 0, 0), (0.615, 0, 0), (0, 0, 0.1034), (0.615, 0, 0.1034))]

ESCALATION_OFFSETS = [  # (dx, dy, gripper_mode) relative to servoed target
    (0.0, 0.0, 'close'),       # closed fingertips pressed on the top-face centre
    (-0.012, 0.016, 'open'),   # expert-like: one open finger on the cube's top edge (demo mean offset)
    (0.0, 0.010, 'close'),
    (0.012, -0.016, 'open'),
    (0.0, -0.010, 'close'),
    (0.010, 0.0, 'close'),
]


class Log:
    def __init__(self):
        self.t0 = time.time()
        self.fh = None
        try:
            os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
            self.fh = open(LOG_PATH, 'a')
        except Exception:
            self.fh = None

    def __call__(self, *a):
        s = '[%s %.1fs] ' % (VERSION, time.time() - self.t0) + ' '.join(str(x) for x in a)
        try:
            print(s, flush=True)
        except Exception:
            pass
        if self.fh:
            try:
                self.fh.write(s + '\n')
                self.fh.flush()
            except Exception:
                pass


class EpisodeOver(Exception):
    pass


class Controller:
    def __init__(self, ctx):
        self.ctx = ctx
        self.log = Log()
        self.obs = None
        self.n_steps = 0
        self.grip_open = 1.0     # command value believed to open (demo units: +1 -> 0.04)
        self.grip_tested = False
        self.offset = np.zeros(3)
        self.cue_votes = {}
        self.cue = None
        self.last_reply_text = ''
        self.dr = NOMINAL_RESET_TCP.copy()
        self.choice_seen = False

    # ------------------------------------------------------------ I/O
    def observe(self, first=False):
        r = self.ctx.call('mikasa_observe')
        self.obs = obsparse.parse_reply(r, check_upright=first)
        if first:
            self.log('flip flags', obsparse.FLIP)
        self._check_end()
        return self.obs

    def step(self, rows):
        rows = [[float(np.clip(x, -1, 1)) for x in row] for row in rows]
        r = self.ctx.call('mikasa_step', actions=rows)
        self.n_steps += len(rows)
        for row in rows:  # dead-reckoning fallback (demo: ~0.37 of the commanded delta per step)
            self.dr = self.dr + 0.37 * POS_SCALE * np.array(row[:3])
        o = obsparse.parse_reply(r)
        if o.front is None or o.state is None:
            # step reply may carry less than observe; complete it
            try:
                o2 = obsparse.parse_reply(self.ctx.call('mikasa_observe'))
                if o.front is None:
                    o.front, o.wrist = o2.front, o2.wrist
                if o.state is None:
                    o.state = o2.state
                if o.step_id is None:
                    o.step_id = o2.step_id
                o.ended = o.ended or o2.ended
                o.success = o.success or o2.success
            except Exception as e:  # noqa
                self.log('observe after step failed', repr(e))
        self.obs = o
        self._check_end()
        return o

    def _check_end(self):
        if self.obs.success:
            self.log('TASK COMPLETE reported at step', self.n_steps)
            raise EpisodeOver('success')
        if self.obs.ended:
            self.log('episode ended at step', self.n_steps)
            raise EpisodeOver('ended')

    def pos(self):
        if self.obs.state is None or not np.all(np.isfinite(self.obs.state[:3])):
            return np.array(self.dr, float)
        return np.array(self.obs.state[:3], float)

    def fingers(self):
        s = self.obs.state
        if s is None or len(s) < 8:
            return None
        return float(np.nanmean(s[6:8]))

    def R_tcp(self):
        s = self.obs.state
        if s is not None and len(s) >= 6 and np.all(np.isfinite(s[3:6])):
            R = rotvec_to_mat(s[3:6])
            if R[2, 2] < -0.9:
                return R
        return R_DOWN

    # ------------------------------------------------------------ motion
    def gval(self, grip):
        if grip == 'open':
            return self.grip_open
        if grip == 'close':
            return -self.grip_open
        return 0.0

    def action_to(self, goal_state, grip, max_a=MAX_A, z_cap=None):
        grip = self.gval(grip)
        err = np.asarray(goal_state) - self.pos()
        a = np.clip(err / POS_SCALE * GAIN, -max_a, max_a)
        if z_cap is not None:
            a[2] = max(a[2], -z_cap)
        return [a[0], a[1], a[2], 0.0, 0.0, 0.0, grip]

    def zero_row(self):
        return [0.0] * 7

    def test_gripper(self, row):
        """Execute one row with gripper=+1 and learn the sign from finger motion."""
        f0 = self.fingers()
        row = list(row)
        row[6] = 1.0
        self.step([row])
        f1 = self.fingers()
        if f0 is None or f1 is None or not np.isfinite(f0) or not np.isfinite(f1):
            self.grip_open = 1.0  # demo convention
            self.log('gripper test: no finger data; assume +1 opens (demo units)')
        elif f1 > f0 + 0.0015:
            self.grip_open = 1.0
            self.log('gripper test: +1 opens (fingers %.4f->%.4f)' % (f0, f1))
        elif f1 < f0 - 0.0015:
            self.grip_open = -1.0
            self.log('gripper test: +1 closes (fingers %.4f->%.4f)' % (f0, f1))
        else:
            self.grip_open = 1.0
            self.log('gripper test: ambiguous (fingers %.4f->%.4f); assume +1 opens' % (f0, f1))
        self.grip_tested = True

    def move_to(self, goal_state, grip, tol=0.008, max_steps=14, z_cap=None, label='move'):
        for i in range(max_steps):
            p = self.pos()
            err = np.asarray(goal_state) - p
            if np.linalg.norm(err) < tol:
                return True
            row = self.action_to(goal_state, grip, z_cap=z_cap)
            if not self.grip_tested:
                self.test_gripper(row)
            else:
                self.step([row])
            self.log(label, 'i=%d pos=%s err=%.4f' % (i, np.round(self.pos(), 4), np.linalg.norm(goal_state - self.pos())))
        return np.linalg.norm(np.asarray(goal_state) - self.pos()) < 2.5 * tol

    # ------------------------------------------------------------ perception
    def calibrate_offset(self):
        p = self.pos()
        if p is None:
            self.log('no state; offset 0')
            return
        o = p - NOMINAL_RESET_TCP
        d = [np.linalg.norm(o - c) for c in OFFSET_CANDIDATES]
        j = int(np.argmin(d))
        if d[j] < 0.06:
            self.offset = OFFSET_CANDIDATES[j].astype(float)
        else:
            self.offset = o
        self.log('state0', np.round(p, 4), 'offset', np.round(self.offset, 4), 'cand dist', np.round(d, 3))

    def vote_cue(self):
        for img, w in ((self.obs.front, 1.0), (self.obs.wrist, 1.0)):
            if img is None:
                continue
            det = detect_cubes(img)
            if 1 <= len(det) <= 2:
                tot = sum(l[0][0] for l in det.values())
                for n, l in det.items():
                    if l[0][0] >= 0.5 * tot:
                        self.cue_votes[n] = self.cue_votes.get(n, 0.0) + w * l[0][0] / tot

    def wait_for_choice(self):
        for i in range(MAX_WAIT_STEPS):
            nf = len(detect_cubes(self.obs.front)) if self.obs.front is not None else 0
            nw = len(detect_cubes(self.obs.wrist)) if self.obs.wrist is not None else 0
            if max(nf, nw) >= CHOICE_MIN_CLASSES and self.cue_votes:
                self.log('choice phase at wait step', i, 'classes front/wrist', nf, nw)
                self.choice_seen = True
                return True
            if max(nf, nw) <= 2:
                self.vote_cue()
            self.log('wait', i, 'classes', nf, nw, 'votes', {k: round(v, 2) for k, v in self.cue_votes.items()})
            self.step([self.zero_row()])
        return False

    def front_target(self):
        img = self.obs.front
        if img is None:
            return None
        det = detect_cubes(img)
        if self.cue not in det:
            return None
        cnt, (r, c), pts = det[self.cue][0]
        w = pixel_ray_to_plane(c + 0.5, r + 0.5, CUBE_PLANE_Z)
        self.log('front target', self.cue, 'px', cnt, 'rc', (round(r, 1), round(c, 1)), 'world', np.round(w, 4))
        # cross-check with the tool's own back-projection
        try:
            if self.obs.step_id is not None:
                res = self.ctx.call('mikasa_pixel_to_position', observation_step_id=int(self.obs.step_id),
                                    selections=[{'camera': 'front', 'u': float(c + 0.5), 'v': float(r + 0.5)}],
                                    depth_window_radius=1)
                pts3 = obsparse.parse_points(res)
                self.log('pixel_to_position', [(p, np.round(a, 4).tolist()) for p, a in pts3][:3])
                if pts3:
                    q = pts3[0][1]
                    dxy = np.linalg.norm(q[:2] - w[:2])
                    if -0.02 < q[2] < 0.08 and abs(q[0]) < 0.5 and abs(q[1]) < 0.5 and dxy > 0.03:
                        self.log('front calib disagrees with tool by %.3f; using tool xy' % dxy)
                        w = np.array([q[0], q[1], CUBE_PLANE_Z])
        except Exception as e:
            self.log('pixel_to_position failed', repr(e)[:300])
        return w

    def wrist_rel(self):
        """Target xy relative to TCP from the wrist image (state frame independent)."""
        img = self.obs.wrist
        if img is None:
            return None
        det = detect_cubes(img, min_px=15)
        if self.cue not in det:
            self.log('wrist: target colour not visible; classes', list(det))
            return None
        cnt, (r, c), pts = det[self.cue][0]
        cut = pts[:, 0].min() == 0 or pts[:, 1].min() == 0 or pts[:, 0].max() >= img.shape[0] - 1 or pts[:, 1].max() >= img.shape[1] - 1
        tcp_z = self.pos()[2] - self.offset[2]
        rel = wrist_pixel_to_rel(c + 0.5, r + 0.5, tcp_z, self.R_tcp(), WRIST_PLANE_Z)
        self.log('wrist target px', cnt, 'rc', (round(r, 1), round(c, 1)), 'cut', cut, 'tcp_z', round(tcp_z, 4),
                 'rel', None if rel is None else np.round(rel, 4))
        if rel is None:
            return None
        return rel, cut

    # ------------------------------------------------------------ phases
    def servo(self, goal_xy, z_world, grip):
        """Move to hover at z_world above goal_xy (state frame), then re-centre with the wrist camera."""
        goal = np.array([goal_xy[0], goal_xy[1], z_world + self.offset[2]])
        self.move_to(goal, grip, tol=0.01, max_steps=14, label='hover%.2f' % z_world)
        wr = self.wrist_rel()
        if wr is None:
            return goal_xy, False
        rel, cut = wr
        new_xy = self.pos()[:2] + rel
        d = np.linalg.norm(new_xy - np.asarray(goal_xy))
        lim = 0.08 if not cut else 0.04
        if d > lim:
            self.log('wrist correction %.3f too large; ignored' % d)
            return goal_xy, False
        self.log('wrist correction %.4f -> goal %s' % (d, np.round(new_xy, 4)))
        return new_xy, True

    def descend(self, goal_xy, grip, max_steps=16):
        """Go down at goal_xy until the episode ends or the arm is blocked."""
        zs = []
        for i in range(max_steps):
            p = self.pos()
            zw = p[2] - self.offset[2]
            if zw > DESCEND_FAST_Z:
                goal = np.array([goal_xy[0], goal_xy[1], DESCEND_FAST_Z - 0.01 + self.offset[2]])
                row = self.action_to(goal, grip)
            else:
                # slow constant descent (~1.5 cm/step) while holding xy
                goal = np.array([goal_xy[0], goal_xy[1], p[2] - 0.04])
                row = self.action_to(goal, grip, max_a=0.6)
                row[2] = -0.45
            self.step([row])
            p = self.pos()
            zs.append(p[2])
            self.log('descend i=%d pos=%s zw=%.4f f=%s' % (i, np.round(p, 4), p[2] - self.offset[2], self.fingers()))
            if len(zs) >= 3 and zs[-3] - zs[-1] < 0.003 and p[2] - self.offset[2] < DESCEND_FAST_Z:
                self.log('descend blocked at zw=%.4f' % (p[2] - self.offset[2]))
                return 'blocked'
            if p[2] - self.offset[2] < -0.03:
                self.log('descend below table level?')
                return 'deep'
        return 'timeout'

    def run(self):
        self.log('start; cwd', os.getcwd())
        self.observe(first=True)
        self.log('meta keys', self.obs.keys, 'n_images', self.obs.n_images, 'labels', [l[:60] for l in self.obs.labels])
        self.log('first text', (self.obs.texts[0] if self.obs.texts else '')[:1500])
        self.log('state', None if self.obs.state is None else np.round(self.obs.state, 4).tolist(),
                 'step_id', self.obs.step_id, 'remaining', self.obs.remaining)
        self.calibrate_offset()
        self.vote_cue()
        ok = self.wait_for_choice()
        if self.cue_votes:
            self.cue = max(self.cue_votes, key=self.cue_votes.get)
        self.log('cue colour', self.cue, 'votes', self.cue_votes, 'choice ok', ok)
        if self.cue is None:
            self.log('no cue colour seen; abort')
            return
        self.act()

    def act(self):
        w = self.front_target()
        if w is None:
            self.log('target not in front image; using wrist')
            wr = self.wrist_rel()
            if wr is None:
                self.log('target not found anywhere')
                return
            goal_xy = self.pos()[:2] + wr[0]
        else:
            goal_xy = w[:2] + self.offset[:2]
        goal_xy, ok1 = self.servo(goal_xy, HOVER_Z, 'open')
        goal_xy, ok2 = self.servo(goal_xy, SERVO2_Z, 'open')
        base_xy = np.array(goal_xy)
        for k, (dx, dy, mode) in enumerate(ESCALATION_OFFSETS):
            g = mode
            xy = base_xy + np.array([dx, dy])
            self.log('attempt', k, 'xy', np.round(xy, 4), 'mode', mode, 'grip cmd', self.gval(g))
            # let the fingers reach the commanded state before going down (closing takes ~4 steps)
            hold = np.array([xy[0], xy[1], self.pos()[2]])
            for _ in range(3):
                self.step([self.action_to(hold, g)])
            self.log('fingers before descend', self.fingers())
            res = self.descend(xy, g)
            self.log('attempt', k, 'result', res)
            # lift and re-servo before the next attempt
            up = np.array([xy[0], xy[1], SERVO2_Z + 0.02 + self.offset[2]])
            self.move_to(up, g, tol=0.012, max_steps=6, label='lift')
            wr = self.wrist_rel()
            if wr is not None and np.linalg.norm(self.pos()[:2] + wr[0] - base_xy) < 0.04:
                base_xy = 0.5 * base_xy + 0.5 * (self.pos()[:2] + wr[0])
        self.log('all attempts used')


def main(ctx):
    c = Controller(ctx)
    try:
        c.run()
    except EpisodeOver as e:
        c.log('episode over:', e)
        c.log('main returns after', c.n_steps, 'steps')
        return
    except Exception:
        c.log('ERROR', traceback.format_exc())
    # recovery: re-observe and re-enter LOCATE (only if the cue colour is known)
    for attempt in range(3):
        try:
            time.sleep(1.0)
            c.observe()
            if not c.choice_seen:
                c.vote_cue()
                c.wait_for_choice()
                if c.cue_votes:
                    c.cue = max(c.cue_votes, key=c.cue_votes.get)
            if c.cue is None:
                c.log('recovery: no cue colour')
                break
            c.log('recovery', attempt, 'pos', np.round(c.pos(), 4))
            up = c.pos().copy()
            up[2] = max(up[2], HOVER_Z + c.offset[2])
            c.move_to(up, 'open', tol=0.015, max_steps=5, label='recover-lift')
            c.act()
        except EpisodeOver as e:
            c.log('episode over:', e)
            break
        except Exception:
            c.log('ERROR in recovery', traceback.format_exc())
    c.log('main returns after', c.n_steps, 'steps')

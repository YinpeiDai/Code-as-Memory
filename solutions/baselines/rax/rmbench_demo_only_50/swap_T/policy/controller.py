"""swap_T controller: swap the poses (position + yaw) of the red and blue T-blocks.

Strategy (from the 50 expert demonstrations): perceive both T poses with the fixed head
RGB-D camera; left arm grasps red, right arm grasps blue (top-down, fingers across the stem,
10 mm from the top-face centroid toward the stem end); lift both and park them at the
sides; left places red at blue's original pose, then right places blue at red's original
pose; return home, verify with the head camera and re-grasp/re-place any block that is
off target.
"""
import os
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from geom import grasp_R, Rz, wrap  # noqa: E402
from robot import Robot, EpisodeEnded  # noqa: E402

GRASP_Z = 0.896
HOVER_Z = 0.975
LIFT_Z = 1.00
PLACE_Z = 0.915
MID_Z = 1.02
# grasp point offset in the block frame (u along stem direction, v perpendicular), per arm
GRASP_OFF = {'left': np.array([0.0104, 0.0003]), 'right': np.array([0.0104, 0.0039])}
YAW_OFF = {'left': np.radians(-0.6), 'right': np.radians(-1.1)}
SAFE = {'left': np.array([-0.26, -0.22, LIFT_Z]), 'right': np.array([0.26, -0.22, LIFT_Z])}
POS_TOL = 0.008
YAW_TOL = np.radians(5.0)
WALL_LIMIT = 4800.0

LOG_PATH = '/workspace/output/swap_t_log.txt'


def make_logger():
    t0 = time.time()
    try:
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
        fh = open(LOG_PATH, 'a')
    except Exception:
        fh = None

    def log(msg):
        line = '[%7.1f] %s' % (time.time() - t0, msg)
        try:
            print(line, flush=True)
        except Exception:
            pass
        if fh is not None:
            try:
                fh.write(line + '\n')
                fh.flush()
            except Exception:
                pass
    return log


def rot2(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s], [s, c]])


def grasp_pose(arm, c, theta, z):
    xy = np.asarray(c) + rot2(theta) @ GRASP_OFF[arm]
    return np.array([xy[0], xy[1], z]), grasp_R(theta + YAW_OFF[arm])


def pose_err(p, goal):
    return float(np.linalg.norm(np.asarray(p['c']) - np.asarray(goal['c']))), float(abs(wrap(p['theta'] - goal['theta'])))


class Task:
    def __init__(self, ctx):
        self.log = make_logger()
        self.rb = Robot(ctx, self.log)
        self.t0 = time.time()

    def time_ok(self, margin=0.0):
        return time.time() - self.t0 < WALL_LIMIT - margin

    def steps_ok(self, need):
        sl = self.rb.steps_left
        if sl is None and self.rb.step_limit is not None:
            sl = self.rb.step_limit - self.rb.steps
        return sl is None or sl >= need

    # -------------------------------------------------------------- perception
    def perceive(self, tries=3):
        out = {}
        for k in range(tries):
            out = self.rb.perceive()
            for col, p in out.items():
                self.log('perceived %s c=%s theta=%.1fdeg z=%.3f n=%d skew=%.2f via %s' % (
                    col, np.round(p['c'], 4), np.degrees(p['theta']), p['ztop'], p['n'], p['skew'], p.get('method')))
            if 'red' in out and 'blue' in out:
                return out
        return out

    # -------------------------------------------------------------- primitives
    def pick(self, jobs):
        """jobs: {arm: pose}. Grasp each block, lift, park at SAFE. Returns {arm: ok}."""
        rb = self.rb
        for arm in jobs:
            rb.grip_cmd[arm] = -1.0
        gp = {arm: grasp_pose(arm, p['c'], p['theta'], GRASP_Z) for arm, p in jobs.items()}
        # 1. rise and rotate on the way
        mid = {}
        for arm, (pg, Rg) in gp.items():
            cur = rb.p[arm]
            m = 0.5 * (cur + pg)
            m[2] = MID_Z
            mid[arm] = (m, Rg)
        rb.goto(mid, vmax=0.04, wmax=0.25, tol_p=0.02, tol_r=0.12, max_steps=40, label='pick-mid')
        hover = {arm: (np.array([pg[0], pg[1], HOVER_Z]), Rg) for arm, (pg, Rg) in gp.items()}
        rb.goto(hover, vmax=0.03, wmax=0.2, tol_p=0.003, tol_r=0.025, max_steps=50, label='pick-hover')
        down = {arm: (pg, Rg) for arm, (pg, Rg) in gp.items()}
        rb.goto(down, vmax=0.012, wmax=0.1, tol_p=0.0025, tol_r=0.025, max_steps=40, label='pick-down')
        rb.hold(1, down)
        rb.gripper({arm: 1.0 for arm in jobs}, n=14, targets=down, n_max=30)
        up = {arm: (np.array([pg[0], pg[1], LIFT_Z]), Rg) for arm, (pg, Rg) in gp.items()}
        rb.goto(up, vmax=0.015, wmax=0.1, tol_p=0.006, tol_r=0.05, max_steps=30, label='pick-up')
        park = {arm: (SAFE[arm], Rg) for arm, (pg, Rg) in gp.items()}
        rb.goto(park, vmax=0.04, wmax=0.25, tol_p=0.01, tol_r=0.08, max_steps=40, label='park')
        # verify: block no longer on the table at its old place
        seen = self.rb.perceive()
        ok = {}
        col_of = {}
        for arm, p in jobs.items():
            col = p['color']
            col_of[arm] = col
            q = seen.get(col)
            if q is not None and np.linalg.norm(q['c'] - p['c']) < 0.04 and q['n'] > 0.4 * p['n']:
                self.log('pick %s FAILED: %s still on table at %s' % (arm, col, np.round(q['c'], 3)))
                ok[arm] = False
            else:
                ok[arm] = True
                self.log('pick %s ok (%s not on table: %s)' % (arm, col, None if q is None else np.round(q['c'], 3)))
        return ok, seen

    def place(self, arm, goal):
        rb = self.rb
        pg, Rg = grasp_pose(arm, goal['c'], goal['theta'], PLACE_Z)
        above = {arm: (np.array([pg[0], pg[1], LIFT_Z]), Rg)}
        rb.goto(above, vmax=0.04, wmax=0.25, tol_p=0.003, tol_r=0.02, max_steps=60, label='place-above-' + arm)
        down = {arm: (pg, Rg)}
        rb.goto(down, vmax=0.012, wmax=0.1, tol_p=0.0025, tol_r=0.02, max_steps=40, label='place-down-' + arm)
        rb.hold(2, down)
        rb.gripper({arm: -1.0}, n=10, targets=down)
        up = {arm: (np.array([pg[0], pg[1], LIFT_Z]), Rg)}
        rb.goto(up, vmax=0.015, wmax=0.1, tol_p=0.008, tol_r=0.08, max_steps=25, label='place-up-' + arm)

    def go_home(self, arms=('left', 'right')):
        rb = self.rb
        tg = {}
        for arm in arms:
            hp, hR = rb.home[arm]
            tg[arm] = (hp, hR)
        # first rise/clear, then home
        pre = {}
        for arm in arms:
            p = rb.p[arm].copy()
            p[2] = max(p[2], LIFT_Z)
            pre[arm] = (p, None)
        rb.goto(pre, vmax=0.02, wmax=0.2, tol_p=0.01, tol_r=1.0, max_steps=10, label='pre-home')
        rb.goto(tg, vmax=0.03, wmax=0.2, tol_p=0.01, tol_r=0.06, max_steps=50, label='home')

    # -------------------------------------------------------------- main flow
    def run(self):
        rb = self.rb
        st = rb.status()
        try:
            from parse import compact
            self.log('status: ' + compact(st, 1500))
        except Exception:
            pass
        for _ in range(3):
            rb.observe(initial=True)
            if rb.p:
                break
            time.sleep(1.0)
        if not rb.p:
            self.log('FATAL: no state parsed')
            return
        self.log('initial state L %s R %s g %s' % (np.round(rb.p['left'], 3), np.round(rb.p['right'], 3), rb.g))
        poses = self.perceive()
        if 'red' not in poses or 'blue' not in poses:
            self.log('FATAL: could not perceive both blocks: %s' % list(poses))
            return
        for col in poses:
            poses[col]['color'] = col
        red0, blue0 = poses['red'], poses['blue']
        goals = {'red': dict(c=blue0['c'].copy(), theta=blue0['theta']),
                 'blue': dict(c=red0['c'].copy(), theta=red0['theta'])}
        self.log('goals red->%s %.1f  blue->%s %.1f' % (np.round(goals['red']['c'], 4), np.degrees(goals['red']['theta']),
                                                        np.round(goals['blue']['c'], 4), np.degrees(goals['blue']['theta'])))
        # assign arms by side (red is normally on the left)
        if red0['c'][0] <= blue0['c'][0]:
            arm_of = {'red': 'left', 'blue': 'right'}
        else:
            arm_of = {'red': 'right', 'blue': 'left'}
        jobs = {arm_of['red']: red0, arm_of['blue']: blue0}
        held = {}
        for attempt in range(3):
            ok, seen = self.pick(jobs)
            for arm, good in ok.items():
                if good:
                    held[arm] = jobs[arm]['color']
            failed = {arm: jobs[arm] for arm, good in ok.items() if not good}
            if not failed or not self.time_ok(600):
                break
            # re-perceive failed blocks and retry those arms only
            jobs = {}
            for arm, p in failed.items():
                q = seen.get(p['color'])
                if q is not None:
                    q['color'] = p['color']
                    jobs[arm] = q
            if not jobs:
                break
        self.log('held after pick: %s' % held)
        # place: the arm whose goal is on the far side goes first (left places red on the right)
        order = [arm_of['red'], arm_of['blue']]
        for arm in order:
            if arm not in held:
                continue
            col = held[arm]
            self.place(arm, goals[col])
            back = {arm: (SAFE[arm], None)}
            rb.goto(back, vmax=0.03, wmax=0.2, tol_p=0.015, tol_r=1.0, max_steps=30, label='retreat-' + arm)
        self.go_home()
        self.correct(goals)

    def correct(self, goals, rounds=3):
        rb = self.rb
        for r in range(rounds):
            poses = self.perceive()
            bad = []
            for col in ('red', 'blue'):
                p = poses.get(col)
                if p is None:
                    self.log('verify: %s not seen' % col)
                    continue
                e_p, e_y = pose_err(p, goals[col])
                self.log('verify round %d: %s err %.1f mm %.1f deg' % (r, col, e_p * 1000, np.degrees(e_y)))
                if e_p > POS_TOL or e_y > YAW_TOL:
                    p['color'] = col
                    bad.append((e_p / POS_TOL + e_y / YAW_TOL, col, p))
            if not bad:
                self.log('verify: both within tolerance')
                return
            if not self.time_ok(900) or not self.steps_ok(150):
                self.log('verify: no budget for correction')
                return
            bad.sort(key=lambda b: -b[0])
            for _, col, p in bad:
                if not self.steps_ok(120):
                    return
                if p['c'][0] > 0.30 or p['c'][0] < -0.30 or p['c'][1] > 0.05 or p['c'][1] < -0.32:
                    self.log('verify: %s too far from workspace center for correction' % col)
                    continue
                arm = 'left' if p['c'][0] < 0 else 'right'
                ok, _ = self.pick({arm: p})
                if ok.get(arm):
                    self.place(arm, goals[col])
                else:
                    rb.gripper({arm: -1.0}, n=6)
                rb.goto({arm: (SAFE[arm], None)}, vmax=0.03, tol_p=0.015, tol_r=1.0, max_steps=30, label='retreat-' + arm)
                self.go_home((arm,))


def main(ctx):
    task = None
    try:
        task = Task(ctx)
        task.run()
        task.log('run finished; steps=%d calls=%d success=%s ended=%s' % (
            task.rb.steps, task.rb.calls, task.rb.success, task.rb.ended))
    except EpisodeEnded:
        if task is not None:
            task.log('episode ended (success=%s) after %d steps' % (task.rb.success, task.rb.steps))
    except Exception:
        msg = traceback.format_exc()
        if task is not None:
            task.log('EXCEPTION\n' + msg)
            # try to leave the blocks released and the arms clear
            try:
                if not task.rb.ended:
                    task.rb.gripper({'left': -1.0, 'right': -1.0}, n=6)
            except Exception:
                pass
        else:
            print(msg)

"""Closed-loop motion on top of the 7-D delta action interface."""
import time

import numpy as np

from perception import rotvec_to_matrix, matrix_to_rotvec, yaw_of
from robot_io import Reply, log

POS_SCALE = 0.05   # metres per unit action
ROT_SCALE = 0.5    # rad per unit action
HOME_POS = np.array([-0.0605, 0.0, 0.5211])


def Rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


R_DOWN = np.array([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]])  # Rx(pi): gripper pointing down


def wrap_pi(a):
    return float((a + np.pi) % (2 * np.pi) - np.pi)


class Bot:
    def __init__(self, ctx, t0=None, wall_limit=3900.0):
        self.ctx = ctx
        self.t0 = t0 or time.time()
        self.wall_limit = wall_limit
        self.CLOSE = 1.0   # tool documentation: -1 opens, +1 closes (calibrated at runtime)
        self.grip = -1.0
        self.pos = HOME_POS.copy()
        self.R = R_DOWN.copy()
        self.fingers = None
        self.have_state = False
        self.state_in_step = None   # does robomme_step return the state?
        self.steps = 0
        self.calls = 0
        self.ended = False
        self.success = False
        self.last = None
        self.axis_sign = np.ones(3)
        self.rot_sign = 1.0
        self.fresh = False
        self.remaining = None
        self.on_front = None

    # ------------------------------------------------------------ io
    @property
    def OPEN(self):
        return -self.CLOSE

    def time_left(self):
        return self.wall_limit - (time.time() - self.t0)

    def _absorb(self, r):
        self.last = r
        if self.on_front is not None and r.front is not None:
            try:
                self.on_front(r.front)
            except Exception:
                pass
        if r.state is not None:
            self.pos = np.array(r.state['pos'], float)
            try:
                self.R = rotvec_to_matrix(r.state['rotvec'])
            except Exception:
                pass
            if r.state.get('fingers') is not None:
                self.fingers = np.array(r.state['fingers'], float)
            self.have_state = True
            self.fresh = True
        if r.ended:
            self.ended = True
        if r.success:
            self.success = True
        for k in ('remaining_steps', 'steps_remaining', 'remaining'):
            v = r.json.get(k)
            if isinstance(v, int):
                self.remaining = v

    def _call(self, tool, **kw):
        for attempt in range(2):
            try:
                return self.ctx.call(tool, **kw)
            except Exception as ex:
                msg = str(ex)
                log('tool error', tool, msg[:300])
                low = msg.lower()
                if any(w in low for w in ('ended', 'finished', 'closed', 'no active', 'terminated', 'done')):
                    self.ended = True
                    raise
                if attempt == 1:
                    raise
                time.sleep(1.0)

    def observe(self):
        self.calls += 1
        r = Reply(self._call('robomme_observe'))
        self._absorb(r)
        return r

    def step(self, rows):
        rows = [[float(np.clip(x, -1, 1)) for x in row] for row in rows]
        if self.ended:
            return self.last
        if self.time_left() < 0:
            log('wall guard: stopping motion')
            self.ended = True
            return self.last
        self.calls += 1
        self.fresh = False
        r = Reply(self._call('robomme_step', actions=rows))
        self.steps += len(rows)
        if self.state_in_step is None:
            self.state_in_step = r.state is not None
            log('step reply summary', r.summary())
        self._absorb(r)
        if not self.have_state:
            # dead reckoning fallback (arm reaches ~65% of each commanded delta per step)
            for row in rows:
                self.pos = self.pos + 0.65 * POS_SCALE * np.array(row[:3]) * self.axis_sign
        return r

    def refresh(self):
        """Make sure self.pos/self.R are current; return latest reply with images."""
        if not self.fresh or self.last is None or self.last.front is None:
            return self.observe()
        return self.last

    # ------------------------------------------------------------ helpers
    def yaw(self):
        return yaw_of(self.R)

    def finger_mean(self):
        if self.fingers is None:
            return None
        return float(np.mean(np.abs(self.fingers)))

    def hold(self, n, grip=None):
        g = self.grip if grip is None else grip
        self.grip = g
        out = None
        while n > 0 and not self.ended:
            k = min(n, 10)
            out = self.step([[0, 0, 0, 0, 0, 0, g]] * k)
            n -= k
        return out

    def rot_error(self, yaw_t):
        Rd = Rz(yaw_t) @ R_DOWN
        return matrix_to_rotvec(Rd @ self.R.T)

    def move(self, target, yaw_t=None, grip=None, tol=0.004, yaw_tol=0.03, max_iter=40, vmax=0.5,
             label=''):
        """Closed-loop Cartesian move; returns final position error (m)."""
        target = np.asarray(target, float)
        if grip is not None:
            self.grip = grip
        if yaw_t is None:
            yaw_t = self.yaw()
        best = 1e9
        stall = 0
        prev_rot_err = None
        flips = 0
        for it in range(max_iter):
            if self.ended:
                break
            self.refresh()
            e = target - self.pos
            d = float(np.linalg.norm(e))
            er = self.rot_error(yaw_t)
            yaw_err = abs(wrap_pi(yaw_t - self.yaw()))
            if d < tol and yaw_err < yaw_tol:
                break
            if d < best - 0.001:
                best = d; stall = 0
            else:
                stall += 1
                if stall >= 6 and (yaw_err < yaw_tol or stall >= 10):
                    log('move stall', label, 'err', round(d, 4), 'yaw_err', round(yaw_err, 3))
                    break
            # rotation sign sanity check
            if prev_rot_err is not None and np.linalg.norm(er) > 0.15 and \
                    np.linalg.norm(er) > prev_rot_err + 0.05 and flips < 2:
                self.rot_sign *= -1; flips += 1
                log('rotation sign flipped ->', self.rot_sign)
            prev_rot_err = float(np.linalg.norm(er))
            rot = np.clip(self.rot_sign * er / ROT_SCALE, -0.6, 0.6)
            if d > 0.06:
                k = int(min(4, d / (vmax * POS_SCALE * 0.65 * 1.5)))
                k = max(k, 1)
                step_vec = e / d * vmax
                rows = [list(step_vec * self.axis_sign) + list(rot / k) + [self.grip]] * k
            else:
                step_vec = np.clip(e / POS_SCALE * 1.0, -vmax, vmax)
                rows = [list(step_vec * self.axis_sign) + list(rot) + [self.grip]]
            p_before = self.pos.copy()
            self.step(rows)
            if self.have_state:
                self.refresh()
                moved = self.pos - p_before
                cmd = np.array(rows[0][:3]) * self.axis_sign * len(rows)
                for i in range(3):
                    if abs(cmd[i]) > 0.3 and moved[i] * cmd[i] < 0 and abs(moved[i]) > 0.008:
                        self.axis_sign[i] *= -1
                        log('axis sign flipped', i, self.axis_sign)
        self.refresh()
        err = float(np.linalg.norm(target - self.pos))
        log('move', label, 'target', np.round(target, 3), 'pos', np.round(self.pos, 3), 'err', round(err, 4),
            'yaw', round(self.yaw(), 3), 'yaw_t', round(float(yaw_t), 3), 'steps', self.steps)
        return err

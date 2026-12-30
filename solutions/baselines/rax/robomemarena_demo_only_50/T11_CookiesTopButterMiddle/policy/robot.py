"""Robot interface: closed-loop Cartesian servoing on the measured end-effector pose."""
import math
import time

import numpy as np

import mcpio


# ---------------------------------------------------------------- rotations
def rotvec_to_mat(w):
    w = np.asarray(w, dtype=float)
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * Kx + (1 - math.cos(th)) * Kx @ Kx


def mat_to_rotvec(R):
    c = (np.trace(R) - 1) / 2
    c = min(1.0, max(-1.0, c))
    th = math.acos(c)
    if th < 1e-9:
        return np.zeros(3)
    if th > math.pi - 1e-4:
        # near pi: axis from the diagonal
        M = (R + np.eye(3)) / 2
        i = int(np.argmax(np.diag(M)))
        k = M[:, i] / math.sqrt(max(M[i, i], 1e-12))
        return k * th
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * math.sin(th))
    return v * th


def rot_x(a):
    return rotvec_to_mat([a, 0, 0])


R_DOWN = rot_x(math.pi)
R_HORIZ = rot_x(1.5 * math.pi)


class EpisodeEnded(Exception):
    pass


class Robot:
    POS_SCALE = 0.05
    ROT_SCALE = 0.5

    def __init__(self, ctx, log, init_tcp):
        self.ctx = ctx
        self.log = log
        self.steps = 0
        self.calls = 0
        self.ended = False
        self.complete = False
        self.meta = {}
        self.images = []
        self.pos = np.array(init_tcp[:3], dtype=float)
        self.R = rotvec_to_mat(init_tcp[3:6])
        self.fingers = np.array([0.04, -0.04])
        self.state_ok = False
        self.state_fail = 0
        self.dp = np.zeros(3)
        self.cprev = np.zeros(3)
        self.grip = -1.0
        self.t0 = time.time()
        self.limits = None
        self.step_times = []

    # ------------------------------------------------------------ state
    def _update_from_meta(self, meta):
        cands = mcpio.find_state_candidates(meta)
        st = None
        best = None
        for c in cands:
            d = np.linalg.norm(c[:3] - self.pos) + 0.05 * np.linalg.norm(mat_to_rotvec(rotvec_to_mat(c[3:6]) @ self.R.T))
            if best is None or d < best:
                best, st = d, c
        if st is not None and best > 0.25:
            if self.state_fail < 3 or self.state_fail % 50 == 0:
                self.log('state candidates rejected (dist %.3f): %s' % (best, [np.round(c, 3).tolist() for c in cands][:3]))
            st = None
        if st is not None:
            newpos = st[:3]
            self.dp = newpos - self.pos
            self.pos = newpos
            self.R = rotvec_to_mat(st[3:6])
            self.fingers = st[6:8]
            self.state_ok = True
            return True
        self.state_fail += 1
        return False

    def observe(self):
        res = self.ctx.call('arena_observe')
        self.calls += 1
        meta, images = mcpio.split_reply(res)
        self.meta, self.images = meta, images
        ok = self._update_from_meta(meta)
        if mcpio.episode_ended(meta):
            self.ended = True
        return meta, images, ok

    def opening(self):
        return float(abs(self.fingers[0]) + abs(self.fingers[1]))

    # ------------------------------------------------------------ stepping
    def step(self, row):
        if self.ended:
            raise EpisodeEnded()
        row = [float(max(-1.0, min(1.0, x))) for x in row]
        t = time.time()
        try:
            res = self.ctx.call('arena_step', actions=[row])
        except RuntimeError as e:
            msg = str(e)
            self.log('arena_step error: %s' % msg[:300])
            self.errors = getattr(self, 'errors', 0) + 1
            low = msg.lower()
            if 'ended' in low or 'no interactive episode' in low or self.errors > 5:
                self.ended = True
                raise EpisodeEnded()
            try:
                self.observe()
            except Exception as e2:
                self.log('observe after step error failed: %s' % str(e2)[:200])
                self.ended = True
                raise EpisodeEnded()
            if self.ended:
                raise EpisodeEnded()
            time.sleep(0.5)
            res = self.ctx.call('arena_step', actions=[row])
        self.step_times.append(time.time() - t)
        self.calls += 1
        self.steps += 1
        meta, images = mcpio.split_reply(res)
        self.meta = meta
        if images:
            self.images = images
        lim = mcpio.find_key(meta, ['episode_limits'])
        if lim is not None:
            self.limits = lim
        cmd = np.array(row[:3]) * self.POS_SCALE
        if not self._update_from_meta(meta):
            # dead reckoning with the model fitted on the demonstrations
            d = 0.129 * cmd + 0.74 * self.dp - 0.0607 * self.cprev
            self.pos = self.pos + d
            self.dp = d
            self.R = rotvec_to_mat(0.23 * np.array(row[3:6]) * self.ROT_SCALE) @ self.R
            self.fingers = np.array([0.04, -0.04]) if row[6] < 0 else np.array([0.0, 0.0])
        self.cprev = cmd
        if mcpio.task_complete(meta):
            self.complete = True
        if mcpio.episode_ended(meta):
            self.ended = True
            self.log('episode ended at step %d (complete=%s)' % (self.steps, self.complete))
            raise EpisodeEnded()
        return meta

    def action_towards(self, target, Rt, K=0.6, Kr=0.6, tol=0.004, min_cmd=0.06):
        e = np.asarray(target, dtype=float) - self.pos
        a = K * e / self.POS_SCALE
        for i in range(3):
            if abs(e[i]) > tol * 0.5 and abs(a[i]) < min_cmd:
                a[i] = math.copysign(min_cmd, e[i])
        m = np.max(np.abs(a))
        if m > 1:
            a = a / m
        if Rt is not None:
            w = mat_to_rotvec(Rt @ self.R.T)
            r = Kr * w / self.ROT_SCALE
            mr = np.max(np.abs(r))
            if mr > 1:
                r = r / mr
        else:
            r = np.zeros(3)
        return list(a) + list(r) + [self.grip]

    def rot_err(self, Rt):
        if Rt is None:
            return 0.0
        return float(np.linalg.norm(mat_to_rotvec(Rt @ self.R.T)))

    def move(self, target, Rt, tol=0.004, rtol=0.04, max_steps=80, K=0.6, Kr=0.6, settle=True,
             stall=False, stall_window=6, stall_dist=0.0015, min_steps_stall=8, label='', zfloor=None,
             near_factor=2.5, on_step=None):
        """Servo to target. Returns 'reached', 'stalled' or 'timeout'."""
        target = np.asarray(target, dtype=float)
        hist = [self.pos.copy()]
        status = 'timeout'
        n = 0
        zcount = 0
        errs = []
        for n in range(1, max_steps + 1):
            row = self.action_towards(target, Rt, K=K, Kr=Kr, tol=tol)
            self.step(row)
            hist.append(self.pos.copy())
            if on_step is not None:
                try:
                    on_step(self)
                except Exception:
                    pass
            err = np.linalg.norm(target - self.pos)
            rerr = self.rot_err(Rt)
            speed = np.linalg.norm(self.dp)
            if err < tol and rerr < rtol and (not settle or speed < 0.0015):
                status = 'reached'
                break
            if zfloor is not None and self.pos[2] <= zfloor:
                zcount += 1
                if zcount >= 3:
                    status = 'floor'
                    break
            errs.append(err)
            if n >= 15 and err < near_factor * tol and rerr < 1.5 * rtol and min(errs[-10:]) > min(errs[:-10]) - 0.0005:
                status = 'near'
                break
            if stall and n >= min_steps_stall and len(hist) > stall_window:
                if np.linalg.norm(hist[-1] - hist[-1 - stall_window]) < stall_dist and rerr < max(rtol, 0.08):
                    status = 'stalled'
                    break
        self.log('move %-18s -> %s after %d steps, pos %s err %.4f rerr %.3f open %.4f [step %d]' % (
            label, status, n, np.round(self.pos, 4).tolist(), float(np.linalg.norm(target - self.pos)),
            self.rot_err(Rt), self.opening(), self.steps))
        return status

    def set_gripper(self, close, Rt, hold=None, min_steps=10, max_steps=25, label=''):
        """Close/open the gripper while holding position; wait until the fingers settle."""
        self.grip = 1.0 if close else -1.0
        hold = self.pos.copy() if hold is None else np.asarray(hold, dtype=float)
        prev = None
        still = 0
        n = 0
        for n in range(1, max_steps + 1):
            row = self.action_towards(hold, Rt, K=0.5, Kr=0.4, tol=0.003, min_cmd=0.0)
            self.step(row)
            o = self.opening()
            if prev is not None and abs(o - prev) < 2e-4:
                still += 1
            else:
                still = 0
            prev = o
            if n >= min_steps and still >= 3:
                break
        self.log('gripper %-15s %s after %d steps, opening %.4f [step %d]' % (
            label, 'close' if close else 'open', n, self.opening(), self.steps))
        return self.opening()

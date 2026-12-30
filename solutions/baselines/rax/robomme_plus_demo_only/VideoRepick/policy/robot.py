"""Closed-loop end-effector motion over the plus_step tool."""
import math
import time

import numpy as np

import mcp_io
from vision import finger_metric

POS_SCALE = 0.05
ROT_SCALE = 0.5


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class EpisodeEnded(Exception):
    pass


class Robot:
    def __init__(self, ctx, log):
        self.ctx = ctx
        self.log = log
        self.sr = mcp_io.StateReader(log)
        self.open_loop = False
        self.est_pos = mcp_io.HOME.copy()
        self.est_yaw = 0.0
        self.grip_sign = 1.0          # +1 closes per tool doc
        self.grip_cmd = -1.0          # current logical gripper command (-1 open, +1 close)
        self.front = None
        self.wrist = None
        self.meta = {}
        self.step_id = None
        self.ended = False
        self.success = None
        self.steps_used = 0
        self.step_limit = None
        self.calls = 0
        self.last_state = None
        self.yaw_votes = {}

    # ------------------------------------------------------------ observation
    def absorb(self, result, source):
        meta, texts, images = mcp_io.split_reply(result)
        self.meta = meta
        front, wrist, scored = mcp_io.current_cameras(images, meta)
        if front is not None:
            self.front = front
        if wrist is not None:
            self.wrist = wrist
        sid = mcp_io.find_step_id(meta)
        if sid is not None:
            self.step_id = sid
        ended = mcp_io.find_flag(meta, ('episode_ended', 'ended', 'done', 'terminated', 'truncated'))
        succ = mcp_io.find_flag(meta, ('task_complete', 'success', 'is_success'))
        if ended:
            self.ended = True
        if succ:
            self.success = True
        st = self.sr.read(meta) if self.sr.path is not None else None
        if st is not None:
            self.last_state = st
        return meta, texts, images, st

    def observe(self):
        r = mcp_io.call_tool(self.ctx, 'observe')
        self.calls += 1
        return self.absorb(r, 'observe')

    def state(self):
        if self.open_loop:
            return {'pos': self.est_pos.copy(), 'yaw': self.est_yaw}
        st = self.last_state
        if st is None:
            self.observe()
            st = self.last_state
        if st is None:
            return {'pos': self.est_pos.copy(), 'yaw': self.est_yaw}
        out = dict(st)
        if out.get('yaw') is None:
            out['yaw'] = self.est_yaw
        return out

    # ------------------------------------------------------------ stepping
    def step_rows(self, rows):
        if self.ended:
            raise EpisodeEnded()
        rows = [[float(np.clip(x, -1, 1)) for x in r] for r in rows]
        self.last_state = None
        try:
            r = mcp_io.call_tool(self.ctx, 'step', actions=rows)
        except Exception as e:
            self.step_errors = getattr(self, 'step_errors', 0) + 1
            self.log(f'[robot] step call failed ({self.step_errors}): {e}')
            msg = str(e).lower()
            try:
                self.observe()
            except Exception as e2:
                self.log(f'[robot] observe after failure failed: {e2}')
            if self.ended or 'ended' in msg or 'no interactive episode' in msg or 'limit' in msg:
                self.ended = True
                raise EpisodeEnded()
            if self.step_errors >= 3:
                raise
            return self.last_state
        self.calls += 1
        self.steps_used += len(rows)
        meta, texts, images, st = self.absorb(r, 'step')
        if self.open_loop or st is None:
            for row in rows:
                self.est_pos = self.est_pos + np.array(row[:3]) * POS_SCALE
                self.est_yaw = wrap(self.est_yaw + row[5] * ROT_SCALE)
        else:
            self.est_pos = st['pos'].copy()
            if st.get('yaw') is not None:
                self.est_yaw = st['yaw']
            else:
                for row in rows:
                    self.est_yaw = wrap(self.est_yaw + row[5] * ROT_SCALE)
        if self.ended:
            self.log(f'[robot] episode ended after {self.steps_used} steps (success flag {self.success})')
            raise EpisodeEnded()
        return st

    def _grip_val(self):
        return self.grip_sign * self.grip_cmd

    def hold(self, n, grip=None):
        if grip is not None:
            self.grip_cmd = grip
        n = int(n)
        while n > 0:
            k = min(n, 20)
            self.step_rows([[0, 0, 0, 0, 0, 0, self._grip_val()]] * k)
            n -= k

    def move_to(self, target, yaw=None, speed=0.015, tol=0.004, yaw_tol=0.03, max_steps=120,
                chunk=6, settle=True):
        """Closed-loop Cartesian move. target: xyz (world, TCP). yaw: rad or None (keep)."""
        target = np.asarray(target, float)
        target[2] = max(target[2], 0.012)
        used = 0
        it = 0
        while used < max_steps:
            it += 1
            st = self.state()
            err = target - st['pos']
            dist = float(np.linalg.norm(err))
            yerr = 0.0 if yaw is None else wrap(yaw - st['yaw'])
            if dist < tol and abs(yerr) < yaw_tol:
                return True
            nsteps = max(1, int(math.ceil(dist / speed)), int(math.ceil(abs(yerr) / 0.12)))
            k = min(chunk, nsteps)
            d = err / nsteps
            dy = yerr / nsteps
            row = [d[0] / POS_SCALE, d[1] / POS_SCALE, d[2] / POS_SCALE, 0.0, 0.0, dy / ROT_SCALE,
                   self._grip_val()]
            self.step_rows([row] * k)
            used += k
            if self.open_loop and used >= nsteps:
                return True
        st = self.state()
        self.log(f'[robot] move_to {np.round(target, 3).tolist()} not reached: at '
                 f'{np.round(st["pos"], 3).tolist()} after {used} steps')
        return False

    # ------------------------------------------------------------ calibration
    def calibrate(self, meta):
        ok = self.sr.calibrate(meta)
        if not ok:
            self.open_loop = True
            self.log('[robot] OPEN-LOOP mode (no state found)')
        return ok

    def probe(self):
        """Small probing motions to validate state parsing, axes and gripper sign."""
        st0 = self.state()
        p0 = st0['pos'].copy()
        tests = [np.array([0.0, 0.0, -1.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])]
        moved = []
        for ax in tests:
            row = list(ax * 0.3) + [0, 0, 0, self._grip_val()]
            self.step_rows([row] * 3)
            st = self.state()
            moved.append(st['pos'] - p0)
            p0 = st['pos'].copy()
        exp = [t * 0.3 * POS_SCALE * 3 for t in tests]
        good = True
        for m, e in zip(moved, exp):
            cos = float(m @ e) / (np.linalg.norm(m) * np.linalg.norm(e) + 1e-9)
            ratio = float(np.linalg.norm(m) / np.linalg.norm(e))
            self.log(f'[probe] commanded {np.round(e, 3).tolist()} measured {np.round(m, 4).tolist()} '
                     f'cos {cos:.2f} ratio {ratio:.2f}')
            if cos < 0.7 or ratio < 0.2:
                good = False
        if not good and not self.open_loop:
            alts = getattr(self.sr, 'alternatives', [])
            self.log(f'[probe] state did not follow commands; {len(alts)} alternative fields')
            # try alternatives: pick the one that changed in the commanded way next probe
            if alts:
                self.sr.path, self.sr.index = alts[0][1], alts[0][2]
                self.sr.offset = alts[0][3] - mcp_io.HOME
            else:
                self.open_loop = True
                self.log('[robot] switching to OPEN-LOOP mode')
        # yaw interpretation check: rotate +0.2 rad and back
        if not self.open_loop and len(self.sr.alt_kinds) > 1:
            before = dict(self.state().get('yaws', {}))
            self.step_rows([[0, 0, 0, 0, 0, 0.2, self._grip_val()]] * 2)
            after = dict(self.state().get('yaws', {}))
            best, bd = None, 1e9
            for k in self.sr.alt_kinds:
                if k in before and k in after:
                    dy = wrap(after[k] - before[k])
                    self.log(f'[probe] yaw kind {k}: change {dy:.3f} (commanded ~0.2)')
                    if abs(dy - 0.2) < bd:
                        bd, best = abs(dy - 0.2), k
            if best is not None and bd < 0.12:
                self.sr.rot_kind = best
            self.log(f'[probe] using rotation kind {self.sr.rot_kind}')
            self.step_rows([[0, 0, 0, 0, 0, -0.2, self._grip_val()]] * 2)
        return good

    def fingers(self):
        st = self.last_state
        if st is None or st.get('fingers') is None:
            return None
        return float(np.mean(st['fingers']))

    def check_gripper_sign(self):
        """Close the empty gripper and confirm (finger state, else wrist image) that it closed."""
        if self.wrist is None:
            self.observe()
        f0 = self.fingers()
        m0 = finger_metric(self.wrist) if self.wrist is not None else None
        self.hold(12, grip=1.0)
        f1 = self.fingers()
        m1 = finger_metric(self.wrist) if self.wrist is not None else None
        self.log(f'[gripper] fingers {f0} -> {f1}; metric initial {m0} after close-cmd {m1}')
        if f1 is not None:
            bad = f1 > 0.03
        else:
            bad = m1 is not None and m1 < -0.1
        if bad:
            self.grip_sign = -self.grip_sign
            self.hold(12, grip=1.0)
            f2 = self.fingers()
            m2 = finger_metric(self.wrist) if self.wrist is not None else None
            self.log(f'[gripper] flipped sign: fingers {f2}, close metric {m2}')
            still_bad = (f2 > 0.03) if f2 is not None else (m2 is None or m2 < 0.2)
            if still_bad:
                self.grip_sign = -self.grip_sign
                self.log('[gripper] could not verify either sign; keeping documented sign')
        self.hold(10, grip=-1.0)
        m3 = finger_metric(self.wrist) if self.wrist is not None else None
        self.log(f'[gripper] re-opened metric {m3}; grip_sign={self.grip_sign}')

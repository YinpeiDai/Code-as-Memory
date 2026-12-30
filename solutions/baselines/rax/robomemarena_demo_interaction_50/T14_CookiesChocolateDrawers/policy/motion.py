"""Closed-loop Cartesian motion on top of arena_step."""
import json, time
import numpy as np
from scipy.spatial.transform import Rotation as Rot

from perception import parse_reply

POS_SCALE = 0.05
ROT_SCALE = 0.5
DOWN = Rot.from_rotvec([np.pi, 0, 0])            # gripper pointing down
SIDE = Rot.from_rotvec([1.5 * np.pi, 0, 0])      # gripper pointing +y (toward drawer face)


class EpisodeEnded(Exception):
    pass


class Robot:
    def __init__(self, ctx, log=print):
        self.ctx = ctx
        self.log = log
        self.state = None
        self.step_id = 0
        self.ended = False
        self.remaining = None
        self.grip = -1.0
        self.nsteps = 0
        self.last_advanced = 0
        self.t0 = time.time()

    # ---------------- low level
    def _update(self, meta):
        self.state = np.array(meta['state'], dtype=float)
        self.step_id = meta.get('step_id', self.step_id)
        self.ended = bool(meta.get('episode_ended', False))
        lim = meta.get('episode_limits') or {}
        self.remaining = lim.get('remaining_episode_steps', self.remaining)
        tr = meta.get('transition') or {}
        if tr.get('steps_remaining') is not None:
            self.remaining = tr['steps_remaining']

    def observe(self):
        meta, imgs = parse_reply(self.ctx.call('arena_observe'))
        self._update(meta)
        return meta, imgs

    def step(self, rows):
        """Execute rows; returns the number of native steps actually advanced (also self.last_advanced).
        Transient simulator failures are retried after re-reading the episode state."""
        if self.ended:
            raise EpisodeEnded()
        rows = [[float(np.clip(v, -1, 1)) for v in r] for r in rows]
        before = self.step_id
        fails = 0
        while True:
            try:
                reply = self.ctx.call('arena_step', actions=rows)
                break
            except Exception as e:  # noqa: BLE001
                fails += 1
                self.log('arena_step failed (%d): %s' % (fails, str(e)[:300]))
                if fails > 6:
                    raise
                time.sleep(min(20.0, 2.0 * fails))
                if self._resync():
                    self.last_advanced = max(0, self.step_id - before)
                    self.log('resynced after failure: step %s -> %s ended=%s' % (before, self.step_id, self.ended))
                    if self.ended:
                        raise EpisodeEnded()
                    if self.last_advanced > 0:
                        return self.last_advanced
        meta = json.loads(next(b['text'] for b in reply['content'] if b.get('type') == 'text'))
        self._update(meta)
        self.nsteps += len(rows)
        tr = meta.get('transition') or {}
        for s in tr.get('steps', []):
            if s.get('motion_error'):
                self.log('motion_error at %s: %s' % (s.get('step_id'), s.get('motion_error')))
        self.last_advanced = max(0, self.step_id - before) if self.step_id is not None else len(rows)
        if self.ended:
            raise EpisodeEnded()
        return self.last_advanced

    def _resync(self):
        try:
            st = self.ctx.call('arena_status')
            meta = json.loads(next(b['text'] for b in st['content'] if b.get('type') == 'text'))
            if meta.get('episode_ended') or meta.get('finished'):
                self.ended = True
            lim = meta.get('episode_limits') or {}
            self.remaining = lim.get('remaining_episode_steps', self.remaining)
            if self.ended:
                self.step_id = meta.get('step_id', self.step_id)
                return True
            self.observe()
            return True
        except Exception as e:  # noqa: BLE001
            self.log('resync failed: %s' % str(e)[:200])
            return False

    @property
    def pos(self):
        return self.state[:3].copy()

    @property
    def rot(self):
        return Rot.from_rotvec(self.state[3:6])

    @property
    def finger(self):
        return float(self.state[6] - self.state[7])  # total opening (m)

    # ---------------- motion
    def action_toward(self, target, trot, gain=1.5, vmax=1.0, wmax=1.0, vmin=0.06):
        err = np.asarray(target) - self.pos
        a = err / POS_SCALE * gain
        n = np.abs(a).max()
        if n > vmax:
            a = a * (vmax / n)
        elif 0 < n < vmin and np.linalg.norm(err) > 0.002:
            a = a * (vmin / n)
        rerr = (trot * self.rot.inv()).as_rotvec()
        w = rerr / ROT_SCALE * gain
        nw = np.abs(w).max()
        if nw > wmax:
            w = w * (wmax / nw)
        return list(a) + list(w) + [self.grip], np.linalg.norm(err), np.linalg.norm(rerr)

    def move_to(self, target, trot, tol=0.004, rtol=0.04, max_steps=200, chunk=2,
                gain=1.5, vmax=1.0, wmax=1.0, label='', stall_steps=16):
        target = np.asarray(target, dtype=float)
        used = 0
        best, best_at = 1e9, 0
        stalled = False
        while used < max_steps:
            row, e, re = self.action_toward(target, trot, gain, vmax, wmax)
            if e < tol and re < rtol:
                break
            score = e + 0.05 * re
            if score < best - 0.001:
                best, best_at = score, used
            elif used - best_at >= stall_steps:
                stalled = True
                break
            k = chunk if e > 0.02 else 1
            self.step([row] * k)
            used += k
        row, e, re = self.action_toward(target, trot, gain, vmax, wmax)
        ok = e < tol * 1.5 and re < rtol * 1.5
        self.log('move_to %s target=%s pos=%s err=%.4f rerr=%.3f steps=%d ok=%s%s' % (
            label, np.round(target, 3), np.round(self.pos, 3), e, re, used, ok, ' STALL' if stalled else ''))
        return ok

    def hold(self, grip, n, target=None, trot=None):
        """Actuate gripper for n steps while servoing to target pose (default current)."""
        self.grip = float(grip)
        target = self.pos if target is None else np.asarray(target)
        trot = self.rot if trot is None else trot
        done = 0
        while done < n:
            row, _, _ = self.action_toward(target, trot, gain=1.0, vmax=0.3)
            k = min(3, n - done)
            self.step([row] * k)
            done += k
        self.log('hold grip=%+.0f n=%d finger=%.4f pos=%s' % (grip, n, self.finger, np.round(self.pos, 3)))

"""Robot wrapper: stepping, observation, state interpretation, sign calibration."""
import json
import math
import time

import numpy as np

from obsparse import parse_reply

POS_SCALE = 0.05
ROT_SCALE = 0.5
INIT_POS = np.array([-0.0605, 0.0, 0.5211])


class EpisodeEnded(Exception):
    pass


def rotvec_to_R(v):
    v = np.asarray(v, float)
    th = np.linalg.norm(v)
    if th < 1e-9:
        return np.eye(3)
    k = v / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * Kx + (1 - math.cos(th)) * Kx @ Kx


def euler_xyz_to_R(e):
    a, b, c = e
    Rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    Ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    Rz = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def orientation_R(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    if abs(v[2]) < 0.05 and abs(n - math.pi) < 0.06:
        return rotvec_to_R(v)
    if abs(abs(v[0]) - math.pi) < 0.35 and abs(v[1]) < 0.35:
        return euler_xyz_to_R(v)
    return rotvec_to_R(v)


def yaw_of(v):
    R = orientation_R(v)
    return math.atan2(R[1, 0], R[0, 0])


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class Robot:
    def __init__(self, ctx, log, on_obs=None):
        self.ctx = ctx
        self.log = log
        self.on_obs = on_obs
        self.steps = 0
        self.obs = None
        self.sign = np.ones(3)
        self.yaw_sign = 1.0
        self.grip_close = 1.0  # value that closes the gripper
        self.grip_cmd = -1.0   # current gripper command (open)
        self.pos_offset = np.zeros(3)
        self.ended = False
        self.success = None
        self.n_obs = 0
        self.t0 = time.time()
        self.last_step_reply_meta = None
        self.yaw_ok = True

    # ---------- observation ----------
    def observe(self):
        for attempt in range(3):
            try:
                r = self.ctx.call('robomme_observe')
                o = parse_reply(r)
                break
            except Exception as e:
                self.log('observe failed (%d): %s' % (attempt, str(e)[:300]))
                if 'ended' in str(e).lower() or 'no interactive' in str(e).lower():
                    self.ended = True
                    raise EpisodeEnded(str(e))
                time.sleep(0.5)
        else:
            raise RuntimeError('observe failed repeatedly')
        self.n_obs += 1
        if self.n_obs <= 2:
            self.log('obs summary: %s' % json.dumps(o.summary()))
            self.log('obs meta keys: %s' % str(list(o.meta.keys()))[:500])
            self.log('obs meta: %s' % _short(o.meta))
            self.log('obs texts: %s' % [t[:300] for t in o.texts[:4]])
        if o.ended:
            self.ended = True
        if o.success:
            self.success = True
        if getattr(self, 'flip_front', False):
            if 'front' in o.rgb:
                o.rgb['front'] = np.ascontiguousarray(o.rgb['front'][::-1, ::-1])
            if 'front' in o.depth:
                o.depth['front'] = np.ascontiguousarray(o.depth['front'][::-1, ::-1])
        self.obs = o
        if self.on_obs is not None and o.rgb.get('front') is not None:
            try:
                self.on_obs(o, self.env_step())
            except Exception as e:
                self.log('on_obs error: %r' % e)
        return o

    def env_step(self):
        return self.steps

    @property
    def pos(self):
        if self.obs is None or self.obs.state is None:
            return None
        return self.obs.state[:3] - self.pos_offset

    @property
    def yaw(self):
        if self.obs is None or self.obs.state is None:
            return None
        return yaw_of(self.obs.state[3:6])

    @property
    def fingers(self):
        if self.obs is None or self.obs.state is None:
            return None
        f = self.obs.state[6:8]
        if not np.all(np.isfinite(f)):
            return None
        return float(np.mean(np.abs(f)))

    # ---------- stepping ----------
    def step_rows(self, rows):
        if self.ended:
            raise EpisodeEnded('ended')
        rows = [[float(np.clip(x, -1, 1)) for x in r] for r in rows]
        try:
            r = self.ctx.call('robomme_step', actions=rows)
            self.consec_fail = 0
        except Exception as e:
            msg = str(e)
            self.log('step failed: %s' % msg[:400])
            low = msg.lower()
            if 'ended' in low or 'no interactive' in low or 'episode is over' in low or 'not active' in low:
                self.ended = True
                raise EpisodeEnded(msg)
            self.consec_fail = getattr(self, 'consec_fail', 0) + 1
            if self.consec_fail > 8:
                raise
            time.sleep(1.0)
            try:
                st = self.ctx.call('robomme_status')
                txt = ' '.join(b.get('text', '') for b in st.get('content', []) if b.get('type') == 'text')
                self.log('status after step failure: %s' % txt[:400])
                if '"episode_ended": true' in txt.replace(' ', '').replace('"episode_ended":true', '"episode_ended": true'):
                    self.ended = True
                    raise EpisodeEnded('ended (status)')
            except EpisodeEnded:
                raise
            except Exception:
                pass
            return parse_reply({})
        self.steps += len(rows)
        o = parse_reply(r)
        if self.last_step_reply_meta is None:
            self.log('first step reply: %s' % _short(o.meta))
        self.last_step_reply_meta = o.meta
        if o.ended:
            self.ended = True
            self.log('episode ended flag in step reply at step %d; meta %s' % (self.steps, _short(o.meta, 600)))
        if o.success:
            self.success = True
            self.log('task success flag at step %d' % self.steps)
        return o

    def act(self, dpos, dyaw=0.0, n=1, grip=None):
        """send n identical rows; dpos in metres per row, dyaw in rad per row (world z)."""
        if grip is not None:
            self.grip_cmd = grip
        a = np.zeros(7)
        a[:3] = np.asarray(dpos) / POS_SCALE * self.sign
        a[5] = dyaw / ROT_SCALE * self.yaw_sign
        a[6] = self.grip_cmd
        o = self.step_rows([a.tolist()] * n)
        return o

    def hold(self, n, grip=None):
        return self.act(np.zeros(3), 0.0, n, grip)

    def set_gripper(self, close, n=8):
        g = self.grip_close if close else -self.grip_close
        self.act(np.zeros(3), 0.0, n, grip=g)
        return self.observe()

    # ---------- closed-loop motion ----------
    def move_to(self, target, yaw=None, tol=0.004, max_steps=60, chunk=2, vmax=0.025, gain=0.8,
                yaw_tol=0.04, stop_fn=None, label=''):
        target = np.asarray(target, float)
        if self.obs is None or self.obs.state is None:
            self.observe()
        used = 0
        best = None; stall = 0
        while used < max_steps:
            p = self.pos
            if p is None:
                self.log('move_to: no state; abort')
                return False
            err = target - p
            dist = np.linalg.norm(err)
            yerr = 0.0
            if yaw is not None and self.yaw_ok:
                yerr = wrap(yaw - self.yaw)
            if dist < tol and abs(yerr) < yaw_tol:
                return True
            if stop_fn is not None and stop_fn(self):
                return True
            step_vec = err * gain / chunk
            sn = np.linalg.norm(step_vec)
            if sn > vmax:
                step_vec = step_vec * vmax / sn
            dy = float(np.clip(yerr * gain / chunk, -0.12, 0.12))
            n = chunk if dist > 0.02 or abs(yerr) > 0.1 else 1
            self.act(step_vec, dy, n)
            used += n
            self.observe()
            if best is None or dist < best - 0.001:
                best = dist; stall = 0
            else:
                stall += n
            if stall >= 12:
                self.log('move_to %s stalled at dist %.4f err %s' % (label, dist, np.round(err, 3).tolist()))
                return False
            if self.ended:
                raise EpisodeEnded('ended')
        self.log('move_to %s: max steps; err %s yerr %.3f' % (label, np.round(target - self.pos, 4).tolist(), yerr))
        return False

    # ---------- calibration ----------
    def calibrate_axes(self):
        """Probe each translation axis with a small move and fix sign conventions."""
        o = self.observe()
        p0 = self.pos
        if p0 is None:
            self.log('calibrate: no state available')
            return
        if np.linalg.norm(p0 - INIT_POS) > 0.01:
            # all 25 demos start from the identical pose: treat a difference as a constant frame offset
            self.log('initial pos %s differs from demo init %s' % (np.round(p0, 4).tolist(), INIT_POS.tolist()))
            if np.linalg.norm(p0 - INIT_POS) < 1.5:
                self.pos_offset = p0 - INIT_POS
                self.log('assuming frame offset %s' % np.round(self.pos_offset, 4).tolist())
        probes = [np.array([-1, 0, 0.0]), np.array([0, 1.0, 0]), np.array([0, 0, -1.0])]
        for ax, d in enumerate(probes):
            pa = self.pos
            self.act(d * 0.012, 0.0, 2)
            self.observe()
            pb = self.pos
            mv = (pb - pa)[ax] * d[ax]
            self.log('axis %d probe moved %.4f (full vec %s)' % (ax, mv, np.round(pb - pa, 4).tolist()))
            if mv < -0.003:
                self.sign[ax] *= -1
                self.log('axis %d sign flipped' % ax)
        self.log('axis signs %s' % self.sign.tolist())

    def check_yaw_sign(self, dyaw_total=0.25):
        y0 = self.yaw
        if y0 is None:
            self.yaw_ok = False
            return
        self.act(np.zeros(3), dyaw_total / 2, 2)
        self.observe()
        y1 = self.yaw
        d = wrap(y1 - y0)
        self.log('yaw probe: commanded %.3f measured %.3f' % (dyaw_total, d))
        if d < -0.05:
            self.yaw_sign *= -1
            self.log('yaw sign flipped')
        elif abs(d) < 0.03:
            self.log('yaw did not respond; disabling yaw control')
            self.yaw_ok = False
        # rotate back
        if self.yaw_ok:
            for _ in range(6):
                e = wrap(y0 - self.yaw)
                if abs(e) < 0.03:
                    break
                self.act(np.zeros(3), float(np.clip(e * 0.8 / 2, -0.12, 0.12)), 2)
                self.observe()

    def check_gripper(self, close_steps=8):
        f0 = self.fingers
        self.act(np.zeros(3), 0.0, close_steps, grip=self.grip_close)
        self.observe()
        f1 = self.fingers
        self.log('gripper close probe: fingers %s -> %s' % (f0, f1))
        if f0 is not None and f1 is not None:
            if f1 > f0 + 0.005 or (f1 > 0.03 and f0 > 0.03):
                # did not close: flip
                self.grip_close *= -1
                self.log('gripper convention flipped; closing again')
                self.act(np.zeros(3), 0.0, close_steps, grip=self.grip_close)
                self.observe()
                self.log('fingers now %s' % self.fingers)


def _short(meta, n=1500):
    def strip(o):
        if isinstance(o, dict):
            return {k: strip(v) for k, v in o.items()}
        if isinstance(o, list):
            if len(o) > 20:
                return '<list %d>' % len(o)
            return [strip(v) for v in o]
        if isinstance(o, str) and len(o) > 200:
            return o[:80] + '...<%d>' % len(o)
        return o
    try:
        return json.dumps(strip(meta))[:n]
    except Exception:
        return str(meta)[:n]

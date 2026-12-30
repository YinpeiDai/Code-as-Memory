import json, time
import numpy as np

def rotvec_to_R(r):
    r = np.asarray(r, float); th = np.linalg.norm(r)
    if th < 1e-9: return np.eye(3)
    k = r / th; Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx

def R_to_rotvec(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1); th = np.arccos(c)
    if th < 1e-7: return np.zeros(3)
    if th > np.pi - 1e-4:
        # near pi: axis from diagonal
        ax = np.sqrt(np.maximum((np.diag(R) + 1) / 2, 0))
        i = np.argmax(ax); a = ax.copy()
        for j in range(3):
            if j != i: a[j] = R[i, j] / (2 * ax[i])
        return a / np.linalg.norm(a) * th
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(th))
    return w * th

def Rx(a):
    c, s = np.cos(a), np.sin(a); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
def Rz(a):
    c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

R_DOWN = Rx(np.pi)              # gripper pointing down (initial orientation family)
R_FWD_Y = Rx(-np.pi / 2)        # gripper pointing +y, fingers closing vertically


class EpisodeEnded(Exception):
    pass


class Robot:
    def __init__(self, ctx, log=print):
        self.ctx = ctx; self.log = log or (lambda *x: None)
        self.state = None; self.remaining = None; self.ended = False
        self.last = None; self.nsteps = 0; self.grip = -1.0
        self.t0 = time.time()

    def _update(self, result):
        meta = json.loads(result['content'][0]['text'])
        self.last = result; self.meta = meta
        if 'state' in meta and meta['state'] is not None:
            self.state = np.array(meta['state'], float)
        lim = meta.get('episode_limits') or {}
        if 'remaining_episode_steps' in lim: self.remaining = lim['remaining_episode_steps']
        if meta.get('episode_ended'): self.ended = True
        tr = meta.get('transition') or {}
        for s in tr.get('steps', []):
            if s.get('motion_error'): self.log('motion_error', s.get('motion_error'))
        if meta.get('task_complete'): self.log('TASK COMPLETE flag')
        return meta

    def observe(self):
        return self._update(self.ctx.call('arena_observe'))

    Z_CEIL = 0.79   # above ~0.83 at x .13-.2 the arm reaches full extension and gets stuck in a bad posture
    ORI_PRIORITY_RAD = 0.25
    ori_priority_steps = 0
    WALL_BUDGET_S = 4100.0   # episode wall limit is 4500 s incl. startup

    def step(self, rows):
        if self.ended: raise EpisodeEnded()
        if time.time() - self.t0 > self.WALL_BUDGET_S:
            self.log('wall budget exhausted'); self.ended = True; raise EpisodeEnded()
        rows = [[float(np.clip(v, -1, 1)) for v in r] for r in rows]
        if self.remaining is not None:
            rows = rows[:max(0, self.remaining)]
            if not rows: self.ended = True; raise EpisodeEnded()
        meta = self._update(self.ctx.call('arena_step', actions=rows))
        self.nsteps += len(rows)
        if self.ended: raise EpisodeEnded()
        return meta

    @property
    def pos(self): return self.state[:3].copy()
    @property
    def R(self): return rotvec_to_R(self.state[3:6])
    @property
    def fingers(self): return self.state[6] - self.state[7]

    def servo(self, pos, R=None, grip=None, tol=0.004, rtol=0.05, max_steps=200, chunk=5,
              vmax=1.0, kp=1.0, kr=1.0, ki=2.0, kri=0.2, stall_chunks=None, stall_eps=0.0015):
        """Closed-loop move to pos (and orientation R) with PI control and stall exit.
        Returns final position error."""
        if grip is not None: self.grip = grip
        pos = np.asarray(pos, float).copy()
        pos[2] = min(pos[2], self.Z_CEIL)      # reach envelope (full extension -> stuck arm)
        used = 0; I = np.zeros(3); Ir = np.zeros(3); hist = []
        self.last_servo_stalled = False
        while used < max_steps:
            e = pos - self.pos
            er = R_to_rotvec(R @ self.R.T) if R is not None else np.zeros(3)
            en = float(np.linalg.norm(e)); ern = float(np.linalg.norm(er))
            if en < tol and ern < rtol: break
            hist.append(en + 0.05 * ern)
            if stall_chunks and len(hist) > stall_chunks and hist[-1 - stall_chunks] - hist[-1] < stall_eps:
                self.last_servo_stalled = True
                break
            n = int(min(chunk, max_steps - used))
            if en < 0.03 and ern < 0.2: n = min(n, 3)
            # integral only near the goal (no wind-up during large moves)
            I = I + e * n if en < 0.015 else np.zeros(3)
            Ir = Ir + er * n if ern < 0.1 else np.zeros(3)
            a = kp * e / 0.05 / max(n, 1) * 2.0 + np.clip(ki * I, -0.3, 0.3)
            ar = kr * er / 0.5 / max(n, 1) * 2.0 + np.clip(kri * Ir, -0.3, 0.3)
            a = np.clip(a, -vmax, vmax); ar = np.clip(ar, -1, 1)
            if self.pos[2] > self.Z_CEIL - 0.015:
                a[2] = min(a[2], 0.0)
            # orientation priority: when the orientation lags during a translation (posture
            # drift precedes the stuck-arm incidents), slow the translation so it can recover
            if R is not None and ern > self.ORI_PRIORITY_RAD and en > 0.02:
                a = a * 0.4
                self.ori_priority_steps += n
            row = list(a) + list(ar) + [self.grip]
            self.step([row] * n); used += n
        return float(np.linalg.norm(pos - self.pos))

    fast_ratio = 0.25   # achieved per-step displacement / commanded delta in free motion (traces: .19-.28)

    def servo_fast(self, pos, R=None, grip=None, vmax=0.6, switch=0.03, frac=0.7, max_steps=200,
                   max_chunk=40, **finish):
        """Long move with few calls: straight-line open-loop chunks, each sized to cover `frac` of the
        remaining distance (ratio re-estimated every call); closed-loop servo() finishes from `switch`.
        Falls back to servo() as soon as a chunk makes poor progress or orientation lags."""
        if grip is not None: self.grip = grip
        pos = np.asarray(pos, float).copy()
        pos[2] = min(pos[2], self.Z_CEIL)
        used = 0
        while used < max_steps:
            p0 = self.pos
            e = pos - p0
            emax = float(np.max(np.abs(e)))
            er = R_to_rotvec(R @ self.R.T) if R is not None else np.zeros(3)
            if emax < switch or float(np.linalg.norm(er)) > self.ORI_PRIORITY_RAD:
                break
            a = e / emax * vmax                        # straight line, fastest axis at vmax
            n = int(np.clip(frac * emax / (self.fast_ratio * vmax * 0.05), 3, min(max_chunk, max_steps - used)))
            ar = np.clip(0.7 * er / (n * self.fast_ratio * 0.5), -0.4, 0.4)
            row = list(a) + list(ar) + [self.grip]
            self.step([row] * n); used += n
            prog = float(np.dot(self.pos - p0, e / np.linalg.norm(e)))
            expect = n * self.fast_ratio * 0.05 * float(np.linalg.norm(a))
            ratio = prog / max(n * 0.05 * float(np.linalg.norm(a)), 1e-9)
            self.fast_calls += 1
            if prog < 0.3 * expect:
                self.log('servo_fast poor progress %.3f/%.3f at %s' % (prog, expect, self.pos.round(3)))
                break
            self.fast_ratio = float(np.clip(0.5 * self.fast_ratio + 0.5 * ratio, 0.12, 0.4))
        finish.setdefault('max_steps', max(40, max_steps - used))
        return self.servo(pos, R, vmax=vmax, **finish)

    fast_calls = 0

    def hold(self, n, grip=None):
        if grip is not None: self.grip = grip
        self.step([[0, 0, 0, 0, 0, 0, self.grip]] * n)

    def gripper(self, close, n=12):
        self.hold(n, 1.0 if close else -1.0)

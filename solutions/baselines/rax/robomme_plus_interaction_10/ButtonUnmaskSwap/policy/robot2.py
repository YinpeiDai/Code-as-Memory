"""Robot runner: stepping, pose, motion primitives; feeds a per-step callback (tracking)."""
import math, os, time, json
import numpy as np
from io2 import Obs

OUT = '/workspace/output'


def aa_to_R(v):
    v = np.asarray(v, float); th = np.linalg.norm(v)
    if th < 1e-9:
        return np.eye(3)
    k = v / th; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class Log:
    def __init__(self, path=os.path.join(OUT, 'controller_log.txt')):
        os.makedirs(OUT, exist_ok=True)
        self.f = open(path, 'a'); self.t0 = time.time()

    def __call__(self, *a):
        s = f'[{time.time()-self.t0:7.1f}] ' + ' '.join(str(x) for x in a)
        print(s, flush=True)
        try:
            self.f.write(s + '\n'); self.f.flush()
        except Exception:
            pass


class Robot:
    def __init__(self, ctx, log):
        self.ctx, self.log = ctx, log
        self.o = None
        self.on_obs = None
        self.ended = False
        self.grip = -1.0
        self.ncalls = 0

    def observe(self):
        self.o = Obs(self.ctx.call('plus_observe'))
        self._post()
        return self.o

    def _post(self):
        if self.o.ended:
            self.ended = True
        if self.on_obs:
            try:
                self.on_obs(self.o)
            except Exception as e:
                self.log('on_obs error', repr(e))

    def step(self, rows):
        if self.ended:
            return self.o
        if os.path.exists(os.path.join(OUT, 'STOP')):
            raise RuntimeError('STOP file')
        rows = [[float(max(-1, min(1, x))) for x in r] for r in rows]
        self.o = Obs(self.ctx.call('plus_step', actions=rows))
        self.ncalls += 1
        if self.o.motion_errors:
            self.log('motion_error', self.o.motion_errors[:2])
        self._post()
        return self.o

    @property
    def t(self):
        return self.o.step_id

    def pos(self):
        return np.array(self.o.state[:3])

    def yaw(self):
        R = aa_to_R(self.o.state[3:6])
        return math.atan2(R[1, 0], R[0, 0])

    def fingers(self):
        return float(sum(self.o.state[6:8]))

    def row_toward(self, target, yaw_t=None, vmax=0.02, rmax=0.08):
        d = np.asarray(target, float) - self.pos()
        n = np.linalg.norm(d)
        if n > vmax:
            d = d * vmax / n
        row = [d[0] / 0.05, d[1] / 0.05, d[2] / 0.05, 0.0, 0.0, 0.0, self.grip]
        if yaw_t is not None:
            e = wrap(yaw_t - self.yaw())
            row[5] = max(-rmax, min(rmax, e)) / 0.5
        return row

    def move_to(self, target, yaw_t=None, vmax=0.02, tol=0.004, ytol=0.03, max_steps=150, stall=None, per_call=1):
        """Closed-loop move. stall: (n, eps) stop if progress < eps over n steps. Returns True if reached."""
        target = np.asarray(target, float)
        hist = []
        for k in range(max_steps):
            if self.ended:
                return False
            err = np.linalg.norm(target - self.pos())
            yerr = abs(wrap(yaw_t - self.yaw())) if yaw_t is not None else 0
            if err < tol and yerr < ytol:
                return True
            hist.append(err)
            if stall and len(hist) > stall[0] and hist[-stall[0] - 1] - err < stall[1]:
                self.log('move stall', np.round(self.pos(), 4).tolist(), 'err', round(err, 4))
                return False
            rows = []
            for _ in range(per_call):
                rows.append(self.row_toward(target, yaw_t, vmax))
            self.step(rows)
        self.log('move timeout', np.round(self.pos(), 4).tolist(), 'target', np.round(target, 4).tolist())
        return False

    def hold(self, n, per_call=1):
        while n > 0 and not self.ended:
            k = min(n, per_call)
            self.step([[0, 0, 0, 0, 0, 0, self.grip]] * k)
            n -= k

    def set_grip(self, g, n=8):
        self.grip = g
        self.hold(n)

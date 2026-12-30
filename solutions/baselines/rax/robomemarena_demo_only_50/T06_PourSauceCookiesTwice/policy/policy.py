"""Phase machine reproducing the (reverse-engineered) demonstration policy.

Pure function of the measured state; no I/O. step(p, rv, fingers) -> 7-D action row.
Position action unit = 0.05 m, rotation action unit = 0.5 rad, per-axis clip.
"""
import numpy as np
from geom import rot_error

Q_DOWN = np.array([1.0, 0.0, 0.0, 0.0])                  # rotvec (pi, 0, 0)
Q_POUR = np.array([0.9238795, 0.0, 0.3826834, 0.0])      # 45 deg tilt, rotvec (2.902, 0, 1.202)

A1_Z = 0.6682
A1_DY = 0.02
A1_EXIT = 0.02
DESC_Z = 0.4583
DESC_EXIT_Z = 0.4700
LIFT_Z = 0.8182
LIFT_EXIT = 0.02
MOVE_EXIT = 0.03
ROT_STEPS = 30
HOLD1 = 30
CLOSE_STEPS = 30
HOLD_FINAL = 45
HOME = np.array([-0.058, 0.0, 0.6682])   # start pose (perception validated with the arm here)


def _clip(x, lim):
    return np.clip(np.asarray(x, float), -lim, lim)


class Policy:
    def __init__(self, bottle_xy, pour_xy, move_z=0.7333, drainer_xyz=None, log=None):
        self.B = np.array(bottle_xy, float)
        self.T2 = np.array([pour_xy[0], pour_xy[1], move_z], float)
        self.drainer = None if drainer_xyz is None else np.array(drainer_xyz, float)
        self.log = log or (lambda *a: None)
        # Plan: list of (name, kind)
        self.plan = ['A1', 'DESC', 'CLOSE', 'LIFT', 'MOVE', 'POUR', 'HOLD', 'UNPOUR', 'MOVE',
                     'POUR', 'HOLDF',
                     # fallbacks if the episode did not end after the second pour
                     'UNPOUR', 'MOVE', 'POUR', 'HOLDF',
                     'UNPOUR', 'DRAIN_UP', 'DRAIN_OVER', 'DRAIN_DOWN', 'OPEN', 'RETREAT', 'IDLE']
        self.i = 0
        self.k = 0               # steps spent in the current phase
        self.lift_xy = None
        self.hist = []
        self.done = False

    @property
    def phase(self):
        return self.plan[self.i] if self.i < len(self.plan) else 'IDLE'

    def restart_grasp(self, bottle_xy):
        """Grasp missed: open, rise, approach the (re-perceived) bottle again."""
        self.B = np.array(bottle_xy, float)
        rest = self.plan[self.plan.index('LIFT', self.i):] if 'LIFT' in self.plan[self.i:] else self.plan[self.i:]
        self.plan = self.plan[:self.i] + ['REOPEN', 'HOME', 'PERCEIVE', 'A1', 'DESC', 'CLOSE'] + rest
        self.k = 0
        self.hist = []
        self.lift_xy = None
        self.log('restart_grasp at plan index %d, B=%s' % (self.i, np.round(self.B, 4).tolist()))

    def set_bottle(self, bottle_xy):
        """Called by the controller while in PERCEIVE; advances to the approach."""
        if bottle_xy is not None:
            self.B = np.array(bottle_xy, float)
        if self.phase == 'PERCEIVE':
            self._advance(np.zeros(3))

    def _advance(self, p):
        self.log('phase %s -> %s after %d steps at p=%s' % (
            self.phase, self.plan[self.i + 1] if self.i + 1 < len(self.plan) else 'END', self.k,
            np.round(p, 4).tolist()))
        self.i += 1
        self.k = 0
        self.hist = []

    def _exit(self, p, rv, fingers):
        ph = self.phase
        k = self.k
        if ph == 'A1':
            err = np.array([self.B[0], self.B[1] + A1_DY]) - p[:2]
            return np.linalg.norm(err) < A1_EXIT or k >= 60
        if ph == 'DESC':
            if k < 3:
                return False
            xy_err = np.linalg.norm(self.B - p[:2])
            if xy_err < 0.012 and p[2] <= DESC_EXIT_Z:
                return True
            # demo stops when the descent has slowed to ~0.25 mm/step near the bottom
            if (xy_err < 0.012 and len(self.hist) >= 5 and p[2] < 0.478
                    and (self.hist[-5][2] - p[2]) < 0.00105):
                return True
            return k >= 150
        if ph == 'CLOSE':
            return k >= CLOSE_STEPS
        if ph == 'LIFT':
            return (LIFT_Z - p[2]) < LIFT_EXIT or k >= 80
        if ph == 'MOVE':
            return np.linalg.norm(self.T2 - p) < MOVE_EXIT or k >= 120
        if ph in ('POUR', 'UNPOUR'):
            return k >= ROT_STEPS
        if ph == 'HOLD':
            return k >= HOLD1
        if ph == 'HOLDF':
            return k >= HOLD_FINAL
        if ph == 'DRAIN_UP':
            return p[2] > 0.80 or k >= 60
        if ph == 'DRAIN_OVER':
            return self.drainer is None or np.linalg.norm(self.drainer[:2] - p[:2]) < 0.02 or k >= 150
        if ph == 'DRAIN_DOWN':
            return self.drainer is None or p[2] < self.drainer[2] + 0.01 or k >= 80
        if ph == 'OPEN':
            return k >= 20
        if ph == 'HOME':
            return np.linalg.norm(HOME - p) < 0.02 or k >= 80
        if ph == 'PERCEIVE':
            return k >= 40   # controller normally advances this via set_bottle()
        if ph == 'REOPEN':
            return (k >= 12 and p[2] > A1_Z - 0.02) or k >= 60
        if ph == 'RETREAT':
            return k >= 30
        return False

    def step(self, p, rv, fingers=None):
        p = np.asarray(p, float)
        rv = np.asarray(rv, float)
        guard = 0
        while self.i < len(self.plan) and self._exit(p, rv, fingers) and guard < 5:
            self._advance(p)
            guard += 1
        ph = self.phase
        if ph == 'LIFT' and self.lift_xy is None:
            self.lift_xy = p[:2].copy()
        self.hist.append(p.copy())
        self.k += 1
        a = np.zeros(7)
        if ph == 'A1':
            tgt = np.array([self.B[0], self.B[1] + A1_DY, A1_Z])
            a[:3] = _clip(6.0 * (tgt - p), 1.0)
            a[3:6] = _clip(4.0 * rot_error(Q_DOWN, rv), 0.8)
            a[6] = -1.0
        elif ph == 'DESC':
            tgt = np.array([self.B[0], self.B[1], DESC_Z])
            a[:3] = _clip(2.5 * (tgt - p), 1.0)
            a[3:6] = _clip(4.0 * rot_error(Q_DOWN, rv), 0.8)
            a[6] = -1.0
        elif ph == 'CLOSE':
            a[6] = 1.0
        elif ph == 'LIFT':
            tgt = np.array([self.lift_xy[0], self.lift_xy[1], LIFT_Z])
            a[:3] = _clip(5.0 * (tgt - p), 1.0)
            a[6] = 1.0
        elif ph == 'MOVE':
            a[:3] = _clip(6.0 * (self.T2 - p), 1.0)
            a[6] = 1.0
        elif ph == 'POUR':
            a[3:6] = _clip(2.0 * rot_error(Q_POUR, rv), 0.8)
            a[6] = 1.0
        elif ph == 'UNPOUR':
            a[3:6] = _clip(2.0 * rot_error(Q_DOWN, rv), 0.8)
            a[6] = 1.0
        elif ph in ('HOLD', 'HOLDF'):
            a[6] = 1.0
        elif ph == 'DRAIN_UP':
            a[:3] = _clip(5.0 * (np.array([p[0], p[1], 0.83]) - p), 1.0)
            a[3:6] = _clip(2.0 * rot_error(Q_DOWN, rv), 0.8)
            a[6] = 1.0
        elif ph == 'DRAIN_OVER':
            if self.drainer is not None:
                tgt = np.array([self.drainer[0], self.drainer[1], 0.83])
                a[:3] = _clip(6.0 * (tgt - p), 1.0)
            a[3:6] = _clip(2.0 * rot_error(Q_DOWN, rv), 0.8)
            a[6] = 1.0
        elif ph == 'DRAIN_DOWN':
            if self.drainer is not None:
                tgt = np.array([self.drainer[0], self.drainer[1], self.drainer[2]])
                a[:3] = _clip(3.0 * (tgt - p), 1.0)
            a[6] = 1.0
        elif ph == 'OPEN':
            a[6] = -1.0
        elif ph == 'HOME':
            a[:3] = _clip(6.0 * (HOME - p), 1.0)
            a[3:6] = _clip(4.0 * rot_error(Q_DOWN, rv), 0.8)
            a[6] = -1.0
        elif ph == 'PERCEIVE':
            a[6] = -1.0
        elif ph == 'REOPEN':
            a[:3] = _clip(5.0 * (np.array([p[0], p[1], A1_Z]) - p), 1.0)
            a[6] = -1.0
        elif ph == 'RETREAT':
            a[2] = 0.5
            a[6] = -1.0
        else:  # IDLE
            a[6] = -1.0 if self.i >= len(self.plan) - 3 else 1.0
            self.done = True
        return a

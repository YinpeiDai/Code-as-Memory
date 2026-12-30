"""Expert-equivalent phase machine for T08 ChocolateFrypanPourSauceTwice.

Pure decision logic: Policy.act(pos, rotvec, fingers) -> 7-D action row.
Reverse-engineered from the 50 expert demonstrations (P-control on TCP pose,
distance-threshold or fixed-duration phase transitions).
"""
import numpy as np
from scipy.spatial.transform import Rotation as Rot

CHOC = np.array([-0.125, -0.17502, 0.42825])
BOT = np.array([0.07524, -0.19497, 0.45238])
PAN_Z = 0.44317
PAN_DEFAULT = np.array([0.00035, 0.1153])

R_DOWN = Rot.from_rotvec([np.pi, 0.0, 0.0])
R_POUR = Rot.from_rotvec([0.0, -np.pi / 4, 0.0]) * R_DOWN


def _clip(x, lim):
    return np.clip(x, -lim, lim)


class Phase:
    def __init__(self, name, kind, target=None, K=0.0, thr=0.02, rotK=0.0, rot_target=None,
                 grip=-1.0, max_steps=None, steps=None, rel_lift=None):
        self.name, self.kind, self.target, self.K, self.thr = name, kind, target, K, thr
        self.rotK, self.rot_target, self.grip = rotK, rot_target, grip
        self.max_steps, self.steps, self.rel_lift = max_steps, steps, rel_lift


def build_phases(pan_xy, final_hold=60, extra=True):
    px, py = float(pan_xy[0]), float(pan_xy[1])
    above_choc = CHOC + [0, 0, 0.24]
    lift1 = CHOC + [0, 0, 0.39]
    above_pan = np.array([px, py, PAN_Z + 0.43])
    lower_pan = np.array([px, py, PAN_Z + 0.18])
    above_bot = BOT + [0, 0.02, 0.21]
    lift3 = BOT + [0, 0.02, 0.36]
    pour = np.array([px, py, PAN_Z + 0.28])
    P = [
        Phase('approach_choc', 'move', above_choc, K=6, thr=0.02, rotK=4, rot_target=R_DOWN, grip=-1, max_steps=300),
        Phase('descend_choc', 'move', CHOC, K=2.5, thr=0.005, rotK=4, rot_target=R_DOWN, grip=-1, max_steps=100),
        Phase('close_choc', 'wait', grip=1, steps=30),
        Phase('lift_choc', 'move', lift1, K=5, thr=0.02, grip=1, max_steps=200),
        Phase('transfer_pan', 'move', above_pan, K=5, thr=0.03, rotK=4, rot_target=R_DOWN, grip=1, max_steps=200),
        Phase('lower_pan', 'move', lower_pan, K=3.5, thr=0.02, rotK=4, rot_target=R_DOWN, grip=1, max_steps=200),
        Phase('release_choc', 'wait', grip=-1, steps=25),
        Phase('lift_after_release', 'move', None, K=5, thr=0.02, grip=-1, max_steps=200, rel_lift=0.2),
        Phase('approach_bot', 'move', above_bot, K=6, thr=0.02, rotK=4, rot_target=R_DOWN, grip=-1, max_steps=300),
        Phase('descend_bot', 'move', BOT, K=2.5, thr=0.005, rotK=4, rot_target=R_DOWN, grip=-1, max_steps=100),
        Phase('close_bot', 'wait', grip=1, steps=30),
        Phase('lift_bot', 'move', lift3, K=5, thr=0.02, grip=1, max_steps=200),
        Phase('to_pour1', 'move', pour, K=6, thr=0.03, grip=1, max_steps=200),
        Phase('tilt1', 'rot', rot_target=R_POUR, rotK=2, grip=1, steps=30),
        Phase('hold1', 'wait', grip=1, steps=30),
        Phase('untilt1', 'rot', rot_target=R_DOWN, rotK=2, grip=1, steps=30),
        Phase('to_pour2', 'move', pour, K=6, thr=0.03, grip=1, max_steps=200),
        Phase('tilt2', 'rot', rot_target=R_POUR, rotK=2, grip=1, steps=30),
        Phase('hold2', 'wait', grip=1, steps=final_hold),
    ]
    if extra:
        # Only reached if the episode has not ended (task not yet registered):
        # a third pour, then park the bottle back upright over the pan.
        P += [
            Phase('untilt2', 'rot', rot_target=R_DOWN, rotK=2, grip=1, steps=30),
            Phase('to_pour3', 'move', pour, K=6, thr=0.03, grip=1, max_steps=200),
            Phase('tilt3', 'rot', rot_target=R_POUR, rotK=2, grip=1, steps=30),
            Phase('hold3', 'wait', grip=1, steps=60),
            Phase('untilt3', 'rot', rot_target=R_DOWN, rotK=2, grip=1, steps=30),
        ]
    P.append(Phase('idle', 'wait', grip=1, steps=10 ** 9))
    return P


class Policy:
    def __init__(self, pan_xy=None, final_hold=60, extra=True, grasp_check=False):
        self.grasp_check = grasp_check
        self.retries = {'lift_choc': 1, 'lift_bot': 1}
        self.retry_to = {'lift_choc': 'approach_choc', 'lift_bot': 'approach_bot'}
        self.events = []
        self.pan_xy = np.array(PAN_DEFAULT if pan_xy is None else pan_xy, float)
        self.phases = build_phases(self.pan_xy, final_hold, extra)
        self.i = 0
        self.k = 0          # steps executed in current phase
        self.start_pos = None
        self.log = []

    @property
    def phase(self):
        return self.phases[self.i]

    def _target(self, ph, pos):
        if ph.rel_lift is not None:
            return self.start_pos + np.array([0, 0, ph.rel_lift])
        return ph.target

    def _advance(self, pos, fingers=None):
        self.log.append((self.phase.name, self.k))
        name = self.phase.name
        if (self.grasp_check and fingers is not None and name in self.retries
                and abs(fingers[0] - fingers[1]) < 0.012 and self.retries[name] > 0):
            # gripper closed on nothing: re-open and redo the approach once
            self.retries[name] -= 1
            self.events.append(('regrasp', name, float(abs(fingers[0] - fingers[1]))))
            self.i = [p.name for p in self.phases].index(self.retry_to[name])
            self.k = 0
            self.start_pos = np.array(pos, float)
            return
        self.i = min(self.i + 1, len(self.phases) - 1)
        self.k = 0
        self.start_pos = np.array(pos, float)

    def act(self, pos, rotvec, fingers=None):
        pos = np.asarray(pos, float)
        R = Rot.from_rotvec(np.asarray(rotvec, float))
        if self.start_pos is None:
            self.start_pos = pos.copy()
        for _ in range(len(self.phases)):
            ph = self.phase
            if ph.kind == 'move':
                err = self._target(ph, pos) - pos
                if np.linalg.norm(err) < ph.thr or (ph.max_steps is not None and self.k >= ph.max_steps):
                    self._advance(pos, fingers); continue
            elif self.k >= ph.steps:
                self._advance(pos, fingers); continue
            break
        ph = self.phase
        a = np.zeros(7)
        a[6] = ph.grip
        if ph.kind == 'move':
            a[:3] = _clip(ph.K * (self._target(ph, pos) - pos), 1.0)
            if ph.rotK:
                a[3:6] = _clip(ph.rotK * (ph.rot_target * R.inv()).as_rotvec(), 0.8)
        elif ph.kind == 'rot':
            a[3:6] = _clip(ph.rotK * (ph.rot_target * R.inv()).as_rotvec(), 0.8)
        self.k += 1
        return a

"""T10_PourWineMugTwice controller.

Tracks the expert reference trajectory (demo episode_0 tcp poses, feedforward actions)
with per-step pose feedback. The reference is shifted by the perceived bottle offset
during approach/grasp/lift and by the perceived mug offset during transport/pour.
"""
import json, os, sys, time, traceback
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import perception  # noqa: E402

OUT = '/workspace/output'
POS_SCALE, ROT_SCALE = 0.05, 0.5
KP, KR = 1.0, 1.0
MAX_OFF = 0.03          # clip perceived offsets (m)
T_GRASP_CLOSE = 96      # reference step where gripper closes
T_LIFT_START = 114
T_TRANSPORT = (145, 168)  # ramp bottle-offset -> mug-offset


def log(*a):
    print('[ctrl %.1f]' % time.time(), *a, flush=True)


# ---------- rotation helpers (numpy only) ----------
def rotvec_to_R(w):
    w = np.asarray(w, float)
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def R_to_rotvec(R):
    c = (np.trace(R) - 1) / 2
    c = min(1.0, max(-1.0, c))
    th = np.arccos(c)
    if th < 1e-9:
        return np.zeros(3)
    if th > np.pi - 1e-4:
        # near pi: use the diagonal
        A = (R + np.eye(3)) / 2
        k = np.sqrt(np.maximum(np.diag(A), 0))
        i = int(np.argmax(k))
        k[(i + 1) % 3] = np.copysign(k[(i + 1) % 3], A[i, (i + 1) % 3])
        k[(i + 2) % 3] = np.copysign(k[(i + 2) % 3], A[i, (i + 2) % 3])
        k /= np.linalg.norm(k)
        return k * th
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(th))
    return w * th


# ---------- robot I/O ----------
class Robot:
    def __init__(self, ctx):
        self.ctx = ctx
        self.state = None
        self.ended = False
        self.step_id = 0
        self.remaining = None

    def _meta(self, reply):
        return json.loads(reply['content'][0]['text'])

    def observe(self):
        r = self.ctx.call('arena_observe')
        m = self._meta(r)
        self._update(m)
        return r, m

    def _update(self, m):
        if m.get('state') is not None:
            self.state = np.asarray(m['state'], float)
        self.ended = bool(m.get('episode_ended', False)) or bool(m.get('task_complete', False))
        self.step_id = m.get('step_id', self.step_id)
        lim = m.get('episode_limits') or {}
        self.remaining = lim.get('remaining_episode_steps', self.remaining)

    def step(self, rows):
        rows = [[float(np.clip(x, -1, 1)) for x in r] for r in rows]
        r = self.ctx.call('arena_step', actions=rows)
        m = self._meta(r)
        self._update(m)
        return m

    def pose(self):
        return self.state[:3].copy(), rotvec_to_R(self.state[3:6])

    def finger_gap(self):
        return float(self.state[6] - self.state[7])


# ---------- controller ----------
class Tracker:
    def __init__(self, robot, ref):
        self.robot = robot
        self.A = ref['action']
        self.P = ref['tcp'][:, :3]
        self.R = [rotvec_to_R(w) for w in ref['tcp'][:, 3:6]]
        self.N = len(self.A)

    def action_for(self, t, offset, grip=None):
        p, R = self.robot.pose()
        pref = self.P[t] + np.r_[offset, 0.0]
        a = self.A[t].copy()
        a[:3] = a[:3] + KP * (pref - p) / POS_SCALE
        e = R_to_rotvec(self.R[t] @ R.T)
        a[3:6] = a[3:6] + KR * e / ROT_SCALE
        if grip is not None:
            a[6] = grip
        return np.clip(a, -1, 1), np.linalg.norm(pref - p), np.linalg.norm(e)

    def run(self, t0, t1, offset_fn, grip=None, tag=''):
        maxerr = 0.0
        for t in range(t0, t1):
            if self.robot.ended:
                return t
            a, ep, er = self.action_for(t, offset_fn(t), grip)
            maxerr = max(maxerr, ep)
            self.robot.step([a.tolist()])
            if t % 20 == 0:
                log(tag, 't', t, 'pos err %.4f rot err %.3f' % (ep, er), 'gap %.4f' % self.robot.finger_gap())
        log(tag, 'segment', t0, t1, 'max pos err %.4f' % maxerr)
        return t1


def hold(robot, n, grip):
    for _ in range(n):
        if robot.ended:
            return
        robot.step([[0, 0, 0, 0, 0, 0, grip]])


def localize(robot, ref):
    try:
        r, _ = robot.observe()
        loc = perception.locate(r)
        db = np.clip(np.asarray(loc['bottle']) - ref['bottle0'], -MAX_OFF, MAX_OFF)
        dm = np.clip(np.asarray(loc['mug']) - ref['mug0'], -MAX_OFF, MAX_OFF)
        log('localize', json.dumps(loc), 'db', np.round(db, 4).tolist(), 'dm', np.round(dm, 4).tolist())
        return db, dm, loc
    except Exception as ex:  # perception failure -> nominal replay
        log('localize failed', repr(ex))
        return np.zeros(2), np.zeros(2), None


def goto(robot, p_t, R_t, grip, n, tol=0.004):
    """Pure feedback move to a pose (no feedforward)."""
    for _ in range(n):
        if robot.ended:
            return
        p, R = robot.pose()
        e = R_to_rotvec(R_t @ R.T)
        dp = p_t - p
        if np.linalg.norm(dp) < tol and np.linalg.norm(e) < 0.03:
            return
        a = np.r_[KP * dp / POS_SCALE, KR * e / ROT_SCALE, grip]
        robot.step([np.clip(a, -1, 1).tolist()])


def bottle_ok(loc):
    return loc is not None and 0.54 < loc['bottle_ztop'] < 0.60 and loc['mug_ztop'] < 0.56


def main(ctx):
    os.makedirs(OUT, exist_ok=True)
    ref = dict(np.load(os.path.join(HERE, 'reference.npz')))
    robot = Robot(ctx)
    robot.observe()
    log('start state', np.round(robot.state, 4).tolist(), 'remaining', robot.remaining)
    db, dm, loc = localize(robot, ref)
    tr = Tracker(robot, ref)
    home_p, home_R = tr.P[0].copy(), tr.R[0].copy()
    off = {'db': db, 'dm': dm}

    def off_fn(t):
        db, dm = off['db'], off['dm']
        if t < 25:
            return db * (t / 25.0)
        if t < T_TRANSPORT[0]:
            return db
        if t < T_TRANSPORT[1]:
            s = (t - T_TRANSPORT[0]) / float(T_TRANSPORT[1] - T_TRANSPORT[0])
            return (1 - s) * db + s * dm
        return dm

    try:
        grasped = False
        for attempt in range(3):
            tr.run(0, T_LIFT_START, off_fn, tag='approach+grasp#%d' % attempt)
            gap = robot.finger_gap()
            log('grasp gap', gap)
            if gap > 0.01 or robot.ended:
                grasped = True
                break
            # missed: open, rise straight up, go home, relocalize, retry only if bottle still upright
            log('grasp missed; recovering')
            hold(robot, 12, -1.0)
            p, R = robot.pose()
            goto(robot, p + np.r_[0, 0, 0.15], R, -1.0, 60)
            goto(robot, home_p, home_R, -1.0, 120)
            hold(robot, 10, -1.0)
            db2, dm2, loc2 = localize(robot, ref)
            if not bottle_ok(loc2):
                log('bottle not upright/visible after miss; giving up', loc2)
                break
            off['db'], off['dm'] = db2, dm2
        if grasped:
            tr.run(T_LIFT_START, T_TRANSPORT[0], off_fn, tag='lift')
            log('after lift gap', robot.finger_gap())
            tr.run(T_TRANSPORT[0], tr.N, off_fn, tag='transport+pour')
            # if not ended yet, hold a bit, then repeat the last pour cycle once
            hold(robot, 15, 1.0)
            if not robot.ended and robot.finger_gap() > 0.01:
                log('not complete after reference; repeating pour cycle')
                tr.run(230, tr.N, lambda _t: off['dm'], tag='extra pour')
                hold(robot, 20, 1.0)
    except Exception:
        log('controller exception', traceback.format_exc())
    log('done ended', robot.ended, 'step', robot.step_id, 'remaining', robot.remaining)

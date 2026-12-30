"""T23 cream -> microwave, popcorn -> microwave.
Track the nearest expert demo, shifted per segment by perceived object offsets."""
import json, os, sys, time, traceback
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from perception import decode_obs, perceive, backproject, object_features, extrinsic_from_pose  # noqa

OUT = '/workspace/output'
LOG = None


def log(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    try:
        LOG.write(s + '\n'); LOG.flush()
    except Exception:
        pass


# ---------------- rotation helpers ----------------
def rotvec_to_R(r):
    r = np.asarray(r, float); th = np.linalg.norm(r)
    if th < 1e-12:
        return np.eye(3)
    k = r / th; Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def R_to_rotvec(R):
    c = (np.trace(R) - 1) / 2; c = min(1.0, max(-1.0, c)); th = np.arccos(c)
    if th < 1e-9:
        return np.zeros(3)
    if th > np.pi - 1e-4:
        # near pi: use eigen decomposition
        w, v = np.linalg.eigh((R + R.T) / 2)
        k = v[:, np.argmax(w)]
        return k * th
    return th / (2 * np.sin(th)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


# ---------------- robot I/O ----------------
class Robot:
    def __init__(self, ctx):
        self.ctx = ctx; self.meta = None; self.imgs = None; self.ended = False; self.nsteps = 0

    def observe(self):
        r = self.ctx.call('arena_observe')
        self.meta, self.imgs = decode_obs(r)
        self.ended = bool(self.meta.get('episode_ended', False))
        return self.meta

    def step(self, rows):
        if self.ended or self.nsteps >= 2480:
            self.ended = True
            return self.meta
        rows = [[float(min(1.0, max(-1.0, v))) for v in row] for row in rows]
        r = self.ctx.call('arena_step', actions=rows)
        self.meta = json.loads(r['content'][0]['text']); self.imgs = None; self._raw = r
        self.nsteps += len(rows)
        self.ended = bool(self.meta.get('episode_ended', False))
        return self.meta

    def images(self):
        if self.imgs is None:
            self.meta, self.imgs = decode_obs(self._raw)
        return self.imgs

    @property
    def state(self):
        return np.array(self.meta['state'], float)


# ---------------- plan ----------------
def load_demos():
    D = np.load(os.path.join(HERE, 'demos.npz'))
    return D


def events(A):
    g = A[:, 6]
    return [i for i in range(1, len(g)) if np.sign(g[i]) != np.sign(g[i - 1])]


def offset_schedule(n, ev, off_mw, off_cr, off_pp):
    """Per-step 3D offset. ev = [handle close, door release, cream close, cream release, popcorn close]."""
    hc, dr, cc, cr, pc = ev[:5]
    key = [  # (step, offset) piecewise-linear knots
        (0, off_mw), (dr + 5, off_mw), (dr + 45, off_cr), (cc + 55, off_cr), (cc + 100, off_mw),
        (cr + 70, off_mw), (cr + 115, off_pp), (pc + 60, off_pp), (pc + 110, off_mw), (n + 1000, off_mw)]
    O = np.zeros((n, 3))
    for t in range(n):
        for (t0, o0), (t1, o1) in zip(key[:-1], key[1:]):
            if t0 <= t <= t1:
                w = (t - t0) / max(1, t1 - t0)
                O[t] = (1 - w) * np.asarray(o0) + w * np.asarray(o1)
                break
    return O


def choose_demo(D, f):
    F = D['feats']
    d2 = ((F - f[None]) ** 2).sum(1)
    # exclude an exact match (exploration layouts reuse demo seeds; held-out ones do not)
    d2 = np.where(d2 < 0.0005 ** 2, np.inf, d2)
    forced = os.environ.get('CPM_DEMO')
    if forced is not None:
        return int(forced), d2
    return int(np.argmin(d2)), d2


def track(robot, A, T, O, t0=0, t1=None, kpos=1.0, krot=1.0):
    t1 = len(A) if t1 is None else t1
    for t in range(t0, t1):
        if robot.ended:
            return t
        s = robot.state
        cur_p = s[:3]; cur_R = rotvec_to_R(s[3:6])
        tgt_p = T[t, :3] + 0.05 * A[t, :3] + O[t]
        dp = (tgt_p - cur_p) / 0.05
        R_demo = rotvec_to_R(T[t, 3:6])
        R_tgt = rotvec_to_R(0.5 * A[t, 3:6]) @ R_demo
        dr = R_to_rotvec(R_tgt @ cur_R.T) / 0.5
        row = list(np.clip(kpos * dp, -1, 1)) + list(np.clip(krot * dr, -1, 1)) + [A[t, 6]]
        robot.step([row])
        if t % 25 == 0:
            log(f't={t} pos={np.round(robot.state[:3],3)} tgt={np.round(tgt_p,3)} fing={np.round(robot.state[6:8],3)} ended={robot.ended}')
    return t1


def move_to(robot, p, R, grip, steps=40, tol=0.004):
    for i in range(steps):
        if robot.ended:
            return
        s = robot.state
        dp = (np.asarray(p) - s[:3]) / 0.05
        dr = R_to_rotvec(R @ rotvec_to_R(s[3:6]).T) / 0.5
        robot.step([list(np.clip(dp, -0.6, 0.6)) + list(np.clip(dr, -1, 1)) + [grip]])
        if np.linalg.norm(np.asarray(p) - robot.state[:3]) < tol and i > 3:
            break


def finger_gap(robot):
    s = robot.state
    return float(s[6] - s[7])


def regrasp(robot, D, k, T, A, tc, off, which):
    """Re-grasp `which` ('cream'/'popcorn') whose demo grasp step is tc. Returns new xy offset or None."""
    R_dn = rotvec_to_R(T[tc, 3:6])
    gz = T[tc, 2]
    F = D['feats'][k]
    fi = {'cream': (2, 3), 'popcorn': (4, 5)}[which]
    grasp_minus_feat = T[tc, :2] - F[list(fi)]
    exp = np.array(T[tc, :2]) + off[:2]
    log('regrasp', which, 'expected', exp)
    # open and lift above expected location
    for _ in range(8):
        robot.step([[0, 0, 0.3, 0, 0, 0, -1]])
    move_to(robot, [exp[0] - 0.05, exp[1], 0.62], R_dn, -1.0, steps=60)
    for _ in range(8):
        robot.step([[0, 0, 0, 0, 0, 0, -1]])
    robot.observe()
    try:
        K = np.array(robot.meta['camera_intrinsics']['wrist']['matrix'], float)
        E = extrinsic_from_pose(robot.meta['camera_poses']['wrist'])
        W = backproject(robot.imgs['wrist_depth'], K, E)
        ob = object_features(W, robot.imgs['wrist_rgb'], region=(-0.1, 0.45, -0.45, 0.15))
        cl = ob['clusters']
        log('regrasp clusters', cl)
        if which == 'cream':
            cands = [c for c in cl if c['blue'] > 12]
        else:
            cands = [c for c in cl if c['blue'] <= 12]
        if not cands:
            cands = cl
        if not cands:
            return None
        c = min(cands, key=lambda c: (c['x'] - exp[0] - grasp_minus_feat[0] * 0) ** 2 + (c['y'] - exp[1]) ** 2)
        g = np.array([c['x'], c['y']]) + grasp_minus_feat
    except Exception as e:
        log('regrasp perception failed', repr(e))
        return None
    log('regrasp target', g)
    move_to(robot, [g[0], g[1], gz + 0.10], R_dn, -1.0, steps=60)
    move_to(robot, [g[0], g[1], gz], R_dn, -1.0, steps=50, tol=0.002)
    for _ in range(15):
        robot.step([[0, 0, 0, 0, 0, 0, 1]])
    move_to(robot, [g[0], g[1], gz + 0.11], R_dn, 1.0, steps=40)
    log('regrasp gap', finger_gap(robot))
    return np.array([g[0] - T[tc, 0], g[1] - T[tc, 1], 0.0])


def run(ctx, robot, t_start):
    D = load_demos()
    F_all = D['feats']
    f = None
    for attempt in range(3):
        try:
            if robot.imgs is None:
                robot.observe()
            per = perceive(robot.meta, robot.imgs)
            mw = per['mw']; ob = per['obj']
            log('mw', mw); log('objs', ob.get('label_by'), ob.get('clusters'))
            f = np.array([mw['cx'], mw['cy'], ob['cream']['x'], ob['cream']['y'], ob['popcorn']['x'], ob['popcorn']['y']])
            dev = f - F_all.mean(0)
            if np.abs(dev).max() > 0.12:
                log('perception implausible', dev); f = None
            else:
                break
        except Exception as e:
            log('perception error', repr(e), traceback.format_exc())
            f = None
        robot.observe()
    if f is None:
        log('FALLBACK: using mean demo features')
        f = F_all.mean(0)
    k, d2 = choose_demo(D, f)
    F = F_all[k]
    off_mw = np.array([f[0] - F[0], f[1] - F[1], 0.0])
    off_cr = np.array([f[2] - F[2], f[3] - F[3], 0.0])
    off_pp = np.array([f[4] - F[4], f[5] - F[5], 0.0])
    log('demo', k, 'dist', round(float(np.sqrt(d2[k])), 4), 'off_mw', off_mw, 'off_cr', off_cr, 'off_pp', off_pp)
    A = D[f'a{k}']; T = D[f't{k}']
    ev = events(A)
    log('events', ev)
    hc, dr, cc, cr, pc = ev[:5]
    miss = os.environ.get('CPM_TEST_MISS', '')
    O = offset_schedule(len(A), ev, off_mw, off_cr + (np.array([-0.09, 0, 0]) if 'cream' in miss else 0),
                        off_pp + (np.array([-0.09, 0, 0]) if 'popcorn' in miss else 0))
    t = track(robot, A, T, O, 0, cc + 30)
    log('after cream grasp t', t, 'gap', finger_gap(robot), 'pos', np.round(robot.state[:3], 3))
    if not robot.ended and finger_gap(robot) < 0.008:
        for attempt in range(2):
            new = regrasp(robot, D, k, T, A, cc, off_cr, 'cream')
            if new is not None and finger_gap(robot) >= 0.008:
                off_cr = new
                O = offset_schedule(len(A), ev, off_mw, off_cr, off_pp)
                break
    if 'popcorn' in miss:
        O = offset_schedule(len(A), ev, off_mw, off_cr, off_pp + np.array([-0.09, 0, 0]))
    t = track(robot, A, T, O, cc + 30, pc + 30)
    log('after popcorn grasp t', t, 'gap', finger_gap(robot), 'pos', np.round(robot.state[:3], 3))
    if not robot.ended and finger_gap(robot) < 0.008:
        for attempt in range(2):
            new = regrasp(robot, D, k, T, A, pc, off_pp, 'popcorn')
            if new is not None and finger_gap(robot) >= 0.008:
                off_pp = new
                O = offset_schedule(len(A), ev, off_mw, off_cr, off_pp)
                break
    t = track(robot, A, T, O, pc + 30, len(A))
    log('track done t', t, 'ended', robot.ended, 'steps', robot.nsteps, 'elapsed', round(time.time() - t_start, 1))
    if not robot.ended:
        # fallback: push popcorn further into the microwave, release, back out
        s = robot.state
        Rcur = rotvec_to_R(s[3:6])
        p_in = np.array([s[0], T[cr, 1] + off_mw[1] - 0.04, s[2]])
        log('fallback push to', p_in)
        move_to(robot, p_in, Rcur, 1.0, steps=60)
        for _ in range(10):
            if robot.ended: break
            robot.step([[0, 0, 0, 0, 0, 0, -1]])
        if not robot.ended:
            move_to(robot, robot.state[:3] - np.array([0, 0.12, 0]), Rcur, -1.0, steps=40)
        for _ in range(5):
            if robot.ended: break
            robot.step([[0, 0, 0, 0, 0, 0, -1]])


def main(ctx):
    global LOG
    os.makedirs(OUT, exist_ok=True)
    LOG = open(os.path.join(OUT, 'controller_log.txt'), 'a')
    t_start = time.time()
    robot = Robot(ctx)
    try:
        robot.observe()
        log('start', robot.meta.get('instruction'), 'state', np.round(robot.state, 3))
        run(ctx, robot, t_start)
    except Exception as e:
        log('CONTROLLER ERROR', repr(e), traceback.format_exc())
    log('end ended', robot.ended, 'steps', robot.nsteps, 'elapsed', round(time.time() - t_start, 1))

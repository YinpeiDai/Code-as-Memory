"""T24 cookies+popcorn -> microwave controller.

Reference-trajectory tracking: pick the expert demo whose microwave position is
closest to the observed one, shift its TCP path per phase by the observed
microwave / box offsets, and track it with demo feed-forward plus feedback.
"""
import json, os, time, traceback
import numpy as np

from perception import parse_obs, locate_microwave, locate_boxes_wrist

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = '/workspace/output'
POS_SCALE, ROT_SCALE = 0.05, 0.5
KP, KR = 0.8, 0.6
GRASP_TOL = 0.004       # m, position error allowed before closing the gripper
GATE_MAX = 25           # steps of extra settling allowed at each gate
LOG = []


def log(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


# ---------------------------------------------------------------- rotations
def rotvec_to_mat(v):
    v = np.asarray(v, float); th = np.linalg.norm(v)
    if th < 1e-9: return np.eye(3)
    k = v / th; Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def mat_to_rotvec(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1); th = np.arccos(c)
    if th < 1e-6: return np.zeros(3)
    if np.pi - th < 1e-3:
        # near pi: axis from the symmetric part
        A = (R + np.eye(3)) / 2; i = np.argmax(np.diag(A))
        k = A[:, i] / np.sqrt(max(A[i, i], 1e-9)); return k * th
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(th))
    return w * th


# ---------------------------------------------------------------- demo library
def load_demos():
    d = np.load(os.path.join(HERE, 'demos.npz'))
    demos = []
    for k in range(50):
        if 'tcp_%d' % k not in d: continue
        demos.append(dict(k=k, tcp=d['tcp_%d' % k].astype(float), act=d['act_%d' % k].astype(float),
                          mw=d['mw_%d' % k].astype(float), ck=d['ck_%d' % k].astype(float),
                          pc=d['pc_%d' % k].astype(float), thumb=d['thumb_%d' % k]))
    return demos


def events(act):
    g = act[:, 6]
    ch = list(np.where(np.diff(np.sign(g)) != 0)[0] + 1)
    return ch  # [close handle, open door, close cookie, open in mw, close popcorn]


def build_offsets(demo, mw, ck, pc):
    """Per-step xy offset added to the demo TCP path."""
    n = len(demo['tcp']); ev = events(demo['act'])
    e1, e2, e3, e4, e5 = ev[:5]
    dm = mw - demo['mw']; dc = ck - demo['ck']; dp = pc - demo['pc']
    tcp = demo['tcp']
    # find phase boundaries from the demo path
    def lift_end(t0):
        # first step after grasp t0 where z has risen > 0.10 above grasp height
        z0 = tcp[t0, 2]
        for t in range(t0, n):
            if tcp[t, 2] > z0 + 0.10: return t
        return t0 + 50
    def descent_start(t_grasp):
        zg = tcp[t_grasp, 2]
        for t in range(t_grasp, 0, -1):
            if tcp[t, 2] > zg + 0.12: return t
        return max(t_grasp - 40, 0)
    c_desc = descent_start(e3); c_lift = lift_end(e3)
    p_desc = descent_start(e5); p_lift = lift_end(e5)
    # retreat after door release / after cookie release
    d_ret = e2 + 15
    m_ret = e4 + 20
    # entering microwave: blend to dm by the time y gets near the mw
    keys = [(0, dm), (d_ret, dm), (c_desc - 5, dc), (c_lift, dc), (min(c_lift + 60, e4 - 40), dm),
            (m_ret, dm), (p_desc - 5, dp), (p_lift, dp), (min(p_lift + 50, n - 30), dm), (n + 400, dm)]
    off = np.zeros((n + 400, 2))
    for (ta, va), (tb, vb) in zip(keys[:-1], keys[1:]):
        for t in range(ta, min(tb, n + 400)):
            s = (t - ta) / max(tb - ta, 1)
            s = 0.5 - 0.5 * np.cos(np.pi * s)
            off[t] = (1 - s) * va + s * vb
    return off, dict(e=ev, c_desc=c_desc, c_lift=c_lift, p_desc=p_desc, p_lift=p_lift)


# ---------------------------------------------------------------- robot io
class Robot:
    def __init__(self, ctx):
        self.ctx = ctx; self.state = None; self.ended = False; self.complete = False
        self.nsteps = 0; self.last_meta = None

    def observe(self):
        o = parse_obs(self.ctx.call('arena_observe'))
        self.state = o['state']; return o

    def step(self, row):
        row = [float(np.clip(x, -1, 1)) for x in row]
        r = self.ctx.call('arena_step', actions=[row])
        meta = json.loads(r['content'][0]['text'])
        self.last_meta = meta
        self.nsteps += 1
        if 'state' in meta: self.state = np.array(meta['state'])
        self.ended = bool(meta.get('episode_ended', False))
        if meta.get('task_complete') or meta.get('success'):
            self.complete = True
        return meta


# ---------------------------------------------------------------- main
def choose_demo(demos, o, mw):
    thumb = o['rgb']['agentview'][::4, ::4].astype(int)
    cands = []
    for d in demos:
        same = np.abs(d['thumb'].astype(int) - thumb).mean() < 0.05
        cands.append((np.linalg.norm(d['mw'] - mw), same, d))
    excl = [c[2]['k'] for c in cands if c[1]]
    cands = [c for c in cands if not c[1]]
    cands.sort(key=lambda c: c[0])
    mind = float(os.environ.get('MW_MIN_REF_DIST', '0'))  # dev-only stress test
    if mind > 0:
        far = [c for c in cands if c[0] >= mind]
        if far: cands = far
    return cands[0][2], cands[0][0], excl


def control_row(demo, off, t, state, ff=True):
    tcp = demo['tcp']; n = len(tcp)
    ti = min(t, n - 1)
    ref = tcp[ti, :3].copy(); ref[:2] += off[t]
    a = np.zeros(7)
    if ff and t < n:
        a[:6] = demo['act'][t, :6]
        # feed-forward of the offset change
        a[:2] += (off[t + 1] - off[t]) / POS_SCALE * 4.0
    a[6] = demo['act'][ti, 6]
    perr = ref - state[:3]
    a[:3] += KP * perr / POS_SCALE
    Rref = rotvec_to_mat(tcp[ti, 3:6]); Rcur = rotvec_to_mat(state[3:6])
    rerr = mat_to_rotvec(Rref @ Rcur.T)
    a[3:6] += KR * rerr / ROT_SCALE
    return np.clip(a, -1, 1), perr, rerr


def run(ctx):
    t0 = time.time()
    demos = load_demos()
    robot = Robot(ctx)
    o = robot.observe()
    av = 'agentview'
    mwi = locate_microwave(o['rgb'][av], o['depth'][av], o['K'][av], o['E'][av])
    bx = locate_boxes_wrist(o['rgb']['wrist'], o['depth']['wrist'], o['K']['wrist'], o['E']['wrist'])
    log('mw', mwi, 'boxes', bx)
    if mwi is None:
        mw_med = np.median([d['mw'] for d in demos], 0)
        log('WARN microwave not found; using demo median', mw_med)
    else:
        mw_med = mwi['median']
    demo, dist, excl = choose_demo(demos, o, mw_med)
    log('demo', demo['k'], 'mw dist %.4f' % dist, 'excluded', excl)
    ck = bx['cookies'] if bx and bx['cookies'] is not None else demo['ck']
    pc = bx['popcorn'] if bx and bx['popcorn'] is not None else demo['pc']
    off, ph = build_offsets(demo, mw_med, np.asarray(ck), np.asarray(pc))
    log('phases', ph, 'dm', mw_med - demo['mw'], 'dc', ck - demo['ck'], 'dp', pc - demo['pc'])
    n = len(demo['tcp'])
    gates = set(ph['e'][i] for i in (0, 2, 4))
    t = 0
    trace = []
    gate_wait = 0
    while not robot.ended and not robot.complete and t < n + 120:
        if robot.nsteps > 2400: break
        state = robot.state
        if t in gates:
            # settle on the grasp pose before closing
            a, perr, rerr = control_row(demo, off, t - 1, state, ff=False)
            a[6] = demo['act'][t - 1, 6]
            if np.linalg.norm(perr) > GRASP_TOL and gate_wait < GATE_MAX:
                gate_wait += 1
                robot.step(a); trace.append((t, robot.nsteps, *robot.state[:3], *perr, 'gate'))
                continue
            log('gate t=%d waited %d err %.4f' % (t, gate_wait, np.linalg.norm(perr)))
            gate_wait = 0
        if t < n:
            a, perr, rerr = control_row(demo, off, t, state)
        else:
            # past the demo end: keep pushing popcorn into the microwave gently
            a, perr, rerr = control_row(demo, off, n - 1, state, ff=False)
            extra = min(t - n + 1, 40) * 0.0008
            a[1] += KP * extra / POS_SCALE
        robot.step(a)
        trace.append((t, robot.nsteps, *robot.state[:3], *perr, ''))
        if t % 50 == 0:
            log('t=%d step=%d perr=%s rerr=%.3f fing=%s %.1fs' % (t, robot.nsteps, np.round(perr, 4),
                np.linalg.norm(rerr), np.round(robot.state[6:], 3), time.time() - t0))
        t += 1
    log('END t=%d steps=%d complete=%s ended=%s meta=%s' % (t, robot.nsteps, robot.complete, robot.ended,
        {k: v for k, v in (robot.last_meta or {}).items() if k in ('task_complete', 'success', 'episode_ended', 'reward', 'done')}))
    try:
        os.makedirs(OUT, exist_ok=True)
        with open(os.path.join(OUT, 'trace.json'), 'w') as f:
            json.dump([list(map(lambda x: x if isinstance(x, str) else float(x), r)) for r in trace], f)
    except Exception:
        pass
    return robot


def main(ctx):
    try:
        run(ctx)
    except Exception:
        log('EXC', traceback.format_exc())
    finally:
        try:
            os.makedirs(OUT, exist_ok=True)
            with open(os.path.join(OUT, 'log.txt'), 'w') as f: f.write('\n'.join(LOG))
        except Exception:
            pass

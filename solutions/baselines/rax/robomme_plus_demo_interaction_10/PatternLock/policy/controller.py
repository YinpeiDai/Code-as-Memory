"""PatternLock controller: read the demonstrated pattern from the conditioning video,
locate the (possibly moved/rotated/scaled) execution grid and the stick tip, and retrace."""
import os, sys, time, json, traceback
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from scipy.spatial.transform import Rotation as Rot
from mcpio import parse, load_rgb, load_depth, find_manifest
from geom import cams_from_meta
from percep import disc_points, fit_grid, extract_pattern, stick_tip, lit_cells
from stick import stick_cloud, fit_stick, plan_from_stick, ANG_SCALE

OUT = '/workspace/output'
LOG = os.path.join(OUT, 'controller_log.txt')
TIP_OFS = np.array([0.0134, 0.0068, 0.0562])   # stick tip (wrist-depth estimate) minus disc centre, from demos (mean)
# the offset grows with the stick angle; interpolate on the visible tip's gripper-frame z (demo ep2, ep1, ep0)
OFS_SGZ = [-0.0588, -0.0327, -0.0029]
OFS_TAB = np.array([[0.0152, 0.0083, 0.0560], [0.0135, 0.0055, 0.0561], [0.0085, 0.0054, 0.0567]])
HOVER = 0.05            # approach height above touch height
POS_SCALE, ROT_SCALE = 0.05, 0.5
STEP_FAST, STEP_SLOW = 0.008, 0.003   # m per control step
TOL = 0.0025
ALPHA = 0.4
# tilt (rad) vs stick-tip height above tcp in nominal pose (from the 3 demos)
TILT_TAB = ([0.0, 0.002, 0.032, 0.058, 0.09], [0.0, 0.0, 0.185, 0.491, 0.75])


class Ctl:
    def __init__(self, ctx):
        self.ctx = ctx
        self.meta, self.imgs = {}, {}
        self.ended = False
        self.steps = 0
        self.t0 = time.time()
        os.makedirs(OUT, exist_ok=True)
        self.logf = open(LOG, 'a')

    def log(self, *a):
        s = ' '.join(str(x) for x in a)
        self.logf.write(f'[{time.time()-self.t0:7.1f}] {s}\n'); self.logf.flush()
        print(s, flush=True)

    def _absorb(self, reply):
        meta, imgs = parse(reply)
        if meta:
            self.meta = meta
            if meta.get('episode_ended'):
                self.ended = True
        if imgs:
            self.imgs.update(imgs)
        return meta

    def observe(self):
        return self._absorb(self.ctx.call('plus_observe'))

    def step(self, rows):
        if self.ended:
            return self.meta
        rows = [[float(np.clip(x, -1, 1)) for x in r] for r in rows]
        try:
            meta = self._absorb(self.ctx.call('plus_step', actions=rows))
        except RuntimeError as e:
            if 'ended' in str(e):
                self.ended = True
                self.log('step refused: episode ended')
                return self.meta
            raise
        sid = (meta or {}).get('step_id')
        self.steps = int(sid) if isinstance(sid, (int, float)) else self.steps + len(rows)
        return meta

    def state(self):
        s = self.meta.get('state')
        p = np.array(s[:3], float); R = Rot.from_rotvec(np.array(s[3:6], float))
        return p, R

    def remaining(self):
        lim = self.meta.get('episode_limits') or {}
        return lim.get('remaining_episode_steps', 10**6)

    # ---------- motion ----------
    # The host targets measured pose + delta; the arm covers ~40% of the delta per 50 ms step.
    def rot_cmd(self, Rt, R, gain=1.5, cap=0.15):
        re = (Rt * R.inv()).as_rotvec() * gain
        n = np.linalg.norm(re)
        if n > cap:
            re = re / n * cap
        return re

    def fast_to(self, pt, Rt, speed=0.010, tol=0.0015, max_fix=10):
        """Batched straight move at ~speed m/step actual, then closed-loop settle (gain 2)."""
        p, R = self.state()
        e = pt - p; dist = float(np.linalg.norm(e))
        n = int(dist / speed) - 2
        if n >= 2:
            d = e / dist * speed / ALPHA
            rot = (Rt * R.inv()).as_rotvec() / n / ALPHA
            if np.linalg.norm(rot) > 0.15:
                rot = rot / np.linalg.norm(rot) * 0.15
            row = list(d / POS_SCALE) + list(rot / ROT_SCALE) + [-1.0]
            while n > 0 and not self.ended:
                k = min(n, 100)
                self.step([row] * k)
                n -= k
        return self.settle(pt, Rt, tol=tol, max_iter=max_fix)

    def settle(self, pt, Rt, tol=0.0015, max_iter=10, gain=2.0, watch=None):
        for _ in range(max_iter):
            if self.ended:
                return False
            p, R = self.state()
            e = pt - p
            rerr = float((Rt * R.inv()).magnitude())
            if np.linalg.norm(e) < tol and rerr < 0.02:
                return True
            d = e * gain
            if np.linalg.norm(d) > 0.03:
                d = d / np.linalg.norm(d) * 0.03
            row = list(d / POS_SCALE) + list(self.rot_cmd(Rt, R) / ROT_SCALE) + [-1.0]
            self.step([row])
            if watch is not None and watch():
                return True
        p, _ = self.state()
        return float(np.linalg.norm(pt - p)) < 2 * tol

    def creep(self, a, b, Rt, speed=0.0025, watch=None, extra=0.0):
        """Closed-loop straight line a->b (+extra beyond b) at `speed` per step; stop when watch() is true."""
        L = float(np.linalg.norm(b - a)); u = (b - a) / max(L, 1e-9)
        total = L + extra
        p, _ = self.state()
        s = float(np.clip(np.dot(p - a, u), 0, total))
        while s < total and not self.ended:
            s = min(total, s + speed)
            target = a + u * s
            p, R = self.state()
            d = (target - p) * 2.0
            if np.linalg.norm(d) > 0.03:
                d = d / np.linalg.norm(d) * 0.03
            row = list(d / POS_SCALE) + list(self.rot_cmd(Rt, R) / ROT_SCALE) + [-1.0]
            self.step([row])
            if watch is not None and watch():
                return True
        return False


def frames_files(f):
    return {(x['camera'], x['kind']): x['path'] for x in f.get('files', [])}


def read_pattern(c):
    mp, man = find_manifest(c.meta)
    c.log('manifest', mp)
    if not man:
        return None, None
    fr = man['frames']
    demo = [f for f in fr if f.get('phase') == 'demo']
    if not demo:
        demo = fr[:-1]
    cams = cams_from_meta(demo[0])
    F0 = frames_files(demo[0])
    img = load_rgb(F0[('front', 'rgb')]); dep = load_depth(F0[('front', 'depth')])
    P, _ = disc_points(img, dep, cams['front'])
    G = fit_grid(P)
    if G is None:
        c.log('video grid fit failed', len(P)); return None, None
    c.log('video grid', G['ninl'], round(G['resid'], 4), round(G['s'], 4), G['center'].round(3))
    frames = []
    for f in demo:
        pth = frames_files(f).get(('front', 'rgb'))
        im = load_rgb(pth) if pth else None
        if im is not None:
            frames.append(im)
    seq, _ = extract_pattern(frames, cams['front'], G['cells'])
    c.log('pattern', seq, 'from', len(frames), 'frames')
    return seq, G


def exec_grid(c):
    cams = cams_from_meta(c.meta)
    P, _ = disc_points(c.imgs['front_rgb'], c.imgs['front_depth'], cams['front'])
    G = fit_grid(P)
    if G is not None:
        c.log('exec grid', G['ninl'], round(G['resid'], 4), round(G['s'], 4), G['center'].round(3), G['U'].round(3), G['V'].round(3))
    return G


def measure_tip(c):
    cams = cams_from_meta(c.meta)
    tip, npx = stick_tip(c.imgs['wrist_depth'], cams['wrist'])
    p, R = c.state()
    if tip is None:
        return None
    sg = R.inv().apply(tip - p)
    c.log('stick tip world', tip.round(4), 'grip', sg.round(4), 'npx', npx)
    return sg


def choose_orientation(R0, sg):
    w = R0.apply(sg)                 # tip offset in world for the nominal (current) orientation
    h = np.array([w[0], w[1], 0.0])
    up = w[2]
    phi = float(np.interp(up, *TILT_TAB))
    if phi < 1e-3 or np.linalg.norm(h) < 1e-4:
        return R0
    axis = np.array([-w[1], w[0], 0.0]); axis /= np.linalg.norm(axis)
    return Rot.from_rotvec(axis * phi) * R0


def tip_ofs(sg):
    return np.array([np.interp(sg[2], OFS_SGZ, OFS_TAB[:, k]) for k in range(3)])


def tcp_for(cell_xyz, Rt, sg, ofs=TIP_OFS):
    return cell_xyz + ofs - Rt.apply(sg)


def is_lit(c, G, cell):
    cams = cams_from_meta(c.meta)
    sc = lit_cells(c.imgs['front_rgb'], cams['front'], {cell: G['cells'][cell]})[cell]
    if sc >= 0.15:
        return True, sc
    try:
        sw = lit_cells(c.imgs['wrist_rgb'], cams['wrist'], {cell: G['cells'][cell]})[cell]
    except Exception:
        sw = 0.0
    return sw >= 0.15, max(sc, sw)


# ---- v5: expert-style motion. Each step commands an absolute target (delta = target - measured) along a
# smooth min-jerk path; at a target the same point is commanded until the arm is still. Discs light only after
# the tip dwells (nearly still, ~5 steps) at the right height (replay of demo ep2, E5 jitter failure).
Z_BIAS = 0.0005
RETRY = [(0.0, 0.0, 0.0015), (0.0, 0.0, -0.0015), (0.0025, 0.0, 0.0), (-0.0025, 0.0, 0.0), (0.0, 0.0025, 0.0),
         (0.0, -0.0025, 0.0), (0.0, 0.0, 0.003), (0.0, 0.0, -0.003)]
HOLD_N = 10


def plan_stick(c):
    cams = cams_from_meta(c.meta)
    p, R = c.state()
    G = stick_cloud(c.imgs['wrist_depth'], cams['wrist'], p, R)
    if G is None or len(G) < 30:
        c.log('stick cloud missing; assuming nominal stick')
        rv, rms = np.zeros(3), -1.0
    else:
        rv, rms = fit_stick(G)
        if rms > 0.0015:
            c.log('stick fit poor rms', rms, 'rv', rv.round(3))
    rv = rv * ANG_SCALE
    Rt, Tg, ang, z = plan_from_stick(rv, R)
    c.log('stick rv', rv.round(3), 'angle', round(ang, 1), 'rms', round(rms, 5), 'Rt', Rt.as_rotvec().round(3), 'Tg', Tg.round(4), 'z_touch', round(z, 4))
    return Rt, Tg, z


def cmd_target(c, pt, Rt):
    p, R = c.state()
    d = (pt - p) / POS_SCALE
    r = (Rt * R.inv()).as_rotvec() / ROT_SCALE
    c.step([list(np.clip(d, -1, 1)) + list(np.clip(r, -1, 1)) + [-1.0]])


def track(c, b, Rt, vavg=0.0045, nmin=6, lit=None):
    """Move the commanded target from the current pose to b along a min-jerk profile (one step per call)."""
    p, _ = c.state()
    a = p.copy(); L = float(np.linalg.norm(b - a))
    n = max(nmin, int(np.ceil(L / vavg)))
    for k in range(1, n + 1):
        if c.ended:
            return False
        s = k / n; s = 10 * s**3 - 15 * s**4 + 6 * s**5
        cmd_target(c, a + (b - a) * s, Rt)
        if lit is not None and lit():
            return True
    return False


def dwell(c, pt, Rt, lit, n=HOLD_N):
    for _ in range(n):
        if c.ended:
            return False
        cmd_target(c, pt, Rt)
        if lit():
            return True
    return False


def run(c):
    c.observe()
    c.log('start state', c.meta.get('state'), 'limits', c.meta.get('episode_limits'))
    seq, VG = read_pattern(c)
    G = exec_grid(c)
    if not seq or G is None:
        c.log('ABORT: missing', 'seq' if not seq else '', 'grid' if G is None else '')
        return
    Rt, Tg, z_touch = plan_stick(c)
    off = Rt.apply(Tg)                    # tcp -> tip (world) at the working orientation
    dxyz = np.array([0.0, 0.0, Z_BIAS])  # learned adjustment (only z is adopted globally)
    def target(k):
        cell = G['cells'][k]
        return np.array([cell[0] - off[0], cell[1] - off[1], z_touch]) + dxyz
    t1 = target(seq[0])
    # approach: above the first cell, then a slow vertical descent
    track(c, t1 + np.array([0, 0, 0.03]), Rt, vavg=0.009, nmin=20)
    track(c, t1 + np.array([0, 0, 0.004]), Rt, vavg=0.002, nmin=10)
    c.log('above first', c.state()[0].round(4), 'steps', c.steps)
    nlit = 0
    for i, k in enumerate(seq):
        lit = lambda: is_lit(c, G, k)[0]
        t = target(k)
        s0 = c.steps
        ok = track(c, t, Rt, vavg=0.0045, nmin=6, lit=lit) or dwell(c, t, Rt, lit)
        used = None
        if not ok:
            for r in RETRY:
                if c.ended:
                    break
                q = t + np.array(r)
                ok = track(c, q, Rt, vavg=0.001, nmin=2, lit=lit) or dwell(c, q, Rt, lit, n=8)
                if ok:
                    used = r
                    if r[2] != 0.0 and r[0] == 0.0 and r[1] == 0.0:
                        dxyz[2] += r[2]          # adopt the working height for the following cells
                    break
        nlit += bool(ok)
        p, _ = c.state()
        c.log(f'cell {i} {k} lit={ok} retry={used} dz={dxyz[2]:.4f} tcp={p.round(4)} target={t.round(4)} '
              f'steps={c.steps} (+{c.steps - s0}) ended={c.ended}')
        if c.ended:
            break
    if not c.ended:
        dwell(c, c.state()[0], Rt, lambda: False, n=3)
    tr = c.meta.get('transition') or {}
    c.log('final ended', c.meta.get('episode_ended'), 'task_complete', tr.get('task_complete'), 'lit', nlit, '/', len(seq), 'steps', c.steps)


def main(ctx):
    c = Ctl(ctx)
    try:
        run(c)
    except Exception as e:
        c.log('EXCEPTION', repr(e), traceback.format_exc())
    finally:
        c.log('done; steps', c.steps)

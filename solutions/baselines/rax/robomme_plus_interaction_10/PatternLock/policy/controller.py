"""PatternLock controller v2: detect disc grid, read pattern from conditioning video, retrace it."""
import os, sys, json, glob, time, traceback
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from robot import Robot, log           # noqa: E402
from geom import red_mask, Camera, detect_discs, detect_discs_depth, disc_scores, fit_grid, grid_point, stick_tip_rel, STD_TIP_REL, front_tip_rel, FRONT_STD_TIP_REL  # noqa: E402
from seq import sequence_from_frames, sequence_from_states, ON  # noqa: E402

TRAVEL_Z = 0.070     # glide height between cells (demo: 0.069-0.072)
TOUCH_Z = 0.069      # dwell height on a cell
MIN_Z = 0.063
APPROACH_Z = 0.11
TRAVEL_SPEED = 0.015
WS = '/workspace'


def _abs(p):
    return p if os.path.isabs(p) else os.path.join(WS, p)


def load_video(js):
    """Return dict(frames, states, cam, depth0) for demo-phase frames of the conditioning video."""
    fs = js.get('frame_sequence') or {}
    cands = []
    if fs.get('manifest_path'):
        cands.append(_abs(fs['manifest_path']))
    cands += sorted(glob.glob(WS + '/runtime/autonomous_controller/runs/*/frames/sequence_000000/manifest.json'),
                    key=os.path.getmtime, reverse=True)
    for mp in cands:
        try:
            m = json.load(open(mp))
        except Exception as e:
            log('manifest read failed', mp, repr(e))
            continue
        d = os.path.dirname(mp)
        fr = [f for f in m.get('frames', []) if f.get('phase') == 'demo']
        if not fr:
            fr = m.get('frames', [])[:-1]
        out = {'frames': [], 'states': [], 'cam': None, 'depth0': None}

        def path_of(f, cam, kind):
            for fi in f.get('files', []):
                if fi.get('camera') == cam and fi.get('kind') == kind:
                    p = _abs(fi['path'])
                    if os.path.exists(p):
                        return p
            return os.path.join(d, 'frame_%06d_%s_%s.png' % (f['frame_index'], cam, kind))
        for f in fr:
            try:
                out['frames'].append(np.array(Image.open(path_of(f, 'front', 'rgb')).convert('RGB')))
            except Exception:
                continue
            out['states'].append(f.get('state'))
            if out['cam'] is None:
                try:
                    out['cam'] = Camera(f['camera_poses']['front'], f['camera_intrinsics']['front'])
                    mpu = ((f.get('depth') or {}).get('front') or {}).get('meters_per_unit', 0.001)
                    out['depth0'] = np.array(Image.open(path_of(f, 'front', 'depth'))).astype(float) * mpu
                except Exception as e:
                    log('demo cam/depth failed', repr(e))
        log('video', mp, 'demo frames', len(out['frames']))
        if out['frames']:
            return out
    return None


def valid_seq(seq):
    return len(seq) >= 2 and len(set(seq)) == len(seq)


def choose_pattern(seq_img, seq_st):
    vi, vs = valid_seq(seq_img), valid_seq(seq_st)
    log('seq_img', seq_img, 'seq_state', seq_st)
    if vi:
        return seq_img, 'image'
    if vs:
        return seq_st, 'state'
    return (seq_img or seq_st), 'weak'


class Lock:
    """Touch targets (xy) with the stick and detect newly lit discs."""

    def __init__(self, R, cam, discs, offset):
        self.R, self.cam, self.discs = R, cam, discs
        self.off = np.asarray(offset, float)   # tcp -> stick-tip offset vs standard (world)
        self.dz = 0.0
        self.dxy = np.zeros(2)
        self.known = set()

    def cmd(self, tip_xyz):
        return np.asarray(tip_xyz, float) - self.off

    def red_state(self):
        reds = set()
        if self.R.front is not None:
            sc = disc_scores(self.R.front, self.cam, self.discs)
            reds |= {i for i, v in enumerate(sc) if v >= ON}
        if self.R.wrist is not None and self.R.wrist_cam is not None:
            try:
                sc = disc_scores(self.R.wrist, self.R.wrist_cam, self.discs, rad_m=0.008)
                reds |= {i for i, v in enumerate(sc) if v >= ON}
            except Exception:
                pass
        npx = int(red_mask(self.R.front).sum()) if self.R.front is not None else 0
        return reds, npx

    def newly_lit(self, base):
        reds, npx = self.red_state()
        new = reds - base[0]
        return (len(new) > 0 or npx > base[1] + 25), new, npx

    def _probe(self, xy, e, dwell=8):
        t = np.array([xy[0] + self.dxy[0] + e[0], xy[1] + self.dxy[1] + e[1], TOUCH_Z + self.dz + e[2]])
        b0 = self.red_state()
        base = (b0[0] | self.known, b0[1])
        self.R.move_to(self.cmd(t), speed=0.004, tol=0.0012, max_rounds=3)
        waited = 0
        info = None
        while waited < dwell and not self.R.ended:
            self.R.hold(3)
            waited += 3
            ok, new, npx = self.newly_lit(base)
            info = (sorted(new), npx, base[1])
            if ok:
                self.known |= new
                return True, t, info
        self.known |= self.red_state()[0]
        return False, t, info

    def touch(self, xy, mode='next'):
        if mode == 'first':
            tries = [(dx * 1e-3, dy * 1e-3, 0.0) for dx, dy in ((0, 0), (3, 0), (-3, 0), (0, 3), (0, -3))]
        elif mode == 'single':
            tries = [(0.0, 0.0, 0.0)]
        else:
            tries = [(0, 0, 0)] + [(dx * 1e-3, dy * 1e-3, 0.0) for dx, dy in ((3, 0), (-3, 0), (0, 3), (0, -3))]
        info = None
        for n, e in enumerate(tries):
            if self.R.ended:
                return False
            if self.R.remaining is not None and self.R.remaining < 15:
                return False
            ok, t, info = self._probe(xy, e, dwell=12 if mode == 'single' else 9)
            if ok:
                if n > 0:
                    self.dxy += np.array(e[:2])
                    log('learned dxy', np.round(self.dxy, 4))
                log('lit at', np.round(t, 4), 'try', n, info, 'steps', self.R.steps)
                return True
        log('not lit', np.round(xy, 4), info, 'steps', self.R.steps)
        return False

    def dash(self, target, vmax=0.0074, tol=0.0025):
        """Velocity-saturated straight move (robot tops out ~7.6 mm/step), then closed-loop finish."""
        target = np.asarray(target, float)
        d = target - self.R.pos()
        dist = float(np.linalg.norm(d))
        n = int(dist / vmax) - 1
        if n > 0 and not self.R.ended:
            u = d / dist * 0.015 / 0.05
            rc = self.R.rot_correction()
            rows = [[u[0], u[1], u[2]] + (rc if i == 0 else [0.0, 0.0, 0.0]) + [-1.0] for i in range(n)]
            self.R.step(rows)
        return self.R.move_to(target, speed=0.006, tol=tol, max_rounds=4, fine_speed=0.003)

    def replay(self, pts, dwell=8):
        """Blind pattern execution: dwell on each xy at touch height, no light feedback required."""
        for n, xy in enumerate(pts):
            if self.R.ended:
                break
            base = self.red_state()
            err = self.dash([xy[0], xy[1], TOUCH_Z])
            self.R.hold(dwell)
            ok, new, npx = self.newly_lit(base)
            log('replay', n, np.round(xy, 4), 'err', round(err, 4), 'lit', ok, sorted(new), 'steps', self.R.steps, 'ended', self.R.ended)

    def travel(self, xy):
        """Fast move at touch height to above xy (closed loop)."""
        t = np.array([xy[0] + self.dxy[0], xy[1] + self.dxy[1], TOUCH_Z + self.dz + 0.006])
        self.R.move_to(self.cmd(t), speed=TRAVEL_SPEED, tol=0.004, max_rounds=4, fine_speed=0.006)


def board(depth, rgb, cam, tag):
    discs, info = [], {}
    if depth is not None:
        discs, info = detect_discs_depth(depth, cam)
        log('discs(depth)', tag, len(discs), info)
    if len(discs) < 4 and rgb is not None:
        discs, info = detect_discs(rgb, cam)
        log('discs(rgb)', tag, len(discs), info)
    g = fit_grid(discs) if len(discs) >= 4 else None
    if g:
        log('grid', tag, 'center', np.round(g['center'], 4), 'pitch', round(g['pitch'], 4),
            'theta_deg', round(float(np.degrees(g['theta'])), 2), 'size', g['size'], 'resid', round(g['resid'], 4))
    return discs, g


def run(ctx):
    R = Robot(ctx)
    js = R.observe()
    log('instruction', js.get('instruction'), 'state', R.state)
    cam = Camera(js['camera_poses']['front'], js['camera_intrinsics']['front'])
    discs, g = board(R.front_depth, R.front, cam, 'exec')
    vid = load_video(js)
    if vid is None:
        log('no video; abort')
        return
    vcam = vid['cam'] or cam
    ddiscs, dg = board(vid['depth0'], vid['frames'][0], vcam, 'demo')
    if not ddiscs:
        ddiscs, dg = discs, g
    s_img = sequence_from_frames(vid['frames'], vcam, ddiscs)
    s_st = sequence_from_states([s for s in vid['states'] if s], ddiscs)
    seq, src = choose_pattern(s_img, s_st)
    if not seq or g is None or dg is None:
        log('no pattern/grid; abort', seq, g is None, dg is None)
        return
    idx = [dg['idx'][i] for i in seq]
    log('PATTERN', src, 'grid idx', idx)
    if dg['size'] != g['size']:
        log('WARNING grid size differs', dg['size'], g['size'])
    D = np.array(discs)

    def disc_at(p, q):
        gp = grid_point(g, p, q)
        k = int(np.argmin(np.hypot(D[:, 0] - gp[0], D[:, 1] - gp[1])))
        if np.hypot(*(D[k] - gp)) > 0.35 * g['pitch']:
            return None
        return k

    # candidate index transforms (identity first): the board may be re-indexed under rotation/mirroring
    TF = [('id', lambda p, q: (p, q)), ('rot180', lambda p, q: (-p, -q)), ('rot90', lambda p, q: (-q, p)),
          ('rot270', lambda p, q: (q, -p)), ('mirx', lambda p, q: (-p, q)), ('miry', lambda p, q: (p, -q)),
          ('transp', lambda p, q: (q, p)), ('antitr', lambda p, q: (-q, -p))]
    cand = {}
    for name, f in TF:
        ks = [disc_at(*f(p, q)) for (p, q) in idx]
        if all(k is not None for k in ks):
            cand[name] = ks
    wk = []
    for i in seq:
        dp = np.array(ddiscs[i])
        k = int(np.argmin(np.hypot(D[:, 0] - dp[0], D[:, 1] - dp[1])))
        wk.append(k if np.hypot(*(D[k] - dp)) < 0.4 * g['pitch'] else None)
    if all(k is not None for k in wk) and len(set(wk)) == len(wk):
        cand['world'] = wk
    log('candidate mappings', {n: v[:3] for n, v in cand.items()})
    if 'id' not in cand:
        log('identity mapping incomplete; abort')
        return
    off = np.zeros(3)
    if R.wrist_depth is not None and R.wrist_cam is not None and R.pos()[2] > 0.3:
        tip, tinfo = stick_tip_rel(R.wrist_depth, R.wrist_cam, R.pos())
        if tip is not None:
            off = tip - STD_TIP_REL
            if np.linalg.norm(off) > 0.08:
                log('tip offset implausible; ignoring', off)
                off = np.zeros(3)
        log('stick tip rel', None if tip is None else np.round(tip, 4), 'offset', np.round(off, 4), tinfo)
    L = Lock(R, cam, discs, off)
    perturbed = np.linalg.norm(off) > 0.006
    dth = abs(((np.degrees(g['theta'] - dg['theta']) + 45) % 90) - 45)
    moved = (np.hypot(*(np.array(g['center']) - np.array(dg['center']))) > 0.01
             or abs(g['pitch'] / dg['pitch'] - 1) > 0.04 or dth > 2.0)
    demo_pts = [tuple(ddiscs[i]) for i in seq]
    log('board moved', moved, 'dtheta', round(float(dth), 2), 'stick perturbed', perturbed)
    if moved:
        # Hypothesis (all perturbed exploration runs): lock logic stays at the DEMO-board world positions,
        # only the visible board/stick moved.  With a perturbed stick go straight to blind replay there;
        # otherwise first check whether the visible identity cell lights.
        if not perturbed:
            k0 = cand['id'][0]
            L.dash([discs[k0][0], discs[k0][1], APPROACH_Z], tol=0.006)
            L.travel(discs[k0])
            if L.touch(discs[k0], mode='first'):
                log('moved board, identity lights -> follow exec board')
                for n, k in enumerate(cand['id'][1:], 1):
                    if R.ended:
                        break
                    L.travel(discs[k])
                    ok = L.touch(discs[k], mode='next')
                    log('cell', n, ok, 'steps', R.steps, 'ended', R.ended)
                    if not ok:
                        break
                moved = None
        if moved:
            L.off = np.zeros(3)
            x0, y0 = demo_pts[0]
            L.dash([x0, y0, APPROACH_Z], tol=0.01)
            log('replay start', np.round(R.pos(), 4), 'steps', R.steps)
            L.replay(demo_pts)
        if not R.ended:
            R.hold(5)
            R.observe()
        log('done steps', R.steps, 'ended', R.ended, 'final', {kk: v for kk, v in R.js.items() if kk in ('phase', 'episode_ended', 'task_complete')})
        return
    # hypotheses: name -> list of target xy for every pattern cell
    H = {nm: [tuple(discs[k]) for k in ks] for nm, ks in cand.items() if nm != 'world'}
    H['demo'] = [tuple(ddiscs[i]) for i in seq]
    perturbed = np.linalg.norm(off) > 0.006
    names = ['id', 'demo', 'rot90', 'rot270', 'rot180', 'mirx', 'miry', 'transp', 'antitr']
    names = [n for n in names if n in H]
    modes = ['tcp', 'comp'] if perturbed else ['comp']
    probes = []
    for mode in modes:
        for nm in names:
            xy = H[nm][0]
            if any(m == mode and np.hypot(xy[0] - p[0], xy[1] - p[1]) < 0.01 for (_, m, p) in probes):
                continue
            probes.append((nm, mode, xy))
    if perturbed:   # identity with tcp and compensated tip already failed repeatedly; demo-world first
        probes.sort(key=lambda t: (t[1] != 'tcp', t[0] == 'id'))
    log('first-cell probes', [(a, b, np.round(c, 3)) for a, b, c in probes])
    comp_off = L.off.copy()
    x0, y0 = probes[0][2]
    L.off = comp_off if probes[0][1] == 'comp' else np.zeros(3)
    R.move_to(L.cmd([x0, y0, APPROACH_Z]), speed=0.02, tol=0.006, max_rounds=4, fine_speed=0.008)
    log('above first', np.round(R.pos(), 4), R.steps)
    chosen = None
    for j, (nm, mode, xy) in enumerate(probes):
        if R.ended:
            break
        L.off = comp_off.copy() if mode == 'comp' else np.zeros(3)
        L.travel(xy)
        log('probe', j, nm, mode, 'tcp', np.round(R.pos(), 4), 'steps', R.steps)
        if L.touch(xy, mode='first' if (j == 0 and not perturbed) else 'single'):
            chosen = (nm, mode)
            break
    log('FIRST', chosen, 'steps', R.steps)
    if chosen is not None:
        alive = [n for n in H if np.hypot(*(np.array(H[n][0]) - np.array(H[chosen[0]][0]))) < 0.01]
        alive.sort(key=lambda n: n != chosen[0])
        for n in range(1, len(seq)):
            if R.ended:
                break
            opts = []
            for nm in alive:
                xy = H[nm][n]
                for o in opts:
                    if np.hypot(xy[0] - o[0][0], xy[1] - o[0][1]) < 0.01:
                        o[1].append(nm)
                        break
                else:
                    opts.append((xy, [nm]))
            ok = False
            for j, (xy, nms) in enumerate(opts):
                if R.ended:
                    break
                if j > 0:
                    log('trying alternative', nms)
                L.travel(xy)
                if L.touch(xy, mode='single' if j > 0 else 'next'):
                    ok = True
                    alive = nms
                    break
            log('cell', n, ok, alive, 'steps', R.steps, 'ended', R.ended)
            if not ok:
                break
    if not R.ended:
        R.hold(5)
        R.observe()
    log('done steps', R.steps, 'ended', R.ended, 'final', {kk: v for kk, v in R.js.items() if kk in ('phase', 'episode_ended', 'success', 'task_complete')})


def main(ctx):
    try:
        os.makedirs('/workspace/output', exist_ok=True)
    except Exception:
        pass
    t0 = time.time()
    try:
        run(ctx)
    except Exception:
        log('EXCEPTION', traceback.format_exc())
    log('wall', round(time.time() - t0, 1))

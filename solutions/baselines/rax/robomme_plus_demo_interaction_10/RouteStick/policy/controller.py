"""RouteStick controller v2: replay the demo stick-tip route in the live layout."""
import os, sys, json, time, traceback
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from perception import find_video_manifest, load_frame, scene_of, stick_dz, cam
from plan import line_targets, build_plan, WS_XMIN, wrap
from scene import board_displacements
from control import Robot

OUT = '/workspace/output'
CFG = dict(step=0.008, step_short=0.006, short_tip_raise=0.008, hold_check=14, move_thr=0.028, back_thr=0.013, min_pix=120, wait_max=200,
           start_dwell=20, lift_unwind=0.042, approach_dz=0.06, yaw_short_dz=0.02, chunk=4)

class Logger:
    def __init__(self, path):
        self.f = None
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True); self.f = open(path, 'a')
        except Exception:
            pass
        self.t0 = time.time()
    def __call__(self, *a):
        s = '[%7.1f] ' % (time.time() - self.t0) + ' '.join(str(x) for x in a)
        print(s)
        if self.f:
            self.f.write(s + '\n'); self.f.flush()

def boards_of(scene):
    return [b for b in scene['boards'] if b['c'][0] > WS_XMIN and b['zmax'] < 0.2]

def check_boards(R, boards0, log, cfg):
    """Return True if a board moved and we waited for it."""
    if not boards0:
        return False
    waited = 0; moved_any = False
    while not R.ended:
        o = R.observe()
        K, pos, q = cam(o['meta'], 'front')
        disp = board_displacements(o['front_rgb'], o['front_depth'], K, pos, q, boards0)
        moved = [k for k, (d, n) in enumerate(disp) if d is not None and n >= cfg['min_pix'] and d > (cfg['back_thr'] if moved_any else cfg['move_thr'])]
        if moved_any:
            # wait until the moved boards are back (or invisible) and none other is out
            if not moved:
                log('boards back after %d steps' % waited); R.hold(4); return True
        elif not moved:
            return False
        if not moved_any:
            log('board moved', moved, ['%s' % (None if d is None else round(d, 3)) for d, n in disp])
        moved_any = True
        if waited >= cfg['wait_max']:
            log('board wait timeout'); return True
        R.hold(10); waited += 10
    return moved_any

def run(ctx, log, cfg=CFG):
    R = Robot(ctx, log)
    o = R.observe()
    log('state0', np.round(R.state, 4).tolist(), 'remaining', R.remaining)
    mpath, man = find_video_manifest()
    if man is None:
        log('NO conditioning manifest found'); return R
    demo = [f for f in man['frames'] if f.get('phase') == 'demo' and f.get('state') is not None]
    log('manifest', mpath, 'demo frames', len(demo))
    demo_tcp = np.array([f['state'][:3] for f in demo], float)
    f0 = load_frame(mpath, demo[0])
    sd = scene_of(f0); se = scene_of(o)
    dz_d = stick_dz(f0); dz_e = stick_dz(o)
    if dz_d is None: dz_d = 0.0
    if dz_e is None: dz_e = dz_d
    D_d = line_targets(sd['targets']); D_e = line_targets(se['targets'])
    B0 = boards_of(se)
    B_e = np.array([b['c'][:2] for b in B0]) if B0 else None
    log('demo discs', np.round(D_d, 3).tolist(), 'dz_demo %.4f' % dz_d)
    log('exec discs', np.round(D_e, 3).tolist(), 'dz_exec %.4f' % dz_e, 'boards', None if B_e is None else np.round(B_e, 3).tolist())
    yaw_mode = (dz_e - dz_d) > cfg['yaw_short_dz']
    tip_demo = demo_tcp[:, 2] + dz_d
    z_tip = float(np.percentile(tip_demo, 5)) + (cfg['short_tip_raise'] if yaw_mode else 0.0)
    segs, info = build_plan(demo_tcp, dz_d, D_d, D_e, B_e, dz_e, yaw_mode, z_tip=z_tip,
                            step=cfg['step_short'] if yaw_mode else cfg['step'], log=log)
    alpha = info.get('alpha', np.pi / 2)
    ylo, yhi = alpha - np.pi, alpha
    try:
        json.dump(dict(dz_d=dz_d, dz_e=dz_e, D_d=D_d.tolist(), D_e=D_e.tolist(), yaw_mode=bool(yaw_mode),
                       visits=info.get('visits'), z_tip=info.get('z_tip'),
                       arcs=[s['W'].tolist() for s in segs if s['kind'] == 'arc']), open(os.path.join(OUT, 'plan.json'), 'w'))
    except Exception as e:
        log('plan dump failed', e)
    arcs = [s for s in segs if s['kind'] == 'arc']
    if not segs or not arcs:
        log('empty plan'); return R
    z_t = arcs[0]['W'][0, 2]
    y_first = arcs[0]['W'][0, 3] if yaw_mode else R.yaw()
    st = segs[0]
    sxy = arcs[0]['W'][0, :2]
    log('plan: %d arcs, yaw_mode=%s, z_tcp=%.3f, start xy=%s' % (len(arcs), yaw_mode, z_t, np.round(sxy, 3).tolist()))
    # approach
    R.goto([sxy[0], sxy[1], z_t + cfg['approach_dz']], yaw=None, vmax=0.015)
    if yaw_mode:
        R.goto([sxy[0], sxy[1], z_t + cfg['approach_dz']], yaw=y_first, vmax=0.015, ymax=0.06)
    R.goto([sxy[0], sxy[1], z_t], yaw=y_first, vmax=0.008)
    R.hold(cfg['start_dwell'])
    log('at start', np.round(R.pos(), 3).tolist(), 'yaw %.2f steps %d' % (R.yaw(), R.nsteps))
    check_boards(R, B0, log, cfg)
    for a, s in enumerate(arcs):
        if R.ended:
            break
        W = s['W']
        if yaw_mode:
            cy = R.yaw()
            # express current yaw near the allowed interval
            cands = [cy - 2 * np.pi, cy, cy + 2 * np.pi]
            cy = min(cands, key=lambda v: max(0, ylo - v, v - yhi))
            if abs(W[0, 3] - cy) > 0.35:
                p = R.pos()
                up = p.copy(); up[2] = W[0, 2] + cfg['lift_unwind']
                R.goto(up, vmax=0.008)
                n = int(np.ceil(abs(W[0, 3] - cy) / 0.06))
                Wy = np.array([[up[0], up[1], up[2], cy + (W[0, 3] - cy) * k / n] for k in range(1, n + 1)])
                R.track(Wy, chunk=cfg['chunk'], ytol=0.06)
                R.goto([W[0, 0], W[0, 1], W[0, 2]], yaw=None, vmax=0.008)
                log('unwound yaw %.2f -> %.2f (now %.2f)' % (cy, W[0, 3], R.yaw()))
        err = R.track(W, chunk=cfg['chunk'])
        log('arc %d %d->%d done err=%s pos=%s yaw=%.2f steps=%d rem=%s G=%.2f' % (a, s['i0'], s['i1'], None if err is None else round(err, 4),
            np.round(R.pos(), 3).tolist(), R.yaw(), R.nsteps, R.remaining, R.G))
        if a < len(arcs) - 1:
            R.hold(cfg['hold_check'])
            check_boards(R, B0, log, cfg)
    R.hold(10)
    log('route finished steps=%d remaining=%s ended=%s' % (R.nsteps, R.remaining, R.ended))
    return R

def main(ctx):
    log = Logger(os.path.join(OUT, 'rs2_log.txt'))
    R = None
    try:
        R = run(ctx, log)
    except Exception:
        log('EXCEPTION', traceback.format_exc())
    try:
        if R is not None:
            np.save(os.path.join(OUT, 'trace.npy'), np.array(R.trace))
    except Exception:
        pass
    log('main done')

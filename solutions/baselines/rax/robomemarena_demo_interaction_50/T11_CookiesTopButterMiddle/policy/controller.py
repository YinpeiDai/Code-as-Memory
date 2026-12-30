"""T11 controller: track the nearest-cabinet expert demonstration with feedback.

Perception: cabinet top handle from agentview depth (perception.detect_cabinet);
cookies / butter positions from depth near their (fixed) priors.
Control: time-indexed reference (demo TCP pose + demo actions as feedforward), shifted by
cabinet / object offsets depending on the phase, plus proportional feedback.
"""
import os, sys, time, json, traceback
import numpy as np
from scipy.spatial.transform import Rotation as Rot

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lib import Robot, log, R_DOWN, LOG          # noqa: E402
from perception import detect_cabinet, detect_object  # noqa: E402

CFG = dict(chunk=5, kp=0.6, kr=0.6, exclude=None, max_obj_off=0.03, max_cab_off=0.06)


def load_refs():
    z = np.load(os.path.join(HERE, 'refs.npz'))
    ids = [int(i) for i in z['ids']]
    refs = {}
    for i in ids:
        refs[i] = dict(pos=z[f'pos_{i}'].astype(float), rv=z[f'rv_{i}'].astype(float),
                       act=z[f'act_{i}'].astype(float), ev=z[f'ev_{i}'].astype(int),
                       cab=z[f'cab_{i}'].astype(float), obj=z[f'obj_{i}'].astype(float))
    return refs


def ramp(t, t0, t1, a, b):
    if t <= t0:
        return a
    if t >= t1:
        return b
    s = (t - t0) / float(t1 - t0)
    s = s * s * (3 - 2 * s)
    return a + (b - a) * s


def make_offset_fn(ev, n, d_cab, d_ck, d_bt):
    """Piecewise offset schedule over reference time index."""
    z = np.zeros(3)
    c1, o1, c2, o2, c3, o3, c4, o4, c5 = [int(x) for x in ev[:9]]
    keys = [  # (time, offset) knots, linear-smooth between
        (0, z), (c1 - 15, d_cab), (o1 + 15, d_cab), (c2 - 40, d_ck), (c2 + 25, d_ck),
        (o2 - 60, d_cab), (c5 - 150 if c5 - 150 > o4 + 10 else o4 + 10, d_cab),
        (c5 - 40, d_bt), (c5 + 25, d_bt), (min(n - 1, c5 + 120), d_cab), (n + 10000, d_cab)]

    def off(t):
        for (ta, a), (tb, b) in zip(keys[:-1], keys[1:]):
            if ta <= t < tb:
                return ramp(t, ta, tb, a, b)
        return d_cab
    return off


def perceive(rb):
    P = rb.obs.points('agentview')
    cab = detect_cabinet(P)
    ck = detect_object(P, 'cookies')
    bt = detect_object(P, 'butter')
    return cab, ck, bt


def choose_ref(refs, cab, exclude=None, loo=False):
    best, bd = None, 1e9
    for i, r in refs.items():
        if exclude is not None and i in exclude:
            continue
        d = np.linalg.norm(r['cab'][:2] - cab['top_handle'][:2])
        if loo and d < 0.0005:
            continue
        if d < bd:
            best, bd = i, d
    return best, bd


def track(rb, ref, off, cfg, t_start=0, t_end=None):
    pos, rv, act = ref['pos'], ref['rv'], ref['act']
    n = len(act)
    t_end = n if t_end is None else min(t_end, n)
    t = t_start
    maxerr = 0.0
    while t < t_end and not rb.ended:
        k = min(cfg['chunk'], t_end - t)
        des = pos[t] + off(t)
        e = des - rb.pos
        maxerr = max(maxerr, float(np.linalg.norm(e)))
        Rdes = Rot.from_rotvec(rv[t]).as_matrix()
        er = Rot.from_matrix(Rdes @ rb.rot.T).as_rotvec()
        rows = []
        for i in range(k):
            a = act[t + i].copy()
            a[:3] = a[:3] + cfg['kp'] * e / 0.05
            a[3:6] = a[3:6] + cfg['kr'] * er / 0.5
            a[:6] = np.clip(a[:6], -1, 1)
            a[6] = 1.0 if a[6] > 0 else -1.0
            rows.append(a)
        rb.step(rows)
        t += k
        if cfg.get('progress_file'):
            try:
                with open(cfg['progress_file'], 'w') as fh:
                    fh.write(str(t))
            except Exception:
                pass
        if t % 100 < k:
            log(f't={t} pos={np.round(rb.pos,3)} des={np.round(pos[min(t,n-1)]+off(t),3)} err={np.linalg.norm(e):.4f} fingers={np.round(rb.obs.fingers,4)}')
    return t, maxerr


def finish_place(rb, d_cab, ref):
    """If the reference ended without task completion: lower butter into middle drawer and release."""
    if rb.ended:
        return
    p = rb.pos.copy()
    tgt = np.array([p[0], p[1], 0.70])
    log('finish_place: lowering to', np.round(tgt, 3))
    rb.move_to(tgt, grip=1, max_steps=60, vmax=0.4)
    if rb.ended:
        return
    rb.set_grip(-1, n=15)
    if rb.ended:
        return
    rb.move_to(rb.pos + [0, 0, 0.12], grip=-1, max_steps=40)


def main(ctx, cfg=None):
    cfg = dict(CFG, **(cfg or {}))
    t0 = time.time()
    os.makedirs('/workspace/output', exist_ok=True)
    summary = {}
    try:
        refs = load_refs()
        rb = Robot(ctx)
        if cfg.get('resume') is not None:
            plan = json.load(open(cfg['plan_file']))
            ref = refs[plan['ref']]
            d_cab, d_ck, d_bt = (np.array(plan[k]) for k in ('d_cab', 'd_ck', 'd_bt'))
            off = make_offset_fn(ref['ev'], len(ref['act']), d_cab, d_ck, d_bt)
            t, maxerr = track(rb, ref, off, cfg, t_start=int(cfg['resume']))
            log('tracking done t', t, 'ended', rb.ended, 'steps', rb.steps)
            finish_place(rb, d_cab, ref)
            return {'resumed': True, 'ended': rb.ended}
        log('instruction:', rb.obs.meta.get('instruction'), 'remaining', rb.obs.remaining)
        cab, ck, bt = perceive(rb)
        if cab is None or not cab['ok']:
            log('WARNING cabinet detection failed/odd', cab)
        log('cabinet', None if cab is None else {k: (np.round(v, 4).tolist() if isinstance(v, np.ndarray) else v) for k, v in cab.items()})
        log('cookies', ck, 'butter', bt)
        if cab is None:
            # fall back to the median demo cabinet
            cab = {'top_handle': np.median([r['cab'][:3] for r in refs.values()], 0)}
        rid, dist = choose_ref(refs, cab, cfg.get('exclude'), cfg.get('loo', False))
        ref = refs[rid]
        log('reference demo', rid, 'cab dist', round(dist, 4))
        d_cab = np.r_[cab['top_handle'][:2] - ref['cab'][:2], 0.0]
        if np.linalg.norm(d_cab) > cfg['max_cab_off']:
            d_cab = d_cab / np.linalg.norm(d_cab) * cfg['max_cab_off']

        def objoff(det, ref_xy):
            if det is None:
                return np.zeros(3)
            d = np.r_[det['xy'] - ref_xy, 0.0]
            nn = np.linalg.norm(d)
            return d if nn < cfg['max_obj_off'] else d / nn * cfg['max_obj_off']
        d_ck = objoff(ck, ref['obj'][:2])
        d_bt = objoff(bt, ref['obj'][2:4])
        log('offsets cab', np.round(d_cab, 4), 'ck', np.round(d_ck, 4), 'bt', np.round(d_bt, 4))
        off = make_offset_fn(ref['ev'], len(ref['act']), d_cab, d_ck, d_bt)
        summary.update(ref=rid, d_cab=d_cab.tolist(), d_ck=d_ck.tolist(), d_bt=d_bt.tolist())
        if cfg.get('plan_file'):
            with open(cfg['plan_file'], 'w') as fh:
                json.dump(summary, fh)
        if cfg.get('mode', 'fast') == 'fast':
            from follower import follow
            pf = cfg.get('progress_file')
            def prog(tau, ns):
                if pf:
                    try:
                        open(pf, 'w').write(f'{tau:.1f} {rb.steps}')
                    except Exception:
                        pass
            t, ns = follow(rb, ref, off, cfg.get('fcfg'), progress=prog)
            log('follow done tau', t, 'ended', rb.ended, 'steps', rb.steps)
        else:
            t, maxerr = track(rb, ref, off, cfg)
            log('tracking done t', t, 'maxerr', round(maxerr, 4), 'ended', rb.ended, 'steps', rb.steps)
        finish_place(rb, d_cab, ref)
        summary.update(steps=rb.steps, ended=rb.ended, task_complete=rb.obs.task_complete,
                       final_pos=rb.pos.tolist(), wall=time.time() - t0)
        log('SUMMARY', json.dumps(summary))
    except Exception as ex:
        log('CONTROLLER ERROR', repr(ex), traceback.format_exc())
        summary['error'] = repr(ex)
    finally:
        try:
            with open('/workspace/output/controller_log.txt', 'w') as fh:
                fh.write('\n'.join(LOG))
            with open('/workspace/output/summary.json', 'w') as fh:
                json.dump(summary, fh)
        except Exception:
            pass
    return summary

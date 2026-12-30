"""T17 ButterChocolateMiddleDrawer controller.

Demo-tracking: choose the expert demo whose frame-0 perceived layout is nearest, then replay its
actions as feedforward plus feedback that tracks the demo's TCP trajectory shifted by perceived
object offsets (drawer handle / butter / chocolate), ramped between task phases.
"""
import json
import os
import sys
import time
import traceback

import numpy as np
from scipy.spatial.transform import Rotation as Rot

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import obsparse as op  # noqa: E402
import perception as pc  # noqa: E402

WALL_LIMIT = 4500.0
WALL_MARGIN = 420.0
MAX_OFFSET = 0.05
OUT_DIR = '/workspace/output'
T0 = time.time()
LOG = []


def log(*a):
    s = ' '.join(str(x) for x in a)
    line = '[%7.1fs] %s' % (time.time() - T0, s)
    print(line, flush=True)
    LOG.append(line)


def save_log(extra=None):
    try:
        os.makedirs(OUT_DIR, exist_ok=True)
        with open(os.path.join(OUT_DIR, 't17_log.txt'), 'w') as f:
            f.write('\n'.join(LOG[-4000:]))
        if extra is not None:
            with open(os.path.join(OUT_DIR, 't17_summary.json'), 'w') as f:
                json.dump(extra, f, default=str, indent=1)
    except Exception:
        pass


def load_ref():
    z = np.load(os.path.join(HERE, 'ref.npz'))
    return {k: z[k] for k in z.files}


# ------------------------------------------------------------------ perception

def perceive(ctx, reply, ref):
    """Return dict of features (cab, choc, butter) and the method used."""
    jsons, blocks = op.reply_parts(reply)
    info = {}
    feats = None
    try:
        cands = op.collect_arrays(jsons, blocks)
        info['n_cands'] = len(cands)
        info['cand_shapes'] = [(str(l)[:80], list(a.shape), str(a.dtype)) for l, a in cands][:12]
        depth_m, dinfo = op.match_depth(cands, ref['depth0'])
        info['depth'] = dinfo
        rgb, rinfo = op.match_rgb(cands, ref['rgb0'])
        info['rgb'] = rinfo
        if depth_m is not None:
            P = pc.backproject(depth_m, ref['K'], ref['ext'])
            f = {}
            if rgb is not None:
                f['cab'], n = pc.cab_feature(P, rgb)
                f['cab_kind'] = 'cab_color'
            if rgb is None or f.get('cab') is None:
                f['cab'], n = pc.cab_feature(P, None)
                f['cab_kind'] = 'cab_geom'
            f['choc'], nc = pc.obj_feature(P, pc.CHOC_C, 0.44)
            f['choc_kind'] = 'choc'
            f['butter'], nb = pc.obj_feature(P, pc.BUTTER_C, 0.437)
            f['butter_kind'] = 'butter'
            info['counts'] = (n, nc, nb)
            if f['cab'] is not None:
                feats = f
                info['method'] = 'depth'
    except Exception as e:
        info['depth_error'] = repr(e)[:300]
        log('depth perception error', traceback.format_exc()[-800:])
    if feats is None:
        try:
            feats = perceive_by_pixels(ctx, jsons, ref, info)
            if feats is not None:
                info['method'] = 'pixel_to_position'
        except Exception as e:
            info['p2p_error'] = repr(e)[:300]
            log('pixel perception error', traceback.format_exc()[-800:])
    return feats, info


def _points_from_reply(reply, n):
    jsons, _ = op.reply_parts(reply)
    pts = []
    for j in jsons:
        for p, v in op.walk(j):
            if op._is_numlist(v) and len(v) == 3 and p and isinstance(p[-1], str):
                k = p[-1].lower()
                if any(h in k for h in ('world', 'position', 'point', 'xyz', 'pos')) and 'pixel' not in k:
                    pts.append(v)
    if len(pts) == n:
        return [np.array(v, float) for v in pts]
    # fallback: bare list of n triples (None for unknown depth)
    for j in jsons:
        for p, v in op.walk(j):
            if isinstance(v, list) and len(v) == n and all((x is None) or (op._is_numlist(x) and len(x) == 3) for x in v) \
                    and any(x is not None for x in v):
                return [np.array(x, float) if x is not None else np.full(3, np.nan) for x in v]
    # fallback: list of results with None entries
    res = None
    for j in jsons:
        for p, v in op.walk(j):
            if isinstance(v, list) and len(v) == n and all(isinstance(x, dict) for x in v):
                res = v
                break
        if res:
            break
    if res is None:
        return None
    out = []
    for d in res:
        got = None
        for p, v in op.walk(d):
            if op._is_numlist(v) and len(v) == 3 and p and isinstance(p[-1], str) and 'pixel' not in p[-1].lower() \
                    and p[-1].lower() not in ('k', 'intrinsic'):
                got = np.array(v, float)
                break
        out.append(got if got is not None else np.full(3, np.nan))
    return out


def perceive_by_pixels(ctx, jsons, ref, info):
    step_id = op.find_key(jsons, ('step_id', 'observation_step_id', 'obs_step_id'))
    if step_id is None:
        info['p2p'] = 'no step_id'
        return None
    masks = {'cab': pc.grid_mask(), 'choc': pc.grid_mask_obj(pc.CHOC_UV), 'butter': pc.grid_mask_obj(pc.BUTTER_UV)}
    P = np.full((256, 256, 3), np.nan)
    allpix = np.argwhere(masks['cab'] | masks['choc'] | masks['butter'])  # (v,u)
    t0 = time.time()
    for i in range(0, len(allpix), 32):
        chunk = allpix[i:i + 32]
        sel = [{'camera': 'agentview', 'u': float(u), 'v': float(v)} for v, u in chunk]
        r = ctx.call('arena_pixel_to_position', observation_step_id=step_id, selections=sel, depth_window_radius=0)
        pts = _points_from_reply(r, len(sel))
        if pts is None:
            info['p2p'] = 'unparsed reply'
            try:
                info['p2p_sample'] = str(r.get('content', [{}])[0].get('text', ''))[:400]
            except Exception:
                pass
            return None
        for (v, u), p in zip(chunk, pts):
            P[v, u] = p
        if time.time() - t0 > 240:
            break
    f = {}
    f['cab'], n = pc.cab_feature(P, None, masks['cab'])
    f['cab_kind'] = 'gcab_geom'
    f['choc'], nc = pc.obj_feature(P, pc.CHOC_C, 0.44, mask=masks['choc'])
    f['choc_kind'] = 'gchoc'
    f['butter'], nb = pc.obj_feature(P, pc.BUTTER_C, 0.437, mask=masks['butter'])
    f['butter_kind'] = 'gbutter'
    info['p2p_counts'] = (n, nc, nb)
    return f if f['cab'] is not None else None


# ------------------------------------------------------------------ planning

def choose_reference(ref, feats):
    """Pick nearest demo and per-object offsets (live feature - demo feature)."""
    nd = len(ref['lengths'])
    zero = np.zeros(2)
    if feats is None or feats.get('cab') is None:
        # central demo, no offsets
        F = ref['feat_cab_color']
        c = np.median(F, 0)
        i = int(np.argmin(np.linalg.norm(F - c, axis=1)))
        return i, dict(cab=zero, choc=zero, butter=zero), 'no-perception'
    Fc = ref['feat_' + feats['cab_kind']]
    dcab = feats['cab'][None] - Fc
    cost = np.linalg.norm(dcab, axis=1)
    dch = None
    if feats.get('choc') is not None:
        Fch = ref['feat_' + feats['choc_kind']]
        dch = feats['choc'][None] - Fch
        cost = cost + 0.5 * np.linalg.norm(dch, axis=1)
    i = int(np.argmin(cost))
    offs = {'cab': np.clip(dcab[i], -MAX_OFFSET, MAX_OFFSET)}
    offs['choc'] = np.clip(dch[i], -0.03, 0.03) if dch is not None else zero
    if feats.get('butter') is not None:
        db = feats['butter'] - ref['feat_' + feats['butter_kind']][i]
        offs['butter'] = np.clip(db, -0.03, 0.03) if np.linalg.norm(db) > 0.002 else zero
    else:
        offs['butter'] = zero
    # Sanity: a chocolate offset far beyond the demo spread is more likely a perception glitch.
    if np.linalg.norm(offs['choc']) > 0.025:
        log('chocolate offset large', offs['choc'], '-> halved')
        offs['choc'] = offs['choc'] * 0.5
    return i, offs, 'ok'


def offset_schedule(ev, T, offs):
    """Per-step xy offset of the tracked reference trajectory."""
    c1, o1, c2, o2, c3, o3 = [int(x) for x in ev]
    H, B, C = offs['cab'], offs['butter'], offs['choc']
    keys = [(0, H), (o1 + 10, H), (max(o1 + 11, c2 - 160), B), (c2 + 40, B), (max(c2 + 41, o2 - 60), H),
            (o2 + 15, H), (max(o2 + 16, c3 - 120), C), (c3 + 40, C), (max(c3 + 41, o3 - 80), H), (T + 200, H)]
    out = np.zeros((T + 200, 3))
    ts = np.array([k[0] for k in keys], float)
    for ax in range(2):
        vals = np.array([k[1][ax] for k in keys], float)
        out[:, ax] = np.interp(np.arange(T + 200), ts, vals)
    return out


# ------------------------------------------------------------------ main loop

class Robot:
    def __init__(self, ctx, ref):
        self.ctx = ctx
        self.ref = ref
        self.spec = None
        self.state = None
        self.ended = False
        self.success = False
        self.steps = 0
        self.call_times = []
        self.need_observe = False
        self.state_misses = 0
        self.bias_tool = None
        self.R0 = Rot.from_rotvec(ref['tcp'][0, 0, 3:6])

    def _flags(self, jsons):
        if op.find_flag(jsons, ('task_complete', 'task_success')):
            self.success = True
            self.ended = True
        if op.find_flag(jsons, ('episode_ended', 'episode_done')):
            self.ended = True

    def observe(self):
        r = self.ctx.call('arena_observe')
        jsons, _ = op.reply_parts(r)
        self._flags(jsons)
        self._update_state(jsons)
        return r

    def _update_state(self, jsons):
        if self.spec is None:
            return False
        prev = self.state['pos'] if self.state else None
        s = op.extract_state(jsons, self.spec, prev)
        if s is None:
            return False
        if prev is not None and np.linalg.norm(s['pos'] - prev) > 0.35:
            log('state jump rejected', s['pos'], prev)
            return False
        if s['rot'] is None and self.state is not None:
            s['rot'] = self.state.get('rot')
        if self.bias_tool is not None:
            Rc = s['rot'] if s['rot'] is not None else self.R0
            s['pos'] = s['pos'] - Rc.apply(self.bias_tool)
        self.state = s
        return True

    def step(self, rows):
        t = time.time()
        rows = [[float(np.clip(x, -1, 1)) for x in r] for r in rows]
        r = self.ctx.call('arena_step', actions=rows)
        self.call_times.append(time.time() - t)
        self.steps += len(rows)
        jsons, _ = op.reply_parts(r)
        self._flags(jsons)
        ok = self._update_state(jsons)
        if not ok:
            self.state_misses += 1
            if not self.ended:
                self.observe()
        return r


def main(ctx):
    summary = {'version': 'v1'}
    try:
        _main(ctx, summary)
    except Exception:
        log('FATAL', traceback.format_exc()[-2000:])
        summary['fatal'] = traceback.format_exc()[-2000:]
    finally:
        summary['wall'] = time.time() - T0
        save_log(summary)


def _main(ctx, summary):
    ref = load_ref()
    robot = Robot(ctx, ref)
    try:
        st = ctx.call('arena_status')
        sj, _ = op.reply_parts(st)
        log('arena_status:', json.dumps(sj, default=str)[:1500])
    except Exception as ex:
        log('arena_status failed', repr(ex)[:300])
    r0 = ctx.call('arena_observe')
    jsons, blocks = op.reply_parts(r0)
    try:
        txt = blocks[0].get('text', '')[:1500] if blocks and isinstance(blocks[0], dict) else ''
        log('observe[0] text head:', txt.replace('\n', ' ')[:1500])
        log('blocks:', [(b.get('type'), b.get('mimeType'), len(str(b.get('data', b.get('text', ''))))) for b in blocks if isinstance(b, dict)])
    except Exception:
        pass
    pos0 = ref['tcp'][0, 0, :3]
    rot0 = ref['tcp'][0, 0, 3:6]
    spec = op.discover_state(jsons, pos0, rot0, tol=0.01) or op.discover_state(jsons, pos0, rot0, tol=0.04)
    robot.spec = spec
    summary['state_spec'] = spec.describe() if spec else None
    log('state spec', summary['state_spec'])
    robot._flags(jsons)
    robot._update_state(jsons)
    if robot.state is not None:
        bias = robot.state['pos'] - pos0
        summary['pos_bias0'] = bias.tolist()
        if np.linalg.norm(bias) > 0.002:
            R0l = robot.state['rot'] if robot.state['rot'] is not None else robot.R0
            robot.bias_tool = R0l.inv().apply(bias)
            robot.state['pos'] = robot.state['pos'] - bias
            log('position bias at frame 0 (tool frame)', np.round(robot.bias_tool, 4).tolist())
        log('state0', robot.state['pos'], robot.state['rot'].as_rotvec() if robot.state['rot'] is not None else None,
            robot.state['fingers'])

    feats, pinfo = perceive(ctx, r0, ref)
    summary['perception'] = pinfo
    summary['feats'] = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in (feats or {}).items()}
    log('perception', json.dumps(pinfo, default=str)[:1500])
    log('feats', summary['feats'])

    di, offs, why = choose_reference(ref, feats)
    T = int(ref['lengths'][di])
    ev = ref['events'][di]
    A = ref['actions'][di, :T]
    TC = ref['tcp'][di, :T]
    sched = offset_schedule(ev, T, offs)
    summary.update(ref_demo=di, offsets={k: v.tolist() for k, v in offs.items()}, choose=why, T=T, events=ev.tolist())
    log('reference demo', di, 'T', T, 'events', ev.tolist(), 'offsets', {k: v.round(4).tolist() for k, v in offs.items()}, why)
    save_log(summary)

    closed_loop = robot.state is not None
    if not closed_loop:
        log('WARNING: no state parse -> open-loop replay of reference')
    Rref = Rot.from_rotvec(TC[:, 3:6])

    t = 0
    N = 1
    max_err = 0.0
    errs = []
    fails = 0
    checked_motion = False
    while t < T and not robot.ended:
        if closed_loop and not checked_motion and t >= 6:
            checked_motion = True
            moved = float(np.linalg.norm(robot.state['pos'] - pos0)) if robot.state is not None else 0.0
            expect = float(np.linalg.norm(TC[t, :3] - pos0))
            log('motion check: moved', round(moved, 4), 'expected', round(expect, 4))
            if moved < 0.3 * expect:
                r = robot.ctx.call('arena_observe')
                j2, _ = op.reply_parts(r)
                old = robot.spec.pos_path
                sp2 = op.discover_state(j2, TC[t, :3], TC[t, 3:6], tol=0.03, exclude=old)
                if sp2 is not None and sp2.pos_path != old:
                    robot.spec = sp2
                    robot.state = None
                    robot._update_state(j2)
                    log('re-discovered state spec', sp2.describe())
                else:
                    log('state does not move and no alternative -> open loop')
                    closed_loop = False
        # adaptive chunk size to respect the wall limit
        if len(robot.call_times) >= 5:
            per_call = float(np.mean(robot.call_times[-20:])) * (2.0 if robot.state_misses > 3 else 1.0)
            remaining = WALL_LIMIT - WALL_MARGIN - (time.time() - T0)
            need_steps = (T - t) + 60
            for n in (1, 2, 3, 4, 5, 8, 10, 15, 20):
                if need_steps / n * per_call < remaining:
                    break
            N = n
        n = min(N, T - t)
        kp = 1.0 if n == 1 else (0.6 if n <= 3 else 0.4)
        corr = np.zeros(6)
        if closed_loop and robot.state is not None:
            tgt = TC[t, :3] + sched[t]
            e = tgt - robot.state['pos']
            en = float(np.linalg.norm(e))
            errs.append(en)
            max_err = max(max_err, en)
            corr[:3] = np.clip(kp * e / 0.05, -0.6, 0.6)
            if robot.state['rot'] is not None:
                re = (Rref[t] * robot.state['rot'].inv()).as_rotvec()
                if np.linalg.norm(re) < 0.6:
                    corr[3:6] = np.clip(0.5 * kp * re / 0.5, -0.3, 0.3)
            if t % 50 == 0:
                log('t', t, 'N', n, 'err_mm', np.round(e * 1000, 1).tolist(), 'rot_err', np.round(corr[3:6], 3).tolist(),
                    'fing', None if robot.state['fingers'] is None else np.round(robot.state['fingers'], 4).tolist())
        rows = []
        for j in range(n):
            a = A[t + j].copy()
            a[:6] = a[:6] + corr
            rows.append(a.tolist())
        try:
            robot.step(rows)
        except Exception as ex:
            log('step error at t', t, repr(ex)[:500])
            # check whether the episode is over
            try:
                robot.observe()
            except Exception as ex2:
                log('observe after step error failed', repr(ex2)[:300])
                robot.ended = True
            fails += 1
            if fails >= 4:
                log('too many step errors, aborting')
                break
            if not robot.ended:
                time.sleep(0.5)
                continue
        fails = 0
        t += n
        if (t // n) % 40 == 0:
            save_log(dict(summary, t=t, max_err=max_err))
    summary.update(t_end=t, steps=robot.steps, success_flag=robot.success, ended=robot.ended, max_err=max_err,
                   mean_call=float(np.mean(robot.call_times)) if robot.call_times else None, state_misses=robot.state_misses)
    log('reference done: t', t, 'steps', robot.steps, 'success', robot.success, 'ended', robot.ended, 'max_err', max_err)

    # Settle: hold still with gripper open, letting objects come to rest.
    k = 0
    while not robot.ended and k < 6 and (WALL_LIMIT - WALL_MARGIN - (time.time() - T0)) > 30:
        try:
            robot.step([[0, 0, 0, 0, 0, 0, -1]] * 5)
        except Exception as ex:
            log('settle step error', repr(ex)[:300])
            break
        k += 1
    summary.update(final_success_flag=robot.success, final_ended=robot.ended, steps=robot.steps)
    log('final: success', robot.success, 'ended', robot.ended, 'steps', robot.steps)

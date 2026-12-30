"""T18 ChocolateButterCabinet controller: move chocolate, then butter, from cabinet1 (y<0) to cabinet2 (y>0)."""
import os
import sys
import traceback
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from robot import Robot, Logger, EpisodeEnded          # noqa: E402
from geometry import wrist_extrinsic                    # noqa: E402
import perception as pc                                 # noqa: E402

Z_TRAVEL = 0.92       # transport height (bottle distractor top ~0.81)
Z_HOVER = 0.90        # wrist inspection height over cabinet1
Z_APPROACH = 0.74     # fast approach height before the slow contact descent
Z_CONTACT_GOAL = 0.666  # aim slightly below the contact height (~0.673-0.677)
PLACE_DY = 0.050      # chocolate at +dy, butter at -dy from cabinet2 centre
HOVER_DX = -0.04      # wrist camera sits +0.05 in x of the TCP; keep cabinet clear of finger occlusion
MIN_HOLD_OPENING = 0.012


def _uniform_band(step=3, rows=(82, 156)):
    vs, us = np.mgrid[rows[0]:rows[1]:step, 0:256:step]
    return np.stack([us.ravel(), vs.ravel()], 1)


def _cab_ok(c):
    return c is not None and not c.get('default') and c.get('n', 0) >= 15 and c.get('width', 0) > 0.08


def detect_cabinets(R, log):
    o = R.observe()
    log('obs: step_id', o.step_id, 'state', None if o.state is None else
        (np.round(o.state['pos'], 3).tolist(), o.state.get('src')), 'n_images', getattr(o, 'n_images', None),
        'agent', None if o.agent_rgb is None else o.agent_rgb.shape,
        'wrist', None if o.wrist_rgb is None else o.wrist_rgb.shape,
        'adepth', o.agent_depth is not None, 'wdepth', o.wrist_depth is not None)
    if o.state is None:
        log('observe metas head:', str(o.metas)[:1500])
    uv = pc.agent_sample_pixels(o.agent_rgb) if o.agent_rgb is not None else _uniform_band()
    cabs = {}
    for force_local in (False, True):
        P = R.points(o, 'agentview', uv, force_local=force_local)
        if P is None:
            continue
        cabs = pc.cabinets_from_points(P)
        log('cabinets (local=%s)' % force_local, cabs)
        if _cab_ok(cabs.get('c1')) and _cab_ok(cabs.get('c2')):
            break
        if o.agent_depth is None:
            break
    return cabs


def default_cab(side):
    # Mean layout of the demonstrations; only used if perception failed completely.
    return dict(cx=0.0, cy=-0.19 if side == 'c1' else 0.29, width=0.0, n=0, xlen=0.0, default=True)


def wrist_cloud(R, cab, log, margin=0.03, step=3):
    o = R.observe()
    st = o.state or R.state
    E = wrist_extrinsic(st['pos'], st.get('rotvec'))
    uv = pc.wrist_sample_pixels(E, cab, step=step, margin=margin)
    P = R.points(o, 'wrist', uv)
    return P


def refine_cab(P, cab, side, log):
    """Re-estimate a cabinet from wrist points (whole top visible from the hover)."""
    if P is None:
        return cab
    Q = P[np.all(np.isfinite(P), 1)]
    Q = Q[(np.abs(Q[:, 0] - cab['cx']) < 0.25) & (np.abs(Q[:, 1] - cab['cy']) < 0.22)]
    if side == 'c1':
        Q = Q[Q[:, 1] < -0.02]
    else:
        Q = Q[Q[:, 1] > 0.02]
    r = pc.cabinets_from_points(Q).get(side)
    if r is None:
        log('refine', side, 'failed')
        return cab
    d = np.hypot(r['cx'] - cab['cx'], r['cy'] - cab['cy'])
    log('refine', side, 'wrist estimate cx %.3f cy %.3f width %.3f xlen %.3f (shift %.3f)' % (r['cx'], r['cy'], r['width'], r['xlen'], d))
    if _cab_ok(r) and (d < 0.05 or not _cab_ok(cab)):
        r = dict(r)
        # keep the larger-coverage estimate per axis
        out = dict(cab)
        out.update(cy=r['cy'], width=r['width'], n=r['n'], default=False)
        if r['xlen'] > 0.2:
            out['cx'] = r['cx']
        return out
    return cab


def inspect_cabinet1(R, c1, log, tries=2):
    """Hover over cabinet1, return (objects dict, refined c1)."""
    best = {}
    for t in range(tries):
        hover = np.array([c1['cx'] + HOVER_DX, c1['cy'], Z_HOVER])
        R.move_to(hover, tol=0.004, vtol=0.0012, max_steps=90, label='hover1')
        R.hold(2)
        margin = 0.03 if _cab_ok(c1) else 0.10
        P = wrist_cloud(R, c1, log, margin=margin)
        if P is None:
            log('no wrist points available; RGB fallback')
            return rgb_objects(R, c1, log), c1
        moved = 0.0
        if not _cab_ok(c1):
            c1n = refine_cab(P, c1, 'c1', log)
            moved = np.hypot(c1n['cx'] - c1['cx'], c1n['cy'] - c1['cy'])
            c1 = c1n
        ob = pc.objects_from_points(P, c1)
        log('objects', {k: (np.round(v, 4).tolist() if isinstance(v, np.ndarray) else v) for k, v in ob.items()})
        best = ob
        if moved < 0.03 and ('choc' in ob or 'butter' in ob or ob.get('n_obj_pts', 0) < 5):
            return ob, c1
    return best, c1


def rgb_objects(R, c1, log):
    try:
        import rgbfallback
        o = R.obs
        if o is None or o.wrist_rgb is None:
            return {}
        st = o.state or R.state
        E = wrist_extrinsic(st['pos'], st.get('rotvec'))
        comps = rgbfallback.wrist_objects_rgb(o.wrist_rgb, E, c1)
        log('rgb comps', [(c['area'], np.round(c['c'], 3).tolist()) for c in comps[:4]])
        comps = [c for c in comps if c['area'] >= 150]
        if not comps:
            return {}
        return {'any': comps[0]['c'], 'n_obj_pts': len(comps)}
    except Exception as ex:
        log('rgb fallback failed', repr(ex))
        return {}


def pick(R, xy, label, log):
    xy = np.asarray(xy, float)
    R.grip_cmd = -1.0
    if R.opening is not None and R.opening < 0.07:
        R.set_gripper(False, 10)
    R.move_to([xy[0], xy[1], max(R.pos[2], Z_APPROACH + 0.06)], tol=0.006, vtol=0.003, max_steps=80, label=label + '-above')
    R.move_to([xy[0], xy[1], Z_APPROACH], tol=0.004, vtol=0.002, max_steps=60, label=label + '-approach')
    R.descend_contact(xy, Z_CONTACT_GOAL, max_steps=60, label=label)
    R.set_gripper(True, 8)
    R.move_to([R.pos[0], R.pos[1], Z_TRAVEL], tol=0.012, vtol=0.01, max_steps=70, label=label + '-lift')
    op = R.opening
    ok = (op is None) or (op > MIN_HOLD_OPENING)
    log('pick', label, 'opening', op, 'holding', ok)
    return ok


def place(R, xy, label, log):
    xy = np.asarray(xy, float)
    R.move_to([xy[0], xy[1], Z_TRAVEL], tol=0.008, vtol=0.004, max_steps=90, label=label + '-over')
    R.move_to([xy[0], xy[1], Z_APPROACH + 0.01], tol=0.004, vtol=0.002, max_steps=60, label=label + '-approach')
    R.descend_contact(xy, Z_CONTACT_GOAL, max_steps=60, label=label)
    R.set_gripper(False, 10)
    R.move_to([R.pos[0], R.pos[1], Z_TRAVEL], tol=0.012, vtol=0.01, max_steps=70, label=label + '-retreat')


def run(R, log):
    R.status()
    cabs = detect_cabinets(R, log)
    S = dict(cabs=cabs, c1=cabs.get('c1') or default_cab('c1'), c2=cabs.get('c2') or default_cab('c2'),
             placed=[], fails=0, c2_checked=False)
    if R.state is None:
        log('FATAL: no proprioceptive state parsed; aborting motion')
        return
    log('start pos', np.round(R.pos, 3), 'rotvec', np.round(R.rotvec, 3), 'opening', R.opening)
    # 1. lift straight up (gripper starts between the cabinets next to a bottle)
    R.grip_cmd = -1.0
    p0 = R.pos.copy()
    R.move_to([p0[0], p0[1], Z_TRAVEL], tol=0.015, vtol=0.02, max_steps=60, label='lift0')
    set_targets(S)
    errors = 0
    for it in range(7):
        try:
            res = iteration(R, S, log)
        except EpisodeEnded:
            raise
        except Exception:
            errors += 1
            log('iteration exception:\n' + traceback.format_exc())
            if errors >= 3 or R.state is None:
                break
            try:
                R.set_gripper(False, 10)
                R.move_to([R.pos[0], R.pos[1], Z_TRAVEL], tol=0.015, vtol=0.02, max_steps=60, label='recover')
            except EpisodeEnded:
                raise
            except Exception:
                pass
            continue
        if res == 'stop':
            break
    log('finished loop; placed', S['placed'], 'steps', R.steps)


def set_targets(S):
    c2 = S['c2']
    S['targets'] = {'choc': np.array([c2['cx'], c2['cy'] + PLACE_DY]),
                    'butter': np.array([c2['cx'], c2['cy'] - PLACE_DY])}


def iteration(R, S, log):
    placed = S['placed']
    ob, S['c1'] = inspect_cabinet1(R, S['c1'], log)
    if 'any' in ob:
        ob['choc' if 'choc' not in placed else 'butter'] = ob['any']
    cand = [k for k in ('choc', 'butter') if k in ob]
    if not cand:
        log('no object left on cabinet1; placed=', placed)
        return 'stop'
    name = cand[0]
    if name in placed:
        other = 'butter' if name == 'choc' else 'choc'
        name = other if other not in placed else name
    ok = pick(R, ob[cand[0]], name, log)
    if not ok:
        S['fails'] += 1
        R.set_gripper(False, 10)
        if S['fails'] >= 4:
            log('too many failed grasps')
            return 'stop'
        return 'retry'
    if not S['c2_checked'] and not _cab_ok(S['cabs'].get('c2')):
        # agentview failed for cabinet2: look at it with the wrist camera on the way
        S['c2_checked'] = True
        c2 = S['c2']
        R.move_to([c2['cx'] + HOVER_DX, c2['cy'], Z_TRAVEL], tol=0.005, vtol=0.0015, max_steps=100, label='hover2')
        R.hold(2)
        S['c2'] = refine_cab(wrist_cloud(R, c2, log, margin=0.10), c2, 'c2', log)
        set_targets(S)
    slot = name
    if slot in placed:
        free = [k for k in ('choc', 'butter') if k not in placed]
        slot = free[0] if free else slot
    place(R, S['targets'][slot], name, log)
    placed.append(slot)
    log('placed', name, 'in slot', slot, 'steps', R.steps)
    return 'ok'


def main(ctx):
    log = Logger()
    R = Robot(ctx, log)
    try:
        run(R, log)
    except EpisodeEnded:
        log('episode ended (steps %d, success flag %s)' % (R.steps, R.success))
    except Exception:
        log('controller exception:\n' + traceback.format_exc())
    log('main returns; steps', R.steps)

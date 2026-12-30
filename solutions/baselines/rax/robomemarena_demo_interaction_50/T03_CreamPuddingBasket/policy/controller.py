"""T03_CreamPuddingBasket controller: cream into the near basket, then chocolate into the same basket.

Pipeline (state machine):
  PERCEIVE  : home wrist view -> cream/choc xy (depth+colour), table z; agentview depth -> basket centre.
              fail (object missing) -> move to HOME_VIEW / scan nominal area and retry (max 3), else use nominal.
  PICK(obj) : approach above, refine from close view, descend, close, lift; verify fingers not closed.
              fail -> open, rescan from SCAN view above last xy (or home view), retry (max 5 per object).
  PLACE     : carry at CARRY_Z to basket centre, descend to RELEASE_Z, open, retreat. Lost-in-transport -> rescan.
  VERIFY    : after cream: look from home view; cream still on table -> PICK(cream) again.
              after choc: episode ends on success; if not, rescan, re-pick whatever is still on the table.
Episode end (success or step limit) raises EpisodeEnded -> main returns.
"""
import os, sys, time, traceback
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from robot import Robot, log, EpisodeEnded, LOG  # noqa: E402
import task  # noqa: E402

VERSION = 'v5'
T_START = time.time()
BASKET_CACHE = {}
OPTIONAL_VIEW_DEADLINE_S = 3000  # skip optional verification views after this much wall time (limit 4500 incl. startup)


def find(rb, name, last_xy):
    """Locate `name` on the table; returns detection or None."""
    views = []
    if last_xy is not None:
        views.append(('scan', last_xy))
    views += [('home', None), ('nominal', task.NOMINAL[name])]
    for kind, xy in views:
        d = task.go_view(rb, xy)
        if d.get(name) is not None:
            return d[name], d
    return None, None


def run(rb):
    t0 = time.time()
    rb.observe()
    f = np.abs(rb.fingers)
    if rb.pos[2] > 0.5 and np.all(f > task.MIN_FINGER) and np.all(f < 0.034):
        log('start/restart while holding an object -> place it first', np.round(f, 4).tolist())
        rb.grip = 1.0
        rb.move_to([rb.pos[0], rb.pos[1], task.CARRY_Z], tol=0.02, max_steps=80)
        task.place(rb, task.DEFAULT_BASKET)
        task.go_view(rb)
    d = task.perceive(rb)
    if d.get('cream') is None or d.get('choc') is None or d.get('basket') is None:
        d2 = task.go_view(rb)
        for k in ('cream', 'choc', 'basket'):
            if d.get(k) is None:
                d[k] = d2.get(k)
    table_z = d['table_z'] if abs(d['table_z'] - task.DEFAULT_TABLE_Z) < 0.03 else task.DEFAULT_TABLE_Z
    bxy = BASKET_CACHE.get('xy')
    if bxy is None:
        b = d.get('basket')
        if b is not None and abs(b[2] - task.BASKET_RIM_Z) < 0.012 and \
                np.linalg.norm(np.asarray(b[:2]) - np.asarray(task.DEFAULT_BASKET)) < 0.03:
            bxy = (b[0], b[1])
            BASKET_CACHE['xy'] = bxy
        else:
            log('basket detection missing/implausible', b, '-> default')
            bxy = task.DEFAULT_BASKET
    log(VERSION, 'table_z', round(table_z, 4), 'basket', np.round(bxy, 4).tolist())
    dets = {'cream': d.get('cream'), 'choc': d.get('choc')}
    last = {k: (None if v is None else v['xy']) for k, v in dets.items()}

    for rnd in range(4):
        for name in ('cream', 'choc'):
            tries = 0
            while tries < 5:
                det = dets.get(name)
                if det is None:
                    det, dd = find(rb, name, last[name])
                    if det is None:
                        log(f'{name}: not found on table (round {rnd}); assuming placed')
                        break
                last[name] = det['xy']
                tries += 1
                log(f'== {name} attempt {tries} round {rnd} steps={rb.steps} t={time.time()-t0:.0f}s')
                if task.pick(rb, name, det, table_z):
                    if task.place(rb, bxy):
                        # verify it left the table
                        dets[name] = None
                        if time.time() - T_START > OPTIONAL_VIEW_DEADLINE_S:
                            log(f'{name}: skipping verify view (wall {time.time()-T_START:.0f}s)')
                            break
                        dv = task.go_view(rb)
                        if dv.get(name) is None:
                            log(f'{name}: verified not on table')
                            break
                        log(f'{name}: still on table after place')
                        dets[name] = dv[name]
                        continue
                # failed grasp or lost in transport: rescan
                rb.hold(task.OPEN_STEPS, grip=-1)
                dets[name] = None
        # both believed placed; success ends the episode. If we are still here, re-check.
        log(f'round {rnd} done steps={rb.steps}; episode not ended -> rescan')
        dv = task.go_view(rb)
        dets = {'cream': dv.get('cream'), 'choc': dv.get('choc')}
        if dets['cream'] is None and dets['choc'] is None:
            # nothing visible on table; maybe choc placed before cream-order issue: re-place nothing; idle
            log('nothing on table but not complete; holding')
            rb.hold(20)
    log('rounds exhausted; holding until episode end')
    while True:
        rb.hold(100)


def main(ctx):
    os.makedirs('/workspace/output', exist_ok=True)
    rb = Robot(ctx)
    failures = 0
    try:
        while failures < 30:
            try:
                run(rb)
                return
            except EpisodeEnded as e:
                log('episode ended:', e, 'steps', rb.steps)
                return
            except Exception:
                failures += 1
                log('ERROR', failures, traceback.format_exc())
                time.sleep(min(5, failures))
                try:
                    rb.observe()
                    if rb.obs['ended']:
                        return
                except Exception:
                    time.sleep(1)
    finally:
        try:
            with open('/workspace/output/controller_log.txt', 'w') as f:
                f.write('\n'.join(LOG))
        except Exception:
            pass

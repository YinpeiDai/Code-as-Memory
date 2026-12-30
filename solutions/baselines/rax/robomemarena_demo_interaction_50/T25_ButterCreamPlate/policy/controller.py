"""T25_ButterCreamPlate controller: butter then cream from plate1 to plate2.

Perception: agentview depth + colour (perception.py). Motion: closed-loop Cartesian
moves (robot.py). Each pick is verified by finger width; each place by re-detection.
"""
import os
import sys
import time
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from perception import cloud, detect, detect_any, grasp_point, TABLE_Z  # noqa: E402
from robot import Robot  # noqa: E402

LOG_PATH = '/workspace/output/controller_log.txt'
TRAVEL_Z = 0.57
HELD_MIN_WIDTH = 0.010     # finger opening (m) above which an object is held
PLATE_EXCL_R = 0.075       # pixels near plate2 are ignored when looking for items to pick
PLACE_Z = {'butter': 0.50, 'cream': 0.515}
T0 = time.time()
WALL_BUDGET = 2700.0  # controller seconds; env setup (~470 s) happens before


def log(*a):
    msg = '[%7.1fs] ' % (time.time() - T0) + ' '.join(str(x) for x in a)
    print(msg)
    try:
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
        with open(LOG_PATH, 'a') as f:
            f.write(msg + '\n')
    except Exception:
        pass


def perceive(rb, plate2=None):
    rb.observe()
    P = cloud(rb.meta, rb.imgs)
    rgb = rb.imgs[('agentview', 'rgb')]
    if plate2 is not None:
        # hide everything around plate2 so already-placed items are not re-picked
        with np.errstate(invalid='ignore'):
            near = np.hypot(P[..., 0] - plate2[0], P[..., 1] - plate2[1]) < PLATE_EXCL_R
        P = P.copy()
        P[near] = np.nan
    d = detect(rgb, P)
    if os.environ.get('CTRL_NORED') and plate2 is not None:
        d['butter'] = None  # dev-only fault injection: exercise the fallback detector
    return d, P


def find_plate2(d):
    """Plate2 = white blob farthest (in y) from the items on plate1."""
    plates = d.get('plates') or []
    items = [d[k]['xyz'] for k in ('butter', 'cream') if d.get(k)]
    if not plates:
        return None
    ref = np.mean(items, 0) if items else np.array([0.2, -0.2, TABLE_Z])

    def score(p):
        return np.hypot(*(p['xyz'][:2] - ref[:2])) + 0.0002 * p['n']
    best = max(plates, key=score)
    return best['xyz']


def detect_on_plate2(rb, plate2, name):
    """Return (on_plate, det) for item `name` within the plate2 neighbourhood."""
    rb.observe()
    P = cloud(rb.meta, rb.imgs)
    with np.errstate(invalid='ignore'):
        far = np.hypot(P[..., 0] - plate2[0], P[..., 1] - plate2[1]) > 0.09
    P = P.copy(); P[far] = np.nan
    d = detect(rb.imgs[('agentview', 'rgb')], P)
    det = d.get(name)
    return det is not None, det


GOOD_WIDTH = 0.020   # held box width ~0.038 flat butter, ~0.027 butter on edge, ~0.043 cream
GOOD_WIDTH_DIAG = 0.010  # diagonal grasps legitimately settle at ~0.017


FAULT = {'n': int(os.environ.get('CTRL_FAULT', '0'))}  # dev only: offset the first N picks


def choose_strategy(name, det, other, attempt):
    """Return (yaw, close_steps, y_shift).

    Fingers close along world y at yaw 0.  When the neighbouring box is close (tight
    layout) use the expert's diagonal grasp (yaw -45, fully open): the finger line then
    passes beside the neighbour's corner instead of landing on it.  Retries alternate.
    """
    x, y, _ = grasp_point(name, det)
    tight = False
    if other is not None:
        ox, oy, _ = grasp_point('cream' if name == 'butter' else 'butter', other)
        dy, dx = oy - y, ox - x
        tight = abs(dy) < 0.056 and abs(dx) < 0.07
    diag = tight if attempt % 2 == 0 else (not tight)
    if diag:
        return -np.pi / 4, 0, 0.0
    return 0.0, (3 if name == 'butter' else 2), 0.0


def pick(rb, det, name, other=None, attempt=0):
    x, y, z = grasp_point(name, det)
    yaw, k, shift = choose_strategy(name, det, other, attempt)
    y += shift
    if FAULT['n'] > 0:
        FAULT['n'] -= 1
        y += 0.03
        log('  FAULT INJECTION: y offset +0.03')
    log(f'pick {name} at ({x:.3f},{y:.3f}) z={z:.3f} ztop={det["ztop"]:.3f} n={det["n"]} yaw={np.degrees(yaw):.0f} k={k}')
    rb.move_to([x, y, TRAVEL_Z], yaw=yaw, grip=0.0, max_steps=90, vmax=0.6, tol=0.006)
    rb.set_opening(k)
    rb.move_to([x, y, z + 0.04], yaw=yaw, grip=0.0, max_steps=60, vmax=0.4, tol=0.004)
    rb.move_to([x, y, z], yaw=yaw, grip=0.0, max_steps=40, vmax=0.2, tol=0.003)
    stalled = rb.pos[2] > z + 0.007
    if stalled:
        log(f'  descent stalled at z={rb.pos[2]:.3f} (target {z:.3f}); aborting this grasp')
        rb.move_to([x, y, TRAVEL_Z], yaw=yaw, grip=0.0, max_steps=60, vmax=0.4, tol=0.01)
        return False
    rb.hold(12, 1.0)
    w_closed = rb.finger
    if w_closed < (GOOD_WIDTH_DIAG if abs(yaw) > 0.1 else GOOD_WIDTH):
        log(f'  poor grasp width {w_closed:.4f}; reopening')
        rb.hold(10, -1.0)
        rb.move_to([x, y, TRAVEL_Z], yaw=yaw, grip=-1, max_steps=60, vmax=0.5, tol=0.01)
        return False
    rb.move_to([x, y, TRAVEL_Z], yaw=yaw, grip=1, max_steps=70, vmax=0.4, tol=0.008)
    w = rb.finger
    held = w > HELD_MIN_WIDTH
    log(f'  closed width {w_closed:.4f} after lift {w:.4f} held={held} steps={rb.steps}')
    return held


def place(rb, plate2, name):
    x, y = plate2[:2]
    yaw = rb.yaw()
    for i, z_tr in enumerate((TRAVEL_Z, 0.65, 0.53)):
        rb.move_to([x, y, z_tr], yaw=yaw, grip=1, max_steps=100, vmax=0.6, tol=0.006)
        exy = float(np.hypot(rb.pos[0] - x, rb.pos[1] - y))
        if exy < 0.02 or rb.success or rb.ended:
            break
        log(f'  transport did not reach plate2 (xy err {exy:.3f} at {rb.pos.round(3).tolist()}); retry {i}')
        yaw = 0.0
    if rb.finger < HELD_MIN_WIDTH:
        log('  dropped during transport, width', rb.finger)
        return False
    rb.move_to([x, y, PLACE_Z[name]], yaw=yaw, grip=1, max_steps=60, vmax=0.3, tol=0.004)
    if rb.success:
        return True
    rb.hold(10, -1.0)
    rb.move_to([x, y, TRAVEL_Z + 0.03], yaw=yaw, grip=-1, max_steps=50, vmax=0.4, tol=0.01)
    return True


def fallback_butter(rb, plate2, cream):
    """Butter not found by colour: take the largest other raised blob away from cream and plate2."""
    try:
        rb.observe()
        P = cloud(rb.meta, rb.imgs)
        ex = [(plate2[0], plate2[1], 0.09)]
        if cream is not None:
            ex.append((cream['xyz'][0], cream['xyz'][1], 0.04))
        det = detect_any(rb.imgs[('agentview', 'rgb')], P, ex)
        if det is None:
            return None
        det = dict(det)
        det['xmed_all'] = float(det['xyz'][0]) + 0.017  # grasp at the top-face centre
        return det
    except Exception:
        log('fallback error', traceback.format_exc())
        return None


def park(rb, plate2):
    """Move the arm out of the agentview line of sight of the table objects."""
    rb.move_to([0.0, plate2[1] - 0.15, 0.65], yaw=0.0, grip=-1, max_steps=60, vmax=0.6, tol=0.02)


def run(ctx):
    rb = Robot(ctx, log=log)
    log('start', rb.meta.get('instruction'), 'remaining', rb.remaining)
    d, _ = perceive(rb)
    plate2 = find_plate2(d)
    log('initial', {k: (v['xyz'].round(3).tolist() if isinstance(v, dict) else v) for k, v in d.items() if k != 'plates'},
        'plates', [(p['xyz'].round(3).tolist(), p['n']) for p in d.get('plates', [])], 'plate2', plate2)
    if plate2 is None:
        plate2 = np.array([0.18, 0.12, TABLE_Z])
        log('WARNING plate2 not found, using default')

    for name in ('butter', 'cream'):
        done = False
        for attempt in range(6):
            if rb.ended or rb.success:
                break
            dd, _ = perceive(rb, plate2)
            det = dd.get(name)
            if det is None:
                on, det2 = detect_on_plate2(rb, plate2, name)
                log(f'{name} not found off-plate2; on plate2={on}')
                if on:
                    done = True
                    break
                if name == 'butter':
                    det = fallback_butter(rb, plate2, dd.get('cream'))
                    if det is not None:
                        log('  fallback butter blob at', det['xyz'].round(3).tolist(), 'n', det['n'])
                        other = dd.get('cream')
                        if pick(rb, det, name, other, attempt) and place(rb, plate2, name):
                            if rb.success:
                                done = True
                                break
                            park(rb, plate2)
                            on, det2 = detect_on_plate2(rb, plate2, name)
                            log(f'{name} placed (fallback); on plate2={on}')
                            if on:
                                done = True
                                break
                        else:
                            rb.hold(10, -1.0)
                            park(rb, plate2)
                        continue
                # move arm out of view and retry
                rb.move_to([0.0, 0.0, 0.65], yaw=0.0, grip=-1, max_steps=60, vmax=0.6, tol=0.02)
                continue
            if time.time() - T0 > WALL_BUDGET:
                log('wall budget exhausted'); break
            other = dd.get('cream' if name == 'butter' else 'butter')
            if not pick(rb, det, name, other, attempt):
                rb.hold(10, -1.0)
                park(rb, plate2)
                continue
            if not place(rb, plate2, name):
                continue
            if rb.success:
                done = True
                break
            park(rb, plate2)
            on, det2 = detect_on_plate2(rb, plate2, name)
            log(f'{name} placed; on plate2={on}', None if det2 is None else det2['xyz'].round(3).tolist())
            if on:
                done = True
                break
        log(f'{name} done={done} success={rb.success} steps={rb.steps} remaining={rb.remaining}')
        if rb.success or rb.ended:
            break
    if not rb.success and not rb.ended:
        # Final settle: hold still a few steps to let the scorer register.
        rb.hold(10, -1.0)
    log('END success', rb.success, 'ended', rb.ended, 'steps', rb.steps)
    return rb.success


def main(ctx):
    try:
        run(ctx)
    except Exception:
        log('EXCEPTION', traceback.format_exc())

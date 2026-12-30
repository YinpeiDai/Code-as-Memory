"""T09 controller: butter -> frypan, pour sauce twice over it, sauce bottle -> bowl drainer.

Pipeline (each step verifies its result; failures retry with re-perception):
  perceive -> butter_pick -> butter_place -> sauce_pick -> pour x2 -> drainer_place -> done
"""
import sys, os, time, traceback, json
import numpy as np
from scipy.spatial.transform import Rotation as R
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib, percep
from lib import log, DOWN

VERSION = 'v2'
# --- tunables (offline-calibrated on 50 demos; live-tested ranges noted in memory/PROGRESS.md)
SAUCE_BIAS = np.array([-0.0032, -0.0116])      # demo grasp - perceived bottle xy
PAN_BIAS = np.array([0.0316, -0.0834])         # demo release - pan cluster mean xy
BUTTER_BIAS = np.array([0.009, 0.003])
BUTTER_GRASP_Z = 0.433
BUTTER_RELEASE_Z = 0.50   # v1: demo used 0.643 (21cm drop) -> butter bounced out 2/2
SAUCE_GRASP_Z = 0.468
SAFE_Z = 0.80
POUR_Z = 0.725
POUR_ANGLE = -0.78   # rad about world y


def perceive(rb):
    o = rb.observe()
    P, v = percep.cloud_from(o.images[('agentview', 'depth')], o.K['agentview'],
                             o.poses['agentview']['position_m'], o.poses['agentview']['quaternion_wxyz'])
    s = percep.scene(P, v)
    res = {'table_z': s['table_z']}
    if s['sauce_o'] is not None:
        res['sauce'] = percep.bottle_xy(s['sauce_o']) + SAUCE_BIAS
    if s['pan_o'] is not None:
        res['pan'] = s['pan_o']['mean'][:2] + PAN_BIAS
    if s['butter_o'] is not None:
        res['butter'] = s['butter_o']['mean'][:2] + BUTTER_BIAS
    if s['drainer_o'] is not None:
        d = s['drainer_o']
        res['drainer'] = d['mean'][:2]
        res['drainer_box'] = [d['xmin'], d['xmax'], d['ymin'], d['ymax'], d['zmax']]
    log('perceive', {k: (np.round(v, 3).tolist() if hasattr(v, '__len__') else round(v, 3)) for k, v in res.items()})
    return res


def butter_pick(rb, sc):
    bx, by = sc['butter']
    rb.move_to([bx, by, 0.60], grip=-1, tol=0.01, max_steps=150)
    rb.move_to([bx, by, BUTTER_GRASP_Z], grip=-1, tol=0.004, max_steps=120, gain=0.8)
    rb.gripper(1, 25)
    rb.move_to([bx, by, SAFE_Z], tol=0.02, max_steps=120)
    f = rb.fingers
    ok = (f[0] - f[1]) > 0.01
    log('butter_pick fingers', np.round(f, 4), 'ok', ok)
    return ok


def butter_place(rb, sc):
    px, py = sc['pan']
    rb.move_to([px, py, SAFE_Z], tol=0.01, max_steps=150)
    rb.move_to([px, py, 0.58], tol=0.008, max_steps=100)
    rb.move_to([px, py, BUTTER_RELEASE_Z], tol=0.004, max_steps=100, gain=0.6)
    rb.hold(5)
    rb.gripper(-1, 20)
    rb.move_to([px, py, BUTTER_RELEASE_Z + 0.06], tol=0.01, max_steps=60, gain=0.4, vmax=0.4)
    rb.move_to([px, py, SAFE_Z], tol=0.02, max_steps=100)
    return True


def sauce_pick(rb, sc):
    sx, sy = sc['sauce']
    rb.move_to([sx, sy, 0.66], grip=-1, tol=0.01, max_steps=150)
    rb.move_to([sx, sy, SAUCE_GRASP_Z], grip=-1, tol=0.004, max_steps=150, gain=0.8)
    rb.gripper(1, 25)
    rb.move_to([sx, sy, SAFE_Z], tol=0.02, max_steps=120)
    f = rb.fingers
    ok = (f[0] - f[1]) > 0.01
    log('sauce_pick fingers', np.round(f, 4), 'ok', ok)
    return ok


def tilt_rot(angle):
    return R.from_rotvec([0, angle, 0]) * DOWN


POUR_HOLD_OFF = np.array([0.012, -0.005])   # demo tilt-hold tcp minus butter-release xy
POUR_HOLD_Z = 0.74


def pour_once(rb, sc, hold=40):
    px, py = sc['pan']
    p = np.array([px - 0.004, py - 0.02, POUR_Z])
    rb.move_to(p, tol=0.008, max_steps=150)
    h = np.array([px + POUR_HOLD_OFF[0], py + POUR_HOLD_OFF[1], POUR_HOLD_Z])
    rb.move_to(h, rot=tilt_rot(POUR_ANGLE), tol=0.01, rtol=0.05, max_steps=80, gain=1.0)
    for _ in range(hold // 5):
        rb.move_to(h, rot=tilt_rot(POUR_ANGLE), tol=0.0, rtol=0.0, max_steps=5, chunk=5)
    tilt = np.degrees(np.arccos(np.clip(-rb.rot.apply([0, 0, 1])[2], -1, 1)))
    log('pour tilt deg %.1f pos %s' % (tilt, np.round(rb.pos, 3)))
    rb.move_to(p, rot=DOWN, tol=0.01, rtol=0.03, max_steps=80)
    return tilt > 35


def pour_twice(rb, sc):
    ok1 = pour_once(rb, sc)
    ok2 = pour_once(rb, sc)
    return ok1 and ok2


def drainer_center(sc):
    b = sc['drainer_box']
    return np.array([(b[0] + b[1]) / 2, (b[2] + b[3]) / 2])


YAW90 = R.from_rotvec([0, 0, np.pi / 2]) * DOWN
DRAINER_RELEASE_Z = 0.53
DRAINER_SLOT_DY = 0.058


def drainer_place(rb, sc):
    c = drainer_center(sc)
    tgt = np.array([c[0], c[1] - DRAINER_SLOT_DY])   # front-right compartment (closer to pan)
    rb.move_to([rb.pos[0], rb.pos[1], SAFE_Z + 0.05], tol=0.02, max_steps=80)
    rb.move_to([tgt[0], tgt[1], SAFE_Z + 0.05], rot=YAW90, tol=0.008, rtol=0.04, max_steps=200)
    rb.move_to([tgt[0], tgt[1], DRAINER_RELEASE_Z], rot=YAW90, tol=0.006, rtol=0.04, max_steps=150, gain=0.8)
    rb.gripper(-1, 15)
    rb.move_to([tgt[0], tgt[1], SAFE_Z + 0.05], rot=YAW90, tol=0.02, max_steps=100)
    return True


# ---------------- verification helpers ----------------
def cloud_now(rb):
    o = rb.observe()
    P, v = percep.cloud_from(o.images[('agentview', 'depth')], o.K['agentview'],
                             o.poses['agentview']['position_m'], o.poses['agentview']['quaternion_wxyz'])
    return P, v, percep.table_height(P, v)


def butter_in_pan(rb, sc):
    P, v, tz = cloud_now(rb)
    r = np.linalg.norm(P[..., :2] - np.asarray(sc['pan']), axis=-1)
    m = v & (r < 0.06) & (P[..., 2] < tz + 0.3)
    z = P[..., 2][m] - tz
    h = float(np.percentile(z, 98)) if len(z) else 0.0
    n = int((z > 0.012).sum())
    log('butter_in_pan h=%.3f n=%d' % (h, n))
    return h > 0.012 and n >= 8


def holding(rb, min_gap=0.012):
    f = rb.fingers
    return (f[0] - f[1]) > min_gap


def find_butter_anywhere(rb, sc):
    """Small low object on the table not belonging to pan/sauce/drainer."""
    o = rb.observe()
    P, v = percep.cloud_from(o.images[('agentview', 'depth')], o.K['agentview'],
                             o.poses['agentview']['position_m'], o.poses['agentview']['quaternion_wxyz'])
    s = percep.scene(P, v)
    tz = s['table_z']
    best = None
    for ob in s['objs']:
        xy = ob['mean'][:2]
        h = ob['zmax'] - tz
        if h > 0.06 or ob['n'] > 200 or ob['n'] < 5:
            continue
        if xy[1] > 0.38:      # drainer region
            continue
        if 'sauce' in sc and np.linalg.norm(xy - sc['sauce']) < 0.05:
            continue
        d_pan = np.linalg.norm(xy - np.asarray(sc['pan']))
        if 0.04 < d_pan < 0.16 and xy[0] > 0.05:   # pan rim fragment in front of pan
            continue
        if best is None or ob['n'] > best['n']:
            best = ob
    if best is None:
        return None
    return best['mean'][:2] + BUTTER_BIAS, best['zmax']


def safe_up(rb, z=SAFE_Z):
    rb.move_to([rb.pos[0], rb.pos[1], z], rot=rb.rot if rb.o is not None else None, tol=0.02, max_steps=60)


# ---------------- main pipeline ----------------
def run(rb):
    t0 = time.time()
    rb.observe()
    sc = None
    for i in range(3):
        sc = perceive(rb)
        if all(k in sc for k in ('pan', 'sauce', 'drainer_box')):
            break
        rb.hold(5)
    for k, nom in (('butter', [0.109, -0.203]), ('pan', [0.0, 0.248]), ('sauce', [-0.19, -0.215])):
        if k not in sc:
            sc[k] = np.array(nom)
            log(k, 'not perceived; using nominal', nom)
    if 'drainer_box' not in sc:
        sc['drainer_box'] = [-0.236, -0.032, 0.415, 0.65, 0.593]
        log('drainer not perceived; using nominal')
    # --- butter
    butter_xy, butter_z = sc['butter'], BUTTER_GRASP_Z
    done_butter = False
    for attempt in range(4):
        if rb.ended:
            return
        sc['butter'] = butter_xy
        ok = butter_pick_at(rb, butter_xy, butter_z)
        if not ok:
            log('butter grasp failed attempt', attempt)
            rb.gripper(-1, 10)
            safe_up(rb)
        else:
            butter_place(rb, sc)
            rb.hold(10)
            if butter_in_pan(rb, sc):
                done_butter = True
                break
            log('butter not in pan after place, attempt', attempt)
        fb = find_butter_anywhere(rb, sc)
        if fb is None:
            log('butter not found; trying nominal / pan check again')
            if butter_in_pan(rb, sc):
                done_butter = True
                break
            continue
        butter_xy = fb[0]
        butter_z = max(BUTTER_GRASP_Z - 0.005, min(BUTTER_GRASP_Z, fb[1] - 0.012))
        log('butter refound at', np.round(butter_xy, 3), 'grasp z %.3f' % butter_z)
    log('butter done', done_butter, 'steps', rb.o.step_id, 't %.0f' % (time.time() - t0))
    # --- sauce
    sc2 = perceive(rb)
    if 'sauce' in sc2:
        sc['sauce'] = sc2['sauce']
    got = False
    for attempt in range(3):
        if rb.ended:
            return
        if sauce_pick(rb, sc):
            got = True
            break
        rb.gripper(-1, 10)
        safe_up(rb)
        sc2 = perceive(rb)
        if 'sauce' in sc2:
            sc['sauce'] = sc2['sauce']
    log('sauce got', got, 'steps', rb.o.step_id)
    # --- pours
    pours = 0
    tries = 0
    while not rb.ended and not rb.complete and tries < 5 and (pours < 2 or pours < 4):
        tries += 1
        ok = pour_once(rb, sc)
        if not holding(rb):
            log('lost bottle during pour')
            break
        if ok:
            pours += 1
        log('pour', pours, 'ok', ok, 'steps', rb.o.step_id)
    # --- drainer
    if holding(rb) and not rb.ended and not rb.complete:
        drainer_place(rb, sc)
    if not rb.ended and not rb.complete:
        log('not complete after drainer placement; holding still')
    log('done steps', rb.o.step_id, 'complete', rb.complete, 't %.0f' % (time.time() - t0))


def butter_pick_at(rb, xy, z):
    bx, by = xy
    rb.move_to([bx, by, 0.60], rot=DOWN, grip=-1, tol=0.01, max_steps=150)
    rb.move_to([bx, by, z], grip=-1, tol=0.004, max_steps=120, gain=0.8)
    rb.gripper(1, 25)
    rb.move_to([bx, by, SAFE_Z], tol=0.02, max_steps=120)
    ok = holding(rb, 0.01)
    log('butter_pick fingers', np.round(rb.fingers, 4), 'ok', ok)
    return ok


def main(ctx):
    log('controller', VERSION)
    rb = lib.Robot(ctx)
    try:
        run(rb)
    except Exception:
        log('EXC', traceback.format_exc())
    # keep still until the episode ends? just return; the run ends where the robot stands.
    try:
        os.makedirs('/workspace/output', exist_ok=True)
        with open('/workspace/output/log.txt', 'w') as f:
            f.write('\n'.join(lib.LOG))
    except Exception:
        pass

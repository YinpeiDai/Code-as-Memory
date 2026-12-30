"""T19: pick tomato sauce, milk, orange juice from cabinet1 and place on cabinet2, in that order.

Observation-driven: wrist RGB-D survey -> cabinet tops + objects; per object: hover, re-detect,
descend, grasp, verify, lift, carry, place, release.
"""
import json
import os
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import perception  # noqa: E402
from robot import Robot, EpisodeEnded  # noqa: E402

OUT = '/workspace/output'
CAB_TOP = 0.662
CAB_SIZE = (0.26, 0.20)
# priors (demo ranges) used only when perception fails
PRIOR_CAB1 = (0.0, -0.20)
PRIOR_CAB2 = (0.0, 0.28)
SURVEY = np.array([-0.03, 0.02, 1.00])
HOVER_Z = 0.87
TRAVEL_Z = 0.95
OBJECTS = ['sauce', 'milk', 'juice']
# expert grasp point minus detected centre (median over 50 demos, hover view)
GRASP_OFFSET = {'sauce': (0.0045, 0.0029), 'milk': (0.0142, 0.0028), 'juice': (0.0099, 0.0019)}
# placement offsets relative to cabinet2 top centre
PLACE_OFFSET = {'sauce': (-0.035, 0.050), 'milk': (0.055, 0.035), 'juice': (-0.030, -0.045)}

_LOGF = None


def log(msg):
    global _LOGF
    line = '[%7.1f] %s' % (time.time() - T0, msg)
    try:
        print(line, flush=True)
    except Exception:
        pass
    try:
        if _LOGF is None:
            os.makedirs(OUT, exist_ok=True)
            _LOGF = open(os.path.join(OUT, 't19_log.txt'), 'a')
        if _LOGF.tell() < 3_000_000:
            _LOGF.write(line + '\n'); _LOGF.flush()
    except Exception:
        pass


T0 = time.time()


def save_debug(name, rgb, dets=None):
    try:
        if rgb is None:
            return
        from PIL import Image
        p = os.path.join(OUT, 'dbg_%s.png' % name)
        if os.path.exists(OUT) and sum(os.path.getsize(os.path.join(OUT, f)) for f in os.listdir(OUT)) > 20_000_000:
            return
        Image.fromarray(np.asarray(rgb, np.uint8)).save(p)
    except Exception:
        pass


class Scene:
    def __init__(self):
        self.cab1 = None
        self.cab2 = None
        self.objs = {}


def cab_centre(c, which, img_edge_risk=True):
    """Centre of a cabinet top from its bbox, compensating truncation using the known size."""
    cx = (c['x0'] + c['x1']) / 2.0
    cy = (c['y0'] + c['y1']) / 2.0
    w_y = c['y1'] - c['y0']
    w_x = c['x1'] - c['x0']
    if w_y < CAB_SIZE[1] - 0.015:
        # the outer side (away from the robot centre line) is the one usually truncated
        if which == 2:
            cy = c['y0'] + CAB_SIZE[1] / 2
        else:
            cy = c['y1'] - CAB_SIZE[1] / 2
    if w_x < CAB_SIZE[0] - 0.03:
        cx = cx  # cannot tell which side; keep
    return float(cx), float(cy)


def survey(robot, scene, where, label):
    """Move the wrist over `where` (tcp xyz), detect cabinet tops and objects."""
    ok, ob = robot.servo(where, -1, tol=0.01, max_steps=120, label='survey-' + label)
    ob = robot.hold(3, -1)
    geo = robot.wrist_geometry(ob)
    if geo is None:
        log('survey %s: no wrist geometry' % label)
        return None
    P, d, rgb = geo
    save_debug('survey_' + label, rgb)
    cabs = perception.detect_cabinet_tops(P)
    cabs = [c for c in cabs if (c['x1'] - c['x0']) > 0.08 and (c['y1'] - c['y0']) > 0.06]
    log('survey %s at %s: cabinets %s' % (label, np.round(ob.pos, 3).tolist(),
                                          [{k: round(v, 3) for k, v in c.items()} for c in cabs]))
    return ob, P, d, rgb, cabs


def assign_cabinets(scene, cabs):
    c1 = [c for c in cabs if c['cy'] < 0.02]
    c2 = [c for c in cabs if c['cy'] > 0.05]
    if c1 and scene.cab1 is None:
        c = max(c1, key=lambda c: c['n'])
        scene.cab1 = dict(c, centre=cab_centre(c, 1))
    if c2:
        c = max(c2, key=lambda c: c['n'])
        cc = cab_centre(c, 2)
        if scene.cab2 is None or (c['y1'] - c['y0']) >= (scene.cab2['y1'] - scene.cab2['y0']) - 0.005:
            scene.cab2 = dict(c, centre=cc)


def region_of(cab, margin=0.03):
    if cab is None:
        return None
    return (cab['x0'] - margin, cab['x1'] + margin, cab['y0'] - margin, cab['y1'] + margin)


def detect_on_cab1(robot, scene, ob, P, d, rgb):
    reg = region_of(scene.cab1, 0.035)
    det = perception.detect_objects(rgb, P, d, region=reg)
    log('detect: %s' % json.dumps({k: {kk: (np.round(vv, 4).tolist() if isinstance(vv, list) else vv)
                                         for kk, vv in v.items()} for k, v in det.items()}))
    return det


def grasp_z_for(name, top_z):
    base = 0.711 if name == 'sauce' else 0.704
    if top_z is not None and top_z > 0.755:   # tilted / raised object
        return float(min(top_z - 0.025, 0.78))
    return base


def pick(robot, scene, name, guess_xy):
    """Hover, refine, descend, grasp. Returns True if holding."""
    xy = np.array(guess_xy, float)
    top_z = 0.73
    for attempt in range(3):
        # refine at hover (up to 3 looks)
        found = False
        for look in range(3):
            ok, ob = robot.servo([xy[0], xy[1], HOVER_Z], -1, tol=0.004, max_steps=120, label='hover-%s' % name)
            ob = robot.hold(2, -1)
            geo = robot.wrist_geometry(ob)
            if geo is None:
                break
            P, d, rgb = geo
            det = detect_on_cab1(robot, scene, ob, P, d, rgb)
            if look == 0 and attempt == 0:
                save_debug('hover_' + name, rgb)
            if name not in det:
                log('hover %s: not detected (look %d)' % (name, look))
                break
            new = np.array(det[name]['med']) + np.array(GRASP_OFFSET[name])
            if np.linalg.norm(new - xy) > 0.08:
                log('hover %s: detection jumped %.3f m; ignoring' % (name, np.linalg.norm(new - xy)))
                break
            top_z = det[name]['top_z']
            moved = np.linalg.norm(new - xy)
            xy = new
            found = True
            # tcp position error at the time of detection also matters
            if moved < 0.004 and np.linalg.norm(ob.pos[:2] - xy) < 0.005:
                break
        if not found:
            log('pick %s: using guess %s' % (name, np.round(xy, 4).tolist()))
        gz = grasp_z_for(name, top_z)
        log('pick %s attempt %d: grasp at %s z=%.3f (top %.3f)' % (name, attempt, np.round(xy, 4).tolist(), gz, top_z))
        # align precisely at hover, then descend
        robot.servo([xy[0], xy[1], HOVER_Z], -1, tol=0.003, max_steps=40, label='align-%s' % name)
        robot.servo([xy[0], xy[1], gz + 0.06], -1, tol=0.004, max_steps=60, vmax=0.8, label='desc1-%s' % name)
        ok, ob = robot.servo([xy[0], xy[1], gz], -1, tol=0.003, max_steps=60, vmax=0.35, T=2.5, label='desc2-%s' % name)
        log('pre-grasp tcp %s' % np.round(ob.pos, 4).tolist())
        ob = robot.gripper(1, min_steps=8, max_steps=28)
        g = ob.gap()
        log('grasp %s: finger gap %s' % (name, g))
        ok, ob = robot.servo([ob.pos[0], ob.pos[1], gz + 0.08], 1, tol=0.01, max_steps=40, label='lift1-%s' % name)
        ok, ob = robot.servo([ob.pos[0], ob.pos[1], TRAVEL_Z], 1, tol=0.01, max_steps=60, label='lift2-%s' % name)
        g = ob.gap()
        log('after lift %s: finger gap %s' % (name, g))
        if g is None or g > 0.02:
            return True
        # missed: open and retry from hover with a fresh detection
        log('pick %s: grasp failed, retrying' % name)
        robot.gripper(-1, min_steps=6, max_steps=16)
    return False


def place(robot, scene, name, idx):
    cx, cy = scene.cab2['centre'] if scene.cab2 else PRIOR_CAB2
    off = PLACE_OFFSET[name]
    tx, ty = cx + off[0], cy + off[1]
    log('place %s at %s (cab2 centre %s)' % (name, (round(tx, 3), round(ty, 3)), (round(cx, 3), round(cy, 3))))
    ok, ob = robot.servo([tx, ty, TRAVEL_Z], 1, tol=0.006, max_steps=140, label='carry-%s' % name)
    ok, ob = robot.servo([tx, ty, TRAVEL_Z], 1, tol=0.004, max_steps=30, label='carry2-%s' % name)
    rel_z = (0.711 if name == 'sauce' else 0.704) + 0.027
    ok, ob = robot.servo([tx, ty, rel_z + 0.05], 1, tol=0.006, max_steps=60, vmax=0.8, label='pdesc1-%s' % name)
    ok, ob = robot.servo([tx, ty, rel_z], 1, tol=0.004, max_steps=50, vmax=0.4, label='pdesc2-%s' % name)
    log('release %s at tcp %s gap %s' % (name, np.round(ob.pos, 4).tolist(), ob.gap()))
    ob = robot.gripper(-1, min_steps=6, max_steps=20)
    ok, ob = robot.servo([ob.pos[0], ob.pos[1], ob.pos[2] + 0.06], -1, tol=0.01, max_steps=30, vmax=0.6, label='pup-%s' % name)
    ok, ob = robot.servo([ob.pos[0], ob.pos[1], TRAVEL_Z], -1, tol=0.01, max_steps=40, label='pup2-%s' % name)
    return True


def run(ctx):
    robot = Robot(ctx, log)
    robot.status()
    scene = Scene()
    ob = robot.observe()
    log('start pos %s aa %s gap %s' % (ob.pos, ob.aa, ob.gap()))
    save_debug('start_agent', ob.rgb.get('agentview'))
    # 1. go up, then to the survey pose
    if ob.pos is not None:
        robot.servo([ob.pos[0], ob.pos[1], 0.90], -1, tol=0.01, max_steps=60, label='up')
    res = survey(robot, scene, SURVEY, 'mid')
    dets = {}
    if res is not None:
        ob, P, d, rgb, cabs = res
        assign_cabinets(scene, cabs)
        dets = detect_on_cab1(robot, scene, ob, P, d, rgb)
    # cabinet2 truncated or missing -> look again over it
    need2 = scene.cab2 is None or (scene.cab2['y1'] - scene.cab2['y0']) < CAB_SIZE[1] - 0.015
    if need2:
        guess = scene.cab2['centre'] if scene.cab2 else PRIOR_CAB2
        res2 = survey(robot, scene, [guess[0] - 0.05, guess[1], 0.95], 'cab2')
        if res2 is not None:
            assign_cabinets(scene, res2[4])
    # cabinet1 missing -> look over the prior
    if scene.cab1 is None or len(dets) < 3:
        guess = scene.cab1['centre'] if scene.cab1 else PRIOR_CAB1
        res1 = survey(robot, scene, [guess[0] - 0.05, guess[1], 0.95], 'cab1')
        if res1 is not None:
            ob, P, d, rgb, cabs = res1
            assign_cabinets(scene, cabs)
            d1 = detect_on_cab1(robot, scene, ob, P, d, rgb)
            for k, v in d1.items():
                dets[k] = v
    log('scene: cab1=%s cab2=%s' % (scene.cab1 and scene.cab1['centre'], scene.cab2 and scene.cab2['centre']))
    log('initial detections: %s' % {k: np.round(v['med'], 3).tolist() for k, v in dets.items()})

    for idx, name in enumerate(OBJECTS):
        if robot.ended:
            break
        log('==== %s (step %d)' % (name, robot.steps))
        if name in dets:
            guess = np.array(dets[name]['med']) + np.array(GRASP_OFFSET[name])
        else:
            # re-survey cabinet1 from above
            c1 = scene.cab1['centre'] if scene.cab1 else PRIOR_CAB1
            r = survey(robot, scene, [c1[0] - 0.05, c1[1], 0.95], 'cab1-%s' % name)
            dd = {}
            if r is not None:
                dd = detect_on_cab1(robot, scene, r[0], r[1], r[2], r[3])
            if name in dd:
                guess = np.array(dd[name]['med']) + np.array(GRASP_OFFSET[name])
                dets.update(dd)
            else:
                log('%s not found; using cabinet1 centre' % name)
                guess = np.array(c1)
        robot.servo([robot.last.pos[0], robot.last.pos[1], TRAVEL_Z], -1, tol=0.02, max_steps=40, label='rise')
        held = pick(robot, scene, name, guess)
        if not held:
            log('%s: could not grasp; continuing with next object' % name)
            continue
        place(robot, scene, name, idx)
        # refresh detections of the remaining objects from the next hover (pick does it); also a quick
        # survey over cabinet1 so moved objects are re-found
        if idx < 2:
            c1 = scene.cab1['centre'] if scene.cab1 else PRIOR_CAB1
            r = survey(robot, scene, [c1[0] - 0.05, c1[1], 0.95], 'cab1-after-%s' % name)
            if r is not None:
                dd = detect_on_cab1(robot, scene, r[0], r[1], r[2], r[3])
                for k in OBJECTS[idx + 1:]:
                    if k in dd:
                        dets[k] = dd[k]
    log('done: steps=%d ended=%s success=%s' % (robot.steps, robot.ended, robot.success))


def main(ctx):
    try:
        run(ctx)
    except EpisodeEnded:
        log('episode ended (exception path)')
    except Exception as e:
        log('controller error: %r\n%s' % (e, traceback.format_exc()))
    finally:
        try:
            if _LOGF:
                _LOGF.flush()
        except Exception:
            pass

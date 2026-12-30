"""T08 ChocolateFrypanPourSauceTwice controller.

Phases: perceive -> pick chocolate -> place in frypan -> verify -> pick sauce -> pour x2 (-> extra pour).
All positions come from the current agentview/wrist depth with nominal fallbacks.
"""
import json
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
from scipy.spatial.transform import Rotation as R  # noqa: E402

from robot import Robot, servo, hold, DOWN  # noqa: E402
from perception import (backproject, extrinsic_from_pose, locate_pan, object_blobs,  # noqa: E402
                        wrist_top_blob, pan_raised_count, find_box)

# Nominal layout (identical in all 50 demos for chocolate/sauce; pan varies by ~1-2 cm)
NOM_CHOC = np.array([-0.123, -0.174])
NOM_SAUCE = np.array([0.080, -0.187])
NOM_PAN_C = np.array([-0.003, 0.123])
PAN_REL_OFF = np.array([0.003, -0.011])     # pan circle centre -> chocolate release point (demo-calibrated)
SAUCE_OFF = np.array([0.003, -0.0105])      # agentview sauce bbox centre -> demo grasp point
POUR_OFF = np.array([0.0, -0.025])          # release point -> pour TCP xy
Z_CHOC_GRASP = 0.438
Z_SAUCE_GRASP = 0.468
Z_RELEASE = 0.53
Z_POUR = 0.724
TILT = R.from_rotvec([0, -0.79, 0]) * DOWN
WALL_LIMIT = 4100.0

T0 = time.time()
LOG = []


def log(*a):
    msg = ' '.join(str(x) for x in a)
    line = f'[{time.time() - T0:7.1f}s] {msg}'
    print(line, flush=True)
    LOG.append(line)


def save_log(extra=None):
    try:
        os.makedirs('/workspace/output', exist_ok=True)
        with open('/workspace/output/controller_log.json', 'w') as f:
            json.dump({'log': LOG[-2000:], 'extra': extra}, f, indent=1, default=str)
    except Exception:
        pass


class Done(Exception):
    pass


def check(rb):
    if rb.task_complete:
        raise Done('task_complete')
    if rb.ended:
        raise Done('episode_ended')
    if time.time() - T0 > WALL_LIMIT:
        raise Done('wall_limit')


def agent_points(rb):
    im = rb.images()['agentview']
    P = backproject(im['depth'], im['K'], extrinsic_from_pose(*im['pose']))
    return im['rgb'], P


def perceive_pan(rgb, P):
    try:
        res = locate_pan(rgb, P)
    except Exception as ex:
        log('pan fit error', ex); res = None
    if res is not None:
        c, r, ni, nn = res
        if 0.08 < r < 0.10 and -0.15 < c[0] < 0.15 and -0.05 < c[1] < 0.30 and ni >= 40:
            log('pan detected', np.round(c, 4), 'r', round(r, 4), 'inl', ni, '/', nn)
            return np.asarray(c), True
        log('pan fit rejected', np.round(c, 4), r, ni)
    log('pan fallback nominal')
    return NOM_PAN_C.copy(), False


def perceive_objects(P, pan_c=None):
    choc, sauce = NOM_CHOC.copy(), NOM_SAUCE.copy()
    found_c = False
    try:
        blobs = object_blobs(P)
    except Exception as ex:
        log('blob error', ex); blobs = []
    cands_c = [b for b in blobs if 0.444 < b['ztop'] < 0.47 and b['n'] >= 20]
    cands_s = [b for b in blobs if 0.485 < b['ztop'] < 0.53 and b['n'] >= 40]
    if cands_c:
        b = min(cands_c, key=lambda b: np.linalg.norm((b['lo'][:2] + b['hi'][:2]) / 2 - NOM_CHOC))
        c = (b['lo'][:2] + b['hi'][:2]) / 2
        if np.linalg.norm(c - NOM_CHOC) < 0.20:
            choc = c
            found_c = True
    if cands_s:
        b = min(cands_s, key=lambda b: np.linalg.norm((b['lo'][:2] + b['hi'][:2]) / 2 + SAUCE_OFF - NOM_SAUCE))
        c = (b['lo'][:2] + b['hi'][:2]) / 2 + SAUCE_OFF
        if np.linalg.norm(c - NOM_SAUCE) < 0.20:
            sauce = c
    if not found_c and pan_c is not None:
        try:
            boxes = table_boxes(P, pan_c, sauce)
        except Exception as ex:
            log('find_box error', ex); boxes = []
        if boxes:
            choc = boxes[0]['center']
            log('chocolate not near nominal; table search found', np.round(choc, 4), boxes[0]['n'])
    log('chocolate', np.round(choc, 4), 'sauce', np.round(sauce, 4), 'nblobs', len(blobs))
    return choc, sauce


def table_boxes(P, pan_c, sauce):
    pan_c = np.asarray(pan_c)
    rects = [(pan_c[0] - 0.035, pan_c[0] + 0.035, pan_c[1] + 0.07, pan_c[1] + 0.27)]  # frypan handle (+y)
    boxes = find_box(P, exclude=[(pan_c, 0.11), (sauce, 0.065)], rects=rects)
    return [b for b in boxes if b['n'] >= 15]


def yaw_rot(yaw):
    return R.from_euler('z', yaw) * DOWN


def wrap_half(yaw):
    """fold an axis direction to (-pi/2, pi/2]"""
    while yaw > np.pi / 2:
        yaw -= np.pi
    while yaw <= -np.pi / 2:
        yaw += np.pi
    return yaw


def pick_chocolate(rb, xy, attempts=3, pan_c=None):
    xy = np.asarray(xy, float)
    for k in range(attempts):
        check(rb)
        log(f'pick chocolate attempt {k} at', np.round(xy, 4))
        servo(rb, [*xy, 0.56], grip=-1.0, vmax=0.6)
        check(rb)
        hold(rb, 3, -1.0, target_pos=[*xy, 0.56])
        yaw = 0.0
        try:
            b = wrist_top_blob(rb.images()['wrist'], center=xy, radius=0.07)
        except Exception as ex:
            log('wrist blob error', ex); b = None
        if b is not None and np.linalg.norm(b['center'] - xy) < 0.04 and b['n'] > 150:
            xy = b['center']
            ext = b['hi'] - b['lo']
            yaw = wrap_half(b['yaw']) if max(ext) > 0.06 else 0.0
            log('wrist refine', np.round(xy, 4), 'yaw', round(yaw, 3), 'n', b['n'], 'ext', np.round(ext, 3))
        else:
            log('wrist refine unavailable', None if b is None else (np.round(b['center'], 4), b['n']))
        rot = yaw_rot(yaw)
        servo(rb, [*xy, 0.50], target_rot=rot, grip=-1.0, vmax=0.5)
        servo(rb, [*xy, Z_CHOC_GRASP], target_rot=rot, grip=-1.0, tol=0.003, vmax=0.35, max_steps=80)
        check(rb)
        hold(rb, 15, 1.0, target_rot=rot, target_pos=[*xy, Z_CHOC_GRASP])
        gap = rb.fingers()
        log('chocolate grip gap', round(gap, 4), 'pos', np.round(rb.pos(), 4))
        servo(rb, [*xy, 0.60], target_rot=DOWN, grip=1.0, vmax=0.5)
        check(rb)
        gap = rb.fingers()
        if 0.025 < gap < 0.07:
            log('chocolate held, gap', round(gap, 4))
            return True
        log('chocolate grasp failed, gap', round(gap, 4))
        hold(rb, 8, -1.0)
        # re-perceive chocolate from agentview with the arm raised
        servo(rb, [-0.06, 0.0, 0.70], grip=-1.0, vmax=0.6)
        rgb, P = agent_points(rb)
        boxes = table_boxes(P, NOM_PAN_C if pan_c is None else pan_c, NOM_SAUCE)
        if boxes:
            xy = boxes[0]['center']
            log('re-perceived chocolate', np.round(xy, 4))
    return False


def place_in_pan(rb, rel):
    log('carry to pan release', np.round(rel, 4))
    servo(rb, [*rel, 0.60], grip=1.0, vmax=0.4)
    check(rb)
    servo(rb, [*rel, Z_RELEASE], grip=1.0, vmax=0.3, tol=0.003, max_steps=80)
    hold(rb, 10, 1.0, target_pos=[*rel, Z_RELEASE], target_rot=DOWN)
    check(rb)
    log('release at', np.round(rb.pos(), 4))
    hold(rb, 15, -1.0, target_pos=[*rel, Z_RELEASE], target_rot=DOWN)
    servo(rb, [*rel, 0.68], grip=-1.0, vmax=0.3)
    hold(rb, 5, -1.0)
    check(rb)


def chocolate_in_pan(rb, pan_c):
    rgb, P = agent_points(rb)
    n = pan_raised_count(P, pan_c)
    log('pan raised count', n)
    return n >= 15, rgb, P


def pick_sauce(rb, xy, attempts=2):
    xy = np.asarray(xy, float)
    for k in range(attempts):
        check(rb)
        log(f'pick sauce attempt {k} at', np.round(xy, 4))
        servo(rb, [*xy, 0.60], grip=-1.0, vmax=0.6)
        servo(rb, [*xy, Z_SAUCE_GRASP], grip=-1.0, tol=0.003, vmax=0.35, max_steps=80)
        check(rb)
        hold(rb, 15, 1.0, target_pos=[*xy, Z_SAUCE_GRASP], target_rot=DOWN)
        servo(rb, [*xy, 0.75], grip=1.0, vmax=0.5)
        check(rb)
        gap = rb.fingers()
        log('sauce gap', round(gap, 4))
        if 0.035 < gap < 0.075:
            return True
        hold(rb, 8, -1.0)
        servo(rb, [-0.06, 0.0, 0.70], grip=-1.0, vmax=0.6)
        rgb, P = agent_points(rb)
        _, s2 = perceive_objects(P, NOM_PAN_C)
        xy = s2
    return False


def pour(rb, pp, hold_steps=40):
    log('pour at', np.round(pp, 4))
    servo(rb, pp, target_rot=TILT, grip=1.0, vmax=0.4, rtol=0.04, max_steps=40, stall_escape=False)
    check(rb)
    hold(rb, hold_steps, 1.0, target_rot=TILT, target_pos=pp)
    check(rb)
    servo(rb, pp, target_rot=DOWN, grip=1.0, vmax=0.4, rtol=0.04, max_steps=40, stall_escape=False)
    check(rb)
    log('pour done, gap', round(rb.fingers(), 4))


def run(rb):
    rb.observe()
    check(rb)
    log('start state', np.round(rb.state, 4), 'remaining', rb.remaining)
    rgb, P = agent_points(rb)
    pan_c, _ = perceive_pan(rgb, P)
    choc, sauce = perceive_objects(P, pan_c)
    rel = pan_c + PAN_REL_OFF

    placed = False
    for k in range(3):
        if not pick_chocolate(rb, choc, pan_c=pan_c):
            log('could not pick chocolate')
            break
        place_in_pan(rb, rel)
        # look from a pose that keeps the pan visible to agentview
        servo(rb, [*sauce, 0.62], grip=-1.0, vmax=0.6)
        ok, rgb, P = chocolate_in_pan(rb, pan_c)
        if ok:
            placed = True
            break
        boxes = table_boxes(P, pan_c, sauce)
        log('chocolate not in pan; boxes', [(np.round(b['center'], 3), b['n']) for b in boxes[:3]])
        if not boxes:
            break
        choc = boxes[0]['center']
    log('chocolate placed', placed)

    if not pick_sauce(rb, sauce):
        log('sauce pick failed')
        return
    pp = np.array([*(rel + POUR_OFF), Z_POUR])
    servo(rb, pp, grip=1.0, vmax=0.4)
    check(rb)
    for i in range(4):
        pour(rb, pp)
        log(f'pour {i + 1} complete; task_complete={rb.task_complete}')
        if rb.fingers() < 0.035:
            log('bottle lost'); break
    log('pours finished without completion')


def main(ctx):
    rb = Robot(ctx, log=log)
    status = 'unknown'
    try:
        run(rb)
        status = 'finished'
    except Done as d:
        status = str(d)
    except Exception:
        status = 'error'
        log('EXCEPTION', traceback.format_exc())
    log('controller end:', status, 'task_complete', rb.task_complete, 'remaining', rb.remaining,
        'calls', rb.ncalls)
    save_log({'status': status, 'task_complete': rb.task_complete})

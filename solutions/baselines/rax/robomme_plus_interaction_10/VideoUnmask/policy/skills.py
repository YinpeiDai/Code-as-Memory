import math
import numpy as np
import robot as rb
import percept as pc
from robot import log

HOVER_Z = 0.20
TRAVEL_Z = 0.20
GRASP_Z = 0.063
PLACE_Z = 0.066
LIFT_Z = 0.20


def travel(R, xy, yaw):
    """Move above xy at hover height, going over obstacles at TRAVEL_Z if needed."""
    p = R.obs.pos
    if TRAVEL_Z > HOVER_Z + 0.01 and np.linalg.norm(p[:2] - np.asarray(xy)) > 0.02:
        if p[2] < TRAVEL_Z - 0.01:
            R.move_to([p[0], p[1], TRAVEL_Z], yaw=None, tol=0.01)
        R.move_to([xy[0], xy[1], TRAVEL_Z], yaw=yaw, tol=0.01)
    R.move_to([xy[0], xy[1], HOVER_Z], yaw=yaw, tol=0.004)


def refine(R, xy, yaw_guess=0.0, iters=3, max_dev=0.03):
    """Hover over xy, locate nearest container in wrist depth; return (xy, yaw, ok)."""
    xy = np.asarray(xy, float)
    yaw = yaw_guess
    ok = False
    travel(R, xy, yaw)
    for it in range(iters):
        R.move_to([xy[0], xy[1], HOVER_Z], yaw=yaw, tol=0.004)
        cs = pc.containers(R.obs, 'wrist', min_px=150)
        if not cs or min(np.linalg.norm(c['xy'] - xy) for c in cs) > max_dev:
            cs2 = pc.containers(R.obs, 'wrist', min_px=150, white_only=False)
            if cs2 and min(np.linalg.norm(c['xy'] - xy) for c in cs2) <= max_dev:
                log('refine: using colour-free container detection')
                cs = cs2
        if not cs:
            log('refine: no container in wrist view')
            break
        c = min(cs, key=lambda c: np.linalg.norm(c['xy'] - xy))
        d = np.linalg.norm(c['xy'] - xy)
        if d > max_dev:
            log('refine: nearest container too far', round(d, 3))
            break
        moved = d
        xy = c['xy'].copy()
        if c['yaw'] is not None:
            yaw = c['yaw']
        ok = True
        R.last_top_z = c['z']
        R.last_others = [o['xy'] for o in cs if o is not c]
        log('refine it', it, 'xy', xy.round(4), 'yaw', round(math.degrees(yaw), 1), 'n', c['n'], 'moved', round(moved, 4))
        if moved < 0.006:
            break
    return xy, yaw, ok


def wrap90(a):
    """Map angle to [-pi/2, pi/2) (parallel gripper is 180-deg symmetric)."""
    return (a + math.pi / 2) % math.pi - math.pi / 2


def finger_clearance(xy, yaw, others, reach=0.05):
    ax = np.array([-math.sin(yaw), math.cos(yaw)])
    if not others:
        return 1.0
    pts = [xy + reach * ax, xy - reach * ax]
    return min(float(np.linalg.norm(p - o)) for p in pts for o in others)


def choose_yaw(xy, yaw, others):
    cands = [wrap90(yaw), wrap90(yaw + math.pi / 2)]
    cl = [finger_clearance(xy, a, others) for a in cands]
    # prefer the smaller rotation unless the other gives clearly more finger clearance
    order = sorted(range(2), key=lambda i: abs(cands[i]))
    a, b = order
    best = b if (cl[a] < 0.035 and cl[b] > cl[a] + 0.005) else a
    log('choose_yaw cands', [round(math.degrees(c), 1) for c in cands], 'clear', [round(c, 3) for c in cl], '->', round(math.degrees(cands[best]), 1))
    return cands[best]


def grasp_at(R, xy, yaw, top_z=None):
    gz = GRASP_Z
    if top_z is not None and 0.03 < top_z < 0.2:
        gz = float(np.clip(top_z - 0.0092, 0.03, 0.19))
    R.move_to([xy[0], xy[1], HOVER_Z], yaw=yaw, grip=rb.OPEN)
    R.move_to([xy[0], xy[1], gz + 0.037], yaw=yaw, vmax=0.6)
    R.move_to([xy[0], xy[1], gz], yaw=yaw, vmax=0.25, tol=0.002)
    zreach = R.obs.pos[2]
    R.hold(10, grip=rb.CLOSE)
    f = R.obs.fingers
    log('grasp: z', round(zreach, 4), 'fingers', f.round(4))
    R.move_to([xy[0], xy[1], LIFT_Z], yaw=yaw, vmax=0.6)
    f = R.obs.fingers
    held = bool(f.sum() > 0.012 and f.sum() < 0.075)
    log('lifted: pos', R.obs.pos.round(3), 'fingers', f.round(4), 'held', held)
    return held


def place_at(R, xy, yaw):
    R.move_to([xy[0], xy[1], PLACE_Z + 0.03], yaw=yaw, vmax=0.6)
    R.move_to([xy[0], xy[1], PLACE_Z], yaw=yaw, vmax=0.25, tol=0.003)
    R.hold(8, grip=rb.OPEN)
    R.move_to([xy[0], xy[1], HOVER_Z], yaw=yaw, vmax=0.6)


def reveal_check(R, xy, yaw, detect):
    """With a container held at LIFT_Z over xy, shift so the wrist camera sees xy, return colours seen."""
    xy = np.asarray(xy, float)
    # image-up direction of the wrist camera in world (camera y axis, OpenGL)
    try:
        q = R.obs.poses['wrist']['quaternion_wxyz']
        up = rb.quat2R(q)[:, 1][:2]
        up = up / (np.linalg.norm(up) + 1e-9)
    except Exception:
        up = np.array([1.0, 0.0])
    p = xy - 0.07 * up
    R.move_to([p[0], p[1], LIFT_Z], yaw=yaw, tol=0.006)
    seen = []
    for cam in ('wrist', 'front'):
        try:
            for color, xyz, n in detect(R.obs.imgs[cam + '_rgb'], R.obs.points(cam)):
                if np.linalg.norm(xyz[:2] - xy) < 0.04:
                    seen.append(color)
        except Exception as e:
            log('reveal_check detect failed', e)
    R.move_to([xy[0], xy[1], LIFT_Z], yaw=yaw, tol=0.005)
    return sorted(set(seen))

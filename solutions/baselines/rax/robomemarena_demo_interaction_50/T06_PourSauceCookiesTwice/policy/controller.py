"""T06 PourSauceCookiesTwice controller.

Steps (transition table):
  PERCEIVE  -> ok: GRASP            | fail(3x): fallback wrist perception, else abort
  GRASP     -> ok (fingers on bottle): LIFT | miss: reopen, rise, PERCEIVE (max 3 attempts)
  LIFT      -> ok: PRE_POUR         | dropped: PERCEIVE
  PRE_POUR  -> POUR(1)
  POUR(k)   -> tilt to TILT_DEG over cookies, hold HOLD_STEPS (servoed), checking task_complete
  UNTILT    -> POUR(k+1)            ; up to MAX_POURS pours, stop as soon as task_complete
  DRAINER   -> fallback after MAX_POURS without completion: carry bottle to drainer, release
"""
import json, os, sys, time, traceback
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from geom import backproject
from motion import Robot, tilt_rv, tilt_of
from perceive import table_height, find_bottle, find_cookie, find_cap_wrist

VERSION = 'v3'
DOWN_RV = np.array([np.pi, 0.0, 0.0])
GRASP_OFF = np.array([-0.0045, -0.012, -0.0325])   # agentview cap -> grasp, 50 demos, std 3mm
WRIST_OFF = np.array([0.0048, -0.0107])            # wrist cap (tcp z 0.56-0.63) -> grasp, 50 demos, std 1mm
GRASP_Z = 0.4715                                    # demos 0.469-0.473
COOKIE_DEFAULT = np.array([0.222, -0.331])          # 50 demos, std 3mm (fixed)
PRE_POUR = np.array([0.192, -0.320, 0.736])         # demo mean at first tilt
TILT_POS = np.array([0.262, -0.385, 0.880])         # demo tcp while tilted 45 deg
UNTILT_POS = np.array([0.185, -0.335, 0.710])       # demo between pours
TILT_DEG = 48.0     # demos 44.9-46.5; 42.6 replay looked insufficient
HOLD_STEPS = 70     # demos: completion ~40 steps after tilt>40
FINAL_HOLD = 160
MAX_POURS = 5
APPROACH_DZ = 0.12
LIFT_Z = 0.80
FINGER_HOLD_MIN = 0.012   # sum |f1|+|f2|; bottle grasp ~0.062, empty closed ~0
LOG_PATH = '/workspace/output/controller_log.txt'


def log(msg):
    line = f'[{VERSION} {time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    try:
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
        with open(LOG_PATH, 'a') as f:
            f.write(line + '\n')
    except Exception:
        pass


def finger_gap(robot):
    s = robot.state
    return float(abs(s[6]) + abs(s[7]))


def perceive(robot):
    robot.observe()
    ims = robot.images()
    pw = backproject(robot.meta, ims[('agentview', 'depth')], 'agentview')
    tz = table_height(pw)
    b = find_bottle(pw, tz)
    c = find_cookie(ims[('agentview', 'rgb')], pw, tz)
    return tz, b, c


def done(robot):
    return robot.ended or robot.complete


def wrist_cap(robot, tz, near_xy):
    robot.observe()
    ims = robot.images()
    pw = backproject(robot.meta, ims[('wrist', 'depth')], 'wrist')
    return find_cap_wrist(pw, tz, near_xy)


def grasp_bottle(robot, b, tz):
    bxy = np.array(b['xy'])
    grasp = np.array([bxy[0], bxy[1], GRASP_Z]) + np.array([GRASP_OFF[0], GRASP_OFF[1], 0])
    above = grasp + np.array([0, 0, APPROACH_DZ])
    robot.move_to([robot.state[0], robot.state[1], max(robot.state[2], above[2])], DOWN_RV, grip=-1, tol=0.01, max_calls=15)
    robot.move_to(above, DOWN_RV, grip=-1, tol=0.004, max_calls=60)
    # refine with the wrist camera (more precise than agentview)
    for it in range(3):
        c = wrist_cap(robot, tz, grasp[:2])
        if c is None:
            log(f'wrist cap not found (it {it}); keep agentview estimate')
            break
        new_xy = np.array(c['xy']) + WRIST_OFF
        d = float(np.linalg.norm(new_xy - grasp[:2]))
        log(f'wrist cap {np.round(c["xy"],4).tolist()} n={c["n"]} -> grasp xy {np.round(new_xy,4).tolist()} (shift {d*1000:.1f} mm)')
        if d > 0.03:
            log('wrist refinement shift too large; ignore')
            break
        grasp[:2] = new_xy
        above = grasp + np.array([0, 0, APPROACH_DZ])
        robot.move_to(above, DOWN_RV, grip=-1, tol=0.003, max_calls=30)
        if d < 0.002:
            break
    # descend with stall detection
    last_z, stall = robot.state[2], 0
    for i in range(60):
        if done(robot):
            return False
        if robot.move_to(grasp, DOWN_RV, grip=-1, tol=0.003, max_calls=1, max_cmd=0.5):
            break
        z = robot.state[2]
        if z > grasp[2] + 0.012 and last_z - z < 0.0008:
            stall += 1
        else:
            stall = 0
        last_z = z
        if stall >= 4:
            log(f'descent stalled at z={z:.3f} (blocked by bottle?)')
            return False
    log(f'grasp pose target={np.round(grasp,4).tolist()} at={np.round(robot.state[:3],4).tolist()}')
    if robot.state[2] > grasp[2] + 0.012:
        return False
    robot.hold(25, 1.0)
    gap = finger_gap(robot)
    log(f'finger gap after close {gap:.4f}')
    return gap > FINGER_HOLD_MIN


def pour(robot, cookie_off, hold_steps):
    tgt = TILT_POS.copy(); tgt[:2] += cookie_off
    rv = tilt_rv(TILT_DEG)
    robot.move_to(tgt, rv, grip=1, tol=0.008, rot_tol=0.03, max_calls=40)
    log(f'tilted tilt={tilt_of(robot.state[3:6]):.1f} pos={np.round(robot.state[:3],3).tolist()} complete={robot.complete}')
    n = 0
    while n < hold_steps and not done(robot):
        robot.move_to(tgt, rv, grip=1, tol=0.0, rot_tol=0.0, max_calls=1, rows_per_call=5)
        n += 5
    log(f'hold end tilt={tilt_of(robot.state[3:6]):.1f} gap={finger_gap(robot):.4f} complete={robot.complete} step={robot.steps}')


def untilt(robot, cookie_off):
    tgt = UNTILT_POS.copy(); tgt[:2] += cookie_off
    robot.move_to(tgt, DOWN_RV, grip=1, tol=0.008, rot_tol=0.04, max_calls=40)
    log(f'untilted tilt={tilt_of(robot.state[3:6]):.1f} pos={np.round(robot.state[:3],3).tolist()} complete={robot.complete}')


def to_drainer(robot):
    # fallback: drainer region at y~+0.4..0.6 (right side); carry high, lower, release
    log('fallback: drainer placement')
    robot.move_to([robot.state[0], robot.state[1], 0.85], DOWN_RV, grip=1, tol=0.01, max_calls=40)
    robot.move_to([-0.13, 0.45, 0.85], DOWN_RV, grip=1, tol=0.01, max_calls=60)
    robot.move_to([-0.13, 0.45, 0.70], DOWN_RV, grip=1, tol=0.01, max_calls=60, max_cmd=0.5)
    robot.hold(20, -1.0)
    robot.move_to([-0.13, 0.45, 0.85], DOWN_RV, grip=-1, tol=0.01, max_calls=30)


def main(ctx):
    robot = Robot(ctx, log=log)
    t0 = time.time()
    stage = 'perceive'
    attempts = 0
    pours = 0
    cookie_off = np.zeros(2)
    b = None
    while not done(robot):
        try:
            if time.time() - t0 > 3600:
                log('wall budget exhausted'); break
            if stage == 'perceive':
                attempts += 1
                if attempts > 4:
                    log('too many perceive/grasp attempts'); break
                tz, b, c = perceive(robot)
                log(f'perceive#{attempts} table={tz:.3f} bottle={b} cookie={c} state={np.round(robot.state,3).tolist()}')
                if c is not None and np.linalg.norm(np.array(c['xy']) - COOKIE_DEFAULT) < 0.08:
                    cookie_off = np.array(c['xy']) - COOKIE_DEFAULT
                if b is None:
                    robot.move_to([-0.06, 0.0, 0.75], DOWN_RV, grip=-1, tol=0.01, max_calls=30)
                    continue
                stage = 'grasp'
            elif stage == 'grasp':
                if grasp_bottle(robot, b, tz):
                    stage = 'lift'
                else:
                    log('grasp missed; reopen and re-perceive')
                    robot.hold(10, -1.0)
                    robot.move_to([robot.state[0], robot.state[1], 0.70], DOWN_RV, grip=-1, tol=0.01, max_calls=30)
                    stage = 'perceive'
            elif stage == 'lift':
                lift = robot.state[:3].copy(); lift[2] = LIFT_Z
                robot.move_to(lift, DOWN_RV, grip=1, tol=0.01, max_calls=60)
                g = finger_gap(robot)
                log(f'lifted {np.round(robot.state[:3],3).tolist()} gap={g:.4f}')
                if g < FINGER_HOLD_MIN:
                    log('bottle lost on lift'); robot.hold(10, -1.0); stage = 'perceive'; continue
                stage = 'prepour'
            elif stage == 'prepour':
                tgt = PRE_POUR.copy(); tgt[:2] += cookie_off
                robot.move_to(tgt, DOWN_RV, grip=1, tol=0.006, max_calls=80)
                log(f'pre-pour {np.round(robot.state,3).tolist()}')
                stage = 'pour'
            elif stage == 'pour':
                pours += 1
                pour(robot, cookie_off, HOLD_STEPS if pours == 1 else FINAL_HOLD)
                if done(robot):
                    break
                if finger_gap(robot) < FINGER_HOLD_MIN:
                    log('bottle lost during pour'); robot.hold(10, -1.0); stage = 'perceive'; continue
                if pours >= MAX_POURS:
                    stage = 'drainer'; continue
                untilt(robot, cookie_off)
            elif stage == 'drainer':
                to_drainer(robot)
                break
        except Exception:
            log('exception: ' + traceback.format_exc())
            try:
                robot.observe()
            except Exception:
                time.sleep(1)
    log(f'end complete={robot.complete} ended={robot.ended} steps={robot.steps} pours={pours} wall={time.time()-t0:.0f}s')
    # if the episode is still running and not complete, idle-hold to let it end gracefully

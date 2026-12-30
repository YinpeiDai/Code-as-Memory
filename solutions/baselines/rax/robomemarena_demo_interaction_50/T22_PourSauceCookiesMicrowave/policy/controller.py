"""T22: pour sauce over cookies twice, then put the cookies into the microwave."""
import os, sys, time, json, traceback
import numpy as np
from scipy.spatial.transform import Rotation as Rot

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from motion import Robot, EpisodeEnded
from perception import detect, extrinsic_from_pose

R_TOP = Rot.from_rotvec([np.pi, 0, 0])
R_POUR = Rot.from_rotvec([0.8, 0, 0]) * R_TOP
R_SIDE = Rot.from_rotvec([2.421, -2.416, -2.418])

# perception feature -> expert grasp point offsets (fit over 50 demos)
SAUCE_OFF = np.array([-0.0166, -0.0104])
COOK_OFF = np.array([0.002, 0.0007])
HANDLE_OFF = np.array([-0.1243, 0.0100])  # (mw_xmax, mw_ymin) -> handle grasp
Z_SAUCE = 0.469
Z_COOK = 0.433
Z_HANDLE = 0.582
PLACE_REL = np.array([-0.053, -0.058, 0.014])  # final tcp rel. handle grasp (cookies inside)
POUR_HOLD = 25
Z_INSERT = 0.535

LOGF = '/workspace/output/controller_log.txt'


def log(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    try:
        with open(LOGF, 'a') as f:
            f.write(s + '\n')
    except Exception:
        pass


def _cam(rb):
    m = rb.meta
    K = np.array(m['camera_intrinsics']['agentview']['matrix'])
    cp = m['camera_poses']['agentview']
    E = extrinsic_from_pose(cp['position_m'], cp['quaternion_wxyz'])
    imgs = rb.images()
    return imgs[('agentview', 'rgb')], imgs[('agentview', 'depth')], K, E


def perceive(rb, partial=False):
    rgb, dep, K, E = _cam(rb)
    return detect(rgb, dep, K, E, partial=partial)


GRASP_MIN = 0.02   # held bottle/cookies give ~0.062; empty closed gripper ~0


def regrasp_target(rb, what, P):
    """After a missed grasp: open, move clear of the table view, re-detect target."""
    rb.gripper(False, n=10)
    rb.move([0.0, -0.05, 0.66], R_TOP, tol=0.03, rtol=0.08, chunk=25, max_calls=3, label='clear view')
    try:
        o = perceive(rb, partial=True)
        key = 'sauce_vis' if what == 'sauce' else 'cookies_vis'
        off = SAUCE_OFF if what == 'sauce' else COOK_OFF
        Pn = np.r_[np.array(o[key]) + off, P[2]]
        log('regrasp re-detect', what, Pn.round(3).tolist())
        if np.linalg.norm(Pn[:2] - P[:2]) < 0.12:
            return Pn
    except Exception as e:
        log('regrasp re-detect failed', e)
    return P


def main(ctx):
    try:
        os.makedirs('/workspace/output', exist_ok=True)
    except Exception:
        pass
    t0 = time.time()
    rb = Robot(ctx, log=log, deadline=t0 + 4350)
    try:
        run(rb)
    except EpisodeEnded as e:
        log('episode ended:', e, 'task_complete', rb.task_complete)
    except Exception:
        log('ERROR', traceback.format_exc())
    log('done steps', rb.steps, 'calls', rb.calls, 'time', round(time.time() - t0), 'task_complete', rb.task_complete)


def targets_from(o):
    S = np.r_[np.array(o['sauce_vis']) + SAUCE_OFF, Z_SAUCE]
    C = np.r_[np.array(o['cookies_vis']) + COOK_OFF, Z_COOK]
    H = np.r_[o['mw_xmax'] + HANDLE_OFF[0], o['mw_ymin'] + HANDLE_OFF[1], Z_HANDLE]
    return S, C, H


def run(rb, start='A', S_known=None):
    rb.observe()
    o = perceive(rb, partial=(start != 'A'))
    log('perception', json.dumps(o))
    S, C, H = targets_from(o)
    if S_known is not None:
        S = np.asarray(S_known, float)
    log('targets S', S.round(3).tolist(), 'C', C.round(3).tolist(), 'H', H.round(3).tolist())
    if start == 'A':
        phase_sauce(rb, S, C)
    if start in 'AC':
        phase_place_bottle(rb, S)
    if start in 'ACD':
        phase_door(rb, H)
    phase_cookies(rb, C, H)


def phase_sauce(rb, S, C):
    for att in range(3):
        rb.grip = -1.0
        rb.move([S[0], S[1], 0.56], R_TOP, tol=0.008, chunk=40, label='above sauce')
        rb.move(S, R_TOP, tol=0.003, chunk=12, fine_chunk=5, label='sauce grasp pose')
        rb.gripper(True, n=8, R_goal=R_TOP, p_goal=S)
        rb.move([S[0], S[1], 0.68], R_TOP, tol=0.01, chunk=15, label='lift sauce')
        if rb.fingers > GRASP_MIN:
            break
        log('WARN sauce grasp miss, width', round(rb.fingers, 4), 'attempt', att)
        S = regrasp_target(rb, 'sauce', S)
    P0 = np.array([C[0] - 0.001, C[1] + 0.001, 0.680])
    P1 = np.array([C[0] + 0.013, C[1] - 0.019, 0.688])
    rb.move(P0, R_TOP, tol=0.006, chunk=30, label='pour start')
    for k in range(2):
        rb.move(P1, R_POUR, tol=0.006, rtol=0.04, chunk=15, fine_chunk=5, label=f'pour{k} tilt')
        rb.hold(POUR_HOLD, R_POUR, P1)
        rb.move(P0, R_TOP, tol=0.006, rtol=0.04, chunk=15, fine_chunk=5, label=f'pour{k} upright')


def phase_place_bottle(rb, S):
    rb.grip = 1.0
    rb.move([S[0], S[1], 0.56], R_TOP, tol=0.008, chunk=30, label='above sauce place')
    rb.move([S[0], S[1], 0.485], R_TOP, tol=0.004, chunk=10, fine_chunk=5, label='place sauce')
    rb.gripper(False, n=10, R_goal=R_TOP)
    rb.move([S[0], S[1], 0.65], R_TOP, tol=0.015, chunk=12, label='retreat up')


def phase_door(rb, H):
    rb.grip = -1.0
    pre = np.array([H[0], H[1] - 0.19, H[2]])
    rb.move([H[0], H[1] - 0.20, 0.63], R_SIDE, tol=0.015, rtol=0.06, chunk=40, label='pre-handle rotate')
    rb.move(pre, R_SIDE, tol=0.005, rtol=0.03, chunk=12, fine_chunk=5, label='pre-handle')
    rb.move(H, R_SIDE, tol=0.003, rtol=0.03, chunk=20, fine_chunk=5, label='handle')
    rb.gripper(True, n=12, R_goal=R_SIDE, p_goal=H)
    if rb.fingers < 0.004:
        log('WARN handle grasp: fingers closed fully (miss?)')
    pull = np.load(os.path.join(HERE, 'pull_rel.npy'))
    rb.follow([H + d for d in pull], R_SIDE, steps_per_wp=2, label='pull door')
    rb.gripper(False, n=10, R_goal=R_SIDE)
    pe = rb.pos.copy()
    rb.move(pe + np.array([-0.05, -0.10, -0.015]), R_SIDE, tol=0.015, chunk=15, label='retreat from door')


def phase_cookies(rb, C, H):
    rb.grip = -1.0
    # move away from the robot base in side orientation, then rotate top-down en route
    rb.move([-0.12, 0.02, 0.64], R_SIDE, tol=0.03, rtol=0.1, chunk=20, max_calls=2, label='leave door')
    rb.move([0.0, -0.08, 0.64], R_TOP, tol=0.03, rtol=0.08, chunk=25, max_calls=3, label='rotate top')
    try:
        o2 = perceive(rb, partial=True)
        C2 = np.r_[np.array(o2['cookies_vis']) + COOK_OFF, Z_COOK]
        log('cookies re-detect', C2.round(3).tolist(), 'pts', o2['cookies_pts'])
        if np.linalg.norm(C2[:2] - C[:2]) < 0.05:
            C = C2
    except Exception as e:
        log('cookies re-detect failed', e)
    for att in range(3):
        rb.grip = -1.0
        rb.move([C[0], C[1], 0.58], R_TOP, tol=0.008, chunk=30, label='above cookies')
        rb.move(C, R_TOP, tol=0.003, chunk=12, fine_chunk=5, label='cookies grasp pose')
        rb.gripper(True, n=8, R_goal=R_TOP, p_goal=C)
        rb.move([C[0], C[1], 0.64], R_TOP, tol=0.015, chunk=12, max_calls=3, label='lift cookies')
        if rb.fingers > GRASP_MIN:
            break
        log('WARN cookies grasp miss, width', round(rb.fingers, 4), 'attempt', att)
        C = regrasp_target(rb, 'cookies', C)
    rb.move([0.02, 0.0, 0.64], R_SIDE, tol=0.015, rtol=0.05, chunk=30, max_calls=4, label='carry+rotate side')
    insert_cookies(rb, H)


def insert_cookies(rb, H):
    fx = H[0] + PLACE_REL[0]
    zc = Z_INSERT
    rb.move([fx, H[1] - 0.20, zc], R_SIDE, tol=0.008, rtol=0.04, chunk=20, label='mw front')
    # push in stepwise, watching for success (episode ends on success)
    for yy in [H[1] - 0.10, H[1] - 0.05, H[1] - 0.01, H[1] + 0.03]:
        rb.move([fx, yy, zc], R_SIDE, tol=0.006, chunk=10, fine_chunk=5, max_calls=3, label=f'insert y={yy:.3f}')
        log('task_complete', rb.task_complete)
    rb.gripper(False, n=8, R_goal=R_SIDE)
    log('after release task_complete', rb.task_complete)
    rb.move([fx, H[1] - 0.12, zc + 0.02], R_SIDE, tol=0.01, chunk=12, max_calls=2, label='withdraw')
    # fallback: push whatever is in front of the opening further in with closed gripper
    rb.grip = 1.0
    rb.move([fx, H[1] - 0.12, 0.48], R_SIDE, tol=0.01, chunk=10, max_calls=2, label='low')
    for yy in [H[1] - 0.04, H[1] + 0.02, H[1] + 0.06]:
        rb.move([fx, yy, 0.48], R_SIDE, tol=0.008, chunk=10, max_calls=2, label=f'push y={yy:.3f}')
        log('task_complete', rb.task_complete)

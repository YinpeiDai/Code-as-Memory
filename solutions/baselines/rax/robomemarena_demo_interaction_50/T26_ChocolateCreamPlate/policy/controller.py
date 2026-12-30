"""T26 ChocolateCreamPlate controller: pick chocolate then cream from plate1, place on plate2."""
import base64, io, json, os, sys, time, traceback
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from motion import Robot, yaw_down, rotvec_to_mat, mat_to_rotvec, parse  # noqa: E402
from perception import detect_scene, pose_from_gl, backproject, TABLE_Z  # noqa: E402

OUT = '/workspace/output'
MIN_BLOB = 10
DROP_GAP = 0.005
GRASP_R = rotvec_to_mat([2.9, -1.2, 0.0])      # demo grasp orientation (yaw ~ -45 deg)
PLACE_R = yaw_down(0.0)                         # demo place orientation
SAFE_Z = 0.69
PLACE_Z = 0.525
# grasp target offsets (tcp - detected centroid), from 50 demos
OFFS = {'chocolate': np.array([-0.012, -0.004]), 'cream': np.array([0.0, 0.0])}
GRASP_DZ = {'chocolate': -0.022, 'cream': -0.024}
GRASP_Z_RANGE = {'chocolate': (0.445, 0.456), 'cream': (0.433, 0.450)}


class Log:
    def __init__(self):
        os.makedirs(OUT, exist_ok=True)
        self.f = open(os.path.join(OUT, 'controller_log.txt'), 'a')
        self.t0 = time.time()

    def __call__(self, *a):
        s = '[%7.1f] ' % (time.time() - self.t0) + ' '.join(str(x) for x in a)
        print(s)
        try:
            self.f.write(s + '\n'); self.f.flush()
        except Exception:
            pass


def decode_obs(meta, reply):
    imgs = [b for b in reply['content'] if b.get('type') == 'image']
    att = meta.get('attachments', [])
    out = {}
    blocks = reply['content']
    for a in att:
        b = blocks[a['content_index']]
        im = Image.open(io.BytesIO(base64.b64decode(b['data'])))
        arr = np.array(im)
        out[(a['camera'], a['kind'])] = arr
    return out


def cam_params(meta, cam):
    K = np.array(meta['camera_intrinsics'][cam]['matrix'], float)
    p = meta['camera_poses'][cam]
    R, t = pose_from_gl(p['position_m'], p['quaternion_wxyz'])
    return K, R, t


BLIND_PRIOR = {  # demo means of expert grasp / release tcp (50 demos) for when rendering fails
    'chocolate': np.array([0.202, -0.232, 0.454]),
    'cream': np.array([0.208, -0.150, 0.441]),
    'plate2': np.array([0.179, 0.122, 0.432]),
}


def images_ok(meta, ims):
    try:
        rgb = ims[('agentview', 'rgb')]
        dep = ims[('agentview', 'depth')]
        return float(rgb[..., :3].mean()) > 8 and float((dep > 0).mean()) > 0.5
    except Exception:
        return False


def perceive(robot, log, tag='', retries=6):
    for k in range(retries + 1):
        meta, reply = robot.observe()
        ims = decode_obs(meta, reply)
        if images_ok(meta, ims):
            break
        log('BAD IMAGES (black/invalid depth)', tag, 'try', k)
        if k < retries and not robot.ended:
            robot.hold(-1 if robot.fingers[0] - robot.fingers[1] > 0.07 else 1, 5)
    else:
        return None
    rgb = ims[('agentview', 'rgb')][..., :3]
    dep = ims[('agentview', 'depth')].astype(np.float32) * 0.001
    K, R, t = cam_params(meta, 'agentview')
    sc = detect_scene(rgb, dep, K, R, t)
    for n in ('chocolate', 'cream'):
        if sc[n] is not None and sc[n]['n'] < MIN_BLOB:
            log('ignoring tiny', n, 'blob', sc[n]['n'])
            sc[n] = None
    def fmt(o):
        return None if o is None else (np.round(o['xyz'], 3).tolist(), o['n'])
    log('perceive', tag, 'choc', fmt(sc['chocolate']), 'cream', fmt(sc['cream']),
        'plates', [(np.round(p['xyz'], 3).tolist(), p['n']) for p in sc['plates']])
    return sc


def pick_plate2(sc, plate1_hint):
    """plate2 = largest white plate far from plate1 (where objects are)."""
    cands = [p for p in sc['plates'] if p['n'] >= 8]
    if not cands:
        return None
    best = max(cands, key=lambda p: np.linalg.norm(p['xyz'][:2] - plate1_hint[:2]))
    if np.linalg.norm(best['xyz'][:2] - plate1_hint[:2]) < 0.12:
        return None
    return best['xyz']


def via(robot, p, R, grip, vmax=1.0, settle=3):
    """Loose pass-through move (single open-loop segment)."""
    return robot.servo(p, R, grip, tol=0.012, rtol=0.08, max_iter=1, vmax=vmax, settle=settle)


def pick(robot, log, name, obj):
    xy = obj['xyz'][:2] + OFFS[name]
    lo, hi = GRASP_Z_RANGE[name]
    gz = float(np.clip(obj['top'] + GRASP_DZ[name], lo, hi))
    s0 = robot.steps
    log('pick', name, 'xy', np.round(xy, 3), 'z', round(gz, 3))
    robot.servo([xy[0], xy[1], gz + 0.08], GRASP_R, -1, tol=0.005, rtol=0.04, max_iter=3, settle=5)
    robot.servo([xy[0], xy[1], gz], GRASP_R, -1, tol=0.003, rtol=0.04, max_iter=3, vmax=0.5, settle=6)
    log('at grasp', np.round(robot.state, 3), 'steps', robot.steps - s0)
    robot.hold(1, 16)
    log('closed fingers', np.round(robot.fingers, 4))
    via(robot, [xy[0], xy[1], gz + 0.10], GRASP_R, 1, vmax=0.7, settle=0)
    f = robot.fingers
    held = (f[0] - f[1]) > 0.008
    log('lifted', np.round(robot.state, 3), 'held', held, 'steps', robot.steps - s0)
    return held


def place(robot, log, p2, z=PLACE_Z):
    s0 = robot.steps
    robot.servo([p2[0], p2[1], z + 0.05], PLACE_R, 1, tol=0.005, rtol=0.04, max_iter=3, settle=5)
    g = robot.fingers[0] - robot.fingers[1]
    if g < DROP_GAP:
        log('DROPPED during carry, gap', round(float(g), 4))
        robot.hold(-1, 4)
        return False
    robot.servo([p2[0], p2[1], z], PLACE_R, 1, tol=0.003, rtol=0.04, max_iter=3, vmax=0.5, settle=6)
    log('at place', np.round(robot.state, 3), 'steps', robot.steps - s0)
    robot.hold(-1, 10)
    via(robot, [p2[0], p2[1], z + 0.10], PLACE_R, -1, vmax=0.8, settle=0)
    log('released, steps', robot.steps - s0)
    return True


def main(ctx):
    log = Log()
    robot = Robot(ctx, log)
    try:
        run(robot, log)
    except Exception as ex:
        log('EXC', repr(ex), traceback.format_exc())
    log('done steps', robot.steps, 'remaining', robot.remaining, 'ended', robot.ended)


HOME = np.array([-0.05, 0.0, 0.67])
ON_PLATE_R = 0.07
NATIVE_STEP_GUARD = 780   # suspected native horizon ~800 steps


def on_plate(obj, p2):
    return obj is not None and np.linalg.norm(obj['xyz'][:2] - p2[:2]) < ON_PLATE_R


def park(robot, log):
    via(robot, [robot.pos[0], robot.pos[1], SAFE_Z], robot.rot, -1 if robot.fingers[0] - robot.fingers[1] > 0.07 else 1, vmax=1.0, settle=0)
    robot.servo(HOME, PLACE_R, -1, tol=0.02, rtol=0.1, max_iter=1, settle=4)


def blind_run(robot, log, names=('chocolate', 'cream'), p2=None):
    """No usable images: use demo-mean positions with gripper-gap feedback."""
    log('BLIND MODE', names)
    p2 = BLIND_PRIOR['plate2'] if p2 is None else p2
    OFFL = {'chocolate': [(0, 0), (0.025, 0), (-0.025, 0), (0, 0.012), (0, -0.012)],
            'cream': [(0, 0), (0.018, 0), (-0.018, 0), (0, 0.014), (0, -0.014)]}
    for name in names:
        offs = OFFL[name]
        for dx, dy in offs:
            if robot.ended or robot.steps > NATIVE_STEP_GUARD:
                return
            b = BLIND_PRIOR[name]
            obj = {'xyz': np.array([b[0] + dx - OFFS[name][0], b[1] + dy - OFFS[name][1], b[2]]),
                   'top': b[2] - GRASP_DZ[name], 'n': 0}
            if pick(robot, log, name, obj):
                if place(robot, log, p2):
                    break
            else:
                robot.hold(-1, 6)
                via(robot, [robot.pos[0], robot.pos[1], SAFE_Z], GRASP_R, -1, settle=0)


def run(robot, log):
    sc = perceive(robot, log, 'start')
    if sc is None:
        return blind_run(robot, log)
    choc, cream = sc['chocolate'], sc['cream']
    if choc is None or cream is None:
        log('missing objects at start')
        park(robot, log)
        sc = perceive(robot, log, 'start2')
        if sc is None:
            return blind_run(robot, log)
        choc, cream = sc['chocolate'], sc['cream']
        if choc is None or cream is None:
            return
    p1 = (choc['xyz'] + cream['xyz']) / 2
    p2 = pick_plate2(sc, p1)
    if p2 is None:
        log('no plate2'); return
    log('plate2', np.round(p2, 3))
    fails = {'chocolate': 0, 'cream': 0}
    parked = False
    nudges = 0
    placed = set()
    for rnd in range(8):
        if robot.ended or robot.steps > NATIVE_STEP_GUARD:
            return
        todo = [n for n in ('chocolate', 'cream') if not on_plate(sc[n], p2)]
        log('round', rnd, 'todo', todo, 'steps', robot.steps)
        if not todo:
            if parked:
                nudges += 1
                if nudges > 1:
                    log('both on plate2 but not ended; giving up'); return
                log('both on plate2 but not ended; re-placing cream')
                todo = ['cream']
            else:
                park(robot, log); parked = True
                sc = perceive(robot, log, 'verify')
                if sc is None:
                    return blind_run(robot, log, [n for n in ('chocolate', 'cream') if n not in placed], p2)
                continue
        name = todo[0]
        obj = sc[name]
        if obj is None:
            if not parked:
                park(robot, log); parked = True
                sc = perceive(robot, log, 'lost ' + name)
                if sc is None:
                    return blind_run(robot, log, [n for n in ('chocolate', 'cream') if n not in placed], p2)
                continue
            log('cannot find', name); return
        parked = False
        held = pick(robot, log, name, obj)
        if held:
            if not place(robot, log, p2):
                park(robot, log); parked = True
                sc = perceive(robot, log, 'after drop ' + name)
                if sc is None:
                    return blind_run(robot, log, [n for n in ('chocolate', 'cream') if n not in placed], p2)
                continue
        else:
            fails[name] += 1
            log('grasp failed', name, fails[name])
            robot.hold(-1, 6)
            via(robot, [robot.pos[0], robot.pos[1], SAFE_Z], GRASP_R, -1, settle=0)
        if robot.ended:
            return
        if held and name == 'chocolate':
            placed.add('chocolate')
        sc = perceive(robot, log, 'after ' + name)
        if sc is None:
            rest = [n for n in ('chocolate', 'cream') if n not in placed]
            return blind_run(robot, log, rest, p2)

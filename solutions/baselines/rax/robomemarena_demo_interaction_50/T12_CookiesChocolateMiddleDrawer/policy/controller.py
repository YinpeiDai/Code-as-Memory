"""T12 CookiesChocolateMiddleDrawer controller.

Pipeline (each step verifies with a measurement; failures escalate / retry):
  PERCEIVE   start obs -> middle handle grasp point (h), cookies, chocolate box centres
  OPEN       approach handle with gripper pointing +y, close, pull -y, release, back off
  VERIFY_OPEN  from a clear view (arm over cookies), detect handle displaced toward -y;
             opening < OPEN_MIN -> re-grasp at the measured handle and pull again (max 3 tries)
  PICK(obj)  re-detect box, top-down grasp at table level, check finger width, lift & re-check;
             miss -> re-detect and retry (max 3)
  PLACE(obj) carry high, lower over drawer interior until z target or stall, release, retreat
  order: OPEN, PICK cookies, PLACE cookies, PICK chocolate, PLACE chocolate.
The episode ends natively on task completion (EpisodeEnded is caught and main returns).
"""
import json, os, time, traceback
import numpy as np

from robot import Robot, EpisodeEnded, R_DOWN, R_FWD_Y, R_to_rotvec
from perception import parse_obs, agent_points, detect_handle, detect_box, detect_open_handle

VERSION = 'v14'
# ---- tunables (tested ranges / evidence) ----
HANDLE_PRIOR = np.array([0.138, 0.452, 0.607])  # demo mean; only used if detection fails
COOKIES_PRIOR = (0.221, -0.329)                   # demos +-5 mm
CHOC_PRIOR = (-0.218, -0.328)                     # demos +-5 mm
CHOC_X_OFFSET = -0.012       # expert grasps chocolate ~1.5 cm toward -x of visible centre
GRASP_Z = 0.433              # tcp z at grasp (expert 0.433), table top ~0.43
PRE_GRASP_Z = 0.56
CARRY_Z = 0.76               # 0.82-0.86 reached full extension -> stuck arm (4 incidents); drawer front ~0.64
TRANSIT_VMAX = 0.6          # long moves; 1.0 saturates and twice led to stuck/tilted arm, 0.7 once
TRANSIT_CHUNK = 6           # steps per call on long moves (per-call overhead up to 2.7 s on slow hosts)
RELEASE_RISE_Z = 0.77       # after release; 0.85 is beyond reach above the drawer (arm stretched -> later stuck)
LIFT_Z = 0.65               # lift at the box before carrying
LIFT_Z_FAR = 0.60           # lower lift target when the box is near the reach boundary
BASE_XY = (-0.51, 0.0)      # robot base (FK fit to expert joints, 0.17 mm RMS)
LIFT_FREE_RADIUS = 0.70     # grasps farther than this from the base are lifted inward
LIFT_MAX_SHIFT = 0.05       # cookies (r~0.80) -> shift 0.05 m toward the base while lifting
DROP_Z = 0.72
DROP_DX_FROM_HANDLE = -0.015 # drawer centre is ~1-2 cm -x of the handle centre; also closer to the base
DROP_MAX_R = 0.70           # v13: drop radius from base capped (stuck-arm after release at r .74-.77, j4 near straight)
PULL_CHUNK = 6              # pull: steps per open-loop chunk
PULL_V = 0.5                # pull: -y command (v<=v10 pulled at vmax 0.5)
PULL_STALL = 0.005          # pull: chunk progress below this = drawer at travel end
PULL_DIST = 0.24             # expert pulls 0.24; drawer stops ~0.17-0.20
OPEN_MIN = 0.12              # min measured opening (closed handle y - open handle y); demos open ~0.17
OPEN_TRIES = 5              # >3 only if >=1000 steps remain
DROP_DY_FROM_OPEN = 0.075    # drop y = measured open handle y + this (expert ~0.07-0.08)
HOLD_MIN_WIDTH = 0.010       # finger gap (f0-f1) below this after closing on a box = missed
HANDLE_MAX_WIDTH = 0.035    # wider = fingers blocked by the drawer front, not on the handle (0.0687 seen)
HANDLE_MIN_WIDTH = 0.010    # handle grip width 0.017 when caught, ~0.004 when missed

VIEW_POS = [-0.05, 0.0, 0.75]
HOME_HOLD = 6   # steps held at VIEW/home between work zones (null-space posture relaxes toward home branch)  # arm occludes neither cabinet nor boxes (start pose is (-0.058,0,0.671))

LOG_PATH = '/workspace/output/controller_log.txt'
# exploration-only fault injection (unset in rehearsal/formal): comma list of
#   handle  -> first handle attempt aimed 5 cm short (grasps air);  box -> first grasp of each box 6 cm off in y
FAULTS = set(x for x in os.environ.get('T12_FAULTS', '').split(',') if x)


class Log:
    def __init__(self):
        self.t0 = time.time()
        try:
            os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
            self.f = open(LOG_PATH, 'a')
        except Exception:
            self.f = None

    def __call__(self, *a):
        s = '[%s %6.1fs] ' % (VERSION, time.time() - self.t0) + ' '.join(str(x) for x in a)
        print(s, flush=True)
        if self.f:
            try:
                self.f.write(s + '\n'); self.f.flush()
            except Exception:
                pass


def move(r, pos, R, tol=0.01, rtol=0.06, max_steps=250, log=None, vmax=None, chunk=TRANSIT_CHUNK, max_chunk=40,
         fast=True):
    """servo with one escalation: if it ends far from the goal, detour via a raised
    midpoint (posture reset) and try again."""
    vmax = TRANSIT_VMAX if vmax is None else vmax
    if fast:
        e = r.servo_fast(pos, R, vmax=vmax, max_steps=max_steps, tol=tol, rtol=rtol, stall_chunks=5, chunk=chunk,
                         max_chunk=max_chunk)
    else:
        e = r.servo(pos, R, max_steps=max_steps, tol=tol, rtol=rtol, stall_chunks=5, vmax=vmax, chunk=chunk)
    if e > max(3 * tol, 0.02):
        p = r.pos
        mid = [(p[0] + pos[0]) / 2, (p[1] + pos[1]) / 2, 0.72]
        if log: log('MOVE escalation: err %.3f at %s -> via %s' % (e, p.round(3), np.round(mid, 3)))
        r.servo(mid, R, max_steps=80, tol=0.02, rtol=0.15, stall_chunks=6, vmax=0.5)
        e = r.servo(pos, R, max_steps=max_steps, tol=tol, rtol=rtol, stall_chunks=8, vmax=0.5)
    return e


def fresh_points(r):
    """Agentview world points; sets r.percept_ok (False when the renderer delivers blank frames:
    v13 run 2 had all-zero rgb+depth for the whole episode)."""
    r.observe()
    o = parse_obs(r.last)
    try:
        r.percept_ok = bool((o[('agentview', 'depth')] > 0).mean() > 0.5)
    except Exception:
        r.percept_ok = False
    return agent_points(o)


def lift_clear(r, z=0.70):
    """Raise to at least z keeping current orientation."""
    p = r.pos
    if p[2] < z:
        r.servo([p[0], p[1], z], None, max_steps=60)


def go_staging(r, h, R):
    """Staged path near the cabinet: high-ish point 17 cm in front of the handle,
    change orientation there (slowly), never rotate while translating near the cabinet."""
    S = [h[0], h[1] - 0.17, 0.66]
    if r.pos[2] < 0.6:
        r.servo([r.pos[0], r.pos[1], 0.66], None, max_steps=40, tol=0.01, rtol=0.2)
    r.servo_fast(S, None, vmax=0.6, max_steps=120, tol=0.01, rtol=1.0)
    r.servo(S, R, max_steps=100, vmax=0.3, tol=0.006, rtol=0.05)


def pull(r, log, h):
    """Pull the grasped handle -y at constant speed in open-loop chunks of PULL_CHUNK steps (v11:
    was 4 cm closed-loop segments = ~25 calls), proportional correction of x/z/orientation,
    stop at PULL_DIST or when a chunk makes < PULL_STALL m progress (drawer travel end)."""
    y_end = h[1] - PULL_DIST; used = 0
    while used < 100:
        p = r.pos
        if p[1] <= y_end: break
        er = R_to_rotvec(R_FWD_Y @ r.R.T)
        n = PULL_CHUNK
        a = [float(np.clip((h[0] - p[0]) / 0.05 / n * 2, -0.3, 0.3)), -PULL_V,
             float(np.clip((h[2] - p[2]) / 0.05 / n * 2, -0.3, 0.3))]
        ar = list(np.clip(er / 0.5 / n * 2, -0.5, 0.5))
        r.step([a + ar + [r.grip]] * n); used += n
        if p[1] - r.pos[1] < PULL_STALL:
            log('OPEN pull stalled at y %.3f (drawer travel end?)' % r.pos[1]); break


def open_drawer(r, log, h):
    """Grasp the handle at h with gripper pointing +y and pull -y."""
    h = np.asarray(h, float)
    pre = h + np.array([0, -0.07, 0])
    go_staging(r, h, R_FWD_Y)
    r.servo(pre, R_FWD_Y, grip=-1, max_steps=80, tol=0.008)
    e = r.servo(h, R_FWD_Y, grip=-1, max_steps=60, vmax=0.5, chunk=3)
    log('OPEN insert err %.4f pos %s' % (e, r.pos.round(3)))
    r.gripper(True, 12)
    w = r.fingers
    log('OPEN handle grip width %.4f' % w)
    if w < HANDLE_MIN_WIDTH or w > HANDLE_MAX_WIDTH:
        r.gripper(False, 8)
        r.servo(r.pos + np.array([0, -0.06, 0]), R_FWD_Y, max_steps=40)
        go_staging(r, h, R_DOWN)
        return False, 'missed handle (width %.4f)' % w
    pull(r, log, h)
    log('OPEN pulled to %s width %.4f' % (r.pos.round(3), r.fingers))
    r.gripper(False, 8)
    r.servo(r.pos + np.array([0, -0.05, 0]), R_FWD_Y, max_steps=40, tol=0.01)
    r.servo(r.pos + np.array([0, 0, 0.06]), R_FWD_Y, max_steps=40, tol=0.01)
    r.servo(r.pos, R_DOWN, max_steps=100, vmax=0.3, tol=0.01, rtol=0.05)
    return True, 'pulled'


def pick(r, log, name, prior, xoff=0.0):
    for attempt in range(3):
        lift_clear(r, 0.65)
        r.grip = -1
        c = None
        if attempt == 0 and r.pos[1] > 0.15:
            transit_from_drawer(r, log)
        if attempt == 0:
            # first try: detect from where the arm is (VIEW pose after opening, or above the
            # drawer after the first placement - neither occludes the boxes in agentview)
            P = fresh_points(r)
            c, info = detect_box(P, prior)
            log('PICK %s attempt %d detect-here %s %s' % (name, attempt, None if c is None else c.round(3), info))
        if c is None:
            move(r, VIEW_POS, R_DOWN, log=log)
            P = fresh_points(r)
            c, info = detect_box(P, prior)
            if c is None:
                c, info = detect_box(P, prior, r=0.12)
            log('PICK %s attempt %d detect-view %s %s' % (name, attempt, None if c is None else c.round(3), info))
        if c is None and not getattr(r, 'percept_ok', True):
            c = np.array([prior[0], prior[1], 0.45])
            log('PICK %s blind (no camera data): using prior %s' % (name, c.round(3)))
        if c is None:
            r.hold(5)
            continue
        gx, gy = c[0] + xoff, c[1] + (0.06 if ('box' in FAULTS and attempt == 0) else 0.0)
        move(r, [gx, gy, PRE_GRASP_Z], R_DOWN, tol=0.006, rtol=0.05, vmax=TRANSIT_VMAX, log=log)
        # descend; stall exit (box/edge under a finger) with a lenient window so slow final
        # convergence is not mistaken for a stall
        r.servo([gx, gy, 0.45], R_DOWN, max_steps=60, vmax=0.6, tol=0.008, stall_chunks=6, stall_eps=0.001)
        e = r.servo([gx, gy, GRASP_Z], R_DOWN, max_steps=30, vmax=0.3, stall_chunks=6, stall_eps=0.001)
        r.gripper(True, 12)
        w = r.fingers
        log('PICK %s closed width %.4f pos %s err %.4f' % (name, w, r.pos.round(3), e))
        if w < HOLD_MIN_WIDTH:
            r.gripper(False, 8)
            continue
        # v10: lift closed-loop while pulling the hand toward the robot base. A straight vertical
        # lift at the far box (radius ~0.8 m) runs into the reach boundary (IK fails above z~0.64,
        # elbow straight) and the arm then got stuck (v9 incident); the expert also drifts inward.
        lx, ly, lz = lift_point(gx, gy)
        r.servo([lx, ly, lz], R_DOWN, max_steps=60, vmax=0.6, tol=0.01, rtol=0.08, stall_chunks=6)
        log('PICK %s lift to %s reached %s' % (name, np.round([lx, ly, lz], 3), r.pos.round(3)))
        w = r.fingers
        log('PICK %s lifted width %.4f' % (name, w))
        if w < HOLD_MIN_WIDTH:
            r.gripper(False, 8)
            continue
        return True
    return False


def lift_point(gx, gy):
    """Post-grasp lift target: LIFT_Z, shifted toward the base in xy when the grasp is far."""
    d = np.array([gx - BASE_XY[0], gy - BASE_XY[1]])
    rad = float(np.linalg.norm(d))
    shift = float(np.clip(rad - LIFT_FREE_RADIUS, 0.0, LIFT_MAX_SHIFT))
    lx, ly = np.array([gx, gy]) - d / max(rad, 1e-6) * shift
    return float(lx), float(ly), (LIFT_Z_FAR if shift > 0.01 else LIFT_Z)


def drop_point(hx, y_open):
    tx, ty = hx + DROP_DX_FROM_HANDLE, y_open + DROP_DY_FROM_OPEN
    d = np.array([tx - BASE_XY[0], ty - BASE_XY[1]]); rad = float(np.linalg.norm(d))
    if rad > DROP_MAX_R:
        tx, ty = np.array([BASE_XY[0], BASE_XY[1]]) + d / rad * DROP_MAX_R
    return float(tx), float(ty)


def transit_from_drawer(r, log):
    """Drawer drop pose -> VIEW_POS: first straight back (-y) at moderate height to
    un-stretch the arm, then to the view pose."""
    p = r.pos
    # v12: closed-loop only (as v5, the successful run). Open-loop servo_fast chunks from the drop pose
    # preceded the stuck arm at (0.185,0.185,0.78) in v8 and v11 (same spot both times).
    # v13: retreat also toward the base (-x): the -y retreat drifted +x/+z and got stuck at (0.20,0.19,0.81) (v12 run 7)
    r.servo([p[0] - 0.06, 0.20, 0.74], R_DOWN, max_steps=60, tol=0.02, rtol=0.1,
            vmax=0.5, chunk=4, stall_chunks=6)
    e = move(r, VIEW_POS, R_DOWN, log=log, fast=False)
    r.hold(HOME_HOLD)
    log('TRANSIT drawer->view err %.3f pos %s rot %s oriprio %d fastcalls %d ratio %.3f' % (e, r.pos.round(3), r.state[3:6].round(2), r.ori_priority_steps, r.fast_calls, r.fast_ratio))


def go_home(r, log, tag):
    """Transit between work zones always passes the home/view pose: every move that started there
    was reliable, while direct box<->drawer moves left the arm in stuck postures (4 incidents)."""
    # short open-loop chunks: long chunks from a stretched posture drifted 0.8 rad in yaw (v9)
    e = move(r, VIEW_POS, R_DOWN, tol=0.02, rtol=0.08, log=log, max_chunk=15)
    r.hold(HOME_HOLD)
    log('HOME (%s) err %.3f pos %s rot %s' % (tag, e, r.pos.round(3), r.state[3:6].round(2)))
    return e


def place(r, log, name, tx, ty):
    go_home(r, log, 'carry ' + name)
    move(r, [tx, ty, CARRY_Z], R_DOWN, tol=0.006, rtol=0.06, vmax=TRANSIT_VMAX, log=log)
    w = r.fingers
    log('PLACE %s over drawer %s width %.4f' % (name, r.pos.round(3), w))
    if w < HOLD_MIN_WIDTH:
        log('PLACE %s object lost in transit' % name)
        return False
    # lower until target or stall (v11: one servo with stall exit; the old 4-step loop made 1-step calls)
    r.servo([tx, ty, DROP_Z], R_DOWN, max_steps=40, vmax=0.5, chunk=6, tol=0.008, rtol=0.1,
            stall_chunks=3, stall_eps=0.002)
    if r.last_servo_stalled: log('PLACE lower stalled at z %.3f' % r.pos[2])
    r.gripper(False, 8)
    r.servo([r.pos[0], r.pos[1], RELEASE_RISE_Z], R_DOWN, max_steps=30, tol=0.01, rtol=0.08)
    log('PLACE %s released at %s' % (name, r.pos.round(3)))
    return True


def open_and_verify(r, log):
    """Returns (h, y_open, verified)."""
    P = fresh_points(r)
    h, info = detect_handle(P)
    log('PERCEIVE handle', None if h is None else h.round(4), info)
    if h is None:
        h = HANDLE_PRIOR.copy(); log('PERCEIVE handle fallback prior')
    hy_closed = h[1]
    # ---- open drawer, verify from clear view ----
    y_open = None; verified = False
    target = h.copy()
    for attempt in range(OPEN_TRIES):
        if attempt >= 3 and (r.remaining or 0) < 1000:
            break
        tgt = target + (np.array([0, -0.05, 0]) if ('handle' in FAULTS and attempt == 0) else 0)
        ok, why = open_drawer(r, log, tgt)
        log('OPEN attempt %d: %s %s' % (attempt, ok, why))
        if ok and not getattr(r, 'percept_ok', True):
            log('OPEN blind (no camera data): trusting pull, assuming default opening')
            break
        # clear view of the cabinet
        r.grip = -1
        move(r, VIEW_POS, R_DOWN, log=log)
        P = fresh_points(r)
        y, info = detect_open_handle(P, h[0], hy_closed)
        opening = None if y is None else hy_closed - y
        log('VERIFY_OPEN y_open %s opening %s %s' % (y, opening, info))
        if y is not None and opening >= OPEN_MIN:
            y_open = y; verified = True; break
        if y is not None and opening > 0.03:
            target = np.array([h[0], y - 0.001, h[2]])   # partially open: re-grasp where it is
        else:
            # not detected moved: retry from fresh detection
            h2, info2 = detect_handle(P)
            if h2 is not None and abs(h2[1] - hy_closed) < 0.05:
                target = h2
            log('OPEN retry target', target.round(3))
    if y_open is None:
        y_open = hy_closed - 0.17
        log('OPEN unverified, assuming y_open %.3f' % y_open)
    return h, y_open, verified


def run(r, log):
    h, y_open, verified = open_and_verify(r, log)
    tx, ty = drop_point(h[0], y_open)
    log('drop target', round(tx, 3), round(ty, 3))
    for name, prior, xoff in [('cookies', COOKIES_PRIOR, 0.0), ('chocolate', CHOC_PRIOR, CHOC_X_OFFSET)]:
        for attempt in range(3):
            if not pick(r, log, name, prior, xoff):
                log('PICK %s failed' % name); break
            if place(r, log, name, tx, ty):
                break
    log('pipeline done; steps', r.nsteps, 'remaining', r.remaining)


def main(ctx):
    log = Log()
    log('start')
    r = Robot(ctx, log=log)
    for rnd in range(3):
        try:
            run(r, log)
            break
        except EpisodeEnded:
            log('episode ended (steps %s, remaining %s)' % (r.nsteps, r.remaining))
            return
        except Exception as ex:
            log('EXCEPTION', repr(ex), traceback.format_exc())
            if r.ended: return
            try:
                r.observe()
                if r.ended: return
            except Exception:
                time.sleep(1.0)
    # task not ended: hold briefly then return
    try:
        if not r.ended:
            r.hold(5)
    except Exception:
        pass
    log('main return; ended', r.ended)

"""VideoPlaceButton controller.

1. Read the instruction (cube colour, before/after) and the conditioning video (front frames).
2. Video: the cube dwells on target A, the button is pressed, the cube dwells on target B
   (then is moved to a fresh spot). In hard episodes two targets swap places afterwards.
   Answer = A ("before") or B ("after"), following the swap.
3. Pick the cube (front-camera localisation, yaw from its top face) and place it on the answer target.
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

import perception as P  # noqa: E402
import video_logic as VL  # noqa: E402
import mcpio  # noqa: E402
import video as V  # noqa: E402

OUT = '/workspace/output'
LOGF = None
T0 = time.time()

Z_HOVER = 0.11
Z_GRASP = 0.019
Z_CARRY = 0.13
Z_PLACE = 0.022
MAX_STEP = 0.02      # metres per control step for empty moves
CARRY_STEP = 0.012   # metres per control step while holding the cube
POS_SCALE = 0.05
WALL_LIMIT = 3900.0   # seconds (episode timeout 4500 s incl. startup)
ROT_SCALE = 0.5


def log(*a):
    global LOGF
    msg = ' '.join(str(x) for x in a)
    line = f'[{time.time() - T0:7.1f}s] {msg}'
    try:
        print(line, flush=True)
    except Exception:
        pass
    try:
        if LOGF is None:
            os.makedirs(OUT, exist_ok=True)
            LOGF = open(os.path.join(OUT, 'vpb_log.txt'), 'a')
        LOGF.write(line + '\n')
        LOGF.flush()
    except Exception:
        pass


class EpisodeOver(Exception):
    pass


def yaw_of(R):
    return float(np.arctan2(R[1, 0], R[0, 0]))


def Rz(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def rotvec(Rm):
    """Axis-angle vector of rotation matrix."""
    c = (np.trace(Rm) - 1) / 2
    c = min(1.0, max(-1.0, c))
    th = np.arccos(c)
    if th < 1e-6:
        return np.zeros(3)
    if th > np.pi - 1e-3:
        # near pi: axis from the largest diagonal
        i = int(np.argmax(np.diag(Rm)))
        v = Rm[:, i] + np.eye(3)[i]
        v = v / (np.linalg.norm(v) + 1e-12)
        return v * th
    w = np.array([Rm[2, 1] - Rm[1, 2], Rm[0, 2] - Rm[2, 0], Rm[1, 0] - Rm[0, 1]]) / (2 * np.sin(th))
    return w * th


class Robot:
    def __init__(self, ctx):
        self.ctx = ctx
        self.spec = None
        self.state = None
        self.metas = []
        self.images = []
        self.front = None
        self.front_tf = 'id'
        self.ended = False
        self.steps = 0
        self.grip_cmd = -1.0
        self.dead_pos = mcpio.HOME_POS.copy()
        self.dead_yaw = 0.0
        self.calls = 0
        self.max_steps = None

    # -- tool names differ between benchmark builds (plus_* / robomme_*) ------
    def call(self, kind, **kw):
        names = getattr(self, '_names', {})
        self._names = names
        if kind in names:
            return self.ctx.call(names[kind], **kw)
        last = None
        for nm in ('plus_' + kind, 'robomme_' + kind, kind):
            try:
                r = self.ctx.call(nm, **kw)
                names[kind] = nm
                log(f'tool for {kind}: {nm}')
                return r
            except Exception as ex:
                last = ex
                log(f'tool {nm} failed: {repr(ex)[:300]}')
        raise last

    # -- replies -------------------------------------------------------------
    def _absorb(self, reply, tag):
        metas, texts, images = mcpio.decode_reply(reply)
        self.calls += 1
        if metas:
            self.metas = metas
        if images:
            self.images = images
            fr = V.classify_front(images, fallback=True)
            if fr:
                i, k, s = fr[-1]  # the current view is last (video frames, if any, come first)
                self.front = V.TRANSFORMS[k](V.to_rgb256(images[i])).copy()
                self.front_tf = k
                if s > V.FRONT_THRESH[0] - 2:
                    V.FRONT_THRESH[0] = min(40.0, s * 1.15 + 3)
                    log(f'front view matches reference loosely (score {s:.1f}); threshold -> {V.FRONT_THRESH[0]:.1f}')
            elif self.front is None and V.to_rgb256(images[0]) is not None:
                self.front = V.to_rgb256(images[0]).copy()
                log('WARNING: front view not recognised; using first image')
        flags = mcpio.find_flag(metas)
        if flags.get('episode_ended') or flags.get('task_complete') or flags.get('terminated') \
                or flags.get('truncated'):
            if not self.ended:
                log(f'episode end flags after {tag}: {flags}')
            self.ended = True
        if self.spec is not None and metas:
            st = mcpio.read_state(metas, self.spec)
            if st is not None:
                self.state = st
        return metas, texts, images

    def observe(self):
        r = self.call('observe')
        return self._absorb(r, 'observe')

    def setup(self):
        metas, texts, images = self.observe()
        self.first_texts = texts
        self.first_images = images
        try:
            st = self.call('status')
            sm, stx, _ = mcpio.decode_reply(st)
            self.status_metas = sm
            self.status_texts = stx
            for t in stx:
                log('robomme_status:', t[:3000])
            fl = mcpio.find_flag(sm)
            if fl.get('episode_ended'):
                self.ended = True
            # step budget
            for path, (kind, val) in mcpio.flatten(sm[0] if sm else {}, ''):
                pl = path.lower()
                if kind == 'num' and ('remaining' in pl and 'step' in pl):
                    self.max_steps = int(val)
        except Exception as ex:
            log('robomme_status failed', repr(ex))
            self.status_metas, self.status_texts = [], []
        for t in texts:
            log('observe text:', t[:3000])
        log(f'observe images: {[(im.shape, str(im.dtype)) for im in images]}')
        self.spec = mcpio.discover(self.metas + list(self.status_metas), log=log)
        st = mcpio.read_state(self.metas, self.spec) if self.spec.ok() else None
        self.state = st
        log('initial state:', None if st is None else {k: np.round(v, 4).tolist() for k, v in st.items()})
        return metas, texts, images

    # -- motion --------------------------------------------------------------
    def pose(self):
        if self.state is not None:
            p = np.asarray(self.state['pos'], float)
            R = self.state.get('R')
            yaw = yaw_of(R) if R is not None else self.dead_yaw
            return p, R, yaw
        return self.dead_pos.copy(), None, self.dead_yaw

    def step(self, rows):
        if self.ended:
            raise EpisodeOver()
        if time.time() - T0 > WALL_LIMIT:
            log('wall-clock guard reached; stopping')
            raise EpisodeOver()
        rows = [[float(np.clip(x, -1, 1)) for x in r] for r in rows]
        r = self.call('step', actions=rows)
        self.steps += len(rows)
        metas, texts, images = self._absorb(r, 'step')
        if self.spec is not None and self.spec.ok():
            st = mcpio.read_state(metas, self.spec) if metas else None
            if st is None:
                # step reply without state: fetch observation (no physics)
                self.observe()
        else:
            for row in rows:
                self.dead_pos = self.dead_pos + np.array(row[:3]) * POS_SCALE * 0.9
                self.dead_yaw += row[5] * ROT_SCALE * 0.9
        if self.ended:
            raise EpisodeOver()

    def move_to(self, target, yaw=None, grip=None, tol=0.004, yaw_tol=0.03, max_iter=80, vmax=MAX_STEP,
                chunk=1, name=''):
        target = np.asarray(target, float)
        if grip is not None:
            self.grip_cmd = grip
        it = 0
        while it < max_iter:
            p, R, cy = self.pose()
            e = target - p
            dist = float(np.linalg.norm(e))
            rot = np.zeros(3)
            yerr = 0.0
            if yaw is not None:
                yerr = float((yaw - cy + np.pi) % (2 * np.pi) - np.pi)
            if R is not None:
                Rd = Rz(yaw if yaw is not None else cy) @ mcpio.R_HOME
                rot = rotvec(Rd @ R.T)
                if yaw is None:
                    rot[2] = 0.0
            elif yaw is not None:
                rot = np.array([0, 0, yerr])
            if dist < tol and (np.abs(rot).max() < yaw_tol or it >= 30):
                if it >= 30 and np.abs(rot).max() >= yaw_tol:
                    log(f'move_to {name}: orientation not converged (rot err {np.round(rot, 3).tolist()})')
                return True
            # proportional with speed cap
            gain = 1.0 if dist > 0.02 else 0.65
            d = e * gain
            nrm = np.linalg.norm(d)
            if nrm > vmax:
                d = d * vmax / nrm
            rr = np.clip(rot * 0.8, -0.25, 0.25)
            row = list(d / POS_SCALE) + list(rr / ROT_SCALE) + [self.grip_cmd]
            n = 1
            if chunk > 1 and dist > 3 * vmax:
                n = min(chunk, int(dist / vmax) - 1)
            self.step([row] * max(1, n))
            it += max(1, n)
        p, R, cy = self.pose()
        log(f'move_to {name}: not converged, err={np.round(target - p, 4).tolist()}')
        return False

    def hold(self, n, grip):
        self.grip_cmd = grip
        for _ in range(n):
            self.step([[0, 0, 0, 0, 0, 0, grip]])


# ----------------------------------------------------------------------------
def gather_text(robot):
    txt = []
    for m in robot.metas + list(getattr(robot, 'status_metas', [])):
        for path, val in mcpio.find_strings([m]):
            txt.append(val)
    txt += list(getattr(robot, 'first_texts', [])) + list(getattr(robot, 'status_texts', []))
    return txt


def get_instruction(robot):
    best = None
    for s in gather_text(robot):
        low = s.lower()
        if 'cube' in low and ('before' in low or 'after' in low):
            if best is None or len(s) < len(best):
                best = s
    if best is None:
        for s in gather_text(robot):
            low = s.lower()
            if 'button' in low or 'cube' in low:
                best = s
                break
    return best


def analyse_video(robot, col, when):
    paths = [v for p, v in mcpio.find_strings(robot.metas + list(robot.status_metas))
             if ('/' in v or v.lower().endswith(V.IMG_EXT)) and len(v) < 400]
    vid = V.find_video(extra_paths=paths, reply_images=robot.first_images, log=log)
    if vid is None:
        log('NO VIDEO FOUND')
        return None, None
    frames, steps, src = vid
    log(f'video source {src}: {len(frames)} frames, steps {steps[:3]}..{steps[-3:]}')
    try:
        P.choose_ring_hue([frames[0], frames[len(frames) // 2], frames[-1]], log=log)
        log(f'ring hue {P.RING_HUE[0]}')
    except Exception as ex:
        log('ring hue learning failed', repr(ex))
    try:
        r = VL.decide(frames, steps, robot.instruction or '', log=log)
    except Exception as ex:
        log('video decision failed', repr(ex))
        log(traceback.format_exc())
        return None, None
    if r is None or r.get('home') is None:
        return None, r
    t = r['targets'][r['home']]
    log(f'answer: home {r["home"]} world {np.round(r["world"], 4).tolist()} pixel ({t["u"]:.1f},{t["v"]:.1f})')
    return (t['u'], t['v']), r


def locate_target(robot, uv_ref, info):
    """World xy of answer target from the current front image (fallback: video reference)."""
    cur = P.detect_targets(robot.front) if robot.front is not None else []
    if uv_ref is None:
        if cur:
            t = cur[0]
            log('no answer from video; guessing target', t['u'], t['v'])
            return np.array(t['world'])
        return None
    best = None
    for t in cur:
        d = np.hypot(t['u'] - uv_ref[0], t['v'] - uv_ref[1])
        if best is None or d < best[0]:
            best = (d, t)
    if best is not None and best[0] < 8:
        log(f'answer target current pixel ({best[1]["u"]:.1f},{best[1]["v"]:.1f}) d={best[0]:.1f}')
        return np.array(best[1]['world'])
    log(f'answer target not re-detected (best {None if best is None else round(best[0], 1)}); using video ref')
    return P.pix2world(uv_ref[0], uv_ref[1], 0.0)[:2]


def nearest_yaw(cube_yaw, cur_yaw):
    best = None
    for k in range(-4, 5):
        y = cube_yaw + k * np.pi / 2
        d = abs((y - cur_yaw + np.pi) % (2 * np.pi) - np.pi)
        if -np.pi / 2 - 1e-6 <= y <= np.pi / 2 + 1e-6 and (best is None or d < best[0]):
            best = (d, y)
    return best[1] if best else cube_yaw


def detect_cube_now(robot, col, retreat=True):
    robot.observe()
    cb = P.find_cube(robot.front, col) if robot.front is not None else None
    return cb


def holding(robot, col, cube_before):
    """Grasp check: gripper width if known, else the cube blob moved (lifted)."""
    st = robot.state or {}
    g = st.get('grip')
    if g is not None:
        log(f'gripper opening {g:.4f}')
        return g > 0.012
    cb = P.find_cube(robot.front, col) if robot.front is not None else None
    if cb is None:
        return True  # occluded by the gripper: probably held
    d = np.hypot(cb['u'] - cube_before['u'], cb['v'] - cube_before['v'])
    log(f'cube pixel shift after lift {d:.1f}')
    return d > 6


def pick(robot, col, cb):
    cx, cy = cb['world']
    p, R, cur_yaw = robot.pose()
    gy = nearest_yaw(cb['yaw'], cur_yaw)
    try:
        others = [c for c in P.all_cubes(robot.front) if np.linalg.norm(c['world'] - cb['world']) > 0.015]
        alt = nearest_yaw(cb['yaw'] + np.pi / 2, cur_yaw + np.pi / 2)
        c0 = P.finger_clearance(cb['world'], gy, others)
        c1 = P.finger_clearance(cb['world'], alt, others)
        log(f'finger clearance yaw {np.degrees(gy):.1f}: {c0:.3f}  alt {np.degrees(alt):.1f}: {c1:.3f}')
        if c0 < 0.05 and c1 > c0 + 0.005:
            gy = alt
    except Exception as ex:
        log('clearance check failed', repr(ex))
    log(f'pick: cube world ({cx:.4f},{cy:.4f}) yaw {np.degrees(cb["yaw"]):.1f} -> gripper yaw {np.degrees(gy):.1f}')
    robot.move_to([p[0], p[1], max(p[2], Z_HOVER)], yaw=None, grip=-1.0, tol=0.01, name='rise')
    robot.move_to([cx, cy, Z_HOVER], yaw=gy, grip=-1.0, tol=0.004, chunk=3, name='hover')
    robot.move_to([cx, cy, Z_HOVER - 0.05], yaw=gy, grip=-1.0, tol=0.004, vmax=0.02, name='descend1')
    robot.move_to([cx, cy, Z_GRASP], yaw=gy, grip=-1.0, tol=0.003, vmax=0.012, max_iter=40, name='descend2')
    robot.hold(15, 1.0)
    robot.move_to([cx, cy, Z_CARRY], yaw=None, grip=1.0, tol=0.008, vmax=CARRY_STEP, name='lift')
    robot.observe()
    return holding(robot, col, cb)


def place(robot, txy):
    tx, ty = txy
    p, R, cy = robot.pose()
    log(f'place at ({tx:.4f},{ty:.4f})')
    robot.move_to([tx, ty, Z_CARRY], yaw=None, grip=1.0, tol=0.004, vmax=CARRY_STEP, chunk=2, name='carry')
    robot.move_to([tx, ty, Z_PLACE + 0.03], yaw=None, grip=1.0, tol=0.004, vmax=0.01, name='lower1')
    robot.move_to([tx, ty, Z_PLACE], yaw=None, grip=1.0, tol=0.003, vmax=0.008, max_iter=30, name='lower2')
    robot.hold(8, -1.0)
    robot.move_to([tx, ty, 0.15], yaw=None, grip=-1.0, tol=0.01, vmax=0.02, name='retreat')


def run(ctx):
    robot = Robot(ctx)
    robot.setup()
    instr = get_instruction(robot)
    col, when = P.parse_instruction(instr or '')
    log(f'instruction: {instr!r} -> colour={col} when={when}')
    if col is None:
        col = 'red'
    if when is None:
        when = 'after'
    robot.instruction = instr
    if robot.front is None:
        log('WARNING: no front image identified in observation')
    else:
        try:
            P.choose_ring_hue([robot.front], log=log)
        except Exception as ex:
            log('ring hue (current view) failed', repr(ex))
    uv_ref, info = analyse_video(robot, col, when)
    txy = locate_target(robot, uv_ref, info)
    log('answer target world', None if txy is None else np.round(txy, 4).tolist())
    if txy is None:
        log('no target found at all')
        return
    for attempt in range(4):
        cb = detect_cube_now(robot, col)
        if cb is None:
            log('cube not visible; moving arm up/away')
            robot.move_to([-0.06, 0.0, 0.35], yaw=None, grip=-1.0, tol=0.02, chunk=3, name='away')
            cb = detect_cube_now(robot, col)
            if cb is None:
                log('cube still not visible')
                return
        d = np.linalg.norm(cb['world'] - txy)
        log(f'attempt {attempt}: cube at {np.round(cb["world"], 4).tolist()} ({cb["u"]:.1f},{cb["v"]:.1f}) '
            f'dist to target {d * 1000:.1f} mm, steps used {robot.steps}')
        if attempt > 0 and d < 0.012:
            log('cube rests on the answer target')
            break
        ok = pick(robot, col, cb)
        if not ok:
            log('grasp failed; reopening and retrying')
            robot.hold(4, -1.0)
            robot.move_to([cb['world'][0] + 0.0, cb['world'][1], 0.30], yaw=None, grip=-1.0, tol=0.02,
                          name='regrasp-up')
            robot.move_to([-0.06, 0.0, 0.35], yaw=None, grip=-1.0, tol=0.02, chunk=3, name='away')
            continue
        place(robot, txy)
        robot.move_to([0.0, 0.0, 0.30], yaw=None, grip=-1.0, tol=0.03, chunk=3, name='clear')
    log('done; steps used', robot.steps)


def main(ctx):
    try:
        run(ctx)
    except EpisodeOver:
        log('episode ended')
    except Exception as ex:
        log('ERROR', repr(ex))
        log(traceback.format_exc())
    finally:
        log('controller exit')
        try:
            if LOGF:
                LOGF.flush()
        except Exception:
            pass

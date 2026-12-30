"""put_back_block controller.

Plan (from 50 expert demos; geometry fixed across demos):
  1. head image -> which of 4 mats holds the red block.
  2. right arm: grasp block, place at centre (0.102,-0.099); left arm meanwhile goes above button.
  3. verify block at centre (head image), re-place if needed.
  4. left arm presses the button (gripper closed), lifts, returns home.
  5. right arm: grasp block at centre, put it back on the original mat; verify, retry if needed.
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

import geom  # noqa: E402
import parse  # noqa: E402
import perception as perc  # noqa: E402

# ------------------------------------------------------------------ constants (world, metres)
MATS = {
    'near': np.array([0.101, -0.199]),
    'far': np.array([0.102, 0.001]),
    'left': np.array([0.002, -0.099]),
    'right': np.array([0.201, -0.100]),
}
CENTER = np.array([0.102, -0.099])
BUTTON = np.array([-0.251, -0.100])
Z_HOVER = 0.985
Z_GRASP = 0.902
Z_PLACE_TABLE = 0.907
Z_PLACE_MAT = 0.908
Z_PREPRESS = 0.968
Z_PRESS = 0.923
R_GRASP = geom.quat_wxyz_to_mat([0.5, -0.5, 0.5, 0.5])        # right arm, fingers down
R_PRESS = geom.quat_wxyz_to_mat([0.7071, 0.0, 0.7071, 0.0])    # left arm, fingers down
H5_INIT = {
    'left': (np.array([-0.298, -0.314, 0.942]), geom.quat_wxyz_to_mat([0.7, 0, 0, 0.714])),
    'right': (np.array([0.306, -0.313, 0.941]), geom.quat_wxyz_to_mat([0.704, 0, 0, 0.711])),
}
POS_SCALE = 0.05
ROT_SCALE = 0.5
OPEN, CLOSE = -1.0, 1.0

OUT_DIR = '/workspace/output'
T0 = time.time()
WALL_LIMIT = 5000.0


class EpisodeEnded(Exception):
    pass


def log(*a):
    msg = '[%7.1f] ' % (time.time() - T0) + ' '.join(str(x) for x in a)
    print(msg, flush=True)
    try:
        with open(os.path.join(OUT_DIR, 'controller_log.txt'), 'a') as fh:
            fh.write(msg + '\n')
    except Exception:
        pass


def fmt(v):
    return np.round(np.asarray(v, float), 4).tolist()


# ------------------------------------------------------------------ robot wrapper
class Robot:
    def __init__(self, ctx):
        self.ctx = ctx
        self.state = None
        self.images = []
        self.step_id = None
        self.steps = 0
        self.ended = False
        self.success = False
        self.open_loop = False
        self.est = None          # open-loop pose estimate
        self.grip_cmd = {'left': OPEN, 'right': OPEN}
        self.corr = {'left': (np.zeros(3), np.eye(3)), 'right': (np.zeros(3), np.eye(3))}
        self.remaining = None
        self.head_idx = None
        self.saved_first_reply = False

    # -- low level
    def _absorb(self, reply, from_step):
        objs = parse.reply_json(reply)
        if not self.saved_first_reply:
            try:
                txt = [b.get('text', '')[:20000] for b in reply.get('content', []) if b.get('type') == 'text']
                with open(os.path.join(OUT_DIR, 'first_reply_%s.txt' % ('step' if from_step else 'obs')), 'w') as fh:
                    fh.write(json.dumps({'text': txt, 'n_blocks': len(reply.get('content', [])),
                                         'types': [b.get('type') for b in reply.get('content', [])],
                                         'keys': list(reply.keys())})[:40000])
            except Exception:
                pass
        if parse.find_bool(objs, ('episode_ended',)):
            self.ended = True
        if parse.find_bool(objs, ('task_complete', 'task_success')):
            self.success = True
        sid = parse.find_key(objs, ('step_id', 'observation_step_id'))
        if parse.is_num(sid):
            self.step_id = int(sid)
        rem = parse.find_key(objs, ('remaining_steps', 'steps_remaining', 'remaining'))
        if parse.is_num(rem):
            self.remaining = int(rem)
        st = parse.find_state(objs)
        imgs = parse.reply_images(reply)
        if imgs:
            self.images = [im for _, _, im in imgs]
        return st

    def observe(self):
        reply = self.ctx.call('rmbench_observe')
        st = self._absorb(reply, False)
        if not self.saved_first_reply:
            self.saved_first_reply = True
        if st is not None:
            self.state = st
        return st

    def head(self):
        """Fresh head image (no physics)."""
        try:
            self.observe()
        except Exception as e:
            log('observe failed', e)
            return None
        idx = perc.pick_head(self.images)
        if idx is None:
            return None
        return self.images[idx]

    def pose(self, arm):
        """Current pose in nominal (h5) frame: (p, R)."""
        if self.open_loop or self.state is None:
            return self.est[arm]
        s = self.state[arm]
        p_live, R_live = np.asarray(s['pos'], float), geom.rotvec_to_mat(s['rv'])
        c, C = self.corr[arm]
        R = R_live @ C.T
        p = p_live - R @ c
        return p, R

    def to_live(self, arm, p, R):
        c, C = self.corr[arm]
        return p + R @ c, R @ C

    def grip(self, arm):
        if self.state is None:
            return float('nan')
        return float(self.state[arm].get('grip', float('nan')))

    def step(self, row):
        if self.ended:
            raise EpisodeEnded()
        if time.time() - T0 > WALL_LIMIT:
            raise EpisodeEnded('wall')
        row = [float(min(1.0, max(-1.0, v))) for v in row]
        reply = self.ctx.call('rmbench_step', actions=[row])
        self.steps += 1
        st = self._absorb(reply, True)
        if st is None and not self.open_loop:
            st = self.observe()
        if st is not None:
            self.state = st
        if self.open_loop:
            for i, arm in enumerate(('left', 'right')):
                p, R = self.est[arm]
                d = np.array(row[7 * i:7 * i + 7])
                self.est[arm] = (p + d[:3] * POS_SCALE, geom.rotvec_to_mat(d[3:6] * ROT_SCALE) @ R)
        if self.ended:
            raise EpisodeEnded()

    # -- initialisation
    def init(self):
        try:
            r = self.ctx.call('rmbench_status')
            objs = parse.reply_json(r)
            try:
                with open(os.path.join(OUT_DIR, 'status_reply.txt'), 'w') as fh:
                    fh.write(json.dumps(objs)[:40000])
            except Exception:
                pass
            rem = parse.find_key(objs, ('remaining_steps', 'steps_remaining', 'remaining'))
            if parse.is_num(rem):
                self.remaining = int(rem)
            if parse.find_bool(objs, ('episode_ended',)):
                self.ended = True
        except Exception as e:
            log('status failed', e)
        st = self.observe()
        log('remaining steps', self.remaining, 'step_id', self.step_id, 'n_images', len(self.images))
        if st is None:
            log('WARNING: state not parsed -> open-loop mode from demo init pose')
            self.open_loop = True
            self.est = {a: (H5_INIT[a][0].copy(), H5_INIT[a][1].copy()) for a in ('left', 'right')}
            return
        for arm in ('left', 'right'):
            p_live = np.asarray(st[arm]['pos'], float)
            R_live = geom.rotvec_to_mat(st[arm]['rv'])
            p0, R0 = H5_INIT[arm]
            dp = np.linalg.norm(p_live - p0)
            dr = np.linalg.norm(geom.rot_err(R_live, R0))
            log(arm, 'init live pos', fmt(p_live), 'rv', fmt(st[arm]['rv']), 'grip', st[arm]['grip'],
                '| dpos vs demo %.4f drot %.3f' % (dp, dr))
            C = np.eye(3)
            c = np.zeros(3)
            if dr > 0.15:
                C = R0.T @ R_live           # body-side orientation convention offset
                log(arm, 'applying body rotation correction')
            if dp > 0.012:
                c = (R0 @ C).T @ (p_live - p0) if dp < 0.4 else np.zeros(3)
                log(arm, 'applying body position correction', fmt(c))
            self.corr[arm] = (c, C)


# ------------------------------------------------------------------ motion
def servo(rb, targets, grips=None, vmax=0.03, wmax=0.25, tol_p=0.003, tol_r=0.03,
          max_steps=40, min_steps=0, label='', primary=None, stall=True):
    """Closed-loop move of both arms to nominal targets {arm: (p, R)}; None = hold.

    Only `primary` arms (default: the first arm given in targets) must reach tolerance."""
    grips = grips or {}
    if primary is None:
        primary = [a for a in targets if targets[a] is not None][:1] or ['left', 'right']
    for a, g in grips.items():
        rb.grip_cmd[a] = g
    hold = {}
    for arm in ('left', 'right'):
        if targets.get(arm) is None:
            hold[arm] = rb.pose(arm)
    integ = {'left': np.zeros(3), 'right': np.zeros(3)}
    n = 0
    hist = []
    while True:
        errs = {}
        row = []
        for arm in ('left', 'right'):
            tp, tR = targets.get(arm) or hold[arm]
            p, R = rb.pose(arm)
            e_p = tp - p
            e_r = geom.rot_err(tR, R)
            errs[arm] = (np.linalg.norm(e_p), np.linalg.norm(e_r))
            if np.linalg.norm(e_p) < 0.015 and not rb.open_loop:
                integ[arm] = np.clip(integ[arm] + 0.4 * e_p, -0.008, 0.008)
            else:
                integ[arm] = np.zeros(3)
            dp = e_p + integ[arm]
            nd = np.linalg.norm(dp)
            if nd > vmax:
                dp = dp * vmax / nd
            nr = np.linalg.norm(e_r)
            dr = e_r if nr <= wmax else e_r * wmax / nr
            # express in live frame: the body correction does not change world-frame deltas,
            # except the position offset moves with rotation (handled in pose()).
            row += list(dp / POS_SCALE) + list(dr / ROT_SCALE) + [rb.grip_cmd[arm]]
        done = all(errs[a][0] < tol_p and errs[a][1] < tol_r for a in primary)
        if (done and n >= min_steps) or n >= max_steps:
            break
        pe = max(errs[a][0] for a in primary)
        hist.append(pe)
        if stall and n >= 6 and tol_p < pe < 0.02 and pe > hist[-6] - 0.0008:
            log('servo %s stalled at err %.4f' % (label, pe))
            break
        rb.step(row)
        n += 1
    log('servo %-18s steps %2d done=%s err L(%.4f,%.3f) R(%.4f,%.3f) total_steps=%d' % (
        label, n, done, errs['left'][0], errs['left'][1], errs['right'][0], errs['right'][1], rb.steps))
    return done


def gripper(rb, arm, cmd, label='', min_steps=5, max_steps=14):
    """Change one gripper while holding both poses; wait until the reading settles."""
    rb.grip_cmd[arm] = cmd
    hold = {a: rb.pose(a) for a in ('left', 'right')}
    prev = rb.grip(arm)
    stable = 0
    for i in range(max_steps):
        row = []
        for a in ('left', 'right'):
            tp, tR = hold[a]
            p, R = rb.pose(a)
            dp = np.clip(tp - p, -0.01, 0.01)
            dr = geom.rot_err(tR, R)
            if np.linalg.norm(dr) > 0.1:
                dr = dr * 0.1 / np.linalg.norm(dr)
            row += list(dp / POS_SCALE) + list(dr / ROT_SCALE) + [rb.grip_cmd[a]]
        rb.step(row)
        g = rb.grip(arm)
        if np.isfinite(g) and np.isfinite(prev) and abs(g - prev) < 0.002:
            stable += 1
        else:
            stable = 0
        prev = g
        if i + 1 >= min_steps and stable >= 2:
            break
    log('gripper %s %s -> %s reading %.4f steps %d' % (arm, label, cmd, rb.grip(arm), i + 1))


def P(xy, z):
    return np.array([xy[0], xy[1], z], float)


# ------------------------------------------------------------------ perception helpers
def see_block(rb, near=None, min_px=80):
    img = rb.head()
    if img is None:
        return None
    blocks = [b for b in perc.locate_blocks(img) if b[1] >= min_px
              and -0.15 < b[0][0] < 0.35 and -0.32 < b[0][1] < 0.2]
    if not blocks:
        return None
    if near is not None:
        blocks.sort(key=lambda b: np.linalg.norm(b[0] - near))
    return blocks[0][0], blocks[0][1]


def classify_mat(rb):
    for attempt in range(3):
        res = see_block(rb)
        if res is not None:
            xy, npx = res
            d = {k: np.linalg.norm(xy - v) for k, v in MATS.items()}
            best = min(d, key=d.get)
            log('block seen at', fmt(xy), 'npx', npx, 'dists', {k: round(v, 3) for k, v in d.items()}, '->', best)
            return best, xy
    log('WARNING: block not seen; images', [None if im is None else im.shape for im in rb.images])
    return depth_probe(rb), None


def depth_probe(rb):
    """Fallback: back-project head pixels at each mat's block top; the block makes z ~0.78."""
    try:
        if rb.step_id is None:
            rb.observe()
        names = list(MATS)
        sels = []
        for n in names:
            u, v = perc.project(P(MATS[n], 0.775))
            sels.append({'camera': 'head', 'u': float(u), 'v': float(v)})
        r = rb.ctx.call('rmbench_pixel_to_position', observation_step_id=int(rb.step_id or 0),
                        selections=sels, depth_window_radius=1)
        objs = parse.reply_json(r)
        pts = []
        for o in objs:
            for p, v in parse.walk(o):
                if parse.is_numlist(v, 3) and 0.3 < v[2] < 1.5 and abs(v[0]) < 1.5:
                    pts.append(v)
        log('depth probe points', pts[:8])
        if len(pts) >= len(names):
            z = [pts[i][2] for i in range(len(names))]
            best = names[int(np.argmax(z))]
            if max(z) > 0.76:
                log('depth probe ->', best, 'z', fmt(z))
                return best
    except Exception as e:
        log('depth probe failed', e)
    return None


# ------------------------------------------------------------------ task phases
def pick(rb, xy, left_target=None, left_grip=None):
    """Right arm picks block at xy. Returns True if block appears lifted."""
    hold_left = left_target
    lg = {'left': left_grip} if left_grip is not None else {}
    p_now, _ = rb.pose('right')
    hover = P(xy, Z_HOVER)
    if p_now[2] < Z_HOVER - 0.03 and np.linalg.norm(p_now[:2] - xy) > 0.03:
        servo(rb, {'right': (P(p_now[:2], Z_HOVER), R_GRASP), 'left': hold_left},
              {'right': OPEN, **lg}, vmax=0.025, tol_p=0.01, tol_r=0.08, max_steps=15, label='pick-raise')
    servo(rb, {'right': (hover, R_GRASP), 'left': hold_left}, {'right': OPEN, **lg},
          vmax=0.025, wmax=0.2, tol_p=0.004, tol_r=0.03, max_steps=50, label='pick-hover')
    servo(rb, {'right': (P(xy, Z_GRASP), R_GRASP), 'left': hold_left}, {'right': OPEN},
          vmax=0.015, tol_p=0.0025, tol_r=0.03, max_steps=30, label='pick-descend')
    gripper(rb, 'right', CLOSE, 'grasp', min_steps=10, max_steps=16)
    servo(rb, {'right': (P(xy, Z_HOVER), R_GRASP), 'left': hold_left}, {'right': CLOSE},
          vmax=0.012, tol_p=0.006, tol_r=0.05, max_steps=30, label='pick-lift')
    # verify: block should no longer be on the table at xy
    res = see_block(rb, near=xy)
    if res is None:
        log('pick verify: block not visible (assume in hand)')
        return True
    bxy, npx = res
    off = np.linalg.norm(bxy - xy)
    lifted = off > 0.02
    log('pick verify: block est', fmt(bxy), 'npx', npx, 'offset %.3f' % off, 'lifted', lifted)
    return lifted


def place(rb, xy, z_place, left_target=None, left_grip=None):
    lg = {'left': left_grip} if left_grip is not None else {}
    servo(rb, {'right': (P(xy, Z_HOVER), R_GRASP), 'left': left_target}, {'right': CLOSE, **lg},
          vmax=0.012, tol_p=0.004, tol_r=0.03, max_steps=45, label='place-hover')
    servo(rb, {'right': (P(xy, z_place), R_GRASP), 'left': left_target}, {'right': CLOSE},
          vmax=0.01, tol_p=0.0025, tol_r=0.03, max_steps=35, label='place-descend')
    gripper(rb, 'right', OPEN, 'release', min_steps=6, max_steps=12)
    servo(rb, {'right': (P(xy, Z_HOVER), R_GRASP), 'left': left_target}, {'right': OPEN},
          vmax=0.02, tol_p=0.008, tol_r=0.06, max_steps=20, label='place-lift')


def find_block_anywhere(rb, prefer):
    res = see_block(rb, near=prefer)
    if res is None:
        return None
    return res[0]


def move_block(rb, src_xy, dst_xy, z_place, tol=0.02, tries=3, left_target=None, left_grip=None, name=''):
    """Move block from (about) src_xy to dst_xy with verification and retries."""
    xy = np.array(src_xy, float)
    for t in range(tries):
        ok = pick(rb, xy, left_target, left_grip)
        if not ok:
            log(name, 'grasp miss on try', t)
            nxy = find_block_anywhere(rb, xy)
            if nxy is not None:
                xy = nxy
            continue
        place(rb, dst_xy, z_place, left_target, left_grip)
        res = see_block(rb, near=dst_xy)
        if res is None:
            log(name, 'placed; block not visible -> assume ok')
            return True
        bxy, npx = res
        err = np.linalg.norm(bxy - dst_xy)
        log(name, 'placed; block est', fmt(bxy), 'err %.3f' % err)
        if err < tol:
            return True
        xy = bxy  # block is somewhere else: grasp it from there
    return False


def press_button(rb, right_target=None):
    servo(rb, {'left': (P(BUTTON, Z_PREPRESS), R_PRESS), 'right': right_target}, {'left': CLOSE},
          vmax=0.025, wmax=0.2, tol_p=0.003, tol_r=0.03, max_steps=50, label='press-above')
    servo(rb, {'left': (P(BUTTON, Z_PRESS), R_PRESS), 'right': right_target}, {'left': CLOSE},
          vmax=0.01, tol_p=0.002, tol_r=0.04, max_steps=14, label='press-down')
    servo(rb, {'left': (P(BUTTON, Z_PRESS - 0.002), R_PRESS), 'right': right_target}, {'left': CLOSE},
          vmax=0.01, tol_p=0.0, tol_r=1.0, max_steps=2, label='press-hold')
    servo(rb, {'left': (P(BUTTON, Z_PREPRESS + 0.01), R_PRESS), 'right': right_target}, {'left': CLOSE},
          vmax=0.02, tol_p=0.005, tol_r=0.05, max_steps=12, label='press-up')


def run(ctx):
    rb = Robot(ctx)
    rb.init()
    home = {a: rb.pose(a) for a in ('left', 'right')}
    mat, seen_xy = classify_mat(rb)
    if mat is None:
        mat = 'near'
        log('fallback mat', mat)
    src = MATS[mat]
    if seen_xy is not None and np.linalg.norm(seen_xy - src) > 0.02:
        log('block offset from mat centre; grasping at seen xy')
        src = seen_xy
    log('original mat', mat, fmt(MATS[mat]))

    # left arm goes to pre-press pose while the right arm moves the block
    left_pre = (P(BUTTON, Z_PREPRESS + 0.012), R_PRESS)
    ok_c = move_block(rb, src, CENTER, Z_PLACE_TABLE, tol=0.025, tries=3,
                      left_target=left_pre, left_grip=CLOSE, name='to-centre')
    log('block at centre:', ok_c)

    # press the button with the left arm (right arm holds above centre)
    press_button(rb)

    res = see_block(rb, near=CENTER)
    cxy = CENTER.copy()
    if res is not None and np.linalg.norm(res[0] - CENTER) > 0.012:
        cxy = res[0]
    ok_b = move_block(rb, cxy, MATS[mat], Z_PLACE_MAT, tol=0.02, tries=3, name='to-mat',
                      left_target=home['left'], left_grip=CLOSE)
    log('block back on mat', mat, ok_b, 'steps', rb.steps, 'success flag', rb.success)
    # clear the arm upwards/away a little (harmless) -- keep gripper open
    servo(rb, {'right': (P(MATS[mat], Z_HOVER + 0.02), R_GRASP), 'left': None}, {'right': OPEN},
          vmax=0.02, tol_p=0.01, tol_r=0.1, max_steps=4, label='final-clear')
    log('done; steps', rb.steps, 'ended', rb.ended, 'success', rb.success)


def main(ctx):
    os.makedirs(OUT_DIR, exist_ok=True)
    try:
        run(ctx)
    except EpisodeEnded as e:
        log('episode ended', e)
    except Exception:
        log('ERROR', traceback.format_exc())

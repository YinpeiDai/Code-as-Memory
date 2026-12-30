"""press_button controller.

Read the two digit cards in the head image, press the left button `a` times and the
middle button `b` times with the left arm, return it home, then press the right button
once with the right arm.  Button positions are fixed in every demonstration (world
x = -0.15, 0, 0.15; y = -0.15); poses come from the demonstrations' expert states.
Everything is parsed defensively because the controller must never crash.
"""
import base64
import io
import json
import math
import os
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import digits  # noqa: E402

OUT = '/workspace/output'
POS_SCALE = 0.05
ROT_SCALE = 0.5

PRE_Z = 0.964
PRESS_Z = 0.923
PRESS_V = 0.5  # max 2.5 cm per step while pressing
BUTTON_XY = {'left': (-0.15, -0.15), 'middle': (0.0, -0.15), 'right': (0.15, -0.15)}


def log(*a):
    print('[%7.1f]' % (time.time() - T0), *a, flush=True)


T0 = time.time()


# ---------------------------------------------------------------- rotations
def quat_to_mat(q):
    w, x, y, z = q
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def rotvec_to_mat(v):
    v = np.asarray(v, float)
    th = np.linalg.norm(v)
    if th < 1e-9:
        return np.eye(3)
    k = v / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def mat_to_rotvec(R):
    c = (np.trace(R) - 1) / 2
    c = max(-1.0, min(1.0, c))
    th = math.acos(c)
    if th < 1e-7:
        return np.zeros(3)
    if th > math.pi - 1e-4:
        # near 180 deg: axis from the symmetric part
        M = (R + np.eye(3)) / 2
        i = int(np.argmax(np.diag(M)))
        k = M[:, i] / math.sqrt(max(M[i, i], 1e-12))
        return k * th
    k = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * math.sin(th))
    return k * th


# ---------------------------------------------------------------- reply parsing
def text_json(reply):
    try:
        for b in reply.get('content', []):
            if b.get('type') == 'text':
                try:
                    return json.loads(b.get('text', ''))
                except Exception:
                    return {'_text': b.get('text', '')}
    except Exception:
        pass
    if isinstance(reply, dict) and 'structuredContent' in reply:
        return reply['structuredContent']
    return {}


def images_of(reply):
    out = []
    try:
        from PIL import Image
    except Exception:
        Image = None
    for b in reply.get('content', []) if isinstance(reply, dict) else []:
        if b.get('type') == 'image' and Image is not None:
            try:
                im = Image.open(io.BytesIO(base64.b64decode(b['data']))).convert('RGB')
                out.append(np.array(im))
            except Exception as e:
                log('image decode failed', e)
    return out


def images_from_paths(j):
    out = []
    try:
        from PIL import Image
    except Exception:
        return out
    paths = []
    for path, v in walk(j):
        if isinstance(v, str) and v.lower().endswith(('.png', '.jpg', '.jpeg')) and 'depth' not in v.lower():
            paths.append(v)
    paths.sort(key=lambda p: 0 if 'head' in p.lower() else 1)
    for p in paths[:6]:
        for cand in (p, os.path.join('/workspace', p)):
            try:
                if os.path.isfile(cand):
                    out.append(np.array(Image.open(cand).convert('RGB')))
                    break
            except Exception:
                pass
    return out


def walk(o, path=()):
    yield path, o
    if isinstance(o, dict):
        for k, v in o.items():
            yield from walk(v, path + (str(k),))
    elif isinstance(o, list) and len(o) < 200:
        for i, v in enumerate(o):
            yield from walk(v, path + (str(i),))


def is_num_list(v, n=None):
    return (isinstance(v, list) and (n is None or len(v) == n) and len(v) > 0
            and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v))


def find_flag(j, names):
    for path, v in walk(j):
        if path and path[-1].lower() in names and isinstance(v, bool):
            if v:
                return True
    return False


def find_bool(j, names):
    """value of first boolean key matching names, or None"""
    for path, v in walk(j):
        if path and path[-1].lower() in names and isinstance(v, bool):
            return v
    return None


# ---------------------------------------------------------------- state model
class State:
    """Arm poses: pos (3,), R (3x3) per arm, from a 14-D vector."""

    LAYOUTS = {
        # name: (Lpos, Lrot, Lg, Rpos, Rrot, Rg) start indices
        'interleaved': (0, 3, 6, 7, 10, 13),
        'grip_last': (0, 3, 12, 6, 9, 13),
    }

    def __init__(self):
        self.layout = None
        self.vec_path = None

    @staticmethod
    def decode(vec, layout):
        a = State.LAYOUTS[layout]
        v = np.asarray(vec, float)
        return {'left': (v[a[0]:a[0] + 3], rotvec_to_mat(v[a[1]:a[1] + 3]), v[a[2]]),
                'right': (v[a[3]:a[3] + 3], rotvec_to_mat(v[a[4]:a[4] + 3]), v[a[5]])}

    def candidates(self, j):
        c = []
        for path, v in walk(j):
            if isinstance(v, dict) and len(v) >= 14:
                nums = [x for x in v.values() if isinstance(x, (int, float)) and not isinstance(x, bool)]
                if len(nums) == 14:
                    c.append((0, path + ('*named*',), [float(x) for x in nums]))
            if is_num_list(v, 14):
                score = 0
                p = '/'.join(path).lower()
                if 'state' in p or 'proprio' in p:
                    score += 2
                if 'action' in p or 'command' in p:
                    score -= 3
                c.append((score, path, v))
        c.sort(key=lambda t: -t[0])
        return c

    def dict_state(self, j):
        """state like {'left': {'position': [..], 'axis_angle': [..], 'gripper': g}, 'right': ...}"""
        for path, v in walk(j):
            if isinstance(v, dict):
                keys = {k.lower(): k for k in v}
                lk = [k for k in keys if k.startswith('left') and isinstance(v[keys[k]], dict)]
                rk = [k for k in keys if k.startswith('right') and isinstance(v[keys[k]], dict)]
                if not lk or not rk:
                    continue
                arms = {}
                for side, ks in (('left', lk), ('right', rk)):
                    sub = v[keys[ks[0]]]
                    if not isinstance(sub, dict):
                        break
                    pos = rot = None
                    g = 0.0
                    for k2, v2 in sub.items():
                        kl = k2.lower()
                        if is_num_list(v2, 3):
                            if pos is None and ('pos' in kl or 'xyz' in kl or 'trans' in kl):
                                pos = v2
                            elif rot is None and ('rot' in kl or 'axis' in kl or 'orient' in kl or 'angle' in kl):
                                rot = v2
                        elif isinstance(v2, (int, float)) and 'grip' in kl:
                            g = v2
                    if pos is None or rot is None:
                        break
                    arms[side] = (np.asarray(pos, float), rotvec_to_mat(rot), float(g))
                if len(arms) == 2:
                    return arms
        return None

    def parse(self, j, expect=None):
        """Return {'left': (pos, R, g), 'right': ...} or None. `expect` = home positions
        used once to pick the vector layout."""
        try:
            d = self.dict_state(j)
            if d is not None:
                return d
            cands = self.candidates(j)
            if not cands:
                return None
            if self.layout is None:
                best = None
                for score, path, v in cands:
                    for lay in self.LAYOUTS:
                        s = self.decode(v, lay)
                        err = 0.0
                        if expect is not None:
                            err = (np.linalg.norm(s['left'][0] - expect['left'])
                                   + np.linalg.norm(s['right'][0] - expect['right']))
                        # z must be plausible (0.6..1.3 m) in any layout guess
                        if not (0.3 < s['left'][0][2] < 1.6 and 0.3 < s['right'][0][2] < 1.6):
                            err += 5
                        if best is None or err - 0.01 * score < best[0]:
                            best = (err - 0.01 * score, lay, path)
                self.layout, self.vec_path = best[1], best[2]
                log('state layout', self.layout, 'path', '/'.join(self.vec_path), 'err', round(best[0], 4))
            v = None
            for score, path, vv in cands:
                if path == self.vec_path:
                    v = vv
                    break
            if v is None:
                v = cands[0][2]
            return self.decode(v, self.layout)
        except Exception as e:
            log('state parse error', e)
            return None


# ---------------------------------------------------------------- robot wrapper
class Robot:
    def __init__(self, ctx, demo):
        self.ctx = ctx
        self.demo = demo
        self.sp = State()
        self.steps = 0
        self.ended = False
        self.success = False
        self.max_steps = None
        self.est = None          # estimated/measured state
        self.measured = False
        self.pos_mode = 'world'  # or 'offset'
        self.rot_mode = 'world'  # or 'relative'
        self.home_obs = None
        self.grip = {'left': -1.0, 'right': -1.0}
        self.last_j = {}
        self.n_parse_fail = 0
        self.hold = {}
        self.rot_frame = 'world'
        self.rot_switched = False
        self.rot_hist = []
        self.n_step_err = 0
        self.n_obs_fail = 0
        self.active = None

    # --- calibration of frames against the demonstration home pose
    def calibrate(self, st):
        self.home_obs = {k: (st[k][0].copy(), st[k][1].copy()) for k in ('left', 'right')}
        dl = np.linalg.norm(st['left'][0] - self.demo['left_home'][0])
        dr = np.linalg.norm(st['right'][0] - self.demo['right_home'][0])
        self.pos_mode = 'world' if (dl < 0.03 and dr < 0.03) else 'offset'
        al = np.linalg.norm(mat_to_rotvec(st['left'][1] @ self.demo['left_home'][1].T))
        ar = np.linalg.norm(mat_to_rotvec(st['right'][1] @ self.demo['right_home'][1].T))
        self.rot_mode = 'world' if (al < 0.15 and ar < 0.15) else 'relative'
        log('calibrate: home pos err L %.4f R %.4f -> %s; rot err L %.3f R %.3f -> %s'
            % (dl, dr, self.pos_mode, al, ar, self.rot_mode))
        log('obs home L', np.round(st['left'][0], 4), 'R', np.round(st['right'][0], 4))

    def to_obs(self, arm, pos, R):
        """demo-world target -> observation-frame target"""
        dpos, dR = self.demo[arm + '_home']
        if self.pos_mode == 'world' or self.home_obs is None:
            p = np.asarray(pos, float)
        else:
            p = self.home_obs[arm][0] + (np.asarray(pos, float) - dpos)
        if self.rot_mode == 'world' or self.home_obs is None:
            Rt = R
        else:
            Rt = R @ dR.T @ self.home_obs[arm][1]
        return p, Rt

    def observe(self):
        r = self.ctx.call('rmbench_observe')
        j = text_json(r)
        self._update(j)
        return r, j

    def _update(self, j):
        self.last_j = j
        if find_flag(j, {'episode_ended'}):
            self.ended = True
        if find_flag(j, {'task_complete'}):
            self.success = True
        st = self.sp.parse(j, expect={'left': self.demo['left_home'][0], 'right': self.demo['right_home'][0]})
        if st is not None:
            self.est = {k: (np.asarray(st[k][0], float), np.asarray(st[k][1], float)) for k in ('left', 'right')}
            self.measured = True
        else:
            self.n_parse_fail += 1
            self.measured = False

    def remaining(self):
        if self.max_steps is None:
            return 10 ** 6
        return self.max_steps - self.steps

    def step(self, rows):
        """rows: list of 14-vectors.  Never stops on its own step count: the
        environment's episode_ended is authoritative."""
        if self.ended:
            return False
        rows = [[float(max(-1.0, min(1.0, x))) for x in r] for r in rows]
        try:
            r = self.ctx.call('rmbench_step', actions=rows)
            self.n_step_err = 0
        except Exception as e:
            self.n_step_err += 1
            log('step error', self.n_step_err, str(e)[:300])
            if self._check_ended() or self.n_step_err >= 4:
                self.ended = True
            return False
        self.steps += len(rows)
        j = text_json(r)
        prev = self.est
        self._update(j)
        if not self.measured and not self.ended and self.n_obs_fail < 3:
            try:
                self._update(text_json(self.ctx.call('rmbench_observe')))
                if not self.measured:
                    self.n_obs_fail += 1
            except Exception:
                self.n_obs_fail += 1
        if not self.measured and prev is not None:
            # dead-reckon: assume commanded deltas executed
            est = {}
            for k, off in (('left', 0), ('right', 7)):
                p, R = prev[k]
                for row in rows:
                    p = p + np.array(row[off:off + 3]) * POS_SCALE
                    R = rotvec_to_mat(np.array(row[off + 3:off + 6]) * ROT_SCALE) @ R
                est[k] = (p, R)
            self.est = est
        return not self.ended

    def _check_ended(self):
        try:
            s = text_json(self.ctx.call('rmbench_status'))
            return find_flag(s, {'episode_ended'})
        except Exception:
            return True

    def row(self, arm, dpos, drot):
        r = [0.0] * 14
        off = 0 if arm == 'left' else 7
        r[off:off + 3] = list(dpos)
        r[off + 3:off + 6] = list(drot)
        # keep the idle arm where it was last parked (small corrections only)
        other = 'right' if arm == 'left' else 'left'
        self.active = arm
        if self.measured and self.hold.get(other) is not None and self.est is not None:
            e = self.hold[other] - self.est[other][0]
            if np.linalg.norm(e) > 0.004:
                o2 = 7 if other == 'right' else 0
                r[o2:o2 + 3] = list(np.clip(0.8 * e / POS_SCALE, -0.3, 0.3))
        r[6] = self.grip['left']
        r[13] = self.grip['right']
        return r

    def servo(self, arm, pos, R, tol=0.004, rtol=0.05, max_steps=15, gain=0.9, settle=0, vmax=1.0):
        """Move arm to (pos, R) given in demo-world coordinates."""
        tp, tR = self.to_obs(arm, pos, R)
        other = 'right' if arm == 'left' else 'left'
        if self.est is not None and (self.active != arm or other not in self.hold):
            self.hold[other] = self.est[other][0].copy()
        n = 0
        rhist = []
        while n < max_steps and not self.ended:
            p, Rc = self.est[arm]
            e = tp - p
            er = mat_to_rotvec(tR @ Rc.T)
            rn = float(np.linalg.norm(er))
            if np.linalg.norm(e) < tol and rn < rtol:
                break
            rhist.append(rn)
            # divergence guard (same target): rotation error growing while commanding rotation
            if (self.measured and len(rhist) >= 3 and not self.rot_switched
                    and rhist[-1] > rhist[-3] + 0.12 and rhist[-3] > 0.08):
                self.rot_frame = 'body' if self.rot_frame == 'world' else 'world'
                self.rot_switched = True
                log('rotation error diverging (%.2f -> %.2f); switching rotation frame to %s'
                    % (rhist[-3], rhist[-1], self.rot_frame))
            if self.rot_frame == 'body':
                er = Rc.T @ er
            dpos = np.clip(gain * e / POS_SCALE, -vmax, vmax)
            drot = np.clip(gain * er / ROT_SCALE, -1, 1)
            self.step([self.row(arm, dpos, drot)])
            n += 1
        for _ in range(settle):
            if self.ended:
                break
            self.step([self.row(arm, (0, 0, 0), (0, 0, 0))])
            n += 1
        p, Rc = self.est[arm]
        err = float(np.linalg.norm(tp - p))
        return n, err


# ---------------------------------------------------------------- perception
def read_digits(images, reader):
    best = None
    for idx, img in enumerate(images):
        if img.shape[0] != 240 or img.shape[1] != 320:
            try:
                from PIL import Image
                img = np.array(Image.fromarray(img).resize((320, 240)))
            except Exception:
                continue
        try:
            res, boxes = reader.read(img)
        except Exception as e:
            log('read error', e)
            continue
        if res is None or res[0][0] is None or res[1][0] is None:
            continue
        score = res[0][1] + res[1][1] + idx * 1.0
        log('camera image %d: digits %s dist %.1f %.1f boxes %s' % (idx, (res[0][0], res[1][0]), res[0][1], res[1][1], boxes))
        if best is None or score < best[0]:
            best = (score, (res[0][0], res[1][0]), idx)
    return best


def load_demo():
    W = json.load(open(os.path.join(HERE, 'waypoints.json')))

    def pose(q):
        return (np.array(q[:3], float), quat_to_mat(q[3:]))
    d = {'left_home': pose(W['left_home']), 'right_home': pose(W['right_home']),
         'left_to_pre': [pose(q) for q in W['left_to_pre']],
         'left_return': [pose(q) for q in W['left_return']],
         'right_to_pre': [pose(q) for q in W['right_to_pre']]}
    return d


def parse_budget(j):
    best = None
    for path, v in walk(j):
        if not path or not isinstance(v, int) or isinstance(v, bool):
            continue
        k = '/'.join(path).lower()
        if 'remaining' in k and 'step' in k:
            return v
        if best is None and ('step_limit' in k or 'max_steps' in k or 'step_budget' in k):
            best = v
    return best


# ---------------------------------------------------------------- main
def main(ctx):
    global T0
    T0 = time.time()
    try:
        os.makedirs(OUT, exist_ok=True)
    except Exception:
        pass
    try:
        run(ctx)
    except Exception:
        log('FATAL', traceback.format_exc())


def run(ctx):
    global PRESS_V
    PRESS_V = 0.5
    demo = load_demo()
    robot = Robot(ctx, demo)
    reader = digits.Reader(os.path.join(HERE, 'digit_feats.npz'))

    # ---- status / budget
    try:
        sj = text_json(ctx.call('rmbench_status'))
        log('status:', json.dumps(sj)[:3000])
        b = parse_budget(sj)
        if b is not None and b >= 60:
            robot.max_steps = int(b)
        log('step budget', robot.max_steps)
    except Exception as e:
        log('status error', e)

    # ---- observe + read digits (retry a few times)
    counts = None
    first = True
    for attempt in range(3):
        try:
            r, j = robot.observe()
            if first:
                jj = json.dumps(j)
                log('observe json (%d chars):' % len(jj), jj[:4000])
                log('content blocks:', [(b.get('type'), b.get('mimeType')) for b in r.get('content', [])])
                first = False
            imgs = images_of(r)
            if not imgs:
                imgs = images_from_paths(j)
                log('no inline images; loaded %d from paths' % len(imgs))
            try:
                from PIL import Image
                for i, im in enumerate(imgs):
                    Image.fromarray(im).save(os.path.join(OUT, 'obs0_img%d.png' % i))
            except Exception:
                pass
            best = read_digits(imgs, reader)
            if best is not None:
                counts = best[1]
                log('DIGITS', counts, 'from image', best[2])
                break
        except Exception:
            log('observe error', traceback.format_exc())
    if counts is None:
        counts = (1, 1)
        log('digit reading failed; defaulting to', counts)
    a, b = counts
    a = max(1, min(9, int(a)))
    b = max(1, min(9, int(b)))

    if robot.est is None:
        robot.est = {k: demo[k + '_home'] for k in ('left', 'right')}
        log('no state parsed; dead-reckoning from demo home')
    else:
        robot.calibrate(robot.est)

    # ---- budget-aware press timing
    hold_bottom, hold_top = 2, 2
    if robot.max_steps is not None:
        for h in (3, 2, 1, 0):
            need = 70 + (a + b + 1) * (8 + 2 * h)
            hold_bottom = hold_top = h
            if need <= 0.8 * robot.max_steps:
                break
    if robot.max_steps is not None and 60 + (a + b + 1) * 6 > 0.9 * robot.max_steps:
        PRESS_V = 1.0
    log('holds bottom %d top %d press_v %.2f' % (hold_bottom, hold_top, PRESS_V))

    Rpress_L = demo['left_to_pre'][-1][1]
    Rpress_R = demo['right_to_pre'][-1][1]

    # ---- left arm to pre-press over the left button
    robot.grip['left'] = 1.0
    for p, R in demo['left_to_pre'][:-1]:
        robot.servo('left', p, R, tol=0.02, rtol=0.2, max_steps=8)
    bx, by = BUTTON_XY['left']
    n, err = robot.servo('left', (bx, by, PRE_Z), Rpress_L, tol=0.003, rtol=0.03, max_steps=20, settle=1)
    log('at pre-left: steps %d err %.4f total %d' % (n, err, robot.steps))

    def press(arm, name, R, k, final=False):
        bx, by = BUTTON_XY[name]
        for i in range(k):
            if robot.ended:
                return
            z = PRESS_Z - (0.002 if final else 0.0)
            n1, e1 = robot.servo(arm, (bx, by, z), R, tol=0.003, rtol=0.05, max_steps=7, settle=hold_bottom, vmax=PRESS_V)
            zmin = robot.est[arm][0][2]
            if final:
                # hold until the episode ends (success is registered while pressed)
                for _ in range(8):
                    if robot.ended:
                        break
                    robot.step([robot.row(arm, (0, 0, 0), (0, 0, 0))])
                log('final press: z %.4f ended %s success %s steps %d' % (robot.est[arm][0][2], robot.ended, robot.success, robot.steps))
                return
            n2, e2 = robot.servo(arm, (bx, by, PRE_Z), R, tol=0.004, rtol=0.05, max_steps=7, settle=hold_top, vmax=PRESS_V)
            log('%s press %d/%d: down %d steps (z %.4f, err %.4f) up %d steps err %.4f; total %d'
                % (name, i + 1, k, n1, zmin, e1, n2, e2, robot.steps))

    press('left', 'left', Rpress_L, a)

    # ---- left -> middle
    robot.servo('left', (-0.15, -0.15, 0.978), Rpress_L, tol=0.006, rtol=0.05, max_steps=6)
    robot.servo('left', (0.0, -0.15, 0.978), Rpress_L, tol=0.006, rtol=0.05, max_steps=10)
    n, err = robot.servo('left', (0.0, -0.15, PRE_Z), Rpress_L, tol=0.003, rtol=0.03, max_steps=10, settle=1)
    log('at pre-middle: steps %d err %.4f total %d' % (n, err, robot.steps))
    press('left', 'middle', Rpress_L, b)

    # ---- left arm home
    robot.servo('left', (0.0, -0.15, 0.985), Rpress_L, tol=0.008, rtol=0.1, max_steps=5)
    for p, R in demo['left_return']:
        robot.servo('left', p, R, tol=0.02, rtol=0.2, max_steps=8)
    n, err = robot.servo('left', demo['left_home'][0], demo['left_home'][1], tol=0.01, rtol=0.1, max_steps=8)
    log('left home: err %.4f total %d' % (err, robot.steps))

    # ---- right arm to the confirm button
    robot.grip['right'] = 1.0
    for p, R in demo['right_to_pre'][:-1]:
        robot.servo('right', p, R, tol=0.02, rtol=0.2, max_steps=8)
    bx, by = BUTTON_XY['right']
    n, err = robot.servo('right', (bx, by, PRE_Z), Rpress_R, tol=0.003, rtol=0.03, max_steps=20, settle=1)
    log('at pre-right: steps %d err %.4f total %d' % (n, err, robot.steps))
    press('right', 'right', Rpress_R, 1, final=True)

    if not robot.ended:
        # stay pressed a little longer, then release and stop
        for _ in range(5):
            if robot.ended:
                break
            robot.step([robot.row('right', (0, 0, 0), (0, 0, 0))])
    log('DONE steps %d ended %s success %s parse_fail %d' % (robot.steps, robot.ended, robot.success, robot.n_parse_fail))
    try:
        s = text_json(ctx.call('rmbench_status'))
        log('final status:', json.dumps(s)[:2000])
    except Exception as e:
        log('final status error', e)

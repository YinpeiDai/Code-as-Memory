"""VideoPlaceButton controller.

Watch the conditioning video (front camera), find the two targets the instructed cube rested on
(first = placed right before the button press, second = right after), then pick the cube from its
current spot and place it on the chosen target.
"""
import glob
import json
import math
import os
import random
import re
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import perception as P  # noqa: E402
from rio import (Reply, log, extract_state, extract_instruction, parse_instruction, classify_images,  # noqa: E402
                 pil_to_rgb, front_score, yaw_of, wrap_pi, wrap_q, ROT_FORMAT)

POS_SCALE = 0.05
ROT_SCALE = 0.5
DEMO_P0 = np.array([-0.0605, 0.0, 0.5211])
HOVER_Z = 0.16
GRASP_Z = 0.018
PLACE_Z = 0.028
LIFT_Z = 0.15
MAX_POS_ROW = 0.4    # 2 cm per step
MAX_ROT_ROW = 0.4    # 0.2 rad per step
WALL_LIMIT = 3600.0  # leave margin under episode_timeout_seconds


class EpisodeEnded(Exception):
    pass


class Robot:
    def __init__(self, ctx):
        self.ctx = ctx
        self.t0 = time.time()
        self.offset = np.zeros(3)       # live_state_frame - demo_world_frame
        self.sign = np.ones(3)
        self.yaw_sign = 1.0
        self.OPEN, self.CLOSE = -1.0, 1.0   # tool doc: -1 opens, +1 closes (verified at runtime)
        self.grip = self.OPEN
        self.est_pos = DEMO_P0.copy()
        self.est_yaw = 0.0
        self.steps = 0
        self.ended = False
        self.success = False
        self.last = None
        self.have_state = False

    # ------------------------------------------------------------------ calls
    def call(self, tool, **kw):
        if time.time() - self.t0 > WALL_LIMIT:
            raise EpisodeEnded('wall limit')
        r = self.ctx.call(tool, **kw)
        return Reply(r)

    def observe(self):
        rep = self.call('robomme_observe')
        self.last = rep
        st = extract_state(rep)
        if st is not None:
            self.have_state = True
            self.state = st
        self._check_end(rep)
        return rep

    def _check_end(self, rep):
        if rep.find_bool('task_complete'):
            self.success = True
        if rep.find_bool('episode_ended'):
            self.ended = True

    def step(self, rows):
        rows = [[float(np.clip(x, -1, 1)) for x in r] for r in rows]
        for i in range(0, len(rows), 50):
            if self.ended:
                raise EpisodeEnded('ended')
            chunk = rows[i:i + 50]
            rep = self.call('robomme_step', actions=chunk)
            self.steps += len(chunk)
            for r in chunk:  # open-loop estimate (used only without state)
                self.est_pos = self.est_pos + self.sign * np.array(r[:3]) * POS_SCALE
                self.est_yaw += self.yaw_sign * r[5] * ROT_SCALE
            self._check_end(rep)
            st = extract_state(rep)
            if st is not None:
                self.have_state = True
                self.state = st
            if self.ended:
                raise EpisodeEnded('ended (success=%s)' % self.success)
        return rep

    # ------------------------------------------------------------------ state
    def pos(self):
        if self.have_state:
            return np.asarray(self.state['pos'], float) - self.offset
        return self.est_pos.copy()

    def yaw(self):
        if self.have_state and self.state.get('rotvec') is not None:
            return yaw_of(self.state['rotvec'])
        return self.est_yaw

    def fingers(self):
        if self.have_state and self.state.get('fingers') is not None:
            return float(np.mean(self.state['fingers']))
        return None

    # ------------------------------------------------------------------ motion
    def hold(self, n, grip=None):
        if grip is not None:
            self.grip = grip
        self.step([[0, 0, 0, 0, 0, 0, self.grip]] * n)
        self.observe()

    def move_to(self, target, yaw=None, tol=0.004, ytol=0.03, max_iter=12, max_row=MAX_POS_ROW, grip=None):
        if grip is not None:
            self.grip = grip
        target = np.asarray(target, float)
        for it in range(max_iter):
            self.observe()
            p = self.pos()
            err = target - p
            yerr = wrap_pi(yaw - self.yaw()) if yaw is not None else 0.0
            if np.max(np.abs(err)) < tol and abs(yerr) < ytol:
                return True
            n_pos = np.max(np.abs(err)) / (max_row * POS_SCALE)
            n_rot = abs(yerr) / (MAX_ROT_ROW * ROT_SCALE)
            n = int(min(max(math.ceil(max(n_pos, n_rot)), 1), 25))
            d = err / n / POS_SCALE * self.sign
            dr = yerr / n / ROT_SCALE * self.yaw_sign
            rows = [[d[0], d[1], d[2], 0.0, 0.0, dr, self.grip] for _ in range(n)]
            self.step(rows)
        self.observe()
        return np.max(np.abs(target - self.pos())) < 3 * tol

    def rotate_by(self, dyaw):
        self.observe()
        y = self.yaw()
        return self.move_to(self.pos(), yaw=wrap_pi(y + dyaw))

    # ------------------------------------------------------------------ calibration
    def calibrate(self):
        rep = self.observe()
        if not self.have_state:
            log('no state found in observe reply; open-loop mode')
            return
        p0 = np.asarray(self.state['pos'], float)
        if np.linalg.norm(p0 - DEMO_P0) > 0.03:
            self.offset = p0 - DEMO_P0
            log('state frame offset %s' % self.offset)
        f0 = self.fingers()
        y0 = self.yaw()
        # axis / yaw sign probe: +3cm x, +3cm y, -3cm z, +0.3 rad yaw
        self.step([[0.3, 0.3, -0.3, 0, 0, 0.3, self.OPEN]] * 2)
        self.hold(2)
        dp = self.pos() - (p0 - self.offset)
        r1 = np.asarray(self.state['rotvec'], float)
        if abs(r1[2]) > 0.15 and abs(r1[1]) < 0.1 and abs(abs(r1[0]) - math.pi) < 0.2:
            ROT_FORMAT['fmt'] = 'euler'
            log('orientation looks like euler rpy: %s' % np.round(r1, 3))
        dy = wrap_pi(self.yaw() - y0)
        for i in range(3):
            exp = [1, 1, -1][i]
            if abs(dp[i]) > 0.008 and np.sign(dp[i]) != exp:
                self.sign[i] = -1
        if abs(dy) > 0.08 and dy < 0:
            self.yaw_sign = -1.0
        log('calib dp=%s dyaw=%.3f -> sign=%s yaw_sign=%s' % (np.round(dp, 4), dy, self.sign, self.yaw_sign))
        # gripper convention probe
        if f0 is not None:
            self.step([[0, 0, 0, 0, 0, 0, self.CLOSE]] * 8)
            self.observe()
            f1 = self.fingers()
            if f1 is not None and f0 - f1 < 0.008:
                # +1 did not close: try the other sign
                self.step([[0, 0, 0, 0, 0, 0, -self.CLOSE]] * 8)
                self.observe()
                f2 = self.fingers()
                if f2 is not None and f1 - f2 > 0.008:
                    self.OPEN, self.CLOSE = 1.0, -1.0
                    log('gripper convention inverted: +1 opens')
            log('gripper probe f0=%s f1=%s CLOSE=%s' % (f0, self.fingers(), self.CLOSE))
            self.grip = self.OPEN
            self.hold(8, self.OPEN)


# ---------------------------------------------------------------------- video acquisition

def _frame_key(path):
    base = os.path.basename(path)
    m = re.search(r'frame[_-]?(\d+)', base)
    nums = [int(x) for x in re.findall(r'\d+', base)]
    return (int(m.group(1)) if m else (nums[0] if nums else 0), base)


def _load_png(path):
    try:
        from PIL import Image
        im = Image.open(path)
        im.load()
        return pil_to_rgb(im)
    except Exception:
        return None


def _manifest_order(d):
    """Map basename -> order index from any manifest*.json in directory d."""
    order = {}
    for mf in glob.glob(os.path.join(d, '*manifest*.json')):
        try:
            man = json.load(open(mf))
        except Exception:
            continue
        k = 0
        for _, v in Reply({'content': [{'type': 'text', 'text': json.dumps(man)}]}).strings():
            if v.lower().endswith(('.png', '.jpg', '.jpeg')):
                b = os.path.basename(v)
                if b not in order:
                    order[b] = k
                    k += 1
    return order


def _fronts_in(files, d=None):
    order = _manifest_order(d) if d else {}
    def key(p):
        b = os.path.basename(p)
        return (order.get(b, 10 ** 9), _frame_key(p))
    files = sorted(files, key=key)
    names = [os.path.basename(p).lower() for p in files]
    fronts = [p for p, n in zip(files, names) if 'front' in n and 'depth' not in n]
    demo_fronts = [p for p in fronts if any(w in os.path.basename(p).lower() for w in ('demo', 'video', 'condition', 'reset'))]
    if len(demo_fronts) >= 5:
        fronts = demo_fronts
    imgs = []
    if len(fronts) >= 5:
        imgs = [a for a in (_load_png(p) for p in fronts) if a is not None and a.shape[:2] == (256, 256)]
    if len(imgs) < 5:
        imgs = []
        for p, n in zip(files, names):
            if 'depth' in n or 'wrist' in n:
                continue
            a = _load_png(p)
            if a is not None and a.shape[:2] == (256, 256) and front_score(a) < 12:
                imgs.append(a)
    return imgs


def video_from_disk(extra_paths=()):
    roots = []
    for k, v in os.environ.items():
        if isinstance(v, str) and v.startswith('/') and ('run' in k.lower() or 'frame' in k.lower()):
            if os.path.isdir(v) and v not in roots:
                roots.append(v)
    for s in extra_paths:
        for cand in (s, os.path.join('/workspace', s)):
            m = re.search(r'(.*/runs/[^/]+)', cand)
            if m and os.path.isdir(m.group(1)) and m.group(1) not in roots:
                roots.append(m.group(1))
    base = '/workspace/runtime/autonomous_controller/runs'
    runs = []
    if os.path.isdir(base):
        for d in glob.glob(os.path.join(base, '*')):
            if os.path.isdir(d):
                runs.append(d)
    runs.sort(key=lambda d: os.path.getmtime(d), reverse=True)
    cand_dirs = roots + [r for r in runs[:3] if r not in roots]
    log('video search roots=%s runs=%s' % (roots, [os.path.basename(r) for r in runs[:5]]))
    for rd in cand_dirs:
        fr = os.path.join(rd, 'frames') if os.path.isdir(os.path.join(rd, 'frames')) else rd
        pngs = [p for ext in ('png', 'jpg', 'jpeg') for p in glob.glob(os.path.join(fr, '**', '*.' + ext), recursive=True)]
        log('run dir %s: %d image files' % (rd, len(pngs)))
        if not pngs:
            continue
        groups = {}
        for p in pngs:
            groups.setdefault(os.path.dirname(p), []).append(p)
        def gkey(d):
            name = d.lower()
            pri = 0 if any(w in name for w in ('reset', 'video', 'condition', 'demo', 'start')) else 1
            return (pri, min(os.path.getmtime(p) for p in groups[d]), d)
        for d in sorted(groups, key=gkey):
            imgs = _fronts_in(groups[d], d)
            if len(imgs) >= 5:
                log('video from disk: %s (%d frames)' % (d, len(imgs)))
                return imgs
        # frames spread over many directories: treat the whole tree as one sequence
        allf = sorted(pngs, key=lambda p: (min(os.path.getmtime(q) for q in groups[os.path.dirname(p)]),
                                           os.path.dirname(p), _frame_key(p)))
        imgs = _fronts_in(allf)
        if len(imgs) >= 5:
            log('video from whole tree %s (%d frames)' % (fr, len(imgs)))
            return imgs
    return []


def video_from_reply(rep):
    _, _, rgbs = classify_images(rep)
    fronts = [r['rgb'] for r in rgbs if r['score'] < 12]
    return fronts if len(fronts) >= 5 else []


def video_from_b64(rep):
    from rio import _decode_image
    imgs = []
    for path, s in rep.strings():
        if len(s) > 1000 and (s.startswith('iVBOR') or s.startswith('/9j/')):
            a = pil_to_rgb(_decode_image(s))
            if a is not None and front_score(a) < 12:
                imgs.append(a)
    return imgs if len(imgs) >= 5 else []


def _resolve(s, base_dir=None):
    for cand in ((s, os.path.join(base_dir, s)) if base_dir else (s,)) + (os.path.join('/workspace', s),):
        if os.path.isfile(cand):
            return cand
    return None


def video_from_paths(rep):
    best = []
    direct = []
    for path, s in rep.strings():
        sl = s.lower()
        if sl.endswith(('.png', '.jpg', '.jpeg')) and 'depth' not in sl:
            p = _resolve(s)
            if p:
                direct.append(p)
        elif sl.endswith('.json') and 'manifest' in sl:
            mf = _resolve(s)
            if not mf:
                continue
            try:
                man = json.load(open(mf))
            except Exception:
                continue
            d = os.path.dirname(mf)
            files = []
            for _, v in Reply({'content': [{'type': 'text', 'text': json.dumps(man)}]}).strings():
                if v.lower().endswith(('.png', '.jpg', '.jpeg')):
                    p = _resolve(v, d)
                    if p and p not in files:
                        files.append(p)
            imgs = _fronts_in_ordered(files)
            if len(imgs) > len(best):
                best = imgs
    if len(best) < 5 and len(direct) >= 5:
        seen = []
        for p in direct:
            if p not in seen:
                seen.append(p)
        best = _fronts_in_ordered(seen)
    return best if len(best) >= 5 else []


def _fronts_in_ordered(files):
    """Front frames from an already-ordered file list."""
    names = [os.path.basename(p).lower() for p in files]
    fronts = [p for p, n in zip(files, names) if 'front' in n and 'depth' not in n]
    imgs = [a for a in (_load_png(p) for p in fronts) if a is not None and a.shape[:2] == (256, 256)] if len(fronts) >= 5 else []
    if len(imgs) < 5:
        imgs = []
        for p, n in zip(files, names):
            if 'depth' in n or 'wrist' in n:
                continue
            a = _load_png(p)
            if a is not None and a.shape[:2] == (256, 256) and front_score(a) < 12:
                imgs.append(a)
    return imgs


# ---------------------------------------------------------------------- task logic

def save_img(a, name):
    try:
        from PIL import Image
        os.makedirs('/workspace/output', exist_ok=True)
        Image.fromarray(a).save('/workspace/output/' + name)
    except Exception:
        pass


def wrist_yaw_correction(rob, color):
    """Needed world-yaw change to align the gripper with the cube (from the wrist camera), or None."""
    rep = rob.last if rob.last is not None else rob.observe()
    _, wrist, _ = classify_images(rep)
    if wrist is None:
        return None
    m = P.wrist_cube_mask(wrist, color)
    if m.sum() < 40:
        return None
    m = P.largest_component(m)
    ys, xs = np.nonzero(m)
    if len(xs) == 0 or xs.min() <= 1 or ys.min() <= 1 or xs.max() >= m.shape[1] - 2 or ys.max() >= m.shape[0] - 2:
        log('wrist cube mask touches border; skip yaw')
        return None
    a = P.square_angle(m)
    if a is None:
        return None
    return -a


def locate_cube(rob, color, prefer_xy=None):
    rep = rob.observe()
    front, _, _ = classify_images(rep)
    if front is None:
        return None
    cs = P.detect_cube(front, color)
    if not cs:
        return None
    if prefer_xy is not None and len(cs) > 1:
        cs.sort(key=lambda c: np.linalg.norm(c['xy'] + P.CUBE_BIAS - prefer_xy))
    return cs[0]['xy'] + P.CUBE_BIAS


def pick(rob, color, cube_xy):
    hover = np.array([cube_xy[0], cube_xy[1], HOVER_Z])
    rob.move_to(hover, grip=rob.OPEN, tol=0.006)
    # yaw alignment from wrist camera (closed loop, 2 passes)
    for k in range(3):
        rob.observe()
        dy = wrist_yaw_correction(rob, color)
        log('wrist yaw correction %s' % (None if dy is None else round(math.degrees(dy), 1)))
        if dy is None or abs(dy) < math.radians(3):
            break
        rob.move_to(hover, yaw=wrap_pi(rob.yaw() + dy), tol=0.006)
    yaw_hold = rob.yaw()
    rob.move_to([cube_xy[0], cube_xy[1], 0.06], yaw=yaw_hold, tol=0.004)
    rob.move_to([cube_xy[0], cube_xy[1], GRASP_Z], yaw=yaw_hold, tol=0.003, max_row=0.2)
    rob.hold(10, rob.CLOSE)
    f = rob.fingers()
    log('after close fingers=%s' % f)
    rob.move_to([cube_xy[0], cube_xy[1], LIFT_Z], tol=0.01, grip=rob.CLOSE)
    f2 = rob.fingers()
    held = None
    if f2 is not None:
        held = f2 > 0.008
    log('lifted fingers=%s held=%s' % (f2, held))
    return held


def place(rob, target_xy):
    p = rob.pos()
    rob.move_to([target_xy[0], target_xy[1], LIFT_Z], tol=0.006, grip=rob.CLOSE)
    rob.move_to([target_xy[0], target_xy[1], 0.07], tol=0.004, grip=rob.CLOSE)
    rob.move_to([target_xy[0], target_xy[1], PLACE_Z], tol=0.003, max_row=0.2, grip=rob.CLOSE)
    rob.hold(8, rob.OPEN)
    rob.move_to([target_xy[0], target_xy[1], LIFT_Z], tol=0.01, grip=rob.OPEN)


def tool_points(rob, rep, pix):
    sid = None
    for path, v in rep.walk():
        if path and str(path[-1]) in ('step_id', 'observation_step_id') and isinstance(v, int):
            sid = v
            break
    if sid is None:
        return None
    try:
        r = rob.call('robomme_pixel_to_position', observation_step_id=sid, depth_window_radius=1,
                     selections=[{'camera': 'front', 'u': float(u), 'v': float(v)} for u, v in pix])
    except Exception as e:
        log('pixel_to_position failed: %r' % e)
        return None
    pts = [np.array(v, float) for _, v in r.walk() if isinstance(v, list) and len(v) == 3
           and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v)]
    if len(pts) != len(pix):
        log('pixel_to_position unexpected reply: %s' % [t[:500] for t in r.texts])
        return None
    return pts


def solve(ctx):
    rob = Robot(ctx)
    status = None
    try:
        status = rob.call('robomme_status')
        log('status texts: %s' % [t[:1500] for t in status.texts])
    except EpisodeEnded:
        raise
    except Exception as e:
        log('robomme_status failed: %r' % e)
    rep = rob.observe()
    log('observe texts: %s' % [t[:3000] for t in rep.texts])
    try:
        with open('/workspace/output/first_observe.json', 'w') as fh:
            json.dump({'texts': rep.texts, 'images': [im['meta'] for im in rep.images],
                       'labels': [im['label'] for im in rep.images]}, fh)
    except Exception:
        pass
    log('observe images: %d %s' % (len(rep.images), [im['meta'] for im in rep.images][:8]))
    instr = extract_instruction(rep) or (extract_instruction(status) if status else None)
    color, which = parse_instruction(instr)
    log('instruction=%r color=%s which=%s' % (instr, color, which))
    if color is None:
        color = 'red'
    if which is None:
        which = 'after'
    front, wrist, rgbs = classify_images(rep)
    if front is None:
        raise RuntimeError('no front image')
    save_img(front, 'front0.png')
    if rob.have_state:
        log('state0 %s' % {k: (None if v is None else np.round(v, 4).tolist()) for k, v in rob.state.items()})

    # --- video
    extra = []
    sess = None
    try:
        sess = Reply(ctx.call('status'))
        log('session status: %s' % [t[:2000] for t in sess.texts])
    except Exception as e:
        log('session status failed: %r' % e)
    for r in (rep, status, sess):
        if r is None:
            continue
        for _, s in r.strings():
            if '/' in s and len(s) < 500 and ('runs' in s or 'frames' in s or s.endswith('.json')):
                extra.append(s)
    video = []
    for src in (lambda: video_from_reply(rep), lambda: video_from_b64(rep), lambda: video_from_paths(rep),
                lambda: video_from_paths(status) if status else [], lambda: video_from_paths(sess) if sess else [],
                lambda: video_from_disk(extra)):
        try:
            video = src()
        except Exception as e:
            log('video source failed: %r' % e)
            video = []
        if video:
            break
    log('video frames: %d' % len(video))

    targets = P.corrected_targets(front)
    cube = P.cube_xy(front, color)
    log('targets %s' % [np.round(t['xy'], 3).tolist() for t in targets])
    log('cube %s' % (None if cube is None else np.round(cube['xy'], 3).tolist()))
    cube_xy = cube['xy'] if cube is not None else None
    fs = front_score(front)
    log('front template score %.2f' % fs)
    if fs > 6 and targets:
        # camera may differ from the demos: back-project with the live calibration instead
        pix = [(t['u'], t['v']) for t in targets] + ([(cube['u'], cube['v'])] if cube is not None else [])
        pts = tool_points(rob, rep, pix)
        if pts is not None:
            for t, p in zip(targets, pts[:len(targets)]):
                t['xy'] = np.array(p[:2])
            if cube is not None:
                cube_xy = np.array(pts[-1][:2])
            log('using pixel_to_position points: %s' % np.round(pts, 3).tolist())

    tidx = None
    if video and targets:
        runs, per = P.video_visits(video, color, targets)
        tidx, info = P.choose_target_dwell(runs, which, cube_xy, targets)
        log('video runs %s info %s -> %s' % ([(a, b) for a, b, c in runs][:40], info, tidx))
    if tidx is None and targets:
        cands = [i for i, t in enumerate(targets) if cube_xy is None or np.linalg.norm(t['xy'] - cube_xy) > 0.03]
        tidx = random.choice(cands or list(range(len(targets))))
        log('FALLBACK random target %s' % tidx)
    if tidx is None:
        raise RuntimeError('no targets detected')
    target_xy = np.array(targets[tidx]['xy'])
    log('chosen target xy %s' % np.round(target_xy, 4))

    rob.calibrate()

    for attempt in range(4):
        if cube_xy is None:
            rob.move_to([DEMO_P0[0], DEMO_P0[1], 0.45], tol=0.02)
            cube_xy = locate_cube(rob, color)
            if cube_xy is None:
                log('cube not found'); break
        log('attempt %d pick at %s' % (attempt, np.round(cube_xy, 4)))
        held = pick(rob, color, cube_xy)
        if held is False:
            log('grasp missed; re-locating')
            rob.hold(6, rob.OPEN)
            rob.move_to([rob.pos()[0], rob.pos()[1], 0.30], tol=0.02, grip=rob.OPEN)
            cube_xy = locate_cube(rob, color)
            continue
        place(rob, target_xy)
        # verify from the front camera with the arm lifted out of the way
        rob.move_to([target_xy[0] - 0.10, target_xy[1] * 0.5, 0.30], tol=0.02, grip=rob.OPEN)
        rep = rob.observe()
        f, _, _ = classify_images(rep)
        if f is not None:
            save_img(f, 'front_after_%d.png' % attempt)
        c = P.cube_xy(f, color) if f is not None else None
        if c is None:
            log('cube not visible after place; assume done')
            break
        d = np.linalg.norm(c['xy'] - target_xy)
        log('cube after place %s dist to target %.4f success_flag=%s' % (np.round(c['xy'], 4), d, rob.success))
        if d < 0.02 or rob.success:
            break
        cube_xy = c['xy']
    rob.hold(5, rob.OPEN)
    log('done steps=%d success_flag=%s' % (rob.steps, rob.success))


def main(ctx):
    t0 = time.time()
    try:
        solve(ctx)
    except EpisodeEnded as e:
        log('episode ended: %s' % e)
    except Exception:
        log('ERROR ' + traceback.format_exc())
    log('main finished in %.1fs' % (time.time() - t0))

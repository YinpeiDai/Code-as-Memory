"""RememberColor3 controller: remember cue colour, wait for 3 cubes, touch the matching one.

Strategy (from 250 expert demonstrations, see memory/PROGRESS.md):
  1. Observe every step; the first single-cube frame gives the cue hue.
  2. Commands are zeroed by the env during cue/delay; send zero rows with the gripper open.
  3. When three cubes appear in the fixed front camera, map the matching blob centroid to
     the cube centre (demo-fitted pixel->xy map, ~1 mm RMS).
  4. Move the open gripper over the cube and descend so the fingers straddle it, TCP at
     centre + (8 mm, 2 mm), z ~ 13 mm (the expert's mean final pose). Hold, then escalate:
     small offset scan, close the gripper, re-localise.
The episode ends natively on success; every robot reply is checked for that.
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

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import perception as P  # noqa: E402

OUT_DIR = '/workspace/output'
DEMO_TCP0 = np.array([-0.066, 0.007, 0.318])   # mean initial TCP in demos (world)
CUBE_TOP = 0.042
EXPERT_OFFSET = np.array([0.008, 0.002])        # mean final TCP - cube centre (xy) in demos
Z_TOUCH = 0.013
Z_SAFE = 0.075
GAINS = np.array([1.8, 1.3, 1.5])
WALL_LIMIT = 3600.0

LOG = []


def log(*args):
    msg = ' '.join(str(a) for a in args)
    LOG.append(msg)
    try:
        print(msg, flush=True)
    except Exception:
        pass


def save_log(extra=None):
    try:
        os.makedirs(OUT_DIR, exist_ok=True)
        with open(os.path.join(OUT_DIR, 'controller_log.json'), 'w') as fh:
            json.dump({'log': LOG[-2000:], 'extra': extra}, fh, default=str)
    except Exception:
        pass


# ----------------------------------------------------------------------------- parsing
def _blocks(reply):
    if isinstance(reply, dict):
        return reply.get('content') or []
    return []


def _meta(reply):
    meta = {}
    if isinstance(reply, dict) and isinstance(reply.get('structuredContent'), dict):
        meta.update(reply['structuredContent'])
    for b in _blocks(reply):
        if isinstance(b, dict) and b.get('type') == 'text':
            try:
                d = json.loads(b.get('text', ''))
            except Exception:
                continue
            if isinstance(d, dict):
                for k, v in d.items():
                    meta.setdefault(k, v)
    return meta


def _walk(obj, path=()):
    """Yield (path, value) for every node."""
    yield path, obj
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _walk(v, path + (str(k).lower(),))
    elif isinstance(obj, list) and len(obj) < 64:
        for i, v in enumerate(obj):
            if isinstance(v, (dict, list)):
                yield from _walk(v, path + (str(i),))


def _numlist(v, n=None):
    if isinstance(v, list) and v and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
        if n is None or len(v) == n:
            return [float(x) for x in v]
    return None


def find_flag(meta, names):
    for path, v in _walk(meta):
        if path and path[-1] in names and isinstance(v, bool) and v:
            return True
    return False


def find_step_id(meta):
    for key in ('step_id', 'observation_step_id'):
        for path, v in _walk(meta):
            if path and path[-1] == key and isinstance(v, int):
                return v
    return None


def parse_state(meta):
    """Return (pos3, fingers2 or None) from the reply metadata, or (None, None)."""
    bad = ('extrinsic', 'intrinsic', 'camera', 'calib', 'action', 'k', 'limits', 'layout')
    # 1) an 8-vector under a state-like key
    for path, v in _walk(meta):
        vals = _numlist(v, 8)
        if vals and any(('state' in p or 'proprio' in p) for p in path) and not any(b == p for p in path for b in bad):
            return np.array(vals[:3]), np.array(vals[6:8])
    # 2) named fields
    pos = None
    fing = None
    for path, v in _walk(meta):
        if not path or any(b in p for p in path for b in ('extrinsic', 'intrinsic', 'camera', 'calib', 'cube', 'target')):
            continue
        key = path[-1]
        vals = _numlist(v)
        if vals is None:
            continue
        if pos is None and len(vals) == 3 and ('pos' in key or 'xyz' in key or key in ('tcp', 'ee', 'p')):
            pos = np.array(vals)
        if fing is None and len(vals) == 2 and ('finger' in key or 'gripper' in key):
            fing = np.array(vals)
        if pos is None and len(vals) in (6, 7, 8) and ('tcp' in key or 'ee' in key or 'eef' in key):
            pos = np.array(vals[:3])
            if len(vals) == 8 and fing is None:
                fing = np.array(vals[6:8])
    # 3) any 8-vector at all (not obviously an action)
    if pos is None:
        for path, v in _walk(meta):
            vals = _numlist(v, 8)
            if vals and not any(b in p for p in path for b in bad):
                return np.array(vals[:3]), np.array(vals[6:8])
    return pos, fing


def _decode_png(data):
    try:
        from PIL import Image
        im = Image.open(io.BytesIO(data))
        if im.mode not in ('RGB', 'RGBA'):
            return None
        return np.array(im.convert('RGB'))
    except Exception:
        return None


def parse_images(reply, meta):
    """Return dict with 'front'/'wrist' RGB uint8 arrays (when found)."""
    imgs = []
    for b in _blocks(reply):
        if isinstance(b, dict) and b.get('type') == 'image' and b.get('data'):
            try:
                arr = _decode_png(base64.b64decode(b['data']))
            except Exception:
                arr = None
            if arr is not None and arr.ndim == 3 and arr.shape[0] >= 64:
                imgs.append(arr)
    if not imgs:
        # Fallback: image file paths in the metadata.
        for path, v in _walk(meta):
            if isinstance(v, str) and v.lower().endswith('.png') and 'depth' not in v.lower():
                for root in ('', '/workspace'):
                    fp = os.path.join(root, v) if root else v
                    if os.path.isfile(fp):
                        try:
                            with open(fp, 'rb') as fh:
                                arr = _decode_png(fh.read())
                            if arr is not None:
                                imgs.append(arr)
                        except Exception:
                            pass
                        break
    out = {}
    for arr in imgs:
        if arr.shape[:2] != (256, 256):
            try:
                from PIL import Image
                arr = np.array(Image.fromarray(arr).resize((256, 256)))
            except Exception:
                continue
        # skip colourised depth: needs wood-coloured pixels
        a = arr.astype(int)
        wood = ((a[..., 0] > a[..., 1] + 25) & (a[..., 1] > a[..., 2] + 10)).mean()
        if wood < 0.2:
            continue
        key = 'front' if P.is_front_image(arr) else 'wrist'
        out.setdefault(key, arr)
    return out


# ----------------------------------------------------------------------------- robot
class Robot:
    def __init__(self, ctx):
        self.ctx = ctx
        self.ended = False
        self.success = False
        self.steps = 0
        self.grip_sign = 1.0       # multiply the 'open' command (-1 per tool doc)
        self.pos_offset = np.zeros(3)
        self.offset_set = False
        self.last = None
        self.t0 = time.time()
        self.step_limit = None
        self.errors = 0

    def _check_end(self, meta):
        if find_flag(meta, ('task_complete', 'is_success')):
            self.success = True
            self.ended = True
        if find_flag(meta, ('episode_ended', 'terminated', 'truncated')):
            self.ended = True
        for path, v in _walk(meta):
            if path and path[-1] in ('max_steps', 'step_limit', 'max_episode_steps') and isinstance(v, int):
                self.step_limit = v

    def observe(self):
        try:
            reply = self.ctx.call('mikasa_observe')
        except Exception as exc:
            self.errors += 1
            log('observe error', repr(exc)[:300])
            if 'ended' in str(exc).lower() or 'no interactive' in str(exc).lower():
                self.ended = True
            return self.last
        meta = _meta(reply)
        self._check_end(meta)
        pos, fing = parse_state(meta)
        if pos is not None and not self.offset_set:
            d = DEMO_TCP0 - pos
            # base-frame state (robot base at x=-0.615) -> world
            if abs(d[0] + 0.615) < 0.12 and abs(d[1]) < 0.1 and abs(d[2]) < 0.1:
                self.pos_offset = np.array([-0.615, 0.0, 0.0])
            self.offset_set = True
            log('initial state pos', pos.round(4).tolist(), 'offset', self.pos_offset.tolist(), 'fingers', None if fing is None else fing.round(4).tolist())
        if pos is not None:
            pos = pos + self.pos_offset
        obs = dict(meta=meta, pos=pos, fingers=fing, images=parse_images(reply, meta),
                   step_id=find_step_id(meta))
        self.last = obs
        return obs

    def grip_value(self, open_=True):
        return float(np.clip((-1.0 if open_ else 1.0) * self.grip_sign, -1, 1))

    def step(self, rows):
        if self.ended:
            return False
        try:
            reply = self.ctx.call('mikasa_step', actions=[[float(np.clip(x, -1, 1)) for x in r] for r in rows])
        except Exception as exc:
            self.errors += 1
            log('step error', repr(exc)[:300])
            if 'ended' in str(exc).lower() or 'no interactive' in str(exc).lower():
                self.ended = True
            return False
        self.steps += len(rows)
        self._check_end(_meta(reply))
        return True

    def time_left(self):
        return WALL_LIMIT - (time.time() - self.t0)


# ----------------------------------------------------------------------------- logic
def count_and_blobs(obs, cam='front'):
    img = obs['images'].get(cam) if obs else None
    if img is None:
        return None, []
    try:
        cubes = P.cubes_in(img)
    except Exception as exc:
        log('perception error', repr(exc))
        return None, []
    return len(cubes), cubes


def zero_row(robot, open_=True):
    return [0, 0, 0, 0, 0, 0, robot.grip_value(open_)]


def wait_for_choice(robot, max_wait_steps=80):
    """Observe step by step: record cue hue, return (cue_hue, cubes) when 3 cubes appear."""
    cue_hue = None
    cue_wrist = None
    seen_zero_after_cue = False
    obs = robot.observe()
    for i in range(max_wait_steps):
        if robot.ended:
            return cue_hue, None, obs
        n, cubes = count_and_blobs(obs, 'front')
        nw, wcubes = count_and_blobs(obs, 'wrist')
        log('wait step', robot.steps, 'front n', n, 'hues', [round(c['hue']) for c in cubes], 'wrist n', nw)
        if n == 1 and cue_hue is None:
            cue_hue = cubes[0]['hue']
            log('cue hue', round(cue_hue, 1), 'rgb', [round(x) for x in cubes[0]['rgb']])
        if n is None and nw == 1 and cue_wrist is None:
            cue_wrist = wcubes[0]['hue']
        if n == 0 and cue_hue is not None:
            seen_zero_after_cue = True
        if n is not None and n >= 3:
            if cue_hue is None and cue_wrist is not None:
                cue_hue = cue_wrist
            return cue_hue, cubes, obs
        if n == 2 and seen_zero_after_cue:
            # two cubes visible after the delay (adjacent/occluded third): accept if a hue matches
            if cue_hue is not None and min(P.hue_dist(c['hue'], cue_hue) for c in cubes) < 30:
                # give it one more step to see all three
                pass
        if robot.errors > 25:
            break
        robot.step([zero_row(robot)])
        obs = robot.observe()
    n, cubes = count_and_blobs(obs, 'front')
    return cue_hue, cubes, obs


def choose_target(cue_hue, cubes):
    if not cubes:
        return None
    if cue_hue is None:
        log('WARNING: cue unknown, guessing middle cube')
        return sorted(cubes, key=lambda c: c['u'])[len(cubes) // 2]
    best = min(cubes, key=lambda c: P.hue_dist(c['hue'], cue_hue))
    log('target hue', round(best['hue'], 1), 'dist', round(P.hue_dist(best['hue'], cue_hue), 1), 'uv', round(best['u'], 1), round(best['v'], 1))
    return best


class Mover:
    """Closed-loop Cartesian P-controller with dead-reckoning fallback when no state."""

    def __init__(self, robot):
        self.robot = robot
        self.est = None
        self.prev_fing = None
        self.grip_checked = 0
        self.axis_sign = np.ones(3)

    def pos(self, obs):
        if obs is not None and obs.get('pos') is not None:
            self.est = np.array(obs['pos'], dtype=float)
        if self.est is None:
            self.est = DEMO_TCP0.copy()
        return self.est

    def check_gripper(self, obs, commanded_open):
        f = obs.get('fingers') if obs else None
        if f is None:
            return
        fm = float(np.mean(f))
        if self.prev_fing is not None and self.grip_checked < 6 and commanded_open:
            if fm < self.prev_fing - 0.0015 and fm < 0.03:
                self.robot.grip_sign *= -1
                log('gripper closing while commanding open -> flip sign; fingers', round(fm, 4))
                self.grip_checked = 6
            elif fm > self.prev_fing + 0.001 or fm > 0.035:
                self.grip_checked = 6  # confirmed
            else:
                self.grip_checked += 1
        self.prev_fing = fm

    def move_to(self, goal, max_steps=12, tol=0.004, open_=True, gate=None, obs=None):
        """Drive the TCP to goal. gate(pos, goal) may return a modified intermediate goal."""
        r = self.robot
        goal = np.array(goal, dtype=float)
        prev_p = None
        for _ in range(max_steps):
            if r.ended or r.time_left() < 60:
                return obs
            obs = r.observe() if obs is None else obs
            if r.ended:
                return obs
            p = self.pos(obs)
            self.check_gripper(obs, open_)
            if prev_p is not None and obs.get('pos') is not None:
                pass
            g = gate(p, goal) if gate else goal
            err = g - p
            if np.all(np.abs(goal - p) < tol) and np.allclose(g, goal):
                return obs
            a = np.clip(GAINS * err / 0.1 * self.axis_sign, -1, 1)
            row = [a[0], a[1], a[2], 0, 0, 0, r.grip_value(open_)]
            r.step([row])
            if obs.get('pos') is None:
                # no state feedback: dead-reckon with demo-fitted gain
                self.est = p + 0.4 * a * 0.1 * self.axis_sign
            prev_p = p
            obs = None
        if obs is None:
            obs = r.observe()
        return obs

    def hold(self, n, open_=True):
        r = self.robot
        obs = None
        for _ in range(n):
            if r.ended:
                break
            r.step([zero_row(r, open_)])
            obs = r.observe()
        return obs


def approach_gate(p, goal):
    """Stay above the cube tops until roughly aligned over the target."""
    exy = goal[:2] - p[:2]
    if goal[2] < Z_SAFE and (abs(exy[0]) > 0.02 or abs(exy[1]) > 0.012):
        return np.array([goal[0], goal[1], max(Z_SAFE, goal[2])])
    return goal


def relocalise(robot, cue_hue, centre):
    obs = robot.observe()
    n, cubes = count_and_blobs(obs, 'front')
    if not cubes or cue_hue is None:
        return centre
    near = [c for c in cubes if P.hue_dist(c['hue'], cue_hue) < 30 and c['n'] >= 30]
    if not near:
        return centre
    best = max(near, key=lambda c: c['n'])
    xy = P.front_pixel_to_xy(best['u'], best['v'])
    if np.linalg.norm(xy - centre) < 0.08 and best['n'] >= 45:
        log('relocalised target', xy.round(4).tolist(), 'was', np.round(centre, 4).tolist())
        return xy
    return centre


def run(ctx):
    robot = Robot(ctx)
    try:
        st = ctx.call('mikasa_status')
        meta = _meta(st)
        log('status', json.dumps(meta, default=str)[:1500])
        robot._check_end(meta)
    except Exception as exc:
        log('status error', repr(exc)[:200])

    cue_hue, cubes, obs = wait_for_choice(robot)
    log('choice phase: cue', cue_hue, 'cubes', None if cubes is None else len(cubes))
    if robot.ended:
        return robot
    tgt = choose_target(cue_hue, cubes)
    if tgt is None:
        log('no target found; abort')
        return robot
    centre = P.front_pixel_to_xy(tgt['u'], tgt['v'])
    others = [P.front_pixel_to_xy(c['u'], c['v']) for c in cubes if c is not tgt]
    log('target centre', centre.round(4).tolist(), 'others', [o.round(3).tolist() for o in others])
    save_log({'cue_hue': cue_hue, 'centre': centre.tolist()})

    mover = Mover(robot)
    # Main touch at the expert's mean final pose.
    plan = [
        (EXPERT_OFFSET, Z_TOUCH, True, 3),
        ((0.0, 0.0), 0.016, True, 2),
        (EXPERT_OFFSET, 0.016, False, 3),   # close the gripper on the cube (contact)
        (EXPERT_OFFSET, 0.014, True, 2),    # re-open in place
        ((0.013, 0.0), 0.010, True, 2),
        ((0.004, 0.007), 0.012, True, 2),
        ((0.004, -0.007), 0.012, True, 2),
        (EXPERT_OFFSET, 0.007, True, 2),
    ]
    attempt = 0
    while not robot.ended and robot.time_left() > 60 and attempt < 4:
        for off, z, open_, nhold in plan:
            if robot.ended:
                break
            goal = np.array([centre[0] + off[0], centre[1] + off[1], z])
            obs = mover.move_to(goal, max_steps=14 if attempt == 0 else 8, open_=open_,
                                gate=approach_gate, obs=obs)
            obs = None
            if robot.ended:
                break
            p = mover.est
            log('at', None if p is None else np.round(p, 4).tolist(), 'goal', goal.round(4).tolist(), 'steps', robot.steps)
            mover.hold(nhold, open_=open_)
            if robot.errors > 25:
                log('too many tool errors; stopping')
                robot.ended = True
        if robot.ended:
            break
        attempt += 1
        # lift, re-localise the target (it may have been nudged) and retry
        lift = np.array([centre[0], centre[1], Z_SAFE + 0.03])
        mover.move_to(lift, max_steps=6, open_=True)
        centre = relocalise(robot, cue_hue, centre)
    return robot


def main(ctx):
    robot = None
    try:
        robot = run(ctx)
    except Exception:
        log('FATAL', traceback.format_exc())
    finally:
        info = None
        if robot is not None:
            info = {'steps': robot.steps, 'ended': robot.ended, 'success_flag': robot.success,
                    'grip_sign': robot.grip_sign, 'errors': robot.errors}
            log('done', info)
        save_log(info)

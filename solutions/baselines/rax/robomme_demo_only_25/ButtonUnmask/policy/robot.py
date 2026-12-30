"""Defensive MCP reply parsing and a closed-loop motion wrapper."""
import base64
import io
import json
import math
import os
import time

import numpy as np
from PIL import Image

import geom

LOG_PATH = '/workspace/output/controller_log.txt'


def log(*a):
    msg = ' '.join(str(x) for x in a)
    try:
        print(msg, flush=True)
    except Exception:
        pass
    try:
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
        with open(LOG_PATH, 'a') as fh:
            fh.write('%.2f %s\n' % (time.time(), msg))
    except Exception:
        pass


# ---------------------------------------------------------------- parsing
def _blocks(res):
    if isinstance(res, dict):
        c = res.get('content')
        if isinstance(c, list):
            return c
        return [res]
    if isinstance(res, list):
        return res
    return []


def _walk(obj, path=()):
    yield path, obj
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _walk(v, path + (str(k),))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _walk(v, path + (str(i),))


def _is_num_list(x, n=None):
    if not isinstance(x, list) or not x:
        return False
    if n is not None and len(x) != n:
        return False
    return all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in x)


def _decode_image(b64):
    raw = base64.b64decode(b64)
    im = Image.open(io.BytesIO(raw))
    return im


class Reply:
    def __init__(self, res):
        self.raw = res
        self.metas = []
        self.texts = []
        self.images = []  # list of dict(label, arr, mode)
        pending_label = ''
        if isinstance(res, dict) and isinstance(res.get('structuredContent'), dict):
            self.metas.append(res['structuredContent'])
        for b in _blocks(res):
            if not isinstance(b, dict):
                continue
            t = b.get('type')
            if t == 'text':
                txt = b.get('text', '')
                self.texts.append(txt)
                try:
                    j = json.loads(txt)
                    if isinstance(j, (dict, list)):
                        self.metas.append(j)
                        pending_label = ''
                        continue
                except Exception:
                    pass
                pending_label = txt[:300]
            elif t == 'image':
                try:
                    im = _decode_image(b.get('data', ''))
                    lab = pending_label
                    ann = b.get('annotations') or b.get('_meta') or {}
                    if ann:
                        lab = lab + ' ' + json.dumps(ann)[:300]
                    self.images.append({'label': lab.lower(), 'img': im, 'mode': im.mode})
                except Exception as e:
                    log('image decode failed', e)
                pending_label = ''
            elif t == 'resource':
                r = b.get('resource') or {}
                if r.get('blob') and 'image' in str(r.get('mimeType', '')):
                    try:
                        im = _decode_image(r['blob'])
                        self.images.append({'label': (str(r.get('uri', '')) + pending_label).lower(), 'img': im,
                                            'mode': im.mode})
                    except Exception:
                        pass

    # -- generic search
    def find(self, pred):
        for m in self.metas:
            for path, v in _walk(m):
                if pred(path, v):
                    return path, v
        return None, None

    def find_key(self, names, typ=None):
        names = [n.lower() for n in names]
        for m in self.metas:
            for path, v in _walk(m):
                if path and path[-1].lower() in names and (typ is None or isinstance(v, typ)):
                    return v
        return None

    def state(self):
        # 1) a list of 8 numbers under a key containing state/proprio
        for m in self.metas:
            for path, v in _walk(m):
                p = '/'.join(path).lower()
                if _is_num_list(v, 8) and ('state' in p or 'proprio' in p) and 'layout' not in p and 'action' not in p:
                    return np.array(v, float)
        # 2) dict with pos/orientation/gripper parts
        pos = rot = fing = None
        for m in self.metas:
            for path, v in _walk(m):
                if not path:
                    continue
                k = path[-1].lower()
                p = '/'.join(path).lower()
                if 'action' in p or 'layout' in p or 'limit' in p:
                    continue
                if pos is None and _is_num_list(v, 3) and ('pos' in k or k in ('xyz', 'position', 'eef_pos', 'tcp_pos')):
                    pos = v
                elif rot is None and _is_num_list(v, 3) and ('rot' in k or 'axis' in k or 'orient' in k or 'angle' in k):
                    rot = v
                elif fing is None and _is_num_list(v, 2) and ('grip' in k or 'finger' in k):
                    fing = v
        if pos is not None and rot is not None:
            f2 = fing if fing is not None else [float('nan'), float('nan')]
            return np.array(list(pos) + list(rot) + list(f2), float)
        # 3) any 8-list anywhere outside action layouts
        for m in self.metas:
            for path, v in _walk(m):
                p = '/'.join(path).lower()
                if _is_num_list(v, 8) and 'action' not in p and 'layout' not in p and 'k' != (path[-1] if path else ''):
                    return np.array(v, float)
        return None

    def ended(self):
        v = self.find_key(['episode_ended'])
        if isinstance(v, bool):
            return v
        for k in ['done', 'terminated', 'ended']:
            v = self.find_key([k])
            if isinstance(v, bool) and v:
                return True
        return False

    def task_complete(self):
        v = self.find_key(['task_complete', 'success'])
        return bool(v) if isinstance(v, bool) else False

    def instruction(self):
        v = self.find_key(['instruction', 'language_instruction', 'task_instruction', 'goal'], str)
        if isinstance(v, str) and v:
            return v
        for m in self.metas:
            for path, v in _walk(m):
                if isinstance(v, str) and 'button' in v.lower() and 'cube' in v.lower():
                    return v
        for t in self.texts:
            if 'button' in t.lower() and 'cube' in t.lower():
                return t
        return None

    def step_id(self):
        for names in (['observation_step_id', 'step_id'], ['step', 'steps', 'elapsed_steps', 'step_count']):
            v = self.find_key(names)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                return int(v)
        return None

    def rgb_images(self):
        out = []
        for d in self.images:
            im = d['img']
            if im.mode in ('RGB', 'RGBA', 'P'):
                arr = np.asarray(im.convert('RGB'))
                if arr.ndim == 3:
                    # skip grayscale-looking images (depth visualisations)
                    if np.abs(arr[..., 0].astype(int) - arr[..., 1]).mean() < 0.5 and \
                            np.abs(arr[..., 1].astype(int) - arr[..., 2]).mean() < 0.5:
                        continue
                    out.append((d['label'], arr))
        return out


def looks_like_wrist(arr):
    """Wrist view has dark gripper fingers at the bottom corners."""
    a = arr.astype(int)
    v = a.max(-1)
    h, w = v.shape
    bl = v[int(h * 0.82):, : int(w * 0.2)]
    br = v[int(h * 0.82):, int(w * 0.8):]
    return float(((bl < 70).mean() + (br < 70).mean()) / 2)


def split_cameras(rep):
    """Return (front, wrist) RGB arrays (or None)."""
    imgs = rep.rgb_images()
    front = wrist = None
    for lab, arr in imgs:
        if 'depth' in lab:
            continue
        if 'front' in lab and front is None:
            front = arr
        elif 'wrist' in lab and wrist is None:
            wrist = arr
    rest = [arr for lab, arr in imgs if 'depth' not in lab and arr is not front and arr is not wrist]
    if front is None or wrist is None:
        cand = rest if (front is not None or wrist is not None) else [arr for lab, arr in imgs if 'depth' not in lab]
        scored = sorted(cand, key=looks_like_wrist)
        if front is None and wrist is None and len(scored) >= 2:
            # documented order is front, wrist; use heuristic only if clearly decisive
            a, b = cand[0], cand[1]
            if looks_like_wrist(a) > 0.5 and looks_like_wrist(b) < 0.1:
                front, wrist = b, a
            else:
                front, wrist = a, b
        elif front is None and scored:
            front = scored[0]
        elif wrist is None and scored:
            wrist = scored[-1]
        elif front is None and wrist is None and len(scored) == 1:
            front = scored[0]
    return front, wrist


# ---------------------------------------------------------------- robot
class Robot:
    def __init__(self, ctx, t0=None, wall_limit=4200.0):
        self.ctx = ctx
        self.t0 = t0 or time.time()
        self.wall_limit = wall_limit
        self.state = None
        self.ended = False
        self.complete = False
        self.steps = 0
        self.close_cmd = 1.0  # documented: +1 closes, -1 opens
        self.rot_conv = None  # 'aa' or 'euler'
        self.rot_sign = 1.0
        self.grip_cmd = -1.0  # last gripper command (open)
        self.yaw_cmd = 0.0  # commanded yaw estimate (used if orientation parse unknown)
        self.last_front = None
        self.last_wrist = None
        self.n_calls = 0

    def time_left(self):
        return self.wall_limit - (time.time() - self.t0)

    def _update(self, rep):
        s = rep.state()
        if s is not None and np.all(np.isfinite(s[:6])):
            self.state = s
        f, w = split_cameras(rep)
        if f is not None:
            self.last_front = f
        if w is not None:
            self.last_wrist = w
        if rep.ended():
            self.ended = True
        if rep.task_complete():
            self.complete = True
            self.ended = True

    def observe(self):
        res = self.ctx.call('robomme_observe')
        self.n_calls += 1
        rep = Reply(res)
        self._update(rep)
        return rep

    def step(self, rows):
        if self.ended:
            return None
        rows = [[float(max(-1.0, min(1.0, x))) if np.isfinite(x) else 0.0 for x in r] for r in rows]
        try:
            res = self.ctx.call('robomme_step', actions=rows)
        except Exception as e:
            log('step failed:', str(e)[:500])
            if 'ended' in str(e).lower() or 'no interactive episode' in str(e).lower():
                self.ended = True
                return None
            time.sleep(1.0)
            try:
                self.observe()
            except Exception as e2:
                log('observe failed too:', str(e2)[:300])
                self.ended = True
                return None
            if self.ended:
                return None
            res = self.ctx.call('robomme_step', actions=rows)
        self.n_calls += 1
        self.steps += len(rows)
        rep = Reply(res)
        before = self.state
        self._update(rep)
        if rep.state() is None:
            try:
                self.observe()
            except Exception as e:
                log('observe after step failed', e)
        return rep

    # ---- pose helpers
    @property
    def pos(self):
        return self.state[:3].copy()

    @property
    def fingers(self):
        f = self.state[6:8]
        if not np.all(np.isfinite(f)):
            return None
        return float(np.mean(np.abs(f)))

    def R_aa(self):
        return geom.rotvec_to_mat(self.state[3:6])

    def R_eu(self):
        return geom.euler_xyz_to_mat(self.state[3:6])

    def R(self):
        if self.rot_conv == 'euler':
            return self.R_eu()
        if self.rot_conv == 'aa':
            return self.R_aa()
        # unknown: pick the one that points down most
        a, e = self.R_aa(), self.R_eu()
        return a if a[2, 2] <= e[2, 2] else e

    def yaw(self):
        R = self.R()
        if R[2, 2] > -0.7:
            return self.yaw_cmd
        return geom.yaw_of(R)

    def rot_action(self, yaw_tgt, max_rad=0.25):
        """World-frame axis-angle correction toward gripper-down at yaw_tgt (in action units)."""
        R = self.R()
        if R[2, 2] > -0.7 or self.rot_conv is None:
            d = geom.wrap_pi(yaw_tgt - self.yaw()) if R[2, 2] <= -0.7 else 0.0
            d = max(-max_rad, min(max_rad, d))
            return np.array([0.0, 0.0, self.rot_sign * d / 0.5])
        Rt = geom.down_pose(yaw_tgt)
        # yaw target: choose equivalent within +-pi of the current yaw (gripper is symmetric under 180)
        err = geom.mat_to_rotvec(Rt @ R.T)
        n = np.linalg.norm(err)
        if n > max_rad:
            err = err / n * max_rad
        return self.rot_sign * err / 0.5

    def hold(self, n=1, grip=None):
        g = self.grip_cmd if grip is None else grip
        self.grip_cmd = g
        for _ in range(n):
            if self.ended:
                return
            ra = self.rot_action(self.yaw_cmd) * 0.5
            self.step([[0, 0, 0, ra[0], ra[1], ra[2], g]])

    def set_gripper(self, close, n=8):
        g = self.close_cmd if close else -self.close_cmd
        self.hold(n, grip=g)

    def move_to(self, target, yaw=None, vmax=0.02, tol=0.004, max_steps=120, grip=None, chunk=3,
                stall_steps=0, label=''):
        """Closed-loop Cartesian move. Returns (reached, info)."""
        target = np.asarray(target, float)
        if yaw is not None:
            self.yaw_cmd = yaw
        g = self.grip_cmd if grip is None else grip
        self.grip_cmd = g
        n = 0
        hist = []
        while n < max_steps and not self.ended:
            if self.time_left() < 0:
                log('wall time exhausted in move', label)
                return False, 'time'
            p = self.pos
            err = target - p
            dist = np.linalg.norm(err)
            yerr = abs(geom.wrap_pi(self.yaw_cmd - self.yaw()))
            if dist < tol and yerr < math.radians(2.0):
                return True, 'ok'
            hist.append(p[2])
            if stall_steps and len(hist) > stall_steps:
                if abs(hist[-1] - hist[-1 - stall_steps]) < 0.0015:
                    return False, 'stall'
            k = 1
            if dist > 3 * vmax and chunk > 1:
                k = chunk
            rows = []
            rem = err.copy()
            for i in range(k):
                d = np.linalg.norm(rem)
                stepv = rem if d <= vmax else rem / d * vmax
                if d < vmax * 1.2 and i == 0:
                    stepv = rem * 0.9 if d > tol else rem
                ra = self.rot_action(self.yaw_cmd) if i == 0 else np.zeros(3)
                rows.append([stepv[0] / 0.05, stepv[1] / 0.05, stepv[2] / 0.05, ra[0], ra[1], ra[2], g])
                rem = rem - stepv
                if np.linalg.norm(rem) < 1e-4:
                    break
            self.step(rows)
            n += len(rows)
        return False, 'max_steps'

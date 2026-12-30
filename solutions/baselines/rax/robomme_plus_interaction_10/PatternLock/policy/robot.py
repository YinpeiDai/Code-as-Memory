"""Thin MCP robot wrapper: observe/step, parse state and images."""
import base64, io, json, time
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

LOG_PATH = '/workspace/output/controller_log.txt'


def log(*a):
    msg = '[%.1f] ' % time.time() + ' '.join(str(x) for x in a)
    print(msg, flush=True)
    try:
        with open(LOG_PATH, 'a') as f:
            f.write(msg + '\n')
    except Exception:
        pass


def reply_json(r):
    for b in r.get('content', []):
        if b.get('type') == 'text':
            try:
                return json.loads(b['text'])
            except Exception:
                continue
    return {}


def reply_image(r, idx):
    c = r.get('content', [])
    if idx < len(c) and c[idx].get('type') == 'image':
        im = Image.open(io.BytesIO(base64.b64decode(c[idx]['data'])))
        return im
    return None


class Robot:
    def __init__(self, ctx):
        self.ctx = ctx
        self.js = {}
        self.state = None
        self.front = None
        self.ended = False
        self.steps = 0
        self.remaining = None
        self.rot0 = None
        self.front_depth = None

    def _absorb(self, r):
        js = reply_json(r)
        if js:
            self.js = js
        st = js.get('state')
        if st and len(st) >= 6:
            self.state = np.array(st, float)
            if self.rot0 is None:
                self.rot0 = Rotation.from_rotvec(self.state[3:6])
        if js.get('episode_ended'):
            self.ended = True
        lim = js.get('episode_limits') or {}
        if 'remaining_episode_steps' in lim:
            self.remaining = lim['remaining_episode_steps']
        # front rgb / depth: find attachment index
        idx, didx = None, None
        for a in js.get('attachments', []) or []:
            if a.get('kind') == 'rgb' and a.get('camera') == 'front':
                idx = a.get('content_index')
            if a.get('kind') == 'depth' and a.get('camera') == 'front':
                didx = a.get('content_index')
        if idx is None:
            idx = 1
        self.front_depth = None
        self.wrist, self.wrist_depth, self.wrist_cam = None, None, None
        widx = wdidx = None
        for a in js.get('attachments', []) or []:
            if a.get('kind') == 'rgb' and a.get('camera') == 'wrist':
                widx = a.get('content_index')
            if a.get('kind') == 'depth' and a.get('camera') == 'wrist':
                wdidx = a.get('content_index')
        try:
            from geom import Camera
            wp = (js.get('camera_poses') or {}).get('wrist')
            wk = (js.get('camera_intrinsics') or {}).get('wrist')
            if wp and wk:
                self.wrist_cam = Camera(wp, wk)
            if widx is not None:
                im = reply_image(r, widx)
                self.wrist = np.array(im.convert('RGB')) if im is not None else None
            if wdidx is not None:
                dm = reply_image(r, wdidx)
                mpu = ((js.get('depth') or {}).get('wrist') or {}).get('meters_per_unit', 0.001)
                self.wrist_depth = np.array(dm).astype(float) * mpu if dm is not None else None
        except Exception as e:
            log('wrist decode failed', repr(e))
        if didx is not None:
            try:
                dm = reply_image(r, didx)
                mpu = ((js.get('depth') or {}).get('front') or {}).get('meters_per_unit', 0.001)
                self.front_depth = np.array(dm).astype(float) * mpu if dm is not None else None
            except Exception as e:
                log('depth decode failed', repr(e))
        try:
            im = reply_image(r, idx)
            self.front = np.array(im.convert('RGB')) if im is not None else None
        except Exception as e:
            log('front decode failed', repr(e))
            self.front = None
        return js

    def observe(self):
        r = self.ctx.call('plus_observe')
        return self._absorb(r)

    def step(self, rows):
        if self.ended:
            return {}
        rows = [[float(max(-1.0, min(1.0, v))) for v in row] for row in rows]
        js = {}
        for i in range(0, len(rows), 100):
            chunk = rows[i:i + 100]
            if self.remaining is not None and self.remaining <= 0:
                self.ended = True
                break
            if self.remaining is not None:
                chunk = chunk[:max(1, self.remaining)]
            r = self.ctx.call('plus_step', actions=chunk)
            self.steps += len(chunk)
            js = self._absorb(r)
            if self.ended:
                break
        return js

    def pos(self):
        return self.state[:3].copy()

    def rot_correction(self, gain=0.5, cap=0.1):
        """World-frame axis-angle action to hold the initial orientation."""
        if self.rot0 is None or self.state is None:
            return [0.0, 0.0, 0.0]
        cur = Rotation.from_rotvec(self.state[3:6])
        err = (self.rot0 * cur.inv()).as_rotvec()
        a = np.clip(gain * err / 0.5, -cap, cap)
        return [float(x) for x in a]

    def move_to(self, target, speed=0.008, tol=0.002, max_rounds=8, grip=-1.0, fine_speed=0.003):
        """Straight-line move with closed-loop correction. Returns final error (m)."""
        target = np.asarray(target, float)
        err = None
        last = None
        for k in range(max_rounds):
            if self.ended:
                break
            p = self.pos()
            d = target - p
            err = float(np.linalg.norm(d))
            if err < tol:
                break
            sp = speed if k == 0 else min(speed, max(fine_speed, err / 2))
            n = max(1, int(np.ceil(err / sp)))
            step = d / n
            rows = []
            rc = self.rot_correction()
            for i in range(n):
                rows.append([step[0] / 0.05, step[1] / 0.05, step[2] / 0.05] + rc + [grip])
                rc = [0.0, 0.0, 0.0]
            self.step(rows)
            if last is not None and np.linalg.norm(self.pos() - last) < 1e-4:
                log('move_to: no progress', self.pos(), target)
                break
            last = self.pos()
        p = self.pos()
        return float(np.linalg.norm(target - p))

    def hold(self, n=3, grip=-1.0):
        self.step([[0, 0, 0] + self.rot_correction() + [grip]] + [[0, 0, 0, 0, 0, 0, grip]] * (n - 1))

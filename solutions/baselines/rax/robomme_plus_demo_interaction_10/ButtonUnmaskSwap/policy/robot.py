import base64
import io
import json
import math
import os
import time

import numpy as np
from PIL import Image

from geom import Cam, yaw_from_axisangle

OUT = '/workspace/output'


class Log:
    def __init__(self, path=OUT + '/controller_log.txt'):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.f = open(path, 'a')
        self.t0 = time.time()

    def __call__(self, *a):
        s = f'[{time.time() - self.t0:7.1f}] ' + ' '.join(str(x) for x in a)
        print(s, flush=True)
        try:
            self.f.write(s + '\n'); self.f.flush()
        except Exception:
            pass


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class Robot:
    def __init__(self, ctx, log):
        self.ctx, self.log = ctx, log
        self.meta = {}
        self.t = 0
        self.ended = False
        self.complete = False
        self.state = None
        self.front = self.wrist = self.fd = self.wd = None
        self.cams = {}
        self.instruction = ''
        self.on_obs = []
        self.nsaved = 0

    # ------------------------------------------------------------------ io
    def _parse(self, r):
        c = r.get('content', []) if isinstance(r, dict) else []
        meta = None
        imgs = []
        for b in c:
            if b.get('type') == 'text' and meta is None:
                try:
                    meta = json.loads(b['text'])
                except Exception:
                    pass
            elif b.get('type') == 'image':
                try:
                    imgs.append(np.array(Image.open(io.BytesIO(base64.b64decode(b['data'])))))
                except Exception as e:
                    imgs.append(None)
                    self.log('decode fail', e)
        if meta is None:
            self.log('no meta in reply'); return
        self.meta = meta
        if 'step_id' in meta:
            self.t = int(meta['step_id'])
        if meta.get('instruction'):
            self.instruction = meta['instruction']
        if meta.get('state') is not None:
            self.state = np.array(meta['state'], float)
        tr = meta.get('transition') or {}
        if meta.get('episode_ended') or tr.get('episode_ended'):
            self.ended = True
        if tr.get('task_complete') or meta.get('task_complete'):
            self.complete = True
        # images via attachments
        att = meta.get('attachments') or []
        got = {}
        for a in att:
            ci = a.get('content_index')
            if ci is None or ci - 1 >= len(imgs) or ci < 1:
                continue
            got[(a.get('camera'), a.get('kind'))] = imgs[ci - 1]
        if not got and len(imgs) >= 4:
            got = {('front', 'rgb'): imgs[0], ('wrist', 'rgb'): imgs[1], ('front', 'depth'): imgs[2], ('wrist', 'depth'): imgs[3]}
        self.front = got.get(('front', 'rgb'))
        self.wrist = got.get(('wrist', 'rgb'))
        self.fd = got.get(('front', 'depth'))
        self.wd = got.get(('wrist', 'depth'))
        cp = meta.get('camera_poses') or {}
        ki = meta.get('camera_intrinsics') or {}
        self.cams = {}
        for name in ('front', 'wrist'):
            try:
                self.cams[name] = Cam(ki[name]['matrix'], cp[name]['position_m'], cp[name]['quaternion_wxyz'])
            except Exception:
                pass
        for cb in self.on_obs:
            try:
                cb(self)
            except Exception as e:
                self.log('on_obs error', repr(e))

    def call(self, tool, **kw):
        return self.ctx.call(tool, **kw)

    def observe(self):
        self._parse(self.call('plus_observe'))

    def step(self, row):
        row = [float(max(-1.0, min(1.0, x))) for x in row]
        if self.ended:
            return
        try:
            r = self.call('plus_step', actions=[row])
        except RuntimeError as e:
            self.log('step error', str(e)[:300])
            if 'ended' in str(e):
                self.ended = True
            return
        self._parse(r)

    # ------------------------------------------------------------------ state
    @property
    def pos(self):
        return self.state[:3].copy()

    @property
    def yaw(self):
        return yaw_from_axisangle(self.state[3:6])

    @property
    def fingers(self):
        return float(self.state[6] + self.state[7])

    # ------------------------------------------------------------------ motion
    def row_toward(self, target, yaw_target=None, close=False, vmax=0.03, wmax=0.25, gain=1.0):
        d = (np.asarray(target, float) - self.pos) * gain
        n = np.linalg.norm(d)
        if n > vmax:
            d *= vmax / n
        dr = 0.0
        if yaw_target is not None:
            dr = max(-wmax, min(wmax, wrap(yaw_target - self.yaw)))
        return [d[0] / 0.05, d[1] / 0.05, d[2] / 0.05, 0.0, 0.0, dr / 0.5, 1.0 if close else -1.0]

    def move_to(self, target, yaw_target=None, close=False, tol=0.004, ytol=0.03, vmax=0.03, max_steps=150,
                target_fn=None, stop_fn=None):
        stall = 0
        last = self.pos
        for k in range(max_steps):
            if self.ended:
                return False
            if target_fn is not None:
                tg = target_fn()
                if tg is not None:
                    target, yaw_target = tg
            err = np.linalg.norm(np.asarray(target) - self.pos)
            yerr = abs(wrap(yaw_target - self.yaw)) if yaw_target is not None else 0.0
            if err < tol and yerr < ytol:
                return True
            if stop_fn is not None and stop_fn():
                return True
            self.step(self.row_toward(target, yaw_target, close, vmax=vmax))
            if np.linalg.norm(self.pos - last) < 0.0004:
                stall += 1
            else:
                stall = 0
            last = self.pos
            if stall >= 8 and k > 8:
                self.log(f'move_to stall at {self.pos.round(3).tolist()} target {np.round(target, 3).tolist()}')
                return False
        self.log(f'move_to timeout at {self.pos.round(3).tolist()} target {np.round(target, 3).tolist()}')
        return False

    def hold(self, n, close, yaw_target=None, target=None):
        tg = self.pos if target is None else np.asarray(target)
        for _ in range(n):
            if self.ended:
                return
            self.step(self.row_toward(tg, yaw_target, close, vmax=0.01))

    def save(self, tag):
        if self.nsaved >= 40:
            return
        try:
            Image.fromarray(np.hstack([self.front, self.wrist])).save(f'{OUT}/snap_{self.t:04d}_{tag}.png')
            self.nsaved += 1
        except Exception as e:
            self.log('save fail', e)

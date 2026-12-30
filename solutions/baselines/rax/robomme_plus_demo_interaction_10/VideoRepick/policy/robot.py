"""Closed-loop TCP motion over plus_step / plus_observe."""
import json, math, time
import numpy as np
import track as T

POS_SCALE = 0.05
ROT_SCALE = 0.5


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def rotvec_to_R(rv):
    rv = np.asarray(rv, float); th = np.linalg.norm(rv)
    if th < 1e-9:
        return np.eye(3)
    k = rv / th; Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * Kx + (1 - math.cos(th)) * Kx @ Kx


class EpisodeEnded(Exception):
    pass


def split_reply(result):
    """MCP content blocks -> (meta dict, images list in order)."""
    meta = {}; images = []
    blocks = result
    if isinstance(result, dict):
        blocks = result.get('content', [result])
    for b in blocks or []:
        t = b.get('type') if isinstance(b, dict) else getattr(b, 'type', None)
        if t == 'text':
            txt = b.get('text') if isinstance(b, dict) else b.text
            if not meta:
                try:
                    meta = json.loads(txt)
                except Exception:
                    meta = {'_text': txt}
        elif t == 'image':
            images.append(b)
    return meta, images


def decode_image(b):
    import base64, io
    from PIL import Image
    data = b.get('data') if isinstance(b, dict) else b.data
    im = Image.open(io.BytesIO(base64.b64decode(data)))
    return np.array(im)


class Robot:
    def __init__(self, ctx, log):
        self.ctx = ctx; self.log = log
        self.meta = {}; self.state = None; self.ended = False; self.complete = False
        self.grip = -1.0; self.steps = 0; self.remaining = None
        self.views = {}

    def _absorb(self, r):
        meta, images = split_reply(r)
        self.meta = meta
        if 'state' in meta:
            self.state = np.array(meta['state'], float)
        if meta.get('episode_ended'):
            self.ended = True
        for k in ('task_complete', 'success', 'is_success'):
            if meta.get(k) is True:
                self.complete = True
        tr = meta.get('transition') or {}
        if isinstance(tr, dict):
            if tr.get('task_complete') is True:
                self.complete = True
            if tr.get('episode_ended') is True:
                self.ended = True
        info = meta.get('info') or {}
        if isinstance(info, dict) and info.get('task_complete'):
            self.complete = True
        lim = meta.get('episode_limits') or {}
        if 'remaining_episode_steps' in lim:
            self.remaining = lim['remaining_episode_steps']
        self._images = images
        return meta

    def observe(self, views=True):
        r = self.ctx.call('plus_observe')
        meta = self._absorb(r)
        if views:
            self.decode_views()
        return meta

    def decode_views(self):
        """Decode front/wrist rgb+depth from the last reply into world point maps."""
        meta = self.meta; ims = self._images
        att = meta.get('attachments') or []
        out = {}
        for a in att:
            try:
                idx = a['content_index'] - 1
                arr = decode_image(ims[idx])
                out[(a['camera'], a['kind'])] = arr
            except Exception as e:
                self.log('decode error %r %r' % (a, e))
        views = {}
        poses = meta.get('camera_poses') or {}
        Ks = meta.get('camera_intrinsics') or {}
        for cam in ('front', 'wrist'):
            if (cam, 'depth') in out and (cam, 'rgb') in out and cam in poses:
                ext = T.ext_from_pose(poses[cam])
                K = np.array(Ks[cam]['matrix'], float) if cam in Ks else T.K_DEFAULT
                d = out[(cam, 'depth')].astype(np.float64)
                if d.ndim == 3:
                    d = d[..., 0]
                d = d * float((meta.get('depth') or {}).get(cam, {}).get('meters_per_unit', 0.001))
                rgb = out[(cam, 'rgb')][..., :3]
                views[cam] = {'P': T.backproject(d, ext, K), 'rgb': rgb, 'ext': ext, 'K': K, 'depth': d}
        self.views = views
        return views

    def pos(self):
        return self.state[:3].copy()

    def yaw(self):
        R = rotvec_to_R(self.state[3:6])
        return math.atan2(R[1, 0], R[0, 0])

    def fingers(self):
        return float(self.state[6] + self.state[7])

    def step(self, rows, views=False):
        if self.ended:
            raise EpisodeEnded()
        rows = [[float(np.clip(x, -1, 1)) for x in r] for r in rows]
        r = self.ctx.call('plus_step', actions=rows)
        self.steps += len(rows)
        self._absorb(r)
        if views:
            self.decode_views()
        if self.ended:
            self.log('episode ended after %d steps complete=%s' % (self.steps, self.complete))
            raise EpisodeEnded()

    def hold(self, n, grip=None, views=False):
        if grip is not None:
            self.grip = grip
        while n > 0:
            k = min(n, 50)
            self.step([[0, 0, 0, 0, 0, 0, self.grip]] * k, views=views and n <= 50)
            n -= k

    def move_to(self, target, yaw=None, speed=0.02, tol=0.003, yaw_tol=0.02, max_steps=150, chunk=8):
        target = np.asarray(target, float).copy()
        target[2] = max(target[2], 0.008)
        used = 0
        while used < max_steps:
            if self.state is None:
                self.observe(views=False)
            err = target - self.pos()
            dist = float(np.linalg.norm(err))
            yerr = 0.0 if yaw is None else wrap(yaw - self.yaw())
            if dist < tol and abs(yerr) < yaw_tol:
                return True
            n = max(1, int(math.ceil(dist / speed)), int(math.ceil(abs(yerr) / 0.15)))
            k = min(chunk, n)
            d = err / n; dy = yerr / n
            # proportional, slightly over-driven for the final approach
            row = [d[0] / POS_SCALE, d[1] / POS_SCALE, d[2] / POS_SCALE, 0.0, 0.0, dy / ROT_SCALE, self.grip]
            self.step([row] * k)
            used += k
        self.log('move_to %s not reached: at %s yaw %.3f' % (np.round(target, 3).tolist(),
                                                            np.round(self.pos(), 3).tolist(), self.yaw()))
        return False

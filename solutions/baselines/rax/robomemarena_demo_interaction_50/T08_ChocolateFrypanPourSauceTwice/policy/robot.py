import json, time, base64, io
import numpy as np
from scipy.spatial.transform import Rotation as R

class Robot:
    def __init__(self, ctx, log=print):
        self.ctx = ctx; self.log = log
        self.last = None; self.ended = False; self.remaining = None; self.ncalls = 0
        self.task_complete = False

    def _parse(self, res):
        meta = None; imgs = []
        for b in res.get('content', []):
            if b.get('type') == 'text' and meta is None:
                try:
                    meta = json.loads(b['text'])
                except Exception:
                    pass
            elif b.get('type') == 'image':
                imgs.append(b)
        if meta is None:
            raise RuntimeError('no metadata in reply')
        meta['_imgs'] = imgs
        self.last = meta
        tr = meta.get('transition') or {}
        if meta.get('episode_ended') or tr.get('episode_ended'):
            self.ended = True
        lim = meta.get('episode_limits') or {}
        if 'remaining_episode_steps' in lim:
            self.remaining = lim['remaining_episode_steps']
        if 'steps_remaining' in tr:
            self.remaining = tr['steps_remaining']
        for k in ('task_complete', 'success', 'done'):
            if meta.get(k) is True or tr.get(k) is True:
                self.task_complete = True
        for s in tr.get('steps', []):
            if s.get('task_complete') or s.get('success'):
                self.task_complete = True
        return meta

    def observe(self):
        self.ncalls += 1
        return self._parse(self.ctx.call('arena_observe'))

    def step(self, rows):
        rows = [[float(np.clip(v, -1, 1)) for v in r] for r in rows]
        self.ncalls += 1
        return self._parse(self.ctx.call('arena_step', actions=rows))

    @property
    def state(self):
        return np.array(self.last['state'], float)

    def pos(self):
        return self.state[:3]

    def rot(self):
        return R.from_rotvec(self.state[3:6])

    def fingers(self):
        s = self.state; return float(s[6] - s[7])

    def images(self):
        """returns dict camera->(rgb uint8 HxWx3, depth metres) and calibration"""
        from PIL import Image
        m = self.last; out = {}
        imgs = m['_imgs']
        for att in m.get('attachments', []):
            ci = att['content_index'] - 1  # content index counts text block at 0
            if ci < 0 or ci >= len(imgs):
                continue
            data = base64.b64decode(imgs[ci]['data'])
            arr = np.array(Image.open(io.BytesIO(data)))
            cam = att['camera']
            d = out.setdefault(cam, {})
            if att['kind'] == 'rgb':
                d['rgb'] = arr[..., :3]
            else:
                scale = m['depth'][cam].get('meters_per_unit', 0.001)
                d['depth'] = arr.astype(float) * scale
        for cam, d in out.items():
            d['K'] = np.array(m['camera_intrinsics'][cam]['matrix'])
            cp = m['camera_poses'][cam]
            d['pose'] = (cp['position_m'], cp['quaternion_wxyz'])
        return out

DOWN = R.from_euler('x', np.pi)   # gripper pointing down, yaw 0

def rot_err(target, cur):
    return (target * cur.inv()).as_rotvec()

def escape_singularity(rb, grip):
    """far-reach elbow singularity: pitching the wrist (+ry) retracts the arm."""
    rb.log(f'escape_singularity at {np.round(rb.pos(),3)}')
    rb.step([[0, 0, 0, 0, 0.6, 0, grip]] * 8)


def servo(rb, target_pos, target_rot=None, grip=-1.0, tol=0.004, rtol=0.03, max_steps=150,
          gain=10.0, rgain=2.0, chunk=4, vmax=1.0, settle=0, verbose=False, stall_escape=True):
    """closed-loop move to pose. returns True if within tolerance."""
    if target_rot is None:
        target_rot = DOWN
    target_pos = np.asarray(target_pos, float)
    n = 0; ok = False
    hist = []
    escapes = 0
    while n < max_steps and not rb.ended:
        e = target_pos - rb.pos(); er = rot_err(target_rot, rb.rot())
        en = float(np.linalg.norm(e))
        if en < tol and np.linalg.norm(er) < rtol:
            ok = True; break
        hist.append((n, en))
        # stall detection: no progress over the last ~16 steps while still far away
        old = [h for h in hist if h[0] <= n - 16]
        if stall_escape and old and en > 0.03 and old[-1][1] - en < 0.008 and escapes < 4:
            escape_singularity(rb, grip); escapes += 1; n += 8; hist = []
            continue
        a = np.clip(e * gain, -vmax, vmax)
        ar = np.clip(er * rgain, -1, 1)
        c = chunk if en > 0.02 or np.linalg.norm(er) > 0.15 else max(1, chunk // 2)
        rb.step([[*a, *ar, grip]] * c)
        n += c
        if verbose: rb.log(f'servo n={n} e={np.round(e,4)} er={np.round(er,3)}')
    for _ in range(settle):
        if rb.ended: break
        e = target_pos - rb.pos(); er = rot_err(target_rot, rb.rot())
        rb.step([[*np.clip(e * gain, -1, 1), *np.clip(er * rgain, -1, 1), grip]])
    return ok

def hold(rb, n, grip, target_rot=None, target_pos=None, chunk=5, gain=10.0, rgain=2.0):
    k = 0
    tp = rb.pos() if target_pos is None else np.asarray(target_pos)
    tr = rb.rot() if target_rot is None else target_rot
    while k < n and not rb.ended:
        e = tp - rb.pos(); er = rot_err(tr, rb.rot())
        c = min(chunk, n - k)
        rb.step([[*np.clip(e * gain, -1, 1), *np.clip(er * rgain, -1, 1), grip]] * c)
        k += c

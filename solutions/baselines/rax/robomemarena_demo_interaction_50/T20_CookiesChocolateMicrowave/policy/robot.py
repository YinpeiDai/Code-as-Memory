"""Robot wrapper: observe, step, closed-loop chunked servo."""
import base64, io, json, time
import numpy as np

G_POS = 0.012   # m per step per unit action (fitted on expert demos)
G_ROT = 0.10    # rad per step per unit action


def aa2mat(v):
    v = np.asarray(v, float); th = np.linalg.norm(v)
    if th < 1e-9:
        return np.eye(3)
    k = v / th; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def mat2aa(R):
    c = (np.trace(R) - 1) / 2; c = min(1.0, max(-1.0, c)); th = np.arccos(c)
    if th < 1e-7:
        return np.zeros(3)
    if th > np.pi - 1e-4:
        # near pi: axis from diagonal
        A = (R + np.eye(3)) / 2
        i = int(np.argmax(np.diag(A))); k = A[:, i] / np.sqrt(max(A[i, i], 1e-12))
        return k * th
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(th))
    return w * th


R_DOWN = aa2mat([np.pi, 0, 0])
R_SIDE = aa2mat([2.4184, -2.4184, -2.4184])  # gripper pointing +y (expert)


class EpisodeEnded(Exception):
    pass


class Bot:
    def __init__(self, ctx, log=print):
        self.ctx = ctx; self.log = log
        self.ended = False; self.steps = 0; self.remaining = None
        self.state = None; self.last_meta = None
        self.grip = -1.0
        self.t0 = time.time()

    # ---------- io ----------
    def _parse(self, reply):
        meta = None; imgs = []
        for b in reply.get('content', []):
            if b.get('type') == 'text' and meta is None:
                try:
                    meta = json.loads(b['text'])
                except Exception:
                    pass
            elif b.get('type') == 'image':
                imgs.append(b)
        return meta or {}, imgs

    def _update(self, meta):
        if 'state' in meta:
            self.state = np.array(meta['state'], float)
        tr = meta.get('transition') or {}
        if meta.get('episode_ended') or tr.get('episode_ended'):
            self.ended = True
        lim = meta.get('episode_limits') or {}
        if 'remaining_episode_steps' in lim:
            self.remaining = lim['remaining_episode_steps']
        elif 'steps_remaining' in tr:
            self.remaining = tr['steps_remaining']
        self.last_meta = meta

    def observe(self, decode=False):
        r = self.ctx.call('arena_observe')
        meta, imgs = self._parse(r)
        self._update(meta)
        if not decode:
            return meta
        return meta, self.decode(meta, imgs)

    def decode(self, meta, imgs):
        from PIL import Image
        out = {}
        for att in meta.get('attachments', []):
            ci = att['content_index'] - 1  # content index counts the text block at 0
            if ci < 0 or ci >= len(imgs):
                continue
            im = Image.open(io.BytesIO(base64.b64decode(imgs[ci]['data'])))
            arr = np.array(im)
            if att['kind'] == 'depth':
                arr = arr.astype(np.float64) * meta['depth'][att['camera']].get('meters_per_unit', 0.001)
            out[(att['camera'], att['kind'])] = arr
        return out

    def step(self, rows):
        if self.ended:
            raise EpisodeEnded()
        rows = [[float(np.clip(v, -1, 1)) for v in r] for r in rows]
        if self.remaining is not None and self.remaining <= 0:
            self.ended = True
            raise EpisodeEnded()
        if self.remaining is not None:
            rows = rows[:max(1, self.remaining)]
        r = self.ctx.call('arena_step', actions=rows)
        meta, _ = self._parse(r)
        self._update(meta)
        self.steps += len(rows)
        if self.ended:
            raise EpisodeEnded()
        return meta

    # ---------- state ----------
    @property
    def pos(self):
        return self.state[:3].copy()

    @property
    def R(self):
        return aa2mat(self.state[3:6])

    @property
    def finger_gap(self):
        return float(self.state[6] - self.state[7])

    # ---------- motion ----------
    def hold(self, n, grip=None):
        if grip is not None:
            self.grip = grip
        self.step([[0, 0, 0, 0, 0, 0, self.grip]] * n)

    def gripper(self, close, n=18):
        self.grip = 1.0 if close else -1.0
        self.hold(n)

    def servo(self, target, Rt=None, tol=0.004, rtol=0.05, max_steps=200, chunk=8, rate=0.3,
              vmax=1.0, rmax=0.5, label=''):
        """Chunked closed-loop move. Inside a chunk, rows follow a predicted exponential approach
        (model: pos += G_POS * a per step); re-measured after each chunk."""
        target = np.asarray(target, float)
        used = 0
        while True:
            ep = target - self.pos
            er = mat2aa(Rt @ self.R.T) if Rt is not None else np.zeros(3)
            if np.linalg.norm(ep) < tol and np.linalg.norm(er) < rtol:
                break
            if used >= max_steps:
                self.log(f'[servo {label}] max_steps reached err_p={np.linalg.norm(ep):.4f} err_r={np.linalg.norm(er):.3f}')
                break
            rows = []; pe = ep.copy(); pr = er.copy()
            for _ in range(min(chunk, max_steps - used)):
                ap = np.clip(rate * pe / G_POS, -vmax, vmax)
                ar = np.clip(rate * pr / G_ROT, -rmax, rmax)
                rows.append([*ap, *ar, self.grip])
                pe = pe - G_POS * ap; pr = pr - G_ROT * ar
                if np.linalg.norm(pe) < 0.4 * tol and np.linalg.norm(pr) < 0.4 * rtol:
                    break
            self.step(rows)
            used += len(rows)
        return float(np.linalg.norm(target - self.pos)), used

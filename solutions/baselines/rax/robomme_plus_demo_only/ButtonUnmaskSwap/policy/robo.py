"""Robot I/O over MCP (plus_observe / plus_step): generic reply parsing and motion helpers.

The live reply format was never observed (zero simulator attempts in this setting), so
parsing is generic, self-checking and logs what it inferred."""
import base64
import io
import json
import math
import os
import time

import numpy as np
from PIL import Image

import geom

INIT_POS = np.array([-0.0605, 0.0, 0.5211])
DOWN_R = geom.rpy_to_R(math.pi, 0.0, 0.0)
POS_SCALE = 0.05
ROT_SCALE = 0.5


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _walk(obj, path=()):
    yield path, obj
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _walk(v, path + (str(k),))
    elif isinstance(obj, list):
        if len(obj) > 64 and all(isinstance(x, (int, float)) for x in obj[:64]):
            return
        for i, v in enumerate(obj):
            yield from _walk(v, path + (i,))


def _num_list(v):
    if isinstance(v, list) and v and len(v) <= 64 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
        return [float(x) for x in v]
    return None


def _get(obj, path):
    for p in path:
        obj = obj[p]
    return obj


def _decode_blob(data):
    """bytes -> np.ndarray (image or array) or None."""
    try:
        if data[:6] == b'\x93NUMPY':
            return np.load(io.BytesIO(data), allow_pickle=False)
        if data[:4] == b'\x89PNG' or data[:2] == b'\xff\xd8' or data[:4] in (b'II*\x00', b'MM\x00*'):
            im = Image.open(io.BytesIO(data))
            im.load()
            if im.mode in ('RGB', 'RGBA', 'P', 'LA'):
                return np.asarray(im.convert('RGB'))
            return np.asarray(im)
        if data[:2] == b'PK':
            z = np.load(io.BytesIO(data), allow_pickle=False)
            k = list(z.keys())
            return z[k[0]] if k else None
    except Exception:
        return None
    n = len(data)
    if n == 256 * 256 * 4:
        return np.frombuffer(data, np.float32).reshape(256, 256)
    if n == 256 * 256 * 2:
        return np.frombuffer(data, np.uint16).reshape(256, 256)
    return None


class Logger:
    def __init__(self, path='/workspace/output/controller_log.txt'):
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            self.f = open(path, 'a')
        except Exception:
            self.f = None
        self.t0 = time.time()

    def __call__(self, *a):
        s = f'[{time.time() - self.t0:7.1f}s] ' + ' '.join(str(x) for x in a)
        print(s, flush=True)
        if self.f:
            try:
                self.f.write(s + '\n')
                self.f.flush()
            except Exception:
                pass


class Obs:
    """One parsed observation."""
    def __init__(self):
        self.front = self.wrist = None          # uint8 HxWx3
        self.front_depth = self.wrist_depth = None   # float metres
        self.front_E = self.wrist_E = None
        self.front_K = self.wrist_K = None
        self.pos = None
        self.R = None
        self.fingers = None
        self.step_id = None


class Robot:
    def __init__(self, ctx, log):
        self.ctx = ctx
        self.log = log
        self.t = 0
        self.n_calls = 0
        self.meta = {}
        self.obs = Obs()
        self.ended = False
        self.success = False
        self.instruction = None
        self.limits = None
        self.state_src = None      # dict describing where state lives
        self.x_offset = np.zeros(3)
        self.depth_scale = None
        self.depth_order = None    # (front_idx, wrist_idx) among depth arrays
        self.rgb_order = None
        self.call_time = []
        self.logged_meta = 0
        self.pos = INIT_POS.copy()
        self.R = DOWN_R.copy()
        self.fingers = np.array([0.04, 0.04])
        self.state_ok = False
        self.calib_from_reply = False

    # ------------------------------------------------------------- calls
    def call(self, tool, **kw):
        self.n_calls += 1
        t0 = time.time()
        r = self.ctx.call(tool, **kw)
        self.call_time.append(time.time() - t0)
        return r

    # ------------------------------------------------------------- parsing
    def _collect(self, reply):
        content = reply.get('content', []) if isinstance(reply, dict) else []
        meta = None
        arrays = []          # (name, array)
        for i, b in enumerate(content):
            if not isinstance(b, dict):
                continue
            typ = b.get('type')
            if typ == 'text':
                txt = b.get('text', '')
                if meta is None:
                    try:
                        meta = json.loads(txt)
                        continue
                    except Exception:
                        meta = None
            elif typ == 'image':
                try:
                    a = _decode_blob(base64.b64decode(b.get('data', '')))
                    if a is not None:
                        name = str(b.get('name') or b.get('annotations') or b.get('_meta') or '')
                        arrays.append((f'image#{i}:{name}', a))
                except Exception as e:
                    self.log('image decode failed', repr(e))
            elif typ == 'resource':
                res = b.get('resource', {}) or {}
                blob = res.get('blob')
                if blob:
                    try:
                        a = _decode_blob(base64.b64decode(blob))
                        if a is not None:
                            arrays.append((f'resource#{i}:{res.get("uri", "")}', a))
                    except Exception:
                        pass
        if meta is None and isinstance(reply, dict) and isinstance(reply.get('structuredContent'), dict):
            meta = reply['structuredContent']
        if not isinstance(meta, dict):
            meta = {'_value': meta}
        # arrays embedded in JSON (base64 strings or nested lists)
        for path, v in _walk(meta):
            pstr = '/'.join(map(str, path)).lower()
            if isinstance(v, str) and len(v) > 2000:
                try:
                    a = _decode_blob(base64.b64decode(v))
                    if a is not None:
                        arrays.append((pstr, a))
                except Exception:
                    pass
            elif isinstance(v, list) and len(v) == 256 and isinstance(v[0], list) and len(v[0]) == 256:
                try:
                    arrays.append((pstr, np.asarray(v)))
                except Exception:
                    pass
        return meta, arrays

    def parse(self, reply, first=False):
        meta, arrays = self._collect(reply)
        self.meta = meta
        if self.logged_meta < 2:
            self.logged_meta += 1
            try:
                txt = json.dumps(meta, default=str)
            except Exception:
                txt = str(meta)
            self.log(f'reply meta ({len(txt)} chars): {txt[:3000]}')
            self.log('reply arrays:', [(n[:60], a.shape, str(a.dtype)) for n, a in arrays])
        ob = Obs()
        rgbs = [(n, a) for n, a in arrays if a.ndim == 3 and a.shape[2] in (3, 4) and a.dtype == np.uint8]
        deps = [(n, a) for n, a in arrays if (a.ndim == 2 or (a.ndim == 3 and a.shape[2] == 1)) and a.size >= 4096]
        self._assign_rgb(ob, rgbs)
        self._assign_depth(ob, deps)
        self._parse_calib(ob)
        self._parse_state(ob, first)
        self._parse_flags()
        if ob.front is None and self.obs is not None:
            pass
        self.obs = ob
        return ob

    def _assign_rgb(self, ob, rgbs):
        if not rgbs:
            return
        named = {}
        for n, a in rgbs:
            ln = n.lower()
            if 'front' in ln or 'third' in ln or 'base' in ln:
                named.setdefault('front', a[..., :3])
            elif 'wrist' in ln or 'hand' in ln:
                named.setdefault('wrist', a[..., :3])
        if 'front' in named and 'wrist' in named:
            ob.front, ob.wrist = named['front'], named['wrist']
            return
        ims = [a[..., :3] for n, a in rgbs]
        if len(ims) == 1:
            ob.front = ims[0]
            return

        def finger_score(im):
            sub = im[190:250, 55:100].astype(int)
            return float(((sub.max(-1) < 80)).mean())
        sc = [finger_score(im) for im in ims[:2]]
        wi = int(np.argmax(sc))
        fi = 1 - wi
        if self.rgb_order is None:
            self.rgb_order = (fi, wi)
            self.log(f'rgb order: front=#{fi} wrist=#{wi} finger scores {np.round(sc, 2).tolist()}')
        ob.front, ob.wrist = ims[fi], ims[wi]

    def _assign_depth(self, ob, deps):
        if not deps:
            return
        arrs = []
        for n, a in deps:
            a = np.asarray(a)
            if a.ndim == 3:
                a = a[..., 0]
            if a.shape != (256, 256):
                continue
            arrs.append((n.lower(), a.astype(np.float64)))
        if not arrs:
            return
        fi = wi = None
        for k, (n, a) in enumerate(arrs):
            if 'front' in n and fi is None:
                fi = k
            elif 'wrist' in n and wi is None:
                wi = k
        if fi is None or (wi is None and len(arrs) > 1):
            if self.depth_order is not None:
                fi, wi = self.depth_order
            else:
                fi, wi = 0, (1 if len(arrs) > 1 else None)
        fi = min(fi, len(arrs) - 1)
        fd = arrs[fi][1]
        wd = arrs[wi][1] if (wi is not None and wi < len(arrs)) else None
        if self.depth_scale is None:
            self.depth_scale, swap = self._calibrate_depth(fd, wd)
            if swap:
                fd, wd = wd, fd
                fi, wi = wi, fi
            self.depth_order = (fi, wi)
            self.log(f'depth: arrays={len(arrs)} front=#{fi} wrist=#{wi} scale={self.depth_scale}')
        elif self.depth_order is not None and self.depth_order != (fi, wi) and not any('front' in n for n, _ in arrs):
            fi, wi = self.depth_order
            fd = arrs[fi][1]
            wd = arrs[wi][1] if wi is not None and wi < len(arrs) else None
        if self.depth_scale:
            ob.front_depth = fd * self.depth_scale
            ob.wrist_depth = wd * self.depth_scale if wd is not None else None

    def _calibrate_depth(self, fd, wd):
        """Find metres-per-unit by matching the table plane in the bottom rows of the front view."""
        E = geom.FRONT_E
        R, t = E[:, :3], E[:, 3]
        C = -R.T @ t

        def expected(rows):
            vv, uu = np.mgrid[rows[0]:rows[1], 40:216]
            rays = np.stack([(uu - 128) / 128.0, (vv - 128) / 128.0, np.ones_like(uu, float)], -1)
            w = rays @ R
            s = (0.0 - C[2]) / w[..., 2]
            return s           # depth along camera z (rays have unit z)

        exp = expected((215, 256))

        def scale_of(d):
            sub = d[215:256, 40:216]
            ok = np.isfinite(sub) & (sub > 0)
            if ok.sum() < 100:
                return None, 1e9
            r = np.median(exp[ok] / sub[ok])
            resid = np.median(np.abs(sub[ok] * r - exp[ok]))
            return float(r), float(resid)

        s1, r1 = scale_of(fd)
        if wd is not None:
            s2, r2 = scale_of(wd)
            if r2 < r1 * 0.5:
                self.log(f'depth arrays appear swapped (resid {r1:.4f} vs {r2:.4f})')
                return self._snap(s2), True
        return self._snap(s1), False

    @staticmethod
    def _snap(s):
        if s is None:
            return None
        for c in (1.0, 0.001, 0.0001, 1 / 65535.0):
            if abs(s / c - 1) < 0.08:
                return c
        return s

    def _parse_calib(self, ob):
        """Extrinsics/intrinsics from the reply if present (accept world->cam or cam->world)."""
        for path, v in _walk(self.meta):
            if not isinstance(v, list) or len(v) not in (3, 4):
                continue
            try:
                M = np.asarray(v, float)
            except Exception:
                continue
            if M.ndim != 2:
                continue
            pstr = '/'.join(map(str, path)).lower()
            cam = 'front' if ('front' in pstr or 'base' in pstr) else ('wrist' if ('wrist' in pstr or 'hand' in pstr) else None)
            if cam is None:
                continue
            if M.shape in ((3, 4), (4, 4)) and ('extr' in pstr or 'pose' in pstr or 'world' in pstr or 'cam2' in pstr or '2cam' in pstr):
                E = M[:3, :4]
                setattr(ob, f'{cam}_E_raw', E)
            elif M.shape == (3, 3) and ('intr' in pstr or pstr.endswith('/k') or 'k_matrix' in pstr):
                setattr(ob, f'{cam}_K', M)
        # resolve convention with the known front extrinsic
        fr = getattr(ob, 'front_E_raw', None)
        conv = getattr(self, 'E_conv', None)
        if fr is not None and conv is None:
            inv = self._invert(fr)
            if np.abs(fr - geom.FRONT_E).max() < 0.02:
                conv = 'w2c'
            elif np.abs(inv - geom.FRONT_E).max() < 0.02:
                conv = 'c2w'
            else:
                conv = 'unknown'
                self.log('WARNING front extrinsic in reply does not match the demos:', np.round(fr, 3).tolist())
            self.E_conv = conv
            self.log('extrinsic convention:', conv)
        conv = getattr(self, 'E_conv', None)
        wr = getattr(ob, 'wrist_E_raw', None)
        if wr is not None and conv in ('w2c', 'c2w'):
            ob.wrist_E = wr if conv == 'w2c' else self._invert(wr)
        ob.front_E = geom.FRONT_E

    @staticmethod
    def _invert(E):
        R, t = E[:, :3], E[:, 3]
        return np.hstack([R.T, (-R.T @ t)[:, None]])

    def _find_state(self):
        """Locate position / axis-angle / fingers using the known initial pose."""
        best = None
        for path, v in _walk(self.meta):
            L = _num_list(v)
            if not L or len(L) < 3:
                continue
            pstr = '/'.join(map(str, path)).lower()
            if any(s in pstr for s in ('joint', 'qpos', 'qvel', 'intr', 'extr', 'action', 'limit', 'bound', 'workspace')):
                continue
            for i in range(0, len(L) - 2):
                p = np.array(L[i:i + 3])
                dx = p[0] - INIT_POS[0]
                if abs(p[1]) < 0.02 and abs(p[2] - INIT_POS[2]) < 0.03 and -0.2 < dx < 0.8:
                    score = abs(dx) + 0.01 * i
                    if any(s in pstr for s in ('eef', 'tcp', 'ee', 'pos', 'state', 'proprio')):
                        score -= 0.05
                    if best is None or score < best[0]:
                        best = (score, path, i, L)
        if best is None:
            return None
        _, path, i, L = best
        src = {'pos': (path, i)}
        rest = L[i + 3:]
        if len(rest) >= 3 and abs(np.linalg.norm(rest[:3]) - math.pi) < 0.1:
            src['aa'] = (path, i + 3)
            if len(rest) >= 5 and all(-0.001 <= x <= 0.06 for x in rest[3:5]):
                src['fing'] = (path, i + 6)
            elif len(rest) >= 4 and -0.001 <= rest[3] <= 0.09:
                src['fing1'] = (path, i + 6)
        elif len(rest) >= 4 and abs(sum(q * q for q in rest[:4]) - 1) < 0.02:
            src['quat'] = (path, i + 3)
        if 'aa' not in src and 'quat' not in src:
            # search other vectors for an axis-angle of norm ~pi
            for p2, v in _walk(self.meta):
                L2 = _num_list(v)
                if L2 and len(L2) >= 3 and abs(np.linalg.norm(L2[:3]) - math.pi) < 0.1 and abs(abs(L2[0]) - math.pi) < 0.1:
                    ps = '/'.join(map(str, p2)).lower()
                    if any(s in ps for s in ('joint', 'action')):
                        continue
                    src['aa'] = (p2, 0)
                    break
        if 'fing' not in src and 'fing1' not in src:
            for p2, v in _walk(self.meta):
                L2 = _num_list(v)
                ps = '/'.join(map(str, p2)).lower()
                if L2 and len(L2) == 2 and all(0.0 <= x <= 0.06 for x in L2) and ('grip' in ps or 'finger' in ps):
                    src['fing'] = (p2, 0)
                    break
        self.x_offset = np.array([L[i] - INIT_POS[0], 0.0, 0.0])
        if abs(self.x_offset[0]) < 0.01:
            self.x_offset[:] = 0
        return src

    def _parse_state(self, ob, first):
        if self.state_src is None:
            if not first:
                self.state_ok = False
                return
            self.state_src = self._find_state()
            self.log('state source:', self.state_src, 'x_offset', self.x_offset.tolist())
            if self.state_src is None:
                self.log('WARNING: no state found; dead reckoning')
                return
        src = self.state_src
        try:
            path, i = src['pos']
            L = _num_list(_get(self.meta, path))
            self.pos = np.array(L[i:i + 3]) - self.x_offset
            if 'aa' in src:
                p2, j = src['aa']
                L2 = _num_list(_get(self.meta, p2))
                self.R = geom.axang_to_R(L2[j:j + 3])
            elif 'quat' in src:
                p2, j = src['quat']
                L2 = _num_list(_get(self.meta, p2))
                w, x, y, z = L2[j:j + 4]
                if abs(abs(w) - 1) > 0.2 and abs(abs(L2[j + 3])) > 0.5 and first:
                    pass
                self.R = self._quat_R(w, x, y, z)
            if 'fing' in src:
                p3, k = src['fing']
                L3 = _num_list(_get(self.meta, p3))
                self.fingers = np.array(L3[k:k + 2])
            elif 'fing1' in src:
                p3, k = src['fing1']
                L3 = _num_list(_get(self.meta, p3))
                self.fingers = np.array([L3[k], L3[k]])
            self.state_ok = True
        except Exception as e:
            self.state_ok = False
            self.log('state parse failed', repr(e))
        ob.pos, ob.R, ob.fingers = self.pos.copy(), self.R.copy(), self.fingers.copy()

    @staticmethod
    def _quat_R(w, x, y, z):
        return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])

    def _parse_flags(self):
        for path, v in _walk(self.meta):
            if not path or not isinstance(path[-1], str):
                continue
            k = path[-1].lower()
            if isinstance(v, bool):
                if k in ('episode_ended', 'ended', 'terminated', 'truncated') and v:
                    self.ended = True
                if k in ('task_complete', 'success', 'task_success') and v:
                    self.success = True
            if k in ('instruction', 'goal', 'task_goal', 'language_instruction') and isinstance(v, str) and 'cube' in v:
                self.instruction = v
            if k in ('episode_limits', 'limits') and isinstance(v, dict):
                self.limits = v
            if k == 'step_id' and isinstance(v, int):
                self.obs_step_id = v

    # ------------------------------------------------------------- API
    def observe(self, first=False):
        r = self.call('plus_observe')
        ob = self.parse(r, first=first)
        if first and self.instruction is None:
            for path, v in _walk(self.meta):
                if isinstance(v, str) and 'cube' in v and 'button' in v:
                    self.instruction = v
        return ob

    def wrist_extrinsic(self, ob=None):
        ob = ob or self.obs
        if ob is not None and ob.wrist_E is not None:
            return ob.wrist_E
        return geom.wrist_E(self.pos, self.R)

    def yaw(self):
        return geom.yaw_of_R(self.R)

    def step_row(self, row):
        """Execute one action row; parse the returned observation (re-observe if it lacks images)."""
        row = [float(max(-1.0, min(1.0, x))) for x in row]
        prev_pos = self.pos.copy()
        r = self.call('plus_step', actions=[row])
        self.t += 1
        ob = self.parse(r)
        if ob.front is None or (self.state_src is not None and not self.state_ok):
            try:
                ob = self.observe()
            except Exception as e:
                self.log('observe after step failed', repr(e))
        if self.state_src is None:
            self.pos = prev_pos + np.array(row[:3]) * POS_SCALE
            self.obs.pos = self.pos.copy()
            self.obs.R = self.R.copy()
        return self.obs

    def row_toward(self, target_pos, target_yaw, grip, vmax=0.015, wmax=0.12):
        """One action row moving toward a pose (gripper pointing down, yaw target)."""
        d = np.asarray(target_pos, float) - self.pos
        n = np.linalg.norm(d)
        if n > vmax:
            d *= vmax / n
        if target_yaw is None:
            target_yaw = self.yaw()
        Rd = geom.rpy_to_R(math.pi, 0.0, target_yaw)
        dR = Rd @ self.R.T
        w = geom.R_to_axang(dR)
        nw = np.linalg.norm(w)
        if nw > wmax:
            w *= wmax / nw
        if self.state_src is None:
            w = np.zeros(3)
        return [d[0] / POS_SCALE, d[1] / POS_SCALE, d[2] / POS_SCALE,
                w[0] / ROT_SCALE, w[1] / ROT_SCALE, w[2] / ROT_SCALE, float(grip)]

    def finger_width(self):
        return float(np.mean(self.fingers)) if self.fingers is not None else None

    def save(self, tag, n_max=40):
        try:
            k = getattr(self, '_saved', 0)
            if k >= n_max:
                return
            self._saved = k + 1
            os.makedirs('/workspace/output/frames', exist_ok=True)
            ob = self.obs
            if ob.front is not None:
                Image.fromarray(np.ascontiguousarray(ob.front)).save(f'/workspace/output/frames/{self.t:04d}_{tag}_front.png')
            if ob.wrist is not None:
                Image.fromarray(np.ascontiguousarray(ob.wrist)).save(f'/workspace/output/frames/{self.t:04d}_{tag}_wrist.png')
        except Exception:
            pass

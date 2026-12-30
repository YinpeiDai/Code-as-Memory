"""InsertPeg controller: watch the conditioning video, re-grasp the same end of the same peg,
insert it into the same side of the box.  Entry point: main(ctx)."""
import glob
import json
import math
import os
import sys
import time
import traceback

import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import perception as P   # noqa: E402
import obsparse as O     # noqa: E402
import holevision as HV  # noqa: E402

OUT = '/workspace/output'
LOG = None
T0 = time.time()

POS_SCALE = 0.05
ROT_SCALE = 0.5
Z_TRAVEL = 0.20
PRE_DIST = 0.20          # pre-insert tcp distance from box centre along hole axis
INSERT_END = 0.062       # deepest tcp along-distance we push to (gripper meets face ~0.063)
TIME_BUDGET = 3600.0     # seconds (episode wall limit 4500 incl. startup)


def log(*a):
    global LOG
    s = '[%7.1f] ' % (time.time() - T0) + ' '.join(str(x) for x in a)
    try:
        print(s, flush=True)
    except Exception:
        pass
    try:
        if LOG is None:
            os.makedirs(OUT, exist_ok=True)
            LOG = open(os.path.join(OUT, 'controller_log.txt'), 'a')
        LOG.write(s + '\n'); LOG.flush()
    except Exception:
        pass


def save_img(name, arr):
    try:
        os.makedirs(os.path.join(OUT, 'img'), exist_ok=True)
        if arr.ndim == 3:
            cv2.imwrite(os.path.join(OUT, 'img', name), arr[:, :, ::-1])
        else:
            cv2.imwrite(os.path.join(OUT, 'img', name), arr)
    except Exception:
        pass


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


# ---------------------------------------------------------------- image classification

def is_rgb(a):
    return a is not None and a.ndim == 3 and a.shape[2] == 3 and a.dtype == np.uint8 and a.shape[0] >= 64


def is_depth(a):
    if a is None:
        return False
    if a.ndim == 3 and a.shape[2] == 1:
        a = a[..., 0]
    return a.ndim == 2 and a.shape[0] >= 64 and a.dtype != np.bool_


def wrist_score(rgb):
    """Fraction of grey (gripper) pixels in the bottom corners: high for wrist view."""
    h, w = rgb.shape[:2]
    reg = np.concatenate([rgb[int(h * 0.80):, :int(w * 0.27)].reshape(-1, 3),
                          rgb[int(h * 0.80):, int(w * 0.73):].reshape(-1, 3)])
    hsv = cv2.cvtColor(reg.reshape(-1, 1, 3), cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(int)
    return float(((hsv[:, 1] < 45)).mean())


def to_depth_m(a):
    if a.ndim == 3:
        a = a[..., 0]
    a = a.astype(np.float64)
    fin = a[np.isfinite(a) & (a > 0)]
    if fin.size == 0:
        return None
    if np.median(fin) > 20:   # millimetres
        a = a / 1000.0
    a[~np.isfinite(a)] = 0
    return a


def table_fraction(depth_m, K, ext):
    try:
        pw = P.backproject(depth_m, K, ext)
        z = pw[150:, :, 2]
        z = z[np.isfinite(z)]
        if z.size < 100:
            return 0.0
        return float((np.abs(z) < 0.006).mean())
    except Exception:
        return 0.0


# ---------------------------------------------------------------- robot wrapper

def Rz(a):
    c, s_ = math.cos(a), math.sin(a)
    return np.array([[c, -s_, 0.], [s_, c, 0.], [0., 0., 1.]])


RX_PI = np.array([[1., 0, 0], [0, -1, 0], [0, 0, -1]])


class Robot:
    def __init__(self, ctx):
        self.ctx = ctx
        self.loc = O.StateLocator()
        self.pos = O.REST_POS.copy()       # best estimate (measured or dead-reckoned)
        self.yaw = 0.0                     # unwrapped yaw estimate
        self.R = RX_PI.copy()
        self.R_measured = False
        self.measured = False
        self.ended = False
        self.success = False
        self.steps = 0
        self.g_open, self.g_close = -1.0, 1.0
        self.grip = self.g_open
        self.fingers = None
        self.last_reply = None
        self.last_metas = []
        self.step_limit = None
        self.steps_left_reported = None
        self.errors = 0
        self.cmd_yaw_total = 0.0
        self.rot_resolved = False

    # -- observation
    def observe(self):
        r = self.ctx.call('plus_observe')
        self.last_reply = r
        metas = O.meta_of(r)
        self.last_metas = metas
        self._update_state(metas)
        return r, metas

    def _parse_limits(self, metas):
        try:
            lim = O.find_key(metas, ['episode_limits'])
            if isinstance(lim, dict):
                for k, v in lim.items():
                    kl = str(k).lower()
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        if 'remaining' in kl or 'left' in kl:
                            if 'step' in kl or kl in ('remaining',):
                                self.steps_left_reported = (int(v), self.steps)
                        elif ('max' in kl or 'limit' in kl) and 'step' in kl:
                            self.step_limit = int(v)
            for key in ('remaining_steps', 'steps_remaining', 'remaining_native_steps'):
                v = O.find_key(metas, [key])
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    self.steps_left_reported = (int(v), self.steps)
        except Exception:
            pass

    def steps_left(self):
        if self.steps_left_reported is not None:
            v, at = self.steps_left_reported
            return v - (self.steps - at)
        if self.step_limit is not None:
            return self.step_limit - self.steps
        return None

    def _update_state(self, metas):
        self._parse_limits(metas)
        pos, yaw, R = self.loc.read(metas)
        # resolve euler / axis-angle ambiguity once the wrist has turned enough
        if (not self.rot_resolved) and getattr(self.loc, 'rot_alt', None) is not None and abs(self.cmd_yaw_total) > 0.25:
            try:
                _, yaw_alt, R_alt = self.loc.read(metas, kind_override=self.loc.rot_alt[3])
                if yaw is not None and yaw_alt is not None:
                    e1 = abs(wrap(yaw - self.yaw)); e2 = abs(wrap(yaw_alt - self.yaw))
                    e1 += 0.0 if R is None else 2 * max(0.0, R[2, 2] + 0.9)
                    e2 += 0.0 if R_alt is None else 2 * max(0.0, R_alt[2, 2] + 0.9)
                    log('rotation format check: primary %s err %.3f, alt %s err %.3f (dead-reckoned yaw %.3f)' % (
                        self.loc.rot[3], e1, self.loc.rot_alt[3], e2, self.yaw))
                    if e2 + 0.1 < e1:
                        mi2, p2, o2, _ = self.loc.rot
                        self.loc.rot = (mi2, p2, o2, self.loc.rot_alt[3])
                        yaw, R = yaw_alt, R_alt
                        log('switched rotation format to', self.loc.rot[3])
                self.rot_resolved = True
            except Exception as ex:
                log('rot check error', repr(ex)[:200])
        if pos is not None and np.all(np.isfinite(pos)) and np.linalg.norm(pos - self.pos) < 0.5:
            self.pos = pos
            self.measured = True
        else:
            self.measured = False
        if yaw is not None and math.isfinite(yaw):
            # unwrap relative to the running estimate
            self.yaw = yaw + 2 * math.pi * round((self.yaw - yaw) / (2 * math.pi))
            if R is not None:
                self.R = R
                self.R_measured = True
            else:
                self.R = Rz(self.yaw) @ RX_PI
        f = self.loc.read_fingers(metas)
        if f is None:
            f = O.find_fingers(metas)
        if f is not None:
            self.fingers = f
        e = O.find_bool(metas, ['episode_ended'])
        s = O.find_bool(metas, ['task_complete'])
        if s:
            self.success = True
        if e or s:
            self.ended = True
        return pos is not None

    # -- action
    def step_rows(self, rows):
        if self.ended:
            return False
        rows = [[float(np.clip(x, -1, 1)) for x in r] for r in rows]
        try:
            r = self.ctx.call('plus_step', actions=rows)
            self.errors = 0
        except Exception as ex:
            log('step error', repr(ex)[:300])
            self.errors += 1
            try:
                self.observe()
            except Exception as ex2:
                log('observe after step error failed', repr(ex2)[:200])
                self.errors += 1
            if self.errors >= 3:
                log('repeated step errors: stopping')
                self.ended = True
            return False
        self.steps += len(rows)
        self.last_reply = r
        metas = O.meta_of(r)
        self.last_metas = metas
        dp = np.sum([np.array(rw[:3]) for rw in rows], 0) * POS_SCALE
        dy = sum(rw[5] for rw in rows) * ROT_SCALE
        self.cmd_yaw_total += dy
        self.pos = self.pos + dp
        self.yaw = self.yaw + dy
        if not self.R_measured:
            self.R = Rz(self.yaw) @ RX_PI
        got = self._update_state(metas)
        if not got and not self.ended:
            try:
                self.observe()
            except Exception as ex:
                log('observe error', repr(ex)[:200])
        return True

    def pose(self):
        return self.pos.copy(), self.yaw

    def hold(self, n, grip=None):
        g = self.grip if grip is None else grip
        return self.step_rows([[0, 0, 0, 0, 0, 0, g]] * n)

    def move_to(self, target, yaw=None, max_lin=0.02, max_rot=0.15, tol=0.003, yaw_tol=0.03,
                max_iter=30, chunk=6, grip=None, stop_fn=None):
        target = np.asarray(target, dtype=np.float64)
        g = self.grip if grip is None else grip
        for it in range(max_iter):
            if self.ended:
                return False
            pos, cy = self.pose()
            err = target - pos
            yerr = 0.0 if yaw is None else (yaw - cy)   # unwrapped
            if np.linalg.norm(err) < tol and abs(yerr) < yaw_tol:
                return True
            if stop_fn is not None and stop_fn():
                return True
            n_tot = int(math.ceil(max(np.max(np.abs(err)) / max_lin, abs(yerr) / max_rot, 1e-9)))
            n_tot = max(n_tot, 1)
            n = min(n_tot, chunk)
            d = err / n_tot
            dyaw = yerr / n_tot
            row = [d[0] / POS_SCALE, d[1] / POS_SCALE, d[2] / POS_SCALE, 0.0, 0.0, dyaw / ROT_SCALE, g]
            if not self.step_rows([row] * n):
                return False
        pos, cy = self.pose()
        log('move_to not converged: target', np.round(target, 4), 'pos', np.round(pos, 4), 'yaw', round(cy, 3),
            'tyaw', yaw)
        return False

    def fine_align(self, target, yaw, tol=0.0004, yaw_tol=0.004, max_iter=10, max_lin=0.004):
        """Single-step closed-loop corrections until within tol (metres) / yaw_tol (rad)."""
        target = np.asarray(target, dtype=np.float64)
        for it in range(max_iter):
            if self.ended:
                return False
            pos, cy = self.pose()
            err = target - pos
            yerr = yaw - cy
            if np.max(np.abs(err)) < tol and abs(yerr) < yaw_tol:
                return True
            d = np.clip(err, -max_lin, max_lin)
            dyaw = float(np.clip(yerr, -0.05, 0.05))
            self.step_rows([[d[0] / POS_SCALE, d[1] / POS_SCALE, d[2] / POS_SCALE, 0, 0, dyaw / ROT_SCALE, self.grip]])
        pos, cy = self.pose()
        return np.max(np.abs(target - pos)) < 2 * tol and abs(yaw - cy) < 2 * yaw_tol

    def set_gripper(self, g, n=12):
        self.grip = g
        return self.hold(n, g)


# ---------------------------------------------------------------- perception from observation

class Scene:
    def __init__(self):
        self.front = None
        self.wrist = None
        self.front_depth = None
        self.K = P.FRONT_K.copy()
        self.ext = P.FRONT_EXT.copy()
        self.step_id = None
        self.pw = None
        self.deps = []
        self.mats = []
        self.front_depth_idx = None
        self.front_tf = 0


DIHEDRAL = [lambda a: a, lambda a: np.rot90(a, 1), lambda a: np.rot90(a, 2), lambda a: np.rot90(a, 3),
            lambda a: a[:, ::-1], lambda a: a[::-1], lambda a: np.swapaxes(a, 0, 1),
            lambda a: np.rot90(a, 2).swapaxes(0, 1)]
GL2CV = np.diag([1.0, -1.0, -1.0])


def collect_images(reply, metas):
    """(rgbs, depths): lists of dicts {arr, name, index}."""
    imgs = O.images_of(reply)
    rgbs = [im for im in imgs if is_rgb(im['arr']) and 'depth' not in im['name'].lower()]
    deps = [im for im in imgs if not is_rgb(im['arr']) and is_depth(im['arr'])]
    for key, pth in O.find_paths(metas, exts=('.png', '.jpg', '.jpeg', '.npy', '.npz', '.tif', '.tiff')):
        rp = O.resolve_path(pth)
        if rp is None:
            continue
        arr = O.load_file(rp)
        if arr is None:
            continue
        item = dict(arr=arr, mime='file', index=1000 + len(deps) + len(rgbs), name=key + ' ' + pth)
        if 'depth' in (key + pth).lower() and is_depth(arr) and not is_rgb(arr):
            if not any(d['name'] == item['name'] for d in deps):
                deps.append(item)
        elif is_rgb(arr) and ('front' in (key + pth).lower() or 'wrist' in (key + pth).lower()) \
                and 'depth' not in (key + pth).lower():
            if not any(r['name'] == item['name'] for r in rgbs):
                rgbs.append(item)
    for m in metas:
        for p, v in O.walk(m):
            if p and isinstance(p[-1], str) and 'depth' in p[-1].lower() and isinstance(v, list) and len(v) >= 64 \
                    and isinstance(v[0], list):
                try:
                    a = np.array(v, dtype=np.float64)
                    if a.ndim == 2:
                        deps.append(dict(arr=a, mime='json', index=2000 + len(deps),
                                         name=' '.join(str(x) for x in p)))
                except Exception:
                    pass
    return rgbs, deps


def ext_variants(a):
    """World->camera [R|t] candidates from a 3x4/4x4 matrix of unknown convention."""
    out = []
    try:
        E = a[:3, :4] if a.shape == (4, 4) else a
        A4 = np.vstack([E, [0, 0, 0, 1]])
        Ei = np.linalg.inv(A4)[:3, :4]
        for X in (E, Ei):
            out.append(X)
            out.append(GL2CV @ X)
    except Exception:
        pass
    return out


def parse_observation(reply, metas, ctx=None):
    sc = Scene()
    rgbs, deps = collect_images(reply, metas)
    sc.deps = deps
    sc.step_id = O.find_step_id(metas)
    mats = O.find_matrices(metas)
    sc.mats = mats
    Ks = [(k, a) for k, a in mats if a.shape == (3, 3) and 50 < a[0, 0] < 2000 and abs(a[2, 2] - 1) < 1e-3]
    Es = [(k, a) for k, a in mats if a.shape in ((3, 4), (4, 4))]
    fK = [a for k, a in Ks if 'front' in k] or [a for k, a in Ks if 'wrist' not in k] or [a for k, a in Ks]
    if fK:
        sc.K = fK[0]
    ext_cands = [a for k, a in Es if 'front' in k] + [a for k, a in Es if 'wrist' not in k]
    if rgbs:
        named_f = [r for r in rgbs if 'front' in r['name'].lower()]
        named_w = [r for r in rgbs if 'wrist' in r['name'].lower()]
        if named_f:
            sc.front = named_f[0]['arr']
        if named_w:
            sc.wrist = named_w[0]['arr']
        if sc.front is None or sc.wrist is None:
            first_two = rgbs[:2] if len(rgbs) >= 2 else rgbs
            scores = [wrist_score(r['arr']) for r in first_two]
            if len(first_two) == 2:
                if scores[0] <= scores[1]:
                    f_, w_ = first_two[0]['arr'], first_two[1]['arr']
                else:
                    f_, w_ = first_two[1]['arr'], first_two[0]['arr']
                sc.front = sc.front if sc.front is not None else f_
                sc.wrist = sc.wrist if sc.wrist is not None else w_
            elif first_two:
                if scores[0] < 0.3:
                    sc.front = first_two[0]['arr']
                else:
                    sc.wrist = first_two[0]['arr']
    ext_try = []
    for a in ext_cands[:8]:
        ext_try.extend(ext_variants(a))
    ext_try.append(P.FRONT_EXT)
    best = (-1, None, None, None, 0)
    for di, d in enumerate(deps):
        dm = to_depth_m(d['arr'])
        if dm is None or dm.shape[:2] != (256, 256) and sc.front is not None and dm.shape[:2] != sc.front.shape[:2]:
            continue
        nm = d['name'].lower()
        if 'wrist' in nm:
            continue
        for ti, T in enumerate(DIHEDRAL):
            dmT = np.ascontiguousarray(T(dm))
            for E in ext_try:
                tf = table_fraction(dmT, sc.K, E)
                bonus = (0.05 if 'front' in nm else 0.0) + (0.03 if ti == 0 else 0.0)
                if tf + bonus > best[0]:
                    best = (tf + bonus, dmT, E, di, ti)
            if ti == 0 and best[0] > 0.6:
                break
    if best[1] is not None and best[0] > 0.3:
        sc.front_depth = best[1]
        sc.ext = best[2]
        sc.front_depth_idx = best[3]
        sc.front_tf = best[4]
        if best[4] != 0 and sc.front is not None:
            sc.front = np.ascontiguousarray(DIHEDRAL[best[4]](sc.front))
            log('WARNING front depth needed dihedral transform', best[4])
        log('front depth chosen (#%d %s); table fraction %.2f; ext from %s' % (
            best[3], deps[best[3]]['name'][:60], best[0], 'meta' if best[2] is not P.FRONT_EXT else 'fallback'))
    else:
        log('no usable front depth in observation (n depth candidates %d, best %.2f)' % (len(deps), best[0]))
    log('obs parse: %d rgb, %d depth, step_id %s, K %s' % (len(rgbs), len(deps), sc.step_id,
                                                           np.round(sc.K[0], 1).tolist()))
    return sc, rgbs


def _ptp_parse(r, n):
    metas = O.meta_of(r)
    for m in metas:
        for p, v in O.walk(m):
            if isinstance(v, list) and len(v) == n:
                cand = []
                for item in v:
                    q = None
                    if isinstance(item, dict):
                        for kk in ('position', 'world', 'xyz', 'point', 'world_position', 'position_m', 'p',
                                   'world_xyz', 'point_world'):
                            if kk in item and O.numeric_list(item[kk]) and len(item[kk]) == 3:
                                q = item[kk]
                                break
                        if q is None:
                            for kk, vv in item.items():
                                nl = O.numeric_list(vv)
                                if nl and len(nl) == 3 and kk not in ('pixel', 'uv', 'rgb', 'color'):
                                    q = nl
                                    break
                    elif O.numeric_list(item) and len(item) == 3:
                        q = item
                    cand.append(q)
                if sum(c is not None for c in cand) >= max(1, n // 2):
                    return cand
    return []


def ptp_points(ctx, step_id, camera, pts, time_cap=240.0):
    """World points for pixel list [(u, v)] via plus_pixel_to_position; (N,3) with nan for failures."""
    out = np.full((len(pts), 3), np.nan)
    t0 = time.time()
    fails = 0
    for i in range(0, len(pts), 32):
        chunk = pts[i:i + 32]
        sel = [{'camera': camera, 'u': float(u), 'v': float(v)} for u, v in chunk]
        try:
            r = ctx.call('plus_pixel_to_position', observation_step_id=int(step_id or 0), selections=sel,
                         depth_window_radius=0)
        except Exception as ex:
            fails += 1
            if fails > 3:
                log('pixel_to_position failing', repr(ex)[:200])
                break
            continue
        vecs = _ptp_parse(r, len(chunk))
        for k, q in enumerate(vecs):
            if q is not None:
                try:
                    out[i + k] = np.array(q, dtype=np.float64)
                except Exception:
                    pass
        if time.time() - t0 > time_cap:
            log('pixel_to_position too slow; stopping early at', i)
            break
    return out


def pointcloud_via_tool(ctx, sc, stride=2):
    """Fallback: front point map from plus_pixel_to_position on a pixel grid."""
    H, W = 256, 256
    pw = np.full((H, W, 3), np.nan)
    us, vs = np.meshgrid(np.arange(4, W - 4, stride), np.arange(16, 210, stride))
    pts = list(zip(us.ravel().tolist(), vs.ravel().tolist()))
    q = ptp_points(ctx, sc.step_id, 'front', pts, time_cap=300.0)
    for (u, v), x in zip(pts, q):
        pw[v, u] = x
    if stride > 1:
        for dv in range(stride):
            for du in range(stride):
                src = pw[16:210:stride, 4:W - 4:stride]
                tgt = pw[16 + dv:210 + dv:stride, 4 + du:W - 4 + du:stride]
                h = min(src.shape[0], tgt.shape[0]); w = min(src.shape[1], tgt.shape[1])
                blank = ~np.isfinite(tgt[:h, :w, 0])
                tgt[:h, :w][blank] = src[:h, :w][blank]
    if np.isfinite(pw[..., 0]).sum() < 2000:
        return None
    return pw


def classify_frames(rgbs):
    fr, wr = [], []
    for r in rgbs:
        nm = r['name'].lower()
        a = r['arr']
        if 'wrist' in nm:
            wr.append(a)
        elif 'front' in nm:
            fr.append(a)
        elif wrist_score(a) > 0.3:
            wr.append(a)
        else:
            fr.append(a)
    return fr, wr


def find_video(reply_rgbs, metas, current_front):
    """Return (front_frames, wrist_frames, source)."""
    cands = []
    # A) extra images in the first observation reply
    if len(reply_rgbs) > 2:
        fr, wr = classify_frames(reply_rgbs)
        cands.append((fr, wr, 'reply-images'))
    # B) paths in metadata
    paths = [O.resolve_path(p) for k, p in O.find_paths(metas)]
    paths = [p for p in paths if p and p.lower().endswith(('.png', '.jpg', '.jpeg'))]
    vids = [p for p in paths if any(t in p.lower() for t in ('demo', 'video', 'condition', 'reset'))]
    if len(vids) >= 4:
        vids = sorted(set(vids), key=O.natural_key)
        f = [p for p in vids if 'wrist' not in os.path.basename(p).lower()]
        w = [p for p in vids if 'wrist' in os.path.basename(p).lower()]
        cands.append(([O.load_file(p) for p in f], [O.load_file(p) for p in w], 'meta-paths'))
    # C) frames on disk under the run directory
    roots = ['/workspace/runtime/autonomous_controller/runs', '/workspace/runtime/autonomous_controller',
             '/workspace/runtime']
    if os.environ.get('INSERTPEG_VIDEO_ROOT'):
        roots = [os.environ['INSERTPEG_VIDEO_ROOT']]
    seen = set()
    for root in roots:
        if not os.path.isdir(root):
            continue
        try:
            files = glob.glob(os.path.join(root, '**', '*.png'), recursive=True)
        except Exception:
            files = []
        files = [p for p in files if '/experts/' not in p and p not in seen]
        seen.update(files)
        tagged = [p for p in files if any(t in os.path.basename(p).lower() for t in ('demo', 'video', 'condition', 'reset'))
                  and 'exec' not in os.path.basename(p).lower()]
        if len(tagged) < 4:
            # manifest-labelled or directory-labelled frames
            tagged = [p for p in files if any(t in p.lower().replace(os.path.basename(p).lower(), '')
                                              for t in ('demo', 'video', 'condition', 'reset'))]
        if len(tagged) < 4:
            # untagged: frames that already existed when the controller started (= conditioning video)
            pre = [p for p in files if '/runs/' in p and os.path.getmtime(p) <= T0 + 1.0]
            if len(pre) >= 4:
                log('using untagged pre-existing frames as video: %d' % len(pre))
                tagged = pre
        if len(tagged) >= 4:
            # group by directory, take most recent dir
            dirs = {}
            for p in tagged:
                dirs.setdefault(os.path.dirname(p), []).append(p)
            dsel = max(dirs, key=lambda d: (max(os.path.getmtime(x) for x in dirs[d]), len(dirs[d])))
            ps = sorted(dirs[dsel], key=O.natural_key)
            f = [p for p in ps if 'wrist' not in os.path.basename(p).lower()]
            w = [p for p in ps if 'wrist' in os.path.basename(p).lower()]
            ff = [O.load_file(p) for p in f]
            ww = [O.load_file(p) for p in w]
            # unlabeled camera: split by heuristic
            if not w:
                ff2, ww2 = classify_frames([dict(arr=a, name='') for a in ff if a is not None])
                ff, ww = ff2, ww2
            cands.append((ff, ww, 'disk:' + dsel))
            log('disk video candidates in', dsel, 'n=%d' % len(ps))
            break
    best = None
    for fr, wr, src in cands:
        fr = [a for a in fr if is_rgb(a) and a.shape == current_front.shape]
        wr = [a for a in wr if is_rgb(a)]
        if len(fr) < 4:
            continue
        dmin = min(int((P.frame_diff(a, current_front) > 60).sum()) for a in fr)
        log('video candidate %s: %d front, %d wrist, min diff to current %d' % (src, len(fr), len(wr), dmin))
        score = (dmin < 800, len(fr))
        if best is None or score > best[0]:
            best = (score, fr, wr, src)
    if best is None:
        return [], [], 'none'
    return best[1], best[2], best[3]


def trim_video(fr, wr, current_front):
    """Drop trailing frames equal to the current (reset) observation."""
    n = len(fr)
    while n > 4 and (P.frame_diff(fr[n - 1], current_front) > 60).sum() < 60:
        n -= 1
    fr2 = fr[:n]
    if wr and len(wr) == len(fr):
        wr2 = wr[:n]
    else:
        wr2 = wr
    return fr2, wr2


# ---------------------------------------------------------------- plan

def plan_from_scene(box, pegs, fr, wr, ref, K, ext):
    plan = {}
    # peg choice
    if fr:
        ps = P.choose_peg(fr, ref, pegs)
    else:
        ps = [0.0] * len(pegs)
    plan['peg_scores'] = ps
    j = int(np.argmax(ps)) if pegs else None
    if fr and pegs and max(ps) < 0.2:
        log('WARNING weak peg evidence', np.round(ps, 2))
    if not fr:
        # no video: prior = peg nearest to the robot's start xy
        j = int(np.argmin([np.linalg.norm(p['c'] - O.REST_POS[:2]) for p in pegs]))
    peg = pegs[j]
    plan['peg'] = j
    # grasped end
    end = 1
    gc, nc = P.grasp_colour_from_wrist(wr) if wr else (None, 0)
    if gc is not None and 'colors' in peg:
        dists = [P.chroma_dist(gc, c) for c in peg['colors']]
        end = -1 if dists[0] < dists[1] else 1
        plan['end_dists'] = dists
        plan['grasp_colour'] = gc.tolist()
    else:
        # fallback: end nearer to the box side? use end closer to robot (-x)
        end = -1 if peg['ax'][0] > 0 else 1
        log('WARNING no wrist colour evidence; default end')
    plan['end'] = end
    ag = end * peg['ax']
    plan['ag'] = ag
    # side
    if fr:
        ss = P.choose_side(fr, ref, box, K, ext)
        side = 1 if ss[0] >= ss[1] else -1
        plan['side_scores'] = ss
    else:
        side = 1
    plan['side'] = side
    # grasp pose
    gxy = peg['c'] + P.GRASP_OFF * ag + P.XY_BIAS
    plan['grasp_xy'] = gxy
    psi_g = wrap(math.atan2(peg['ax'][1], peg['ax'][0]))
    if psi_g > math.pi / 2:
        psi_g -= math.pi
    if psi_g < -math.pi / 2:
        psi_g += math.pi
    plan['psi_g'] = psi_g
    plan['peg_top_z'] = peg.get('top_z', 0.021)
    sL = side * box['L']
    D = wrap(math.atan2(sL[1], sL[0]) - math.atan2(ag[1], ag[0]))
    psi_f = wrap(psi_g + D)
    plan['psi_f'] = psi_f
    plan['box_c'] = box['c']
    plan['L'] = box['L']
    return plan


# ---------------------------------------------------------------- main

def main(ctx):
    try:
        run(ctx)
    except Exception:
        log('FATAL', traceback.format_exc())


def run(ctx):
    log('controller start')
    robot = Robot(ctx)
    try:
        st = ctx.call('plus_status')
        sm = O.meta_of(st)
        log('status meta:', json.dumps(sm, default=str)[:3000])
    except Exception as ex:
        sm = []
        log('status error', repr(ex)[:200])
    reply, metas = robot.observe()
    try:
        log('observe meta:', json.dumps(metas, default=str)[:4000])
    except Exception:
        pass
    ok = robot.loc.calibrate(metas)
    if not ok and sm:
        robot.loc.calibrate(sm)
    log('state locator:', ok, robot.loc.desc)
    robot._update_state(metas)
    log('initial pose', np.round(robot.pos, 4), 'yaw', round(robot.yaw, 3), 'measured', robot.measured,
        'fingers', robot.fingers)

    sc, rgbs = parse_observation(reply, metas, ctx)
    if sc.front is None:
        log('no front image; abort')
        return
    save_img('front0.png', sc.front)
    if sc.wrist is not None:
        save_img('wrist0.png', sc.wrist)
    if sc.front_depth is not None:
        pw = P.backproject(sc.front_depth, sc.K, sc.ext)
    else:
        pw = pointcloud_via_tool(ctx, sc)
    if pw is None:
        log('no point cloud; abort')
        return
    box, pegs = P.parse_scene(pw, sc.front)
    if box is None or not pegs:
        log('scene parse failed: box', box is not None, 'pegs', len(pegs))
        return
    for p in pegs:
        P_ = pw[p['mask']]
        tz = P_[:, 2][np.isfinite(P_[:, 2])]
        p['top_z'] = float(np.percentile(tz, 90)) if tz.size else 0.021
    log('box c', np.round(box['c'], 4), 'L', np.round(box['L'], 3), 'wh', np.round(box['wh'], 3), 'ztop',
        round(box['ztop'], 3))
    for i, p in enumerate(pegs):
        log('peg', i, 'c', np.round(p['c'], 4), 'ax', np.round(p['ax'], 3), 'half', round(p['half'], 3),
            'top', round(p['top_z'], 3), 'colors', [np.round(c).tolist() for c in p.get('colors', [])])

    fr, wr, src = find_video(rgbs, metas, sc.front)
    log('video source', src, 'front', len(fr), 'wrist', len(wr))
    if fr:
        fr, wr = trim_video(fr, wr, sc.front)
        log('after trim', len(fr), len(wr))
        try:
            for k in (0, len(fr) // 2, len(fr) - 1):
                save_img('video_f%03d.png' % k, fr[k])
                if k < len(wr):
                    save_img('video_w%03d.png' % k, wr[k])
        except Exception:
            pass
    plan = plan_from_scene(box, pegs, fr, wr, sc.front, sc.K, sc.ext)
    apply_instruction(plan, metas, sm, box, pegs)
    log('plan', json.dumps({k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in plan.items()},
                           default=str))
    sensor = WristSensor(robot)
    try:
        sensor.calibrate(reply, metas, sc, pw)
    except Exception:
        log('wrist calibrate error', traceback.format_exc()[-600:])
        sensor.ok = True
    execute(robot, plan, box, pegs, sc, sensor)
    log('done; steps', robot.steps, 'ended', robot.ended, 'success', robot.success)




# ---------------------------------------------------------------- wrist sensing

class WristSensor:
    """Wrist-camera world point clouds.  Depth image + extrinsic chosen and validated once against the
    front point cloud (orientation, convention); falls back to the hand-eye-predicted extrinsic and to
    plus_pixel_to_position."""

    def __init__(self, robot):
        self.robot = robot
        self.ok = None          # None: not calibrated
        self.dep_name = None
        self.dep_ord = None
        self.tf = 0
        self.ext_mode = 'pred'  # 'pred' or ('meta', variant index)
        self.K = HV.WRIST_K.copy()
        self.use_tool = False
        self.front_idx = None
        self.n_fail = 0

    def _wrist_deps(self, deps):
        named = [d for d in deps if 'wrist' in d['name'].lower()]
        if named:
            return named
        return [d for k, d in enumerate(deps) if k != self.front_idx and 'front' not in d['name'].lower()]

    def _wrist_K(self, mats):
        for k, a in mats:
            if 'wrist' in k and a.shape == (3, 3) and 50 < a[0, 0] < 2000 and abs(a[2, 2] - 1) < 1e-3:
                return a
        return HV.WRIST_K.copy()

    def _ext_cands(self, mats):
        """[(label, E)] world->cam candidates: predicted plus metadata 'wrist' matrices consistent with it."""
        r = self.robot
        pred = HV.wrist_extrinsic(r.pos, r.yaw, r.R)
        Cp = HV.cam_centre(pred)
        out = [('pred', pred)]
        for k, a in mats:
            if 'wrist' not in k or a.shape not in ((3, 4), (4, 4)):
                continue
            for vi, E in enumerate(ext_variants(a)):
                try:
                    C = HV.cam_centre(E)
                    if np.linalg.norm(C - Cp) < 0.03:
                        out.append((('meta', vi), E))
                except Exception:
                    pass
        return out

    def calibrate(self, reply, metas, sc, front_pw):
        self.front_idx = sc.front_depth_idx
        _, deps = collect_images(reply, metas)
        wd = self._wrist_deps(deps)
        mats = O.find_matrices(metas)
        self.K = self._wrist_K(mats)
        if not wd:
            log('wrist sensor: no wrist depth image; will use pixel_to_position')
            self.use_tool = True
            self.ok = True
            return
        # front height map (4 mm cells, z < 0.15)
        F = front_pw.reshape(-1, 3)
        F = F[np.isfinite(F).all(1) & (F[:, 2] < 0.15) & (F[:, 2] > -0.02)]
        cell = 0.004
        hm = {}
        for (ix, iy), z in zip(np.floor(F[:, :2] / cell).astype(int).tolist(), F[:, 2].tolist()):
            k = (ix, iy)
            if z > hm.get(k, -1):
                hm[k] = z
        best = (-1, None)
        for d in wd[:3]:
            dm = to_depth_m(d['arr'])
            if dm is None:
                continue
            for ti, T in enumerate(DIHEDRAL):
                dmT = np.ascontiguousarray(T(dm))
                for lab, E in self._ext_cands(mats):
                    W = HV.backproject(dmT, self.K, E).reshape(-1, 3)
                    W = W[np.isfinite(W).all(1)]
                    obj = W[(W[:, 2] > 0.012) & (W[:, 2] < 0.12)]
                    tab = W[np.abs(W[:, 2]) < 0.006]
                    if len(obj) < 30:
                        sc_ = 0.3 * len(tab) / max(1, len(W))
                    else:
                        obj = obj[::max(1, len(obj) // 3000)]
                        keys = np.floor(obj[:, :2] / cell).astype(int).tolist()
                        good = 0
                        for (ix, iy), z in zip(keys, obj[:, 2].tolist()):
                            hz = max(hm.get((ix + a_, iy + b_), -1) for a_ in (-1, 0, 1) for b_ in (-1, 0, 1))
                            if abs(hz - z) < 0.012:
                                good += 1
                        sc_ = good / len(obj) + 0.3 * len(tab) / max(1, len(W))
                    sc_ += (0.08 if ti == 0 else 0.0) + (0.02 if lab != 'pred' else 0.0)
                    if sc_ > best[0]:
                        best = (sc_, (d, ti, lab))
        if best[1] is None:
            log('wrist sensor: depth unusable; will use pixel_to_position')
            self.use_tool = True
            self.ok = True
            return
        d, ti, lab = best[1]
        self.dep_name = d['name']
        self.dep_ord = wd.index(d)
        self.tf = ti
        self.ext_mode = lab
        self.ok = True
        log('wrist sensor calibrated: score %.2f depth %r ord %d dihedral %d ext %s' % (
            best[0], d['name'][:60], self.dep_ord, ti, lab))

    def cloud(self, reply=None, metas=None):
        """(W (N,3) world points, C camera centre) or (None, None)."""
        r = self.robot
        try:
            if reply is None:
                reply, metas = r.observe()
            if metas is None:
                metas = O.meta_of(reply)
            pred = HV.wrist_extrinsic(r.pos, r.yaw, r.R)
            Cp = HV.cam_centre(pred)
            if not self.use_tool:
                _, deps = collect_images(reply, metas)
                wd = self._wrist_deps(deps)
                d = None
                for x in wd:
                    if x['name'] == self.dep_name:
                        d = x
                        break
                if d is None and wd:
                    d = wd[min(self.dep_ord or 0, len(wd) - 1)]
                if d is not None:
                    dm = to_depth_m(d['arr'])
                    if dm is not None:
                        dm = np.ascontiguousarray(DIHEDRAL[self.tf](dm))
                        E = pred
                        if self.ext_mode != 'pred':
                            mats = O.find_matrices(metas)
                            for lab, E2 in self._ext_cands(mats):
                                if lab == self.ext_mode:
                                    E = E2
                                    break
                        W = HV.backproject(dm, self.K, E).reshape(-1, 3)
                        return W, HV.cam_centre(E)
                self.n_fail += 1
                if self.n_fail < 3:
                    return None, None
                log('wrist depth missing repeatedly; switching to pixel_to_position')
                self.use_tool = True
            sid = O.find_step_id(metas)
            us, vs = np.meshgrid(np.arange(2, 256, 4), np.arange(2, 256, 4))
            pts = list(zip(us.ravel().tolist(), vs.ravel().tolist()))
            W = ptp_points(r.ctx, sid, 'wrist', pts, time_cap=150.0)
            return W, Cp
        except Exception:
            log('wrist cloud error', traceback.format_exc()[-600:])
            return None, None


# ---------------------------------------------------------------- execution

YAW_MIN, YAW_MAX = -1.95, 2.95


def ang(v):
    return math.atan2(v[1], v[0])


def best_repr(a, lo=YAW_MIN, hi=YAW_MAX):
    """Representation of angle a (mod 2pi) closest to [lo, hi]; returns (value, violation)."""
    best = None
    for k in range(-2, 3):
        x = a + 2 * math.pi * k
        v = max(0.0, lo - x, x - hi)
        if best is None or v < best[1] - 1e-9 or (abs(v - best[1]) < 1e-9 and abs(x) < abs(best[0])):
            best = (x, v)
    return best


def choose_orientation(ag, sL):
    """Case A: tool +x (camera side) toward the free end.  Returns dict(case, psi_g, psi_f)."""
    a_g, va_g = best_repr(ang(-ag))
    a_f, va_f = best_repr(ang(-sL))
    b_g, vb_g = best_repr(ang(ag))
    b_f, vb_f = best_repr(ang(sL))
    pa = va_g + va_f + max(0.0, max(a_f + 0.08 - YAW_MAX, YAW_MIN - (a_f - 0.08)))
    pb = vb_g + vb_f + max(0.0, max(b_f + 0.08 - YAW_MAX, YAW_MIN - (b_f - 0.08)))
    if pa <= 0.12 or pa <= pb + 0.15:
        return dict(case='A', psi_g=a_g, psi_f=a_f, pen=pa, pen_other=pb)
    if va_f <= 0.05 and vb_g <= 0.0:
        # only the grasp yaw blocks case A: grasp as B, turn the peg on the table, regrasp as A
        return dict(case='R', psi_g=b_g, psi_f=a_f, pen=pa, pen_other=pb)
    return dict(case='B', psi_g=b_g, psi_f=b_f, pen=pb, pen_other=pa)


def reorient_delta(ag, psi_gB):
    """Smallest yaw turn d so that the free-end yaw ang(-ag)+d is well inside the range and the gripper
    yaw psi_gB+d stays inside it."""
    best = None
    for d in np.linspace(-math.pi, math.pi, 73):
        fa, v1 = best_repr(ang(-ag) + d, YAW_MIN + 0.3, YAW_MAX - 0.3)
        g = psi_gB + d
        v2 = max(0.0, YAW_MIN + 0.1 - g, g - (YAW_MAX - 0.1))
        if v1 <= 0 and v2 <= 0:
            if best is None or abs(d) < abs(best):
                best = float(d)
    return best


def _rot2(v, d):
    cd, sd = math.cos(d), math.sin(d)
    return np.array([cd * v[0] - sd * v[1], sd * v[0] + cd * v[1]])


def plan_reorient(G, ag, peg, box, pegs, psi_gB):
    """Case R: after grasping as B, turn the peg by d about the gripper and put it down at a clear spot
    near the grasp point, then regrasp it there as case A.  Returns dict or None."""
    d = reorient_delta(ag, psi_gB)
    if d is None:
        return None
    gxy = np.asarray(G['grasp_xy'], dtype=np.float64)
    rel = np.asarray(peg['c'], dtype=np.float64) - gxy
    half = float(peg.get('half', 0.05))
    ag_new = _rot2(ag, d)
    rel_new = _rot2(rel, d)
    bc = np.asarray(box['c'], dtype=np.float64)
    BL = np.asarray(box['L'], dtype=np.float64)
    BP = np.array([-BL[1], BL[0]])
    bw = np.asarray(box['wh'], dtype=np.float64)
    others = [q for k, q in enumerate(pegs) if k != G['peg']]

    def clearance(place):
        cen = place + rel_new
        pts = [cen + t * half * ag_new for t in np.linspace(-1.1, 1.1, 13)]
        worst = 1.0
        for p in pts:
            a = abs(float((p - bc) @ BL)) - bw[0] / 2
            b = abs(float((p - bc) @ BP)) - bw[1] / 2
            worst = min(worst, max(a, b))
            for q in others:
                qc = np.asarray(q['c']); qa = np.asarray(q['ax']); qh = float(q.get('half', 0.05))
                t = float(np.clip((p - qc) @ qa, -qh, qh))
                worst = min(worst, float(np.linalg.norm(p - (qc + t * qa))) - 0.012)
        return worst

    best = None
    for r in (0.0, 0.02, 0.04, 0.06, 0.08):
        for th in (np.linspace(0, 2 * math.pi, 12, endpoint=False) if r > 0 else [0.0]):
            place = gxy + r * np.array([math.cos(th), math.sin(th)])
            cl = clearance(place)
            if cl > 0.03:
                score = r - 0.2 * min(cl, 0.06)
                if best is None or score < best[0]:
                    best = (score, place, cl)
        if best is not None:
            break
    if best is None:
        return None
    place = best[1]
    psi_gA, vA = best_repr(ang(-ag_new))
    if vA > 0:
        return None
    return dict(d=d, place=place, ag_new=ag_new, c_new=place + rel_new, psi_gA=psi_gA, clear=best[2])


def do_reorient(robot, G, pegs, ro, z_grasp):
    """Carry the held peg (gripper at yaw psi_B) to ro['place'] turning by ro['d'], put it down, release, lift."""
    p, y = robot.pose()
    y_t = y + ro['d']
    pl = ro['place']
    robot.move_to([p[0], p[1], Z_TRAVEL], y, max_lin=0.02, tol=0.004, yaw_tol=0.05)
    robot.move_to([pl[0], pl[1], Z_TRAVEL], y_t, max_lin=0.02, max_rot=0.1, tol=0.003, yaw_tol=0.015, max_iter=40)
    robot.move_to([pl[0], pl[1], z_grasp + 0.04], y_t, max_lin=0.015, tol=0.003, yaw_tol=0.015)
    robot.move_to([pl[0], pl[1], z_grasp + 0.003], y_t, max_lin=0.006, tol=0.002, yaw_tol=0.015)
    robot.set_gripper(robot.g_open, n=10)
    p2, _ = robot.pose()
    robot.move_to([p2[0], p2[1], z_grasp + 0.05], y_t, max_lin=0.01, tol=0.004)
    # the peg now lies where we released it, turned by d
    G['grasp_xy'] = np.array([p2[0], p2[1]])
    G['ag'] = ro['ag_new']
    q = dict(pegs[G['peg']])
    q['c'] = np.array([p2[0], p2[1]]) + (ro['c_new'] - ro['place'])
    q['ax'] = ro['ag_new'] if np.dot(np.asarray(q['ax']), ro['ag_new']) >= 0 else -ro['ag_new']
    pegs[G['peg']] = q
    log('reoriented peg: released at', np.round(p2, 4), 'yaw', round(y_t, 3), 'new centre', np.round(q['c'], 4))


def apply_instruction(plan, metas, sm, box, pegs):
    """Weak tie-breakers from an instruction text such as 'insert the peg from the left side'
    (left = approach direction s*L with +y, seen in 3/3 demos); used only when video evidence is weak."""
    try:
        txt = ''
        for m in list(metas) + list(sm or []):
            for p, v in O.walk(m):
                if isinstance(v, str) and p and any(t in str(p[-1]).lower() for t in ('instruction', 'goal', 'task',
                                                                                         'subgoal', 'prompt')):
                    txt += ' ' + v.lower()
        plan['instruction'] = txt[:300]
        L = np.asarray(box['L'])
        ss = plan.get('side_scores')
        weak = ss is None or max(ss) < 1.5 * min(ss) + 1.0
        if ('left side' in txt) != ('right side' in txt) and abs(L[1]) > 0.5:
            want = 1 if 'left side' in txt else -1
            s_ins = int(np.sign(L[1])) * want
            if s_ins != plan['side']:
                log('instruction side disagrees with video (scores %s)' % (ss,), 'weak' if weak else 'strong')
                if weak:
                    plan['side'] = s_ins
                    sL = s_ins * L
                    plan['psi_f'] = wrap(plan['psi_g'] + wrap(ang(sL) - ang(plan['ag'])))
    except Exception as ex:
        log('instruction parse error', repr(ex)[:200])


def holding_check(robot):
    """True / False / None (unknown) whether a peg is held, from finger width."""
    f = robot.fingers
    if f is None:
        return None
    return 0.004 < f < 0.017


def nominal_inhand(forward, dist_free):
    x = dist_free if forward else -dist_free
    return dict(ok=True, y0=0.0, ty=0.0, z0=-0.0098, tz=0.0, x_tip=x, n=0, forward=forward, nominal=True)


def valid_inhand(m, forward):
    if not m or not m.get('ok'):
        return False
    xt = abs(m['x_tip'])
    if m.get('stub'):
        return (m['n'] >= 30 and abs(m['ty']) <= 0.08 and abs(m['y0']) < 0.008 and -0.018 < m['z0'] < -0.004
                and 0.055 < xt < 0.095)
    return (m['n'] >= 60 and abs(m['ty']) < 0.15 and abs(m['y0']) < 0.008 and -0.018 < m['z0'] < -0.004
            and abs(m['tz']) < 0.15 and 0.03 < xt < 0.115)


class HoleEstimates:
    def __init__(self):
        self.items = []    # dict(perp_t, z, k, kind, n)

    def add(self, h, c, L, s, kind):
        if not h or not h.get('ok'):
            return False
        if not (0.022 < h['z'] < 0.072 and abs(h['perp']) < 0.035 and 0.012 < h['width_p'] < 0.03
                and abs(h['k']) < 0.12 and abs(h['face_along'] - HV.FACE_HALF) < 0.012):
            log('hole estimate rejected', kind, {k: round(v, 4) for k, v in h.items() if isinstance(v, float)})
            return False
        Pp = np.array([-L[1], L[0]])
        hp = c + s * h['face_along'] * L + h['perp'] * Pp
        self.items.append(dict(hp=hp, z=h['z'], k=h['k'], kind=kind, n=h['n_hole'], fa=h['face_along']))
        log('hole estimate', kind, 'perp %.4f z %.4f k %.4f width %.4f h %.4f n %d face %.4f' % (
            h['perp'], h['z'], h['k'], h['width_p'], h['height_z'], h['n_hole'], h['face_along']))
        return True

    def axis(self, L, s):
        ks = [it['k'] for it in self.items]
        if not ks:
            return np.asarray(L)
        k = float(np.median(ks))
        a = ang(L) - s * k
        return np.array([math.cos(a), math.sin(a)])

    def hole(self, c, Lt, prefer=None):
        its = self.items
        if prefer:
            p2 = [it for it in its if it['kind'] in prefer]
            if p2:
                its = p2
        if not its:
            return None
        Ppt = np.array([-Lt[1], Lt[0]])
        perps = [float((it['hp'] - c) @ Ppt) for it in its]
        zits = [it for it in its if it['kind'] == 'close'] or its
        zs = [it['z'] for it in zits]
        return float(np.median(perps)), float(np.median(zs))


def look_for_hole(robot, sensor, est, c, L, s, kind, n_obs=1):
    got = 0
    for k in range(n_obs):
        if robot.ended:
            break
        if k > 0:
            robot.hold(1)
        W, C = sensor.cloud()
        if W is None:
            continue
        try:
            if sensor.use_tool:
                h = HV.detect_hole(W, C, c, L, s, min_px=6, min_face=12)
            else:
                h = HV.detect_hole(W, C, c, L, s)
        except Exception:
            log('detect_hole error', traceback.format_exc()[-400:])
            h = None
        if h is not None and not h.get('ok'):
            log('hole not found', kind, h)
        if est.add(h, c, L, s, kind):
            got += 1
    return got


def grasp_phase(robot, G, box, pegs, ori):
    gxy = np.array(G['grasp_xy'])
    top = G.get('peg_top_z', 0.021)
    z_grasp = float(np.clip(top - 0.011, 0.008, 0.035))
    log('z_grasp', round(z_grasp, 4), 'grasp xy', np.round(gxy, 4), 'psi_g', round(ori['psi_g'], 3))
    for attempt in range(3):
        if robot.ended:
            return False, ori
        psi = ori['psi_g']
        robot.move_to([gxy[0], gxy[1], Z_TRAVEL], psi, max_lin=0.025, max_rot=0.15, tol=0.004, yaw_tol=0.03,
                      max_iter=40)
        robot.move_to([gxy[0], gxy[1], z_grasp + 0.05], psi, max_lin=0.02, tol=0.003, yaw_tol=0.02)
        robot.move_to([gxy[0], gxy[1], z_grasp], psi, max_lin=0.008, tol=0.002, yaw_tol=0.015)
        p, y = robot.pose()
        log('at grasp', np.round(p, 4), 'yaw', round(y, 3), 'fingers', robot.fingers)
        robot.set_gripper(robot.g_close, n=12)
        if robot.fingers is not None and robot.fingers > 0.035 and attempt == 0:
            log('close command left fingers open: flipping gripper convention')
            robot.g_open, robot.g_close = robot.g_close, robot.g_open
            robot.set_gripper(robot.g_close, n=12)
        log('fingers after close', robot.fingers, 'holding', holding_check(robot))
        robot.move_to([gxy[0], gxy[1], z_grasp + 0.05], psi, max_lin=0.01, tol=0.004)
        robot.move_to([gxy[0], gxy[1], Z_TRAVEL], psi, max_lin=0.025, tol=0.005)
        h2 = holding_check(robot)
        log('after lift fingers', robot.fingers, 'holding', h2)
        if h2 is not False:
            return True, ori
        log('grasp failed; re-perceive and retry')
        robot.set_gripper(robot.g_open, n=8)
        try:
            reply, metas = robot.observe()
            sc2, _ = parse_observation(reply, metas)
            if sc2.front_depth is not None:
                pw2 = P.backproject(sc2.front_depth, sc2.K, sc2.ext)
                b2, pegs2 = P.parse_scene(pw2, sc2.front)
                if pegs2:
                    k = int(np.argmin([np.linalg.norm(q['c'] - pegs[G['peg']]['c']) for q in pegs2]))
                    q = pegs2[k]
                    qa = -q['ax'] if np.dot(q['ax'], G['ag']) < 0 else q['ax']
                    gxy = q['c'] + P.GRASP_OFF * qa + P.XY_BIAS
                    G['ag'] = qa
                    G['grasp_xy'] = gxy
                    pegs[G['peg']] = q
                    ori2 = choose_orientation(qa, G['side'] * np.asarray(box['L']))
                    if ori2['case'] == ori['case']:
                        ori = ori2
                    else:
                        # keep the case (inspection already done for it)
                        ori = dict(ori, psi_g=best_repr(ang(-qa) if ori['case'] == 'A' else ang(qa))[0])
                    log('retarget grasp', np.round(gxy, 4), 'psi', round(ori['psi_g'], 3))
        except Exception as ex:
            log('re-perceive error', repr(ex)[:200])
    return False, ori


def peg_ref_point(robot, m, x):
    """World position of the held peg centreline point at tool-x = x."""
    return robot.pos + robot.R @ HV.peg_point_tool(m, x)


def execute(robot, plan, box, pegs, sc, sensor):
    G = plan
    c = np.asarray(G['box_c'], dtype=np.float64)
    L0 = np.asarray(G['L'], dtype=np.float64)
    s = G['side']
    sL = s * L0
    peg = pegs[G['peg']]
    ag = np.asarray(G['ag'])
    ori = choose_orientation(ag, sL)
    ro = None
    if ori['case'] == 'R':
        try:
            ro = plan_reorient(G, ag, peg, box, pegs, ori['psi_g'])
        except Exception:
            log('plan_reorient error', traceback.format_exc()[-300:])
            ro = None
        if ro is None:
            log('reorient not possible (no clear spot / yaw) -> case B')
            b_g = best_repr(ang(ag))[0]
            b_f = best_repr(ang(sL))[0]
            ori = dict(ori, case='B', psi_g=b_g, psi_f=b_f)
        else:
            log('reorient plan', {k: (np.round(v, 4).tolist() if isinstance(v, np.ndarray) else round(v, 4))
                                  for k, v in ro.items()})
    log('orientation', {k: (round(v, 3) if isinstance(v, float) else v) for k, v in ori.items()})
    forward = ori['case'] in ('A', 'R')
    est = HoleEstimates()

    # 0. gripper convention check
    f0 = robot.fingers
    robot.set_gripper(robot.g_open, n=4)
    f1 = robot.fingers
    if f0 is not None and f1 is not None and f1 < f0 - 0.008:
        log('gripper convention appears inverted (open command closed fingers): flipping')
        robot.g_open, robot.g_close = robot.g_close, robot.g_open
        robot.set_gripper(robot.g_open, n=8)

    # 1. case B: inspect the hole with the empty gripper first (camera cannot see it while inserting)
    if not forward:
        yi, _ = best_repr(ang(-sL))
        yi = float(np.clip(yi, YAW_MIN, YAW_MAX))
        for cam_al, cam_z in ((0.155, 0.232), (0.14, 0.20)):
            cam = c + s * cam_al * L0
            tcp = HV.camera_for_tcp([cam[0], cam[1], cam_z], yi, Rz(yi) @ RX_PI)
            tcp[2] = max(tcp[2], 0.14)
            robot.move_to(tcp, yi, max_lin=0.025, max_rot=0.15, tol=0.003, yaw_tol=0.02, max_iter=40)
            robot.hold(1)
            look_for_hole(robot, sensor, est, c, L0, s, 'inspect')
        log('inspection estimates', len(est.items))

    # 2. grasp
    held, ori = grasp_phase(robot, G, box, pegs, ori)
    if robot.ended:
        return
    if not held:
        log('grasp failed after retries; continuing anyway (fingers unknown?)')
    if ori['case'] == 'R' and ro is not None and held:
        top = G.get('peg_top_z', 0.021)
        z_grasp = float(np.clip(top - 0.011, 0.008, 0.035))
        try:
            do_reorient(robot, G, pegs, ro, z_grasp)
        except Exception:
            log('do_reorient error', traceback.format_exc()[-300:])
        if robot.ended:
            return
        ori = dict(ori, case='A', psi_g=ro['psi_gA'])
        held, ori = grasp_phase(robot, G, box, pegs, ori)
        if robot.ended:
            return
        peg = pegs[G['peg']]
        log('regrasp as A: held', held)

    # 3. in-hand peg measurement
    dist_free = P.GRASP_OFF + peg.get('half', 0.05)
    m = None
    robot.hold(2)
    W, C = sensor.cloud()
    if W is not None:
        try:
            if forward:
                m = HV.measure_peg_in_hand(W, robot.pos, robot.R, forward=True)
            else:
                m = HV.measure_peg_stub(W, robot.pos, robot.R, peg_len=2 * peg.get('half', 0.05))
        except Exception:
            log('inhand error', traceback.format_exc()[-300:])
    if valid_inhand(m, forward):
        log('in-hand peg', {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()})
    else:
        log('in-hand measure invalid', m, '-> nominal')
        if m and m.get('ok') is False and m.get('n', 0) < 10 and forward and robot.fingers is not None \
                and robot.fingers < 0.004:
            log('WARNING: no peg seen in hand and fingers closed: grasp likely missed')
        m = nominal_inhand(forward, dist_free)

    # 4. hover above the approach side (case A: hole estimates with the peg in hand)
    yaw_f = best_repr(ang(-s * est.axis(L0, s)) + math.atan(m['ty']) + (0.0 if forward else math.pi))[0]
    yaw_f = float(np.clip(yaw_f, YAW_MIN - 0.05, YAW_MAX + 0.05))
    hov = c + s * 0.205 * L0
    robot.move_to([hov[0], hov[1], Z_TRAVEL], yaw_f, max_lin=0.022, max_rot=0.12, tol=0.004, yaw_tol=0.02,
                  max_iter=45)
    robot.move_to([hov[0], hov[1], 0.165], yaw_f, max_lin=0.015, tol=0.002, yaw_tol=0.01)
    robot.hold(1)
    if forward:
        look_for_hole(robot, sensor, est, c, L0, s, 'hover')
        hov2 = c + s * 0.19 * L0
        robot.move_to([hov2[0], hov2[1], 0.15], yaw_f, max_lin=0.01, tol=0.0015, yaw_tol=0.01)
        robot.hold(1)
        look_for_hole(robot, sensor, est, c, L0, s, 'hover')
    Lt = est.axis(L0, s)
    hz = est.hole(c, Lt)
    if hz is None:
        log('WARNING: no hole estimate; using box centreline z 0.05')
        hz = (0.0, 0.05)
    perp, zh = hz
    log('hole (refined axis %.4f vs %.4f): perp %.4f z %.4f from %d estimates' % (
        ang(Lt), ang(L0), perp, zh, len(est.items)))

    def target(along_ref, dperp=0.0, dz=0.0, dyaw=0.0):
        tcp, psi, Rt, xr = HV.insertion_pose(m, robot.R, robot.yaw, c, Lt, s, perp + dperp, zh + dz, along_ref,
                                             yaw_f)
        if dyaw:
            psi += dyaw
        return tcp, psi, xr

    # 5. descend at the hover distance, then approach to pre-entry (tip 14 mm before the face)
    pre_ref = HV.FACE_HALF + 0.012 + 0.014
    tcp_pre, psi, xr = target(pre_ref)
    a_tcp_pre = float((tcp_pre[:2] - c) @ Lt * s)
    hov3 = c + s * max(0.205, a_tcp_pre + 0.05) * Lt
    Ppt = np.array([-Lt[1], Lt[0]])
    hov3 = hov3 + ((tcp_pre[:2] - c) @ Ppt) * Ppt
    robot.move_to([hov3[0], hov3[1], tcp_pre[2]], psi, max_lin=0.012, tol=0.002, yaw_tol=0.008)
    tcp_pre, psi, xr = target(pre_ref)
    robot.move_to(tcp_pre, psi, max_lin=0.008, tol=0.0015, yaw_tol=0.006)
    tcp_pre, psi, xr = target(pre_ref)
    robot.fine_align(tcp_pre, psi, tol=0.0006, yaw_tol=0.005, max_iter=6)
    if forward:
        n0 = len(est.items)
        look_for_hole(robot, sensor, est, c, Lt, s, 'close')
        robot.step_rows([[0, 0, 0.0004 / POS_SCALE, 0, 0, 0, robot.grip]])
        look_for_hole(robot, sensor, est, c, Lt, s, 'close')
        if len(est.items) > n0:
            # Lt unchanged for close estimates (axis already refined); combine all
            hz2 = est.hole(c, Lt)
            log('hole after close views: perp %.4f z %.4f (was %.4f %.4f)' % (hz2[0], hz2[1], perp, zh))
            perp, zh = hz2
    tcp_pre, psi, xr = target(pre_ref)
    robot.fine_align(tcp_pre, psi, tol=0.0004, yaw_tol=0.004, max_iter=8)
    p, y = robot.pose()
    log('pre-entry', np.round(p, 4), 'yaw', round(y, 4), 'target', np.round(tcp_pre, 4), round(psi, 4),
        'steps', robot.steps)
    try:
        r, _ = robot.observe()
        imgs = [im['arr'] for im in O.images_of(r) if is_rgb(im['arr'])]
        for k, a in enumerate(imgs[:2]):
            save_img('preentry_%d.png' % k, a)
    except Exception:
        pass

    # 6. push with stall search
    insert_push(robot, m, c, Lt, s, target, xr)
    p, y = robot.pose()
    tip = peg_ref_point(robot, m, m['x_tip'])
    log('final pose', np.round(p, 4), 'yaw', round(y, 4), 'tip along', round(float((tip[:2] - c) @ Lt * s), 4),
        'ended', robot.ended, 'success', robot.success, 'steps', robot.steps)


def _search_grid():
    pts = []
    for i in range(-3, 4):
        for j in range(-4, 5):
            dp, dz = 0.0003 * i, 0.0003 * j
            r = (dp / 0.0004) ** 2 + (dz / 0.0006) ** 2
            if r <= 6.5:
                pts.append((r, dp, dz))
    pts.sort(key=lambda t: (round(t[0], 6), t[1], t[2]))
    return [(dp, dz) for r, dp, dz in pts]


SEARCH = _search_grid()
TIP_DONE = -0.006      # push the tip to this along-distance (success seen at ~ +0.017)


def insert_push(robot, m, c, Lt, s, target, xr):
    """Drive the reference point (tool-x = xr, 12 mm behind the tip) along the hole axis."""
    def ref_along():
        q = peg_ref_point(robot, m, xr * (1 if m.get('forward', True) else -1))
        return float((q[:2] - c) @ Lt * s)

    face_ref = HV.FACE_HALF + 0.012          # reference along when the tip touches the face
    si = 0
    jam = 0
    best_ref = ref_along()
    total_iters = 0
    while not robot.ended and si < len(SEARCH) and total_iters < 400:
        left = robot.steps_left()
        if left is not None and left < 6:
            log('step budget nearly exhausted')
            break
        dp, dz = SEARCH[si]
        stall = 0
        entered = False
        while not robot.ended and total_iters < 400:
            total_iters += 1
            a = ref_along()
            tip = a - 0.012
            if tip < TIP_DONE:
                log('tip reached target depth; holding')
                break
            v = 0.0025 if a > face_ref + 0.004 else 0.0012
            tcp_t, psi, _ = target(a - v, dp, dz)
            p, y = robot.pose()
            err = tcp_t - p
            err = np.clip(err, -0.004, 0.004)
            dyaw = float(np.clip(psi - y, -0.02, 0.02))
            robot.step_rows([[err[0] / POS_SCALE, err[1] / POS_SCALE, err[2] / POS_SCALE, 0, 0, dyaw / ROT_SCALE,
                              robot.grip]])
            a2 = ref_along()
            prog = a - a2
            best_ref = min(best_ref, a2)
            if a2 - 0.012 < HV.FACE_HALF - 0.004:
                entered = True
            if prog < 0.3 * v:
                stall += 1
            else:
                stall = 0
            if stall >= 3:
                break
        if robot.ended:
            break
        a = ref_along()
        if a - 0.012 < TIP_DONE:
            robot.hold(6)
            if not robot.ended:
                log('no success at full depth; small extra push and hold')
                for k in range(6):
                    tcp_t, psi, _ = target(a - 0.002 * (k + 1), dp, dz)
                    p, y = robot.pose()
                    err = np.clip(tcp_t - p, -0.002, 0.002)
                    robot.step_rows([[err[0] / POS_SCALE, err[1] / POS_SCALE, err[2] / POS_SCALE, 0, 0, 0,
                                      robot.grip]])
                    if robot.ended:
                        break
                robot.hold(10)
            break
        tip = a - 0.012
        log('stall: try %d offset (%.4f, %.4f) tip along %.4f entered %s steps %d' % (
            si, dp, dz, tip, entered, robot.steps))
        if entered or tip < HV.FACE_HALF - 0.004:
            # jammed inside: wiggle yaw / lateral and keep pushing
            jam += 1
            if jam > 8:
                log('jammed repeatedly; back off 6 mm and retry with next offset')
                tcp_t, psi, _ = target(a + 0.006, dp, dz)
                robot.move_to(tcp_t, psi, max_lin=0.002, tol=0.0008, yaw_tol=0.004, max_iter=8, chunk=1)
                jam = 0
                si += 1
                continue
            wig = [(0.0003, 0, 0.006), (-0.0003, 0, -0.006), (0, 0.0003, 0), (0, -0.0003, 0)][jam % 4]
            tcp_t, psi, _ = target(a + 0.0015, dp + wig[0], dz + wig[1], wig[2])
            robot.move_to(tcp_t, psi, max_lin=0.0015, tol=0.0005, yaw_tol=0.003, max_iter=3, chunk=1)
            continue
        # blocked at the face: back off slightly, shift to the next offset, push again
        si += 1
        if si >= len(SEARCH):
            break
        dp, dz = SEARCH[si]
        for k in range(3):
            tcp_t, psi, _ = target(face_ref + 0.0015, dp, dz)
            p, y = robot.pose()
            err = tcp_t - p
            if np.max(np.abs(err)) < 0.0003:
                break
            err = np.clip(err, -0.002, 0.002)
            robot.step_rows([[err[0] / POS_SCALE, err[1] / POS_SCALE, err[2] / POS_SCALE, 0, 0,
                              float(np.clip(psi - y, -0.02, 0.02)) / ROT_SCALE, robot.grip]])
            if robot.ended:
                break
    log('push finished: best ref along %.4f, search index %d, iters %d' % (best_ref, si, total_iters))

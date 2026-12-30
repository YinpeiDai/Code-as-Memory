"""InsertPeg controller: watch the conditioning video, then grasp the same end of the same peg and
insert it into the same side of the box.

Pipeline
  1. observe; parse front RGB/depth/calibration and proprio state (defensive parsing).
  2. find the conditioning-video frames (reply images / artifact paths / run frames directory).
  3. segment box + pegs from front depth; decode (peg, grasped half, box side) from the video.
  4. grasp the half, lift, rotate, go to pre-insert pose on that side, push along the box axis.
"""
import glob
import json
import math
import os
import re
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import obsparse  # noqa: E402
import perception as P  # noqa: E402

OUT = '/workspace/output'
POS_SCALE, ROT_SCALE = 0.05, 0.5
OPEN, CLOSE = -1.0, 1.0
YAW_LO, YAW_HI, YAW_MID = -1.9, 3.0, 0.6
Z_SAFE = 0.20
Z_GRASP = 0.011
Z_HOLE = 0.040
PRE_ALONG = 0.165       # TCP distance from box centre at pre-insert
END_ALONG = 0.060       # TCP distance from box centre when fully inserted
GRASP_OFF = 0.025       # grasp at the centre of a peg half

T_TCP_CAM_R = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.]])   # wrist camera in TCP frame (from demos)
T_TCP_CAM_P = np.array([0.0465, -0.02, -0.0674])


# ====================================================================== logging
class Log:
    def __init__(self):
        os.makedirs(OUT, exist_ok=True)
        self.fh = open(os.path.join(OUT, 'insertpeg_log.txt'), 'a')
        self.t0 = time.time()

    def __call__(self, *a):
        s = f'[{time.time() - self.t0:7.1f}s] ' + ' '.join(str(x) for x in a)
        try:
            print(s, flush=True)
        except Exception:
            pass
        try:
            self.fh.write(s + '\n')
            self.fh.flush()
        except Exception:
            pass

    def dump(self, name, obj):
        try:
            with open(os.path.join(OUT, name), 'w') as fh:
                json.dump(obj, fh, indent=1, default=str)
        except Exception as e:
            self(f'dump {name} failed: {e}')


# ====================================================================== rotations
def rotvec_to_R(w):
    w = np.asarray(w, float)
    th = np.linalg.norm(w)
    if th < 1e-9:
        return np.eye(3)
    k = w / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * Kx + (1 - math.cos(th)) * Kx @ Kx


def R_to_rotvec(R):
    c = (np.trace(R) - 1) / 2
    c = min(1.0, max(-1.0, c))
    th = math.acos(c)
    if th < 1e-7:
        return np.zeros(3)
    if th > math.pi - 1e-4:
        # near pi: use eigen decomposition
        M = (R + np.eye(3)) / 2
        i = int(np.argmax(np.diag(M)))
        k = M[:, i] / math.sqrt(max(M[i, i], 1e-12))
        return k / np.linalg.norm(k) * th
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * math.sin(th))
    return w * th


def euler_xyz_to_R(e):
    cx, sx = math.cos(e[0]), math.sin(e[0])
    cy, sy = math.cos(e[1]), math.sin(e[1])
    cz, sz = math.cos(e[2]), math.sin(e[2])
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def Rz(y):
    c, s = math.cos(y), math.sin(y)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])


R_DOWN = np.diag([1., -1., -1.])  # Rx(pi)


def state_R(rot):
    Ra = rotvec_to_R(rot)
    if Ra[2, 2] < -0.8:
        return Ra
    Re = euler_xyz_to_R(rot)
    if Re[2, 2] < -0.8:
        return Re
    return Ra


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


# ====================================================================== robot
class EpisodeOver(Exception):
    pass


class Robot:
    def __init__(self, ctx, log):
        self.ctx, self.log = ctx, log
        self.pos = None
        self.R = None
        self.yaw_u = None   # unwrapped yaw
        self.fingers = np.array([0.04, 0.04])
        self.grip = OPEN
        self.ended = False
        self.success = None
        self.steps = 0
        self.max_steps = None
        self.last_reply = None
        self.n_calls = 0

    # ---------------------------------------------------------------- state
    def _update_from(self, rep):
        st = rep.state()
        if st is not None:
            self.pos = st['pos']
            self.R = state_R(st['rot'])
            yaw = math.atan2(self.R[1, 0], self.R[0, 0])
            if self.yaw_u is None:
                self.yaw_u = yaw
            else:
                self.yaw_u = self.yaw_u + wrap(yaw - self.yaw_u)
            self.fingers = st['fingers']
        for k in ('episode_ended', 'ended', 'done', 'terminated', 'truncated'):
            v = rep.flag(k)
            if v:
                self.ended = True
        for k in ('task_complete', 'success', 'is_success', 'succeeded'):
            v = rep.flag(k)
            if v is not None:
                self.success = v
                if v:
                    self.ended = True
        rem = rep.find_key(lambda k, v, p: ('remaining' in k) and isinstance(v, int) and not isinstance(v, bool))
        if isinstance(rem, int):
            self.remaining = rem
        return st

    def observe(self):
        raw = self.ctx.call('robomme_observe')
        self.n_calls += 1
        rep = obsparse.Reply(raw)
        self.last_reply = rep
        self._update_from(rep)
        return rep

    def status(self):
        try:
            raw = self.ctx.call('robomme_status')
            rep = obsparse.Reply(raw)
            self._update_from(rep)
            return rep
        except Exception as e:
            self.log('robomme_status failed', e)
            return None

    def send(self, rows):
        if self.ended:
            raise EpisodeOver()
        rows = [[float(max(-1.0, min(1.0, x))) for x in r] for r in rows]
        try:
            try:
                raw = self.ctx.call('robomme_step', actions=rows)
            except Exception as e0:
                msg = str(e0).lower()
                if any(k in msg for k in ('ended', 'no interactive', 'finished', 'closed')):
                    raise
                self.log('robomme_step error (retrying once):', str(e0)[:300])
                time.sleep(1.0)
                raw = self.ctx.call('robomme_step', actions=rows)
        except Exception as e:
            self.log('robomme_step error:', str(e)[:500])
            # check whether the episode ended
            try:
                self.status()
            except Exception:
                pass
            if 'ended' in str(e).lower() or 'no interactive' in str(e).lower() or 'finished' in str(e).lower():
                self.ended = True
            raise
        self.n_calls += 1
        rep = obsparse.Reply(raw)
        self.last_reply = rep
        st = self._update_from(rep)
        self.steps += len(rows)
        if st is None:
            # step reply without state: refresh from cached observation
            try:
                self.observe()
            except Exception as e:
                self.log('observe after step failed', e)
        if self.ended:
            self.log(f'episode ended after {self.steps} steps; success={self.success}')
            raise EpisodeOver()
        return rep

    # ---------------------------------------------------------------- motion
    def rot_cmd(self, yaw_target, max_w):
        """World-frame rotation command (rad) towards gripper-down with yaw_target (unwrapped)."""
        dy = yaw_target - self.yaw_u
        dy = max(-max_w, min(max_w, dy))
        yaw_now = math.atan2(self.R[1, 0], self.R[0, 0])
        Rdes = Rz(yaw_now) @ R_DOWN
        w = R_to_rotvec(Rdes @ self.R.T)
        w[2] = 0.0
        n = np.linalg.norm(w[:2])
        if n > 0.15:
            w[:2] *= 0.15 / n
        w[2] = dy
        return w

    def move(self, target, yaw=None, grip=None, vmax=0.02, wmax=0.08, tol=0.002, ytol=0.02,
             max_steps=120, chunk=4, label=''):
        """Closed-loop move of the TCP to target (x,y,z) and unwrapped yaw."""
        target = np.asarray(target, float)
        if grip is not None:
            self.grip = grip
        if yaw is None:
            yaw = self.yaw_u
        used = 0
        best = 1e9
        stall = 0
        while used < max_steps:
            e = target - self.pos
            d = float(np.linalg.norm(e))
            dy = yaw - self.yaw_u
            tilt = float(np.linalg.norm(R_to_rotvec(Rz(math.atan2(self.R[1, 0], self.R[0, 0])) @ R_DOWN @ self.R.T)[:2]))
            if d < tol and abs(dy) < ytol and tilt < 0.03:
                return True
            n_lin = max(1, int(math.ceil(d / vmax)))
            n_rot = max(1, int(math.ceil(abs(dy) / wmax)))
            n_tot = max(n_lin, n_rot)
            k = min(chunk, n_tot)
            if d < 4 * vmax and k > 2:
                k = 2
            dp = e / n_tot
            w = self.rot_cmd(self.yaw_u + dy / n_tot, wmax)
            row = list(dp / POS_SCALE) + list(w / ROT_SCALE) + [self.grip]
            self.send([row] * k)
            used += k
            if d < best - 0.0005:
                best = d
                stall = 0
            else:
                stall += k
            if stall > 12 and d < 0.03:
                self.log(f'move[{label}] stalled at d={d:.4f}')
                return False
        self.log(f'move[{label}] budget exhausted d={float(np.linalg.norm(target - self.pos)):.4f} dy={yaw - self.yaw_u:.3f}')
        return False

    def hold(self, n, grip=None):
        if grip is not None:
            self.grip = grip
        rows = []
        for _ in range(n):
            rows.append([0, 0, 0, 0, 0, 0, self.grip])
        self.send(rows)


# ====================================================================== scene acquisition
def load_bg():
    try:
        from PIL import Image
        return np.array(Image.open(os.path.join(HERE, 'front_bg.png')).convert('RGB')).astype(np.int16)
    except Exception:
        return None


BG = None


def front_likeness(img):
    """Mean abs difference to the static front background in the lower table rows (small = front camera)."""
    global BG
    if BG is None:
        BG = load_bg()
    if BG is None or img is None or np.shape(img) != BG.shape:
        return 1e9
    a = img.astype(np.int16)
    return float(np.abs(a[175:256] - BG[175:256]).mean())


def table_flatness(W):
    """Fraction of lower-image points (table) with |z| < 6 mm."""
    z = W[175:250, 20:236, 2]
    ok = np.isfinite(z)
    if ok.sum() < 100:
        return 0.0
    return float((np.abs(z[ok]) < 0.006).mean())


def candidate_extrinsics(M):
    """World->camera 3x4 candidates from a 3x4/4x4 matrix of unknown convention."""
    out = []
    if M is None:
        return out
    A = np.eye(4)
    if M.shape == (3, 4):
        A[:3] = M
    else:
        A = M.copy()
    flip = np.diag([1, -1, -1, 1.])
    for B in (A, np.linalg.inv(A)):
        out.append(B[:3])
        out.append((flip @ B)[:3])
    return out


def depth_candidates(rep):
    """Yield (label, HxW float array) depth candidates in the reply."""
    out = []
    for im in rep.images:
        if im['kind'] in ('depth', 'array') and np.ndim(im['arr']) >= 2:
            a = np.squeeze(np.asarray(im['arr'], float))
            if a.ndim == 2:
                out.append((im['label'] + f' #img{im["index"]}', a))
    for p in rep.paths:
        if 'depth' in p.lower():
            r = obsparse.load_array_file(p.replace('file://', ''))
            if isinstance(r, tuple):
                r = r[1]
            if isinstance(r, dict):
                for k, v in r.items():
                    if np.ndim(v) >= 2:
                        out.append((p + ':' + k, np.squeeze(np.asarray(v, float))))
            elif r is not None and np.ndim(r) >= 2:
                out.append((p, np.squeeze(np.asarray(r, float))))
    # inline arrays in json
    for pth, v in rep.find_all(lambda k, v, p: 'depth' in k and isinstance(v, list) and len(v) >= 64):
        try:
            a = np.asarray(v, float)
            if a.ndim >= 2:
                out.append(('/'.join(pth), np.squeeze(a)))
        except Exception:
            pass
    return out


def newest_run_images(rep, log, n=8):
    """Last resort: newest image files in the run frame dirs (current observation is the newest)."""
    from PIL import Image
    roots = ['/workspace/runtime/autonomous_controller/runs']
    if os.environ.get('INSERTPEG_TEST_RUNROOT'):
        roots = [os.environ['INSERTPEG_TEST_RUNROOT']]
    files = []
    for r in roots:
        for fp in glob.glob(os.path.join(r, '*', '**', '*.png'), recursive=True):
            try:
                files.append((os.path.getmtime(fp), fp))
            except Exception:
                pass
    files.sort(reverse=True)
    k = 0
    for _, fp in files[:n]:
        try:
            with open(fp, 'rb') as fh:
                kind, arr = obsparse._decode_image_bytes(fh.read())
            rep.images.append(dict(kind=kind, arr=arr, label=fp, index=2000 + k, mime=''))
            k += 1
        except Exception:
            pass
    log(f'loaded {k} newest run images')


def get_front(rep, log):
    """Return (rgb, wrist_rgb, W, valid, K, E, info)."""
    if not any(im['kind'] == 'rgb' for im in rep.images):
        n = rep.load_path_images()
        log(f'no inline rgb images; loaded {n} images from reply paths')
    if not any(im['kind'] == 'rgb' for im in rep.images):
        newest_run_images(rep, log)
    rgbs = [im for im in rep.images if im['kind'] == 'rgb' and np.shape(im['arr'])[:2] == (256, 256)]
    if not rgbs:
        rgbs = [im for im in rep.images if im['kind'] == 'rgb']
    if not rgbs:
        tiles = []
        for im in rep.images:
            if im['kind'] == 'rgb':
                tiles += split_tiles(im['arr'])
        rgbs = [dict(kind='rgb', arr=t, label='tile', index=900 + j, mime='') for j, t in enumerate(tiles)]
    front = None
    wrist = None
    # label-based
    for im in rgbs:
        lab = im['label'].lower()
        if 'front' in lab and front is None:
            front = im
        elif 'wrist' in lab and wrist is None:
            wrist = im
    scored = sorted(rgbs, key=lambda im: front_likeness(im['arr']))
    if front is None and scored:
        front = scored[0]
    if front is not None and front_likeness(front['arr']) > 40 and scored and front_likeness(scored[0]['arr']) < 25:
        front = scored[0]
    if wrist is None:
        others = [im for im in rgbs if im is not front]
        wrist = others[0] if others else None
    if front is None:
        raise RuntimeError('no front image in observation')
    rgb = front['arr']
    log(f'front image index {front["index"]} likeness {front_likeness(rgb):.1f}; {len(rgbs)} rgb images')
    Kp, Mp = rep.calib('front')
    Ks = [Kp] if Kp is not None else []
    Ks.append(P.FRONT_K)
    Es = []
    if Mp is not None:
        Es.extend(candidate_extrinsics(Mp[0]))
    Es.append(P.FRONT_E)
    best = None
    dcs = depth_candidates(rep)
    log(f'{len(dcs)} depth candidates: {[ (l[:60], np.shape(a)) for l, a in dcs]}')
    for lab, D in dcs:
        if D.shape != rgb.shape[:2]:
            continue
        med = np.median(D[D > 0]) if (D > 0).any() else 0
        scales = [0.001] if med > 20 else [1.0]
        if 'front' in lab.lower():
            pri = 0.02
        elif 'wrist' in lab.lower():
            pri = -0.5
        else:
            pri = 0.0
        for sc in scales:
            Dm = D * sc
            for flipname, Df in (('none', Dm), ('rot180', Dm[::-1, ::-1]), ('flipud', Dm[::-1]), ('fliplr', Dm[:, ::-1])):
                for K in Ks:
                    for E in Es:
                        try:
                            W = P.backproject(Df, K, E)
                        except Exception:
                            continue
                        fl = table_flatness(W) + pri + (0.01 if flipname == 'none' else 0)
                        if best is None or fl > best[0]:
                            best = (fl, W, Df > 0, K, E, f'{lab[:60]} scale={sc} flip={flipname}')
    if best is not None and best[0] > 0.6:
        log(f'front depth chosen: {best[5]} flatness={best[0]:.3f}')
        return rgb, (wrist['arr'] if wrist else None), best[1], best[2], best[3], best[4], 'depth'
    log('no usable front depth (best flatness %s); using pixel_to_position fallback' % (None if best is None else round(best[0], 3)))
    return rgb, (wrist['arr'] if wrist else None), None, None, Ks[0], Es[-1] if Mp is None else Es[-1], 'none'


def world_from_tool(ctx, rep, rgb, log, K, E):
    """Fallback: build world points with robomme_pixel_to_position on object-like pixels."""
    sid = rep.step_id()
    if sid is None:
        sid = 0
    H, Wd = rgb.shape[:2]
    W = np.full((H, Wd, 3), np.nan)
    bg = load_bg()

    def query(pix):
        for i in range(0, len(pix), 32):
            chunk = pix[i:i + 32]
            sel = [dict(camera='front', u=float(u) + 0.5, v=float(v) + 0.5) for v, u in chunk]
            try:
                raw = ctx.call('robomme_pixel_to_position', observation_step_id=int(sid), selections=sel, depth_window_radius=0)
            except Exception as ex:
                log('pixel_to_position failed', str(ex)[:300])
                return False
            r = obsparse.Reply(raw)
            pts = r.find_all(lambda k, v, p: obsparse.is_num_list(v, 3) and any(x in k for x in ('pos', 'world', 'point', 'xyz')))
            if len(pts) < len(chunk):
                pts = r.find_all(lambda k, v, p: obsparse.is_num_list(v, 3))
            for (v, u), (_, xyz) in zip(chunk, pts[:len(chunk)]):
                W[v, u] = xyz
        return True

    # coarse grid in the workspace area
    grid = [(v, u) for v in range(20, 175, 3) for u in range(4, 252, 3)]
    if bg is not None:
        diff = np.abs(rgb.astype(np.int16) - bg).max(-1)
        grid = [(v, u) for v, u in grid if diff[v, u] > 25] + [(v, u) for v, u in grid[::7]]
    ok = query(grid)
    if not ok:
        return None
    z = W[..., 2]
    obj = np.isfinite(z) & (z > 0.003) & (z < 0.2)
    from scipy import ndimage
    near = ndimage.binary_dilation(obj, iterations=4)
    dense = [(v, u) for v, u in zip(*np.where(near)) if not np.isfinite(W[v, u, 2])]
    log(f'pixel_to_position: coarse {len(grid)} pts, dense {len(dense)} pts')
    query(dense)
    # fill table elsewhere with plane
    Pz = P.plane_points(K, E, 0.0)
    miss = ~np.isfinite(W[..., 2])
    W[miss] = Pz[miss]
    return W


def split_tiles(arr):
    """256x256 RGB frames contained in arr (whole frame, or a grid of 256-px tiles, or a resized frame)."""
    a = np.asarray(arr)
    if a.ndim == 2:
        a = np.stack([a] * 3, -1)
    if a.ndim != 3 or a.shape[2] < 3:
        return []
    a = a[..., :3]
    if a.dtype != np.uint8:
        mx = float(np.nanmax(a)) if a.size else 0
        a = np.clip(a * (255.0 if mx <= 1.0 else 1.0), 0, 255).astype(np.uint8)
    H, W = a.shape[:2]
    if (H, W) == (256, 256):
        return [a]
    if H % 256 == 0 and W % 256 == 0 and H * W <= 256 * 256 * 8:
        return [a[i:i + 256, j:j + 256] for i in range(0, H, 256) for j in range(0, W, 256)]
    if abs(H - W) <= 2 and 128 <= H <= 1024:
        from PIL import Image
        return [np.array(Image.fromarray(a).resize((256, 256), Image.BILINEAR))]
    return []


def read_video_file(fp, max_frames=3000):
    """Frames (RGB uint8) from a video / gif / npy file."""
    out = []
    low = fp.lower()
    if low.endswith('.npy') or low.endswith('.npz'):
        z = np.load(fp, allow_pickle=False)
        arrs = [z[k] for k in z.files] if low.endswith('.npz') else [z]
        for a in arrs:
            if a.ndim == 4:
                out.extend(list(a[:max_frames]))
            elif a.ndim == 3 and a.shape[-1] in (3, 4):
                out.append(a)
        return out
    if low.endswith('.gif'):
        from PIL import Image, ImageSequence
        im = Image.open(fp)
        for fr in ImageSequence.Iterator(im):
            out.append(np.array(fr.convert('RGB')))
            if len(out) >= max_frames:
                break
        return out
    import cv2
    cap = cv2.VideoCapture(fp)
    while len(out) < max_frames:
        ok, fr = cap.read()
        if not ok:
            break
        out.append(fr[..., ::-1].copy())
    cap.release()
    return out


def gather_video(rep, cur_front, log):
    """Collect conditioning-video front frames in order."""
    from PIL import Image
    cands = []  # (sortkey, source, arr)
    # 1) images in reply beyond the current observation
    rgbs = [im for im in rep.images if im['kind'] == 'rgb']
    if len(rgbs) > 2:
        for j, im in enumerate(rgbs):
            for t, tile in enumerate(split_tiles(im['arr'])):
                cands.append(((0, j, 0, t), 'reply', tile, im['label']))
    # 2) files referenced by paths, and run frame dirs
    files = []
    dirs = set()
    for p in rep.paths:
        p = p.replace('file://', '')
        ap = p if os.path.isabs(p) else os.path.join('/workspace', p)
        if os.path.isdir(ap):
            dirs.add(ap)
        elif os.path.isfile(ap):
            if re.search(r'\.(png|jpg|jpeg)$', ap, re.I):
                files.append(ap)
            dirs.add(os.path.dirname(ap))
    roots = ['/workspace/runtime/autonomous_controller/runs']
    if os.environ.get('INSERTPEG_TEST_RUNROOT'):  # offline tests only
        roots = [os.environ['INSERTPEG_TEST_RUNROOT']]
    for r in roots:
        try:
            runs = sorted(glob.glob(os.path.join(r, '*')), key=lambda d: os.path.getmtime(d), reverse=True)
        except Exception:
            runs = []
        for d in runs[:3]:
            dirs.add(d)
    for d in list(dirs):
        try:
            for root, _, fs in os.walk(d):
                if 'experts' in root:
                    continue
                for fn in fs:
                    if re.search(r'\.(png|jpg|jpeg|mp4|avi|webm|gif|mkv|npy|npz)$', fn, re.I):
                        files.append(os.path.join(root, fn))
                if len(files) > 20000:
                    break
        except Exception:
            pass
    files = sorted(set(files))
    log(f'video search: {len(rgbs)} reply rgb images, {len(dirs)} dirs, {len(files)} image files')
    if files:
        log('sample files: ' + ' | '.join(files[:6]) + ' ... ' + ' | '.join(files[-3:]))

    def natkey(s):
        return [int(t) if t.isdigit() else t for t in re.split(r'(\d+)', s)]
    fl = []
    for fp in files:
        name = os.path.basename(fp).lower()
        if 'wrist' in name or 'depth' in name:
            continue
        fl.append(fp)
    # prefer files tagged as demo/video/conditioning
    tagged = [fp for fp in fl if re.search(r'demo|video|cond|reset|context', fp.lower())]
    if len(tagged) >= 4:
        fl = tagged
    fl = sorted(fl, key=natkey)
    vids = [fp for fp in fl if re.search(r'\.(mp4|avi|webm|gif|mkv|npy|npz)$', fp, re.I)]
    imgs = [fp for fp in fl if fp not in vids]
    for j, fp in enumerate(vids[:20]):
        try:
            for k, arr in enumerate(read_video_file(fp)):
                for t, tile in enumerate(split_tiles(arr)):
                    cands.append(((1, j, k, t), fp, tile, fp))
        except Exception as ex:
            log('video file read failed', fp, ex)
    for j, fp in enumerate(imgs[:4000]):
        try:
            arr = np.array(Image.open(fp).convert('RGB'))
        except Exception:
            continue
        for t, tile in enumerate(split_tiles(arr)):
            cands.append(((2, j, 0, t), fp, tile, fp))
    # keep only front-like frames; use one source group (reply / video files / image files)
    groups = {}
    for key, src, arr, lab in sorted(cands, key=lambda c: c[0]):
        if np.shape(arr) != (256, 256, 3):
            continue
        fl_ = front_likeness(arr)
        if fl_ < 30 or ('front' in str(lab).lower() and fl_ < 45):
            groups.setdefault(key[0], []).append((src, arr))
    if not groups:
        log('video: 0 front-like frames')
        return []
    sizes = {g: len(v) for g, v in groups.items()}
    g = max(sizes, key=lambda k: (sizes[k] >= 3, sizes[k] >= 20, -k))
    frames = groups[g]
    log(f'video: group sizes {sizes} -> using group {g} with {len(frames)} front-like frames')
    return [a for _, a in frames]


# ====================================================================== planning helpers
def choose_yaws(peg_axis, grasp_sign, ins_dir):
    """Return (yaw_grasp, yaw_insert) unwrapped, within joint-friendly range."""
    theta = math.atan2(peg_axis[1], peg_axis[0])
    head_world = -grasp_sign * np.asarray(peg_axis)   # from grasp point towards head
    u_ang = math.atan2(ins_dir[1], ins_dir[0])
    best = None
    for k in range(-3, 4):
        yg = theta + k * math.pi
        if not (YAW_LO <= yg <= YAW_HI):
            continue
        xg = np.array([math.cos(yg), math.sin(yg)])
        s = 1.0 if xg @ head_world > 0 else -1.0     # head along +x (s=1) or -x of gripper
        base = u_ang if s > 0 else u_ang + math.pi
        for m in range(-3, 4):
            yi = base + 2 * m * math.pi
            if not (YAW_LO <= yi <= YAW_HI):
                continue
            cost = abs(yi - yg) + 0.3 * (abs(yg - YAW_MID) + abs(yi - YAW_MID))
            if best is None or cost < best[0]:
                best = (cost, yg, yi)
    if best is None:
        yg = wrap(theta)
        return yg, wrap(u_ang)
    return best[1], best[2]


def wrist_inhand(rep, log):
    """In-hand peg offset measured from wrist depth (TCP frame). Returns dict or None."""
    try:
        dcs = depth_candidates(rep)
        Kw, _ = rep.calib('wrist')
        K = Kw if Kw is not None else P.FRONT_K
        best = None
        for lab, D in dcs:
            if D.shape != (256, 256):
                continue
            med = np.median(D[D > 0]) if (D > 0).any() else 0
            Dm = D * (0.001 if med > 20 else 1.0)
            v, u = np.mgrid[0:256, 0:256]
            Pc = np.stack([(u + 0.5 - K[0, 2]) / K[0, 0] * Dm, (v + 0.5 - K[1, 2]) / K[1, 1] * Dm, Dm], -1)
            T = Pc @ T_TCP_CAM_R.T + T_TCP_CAM_P
            m = (Dm > 0) & (np.abs(T[..., 1]) < 0.0085) & (T[..., 2] > -0.016) & (T[..., 2] < -0.004) & (np.abs(T[..., 0]) < 0.09)
            if m.sum() > 500 and (best is None or m.sum() > best[0]):
                Q = T[m]
                A = np.stack([np.ones(len(Q)), Q[:, 0]], 1)
                c = np.linalg.lstsq(A, Q[:, 1], rcond=None)[0]
                best = (int(m.sum()), dict(oy=float(c[0]), delta=float(math.atan(c[1])), oz=float(np.median(Q[:, 2]) + 0.01), n=int(m.sum()), src=lab[:60]))
        if best:
            log('in-hand (wrist):', best[1])
            return best[1]
    except Exception as e:
        log('wrist in-hand failed', e)
    return None


# ====================================================================== main task logic
class Task:
    def __init__(self, ctx, log):
        self.ctx, self.log = ctx, log
        self.rb = Robot(ctx, log)

    def perceive(self, first=False):
        rep = self.rb.observe()
        rgb, wrist, W, valid, K, E, how = get_front(rep, self.log)
        if W is None:
            W = world_from_tool(self.ctx, rep, rgb, self.log, K, E)
            valid = np.isfinite(W[..., 2]) if W is not None else None
        if W is None:
            self.log('falling back to plane geometry (no depth)')
            W = rgb_plane_world(rgb, K, E)
            valid = np.ones(rgb.shape[:2], bool)
        scene = P.segment_scene(W, rgb, valid)
        scene['colors'] = {i: P.peg_half_colors(W, rgb, p) for i, p in enumerate(scene['pegs'])}
        self.K, self.E = K, E
        self.Wcache = W
        return rep, rgb, W, scene

    def run(self):
        log = self.log
        st = self.rb.status()
        if st is not None:
            log('robomme_status summary:', json.dumps(st.summary(), default=str)[:3000])
            lim = st.find_key(lambda k, v, p: k in ('max_steps', 'step_limit', 'max_episode_steps') and isinstance(v, int))
            if lim:
                self.rb.max_steps = lim
        rep, rgb, W, scene = self.perceive(first=True)
        log.dump('first_observe_summary.json', rep.summary())
        log('instruction:', rep.instruction())
        log('state:', self.rb.pos, self.rb.yaw_u, self.rb.fingers)
        box = scene['box']
        log(f'box centre {np.round(box["center"], 4)} axis {np.round(box["axis"], 3)} dims {np.round(box["dims"], 3)}')
        for i, p in enumerate(scene['pegs']):
            log(f'peg {i}: c={np.round(p["center"], 4)} ax={np.round(p["axis"], 3)} len={p["length"]:.3f} n={p["npix"]} cols={scene["colors"][i]}')
        try:
            from PIL import Image
            Image.fromarray(rgb).save(os.path.join(OUT, 'front_initial.png'))
        except Exception:
            pass
        # ------------------------------------------------ video decoding
        decision = None
        try:
            frames = gather_video(rep, rgb, log)
            if len(frames) >= 3 and scene['pegs']:
                decision = P.analyse_video2(frames, rgb, scene, self.K, self.E, log=log)
        except Exception as e:
            log('video analysis failed:', e, traceback.format_exc()[-1500:])
        if decision is None:
            log('NO VIDEO DECISION -> heuristic guess')
            pi = 0
            if scene['pegs']:
                pi = int(np.argmin([np.linalg.norm(p['center'] - box['center']) for p in scene['pegs']]))
            decision = dict(peg_index=pi, grasp_sign=1, side=1)
        log('decision:', {k: v for k, v in decision.items() if k in ('peg_index', 'grasp_sign', 'side', 'conf_peg', 'end_scores', 'side_scores')})
        self.decision = decision
        self.scene = scene
        if not scene['pegs']:
            log('no pegs segmented; aborting')
            return
        peg = scene['pegs'][min(decision['peg_index'], len(scene['pegs']) - 1)]
        self.target_peg_center0 = peg['center'].copy()
        self.execute(peg, decision['grasp_sign'], decision['side'])

    # ---------------------------------------------------------------- execution
    def execute(self, peg, gsign, side):
        log, rb = self.log, self.rb
        box = self.scene['box']
        for attempt in range(3):
            ok = self.grasp(peg, gsign, side)
            if ok:
                break
            log(f'grasp attempt {attempt} failed; re-perceiving')
            rb.move([rb.pos[0], rb.pos[1], Z_SAFE], grip=OPEN, max_steps=30, label='retreat')
            _, rgb, W, scene = self.perceive()
            if not scene['pegs']:
                log('no pegs found on re-perception')
                continue
            d = [np.linalg.norm(p['center'] - self.target_peg_center0) for p in scene['pegs']]
            j = int(np.argmin(d))
            log(f're-perceived target peg {j} at {np.round(scene["pegs"][j]["center"], 4)} (moved {d[j]:.3f})')
            # keep the original axis orientation for the grasp sign
            p_new = scene['pegs'][j]
            if p_new['axis'] @ peg['axis'] < 0:
                p_new['axis'] = -p_new['axis']
            peg = p_new
            self.scene['box'] = scene['box'] if np.linalg.norm(scene['box']['center'] - box['center']) < 0.02 else box
        else:
            log('all grasp attempts failed')
            return
        self.insert(side)

    def grasp(self, peg, gsign, side):
        log, rb = self.log, self.rb
        box = self.scene['box']
        u = -side * box['axis']
        yg, yi = choose_yaws(peg['axis'], gsign, u)
        self.yaw_ins = yi
        G = peg['center'] + gsign * GRASP_OFF * peg['axis']
        # grasp height: peg lying flat -> centre 0.01; raised peg -> use its measured height
        zg = Z_GRASP
        try:
            Wc = self.Wcache
            m = peg['mask'] & np.isfinite(Wc[..., 2])
            pts = Wc[m]
            near = np.linalg.norm(pts[:, :2] - G, axis=1) < 0.02
            if near.sum() >= 5:
                ztop = float(np.percentile(pts[near, 2], 90))
                if ztop > 0.03:
                    zg = min(0.05, ztop - 0.01)
                    log(f'peg raised near grasp point (top z={ztop:.3f}); grasp z={zg:.3f}')
        except Exception as e:
            log('grasp height check failed', e)
        log(f'grasp: G={np.round(G, 4)} yaw_g={yg:.3f} yaw_i={yi:.3f} z={zg:.3f}')
        rb.move([G[0], G[1], Z_SAFE], yaw=yg, grip=OPEN, vmax=0.025, max_steps=90, label='above-peg')
        rb.move([G[0], G[1], 0.06], yaw=yg, grip=OPEN, vmax=0.02, max_steps=40, label='descend1')
        rb.move([G[0], G[1], zg], yaw=yg, grip=OPEN, vmax=0.008, tol=0.0015, max_steps=40, label='descend2')
        rb.hold(12, grip=CLOSE)
        rb.hold(3)
        f_closed = np.array(rb.fingers, float)
        log(f'fingers after close: {np.round(f_closed, 4)} pos {np.round(rb.pos, 4)}')
        rb.move([rb.pos[0], rb.pos[1], 0.08], grip=CLOSE, vmax=0.015, max_steps=30, label='lift1')
        rb.move([rb.pos[0], rb.pos[1], Z_SAFE], grip=CLOSE, vmax=0.025, max_steps=30, label='lift2')
        fs = float(np.sum(rb.fingers))
        log(f'fingers after lift: {np.round(rb.fingers, 4)}')
        if fs < 0.006:
            log('grasp seems empty (fingers closed)')
            rb.hold(8, grip=OPEN)
            return False
        return True

    def insert(self, side):
        log, rb = self.log, self.rb
        box = self.scene['box']
        ax = box['axis']
        C = box['center']
        n = np.array([-ax[1], ax[0]])
        u = -side * ax
        yi = self.yaw_ins
        # in-hand measurement (optional)
        # expert demos: push z = 0.0397 + oz (std 1 mm) where oz is the wrist-measured in-hand offset
        z_ins = Z_HOLE
        ih_ok = False
        try:
            rep = rb.observe()
            ih = wrist_inhand(rep, log)
            if ih and abs(ih['oz']) < 0.010 and abs(ih['oy']) < 0.006:
                z_ins = 0.0395 + float(np.clip(ih['oz'], -0.004, 0.009))
                ih_ok = True
        except Exception as e:
            log('in-hand step failed', e)
        log(f'insert: side={side} yaw={yi:.3f} z={z_ins:.4f}')

        def at(al, lat=0.0):
            p = C + side * al * ax + lat * n
            return p

        p_pre = at(PRE_ALONG)
        rb.move([p_pre[0], p_pre[1], Z_SAFE], yaw=yi, grip=CLOSE, vmax=0.025, wmax=0.08, max_steps=120, label='to-pre-high')
        rb.move([p_pre[0], p_pre[1], 0.08], yaw=yi, grip=CLOSE, vmax=0.02, max_steps=40, label='pre-desc1')
        rb.move([p_pre[0], p_pre[1], z_ins], yaw=yi, grip=CLOSE, vmax=0.008, tol=0.0015, max_steps=40, label='pre-desc2')
        rb.move([p_pre[0], p_pre[1], z_ins], yaw=yi, grip=CLOSE, vmax=0.004, tol=0.001, ytol=0.008, max_steps=15, label='pre-settle')
        offsets = [(0.0, 0.0), (0.002, 0.0), (-0.002, 0.0), (0.0, 0.002), (0.0, -0.002), (0.004, 0.0), (-0.004, 0.0),
                   (0.002, 0.002), (-0.002, 0.002), (0.002, -0.002), (-0.002, -0.002), (0.006, 0.0), (-0.006, 0.0)]
        if not ih_ok:
            # peg pose in hand unknown (e.g. tilted grasp): also try higher pushes early
            offsets = offsets[:3] + [(0.0, 0.005), (0.0, 0.008), (0.0, 0.011), (0.003, 0.008), (-0.003, 0.008)] + offsets[3:]
        for oi, (lat, dzz) in enumerate(offsets):
            res = self.push(at, lat, z_ins + dzz, yi, side)
            if res == 'done':
                break
            log(f'push attempt {oi} ({lat:+.3f},{dzz:+.3f}) -> {res}; backing off')
            p = at(PRE_ALONG - 0.02)
            rb.move([p[0], p[1], z_ins + dzz], yaw=yi, grip=CLOSE, vmax=0.006, max_steps=25, label='backoff')
        # hold at the end
        log('insertion finished without episode end; holding')
        for _ in range(4):
            rb.hold(10, grip=CLOSE)

    def push(self, at, lat, z, yi, side):
        """Push the peg along the hole axis. Returns 'done' or 'blocked'."""
        rb, log = self.rb, self.log
        box = self.scene['box']
        C, ax = box['center'], box['axis']
        p = at(PRE_ALONG - 0.02, lat)
        rb.move([p[0], p[1], z], yaw=yi, grip=CLOSE, vmax=0.006, tol=0.0015, ytol=0.01, max_steps=25, label='align')
        along_prev = side * (rb.pos[:2] - C) @ ax
        stall = 0
        step_len = 0.004
        for it in range(80):
            al = side * (rb.pos[:2] - C) @ ax
            if al <= END_ALONG:
                log(f'reached end along={al:.4f}')
                return 'done'
            tgt_al = max(END_ALONG - 0.003, al - step_len)
            tgt = at(tgt_al, lat)
            e = np.array([tgt[0], tgt[1], z]) - rb.pos
            w = rb.rot_cmd(yi, 0.05)
            row = list(e / POS_SCALE) + list(w / ROT_SCALE) + [CLOSE]
            rb.send([row, row] if al > 0.135 else [row])
            al_new = side * (rb.pos[:2] - C) @ ax
            prog = al - al_new
            if prog < 0.0008:
                stall += 1
            else:
                stall = 0
            if it % 5 == 0:
                lat_now = (rb.pos[:2] - C) @ np.array([-ax[1], ax[0]])
                log(f'push it={it} along={al_new:.4f} lat={lat_now:+.4f} z={rb.pos[2]:.4f} prog={prog * 1000:.1f}mm fingers={np.round(rb.fingers, 4)}')
            if stall >= 6:
                log(f'push stalled at along={al_new:.4f}')
                if al_new < 0.10:
                    # inside the hole but stuck: small wiggle then continue
                    for dyaw in (0.02, -0.02):
                        w = rb.rot_cmd(yi + dyaw, 0.03)
                        rb.send([[0, 0, 0] + list(w / ROT_SCALE) + [CLOSE]] * 2)
                    stall = 0
                    step_len = 0.003
                    if al_new < 0.075:
                        return 'done'
                    continue
                return 'blocked'
        return 'blocked'


def rgb_plane_world(rgb, K, E):
    """Very rough world points without depth: table plane, box top plane for tan pixels, peg plane otherwise."""
    bg = load_bg()
    Pz0 = P.plane_points(K, E, 0.0)
    Pzp = P.plane_points(K, E, 0.02)
    Pzb = P.plane_points(K, E, P.BOX_H)
    W = Pz0.copy()
    a = rgb.astype(int)
    if bg is not None:
        diff = np.abs(a - bg).max(-1) > 40
    else:
        diff = np.zeros(rgb.shape[:2], bool)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    tan_top = (r > 190) & (g > 150) & (r - b > 60) & diff
    W[diff] = Pzp[diff]
    W[diff, 2] = 0.02
    W[tan_top] = Pzb[tan_top]
    W[tan_top, 2] = P.BOX_H
    return W


def main(ctx):
    log = Log()
    log('InsertPeg controller start')
    t = Task(ctx, log)
    try:
        t.run()
    except EpisodeOver:
        log('episode over; success flag:', t.rb.success)
    except Exception as e:
        log('controller exception:', repr(e), traceback.format_exc()[-3000:])
        # never crash: hold position briefly if still possible
        try:
            if not t.rb.ended:
                t.rb.hold(2)
        except Exception:
            pass
    log(f'done; steps={t.rb.steps} calls={t.rb.n_calls} ended={t.rb.ended} success={t.rb.success}')

"""VideoUnmaskSwap controller (environment 2, plus_* tools).

1. Load the conditioning video (front + wrist RGB frames) from the run's frames directory.
2. track2.analyse: detect cubes, initialise one container track per cube, track the
   randomly wandering containers through the video.
3. Keep tracking live (robot waits at home, zero-action steps) until the containers stop.
4. Refine target positions / yaw from the home wrist view; pick the targets in the order
   of the instruction (put each back except the last). Lift check: the revealed cube
   colour; on a mismatch swap labels and try again.
"""
import base64
import io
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
import track2 as T  # noqa: E402

VERSION = 'vus2-v1'
OUT_DIR = os.environ.get('VUS_OUT_DIR', '/workspace/output')
LOG_PATH = os.path.join(OUT_DIR, 'vus_log.txt')
RUNS_DIR = os.environ.get('VUS_RUNS_DIR', '/workspace/runtime/autonomous_controller/runs')

HOME_TCP = np.array([-0.0605, 0.0, 0.5211])
# wrist camera extrinsic (world -> camera) with the robot at the home pose (identical in all demos)
WRIST_EXT_HOME = np.array([[9.2236354e-05, -1.0, -1.4671241e-07, 2.0002382e-02],
                           [-9.9999994e-01, -9.2236369e-05, 9.6440315e-05, -1.4056653e-02],
                           [-9.6440315e-05, 1.3781755e-07, -9.9999994e-01, 5.8849764e-01]])
# container centre (wrist cluster) minus expert's measured TCP at grasp, in x (demos: +6.8 mm)
GRASP_DX = -0.0060

APPROACH_Z = 0.20
GRASP_Z = 0.062
LIFT_Z = 0.17
PLACE_Z = 0.071
SETTLE_MIN_STEPS = 12
SETTLE_MAX_STEPS = 170
SETTLE_QUIET = 4

COLORS = ('red', 'green', 'blue', 'yellow', 'orange', 'purple', 'white', 'black', 'pink', 'cyan',
          'brown', 'magenta', 'gray', 'grey')

_t0 = time.time()


def log(*a):
    s = ' '.join(str(x) for x in a)
    line = f'[{VERSION} {time.time() - _t0:7.1f}s] {s}'
    try:
        print(line, flush=True)
    except Exception:
        pass
    try:
        os.makedirs(OUT_DIR, exist_ok=True)
        with open(LOG_PATH, 'a') as fh:
            fh.write(line + '\n')
    except Exception:
        pass


# ----------------------------------------------------------------------------- MCP reply helpers

def parse_reply(res):
    meta = {}
    images = []
    if not isinstance(res, dict):
        return meta, images
    sc = res.get('structuredContent')
    if isinstance(sc, dict):
        meta = dict(sc)
    texts = []
    for b in res.get('content', []) or []:
        if not isinstance(b, dict):
            continue
        if b.get('type') == 'text':
            try:
                v = json.loads(b.get('text', ''))
                texts.append(v)
            except Exception:
                texts.append({'_text': b.get('text', '')})
        elif b.get('type') == 'image':
            images.append(b)
    if not meta and texts:
        meta = texts[0] if isinstance(texts[0], dict) else {'_value': texts[0]}
        if len(texts) > 1:
            meta = dict(meta)
            meta['_more_text'] = texts[1:]
    if not isinstance(meta, dict):
        meta = {'_value': meta}
    return meta, images


def decode_block(block):
    """Decode an image block -> ('rgb', array) | ('depth', array) | (None, None)."""
    from PIL import Image
    try:
        data = base64.b64decode(block.get('data', ''))
        im = Image.open(io.BytesIO(data))
        im.load()
    except Exception:
        return None, None
    try:
        if im.mode in ('I;16', 'I;16B', 'I;16L', 'I', 'F'):
            return 'depth', np.asarray(im).astype(np.float32)
        if im.mode == 'L':
            return 'gray', np.asarray(im)
        if im.mode != 'RGB':
            im = im.convert('RGB')
        a = np.asarray(im, dtype=np.uint8)
        if a.shape[:2] != (256, 256):
            im = im.resize((256, 256), Image.BILINEAR)
            a = np.asarray(im, dtype=np.uint8)
        return 'rgb', a
    except Exception:
        return None, None


def walk(obj, path=''):
    yield path, obj
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from walk(v, f'{path}/{k}')
    elif isinstance(obj, list):
        if len(obj) <= 64 or not all(isinstance(v, (int, float)) for v in obj[:64]):
            for i, v in enumerate(obj[:2000]):
                yield from walk(v, f'{path}[{i}]')


def numeric_lists(meta):
    out = []
    for p, v in walk(meta):
        if isinstance(v, list) and len(v) >= 2 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
            out.append((p, [float(x) for x in v]))
        elif isinstance(v, dict):
            ks = [k for k in ('x', 'y', 'z') if k in v]
            if len(ks) == 3 and all(isinstance(v[k], (int, float)) for k in ks):
                out.append((p + '{xyz}', [float(v['x']), float(v['y']), float(v['z'])]))
    return out


def get_by_path(meta, path):
    for p, v in numeric_lists(meta):
        if p == path:
            return v
    return None


def rotvec_to_R(v):
    v = np.asarray(v, float)
    th = float(np.linalg.norm(v))
    if th < 1e-9:
        return np.eye(3)
    k = v / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def euler_to_R(e):
    rx, ry, rz = e
    cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def quat_to_R(q, order):
    if order == 'wxyz':
        w, x, y, z = q
    else:
        x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


class StateReader:
    """Locate TCP position / orientation / fingers in unknown replies (8-D state expected)."""

    def __init__(self):
        self.pos_path = None
        self.pos_off = 0
        self.rot_kind = None     # 'rotvec' | 'euler' | 'wxyz' | 'xyzw'
        self.rot_off = None
        self.rot_path = None
        self.fing_path = None
        self.fing_off = None
        self.fing_kind = None
        self.offset = np.zeros(3)
        self.home = None

    def calibrate(self, meta):
        cands = []
        for p, L in numeric_lists(meta):
            pl = p.lower()
            for i in range(0, len(L) - 2):
                d = np.abs(np.array(L[i:i + 3]) - HOME_TCP)
                if d[0] < 0.03 and d[1] < 0.03 and d[2] < 0.04:
                    score = d.sum()
                    if any(k in pl for k in ('state', 'tcp', 'eef', 'ee_', 'pose', 'end_effector', 'proprio')):
                        score -= 1.0
                    if any(k in pl for k in ('target', 'action', 'command', 'limit')):
                        score += 0.5
                    if i == 0:
                        score -= 0.1
                    cands.append((score, p, i, L))
        if not cands:
            for p, L in numeric_lists(meta):
                pl = p.lower()
                if not any(k in pl for k in ('state', 'tcp', 'eef', 'ee', 'pose', 'end_effector', 'proprio')):
                    continue
                for i in range(0, len(L) - 2):
                    if abs(L[i + 1]) < 0.03 and abs(L[i + 2] - HOME_TCP[2]) < 0.06 and abs(L[i]) < 1.5:
                        cands.append((1.0, p, i, L))
            if cands:
                _, p, i, L = cands[0]
                self.offset = HOME_TCP - np.array(L[i:i + 3])
                self.offset[1] = 0.0
                log(f'state: using offset frame, offset={np.round(self.offset, 3).tolist()}')
        if not cands:
            log('state: no TCP-like triple found near home pose')
            return False
        cands.sort(key=lambda c: c[0])
        _, p, i, L = cands[0]
        self.pos_path, self.pos_off = p, i
        self.home = np.array(L[i:i + 3]) + self.offset
        log(f'state: tcp at {p}[{i}] = {np.round(L[i:i + 3], 4).tolist()} (cands {len(cands)}) list={np.round(L, 4).tolist()[:12]}')
        rest = L[i + 3:]
        if len(rest) >= 3 and abs(np.linalg.norm(rest[:3]) - math.pi) < 0.15:
            self.rot_kind, self.rot_off, self.rot_path = 'rotvec', i + 3, p
        elif len(rest) >= 4 and abs(np.linalg.norm(rest[:4]) - 1) < 0.02:
            q = rest[:4]
            if abs(q[0]) < 0.1:
                self.rot_kind, self.rot_off, self.rot_path = 'wxyz', i + 3, p
            else:
                self.rot_kind, self.rot_off, self.rot_path = 'xyzw', i + 3, p
        if self.rot_kind is None:
            for p2, L2 in numeric_lists(meta):
                pl = p2.lower()
                if len(L2) == 3 and abs(np.linalg.norm(L2) - math.pi) < 0.15 and any(k in pl for k in ('rot', 'axis', 'orient', 'ee', 'tcp', 'pose')):
                    self.rot_kind, self.rot_off, self.rot_path = 'rotvec', 0, p2
                    break
                if len(L2) == 4 and abs(np.linalg.norm(L2) - 1) < 0.02 and any(k in pl for k in ('quat', 'orient', 'rot')):
                    self.rot_kind, self.rot_off, self.rot_path = ('wxyz' if abs(L2[0]) < 0.1 else 'xyzw'), 0, p2
                    break
        log(f'state: rotation {self.rot_kind} at {self.rot_path}[{self.rot_off}]')
        best = None
        for p2, L2 in numeric_lists(meta):
            pl = p2.lower()
            bonus = -1.0 if any(k in pl for k in ('finger', 'gripper', 'grip')) else 0.0
            if p2 == self.pos_path:
                bonus -= 0.5
            for j in range(len(L2) - 1):
                if abs(L2[j] - 0.04) < 0.004 and abs(L2[j + 1] - 0.04) < 0.004:
                    if best is None or bonus < best[0]:
                        best = (bonus, p2, j, 'pair')
        if best:
            _, self.fing_path, self.fing_off, self.fing_kind = best
        log(f'state: fingers {self.fing_kind} at {self.fing_path}[{self.fing_off}]')
        return True

    def pos(self, meta):
        if self.pos_path is None:
            return None
        L = get_by_path(meta, self.pos_path)
        if L is None or len(L) < self.pos_off + 3:
            return None
        return np.array(L[self.pos_off:self.pos_off + 3]) + self.offset

    def R(self, meta, kind=None):
        kind = kind or self.rot_kind
        if kind is None:
            return None
        L = get_by_path(meta, self.rot_path)
        if L is None:
            return None
        try:
            if kind == 'rotvec':
                return rotvec_to_R(L[self.rot_off:self.rot_off + 3])
            if kind == 'euler':
                return euler_to_R(L[self.rot_off:self.rot_off + 3])
            return quat_to_R(L[self.rot_off:self.rot_off + 4], kind)
        except Exception:
            return None

    def yaw(self, meta, kind=None):
        R = self.R(meta, kind)
        if R is None:
            return None
        return math.atan2(R[1, 0], R[0, 0])

    def fingers(self, meta):
        if self.fing_path is None:
            return None
        L = get_by_path(meta, self.fing_path)
        if L is None:
            return None
        try:
            return 0.5 * (L[self.fing_off] + L[self.fing_off + 1])
        except Exception:
            return None


# ----------------------------------------------------------------------------- video loading

def natural_key(s):
    return [int(t) if t.isdigit() else t for t in re.split(r'(\d+)', s)]


def load_rgb_file(path):
    from PIL import Image
    try:
        im = Image.open(path)
        im.load()
        if im.mode in ('I;16', 'I;16B', 'I;16L', 'I', 'F', 'L'):
            return None
        im = im.convert('RGB')
        if im.size != (256, 256):
            im = im.resize((256, 256), Image.BILINEAR)
        return np.asarray(im, dtype=np.uint8)
    except Exception:
        return None


def load_depth_file(path):
    from PIL import Image
    try:
        if path.lower().endswith('.npy'):
            a = np.load(path)
        else:
            im = Image.open(path)
            im.load()
            if im.mode not in ('I;16', 'I;16B', 'I;16L', 'I', 'F'):
                return None
            a = np.asarray(im)
        a = np.asarray(a, np.float32)
        if a.ndim == 3:
            a = a[..., 0]
        if a.shape != (256, 256):
            return None
        return a
    except Exception:
        return None


def depth_is_front(d):
    """Front camera depth has a strong top-bottom gradient; home wrist depth is flat."""
    d = T.depth_to_m(d)
    return abs(float(np.median(d[:40])) - float(np.median(d[-40:]))) > 0.15


def frame_time(name):
    m = re.search(r'step[_-]?(\d+)', name)
    if m:
        return int(m.group(1))
    m = re.search(r'frame[_-]?(\d+)', name)
    if m:
        return int(m.group(1))
    nums = re.findall(r'\d+', name)
    return int(nums[-1]) if nums else None


def list_frame_files():
    files = []
    if not os.path.isdir(RUNS_DIR):
        return files
    for root, dirs, fs in os.walk(RUNS_DIR):
        for fn in fs:
            if fn.lower().endswith(('.png', '.jpg', '.jpeg', '.webp', '.npy')):
                files.append(os.path.join(root, fn))
    return files


def collect_video_from_files(files):
    """Group image files into ordered front / wrist demo sequences.

    Returns (fronts, wrists, times, info) or None.
    """
    if not files:
        return None
    # choose the run directory with most frame files (only our own run is expected)
    by_run = {}
    for p in files:
        rel = os.path.relpath(p, RUNS_DIR)
        run = rel.split(os.sep)[0]
        by_run.setdefault(run, []).append(p)
    run = max(by_run, key=lambda r: (len(by_run[r]), max(os.path.getmtime(x) for x in by_run[r])))
    files = by_run[run]
    entries = []
    dentries = []
    for p in files:
        name = os.path.basename(p).lower()
        if 'depth' in name:
            cam = 'wrist' if 'wrist' in name else ('front' if 'front' in name else None)
            if 'exec' not in name:
                dentries.append((p, cam, frame_time(name)))
            continue
        if 'seg' in name or 'mask' in name or name.endswith('.npy'):
            continue
        cam = 'wrist' if 'wrist' in name else ('front' if ('front' in name or 'third' in name or 'base' in name) else None)
        phase = 'exec' if ('exec' in name or 'step_reply' in name) else (
            'demo' if any(k in name for k in ('demo', 'video', 'reset', 'cond')) else None)
        entries.append((p, name, cam, phase, frame_time(name)))
    demo = [e for e in entries if e[3] == 'demo']
    if len(demo) < 10:
        demo = [e for e in entries if e[3] != 'exec']
    if len(demo) < 10:
        return None
    log(f'video files: run={run} demo-candidates={len(demo)} sample={[e[1] for e in sorted(demo, key=lambda e: natural_key(e[1]))[:3]]}')
    have_cam = any(e[2] for e in demo)
    if have_cam:
        fr = [e for e in demo if e[2] == 'front']
        wr = [e for e in demo if e[2] == 'wrist']
        if not fr:
            fr = [e for e in demo if e[2] != 'wrist']
    else:
        fr, wr = demo, []
    key = lambda e: (e[4] if e[4] is not None else 0, natural_key(e[1]))
    fr.sort(key=key)
    wr.sort(key=key)
    fronts, times, keep = [], [], []
    for e in fr:
        a = load_rgb_file(e[0])
        if a is not None:
            fronts.append(a)
            times.append(e[4])
            keep.append(e)
    if not have_cam and fronts:
        # unknown camera: split by similarity to the first frame
        ref = fronts[0].astype(np.int16)
        sim = [float(np.abs(f.astype(np.int16) - ref).mean()) for f in fronts]
        thr = 40.0
        idx_f = [i for i, s in enumerate(sim) if s < thr]
        fronts = [fronts[i] for i in idx_f]
        times = [times[i] for i in idx_f]
        keep = [keep[i] for i in idx_f]
    wmap = {}
    for e in wr:
        if e[4] is not None:
            wmap.setdefault(e[4], e[0])
    wrists = []
    nw = 0
    for e, t in zip(keep, times):
        a = None
        if t is not None and t in wmap:
            a = load_rgb_file(wmap[t])
        wrists.append(a)
        nw += a is not None
    fd, wd = None, None
    nfd = nwd = 0
    if dentries and all(t is not None for t in times):
        dmap = {}
        for p, cam, t in dentries:
            if cam is not None and t is not None:
                dmap.setdefault((cam, t), p)
        if dmap:
            fd, wd = [], []
            for t, w in zip(times, wrists):
                a = load_depth_file(dmap[('front', t)]) if ('front', t) in dmap else None
                b = load_depth_file(dmap[('wrist', t)]) if (('wrist', t) in dmap and w is not None) else None
                fd.append(a)
                wd.append(b)
                nfd += a is not None
                nwd += b is not None
            if nfd == 0:
                fd = None
            if nwd == 0:
                wd = None
    if any(t is None for t in times) or len(set(times)) != len(times):
        times = list(range(len(fronts)))
    info = {'run': run, 'n_front': len(fronts), 'n_wrist': nw, 'n_front_depth': nfd, 'n_wrist_depth': nwd,
            'depth_files': len(dentries)}
    return fronts, wrists, times, info, fd, wd


def collect_video_from_images(images):
    rgbs = []
    for b in images:
        k, a = decode_block(b)
        if k == 'rgb':
            rgbs.append(a)
    if len(rgbs) < 10:
        return None
    ref = rgbs[0].astype(np.int16)
    isf = [float(np.abs(a.astype(np.int16) - ref).mean()) < 40.0 for a in rgbs]
    fr = [a for a, f in zip(rgbs, isf) if f]
    wr_all = [a for a, f in zip(rgbs, isf) if not f]
    wr = wr_all if len(wr_all) == len(fr) else [None] * len(fr)
    return fr, wr, list(range(len(fr))), {'source': 'reply images'}, None, None


def resolve(p):
    if os.path.isabs(p):
        return p
    for base in ('/workspace', os.getcwd(), RUNS_DIR):
        q = os.path.join(base, p)
        if os.path.exists(q):
            return q
    return os.path.join('/workspace', p)


def extra_image_blocks(meta):
    """Image blocks referenced by path in the JSON (if the reply carries no image blocks)."""
    out = []
    for p, v in walk(meta):
        if isinstance(v, str) and re.search(r'\.(png|jpe?g)$', v.lower()) and 'depth' not in v.lower() and 'depth' not in p.lower():
            q = resolve(v)
            if os.path.exists(q):
                with open(q, 'rb') as fh:
                    out.append({'type': 'image', 'data': base64.b64encode(fh.read()).decode()})
    return out[:4]


def _decode_depth_value(v):
    from PIL import Image
    if isinstance(v, str):
        if re.search(r'\.(png|npy|tiff?)$', v.lower()):
            return load_depth_file(resolve(v))
        if len(v) > 1000:
            data = base64.b64decode(v.split(',', 1)[-1])
            try:
                im = Image.open(io.BytesIO(data))
                im.load()
                if im.mode in ('I;16', 'I;16B', 'I;16L', 'I', 'F'):
                    return np.asarray(im).astype(np.float32)
            except Exception:
                try:
                    a = np.load(io.BytesIO(data))
                    return np.asarray(a, np.float32).reshape(256, 256)
                except Exception:
                    return None
    if isinstance(v, list) and len(v) == 256 and isinstance(v[0], list):
        a = np.asarray(v, np.float32)
        if a.ndim == 3:
            a = a[..., 0]
        return a if a.shape == (256, 256) else None
    return None


def depth_from_meta(meta):
    fd = wd = None
    for p, v in walk(meta):
        pl = p.lower()
        if 'depth' not in pl and not (isinstance(v, str) and 'depth' in v.lower()[-40:]):
            continue
        if not isinstance(v, (str, list)):
            continue
        a = _decode_depth_value(v)
        if a is None or a.shape != (256, 256):
            continue
        key = pl + ' ' + (v.lower()[-60:] if isinstance(v, str) else '')
        if 'wrist' in key and wd is None:
            wd = a
        elif 'front' in key and fd is None:
            fd = a
        elif depth_is_front(a) and fd is None:
            fd = a
        elif wd is None:
            wd = a
    return fd, wd


def collect_video_from_json(files):
    """Reset reply saved as JSON with image blocks."""
    best = None
    for p in files:
        try:
            if os.path.getsize(p) < 200000 or os.path.getsize(p) > 400 * 1024 * 1024:
                continue
            with open(p) as fh:
                d = json.load(fh)
        except Exception:
            continue
        blocks = []
        for _, v in walk(d):
            if isinstance(v, dict) and v.get('type') == 'image' and isinstance(v.get('data'), str):
                blocks.append(v)
        if len(blocks) >= 20 and (best is None or len(blocks) > len(best)):
            best = blocks
    if best is None:
        return None
    return collect_video_from_images(best)


# ----------------------------------------------------------------------------- robot

def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class Robot:
    def __init__(self, ctx):
        self.ctx = ctx
        self.state = StateReader()
        self.meta = {}
        self.images = []
        self.front = None
        self.wrist = None
        self.depths = []
        self.front_d = None
        self.wrist_d = None
        self.ended = False
        self.complete = False
        self.steps = 0
        self.remaining = None
        self.grip_close = 1.0
        self.grip_cmd = -1.0
        self.est_pos = HOME_TCP.copy()
        self.yaw_ok = True
        self.yaw_sign = 1.0
        self.front_ref = None   # video front frame to tell front from wrist
        self.wrist_ref = None
        self.calls = 0
        self._obs_note = False

    # --- replies
    def _ingest(self, meta, images):
        if meta:
            self.meta = meta
            self._update_flags(meta)
        if meta and not images:
            try:
                images = extra_image_blocks(meta)
            except Exception:
                images = []
        if images:
            rgbs, depths = [], []
            for b in images:
                k, a = decode_block(b)
                if k == 'rgb':
                    rgbs.append(a)
                elif k == 'depth':
                    depths.append(a)
            if rgbs:
                self.front, self.wrist = self._assign(rgbs)
            self.depths = depths
            self.front_d = self.wrist_d = None
            try:
                for d in depths[:2]:
                    if d.shape[:2] != (256, 256):
                        continue
                    if depth_is_front(d) and self.front_d is None:
                        self.front_d = d
                    elif self.wrist_d is None:
                        self.wrist_d = d
            except Exception:
                self.front_d = self.wrist_d = None
            self.images = images
        if meta and (self.front_d is None or self.wrist_d is None):
            try:
                fd, wd = depth_from_meta(meta)
                if self.front_d is None and fd is not None:
                    self.front_d = fd
                if self.wrist_d is None and wd is not None:
                    self.wrist_d = wd
            except Exception:
                pass

    def _assign(self, rgbs):
        if len(rgbs) == 1:
            return rgbs[0], self.wrist
        a, b = rgbs[0], rgbs[1]
        if self.front_ref is not None:
            da = float(np.abs(a.astype(np.int16) - self.front_ref).mean())
            db = float(np.abs(b.astype(np.int16) - self.front_ref).mean())
            if db + 5.0 < da:
                return b, a
        return a, b

    def _update_flags(self, meta):
        for p, v in walk(meta):
            pl = p.lower()
            last = pl.rsplit('/', 1)[-1]
            if last in ('episode_ended', 'terminated', 'truncated', 'done') and v is True:
                self.ended = True
            if last in ('task_complete', 'success') and v is True:
                self.complete = True
            if isinstance(v, (int, float)) and not isinstance(v, bool) and 'remaining' in last and 'step' in pl:
                self.remaining = v

    def observe(self):
        self.calls += 1
        res = self.ctx.call('plus_observe')
        meta, images = parse_reply(res)
        self._ingest(meta, images)
        return meta

    def step(self, rows, need_obs=True):
        if self.ended:
            return False
        rows = [[float(max(-1.0, min(1.0, x))) for x in r] for r in rows]
        if self.remaining is not None and self.remaining <= 0:
            self.ended = True
            return False
        try:
            self.calls += 1
            res = self.ctx.call('plus_step', actions=rows)
        except Exception as e:
            log('step error', repr(e)[:300])
            if 'ended' in str(e).lower() or 'episode' in str(e).lower():
                self.ended = True
            try:
                self.observe()
            except Exception:
                pass
            return False
        self.steps += len(rows)
        meta, images = parse_reply(res)
        self._ingest(meta, images)
        for r in rows:
            self.est_pos = self.est_pos + np.array(r[:3]) * 0.05 * 0.9
        if need_obs and not self.ended:
            has_state = self.state.pos_path is not None and self.state.pos(meta) is not None
            n_rgb = sum(1 for b in images if decode_block(b)[0] == 'rgb') if images else 0
            if not has_state or n_rgb < 2:
                try:
                    self.observe()
                    if not self._obs_note:
                        log(f'step reply: state={has_state} rgb={n_rgb}; using plus_observe after steps')
                        self._obs_note = True
                except Exception as e:
                    log('observe after step failed', repr(e)[:200])
        return True

    def pos(self):
        p = self.state.pos(self.meta)
        return p

    def yaw(self):
        y = self.state.yaw(self.meta)
        return None if y is None else self.yaw_sign * y

    def fingers(self):
        return self.state.fingers(self.meta)

    def calibrate_gripper(self):
        f0 = self.fingers()
        if f0 is None:
            log('gripper calib: no finger reading; trusting doc (+1 closes)')
            return
        log(f'gripper: fingers at start {f0:.4f}; doc: +1 closes')

    def calibrate_yaw(self):
        """Rotate +0.2 rad at home and check which orientation interpretation follows."""
        if self.state.rot_kind is None:
            log('yaw calib: no orientation in state; yaw control disabled')
            self.yaw_ok = False
            return
        kinds = [self.state.rot_kind] + [k for k in ('rotvec', 'euler') if k != self.state.rot_kind]
        if self.state.rot_kind in ('wxyz', 'xyzw'):
            kinds = [self.state.rot_kind]
        y0 = {k: self.state.yaw(self.meta, k) for k in kinds}
        for _ in range(2):
            self.step([[0, 0, 0, 0, 0, 0.2, self.grip_cmd]])
        y1 = {k: self.state.yaw(self.meta, k) for k in kinds}
        best = None
        for k in kinds:
            if y0[k] is None or y1[k] is None:
                continue
            d = wrap(y1[k] - y0[k])
            for sgn in (1.0, -1.0):
                err = abs(sgn * d - 0.2)
                if best is None or err < best[0]:
                    best = (err, k, sgn, d)
        log(f'yaw calib: changes {[(k, None if y0[k] is None or y1[k] is None else round(wrap(y1[k] - y0[k]), 3)) for k in kinds]} -> best {best}')
        if best is None or best[0] > 0.12:
            log('yaw calib: no consistent interpretation; yaw control disabled')
            self.yaw_ok = False
        else:
            self.state.rot_kind = best[1]
            self.yaw_sign = best[2]
        for _ in range(2):
            self.step([[0, 0, 0, 0, 0, -0.2, self.grip_cmd]])

    def move_to(self, target, yaw=None, tol=0.003, vmax=0.4, max_steps=120, slow_z=None, ytol=math.radians(3)):
        target = np.asarray(target, float)
        stall = 0
        best = 1e9
        for k in range(max_steps):
            if self.ended:
                return False
            p = self.pos()
            closed = p is not None
            if p is None:
                p = self.est_pos
            err = target - p
            dist = float(np.linalg.norm(err))
            yerr = 0.0
            if yaw is not None and self.yaw_ok:
                cy = self.yaw()
                if cy is not None:
                    yerr = wrap(yaw - cy)
            if dist < tol and abs(yerr) < ytol:
                return True
            if not closed and dist < tol * 2:
                return True
            if dist < best - 0.0005 or abs(yerr) > ytol:
                best = min(best, dist)
                stall = 0
            else:
                stall += 1
            if stall > 15:
                log(f'move_to stall dist={dist:.4f} target={np.round(target, 3).tolist()} pos={np.round(p, 3).tolist()}')
                return dist < 0.012
            v = vmax
            if slow_z is not None and p[2] < slow_z:
                v = min(v, 0.15)
            d = err / 0.05 * (0.85 if closed else 1.0)
            if not closed:
                v = min(v, 0.2)
            n = np.linalg.norm(d)
            if n > v:
                d = d * (v / n)
            dr = 0.0
            if yerr:
                dr = max(-0.5, min(0.5, yerr / 0.5 * 0.85)) * self.yaw_sign
            self.step([[d[0], d[1], d[2], 0.0, 0.0, dr, self.grip_cmd]])
        log(f'move_to max steps target={np.round(target, 3).tolist()} pos={None if self.pos() is None else np.round(self.pos(), 3).tolist()}')
        return False

    def hold_gripper(self, cmd, n=10):
        self.grip_cmd = cmd
        last = None
        for i in range(n):
            if self.ended:
                return
            self.step([[0, 0, 0, 0, 0, 0, cmd]])
            f = self.fingers()
            if f is not None and last is not None and abs(f - last) < 1e-4 and i >= 4:
                break
            last = f

    def close(self, n=14):
        self.hold_gripper(self.grip_close, n)

    def open(self, n=10):
        self.hold_gripper(-self.grip_close, n)


# ----------------------------------------------------------------------------- task logic

def find_instruction(meta):
    best = None
    for p, v in walk(meta):
        if isinstance(v, str):
            pl = p.lower()
            if ('instruction' in pl or 'goal' in pl or 'task' in pl) and 'cube' in v.lower():
                return v
            if 'cube' in v.lower() and 'container' in v.lower():
                best = best or v
    return best or ''


def parse_targets(text):
    """-> list of (colour, all_flag) in instruction order."""
    t = text.lower()
    out = []
    for m in re.finditer(r'\b([a-z]+)\s+(cubes?)\b', t):
        col = m.group(1)
        if col == 'grey':
            col = 'gray'
        if col not in COLORS:
            continue
        pre = t[max(0, m.start() - 40):m.start()]
        allf = m.group(2) == 'cubes' or bool(re.search(r'\ball\b', pre.split(',')[-1]))
        if any(c == col for c, _ in out):
            continue
        out.append((col, allf))
    return out


def depth_sane(ds, rgbs, cam, name, sub=1):
    """Keep a depth sequence only if late frames yield a plausible number of lid points."""
    if ds is None:
        return None
    try:
        idx = [i for i in range(len(ds)) if ds[i] is not None and rgbs[i] is not None]
        if not idx:
            return None
        cnt = []
        for i in idx[-3:]:
            cnt.append(len(T.depth_points(ds[i], rgbs[i], cam, None, sub=sub)))
        log(f'depth check {name}: lid points {cnt}')
        if min(cnt) < 40:
            log(f'depth check {name}: implausible, ignoring depth')
            return None
        return ds
    except Exception as e:
        log('depth check failed', repr(e)[:200])
        return None


def track_points_exec(robot, A):
    """Upward-face points from the current front + home-wrist images."""
    P, C = [], []
    use_d = A.get('use_depth', False)
    if robot.front is not None:
        pf = None
        if use_d and robot.front_d is not None:
            pf = T.depth_points(robot.front_d, robot.front, T.FRONT_CAM, A['levels'])
            if len(pf) < 40:
                pf = None
        if pf is None:
            pf = T.front_points(robot.front, A['levels'], A['static_f'])
        P.append(pf)
        C.append(np.zeros(len(pf)))
    p = robot.pos()
    at_home = p is None or float(np.linalg.norm(p - robot.state.home if robot.state.home is not None else HOME_TCP)) < 0.01
    if robot.wrist is not None and at_home:
        wc = T.Cam(T.WRIST_K, WRIST_EXT_HOME)
        pw = None
        if use_d and robot.wrist_d is not None:
            pw = T.depth_points(robot.wrist_d, robot.wrist, wc, A['levels'], sub=2)
            if len(pw) < 40:
                pw = None
        if pw is None:
            pw = T.wrist_points(robot.wrist, A['levels'], wc, None)
        P.append(pw)
        C.append(np.ones(len(pw)))
    if not P:
        return np.zeros((0, 2)), np.zeros(0)
    return np.concatenate(P), np.concatenate(C)


def rect_yaw(P):
    P = P - P.mean(0)
    best = None
    for a in np.radians(np.arange(0, 90, 1.0)):
        c, s = math.cos(a), math.sin(a)
        Q = P @ np.array([[c, s], [-s, c]]).T
        ext = np.percentile(Q, 98, 0) - np.percentile(Q, 2, 0)
        ar = ext[0] * ext[1]
        if best is None or ar < best[0]:
            best = (ar, a)
    a = best[1]
    return (a + math.pi / 4) % (math.pi / 2) - math.pi / 4


def refine_from_wrist(robot, A, tr):
    """Container centres / yaw from the home wrist view; matched to tracks."""
    out = {}
    if robot.wrist is None:
        return out
    try:
        Pw = T.wrist_points(robot.wrist, A['levels'], T.Cam(T.WRIST_K, WRIST_EXT_HOME), None, step=1)
        cl = T.grid_clusters(Pw)
    except Exception as e:
        log('refine failed', repr(e))
        return out
    C = [c[0] for c in cl if c[1] >= 80]
    log(f'wrist clusters: {len(C)} (tracks {len(tr.c)})')
    for k in range(len(tr.c)):
        if not C:
            break
        d = [float(np.linalg.norm(c - tr.c[k])) for c in C]
        j = int(np.argmin(d))
        if d[j] < 0.03:
            pts = Pw[np.linalg.norm(Pw - C[j], axis=1) < 0.035]
            yaw = rect_yaw(pts) if len(pts) > 40 else 0.0
            out[k] = (np.asarray(C[j], float), yaw)
    return out


def container_yaw_guess(robot, A, xy):
    try:
        Pw = T.wrist_points(robot.wrist, A['levels'], T.Cam(T.WRIST_K, WRIST_EXT_HOME), None, step=1)
        pts = Pw[np.linalg.norm(Pw - xy, axis=1) < 0.035]
        if len(pts) > 40:
            return np.asarray(pts.mean(0)), rect_yaw(pts)
    except Exception:
        pass
    return np.asarray(xy, float), 0.0


def choose_grip_yaw(cyaw, cur):
    cur = 0.0 if cur is None else cur
    best = None
    for k in range(-4, 5):
        y = cyaw + k * math.pi / 2
        d = abs(wrap(y - cur))
        if best is None or d < best[0]:
            best = (d, wrap(y))
    return best[1]


def pick(robot, xy, cyaw, label=''):
    x, y = float(xy[0]) + GRASP_DX, float(xy[1])
    home_dx = 0.0
    if robot.state.home is not None:
        home_dx = float(robot.state.home[0] - HOME_TCP[0])
    x += home_dx
    gy = choose_grip_yaw(cyaw, robot.yaw()) if robot.yaw_ok else None
    log(f'pick {label}: target=({x:.3f},{y:.3f}) cont_yaw={math.degrees(cyaw):.1f} grip_yaw={None if gy is None else round(math.degrees(gy), 1)}')
    p = robot.pos()
    if p is not None and p[2] < APPROACH_Z - 0.02:
        robot.move_to([p[0], p[1], APPROACH_Z], tol=0.01, vmax=0.4, max_steps=40)
    robot.move_to([x, y, APPROACH_Z], yaw=gy, tol=0.004, vmax=0.5, max_steps=150)
    robot.move_to([x, y, APPROACH_Z], yaw=gy, tol=0.003, vmax=0.2, max_steps=25)
    robot.move_to([x, y, GRASP_Z], yaw=gy, tol=0.003, vmax=0.4, max_steps=120, slow_z=0.11)
    f_before = robot.fingers()
    robot.close(14)
    f_after = robot.fingers()
    log(f'fingers before={f_before} after={f_after} pos={None if robot.pos() is None else np.round(robot.pos(), 4).tolist()}')
    if f_before is not None and f_after is not None and f_after > f_before - 0.003 and f_after > 0.035:
        log('gripper did not close: flipping gripper sign')
        robot.grip_close = -robot.grip_close
        robot.close(14)
        f_after = robot.fingers()
        log(f'fingers after flip={f_after}')
    grasped = None
    if f_after is not None:
        grasped = 0.008 < f_after < 0.036
    if grasped is False and not robot.ended:
        log('grasp missed; re-open and retry slightly lower')
        robot.open(10)
        robot.move_to([x, y, GRASP_Z - 0.006], yaw=gy, tol=0.003, vmax=0.15, max_steps=40)
        robot.close(14)
        f_after = robot.fingers()
        grasped = None if f_after is None else (0.008 < f_after < 0.036)
        log(f'retry fingers={f_after}')
    robot.move_to([x, y, LIFT_Z], tol=0.006, vmax=0.3, max_steps=80)
    return {'x': x, 'y': y, 'grasped': grasped}


def place_back(robot, g):
    robot.move_to([g['x'], g['y'], PLACE_Z + 0.004], tol=0.004, vmax=0.3, max_steps=80, slow_z=0.12)
    robot.open(10)
    robot.move_to([g['x'], g['y'], APPROACH_Z], tol=0.01, vmax=0.4, max_steps=60)


def run(ctx):
    robot = Robot(ctx)
    # --- initial observation, state layout, instruction
    files0 = list_frame_files()
    log(f'start; frame files on disk: {len(files0)} under {RUNS_DIR}')
    st_meta = {}
    try:
        st_meta, _ = parse_reply(ctx.call('plus_status'))
        log('plus_status:', json.dumps(st_meta)[:1500])
    except Exception as e:
        log('plus_status failed', repr(e)[:200])
    meta = robot.observe()
    robot._update_flags(st_meta)
    try:
        log('observe meta:', json.dumps(meta)[:2500])
    except Exception:
        pass
    log(f'observe images: {len(robot.images)} rgb front={robot.front is not None} wrist={robot.wrist is not None} depth={len(robot.depths)}')
    robot.state.calibrate(meta)
    instr = find_instruction(meta) or find_instruction(st_meta)
    targets = parse_targets(instr)
    log('instruction:', instr, '-> targets', targets)

    # --- video
    vid = None
    for attempt in range(6):
        try:
            vid = collect_video_from_files(list_frame_files())
        except Exception as e:
            log('collect video failed', repr(e)[:300])
            vid = None
        if vid is not None:
            break
        if attempt == 0:
            try:
                vid = collect_video_from_images(robot.images)
            except Exception:
                vid = None
            if vid is not None:
                break
            try:
                js = []
                if os.path.isdir(RUNS_DIR):
                    for root, dirs, fs in os.walk(RUNS_DIR):
                        js += [os.path.join(root, x) for x in fs if x.lower().endswith('.json')]
                vid = collect_video_from_json(js)
            except Exception as e:
                log('json video scan failed', repr(e)[:200])
                vid = None
            if vid is not None:
                break
        time.sleep(2.0)
    A = None
    if vid is not None:
        fronts, wrists, times, info, fronts_d, wrists_d = vid
        log(f'video: {info} times {times[:3]}..{times[-3:]}')
        robot.front_ref = fronts[-1].astype(np.int16)
        if robot.front is not None and robot.wrist is not None:
            robot.front, robot.wrist = robot._assign([robot.front, robot.wrist])
        try:
            if all(w is None for w in wrists):
                wrists = None
            if wrists is None:
                wrists_d = None
            fronts_d = depth_sane(fronts_d, fronts, T.FRONT_CAM, 'video front')
            wrists_d = depth_sane(wrists_d, wrists, T.WRIST_CAM_VIDEO, 'video wrist', sub=2)
            A = T.analyse(fronts, wrists, log=log, times=times, fronts_d=fronts_d, wrists_d=wrists_d)
            A['use_depth'] = True
            log(f"depth video: front={fronts_d is not None} wrist={wrists_d is not None}; live depth front={robot.front_d is not None} wrist={robot.wrist_d is not None}")
            tr = A['tracker']
            log('after video: ' + ', '.join(f'{c}@({p[0]:.3f},{p[1]:.3f})' for c, p in zip(tr.contents, tr.c)))
        except Exception as e:
            log('analyse failed', repr(e), traceback.format_exc()[-1500:])
            A = None
    else:
        log('NO VIDEO FOUND')

    # --- live tracking until containers settle
    quiet = 0
    prev = robot.front
    for k in range(SETTLE_MAX_STEPS):
        if robot.ended:
            break
        if A is not None:
            try:
                P, C = track_points_exec(robot, A)
                A['tracker'].update(P, dt=1.0, cams=C)
            except Exception as e:
                log('live track error', repr(e)[:200])
        robot.step([[0, 0, 0, 0, 0, 0, -1.0]])
        cur = robot.front
        if prev is not None and cur is not None:
            ch = int((np.abs(cur.astype(np.int16) - prev.astype(np.int16)).max(-1) > 30).sum())
            quiet = quiet + 1 if ch < 20 else 0
            if k % 10 == 0:
                log(f'wait step {k}: changed px {ch} quiet {quiet}')
        prev = cur
        if k >= SETTLE_MIN_STEPS and quiet >= SETTLE_QUIET:
            log(f'containers settled after {k + 1} wait steps')
            break
    if A is not None:
        try:
            P, C = track_points_exec(robot, A)
            A['tracker'].update(P, dt=1.0, cams=C)
        except Exception:
            pass
    if robot.ended:
        log('episode ended during wait')
        return

    # --- final container positions
    conts = []   # list of dict(xy, yaw, content)
    if A is not None:
        tr = A['tracker']
        ref = refine_from_wrist(robot, A, tr)
        for k in range(len(tr.c)):
            if k in ref:
                xy, yaw = ref[k]
            else:
                xy, yaw = container_yaw_guess(robot, A, tr.c[k])
            conts.append({'xy': np.asarray(xy, float), 'yaw': float(yaw), 'content': tr.contents[k], 'track': tr.c[k].copy()})
        log('final: ' + ', '.join(f"{c['content']}@({c['xy'][0]:.3f},{c['xy'][1]:.3f},{math.degrees(c['yaw']):.0f}deg)" for c in conts))
    else:
        # no video: containers from the wrist view, unknown contents
        try:
            bestc = []
            for top, side in ((231.0, 147.0), (203.0, 129.0)):
                lv = T.Levels(top, side)
                Pw = T.wrist_points(robot.wrist, lv, T.Cam(T.WRIST_K, WRIST_EXT_HOME), None, step=1)
                cs = []
                for cen, n, _ in T.grid_clusters(Pw):
                    if n >= 80:
                        pts = Pw[np.linalg.norm(Pw - cen, axis=1) < 0.035]
                        cs.append({'xy': np.asarray(cen), 'yaw': rect_yaw(pts) if len(pts) > 40 else 0.0,
                                   'content': None, 'track': np.asarray(cen)})
                if len(cs) > len(bestc):
                    bestc = cs
            conts = bestc
        except Exception as e:
            log('no-video fallback failed', repr(e))
        log(f'no video: {len(conts)} containers, contents unknown')

    # --- orientation / gripper calibration
    robot.calibrate_gripper()
    robot.calibrate_yaw()

    # --- plan
    plan = []
    for col, allf in targets:
        ks = [k for k, c in enumerate(conts) if c['content'] == col]
        if not ks:
            log(f'no container labelled {col}; choosing an unlabelled one')
            used = set(k for _, _, kk in plan for k in kk)
            ks = [k for k, c in enumerate(conts) if c['content'] is None and k not in used][:1]
        if not allf:
            ks = ks[:1]
        plan.append((col, allf, ks))
    log('plan:', [(c, a, ks) for c, a, ks in plan])
    picked = set()
    seq = []
    for col, allf, ks in plan:
        for k in ks:
            seq.append((col, k))
    i = 0
    tries = 0
    while i < len(seq) and not robot.ended and tries < len(seq) + 4:
        tries += 1
        col, k = seq[i]
        if k in picked:
            i += 1
            continue
        c = conts[k]
        last = (i == len(seq) - 1)
        g = pick(robot, c['xy'], c['yaw'], label=f'{col} #{k}')
        if robot.ended:
            log(f'episode ended after pick {col} #{k} complete={robot.complete}')
            break
        seen, npx = (None, 0)
        try:
            if A is not None:
                seen, npx = T.revealed_color(robot.front, c['xy'], A.get('bg_front'), min_px=30)
        except Exception as e:
            log('reveal check error', repr(e))
        log(f'revealed under #{k}: {seen} ({npx}px), expected {col}; grasped={g["grasped"]}')
        picked.add(k)
        wrong = seen is not None and seen != col and col in T.SAT_COLORS
        if wrong:
            # this container hides `seen`; the track labelled `seen` probably hides `col`
            conts[k]['content'] = seen
            alt = [j for j, cc in enumerate(conts) if cc['content'] == seen and j != k and j not in picked]
            log(f'WRONG container: swap labels with {alt[:1]}')
            if alt:
                conts[alt[0]]['content'] = col
                seq[i] = (col, alt[0])
            place_back(robot, g)
            picked.discard(k)
            continue
        if not last:
            place_back(robot, g)
        i += 1
    if not robot.ended:
        log('all picks done; holding the last container')
        for _ in range(3):
            robot.step([[0, 0, 0, 0, 0, 0, robot.grip_close]])
    log(f'done: steps={robot.steps} calls={robot.calls} ended={robot.ended} complete={robot.complete}')


def main(ctx):
    try:
        run(ctx)
    except Exception as e:
        log('FATAL', repr(e), traceback.format_exc()[-3000:])

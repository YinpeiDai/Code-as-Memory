"""VideoUnmaskSwap controller.

1. Load the conditioning video (front camera) from disk / observation replies.
2. Track the shell game (track.py) -> which container hides which cube.
3. Localise containers in the current front image (fixed camera calibration,
   ray / plane intersection) and pick the target container(s) in order.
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
import track  # noqa: E402

VERSION = 'vus-v2'
OUT_DIR = '/workspace/output'
LOG_PATH = os.path.join(OUT_DIR, 'vus_log.txt')
RUNS_DIR = os.environ.get('VUS_RUNS_DIR', '/workspace/runtime/autonomous_controller/runs')

# Fixed front camera of this benchmark (identical in all 25 demonstrations).
FRONT_K = np.array([[128.0, 0.0, 128.0], [0.0, 128.0, 128.0], [0.0, 0.0, 1.0]])
FRONT_EXT = np.array([[0.0, 1.0, 0.0, 0.0],
                      [0.894427, 0.0, -0.447214, -0.089443],
                      [-0.447214, 0.0, -0.894427, 0.491935]])
BLOB_PLANE_Z = 0.0362    # blob centroid ray hits this plane at the container top centre
HOME_TCP = np.array([-0.06, 0.0, 0.521])

APPROACH_Z = 0.20
GRASP_Z = 0.063
PLACE_Z = 0.070
LIFT_Z = 0.20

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


# ----------------------------------------------------------------------------- MCP helpers

TOOL_NAMES = {'observe': ['plus_observe', 'robomme_observe'],
              'step': ['plus_step', 'robomme_step'],
              'status': ['plus_status', 'robomme_status'],
              'p2p': ['plus_pixel_to_position']}
_tool_ok = {}


def call_tool(ctx, kind, **kw):
    names = [_tool_ok[kind]] if kind in _tool_ok else TOOL_NAMES[kind]
    last = None
    for n in names:
        try:
            r = ctx.call(n, **kw)
            _tool_ok[kind] = n
            return r
        except Exception as e:
            last = e
            msg = str(e).lower()
            if kind in _tool_ok or not any(k in msg for k in ('unknown tool', 'not found', 'no such tool', 'not allowed', 'unknown', 'not available')):
                raise
            log(f'tool {n} unavailable: {str(e)[:200]}')
    raise last


def parse_reply(res):
    meta = {}
    images = []
    if not isinstance(res, dict):
        return meta, images
    sc = res.get('structuredContent')
    if isinstance(sc, dict):
        meta = sc
    for b in res.get('content', []) or []:
        if not isinstance(b, dict):
            continue
        if b.get('type') == 'text' and not meta:
            try:
                meta = json.loads(b.get('text', ''))
            except Exception:
                meta = {'_text': b.get('text', '')}
        elif b.get('type') == 'text' and meta:
            t = b.get('text', '')
            if len(t) < 300:
                meta.setdefault('_labels', []).append((len(images), t))
        elif b.get('type') == 'image':
            images.append(b)
    if not isinstance(meta, dict):
        meta = {'_value': meta}
    return meta, images


def decode_image(block):
    from PIL import Image
    data = base64.b64decode(block.get('data', ''))
    im = Image.open(io.BytesIO(data))
    return im


def to_rgb_array(im):
    from PIL import Image
    if im.mode not in ('RGB', 'RGBA', 'P', 'L'):
        return None
    if im.mode != 'RGB':
        if im.mode == 'L':
            return None
        im = im.convert('RGB')
    if im.size != (256, 256):
        im = im.resize((256, 256), Image.BILINEAR)
    return np.asarray(im, dtype=np.uint8)


def wrist_score(rgb):
    """Wrist images show the dark gripper finger pads in the bottom rows."""
    bot = rgb[200:256].astype(int)
    return float((bot.max(-1) < 70).mean())


def is_wrist_like(rgb):
    return wrist_score(rgb) > 0.01


def wrist_finger_width(rgb):
    """Per-finger opening (m) estimated from the dark finger pads in the wrist image."""
    if rgb is None:
        return None
    dark = rgb[200:256].astype(int).max(-1) < 70
    cols = np.nonzero(dark.sum(0) >= 2)[0]
    if len(cols) < 5:
        return None
    span = float(cols.max() - cols.min())
    return float(min(0.04, max(0.0, (span - 43.0) / 147.0 * 0.04)))


def walk(obj, path=''):
    """Yield (path, value) for every leaf / list in a JSON object."""
    yield path, obj
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from walk(v, f'{path}/{k}')
    elif isinstance(obj, list):
        if len(obj) <= 64 or not all(isinstance(v, (int, float)) for v in obj[:64]):
            for i, v in enumerate(obj[:2000]):
                yield from walk(v, f'{path}[{i}]')


def _is_gray(a):
    d = np.abs(a[..., 0].astype(int) - a[..., 1]).mean() + np.abs(a[..., 1].astype(int) - a[..., 2]).mean()
    return d < 1.0


def image_labels(meta, images):
    """Best-effort textual label per image block (camera / modality)."""
    labels = [''] * len(images)
    for i, b in enumerate(images):
        for k in ('annotations', '_meta', 'meta', 'name', 'title', 'uri'):
            if k in b:
                try:
                    labels[i] += ' ' + json.dumps(b[k]).lower()
                except Exception:
                    pass
    for idx, t in meta.get('_labels', []) if isinstance(meta, dict) else []:
        if 0 <= idx < len(images):
            labels[idx] += ' ' + t.lower()
    # a list in the metadata describing the attachments in order
    for p, v in walk(meta):
        if isinstance(v, list) and len(v) == len(images) and len(v) >= 2 and 'label' not in p:
            try:
                txt = [json.dumps(x).lower() for x in v]
            except Exception:
                continue
            if sum(('front' in t or 'wrist' in t) for t in txt) >= 2:
                for i, t in enumerate(txt):
                    labels[i] += ' ' + t
                break
    return labels


def front_from_images(meta, images):
    """Return (front_rgb, wrist_rgb) from reply image blocks."""
    labels = image_labels(meta, images)
    rgbs = []
    for i, b in enumerate(images):
        try:
            a = to_rgb_array(decode_image(b))
        except Exception:
            a = None
        if a is not None and not _is_gray(a) and 'depth' not in labels[i]:
            rgbs.append((labels[i], a))
    if not rgbs:
        return None, None
    fl = [a for l, a in rgbs if 'front' in l]
    wl = [a for l, a in rgbs if 'wrist' in l or 'hand' in l]
    if fl or wl:
        f = fl[0] if fl else None
        w = wl[0] if wl else None
        rest = [a for l, a in rgbs if not ('front' in l or 'wrist' in l or 'hand' in l)]
        if f is None and rest:
            f = min(rest, key=wrist_score)
        if w is None and rest:
            w = max(rest, key=wrist_score)
        return f, w
    rgbs = [a for _, a in rgbs]
    if len(rgbs) == 1:
        return (None, rgbs[0]) if wrist_score(rgbs[0]) > 0.03 else (rgbs[0], None)
    sc = [wrist_score(a) for a in rgbs]
    wi = int(np.argmax(sc))
    fi = int(np.argmin(sc))
    if wi == fi:
        return rgbs[0], rgbs[1]
    return rgbs[fi], rgbs[wi]


# ----------------------------------------------------------------------------- state extraction

def numeric_lists(meta):
    out = []
    for p, v in walk(meta):
        if isinstance(v, list) and len(v) >= 2 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
            out.append((p, [float(x) for x in v]))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out.append((p + '{scalar}', [float(v)]))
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


class StateReader:
    """Locate the TCP position / orientation / finger fields in unknown replies."""

    def __init__(self):
        self.pos_path = None
        self.pos_off = 0
        self.rot_kind = None    # 'euler' | 'wxyz' | 'xyzw'
        self.rot_off = None
        self.rot_path = None
        self.fing_path = None
        self.fing_off = None
        self.fing_kind = None   # 'pair' | 'width'
        self.layout_names = None
        self.offset = np.zeros(3)
        self.yaw_sign = 1.0
        self.fscale = 1.0

    def _calib_8d(self, meta):
        """Documented layout: 8-D state = eef xyz, axis-angle (3), two finger positions."""
        best = None
        for p, L in numeric_lists(meta):
            if len(L) != 8:
                continue
            pl = p.lower()
            ok = (abs(L[0]) < 1.5 and abs(L[1]) < 1.5 and -0.2 < L[2] < 1.5
                  and np.linalg.norm(L[3:6]) <= 3.3 and -0.02 <= L[6] <= 1.2 and -0.02 <= L[7] <= 1.2)
            if not ok:
                continue
            sc = 0.0
            if any(k in pl for k in ('state', 'proprio', 'robot', 'obs')):
                sc -= 2.0
            if any(k in pl for k in ('action', 'command', 'target', 'delta')):
                sc += 3.0
            sc += float(np.abs(np.array(L[:3]) - HOME_TCP).sum())
            if best is None or sc < best[0]:
                best = (sc, p, L)
        if best is None:
            return False
        _, p, L = best
        self.pos_path, self.pos_off = p, 0
        self.rot_kind, self.rot_off, self.rot_path = 'axisangle', 3, p
        self.fing_path, self.fing_off, self.fing_kind = p, 6, 'pair'
        pos = np.array(L[:3])
        d = pos - HOME_TCP
        if np.abs(d).max() > 0.04 and abs(d[1]) < 0.04 and abs(d[2]) < 0.05 and abs(d[0]) > 0.04:
            self.offset = np.array([-d[0], 0.0, 0.0])
            log(f'state: 8-D pos differs from home in x only; offset {self.offset.tolist()}')
        elif np.abs(d).max() > 0.04:
            log(f'state: WARNING 8-D pos {np.round(pos,3).tolist()} far from expected home; using as-is')
        fr = 0.5 * (L[6] + L[7])
        if fr > 0.06:
            self.fscale = 0.04 / fr
            log(f'state: finger values look normalised ({fr:.3f}); scale {self.fscale:.4f}')
        log(f'state: 8-D state at {p} = {np.round(L, 4).tolist()}')
        return True

    def calibrate(self, meta, status_meta=None):
        if self._calib_8d(meta):
            return True
        cands = []
        for p, L in numeric_lists(meta):
            pl = p.lower()
            for i in range(0, len(L) - 2):
                d = np.abs(np.array(L[i:i + 3]) - HOME_TCP)
                if d[0] < 0.03 and d[1] < 0.03 and d[2] < 0.04:
                    score = d.sum()
                    if any(k in pl for k in ('tcp', 'eef', 'ee_', 'pose', 'end_effector', 'ee')):
                        score -= 1.0
                    if 'target' in pl or 'action' in pl or 'command' in pl:
                        score += 0.5
                    cands.append((score, p, i, L))
        if not cands:
            # second pass: same height / y but another x origin (e.g. robot-base frame)
            for p, L in numeric_lists(meta):
                pl = p.lower()
                if not any(k in pl for k in ('tcp', 'eef', 'ee', 'pose', 'end_effector')):
                    continue
                for i in range(0, len(L) - 2):
                    if abs(L[i + 1]) < 0.03 and abs(L[i + 2] - HOME_TCP[2]) < 0.04 and abs(L[i]) < 1.5:
                        cands.append((1.0, p, i, L))
            if cands:
                _, p, i, L = cands[0]
                self.offset = HOME_TCP - np.array(L[i:i + 3])
                self.offset[1] = 0.0
                self.offset[2] = 0.0
                log(f'state: using offset frame, offset={np.round(self.offset,3).tolist()}')
        if not cands:
            for p, L in numeric_lists(meta):
                pl = p.lower()
                if len(L) >= 3 and any(k in pl for k in ('eef', 'tcp', 'ee_pos', 'position', 'pos')) and \
                        not any(k in pl for k in ('target', 'action', 'command', 'cam', 'extrinsic')) and \
                        0.1 < L[2] < 1.0 and abs(L[0]) < 1.0 and abs(L[1]) < 1.0:
                    cands.append((2.0, p, 0, L))
                    log(f'state: fallback position field {p}')
                    break
        if not cands:
            log('state: no TCP-like triple found near home pose')
            return False
        cands.sort(key=lambda c: c[0])
        _, p, i, L = cands[0]
        self.pos_path, self.pos_off = p, i
        log(f'state: tcp position at {p}[{i}] = {np.round(L[i:i+3],4).tolist()} (cands {len(cands)})')
        # orientation right after the position in the same list
        rest = L[i + 3:]
        if len(rest) >= 4 and abs(np.linalg.norm(rest[:4]) - 1) < 0.02:
            q = rest[:4]
            if abs(q[0]) < 0.1 and abs(abs(q[1]) - 1) < 0.1:
                self.rot_kind, self.rot_off, self.rot_path = 'wxyz', i + 3, p
            elif abs(abs(q[0]) - 1) < 0.1 and abs(q[3]) < 0.1:
                self.rot_kind, self.rot_off, self.rot_path = 'xyzw', i + 3, p
        if self.rot_kind is None and len(rest) >= 3:
            e = rest[:3]
            if abs(np.linalg.norm(e) - math.pi) < 0.15:
                kind = 'euler' if any(k in p.lower() for k in ('euler', 'rpy')) else 'axisangle'
                self.rot_kind, self.rot_off, self.rot_path = kind, i + 3, p
        if self.rot_kind is None:
            # look for a separate quaternion / euler field
            for p2, L2 in numeric_lists(meta):
                pl = p2.lower()
                if len(L2) == 4 and abs(np.linalg.norm(L2) - 1) < 0.02 and any(k in pl for k in ('quat', 'tcp', 'eef', 'ee', 'orient', 'rot')):
                    q = L2
                    if abs(q[0]) < 0.1 and abs(abs(q[1]) - 1) < 0.1:
                        self.rot_kind, self.rot_off, self.rot_path = 'wxyz', 0, p2
                    elif abs(abs(q[0]) - 1) < 0.1 and abs(q[3]) < 0.1:
                        self.rot_kind, self.rot_off, self.rot_path = 'xyzw', 0, p2
                    if self.rot_kind:
                        break
                if len(L2) == 3 and any(k in pl for k in ('euler', 'rpy', 'orient', 'rot', 'axis', 'angle')):
                    if abs(np.linalg.norm(L2) - math.pi) < 0.15:
                        kind = 'euler' if any(k in pl for k in ('euler', 'rpy')) else 'axisangle'
                        self.rot_kind, self.rot_off, self.rot_path = kind, 0, p2
                        break
        log(f'state: rotation {self.rot_kind} at {self.rot_path}[{self.rot_off}]')
        # fingers
        best = None
        for p2, L2 in numeric_lists(meta):
            pl = p2.lower()
            bonus = -1.0 if any(k in pl for k in ('finger', 'gripper', 'grip')) else 0.0
            for j in range(len(L2) - 1):
                if abs(L2[j] - 0.04) < 0.003 and abs(L2[j + 1] - 0.04) < 0.003:
                    sc = bonus
                    if best is None or sc < best[0]:
                        best = (sc, p2, j, 'pair')
            if bonus < 0 and len(L2) >= 1 and (best is None or best[3] != 'pair'):
                for j, v in enumerate(L2):
                    if abs(v - 0.08) < 0.004:
                        best = (bonus, p2, j, 'width')
                    elif abs(v - 0.04) < 0.003 and len(L2) == 1:
                        best = (bonus, p2, j, 'single')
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

    def yaw(self, meta):
        y = self._yaw(meta)
        return None if y is None else self.yaw_sign * y

    def _yaw(self, meta):
        if self.rot_kind is None:
            return None
        L = get_by_path(meta, self.rot_path)
        if L is None:
            return None
        try:
            if self.rot_kind == 'euler':
                rx, ry, rz = L[self.rot_off:self.rot_off + 3]
                # x axis of R = Rz Ry Rx
                cx = math.cos(rz) * math.cos(ry)
                cy = math.sin(rz) * math.cos(ry)
                return math.atan2(cy, cx)
            if self.rot_kind == 'axisangle':
                r = np.array(L[self.rot_off:self.rot_off + 3], float)
                th = float(np.linalg.norm(r))
                if th < 1e-9:
                    return 0.0
                k = r / th
                Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
                Rm = np.eye(3) + math.sin(th) * Kx + (1 - math.cos(th)) * (Kx @ Kx)
                return math.atan2(Rm[1, 0], Rm[0, 0])
            if self.rot_kind == 'wxyz':
                w, x, y, z = L[self.rot_off:self.rot_off + 4]
            else:
                x, y, z, w = L[self.rot_off:self.rot_off + 4]
            r00 = 1 - 2 * (y * y + z * z)
            r10 = 2 * (x * y + w * z)
            return math.atan2(r10, r00)
        except Exception:
            return None

    def fingers(self, meta):
        if self.fing_path is None:
            return None
        L = get_by_path(meta, self.fing_path)
        if L is None:
            return None
        try:
            if self.fing_kind == 'pair':
                return self.fscale * 0.5 * (abs(L[self.fing_off]) + abs(L[self.fing_off + 1]))
            if self.fing_kind == 'single':
                return self.fscale * L[self.fing_off]
            return self.fscale * 0.5 * L[self.fing_off]
        except Exception:
            return None


# ----------------------------------------------------------------------------- video loading

def natural_key(s):
    return [int(t) if t.isdigit() else t for t in re.split(r'(\d+)', s)]


def list_media_files():
    files = []
    if os.path.isdir(RUNS_DIR):
        for root, dirs, fs in os.walk(RUNS_DIR):
            for fn in fs:
                low = fn.lower()
                if low.endswith(('.png', '.jpg', '.jpeg', '.webp', '.mp4', '.webm', '.gif', '.avi', '.npy', '.npz', '.json')):
                    files.append(os.path.join(root, fn))
    return files


def load_image_file(path):
    from PIL import Image
    try:
        im = Image.open(path)
        im.load()
        w, h = im.size
        if w > 0 and abs(h - 2 * w) <= 2:
            halves = [to_rgb_array(im.crop((0, 0, w, h // 2))), to_rgb_array(im.crop((0, h // 2, w, h)))]
            halves = [x for x in halves if x is not None]
            if halves:
                return min(halves, key=wrist_score)
        if h > 0 and abs(w - 2 * h) <= 2:
            halves = [to_rgb_array(im.crop((0, 0, w // 2, h))), to_rgb_array(im.crop((w // 2, 0, w, h)))]
            halves = [x for x in halves if x is not None]
            if halves:
                return min(halves, key=wrist_score)
        return to_rgb_array(im)
    except Exception:
        return None


def load_video_file(path):
    frames = []
    try:
        import cv2
        cap = cv2.VideoCapture(path)
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            fr = fr[..., ::-1]
            if fr.shape[:2] != (256, 256):
                fr = cv2.resize(fr, (256, 256))
            frames.append(np.ascontiguousarray(fr))
        cap.release()
    except Exception as e:
        log('video read failed', path, e)
    return frames


def paths_in_meta(meta):
    out = []
    for p, v in walk(meta):
        if isinstance(v, str) and re.search(r'\.(png|jpe?g|webp|mp4|webm|gif|json)$', v.lower()):
            out.append(v)
    return out


def resolve(p):
    if os.path.isabs(p):
        return p
    for base in ('/workspace', os.getcwd()):
        q = os.path.join(base, p)
        if os.path.exists(q):
            return q
    return os.path.join('/workspace', p)


def collect_video(meta, images, files):
    """Return list of candidate front-camera frame sequences (each ordered)."""
    seqs = []
    # (a) many images attached to the reply
    rgbs = []
    for b in images:
        try:
            a = to_rgb_array(decode_image(b))
        except Exception:
            a = None
        if a is not None:
            rgbs.append(a)
    fr = [a for a in rgbs if not is_wrist_like(a)]
    if len(fr) >= 5:
        seqs.append(('reply-images', fr))
    # (b) files referenced in metadata + files on disk
    cand = set(files)
    for p in paths_in_meta(meta):
        q = resolve(p)
        if os.path.exists(q):
            cand.add(q)
            if os.path.isdir(os.path.dirname(q)):
                for fn in os.listdir(os.path.dirname(q)):
                    cand.add(os.path.join(os.path.dirname(q), fn))
    # manifests: order by listed entries
    manifest_files = [c for c in cand if c.lower().endswith('.json')]
    for mf in sorted(manifest_files, key=natural_key):
        try:
            with open(mf) as fh:
                man = json.load(fh)
        except Exception:
            continue
        lst = []
        for p, v in walk(man):
            if isinstance(v, str) and re.search(r'\.(png|jpe?g|webp)$', v.lower()):
                q = v if os.path.isabs(v) else os.path.join(os.path.dirname(mf), v)
                if not os.path.exists(q):
                    q = resolve(v)
                if os.path.exists(q):
                    lst.append(q)
        if lst:
            fronts = [q for q in lst if 'front' in os.path.basename(q).lower() and 'depth' not in os.path.basename(q).lower()]
            use = fronts if fronts else [q for q in lst if 'wrist' not in os.path.basename(q).lower() and 'depth' not in os.path.basename(q).lower()]
            # keep manifest order (dedupe)
            seen = set(); ordered = []
            for q in use:
                if q not in seen:
                    seen.add(q); ordered.append(q)
            arrs = [load_image_file(q) for q in ordered]
            arrs = [a for a in arrs if a is not None and not is_wrist_like(a)]
            if len(arrs) >= 5:
                seqs.append((f'manifest:{mf}', arrs))
    # loose image files grouped by directory
    imgs = [c for c in cand if re.search(r'\.(png|jpe?g|webp)$', c.lower())]
    bydir = {}
    for c in imgs:
        bn = os.path.basename(c).lower()
        if 'depth' in bn or 'wrist' in bn:
            continue
        bydir.setdefault(os.path.dirname(c), []).append(c)
    allfront = []
    for d, lst in bydir.items():
        lst.sort(key=natural_key)
        fronts = [q for q in lst if 'front' in os.path.basename(q).lower()]
        use = fronts if fronts else lst
        allfront.extend(use)
        arrs = [load_image_file(q) for q in use]
        arrs = [a for a in arrs if a is not None and not is_wrist_like(a)]
        if len(arrs) >= 5:
            seqs.append((f'dir:{d}', arrs))
    if len(bydir) > 1:
        allfront.sort(key=lambda q: (os.path.getmtime(q), natural_key(q)))
        arrs = [load_image_file(q) for q in allfront]
        arrs = [a for a in arrs if a is not None and not is_wrist_like(a)]
        if len(arrs) >= 5:
            seqs.append(('all-by-mtime', arrs))
    # videos
    for c in cand:
        if c.lower().endswith(('.mp4', '.webm', '.gif', '.avi')):
            bn = os.path.basename(c).lower()
            if 'wrist' in bn or 'depth' in bn:
                continue
            arrs = [a for a in load_video_file(c) if not is_wrist_like(a)]
            if len(arrs) >= 5:
                seqs.append((f'video:{c}', arrs))
    # npy / npz arrays
    for c in cand:
        if c.lower().endswith(('.npy', '.npz')):
            try:
                arr = np.load(c)
                arrs_all = [arr[k] for k in arr.files] if hasattr(arr, 'files') else [arr]
                for a in arrs_all:
                    if a.ndim == 4 and a.shape[-1] == 3 and a.shape[0] >= 5:
                        lst = [to_rgb_array(__import__('PIL.Image').Image.fromarray(x.astype(np.uint8))) for x in a]
                        lst = [x for x in lst if not is_wrist_like(x)]
                        if len(lst) >= 5:
                            seqs.append((f'npy:{c}', lst))
            except Exception:
                pass
    return seqs


def video_quality(frames):
    """Score a sequence: must start with visible cubes, later show containers."""
    if len(frames) < 3:
        return -1
    cubes0 = sum(1 for m in track.cube_masks(frames[0]).values() if m.sum() >= 3)
    has_cont = any(track.white_mask(f).sum() > 600 for f in frames[len(frames) // 3:])
    return cubes0 * 10 + (5 if has_cont else 0) + min(len(frames), 400) / 1000.0


# ----------------------------------------------------------------------------- geometry

CAM = {}


def set_camera(K, E, source):
    K = np.asarray(K, float); E = np.asarray(E, float)[:3, :4]
    CAM['K'] = K; CAM['R'] = E[:, :3]; CAM['t'] = E[:, 3]
    CAM['C'] = -E[:, :3].T @ E[:, 3]; CAM['Kinv'] = np.linalg.inv(K); CAM['source'] = source


set_camera(FRONT_K, FRONT_EXT, 'default')


def pix_to_plane(u, v, h):
    d = CAM['R'].T @ (CAM['Kinv'] @ np.array([u + 0.5, v + 0.5, 1.0]))
    s = (h - CAM['C'][2]) / d[2]
    return CAM['C'] + s * d


def world_to_pix(p):
    pc = CAM['R'] @ np.asarray(p, float) + CAM['t']
    uv = CAM['K'] @ pc
    return uv[:2] / uv[2]


def _as_matrix(v):
    try:
        a = np.array(v, float)
    except Exception:
        return None
    if a.ndim == 1 and a.size in (9, 12, 16):
        a = a.reshape(3, 3) if a.size == 9 else a.reshape(-1, 4)
    if a.ndim != 2:
        return None
    return a


def calib_candidates(meta):
    """Front-camera (K, world->cam extrinsic) interpretations found in the reply."""
    Ks, Es = [], []
    for p, v in walk(meta):
        if not isinstance(v, list) or not v:
            continue
        if not (isinstance(v[0], list) or (len(v) in (9, 12, 16) and all(isinstance(x, (int, float)) for x in v))):
            continue
        a = _as_matrix(v)
        if a is None:
            continue
        pl = p.lower()
        fr = 0 if 'front' in pl else (2 if 'wrist' in pl or 'hand' in pl else 1)
        if a.shape == (3, 3) and abs(a[2, 2] - 1) < 1e-6 and abs(a[2, 0]) < 1e-6 and a[0, 0] > 10:
            Ks.append((fr, p, a))
        elif a.shape in ((3, 4), (4, 4)) and np.allclose(a[:3, :3] @ a[:3, :3].T, np.eye(3), atol=1e-3):
            Es.append((fr, p, a))
    Ks.sort(key=lambda t: t[0]); Es.sort(key=lambda t: t[0])
    out = []
    for fk, pk, K in Ks[:3]:
        for fe, pe, E in Es[:4]:
            if fk == 2 or fe == 2:
                continue
            E4 = np.eye(4); E4[:3, :4] = E[:3, :4]
            flip = np.diag([1.0, -1.0, -1.0, 1.0])
            for name, M in (('w2c', E4), ('c2w', np.linalg.inv(E4)), ('w2c_gl', flip @ E4), ('c2w_gl', flip @ np.linalg.inv(E4))):
                R = M[:3, :3]; t = M[:3, 3]
                C = -R.T @ t
                axis = R[2]
                if axis[2] < -0.2 and C[2] > 0.05:
                    out.append((f'{pe}:{name}', K, M[:3, :4]))
    return out


def container_yaw(pts_uv):
    """Yaw (mod 90 deg) from blob pixels projected to the container top plane."""
    us = pts_uv[:, 0] + 0.5
    vs = pts_uv[:, 1] + 0.5
    d = (CAM['R'].T @ (CAM['Kinv'] @ np.stack([us, vs, np.ones_like(us)]))).T
    s = (0.074 - CAM['C'][2]) / d[:, 2]
    P = (CAM['C'][None] + s[:, None] * d)[:, :2]
    return rect_yaw(P)


def rect_yaw(P):
    P = np.asarray(P, float)[:, :2]
    c = P.mean(0)
    best = None
    for a in np.radians(np.arange(0, 90, 1.0)):
        Rm = np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
        q = (P - c) @ Rm.T
        ext = q.max(0) - q.min(0)
        ar = ext[0] * ext[1]
        if best is None or ar < best[0]:
            best = (ar, a)
    return float(best[1])


def detect_containers(front, seeds=None):
    """Container centres (u,v) and pixel sets in the current front image."""
    m = track.white_mask(front)
    ys, xs = np.nonzero(m)
    if len(xs) < 100:
        return [], []
    pts = np.stack([xs, ys], 1).astype(np.float32)
    if seeds is None or len(seeds) == 0:
        bl = track.blobs(m, 150)
        seeds = track.split_blobs(bl, 450.0)
    cents = track.kmeans(pts, seeds)
    d = ((pts[:, None, :] - cents[None]) ** 2).sum(-1)
    a = d.argmin(1)
    groups = [pts[a == k] for k in range(len(cents))]
    return [tuple(map(float, c)) for c in cents], groups


def find_step_id(meta):
    best = None
    for p, v in walk(meta):
        if isinstance(v, int) and not isinstance(v, bool):
            k = p.rsplit('/', 1)[-1].lower()
            if k in ('observation_step_id', 'step_id'):
                return v
            if best is None and 'step_id' in k:
                best = v
    return best


def _point_of(entry):
    best = None
    for p, L in numeric_lists(entry):
        if len(L) != 3 or p.endswith('{scalar}'):
            continue
        pl = p.lower()
        sc = 0
        if 'world' in pl:
            sc -= 3
        if any(k in pl for k in ('position', 'point', 'xyz', 'pos')):
            sc -= 1
        if 'cam' in pl or 'pixel' in pl or 'uv' in pl:
            sc += 3
        if best is None or sc < best[0]:
            best = (sc, L)
    if best is None:
        return None
    a = np.array(best[1], float)
    return a if np.all(np.isfinite(a)) else None


_p2p_note = [0]


def pixels_to_world(robot, pix, camera='front', radius=1):
    """World points for pixels (u, v) of the current observation, aligned with the input (None = invalid)."""
    sid = find_step_id(robot.meta)
    if sid is None:
        try:
            robot.observe()
        except Exception:
            pass
        sid = find_step_id(robot.meta)
    if sid is None:
        if _p2p_note[0] == 0:
            log('p2p: no observation step id found')
            _p2p_note[0] = 1
        return None
    out = []
    for i in range(0, len(pix), 32):
        chunk = pix[i:i + 32]
        sel = [{'camera': camera, 'u': float(u), 'v': float(v)} for u, v in chunk]
        try:
            res = call_tool(robot.ctx, 'p2p', observation_step_id=int(sid), selections=sel, depth_window_radius=int(radius))
        except Exception as e:
            log('p2p failed', str(e)[:300])
            return None
        meta, _ = parse_reply(res)
        if _p2p_note[0] < 2:
            log('p2p reply sample:', json.dumps(meta)[:800])
            _p2p_note[0] = 2
        entries = None
        for p, v in walk(meta):
            if isinstance(v, list) and len(v) == len(chunk) and all(isinstance(x, (dict, list)) or x is None for x in v):
                if v and isinstance(v[0], list) and len(v[0]) != 3:
                    continue
                entries = v
                break
        if entries is None:
            return None
        for e in entries:
            if e is None:
                out.append(None)
            elif isinstance(e, list) and len(e) == 3 and all(isinstance(x, (int, float)) for x in e):
                out.append(np.array(e, float))
            else:
                out.append(_point_of(e))
    return out


def select_calibration(robot, front):
    """Choose the front-camera model that agrees with depth back-projection."""
    pix = []
    for v in (60, 110, 160, 210, 245):
        for u in (20, 75, 128, 181, 236):
            pix.append((u, v))
    m = track.white_mask(front) if front is not None else None
    if m is not None:
        ys, xs = np.nonzero(m)
        if len(xs):
            idx = np.linspace(0, len(xs) - 1, min(len(xs), 7)).astype(int)
            pix += [(int(xs[i]), int(ys[i])) for i in idx]
    W = pixels_to_world(robot, pix)
    if not W:
        log('calibration: depth back-projection unavailable; keeping', CAM['source'])
        return None
    pairs = [(np.array(pp, float), w) for pp, w in zip(pix, W) if w is not None and np.linalg.norm(w) < 5]
    if len(pairs) < 6:
        log('calibration: too few valid depth points', len(pairs))
        return None
    cands = [('default', FRONT_K, FRONT_EXT)] + calib_candidates(robot.obs_meta or robot.meta)
    res = []
    for name, K, E in cands:
        set_camera(K, E, name)
        errs = []
        for uv, w in pairs:
            try:
                q = world_to_pix(w)
                errs.append(min(np.linalg.norm(q - uv), np.linalg.norm(q - (uv + 0.5))))
            except Exception:
                errs.append(1e9)
        res.append((float(np.median(errs)), name, K, E))
    res.sort(key=lambda t: t[0])
    for e, n, _, _ in res[:6]:
        log(f'calibration candidate {n}: median reproj err {e:.2f}px')
    e, n, K, E = res[0]
    set_camera(K, E, n)
    zs = [w[2] for _, w in pairs]
    log(f'calibration: using {n} (err {e:.2f}px); depth z range {min(zs):.3f}..{max(zs):.3f}')
    return e


def container_world(robot, pts):
    """Container top centre / height / yaw from depth back-projection of its blob pixels."""
    if pts is None or len(pts) < 10:
        return None
    idx = np.linspace(0, len(pts) - 1, min(len(pts), 64)).astype(int)
    pix = [(float(pts[i][0]), float(pts[i][1])) for i in idx]
    W = pixels_to_world(robot, pix)
    if not W:
        return None
    P = np.array([w for w in W if w is not None and np.linalg.norm(w) < 5 and -0.05 < w[2] < 0.15])
    if len(P) < 8:
        return None
    top = float(np.percentile(P[:, 2], 90))
    T = P[P[:, 2] > top - 0.008]
    if len(T) < 4:
        return None
    yaw = rect_yaw(T) if len(T) >= 8 else None
    return {'x': float(T[:, 0].mean()), 'y': float(T[:, 1].mean()), 'top': top, 'yaw': yaw, 'n': int(len(T))}


# ----------------------------------------------------------------------------- robot

class Robot:
    def __init__(self, ctx):
        self.ctx = ctx
        self.state = StateReader()
        self.meta = {}
        self.images = []
        self.ended = False
        self.complete = False
        self.steps = 0
        self.remaining = None
        self.grip_close = 1.0    # MCP doc: +1 closes, -1 opens
        self.grip_cmd = -1.0     # current gripper command (open)
        self.est_pos = HOME_TCP.copy()   # dead-reckoning fallback
        self.est_yaw = 0.0
        self.yaw_ok = True
        self._obs_note = False
        self.yaw_sign_flips = 0
        self.obs_meta = {}
        self.loc_mode = 'calib'

    def observe(self):
        res = call_tool(self.ctx, 'observe')
        self.meta, self.images = parse_reply(res)
        self.obs_meta = self.meta
        self._update_flags(self.meta)
        return self.meta, self.images

    def _update_flags(self, meta):
        for p, v in walk(meta):
            pl = p.lower()
            if pl.endswith('/episode_ended') and v is True:
                self.ended = True
            if pl.endswith('/task_complete') and v is True:
                self.complete = True
            if pl.endswith('/terminated') and v is True:
                self.ended = True
            if pl.endswith('/truncated') and v is True:
                self.ended = True
            if 'episode_limits' in pl and isinstance(v, (int, float)) and not isinstance(v, bool):
                if 'remaining' in pl.rsplit('/', 1)[-1]:
                    self.remaining = v

    def step(self, rows):
        if self.ended:
            return False
        rows = [[float(max(-1.0, min(1.0, x))) for x in r] for r in rows]
        if self.remaining is not None and self.remaining <= 0:
            self.ended = True
            return False
        try:
            res = call_tool(self.ctx, 'step', actions=rows)
        except Exception as e:
            log('step error', repr(e)[:300])
            self.ended = self.ended or ('ended' in str(e).lower())
            # refresh status from observation
            try:
                self.observe()
            except Exception:
                pass
            return False
        self.steps += len(rows)
        meta, images = parse_reply(res)
        self.meta, self.images = meta, images
        self._update_flags(meta)
        if not self.ended and self.state.pos_path is not None and self.state.pos(meta) is None:
            # step reply without proprio state: fetch the cached observation (no physics)
            try:
                m2, im2 = parse_reply(call_tool(self.ctx, 'observe'))
                if self.state.pos(m2) is not None:
                    if not self._obs_note:
                        log('step reply lacks state; using observe after steps')
                        self._obs_note = True
                    self.meta = m2
                    if im2:
                        self.images = im2
                    self._update_flags(m2)
            except Exception as e:
                log('observe after step failed', repr(e)[:200])
        for r in rows:
            self.est_pos = self.est_pos + np.array(r[:3]) * 0.05 * 0.9
            self.est_yaw += r[5] * 0.5 * 0.9
        return True

    def pos(self):
        p = self.state.pos(self.meta)
        return p

    def yaw(self):
        return self.state.yaw(self.meta)

    def fingers(self):
        f = self.state.fingers(self.meta)
        if f is None:
            try:
                _, w = front_from_images(self.meta, self.images)
                f = wrist_finger_width(w)
            except Exception:
                f = None
        return f

    def calibrate_gripper(self):
        """At home: check which gripper sign closes the fingers."""
        f0 = self.fingers()
        if f0 is None:
            log('gripper calib: no finger reading; trusting doc (+1 closes)')
            return
        for sign in (self.grip_close, -self.grip_close):
            for _ in range(8):
                self.step([[0, 0, 0, 0, 0, 0, sign]])
            f1 = self.fingers()
            log(f'gripper calib: cmd {sign:+.0f}: fingers {f0} -> {f1}')
            if f1 is not None and f1 < f0 - 0.01:
                self.grip_close = sign
                break
            f0 = f1 if f1 is not None else f0
        self.grip_cmd = -self.grip_close
        for _ in range(10):
            self.step([[0, 0, 0, 0, 0, 0, -self.grip_close]])
            f = self.fingers()
            if f is not None and f > 0.038:
                break
        log(f'gripper calib done: close={self.grip_close:+.0f} fingers now {self.fingers()}')

    def front(self):
        f, _ = front_from_images(self.meta, self.images)
        return f

    def move_to(self, target, yaw=None, tol=0.003, vmax=0.3, max_steps=120, slow_z=None):
        """Closed-loop Cartesian move (dx, dy, dz rows scaled 0.05 m)."""
        target = np.asarray(target, float)
        stall = 0
        best = 1e9
        y0 = None
        ysteps = 0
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
            cy = self.yaw() if (yaw is not None and self.yaw_ok) else None
            if cy is not None:
                yerr = wrap(yaw - cy)
            elif yaw is not None and self.yaw_ok and not closed:
                yerr = wrap(yaw - self.est_yaw)
            if cy is not None and yaw is not None:
                if y0 is None:
                    y0 = abs(yerr)
                elif abs(yerr) > y0 + 0.15 and ysteps >= 3:
                    if self.yaw_sign_flips == 0:
                        self.state.yaw_sign = -self.state.yaw_sign
                        self.yaw_sign_flips = 1
                        log('yaw diverged: flipping yaw measurement sign')
                        return self.move_to(target, choose_yaw(yaw, self.yaw()), tol, vmax, max_steps - k, slow_z)
                    log('yaw diverged again: disabling yaw control')
                    self.yaw_ok = False
                    yerr = 0.0
                    yaw = None
            if dist < tol and (abs(yerr) < math.radians(3) or ysteps > 40):
                return True
            if not closed and dist < tol * 2:
                return True
            if dist < best - 0.0005:
                best = dist; stall = 0
            else:
                stall += 1
            if stall > 15 and abs(yerr) < math.radians(5):
                log(f'move_to stall dist={dist:.4f} target={np.round(target,3).tolist()}')
                return dist < 0.01
            v = vmax
            if slow_z is not None and p[2] < slow_z:
                v = min(v, 0.12)
            d = err / 0.05 * (0.8 if closed else 1.0)
            if not closed:
                v = min(v, 0.2)
            n = np.linalg.norm(d)
            if n > v:
                d = d * (v / n)
            dr = 0.0
            if yerr:
                dr = max(-0.4, min(0.4, yerr / 0.5 * 0.8))
                ysteps += 1
            self.step([[d[0], d[1], d[2], 0.0, 0.0, dr, self.grip_cmd]])
        log(f'move_to max steps target={np.round(target,3).tolist()}')
        return False

    def hold_gripper(self, cmd, n=10):
        self.grip_cmd = cmd
        last = None
        for i in range(n):
            if self.ended:
                return
            self.step([[0, 0, 0, 0, 0, 0, cmd]])
            f = self.fingers()
            if f is not None and last is not None and abs(f - last) < 1e-4 and i >= 3:
                break
            last = f

    def close(self, n=12):
        self.hold_gripper(self.grip_close, n)

    def open(self, n=10):
        self.hold_gripper(-self.grip_close, n)


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def choose_yaw(cont_yaw, cur_yaw):
    """Gripper yaw equivalent to container yaw (mod 90) closest to current yaw."""
    if cur_yaw is None:
        cur_yaw = 0.0
    best = None
    for k in range(-4, 5):
        y = cont_yaw + k * math.pi / 2
        d = abs(wrap(y - cur_yaw))
        if best is None or d < best[0]:
            best = (d, y)
    return wrap(best[1])


# ----------------------------------------------------------------------------- task logic

def parse_targets(text):
    cols = re.findall(r'hiding the (red|green|blue) cube', text.lower())
    if not cols:
        cols = re.findall(r'\b(red|green|blue)\b', text.lower())
    out = []
    for c in cols:
        if c not in out:
            out.append(c)
    return out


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


def cube_visible_near(front, color, uv, radius=30):
    if front is None:
        return None
    m = track.cube_masks(front)[color]
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        return False
    d = np.hypot(xs - uv[0], ys - uv[1])
    return int((d < radius).sum()) >= 6


def white_frac(front, uv, r=5):
    if front is None:
        return None
    m = track.white_mask(front)
    u, v = int(round(uv[0])), int(round(uv[1]))
    win = m[max(0, v - r):v + r + 1, max(0, u - r):u + r + 1]
    return float(win.mean()) if win.size else None


def pick_container(robot, uv, pts, label='', cw=None):
    """Grasp the container whose blob centroid is uv; lift to LIFT_Z. Returns grasp state."""
    w = pix_to_plane(uv[0], uv[1], BLOB_PLANE_Z)
    x, y = float(w[0]), float(w[1])
    try:
        cyaw = container_yaw(pts) if pts is not None and len(pts) > 30 else 0.0
    except Exception:
        cyaw = 0.0
    grasp_z = GRASP_Z
    if cw is not None:
        log(f'depth container: ({cw["x"]:.3f},{cw["y"]:.3f}) top={cw["top"]:.3f} n={cw["n"]} '
            f'yaw={None if cw["yaw"] is None else round(math.degrees(cw["yaw"]), 1)} | ray-plane ({x:.3f},{y:.3f}) mode={robot.loc_mode}')
        if robot.loc_mode == 'depth':
            x, y = cw['x'], cw['y']
            if cw['yaw'] is not None:
                cyaw = cw['yaw']
        elif math.hypot(cw['x'] - x, cw['y'] - y) > 0.015:
            log('WARNING: ray-plane and depth positions disagree by >1.5cm')
        if 0.05 < cw['top'] < 0.11:
            grasp_z = cw['top'] - 0.011
    gy = choose_yaw(cyaw, robot.yaw() if robot.yaw() is not None else robot.est_yaw)
    log(f'pick {label}: uv={np.round(uv,1).tolist()} world=({x:.3f},{y:.3f}) grasp_z={grasp_z:.3f} cont_yaw={math.degrees(cyaw):.1f} grip_yaw={math.degrees(gy):.1f}')
    robot.open(4)
    robot.move_to([x, y, APPROACH_Z], yaw=gy, tol=0.004, vmax=0.4, max_steps=150)
    # verify yaw control works; disable if it does not track
    robot.move_to([x, y, APPROACH_Z], yaw=gy, tol=0.003, vmax=0.2, max_steps=40)
    prev = None
    for it in range(3):
        wr = wrist_refine(robot, x, y)
        if wr is None:
            break
        if math.hypot(wr['x'] - x, wr['y'] - y) > 0.03:
            log('wrist refine: centre moved >3cm; ignoring')
            break
        converged = prev is not None and math.hypot(wr['x'] - prev['x'], wr['y'] - prev['y']) < 0.003 and \
            abs(wrap(4 * (wr['yaw'] - prev['yaw']))) / 4 < math.radians(4)
        prev = wr
        x, y = wr['x'], wr['y']
        if robot.yaw_ok:
            gy = choose_yaw(wr['yaw'], robot.yaw() if robot.yaw() is not None else gy)
        if 0.05 < wr['top'] < 0.11:
            grasp_z = wr['top'] - 0.011
        log(f'refined target ({x:.3f},{y:.3f}) yaw={math.degrees(gy):.1f} grasp_z={grasp_z:.3f}')
        robot.move_to([x, y, APPROACH_Z], yaw=gy, tol=0.003, vmax=0.2, max_steps=40)
        if converged:
            break
    robot.move_to([x, y, grasp_z], yaw=gy, tol=0.003, vmax=0.3, max_steps=120, slow_z=grasp_z + 0.047)
    f_before = robot.fingers()
    robot.close(14)
    f_after = robot.fingers()
    log(f'fingers before={f_before} after={f_after}')
    if f_before is not None and f_after is not None and f_after > 0.037:
        log('gripper did not close: flipping gripper sign')
        robot.grip_close = -robot.grip_close
        robot.close(14)
        f_after = robot.fingers()
        log(f'fingers after flip={f_after}')
    grasped = None
    if f_after is not None:
        grasped = 0.008 < f_after < 0.035
    if grasped is False:
        # missed: re-open, re-centre a little lower and retry once
        log('grasp missed; retry lower')
        robot.open(10)
        robot.move_to([x, y, grasp_z - 0.008], yaw=gy, tol=0.003, vmax=0.15, max_steps=40)
        robot.close(14)
        f_after = robot.fingers()
        grasped = None if f_after is None else (0.008 < f_after < 0.035)
        log(f'retry fingers={f_after}')
    robot.move_to([x, y, LIFT_Z], yaw=None, tol=0.006, vmax=0.3, max_steps=80)
    return {'x': x, 'y': y, 'yaw': gy, 'grasped': grasped, 'grasp_z': grasp_z}


def _white(rgb):
    a = np.asarray(rgb)[..., :3].astype(np.float32)
    mx = a.max(-1); mn = a.min(-1)
    return ((mx - mn) / np.maximum(mx, 1.0) < 0.18) & (mx > 120)


def _boundary(mask):
    m = mask.copy()
    inner = m.copy()
    inner[1:-1, 1:-1] = m[1:-1, 1:-1] & m[:-2, 1:-1] & m[2:, 1:-1] & m[1:-1, :-2] & m[1:-1, 2:]
    inner[0, :] = inner[-1, :] = inner[:, 0] = inner[:, -1] = False
    return m & ~inner


def wrist_refine(robot, x, y, top_guess=0.074):
    """Container top centre / height / yaw from the wrist camera (depth back-projection)."""
    try:
        _, wr = front_from_images(robot.meta, robot.images)
        if wr is None:
            return None
        m = _white(wr)
        bl = track.blobs(m, 25)
        if not bl:
            log('wrist refine: no white blobs')
            return None
        lab, _ = track.label(m)
        best = None
        for b in sorted(bl, key=lambda b: -b['area'])[:5]:
            pts = b['pts']
            idx = np.linspace(0, len(pts) - 1, min(len(pts), 12)).astype(int)
            W = pixels_to_world(robot, [(float(pts[i][0]), float(pts[i][1])) for i in idx], camera='wrist', radius=1)
            if not W:
                return None
            P = np.array([w for w in W if w is not None and 0.02 < w[2] < 0.13])
            if len(P) < 4:
                continue
            c = np.median(P[:, :2], 0)
            d = math.hypot(c[0] - x, c[1] - y)
            if best is None or d < best[0]:
                best = (d, b, P)
        if best is None or best[0] > 0.035:
            log(f'wrist refine: no blob near target (best {None if best is None else round(best[0], 3)})')
            return None
        d, b, P0 = best
        top = float(np.percentile(P0[:, 2], 80))
        bm = np.zeros_like(m)
        bp = b['pts'].astype(int)
        bm[bp[:, 1], bp[:, 0]] = True
        edge = np.stack(np.nonzero(_boundary(bm))[::-1], 1)
        idx = np.linspace(0, len(edge) - 1, min(len(edge), 64)).astype(int)
        E = pixels_to_world(robot, [(float(edge[i][0]), float(edge[i][1])) for i in idx], camera='wrist', radius=0) or []
        idx2 = np.linspace(0, len(bp) - 1, min(len(bp), 32)).astype(int)
        I = pixels_to_world(robot, [(float(bp[i][0]), float(bp[i][1])) for i in idx2], camera='wrist', radius=0) or []
        allp = [w for w in list(E) + list(I) if w is not None and 0.02 < w[2] < 0.13]
        if len(allp) < 10:
            return None
        A = np.array(allp)
        top = float(np.percentile(A[:, 2], 80))
        T = A[np.abs(A[:, 2] - top) < 0.004]
        Ew = np.array([w for w in E if w is not None and abs(w[2] - top) < 0.004]) if E else np.zeros((0, 3))
        if len(T) < 10:
            return None
        # centre: middle of the extents along the fitted rectangle axes
        yaw = rect_yaw(Ew if len(Ew) >= 12 else T)
        Rm = np.array([[math.cos(yaw), math.sin(yaw)], [-math.sin(yaw), math.cos(yaw)]])
        q = T[:, :2] @ Rm.T
        mid = 0.5 * (q.max(0) + q.min(0))
        ext = q.max(0) - q.min(0)
        cxy = Rm.T @ mid
        res = {'x': float(cxy[0]), 'y': float(cxy[1]), 'top': top, 'yaw': float(yaw), 'n': int(len(T)),
               'ext': [round(float(e), 3) for e in ext], 'dist': round(d, 3)}
        log('wrist refine:', res)
        if not (0.02 < ext[0] < 0.07 and 0.02 < ext[1] < 0.07):
            log('wrist refine: implausible extent; ignoring yaw/centre')
            return None
        return res
    except Exception:
        log('wrist refine error', traceback.format_exc()[-500:])
        return None


def place_back(robot, g):
    robot.move_to([g['x'], g['y'], g.get('grasp_z', GRASP_Z) + 0.017], yaw=None, tol=0.004, vmax=0.3, max_steps=80, slow_z=0.12)
    robot.open(10)
    robot.move_to([g['x'], g['y'], APPROACH_Z], yaw=None, tol=0.008, vmax=0.4, max_steps=60)


def _slim(o, depth=0):
    if isinstance(o, dict):
        return {k: _slim(v, depth + 1) for k, v in list(o.items())[:80]}
    if isinstance(o, list):
        if len(o) > 40:
            return [_slim(v, depth + 1) for v in o[:20]] + [f'...({len(o)} items)']
        return [_slim(v, depth + 1) for v in o]
    if isinstance(o, str) and len(o) > 500:
        return o[:500] + '...'
    return o


def save_diag(name, obj):
    try:
        os.makedirs(OUT_DIR, exist_ok=True)
        with open(os.path.join(OUT_DIR, name), 'w') as fh:
            json.dump(_slim(obj), fh, indent=1, default=str)
    except Exception as e:
        log('save_diag failed', name, e)


def save_img(name, arr):
    try:
        from PIL import Image
        os.makedirs(OUT_DIR, exist_ok=True)
        Image.fromarray(np.asarray(arr, np.uint8)).save(os.path.join(OUT_DIR, name))
    except Exception as e:
        log('save_img failed', name, e)


def describe_images(images):
    out = []
    for b in images:
        d = {k: (v if k != 'data' else f'<{len(v)} b64 chars>') for k, v in b.items()}
        try:
            im = decode_image(b)
            d['_pil'] = [im.mode, im.size]
        except Exception as e:
            d['_pil'] = str(e)[:100]
        out.append(d)
    return out


def run(ctx):
    robot = Robot(ctx)
    files0 = list_media_files()
    log(f'start; media files on disk: {len(files0)}; cwd={os.getcwd()}')
    for fpath in sorted(files0, key=natural_key)[:30]:
        log('  file', fpath)
    if len(files0) > 30:
        log('  ... last files:', sorted(files0, key=natural_key)[-5:])
    try:
        with open(os.path.join(OUT_DIR, 'diag_files.txt'), 'w') as fh:
            for fpath in sorted(files0, key=natural_key):
                fh.write(fpath + '\n')
        tops = {}
        for fpath in files0:
            k = os.path.dirname(fpath)
            tops[k] = tops.get(k, 0) + 1
        log('media dirs:', json.dumps(tops)[:1500])
    except Exception:
        pass
    status_meta = {}
    try:
        res = call_tool(ctx, 'status')
        status_meta, _ = parse_reply(res)
        log('status:', json.dumps(status_meta)[:1500])
    except Exception as e:
        log('status failed', repr(e)[:200])
    meta, images = robot.observe()
    try:
        slim = json.dumps(meta)[:3000]
    except Exception:
        slim = str(meta)[:3000]
    log('observe meta:', slim, '| images:', len(images))
    save_diag('diag_observe.json', meta)
    save_diag('diag_status.json', status_meta)
    try:
        di = describe_images(images)
        log('observe images:', json.dumps(di)[:1500])
        save_diag('diag_images.json', di)
        for i, b in enumerate(images):
            try:
                decode_image(b).save(os.path.join(OUT_DIR, f'obs0_img{i}.png'))
            except Exception:
                pass
    except Exception:
        pass
    robot._update_flags(status_meta)
    instr = find_instruction(meta) or find_instruction(status_meta)
    targets = parse_targets(instr)
    log('instruction:', instr, '-> targets', targets)
    if not targets:
        targets = ['red']
    ok = robot.state.calibrate(meta, status_meta)
    if not ok:
        robot.state.calibrate(status_meta)
    try:
        robot.calibrate_gripper()
    except Exception:
        log('gripper calib error', traceback.format_exc()[-500:])
    p = robot.pos()
    log('tcp now', None if p is None else np.round(p, 4).tolist(), 'yaw', robot.yaw(), 'fingers', robot.fingers())

    front_now, wrist_now = front_from_images(meta, images)
    if front_now is None:
        log('no front image in observation!')
    else:
        save_img('front_now.png', front_now)
    if wrist_now is not None:
        save_img('wrist_now.png', wrist_now)

    # ---------------- video analysis
    analysis = None
    try:
        seqs = collect_video(meta, images, files0)
        scored = sorted(((video_quality(s[1]), s[0], s[1]) for s in seqs), key=lambda t: -t[0])
        for sc, name, fr in scored:
            log(f'video candidate {name}: {len(fr)} frames score {sc:.3f}')
        for sc, name, fr in scored:
            if sc < 20:
                continue
            try:
                seq = list(fr)
                if front_now is not None:
                    seq.append(front_now)
                analysis = track.analyse(seq, log=log)
                analysis['source'] = name
                save_img('video_first.png', seq[0])
                save_img('video_mid.png', seq[len(seq) // 2])
                save_img('video_last.png', seq[-1])
                log('analysis:', json.dumps({k: v for k, v in analysis.items() if k in ('positions', 'contents', 'n', 'source')}, default=str)[:800])
                break
            except Exception as e:
                log('analysis failed for', name, repr(e)[:200])
    except Exception:
        log('video collection error', traceback.format_exc()[-800:])

    # ---------------- current containers
    seeds = None
    if analysis is not None:
        seeds = [tuple(p) for p in analysis['positions']]
    cents, groups = detect_containers(front_now, seeds) if front_now is not None else ([], [])
    log('containers now', [tuple(round(c, 1) for c in cc) for cc in cents])
    try:
        err = select_calibration(robot, front_now)
        if err is not None and err > 4.0:
            robot.loc_mode = 'depth'
            log('calibration poor: localising containers from depth back-projection')
    except Exception:
        log('select_calibration error', traceback.format_exc()[-600:])
    cworld = []
    for i, c in enumerate(cents):
        try:
            cw = container_world(robot, groups[i])
        except Exception:
            cw = None
            log('container_world error', traceback.format_exc()[-300:])
        cworld.append(cw)
        w = pix_to_plane(c[0], c[1], BLOB_PLANE_Z)
        log(f'container {i}: uv={np.round(c,1).tolist()} ray-plane=({w[0]:.3f},{w[1]:.3f}) depth={cw}')
    contents = [None] * len(cents)
    if analysis is not None and cents:
        for i, c in enumerate(cents):
            P = np.array(analysis['positions'])
            j = int(np.hypot(P[:, 0] - c[0], P[:, 1] - c[1]).argmin())
            contents[i] = analysis['contents'][j]
        log('contents', contents, 'source', analysis.get('source'))
    else:
        log('NO VIDEO ANALYSIS: will guess and verify by lifting')

    tried = set()
    for ti, color in enumerate(targets):
        if robot.ended:
            break
        order = [i for i, c in enumerate(contents) if c == color]
        unknown = [i for i, c in enumerate(contents) if c is None]
        others = [i for i in range(len(cents)) if i not in order and i not in unknown]
        order = [i for i in order + unknown + others if i not in tried]
        success = False
        for attempt, ci in enumerate(order[:4]):
            if robot.ended:
                break
            outcome = None
            verify_blind = False
            for gtry in range(3):
                g = pick_container(robot, cents[ci], groups[ci] if ci < len(groups) else None,
                                   label=f'{color}#{attempt}.{gtry}', cw=cworld[ci] if ci < len(cworld) else None)
                fr = robot.front()
                try:
                    save_img(f'lift_{color}_{attempt}_{gtry}.png', fr)
                except Exception:
                    pass
                cube_uv = world_to_pix([g['x'], g['y'], 0.01]) if robot.loc_mode != 'depth' else np.array(cents[ci])
                vis = cube_visible_near(fr, color, cube_uv)
                wf = white_frac(fr, cube_uv)
                seen = [c for c in track.COLORS if c != color and cube_visible_near(fr, c, cube_uv)]
                log(f'after lift: complete={robot.complete} ended={robot.ended} cube_visible={vis} '
                    f'white_frac={wf} other_cubes={seen} grasped={g["grasped"]} fingers={robot.fingers()} steps={robot.steps}')
                if robot.complete or robot.ended:
                    outcome = 'done'
                    break
                if vis:
                    outcome = 'target'
                    break
                lifted = (wf is not None and wf < 0.6) or bool(seen)
                if g['grasped'] is True and wf is None:
                    lifted = True
                if lifted:
                    outcome = 'wrong'
                    for c in seen:
                        for k in range(len(contents)):
                            if contents[k] == c:
                                contents[k] = None
                        contents[ci] = c
                    break
                if wf is None and g['grasped'] is None:
                    verify_blind = True
                # container still in place: the grasp failed
                log('container not lifted; reopening and retrying')
                robot.open(10)
                robot.move_to([g['x'], g['y'], APPROACH_Z], yaw=None, tol=0.006, vmax=0.4, max_steps=40)
                if g['grasped'] is None and robot.fingers() is None and gtry == 0:
                    log('no finger feedback: flipping gripper sign for retry')
                    robot.grip_close = -robot.grip_close
                    robot.grip_cmd = -robot.grip_close
            if outcome == 'done':
                success = robot.complete
                break
            tried.add(ci)
            if outcome is None and verify_blind and analysis is not None and contents[ci] == color and attempt == 0:
                outcome = 'target'   # no way to verify the lift: trust the video analysis
            if outcome == 'target':
                success = True
                for k in range(len(contents)):
                    if contents[k] == color and k != ci:
                        contents[k] = None
                contents[ci] = color
                if ti < len(targets) - 1:
                    place_back(robot, g)
                break
            log('target cube not seen under this container; placing back')
            place_back(robot, g)
        if not success and not robot.ended:
            log('target', color, 'not confirmed')
    # final: hold still a few steps so the success check can register
    if not robot.ended and not robot.complete:
        for _ in range(5):
            if robot.ended or robot.complete:
                break
            robot.step([[0, 0, 0, 0, 0, 0, robot.grip_cmd]])
    log(f'done: complete={robot.complete} ended={robot.ended} steps={robot.steps}')
    try:
        save_img('front_final.png', robot.front())
        save_diag('diag_last_reply.json', robot.meta)
    except Exception:
        pass


def main(ctx):
    try:
        run(ctx)
    except Exception:
        log('FATAL', traceback.format_exc()[-2000:])

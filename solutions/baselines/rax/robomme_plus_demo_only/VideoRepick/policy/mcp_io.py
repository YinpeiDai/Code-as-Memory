"""Defensive parsing of MCP replies whose exact layout was never observed live.

Everything here tolerates unknown formats: images are recognised from content blocks or
base64 strings, the TCP state is discovered by matching the known home pose, and the
conditioning video is searched for in the reply, referenced files and the run's frames dir.
"""
import base64
import glob
import io
import json
import math
import os
import re
import time

import numpy as np

try:
    from PIL import Image
except Exception:  # pragma: no cover
    Image = None

HOME = np.array([-0.0605, 0.0, 0.5211])
_HERE = os.path.dirname(os.path.abspath(__file__))
_REFS = None


def refs():
    global _REFS
    if _REFS is None:
        d = np.load(os.path.join(_HERE, 'refs.npz'))
        _REFS = {'front': d['front'].astype(np.float32), 'wrist': d['wrist'].astype(np.float32)}
    return _REFS


# ---------------------------------------------------------------- raw calls
def raw_call(ctx, tool, **arguments):
    """Like ctx.call but without the 32 MiB line limit (large video replies)."""
    if not all(hasattr(ctx, a) for a in ('_reader', '_writer', '_request_lock')) or \
            getattr(ctx, '_reader', None) is None:
        return ctx.call(tool, **arguments)
    with ctx._request_lock:
        ctx._sequence += 1
        req = {"jsonrpc": "2.0", "id": ctx._sequence, "method": "tools/call",
               "params": {"name": tool, "arguments": arguments}}
        ctx._writer.write(json.dumps(req, allow_nan=False) + "\n")
        ctx._writer.flush()
        while True:
            line = ctx._reader.readline()
            if not line:
                raise RuntimeError('MCP channel closed')
            try:
                resp = json.loads(line)
            except Exception:
                continue
            if isinstance(resp, dict) and resp.get('id') == ctx._sequence:
                break
            # notifications or stale lines: skip
        if 'error' in resp:
            raise RuntimeError('MCP tool failed: ' + json.dumps({'error': resp['error']}))
        result = resp['result']
        if result.get('isError'):
            text = next((b.get('text', '') for b in result.get('content', []) if b.get('type') == 'text'), '')
            raise RuntimeError('MCP tool failed: ' + text)
        return result


TOOL_NAMES = {
    'observe': ['plus_observe', 'robomme_observe'],
    'step': ['plus_step', 'robomme_step'],
    'status': ['plus_status', 'robomme_status'],
}
_RESOLVED = {}


def call_tool(ctx, kind, **arguments):
    """Call the robot tool of a given kind ('observe', 'step', 'status'), trying the known
    names (plus_* first) and remembering the one that works."""
    names = TOOL_NAMES[kind]
    if kind in _RESOLVED:
        return raw_call(ctx, _RESOLVED[kind], **arguments)
    last = None
    for name in names:
        try:
            r = raw_call(ctx, name, **arguments)
            _RESOLVED[kind] = name
            return r
        except RuntimeError as e:
            msg = str(e).lower()
            last = e
            if any(k in msg for k in ('unknown tool', 'not found', 'no such tool', 'unknown_tool',
                                      'not available', 'invalid tool', 'tool not', 'not allowed',
                                      'method not found', '-32601', '-32602')):
                continue
            _RESOLVED[kind] = name
            raise
    raise last


# ---------------------------------------------------------------- reply parsing
def decode_image_bytes(data):
    if Image is None:
        return None
    try:
        im = Image.open(io.BytesIO(data))
        im.load()
        return im
    except Exception:
        return None


def pil_to_rgb(im):
    """Return HxWx3 uint8 for colour images, else None."""
    if im is None:
        return None
    if im.mode in ('RGB', 'RGBA', 'P'):
        a = np.asarray(im.convert('RGB'))
        return a
    return None


def split_reply(result):
    """-> (meta dict merged from JSON text blocks, list of texts, list of images (PIL), raw blocks)."""
    content = result.get('content', []) if isinstance(result, dict) else []
    meta = {}
    texts = []
    images = []
    for b in content:
        if not isinstance(b, dict):
            continue
        t = b.get('type')
        if t == 'text':
            txt = b.get('text', '')
            texts.append(txt)
            try:
                j = json.loads(txt)
                if isinstance(j, dict):
                    for k, v in j.items():
                        meta.setdefault(k, v)
                elif isinstance(j, list):
                    meta.setdefault('_list', j)
            except Exception:
                pass
        elif t == 'image':
            try:
                im = decode_image_bytes(base64.b64decode(b.get('data', '')))
                images.append({'img': im, 'mime': b.get('mimeType'), 'block': b})
            except Exception:
                pass
        elif t == 'resource':
            r = b.get('resource', {}) or {}
            if r.get('blob'):
                try:
                    im = decode_image_bytes(base64.b64decode(r['blob']))
                    images.append({'img': im, 'mime': r.get('mimeType'), 'block': b, 'uri': r.get('uri')})
                except Exception:
                    pass
            elif r.get('text'):
                texts.append(r['text'])
    sc = result.get('structuredContent') if isinstance(result, dict) else None
    if isinstance(sc, dict):
        for k, v in sc.items():
            meta.setdefault(k, v)
    return meta, texts, images


def walk(obj, path=()):
    """Yield (path, value) for every node."""
    yield path, obj
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from walk(v, path + (str(k),))
    elif isinstance(obj, list) and obj and not all(isinstance(x, (int, float)) for x in obj):
        for i, v in enumerate(obj):
            yield from walk(v, path + (str(i),))


def numeric_lists(meta):
    out = []
    for p, v in walk(meta):
        if isinstance(v, list) and v and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
            out.append((p, [float(x) for x in v]))
    return out


def find_strings(meta):
    for p, v in walk(meta):
        if isinstance(v, str):
            yield p, v


def find_instruction(meta, texts):
    best = None
    for p, v in find_strings(meta):
        lv = v.lower()
        if 'pick' in lv and ('block' in lv or 'cube' in lv) and len(v) < 2000:
            if best is None or 'instruction' in '/'.join(p).lower():
                best = v
    if best is None:
        for t in texts:
            m = re.search(r'(watch the video[^"\n]*)', t, re.I)
            if m:
                best = m.group(1)
                break
    return best


_NUM = {'once': 1, 'one': 1, 'twice': 2, 'two': 2, 'thrice': 3, 'three': 3, 'four': 4, 'five': 5}


def parse_count(instr):
    if not instr:
        return 2, 'default'
    s = instr.lower()
    m = re.search(r'for\s+(\w+)\s+times?', s) or re.search(r'(\w+)\s+times', s)
    if m:
        w = m.group(1)
        if w.isdigit():
            return int(w), 'digit'
        if w in _NUM:
            return _NUM[w], 'word'
    for w, n in (('twice', 2), ('thrice', 3), ('once', 1)):
        if w in s:
            return n, 'word'
    if 'again' in s:
        return 1, 'again'
    return 2, 'default'


def find_step_id(meta):
    for p, v in walk(meta):
        if p and p[-1] in ('step_id', 'observation_step_id', 'obs_step_id') and isinstance(v, (int, float)):
            return int(v)
    for p, v in walk(meta):
        if p and 'step' in p[-1].lower() and isinstance(v, int) and not isinstance(v, bool):
            return int(v)
    return None


def find_flag(meta, names):
    found = {}
    for p, v in walk(meta):
        if p and p[-1] in names and isinstance(v, bool) and p[-1] not in found:
            found[p[-1]] = v
    for n in names:
        if n in found:
            return found[n]
    return None


# ---------------------------------------------------------------- camera images
def thumb(rgb):
    im = Image.fromarray(rgb).resize((32, 32), Image.BILINEAR)
    return np.asarray(im).astype(np.float32)


def _is_wrist(rgb):
    """Wrist frames always show the gripper fingers in the bottom band (dark/grey pixels); the
    fixed front view shows only table there. 0 errors on 4340 demo frames."""
    im = np.asarray(rgb)[..., :3].astype(np.float32) / 255.0
    h = im.shape[0]
    if h < 200:
        return None
    mx = im.max(-1); mn = im.min(-1)
    sat = np.where(mx > 0, (mx - mn) / (mx + 1e-9), 0)
    r0, r1 = int(h * 190 / 256), int(h * 250 / 256)
    dark = float((mx[r0:r1] < 0.22).mean())
    g0 = int(h * 200 / 256)
    grey = float(((sat[g0:] < 0.15) & (mx[g0:] > 0.3)).mean())
    return dark > 0.002 or grey > 0.04


def classify_rgb(rgb):
    """('front'|'wrist', dist_front, dist_wrist) -- distances are pseudo-scores (0 = match)."""
    w = _is_wrist(rgb)
    if w is None:
        r = refs()
        t = thumb(rgb)
        df = float(np.abs(t - r['front']).mean())
        dw = float(np.abs(t - r['wrist']).mean())
        return ('front' if df < dw else 'wrist'), df, dw
    return ('wrist', 99.0, 0.0) if w else ('front', 0.0, 99.0)


def current_cameras(images, meta=None):
    """Pick the current front and wrist RGB frames from a reply's images."""
    rgbs = []
    for i, d in enumerate(images):
        a = pil_to_rgb(d['img'])
        if a is not None and a.ndim == 3 and a.shape[0] >= 64:
            rgbs.append((i, a))
    front = wrist = None
    # Prefer the last front-like and last wrist-like 256x256 images (current frame comes last
    # in a sequence; for a plain observation there is one of each).
    scored = [(i, a) + classify_rgb(a) for i, a in rgbs if a.shape[:2] == (256, 256)]
    fr = [s for s in scored if s[2] == 'front' and s[3] < 18]
    wr = [s for s in scored if s[2] == 'wrist' or s[3] >= 18]
    if fr:
        front = fr[-1][1]
    if wr:
        wrist = [s for s in wr if s not in fr][-1][1] if [s for s in wr if s not in fr] else None
    if front is None and len(scored) >= 1:
        front = scored[0][1]
    if wrist is None and len(scored) >= 2:
        wrist = scored[1][1]
    return front, wrist, scored


# ---------------------------------------------------------------- state discovery
def _quat_yaw(q, order):
    if order == 'wxyz':
        w, x, y, z = q
    else:
        x, y, z, w = q
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    r00 = 1 - 2 * (y * y + z * z)
    r10 = 2 * (x * y + w * z)
    return math.atan2(r10, r00)


def _rotvec_yaw(v):
    th = math.sqrt(sum(c * c for c in v))
    if th < 1e-6:
        return 0.0
    ax = [c / th for c in v]
    c, s = math.cos(th), math.sin(th)
    x, y, z = ax
    r00 = c + x * x * (1 - c)
    r10 = y * x * (1 - c) + z * s
    return math.atan2(r10, r00)


def _euler_yaw(v):
    return float(v[2])


class StateReader:
    """Finds the TCP position (and yaw) inside an observation's metadata.

    Calibrated at the home pose: a numeric triple close to the known home TCP position
    (or the same up to a constant offset, e.g. flange or base frame).
    """

    def __init__(self, log=print):
        self.log = log
        self.path = None
        self.index = None
        self.offset = np.zeros(3)
        self.rot_kind = None      # 'euler', 'rotvec', 'quat_wxyz', 'quat_xyzw' or None
        self.rot_index = None
        self.alt_kinds = []
        self.finger_index = None

    def calibrate(self, meta):
        cands = []
        for p, v in numeric_lists(meta):
            pl = '/'.join(p).lower()
            if len(v) < 3 or len(v) > 64:
                continue
            for i in range(len(v) - 2):
                t = np.array(v[i:i + 3])
                d = np.abs(t - HOME)
                exact = d.max() < 0.02
                shifted = abs(t[1]) < 0.02 and -0.9 < t[0] < 0.9 and 0.35 < t[2] < 0.8
                if exact or shifted:
                    score = (0 if exact else 1)
                    if any(w in pl for w in ('tcp', 'eef', 'ee_', 'end', 'pose', 'position')):
                        score -= 0.5
                    if 'target' in pl or 'goal' in pl or 'action' in pl:
                        score += 2
                    if 'joint' in pl or 'qpos' in pl:
                        score += 3
                    cands.append((score, p, i, t, v))
        if not cands:
            self.log('[state] no TCP-like triple found in observation metadata')
            return False
        cands.sort(key=lambda c: c[0])
        score, p, i, t, v = cands[0]
        self.path, self.index = p, i
        self.offset = t - HOME
        self.log(f'[state] TCP at {"/".join(p)}[{i}:{i+3}] = {np.round(t, 4).tolist()} '
                 f'offset {np.round(self.offset, 4).tolist()} (from {len(cands)} candidates)')
        self.alternatives = cands[1:6]
        # orientation right after the position
        rest = v[i + 3:]
        kinds = []
        if len(rest) >= 3 and abs(abs(rest[0]) - math.pi) < 0.1 and abs(rest[1]) < 0.1 and abs(rest[2]) < 0.2:
            kinds = ['euler', 'rotvec']
            self.rot_index = i + 3
        elif len(rest) >= 4:
            q = rest[:4]
            if abs(q[0]) < 0.1 and abs(abs(q[1]) - 1) < 0.1:
                kinds = ['quat_wxyz']; self.rot_index = i + 3
            elif abs(abs(q[0]) - 1) < 0.1 and abs(q[3]) < 0.1:
                kinds = ['quat_xyzw']; self.rot_index = i + 3
        if not kinds:
            # orientation elsewhere: look for a quaternion-like 4-vector or euler 3-vector
            for p2, v2 in numeric_lists(meta):
                pl = '/'.join(p2).lower()
                if 'joint' in pl:
                    continue
                if len(v2) == 4 and abs(v2[0]) < 0.1 and abs(abs(v2[1]) - 1) < 0.1:
                    kinds = ['quat_wxyz']; self.rot_path = p2; self.rot_index = 0; break
                if len(v2) == 3 and abs(abs(v2[0]) - math.pi) < 0.1 and abs(v2[1]) < 0.1 and \
                        any(w in pl for w in ('rot', 'euler', 'orient', 'rpy', 'axis', 'angle', 'ori', 'aa')):
                    kinds = ['euler', 'rotvec']; self.rot_path = p2; self.rot_index = 0; break
        self.alt_kinds = kinds
        self.rot_kind = kinds[0] if kinds else None
        self.log(f'[state] rotation interpretation candidates {kinds}')
        # gripper finger widths: a pair of ~0.04 values right after position + 3-D rotation
        self.finger_index = None
        try:
            fi = i + 6
            if len(v) >= fi + 2 and all(0.0 <= float(x) <= 0.06 for x in v[fi:fi + 2]):
                self.finger_index = fi
            elif len(v) >= i + 9 and all(0.0 <= float(x) <= 0.06 for x in v[i + 7:i + 9]):
                self.finger_index = i + 7      # quaternion orientation
        except Exception:
            self.finger_index = None
        self.finger_path = None
        if self.finger_index is None:
            for p2, v2 in numeric_lists(meta):
                pl = '/'.join(p2).lower()
                if any(w in pl for w in ('grip', 'finger')) and 1 <= len(v2) <= 2 and \
                        all(0.0 <= float(x) <= 0.06 for x in v2) and 'action' not in pl:
                    self.finger_path = p2
                    break
        self.log(f'[state] finger index {self.finger_index} path {self.finger_path}')
        return True

    def _get(self, meta, path):
        cur = meta
        for k in path:
            if isinstance(cur, dict):
                if k not in cur:
                    return None
                cur = cur[k]
            elif isinstance(cur, list):
                try:
                    cur = cur[int(k)]
                except Exception:
                    return None
            else:
                return None
        return cur

    def read(self, meta):
        """-> dict(pos=np.array(3), yaw=float|None, yaws={kind: yaw}) or None."""
        if self.path is None or not isinstance(meta, dict):
            return None
        v = self._get(meta, self.path)
        if not isinstance(v, list) or len(v) < self.index + 3:
            return None
        try:
            pos = np.array([float(x) for x in v[self.index:self.index + 3]]) - self.offset
        except Exception:
            return None
        yaws = {}
        rv = v
        if getattr(self, 'rot_path', None) is not None:
            rv = self._get(meta, self.rot_path)
        if isinstance(rv, list) and self.rot_index is not None:
            try:
                r = [float(x) for x in rv[self.rot_index:self.rot_index + 4]]
                for kind in self.alt_kinds:
                    if kind == 'euler':
                        yaws[kind] = _euler_yaw(r[:3])
                    elif kind == 'rotvec':
                        yaws[kind] = _rotvec_yaw(r[:3])
                    elif kind == 'quat_wxyz':
                        yaws[kind] = _quat_yaw(r[:4], 'wxyz')
                    elif kind == 'quat_xyzw':
                        yaws[kind] = _quat_yaw(r[:4], 'xyzw')
            except Exception:
                pass
        yaw = yaws.get(self.rot_kind) if self.rot_kind else None
        out = {'pos': pos, 'yaw': yaw, 'yaws': yaws}
        if self.finger_index is not None and len(v) >= self.finger_index + 2:
            try:
                out['fingers'] = [float(x) for x in v[self.finger_index:self.finger_index + 2]]
            except Exception:
                pass
        elif getattr(self, 'finger_path', None) is not None:
            fv = self._get(meta, self.finger_path)
            try:
                if isinstance(fv, list) and fv:
                    out['fingers'] = [float(x) for x in fv[:2]]
            except Exception:
                pass
        try:
            if self.rot_kind == 'euler' and len(r) >= 3:
                out['roll'] = r[0]; out['pitch'] = r[1]
        except Exception:
            pass
        return out


# ---------------------------------------------------------------- conditioning video
_IMG_EXT = ('.png', '.jpg', '.jpeg', '.webp', '.bmp')
_VID_EXT = ('.mp4', '.avi', '.webm', '.gif', '.mkv', '.mov')


def _nums(s):
    return [int(x) for x in re.findall(r'\d+', s)]


def _sort_key(path):
    base = os.path.basename(path)
    return (_nums(os.path.dirname(path))[-3:], _nums(base), base)


def _load_rgb_file(path):
    try:
        im = Image.open(path)
        im.load()
        return pil_to_rgb(im)
    except Exception:
        return None


def _tiles(rgb):
    """Split composite frames (e.g. front|wrist side by side) into 256x256 tiles."""
    h, w = rgb.shape[:2]
    if (h, w) == (256, 256):
        return [rgb]
    if h % 256 == 0 and w % 256 == 0:
        return [rgb[y:y + 256, x:x + 256] for y in range(0, h, 256) for x in range(0, w, 256)]
    if Image is not None and h > 0 and w > 0 and abs(w / h - 1) < 0.05:
        return [np.asarray(Image.fromarray(rgb).resize((256, 256), Image.BILINEAR))]
    return []


def _front_only(frames):
    out = []
    for f in frames:
        for t in _tiles(f):
            c, df, dw = classify_rgb(t)
            if c == 'front' and df < 18:
                out.append(t)
    return out


def _read_video_file(path, log):
    frames = []
    try:
        import cv2
        cap = cv2.VideoCapture(path)
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(fr[..., ::-1].copy())
        cap.release()
    except Exception as e:
        log(f'[video] cv2 failed on {path}: {e}')
    if not frames and path.endswith('.gif') and Image is not None:
        try:
            im = Image.open(path)
            for i in range(10000):
                im.seek(i); frames.append(np.asarray(im.convert('RGB')))
        except EOFError:
            pass
        except Exception:
            pass
    return frames


def _read_array_file(path):
    frames = []
    try:
        if path.endswith('.npy'):
            arrs = [np.load(path, allow_pickle=False)]
        else:
            d = np.load(path, allow_pickle=False)
            arrs = [d[k] for k in d.files]
        for a in arrs:
            if a.ndim == 4 and a.shape[-1] in (3, 4) and a.dtype == np.uint8:
                frames += [x[..., :3] for x in a]
    except Exception:
        pass
    return frames


def frames_from_paths(paths, log):
    """Load ordered front frames from a list of files (images, videos, arrays, manifests)."""
    imgs = []
    for p in paths:
        pl = p.lower()
        if 'depth' in os.path.basename(pl) or 'seg' in os.path.basename(pl):
            continue
        if pl.endswith(_IMG_EXT):
            a = _load_rgb_file(p)
            if a is not None:
                imgs.append((p, a))
        elif pl.endswith(_VID_EXT):
            for a in _read_video_file(p, log):
                imgs.append((p, a))
        elif pl.endswith(('.npy', '.npz')):
            for a in _read_array_file(p):
                imgs.append((p, a))
    named_front = [a for p, a in imgs if 'front' in os.path.basename(p.lower())]
    if len(named_front) >= 5:
        return _front_only(named_front) or named_front
    return _front_only([a for p, a in imgs])


def manifest_paths(mpath):
    """Ordered file paths mentioned in a manifest JSON."""
    try:
        with open(mpath) as fh:
            j = json.load(fh)
    except Exception:
        return []
    base = os.path.dirname(mpath)
    out = []
    for p, v in walk(j):
        if isinstance(v, str) and v.lower().endswith(_IMG_EXT + _VID_EXT + ('.npy', '.npz')):
            for cand in (v, os.path.join(base, v), os.path.join('/workspace', v)):
                if os.path.isfile(cand):
                    out.append(cand)
                    break
    return out


def video_from_reply(meta, texts, images, log):
    """Conditioning video carried in the reply itself: many images or referenced files."""
    seqs = []
    # 1. many image blocks
    rgbs = [pil_to_rgb(d['img']) for d in images]
    rgbs = [a for a in rgbs if a is not None]
    if len(rgbs) > 4:
        fr = _front_only(rgbs)
        if len(fr) >= 5:
            seqs.append(('reply-images', fr))
    # 2. base64 images or file paths in the metadata
    b64 = []
    paths = []
    for p, v in find_strings(meta):
        if len(v) > 200 and (v.startswith('iVBOR') or v.startswith('/9j/')):
            try:
                a = pil_to_rgb(decode_image_bytes(base64.b64decode(v)))
                if a is not None:
                    b64.append(a)
            except Exception:
                pass
        elif len(v) < 500 and ('/' in v or v.lower().endswith(_IMG_EXT + _VID_EXT)):
            for cand in (v, os.path.join('/workspace', v)):
                if os.path.exists(cand):
                    paths.append(cand)
                    break
    if len(b64) >= 5:
        fr = _front_only(b64)
        if len(fr) >= 5:
            seqs.append(('reply-base64', fr))
    files = []
    for p in paths:
        if os.path.isdir(p):
            for q in sorted(glob.glob(os.path.join(p, '**', '*'), recursive=True), key=_sort_key):
                if os.path.isfile(q):
                    files.append(q)
        elif p.lower().endswith('.json'):
            files += manifest_paths(p)
        else:
            files.append(p)
    if files:
        fr = frames_from_paths(files, log)
        if len(fr) >= 5:
            seqs.append(('reply-paths', fr))
    return seqs


def video_from_disk(log, exclude=('runtime/experts',)):
    """Search the run's frames directories for the reset/conditioning sequence."""
    seqs = []
    roots = ['/workspace/runtime/autonomous_controller/runs', '/workspace/runtime/autonomous_controller',
             '/workspace/runtime']
    seen = set()
    for root in roots:
        if not os.path.isdir(root):
            continue
        try:
            entries = []
            for dirpath, dirnames, filenames in os.walk(root):
                if any(x in dirpath for x in exclude):
                    dirnames[:] = []
                    continue
                for fn in filenames:
                    q = os.path.join(dirpath, fn)
                    if q in seen:
                        continue
                    seen.add(q)
                    entries.append(q)
                if len(entries) > 200000:
                    break
        except Exception as e:
            log(f'[video] walk failed {root}: {e}')
            continue
        media = [q for q in entries if q.lower().endswith(_IMG_EXT + _VID_EXT + ('.npy', '.npz'))]
        manifests = [q for q in entries if os.path.basename(q).lower() == 'manifest.json']
        if not media:
            continue
        log(f'[video] {len(media)} media files and {len(manifests)} manifests under {root}')
        # group by sequence directory
        groups = {}
        for q in media:
            groups.setdefault(os.path.dirname(q), []).append(q)
        for g, files in sorted(groups.items(), key=lambda kv: (min(os.path.getmtime(x) for x in kv[1]), kv[0])):
            m = os.path.join(g, 'manifest.json')
            ordered = manifest_paths(m) if os.path.isfile(m) else []
            if len(ordered) < len(files) // 2:
                ordered = sorted(files, key=_sort_key)
            fr = frames_from_paths(ordered, log)
            if len(fr) >= 5:
                seqs.append((g, fr))
        if seqs:
            break
    return seqs

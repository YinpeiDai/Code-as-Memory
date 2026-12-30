"""Defensive parsing of MCP replies (format of the live observation was never seen).

parse_reply(result) -> Obs with fields:
  meta (merged JSON dict), front (HxWx3 uint8 or None), wrist (same), state (np.array or None),
  step_id (int or None), ended (bool), success (bool), remaining (int or None), keys (summary).
"""
import base64
import io
import json
import os
import re
import struct
import zlib

import numpy as np

_REFS = None


def _refs():
    global _REFS
    if _REFS is None:
        try:
            d = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'refs.npz'))
            _REFS = {'front': d['front'], 'wrist': d['wrist']}
        except Exception:
            _REFS = {}
    return _REFS


# ---------------------------------------------------------------- PNG decoding
def _png_decode_pure(data):
    """Minimal PNG decoder (8-bit, colour types 0/2/4/6, non-interlaced)."""
    if data[:8] != b'\x89PNG\r\n\x1a\n':
        raise ValueError('not png')
    pos = 8
    idat = b''
    w = h = bd = ct = il = None
    while pos < len(data):
        ln = struct.unpack('>I', data[pos:pos + 4])[0]
        typ = data[pos + 4:pos + 8]
        body = data[pos + 8:pos + 8 + ln]
        pos += 12 + ln
        if typ == b'IHDR':
            w, h, bd, ct, _, _, il = struct.unpack('>IIBBBBB', body)
        elif typ == b'IDAT':
            idat += body
        elif typ == b'IEND':
            break
    if il:
        raise ValueError('interlaced png unsupported')
    nch = {0: 1, 2: 3, 4: 2, 6: 4}[ct]
    bpp = nch * bd // 8
    raw = zlib.decompress(idat)
    stride = w * bpp
    out = np.zeros((h, stride), np.uint8)
    prev = np.zeros(stride, np.int32)
    p = 0
    for y in range(h):
        ft = raw[p]
        line = np.frombuffer(raw[p + 1:p + 1 + stride], np.uint8).astype(np.int32)
        p += 1 + stride
        if ft == 0:
            cur = line
        elif ft == 1:
            cur = line.copy()
            for i in range(bpp, stride):
                cur[i] = (cur[i] + cur[i - bpp]) & 255
        elif ft == 2:
            cur = (line + prev) & 255
        elif ft == 3:
            cur = line.copy()
            for i in range(stride):
                a = cur[i - bpp] if i >= bpp else 0
                cur[i] = (cur[i] + ((a + prev[i]) >> 1)) & 255
        elif ft == 4:
            cur = line.copy()
            for i in range(stride):
                a = cur[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                cur[i] = (cur[i] + pr) & 255
        else:
            raise ValueError('bad filter')
        out[y] = cur
        prev = cur
    if bd == 16:
        arr = out.reshape(h, w * nch, 2)
        arr = (arr[..., 0].astype(np.uint16) << 8 | arr[..., 1]).reshape(h, w, nch)
        return arr
    return out.reshape(h, w, nch)


def decode_image(data):
    try:
        from PIL import Image
        im = Image.open(io.BytesIO(data))
        im.load()
        if im.mode in ('RGB', 'RGBA', 'P', 'L', 'LA'):
            if im.mode != 'RGB' and im.mode not in ('L',):
                im = im.convert('RGB')
            return np.asarray(im)
        return np.asarray(im)
    except ImportError:
        pass
    except Exception:
        pass
    return _png_decode_pure(data)


def is_rgb(arr):
    return (arr is not None and arr.ndim == 3 and arr.shape[2] >= 3 and arr.dtype == np.uint8
            and min(arr.shape[:2]) >= 32)


# ---------------------------------------------------------------- JSON helpers
def _walk(obj, path=()):
    yield path, obj
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _walk(v, path + (str(k),))
    elif isinstance(obj, list) and len(obj) < 64:
        for i, v in enumerate(obj):
            yield from _walk(v, path + (str(i),))


def _numlist(v, n=None):
    if isinstance(v, list) and v and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
        if n is None or len(v) == n:
            return np.array(v, float)
    return None


def find_key(meta, names, types=(bool,)):
    for path, v in _walk(meta):
        if path and path[-1].lower() in names and isinstance(v, types):
            return v
    return None


def find_state(meta):
    # 1) an 8-vector under a key mentioning state/proprio
    best = None
    for path, v in _walk(meta):
        a = _numlist(v, 8)
        if a is not None:
            p = '/'.join(path).lower()
            score = 2 if ('state' in p or 'proprio' in p) else 1
            if 'action' in p:
                score = 0
            if best is None or score > best[0]:
                best = (score, a)
    if best is not None and best[0] > 0:
        return best[1]
    # 2) dict of parts
    pos = rot = fing = None
    for path, v in _walk(meta):
        if not path:
            continue
        k = path[-1].lower()
        a3 = _numlist(v, 3)
        a2 = _numlist(v, 2)
        if a3 is not None and pos is None and ('pos' in k or k in ('xyz', 'position', 'ee', 'tcp')) and 'action' not in k:
            pos = a3
        elif a3 is not None and rot is None and ('axis' in k or 'rot' in k or 'orient' in k or 'angle' in k):
            rot = a3
        elif a2 is not None and fing is None and ('finger' in k or 'grip' in k):
            fing = a2
    if pos is not None:
        rot = rot if rot is not None else np.array([np.pi, 0, 0])
        fing = fing if fing is not None else np.array([np.nan, np.nan])
        return np.concatenate([pos, rot, fing])
    return None


def find_matrix(meta, cam):
    """Look for a 3x4/4x4 world-to-camera extrinsic for `cam` in meta. Returns list of candidates."""
    out = []
    for path, v in _walk(meta):
        p = '/'.join(path).lower()
        if cam not in p:
            continue
        if isinstance(v, list) and len(v) in (3, 4) and all(isinstance(r, list) and len(r) == 4 for r in v):
            try:
                M = np.array(v, float)
                out.append((p, M))
            except Exception:
                pass
        elif isinstance(v, list) and len(v) in (12, 16) and _numlist(v) is not None:
            M = np.array(v, float).reshape(-1, 4)
            out.append((p, M))
    return out


class Obs:
    pass


def _orient_score(img, ref):
    th = img[:256, :256, :3].astype(np.float32)
    if th.shape[0] % 32 or th.shape[1] % 32:
        return -1e9
    a = th.reshape(32, th.shape[0] // 32, 32, th.shape[1] // 32, 3).mean((1, 3))
    a = a - a.mean()
    b = ref - ref.mean()
    return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6))


def assign_cameras(images, labels):
    """images: list of RGB arrays, labels: list of label strings ('' if unknown)."""
    front = wrist = None
    for img, lab in zip(images, labels):
        l = lab.lower()
        if 'depth' in l:
            continue
        if 'front' in l or 'base' in l or 'third' in l:
            if front is None:
                front = img
        elif 'wrist' in l or 'hand' in l:
            if wrist is None:
                wrist = img
    rest = [im for im, lab in zip(images, labels)
            if 'depth' not in lab.lower() and im is not front and im is not wrist]
    refs = _refs()
    if front is None and rest:
        if 'front' in refs and len(rest) > 1:
            sc = [max(_orient_score(im, refs['front']), _orient_score(im[::-1, ::-1], refs['front'])) for im in rest]
            front = rest[int(np.argmax(sc))]
        else:
            front = rest[0]
        rest = [im for im in rest if im is not front]
    if wrist is None and rest:
        if 'wrist' in refs and len(rest) > 1:
            # prefer the most colourful / table-like remaining image (wrist RGB), not a depth rendering
            sc = [_orient_score(im, refs['wrist']) + 0.5 * _table_frac(im) for im in rest]
            wrist = rest[int(np.argmax(sc))]
        else:
            wrist = rest[0]
    return front, wrist


def _table_frac(img):
    x = img[::8, ::8, :3].astype(int)
    return float(((x[..., 0] > x[..., 1] + 30) & (x[..., 1] > x[..., 2] + 15)).mean())


def flip_needed(img, key):
    """True if the image correlates much better with the demo reference when rotated 180 deg."""
    refs = _refs()
    if img is None or key not in refs or img.shape[:2] != (256, 256):
        return False
    s0 = _orient_score(img, refs[key])
    s1 = _orient_score(img[::-1, ::-1], refs[key])
    return s1 > s0 + 0.15


FLIP = {'front': False, 'wrist': False}


def parse_reply(result, check_upright=False):
    o = Obs()
    o.meta = {}
    o.texts = []
    images, labels = [], []
    content = result.get('content', []) if isinstance(result, dict) else []
    last_text = ''
    for b in content:
        t = b.get('type')
        if t == 'text':
            txt = b.get('text', '')
            o.texts.append(txt)
            last_text = txt if len(txt) < 200 else ''
            try:
                j = json.loads(txt)
                if isinstance(j, dict):
                    for k, v in j.items():
                        o.meta.setdefault(k, v)
            except Exception:
                pass
        elif t == 'image':
            try:
                arr = decode_image(base64.b64decode(b.get('data', '')))
            except Exception:
                continue
            lab = ''
            for key in ('name', 'title', 'label', 'camera', 'uri'):
                if isinstance(b.get(key), str):
                    lab += b[key] + ' '
            ann = b.get('annotations') or b.get('_meta') or {}
            if isinstance(ann, dict) and ann:
                lab += json.dumps(ann)
            if not lab.strip():
                lab = last_text
            last_text = ''
            if is_rgb(arr):
                images.append(arr[..., :3])
                labels.append(lab)
        elif t == 'resource':
            r = b.get('resource', {})
            if isinstance(r, dict) and r.get('blob'):
                try:
                    arr = decode_image(base64.b64decode(r['blob']))
                    if is_rgb(arr):
                        images.append(arr[..., :3])
                        labels.append(str(r.get('uri', '')))
                except Exception:
                    pass
    sc = result.get('structuredContent') if isinstance(result, dict) else None
    if isinstance(sc, dict):
        for k, v in sc.items():
            o.meta.setdefault(k, v)
    # image paths in metadata as fallback
    if not images:
        for path, v in _walk(o.meta):
            if isinstance(v, str) and v.lower().endswith('.png'):
                p = '/'.join(path).lower() + ' ' + v.lower()
                if 'depth' in p:
                    continue
                fp = v if os.path.isabs(v) else os.path.join('/workspace', v)
                try:
                    with open(fp, 'rb') as fh:
                        arr = decode_image(fh.read())
                    if is_rgb(arr):
                        images.append(arr[..., :3])
                        labels.append(p)
                except Exception:
                    pass
    o.front, o.wrist = assign_cameras(images, labels)
    if check_upright:
        FLIP['front'] = flip_needed(o.front, 'front')
        FLIP['wrist'] = flip_needed(o.wrist, 'wrist')
    if FLIP['front'] and o.front is not None:
        o.front = np.ascontiguousarray(o.front[::-1, ::-1])
    if FLIP['wrist'] and o.wrist is not None:
        o.wrist = np.ascontiguousarray(o.wrist[::-1, ::-1])
    o.n_images = len(images)
    o.labels = labels
    o.state = find_state(o.meta)
    sid = find_key(o.meta, ('step_id', 'observation_step_id'), (int,))
    o.step_id = sid
    ended = find_key(o.meta, ('episode_ended', 'episode_done'), (bool,))
    o.ended = bool(ended) if ended is not None else False
    succ = find_key(o.meta, ('task_complete', 'task_success', 'is_success'), (bool,))
    o.success = bool(succ) if succ is not None else False
    rem = None
    for path, v in _walk(o.meta):
        if path and 'remaining' in path[-1].lower() and 'step' in path[-1].lower() and isinstance(v, int) and not isinstance(v, bool):
            rem = v
            break
    o.remaining = rem
    o.keys = sorted(o.meta.keys()) if isinstance(o.meta, dict) else []
    return o


def parse_points(result):
    """Parse mikasa_pixel_to_position reply -> list of xyz arrays (or None)."""
    meta = {}
    for b in (result.get('content', []) if isinstance(result, dict) else []):
        if b.get('type') == 'text':
            try:
                j = json.loads(b.get('text', ''))
                if isinstance(j, dict):
                    meta.update(j)
                elif isinstance(j, list):
                    meta['list'] = j
            except Exception:
                pass
    sc = result.get('structuredContent') if isinstance(result, dict) else None
    if isinstance(sc, dict):
        meta.update(sc)
    pts = []
    for path, v in _walk(meta):
        a = _numlist(v, 3)
        if a is not None:
            p = '/'.join(path).lower()
            if 'pixel' in p or 'uv' in p:
                continue
            pts.append((p, a))
    return pts

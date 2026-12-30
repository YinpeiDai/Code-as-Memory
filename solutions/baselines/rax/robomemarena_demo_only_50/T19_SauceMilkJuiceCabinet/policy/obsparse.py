"""Defensive parsing of MCP tool results (observation format was never observed live).

Everything here is best-effort: functions return None/empty instead of raising.
"""
import base64
import io
import json
import os
import re

import numpy as np

WORKSPACE = '/workspace'


def log(*a):
    try:
        print('[obs]', *a, flush=True)
    except Exception:
        pass


# ----------------------------------------------------------------------------- generic helpers

def content_blocks(result):
    if isinstance(result, dict):
        c = result.get('content')
        if isinstance(c, list):
            return c
    if isinstance(result, list):
        return result
    return []


def json_blocks(result):
    """All JSON objects found in text blocks (+ structuredContent)."""
    out = []
    if isinstance(result, dict) and isinstance(result.get('structuredContent'), (dict, list)):
        out.append(result['structuredContent'])
    for b in content_blocks(result):
        if not isinstance(b, dict):
            continue
        if b.get('type') == 'text' and isinstance(b.get('text'), str):
            t = b['text'].strip()
            if t[:1] in '{[':
                try:
                    out.append(json.loads(t))
                    continue
                except Exception:
                    pass
            # maybe JSON embedded after a prefix
            i = t.find('{')
            if i > 0:
                try:
                    out.append(json.loads(t[i:]))
                except Exception:
                    pass
    return out


def walk(obj, path=()):
    """Yield (path, value) for every node."""
    yield path, obj
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from walk(v, path + (str(k),))
    elif isinstance(obj, list) and len(obj) <= 64 and not _is_numeric_list(obj):
        for i, v in enumerate(obj):
            yield from walk(v, path + (str(i),))


def _is_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _is_numeric_list(x):
    return isinstance(x, list) and len(x) > 0 and all(_is_number(v) for v in x)


def as_matrix(x):
    try:
        a = np.array(x, dtype=np.float64)
        if a.ndim == 2:
            return a
        if a.ndim == 1 and a.size in (9, 12, 16):
            return a.reshape({9: (3, 3), 12: (3, 4), 16: (4, 4)}[a.size])
    except Exception:
        pass
    return None


def find_key(objs, names, types=None):
    """First value whose key (case-insensitive) is in names."""
    names = [n.lower() for n in names]
    for o in objs:
        for p, v in walk(o):
            if p and p[-1].lower() in names and (types is None or isinstance(v, types)):
                return v
    return None


def find_bool_flag(objs, names):
    names = [n.lower() for n in names]
    for o in objs:
        for p, v in walk(o):
            if p and p[-1].lower() in names and isinstance(v, bool) and v:
                return True
    return False


def cam_of(text):
    t = (text or '').lower()
    if 'wrist' in t or 'eye_in_hand' in t or 'eye-in-hand' in t or 'hand' in t or 'gripper' in t:
        return 'wrist'
    if 'agent' in t or 'front' in t or 'third' in t or 'scene' in t:
        return 'agentview'
    return None


def is_depth_text(text):
    t = (text or '').lower()
    return 'depth' in t


# ----------------------------------------------------------------------------- array decoding

def decode_bytes(raw, hint=''):
    """bytes -> numpy array (image or npy/npz)."""
    if raw is None:
        return None
    try:
        if raw[:6] == b'\x93NUMPY':
            return np.load(io.BytesIO(raw), allow_pickle=False)
        if raw[:2] == b'PK':
            z = np.load(io.BytesIO(raw), allow_pickle=False)
            keys = list(z.keys())
            for k in keys:
                if 'depth' in k.lower():
                    return z[k]
            return z[keys[0]]
    except Exception as e:
        log('npy decode failed', e)
    try:
        from PIL import Image
        im = Image.open(io.BytesIO(raw))
        im.load()
        a = np.array(im)
        if im.mode in ('I;16', 'I;16B', 'I;16L', 'I;16N'):
            a = a.astype(np.uint16)
        return a
    except Exception as e:
        log('image decode failed', hint, e)
    return None


def load_file(path):
    try:
        cands = [path]
        if not os.path.isabs(path):
            cands = [os.path.join(WORKSPACE, path), path]
        for p in cands:
            if os.path.isfile(p):
                with open(p, 'rb') as fh:
                    raw = fh.read()
                if p.endswith('.json'):
                    return json.loads(raw.decode())
                return decode_bytes(raw, p)
    except Exception as e:
        log('load_file failed', path, e)
    return None


def decode_array_dict(d):
    """{'data': b64, 'shape': [...], 'dtype': '...'} style encodings."""
    try:
        data = d.get('data') or d.get('b64') or d.get('base64') or d.get('bytes')
        if not isinstance(data, str):
            return None
        raw = base64.b64decode(data)
        shape = d.get('shape')
        dtype = d.get('dtype')
        if shape and dtype:
            enc = str(d.get('encoding', d.get('compression', ''))).lower()
            if 'zlib' in enc or 'deflate' in enc:
                import zlib
                raw = zlib.decompress(raw)
            elif 'gzip' in enc:
                import gzip
                raw = gzip.decompress(raw)
            a = np.frombuffer(raw, dtype=np.dtype(dtype))
            return a.reshape(shape)
        return decode_bytes(raw)
    except Exception as e:
        log('decode_array_dict failed', e)
    return None


# ----------------------------------------------------------------------------- observation

class Obs:
    def __init__(self):
        self.step_id = None
        self.pos = None
        self.aa = None
        self.fingers = None
        self.rgb = {}
        self.depth_raw = {}   # camera -> array as received
        self.K = {}
        self.E = {}           # raw candidate matrices (unknown direction)
        self.meta = []
        self.ended = False
        self.success = False
        self.notes = []

    def gap(self):
        if self.fingers is None:
            return None
        f = np.abs(np.asarray(self.fingers, float))
        if f.size >= 2:
            return float(f[0] + f[1])
        return float(f[0]) * 2.0


STATE_KEYS = ('state', 'proprio', 'proprioception', 'robot_state', 'proprioceptive_state', 'obs_state',
              'proprioceptive', 'robot0_proprio-state', 'eef_state', 'robot')


def parse_state(objs, ob):
    # 1. named 8-vectors
    for o in objs:
        for p, v in walk(o):
            if not p:
                continue
            key = '/'.join(p).lower()
            if _is_numeric_list(v) and len(v) == 8 and any(s in key for s in ('state', 'proprio')):
                a = np.array(v, float)
                ob.pos, ob.aa, ob.fingers = a[:3], a[3:6], a[6:8]
                ob.notes.append('state8:' + key)
                return True
    # 2. separate fields
    pos = aa = fing = None
    for o in objs:
        for p, v in walk(o):
            if not p or not _is_numeric_list(v):
                continue
            k = p[-1].lower(); key = '/'.join(p).lower()
            if 'camera' in key or 'intrin' in key or 'extrin' in key:
                continue
            if len(v) == 3 and pos is None and (('pos' in k and 'quat' not in k) or k in ('xyz', 'eef', 'tcp', 'ee', 'position')):
                pos = np.array(v, float)
            elif len(v) == 3 and aa is None and ('axis' in k or 'rot' in k or 'ori' in k or 'aa' == k):
                aa = np.array(v, float)
            elif len(v) == 6 and pos is None and ('tcp' in k or 'eef' in k or 'pose' in k):
                pos = np.array(v[:3], float); aa = np.array(v[3:], float)
            elif len(v) in (1, 2) and fing is None and ('finger' in k or 'gripper' in k or 'qpos' in k):
                fing = np.array(v, float)
    if pos is not None:
        ob.pos = pos; ob.aa = aa; ob.fingers = fing
        ob.notes.append('state-fields')
        return True
    # 3. any 8-vector at all
    for o in objs:
        for p, v in walk(o):
            if _is_numeric_list(v) and len(v) == 8:
                a = np.array(v, float)
                if 0.2 < a[2] < 1.6 and abs(a[0]) < 1.5 and abs(a[1]) < 1.5:
                    ob.pos, ob.aa, ob.fingers = a[:3], a[3:6], a[6:8]
                    ob.notes.append('state8-any:' + '/'.join(p))
                    return True
    return False


def parse_calib(objs, ob):
    for o in objs:
        for p, v in walk(o):
            if not p:
                continue
            key = '/'.join(p).lower()
            cam = cam_of(key)
            if cam is None:
                continue
            m = None
            if isinstance(v, (list,)) and v and (isinstance(v[0], list) or _is_numeric_list(v)):
                m = as_matrix(v)
            if m is None:
                continue
            last = p[-1].lower()
            if m.shape == (3, 3) and ('intrin' in key or last in ('k', 'camera_matrix', 'intrinsic', 'intrinsics')):
                ob.K.setdefault(cam, m)
            elif m.shape in ((3, 4), (4, 4)) and ('extrin' in key or 'pose' in key or 'world' in key or last in ('e', 'rt', 'extrinsic', 'extrinsics', 't')):
                ob.E.setdefault(cam, []).append((key, m))
            elif m.shape == (3, 3) and 'rot' in key:
                pass


def _classify_rgb_cam(a):
    """Guess camera of an RGB array via the wrist gripper-mount signature (constant gray bottom rows)."""
    try:
        b = a[-12:, :, :3].astype(float)
        if b.std() < 12 and 30 < b.mean() < 110:
            return 'wrist'
        return 'agentview'
    except Exception:
        return None


def _add_array(ob, arr, label_text, order_idx, pending):
    if arr is None or not isinstance(arr, np.ndarray):
        return
    a = arr
    if a.ndim == 3 and a.shape[2] == 1:
        a = a[..., 0]
    cam = cam_of(label_text)
    depthish = is_depth_text(label_text)
    if a.ndim == 3 and a.shape[2] in (3, 4) and not depthish:
        a = a[..., :3]
        if a.dtype != np.uint8:
            if a.max() <= 1.0:
                a = (a * 255).clip(0, 255)
            a = a.astype(np.uint8)
        pending.append(('rgb', cam, a, order_idx))
    elif a.ndim == 2:
        if a.dtype == np.uint8 and not depthish:
            return  # gray image; not metric
        pending.append(('depth', cam, a, order_idx))
    elif a.ndim == 3 and depthish and a.shape[2] in (3, 4):
        log('RGB-encoded depth not supported', label_text)


def parse_observation(result):
    ob = Obs()
    objs = json_blocks(result)
    ob.meta = objs
    try:
        sid = find_key(objs, ['step_id', 'observation_step_id', 'stepid'], (int,))
        if sid is None:
            sid = find_key(objs, ['step'], (int,))
        ob.step_id = sid
    except Exception:
        pass
    try:
        parse_state(objs, ob)
    except Exception as e:
        log('state parse error', e)
    try:
        parse_calib(objs, ob)
    except Exception as e:
        log('calib parse error', e)
    ob.ended = find_bool_flag(objs, ['episode_ended', 'ended', 'done', 'terminated', 'truncated', 'episode_done'])
    ob.success = find_bool_flag(objs, ['task_complete', 'success', 'task_success', 'is_success'])

    pending = []
    blocks = content_blocks(result)
    last_text = ''
    order = 0
    for b in blocks:
        if not isinstance(b, dict):
            continue
        t = b.get('type')
        try:
            if t == 'text':
                last_text = b.get('text', '') if len(b.get('text', '')) < 400 else ''
                continue
            label = ' '.join(str(b.get(k, '')) for k in ('name', 'title', 'uri', 'camera', 'kind', 'description'))
            ann = b.get('annotations') or b.get('_meta') or b.get('meta')
            if ann:
                label += ' ' + json.dumps(ann)[:300]
            if t == 'image':
                raw = base64.b64decode(b.get('data', ''))
                arr = decode_bytes(raw, 'image')
                _add_array(ob, arr, label + ' ' + last_text + ' ' + str(b.get('mimeType', '')), order, pending)
                order += 1
            elif t == 'resource':
                r = b.get('resource') or {}
                label2 = label + ' ' + str(r.get('uri', '')) + ' ' + str(r.get('mimeType', ''))
                if isinstance(r.get('blob'), str):
                    arr = decode_bytes(base64.b64decode(r['blob']), label2)
                elif isinstance(r.get('text'), str):
                    try:
                        objs.append(json.loads(r['text']))
                        arr = None
                    except Exception:
                        arr = None
                else:
                    arr = None
                _add_array(ob, arr, label2 + ' ' + last_text, order, pending)
                order += 1
            elif t == 'resource_link':
                uri = str(b.get('uri', ''))
                pth = uri[7:] if uri.startswith('file://') else uri
                arr = load_file(pth)
                if isinstance(arr, np.ndarray):
                    _add_array(ob, arr, label + ' ' + uri + ' ' + last_text, order, pending)
                    order += 1
        except Exception as e:
            log('block parse error', t, e)
        last_text = ''

    # arrays referenced in JSON (paths or inline encodings)
    try:
        seen = set()
        for o in objs:
            for p, v in walk(o):
                key = '/'.join(p)
                if isinstance(v, str) and re.search(r'\.(png|npy|npz|tif|tiff)$', v.lower()):
                    if v in seen:
                        continue
                    seen.add(v)
                    lab = key + ' ' + v
                    if not (cam_of(lab) or is_depth_text(lab)):
                        continue
                    arr = load_file(v)
                    if isinstance(arr, np.ndarray):
                        _add_array(ob, arr, lab, 100 + len(seen), pending)
                elif isinstance(v, dict) and isinstance(v.get('data'), str) and len(v.get('data')) > 1000:
                    arr = decode_array_dict(v)
                    if isinstance(arr, np.ndarray):
                        _add_array(ob, arr, key + ' ' + json.dumps({k: v[k] for k in v if k != 'data'})[:200], 200, pending)
                elif isinstance(v, list) and len(v) in (256,) and isinstance(v[0], list) and len(v[0]) == 256 and 'depth' in key.lower():
                    arr = np.array(v, dtype=np.float64)
                    _add_array(ob, arr, key, 300, pending)
    except Exception as e:
        log('json array scan error', e)

    # assign cameras
    for kind in ('rgb', 'depth'):
        items = [x for x in pending if x[0] == kind]
        unl = []
        for _, cam, a, idx in items:
            if cam is not None and cam not in (ob.rgb if kind == 'rgb' else ob.depth_raw):
                (ob.rgb if kind == 'rgb' else ob.depth_raw)[cam] = a
            elif cam is None:
                unl.append((a, idx))
        target = ob.rgb if kind == 'rgb' else ob.depth_raw
        for a, idx in unl:
            if kind == 'rgb':
                g = _classify_rgb_cam(a)
                if g and g not in target:
                    target[g] = a
                    continue
            for c in ('agentview', 'wrist'):
                if c not in target:
                    target[c] = a
                    break
    return ob


# ----------------------------------------------------------------------------- pixel_to_position results

def parse_points(result, n):
    """Return list of n world points (np.array(3) or None)."""
    objs = json_blocks(result)
    pts = []

    def vec_of(d):
        if not isinstance(d, dict):
            return None
        for k in ('position', 'world', 'world_position', 'point', 'xyz', 'world_point', 'position_m', 'world_xyz', 'p'):
            v = d.get(k)
            if _is_numeric_list(v) and len(v) == 3:
                return np.array(v, float)
            if isinstance(v, dict) and all(c in v for c in 'xyz'):
                return np.array([v['x'], v['y'], v['z']], float)
        if all(c in d for c in 'xyz') and all(_is_number(d[c]) for c in 'xyz'):
            return np.array([d['x'], d['y'], d['z']], float)
        for k, v in d.items():
            if _is_numeric_list(v) and len(v) == 3 and k.lower() not in ('pixel', 'uv', 'camera'):
                return np.array(v, float)
        return None

    for o in objs:
        for p, v in walk(o):
            if isinstance(v, list) and len(v) == n and all(isinstance(x, dict) for x in v):
                pts = [vec_of(x) for x in v]
                if any(q is not None for q in pts):
                    return pts
            if isinstance(v, list) and len(v) == n and all((_is_numeric_list(x) and len(x) == 3) or x is None for x in v):
                return [np.array(x, float) if x is not None else None for x in v]
    return [None] * n

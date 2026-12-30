"""Defensive parsing of MCP tool results whose exact layout was never observed live.

Everything here is best-effort: functions return None instead of raising.
"""
import base64
import io
import json
import os

import numpy as np

try:
    from PIL import Image
except Exception:  # pragma: no cover
    Image = None

WORKSPACE = '/workspace'


def text_json(result):
    """First text block parsed as JSON (dict), else {}."""
    try:
        for b in result.get('content', []):
            if b.get('type') == 'text':
                try:
                    v = json.loads(b.get('text', ''))
                    if isinstance(v, dict):
                        return v
                    return {'_value': v}
                except Exception:
                    continue
    except Exception:
        pass
    sc = result.get('structuredContent') if isinstance(result, dict) else None
    return sc if isinstance(sc, dict) else {}


def all_texts(result):
    out = []
    try:
        for b in result.get('content', []):
            if b.get('type') == 'text':
                out.append(b.get('text', ''))
    except Exception:
        pass
    return out


def walk(obj, path=()):
    """Yield (path, value) for every node of a nested JSON value."""
    yield path, obj
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from walk(v, path + (str(k),))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from walk(v, path + (i,))


def find_key(obj, names, types=None):
    """First value whose key (case-insensitive) is in names."""
    names = {n.lower() for n in names}
    for p, v in walk(obj):
        if p and isinstance(p[-1], str) and p[-1].lower() in names:
            if types is None or isinstance(v, types):
                return v
    return None


def is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _decode_image_bytes(raw):
    if Image is None:
        return None
    try:
        im = Image.open(io.BytesIO(raw))
        im.load()
        return im
    except Exception:
        pass
    try:
        arr = np.load(io.BytesIO(raw), allow_pickle=False)
        if hasattr(arr, 'files'):
            arr = arr[arr.files[0]]
        return np.asarray(arr)
    except Exception:
        return None


def _im_to_array(im):
    if isinstance(im, np.ndarray):
        return im
    mode = im.mode
    if mode in ('RGB', 'RGBA', 'P', 'CMYK', 'YCbCr', 'LA'):
        return np.asarray(im.convert('RGB'))
    if mode in ('I;16', 'I;16B', 'I;16L', 'I;16N'):
        return np.asarray(im).astype(np.float64)
    if mode in ('I', 'F'):
        return np.asarray(im).astype(np.float64)
    if mode == 'L':
        return np.asarray(im)
    return np.asarray(im)


def _load_path(s):
    for base in ('', WORKSPACE):
        p = os.path.join(base, s) if base else s
        try:
            if os.path.isfile(p) and os.path.getsize(p) < 64 * 1024 * 1024:
                with open(p, 'rb') as fh:
                    raw = fh.read()
                im = _decode_image_bytes(raw)
                if im is not None:
                    return _im_to_array(im)
        except Exception:
            continue
    return None


def collect_arrays(result):
    """All decodable 2-D/3-D arrays in a tool result, with a label hint.

    Returns a list of dicts {arr, hint, kind, order}. kind: 'rgb' or 'depth'."""
    out = []
    order = 0
    last_text = ''
    try:
        blocks = result.get('content', [])
    except Exception:
        blocks = []
    for b in blocks:
        t = b.get('type')
        raw = None
        hint = ''
        if t == 'text':
            last_text = b.get('text', '')[-200:]
            continue
        if t == 'image':
            try:
                raw = base64.b64decode(b.get('data', ''))
            except Exception:
                raw = None
            hint = json.dumps({k: v for k, v in b.items() if k != 'data'})[:300] + ' ' + last_text
        elif t == 'resource':
            r = b.get('resource', {})
            hint = json.dumps({k: v for k, v in r.items() if k not in ('blob', 'text')})[:300]
            if 'blob' in r:
                try:
                    raw = base64.b64decode(r['blob'])
                except Exception:
                    raw = None
        if raw is None:
            continue
        im = _decode_image_bytes(raw)
        if im is None:
            continue
        a = _im_to_array(im)
        out.append(dict(arr=a, hint=hint.lower(), order=order, src='block'))
        order += 1
    # paths / base64 strings / nested numeric arrays inside the JSON
    meta = text_json(result)
    for p, v in walk(meta):
        hint = '/'.join(str(x) for x in p).lower()
        if isinstance(v, str):
            if len(v) < 400 and any(v.lower().endswith(e) for e in ('.png', '.npy', '.npz', '.tif', '.tiff', '.jpg', '.jpeg')):
                a = _load_path(v)
                if a is not None:
                    out.append(dict(arr=a, hint=hint + ' ' + v.lower(), order=order, src='path'))
                    order += 1
            elif len(v) > 2000:
                try:
                    raw = base64.b64decode(v, validate=False)
                    im = _decode_image_bytes(raw)
                    if im is not None:
                        out.append(dict(arr=_im_to_array(im), hint=hint, order=order, src='b64'))
                        order += 1
                except Exception:
                    pass
        elif isinstance(v, list) and len(v) in (240, 120) and v and isinstance(v[0], list) \
                and len(v[0]) in (320, 160):
            try:
                a = np.asarray(v, dtype=float)
                out.append(dict(arr=a, hint=hint, order=order, src='list'))
                order += 1
            except Exception:
                pass
    for d in out:
        a = d['arr']
        if a.ndim == 3 and a.shape[2] in (3, 4) and a.dtype == np.uint8:
            d['kind'] = 'rgb'
            d['arr'] = a[..., :3]
        elif a.ndim == 2 or (a.ndim == 3 and a.shape[2] == 1):
            d['kind'] = 'depth'
            d['arr'] = a.reshape(a.shape[0], a.shape[1]).astype(np.float64)
        elif a.ndim == 3 and a.shape[2] in (3, 4):
            d['kind'] = 'rgb'
            d['arr'] = np.clip(a[..., :3], 0, 255).astype(np.uint8)
        else:
            d['kind'] = 'other'
    return out


def camera_of(hint):
    h = hint or ''
    if 'left' in h:
        return 'left_wrist'
    if 'right' in h:
        return 'right_wrist'
    if 'head' in h:
        return 'head'
    return None


def find_state14(meta):
    """14-D proprio state (left xyz, rotvec, grip, right xyz, rotvec, grip)."""
    best = None
    for p, v in walk(meta):
        if isinstance(v, list) and len(v) == 14 and all(is_num(x) for x in v):
            key = '/'.join(str(x) for x in p).lower()
            score = 2 if ('state' in key or 'proprio' in key) else 1
            if 'action' in key or 'layout' in key:
                score = 0
            if best is None or score > best[0]:
                best = (score, v)
    if best is not None and best[0] > 0:
        return np.asarray(best[1], float)
    # dict form: left/right -> position/orientation/gripper
    for p, v in walk(meta):
        if isinstance(v, dict) and any(str(k).lower().startswith('left') for k in v) and \
                any(str(k).lower().startswith('right') for k in v):
            arms = []
            for side in ('left', 'right'):
                sub = next((v[k] for k in v if str(k).lower().startswith(side)), None)
                vec = _arm_vec(sub)
                if vec is None:
                    arms = None
                    break
                arms.append(vec)
            if arms:
                return np.concatenate(arms)
    return None


def _arm_vec(sub):
    if isinstance(sub, list) and len(sub) == 7 and all(is_num(x) for x in sub):
        return np.asarray(sub, float)
    if not isinstance(sub, dict):
        return None
    pos = rot = grip = None
    for k, v in sub.items():
        kl = str(k).lower()
        if isinstance(v, list) and len(v) == 3 and all(is_num(x) for x in v):
            if 'pos' in kl or kl in ('xyz', 'p', 'translation'):
                pos = v
            elif 'rot' in kl or 'ori' in kl or 'axis' in kl:
                rot = v
        elif is_num(v) and 'grip' in kl:
            grip = v
    if pos is not None and rot is not None:
        return np.asarray(list(pos) + list(rot) + [grip if grip is not None else 0.0], float)
    return None


def episode_flags(meta):
    ended = find_key(meta, ['episode_ended'], (bool,))
    complete = find_key(meta, ['task_complete'], (bool,))
    remaining = None
    lim = find_key(meta, ['episode_limits'])
    src = lim if lim is not None else meta
    mx = used = None
    for p, v in walk(src):
        if not (p and isinstance(p[-1], str) and is_num(v)):
            continue
        k = p[-1].lower()
        if 'remaining' in k and ('step' in k or remaining is None):
            remaining = int(v)
        elif ('max' in k or 'limit' in k) and 'step' in k:
            mx = int(v)
        elif ('used' in k or 'elapsed' in k or 'taken' in k or k in ('steps', 'step_count')) and 'step' in k:
            used = int(v)
    if remaining is None and mx is not None and used is not None:
        remaining = max(0, mx - used)
    return bool(ended) if ended is not None else False, bool(complete) if complete is not None else False, remaining


def parse_points(result, n):
    """World points from rmbench_pixel_to_position, one per selection (None if invalid)."""
    meta = text_json(result)
    cands = []
    for p, v in walk(meta):
        if isinstance(v, list) and len(v) == n:
            cands.append(v)
    for lst in cands:
        pts = [_point_of(e) for e in lst]
        if sum(x is not None for x in pts) > 0:
            return pts
    if n == 1:
        pt = _point_of(meta)
        if pt is not None:
            return [pt]
    return None


def _point_of(e):
    if isinstance(e, list) and len(e) == 3 and all(is_num(x) for x in e):
        return np.asarray(e, float)
    if isinstance(e, dict):
        if all(k in e for k in ('x', 'y', 'z')) and all(is_num(e[k]) for k in ('x', 'y', 'z')):
            return np.asarray([e['x'], e['y'], e['z']], float)
        for k in ('world', 'position', 'point', 'xyz', 'world_position', 'world_point', 'p'):
            if k in e:
                r = _point_of(e[k])
                if r is not None:
                    return r
        for k, v in e.items():
            if str(k).lower() in ('u', 'v', 'pixel', 'camera'):
                continue
            r = _point_of(v)
            if r is not None:
                return r
    return None


def find_step_id(meta):
    v = find_key(meta, ['step_id', 'observation_step_id', 'step'])
    if is_num(v):
        return int(v)
    return None

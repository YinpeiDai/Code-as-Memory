"""Defensive parsing of MCP tool replies (format not observed live; search generically)."""
import base64
import io
import json
import re

import numpy as np

try:
    from PIL import Image
except Exception:  # pragma: no cover
    Image = None


def blocks(reply):
    if isinstance(reply, dict):
        c = reply.get('content')
        if isinstance(c, list):
            return c
    if isinstance(reply, list):
        return reply
    return []


def meta(reply):
    """Merge all JSON objects found in text blocks and structuredContent."""
    out = {}
    if isinstance(reply, dict) and isinstance(reply.get('structuredContent'), dict):
        out.update(reply['structuredContent'])
    for b in blocks(reply):
        if isinstance(b, dict) and b.get('type') == 'text':
            t = b.get('text', '')
            try:
                j = json.loads(t)
                if isinstance(j, dict):
                    for k, v in j.items():
                        out.setdefault(k, v)
                    out.update({k: v for k, v in j.items()})
            except Exception:
                out.setdefault('_texts', []).append(t)
    return out


def _decode_png(data):
    raw = base64.b64decode(data)
    if Image is not None:
        im = Image.open(io.BytesIO(raw))
        im.load()
        return im
    return None


def images(reply):
    """List of dicts: label (nearby text / block fields), array, mode."""
    out = []
    last_text = ''
    for i, b in enumerate(blocks(reply)):
        if not isinstance(b, dict):
            continue
        if b.get('type') == 'text':
            last_text = b.get('text', '')[-300:]
            continue
        if b.get('type') != 'image' or 'data' not in b:
            continue
        try:
            im = _decode_png(b['data'])
        except Exception:
            continue
        if im is None:
            continue
        label = ' '.join(str(b.get(k, '')) for k in ('name', 'title', 'camera', 'annotations', 'uri', '_meta'))
        label = (label + ' ' + last_text).lower()
        mode = im.mode
        try:
            arr = np.array(im.convert('RGB')) if mode in ('RGB', 'RGBA', 'P') else np.array(im)
        except Exception:
            continue
        out.append(dict(label=label, arr=arr, mode=mode, index=i))
    return out


def wood_fraction(a):
    """Fraction of pixels that look like the wooden table (hue 8-45 deg, sat 0.35-0.78)."""
    try:
        P = a[::4, ::4].astype(float) / 255
        mx = P.max(-1); mn = P.min(-1); d = mx - mn + 1e-9
        r, g, b = P[..., 0], P[..., 1], P[..., 2]
        h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60
        s = (mx - mn) / np.maximum(mx, 1e-9)
        return float(((h > 8) & (h < 45) & (s > 0.35) & (s < 0.78) & (mx > 0.25)).mean())
    except Exception:
        return 0.0


def rgb_images(reply):
    res = []
    for im in images(reply):
        a = im['arr']
        if a.ndim == 3 and a.shape[2] == 3 and im['mode'] in ('RGB', 'RGBA', 'P'):
            im['wood'] = wood_fraction(a)
            if 'depth' in im['label'] and 'rgb' not in im['label']:
                im['grayish'] = True
            # skip grayscale-like (depth visualisations)
            if np.abs(a[..., 0].astype(int) - a[..., 1]).mean() < 0.5 and np.abs(a[..., 1].astype(int) - a[..., 2]).mean() < 0.5:
                im['grayish'] = True
            res.append(im)
    return res


def walk(obj, path=()):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from walk(v, path + (str(k),))
    elif isinstance(obj, list):
        yield path, obj
        if len(obj) < 64:
            for i, v in enumerate(obj):
                if isinstance(v, (dict, list)):
                    yield from walk(v, path + (str(i),))
    else:
        yield path, obj


def _numlist(v, n=None):
    if isinstance(v, list) and v and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
        if n is None or len(v) == n:
            return [float(x) for x in v]
    return None


def find_state(m):
    """Return (pos3, rot3, fingers2) or None."""
    cands = []
    for path, v in walk(m):
        p = '/'.join(path).lower()
        if 'action' in p or 'layout' in p or 'limit' in p:
            continue
        l = _numlist(v, 8)
        if l is not None and ('state' in p or 'proprio' in p):
            cands.append((0, l))
        elif l is not None:
            cands.append((2, l))
    if cands:
        cands.sort(key=lambda c: c[0])
        l = cands[0][1]
        return np.array(l[:3]), np.array(l[3:6]), np.array(l[6:8])
    # Composite form
    pos = rot = fing = None
    for path, v in walk(m):
        p = '/'.join(path).lower()
        if 'action' in p:
            continue
        l3 = _numlist(v, 3); l2 = _numlist(v, 2); l1 = _numlist(v, 1)
        if l3 is not None and pos is None and re.search(r'(pos|xyz|position|translation)', p) and 'target' not in p:
            pos = np.array(l3)
        elif l3 is not None and rot is None and re.search(r'(axis|rot|orient|angle)', p):
            rot = np.array(l3)
        elif l2 is not None and fing is None and re.search(r'(finger|gripper)', p):
            fing = np.array(l2)
    if pos is not None and rot is not None:
        if fing is None:
            fing = np.array([0.04, 0.04])
        return pos, rot, fing
    return None


def find_instruction(m):
    best = None
    for path, v in walk(m):
        if isinstance(v, str):
            p = '/'.join(path).lower()
            if 'instruction' in p or 'goal' in p or 'task' in p or 'language' in p:
                if 'cube' in v.lower():
                    return v
            if 'cube' in v.lower() and 'button' in v.lower() and best is None:
                best = v
    if best is None:
        for t in m.get('_texts', []):
            if 'cube' in t.lower():
                return t
    return best


def find_flag(m, names):
    for path, v in walk(m):
        if path and path[-1].lower() in names and isinstance(v, bool):
            if v:
                return True
    return False


def ended(m):
    return find_flag(m, {'episode_ended', 'ended', 'done', 'terminated', 'truncated'})


def succeeded(m):
    return find_flag(m, {'task_complete', 'success', 'task_success'})


def find_int(m, names):
    for path, v in walk(m):
        if path and path[-1].lower() in names and isinstance(v, int) and not isinstance(v, bool):
            return v
    return None


def compact(m, maxlen=400):
    """JSON-able summary without huge strings for logging."""
    def f(o, d=0):
        if d > 6:
            return '...'
        if isinstance(o, dict):
            return {k: f(v, d + 1) for k, v in list(o.items())[:60]}
        if isinstance(o, list):
            if len(o) > 40:
                return [f(x, d + 1) for x in o[:5]] + ['...len%d' % len(o)]
            return [f(x, d + 1) for x in o]
        if isinstance(o, str) and len(o) > maxlen:
            return o[:maxlen] + '...'
        return o
    return f(m)


def find_points3(reply_meta):
    """All numeric length-3 lists in a reply, in document order (for pixel_to_position)."""
    out = []
    for path, v in walk(reply_meta):
        p = '/'.join(path).lower()
        l = _numlist(v, 3)
        if l is not None and 'pixel' not in p and 'uv' not in p and 'selection' not in p and 'camera_position' not in p:
            out.append((p, np.array(l)))
    return out

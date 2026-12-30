"""Defensive parsing of MCP replies (formats were never observed live)."""
import base64, io, json, math, re
import numpy as np


def blocks(reply):
    if isinstance(reply, dict):
        c = reply.get('content')
        if isinstance(c, list):
            return c
    return []


def meta(reply):
    """Merge all JSON text blocks + structuredContent into one dict (first wins)."""
    out = {}
    if isinstance(reply, dict) and isinstance(reply.get('structuredContent'), dict):
        out.update(reply['structuredContent'])
    for b in blocks(reply):
        if b.get('type') == 'text':
            try:
                d = json.loads(b.get('text', ''))
            except Exception:
                continue
            if isinstance(d, dict):
                for k, v in d.items():
                    out.setdefault(k, v)
    return out


def texts(reply):
    return [b.get('text', '') for b in blocks(reply) if b.get('type') == 'text']


def walk(obj, path=()):
    yield path, obj
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from walk(v, path + (str(k),))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from walk(v, path + (str(i),))


def is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def find_state(m):
    """8-D state [x,y,z, r1,r2,r3, f1,f2]."""
    cands = []
    for path, v in walk(m):
        if isinstance(v, list) and len(v) == 8 and all(is_num(x) for x in v):
            key = '/'.join(path).lower()
            score = 0
            for w, s in (('state', 3), ('proprio', 3), ('robot', 1), ('obs', 1)):
                if w in key:
                    score += s
            if 'action' in key or 'layout' in key:
                score -= 5
            cands.append((score, path, v))
    if cands:
        cands.sort(key=lambda c: -c[0])
        return np.array(cands[0][2], float), '/'.join(cands[0][1])
    # dict-of-parts fallback
    pos = ori = fing = None
    for path, v in walk(m):
        key = (path[-1] if path else '').lower()
        if isinstance(v, list) and all(is_num(x) for x in v):
            if len(v) == 3 and pos is None and ('pos' in key or 'xyz' in key or 'tcp' in key):
                pos = v
            elif len(v) == 3 and ori is None and ('ori' in key or 'rot' in key or 'axis' in key):
                ori = v
            elif len(v) == 2 and fing is None and ('finger' in key or 'grip' in key):
                fing = v
    if pos is not None and ori is not None:
        return np.array(list(pos) + list(ori) + list(fing or [0.04, 0.04]), float), 'parts'
    return None, None


def find_key(m, names, typ=None):
    for path, v in walk(m):
        if path and path[-1].lower() in names and (typ is None or isinstance(v, typ)) and not isinstance(v, bool):
            return v
    return None


def find_step_id(m):
    v = find_key(m, ('step_id', 'observation_step_id', 'obs_step_id'), int)
    if v is None:
        v = find_key(m, ('step', 'steps', 'elapsed_steps', 'step_index'), int)
    return v


def find_instruction(m, reply=None):
    v = find_key(m, ('instruction', 'goal', 'task_instruction', 'language_instruction', 'prompt'), str)
    if v:
        return v
    for path, x in walk(m):
        if isinstance(x, str) and 'hiding the' in x:
            return x
    for t in texts(reply or {}):
        mm = re.search(r'[^"\n]*hiding the[^"\n]*', t)
        if mm:
            return mm.group(0)
    return None


def episode_over(m):
    for k in ('episode_ended', 'terminated', 'done', 'truncated', 'task_complete', 'success'):
        v = find_key(m, (k,))
        if v is True:
            return True, k
    return False, None


def decode_image(b):
    from PIL import Image
    data = base64.b64decode(b.get('data', ''))
    im = Image.open(io.BytesIO(data))
    im.load()
    return im


def images(reply):
    """List of dicts: idx, mode, arr, label(context text), kind ('rgb'|'depth'|'other')."""
    out = []
    last_text = ''
    for i, b in enumerate(blocks(reply)):
        t = b.get('type')
        if t == 'text':
            last_text = b.get('text', '')[:300]
            continue
        if t != 'image':
            continue
        try:
            im = decode_image(b)
        except Exception as e:
            out.append(dict(idx=i, kind='bad', err=str(e), label=last_text)); continue
        mode = im.mode
        if mode in ('RGB', 'RGBA', 'P'):
            arr = np.asarray(im.convert('RGB'))
            sat = float((arr.max(-1).astype(int) - arr.min(-1)).mean())
            kind = 'rgb' if sat > 8 else 'gray'
        else:
            arr = np.asarray(im)
            kind = 'depth'
        lab = ' '.join(str(b.get(k, '')) for k in ('name', 'annotations', 'title', 'camera', 'uri')) + ' ' + last_text
        out.append(dict(idx=i, mode=mode, arr=arr, kind=kind, label=lab.lower(), shape=arr.shape))
    return out

"""Defensive parsing of MCP replies (formats were never observed live; every accessor
searches the JSON generically and returns None instead of raising)."""
import base64
import json
import re

import numpy as np
import cv2


def text_json(reply):
    """All JSON objects found in text blocks of an MCP reply (first is the metadata)."""
    out = []
    for b in (reply or {}).get('content', []) or []:
        if b.get('type') == 'text':
            t = b.get('text', '')
            try:
                out.append(json.loads(t))
            except Exception:
                out.append({'_text': t})
    sc = (reply or {}).get('structuredContent')
    if isinstance(sc, dict):
        out.append(sc)
    return out


def walk(o, path=()):
    """Yield (path, key, value) for every dict entry in nested JSON."""
    if isinstance(o, dict):
        for k, v in o.items():
            yield path, k, v
            yield from walk(v, path + (k,))
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from walk(v, path + (i,))


def is_num_list(v, n=None):
    return (isinstance(v, list) and (n is None or len(v) == n) and len(v) > 0
            and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v))


def find_key(objs, names, pred=lambda v: True):
    for o in objs:
        for _, k, v in walk(o):
            if isinstance(k, str) and k.lower() in names and pred(v):
                return v
    return None


def find_bool(objs, name):
    v = find_key(objs, {name}, lambda v: isinstance(v, bool))
    return v


def get_state(objs):
    """8-D state [x,y,z, rx,ry,rz, f1,f2] or None."""
    v = find_key(objs, {'state', 'proprio', 'proprioception', 'robot_state', 'proprioceptive_state',
                        'state_vector', 'observation_state'}, lambda v: is_num_list(v, 8))
    if v is not None:
        return np.array(v, float)
    # dict form: score candidate dicts holding position/orientation(/gripper) entries
    best = None
    for o in objs:
        for path, k, d in walk({'root': o}):
            if not isinstance(d, dict):
                continue
            pos = ori = fing = None
            for kk, vv in d.items():
                kl = str(kk).lower()
                if is_num_list(vv, 3) and pos is None and ('pos' in kl or kl in ('xyz', 'eef', 'tcp')):
                    pos = vv
                elif is_num_list(vv, 3) and ori is None and ('ori' in kl or 'axis' in kl or 'rot' in kl or 'angle' in kl):
                    ori = vv
                elif is_num_list(vv, 2) and ('grip' in kl or 'finger' in kl):
                    fing = vv
            if pos is None or ori is None:
                continue
            ctx_s = (' '.join(map(str, path)) + ' ' + str(k)).lower()
            score = 0
            if fing is not None:
                score += 2
            if any(w in ctx_s for w in ('state', 'proprio', 'robot', 'eef', 'tcp', 'end_effector')):
                score += 2
            if any(w in ctx_s for w in ('camera', 'calib', 'extrinsic', 'intrinsic', 'front', 'wrist', 'cam')):
                score -= 5
            if best is None or score > best[0]:
                best = (score, pos, ori, fing)
    if best is not None and best[0] >= 0:
        _, pos, ori, fing = best
        if fing is None:
            fing = [float('nan'), float('nan')]
        return np.array(list(pos) + list(ori) + list(fing), float)
    # any 8-long numeric list under a key mentioning state
    for o in objs:
        for path, k, v in walk(o):
            if is_num_list(v, 8) and 'state' in (str(k) + ''.join(map(str, path))).lower():
                return np.array(v, float)
    return None


def get_step_id(objs):
    v = find_key(objs, {'step_id', 'observation_step_id', 'obs_step_id'},
                 lambda v: isinstance(v, int) and not isinstance(v, bool))
    if v is None:
        v = find_key(objs, {'step', 'steps'}, lambda v: isinstance(v, int) and not isinstance(v, bool))
    return v


def get_instruction(objs):
    v = find_key(objs, {'instruction', 'goal', 'task_instruction', 'language_instruction', 'prompt'},
                 lambda v: isinstance(v, str) and len(v) > 5)
    if v is None:
        for o in objs:
            for _, k, vv in walk(o):
                if isinstance(vv, str) and 'container' in vv and 'cube' in vv:
                    return vv
            if isinstance(o, dict) and isinstance(o.get('_text'), str) and 'cube' in o['_text']:
                return o['_text']
    return v


def ended(objs):
    for name in ('episode_ended', 'terminated'):
        v = find_bool(objs, name)
        if v:
            return True
    return False


def complete(objs):
    return bool(find_bool(objs, 'task_complete') or find_bool(objs, 'success'))


def remaining_steps(objs):
    v = find_key(objs, {'remaining_steps', 'steps_remaining', 'remaining'},
                 lambda v: isinstance(v, int) and not isinstance(v, bool))
    return v


def decode_image_block(b):
    data = b.get('data')
    if data is None and isinstance(b.get('resource'), dict):
        data = b['resource'].get('blob')
    if not data:
        return None
    try:
        buf = np.frombuffer(base64.b64decode(data), np.uint8)
        im = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    except Exception:
        return None
    if im is None:
        return None
    if im.ndim == 3 and im.shape[2] >= 3:
        im = cv2.cvtColor(im[:, :, :3], cv2.COLOR_BGR2RGB)
    return im


def image_blocks(reply):
    """List of (index, label_hint, array). label_hint from neighbouring text blocks if any."""
    out = []
    last_text = ''
    for i, b in enumerate((reply or {}).get('content', []) or []):
        t = b.get('type')
        if t == 'text':
            last_text = b.get('text', '')[-200:]
        elif t in ('image', 'resource'):
            im = decode_image_block(b)
            if im is not None:
                hint = ' '.join(str(b.get(k, '')) for k in ('name', 'title', 'uri', 'annotations')) + ' ' + str(
                    (b.get('resource') or {}).get('uri', '')) + ' ' + last_text
                out.append((i, hint.lower(), im))
    return out


def camera_order(objs):
    """Camera names in the order the metadata lists them, if found."""
    for o in objs:
        for _, k, v in walk(o):
            if isinstance(v, list) and v and all(isinstance(x, str) for x in v):
                names = [x.lower() for x in v]
                if any('front' in x for x in names) and any('wrist' in x for x in names):
                    return names
            if isinstance(v, dict) and any('front' in str(x).lower() for x in v) and any(
                    'wrist' in str(x).lower() for x in v):
                return [str(x).lower() for x in v]
    return None


def split_rgb(reply, classify=None):
    """Return {'front': rgb, 'wrist': rgb} from a reply's image blocks."""
    ims = image_blocks(reply)
    rgb = [(i, h, im) for (i, h, im) in ims if im.ndim == 3 and im.dtype == np.uint8]
    res = {}
    for i, h, im in rgb:
        if 'front' in h and 'front' not in res and 'depth' not in h:
            res['front'] = im
        elif 'wrist' in h and 'wrist' not in res and 'depth' not in h:
            res['wrist'] = im
    if len(res) < 2 and rgb:
        if classify is not None:
            for i, h, im in rgb:
                c = classify(im)
                if c not in res:
                    res[c] = im
        else:
            order = camera_order(text_json(reply)) or ['front', 'wrist']
            for (i, h, im), name in zip(rgb, order):
                key = 'front' if 'front' in name else 'wrist'
                res.setdefault(key, im)
    return res


def parse_points(reply, n):
    """World points from a pixel_to_position reply, in selection order (None where invalid)."""
    objs = text_json(reply)
    # Look for a list of length n whose items are dicts holding a 3-vector, or are 3-vectors.
    best = None
    for o in objs:
        for path, k, v in walk({'root': o}):
            if isinstance(v, list) and len(v) == n:
                pts = []
                okc = 0
                for it in v:
                    p = None
                    if is_num_list(it, 3):
                        p = it
                    elif isinstance(it, dict):
                        for kk in ('position', 'world', 'world_position', 'xyz', 'point', 'position_m',
                                   'world_xyz', 'world_point', 'p'):
                            if is_num_list(it.get(kk), 3):
                                p = it.get(kk)
                                break
                        if p is None:
                            for kk, vv in it.items():
                                if is_num_list(vv, 3) and 'pix' not in str(kk).lower():
                                    p = vv
                                    break
                        if p is not None:
                            for kk in ('valid', 'ok'):
                                if it.get(kk) is False:
                                    p = None
                    if p is not None:
                        okc += 1
                    pts.append(None if p is None else np.array(p, float))
                if okc and (best is None or okc > best[0]):
                    best = (okc, pts)
    return None if best is None else best[1]


def find_paths(objs):
    """Strings in the JSON that look like file or directory paths."""
    out = []
    for o in objs:
        for _, k, v in walk(o):
            if isinstance(v, str) and ('/' in v) and len(v) < 400 and not v.startswith('data:'):
                out.append(v)
            elif isinstance(v, list):
                for x in v:
                    if isinstance(x, str) and '/' in x and len(x) < 400:
                        out.append(x)
    return out


COLORS = ('red', 'green', 'blue')


def parse_colors(instruction):
    if not instruction:
        return []
    s = instruction.lower()
    hits = sorted((m.start(), c) for c in COLORS for m in re.finditer(r'\b%s\b' % c, s))
    seen = []
    for _, c in hits:
        if c not in seen:
            seen.append(c)
    return seen

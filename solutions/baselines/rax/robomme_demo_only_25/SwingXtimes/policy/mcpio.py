"""Defensive parsing of MCP tool replies (format never observed live)."""
import base64
import io
import json
import math
import re

import numpy as np

HOME_POS = np.array([-0.0605, 0.0, 0.5211])

STATE_GOOD = ('state', 'proprio', 'tcp', 'eef', 'ee_', 'end_effector', 'robot', 'measured', 'pose')
STATE_BAD = ('target', 'action', 'command', 'delta', 'goal', 'desired', 'limit', 'calib', 'extrinsic',
             'intrinsic', 'cam', 'k_', 'matrix', 'pixel', 'selection')


def blocks(result):
    if isinstance(result, dict):
        c = result.get('content')
        if isinstance(c, list):
            return c
        return [result]
    if isinstance(result, list):
        return result
    return []


def text_json(result):
    """Merge all JSON text blocks (first one first)."""
    out = []
    for b in blocks(result):
        if isinstance(b, dict) and b.get('type') == 'text':
            t = b.get('text', '')
            try:
                out.append(json.loads(t))
            except Exception:
                out.append({'_text': t})
    if isinstance(result, dict) and isinstance(result.get('structuredContent'), dict):
        out.append(result['structuredContent'])
    return out


def decode_images(result):
    """Return list of (index, np.uint8 HxWx3 or None, meta) for image blocks."""
    from PIL import Image
    ims = []
    for i, b in enumerate(blocks(result)):
        if not isinstance(b, dict):
            continue
        data = None
        if b.get('type') == 'image' and isinstance(b.get('data'), str):
            data = b['data']
        elif b.get('type') == 'resource' and isinstance(b.get('resource'), dict) and \
                str(b['resource'].get('mimeType', '')).startswith('image') and isinstance(b['resource'].get('blob'), str):
            data = b['resource']['blob']
        if data is None:
            continue
        try:
            im = Image.open(io.BytesIO(base64.b64decode(data)))
            mode = im.mode
            if mode in ('RGB', 'RGBA', 'P'):
                arr = np.array(im.convert('RGB'))
            else:
                arr = None
            ims.append((i, arr, {'mode': mode, 'size': im.size}))
        except Exception as ex:  # noqa
            ims.append((i, None, {'error': repr(ex)}))
    return ims


def walk(obj, path=()):
    yield path, obj
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from walk(v, path + (str(k),))
    elif isinstance(obj, list):
        for j, v in enumerate(obj):
            yield from walk(v, path + (j,))


def is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def num_vec(v):
    if isinstance(v, list) and v and all(is_num(x) for x in v):
        return [float(x) for x in v]
    return None


def find_key(objs, names, types=None):
    """First value whose key (lower) matches one of names exactly."""
    names = [n.lower() for n in names]
    for o in objs:
        for path, v in walk(o):
            if path and isinstance(path[-1], str) and path[-1].lower() in names:
                if types is None or isinstance(v, types):
                    return v
    return None


def find_bool(objs, names):
    v = find_key(objs, names, (bool,))
    return bool(v) if v is not None else None


def find_instruction(objs):
    v = find_key(objs, ['instruction', 'language_instruction', 'task_instruction', 'goal', 'prompt', 'task'], (str,))
    if isinstance(v, str) and 'cube' in v.lower():
        return v
    for o in objs:
        for path, x in walk(o):
            if isinstance(x, str) and 'cube' in x.lower() and ('pick' in x.lower() or 'button' in x.lower()):
                return x
    return v


def find_step_id(objs):
    for names in (['step_id', 'observation_step_id', 'obs_step_id'], ['step', 'steps', 'step_index', 'elapsed_steps']):
        v = find_key(objs, names)
        if is_num(v):
            return int(v)
    for o in objs:
        for path, x in walk(o):
            if path and isinstance(path[-1], str) and 'step_id' in path[-1].lower() and is_num(x):
                return int(x)
    return None


def _pathstr(path):
    return '/'.join(str(p) for p in path).lower()


def get_path(obj, path):
    for p in path:
        if isinstance(obj, dict) and p in obj:
            obj = obj[p]
        elif isinstance(obj, list) and isinstance(p, int) and p < len(obj):
            obj = obj[p]
        else:
            return None
    return obj


def find_state(objs, ref_pos=None, tol=0.05, key_hint=None, path_hint=None):
    """Find measured tcp state. Returns dict(pos, rot(axis-angle) or None, fingers or None, key) or None."""
    cands = []
    if path_hint is not None:
        for o in objs:
            vec = num_vec(get_path(o, path_hint))
            if vec is not None and len(vec) >= 3 and np.all(np.abs(vec[:3]) < 1.5):
                cands.append((100.0, tuple(path_hint), vec))
                break
    for oi, o in enumerate(objs):
        for path, v in walk(o):
            vec = num_vec(v)
            if vec is None or len(vec) < 3:
                continue
            ps = _pathstr(path)
            if any(b in ps for b in STATE_BAD):
                bad = 1
            else:
                bad = 0
            good = 1 if any(g in ps for g in STATE_GOOD) else 0
            score = 0.0
            p = np.array(vec[:3])
            if not (np.all(np.abs(p) < 1.5)):
                continue
            if ref_pos is not None:
                d = np.linalg.norm(p - ref_pos)
                if d > tol:
                    continue
                score -= d * 10
            if len(vec) == 8:
                score += 2
            elif len(vec) in (7, 6):
                score += 1
            score += good * 1.5 - bad * 3
            if key_hint is not None and path and str(path[-1]) == key_hint:
                score += 3
            cands.append((score, path, vec))
    if not cands:
        return None
    cands.sort(key=lambda c: -c[0])
    score, path, vec = cands[0]
    st = {'pos': np.array(vec[:3]), 'rot': None, 'fingers': None, 'key': str(path[-1]) if path else None,
          'path': path, 'len': len(vec)}
    if len(vec) >= 6:
        st['rot'] = np.array(vec[3:6])
    if len(vec) >= 8:
        st['fingers'] = np.array(vec[6:8])
    elif len(vec) == 7:
        st['fingers'] = np.array([vec[6], vec[6]])
    if st['rot'] is None or st['fingers'] is None:
        # look for separate rotation / gripper vectors near the same parent
        for o in objs:
            for path2, v in walk(o):
                vec2 = num_vec(v)
                if vec2 is None:
                    continue
                ps = _pathstr(path2)
                if st['rot'] is None and len(vec2) == 3 and any(s in ps for s in ('axis', 'rot', 'orient', 'angle')) \
                        and not any(b in ps for b in STATE_BAD):
                    st['rot'] = np.array(vec2)
                if st['fingers'] is None and len(vec2) in (1, 2) and any(s in ps for s in ('finger', 'gripper')) \
                        and not any(b in ps for b in STATE_BAD):
                    st['fingers'] = np.array(vec2 if len(vec2) == 2 else vec2 * 2)
    return st


def parse_points(result, n):
    """Parse pixel_to_position output into a list of n world points (np.array or None)."""
    objs = text_json(result)
    pts = []
    # pass 1: dicts with a position-like 3-vector or x,y,z keys, in order
    for o in objs:
        for path, v in walk(o):
            if isinstance(v, dict):
                got = None
                for key in ('world', 'position', 'point', 'xyz', 'world_position', 'position_world', 'world_point',
                            'point_world', 'world_xyz', 'p', 'pos'):
                    if key in v:
                        vec = num_vec(v[key])
                        if vec is not None and len(vec) == 3:
                            got = np.array(vec)
                            break
                        if v[key] is None:
                            got = 'none'
                            break
                if got is None and all(k in v for k in ('x', 'y', 'z')) and all(is_num(v[k]) for k in ('x', 'y', 'z')):
                    got = np.array([v['x'], v['y'], v['z']], float)
                if got is not None:
                    pts.append(None if isinstance(got, str) else got)
    if len(pts) == n:
        return pts
    # pass 2: any list of n 3-vectors
    for o in objs:
        for path, v in walk(o):
            if isinstance(v, list) and len(v) == n:
                vs = [num_vec(x) for x in v]
                if all(x is not None and len(x) == 3 for x in vs):
                    return [np.array(x) for x in vs]
    # pass 3: all 3-vectors in order whose path mentions world/position/point
    allv = []
    for o in objs:
        for path, v in walk(o):
            vec = num_vec(v)
            if vec is not None and len(vec) == 3:
                ps = _pathstr(path)
                if any(s in ps for s in ('world', 'position', 'point', 'xyz')):
                    allv.append(np.array(vec))
    if len(allv) == n:
        return allv
    return None


def parse_instruction(text):
    t = (text or '').lower()
    color = None
    m = re.search(r'pick up the (\w+) cube', t)
    if m:
        color = m.group(1)
    else:
        for c in ('red', 'green', 'blue'):
            if c in t:
                color = c
                break
    words = {'once': 1, 'one': 1, 'twice': 2, 'two': 2, 'three': 3, 'thrice': 3, 'four': 4, 'five': 5,
             'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10}
    n = 1
    m = re.search(r'(\w+) times?\b', t)
    if m:
        w = m.group(1)
        if w.isdigit():
            n = int(w)
        elif w in words:
            n = words[w]
    elif 'twice' in t:
        n = 2
    elif 'once' in t:
        n = 1
    place = True
    return color, n, place

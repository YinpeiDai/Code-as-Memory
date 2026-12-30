"""Format-tolerant extraction from MCP tool results."""
import json

NUM = (int, float)


def payloads(result):
    """All JSON objects found in a tool result (structuredContent + text blocks)."""
    out = []
    if isinstance(result, dict):
        sc = result.get('structuredContent')
        if isinstance(sc, (dict, list)):
            out.append(sc)
        for b in result.get('content', []) or []:
            if isinstance(b, dict) and b.get('type') == 'text':
                try:
                    out.append(json.loads(b.get('text', '')))
                except Exception:
                    pass
    return out


def is_vec(x, n=None):
    return isinstance(x, list) and len(x) > 0 and all(isinstance(v, NUM) and not isinstance(v, bool) for v in x) and (n is None or len(x) == n)


def walk(obj, path=()):
    yield path, obj
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from walk(v, path + (str(k),))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            if isinstance(v, (dict, list)):
                yield from walk(v, path + (i,))


def find_key(objs, names):
    names = [n.lower() for n in names]
    for o in objs:
        for path, v in walk(o):
            if path and isinstance(path[-1], str) and path[-1].lower() in names:
                return v
    return None


def find_bool(objs, names):
    v = find_key(objs, names)
    return bool(v) if isinstance(v, (bool, int)) else None


POS_KEYS = ['eef_pos', 'ee_pos', 'eef_position', 'tcp_pos', 'position', 'pos', 'robot0_eef_pos', 'xyz', 'end_effector_position']
ROT_KEYS = ['eef_axis_angle', 'axis_angle', 'eef_aa', 'orientation', 'rot', 'rotation', 'axisangle', 'eef_rot', 'end_effector_axis_angle']


def _state_from(v):
    if is_vec(v) and len(v) >= 6:
        return v[:3], v[3:6]
    if isinstance(v, dict):
        for k in ('values', 'vector', 'data', 'state'):
            if k in v and is_vec(v[k]) and len(v[k]) >= 6:
                return v[k][:3], v[k][3:6]
        pos = rot = None
        for k, x in v.items():
            kl = k.lower()
            if pos is None and kl in POS_KEYS and is_vec(x, 3):
                pos = x
            if rot is None and kl in ROT_KEYS and is_vec(x, 3):
                rot = x
        if pos is not None:
            return pos, rot
    return None


def find_state(objs):
    """Return (pos, axis_angle or None) of the end effector."""
    for names in (['state', 'proprio', 'proprioceptive_state', 'proprioception', 'robot_state', 'proprio_state', 'observation_state'],):
        for o in objs:
            for path, v in walk(o):
                if path and isinstance(path[-1], str) and path[-1].lower() in names:
                    s = _state_from(v)
                    if s:
                        return s
    for o in objs:
        for path, v in walk(o):
            if isinstance(v, dict):
                s = _state_from(v)
                if s and s[1] is not None:
                    return s
    for o in objs:  # any 8-vector
        for path, v in walk(o):
            if is_vec(v, 8):
                return v[:3], v[3:6]
    return None


PT_KEYS = ['world', 'world_position', 'position', 'point', 'xyz', 'world_xyz', 'p_world', 'world_point', 'position_m', 'world_m']


def _point(e):
    if e is None:
        return None
    if is_vec(e, 3):
        return e
    if isinstance(e, dict):
        for k in ('valid', 'ok'):
            if k in e and e[k] is False:
                return None
        for k in e:
            if 'world' in str(k).lower() and 'cam' not in str(k).lower():
                p = _point(e[k])
                if p is not None:
                    return p
        for k in PT_KEYS:
            if k in e:
                p = _point(e[k])
                if p is not None:
                    return p
        if all(k in e for k in ('x', 'y', 'z')) and all(isinstance(e[k], NUM) for k in ('x', 'y', 'z')):
            return [e['x'], e['y'], e['z']]
        for k, x in e.items():
            kl = str(k).lower()
            if kl in ('pixel', 'uv', 'u', 'v', 'camera', 'selection') or any(b in kl for b in ('cam', 'pix', 'ray', 'normal', 'optical', 'spread', 'std')):
                continue
            if is_vec(x, 3):
                return x
            if isinstance(x, dict):
                p = _point(x)
                if p is not None:
                    return p
    return None


def find_points(objs, n):
    best = None
    for o in objs:
        for path, v in walk(o):
            if isinstance(v, list) and len(v) == n and all(isinstance(e, (dict, list)) or e is None for e in v):
                pts = [_point(e) for e in v]
                good = sum(p is not None for p in pts)
                if good and (best is None or good > best[0]):
                    best = (good, pts)
    return best[1] if best else None

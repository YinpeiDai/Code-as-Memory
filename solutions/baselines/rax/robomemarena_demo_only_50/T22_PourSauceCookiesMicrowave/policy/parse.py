"""Tolerant parsing of MCP tool replies (formats were not observable offline)."""
import json
import math


def text_json(result):
    """First JSON object found in the text content blocks of an MCP result."""
    if isinstance(result, dict) and 'content' not in result and result:
        return result
    blocks = result.get('content', []) if isinstance(result, dict) else []
    for b in blocks:
        if isinstance(b, dict) and b.get('type') == 'text':
            try:
                v = json.loads(b.get('text', ''))
                if isinstance(v, (dict, list)):
                    return v
            except Exception:
                continue
    if isinstance(result, dict) and isinstance(result.get('structuredContent'), (dict, list)):
        return result['structuredContent']
    return {}


def _isnum(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def numvec(x, n=None):
    if isinstance(x, (list, tuple)) and x and all(_isnum(v) for v in x):
        if n is None or len(x) == n:
            return [float(v) for v in x]
    if isinstance(x, dict) and n == 3 and all(k in x for k in ('x', 'y', 'z')):
        if all(_isnum(x[k]) for k in ('x', 'y', 'z')):
            return [float(x['x']), float(x['y']), float(x['z'])]
    return None


def walk(obj, path=()):
    """Yield (path, key, value) for every dict entry, recursively."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield path, k, v
            yield from walk(v, path + (k,))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from walk(v, path + (i,))


def find_key(obj, names):
    names = [n.lower() for n in names]
    for _, k, v in walk(obj):
        if isinstance(k, str) and k.lower() in names:
            return v
    return None


def find_bool(obj, names):
    for _, k, v in walk(obj):
        if isinstance(k, str) and k.lower() in names and v is True:
            return True
    return False


def episode_over(j):
    return find_bool(j, ('episode_ended', 'terminated', 'truncated', 'task_complete', 'episode_done'))


def task_complete(j):
    return find_bool(j, ('task_complete',))


def step_id(j):
    for name in ('observation_step_id', 'step_id', 'obs_step_id', 'observation_id'):
        v = find_key(j, [name])
        if isinstance(v, int) and not isinstance(v, bool):
            return v
    return None


_STATE_KEYS = ('state', 'proprio', 'proprioception', 'robot_state', 'proprioceptive_state',
               'observation.state', 'state_vector', 'proprio_state', 'proprioceptive')


def _state_from_dict(d):
    pos = rv = None
    fing = None
    for k, v in d.items():
        kl = str(k).lower()
        vec3 = numvec(v, 3)
        vec4 = numvec(v, 4)
        if pos is None and vec3 and ('pos' in kl or 'xyz' in kl or 'translation' in kl) and 'quat' not in kl:
            pos = vec3
        elif rv is None and vec3 and ('axis' in kl or kl == 'aa' or 'rot' in kl or 'ori' in kl):
            rv = vec3
        elif rv is None and vec4 and 'quat' in kl:
            from geom import quat_to_rotvec_xyzw
            rv = quat_to_rotvec_xyzw(vec4)
        elif fing is None and ('grip' in kl or 'finger' in kl):
            fing = numvec(v)
    if pos and rv:
        return pos, rv, fing
    return None


def state_candidates(j):
    """All plausible (path, pos, rotvec, fingers) readings in a reply."""
    out = []
    for path, k, v in walk(j):
        if isinstance(k, str) and k.lower() in _STATE_KEYS:
            vec = numvec(v)
            if vec and len(vec) >= 6:
                out.append((path + (k,), vec[0:3], vec[3:6], vec[6:8] if len(vec) >= 8 else None))
            elif isinstance(v, dict):
                s = _state_from_dict(v)
                if s:
                    out.append((path + (k,), s[0], s[1], s[2]))
                for kk, vv in v.items():
                    vec = numvec(vv)
                    if vec and len(vec) in (7, 8) and str(kk).lower() in ('values', 'vector', 'data', 'value'):
                        out.append((path + (k, kk), vec[0:3], vec[3:6], vec[6:8]))
    stack = [((), j)]
    while stack:
        p, o = stack.pop()
        if isinstance(o, dict):
            s = _state_from_dict(o)
            if s:
                out.append((p + ('<dict>',), s[0], s[1], s[2]))
            for kk, vv in o.items():
                stack.append((p + (kk,), vv))
        elif isinstance(o, list):
            for i, vv in enumerate(o):
                stack.append((p + (i,), vv))
    return out


def generic_8vectors(j):
    out = []
    for path, k, v in walk(j):
        vec = numvec(v)
        kl = str(k).lower()
        if vec and len(vec) == 8 and not any(w in kl for w in ('action', 'command', 'cmd', 'delta')):
            out.append((path + (k,), vec[0:3], vec[3:6], vec[6:8]))
    return out


def _rank(e, expect_pos):
    p = ' '.join(str(x).lower() for x in e[0])
    if '<dict>' not in p:
        r = 0
    elif any(w in p for w in ('cam', 'calib', 'intrinsic', 'extrinsic', 'agentview', 'wrist_')):
        r = 3
    elif any(w in p for w in ('robot', 'eef', 'state', 'proprio', 'ee', 'tcp')):
        r = 1
    else:
        r = 2
    d = 0.0
    if expect_pos is not None:
        d = sum((e[1][i] - expect_pos[i]) ** 2 for i in range(3))
    return (r, d)


def robot_state(j, prefer_path=None, expect_pos=None, strict=False):
    """Return (pos, rotvec, fingers, path) or None.

    strict: only accept a reading at prefer_path (used after the first observation)."""
    c = state_candidates(j)
    if prefer_path is not None:
        for e in c + generic_8vectors(j):
            if e[0] == prefer_path:
                return e[1], e[2], e[3], e[0]
        if strict:
            return None
    if not c:
        g = generic_8vectors(j)
        if not g or expect_pos is None:
            return None
        g.sort(key=lambda e: sum((e[1][i] - expect_pos[i]) ** 2 for i in range(3)))
        if sum((g[0][1][i] - expect_pos[i]) ** 2 for i in range(3)) > 0.05 ** 2:
            return None
        e = g[0]
        return e[1], e[2], e[3], e[0]
    c.sort(key=lambda e: _rank(e, expect_pos))
    e = c[0]
    return e[1], e[2], e[3], e[0]


_PT_KEYS = ('world', 'world_position', 'world_xyz', 'world_point', 'position', 'position_m', 'point',
            'xyz', 'world_pos', 'pos', 'p_world', 'point_world', 'world_m')


def _point_of(e):
    v = numvec(e, 3)
    if v:
        return v
    if not isinstance(e, dict):
        return None
    if e.get('valid') is False or e.get('ok') is False:
        return None
    for k, val in e.items():
        kl = str(k).lower()
        if 'world' in kl and 'cam' not in kl:
            v = numvec(val, 3)
            if v:
                return v
    for k in _PT_KEYS:
        if k in e:
            v = numvec(e[k], 3)
            if v:
                return v
    if all(k in e for k in ('x', 'y', 'z')):
        return numvec(e, 3)
    for k, val in e.items():
        kl = str(k).lower()
        if ('xyz' in kl or 'position' in kl or 'point' in kl) and 'cam' not in kl and 'pix' not in kl:
            v = numvec(val, 3)
            if v:
                return v
    for k, val in e.items():
        if isinstance(val, dict) and 'cam' not in str(k).lower():
            v = _point_of(val)
            if v:
                return v
    return None


def points(j, n):
    """Extract n world points (or None) from a pixel_to_position reply."""
    cands = []
    if isinstance(j, list):
        cands.append(j)
    for _, k, v in walk(j):
        if isinstance(v, list) and len(v) == n:
            cands.append(v)
    best = None
    for c in cands:
        pts = [_point_of(e) for e in c]
        good = sum(p is not None for p in pts)
        if good and (best is None or good > best[0]):
            best = (good, pts)
    return best[1] if best else [None] * n

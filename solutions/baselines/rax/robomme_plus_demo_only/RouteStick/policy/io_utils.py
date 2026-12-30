"""Defensive parsing of MCP replies and discovery of conditioning-video frames."""
import base64, io, json, os, re, glob, time
import numpy as np

try:
    from PIL import Image
except Exception:  # pragma: no cover
    Image = None


def text_json(reply):
    """First parseable JSON text block of an MCP reply (dict) or {}."""
    for b in (reply or {}).get('content', []) or []:
        if b.get('type') == 'text':
            try:
                return json.loads(b.get('text', ''))
            except Exception:
                continue
    sc = (reply or {}).get('structuredContent')
    return sc if isinstance(sc, dict) else {}


def decode_image_bytes(raw):
    if Image is None:
        return None
    try:
        im = Image.open(io.BytesIO(raw))
        return np.array(im)
    except Exception:
        return None


def image_blocks(reply):
    """List of (index, array, meta) for image blocks."""
    out = []
    for i, b in enumerate((reply or {}).get('content', []) or []):
        if b.get('type') == 'image' and b.get('data'):
            try:
                arr = decode_image_bytes(base64.b64decode(b['data']))
            except Exception:
                arr = None
            if arr is not None:
                out.append((i, arr, {k: v for k, v in b.items() if k != 'data'}))
    return out


def is_rgb256(a):
    return a is not None and a.ndim == 3 and a.shape[0] == 256 and a.shape[1] == 256 and a.shape[2] in (3, 4) and a.dtype == np.uint8


def looks_front(a):
    """Front view: top rows show a grey, unsaturated background wall."""
    a = a[..., :3].astype(int)
    top = a[0:6]
    sat = (top.max(-1) - top.min(-1)).mean()
    return sat < 20


def find_key_paths(obj, pred, path=()):
    """Yield (path, value) for all nested entries where pred(key, value)."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if pred(k, v):
                yield path + (k,), v
            yield from find_key_paths(v, pred, path + (k,))
    elif isinstance(obj, list):
        for i, v in enumerate(obj[:200]):
            yield from find_key_paths(v, pred, path + (i,))


def _is_num_list(v, n):
    return isinstance(v, list) and len(v) >= n and all(isinstance(x, (int, float)) for x in v[:n])


def plausible_tcp(v):
    # world frame (table centre) or a base frame shifted along x
    return (-0.5 < v[0] < 0.9 and -0.5 < v[1] < 0.5 and -0.05 < v[2] < 0.8)


def flatten_numeric(obj, path=(), out=None, limit=20000):
    """Map of path -> float for all numeric leaves (bools excluded)."""
    if out is None:
        out = {}
    if len(out) >= limit:
        return out
    if isinstance(obj, dict):
        for k, v in obj.items():
            flatten_numeric(v, path + (k,), out, limit)
    elif isinstance(obj, list):
        if len(obj) <= 64:
            for i, v in enumerate(obj):
                flatten_numeric(v, path + (i,), out, limit)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        out[path] = float(obj)
    return out


def get_path(obj, path):
    for q in path:
        obj = obj[q]
    return obj


BAD_PATH_WORDS = ('cam', 'extrinsic', 'intrinsic', 'wrist', 'front', 'calib', 'joint', 'qpos', 'qvel',
                  'target', 'action', 'goal', 'object', 'obj', 'velocity', 'vel', 'force', 'image', 'depth')
GOOD_PATH_WORDS = ('tcp', 'eef', 'ee_', 'end_effector', 'ee', 'pose', 'pos', 'proprio', 'state')


def bad_path(p):
    for q in p:
        if isinstance(q, str) and any(w in q.lower() for w in BAD_PATH_WORDS):
            return True
    return False


def path_score(p):
    sc = 0
    for q in p:
        if isinstance(q, str):
            ql = q.lower()
            if 'tcp' in ql:
                sc += 3
            elif 'eef' in ql or 'end_effector' in ql or ql.startswith('ee'):
                sc += 2
            elif any(w in ql for w in ('pose', 'pos', 'proprio', 'state')):
                sc += 1
    return sc


def parse_tcp(js):
    """Find a plausible tcp position (x,y,z) in the observation/state JSON."""
    cands = []
    names = ('tcp', 'eef', 'ee_pos', 'ee_pose', 'end_effector', 'pose', 'position', 'xyz')
    for p, v in find_key_paths(js, lambda k, v: isinstance(k, str) and any(n in k.lower() for n in names) and _is_num_list(v, 3)):
        key = str(p[-1]).lower()
        if 'quat' in key or bad_path(p):
            continue
        if plausible_tcp(v):
            pri = 0 if 'tcp' in key else 1 if 'eef' in key or 'ee' in key else 2
            cands.append((pri, len(p), [float(x) for x in v[:3]], p))
    # dict form {x:..,y:..,z:..}
    for p, v in find_key_paths(js, lambda k, v: isinstance(v, dict) and all(c in v for c in ('x', 'y', 'z'))):
        if bad_path(p):
            continue
        try:
            vv = [float(v['x']), float(v['y']), float(v['z'])]
            if plausible_tcp(vv):
                cands.append((1, len(p), vv, p))
        except Exception:
            pass
    # flat state vector with a layout of names
    for p, lay in find_key_paths(js, lambda k, v: isinstance(k, str) and 'layout' in k.lower() and isinstance(v, list)):
        try:
            names_l = [str(x if not isinstance(x, dict) else x.get('name', '')).lower() for x in lay]
            parent = js
            for q in p[:-1]:
                parent = parent[q]
            for sk in ('state', 'proprio', 'proprioception', 'robot_state'):
                vec = parent.get(sk) if isinstance(parent, dict) else None
                if _is_num_list(vec, len(names_l)):
                    for i in range(len(names_l) - 2):
                        if ('x' in names_l[i] and 'y' in names_l[i + 1] and 'z' in names_l[i + 2]
                                and ('tcp' in names_l[i] or 'eef' in names_l[i] or 'pos' in names_l[i] or names_l[i] in ('x', 'pos_x'))):
                            vv = [float(vec[i]), float(vec[i + 1]), float(vec[i + 2])]
                            if plausible_tcp(vv):
                                cands.append((0, 0, vv, p + (i,)))
        except Exception:
            pass
    # generic proprio vector (e.g. 8-D: position, axis-angle, fingers)
    for p, v in find_key_paths(js, lambda k, v: isinstance(k, str) and any(n in k.lower() for n in ('state', 'proprio')) and _is_num_list(v, 6)):
        if bad_path(p) or 'layout' in str(p[-1]).lower():
            continue
        vv = [float(x) for x in v[:3]]
        if plausible_tcp(vv):
            cands.append((3, len(p), vv, p + (0,)))
    if not cands:
        return None, None
    cands.sort(key=lambda c: (c[0], c[1]))
    return np.array(cands[0][2]), cands[0][3]


def episode_ended(js):
    for p, v in find_key_paths(js, lambda k, v: isinstance(k, str) and k.lower() in ('episode_ended', 'episode_done', 'terminated', 'truncated')):
        if v is True:
            return True, str(p[-1])
    return False, None


def task_complete(js):
    for p, v in find_key_paths(js, lambda k, v: isinstance(k, str) and k.lower() in ('task_complete',)):
        if v is True:
            return True
    return False


_STEP_RE = re.compile(r'step[_-]?(\d+)', re.I)
_FRAME_RE = re.compile(r'frame[_-]?(\d+)', re.I)


def _num(rx, s):
    m = rx.search(s)
    return int(m.group(1)) if m else None


def discover_video_files(roots=None, log=print):
    """Return list of dicts {path, frame, step, tag, camera} for candidate frames on disk."""
    if roots is None:
        roots = ['/workspace/runtime/autonomous_controller/runs']
    files = []
    for r in roots:
        files += glob.glob(os.path.join(r, '**', '*.png'), recursive=True)
        for ext in ('*.jpg', '*.jpeg', '*.webp'):
            files += glob.glob(os.path.join(r, '**', ext), recursive=True)
    out = []
    for p in files:
        name = os.path.basename(p).lower()
        if 'depth' in name or 'seg' in name:
            continue
        cam = 'front' if 'front' in name else 'wrist' if 'wrist' in name else None
        tags = ('demo', 'video', 'condition', 'reset', 'exec')
        name_tag = next((t for t in tags if t in name), None)
        d = os.path.dirname(p).lower()
        rel = d.split('/frames/', 1)[1] if '/frames/' in d else os.path.basename(d)
        dir_tag = next((t for t in tags if t in rel), None)
        try:
            mt = os.path.getmtime(p)
        except Exception:
            mt = 0
        out.append(dict(path=p, frame=_num(_FRAME_RE, name), step=_num(_STEP_RE, name), tag=name_tag, camera=cam,
                        dir_tag=dir_tag,
                        dir=os.path.dirname(p), mtime=mt, name=name))
    log(f'[frames] found {len(out)} image files under {roots}')
    return out


def read_manifests(roots=None):
    if roots is None:
        roots = ['/workspace/runtime/autonomous_controller/runs']
    res = []
    for r in roots:
        for p in glob.glob(os.path.join(r, '**', 'manifest.json'), recursive=True):
            try:
                with open(p) as fh:
                    res.append((p, json.load(fh)))
            except Exception:
                pass
    return res


def manifest_meta(mans):
    """basename -> metadata dict gathered from manifest entries that reference an image file."""
    meta = {}

    def walk(o, inherited):
        if isinstance(o, dict):
            scal = {k: v for k, v in o.items() if isinstance(v, (str, int, float, bool))}
            inh = dict(inherited); inh.update({k: v for k, v in scal.items() if not (isinstance(v, str) and v.lower().endswith(('.png', '.jpg')))})
            for k, v in o.items():
                if isinstance(v, str) and v.lower().endswith(('.png', '.jpg')):
                    m = dict(inh); m['_key'] = k
                    meta.setdefault(os.path.basename(v).lower(), {}).update(m)
                elif isinstance(v, (dict, list)):
                    walk(v, inh)
        elif isinstance(o, list):
            for v in o[:100000]:
                walk(v, inherited)

    for p, m in mans:
        try:
            walk(m, {'_manifest': p})
        except Exception:
            pass
    return meta


def apply_meta(files, meta):
    for f in files:
        m = meta.get(f['name'])
        if not m:
            if f['tag'] is None:
                f['tag'] = f.get('dir_tag')
            continue
        f['meta'] = m
        vals = ' '.join(str(v).lower() for k, v in m.items() if not k.startswith('_') and isinstance(v, str))
        if f['tag'] is None:
            for t in ('demo', 'video', 'condition', 'reset', 'exec'):
                if t in vals:
                    f['tag'] = t; break
            if f['tag'] is None:
                f['tag'] = f.get('dir_tag')
        if f['camera'] is None:
            if 'front' in vals:
                f['camera'] = 'front'
            elif 'wrist' in vals:
                f['camera'] = 'wrist'
        if f['step'] is None:
            for k in ('step', 'step_id', 'native_step', 'frame_step', 'timestep'):
                if isinstance(m.get(k), (int, float)) and not isinstance(m.get(k), bool):
                    f['step'] = int(m[k]); break
        if f['frame'] is None:
            for k in ('frame', 'frame_index', 'index', 'idx'):
                if isinstance(m.get(k), (int, float)) and not isinstance(m.get(k), bool):
                    f['frame'] = int(m[k]); break
    return files

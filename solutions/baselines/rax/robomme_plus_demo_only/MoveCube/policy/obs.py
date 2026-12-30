"""Defensive parsing of MCP tool replies (text JSON + image blocks)."""
import base64
import io
import json
import numpy as np

LOG = None  # set by controller: callable(str)


def log(msg):
    if LOG:
        try:
            LOG(msg)
        except Exception:
            pass


def _decode_image(data_b64):
    from PIL import Image
    raw = base64.b64decode(data_b64)
    im = Image.open(io.BytesIO(raw))
    mode = im.mode
    arr = np.array(im)
    return arr, mode


def iter_json(obj, path=()):
    """Yield (path, value) for every node of a JSON tree."""
    yield path, obj
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from iter_json(v, path + (str(k),))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from iter_json(v, path + (i,))


def parse_reply(reply):
    """Return dict with 'meta' (merged JSON), 'texts', 'images' (list of dicts)."""
    out = {'meta': {}, 'jsons': [], 'texts': [], 'images': []}
    content = reply.get('content', []) if isinstance(reply, dict) else []
    if isinstance(reply, dict) and 'structuredContent' in reply and isinstance(reply['structuredContent'], dict):
        out['jsons'].append(reply['structuredContent'])
    last_label = None
    for idx, b in enumerate(content):
        t = b.get('type')
        if t == 'text':
            txt = b.get('text', '')
            out['texts'].append(txt)
            last_label = txt[-300:]
            try:
                j = json.loads(txt)
                out['jsons'].append(j)
            except Exception:
                pass
        elif t in ('image', 'resource'):
            data = b.get('data')
            mime = b.get('mimeType', '')
            name = None
            if t == 'resource':
                r = b.get('resource', {})
                data = r.get('blob')
                mime = r.get('mimeType', mime)
                name = r.get('uri')
            ann = b.get('annotations') or b.get('_meta') or {}
            if not data:
                continue
            try:
                arr, mode = _decode_image(data)
            except Exception as ex:
                log(f'image decode failed idx={idx}: {ex}')
                continue
            out['images'].append({'index': idx, 'arr': arr, 'mode': mode, 'mime': mime, 'name': name,
                                  'ann': ann, 'label': last_label})
    for j in out['jsons']:
        if isinstance(j, dict):
            out['meta'].update(j)
    return out


def find_key(meta, names, want=None):
    """Find first value whose key (case-insens.) is in names; optionally filter by predicate."""
    names = [n.lower() for n in names]
    for path, v in iter_json(meta):
        if path and isinstance(path[-1], str) and path[-1].lower() in names:
            if want is None or want(v):
                return v
    return None


def _is_numlist(v, n=None):
    if not isinstance(v, (list, tuple)):
        return False
    if n is not None and len(v) != n:
        return False
    return all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v) and len(v) > 0


def extract_state(meta):
    """Return (pos[3], rotvec[3], fingers[2]) or None."""
    # 1) an 8-vector under a state-like key
    for path, v in iter_json(meta):
        if _is_numlist(v, 8) and path and isinstance(path[-1], str):
            k = path[-1].lower()
            if any(s in k for s in ('state', 'proprio', 'robot', 'eef', 'obs')):
                v = [float(x) for x in v]
                return np.array(v[:3]), np.array(v[3:6]), np.array(v[6:8])
    # 2) separate keys
    pos = find_key(meta, ['eef_pos', 'ee_pos', 'tcp_pos', 'position', 'eef_position', 'pos', 'xyz'],
                   lambda v: _is_numlist(v, 3))
    rot = find_key(meta, ['eef_axis_angle', 'axis_angle', 'rotvec', 'orientation', 'eef_rot', 'rotation', 'aa'],
                   lambda v: _is_numlist(v, 3))
    fing = find_key(meta, ['gripper', 'fingers', 'gripper_state', 'finger_positions', 'gripper_qpos'],
                    lambda v: _is_numlist(v, 2))
    if pos is not None and rot is not None:
        return np.array(pos, float), np.array(rot, float), np.array(fing if fing is not None else [0.04, 0.04], float)
    # 3) any 8-vector anywhere
    for path, v in iter_json(meta):
        if _is_numlist(v, 8):
            v = [float(x) for x in v]
            return np.array(v[:3]), np.array(v[3:6]), np.array(v[6:8])
    # 4) dict with named entries
    st = find_key(meta, ['state', 'proprio', 'proprioception'], lambda v: isinstance(v, dict))
    if isinstance(st, dict):
        vals = []
        for k, v in st.items():
            if _is_numlist(v):
                vals.extend(v)
            elif isinstance(v, (int, float)):
                vals.append(v)
        if len(vals) >= 8:
            return np.array(vals[:3], float), np.array(vals[3:6], float), np.array(vals[6:8], float)
    return None


def extract_step_id(meta):
    v = find_key(meta, ['step_id', 'observation_step_id', 'obs_step_id'],
                 lambda v: isinstance(v, int) and not isinstance(v, bool))
    if v is None:
        v = find_key(meta, ['step', 'elapsed_steps', 'native_step'], lambda v: isinstance(v, int) and not isinstance(v, bool))
    return v


def extract_bool(meta, names):
    v = find_key(meta, names, lambda v: isinstance(v, bool))
    return v


def extract_calib(meta, cam='front'):
    """Try to find intrinsic/extrinsic for camera."""
    K = E = None
    for path, v in iter_json(meta):
        p = '/'.join(str(x) for x in path).lower()
        if cam not in p:
            continue
        arr = None
        try:
            a = np.array(v, dtype=float)
            arr = a
        except Exception:
            continue
        if arr.shape == (3, 3) and ('intr' in p or p.endswith('/k') or 'k' == p.split('/')[-1]):
            K = arr
        elif arr.shape in ((3, 4), (4, 4)) and ('extr' in p or 'world' in p or 'pose' in p or 'view' in p):
            E = arr
        elif arr.shape == (9,) and 'intr' in p:
            K = arr.reshape(3, 3)
    return K, E

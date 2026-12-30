"""Robust parsing of MCP replies: metadata JSON, images, proprioceptive state, episode flags."""
import base64
import io
import json
import struct
import zlib

import numpy as np

try:
    from PIL import Image  # noqa
    HAVE_PIL = True
except Exception:  # pragma: no cover
    HAVE_PIL = False


# ---------------------------------------------------------------- reply parsing
def split_reply(res):
    """Return (meta dict, list of image blocks) of an MCP tool result."""
    meta = {}
    images = []
    if not isinstance(res, dict):
        return meta, images
    sc = res.get('structuredContent')
    if isinstance(sc, dict):
        meta.update(sc)
    for b in res.get('content', []) or []:
        if not isinstance(b, dict):
            continue
        t = b.get('type')
        if t == 'text':
            try:
                j = json.loads(b.get('text', ''))
            except Exception:
                continue
            if isinstance(j, dict):
                for k, v in j.items():
                    meta.setdefault(k, v)
            elif isinstance(j, list):
                meta.setdefault('_list', j)
        elif t == 'image':
            images.append(b)
        elif t == 'resource':
            r = b.get('resource') or {}
            if isinstance(r, dict) and str(r.get('mimeType', '')).startswith('image'):
                images.append({'type': 'image', 'data': r.get('blob'), 'mimeType': r.get('mimeType'), 'uri': r.get('uri')})
    return meta, images


def walk(obj, path=()):
    """Yield (path, key, value) for every dict entry in a nested structure."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield path, k, v
            yield from walk(v, path + (k,))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            yield from walk(v, path + (i,))


def find_key(obj, names, types=None):
    names = [n.lower() for n in names]
    for _, k, v in walk(obj):
        if isinstance(k, str) and k.lower() in names:
            if types is None or isinstance(v, types):
                return v
    return None


def _is_num_list(v, n=None):
    if not isinstance(v, (list, tuple)):
        return False
    if n is not None and len(v) != n:
        return False
    try:
        return all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v) and len(v) > 0
    except Exception:
        return False


def _flat_nums(v):
    if _is_num_list(v):
        return [float(x) for x in v]
    if isinstance(v, (list, tuple)) and v and all(_is_num_list(x) for x in v):
        out = []
        for x in v:
            out += [float(y) for y in x]
        return out
    return None


POS_KEYS = ['eef_pos', 'ee_pos', 'tcp_pos', 'end_effector_position', 'eef_position', 'position', 'pos',
            'robot0_eef_pos', 'ee_position', 'tcp_position']
ROT_KEYS = ['eef_axis_angle', 'axis_angle', 'eef_rotvec', 'rotvec', 'ee_axis_angle', 'orientation_axis_angle',
            'eef_axisangle', 'axisangle', 'rotation', 'orientation', 'eef_rot', 'robot0_eef_axis_angle']
GRIP_KEYS = ['gripper', 'fingers', 'finger_positions', 'gripper_qpos', 'gripper_fingers', 'finger_pos',
             'robot0_gripper_qpos', 'gripper_finger_positions', 'gripper_state']


def find_state_candidates(meta):
    """All plausible 8-D proprio states [x y z rx ry rz f1 f2] found in a reply, best-named first."""
    cands = []
    for path, k, v in walk(meta):
        if not isinstance(k, str):
            continue
        kl = k.lower()
        if any(s in kl for s in ('state', 'proprio', 'robot', 'obs')):
            fl = _flat_nums(v)
            if fl is not None and len(fl) == 8:
                cands.append((0, fl))
            elif isinstance(v, dict):
                vals = v.get('values') or v.get('value') or v.get('data') or v.get('vector')
                fl = _flat_nums(vals) if vals is not None else None
                if fl is not None and len(fl) == 8:
                    cands.append((1, fl))
                else:
                    st = _state_from_dict(v)
                    if st is not None:
                        cands.append((1, st))
    st = _state_from_dict(meta)
    if st is not None:
        cands.append((2, st))
    for path, k, v in walk(meta):
        fl = _flat_nums(v)
        if fl is not None and len(fl) == 8 and all(abs(x) < 8 for x in fl):
            cands.append((3, fl))
    cands.sort(key=lambda c: c[0])
    out = []
    for _, fl in cands:
        a = np.array(fl, dtype=float)
        if np.all(np.isfinite(a)) and np.all(np.abs(a[:3]) < 3) and np.all(np.abs(a[3:6]) < 7) and np.all(np.abs(a[6:]) < 0.2):
            out.append(a)
    return out


def find_state(meta):
    c = find_state_candidates(meta)
    return c[0] if c else None


def _state_from_dict(d):
    if not isinstance(d, dict):
        return None
    pos = rot = grip = None
    for _, k, v in walk(d):
        if not isinstance(k, str):
            continue
        kl = k.lower()
        fl = _flat_nums(v)
        if fl is None:
            continue
        if pos is None and len(fl) == 3 and kl in POS_KEYS:
            pos = fl
        elif rot is None and len(fl) == 3 and kl in ROT_KEYS:
            rot = fl
        elif grip is None and len(fl) == 2 and kl in GRIP_KEYS:
            grip = fl
    if pos is not None and rot is not None:
        if grip is None:
            grip = [0.04, -0.04]
        return pos + rot + grip
    return None


def episode_ended(meta):
    for name in ('episode_ended', 'ended', 'done', 'terminated', 'task_complete', 'truncated'):
        v = find_key(meta, [name])
        if v is True:
            return True
    return False


def task_complete(meta):
    v = find_key(meta, ['task_complete', 'success', 'task_success'])
    return v is True


def step_id(meta):
    for name in ('step_id', 'observation_step_id', 'obs_step_id'):
        v = find_key(meta, [name])
        if isinstance(v, int) and not isinstance(v, bool):
            return v
    return None


# ---------------------------------------------------------------- image decoding
def decode_image(block):
    data = block.get('data') if isinstance(block, dict) else None
    if not data:
        return None
    try:
        raw = base64.b64decode(data)
    except Exception:
        return None
    if HAVE_PIL:
        try:
            im = Image.open(io.BytesIO(raw))
            im.load()
            if im.mode in ('RGB', 'RGBA', 'P', 'L', 'LA'):
                arr = np.asarray(im.convert('RGB'))
                return arr if im.mode not in ('L', 'LA') else None
            return None
        except Exception:
            pass
    try:
        return _png_rgb(raw)
    except Exception:
        return None


def _png_rgb(raw):
    """Minimal PNG decoder for 8-bit RGB/RGBA non-interlaced images."""
    if raw[:8] != b'\x89PNG\r\n\x1a\n':
        return None
    pos = 8
    idat = b''
    w = h = None
    ctype = None
    while pos < len(raw):
        ln = struct.unpack('>I', raw[pos:pos + 4])[0]
        typ = raw[pos + 4:pos + 8]
        body = raw[pos + 8:pos + 8 + ln]
        pos += 12 + ln
        if typ == b'IHDR':
            w, h, bd, ctype, _, _, il = struct.unpack('>IIBBBBB', body)
            if bd != 8 or il != 0 or ctype not in (2, 6):
                return None
        elif typ == b'IDAT':
            idat += body
        elif typ == b'IEND':
            break
    ch = 3 if ctype == 2 else 4
    data = zlib.decompress(idat)
    stride = w * ch
    out = np.zeros((h, stride), dtype=np.uint8)
    prev = np.zeros(stride, dtype=np.int32)
    i = 0
    for y in range(h):
        ft = data[i]
        line = np.frombuffer(data[i + 1:i + 1 + stride], dtype=np.uint8).astype(np.int32)
        i += 1 + stride
        if ft == 0:
            cur = line
        elif ft == 2:
            cur = (line + prev) & 255
        else:
            cur = np.zeros(stride, dtype=np.int32)
            for x in range(stride):
                a = cur[x - ch] if x >= ch else 0
                b = prev[x]
                c = prev[x - ch] if x >= ch else 0
                if ft == 1:
                    p = a
                elif ft == 3:
                    p = (a + b) >> 1
                else:
                    pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
                    p = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                cur[x] = (line[x] + p) & 255
        out[y] = cur
        prev = cur
    return out.reshape(h, w, ch)[:, :, :3]


def points_from_reply(meta, n):
    """Extract n world points from a pixel_to_position reply; None entries where missing."""
    lists = None
    for _, k, v in walk(meta):
        if isinstance(v, list) and len(v) == n and all(isinstance(x, (dict, list)) for x in v):
            lists = v
            break
    if lists is None:
        return None
    out = []
    for item in lists:
        p = None
        if isinstance(item, dict):
            best = None
            for _, k, v in walk(item):
                if not isinstance(k, str):
                    continue
                fl = _flat_nums(v)
                if fl is None or len(fl) != 3:
                    continue
                kl = k.lower()
                score = 0 if 'world' in kl else (1 if kl in ('position', 'point', 'xyz', 'pos', 'world_position') else 2)
                if 'camera' in kl or 'cam' == kl:
                    score = 5
                if best is None or score < best[0]:
                    best = (score, fl)
            if best is not None and best[0] < 5:
                p = best[1]
        elif _is_num_list(item, 3):
            p = [float(x) for x in item]
        out.append(p)
    return out

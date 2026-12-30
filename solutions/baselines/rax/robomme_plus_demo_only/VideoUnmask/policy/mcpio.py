"""Defensive parsing of MCP replies (format never observed live: be generic)."""
import base64
import io
import json
import re
import numpy as np

HOME_POS = np.array([-0.0605, 0.0, 0.5211])


def _try_json(text):
    try:
        return json.loads(text)
    except Exception:
        pass
    # find the first {...} block
    i = text.find('{')
    j = text.rfind('}')
    if i >= 0 and j > i:
        try:
            return json.loads(text[i:j + 1])
        except Exception:
            pass
    return None


def split_reply(reply):
    """Return (meta, texts, images) where images = list of dict(data=bytes, mime=str, block=dict)."""
    meta, texts, images = None, [], []
    content = []
    if isinstance(reply, dict):
        content = reply.get('content') or []
        sc = reply.get('structuredContent')
        if isinstance(sc, dict):
            meta = sc
    for b in content:
        if not isinstance(b, dict):
            continue
        t = b.get('type')
        if t == 'text':
            texts.append(b.get('text', ''))
            if meta is None:
                j = _try_json(b.get('text', ''))
                if isinstance(j, dict):
                    meta = j
        elif t == 'image':
            try:
                images.append(dict(data=base64.b64decode(b.get('data', '')), mime=b.get('mimeType', ''), block=b))
            except Exception:
                pass
        elif t == 'resource':
            r = b.get('resource') or {}
            if 'blob' in r and 'image' in str(r.get('mimeType', '')):
                try:
                    images.append(dict(data=base64.b64decode(r['blob']), mime=r.get('mimeType', ''), block=b))
                except Exception:
                    pass
            elif 'text' in r and meta is None:
                j = _try_json(r['text'])
                if isinstance(j, dict):
                    meta = j
    return (meta or {}), texts, images


def decode_image(data):
    try:
        from PIL import Image
        im = Image.open(io.BytesIO(data))
        if im.mode in ('I;16', 'I;16B', 'I', 'F'):
            return np.array(im), 'depth'
        if im.mode == 'L':
            return np.array(im), 'gray'
        return np.array(im.convert('RGB')), 'rgb'
    except Exception:
        return _png_decode(data)


def _png_decode(data):
    import zlib
    import struct
    try:
        if data[:8] != b'\x89PNG\r\n\x1a\n':
            return None, None
        pos, idat, w = 8, b'', None
        while pos < len(data):
            ln, typ = struct.unpack('>I4s', data[pos:pos + 8])
            chunk = data[pos + 8:pos + 8 + ln]
            if typ == b'IHDR':
                w, h, bd, ct, _, _, il = struct.unpack('>IIBBBBB', chunk)
            elif typ == b'IDAT':
                idat += chunk
            pos += 12 + ln
        if bd != 8 or il != 0 or ct not in (0, 2, 6):
            return None, None
        ch = {0: 1, 2: 3, 6: 4}[ct]
        raw = zlib.decompress(idat)
        stride = w * ch
        out = np.zeros((h, stride), np.uint8)
        prev = np.zeros(stride, np.int32)
        p = 0
        for y in range(h):
            ft = raw[p]
            line = np.frombuffer(raw[p + 1:p + 1 + stride], np.uint8).astype(np.int32)
            p += 1 + stride
            cur = np.zeros(stride, np.int32)
            if ft == 0:
                cur = line
            elif ft == 2:
                cur = (line + prev) & 255
            else:
                for i in range(stride):
                    a = cur[i - ch] if i >= ch else 0
                    b = prev[i]
                    c = prev[i - ch] if i >= ch else 0
                    if ft == 1:
                        cur[i] = (line[i] + a) & 255
                    elif ft == 3:
                        cur[i] = (line[i] + ((a + b) >> 1)) & 255
                    else:
                        pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
                        pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                        cur[i] = (line[i] + pr) & 255
            out[y] = cur
            prev = cur
        img = out.reshape(h, w, ch)
        if ch == 1:
            return img[..., 0], 'gray'
        return img[..., :3], 'rgb'
    except Exception:
        return None, None


def walk(obj, path=()):
    """Yield (path, value) for every node."""
    yield path, obj
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from walk(v, path + (str(k),))
    elif isinstance(obj, list) and len(obj) <= 4096:
        if not all(isinstance(x, (int, float)) for x in obj):
            for i, v in enumerate(obj):
                yield from walk(v, path + (i,))


def get_path(obj, path):
    for p in path:
        if isinstance(obj, dict):
            obj = obj[p]
        else:
            obj = obj[int(p)]
    return obj


def numeric_vectors(meta, maxlen=64, minlen=3):
    out = []
    for path, v in walk(meta):
        if isinstance(v, list) and minlen <= len(v) <= maxlen and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
            out.append((path, [float(x) for x in v]))
    return out


def find_strings(meta):
    for path, v in walk(meta):
        if isinstance(v, str):
            yield path, v


def find_flag(meta, names):
    """Return True/False/None for the first boolean-ish key in names found anywhere."""
    for path, v in walk(meta):
        if path and isinstance(path[-1], str) and path[-1].lower() in names and isinstance(v, (bool, int)) and not isinstance(v, float):
            return bool(v)
    return None


def find_number(meta, names):
    for path, v in walk(meta):
        if path and isinstance(path[-1], str) and path[-1].lower() in names and isinstance(v, (int, float)) and not isinstance(v, bool):
            return v
    return None


PREF = ('tcp', 'eef', 'ee_', 'end_effector', 'pose', 'state', 'proprio')


class PoseSpec:
    """Locates the TCP position (and orientation if present) inside the observation metadata."""

    def __init__(self, path, idx, xoff, orient=None, zoff=0.0):
        self.path, self.idx, self.xoff, self.orient, self.zoff = path, idx, xoff, orient, zoff

    def __repr__(self):
        return f'PoseSpec(path={self.path}, idx={self.idx}, xoff={self.xoff:.4f}, zoff={self.zoff:.4f}, orient={self.orient})'


def locate_pose(meta):
    """Find a triple matching the known home TCP position (world or base frame)."""
    cands = []
    for path, v in numeric_vectors(meta):
        for i in range(len(v) - 2):
            x, y, z = v[i], v[i + 1], v[i + 2]
            for zoff in (0.0, 0.1034):
              if abs(y) < 0.01 and abs(z - HOME_POS[2] - zoff) < 0.02:
                for xref in (HOME_POS[0], HOME_POS[0] + 0.615):
                    if abs(x - xref) < 0.02:
                        score = 0 if zoff == 0 else -1
                        ps = '/'.join(str(p) for p in path).lower()
                        score += sum(2 for k in PREF if k in ps)
                        if 'joint' in ps or 'qpos' in ps or 'target' in ps or 'action' in ps:
                            score -= 5
                        if i == 0:
                            score += 1
                        cands.append((score, path, i, x - HOME_POS[0], v, zoff))
    if not cands:
        return None
    cands.sort(key=lambda c: -c[0])
    score, path, i, xoff, v, zoff = cands[0]
    orient = _locate_orient(meta, path, i, v)
    return PoseSpec(path, i, xoff, orient, zoff)


def _locate_orient(meta, path, i, v):
    rest = v[i + 3:]
    if len(rest) >= 4:
        q = rest[:4]
        n = np.linalg.norm(q)
        if abs(n - 1) < 0.05:
            if abs(abs(q[1]) - 1) < 0.05:
                return ('same', i + 3, 'wxyz')
            if abs(abs(q[0]) - 1) < 0.05:
                return ('same', i + 3, 'xyzw')
    if len(rest) >= 3:
        e = rest[:3]
        if abs(abs(e[0]) - np.pi) < 0.05 and abs(e[1]) < 0.05 and abs(e[2]) < 0.05:
            return ('same', i + 3, 'auto3')
    # separate vector named quat / orientation / euler
    for p, w in numeric_vectors(meta, maxlen=8):
        ps = '/'.join(str(x) for x in p).lower()
        if len(w) == 3 and abs(abs(w[0]) - np.pi) < 0.05 and abs(w[1]) < 0.05 and abs(w[2]) < 0.05:
            return ('path', p, 'auto3')
        if ('quat' in ps or 'orient' in ps or 'rot' in ps) and len(w) == 4 and abs(np.linalg.norm(w) - 1) < 0.05:
            if abs(abs(w[1]) - 1) < 0.05:
                return ('path', p, 'wxyz')
            if abs(abs(w[0]) - 1) < 0.05:
                return ('path', p, 'xyzw')
    return None


def quat_to_R(q, order):
    if order == 'wxyz':
        w, x, y, z = q
    else:
        x, y, z, w = q
    n = np.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def euler_to_R(e):
    r, p, y = e
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def read_pose(meta, spec):
    """Return (pos world, R or None)."""
    v = get_path(meta, spec.path)
    v = [float(x) for x in v]
    pos = np.array(v[spec.idx:spec.idx + 3])
    pos[0] -= spec.xoff
    pos[2] -= getattr(spec, 'zoff', 0.0)
    R = None
    if spec.orient is not None:
        kind, where, order = spec.orient
        if kind == 'same':
            o = v[where:where + (3 if order in ('euler', 'auto3') else 4)]
        else:
            o = [float(x) for x in get_path(meta, where)]
        if order == 'euler':
            R = euler_to_R(o)
        elif order == 'auto3':
            R = auto3_to_R(o)
        else:
            R = quat_to_R(o, order)
    return pos, R


def rotvec_to_R(w):
    w = np.asarray(w, float)
    th = float(np.linalg.norm(w))
    if th < 1e-9:
        return np.eye(3)
    k = w / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def auto3_to_R(o):
    """3 orientation numbers: rpy euler or axis-angle. The gripper always points down in
    this task, so pick the interpretation whose tool z axis is closest to world -z."""
    Re = euler_to_R(o)
    Ra = rotvec_to_R(o)
    if Ra[2, 2] < Re[2, 2] - 1e-6:
        return Ra
    return Re


def locate_fingers(meta):
    """Find two consecutive values ~0.04 (open gripper) - optional."""
    best = None
    for path, v in numeric_vectors(meta, minlen=2):
        ps = '/'.join(str(x) for x in path).lower()
        for i in range(len(v) - 1):
            if abs(v[i] - 0.04) < 0.004 and abs(v[i + 1] - 0.04) < 0.004:
                score = (3 if ('finger' in ps or 'gripper' in ps) else 0) + (1 if 'q' in ps or 'joint' in ps else 0)
                if 'action' in ps or 'target' in ps:
                    score -= 5
                if best is None or score > best[0]:
                    best = (score, path, i)
    if best is None:
        return None
    return best[1], best[2]


def read_fingers(meta, fspec):
    v = get_path(meta, fspec[0])
    return float(v[fspec[1]]) + float(v[fspec[1] + 1])


def instruction_of(*metas):
    for meta in metas:
        for path, s in find_strings(meta or {}):
            if 'hiding' in s.lower() and 'cube' in s.lower():
                return s
    return None


def targets_of(instr):
    if not instr:
        return []
    return [c.lower() for c in re.findall(r'hiding the (\w+) cube', instr.lower())]


def png_paths(meta):
    out = []
    for path, s in find_strings(meta):
        if s.lower().endswith(('.png', '.jpg', '.jpeg')):
            out.append(s)
    return out


HOME_Q = np.array([0.0, 0.0, 0.0, -1.5708, 0.0, 1.5708, 0.7854])


def locate_joints(meta):
    best = None
    for path, v in numeric_vectors(meta, maxlen=64, minlen=7):
        ps = '/'.join(str(x) for x in path).lower()
        for i in range(len(v) - 6):
            if np.all(np.abs(np.array(v[i:i + 7]) - HOME_Q) < 0.02):
                score = (3 if ('joint' in ps or 'qpos' in ps) else 0) - (5 if ('action' in ps or 'target' in ps) else 0)
                if best is None or score > best[0]:
                    best = (score, path, i)
    if best is None:
        return None
    return best[1], best[2]


def read_joints(meta, jspec):
    v = get_path(meta, jspec[0])
    return np.array([float(x) for x in v[jspec[1]:jspec[1] + 7]])

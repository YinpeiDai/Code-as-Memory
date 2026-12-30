"""Defensive parsing of MCP replies (format not observed offline)."""
import base64
import json
import math
import os
import glob
import re
import numpy as np
import cv2

REST_POS = np.array([-0.0605, 0.0, 0.5211])


def blocks_of(reply):
    if isinstance(reply, dict):
        c = reply.get('content')
        if isinstance(c, list):
            return c
    if isinstance(reply, list):
        return reply
    return []


def meta_of(reply):
    """Merge all JSON text blocks (and structuredContent) into one list of objects."""
    metas = []
    if isinstance(reply, dict) and isinstance(reply.get('structuredContent'), (dict, list)):
        metas.append(reply['structuredContent'])
    for b in blocks_of(reply):
        if isinstance(b, dict) and b.get('type') == 'text':
            t = b.get('text', '')
            try:
                metas.append(json.loads(t))
            except Exception:
                metas.append({'_text': t})
    return metas


def _decode_bytes(raw):
    """Return numpy array from PNG/JPEG/NPY bytes, or None."""
    if raw is None:
        return None
    try:
        if raw[:6] == b'\x93NUMPY':
            import io
            return np.load(io.BytesIO(raw), allow_pickle=False)
        if raw[:2] == b'PK':
            import io
            z = np.load(io.BytesIO(raw), allow_pickle=False)
            k = list(z.keys())
            return z[k[0]] if k else None
    except Exception:
        pass
    try:
        arr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
        if arr is None:
            return None
        if arr.ndim == 3 and arr.shape[2] == 3:
            arr = arr[:, :, ::-1].copy()  # BGR->RGB
        elif arr.ndim == 3 and arr.shape[2] == 4:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2RGB)
        return arr
    except Exception:
        return None


def images_of(reply):
    """List of dicts {arr, mime, index, name} for every decodable binary block."""
    out = []
    for i, b in enumerate(blocks_of(reply)):
        if not isinstance(b, dict):
            continue
        raw = None
        name = ''
        mime = b.get('mimeType', '')
        if b.get('type') == 'image' and 'data' in b:
            try:
                raw = base64.b64decode(b['data'])
            except Exception:
                raw = None
        elif b.get('type') == 'resource' and isinstance(b.get('resource'), dict):
            r = b['resource']
            name = str(r.get('uri', ''))
            mime = r.get('mimeType', mime)
            if 'blob' in r:
                try:
                    raw = base64.b64decode(r['blob'])
                except Exception:
                    raw = None
        if raw is None:
            uri = b.get('uri') or (b.get('resource') or {}).get('uri') if isinstance(b.get('resource'), (dict, type(None))) else b.get('uri')
            if isinstance(uri, str):
                pth = uri[7:] if uri.startswith('file://') else uri
                rp = resolve_path(pth)
                if rp:
                    arr = load_file(rp)
                    if arr is not None:
                        out.append(dict(arr=arr, mime=mime, index=i, name=str(uri) + ' ' + str(b.get('name', ''))))
            continue
        arr = _decode_bytes(raw)
        if arr is None:
            continue
        nm = name
        for key in ('name', 'title', 'annotations', '_meta'):
            if key in b:
                nm += ' ' + json.dumps(b[key], default=str)[:300]
        out.append(dict(arr=arr, mime=mime, index=i, name=nm))
    return out


def walk(obj, path=()):
    """Yield (path, value) for every node."""
    yield path, obj
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from walk(v, path + (str(k),))
    elif isinstance(obj, list):
        if len(obj) <= 4096:
            for i, v in enumerate(obj):
                yield from walk(v, path + (i,))


def get_path(obj, path):
    for p in path:
        if isinstance(obj, dict):
            obj = obj[p]
        else:
            obj = obj[p]
    return obj


def numeric_list(v):
    if isinstance(v, list) and v and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
        return [float(x) for x in v]
    return None


def find_key(metas, names):
    """First value whose key (lower) is in names."""
    names = [n.lower() for n in names]
    for m in metas:
        for p, v in walk(m):
            if p and isinstance(p[-1], str) and p[-1].lower() in names:
                return v
    return None


def find_step_id(metas):
    for m in metas:
        for p, v in walk(m):
            if p and isinstance(p[-1], str) and p[-1].lower() in ('step_id', 'observation_step_id', 'stepid'):
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    return int(v)
    return None


def find_bool(metas, names):
    names = [n.lower() for n in names]
    found = None
    for m in metas:
        for p, v in walk(m):
            if p and isinstance(p[-1], str) and p[-1].lower() in names and isinstance(v, bool):
                found = bool(found) or v
    return found


def quat_to_R(q, order):
    if order == 'wxyz':
        w, x, y, z = q
    else:
        x, y, z, w = q
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-6:
        return None
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def euler_xyz_to_R(r):
    a, b, c = r
    Rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    Ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    Rz = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def axisangle_to_R(v):
    v = np.asarray(v[:3], dtype=np.float64)
    th = float(np.linalg.norm(v))
    if th < 1e-9:
        return np.eye(3)
    k = v / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * Kx + (1 - math.cos(th)) * (Kx @ Kx)


def yaw_of_R(R):
    # gripper x-axis direction in the world xy plane (R = Rz(yaw) Rx(pi) at nominal)
    return math.atan2(R[1, 0], R[0, 0])


class StateLocator:
    """Find the TCP pose inside arbitrary JSON by matching the known rest pose at start."""

    def __init__(self):
        self.pos_path = None   # (meta_index, path, offset)
        self.rot = None        # (meta_index, path, offset, kind)
        self.pos_offset = np.zeros(3)
        self.finger_path = None
        self.desc = 'none'

    def calibrate(self, metas, expected=REST_POS, tol=0.012):
        best = None
        for mi, m in enumerate(metas):
            for p, v in walk(m):
                nl = numeric_list(v)
                if nl is None or len(nl) < 3 or len(nl) > 64:
                    continue
                key = ' '.join(str(x) for x in p).lower()
                for off in range(0, len(nl) - 2):
                    vec = np.array(nl[off:off + 3])
                    d = np.linalg.norm(vec - expected)
                    score = d
                    if 'tcp' in key or 'eef' in key or 'ee' in key.split() or 'pose' in key or 'pos' in key:
                        score -= 0.002
                    if 'target' in key or 'goal' in key or 'action' in key or 'command' in key:
                        score += 0.01
                    if d < tol and (best is None or score < best[0]):
                        best = (score, mi, p, off, nl)
        if best is None:
            # robot-base frame variant: y ~ 0, z ~ 0.5211, x anywhere in [0.3, 0.8]
            for mi, m in enumerate(metas):
                for p, v in walk(m):
                    nl = numeric_list(v)
                    if nl is None or len(nl) < 3 or len(nl) > 64:
                        continue
                    key = ' '.join(str(x) for x in p).lower()
                    if not ('tcp' in key or 'eef' in key or 'pose' in key):
                        continue
                    for off in range(0, len(nl) - 2):
                        vec = np.array(nl[off:off + 3])
                        if abs(vec[1]) < 0.01 and abs(vec[2] - expected[2]) < 0.012 and 0.3 < vec[0] < 0.8:
                            best = (1.0, mi, p, off, nl)
                            self.pos_offset = np.array([expected[0] - vec[0], 0.0, 0.0])
                            break
                    if best:
                        break
                if best:
                    break
        if best is None:
            return False
        _, mi, p, off, nl = best
        self.pos_path = (mi, p, off)
        self.desc = 'pos at %s[%d]' % ('/'.join(str(x) for x in p), off)
        # orientation: look after position in same list, then sibling keys
        self.rot = None
        cand = []
        rest = nl[off + 3:]
        if len(rest) >= 4:
            cand.append((mi, p, off + 3, rest[:4]))
        if len(rest) >= 3:
            cand.append((mi, p, off + 3, rest[:3]))
        m = metas[mi]
        for p2, v in walk(m):
            nl2 = numeric_list(v)
            if nl2 is None or p2 == p:
                continue
            key = ' '.join(str(x) for x in p2).lower()
            if len(nl2) in (3, 4) and ('quat' in key or 'rot' in key or 'ori' in key or 'euler' in key or 'rpy' in key):
                cand.append((mi, p2, 0, nl2))
        self.rot_alt = None
        for (mi2, p2, o2, vals) in cand:
            key = ' '.join(str(x) for x in p2).lower()
            kinds = []
            if len(vals) >= 4 and abs(math.sqrt(sum(x * x for x in vals[:4])) - 1.0) < 0.03:
                kinds += ['wxyz', 'xyzw']
            if 'rpy' in key or 'euler' in key:
                kinds += ['euler', 'axisangle']
            else:
                # the tool documentation states axis-angle orientation
                kinds += ['axisangle', 'euler']
            ok_kinds = []
            for kind in kinds:
                R = self._R(vals, kind)
                if R is None:
                    continue
                # rest: gripper pointing down, yaw 0 -> R ~ Rx(pi)
                if R[2, 2] < -0.95 and abs(yaw_of_R(R)) < 0.05:
                    ok_kinds.append(kind)
            if ok_kinds:
                self.rot = (mi2, p2, o2, ok_kinds[0])
                self.desc += ' rot %s at %s[%d]' % (ok_kinds[0], '/'.join(str(x) for x in p2), o2)
                alt = [k for k in ok_kinds[1:] if k in ('euler', 'axisangle') and ok_kinds[0] in ('euler', 'axisangle')]
                if alt:
                    self.rot_alt = (mi2, p2, o2, alt[0])
                    self.desc += ' (alt %s)' % alt[0]
                break
        # fingers inside the same state vector (pos3 + rot3 + fingers2)
        self.finger_idx = None
        if self.rot is not None and self.rot[1] == p and self.rot[3] in ('euler', 'axisangle'):
            j = off + 6
            if len(nl) >= j + 2 and all(-0.002 <= x <= 0.05 for x in nl[j:j + 2]):
                self.finger_idx = (mi, p, j)
                self.desc += ' fingers at [%d:%d]' % (j, j + 2)
        return True

    @staticmethod
    def _R(vals, kind):
        try:
            if kind == 'euler':
                if len(vals) < 3:
                    return None
                return euler_xyz_to_R(vals[:3])
            if kind == 'axisangle':
                if len(vals) < 3:
                    return None
                return axisangle_to_R(vals[:3])
            if len(vals) < 4:
                return None
            return quat_to_R(vals[:4], kind)
        except Exception:
            return None

    def read(self, metas, kind_override=None):
        """Return (pos, yaw, R) or (None, None, None)."""
        if self.pos_path is None:
            return None, None, None
        mi, p, off = self.pos_path
        pos = None
        yaw = None
        Rm = None
        for m in ([metas[mi]] if mi < len(metas) else []) + metas:
            try:
                nl = numeric_list(get_path(m, p))
                if nl is not None and len(nl) >= off + 3:
                    pos = np.array(nl[off:off + 3]) + self.pos_offset
                    break
            except Exception:
                continue
        if self.rot is not None:
            mi2, p2, o2, kind = self.rot
            if kind_override:
                kind = kind_override
            for m in ([metas[mi2]] if mi2 < len(metas) else []) + metas:
                try:
                    nl = numeric_list(get_path(m, p2))
                    if nl is not None:
                        R = self._R(nl[o2:], kind)
                        if R is not None:
                            yaw = yaw_of_R(R)
                            Rm = R
                            break
                except Exception:
                    continue
        return pos, yaw, Rm

    def read_fingers(self, metas):
        if getattr(self, 'finger_idx', None) is None:
            return None
        mi, p, j = self.finger_idx
        for m in ([metas[mi]] if mi < len(metas) else []) + metas:
            try:
                nl = numeric_list(get_path(m, p))
                if nl is not None and len(nl) >= j + 2:
                    return float(np.mean(nl[j:j + 2]))
            except Exception:
                continue
        return None


def find_fingers(metas):
    """Return finger width estimate (single finger, metres) if found."""
    for m in metas:
        for p, v in walk(m):
            key = ' '.join(str(x) for x in p).lower()
            nl = numeric_list(v)
            if nl is None:
                if isinstance(v, (int, float)) and not isinstance(v, bool) and ('finger' in key or 'gripper_width' in key or 'gripper_pos' in key or 'gripper_qpos' in key or 'gripper_opening' in key):
                    return float(v)
                continue
            if 'finger' in key and 1 <= len(nl) <= 2 and all(-0.001 <= x <= 0.09 for x in nl):
                return float(np.mean(nl))
            if ('gripper' in key) and 1 <= len(nl) <= 2 and all(-0.001 <= x <= 0.09 for x in nl) and 'action' not in key:
                return float(np.mean(nl))
            if ('qpos' in key or 'joint' in key) and len(nl) == 9 and 'action' not in key and 'target' not in key:
                if all(-0.001 <= x <= 0.045 for x in nl[7:9]):
                    return float(np.mean(nl[7:9]))
    return None


def find_matrices(metas):
    """Collect named 3x3 and 3x4/4x4 matrices: list of (keystring, np.array)."""
    out = []
    for m in metas:
        for p, v in walk(m):
            if isinstance(v, list) and v and all(isinstance(r, list) for r in v):
                try:
                    a = np.array(v, dtype=np.float64)
                except Exception:
                    continue
                if a.shape in ((3, 3), (3, 4), (4, 4)):
                    out.append((' '.join(str(x) for x in p).lower(), a))
            nl = numeric_list(v)
            if nl is not None and len(nl) in (9, 12, 16):
                a = np.array(nl).reshape({9: (3, 3), 12: (3, 4), 16: (4, 4)}[len(nl)])
                out.append((' '.join(str(x) for x in p).lower(), a))
    return out


def find_paths(metas, exts=('.png', '.jpg', '.jpeg', '.npy', '.npz')):
    out = []
    for m in metas:
        for p, v in walk(m):
            if isinstance(v, str) and v.lower().endswith(exts) and len(v) < 500:
                out.append((' '.join(str(x) for x in p).lower(), v))
    return out


def resolve_path(s):
    cands = [s, os.path.join('/workspace', s)]
    for c in cands:
        if os.path.isfile(c):
            return c
    return None


def load_file(path):
    try:
        if path.endswith('.npy'):
            return np.load(path, allow_pickle=False)
        if path.endswith('.npz'):
            z = np.load(path, allow_pickle=False)
            k = list(z.keys())
            return z[k[0]] if k else None
        arr = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if arr is None:
            return None
        if arr.ndim == 3 and arr.shape[2] >= 3:
            arr = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_BGR2RGB)
        return arr
    except Exception:
        return None


def natural_key(s):
    return [int(t) if t.isdigit() else t for t in re.split(r'(\d+)', s)]

"""MCP reply decoding and state discovery (defensive: the exact reply layout is unknown offline)."""
import base64
import json
import re

import numpy as np
import cv2

from fk import fk, BASE

HOME_POS = np.array([-0.0605, 0.0, 0.5211])
HOME_Q = np.array([0.0, 0.0, 0.0, -np.pi / 2, 0.0, np.pi / 2, np.pi / 4])


def decode_reply(reply):
    """Return (list of parsed JSON objects from text blocks, list of raw text, list of images)."""
    metas, texts, images = [], [], []
    content = reply.get('content', []) if isinstance(reply, dict) else (reply if isinstance(reply, list) else [])
    for b in content:
        if not isinstance(b, dict):
            continue
        t = b.get('type')
        if t == 'text':
            txt = b.get('text', '')
            texts.append(txt)
            try:
                metas.append(json.loads(txt))
            except Exception:
                pass
        elif t == 'image':
            try:
                raw = base64.b64decode(b.get('data', ''))
                arr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
                if arr is not None:
                    if arr.ndim == 3 and arr.shape[2] == 3:
                        arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
                    elif arr.ndim == 3 and arr.shape[2] == 4:
                        arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2RGB)
                    images.append(arr)
            except Exception:
                pass
    sc = reply.get('structuredContent') if isinstance(reply, dict) else None
    if isinstance(sc, (dict, list)):
        metas.append(sc)
    return metas, texts, images


def flatten(obj, path=''):
    """Yield (path, value) for numeric lists (flattened) and scalars/strings."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from flatten(v, f'{path}/{k}')
    elif isinstance(obj, list):
        if obj and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in obj):
            yield path, ('vec', np.asarray(obj, float))
        elif obj and all(isinstance(x, list) for x in obj) and len(obj) <= 8:
            try:
                arr = np.asarray(obj, float)
                if arr.ndim == 2 and arr.size <= 64:
                    yield path, ('mat', arr)
            except Exception:
                pass
            for i, v in enumerate(obj):
                yield from flatten(v, f'{path}[{i}]')
        else:
            for i, v in enumerate(obj):
                yield from flatten(v, f'{path}[{i}]')
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        yield path, ('num', float(obj))
    elif isinstance(obj, str):
        yield path, ('str', obj)


def get_path(obj, path):
    """Resolve a path produced by flatten()."""
    cur = obj
    for tok in re.findall(r'/([^/\[]+)|\[(\d+)\]', path):
        key, idx = tok
        if key:
            if not isinstance(cur, dict) or key not in cur:
                return None
            cur = cur[key]
        else:
            i = int(idx)
            if not isinstance(cur, list) or i >= len(cur):
                return None
            cur = cur[i]
    return cur


BAD_KEYS = ('extrinsic', 'intrinsic', 'calib', 'camera', 'cam2', 'k_matrix', 'depth', 'action', 'limit',
            'layout', 'object', 'cube', 'target', 'button', 'goal')


def _bad(path):
    p = path.lower()
    return any(b in p for b in BAD_KEYS)


def quat_to_R(q):
    w, x, y, z = q / (np.linalg.norm(q) + 1e-12)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def euler_xyz_to_R(a, b, c):
    ca, sa, cb, sb, cc, sc = np.cos(a), np.sin(a), np.cos(b), np.sin(b), np.cos(c), np.sin(c)
    Rx = np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]])
    Ry = np.array([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]])
    Rz = np.array([[cc, -sc, 0], [sc, cc, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


R_HOME = euler_xyz_to_R(np.pi, 0, 0)


def rotvec_to_R(v):
    v = np.asarray(v, float)
    th = np.linalg.norm(v)
    if th < 1e-9:
        return np.eye(3)
    k = v / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


class StateSpec:
    """Where in the reply JSON the TCP pose / joints / gripper live (discovered at home pose)."""

    def __init__(self):
        self.pos_path = None
        self.pos_off = 0
        self.pos_frame = None  # 'world' or 'base'
        self.rot_kind = None   # 'wxyz', 'xyzw', 'euler'
        self.joint_path = None
        self.joint_off = 0
        self.grip_path = None
        self.grip_off = 0
        self.grip_n = 0

    def describe(self):
        return (f'pos={self.pos_path}@{self.pos_off}({self.pos_frame},{self.rot_kind}) '
                f'joints={self.joint_path}@{self.joint_off} grip={self.grip_path}@{self.grip_off}x{self.grip_n}')

    def ok(self):
        return self.pos_path is not None or self.joint_path is not None


def discover(metas, log=print):
    """Find the TCP pose / joints at the known home pose."""
    spec = StateSpec()
    cands_pos, cands_j = [], []
    for mi, m in enumerate(metas):
        for path, (kind, val) in flatten(m, f'#{mi}'):
            if kind != 'vec' or _bad(path):
                continue
            v = val
            n = len(v)
            for off in range(0, max(0, n - 2)):
                tri = v[off:off + 3]
                for frame, ref in (('world', HOME_POS), ('base', HOME_POS - BASE)):
                    if np.all(np.abs(tri - ref) < 0.02):
                        score = 0
                        pl = path.lower()
                        for kw in ('tcp', 'eef', 'ee_', 'end', 'pose', 'pos'):
                            if kw in pl:
                                score += 1
                        cands_pos.append((score, path, off, frame, v))
            for off in range(0, max(0, n - 6)):
                if np.all(np.abs(v[off:off + 7] - HOME_Q) < 0.05):
                    cands_j.append((path, off, v))
    if cands_pos:
        cands_pos.sort(key=lambda c: -c[0])
        score, path, off, frame, v = cands_pos[0]
        spec.pos_path, spec.pos_off, spec.pos_frame = path, off, frame
        rest = v[off + 3:]
        if len(rest) >= 4 and abs(np.linalg.norm(rest[:4]) - 1) < 0.02:
            q = rest[:4]
            if abs(abs(q[1]) - 1) < 0.05:
                spec.rot_kind = 'wxyz'
            elif abs(abs(q[0]) - 1) < 0.05:
                spec.rot_kind = 'xyzw'
        if spec.rot_kind is None and len(rest) >= 3 and abs(abs(rest[0]) - np.pi) < 0.05 \
                and abs(rest[1]) < 0.05 and abs(rest[2]) < 0.05:
            spec.rot_kind = 'euler'
    if cands_j:
        path, off, v = cands_j[0]
        spec.joint_path, spec.joint_off = path, off
        rest = v[off + 7:]
        if len(rest) >= 1 and np.all(np.abs(rest[:min(2, len(rest))] - 0.04) < 0.006):
            spec.grip_path, spec.grip_off, spec.grip_n = path, off + 7, min(2, len(rest))
    if spec.grip_path is None and spec.pos_path is not None:
        # flat 8-D state: position(3), axis-angle(3), finger positions(2)
        v = _resolve(metas, spec.pos_path)
        if isinstance(v, list) and len(v) >= spec.pos_off + 8:
            g = np.asarray(v[spec.pos_off + 6:spec.pos_off + 8], float)
            if np.all(np.abs(g - 0.04) < 0.006):
                spec.grip_path, spec.grip_off, spec.grip_n = spec.pos_path, spec.pos_off + 6, 2
    if spec.grip_path is None:
        for mi, m in enumerate(metas):
            for path, (kind, val) in flatten(m, f'#{mi}'):
                pl = path.lower()
                if ('grip' in pl or 'finger' in pl) and not _bad(path):
                    v = np.atleast_1d(val) if kind in ('vec', 'num') else None
                    if v is not None and len(v) <= 2 and np.all(np.abs(v - 0.04) < 0.006):
                        spec.grip_path, spec.grip_off, spec.grip_n = path, 0, len(v)
                        break
                    if v is not None and len(v) <= 2 and np.all(np.abs(v - 0.08) < 0.01):
                        spec.grip_path, spec.grip_off, spec.grip_n = path, 0, -len(v)  # total width
                        break
    log(f'state discovery: {spec.describe()} (pos cands {len(cands_pos)}, joint cands {len(cands_j)})')
    return spec


def _resolve(metas, path):
    mi = int(path[1:path.index('/')]) if path.startswith('#') and '/' in path else 0
    rest = path[path.index('/'):] if '/' in path else ''
    if mi >= len(metas):
        return None
    v = get_path(metas[mi], rest)
    return v


def read_state(metas, spec):
    """Return dict(pos, R, grip) or None."""
    out = {}
    if spec.pos_path is not None:
        v = _resolve(metas, spec.pos_path)
        if isinstance(v, list) and len(v) >= spec.pos_off + 3:
            v = np.asarray(v, float)
            p = v[spec.pos_off:spec.pos_off + 3].copy()
            if spec.pos_frame == 'base':
                p = p + BASE
            out['pos'] = p
            r = v[spec.pos_off + 3:]
            if spec.rot_kind == 'wxyz' and len(r) >= 4:
                out['R'] = quat_to_R(r[:4])
            elif spec.rot_kind == 'xyzw' and len(r) >= 4:
                out['R'] = quat_to_R(np.array([r[3], r[0], r[1], r[2]]))
            elif spec.rot_kind == 'euler' and len(r) >= 3:
                a = r[:3]
                if abs(a[2]) < 0.05 and abs(np.linalg.norm(a) - np.pi) < 0.08:
                    out['R'] = rotvec_to_R(a)   # it is an axis-angle vector, not Euler angles
                else:
                    out['R'] = euler_xyz_to_R(*a)
    if spec.joint_path is not None and ('pos' not in out or 'R' not in out):
        v = _resolve(metas, spec.joint_path)
        if isinstance(v, list) and len(v) >= spec.joint_off + 7:
            T = fk(np.asarray(v, float)[spec.joint_off:spec.joint_off + 7])
            out.setdefault('pos', T[:3, 3])
            out.setdefault('R', T[:3, :3])
    if spec.grip_path is not None:
        v = _resolve(metas, spec.grip_path)
        try:
            g = np.atleast_1d(np.asarray(v, float))
            if spec.grip_n > 0:
                out['grip'] = float(np.sum(g[spec.grip_off:spec.grip_off + spec.grip_n]) * (2 / spec.grip_n))
            else:
                out['grip'] = float(np.sum(g[spec.grip_off:spec.grip_off - spec.grip_n]) / (-spec.grip_n))
        except Exception:
            pass
    return out if 'pos' in out else None


def find_flag(metas, names=('episode_ended', 'done', 'terminated')):
    for mi, m in enumerate(metas):
        for path, (kind, val) in flatten(m, f'#{mi}'):
            key = path.rsplit('/', 1)[-1].lower()
            if key in names and kind == 'num':
                pass
    # booleans are not yielded by flatten (bool excluded) -> search explicitly
    res = {}

    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if isinstance(v, bool) and k.lower() in ('episode_ended', 'task_complete', 'success', 'done',
                                                         'terminated', 'truncated', 'ended'):
                    res[k.lower()] = res.get(k.lower(), False) or v
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    for m in metas:
        walk(m)
    return res


def find_strings(metas):
    out = []
    for mi, m in enumerate(metas):
        for path, (kind, val) in flatten(m, f'#{mi}'):
            if kind == 'str':
                out.append((path, val))
    return out

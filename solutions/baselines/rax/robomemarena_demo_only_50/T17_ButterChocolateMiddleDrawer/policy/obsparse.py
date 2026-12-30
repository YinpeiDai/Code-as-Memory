"""Defensive parsing of MCP robot replies whose exact layout is not documented.

The live first frame equals the demos' frame 0 (same robot start, fixed agentview camera),
so we identify the state vector and the depth/RGB images by matching known values.
"""
import base64
import io
import json
import os

import numpy as np
from scipy.spatial.transform import Rotation as Rot

try:
    from PIL import Image
except Exception:  # pragma: no cover
    Image = None


def reply_parts(reply):
    """Return (list_of_json_objects, list_of_raw_blocks)."""
    jsons, blocks = [], []
    if isinstance(reply, dict):
        if isinstance(reply.get('structuredContent'), (dict, list)):
            jsons.append(reply['structuredContent'])
        for b in reply.get('content', []) or []:
            blocks.append(b)
            if isinstance(b, dict) and b.get('type') == 'text':
                try:
                    jsons.append(json.loads(b.get('text', '')))
                except Exception:
                    pass
    return jsons, blocks


def walk(obj, path=()):
    """Yield (path, value) for every node."""
    yield path, obj
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from walk(v, path + (str(k),))
    elif isinstance(obj, list) and len(obj) <= 64 and not _is_numlist(obj):
        for i, v in enumerate(obj):
            yield from walk(v, path + (i,))
    elif isinstance(obj, list) and len(obj) > 64:
        # large arrays: only descend if items are containers (avoid image arrays)
        if obj and isinstance(obj[0], dict):
            for i, v in enumerate(obj):
                yield from walk(v, path + (i,))


def _is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _is_numlist(x):
    return isinstance(x, list) and len(x) > 0 and all(_is_num(v) for v in x)


def numlists(jsons):
    out = []
    for ji, j in enumerate(jsons):
        for p, v in walk(j, (ji,)):
            if _is_numlist(v) and 2 <= len(v) <= 32:
                out.append((p, [float(a) for a in v]))
    return out


def get_path(jsons, path):
    try:
        o = jsons[path[0]]
        for k in path[1:]:
            o = o[k]
        return o
    except Exception:
        return None


def find_flag(jsons, names):
    """True if any key in names has a truthy bool value anywhere."""
    for j in jsons:
        for p, v in walk(j):
            if p and isinstance(p[-1], str) and p[-1] in names and v is True:
                return True
    return False


def find_key(jsons, names):
    for j in jsons:
        for p, v in walk(j):
            if p and isinstance(p[-1], str) and p[-1] in names and v is not None:
                return v
    return None


POS_HINTS = ('state', 'proprio', 'eef', 'tcp', 'pos', 'robot', 'ee')
ROT_HINTS = ('axis', 'angle', 'rot', 'ori', 'quat', 'aa')
BAD_HINTS = ('action', 'target', 'command', 'delta', 'limit', 'layout', 'scale', 'K', 'intrinsic', 'extrinsic')


def _score_path(path, hints):
    s = 0
    for k in path:
        if isinstance(k, str):
            kl = k.lower()
            if any(h in kl for h in hints):
                s += 1
            if any(h.lower() in kl for h in BAD_HINTS):
                s -= 3
    return s


def rot_from(vec):
    v = np.asarray(vec, float)
    if len(v) == 3:
        return Rot.from_rotvec(v)
    if len(v) == 4:
        return Rot.from_quat(v)  # xyzw
    return None


class StateSpec:
    """How to extract (pos, rotation, fingers) from a reply."""

    def __init__(self):
        self.pos_path = None   # path to list, pos at [off:off+3]
        self.pos_off = 0
        self.rot_path = None
        self.rot_off = 0
        self.rot_kind = None   # 'rotvec' | 'xyzw' | 'wxyz'
        self.fing_path = None
        self.fing_off = 0
        self.pos_key = None    # last key name, for re-finding in different reply types

    def describe(self):
        return dict(pos_path=self.pos_path, pos_off=self.pos_off, rot_path=self.rot_path, rot_off=self.rot_off,
                    rot_kind=self.rot_kind, fing_path=self.fing_path, fing_off=self.fing_off)


def discover_state(jsons, pos0, rot0, tol=0.01, exclude=None):
    """Find the state vector by matching the known initial pose. Returns StateSpec or None."""
    lists = numlists(jsons)
    R0 = Rot.from_rotvec(rot0)
    best = None
    for p, v in lists:
        if exclude is not None and p == exclude:
            continue
        for off in range(0, len(v) - 2):
            if np.linalg.norm(np.array(v[off:off + 3]) - pos0) < tol:
                sc = _score_path(p, POS_HINTS) - off * 0.01 + (0.5 if len(v) >= 6 else 0)
                if best is None or sc > best[0]:
                    best = (sc, p, off, v)
    if best is None:
        return None
    sp = StateSpec()
    _, sp.pos_path, sp.pos_off, v = best
    sp.pos_key = sp.pos_path[-1] if sp.pos_path else None

    def rot_err(vec, kind):
        try:
            a = np.asarray(vec, float)
            if kind == 'rotvec':
                r = Rot.from_rotvec(a)
            elif kind == 'xyzw':
                r = Rot.from_quat(a)
            else:
                r = Rot.from_quat([a[1], a[2], a[3], a[0]])
            return (r * R0.inv()).magnitude()
        except Exception:
            return 9.0

    # rotation: same list right after pos?
    o = sp.pos_off + 3
    cands = []
    if len(v) >= o + 3:
        cands.append((rot_err(v[o:o + 3], 'rotvec'), sp.pos_path, o, 'rotvec'))
    if len(v) >= o + 4:
        cands.append((rot_err(v[o:o + 4], 'xyzw'), sp.pos_path, o, 'xyzw'))
        cands.append((rot_err(v[o:o + 4], 'wxyz'), sp.pos_path, o, 'wxyz'))
    for p, w in lists:
        if p == sp.pos_path:
            continue
        if len(w) == 3:
            cands.append((rot_err(w, 'rotvec') + 0.001 - 0.0001 * _score_path(p, ROT_HINTS), p, 0, 'rotvec'))
        if len(w) == 4:
            cands.append((rot_err(w, 'xyzw') + 0.001 - 0.0001 * _score_path(p, ROT_HINTS), p, 0, 'xyzw'))
            cands.append((rot_err(w, 'wxyz') + 0.001 - 0.0001 * _score_path(p, ROT_HINTS), p, 0, 'wxyz'))
    cands.sort(key=lambda c: c[0])
    if cands and cands[0][0] < 0.05:
        _, sp.rot_path, sp.rot_off, sp.rot_kind = cands[0]
    # fingers: two numbers ~ +-0.04 (or a single width)
    n = sp.pos_off + 3 + (3 if sp.rot_kind == 'rotvec' and sp.rot_path == sp.pos_path else 4 if sp.rot_path == sp.pos_path and sp.rot_kind else 0)
    if len(v) >= n + 2 and abs(abs(v[n]) - 0.04) < 0.006:
        sp.fing_path, sp.fing_off = sp.pos_path, n
    else:
        for p, w in lists:
            if len(w) == 2 and abs(abs(w[0]) - 0.04) < 0.006 and abs(abs(w[1]) - 0.04) < 0.006:
                sp.fing_path, sp.fing_off = p, 0
                break
    return sp


def extract_state(jsons, sp, prev_pos=None):
    """Return dict(pos, rot (Rotation or None), fingers or None) or None."""
    v = get_path(jsons, sp.pos_path) if sp.pos_path else None
    if not (_is_numlist(v) and len(v) >= sp.pos_off + 3):
        v = None
        # re-find by key name and proximity
        if sp.pos_key is not None and prev_pos is not None:
            for p, w in numlists(jsons):
                if p and p[-1] == sp.pos_key and len(w) >= sp.pos_off + 3:
                    if np.linalg.norm(np.array(w[sp.pos_off:sp.pos_off + 3]) - prev_pos) < 0.3:
                        v = w
                        break
        if v is None:
            return None
        path_ok = False
    else:
        path_ok = True
    pos = np.array(v[sp.pos_off:sp.pos_off + 3], float)
    rot = None
    if sp.rot_kind:
        w = get_path(jsons, sp.rot_path) if path_ok or sp.rot_path == sp.pos_path else None
        if sp.rot_path == sp.pos_path:
            w = v
        if _is_numlist(w):
            try:
                a = np.asarray(w[sp.rot_off:sp.rot_off + (3 if sp.rot_kind == 'rotvec' else 4)], float)
                if sp.rot_kind == 'rotvec':
                    rot = Rot.from_rotvec(a)
                elif sp.rot_kind == 'xyzw':
                    rot = Rot.from_quat(a)
                else:
                    rot = Rot.from_quat([a[1], a[2], a[3], a[0]])
            except Exception:
                rot = None
    fing = None
    if sp.fing_path is not None:
        w = v if sp.fing_path == sp.pos_path else get_path(jsons, sp.fing_path)
        if _is_numlist(w) and len(w) >= sp.fing_off + 2:
            fing = np.array(w[sp.fing_off:sp.fing_off + 2], float)
    return dict(pos=pos, rot=rot, fingers=fing)


# ---------------------------------------------------------------- images

def _decode_bytes(raw):
    """Try PNG/JPEG via PIL, then .npy/.npz. Returns ndarray or None."""
    if raw is None:
        return None
    try:
        if raw[:6] == b'\x93NUMPY':
            return np.load(io.BytesIO(raw), allow_pickle=False)
        if raw[:2] == b'PK':
            z = np.load(io.BytesIO(raw), allow_pickle=False)
            return z[list(z.keys())[0]]
    except Exception:
        pass
    if Image is not None:
        try:
            im = Image.open(io.BytesIO(raw))
            im.load()
            if im.mode in ('I;16', 'I;16B', 'I;16L'):
                return np.array(im, dtype=np.uint16).astype(np.float64)
            if im.mode in ('I', 'F'):
                return np.array(im).astype(np.float64)
            if im.mode == 'L':
                return np.array(im)
            if im.mode in ('RGBA', 'P', 'LA'):
                im = im.convert('RGB')
            return np.array(im)
        except Exception:
            pass
    return None


def _b64(s):
    try:
        if s.startswith('data:'):
            s = s.split(',', 1)[1]
        return base64.b64decode(s, validate=False)
    except Exception:
        return None


def collect_arrays(jsons, blocks, max_files=40):
    """Return list of (label, ndarray) candidates from blocks and JSON (b64 strings, paths, nested lists)."""
    out = []
    for i, b in enumerate(blocks):
        if not isinstance(b, dict):
            continue
        t = b.get('type')
        data = None
        if t == 'image' and isinstance(b.get('data'), str):
            data = _b64(b['data'])
        elif t == 'resource' and isinstance(b.get('resource'), dict):
            r = b['resource']
            if isinstance(r.get('blob'), str):
                data = _b64(r['blob'])
            elif isinstance(r.get('uri'), str) and r['uri'].startswith('file://'):
                try:
                    data = open(r['uri'][7:], 'rb').read()
                except Exception:
                    data = None
        if data is not None:
            arr = _decode_bytes(data)
            if arr is not None:
                out.append((('block', i, str(b.get('mimeType', ''))), arr))
    nfiles = 0
    for ji, j in enumerate(jsons):
        for p, v in walk(j, (ji,)):
            if isinstance(v, str):
                if len(v) > 2000:
                    arr = _decode_bytes(_b64(v))
                    if arr is not None:
                        out.append((('b64',) + p, arr))
                elif len(v) < 500 and v.lower().endswith(('.png', '.npy', '.npz', '.jpg')) and nfiles < max_files:
                    for cand in (v, os.path.join('/workspace', v)):
                        if os.path.isfile(cand):
                            try:
                                arr = _decode_bytes(open(cand, 'rb').read())
                                nfiles += 1
                                if arr is not None:
                                    out.append((('file',) + p + (cand,), arr))
                            except Exception:
                                pass
                            break
            elif isinstance(v, list) and len(v) >= 64 and isinstance(v[0], list) and len(v[0]) >= 64:
                try:
                    arr = np.array(v, dtype=np.float64)
                    if arr.ndim in (2, 3):
                        out.append((('list',) + p, arr))
                except Exception:
                    pass
    return out


def _resize_nn(a, shape):
    H, W = shape
    ys = (np.arange(H) * a.shape[0] / H).astype(int)
    xs = (np.arange(W) * a.shape[1] / W).astype(int)
    return a[ys][:, xs]


def match_depth(cands, ref_mm, label_hint=''):
    """Pick the candidate 2-D array that is an affine/linear map of the reference depth (mm).
    Returns (depth_m array 256x256, info) or (None, info)."""
    best = None
    ref = ref_mm.astype(np.float64)
    for lab, a in cands:
        if a.ndim == 3 and a.shape[-1] == 1:
            a = a[..., 0]
        if a.ndim == 3 and a.shape[0] == 1:
            a = a[0]
        if a.ndim != 2:
            continue
        if a.shape != ref.shape:
            if a.shape[0] < 64 or a.shape[1] < 64:
                continue
            a = _resize_nn(a, ref.shape)
        a = a.astype(np.float64)
        for flip in (False, True):
            b = a[::-1] if flip else a
            valid = np.isfinite(b) & (ref > 0) & (b != 0)
            if valid.sum() < 1000:
                continue
            x = b[valid]; y = ref[valid]
            # linear fit y = s*x + c (robust: two passes)
            try:
                A = np.stack([x, np.ones_like(x)], 1)
                coef = np.linalg.lstsq(A, y, rcond=None)[0]
                r = np.abs(A @ coef - y)
                keep = r <= np.percentile(r, 70)
                if keep.sum() > 100:
                    coef = np.linalg.lstsq(A[keep], y[keep], rcond=None)[0]
                r = np.abs(A @ coef - y)
                med = float(np.median(r))
            except Exception:
                continue
            if coef[0] <= 0:
                continue
            sc = med
            if best is None or sc < best[0]:
                best = (sc, lab, flip, coef, b)
    if best is None:
        return None, {'reason': 'no 2d candidate'}
    sc, lab, flip, coef, b = best
    info = {'label': str(lab), 'flip': flip, 'coef': [float(coef[0]), float(coef[1])], 'median_abs_mm': sc}
    if sc > 8.0:
        info['reason'] = 'poor match'
        return None, info
    depth_mm = b * coef[0] + coef[1]
    depth_mm[~np.isfinite(b) | (b == 0)] = 0
    return depth_mm / 1000.0, info


def match_rgb(cands, ref_rgb):
    best = None
    ref = ref_rgb.astype(np.float64)
    for lab, a in cands:
        if a.ndim != 3 or a.shape[-1] not in (3, 4):
            continue
        a = a[..., :3]
        if a.shape[:2] != ref.shape[:2]:
            if a.shape[0] < 64:
                continue
            a = _resize_nn(a, ref.shape[:2])
        a = a.astype(np.float64)
        if a.max() <= 1.0:
            a = a * 255.0
        for flip in (False, True):
            b = a[::-1] if flip else a
            d = float(np.median(np.abs(b - ref)))
            if best is None or d < best[0]:
                best = (d, lab, flip, b)
    if best is None:
        return None, {'reason': 'no rgb candidate'}
    d, lab, flip, b = best
    info = {'label': str(lab), 'flip': flip, 'median_abs': d}
    if d > 20:
        info['reason'] = 'poor match'
        return None, info
    return b.astype(np.int64), info

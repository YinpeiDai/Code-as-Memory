"""Defensive parsing of MCP replies (format not observed offline)."""
import base64, io, json, os, re
import numpy as np

try:
    from PIL import Image
except Exception:  # pragma: no cover
    Image = None

HERE = os.path.dirname(os.path.abspath(__file__))
try:
    FRONT_REF = None
except Exception:
    FRONT_REF = None


def reply_json(reply):
    """First parseable JSON text block of an MCP result (or {})."""
    try:
        for b in reply.get('content', []):
            if b.get('type') == 'text':
                try:
                    return json.loads(b.get('text', ''))
                except Exception:
                    continue
        if 'structuredContent' in reply:
            return reply['structuredContent']
    except Exception:
        pass
    return {}


def decode_image_bytes(raw):
    if Image is None:
        return None
    try:
        im = Image.open(io.BytesIO(raw))
        if im.mode not in ('RGB', 'RGBA', 'P', 'L'):
            return None
        if im.mode == 'L':
            return None
        arr = np.asarray(im.convert('RGB'))
        return arr
    except Exception:
        return None


def reply_images(reply):
    """List of (index, rgb array, block meta) for image blocks of a reply."""
    out = []
    try:
        for i, b in enumerate(reply.get('content', [])):
            if b.get('type') == 'image' and b.get('data'):
                try:
                    raw = base64.b64decode(b['data'])
                except Exception:
                    continue
                arr = decode_image_bytes(raw)
                if arr is not None:
                    meta = {k: v for k, v in b.items() if k != 'data'}
                    out.append((i, arr, meta))
    except Exception:
        pass
    return out


def is_front(img):
    """True if an RGB image looks like the fixed front-camera view (a canonical disc grid is found)."""
    try:
        if img is None or img.ndim != 3 or img.shape[0] != 256 or img.shape[1] != 256:
            return False
        from pattern import grid_from_rgb
        g = grid_from_rgb(img[..., :3], (0.06, 0.14))
        return g is not None and g['n_inliers'] >= 15 and g['rms'] < 0.01
    except Exception:
        return False


def walk(obj, path=()):
    """Yield (path, value) for every leaf / container in a JSON object."""
    yield path, obj
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from walk(v, path + (str(k),))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from walk(v, path + (str(i),))


def _numlist(v):
    if isinstance(v, list) and v and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
        return [float(x) for x in v]
    return None


def _plausible_xyz(p):
    return (len(p) >= 3 and all(abs(float(v)) < 2.0 for v in p[:3]) and -0.2 < p[2] < 1.2)


def find_tcp(js, status_js=None):
    """Return (xyz ndarray, source string) or (None, reason)."""
    cands = []
    for path, v in walk(js):
        nl = _numlist(v)
        if nl is None:
            continue
        key = '/'.join(path).lower()
        last = path[-1].lower() if path else ''
        score = 0
        if any(t in key for t in ('tcp', 'eef', 'ee_pos', 'ee_pose', 'end_effector', 'endeffector')):
            score += 5
        if 'pos' in last or 'pose' in last:
            score += 2
        if 'action' in key or 'target' in key or 'joint' in key or 'qpos' in key or 'vel' in key:
            score -= 6
        if 'world' in key:
            score += 1
        if len(nl) in (3, 6, 7) and _plausible_xyz(nl) and score > 0:
            cands.append((score, key, np.array(nl[:3])))
    if cands:
        cands.sort(key=lambda c: -c[0])
        return cands[0][2], 'key:' + cands[0][1]
    # layout-based flat state vector
    layouts = []
    for src in (js, status_js or {}):
        for path, v in walk(src):
            if isinstance(v, list) and v and all(isinstance(x, str) for x in v):
                layouts.append(('/'.join(path).lower(), v))
            if isinstance(v, dict) and v and all(isinstance(x, (int, list)) for x in v.values()):
                pass
    vecs = []
    for path, v in walk(js):
        nl = _numlist(v)
        if nl is not None and len(nl) >= 3:
            vecs.append(('/'.join(path).lower(), nl))
    for lkey, names in layouts:
        low = [str(n).lower() for n in names]
        for vkey, vec in vecs:
            if len(vec) != len(low):
                continue
            idx = []
            for ax in ('x', 'y', 'z'):
                hit = None
                for i, n in enumerate(low):
                    if any(t in n for t in ('tcp', 'eef', 'ee', 'pos')) and re.search(r'(^|[_\.\-\s\[])' + ax + r'($|[_\.\-\s\]])', n):
                        hit = i; break
                idx.append(hit)
            if all(i is not None for i in idx):
                p = np.array([vec[i] for i in idx])
                if _plausible_xyz(list(p)):
                    return p, 'layout:%s' % vkey
    return None, 'no tcp found'


def _mat(v):
    try:
        a = np.array(v, dtype=float)
    except Exception:
        return None
    if a.shape == (3, 4):
        return a
    if a.shape == (4, 4):
        return a[:3]
    if a.size == 12:
        return a.reshape(3, 4)
    if a.size == 16:
        return a.reshape(4, 4)[:3]
    return None


WRIST_TCP_OFFSET = np.array([0.02, 0.0465, 0.114])  # tcp in wrist-camera (OpenCV) frame


def tcp_from_wrist_calibration(js):
    """Use the wrist extrinsic (world->camera, OpenCV) to recover tcp position."""
    out = []
    for path, v in walk(js):
        key = '/'.join(path).lower()
        if 'wrist' not in key or not any(t in key for t in ('extr', 'pose', 'world', 'cam2', 'view')):
            continue
        m = _mat(v)
        if m is None:
            continue
        R, t = m[:, :3], m[:, 3]
        if abs(abs(np.linalg.det(R)) - 1) > 0.05:
            continue
        # world->camera interpretation
        p1 = R.T @ (WRIST_TCP_OFFSET - t)
        # camera->world (OpenCV axes) interpretation
        p2 = R @ WRIST_TCP_OFFSET + t
        for p in (p1, p2):
            if _plausible_xyz(list(p)) and 0.03 < p[2] < 0.2:
                out.append((key, p))
    if out:
        return out[0][1], 'wrist_calib:' + out[0][0]
    return None, 'no wrist calibration'


def collect_paths(js):
    """Strings in JSON that look like image paths or directories."""
    paths = []
    for path, v in walk(js):
        if isinstance(v, str) and len(v) < 500 and ('/' in v) and (v.lower().endswith(('.png', '.jpg', '.jpeg', '.npy', '.npz')) or 'frame' in v.lower() or 'video' in v.lower()):
            paths.append(('/'.join(path), v))
    return paths


def b64_images_in_json(js):
    imgs = []
    for path, v in walk(js):
        if isinstance(v, str) and len(v) > 200:
            s = v
            if s.startswith('data:image'):
                s = s.split(',', 1)[-1]
            if s.startswith('iVBOR') or s.startswith('/9j/'):
                try:
                    arr = decode_image_bytes(base64.b64decode(s))
                except Exception:
                    arr = None
                if arr is not None:
                    imgs.append(('/'.join(path), arr))
    return imgs


def find_pose(js):
    """(pos[3], rotvec[3]) of the end effector, or (None, None)."""
    best = None
    for path, v in walk(js):
        nl = _numlist(v)
        key = '/'.join(path).lower()
        if nl is None or len(nl) < 6:
            continue
        score = 0
        if any(t in key for t in ('state', 'proprio', 'tcp', 'eef', 'ee_pose', 'end_effector', 'robot')):
            score += 3
        if any(t in key for t in ('action', 'target', 'joint', 'qpos', 'vel', 'layout', 'extr', 'intr', 'calib', 'camera')):
            score -= 6
        if len(nl) in (6, 7, 8):
            score += 1
        if not _plausible_xyz(nl):
            continue
        rv = np.array(nl[3:6])
        if np.linalg.norm(rv) > 3.3:
            continue
        if score > 0 and (best is None or score > best[0]):
            best = (score, np.array(nl[:3]), rv, key)
    if best is not None:
        return best[1], best[2], best[3]
    # dict form
    for path, v in walk(js):
        if isinstance(v, dict):
            pos = rot = None
            for k, x in v.items():
                nl = _numlist(x); kl = str(k).lower()
                if nl is None or len(nl) != 3:
                    continue
                if 'pos' in kl or kl in ('xyz', 'p', 'translation'):
                    pos = np.array(nl)
                if any(t in kl for t in ('axis', 'rotvec', 'rot', 'orient', 'aa')):
                    rot = np.array(nl)
            if pos is not None and rot is not None and _plausible_xyz(list(pos)):
                return pos, rot, '/'.join(path)
    return None, None, 'none'


def find_int(js, names):
    for path, v in walk(js):
        if path and isinstance(v, int) and not isinstance(v, bool):
            k = path[-1].lower()
            if any(n == k for n in names):
                return v
    for path, v in walk(js):
        if path and isinstance(v, int) and not isinstance(v, bool):
            k = path[-1].lower()
            if any(n in k for n in names):
                return v
    return None


def find_bool(js, key):
    for path, v in walk(js):
        if path and path[-1] == key and isinstance(v, bool):
            return v
    return None


def parse_points(js, n):
    """World points from a pixel_to_position reply, in selection order (None where invalid)."""
    items = []
    for path, v in walk(js):
        if isinstance(v, dict):
            p = None
            for k, x in v.items():
                kl = str(k).lower()
                nl = _numlist(x)
                if nl is not None and len(nl) == 3 and any(t in kl for t in ('pos', 'world', 'xyz', 'point')):
                    p = np.array(nl); break
            if p is None and all(k in v for k in ('x', 'y', 'z')):
                try:
                    p = np.array([float(v['x']), float(v['y']), float(v['z'])])
                except Exception:
                    p = None
            if p is not None or any(str(k).lower() in ('u', 'v', 'camera') for k in v):
                items.append(p)
    if len(items) == n:
        return items
    lists = []
    for path, v in walk(js):
        nl = _numlist(v)
        if nl is not None and len(nl) == 3:
            lists.append(np.array(nl))
    if len(lists) == n:
        return lists
    return items[:n] + [None] * max(0, n - len(items))

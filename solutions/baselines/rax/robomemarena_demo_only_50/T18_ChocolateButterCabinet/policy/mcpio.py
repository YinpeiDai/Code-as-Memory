"""Defensive parsing of MCP tool replies (formats are not documented)."""
import base64
import io
import json
import re
import numpy as np

try:
    from PIL import Image
except Exception:  # pragma: no cover
    Image = None


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and np.isfinite(x)


def _numlist(v, n=None):
    if isinstance(v, (list, tuple)) and len(v) > 0 and all(_num(a) for a in v):
        return n is None or len(v) == n
    return False


def text_json(result):
    """All JSON objects found in text blocks (and structuredContent)."""
    out = []
    if not isinstance(result, dict):
        return out
    sc = result.get('structuredContent')
    if isinstance(sc, (dict, list)):
        out.append(sc)
    for b in result.get('content', []) or []:
        if isinstance(b, dict) and b.get('type') == 'text':
            t = b.get('text', '')
            try:
                out.append(json.loads(t))
            except Exception:
                # try to find a JSON object inside the text
                m = re.search(r'\{.*\}', t, re.S)
                if m:
                    try:
                        out.append(json.loads(m.group(0)))
                    except Exception:
                        pass
    return out


def walk(obj, path=()):
    """Yield (path, value) for every node."""
    yield path, obj
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from walk(v, path + (str(k),))
    elif isinstance(obj, list) and len(obj) <= 4096 and not all(_num(a) for a in obj):
        for i, v in enumerate(obj):
            yield from walk(v, path + (str(i),))


def find_key(metas, names):
    names = [n.lower() for n in names]
    for m in metas:
        for p, v in walk(m):
            if p and p[-1].lower() in names:
                if _num(v):
                    return v
                if isinstance(v, str) and v.strip().isdigit():
                    return int(v.strip())
    return None


def _plausible_pos(p):
    return p is not None and len(p) == 3 and abs(p[0]) < 1.5 and abs(p[1]) < 1.5 and 0.0 < p[2] < 2.0


EXPECTED_START = np.array([-0.058, 0.0, 0.672])


def parse_state(metas, prefer_src=None, near_start=False):
    """Return dict(pos, rotvec, fingers, src) or None.

    prefer_src: keep using the JSON path that worked before.
    near_start: on the first observation prefer the candidate closest to the known start pose.
    """
    cands = _state_candidates(metas)
    if not cands:
        return None
    if prefer_src is not None:
        for sc, c in cands:
            if c['src'] == prefer_src:
                return _complete(c, metas)
    cands.sort(key=lambda sc: -sc[0])
    best = cands[0][1]
    if near_start:
        d0 = np.linalg.norm(np.array(best['pos']) - EXPECTED_START)
        if d0 > 0.12:
            near = min(cands, key=lambda sc: np.linalg.norm(np.array(sc[1]['pos']) - EXPECTED_START))
            if np.linalg.norm(np.array(near[1]['pos']) - EXPECTED_START) < 0.06:
                best = near[1]
    return _complete(best, metas)


def _state_candidates(metas):
    out = []
    best = None
    # 1) explicit dict fields
    pos_keys = ('eef_pos', 'ee_pos', 'tcp_pos', 'eef_position', 'ee_position', 'end_effector_position',
                'position', 'pos', 'xyz', 'tcp', 'robot0_eef_pos', 'eef_xyz')
    rot_keys = ('eef_axis_angle', 'axis_angle', 'axisangle', 'rotvec', 'rotation', 'orientation',
                'eef_rot', 'ee_axis_angle', 'aa', 'eef_axisangle', 'rot')
    fin_keys = ('fingers', 'finger', 'gripper', 'gripper_qpos', 'finger_positions', 'gripper_fingers',
                'robot0_gripper_qpos', 'finger_qpos', 'gripper_pos')
    for m in metas:
        for p, v in walk(m):
            if not isinstance(v, dict):
                continue
            lower = {str(k).lower(): k for k in v}
            pos = None
            for k in pos_keys:
                if k in lower and _numlist(v[lower[k]]):
                    vals = v[lower[k]]
                    if len(vals) == 3:
                        pos = list(map(float, vals))
                    elif len(vals) in (6, 7, 8):
                        pos = list(map(float, vals[:3]))
                    if pos is not None:
                        break
            if pos is None or not _plausible_pos(pos):
                continue
            rot = None
            for k in rot_keys:
                if k in lower and _numlist(v[lower[k]], 3):
                    rot = list(map(float, v[lower[k]])); break
            fin = None
            for k in fin_keys:
                if k in lower and _numlist(v[lower[k]], 2):
                    fin = list(map(float, v[lower[k]])); break
            score = 1 + (rot is not None) + (fin is not None)
            sp = '/'.join(p).lower()
            if 'state' in sp or 'proprio' in sp or 'robot' in sp or 'eef' in sp:
                score += 1
            if any(b in sp for b in ('cam', 'calib', 'object', 'target', 'goal', 'action')):
                score -= 2
            out.append((score, dict(pos=pos, rotvec=rot, fingers=fin, src='dict:' + '/'.join(p))))
    # 2) 8-vector under a state/proprio key
    for m in metas:
        for p, v in walk(m):
            if _numlist(v, 8) and p and any(s in '/'.join(p).lower() for s in ('state', 'proprio', 'obs')):
                pos = list(map(float, v[:3]))
                if _plausible_pos(pos):
                    cand = dict(pos=pos, rotvec=list(map(float, v[3:6])), fingers=list(map(float, v[6:8])),
                                src='vec8:' + '/'.join(p))
                    out.append((3.5, cand))
    if not out:
        # 3) any 8-vector whose orientation looks like a downward gripper (|rv| ~ pi)
        for m in metas:
            for p, v in walk(m):
                if _numlist(v, 8):
                    pos = list(map(float, v[:3]))
                    if _plausible_pos(pos) and 2.0 < np.linalg.norm(v[3:6]) < 4.5:
                        out.append((0.5, dict(pos=pos, rotvec=list(map(float, v[3:6])), fingers=list(map(float, v[6:8])),
                                              src='any8:' + '/'.join(p))))
    return out


def _complete(st, metas):
    st = dict(st)
    rot_keys = ('eef_axis_angle', 'axis_angle', 'axisangle', 'rotvec', 'rotation', 'orientation',
                'eef_rot', 'ee_axis_angle', 'aa', 'eef_axisangle', 'rot')
    fin_keys = ('fingers', 'finger', 'gripper', 'gripper_qpos', 'finger_positions', 'gripper_fingers',
                'robot0_gripper_qpos', 'finger_qpos', 'gripper_pos')
    # global search for missing pieces
    for key, n, keys in (('rotvec', 3, rot_keys), ('fingers', 2, fin_keys)):
        if st.get(key) is None:
            for m in metas:
                for p, v in walk(m):
                    if p and p[-1].lower() in keys and _numlist(v, n):
                        st[key] = list(map(float, v)); break
                    if isinstance(v, dict) and p and p[-1].lower() in keys:
                        for kk, vv in v.items():
                            if _numlist(vv, n):
                                st[key] = list(map(float, vv)); break
                    if st.get(key) is not None:
                        break
                if st.get(key) is not None:
                    break
    if st.get('rotvec') is None:
        for m in metas:
            for p, v in walk(m):
                if p and 'quat' in p[-1].lower() and _numlist(v, 4):
                    rv = _quat_to_rotvec(v)
                    if rv is not None:
                        st['rotvec'] = rv
                        st['rot_src'] = 'quat:' + '/'.join(p)
                        break
            if st.get('rotvec') is not None:
                break
    return st


def _quat_to_rotvec(q):
    from geometry import matrix_to_rotvec
    q = np.asarray(q, float)
    for order in ('xyzw', 'wxyz'):
        if order == 'xyzw':
            x, y, z, w = q
        else:
            w, x, y, z = q
        n = np.sqrt(x * x + y * y + z * z + w * w)
        if n < 1e-6:
            return None
        x, y, z, w = x / n, y / n, z / n, w / n
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        if R[2, 2] < -0.8:          # gripper pointing down
            return list(matrix_to_rotvec(R))
    return None


def _decode_image(b64):
    raw = base64.b64decode(b64)
    if Image is None:
        return None
    im = Image.open(io.BytesIO(raw))
    im.load()
    return im


def images(result):
    """List of dicts: arr, mode, idx, hint (nearby text)."""
    out = []
    if not isinstance(result, dict):
        return out
    last_text = ''
    for i, b in enumerate(result.get('content', []) or []):
        if not isinstance(b, dict):
            continue
        t = b.get('type')
        if t == 'text':
            last_text = b.get('text', '')[-200:]
            continue
        data = None; hint = last_text
        if t == 'image':
            data = b.get('data')
            hint += ' ' + json.dumps(b.get('annotations', {})) + ' ' + str(b.get('mimeType', ''))
        elif t == 'resource':
            r = b.get('resource', {}) or {}
            data = r.get('blob')
            hint += ' ' + str(r.get('uri', '')) + ' ' + str(r.get('mimeType', ''))
        if data is None:
            continue
        try:
            im = _decode_image(data)
            if im is None:
                continue
            mode = im.mode
            arr = np.array(im)
            out.append(dict(arr=arr, mode=mode, idx=i, hint=hint.lower()))
        except Exception:
            try:
                raw = base64.b64decode(data)
                arr = np.load(io.BytesIO(raw), allow_pickle=False)
                out.append(dict(arr=np.asarray(arr), mode='npy', idx=i, hint=hint.lower()))
            except Exception:
                pass
    return out


def is_rgb(img):
    a = img['arr']
    return a.ndim == 3 and a.shape[2] in (3, 4) and a.dtype == np.uint8 and img['mode'] in ('RGB', 'RGBA', 'P', 'npy') and \
        float(np.abs(a[..., 0].astype(int) - a[..., 1].astype(int)).mean()) > 0.5


def is_depth(img):
    a = img['arr']
    if a.ndim == 2 and a.dtype != np.uint8:
        return True
    return img['mode'] in ('I;16', 'I;16B', 'I;16L', 'I', 'F')


def pixel_points(result, n):
    """Parse arena_pixel_to_position result -> Nx3 array (nan for missing)."""
    out = np.full((n, 3), np.nan)
    metas = text_json(result)
    for m in metas:
        lists = []
        for p, v in walk(m):
            if isinstance(v, list) and len(v) == n:
                lists.append((p, v))
        # prefer lists named points/positions/results
        lists.sort(key=lambda pv: 0 if any(s in '/'.join(pv[0]).lower() for s in ('point', 'pos', 'world', 'result')) else 1)
        for p, v in lists:
            got = 0
            for i, el in enumerate(v):
                xyz = _extract_xyz(el)
                if xyz is not None:
                    out[i] = xyz; got += 1
            if got:
                return out
    # single point fallback
    if n == 1:
        for m in metas:
            xyz = _extract_xyz(m)
            if xyz is not None:
                out[0] = xyz
                return out
    return out


def _key_rank(k):
    k = str(k).lower()
    if any(b in k for b in ('cam', 'pixel', 'uv', 'ray', 'normal', 'rgb', 'color', 'colour', 'depth')):
        return None
    if 'world' in k:
        return 0
    if any(g in k for g in ('pos', 'point', 'xyz', 'coord', 'metre', 'meter')):
        return 1
    return 2


def _extract_xyz(el):
    if _numlist(el, 3):
        return np.array(el, float)
    if isinstance(el, dict):
        if el.get('valid') is False or el.get('ok') is False:
            return None
        lower = {str(k).lower(): k for k in el}
        if all(k in lower for k in ('x', 'y', 'z')) and all(_num(el[lower[k]]) for k in ('x', 'y', 'z')):
            return np.array([el[lower['x']], el[lower['y']], el[lower['z']]], float)
        cands = []
        for k, v in el.items():
            r = _key_rank(k)
            if r is None:
                continue
            if _numlist(v, 3):
                cands.append((r, 0, np.array(v, float)))
            elif isinstance(v, dict):
                sub = _extract_xyz(v)
                if sub is not None:
                    cands.append((r, 1, sub))
        if cands:
            cands.sort(key=lambda c: (c[0], c[1]))
            return cands[0][2]
    return None


def episode_flags(metas):
    """(ended, success) if found."""
    ended = None; success = None
    for m in metas:
        for p, v in walk(m):
            if not p:
                continue
            k = p[-1].lower()
            if isinstance(v, bool):
                if k in ('episode_ended', 'terminated'):
                    ended = bool(v) if ended is None else (ended or v)
                if k in ('task_complete', 'task_success'):
                    success = bool(v) if success is None else (success or v)
    return ended, success

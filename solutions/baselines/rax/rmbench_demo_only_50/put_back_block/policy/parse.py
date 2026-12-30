"""Defensive parsing of MCP tool replies (schema not known in advance)."""
import base64
import io
import json
import zlib
import struct

import numpy as np


def reply_json(reply):
    """Merge all JSON found in a reply: structuredContent and text blocks."""
    out = []
    if not isinstance(reply, dict):
        return out
    sc = reply.get('structuredContent')
    if isinstance(sc, (dict, list)):
        out.append(sc)
    for b in reply.get('content', []) or []:
        if isinstance(b, dict) and b.get('type') == 'text':
            t = b.get('text', '')
            try:
                out.append(json.loads(t))
            except Exception:
                pass
    return out


def walk(obj, path=()):
    """Yield (path_tuple, value) for every node."""
    yield path, obj
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from walk(v, path + (str(k),))
    elif isinstance(obj, list):
        if len(obj) > 64 and all(isinstance(v, (int, float)) for v in obj[:8]):
            return  # big numeric array: do not descend
        for i, v in enumerate(obj):
            yield from walk(v, path + (str(i),))


def is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def is_numlist(v, n=None):
    return isinstance(v, list) and (n is None or len(v) == n) and len(v) > 0 and all(is_num(x) for x in v)


def find_key(objs, names, typ=None):
    """First value whose key (last path element, lowercased) is in names."""
    for o in objs:
        for p, v in walk(o):
            if p and p[-1].lower() in names and (typ is None or isinstance(v, typ)):
                return v
    return None


def find_bool(objs, names):
    for o in objs:
        for p, v in walk(o):
            if p and p[-1].lower() in names and isinstance(v, bool):
                if v:
                    return True
    return False


# ---------------------------------------------------------------- images

def _png_decode(data):
    """Tiny PNG decoder (8-bit, non-interlaced, gray/RGB/RGBA/16-bit gray)."""
    if data[:8] != b'\x89PNG\r\n\x1a\n':
        raise ValueError('not png')
    pos = 8
    idat = b''
    w = h = bd = ct = None
    while pos < len(data):
        ln = struct.unpack('>I', data[pos:pos + 4])[0]
        typ = data[pos + 4:pos + 8]
        chunk = data[pos + 8:pos + 8 + ln]
        pos += 12 + ln
        if typ == b'IHDR':
            w, h, bd, ct, _, _, il = struct.unpack('>IIBBBBB', chunk)
            if il:
                raise ValueError('interlaced')
        elif typ == b'IDAT':
            idat += chunk
        elif typ == b'IEND':
            break
    ch = {0: 1, 2: 3, 4: 2, 6: 4}[ct]
    bpp = ch * (bd // 8)
    raw = zlib.decompress(idat)
    stride = w * bpp
    out = np.zeros((h, stride), dtype=np.uint8)
    prev = np.zeros(stride, dtype=np.int32)
    i = 0
    for r in range(h):
        ft = raw[i]
        line = np.frombuffer(raw[i + 1:i + 1 + stride], dtype=np.uint8).astype(np.int32)
        i += 1 + stride
        if ft == 0:
            cur = line
        elif ft == 2:
            cur = (line + prev) & 255
        else:
            cur = np.zeros(stride, dtype=np.int32)
            for x in range(stride):
                a = cur[x - bpp] if x >= bpp else 0
                b = prev[x]
                c = prev[x - bpp] if x >= bpp else 0
                if ft == 1:
                    cur[x] = (line[x] + a) & 255
                elif ft == 3:
                    cur[x] = (line[x] + ((a + b) >> 1)) & 255
                else:
                    pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
                    pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                    cur[x] = (line[x] + pr) & 255
        out[r] = cur
        prev = cur
    if bd == 16:
        arr = out.reshape(h, w, ch, 2)
        return (arr[..., 0].astype(np.uint16) << 8 | arr[..., 1]).squeeze()
    return out.reshape(h, w, ch).squeeze()


def decode_image(b64):
    data = base64.b64decode(b64)
    try:
        from PIL import Image
        im = Image.open(io.BytesIO(data))
        im.load()
        if im.mode in ('RGBA', 'P', 'CMYK'):
            im = im.convert('RGB')
        return np.array(im)
    except ImportError:
        return _png_decode(data)


def reply_images(reply):
    """List of (index, mimeType, array) for image content blocks."""
    out = []
    if not isinstance(reply, dict):
        return out
    k = 0
    for b in reply.get('content', []) or []:
        if not isinstance(b, dict):
            continue
        data = None
        mt = ''
        if b.get('type') == 'image':
            data, mt = b.get('data'), b.get('mimeType', '')
        elif b.get('type') == 'resource' and isinstance(b.get('resource'), dict):
            r = b['resource']
            if str(r.get('mimeType', '')).startswith('image') and r.get('blob'):
                data, mt = r.get('blob'), r.get('mimeType', '')
        if data:
            try:
                out.append((k, mt, decode_image(data)))
            except Exception:
                out.append((k, mt, None))
            k += 1
    return out


# ---------------------------------------------------------------- state

EXP_INIT = {'left': np.array([-0.298, -0.314, 0.942]), 'right': np.array([0.306, -0.313, 0.941])}
BAD_TOKENS = ('action', 'limit', 'layout', 'scale', 'bound', 'low', 'high', 'min', 'max', 'intrinsic',
              'extrinsic', 'calib', 'k', 'camera')


def _plausible(st):
    for arm in ('left', 'right'):
        p = st[arm]['pos']
        if not np.all(np.isfinite(p)) or np.abs(p).max() > 3.0:
            return False
        if np.linalg.norm(st[arm]['rv']) > 3.3:
            return False
    return True


LAYOUTS = {
    'A': list(range(14)),                                        # Lp Lr Lg Rp Rr Rg
    'B': [0, 1, 2, 3, 4, 5, 12, 6, 7, 8, 9, 10, 11, 13],         # Lp Lr Rp Rr Lg Rg
    'C': [7, 8, 9, 10, 11, 12, 13, 0, 1, 2, 3, 4, 5, 6],         # right block first
    'D': [6, 7, 8, 9, 10, 11, 13, 0, 1, 2, 3, 4, 5, 12],         # Rp Rr Lp Lr Lg?..
}
LOCK = {'layout': None}


def _from14(v, layout='A'):
    v = np.asarray(v, dtype=float)[LAYOUTS[layout]]
    return {'left': {'pos': v[0:3], 'rv': v[3:6], 'grip': float(v[6])},
            'right': {'pos': v[7:10], 'rv': v[10:13], 'grip': float(v[13])}}


def _pick_layout(v):
    best = None
    for name in LAYOUTS:
        st = _from14(v, name)
        if not _plausible(st):
            continue
        sc = _score_init(st)
        if best is None or sc < best[0]:
            best = (sc, name)
    if best is None:
        return 'A'
    # only switch away from the documented order when it is clearly implausible
    if best[1] != 'A' and _plausible(_from14(v, 'A')) and _score_init(_from14(v, 'A')) < 0.1:
        return 'A'
    return best[1]


def _score_init(st):
    return sum(np.linalg.norm(st[a]['pos'] - EXP_INIT[a]) for a in ('left', 'right'))


def find_state(objs):
    """Return dict left/right -> pos, rv, grip ; or None."""
    cands = []
    for o in objs:
        for p, v in walk(o):
            low = '/'.join(p).lower()
            if is_numlist(v, 14):
                if any(t in low for t in ('action', 'limit', 'layout', 'scale', 'bound')):
                    continue
                pri = 0 if any(t in low for t in ('state', 'proprio', 'qpos', 'ee')) else 1
                if LOCK['layout'] is None:
                    LOCK['layout'] = _pick_layout(v)
                cands.append((pri, len(p), _from14(v, LOCK['layout'])))
            # two arms as [[7],[7]]
            if isinstance(v, list) and len(v) == 2 and all(is_numlist(x, 7) for x in v):
                if 'action' in low:
                    continue
                cands.append((1, len(p), _from14(list(v[0]) + list(v[1]))))
    cands = [c for c in cands if _plausible(c[2])]
    if cands:
        cands.sort(key=lambda c: (c[0], c[1]))
        return cands[0][2]
    # per-arm dict structure
    st = {}
    for arm in ('left', 'right'):
        pos = rv = grip = quat = None
        vec7 = None
        for o in objs:
            for p, v in walk(o):
                low = '/'.join(p).lower()
                if arm not in low or 'action' in low or 'camera' in low or 'wrist' in low.split('/')[-1]:
                    continue
                last = p[-1].lower() if p else ''
                if is_numlist(v, 3):
                    if pos is None and any(t in last for t in ('pos', 'xyz', 'transl', 'p')) and 'rot' not in last:
                        pos = v
                    elif rv is None and any(t in last for t in ('rot', 'axis', 'aa', 'orient', 'rv', 'angle')):
                        rv = v
                elif is_numlist(v, 4) and quat is None and any(t in last for t in ('quat', 'orient')):
                    quat = v
                elif is_numlist(v, 7) and vec7 is None:
                    vec7 = v
                elif is_num(v) and grip is None and 'grip' in last:
                    grip = float(v)
        if pos is None and vec7 is not None:
            pos, rv, grip = vec7[0:3], vec7[3:6], float(vec7[6])
        if pos is None:
            return None
        if rv is None and quat is not None:
            from geom import quat_wxyz_to_mat, mat_to_rotvec
            rv = mat_to_rotvec(quat_wxyz_to_mat(quat))
        if rv is None:
            return None
        st[arm] = {'pos': np.asarray(pos, float), 'rv': np.asarray(rv, float),
                   'grip': float(grip) if grip is not None else float('nan')}
    return st if _plausible(st) else None

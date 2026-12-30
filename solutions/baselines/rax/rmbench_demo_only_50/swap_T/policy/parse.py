"""Tolerant parsing of MCP replies: JSON metadata, images, depth, state, flags."""
import base64
import io
import json
import os
import struct
import zlib

import numpy as np

try:
    from PIL import Image
except Exception:  # pragma: no cover
    Image = None


# ----------------------------------------------------------------- JSON
def blocks(reply):
    if isinstance(reply, dict):
        c = reply.get('content')
        return c if isinstance(c, list) else []
    if isinstance(reply, list):
        return reply
    return []


def json_objs(reply):
    objs = []
    if isinstance(reply, dict):
        sc = reply.get('structuredContent')
        if isinstance(sc, (dict, list)):
            objs.append(sc)
    for b in blocks(reply):
        if isinstance(b, dict) and b.get('type') == 'text':
            t = b.get('text', '')
            try:
                j = json.loads(t)
            except Exception:
                continue
            if isinstance(j, (dict, list)):
                objs.append(j)
    return objs


def walk(o, path=()):
    yield path, o
    if isinstance(o, dict):
        for k, v in o.items():
            yield from walk(v, path + (str(k),))
    elif isinstance(o, list) and len(o) < 2000:
        if all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in o):
            return
        for i, v in enumerate(o):
            yield from walk(v, path + (str(i),))


def is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def numlist(o, n=None):
    if isinstance(o, list) and o and all(is_num(x) for x in o) and (n is None or len(o) == n):
        return [float(x) for x in o]
    return None


def find_flag(objs, names):
    """First boolean value whose key is one of names (searching every object)."""
    for o in objs:
        for p, v in walk(o):
            if p and p[-1] in names and isinstance(v, bool):
                return v
    return None


def find_int(objs, names):
    for o in objs:
        for p, v in walk(o):
            if p and p[-1] in names and is_num(v) and float(v) == int(v):
                return int(v)
    return None


def compact(o, limit=4000):
    def strip(x, depth=0):
        if isinstance(x, dict):
            return {k: strip(v, depth + 1) for k, v in list(x.items())[:60]}
        if isinstance(x, list):
            if len(x) > 20:
                return [strip(v, depth + 1) for v in x[:20]] + ['...%d' % len(x)]
            return [strip(v, depth + 1) for v in x]
        if isinstance(x, str) and len(x) > 200:
            return x[:80] + '...<%d chars>' % len(x)
        return x
    try:
        s = json.dumps(strip(o))
    except Exception as e:
        s = repr(e)
    return s[:limit]


# ----------------------------------------------------------------- images
def _png_decode_fallback(data):
    """Minimal PNG decoder (non-interlaced, 8/16-bit gray/RGB/RGBA)."""
    pos = 8
    w = h = bd = ct = None
    idat = b''
    while pos < len(data):
        ln, = struct.unpack('>I', data[pos:pos + 4])
        typ = data[pos + 4:pos + 8]
        chunk = data[pos + 8:pos + 8 + ln]
        pos += 12 + ln
        if typ == b'IHDR':
            w, h, bd, ct = struct.unpack('>IIBB', chunk[:10])
        elif typ == b'IDAT':
            idat += chunk
        elif typ == b'IEND':
            break
    ch = {0: 1, 2: 3, 4: 2, 6: 4}[ct]
    bpp = ch * bd // 8
    raw = zlib.decompress(idat)
    stride = w * bpp
    out = np.zeros((h, stride), np.uint8)
    prev = np.zeros(stride, np.int32)
    i = 0
    for r in range(h):
        ft = raw[i]
        line = np.frombuffer(raw[i + 1:i + 1 + stride], np.uint8).astype(np.int32)
        i += 1 + stride
        if ft == 0:
            cur = line
        elif ft == 2:
            cur = (line + prev) & 255
        else:
            cur = np.zeros(stride, np.int32)
            for x in range(stride):
                a = cur[x - bpp] if x >= bpp else 0
                b = prev[x]
                c = prev[x - bpp] if x >= bpp else 0
                if ft == 1:
                    p = a
                elif ft == 3:
                    p = (a + b) // 2
                else:
                    pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
                    p = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                cur[x] = (line[x] + p) & 255
        out[r] = cur
        prev = cur
    if bd == 16:
        arr = out.reshape(h, w * ch, 2)
        arr = (arr[..., 0].astype(np.uint16) << 8) | arr[..., 1]
        arr = arr.reshape(h, w, ch)
    else:
        arr = out.reshape(h, w, ch)
    if ch == 1:
        arr = arr[..., 0]
    return arr


def decode_bytes(data):
    if not isinstance(data, (bytes, bytearray)) or len(data) < 16:
        return None
    try:
        if data[:6] == b'\x93NUMPY':
            return np.load(io.BytesIO(data), allow_pickle=False)
        if data[:2] == b'PK':
            z = np.load(io.BytesIO(data), allow_pickle=False)
            keys = list(z.keys())
            return z[keys[0]] if keys else None
        if data[:8] == b'\x89PNG\r\n\x1a\n' or data[:2] == b'\xff\xd8' or data[:4] in (b'II*\x00', b'MM\x00*'):
            if Image is not None:
                im = Image.open(io.BytesIO(data))
                if im.mode in ('I;16', 'I;16B', 'I;16L'):
                    return np.array(im, dtype=np.uint16)
                if im.mode == 'P':
                    im = im.convert('RGB')
                return np.array(im)
            if data[:4] == b'\x89PNG':
                return _png_decode_fallback(data)
            return None
    except Exception:
        return None
    n = len(data)
    for (h, w) in ((240, 320),):
        if n == h * w * 2:
            return np.frombuffer(data, np.uint16).reshape(h, w)
        if n == h * w * 4:
            a = np.frombuffer(data, np.float32).reshape(h, w)
            if np.isfinite(a).all() and np.nanmax(np.abs(a)) < 1e5:
                return a
            return np.frombuffer(data, np.int32).reshape(h, w)
        if n == h * w * 3:
            return np.frombuffer(data, np.uint8).reshape(h, w, 3)
    return None


def _b64(s):
    try:
        if s.startswith('data:'):
            s = s.split(',', 1)[1]
        return base64.b64decode(s, validate=False)
    except Exception:
        return None


def _load_path(p):
    for cand in (p, os.path.join('/workspace', p)):
        try:
            if os.path.isfile(cand) and os.path.getsize(cand) < 64 * 1024 * 1024:
                with open(cand, 'rb') as fh:
                    return decode_bytes(fh.read())
        except Exception:
            pass
    return None


def collect_arrays(reply, objs=None):
    """Return list of (array, hint_string) for every image/depth-like payload."""
    out = []
    for i, b in enumerate(blocks(reply)):
        if not isinstance(b, dict):
            continue
        t = b.get('type')
        meta = {k: v for k, v in b.items() if k not in ('data', 'blob', 'text')}
        hint = 'block%d ' % i + json.dumps(meta, default=str)[:400]
        try:
            if t == 'image' and isinstance(b.get('data'), str):
                a = decode_bytes(_b64(b['data']))
                if a is not None:
                    out.append((a, hint))
            elif t in ('resource', 'resource_link'):
                r = b.get('resource') if isinstance(b.get('resource'), dict) else b
                rmeta = {k: v for k, v in r.items() if k not in ('blob', 'text')}
                hint2 = hint + ' ' + json.dumps(rmeta, default=str)[:400]
                a = None
                if isinstance(r.get('blob'), str):
                    a = decode_bytes(_b64(r['blob']))
                if a is None and isinstance(r.get('uri'), str):
                    u = r['uri']
                    if u.startswith('file://'):
                        u = u[7:]
                    a = _load_path(u)
                if a is not None:
                    out.append((a, hint2))
            elif t == 'audio':
                pass
        except Exception:
            continue
    if objs is None:
        objs = json_objs(reply)
    for o in objs:
        for p, v in walk(o):
            hint = 'json:' + '/'.join(p)
            try:
                if isinstance(v, str):
                    if len(v) > 2000:
                        a = decode_bytes(_b64(v))
                        if a is not None:
                            out.append((a, hint))
                    elif len(v) < 400 and v.lower().endswith(('.png', '.npy', '.npz', '.tif', '.tiff')):
                        a = _load_path(v)
                        if a is not None:
                            out.append((a, hint + ' path:' + v))
                elif isinstance(v, list) and len(v) in (240,) and isinstance(v[0], list) and len(v[0]) == 320:
                    a = np.array(v)
                    if a.dtype != object:
                        out.append((a, hint))
            except Exception:
                continue
    return out


# ----------------------------------------------------------------- state
ARM_KEYS = {'left': ('left', 'l_', 'arm0', 'arm_0'), 'right': ('right', 'r_', 'arm1', 'arm_1')}


def _arm_of(path):
    s = '/'.join(path).lower()
    hasl = 'left' in s
    hasr = 'right' in s
    if hasl and not hasr:
        return 'left'
    if hasr and not hasl:
        return 'right'
    return None


def state_candidates(objs):
    """Yield candidate dicts {'left': (pos, rot, g, kind), 'right': ...}.

    rot is ('rotvec', v3) or ('quat', v4)."""
    cands = []
    for o in objs:
        for p, v in walk(o):
            key = '/'.join(p).lower()
            l14 = numlist(v, 14)
            if l14 is not None:
                score = 2 if ('state' in key or 'proprio' in key) else 1
                if 'action' in key:
                    score = 0
                cands.append((score, 'flat14', {
                    'left': (l14[0:3], ('rotvec', l14[3:6]), l14[6]),
                    'right': (l14[7:10], ('rotvec', l14[10:13]), l14[13])}, key))
                # alternative layout: pos/rot left, pos/rot right, grippers at end
                cands.append((score - 0.6, 'flat14c', {
                    'left': (l14[1:4], ('rotvec', l14[4:7]), l14[0]),
                    'right': (l14[8:11], ('rotvec', l14[11:14]), l14[7])}, key))
                cands.append((score - 0.5, 'flat14b', {
                    'left': (l14[0:3], ('rotvec', l14[3:6]), l14[12]),
                    'right': (l14[6:9], ('rotvec', l14[9:12]), l14[13])}, key))
            l16 = numlist(v, 16)
            if l16 is not None and ('state' in key or 'pose' in key):
                cands.append((1, 'flat16q', {
                    'left': (l16[0:3], ('quat', l16[3:7]), l16[7]),
                    'right': (l16[8:11], ('quat', l16[11:15]), l16[15])}, key))
    # structured: collect per-arm vectors
    for o in objs:
        arms = {'left': {}, 'right': {}}
        for p, v in walk(o):
            arm = _arm_of(p)
            if arm is None:
                continue
            last = p[-1].lower() if p else ''
            key = '/'.join(p).lower()
            if 'action' in key or 'delta' in key or 'target' in key:
                continue
            v3 = numlist(v, 3)
            v4 = numlist(v, 4)
            v6 = numlist(v, 6)
            v7 = numlist(v, 7)
            if v3 is not None:
                if any(t in last for t in ('pos', 'xyz', 'trans', 'loc')):
                    arms[arm].setdefault('pos', v3)
                elif any(t in last for t in ('rot', 'axis', 'orient', 'aa', 'angle')):
                    arms[arm].setdefault('rotvec', v3)
            if v4 is not None and any(t in last for t in ('quat', 'orient', 'rot')):
                arms[arm].setdefault('quat', v4)
            if v6 is not None and 'pose' in last:
                arms[arm].setdefault('pos', v6[:3])
                arms[arm].setdefault('rotvec', v6[3:])
            if v7 is not None and 'joint' not in last and 'qpos' not in last:
                arms[arm].setdefault('pos', v7[:3])
                qn = np.linalg.norm(v7[3:7])
                if abs(qn - 1) < 0.02 and ('quat' in key or 'pose' in last):
                    arms[arm].setdefault('quat', v7[3:])
                else:
                    arms[arm].setdefault('rotvec', v7[3:6])
                    arms[arm].setdefault('g', v7[6])
            if is_num(v) and ('grip' in last or 'open' in last or 'finger' in last):
                arms[arm].setdefault('g', float(v))
            if isinstance(v, list) and len(v) == 1 and is_num(v[0]) and ('grip' in last or 'open' in last):
                arms[arm].setdefault('g', float(v[0]))
        if all('pos' in arms[a] and ('rotvec' in arms[a] or 'quat' in arms[a]) for a in arms):
            d = {}
            for a in arms:
                rot = ('rotvec', arms[a]['rotvec']) if 'rotvec' in arms[a] else ('quat', arms[a]['quat'])
                d[a] = (arms[a]['pos'], rot, arms[a].get('g', None))
            cands.append((3, 'structured', d, 'structured'))
    cands.sort(key=lambda c: -c[0])
    return cands

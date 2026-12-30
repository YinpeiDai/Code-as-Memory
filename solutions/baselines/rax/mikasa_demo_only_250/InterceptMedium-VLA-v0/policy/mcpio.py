"""Defensive parsing of MCP tool replies (format not verified live)."""
import base64, io, json, re, zlib, struct
import numpy as np

try:
    from PIL import Image as _PILImage
except Exception:  # pragma: no cover
    _PILImage = None


def _png_decode(data):
    """Minimal PNG decoder (8-bit RGB/RGBA/gray, non-interlaced) used if PIL is missing."""
    if data[:8] != b'\x89PNG\r\n\x1a\n':
        raise ValueError('not png')
    pos = 8; idat = b''; w = h = None
    while pos < len(data):
        ln = struct.unpack('>I', data[pos:pos + 4])[0]; typ = data[pos + 4:pos + 8]
        chunk = data[pos + 8:pos + 8 + ln]; pos += 12 + ln
        if typ == b'IHDR':
            w, h, bd, ct, _, _, il = struct.unpack('>IIBBBBB', chunk)
            if bd != 8 or il:
                raise ValueError('unsupported png')
            ch = {0: 1, 2: 3, 4: 2, 6: 4}[ct]
        elif typ == b'IDAT':
            idat += chunk
        elif typ == b'IEND':
            break
    raw = zlib.decompress(idat); stride = w * ch
    out = np.zeros((h, stride), np.uint8); prev = np.zeros(stride, np.int32)
    p = 0
    for y in range(h):
        ft = raw[p]; line = np.frombuffer(raw[p + 1:p + 1 + stride], np.uint8).astype(np.int32); p += 1 + stride
        if ft == 0:
            cur = line
        elif ft == 2:
            cur = (line + prev) & 255
        else:
            cur = np.zeros(stride, np.int32)
            for i in range(stride):
                a = cur[i - ch] if i >= ch else 0
                b = prev[i]; c = prev[i - ch] if i >= ch else 0
                if ft == 1:
                    pr = a
                elif ft == 3:
                    pr = (a + b) >> 1
                else:
                    pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
                    pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                cur[i] = (line[i] + pr) & 255
        out[y] = cur; prev = cur
    return out.reshape(h, w, ch)


def decode_image(b64):
    data = base64.b64decode(b64)
    if _PILImage is not None:
        im = _PILImage.open(io.BytesIO(data))
        if im.mode not in ('RGB', 'RGBA'):
            return None
        return np.asarray(im.convert('RGB'))
    arr = _png_decode(data)
    if arr.shape[2] < 3:
        return None
    return arr[..., :3]


def gray_score(im):
    """High for the front view: grey floor/robot in the top rows and wood in the lower half."""
    top = im[:50].astype(np.int16)
    g = float(((top.max(-1) - top.min(-1)) < 30).mean())
    low = im[128:].astype(np.int16)
    wood = float(((low[..., 0] - low[..., 2]) > 60).mean() if low.size else 0.0)
    return g if wood > 0.3 else g * 0.5


def parse_reply(reply):
    """Return dict(meta=<json or {}>, texts=[...], images=[(label, rgb)], front=rgb|None, wrist=rgb|None)."""
    out = dict(meta={}, texts=[], images=[], front=None, wrist=None)
    content = reply.get('content', []) if isinstance(reply, dict) else []
    last_label = None
    metas = []
    for blk in content:
        if not isinstance(blk, dict):
            continue
        t = blk.get('type')
        if t == 'text':
            txt = blk.get('text', '')
            out['texts'].append(txt)
            try:
                metas.append(json.loads(txt))
            except Exception:
                low = txt.lower()
                if len(txt) < 300:
                    if 'wrist' in low or 'hand' in low:
                        last_label = 'wrist'
                    elif 'front' in low or 'base' in low:
                        last_label = 'front'
            continue
        b64 = None; mime = ''
        if t == 'image':
            b64 = blk.get('data'); mime = blk.get('mimeType', '')
        elif t == 'resource' and isinstance(blk.get('resource'), dict):
            r = blk['resource']; b64 = r.get('blob'); mime = r.get('mimeType', '')
            uri = str(r.get('uri', '')).lower()
            if 'depth' in uri:
                continue
            if 'wrist' in uri or 'hand' in uri:
                last_label = 'wrist'
            elif 'front' in uri:
                last_label = 'front'
        if not b64 or (mime and 'image' not in mime):
            continue
        try:
            rgb = decode_image(b64)
        except Exception:
            rgb = None
        if rgb is None or rgb.ndim != 3:
            last_label = None
            continue
        out['images'].append((last_label, rgb))
        last_label = None
    if metas:
        m = metas[0] if isinstance(metas[0], dict) else {'value': metas[0]}
        if len(metas) > 1:
            m = dict(m); m['_extra'] = metas[1:]
        out['meta'] = m
    if not out['images']:
        # fallback: image files referenced by path in the JSON metadata
        for p, v in walk(out['meta']):
            if isinstance(v, str) and v.lower().endswith(('.png', '.jpg', '.jpeg')) and 'depth' not in v.lower():
                lab = 'wrist' if ('wrist' in v.lower() or 'hand' in v.lower()) else ('front' if 'front' in v.lower() or 'base' in v.lower() else None)
                for root in ('', '/workspace/'):
                    try:
                        path = v if v.startswith('/') else root + v
                        if _PILImage is not None:
                            rgb = np.asarray(_PILImage.open(path).convert('RGB'))
                        else:
                            rgb = _png_decode(open(path, 'rb').read())[..., :3]
                        out['images'].append((lab, rgb))
                        break
                    except Exception:
                        continue
    # camera assignment: explicit labels, else gray-floor heuristic, else order
    for lab, rgb in out['images']:
        if lab == 'front' and out['front'] is None:
            out['front'] = rgb
        elif lab == 'wrist' and out['wrist'] is None:
            out['wrist'] = rgb
    if out['front'] is None:
        cands = [(gray_score(rgb), i) for i, (lab, rgb) in enumerate(out['images']) if lab is None and rgb.shape[:2] == (256, 256)]
        cands.sort(reverse=True)
        if cands and cands[0][0] > 0.8:
            out['front'] = out['images'][cands[0][1]][1]
        elif out['images']:
            out['front'] = out['images'][0][1]
    return out


def walk(o, path=()):
    if isinstance(o, dict):
        for k, v in o.items():
            yield path + (str(k),), v
            yield from walk(v, path + (str(k),))
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield path + (str(i),), v
            yield from walk(v, path + (str(i),))


def _numlist(v, n):
    return isinstance(v, list) and len(v) == n and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v)


def find_key(meta, names):
    for p, v in walk(meta):
        if p and p[-1].lower() in names:
            return v
    return None


def find_bool(meta, names):
    for p, v in walk(meta):
        if p and p[-1].lower() in names and isinstance(v, bool):
            if v:
                return True
    return False


def parse_state(meta):
    """Return (pos[3], rotvec[3], fingers[2]) or None."""
    # 1) any 8-number list under a key containing state/proprio
    for p, v in walk(meta):
        if p and any(s in p[-1].lower() for s in ('state', 'proprio')) and _numlist(v, 8):
            v = [float(x) for x in v]
            return np.array(v[:3]), np.array(v[3:6]), np.array(v[6:8])
    # 2) dict with named entries
    pos = rot = fing = None
    for p, v in walk(meta):
        k = p[-1].lower() if p else ''
        ctx = '/'.join(p).lower()
        if 'camera' in ctx or 'extrinsic' in ctx or 'calib' in ctx:
            continue
        if pos is None and _numlist(v, 3) and any(s in k for s in ('pos', 'xyz', 'tcp', 'ee')) and 'rot' not in k and 'orient' not in k:
            pos = np.array(v, float)
        elif rot is None and _numlist(v, 3) and any(s in k for s in ('axis', 'rot', 'orient', 'aa')):
            rot = np.array(v, float)
        elif fing is None and _numlist(v, 2) and any(s in k for s in ('finger', 'grip')):
            fing = np.array(v, float)
    if pos is not None:
        return pos, (rot if rot is not None else np.zeros(3)), (fing if fing is not None else np.zeros(2))
    # 3) any 8-number list at all
    for p, v in walk(meta):
        ctx = '/'.join(p).lower()
        if _numlist(v, 8) and 'action' not in ctx and 'layout' not in ctx:
            v = [float(x) for x in v]
            return np.array(v[:3]), np.array(v[3:6]), np.array(v[6:8])
    return None


def parse_step_id(meta):
    v = find_key(meta, {'step_id', 'observation_step_id', 'stepid'})
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return int(v)
    return None


def parse_ended(meta):
    return find_bool(meta, {'episode_ended', 'ended', 'done', 'terminated', 'truncated'})


def parse_success(meta):
    return find_bool(meta, {'task_complete', 'success', 'is_success'})


def parse_points(meta):
    """World points from pixel_to_position reply, in order."""
    pts = []
    for p, v in walk(meta):
        k = p[-1].lower() if p else ''
        if _numlist(v, 3) and any(s in k for s in ('world', 'pos', 'point', 'xyz')) and 'camera' not in k:
            pts.append(np.array(v, float))
    if not pts:
        for p, v in walk(meta):
            if _numlist(v, 3):
                pts.append(np.array(v, float))
    return pts


def find_calibration(meta, cam='front'):
    """Look for K (3x3) and world->cam extrinsic (3x4) for camera `cam`."""
    K = E = None
    for p, v in walk(meta):
        ctx = '/'.join(p).lower()
        if cam not in ctx:
            continue
        try:
            a = np.array(v, float)
        except Exception:
            continue
        if a.shape == (3, 3) and K is None and ('k' == p[-1].lower() or 'intrin' in ctx):
            K = a
        elif a.shape in ((3, 4), (4, 4)) and E is None and 'extrin' in ctx and 'cam2world' not in ctx and 'camera_to_world' not in ctx:
            E = a[:3]
    return K, E

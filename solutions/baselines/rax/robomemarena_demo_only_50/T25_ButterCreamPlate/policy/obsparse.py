"""Defensive parsing of MCP tool replies (text JSON + image blocks)."""
import base64, json, struct, zlib
import numpy as np

try:
    import cv2  # optional
except Exception:  # pragma: no cover
    cv2 = None
try:
    from PIL import Image  # optional
    import io
except Exception:  # pragma: no cover
    Image = None


# ---------------------------------------------------------------- PNG decode
def _png_pure(data):
    """Minimal PNG decoder (8/16-bit gray, gray+alpha, RGB, RGBA; non-interlaced)."""
    if data[:8] != b'\x89PNG\r\n\x1a\n':
        raise ValueError('not png')
    pos = 8; idat = []; w = h = bd = ct = None
    while pos < len(data):
        ln = struct.unpack('>I', data[pos:pos + 4])[0]; typ = data[pos + 4:pos + 8]
        body = data[pos + 8:pos + 8 + ln]; pos += 12 + ln
        if typ == b'IHDR':
            w, h, bd, ct, _, _, il = struct.unpack('>IIBBBBB', body)
            if il:
                raise ValueError('interlaced')
        elif typ == b'IDAT':
            idat.append(body)
        elif typ == b'IEND':
            break
    ch = {0: 1, 2: 3, 4: 2, 6: 4}[ct]
    bpp = ch * bd // 8
    raw = zlib.decompress(b''.join(idat))
    stride = w * bpp
    out = np.zeros((h, stride), np.uint8)
    prev = np.zeros(stride, np.int32)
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
                a = cur[i - bpp] if i >= bpp else 0
                b = prev[i]; c = prev[i - bpp] if i >= bpp else 0
                if ft == 1:
                    pr = a
                elif ft == 3:
                    pr = (a + b) >> 1
                else:
                    pa = abs(b - c); pb = abs(a - c); pc = abs(a + b - 2 * c)
                    pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                cur[i] = (line[i] + pr) & 255
        out[y] = cur; prev = cur
    if bd == 16:
        arr = out.view('>u2').reshape(h, w, ch).astype(np.uint16)
    else:
        arr = out.reshape(h, w, ch)
    return arr[..., 0] if ch == 1 else arr


def decode_image(b64, mime=''):
    data = base64.b64decode(b64)
    if 'npy' in (mime or '') or data[:6] == b'\x93NUMPY':
        import io as _io
        return np.load(_io.BytesIO(data), allow_pickle=False)
    if cv2 is not None:
        arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
        if arr is not None:
            if arr.ndim == 3 and arr.shape[2] == 3:
                arr = arr[..., ::-1].copy()
            elif arr.ndim == 3 and arr.shape[2] == 4:
                arr = arr[..., [2, 1, 0, 3]].copy()
            return arr
    if Image is not None:
        try:
            im = Image.open(io.BytesIO(data))
            return np.array(im)
        except Exception:
            pass
    return _png_pure(data)


# ---------------------------------------------------------------- JSON helpers
def _walk(obj, path=()):
    yield path, obj
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _walk(v, path + (str(k),))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _walk(v, path + (str(i),))


def _is_numlist(v, n=None):
    return (isinstance(v, list) and len(v) > 0 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v)
            and (n is None or len(v) == n))


class Obs:
    def __init__(self):
        self.meta = {}
        self.texts = []
        self.rgb = {}
        self.depth = {}
        self.images = []   # (label, array)
        self.state = None
        self.step_id = None
        self.ended = False
        self.task_complete = False
        self.raw_keys = []


def _find_state(meta):
    """Return 8-vector [pos3, axisangle3, fingers2] or None."""
    best = None
    for path, v in _walk(meta):
        key = '/'.join(path).lower()
        if _is_numlist(v, 8) and any(s in key for s in ('state', 'proprio', 'robot')):
            if 'action' in key:
                continue
            return [float(x) for x in v]
        if _is_numlist(v, 8) and best is None and 'action' not in key and 'layout' not in key:
            vv = [float(x) for x in v]
            if all(abs(x) < 2.0 for x in vv[:3]) and abs(vv[6]) < 0.06 and abs(vv[7]) < 0.06:
                best = vv
    if best is not None:
        return best
    # dict form (skip camera / calibration sub-trees)
    bad = ('camera', 'calib', 'extrinsic', 'intrinsic', 'agentview', 'wrist', 'action', 'target', 'object', 'layout')
    pos = aa = fing = None
    for path, v in _walk(meta):
        if not path:
            continue
        full = '/'.join(path).lower()
        if any(b in full for b in bad):
            continue
        k = path[-1].lower()
        if _is_numlist(v, 3):
            if pos is None and ('pos' in k or k in ('xyz', 'eef', 'tcp')) and 'quat' not in k:
                pos = v
            elif aa is None and ('axis' in k or 'ori' in k or 'rot' in k or k == 'aa'):
                aa = v
        if _is_numlist(v, 2) and fing is None and ('finger' in k or 'grip' in k):
            fing = v
        if _is_numlist(v, 6) and pos is None and ('pose' in k or 'tcp' in k or 'eef' in k):
            pos, aa = v[:3], v[3:]
    if pos is not None and aa is not None:
        if fing is None:
            fing = [0.0, 0.0]   # unknown -> grip checks disabled by caller
        return [float(x) for x in list(pos) + list(aa) + list(fing)]
    return None


def _find_step_id(meta):
    for path, v in _walk(meta):
        if path and path[-1].lower() in ('step_id', 'observation_step_id', 'obs_step_id') and isinstance(v, int):
            return v
    for path, v in _walk(meta):
        if path and 'step_id' in path[-1].lower() and isinstance(v, int) and not isinstance(v, bool):
            return v
    for path, v in _walk(meta):
        if path and path[-1].lower() in ('step', 'obs_id', 'observation_id', 'id') and isinstance(v, int) and not isinstance(v, bool):
            return v
    return None


def _find_flag(meta, names):
    for path, v in _walk(meta):
        if path and path[-1].lower() in names and isinstance(v, bool):
            if v:
                return True
    return False


def parse_reply(reply, ref_agent=None):
    """reply: MCP result dict with 'content' blocks."""
    o = Obs()
    content = reply.get('content', []) if isinstance(reply, dict) else []
    for blk in content:
        t = blk.get('type')
        if t == 'text':
            txt = blk.get('text', '')
            o.texts.append(txt)
            try:
                j = json.loads(txt)
                if isinstance(j, dict):
                    if not o.meta:
                        o.meta = j
                    else:
                        o.meta.setdefault('_extra', []).append(j)
            except Exception:
                pass
        elif t == 'image':
            try:
                arr = decode_image(blk.get('data', ''), blk.get('mimeType', ''))
                o.images.append((json.dumps({k: v for k, v in blk.items() if k != 'data'})[:300], arr))
            except Exception:
                pass
        elif t == 'resource':
            res = blk.get('resource', {})
            if 'blob' in res:
                try:
                    arr = decode_image(res['blob'], res.get('mimeType', ''))
                    o.images.append((str(res.get('uri', '')) + ' ' + str(res.get('mimeType', '')), arr))
                except Exception:
                    pass
    sc = reply.get('structuredContent') if isinstance(reply, dict) else None
    if isinstance(sc, dict) and not o.meta:
        o.meta = sc
    o.state = _find_state(o.meta)
    o.step_id = _find_step_id(o.meta)
    o.ended = _find_flag(o.meta, ('episode_ended', 'ended', 'done', 'terminated'))
    o.task_complete = _find_flag(o.meta, ('task_complete', 'success'))
    _assign_cameras(o, ref_agent)
    return o


def _assign_cameras(o, ref_agent):
    rgbs = []; deps = []
    for label, arr in o.images:
        lab = label.lower()
        if arr.ndim == 3 and arr.shape[2] in (3, 4) and arr.dtype == np.uint8:
            rgbs.append((lab, arr[..., :3]))
        elif arr.ndim == 2 or (arr.ndim == 3 and arr.shape[2] == 1):
            deps.append((lab, arr.reshape(arr.shape[0], arr.shape[1])))
    # label-based assignment
    for lab, arr in rgbs:
        if 'agent' in lab and 'depth' not in lab:
            o.rgb.setdefault('agentview', arr)
        elif 'wrist' in lab and 'depth' not in lab:
            o.rgb.setdefault('wrist', arr)
    if ('agentview' not in o.rgb) and rgbs:
        if ref_agent is not None and len(rgbs) >= 1:
            def score(a):
                if a.shape[:2] != ref_agent.shape[:2]:
                    return 1e9
                return float(np.mean(np.abs(a[:100].astype(np.float32) - ref_agent[:100].astype(np.float32))))
            sc = [score(a) for _, a in rgbs]
            i = int(np.argmin(sc))
            o.rgb['agentview'] = rgbs[i][1]
            rest = [a for j, (_, a) in enumerate(rgbs) if j != i]
            if rest:
                o.rgb.setdefault('wrist', rest[0])
        else:
            o.rgb['agentview'] = rgbs[0][1]
            if len(rgbs) > 1:
                o.rgb.setdefault('wrist', rgbs[1][1])
    for lab, arr in deps:
        if 'agent' in lab:
            o.depth.setdefault('agentview', arr)
        elif 'wrist' in lab:
            o.depth.setdefault('wrist', arr)
    if deps and 'agentview' not in o.depth:
        o.depth['agentview'] = deps[0][1]


def parse_points(reply):
    """Parse arena_pixel_to_position reply -> list of xyz or None per selection."""
    meta = None
    for blk in reply.get('content', []):
        if blk.get('type') == 'text':
            try:
                meta = json.loads(blk['text']); break
            except Exception:
                pass
    if meta is None:
        meta = reply.get('structuredContent')
    if meta is None:
        return None
    # find a list of entries each with xyz
    cands = []
    for path, v in _walk(meta):
        if isinstance(v, list) and v and all(isinstance(e, dict) for e in v):
            cands.append(v)
    for lst in cands:
        pts = []
        ok = False
        for e in lst:
            p = None
            for k in ('position', 'world', 'xyz', 'point', 'world_position', 'position_m', 'world_xyz'):
                if k in e and _is_numlist(e[k], 3):
                    p = [float(x) for x in e[k]]; break
            if p is None:
                for kk, vv in e.items():
                    if _is_numlist(vv, 3) and 'pixel' not in kk.lower() and 'uv' not in kk.lower() and 'camera' not in kk.lower():
                        p = [float(x) for x in vv]; break
            if p is None and all(k in e for k in ('x', 'y', 'z')):
                try:
                    p = [float(e['x']), float(e['y']), float(e['z'])]
                except Exception:
                    p = None
            if p is not None and not all(np.isfinite(p)):
                p = None
            pts.append(p)
            ok = ok or p is not None
        if ok:
            return pts
    # list of 3-lists
    for path, v in _walk(meta):
        if isinstance(v, list) and v and all(_is_numlist(e, 3) or e is None for e in v):
            return [None if e is None else [float(x) for x in e] for e in v]
    return None

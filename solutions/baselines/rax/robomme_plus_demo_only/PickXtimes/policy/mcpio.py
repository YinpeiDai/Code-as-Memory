"""Defensive parsing of MCP replies (formats are not known in advance)."""
import base64
import io
import json
import re
import struct
import zlib

import numpy as np

try:
    from PIL import Image  # noqa
except Exception:  # pragma: no cover
    Image = None


# ---------------------------------------------------------------- content blocks
def text_blocks(reply):
    out = []
    if isinstance(reply, dict):
        for b in reply.get('content', []) or []:
            if isinstance(b, dict) and b.get('type') == 'text':
                out.append(b.get('text', ''))
        sc = reply.get('structuredContent')
        if sc is not None:
            out.append(sc)
    return out


def json_meta(reply):
    """Merge every JSON object found in the text blocks (first wins on clashes)."""
    metas = []
    for t in text_blocks(reply):
        if isinstance(t, (dict, list)):
            metas.append(t)
            continue
        try:
            metas.append(json.loads(t))
        except Exception:
            m = re.search(r'\{.*\}', t, re.S)
            if m:
                try:
                    metas.append(json.loads(m.group(0)))
                except Exception:
                    pass
    if not metas:
        return {}
    if len(metas) == 1:
        return metas[0]
    return {'_all': metas, **{k: v for m in reversed(metas) if isinstance(m, dict) for k, v in m.items()}}


def _png_decode(data):
    """Minimal PNG decoder fallback (8/16-bit, non-interlaced)."""
    assert data[:8] == b'\x89PNG\r\n\x1a\n'
    pos, idat, hdr = 8, b'', None
    while pos < len(data):
        ln, = struct.unpack('>I', data[pos:pos + 4]); typ = data[pos + 4:pos + 8]
        chunk = data[pos + 8:pos + 8 + ln]; pos += 12 + ln
        if typ == b'IHDR':
            hdr = struct.unpack('>IIBBBBB', chunk)
        elif typ == b'IDAT':
            idat += chunk
        elif typ == b'IEND':
            break
    w, h, bd, ct, _, _, il = hdr
    ch = {0: 1, 2: 3, 4: 2, 6: 4}[ct]
    bpp = ch * bd // 8
    raw = zlib.decompress(idat)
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
                    cur[i] = (line[i] + a) & 255
                elif ft == 3:
                    cur[i] = (line[i] + ((a + b) >> 1)) & 255
                else:
                    pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
                    pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                    cur[i] = (line[i] + pr) & 255
        out[y] = cur; prev = cur
    if bd == 16:
        arr = out.view('>u2').reshape(h, w, ch).astype(np.int32)
    else:
        arr = out.reshape(h, w, ch)
    return arr[..., 0] if ch == 1 else arr


def decode_image(b64):
    data = base64.b64decode(b64)
    if Image is not None:
        try:
            im = Image.open(io.BytesIO(data))
            im.load()
            if im.mode in ('RGB', 'RGBA', 'P', 'L', 'LA'):
                if im.mode in ('P', 'LA', 'RGBA'):
                    im = im.convert('RGB')
            arr = np.asarray(im)
            return arr
        except Exception:
            pass
    return _png_decode(data)


def image_blocks(reply, with_labels=False):
    """Decoded image blocks in order; with_labels adds the nearest preceding short text label."""
    out = []
    if isinstance(reply, dict):
        label = ''
        for b in reply.get('content', []) or []:
            if not isinstance(b, dict):
                continue
            if b.get('type') == 'text':
                t = b.get('text', '') or ''
                label = t if len(t) < 200 else ''
                continue
            if b.get('type') == 'image' and b.get('data'):
                extra = ' '.join(str(b.get(k, '')) for k in ('name', 'title', 'camera', 'annotations', 'uri'))
                try:
                    arr = decode_image(b['data'])
                except Exception:
                    arr = None
                out.append(((label + ' ' + extra).lower(), arr) if with_labels else arr)
                label = ''
    return out


# ---------------------------------------------------------------- json walking
def walk(obj, path=()):
    yield path, obj
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from walk(v, path + (str(k),))
    elif isinstance(obj, list) and obj and not all(isinstance(x, (int, float)) for x in obj):
        for i, v in enumerate(obj):
            yield from walk(v, path + (str(i),))


def numlist(v):
    if isinstance(v, list) and v and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
        return [float(x) for x in v]
    return None


def nested_num(v):
    try:
        a = np.array(v, dtype=float)
        if a.dtype == float and a.size > 0:
            return a
    except Exception:
        pass
    return None


def find_key(meta, pattern):
    rx = re.compile(pattern, re.I)
    for path, v in walk(meta):
        if path and rx.search(path[-1]):
            yield path, v


def find_instruction(meta):
    for path, v in walk(meta):
        if isinstance(v, str) and re.search(r'pick up the \w+ cube', v, re.I):
            return v
    for path, v in find_key(meta, r'instruction|goal|task_description|language'):
        if isinstance(v, str) and len(v) > 10:
            return v
    return None


def find_step_id(meta):
    for path, v in find_key(meta, r'^(observation_)?step_id$|^obs_step_id$'):
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return int(v)
    for path, v in find_key(meta, r'step_id|step_index|^step$|observation_id|obs_id|^sid$|frame_id|^id$'):
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return int(v)
    return None


def episode_ended(meta):
    for path, v in find_key(meta, r'^(episode_ended|done|terminated|truncated|task_complete|success)$'):
        if v is True:
            return True
    return False


def task_complete(meta):
    for path, v in find_key(meta, r'^(task_complete|success)$'):
        if v is True:
            return True
    return False

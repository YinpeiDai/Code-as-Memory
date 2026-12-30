"""Defensive parsing of MCP replies (layout of the live replies was never observed offline)."""
import base64
import io
import json
import re

import numpy as np
from PIL import Image

ORD = {'first': 1, 'second': 2, 'third': 3, 'fourth': 4, 'fifth': 5, 'sixth': 6,
       '1st': 1, '2nd': 2, '3rd': 3, '4th': 4, '5th': 5}


def blocks(reply):
    if isinstance(reply, dict):
        return reply.get('content', []) or []
    if isinstance(reply, list):
        return reply
    return []


def texts(reply):
    out = []
    for b in blocks(reply):
        if isinstance(b, dict) and b.get('type') == 'text':
            t = b.get('text', '')
            try:
                out.append(json.loads(t))
            except Exception:
                out.append(t)
    if isinstance(reply, dict) and 'structuredContent' in reply:
        out.insert(0, reply['structuredContent'])
    return out


def walk(obj, path=()):
    """Yield (path, key, value) over nested dict/list."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield path, k, v
            yield from walk(v, path + (str(k),))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from walk(v, path + (str(i),))


def decode_image(b):
    data = b.get('data')
    if not data:
        return None
    try:
        im = Image.open(io.BytesIO(base64.b64decode(data)))
        return im
    except Exception:
        return None


def rgb_images(reply):
    """List of (index, HxWx3 uint8) for RGB image blocks."""
    out = []
    for i, b in enumerate(blocks(reply)):
        if isinstance(b, dict) and b.get('type') == 'image':
            im = decode_image(b)
            if im is None:
                continue
            if im.mode in ('RGB', 'RGBA', 'P'):
                a = np.asarray(im.convert('RGB'))
                if a.ndim == 3:
                    out.append((i, a))
    return out


def _isnums(v, n=None):
    return (isinstance(v, (list, tuple)) and len(v) > 0 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v)
            and (n is None or len(v) == n))


def find_instruction(reply_or_objs):
    objs = reply_or_objs if isinstance(reply_or_objs, list) and reply_or_objs and not isinstance(reply_or_objs[0], dict) else None
    cands = []
    for o in (texts(reply_or_objs) if objs is None else objs):
        if isinstance(o, str):
            cands.append(('', o))
        for p, k, v in walk(o):
            if isinstance(v, str):
                cands.append((str(k), v))
    best = None
    for k, v in cands:
        if 'cube' in v.lower() and 'target' in v.lower():
            if best is None or 'instruction' in k.lower() or 'goal' in k.lower():
                best = v
    return best


def parse_instruction(s):
    s = (s or '').lower()
    color = None
    m = re.search(r'place the (\w+) cube', s)
    if m and m.group(1) in ('red', 'green', 'blue'):
        color = m.group(1)
    else:
        for c in ('red', 'green', 'blue'):
            if c in s:
                color = c
                break
    k = None
    m = re.search(r'on the (\w+) target', s)
    if m and m.group(1) in ORD:
        k = ORD[m.group(1)]
    else:
        for w, n in ORD.items():
            if re.search(r'\b' + w + r'\b', s):
                k = n
                break
    return color, k


def find_state(reply):
    """Return dict(pos=3, rotvec=3, fingers=2) or None."""
    objs = texts(reply)
    for o in objs:
        # 1) explicit 8-vector under a state-like key
        for p, k, v in walk(o):
            kl = str(k).lower()
            if _isnums(v, 8) and any(s in kl for s in ('state', 'proprio', 'robot', 'obs')):
                return dict(pos=np.array(v[:3], float), rotvec=np.array(v[3:6], float), fingers=np.array(v[6:8], float), raw=v)
        # 2) dict with position / orientation / gripper parts
        for p, k, v in walk(o):
            if isinstance(v, dict):
                pos = rot = fing = None
                for kk, vv in v.items():
                    kl = str(kk).lower()
                    if _isnums(vv, 3) and pos is None and ('pos' in kl or 'xyz' in kl or kl in ('ee', 'eef', 'tcp')):
                        pos = vv
                    elif _isnums(vv, 3) and rot is None and ('rot' in kl or 'orient' in kl or 'axis' in kl or 'angle' in kl):
                        rot = vv
                    elif _isnums(vv, 2) and fing is None and ('finger' in kl or 'grip' in kl):
                        fing = vv
                if pos is not None and rot is not None:
                    return dict(pos=np.array(pos, float), rotvec=np.array(rot, float),
                                fingers=np.array(fing if fing is not None else [np.nan, np.nan], float), raw=v)
        # 3) any 8-vector anywhere
        for p, k, v in walk(o):
            if _isnums(v, 8):
                kl = str(k).lower()
                if 'action' in kl:
                    continue
                return dict(pos=np.array(v[:3], float), rotvec=np.array(v[3:6], float), fingers=np.array(v[6:8], float), raw=v)
    return None


def find_bool(reply, names=('episode_ended', 'done', 'terminated')):
    for o in texts(reply):
        for p, k, v in walk(o):
            if str(k) in names and isinstance(v, bool) and v:
                return True
    return False


def find_success(reply):
    for o in texts(reply):
        for p, k, v in walk(o):
            if str(k) in ('task_complete', 'success', 'is_success') and v is True:
                return True
    return False


def find_numbers(reply, names):
    out = {}
    for o in texts(reply):
        for p, k, v in walk(o):
            if str(k) in names and isinstance(v, (int, float)) and not isinstance(v, bool):
                out.setdefault(str(k), v)
    return out


def find_step_id(reply):
    for o in texts(reply):
        for p, k, v in walk(o):
            if str(k) in ('step_id', 'observation_step_id') and isinstance(v, int):
                return v
    for o in texts(reply):
        for p, k, v in walk(o):
            if str(k) in ('step', 'elapsed_steps', 'steps') and isinstance(v, int):
                return v
    return None


def find_points(reply):
    """3-vectors from a pixel_to_position reply, in order."""
    pts = []
    for o in texts(reply):
        for p, k, v in walk(o):
            if _isnums(v, 3) and str(k).lower() in ('position', 'world', 'xyz', 'point', 'world_position', 'position_m', 'world_xyz'):
                pts.append(np.array(v, float))
    if not pts:
        for o in texts(reply):
            for p, k, v in walk(o):
                if _isnums(v, 3):
                    pts.append(np.array(v, float))
    return pts


def find_strings(reply):
    out = []
    for o in texts(reply):
        if isinstance(o, str):
            out.append(o)
        for p, k, v in walk(o):
            if isinstance(v, str):
                out.append(v)
    return out

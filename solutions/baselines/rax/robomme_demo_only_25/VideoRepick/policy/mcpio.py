"""Defensive parsing of MCP replies (layout unknown offline): JSON text blocks, images, state."""
import base64
import io
import json
import math
import re

import numpy as np
from PIL import Image


def blocks(result):
    if isinstance(result, dict):
        return result.get('content', []) or []
    return []


def meta_of(result):
    """Merge all JSON text blocks (first one wins on key conflicts)."""
    out = {}
    texts = []
    for b in blocks(result):
        if b.get('type') == 'text':
            t = b.get('text', '')
            texts.append(t)
            try:
                d = json.loads(t)
            except Exception:
                continue
            if isinstance(d, dict):
                for k, v in d.items():
                    out.setdefault(k, v)
    if isinstance(result, dict) and isinstance(result.get('structuredContent'), dict):
        for k, v in result['structuredContent'].items():
            out.setdefault(k, v)
    out.setdefault('_texts', texts)
    return out


def decode_image(data_b64):
    raw = base64.b64decode(data_b64)
    im = Image.open(io.BytesIO(raw))
    im.load()
    return im


def images_of(result):
    """List of dicts {arr, mode, index, mime} for every image block."""
    out = []
    for i, b in enumerate(blocks(result)):
        if b.get('type') == 'image' and b.get('data'):
            try:
                im = decode_image(b['data'])
            except Exception:
                continue
            mode = im.mode
            if mode in ('RGB', 'RGBA', 'P'):
                arr = np.asarray(im.convert('RGB'))
            else:
                arr = np.asarray(im)
            out.append({'arr': arr, 'mode': mode, 'index': i, 'mime': b.get('mimeType')})
    return out


_REF = None


def front_score(rgb):
    """Fraction of pixels matching the static front-camera background (from the demonstrations)."""
    global _REF
    try:
        if _REF is None:
            import os
            _REF = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'front_ref.npy')).astype(int)
        if rgb.shape[0] != 256 or rgb.shape[1] != 256:
            return None
        a = rgb[::4, ::4, :3].astype(int)
        return float((np.abs(a - _REF).max(2) < 25).mean())
    except Exception:
        return None


def is_wrist_view(rgb):
    """Front view matches the fixed background; otherwise the wrist view shows dark fingers at the bottom."""
    fs = front_score(rgb)
    if fs is not None:
        if fs > 0.58:
            return False
        if fs < 0.45:
            return True
    return _finger_heuristic(rgb)


def _finger_heuristic(rgb):
    h, w = rgb.shape[:2]
    reg = rgb[int(h * 0.78):, int(w * 0.88):].astype(int)
    reg2 = rgb[int(h * 0.78):, :int(w * 0.12)].astype(int)
    dark = (reg.max(2) < 70).mean()
    grey = ((reg2.max(2) - reg2.min(2)) < 25).mean()
    return dark > 0.25 or (dark > 0.1 and grey > 0.3)


def split_cameras(imgs, meta=None):
    """Return (front_rgb, wrist_rgb) from decoded images using names in meta when possible."""
    rgbs = [im for im in imgs if im['arr'].ndim == 3 and im['arr'].shape[2] == 3]
    front = wrist = None
    for im in rgbs:
        if is_wrist_view(im['arr']):
            if wrist is None:
                wrist = im['arr']
        else:
            if front is None:
                front = im['arr']
    if front is None and rgbs:
        # nothing matched the background: fall back to the finger heuristic, then to order
        for im in rgbs:
            if not _finger_heuristic(im['arr']):
                front = im['arr']
                break
        if front is None:
            front = rgbs[0]['arr']
        if wrist is not None and front is wrist and len(rgbs) > 1:
            wrist = rgbs[1]['arr']
    return front, wrist


def walk(obj, path=()):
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


def find_instruction(meta):
    best = None
    for path, v in walk(meta):
        if isinstance(v, str) and path and any(k in path[-1].lower() for k in ('instruction', 'goal', 'task_description', 'language')):
            if len(v) > 10:
                return v
    for path, v in walk(meta):
        if isinstance(v, str) and ('pick up' in v.lower() or 'button' in v.lower()):
            if best is None or len(v) < len(best):
                best = v
    return best


WORDS = {'once': 1, 'one': 1, 'two': 2, 'twice': 2, 'three': 3, 'thrice': 3, 'four': 4, 'five': 5, 'six': 6}


def parse_count(instr):
    if not instr:
        return 2
    s = instr.lower()
    m = re.search(r'for\s+(\w+)\s+times?', s)
    if m:
        w = m.group(1)
        if w.isdigit():
            return max(1, min(8, int(w)))
        if w in WORDS:
            return WORDS[w]
    m = re.search(r'(\d+)\s+times?', s)
    if m:
        return max(1, min(8, int(m.group(1))))
    for w, n in WORDS.items():
        if re.search(r'\b' + w + r'\b\s*(times?)?', s) and ('times' in s or w in ('once', 'twice', 'thrice')):
            if re.search(r'\b' + w + r'\s+times?\b', s) or w in ('once', 'twice', 'thrice'):
                return n
    if 'again' in s:
        return 1
    return 1


def find_state(meta, layout=None):
    """Return dict(pos=np3, rot=np3, fingers=np2, raw=list) or None."""
    cands = []
    for path, v in walk(meta):
        nl = _numlist(v)
        if nl is None:
            continue
        key = '/'.join(path).lower()
        cands.append((key, nl))
    # 1) an 8-vector named like state/proprio
    for key, nl in cands:
        if len(nl) == 8 and any(k in key for k in ('state', 'proprio', 'robot')) and 'action' not in key:
            return _mk(nl, key)
    for key, nl in cands:
        if len(nl) == 8 and 'action' not in key and 'limit' not in key:
            return _mk(nl, key)
    # 2) separate vectors
    pos = rot = fing = None
    for key, nl in cands:
        last = key.split('/')[-1]
        if len(nl) == 3 and pos is None and any(k in last for k in ('pos', 'xyz', 'translation')) and 'action' not in key:
            pos = nl
        elif len(nl) == 3 and rot is None and any(k in last for k in ('rot', 'axis', 'orient', 'angle')) and 'action' not in key:
            rot = nl
        elif len(nl) == 2 and fing is None and any(k in last for k in ('finger', 'grip')):
            fing = nl
    if pos is not None:
        return {'pos': np.array(pos), 'rot': np.array(rot if rot else [math.pi, 0, 0]),
                'fingers': np.array(fing if fing else [0.04, 0.04]), 'raw': None, 'key': 'separate'}
    # 3) 6/7-vector tcp
    for key, nl in cands:
        if len(nl) in (6, 7) and any(k in key for k in ('tcp', 'eef', 'ee_', 'end_effector', 'pose')) and 'action' not in key:
            return {'pos': np.array(nl[:3]), 'rot': np.array(nl[3:6]), 'fingers': np.array([0.04, 0.04]), 'raw': nl, 'key': key}
    return None


def _mk(nl, key):
    return {'pos': np.array(nl[:3]), 'rot': np.array(nl[3:6]), 'fingers': np.array(nl[6:8]), 'raw': nl, 'key': key}


def find_flag(meta, names):
    for path, v in walk(meta):
        if path and isinstance(v, bool) and path[-1].lower() in names:
            if v:
                return True
    return False


def episode_over(meta):
    return find_flag(meta, ('episode_ended', 'done', 'terminated', 'truncated', 'ended'))


def task_complete(meta):
    return find_flag(meta, ('task_complete', 'success', 'is_success'))


def find_step_id(meta):
    for path, v in walk(meta):
        if path and path[-1].lower() in ('step_id', 'observation_step_id') and isinstance(v, int):
            return v
    return None


def find_points(meta, n):
    """Extract n world points from a pixel_to_position reply. Returns list of np3 or None."""
    pts = []
    # prefer dicts holding a 3-vector under a position-like key
    for path, v in walk(meta):
        if isinstance(v, dict):
            got = None
            for k in ('position', 'world', 'point', 'xyz', 'world_position', 'position_m', 'world_point'):
                if k in v and _numlist(v[k]) is not None and len(_numlist(v[k])) == 3:
                    got = _numlist(v[k])
                    break
            if got is None and all(k in v for k in ('x', 'y', 'z')):
                try:
                    got = [float(v['x']), float(v['y']), float(v['z'])]
                except Exception:
                    got = None
            if got is not None:
                valid = v.get('valid', True)
                pts.append(np.array(got) if valid is not False else None)
    if len(pts) >= n:
        return pts[:n]
    pts = []
    for path, v in walk(meta):
        nl = _numlist(v)
        if nl is not None and len(nl) == 3 and 'uv' not in '/'.join(path).lower() and 'pixel' not in '/'.join(path).lower():
            pts.append(np.array(nl))
    if len(pts) >= n:
        return pts[:n]
    return None

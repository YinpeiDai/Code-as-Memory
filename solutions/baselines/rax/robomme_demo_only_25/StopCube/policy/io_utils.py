"""Defensive parsing of MCP replies (format not documented offline)."""
import base64
import io
import json
import os
import re

import numpy as np

try:
    from PIL import Image
except Exception:  # pragma: no cover
    Image = None

ORDINALS = {'first': 1, 'second': 2, 'third': 3, 'fourth': 4, 'fifth': 5, 'sixth': 6,
            'seventh': 7, 'eighth': 8, 'ninth': 9, 'tenth': 10, '1st': 1, '2nd': 2, '3rd': 3,
            '4th': 4, '5th': 5, '6th': 6}


def decode_image(data):
    raw = base64.b64decode(data)
    im = Image.open(io.BytesIO(raw))
    return np.array(im.convert('RGB'))


def split_reply(reply):
    """Return (meta_dict, list_of_(label, image_array))."""
    meta = {}
    images = []
    texts = []
    if not isinstance(reply, dict):
        return meta, images
    sc = reply.get('structuredContent')
    if isinstance(sc, dict):
        meta.update(sc)
    last_text = ''
    for b in reply.get('content', []) or []:
        if not isinstance(b, dict):
            continue
        t = b.get('type')
        if t == 'text':
            txt = b.get('text', '')
            texts.append(txt)
            last_text = txt
            try:
                j = json.loads(txt)
                if isinstance(j, dict):
                    for k, v in j.items():
                        meta.setdefault(k, v)
                else:
                    meta.setdefault('_list', j)
            except Exception:
                pass
        elif t == 'image':
            try:
                arr = decode_image(b.get('data', ''))
                label = ''
                ann = b.get('annotations') or b.get('_meta') or {}
                if isinstance(ann, dict):
                    label = json.dumps(ann)
                images.append((label + ' ' + last_text[-200:], arr))
            except Exception:
                pass
        elif t == 'resource':
            r = b.get('resource', {})
            if isinstance(r, dict) and r.get('blob') and 'image' in str(r.get('mimeType', '')):
                try:
                    images.append((str(r.get('uri', '')), decode_image(r['blob'])))
                except Exception:
                    pass
    meta['_texts'] = texts
    return meta, images


def walk(obj, path=()):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from walk(v, path + (str(k),))
    elif isinstance(obj, (list, tuple)):
        yield path, obj
        if len(obj) < 64:
            for i, v in enumerate(obj):
                if isinstance(v, (dict, list)):
                    yield from walk(v, path + (str(i),))
    else:
        yield path, obj


def _numlist(v):
    if isinstance(v, (list, tuple)) and v and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
        return [float(x) for x in v]
    return None


def find_state(meta):
    """Return dict(pos=np3, fingers=list or None) or None."""
    cands = []
    for path, v in walk(meta):
        nl = _numlist(v)
        if nl is None:
            continue
        p = '/'.join(path).lower()
        if 'action' in p or 'camera' in p or 'intrinsic' in p or 'extrinsic' in p or 'calib' in p or '_k' in p[-3:]:
            continue
        score = 0
        if 'state' in p or 'proprio' in p:
            score += 3
        if 'eef' in p or 'tcp' in p or 'ee_' in p or 'end_effector' in p or 'end-effector' in p:
            score += 2
        if 'pos' in p:
            score += 1
        if len(nl) == 8:
            score += 2
        elif len(nl) == 3 and 'pos' in p:
            score += 1
        elif len(nl) not in (3, 6, 7, 8):
            continue
        cands.append((score, p, nl))
    if not cands:
        return None
    cands.sort(key=lambda c: -c[0])
    score, p, nl = cands[0]
    if score <= 0:
        return None
    fingers = None
    if len(nl) == 8:
        fingers = nl[6:8]
    else:
        for path, v in walk(meta):
            q = '/'.join(path).lower()
            n2 = _numlist(v)
            if n2 and ('finger' in q or 'gripper' in q) and len(n2) <= 2 and 'action' not in q:
                fingers = n2
                break
    return dict(pos=np.array(nl[:3]), fingers=fingers, path=p, raw=nl)


def find_bool(meta, names):
    for path, v in walk(meta):
        if path and path[-1].lower() in names and isinstance(v, bool):
            return v
    return None


def find_number(meta, names):
    for path, v in walk(meta):
        if path and path[-1].lower() in names and isinstance(v, (int, float)) and not isinstance(v, bool):
            return v
    return None


def find_instruction(meta):
    texts = []
    for path, v in walk(meta):
        if isinstance(v, str):
            texts.append(v)
    for t in texts:
        if 'button' in t.lower() and 'time' in t.lower():
            return t
    for t in texts:
        if 'press' in t.lower():
            return t
    return None


def parse_count(instr):
    if not instr:
        return None
    s = instr.lower()
    m = re.search(r'for the (\w+) time', s)
    if m and m.group(1) in ORDINALS:
        return ORDINALS[m.group(1)]
    m = re.search(r'(\d+)\s*(?:st|nd|rd|th)?\s*time', s)
    if m:
        return int(m.group(1))
    for w, n in ORDINALS.items():
        if re.search(r'\b' + w + r'\b', s):
            return n
    return None


def load_path_images(meta):
    """Images referenced by path in the metadata (fallback)."""
    out = []
    for path, v in walk(meta):
        if isinstance(v, str) and re.search(r'\.(png|jpg|jpeg)$', v, re.I):
            for base in ('', '/workspace'):
                fp = os.path.join(base, v) if base else v
                if os.path.isfile(fp):
                    try:
                        out.append(('/'.join(path) + ' ' + v, np.array(Image.open(fp).convert('RGB'))))
                    except Exception:
                        pass
                    break
    return out

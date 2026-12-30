"""Defensive parsing of MCP replies + robot motion helpers for VideoPlaceButton.

Reply formats were not observable offline, so every accessor searches the reply generically and
validates what it finds.
"""
import base64
import io
import json
import math
import os
import re
import time

import numpy as np

try:
    from PIL import Image
except Exception:  # pragma: no cover
    Image = None

HERE = os.path.dirname(os.path.abspath(__file__))
_TEMPLATE = None


def log(msg):
    line = time.strftime('%H:%M:%S ') + str(msg)
    try:
        print(line, flush=True)
    except Exception:
        pass
    try:
        os.makedirs('/workspace/output', exist_ok=True)
        with open('/workspace/output/vpb_log.txt', 'a') as fh:
            fh.write(line + '\n')
    except Exception:
        pass


# ----------------------------------------------------------------------------- reply parsing

def _decode_image(data):
    if Image is None:
        return None
    try:
        raw = base64.b64decode(data)
        im = Image.open(io.BytesIO(raw))
        im.load()
        return im
    except Exception:
        return None


def pil_to_rgb(im):
    """Return HxWx3 uint8 array for colour images, else None."""
    if im is None:
        return None
    if im.mode in ('RGB', 'RGBA', 'P'):
        a = np.asarray(im.convert('RGB'))
        # reject grey-scale-looking images stored as RGB (e.g. depth visualisations)
        if a.ndim == 3 and a.shape[2] == 3:
            sub = a[::8, ::8].astype(int)
            if np.abs(sub[..., 0] - sub[..., 1]).mean() < 1.0 and np.abs(sub[..., 1] - sub[..., 2]).mean() < 1.0:
                return None
            return a
    return None


class Reply:
    def __init__(self, result):
        self.raw = result
        self.texts, self.jsons, self.images = [], [], []
        last_text = ''
        content = result.get('content', []) if isinstance(result, dict) else []
        for b in content:
            if not isinstance(b, dict):
                continue
            t = b.get('type')
            if t == 'text':
                txt = b.get('text', '')
                self.texts.append(txt)
                last_text = txt
                try:
                    self.jsons.append(json.loads(txt))
                except Exception:
                    pass
            elif t == 'image':
                im = _decode_image(b.get('data', ''))
                self.images.append({'pil': im, 'label': last_text[-200:] if isinstance(last_text, str) else '',
                                    'meta': {k: v for k, v in b.items() if k not in ('data',)}})
        sc = result.get('structuredContent') if isinstance(result, dict) else None
        if sc is not None:
            self.jsons.append(sc)

    # generic walkers
    def walk(self):
        for j in self.jsons:
            yield from _walk(j, ())

    def find_bool(self, *names):
        for path, v in self.walk():
            if path and isinstance(v, bool) and path[-1] in names:
                if v:
                    return True
        return False

    def strings(self):
        for path, v in self.walk():
            if isinstance(v, str):
                yield path, v


def _walk(obj, path):
    yield path, obj
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _walk(v, path + (str(k),))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _walk(v, path + (i,))


def _is_num_list(v, n=None):
    return (isinstance(v, list) and len(v) > 0 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v)
            and (n is None or len(v) == n))


def _pathstr(path):
    return '/'.join(str(p) for p in path).lower()


def extract_state(rep):
    """Return dict(pos, rotvec, fingers) or None."""
    cands = []
    for path, v in rep.walk():
        ps = _pathstr(path)
        if _is_num_list(v, 8):
            score = 0
            if 'state' in ps or 'proprio' in ps:
                score += 5
            if 'action' in ps or 'layout' in ps or 'limit' in ps:
                score -= 10
            a = np.array(v, float)
            if 0.0 <= a[6] <= 0.06 and 0.0 <= a[7] <= 0.06:
                score += 3
            if abs(np.linalg.norm(a[3:6]) - math.pi) < 0.6:
                score += 2
            cands.append((score, a))
    if cands:
        cands.sort(key=lambda c: -c[0])
        if cands[0][0] >= 3:
            a = cands[0][1]
            return {'pos': a[:3].copy(), 'rotvec': a[3:6].copy(), 'fingers': a[6:8].copy()}
    # dict style
    pos = rot = fing = None
    for path, v in rep.walk():
        if not path:
            continue
        k = str(path[-1]).lower()
        ps = _pathstr(path)
        if 'action' in ps:
            continue
        if pos is None and _is_num_list(v, 3) and ('pos' in k or k in ('xyz', 'eef', 'tcp', 'ee_pos', 'position')):
            pos = np.array(v, float)
        elif rot is None and _is_num_list(v, 3) and ('axis' in k or 'rot' in k or 'orient' in k):
            rot = np.array(v, float)
        elif fing is None and _is_num_list(v, 2) and ('finger' in k or 'gripper' in k):
            fing = np.array(v, float)
    if pos is not None:
        return {'pos': pos, 'rotvec': rot if rot is not None else np.array([math.pi, 0, 0]),
                'fingers': fing}
    return None


def extract_instruction(rep):
    best = None
    for path, s in rep.strings():
        sl = s.lower()
        if 'cube' in sl and 'button' in sl and ('before' in sl or 'after' in sl):
            if best is None or len(s) < len(best):
                best = s
    if best is None:
        for t in rep.texts:
            m = re.search(r'[^"\n]*cube[^"\n]*button[^"\n]*', t, re.I)
            if m:
                best = m.group(0)
                break
    return best


def parse_instruction(s):
    s = (s or '').lower()
    color = None
    m = re.search(r'(red|green|blue)\s+cube', s)
    if m:
        color = m.group(1)
    else:
        for c in ('red', 'green', 'blue'):
            if c in s:
                color = c
                break
    which = None
    m = re.search(r'(before|after)\s+the\s+button', s)
    if m:
        which = m.group(1)
    elif 'before' in s:
        which = 'before'
    elif 'after' in s:
        which = 'after'
    return color, which


def front_score(rgb):
    global _TEMPLATE
    if _TEMPLATE is None:
        try:
            _TEMPLATE = np.load(os.path.join(HERE, 'front_template.npy')).astype(int)
        except Exception:
            _TEMPLATE = False
    if rgb is None or rgb.shape[:2] != (256, 256):
        return 1e9
    if _TEMPLATE is False:
        return 0.0
    a = rgb[::4, ::4].astype(int)
    return float(np.abs(a[40:] - _TEMPLATE[40:]).mean())


def wrist_score(a):
    reg = a[200:256, 0:70].astype(int)
    R, G, B = reg[..., 0], reg[..., 1], reg[..., 2]
    return float(((np.abs(R - G) < 20) & (np.abs(G - B) < 20)).mean())


def classify_images(rep):
    """Return (front_rgb, wrist_rgb, list of all colour images with labels).

    When a reply carries many images (e.g. a video followed by the current view) the LAST
    front-like / wrist-like image is taken as current."""
    rgbs = []
    for im in rep.images:
        a = pil_to_rgb(im['pil'])
        if a is None:
            continue
        lab = (im['label'] or '')[-120:] + ' ' + json.dumps(im['meta'])
        rgbs.append({'rgb': a, 'label': lab.lower(), 'score': front_score(a)})
    front = wrist = None
    fl = [r for r in rgbs if r['score'] < 12]
    if fl:
        front = fl[-1]['rgb']
    else:
        lab = [r for r in rgbs if 'front' in r['label'] and 'wrist' not in r['label']]
        if lab:
            front = lab[-1]['rgb']
    rest = [r for r in rgbs if r['rgb'] is not front and r['score'] >= 12]
    lab = [r for r in rest if 'wrist' in r['label']]
    if lab:
        wrist = lab[-1]['rgb']
    elif rest:
        good = [r for r in rest if wrist_score(r['rgb']) > 0.05]
        wrist = (good[-1] if good else rest[-1])['rgb']
    return front, wrist, rgbs


def rotvec_to_mat(r):
    r = np.asarray(r, float)
    th = np.linalg.norm(r)
    if th < 1e-9:
        return np.eye(3)
    k = r / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


ROT_FORMAT = {'fmt': 'axisangle'}


def yaw_of(rotvec):
    if ROT_FORMAT['fmt'] == 'euler':
        return float(rotvec[2])
    R = rotvec_to_mat(rotvec)
    return math.atan2(R[1, 0], R[0, 0])


def wrap_pi(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def wrap_q(a):
    return (a + math.pi / 4) % (math.pi / 2) - math.pi / 4

"""Defensive parsing of MCP replies (format never observed live) and a thin robot wrapper."""
import base64
import io
import json
import os
import time

import numpy as np

LOG_PATH = '/workspace/output/pickhl_log.txt'


def log(*a):
    msg = ' '.join(str(x) for x in a)
    line = '[%.1f] %s' % (time.time() % 100000, msg)
    try:
        print(line, flush=True)
    except Exception:
        pass
    try:
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
        with open(LOG_PATH, 'a') as fh:
            fh.write(line + '\n')
    except Exception:
        pass


def decode_image_bytes(raw):
    try:
        from PIL import Image
        im = Image.open(io.BytesIO(raw))
        im.load()
        return np.array(im)
    except Exception:
        pass
    try:
        import cv2
        arr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
        if arr is not None and arr.ndim == 3:
            arr = arr[:, :, ::-1][:, :, -3:] if arr.shape[2] >= 3 else arr
        return arr
    except Exception:
        return None


def load_image_path(p):
    for cand in (p, os.path.join('/workspace', p)):
        try:
            if os.path.isfile(cand):
                with open(cand, 'rb') as fh:
                    return decode_image_bytes(fh.read())
        except Exception:
            pass
    return None


def walk(obj, path=()):
    """Yield (path, value) for every node in a JSON-like object."""
    yield path, obj
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from walk(v, path + (str(k),))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from walk(v, path + (str(i),))


def is_num_list(v, n=None):
    if not isinstance(v, list) or not v:
        return False
    if n is not None and len(v) != n:
        return False
    return all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v)


def is_rgb(a):
    return isinstance(a, np.ndarray) and a.ndim == 3 and a.shape[2] >= 3 and a.dtype == np.uint8 \
        and a.shape[0] >= 64 and a.shape[1] >= 64


def table_fraction(a):
    a = a[:, :, :3].astype(int)
    r, g, b = a[:, :, 0], a[:, :, 1], a[:, :, 2]
    m = (r > g + 15) & (g > b + 10) & (r > 90)
    return float(m.mean())


def front_vs_wrist_score(a):
    """>0 means looks like the front camera (table in both bottom corners), <0 wrist (gripper there)."""
    H, W = a.shape[:2]
    c = int(H * 0.16)
    bl = table_fraction(a[H - c:, :c])
    br = table_fraction(a[H - c:, W - c:])
    return min(bl, br) - 0.5


class Reply:
    def __init__(self, result):
        self.raw = result
        self.json = {}
        self.texts = []
        self.images = []  # list of (hint, array)
        self.front = None
        self.wrist = None
        self.state = None
        self.ended = False
        self.success = False
        self.step_id = None
        self._parse()

    def _parse(self):
        res = self.raw if isinstance(self.raw, dict) else {}
        blocks = res.get('content') or []
        sc = res.get('structuredContent')
        if isinstance(sc, dict):
            self.json.update(sc)
        hint = ''
        for b in blocks:
            if not isinstance(b, dict):
                continue
            t = b.get('type')
            if t == 'text':
                txt = b.get('text', '')
                self.texts.append(txt)
                hint = txt[-200:]
                try:
                    j = json.loads(txt)
                    if isinstance(j, dict):
                        for k, v in j.items():
                            self.json.setdefault(k, v)
                except Exception:
                    pass
            elif t == 'image':
                try:
                    arr = decode_image_bytes(base64.b64decode(b.get('data', '')))
                except Exception:
                    arr = None
                meta = ' '.join(str(b.get(k, '')) for k in ('name', 'title', 'annotations', 'uri', 'camera'))
                self.images.append(((hint + ' ' + meta).lower(), arr))
                hint = ''
            elif t == 'resource' or t == 'resource_link':
                r = b.get('resource') or b
                blob = r.get('blob') if isinstance(r, dict) else None
                uri = str(r.get('uri', '')) if isinstance(r, dict) else ''
                arr = None
                if not blob and uri:
                    arr = load_image_path(uri.replace('file://', ''))
                if blob:
                    try:
                        arr = decode_image_bytes(base64.b64decode(blob))
                    except Exception:
                        arr = None
                self.images.append((uri.lower(), arr))
        self._find_flags()
        self._find_state()
        self._assign_images()

    # ------------------------------------------------------------------
    def _find_flags(self):
        for path, v in walk(self.json):
            if not path:
                continue
            k = path[-1].lower()
            if isinstance(v, bool):
                if k in ('episode_ended', 'ended', 'done', 'terminated', 'truncated') and v:
                    self.ended = True
                if k in ('task_complete', 'success', 'is_success', 'task_success') and v:
                    self.success = True
            if k in ('step_id', 'observation_step_id') and isinstance(v, int) and self.step_id is None:
                self.step_id = v

    def _find_state(self):
        cands = []
        for path, v in walk(self.json):
            p = '/'.join(path).lower()
            if is_num_list(v, 8):
                score = 0
                if any(s in p for s in ('state', 'proprio')):
                    score += 2
                if 'action' in p or 'layout' in p:
                    score -= 3
                cands.append((score, p, [float(x) for x in v]))
        cands.sort(key=lambda c: -c[0])
        for score, p, v in cands:
            pos = np.array(v[:3]); rv = np.array(v[3:6]); fg = np.array(v[6:8])
            if np.all(np.abs(pos) < 1.5) and np.linalg.norm(rv) < 3.3 and np.all(np.abs(fg) < 0.1):
                self.state = dict(pos=pos, rotvec=rv, fingers=fg, src=p)
                return
        # named fields
        pos = rv = fg = None
        for path, v in walk(self.json):
            p = '/'.join(path).lower()
            if 'action' in p:
                continue
            if is_num_list(v, 3) and pos is None and any(s in p for s in ('pos', 'xyz', 'translation')) \
                    and 'cam' not in p:
                pos = np.array(v, float)
            elif is_num_list(v, 3) and rv is None and any(s in p for s in ('axis', 'rot', 'orient')) \
                    and 'cam' not in p:
                rv = np.array(v, float)
            elif is_num_list(v, 2) and fg is None and any(s in p for s in ('finger', 'gripper')):
                fg = np.array(v, float)
        if pos is not None and rv is not None:
            self.state = dict(pos=pos, rotvec=rv, fingers=fg, src='named')
            return
        # 8-list under 'proprio' given as dict of lists?
        for path, v in walk(self.json):
            if is_num_list(v) and len(v) >= 8 and any(s in '/'.join(path).lower() for s in ('state', 'proprio')):
                v = [float(x) for x in v]
                self.state = dict(pos=np.array(v[:3]), rotvec=np.array(v[3:6]), fingers=np.array(v[6:8]),
                                  src='long')
                return

    def _assign_images(self):
        rgbs = [(h, a) for h, a in self.images if is_rgb(a)]
        # also file paths mentioned in json
        if not rgbs:
            for path, v in walk(self.json):
                if isinstance(v, str) and v.lower().endswith(('.png', '.jpg')) and 'depth' not in v.lower():
                    a = load_image_path(v)
                    if is_rgb(a):
                        rgbs.append(('/'.join(path).lower() + ' ' + v.lower(), a))
        fronts, wrists = [], []
        for h, a in rgbs:
            try:
                fs = front_vs_wrist_score(a[:, :, :3])
                tf = table_fraction(a[:, :, :3])
            except Exception:
                continue
            if fs > 0.2:
                fronts.append((0 if 'front' in h else 1, len(fronts), a))
            elif fs < 0.15 and tf > 0.35:
                wrists.append((0 if 'wrist' in h else 1, len(wrists), a))
        fronts.sort(key=lambda x: (x[0], x[1]))
        wrists.sort(key=lambda x: (x[0], x[1]))
        front = fronts[0][2] if fronts else None
        wrist = wrists[0][2] if wrists else None
        self.front = None if front is None else np.ascontiguousarray(front[:, :, :3])
        self.wrist = None if wrist is None else np.ascontiguousarray(wrist[:, :, :3])

    def summary(self):
        return dict(keys=list(self.json.keys())[:30], n_img=len(self.images),
                    shapes=[None if a is None else tuple(a.shape) for h, a in self.images],
                    front=self.front is not None, wrist=self.wrist is not None,
                    state=None if self.state is None else self.state.get('src'), ended=self.ended,
                    success=self.success)

"""Defensive parsing of MCP replies (format of the live service is not known offline)."""
import base64
import io
import json
import os
import re
import numpy as np

WS = '/workspace'


def _decode_image_bytes(b):
    from PIL import Image
    im = Image.open(io.BytesIO(b))
    im.load()
    mode = im.mode
    if mode in ('I;16', 'I;16B', 'I;16L', 'I', 'F'):
        arr = np.array(im)
        return 'depth', arr.astype(np.float64)
    if mode == 'L':
        return 'gray', np.array(im)
    return 'rgb', np.array(im.convert('RGB'))


def load_array_file(path):
    p = path if os.path.isabs(path) else os.path.join(WS, path)
    if not os.path.isfile(p):
        return None
    low = p.lower()
    try:
        if low.endswith('.npy'):
            return np.load(p, allow_pickle=False)
        if low.endswith('.npz'):
            z = np.load(p, allow_pickle=False)
            return {k: z[k] for k in z.files}
        if low.endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp', '.webp')):
            with open(p, 'rb') as fh:
                return _decode_image_bytes(fh.read())
        if low.endswith('.json'):
            with open(p) as fh:
                return json.load(fh)
    except Exception:
        return None
    return None


def walk(obj, path=()):
    """Yield (path_tuple, value) for every node."""
    yield path, obj
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from walk(v, path + (str(k),))
    elif isinstance(obj, (list, tuple)):
        if len(obj) <= 64 or not all(isinstance(x, (int, float)) for x in obj[:8]):
            for i, v in enumerate(obj[:5000]):
                yield from walk(v, path + (str(i),))


def is_num_list(v, n=None):
    if not isinstance(v, (list, tuple)):
        return False
    if n is not None and len(v) != n:
        return False
    return len(v) > 0 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v)


def as_matrix(v):
    try:
        a = np.array(v, dtype=float)
    except Exception:
        return None
    if a.ndim == 1 and a.size in (9, 12, 16):
        a = a.reshape({9: (3, 3), 12: (3, 4), 16: (4, 4)}[a.size])
    if a.ndim == 2 and a.shape in ((3, 3), (3, 4), (4, 4)):
        return a
    return None


class Reply:
    def __init__(self, raw):
        self.raw = raw
        self.meta = []      # parsed json objects
        self.texts = []
        self.images = []    # list of dict(kind, arr, label, index)
        self.paths = []     # strings that look like file paths
        content = raw.get('content', []) if isinstance(raw, dict) else []
        if isinstance(raw, dict) and 'structuredContent' in raw:
            self.meta.append(raw['structuredContent'])
        last_label = ''
        for i, b in enumerate(content):
            t = b.get('type')
            try:
                if t == 'text':
                    txt = b.get('text', '')
                    self.texts.append(txt)
                    try:
                        self.meta.append(json.loads(txt))
                    except Exception:
                        last_label = txt[-200:]
                elif t == 'image':
                    data = base64.b64decode(b.get('data', ''))
                    kind, arr = _decode_image_bytes(data)
                    lab = ' '.join(str(b.get(k, '')) for k in ('name', 'label', 'title', 'annotations')) + ' ' + last_label
                    self.images.append(dict(kind=kind, arr=arr, label=lab, index=i, mime=b.get('mimeType', '')))
                    last_label = ''
                elif t == 'resource':
                    r = b.get('resource', {})
                    uri = r.get('uri', '')
                    if 'blob' in r:
                        data = base64.b64decode(r['blob'])
                        try:
                            kind, arr = _decode_image_bytes(data)
                            self.images.append(dict(kind=kind, arr=arr, label=uri, index=i, mime=r.get('mimeType', '')))
                        except Exception:
                            try:
                                arr = np.load(io.BytesIO(data), allow_pickle=False)
                                self.images.append(dict(kind='array', arr=arr, label=uri, index=i, mime=''))
                            except Exception:
                                pass
                    elif 'text' in r:
                        try:
                            self.meta.append(json.loads(r['text']))
                        except Exception:
                            pass
                    if uri:
                        self.paths.append(uri)
                elif t == 'resource_link':
                    if b.get('uri'):
                        self.paths.append(b['uri'])
            except Exception:
                continue
        for m in self.meta:
            for p, v in walk(m):
                if isinstance(v, str) and len(v) < 400 and ('/' in v) and re.search(r'\.(png|npy|npz|jpg|jpeg|json|tif|tiff)$|frames|video|depth', v, re.I):
                    self.paths.append(v)

    # ------------------------------------------------------------ helpers
    def load_path_images(self, max_n=16):
        """Decode image/npy files referenced by paths in the reply (used when no inline images)."""
        n = 0
        for p in list(self.paths):
            p2 = p.replace('file://', '')
            ap = p2 if os.path.isabs(p2) else os.path.join('/workspace', p2)
            if not os.path.isfile(ap) or n >= max_n:
                continue
            try:
                if ap.lower().endswith('.npy'):
                    arr = np.load(ap, allow_pickle=False)
                    self.images.append(dict(kind='array', arr=arr, label=ap, index=1000 + n, mime=''))
                    n += 1
                elif re.search(r'\.(png|jpg|jpeg)$', ap, re.I):
                    with open(ap, 'rb') as fh:
                        kind, arr = _decode_image_bytes(fh.read())
                    self.images.append(dict(kind=kind, arr=arr, label=ap, index=1000 + n, mime=''))
                    n += 1
            except Exception:
                pass
        return n

    def find_key(self, pred):
        for m in self.meta:
            for p, v in walk(m):
                if p and pred(p[-1].lower(), v, p):
                    return v
        return None

    def find_all(self, pred):
        out = []
        for m in self.meta:
            for p, v in walk(m):
                if p and pred(p[-1].lower(), v, p):
                    out.append((p, v))
        return out

    def flag(self, *names):
        for n in names:
            v = self.find_key(lambda k, v, p: k == n and isinstance(v, bool))
            if v is not None:
                return v
        return None

    def step_id(self):
        for name in ('step_id', 'observation_step_id', 'obs_step_id', 'step'):
            v = self.find_key(lambda k, v, p: k == name and isinstance(v, int) and not isinstance(v, bool))
            if v is not None:
                return v
        return None

    def state(self):
        """Return dict(pos, rot (3) , fingers(2)) or None."""
        # 1) explicit 8-vector under a state-like key
        for key in ('state', 'proprio', 'proprioception', 'robot_state', 'proprioceptive_state', 'agent_state', 'observation_state'):
            v = self.find_key(lambda k, v, p: k == key and is_num_list(v, 8))
            if v is not None:
                return dict(pos=np.array(v[:3], float), rot=np.array(v[3:6], float), fingers=np.array(v[6:8], float), raw=v)
        v = self.find_key(lambda k, v, p: ('state' in k or 'proprio' in k) and is_num_list(v, 8))
        if v is not None:
            return dict(pos=np.array(v[:3], float), rot=np.array(v[3:6], float), fingers=np.array(v[6:8], float), raw=v)
        # 2) dict with named parts
        d = self.find_key(lambda k, v, p: ('state' in k or 'proprio' in k) and isinstance(v, dict))
        if isinstance(d, dict):
            pos = rot = fin = None
            for k, v in d.items():
                kl = k.lower()
                if is_num_list(v, 3) and pos is None and ('pos' in kl or 'xyz' in kl or 'position' in kl):
                    pos = v
                elif is_num_list(v, 3) and rot is None and ('rot' in kl or 'axis' in kl or 'ori' in kl or 'aa' in kl):
                    rot = v
                elif is_num_list(v, 2) and ('grip' in kl or 'finger' in kl):
                    fin = v
                elif is_num_list(v, 8):
                    return dict(pos=np.array(v[:3], float), rot=np.array(v[3:6], float), fingers=np.array(v[6:8], float), raw=v)
            if pos is not None and rot is not None:
                return dict(pos=np.array(pos, float), rot=np.array(rot, float),
                            fingers=np.array(fin if fin is not None else [0.04, 0.04], float), raw=d)
        # 3) any 8-vector
        v = self.find_key(lambda k, v, p: is_num_list(v, 8) and 'action' not in k and 'joint' not in k)
        if v is not None:
            return dict(pos=np.array(v[:3], float), rot=np.array(v[3:6], float), fingers=np.array(v[6:8], float), raw=v)
        return None

    def calib(self, cam):
        """Return (K, M) for camera name (front/wrist) if present; M is 3x4 or 4x4 (unknown convention)."""
        K = M = None
        cands = self.find_all(lambda k, v, p: as_matrix(v) is not None and any(cam in x.lower() for x in p))
        for p, v in cands:
            a = as_matrix(v)
            key = '/'.join(p).lower()
            if a.shape == (3, 3) and K is None and ('intr' in key or key.endswith('k') or 'camera_matrix' in key or 'k' == p[-1].lower()):
                K = a
            elif a.shape in ((3, 4), (4, 4)) and M is None:
                M = (a, key)
        if K is None:
            for p, v in cands:
                a = as_matrix(v)
                if a.shape == (3, 3) and abs(a[2, 2] - 1) < 1e-6 and a[0, 0] > 10:
                    K = a
                    break
        return K, M

    def instruction(self):
        v = self.find_key(lambda k, v, p: k in ('instruction', 'goal', 'task_instruction', 'language_instruction') and isinstance(v, str))
        return v

    def summary(self):
        def strip(o, depth=0):
            if depth > 6:
                return '...'
            if isinstance(o, dict):
                return {k: strip(v, depth + 1) for k, v in list(o.items())[:60]}
            if isinstance(o, list):
                if len(o) > 20:
                    return f'<list len={len(o)} first={strip(o[0], depth + 1) if o else None}>'
                return [strip(v, depth + 1) for v in o]
            if isinstance(o, str) and len(o) > 300:
                return o[:300] + '...'
            return o
        return dict(meta=[strip(m) for m in self.meta],
                    images=[dict(kind=i['kind'], shape=list(np.shape(i['arr'])), label=i['label'][:120], index=i['index'], mime=i['mime']) for i in self.images],
                    paths=self.paths[:50], texts=[t[:300] for t in self.texts if not t.strip().startswith('{')][:10])

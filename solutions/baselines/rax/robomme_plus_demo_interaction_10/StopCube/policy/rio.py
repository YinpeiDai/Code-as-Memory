"""Robot I/O for the plus_* MCP tools: parse replies (JSON + images), step, observe."""
import base64, io, json, re, time
import numpy as np

ORDINALS = {'first': 1, 'second': 2, 'third': 3, 'fourth': 4, 'fifth': 5, 'sixth': 6,
            'seventh': 7, 'eighth': 8, 'ninth': 9, 'tenth': 10, 'eleventh': 11, 'twelfth': 12,
            'thirteenth': 13, 'fourteenth': 14, 'fifteenth': 15, 'once': 1, 'twice': 2}


def parse_N(text):
    if not text:
        return None
    t = text.lower()
    m = re.search(r'for the (\w+) time', t)
    if m:
        w = m.group(1)
        if w in ORDINALS:
            return ORDINALS[w]
        m2 = re.match(r'(\d+)', w)
        if m2:
            return int(m2.group(1))
    for w, n in ORDINALS.items():
        if re.search(r'\b' + w + r'\b', t):
            return n
    return None


def decode_image(b64):
    data = base64.b64decode(b64)
    try:
        from PIL import Image
        im = Image.open(io.BytesIO(data))
        if im.mode in ('I;16', 'I;16B', 'I;16L', 'I', 'F'):
            return np.array(im).astype(np.float32)
        if im.mode == 'L':
            return np.array(im)
        if im.mode != 'RGB':
            im = im.convert('RGB')
        return np.array(im)
    except ImportError:
        from pngfb import _png_decode_fallback
        return _png_decode_fallback(data)


def reply_json(res):
    for b in (res or {}).get('content', []) or []:
        if b.get('type') == 'text':
            try:
                return json.loads(b.get('text') or '{}')
            except Exception:
                continue
    return {}


class Robot:
    def __init__(self, ctx, log):
        self.ctx, self.log = ctx, log
        self.j = {}
        self.state = None
        self.front = self.wrist = self.fdepth = None
        self.ended = False
        self.steps = 0
        self.remaining = None
        self.t_call = []

    def ingest(self, res):
        j = reply_json(res)
        self.j = j
        content = res.get('content', []) or []
        st = j.get('state')
        if isinstance(st, list) and len(st) >= 3:
            self.state = np.array(st, float)
        att = j.get('attachments') or []
        for a in att:
            try:
                idx = int(a['content_index'])
                b = content[idx]
                im = decode_image(b['data'])
                if a.get('camera') == 'front' and a.get('kind') == 'rgb':
                    self.front = im
                elif a.get('camera') == 'wrist' and a.get('kind') == 'rgb':
                    self.wrist = im
                elif a.get('camera') == 'front' and a.get('kind') == 'depth':
                    self.fdepth = (im if im.ndim == 2 else im[..., 0]).astype(np.float32)
            except Exception as e:
                self.log('attach decode fail', repr(e))
        if not att:
            ims = [decode_image(b['data']) for b in content if b.get('type') == 'image']
            if ims:
                self.front = ims[0]
        if j.get('episode_ended'):
            self.ended = True
        lim = j.get('episode_limits') or {}
        if 'remaining_episode_steps' in lim:
            self.remaining = lim['remaining_episode_steps']
        return j

    @property
    def tcp(self):
        return None if self.state is None else self.state[:3]

    @property
    def fingers(self):
        return None if self.state is None or len(self.state) < 8 else self.state[6:8]

    def observe(self):
        return self.ingest(self.ctx.call('plus_observe'))

    def step(self, row):
        row = [float(max(-1.0, min(1.0, x))) for x in row]
        t0 = time.time()
        res = self.ctx.call('plus_step', actions=[row])
        self.t_call.append(time.time() - t0)
        self.steps += 1
        return self.ingest(res)

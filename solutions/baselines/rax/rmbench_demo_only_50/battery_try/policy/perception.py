"""Parsing MCP replies and image perception (head camera)."""
import base64
import io
import json
import math
import numpy as np

try:
    from PIL import Image
except Exception:  # pragma: no cover
    Image = None

# ---------------------------------------------------------------- reply parsing

def reply_json(reply):
    """Merge all JSON text blocks (first one wins on key clashes)."""
    out = {}
    texts = []
    if isinstance(reply, dict):
        if isinstance(reply.get('structuredContent'), dict):
            out.update(reply['structuredContent'])
        for b in reply.get('content', []) or []:
            if isinstance(b, dict) and b.get('type') == 'text':
                t = b.get('text', '')
                texts.append(t)
                try:
                    j = json.loads(t)
                except Exception:
                    continue
                if isinstance(j, dict):
                    for k, v in j.items():
                        out.setdefault(k, v)
    out.setdefault('_texts', texts)
    return out


def _walk(obj, path=()):
    yield path, obj
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _walk(v, path + (str(k),))
    elif isinstance(obj, (list, tuple)):
        if len(obj) <= 64 or not all(isinstance(x, (int, float)) for x in obj[:64]):
            for i, v in enumerate(obj[:200]):
                yield from _walk(v, path + (str(i),))


def _is_num_list(v, n=None):
    return (isinstance(v, (list, tuple)) and (n is None or len(v) == n) and len(v) > 0
            and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v))


def find_flag(j, names):
    for path, v in _walk(j):
        if path and path[-1] in names and isinstance(v, bool):
            return v
    return None


def find_value(j, names):
    for path, v in _walk(j):
        if path and path[-1] in names and not isinstance(v, (dict, list)):
            return v
    return None


def find_state(j):
    """Return 14-vector [l_pos3, l_rotvec3, l_grip, r_pos3, r_rotvec3, r_grip] or None."""
    cands = []
    for path, v in _walk(j):
        if _is_num_list(v, 14):
            key = '/'.join(path).lower()
            score = 0
            if 'state' in key or 'proprio' in key:
                score += 2
            if any(w in key for w in ('action', 'layout', 'limit', 'exec', 'command', 'row', 'delta', 'target')):
                score -= 3
            g1, g2 = v[6], v[13]
            if not (-0.2 <= g1 <= 1.5 and -0.2 <= g2 <= 1.5):
                score -= 2
            if not all(abs(x) < 10 for x in v):
                score -= 5
            cands.append((score, path, [float(x) for x in v]))
    if cands:
        cands.sort(key=lambda c: -c[0])
        return np.array(cands[0][2]), '/'.join(cands[0][1])
    # dict form: {left: {position, orientation/axis_angle, gripper}, right: {...}}
    for path, v in _walk(j):
        if isinstance(v, dict):
            keys = {k.lower(): k for k in v}
            lk = next((keys[k] for k in keys if k.startswith('left')), None)
            rk = next((keys[k] for k in keys if k.startswith('right')), None)
            if lk and rk and isinstance(v[lk], dict) and isinstance(v[rk], dict):
                arms = []
                for a in (v[lk], v[rk]):
                    pos = rv = g = None
                    for k2, x in a.items():
                        kl = k2.lower()
                        if _is_num_list(x, 3) and ('pos' in kl or kl in ('xyz', 'p')):
                            pos = x
                        elif _is_num_list(x, 3) and ('rot' in kl or 'axis' in kl or 'ori' in kl):
                            rv = x
                        elif isinstance(x, (int, float)) and 'grip' in kl:
                            g = x
                        elif _is_num_list(x, 1) and 'grip' in kl:
                            g = x[0]
                    if pos is None or rv is None:
                        break
                    arms.append(list(pos) + list(rv) + [g if g is not None else 0.0])
                if len(arms) == 2:
                    return np.array(arms[0] + arms[1], dtype=float), '/'.join(path)
    return None, None


# ---------------------------------------------------------------- images

def _decode_image(data_b64):
    raw = base64.b64decode(data_b64)
    if Image is None:
        return None
    im = Image.open(io.BytesIO(raw))
    im.load()
    return im


def reply_images(reply):
    """List of (label, np.ndarray RGB uint8) for colour images, in block order."""
    out = []
    last_text = ''
    blocks = reply.get('content', []) if isinstance(reply, dict) else []
    for b in blocks or []:
        if not isinstance(b, dict):
            continue
        t = b.get('type')
        data = None
        mime = ''
        if t == 'text':
            last_text = b.get('text', '')[:300]
            continue
        if t == 'image':
            data, mime = b.get('data'), b.get('mimeType', '')
        elif t == 'resource' and isinstance(b.get('resource'), dict):
            r = b['resource']
            if r.get('blob') and str(r.get('mimeType', '')).startswith('image'):
                data, mime = r['blob'], r.get('mimeType', '')
                last_text = str(r.get('uri', '')) + ' ' + last_text
        if not data:
            continue
        try:
            im = _decode_image(data)
        except Exception:
            continue
        if im is None:
            continue
        label = ' '.join(str(b.get(k, '')) for k in ('name', 'camera', 'annotations', 'uri')) + ' ' + last_text
        if im.mode in ('RGB', 'RGBA', 'P', 'L') and im.mode != 'L':
            arr = np.asarray(im.convert('RGB'))
            out.append((label.lower(), arr))
        last_text = ''
    return out


def _std_size(a):
    if a is None or a.shape[:2] == (240, 320) or Image is None:
        return a
    return np.asarray(Image.fromarray(a).resize((320, 240), Image.BILINEAR))


TRANSFORMS = ('none', 'rot180', 'flipud', 'fliplr')


def apply_tf(a, tf):
    if a is None or tf == 'none':
        return a
    if tf == 'rot180':
        return np.ascontiguousarray(a[::-1, ::-1])
    if tf == 'flipud':
        return np.ascontiguousarray(a[::-1])
    if tf == 'fliplr':
        return np.ascontiguousarray(a[:, ::-1])
    return a


def raw_uv(u, v, tf, W=320, H=240):
    """Map normalised-image pixel back to the raw image pixel."""
    if tf == 'rot180':
        return W - 1 - u, H - 1 - v
    if tf == 'flipud':
        return u, H - 1 - v
    if tf == 'fliplr':
        return W - 1 - u, v
    return u, v


def pick_head(images, cam_order=None, tf='none'):
    a = _pick_head(images, cam_order)
    return apply_tf(_std_size(a), tf)


def best_transform(img):
    """Which image transform makes the baseline needle appear where it is in the demos."""
    if img is None:
        return 'none', (0, 0)
    best = ('none', needle_counts(_std_size(img)))
    for tf in TRANSFORMS[1:]:
        c = needle_counts(apply_tf(_std_size(img), tf))
        if c[0] > best[1][0] + 4:
            best = (tf, c)
    return best


def _pick_head(images, cam_order=None):
    """Choose the head RGB image."""
    if not images:
        return None
    rgb = [(l, a) for l, a in images if a.ndim == 3 and a.shape[2] == 3]
    for l, a in rgb:
        if 'head' in l and 'depth' not in l and 'wrist' not in l:
            return a
    # pick the image that best looks like the demo head view (needle region)
    best, bs = None, -1
    for l, a in rgb:
        sc = max(sum(needle_counts(apply_tf(_std_size(a), tf))) for tf in TRANSFORMS)
        if sc > bs:
            best, bs = a, sc
    if bs >= 8:
        return best
    # camera order from metadata (e.g. ['head','left_wrist','right_wrist'])
    if cam_order and 'head' in cam_order and len(rgb) >= len(cam_order):
        return rgb[cam_order.index('head')][1]
    return rgb[0][1]


# ---------------------------------------------------------------- needle

def red_mask(im):
    a = im.astype(np.int32)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    return (r > 140) & (r - g > 20) & (r - b > 20)


# Fixed head-camera regions (all 49 demos identical): baseline needle points up,
# success needle points left.
UP_BOX = (80, 93, 166, 177)     # rows y0:y1, cols x0:x1
LEFT_BOX = (91, 100, 152, 168)


def needle_counts(im):
    if im is None or im.shape[0] < 120 or im.shape[1] < 200:
        return (0, 0)
    m = red_mask(im)
    y0, y1, x0, x1 = UP_BOX
    up = int(m[y0:y1, x0:x1].sum())
    y0, y1, x0, x1 = LEFT_BOX
    left = int(m[y0:y1, x0:x1].sum())
    return (up, left)


class NeedleJudge:
    """Judge needle rotation against a baseline taken at episode start."""

    def __init__(self, base_img):
        self.fixed_ok = False
        self.base_mask = None
        self.region = None
        if base_img is None:
            return
        up, left = needle_counts(base_img)
        self.base_counts = (up, left)
        self.fixed_ok = up >= 6 and left <= 2
        # generic: red pixels in the centre-top area
        m = red_mask(base_img)
        H, W = m.shape
        y0, y1, x0, x1 = int(H * 0.15), int(H * 0.6), int(W * 0.3), int(W * 0.7)
        sub = m[y0:y1, x0:x1]
        ys, xs = np.nonzero(sub)
        if len(xs) >= 4:
            cy, cx = int(np.median(ys)) + y0, int(np.median(xs)) + x0
            ry0, ry1, rx0, rx1 = max(cy - 18, 0), min(cy + 18, H), max(cx - 22, 0), min(cx + 22, W)
            self.region = (ry0, ry1, rx0, rx1)
            bm = m[ry0:ry1, rx0:rx1]
            # dilate by 1
            d = bm.copy()
            d[1:, :] |= bm[:-1, :]; d[:-1, :] |= bm[1:, :]
            d[:, 1:] |= bm[:, :-1]; d[:, :-1] |= bm[:, 1:]
            self.base_mask = d
            self.base_n = int(bm.sum())

    def judge(self, img):
        """Return ('rotated'|'base'|'unknown', info)."""
        if img is None:
            return 'unknown', {}
        up, left = needle_counts(img)
        info = {'up': up, 'left': left}
        if self.fixed_ok:
            if left >= 6 and left > 1.5 * up:
                return 'rotated', info
            if up >= 6 and up > 1.5 * left:
                return 'base', info
        if self.base_mask is not None:
            ry0, ry1, rx0, rx1 = self.region
            m = red_mask(img)[ry0:ry1, rx0:rx1]
            n = int(m.sum())
            ov = int((m & self.base_mask).sum())
            info.update({'gen_n': n, 'gen_overlap': ov})
            if n >= 5:
                frac = ov / n
                if frac < 0.35:
                    return 'rotated', info
                if frac > 0.7:
                    return 'base', info
        if self.fixed_ok and (up + left) >= 4:
            return ('rotated' if left > up else 'base'), info
        return 'unknown', info


# ---------------------------------------------------------------- batteries

def blue_mask(im):
    a = im.astype(np.int32)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    return (b > 120) & (b - r > 40) & (b - g > 10)


def components(mask, min_px=15):
    """4-connected components -> list of dict(n, u, v, xs, ys, bbox)."""
    try:
        from scipy import ndimage
        lab, n = ndimage.label(mask)
        comps = []
        for j in range(1, n + 1):
            ys, xs = np.nonzero(lab == j)
            if len(xs) >= min_px:
                comps.append(_comp(xs, ys))
        return comps
    except Exception:
        pass
    H, W = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    comps = []
    for y0 in range(H):
        for x0 in range(W):
            if mask[y0, x0] and not seen[y0, x0]:
                stack = [(y0, x0)]
                seen[y0, x0] = True
                xs, ys = [], []
                while stack:
                    y, x = stack.pop()
                    xs.append(x); ys.append(y)
                    for yy, xx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                        if 0 <= yy < H and 0 <= xx < W and mask[yy, xx] and not seen[yy, xx]:
                            seen[yy, xx] = True
                            stack.append((yy, xx))
                if len(xs) >= min_px:
                    comps.append(_comp(np.array(xs), np.array(ys)))
    return comps


def _comp(xs, ys):
    return {'n': int(len(xs)), 'u': float(xs.mean()), 'v': float(ys.mean()),
            'xs': xs, 'ys': ys, 'bbox': (int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max()))}


def find_batteries(im):
    """Largest blue blob on the left (u<150) and right (u>175) of the head image."""
    comps = components(blue_mask(im), min_px=25)
    W = im.shape[1]
    left = [c for c in comps if c['u'] < W * 0.47]
    right = [c for c in comps if c['u'] > W * 0.55]
    L = max(left, key=lambda c: c['n']) if left else None
    R = max(right, key=lambda c: c['n']) if right else None
    return L, R, comps


def blob_present(im, ref, frac=0.5):
    """Is there still a blue blob where `ref` was?"""
    if im is None or ref is None:
        return False, 0
    x0, x1, y0, y1 = ref['bbox']
    m = blue_mask(im)[max(y0 - 3, 0):y1 + 4, max(x0 - 3, 0):x1 + 4]
    n = int(m.sum())
    return n >= frac * ref['n'], n


def pix2grasp(model, arm, u, v):
    W = np.array(model[arm])
    X = np.array([1.0, u, v, u * u, u * v, v * v])
    return X @ W

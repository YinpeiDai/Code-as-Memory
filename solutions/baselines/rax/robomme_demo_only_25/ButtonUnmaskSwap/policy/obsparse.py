"""Defensive parsing of MCP observation / step replies (format not seen offline)."""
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

HERE = os.path.dirname(os.path.abspath(__file__))


def _load_ref(name):
    try:
        if name.endswith('.npy'):
            return np.load(os.path.join(HERE, name)).astype(np.float32)
        im = np.asarray(Image.open(os.path.join(HERE, name)).convert('RGB')).astype(np.float32)
        return im
    except Exception:
        return None


REF_FRONT = _load_ref('ref_front.png')
REF_WRIST = _load_ref('ref_wrist.png')
REF_FDEPTH = _load_ref('ref_front_depth.npy')


def decode_image_bytes(data):
    """bytes -> numpy array (HxWx3 uint8 or HxW numeric)."""
    if data[:6] == b'\x93NUMPY':
        return np.load(io.BytesIO(data), allow_pickle=False)
    im = Image.open(io.BytesIO(data))
    im.load()
    if im.mode in ('I;16', 'I;16B', 'I;16L', 'I', 'F'):
        return np.array(im)
    if im.mode in ('L', 'P', '1'):
        if im.mode == 'P':
            im = im.convert('RGB')
            return np.asarray(im)
        return np.asarray(im)
    if im.mode == 'LA':
        return np.asarray(im)[..., 0]
    return np.asarray(im.convert('RGB'))


def _try_b64(s):
    try:
        if len(s) < 64:
            return None
        if s.startswith('data:'):
            s = s.split(',', 1)[1]
        b = base64.b64decode(s, validate=False)
        return decode_image_bytes(b)
    except Exception:
        return None


def walk(obj, path=()):
    yield path, obj
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from walk(v, path + (str(k),))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from walk(v, path + (str(i),))


def _is_num_list(v, n=None):
    if not isinstance(v, list) or not v:
        return False
    if n is not None and len(v) != n:
        return False
    return all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v)


class Obs:
    def __init__(self):
        self.meta = {}
        self.texts = []
        self.rgb = {}      # cam -> HxWx3 uint8
        self.depth = {}    # cam -> HxW float metres
        self.calib = {}    # cam -> {'K':..., 'E_w2c':...}
        self.state = None
        self.step_id = None
        self.instruction = None
        self.ended = False
        self.success = None
        self.raw_images = []
        self.notes = []

    def summary(self):
        return {'step_id': self.step_id, 'state': None if self.state is None else [round(float(x), 4) for x in self.state],
                'rgb': {k: list(v.shape) for k, v in self.rgb.items()},
                'depth': {k: list(v.shape) for k, v in self.depth.items()},
                'ended': self.ended, 'success': self.success, 'notes': self.notes[-6:]}


def _cam_from_label(label):
    if not label:
        return None
    l = label.lower()
    if 'wrist' in l or 'hand' in l:
        return 'wrist'
    if 'front' in l or 'third' in l or 'base' in l or 'agentview' in l:
        return 'front'
    return None


def _kind_from_label(label):
    if not label:
        return None
    l = label.lower()
    if 'depth' in l:
        return 'depth'
    if 'rgb' in l or 'color' in l or 'colour' in l:
        return 'rgb'
    return None


def _similarity_cam(arr):
    """classify an RGB image as front or wrist by similarity to references (also 180-deg flipped)."""
    try:
        a = arr.astype(np.float32)
        if a.shape != (256, 256, 3):
            a = np.asarray(Image.fromarray(arr).resize((256, 256))).astype(np.float32)
        def d(ref):
            if ref is None:
                return 1e9
            return min(np.abs(a - ref).mean(), np.abs(a[::-1, ::-1] - ref).mean())
        df = d(REF_FRONT); dw = d(REF_WRIST)
        return ('front' if df <= dw else 'wrist'), df, dw
    except Exception:
        return None, None, None


def _depth_to_m(d):
    d = np.asarray(d).astype(np.float64)
    if d.ndim == 3:
        d = d[..., 0]
    finite = d[np.isfinite(d) & (d > 0)]
    if finite.size == 0:
        return d
    med = np.median(finite)
    if med > 20:  # millimetres
        d = d / 1000.0
    d[~np.isfinite(d)] = 0
    return d


def _depth_cam(dm):
    if REF_FDEPTH is None or dm.shape != REF_FDEPTH.shape:
        return None
    ref = REF_FDEPTH / 1000.0
    best = 9.0
    for cand in (dm, dm[::-1, ::-1]):
        m = (cand > 0) & (ref > 0)
        if m.sum() < 1000:
            continue
        best = min(best, float(np.median(np.abs(cand[m] - ref[m]))))
    if best > 8:
        return None
    return 'front' if best < 0.02 else 'wrist'


def parse_reply(reply):
    o = Obs()
    if not isinstance(reply, dict):
        o.notes.append('reply not dict')
        return o
    content = reply.get('content') or []
    labels = []  # label context for images
    pending_label = None
    metas = []
    if 'structuredContent' in reply and isinstance(reply['structuredContent'], dict):
        metas.append(reply['structuredContent'])
    for blk in content:
        t = blk.get('type')
        if t == 'text':
            txt = blk.get('text', '')
            o.texts.append(txt)
            try:
                j = json.loads(txt)
                if isinstance(j, dict):
                    metas.append(j)
                pending_label = None
            except Exception:
                pending_label = txt[:200]
        elif t == 'image':
            try:
                arr = decode_image_bytes(base64.b64decode(blk.get('data', '')))
                lab = pending_label
                ann = blk.get('annotations') or blk.get('_meta') or blk.get('meta')
                if ann:
                    lab = (lab or '') + ' ' + json.dumps(ann)
                o.raw_images.append((arr, lab, blk.get('mimeType')))
            except Exception as e:
                o.notes.append('img decode fail %s' % e)
        elif t == 'resource':
            res = blk.get('resource') or {}
            lab = (res.get('uri') or '') + ' ' + (res.get('name') or '')
            if 'blob' in res:
                try:
                    arr = decode_image_bytes(base64.b64decode(res['blob']))
                    o.raw_images.append((arr, lab, res.get('mimeType')))
                except Exception as e:
                    o.notes.append('resource decode fail %s' % e)
            elif 'text' in res:
                try:
                    j = json.loads(res['text'])
                    if isinstance(j, dict):
                        metas.append(j)
                except Exception:
                    pass
    meta = {}
    for m in metas:
        meta.update(m)
    o.meta = meta
    _parse_meta(o, meta)
    # images listed in metadata order (e.g. "images": [{"camera": "front", "kind": "rgb"}, ...])
    order_labels = []
    for path, v in walk(meta):
        if isinstance(v, dict):
            cam = None; kind = None
            for kk in ('camera', 'cam', 'name', 'view', 'sensor'):
                if isinstance(v.get(kk), str):
                    cam = cam or _cam_from_label(v[kk])
                    kind = kind or _kind_from_label(v[kk])
            for kk in ('kind', 'type', 'modality', 'channel', 'role'):
                if isinstance(v.get(kk), str):
                    kind = kind or _kind_from_label(v[kk])
            if cam and kind and not any(isinstance(x, (dict, list)) and len(str(x)) > 5000 for x in v.values()):
                order_labels.append((cam, kind))
    # assign raw images
    rgb_imgs = []
    depth_imgs = []
    for idx, (arr, lab, mime) in enumerate(o.raw_images):
        cam = _cam_from_label(lab); kind = _kind_from_label(lab)
        if (cam is None or kind is None) and len(order_labels) == len(o.raw_images):
            cam = cam or order_labels[idx][0]; kind = kind or order_labels[idx][1]
        if kind is None:
            kind = 'rgb' if (arr.ndim == 3 and arr.shape[-1] == 3 and arr.dtype == np.uint8) else 'depth'
        if kind == 'rgb' and arr.ndim == 2:
            kind = 'depth'
        if kind == 'rgb' and arr.ndim == 3 and arr.shape[-1] == 3:
            rgb_imgs.append((arr, cam))
        else:
            depth_imgs.append((arr, cam))
    sims = [_similarity_cam(arr) for arr, cam in rgb_imgs]
    unl = [i for i, (arr, cam) in enumerate(rgb_imgs) if cam is None]
    if len(rgb_imgs) >= 2 and len(unl) == len(rgb_imgs) and all(sm[1] is not None for sm in sims):
        # relative assignment: most front-like image is front, next is wrist
        order = sorted(range(len(rgb_imgs)), key=lambda i: sims[i][1] - sims[i][2])
        rgb_imgs = [(rgb_imgs[i][0], 'front' if k == 0 else ('wrist' if k == 1 else None)) for k, i in enumerate(order)]
        sims = [sims[i] for i in order]
    for (arr, cam), (scam, df, dw) in zip(rgb_imgs, sims):
        if cam is None:
            cam = scam
        elif scam is not None and scam != cam:
            o.notes.append('rgb label %s but similarity says %s (df=%.1f dw=%.1f)' % (cam, scam, df, dw))
            cam = scam if abs(df - dw) > 15 else cam
        if cam and cam not in o.rgb:
            o.rgb[cam] = np.ascontiguousarray(arr[..., :3]).astype(np.uint8)
    for arr, cam in depth_imgs:
        dm = _depth_to_m(arr)
        scam = _depth_cam(dm)
        cam = scam or cam
        if cam and cam not in o.depth:
            o.depth[cam] = dm
    # depth embedded in JSON
    for path, v in walk(meta):
        key = '/'.join(path).lower()
        if 'depth' in key and path:
            arr = None
            if isinstance(v, list) and v and isinstance(v[0], list) and len(v) >= 64:
                try:
                    arr = np.array(v, dtype=np.float64)
                except Exception:
                    arr = None
            elif isinstance(v, str):
                if len(v) > 200:
                    arr = _try_b64(v)
                elif re.search(r'\.(png|npy|npz|tiff?)$', v):
                    for base in ('', '/workspace'):
                        p = os.path.join(base, v) if base else v
                        if os.path.exists(p):
                            try:
                                if p.endswith('.npy'):
                                    arr = np.load(p)
                                elif p.endswith('.npz'):
                                    z = np.load(p); arr = z[list(z.keys())[0]]
                                else:
                                    arr = np.array(Image.open(p))
                            except Exception:
                                arr = None
                            break
            if arr is not None and arr.ndim >= 2 and min(arr.shape[:2]) >= 64:
                dm = _depth_to_m(arr)
                cam = _cam_from_label(key) or _depth_cam(dm)
                if cam and cam not in o.depth:
                    o.depth[cam] = dm
                    o.notes.append('depth %s from json %s' % (cam, key))
    # calibration
    for path, v in walk(meta):
        key = '/'.join(path).lower()
        cam = _cam_from_label(key)
        if not cam or not isinstance(v, list):
            continue
        try:
            a = np.array(v, dtype=np.float64)
        except Exception:
            continue
        leaf = path[-1].lower() if path else ''
        if a.shape == (3, 3) and ('intr' in leaf or leaf in ('k', 'camera_matrix')):
            o.calib.setdefault(cam, {})['K'] = a
        elif a.shape in ((3, 4), (4, 4)) and ('extr' in leaf or 'pose' in leaf or 'world' in leaf or 'cam' in leaf):
            o.calib.setdefault(cam, {})[leaf] = a
    return o


def _parse_meta(o, meta):
    # step id
    for k in ('observation_step_id', 'step_id', 'stepId', 'step'):
        v = meta.get(k)
        if isinstance(v, int):
            o.step_id = v
            break
    if o.step_id is None:
        for path, v in walk(meta):
            if path and path[-1] in ('observation_step_id', 'step_id') and isinstance(v, int):
                o.step_id = v
                break
    # instruction
    for path, v in walk(meta):
        if isinstance(v, str) and 'hiding the' in v and 'cube' in v:
            o.instruction = v
            break
    # state: prefer explicit keys
    cands = []
    for path, v in walk(meta):
        if not path:
            continue
        leaf = path[-1].lower()
        joined = '/'.join(path).lower()
        if _is_num_list(v, 8) and any(s in joined for s in ('state', 'proprio')):
            cands.append((0, v))
        elif _is_num_list(v, 8):
            cands.append((2, v))
    if cands:
        cands.sort(key=lambda c: c[0])
        o.state = np.array(cands[0][1], dtype=np.float64)
    else:
        # maybe dict of named parts
        pos = ori = fing = None
        for path, v in walk(meta):
            if not path:
                continue
            joined = '/'.join(path).lower()
            if _is_num_list(v, 6) and pos is None and any(s in path[-1].lower() for s in ('pose', 'tcp', 'eef', 'ee')) and 'cam' not in joined:
                pos = v[:3]; ori = v[3:6]
            elif _is_num_list(v, 7) and pos is None and any(s in path[-1].lower() for s in ('state', 'proprio')):
                pos = v[:3]; ori = v[3:6]; fing = [v[6], v[6]]
            elif _is_num_list(v, 3) and pos is None and ('pos' in path[-1].lower()) and 'cam' not in joined:
                pos = v
            elif _is_num_list(v, 3) and ori is None and any(s in path[-1].lower() for s in ('rot', 'ori', 'axis', 'angle')) and 'cam' not in joined:
                ori = v
            elif _is_num_list(v, 2) and fing is None and any(s in path[-1].lower() for s in ('finger', 'grip')):
                fing = v
        if pos is not None:
            o.state = np.array(list(pos) + list(ori or [np.pi, 0, 0]) + list(fing or [np.nan, np.nan]), dtype=np.float64)
    # ended / success
    for path, v in walk(meta):
        if not path:
            continue
        leaf = path[-1].lower()
        if leaf == 'episode_ended' and v is True:
            o.ended = True
        if leaf in ('task_complete', 'success', 'is_success') and isinstance(v, bool):
            o.success = v if o.success is None else (o.success or v)

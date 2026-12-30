"""Defensive parsing of MCP replies (formats never observed live: be generous)."""
import base64
import io
import json
import os
import re

import numpy as np

from geometry import euler_xyz_to_R as _eul_ext, quat_wxyz_to_R, panda_fk, rx, ry, rz

CONV = {'euler_intrinsic': False, 'rot': 'axisangle'}   # live docs: state orientation is axis-angle


def axisangle_to_R(v):
    v = np.asarray(v, float)
    ang = float(np.linalg.norm(v))
    if ang < 1e-9:
        return np.eye(3)
    k = v / ang
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


def rot3(vec, key=''):
    key = (key or '').lower()
    if re.search(r'(euler|rpy|roll)', key):
        return euler_xyz_to_R(*vec)
    if re.search(r'(axis|rotvec|angle|aa)', key):
        return axisangle_to_R(vec)
    if CONV['rot'] == 'euler':
        return euler_xyz_to_R(*vec)
    return axisangle_to_R(vec)


def euler_xyz_to_R(r, p, y):
    if CONV['euler_intrinsic']:
        return rx(r) @ ry(p) @ rz(y)
    return _eul_ext(r, p, y)

_HERE = os.path.dirname(os.path.abspath(__file__))
try:
    FRONT_REF = np.load(os.path.join(_HERE, 'front_ref64.npy')).astype(np.float32)
except Exception:  # pragma: no cover
    FRONT_REF = None


def small64(img):
    img = np.asarray(img)
    if img.shape[0] != 256 or img.shape[1] != 256:
        from PIL import Image
        img = np.asarray(Image.fromarray(img[..., :3].astype(np.uint8)).resize((256, 256)))
    return img[..., :3].astype(np.float32).reshape(64, 4, 64, 4, 3).mean(axis=(1, 3))


def front_score(img):
    """Mean abs difference to the static front-view reference (front ~3-13, wrist >25)."""
    if FRONT_REF is None:
        return 0.0
    try:
        return float(np.abs(small64(img) - FRONT_REF).mean())
    except Exception:
        return 999.0


FLIP_STATE = {'flip': None}


def maybe_unflip(a):
    """If images arrive rotated by 180 deg relative to the demos, undo it (decided once, from a
    front-looking image)."""
    if FLIP_STATE['flip'] is None:
        s0, s1 = front_score(a), front_score(a[::-1, ::-1])
        if s0 < 22:
            FLIP_STATE['flip'] = False
        elif s1 < 22 and s1 < s0 - 8:
            FLIP_STATE['flip'] = True
    if FLIP_STATE['flip']:
        return np.ascontiguousarray(a[::-1, ::-1])
    return a


def decode_image_bytes(data):
    from PIL import Image
    im = Image.open(io.BytesIO(data))
    im.load()
    return im


def blocks_of(reply):
    if isinstance(reply, dict):
        c = reply.get('content')
        if isinstance(c, list):
            return c
    if isinstance(reply, list):
        return reply
    return []


def split_reply(reply):
    """-> (meta dict merged from text blocks, list of (PIL image, block-index, block))"""
    meta = {}
    texts = []
    images = []
    for i, b in enumerate(blocks_of(reply)):
        if not isinstance(b, dict):
            continue
        t = b.get('type')
        if t == 'text':
            txt = b.get('text', '')
            texts.append(txt)
            try:
                j = json.loads(txt)
                if isinstance(j, dict):
                    for k, v in j.items():
                        meta.setdefault(k, v)
                elif isinstance(j, list):
                    meta.setdefault('_list', j)
            except Exception:
                pass
        elif t == 'image' and b.get('data'):
            try:
                im = decode_image_bytes(base64.b64decode(b['data']))
                images.append((im, i, {k: v for k, v in b.items() if k != 'data'}))
            except Exception:
                pass
        elif t == 'resource':
            r = b.get('resource') or {}
            if r.get('blob') and str(r.get('mimeType', '')).startswith('image'):
                try:
                    im = decode_image_bytes(base64.b64decode(r['blob']))
                    images.append((im, i, {k: v for k, v in r.items() if k != 'blob'}))
                except Exception:
                    pass
    if isinstance(reply, dict) and isinstance(reply.get('structuredContent'), dict):
        for k, v in reply['structuredContent'].items():
            meta.setdefault(k, v)
    meta['_texts'] = texts
    return meta, images


def walk(obj, path=()):
    """Yield (path tuple, value) for every node."""
    yield path, obj
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from walk(v, path + (str(k),))
    elif isinstance(obj, list) and len(obj) < 5000:
        for i, v in enumerate(obj):
            yield from walk(v, path + (str(i),))


def numeric_list(v):
    if isinstance(v, (list, tuple)) and v and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
        return [float(x) for x in v]
    return None


def find_bool(meta, names):
    for p, v in walk(meta):
        if p and p[-1] in names and isinstance(v, bool):
            return v
    return None


def find_instruction(meta):
    best = None
    for p, v in walk(meta):
        if isinstance(v, str) and re.search(r'\bcube\b', v) and re.search(r'target', v):
            if best is None or (p and 'instruction' in p[-1].lower()):
                best = v
    return best


ORD = {'first': 1, 'second': 2, 'third': 3, 'fourth': 4, 'fifth': 5, 'sixth': 6, '1st': 1, '2nd': 2,
       '3rd': 3, '4th': 4, '5th': 5, 'last': -1}


def parse_instruction(text):
    color, nth = None, None
    if text:
        t = text.lower()
        m = re.search(r'\b(red|green|blue)\s+cube', t)
        if m:
            color = m.group(1)
        m = re.search(r'\b(first|second|third|fourth|fifth|sixth|1st|2nd|3rd|4th|5th|last)\s+target', t)
        if m:
            nth = ORD[m.group(1)]
    return color, nth


# ----------------------------------------------------------------------------- state
def _named_state(meta):
    """Collect name->value from (layout, vector) pairs and from dict fields."""
    named = {}
    vectors = {}
    layouts = {}
    for p, v in walk(meta):
        key = '.'.join(p).lower()
        nl = numeric_list(v)
        if nl is not None and not re.search(r'(layout|slices|spec|schema|shape|limits?|bounds|range|low|high|calib|intrinsic|extrinsic|_k$|\bk$)', key):
            vectors[key] = nl
        if isinstance(v, list) and v and all(isinstance(x, str) for x in v):
            layouts[key] = [x.lower() for x in v]
        if isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
            # layout given as list of {name, size/start}
            names = []
            ok = True
            for x in v:
                nm = x.get('name') or x.get('key') or x.get('field')
                size = x.get('size') or x.get('dim') or x.get('length') or x.get('len') or 1
                if not isinstance(nm, str) or not isinstance(size, int):
                    ok = False
                    break
                if size == 1:
                    names.append(nm.lower())
                else:
                    names += ['%s[%d]' % (nm.lower(), i) for i in range(size)]
            if ok and names:
                layouts[key] = names
    # string layouts: "x, y, z, ..." / "x y z"
    for p, v in walk(meta):
        if isinstance(v, str) and p and re.search(r'(layout|names|fields|order)', p[-1].lower()):
            parts = [x for x in re.split(r'[\s,;|]+', v.strip().lower()) if x]
            if len(parts) >= 3:
                layouts['.'.join(p).lower()] = parts
    # dict layouts: name -> [start, end] / {start, size}/{offset,length} / size (ordered)
    for p, v in walk(meta):
        if not (isinstance(v, dict) and p and re.search(r'(layout|slices|spec|schema)', p[-1].lower())):
            continue
        spans = {}
        pos_ = 0
        for k, x in v.items():
            if isinstance(x, (list, tuple)) and len(x) == 2 and all(isinstance(y, int) for y in x):
                spans[k.lower()] = (x[0], x[1])
            elif isinstance(x, dict):
                st = x.get('start', x.get('offset', x.get('begin')))
                sz = x.get('size', x.get('length', x.get('dim', x.get('len'))))
                en = x.get('end', x.get('stop'))
                if isinstance(st, int) and isinstance(sz, int):
                    spans[k.lower()] = (st, st + sz)
                elif isinstance(st, int) and isinstance(en, int):
                    spans[k.lower()] = (st, en)
                elif isinstance(sz, int):
                    spans[k.lower()] = (pos_, pos_ + sz)
                    pos_ += sz
            elif isinstance(x, int) and not isinstance(x, bool):
                spans[k.lower()] = (pos_, pos_ + x)
                pos_ += x
        if spans:
            end = max(b for a, b in spans.values())
            for vk, vec in list(vectors.items()):
                if len(vec) == end:
                    for nm, (a, b) in spans.items():
                        vectors.setdefault(nm, vec[a:b])
                        if b - a == 1:
                            named.setdefault(nm, vec[a])
                    break
    # nested scalar dicts: {"tcp": {"x": .., "y": ..}}
    for p, v in walk(meta):
        if isinstance(v, dict) and p:
            sc = {k.lower(): float(x) for k, x in v.items() if isinstance(x, (int, float)) and not isinstance(x, bool)}
            if len(sc) >= 3:
                par = p[-1].lower()
                for k, x in sc.items():
                    named.setdefault(par + '_' + k, x)
                    named.setdefault(k, x)
    # pair layouts with equally long vectors
    for lk, names in layouts.items():
        for vk, vec in vectors.items():
            if len(vec) == len(names):
                for n, x in zip(names, vec):
                    named.setdefault(n, x)
    return named, vectors, layouts


def _group(named, prefixes, comps):
    for pre in prefixes:
        vals = []
        for c in comps:
            hit = None
            for cand in (pre + c, pre + '_' + c, pre + '.' + c, pre + '/' + c):
                if cand in named:
                    hit = named[cand]
                    break
            if hit is None:
                break
            vals.append(hit)
        if len(vals) == len(comps):
            return vals
        # indexed form pre[i]
        idx = [named.get('%s[%d]' % (pre, i)) for i in range(len(comps))]
        if all(x is not None for x in idx):
            return idx
    return None


def parse_state(meta, log=None):
    """Return dict(pos, R, fingers, joints, source) or None."""
    named, vectors, layouts = _named_state(meta)
    out = {}
    # --- joints ---
    joints = None
    for k, vec in vectors.items():
        last = k.split('.')[-1]
        if re.search(r'(joint|qpos)', last) and not re.search(r'(vel|action|target|limit)', last) and len(vec) >= 7:
            joints = vec[:7]
            break
    if joints is None:
        j = _group(named, ['joint', 'joints', 'qpos', 'q'], [str(i) for i in range(7)])
        if j is None:
            j = _group(named, ['joint', 'joints', 'qpos', 'q'], [str(i) for i in range(1, 8)])
        joints = j
    # --- fingers ---
    fingers = None
    for k, vec in vectors.items():
        last = k.split('.')[-1]
        if re.search(r'(finger|gripper_q|gripper_pos|gripper_state|gripper_width|gripper)', last) and \
                not re.search(r'(action|cmd|command)', last) and len(vec) in (1, 2):
            fingers = vec
            break
    if fingers is None:
        for n in named:
            if re.search(r'finger', n):
                fingers = [named[n]]
                break
    # --- tcp pose ---
    pos, R = None, None
    for k, vec in vectors.items():
        last = k.split('.')[-1]
        if not re.search(r'(tcp|eef|ee_pose|end_effector|ee$|ee_pos|^pose$|gripper_pose)', last):
            continue
        if re.search(r'(action|target|cmd|vel|delta)', last):
            continue
        if re.search(r'quat', last) and len(vec) == 4:
            if R is None:
                R = _quat_guess(vec, last)
            continue
        if len(vec) == 7 and pos is None:
            pos = vec[:3]
            R = _quat_guess(vec[3:], last)
        elif len(vec) in (6, 8) and pos is None:
            pos = vec[:3]
            R = rot3(vec[3:6], last)
            if len(vec) == 8 and fingers is None:
                fingers = vec[6:8]
        elif len(vec) == 3 and pos is None and not re.search(r'(rot|euler|rpy|ori)', last):
            pos = vec
        elif len(vec) == 3 and re.search(r'(rot|euler|rpy|ori|axis|angle)', last) and R is None:
            R = rot3(vec, last)
    if pos is None:
        pos = _group(named, ['tcp', 'eef', 'ee', 'tcp_pos', 'eef_pos', 'ee_pos', 'tcp_position',
                             'eef_position', 'position', 'pos', ''], ['x', 'y', 'z'])
        if pos is None:
            pos = _group(named, ['tcp', 'eef', 'ee', 'tcp_pos', 'eef_pos', 'ee_pos'], ['0', '1', '2'])
    if R is None:
        e = _group(named, ['tcp', 'eef', 'ee', 'tcp_rot', 'eef_rot', 'ee_rot', 'tcp_euler', 'eef_euler', 'rot', ''],
                   ['roll', 'pitch', 'yaw'])
        if e is None:
            e = _group(named, ['tcp', 'eef', 'ee', 'tcp_rot', 'eef_rot', 'rot', 'euler', 'rpy'], ['rx', 'ry', 'rz'])
        if e is not None:
            R = euler_xyz_to_R(*e) if re.search(r'(roll|euler|rpy)', ' '.join(named.keys())) else rot3(e, ' '.join(k for k in named.keys() if re.search(r'(rot|axis|angle|euler|rpy)', k)))
        else:
            q = _group(named, ['tcp_quat', 'eef_quat', 'quat', 'tcp_quaternion', 'tcp_quaternion_wxyz', 'q'],
                       ['w', 'x', 'y', 'z'])
            if q is not None:
                R = quat_wxyz_to_R(q)
    if pos is None or R is None:
        # 8-D proprio vector: [x, y, z, ax, ay, az (axis-angle), finger1, finger2]
        for k, vec in vectors.items():
            last = k.split('.')[-1]
            if len(vec) == 8 and re.search(r'(state|proprio|obs|robot|eef|tcp|ee)', k) and \
                    not re.search(r'(action|limit|low|high|bound|joint|qpos)', last):
                if pos is None:
                    pos = vec[:3]
                if R is None:
                    R = rot3(vec[3:6], last)
                if fingers is None:
                    fingers = vec[6:8]
                break
    src = 'direct'
    fk = None
    if joints is not None:
        try:
            fk = panda_fk(np.array(joints, float))
        except Exception:
            fk = None
    if pos is not None and fk is not None:
        d = float(np.linalg.norm(np.array(pos) - fk[0]))
        out['fk_disagree_m'] = d
        if R is None:
            R = fk[1]
    if pos is None and fk is not None:
        pos, R = fk[0].tolist(), fk[1]
        src = 'fk'
    if pos is None:
        return None
    if R is None:
        R = euler_xyz_to_R(np.pi, 0.0, 0.0)
        src += '+assumedR'
    out.update(pos=np.array(pos, float), R=np.array(R, float), fingers=fingers, joints=joints, source=src)
    return out


def _quat_guess(q, name):
    q = [float(x) for x in q]
    if 'xyzw' in name:
        return quat_wxyz_to_R([q[3], q[0], q[1], q[2]])
    if 'wxyz' in name:
        return quat_wxyz_to_R(q)
    # top-down gripper: pick the interpretation whose tool z axis points down
    Ra = quat_wxyz_to_R(q)
    Rb = quat_wxyz_to_R([q[3], q[0], q[1], q[2]])
    return Ra if Ra[2, 2] <= Rb[2, 2] else Rb


# ----------------------------------------------------------------------------- images
def classify_images(meta, images):
    """Return dict camera->RGB np.uint8 array, using metadata hints then content."""
    rgb = []
    for im, idx, info in images:
        name = json.dumps(info).lower()
        if im.mode in ('RGB', 'RGBA', 'P'):
            a = np.asarray(im.convert('RGB'))
            if a.shape[:2] != (256, 256):
                from PIL import Image
                a = np.asarray(Image.fromarray(a).resize((256, 256)))
            a = maybe_unflip(a)
            rgb.append((a, name))
    cams = {}
    # metadata hints in block info
    for a, name in rgb:
        if 'depth' in name:
            continue
        if 'front' in name and 'front' not in cams:
            cams['front'] = a
        elif 'wrist' in name and 'wrist' not in cams:
            cams['wrist'] = a
    # hints from a camera list in meta (same order as images)
    if len(cams) < 2:
        order = None
        for p, v in walk(meta):
            if isinstance(v, list) and v and all(isinstance(x, (str, dict)) for x in v):
                names = [x if isinstance(x, str) else json.dumps(x) for x in v]
                if any('front' in n.lower() for n in names) and any('wrist' in n.lower() for n in names):
                    order = [n.lower() for n in names]
                    break
        rest = [(a, n) for a, n in rgb if not any(a is c for c in cams.values())]
        if order is not None and not cams:
            cam_order = [('front' if 'front' in n else ('wrist' if 'wrist' in n else None)) for n in order]
            cam_order = [c for c in cam_order if c]
            if len(cam_order) == len(rgb) and set(cam_order) == {'front', 'wrist'}:
                tmp = {}
                for (a, _), c in zip(rgb, cam_order):
                    tmp.setdefault(c, a)
                fs, ws = front_score(tmp['front']), front_score(tmp['wrist'])
                if fs > 22 and ws < 22:   # content contradicts the order: swap
                    tmp = {'front': tmp['wrist'], 'wrist': tmp['front']}
                return tmp
        # content-based classification (robust)
        scored = sorted(rest, key=lambda an: front_score(an[0]))
        if ('front' not in cams and len(scored) >= 2 and 'wrist' not in cams
                and front_score(scored[0][0]) >= 22
                and front_score(scored[0][0]) < front_score(scored[1][0]) - 3):
            cams['front'] = scored[0][0]   # relative decision (e.g. coloured lighting)
            scored = scored[1:]
        elif 'front' not in cams and scored and front_score(scored[0][0]) < 22:
            cams['front'] = scored[0][0]
            scored = scored[1:]
        if 'wrist' not in cams and scored:
            if 'front' in cams or len(scored) == 1 or front_score(scored[-1][0]) >= 22:
                cams['wrist'] = scored[-1][0] if 'front' not in cams else scored[0][0]
    return cams


def find_step_id(meta):
    for key in ('step_id', 'observation_step_id', 'obs_step_id'):
        for p, v in walk(meta):
            if p and p[-1] == key and isinstance(v, int):
                return v
    for p, v in walk(meta):
        if p and p[-1] in ('step', 'steps', 'elapsed_steps') and isinstance(v, int):
            return v
    return None


def find_paths(meta):
    out = []
    for p, v in walk(meta):
        if isinstance(v, str) and re.search(r'\.(png|jpg|jpeg|mp4|npy|npz|webm|gif|avi)$', v.lower()):
            out.append(('.'.join(p), v))
        elif isinstance(v, str) and re.search(r'(frames|video|runs)/', v) and len(v) < 400:
            out.append(('.'.join(p), v))
    return out


def find_remaining_steps(meta):
    for p, v in walk(meta):
        if p and isinstance(v, int) and re.search(r'remaining', p[-1].lower()) and 'step' in '.'.join(p).lower():
            return v
    return None

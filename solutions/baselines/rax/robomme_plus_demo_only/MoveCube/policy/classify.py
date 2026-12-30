"""Identify the demonstrated method from the conditioning video (front frames)."""
import numpy as np
import cv2
import perception as P


def split_demo(frames):
    """Drop trailing frames that belong to the execution layout (scene switch)."""
    if len(frames) < 3:
        return frames
    fgs = [P.foreground(f) for f in frames]
    diffs = []
    for i in range(1, len(frames)):
        a = frames[i - 1].astype(np.int16)
        b = frames[i].astype(np.int16)
        d = (np.abs(a - b).max(-1) > 40) & (fgs[i - 1] | fgs[i])
        diffs.append(d.mean())
    diffs = np.array(diffs)
    # a layout switch changes many objects at once: big jump in the last third
    n = len(frames)
    cut = n
    k0 = int(n * 0.5)
    if n - 1 > k0:
        j = k0 + int(np.argmax(diffs[k0:]))
        med = np.median(diffs) + 1e-6
        if diffs[j] > 0.03 and diffs[j] > 4 * med:
            cut = j + 1
    return frames[:cut]


def objects_initial(img):
    ms = P.class_masks(img)
    objs = []
    for c in P.components(ms['yellow'], 12)[:1]:
        objs.append({'kind': 'ball', 'mask': c['mask'], 'cls': ['yellow']})
    tans = P.components(ms['tan'], 15)
    for c in tans[:2]:
        st = P.shape_stats(c['mask'])
        if st['l1'] > 2.0 * max(st['l2'], 0.5):
            objs.append({'kind': 'cue', 'mask': c['mask'], 'cls': ['tan']})
            break
    sal = cv2.dilate(ms['salmon'].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    for c in P.components(sal, 4):
        m = c['mask'] & ms['salmon']
        if m.sum() < 4:
            continue
        typ, feat = P.head_type_noaxis(m)
        objs.append({'kind': typ, 'mask': m, 'cls': ['salmon'], 'feat': feat})
    return objs


def presence(img, obj):
    ms = P.class_masks(img)
    m = np.zeros(img.shape[:2], bool)
    for c in obj['cls']:
        m |= ms[c]
    return float(m[obj['mask']].mean())


def classify_video(frames, log=None):
    """frames: list of HxWx3 uint8 front images in time order. Returns (method or None, info)."""
    info = {'n_frames': len(frames)}
    if len(frames) < 3:
        return None, info
    demo = split_demo(frames)
    info['n_demo'] = len(demo)
    objs = objects_initial(demo[0])
    info['objects'] = [o['kind'] for o in objs]
    if not objs:
        return None, info
    n = len(demo)
    pres = np.array([[presence(f, o) for o in objs] for f in demo])  # T x K
    base = np.maximum(pres[0], 1e-3)
    rel = pres / base
    late = rel[int(n * 0.7):]
    if len(late) == 0:
        late = rel[-1:]
    late_max = late.max(0)
    info['late_max'] = [round(float(x), 3) for x in late_max]
    # moved score: 1 - late_max
    moved = 1 - late_max
    order = np.argsort(-moved)
    best = int(order[0])
    info['moved'] = {objs[i]['kind'] + str(i): round(float(moved[i]), 3) for i in range(len(objs))}
    if moved[best] < 0.5:
        return None, info
    if len(order) > 1 and moved[order[1]] > 0.5:
        info['ambiguous'] = True
        # prefer the one that changed earliest and most completely
        pass
    kind = objs[best]['kind']
    if kind == 'unknown':
        return None, info
    return kind, info


def exec_methods(img):
    """Which methods' equipment is present in the execution scene."""
    ms = P.class_masks(img)
    present = set()
    tools = P.detect_tools(img, ms)
    for t in tools:
        present.add(t['type'])
    det, _, _ = P.detect_objects(img)
    if det.get('ball') is not None and det['ball']['area'] >= 12:
        present.add('ball')
    for c in P.components(ms['tan'], 15)[:2]:
        st = P.shape_stats(c['mask'])
        if st['l1'] > 2.0 * max(st['l2'], 0.5):
            present.add('cue')
            break
    return present, tools

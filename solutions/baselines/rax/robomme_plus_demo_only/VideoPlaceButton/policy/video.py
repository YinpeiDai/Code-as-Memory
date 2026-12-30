"""Locate the conditioning-video front frames for this run (files on disk or images in replies)."""
import base64
import glob
import json
import os
import re
import time

import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
_REF = None
FRONT_THRESH = [14.0]  # mutable: raised when the current front view matches the reference loosely
IMG_EXT = ('.png', '.jpg', '.jpeg', '.webp', '.bmp')
TRANSFORMS = {
    'id': lambda a: a,
    'flipud': lambda a: a[::-1],
    'fliplr': lambda a: a[:, ::-1],
    'rot180': lambda a: a[::-1, ::-1],
}


def ref_front():
    global _REF
    if _REF is None:
        im = cv2.imread(os.path.join(HERE, 'ref_front.png'))
        _REF = cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32)
    return _REF


def to_rgb256(im):
    if im is None or im.ndim != 3 or im.shape[2] != 3 or im.dtype != np.uint8:
        return None
    if im.shape[:2] != (256, 256):
        im = cv2.resize(im, (256, 256), interpolation=cv2.INTER_AREA)
    return im


def front_score(im, tf='id'):
    """Mean abs difference of the (object-free) table rows against the reference front view."""
    im = to_rgb256(im)
    if im is None:
        return 1e9
    a = TRANSFORMS[tf](im).astype(np.float32)
    ref = ref_front()
    return float(np.abs(a[170:] - ref[170:]).mean())


def best_transform(im):
    scores = {k: front_score(im, k) for k in TRANSFORMS}
    k = min(scores, key=scores.get)
    return k, scores[k]


def classify_front(images, thresh=14.0, fallback=False):
    """Indices of images that look like the front camera (any of the transforms) + transform.
    fallback=True: if none passes, accept the clearly best-matching image (rendering drift)."""
    out, allsc = [], []
    for i, im in enumerate(images):
        if to_rgb256(im) is None:
            continue
        k, s = best_transform(im)
        allsc.append((s, i, k))
        if s < thresh:
            out.append((i, k, s))
    if not out and fallback and allsc:
        allsc.sort()
        s0, i0, k0 = allsc[0]
        s1 = allsc[1][0] if len(allsc) > 1 else 1e9
        if s0 < 45 and s1 > 1.4 * s0:
            out.append((i0, k0, s0))
    return out


def _nums(name):
    return [int(x) for x in re.findall(r'\d+', name)]


def _step_of(name):
    m = re.search(r'step[_-]?(\d+)', name, re.I)
    return int(m.group(1)) if m else None


def candidate_dirs(extra_paths=()):
    dirs = []
    for p in extra_paths:
        if not isinstance(p, str) or len(p) > 400:
            continue
        for q in (p, os.path.join('/workspace', p)):
            if os.path.isdir(q):
                dirs.append(q)
            elif os.path.isfile(q) and q.lower().endswith(IMG_EXT):
                dirs.append(os.path.dirname(q))
    for p in os.environ.get('VPB_TEST_FRAME_DIRS', '').split(':'):
        if p and os.path.isdir(p):
            dirs.append(p)
    root = '/workspace/runtime/autonomous_controller'
    runs = glob.glob(os.path.join(root, 'runs', '*'))
    runs.sort(key=lambda d: os.path.getmtime(d), reverse=True)
    for r in runs:
        dirs.append(r)
    if os.path.isdir(root):
        dirs.append(root)
    seen, res = set(), []
    for d in dirs:
        d = os.path.realpath(d)
        if 'experts' in d.split(os.sep) or 'demonstrations' in d.split(os.sep):
            continue
        if d not in seen:
            seen.add(d)
            res.append(d)
    return res


def list_frame_files(d, max_files=20000):
    files = []
    for dp, dn, fn in os.walk(d):
        if 'exports' in dp.split(os.sep):
            continue
        for f in fn:
            if f.lower().endswith(IMG_EXT):
                files.append(os.path.join(dp, f))
                if len(files) >= max_files:
                    return files
    return files


def load_video_from_dir(d, log=print):
    """Return (frames, steps, names) of front frames found under d, in order, or None."""
    files = list_frame_files(d)
    if not files:
        return None
    rel = [os.path.relpath(f, d) for f in files]
    labelled = [('front' in r.lower()) for r in rel]
    has_labels = any(labelled)
    pairs = []
    for f, r, lab in zip(files, rel, labelled):
        if has_labels and not lab:
            continue
        low = r.lower()
        if 'wrist' in low or 'depth' in low or 'mask' in low or 'seg' in low:
            continue
        pairs.append((f, r))
    pairs.sort(key=lambda p: (_nums(os.path.basename(p[1])), p[1]))
    frames, steps, names = [], [], []
    tf_votes = {}
    for f, r in pairs:
        im = cv2.imread(f, cv2.IMREAD_COLOR)
        if im is None:
            continue
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        im = to_rgb256(im)
        if im is None:
            continue
        k, s = best_transform(im)
        if s > FRONT_THRESH[0]:
            continue
        tf_votes[k] = tf_votes.get(k, 0) + 1
        frames.append(TRANSFORMS[k](im).copy())
        steps.append(_step_of(os.path.basename(r)))
        names.append(r)
    if not frames:
        return None
    log(f'video dir {d}: {len(files)} image files, {len(frames)} front frames, transforms {tf_votes}, '
        f'first {names[0]} last {names[-1]}')
    return frames, steps, names


def normalise_steps(steps, n):
    if all(s is not None for s in steps) and len(set(steps)) == len(steps) and n > 1:
        return [int(s) for s in steps]
    g = 760.0 / max(1, n - 1)
    return [int(round(i * g)) for i in range(n)]


def find_video(extra_paths=(), reply_images=(), wait_s=20.0, log=print):
    """Best available conditioning video as (frames, steps, source)."""
    best = None
    # frames carried inline by a reply (more than the 2 current camera images)
    fr = classify_front(list(reply_images), thresh=FRONT_THRESH[0])
    if len(fr) >= 3:
        frames = [TRANSFORMS[k](to_rgb256(reply_images[i])).copy() for i, k, s in fr]
        best = (frames, normalise_steps([None] * len(frames), len(frames)), 'reply-images')
        log(f'video from reply images: {len(frames)} front frames')
    t0 = time.time()
    while True:
        for d in candidate_dirs(extra_paths):
            try:
                r = load_video_from_dir(d, log=log)
            except Exception as ex:  # keep going
                log(f'video dir {d} failed: {ex!r}')
                r = None
            if r is None or len(r[0]) < 3:
                try:
                    o = load_video_other(d, log=log)
                except Exception as ex:
                    log(f'video other {d} failed: {ex!r}')
                    o = None
                if o:
                    r = (o, [None] * len(o), ['?'] * len(o))
            if r is None:
                continue
            frames, steps, names = r
            if best is None or len(frames) > len(best[0]):
                best = (frames, normalise_steps(steps, len(frames)), d)
            if len(frames) >= 3:
                break
        if best is not None and len(best[0]) >= 3:
            return best
        if time.time() - t0 > wait_s:
            return best
        time.sleep(2.0)


VID_EXT = ('.mp4', '.avi', '.webm', '.mkv', '.mov', '.gif')
ARR_EXT = ('.npy', '.npz')


def _front_filter(images, log=print, tag=''):
    frames, tf_votes = [], {}
    for im in images:
        im = to_rgb256(im)
        if im is None:
            continue
        k, s = best_transform(im)
        if s > FRONT_THRESH[0]:
            continue
        tf_votes[k] = tf_votes.get(k, 0) + 1
        frames.append(TRANSFORMS[k](im).copy())
    if frames:
        log(f'{tag}: {len(frames)} front frames, transforms {tf_votes}')
    return frames


def _images_from_json_obj(o, out):
    if isinstance(o, dict):
        if o.get('type') == 'image' and isinstance(o.get('data'), str):
            try:
                raw = base64.b64decode(o['data'])
                arr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                if arr is not None:
                    out.append(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))
            except Exception:
                pass
            return
        for v in o.values():
            _images_from_json_obj(v, out)
    elif isinstance(o, list):
        for v in o:
            _images_from_json_obj(v, out)


def load_video_other(d, log=print, max_bytes=800_000_000):
    """Videos, arrays or JSON replies (base64 image blocks) under d. Returns frames or None."""
    best = None
    files = []
    for dp, dn, fn in os.walk(d):
        if 'exports' in dp.split(os.sep):
            continue
        for f in fn:
            files.append(os.path.join(dp, f))
    files.sort(key=lambda f: (_nums(os.path.basename(f)), f))
    # 1) video files / arrays
    for f in files:
        low = f.lower()
        try:
            if low.endswith(VID_EXT) and 'wrist' not in low:
                cap = cv2.VideoCapture(f)
                ims = []
                while len(ims) < 5000:
                    ok, fr = cap.read()
                    if not ok:
                        break
                    ims.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
                cap.release()
                fr = _front_filter(ims, log, f)
                if fr and (best is None or len(fr) > len(best)):
                    best = fr
            elif low.endswith(ARR_EXT) and os.path.getsize(f) < max_bytes:
                z = np.load(f, allow_pickle=False)
                arrs = [z[k] for k in z.files] if hasattr(z, 'files') else [z]
                for a in arrs:
                    if a.ndim == 4 and a.shape[-1] == 3 and a.dtype == np.uint8:
                        fr = _front_filter(list(a), log, f)
                        if fr and (best is None or len(fr) > len(best)):
                            best = fr
        except Exception as ex:
            log(f'video file {f} failed: {ex!r}')
    if best is not None and len(best) >= 3:
        return best
    # 2) JSON / JSONL replies carrying image blocks (e.g. the reset reply)
    ims = []
    for f in files:
        low = f.lower()
        if not (low.endswith('.json') or low.endswith('.jsonl')):
            continue
        try:
            if os.path.getsize(f) > max_bytes:
                continue
            with open(f) as fh:
                txt = fh.read()
            if '"image"' not in txt:
                continue
            objs = []
            if low.endswith('.jsonl'):
                for line in txt.splitlines():
                    try:
                        objs.append(json.loads(line))
                    except Exception:
                        pass
            else:
                objs.append(json.loads(txt))
            before = len(ims)
            for o in objs:
                _images_from_json_obj(o, ims)
            if len(ims) > before:
                log(f'json {f}: {len(ims) - before} images')
        except Exception as ex:
            log(f'json {f} failed: {ex!r}')
        if len(ims) > 3000:
            break
    fr = _front_filter(ims, log, 'json images')
    if fr and (best is None or len(fr) > len(best)):
        best = fr
    return best

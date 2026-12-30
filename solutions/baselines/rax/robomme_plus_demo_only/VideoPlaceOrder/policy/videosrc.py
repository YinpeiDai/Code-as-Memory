"""Locate the conditioning-video frames available to the controller.

Never observed live.  Sources, in order:
 1. image paths / video files referenced in reply metadata;
 2. extra image blocks in the first observe reply (more than the 2 current cameras);
 3. frame files on disk under /workspace/runtime/autonomous_controller/runs/*/frames
    (and other run-like dirs), never the offline demonstrations under runtime/experts.
"""
import glob
import os
import re
import time

import numpy as np

from mcpparse import front_score

_NUM = re.compile(r'(\d+)')


def front_keep_mask(frames, thr=22.0):
    """Which untagged frames are front-camera frames. Uses the static demo reference first and,
    when that rejects most frames (e.g. coloured scene lighting), a self-reference: the front
    camera is static, so front frames stay close to the median of the front frames."""
    from mcpparse import small64
    n = len(frames)
    if n == 0:
        return []
    s = np.array([front_score(a) for a in frames])
    keep = s <= thr
    if keep.mean() >= 0.3:
        return list(keep)
    try:
        X = np.array([small64(a) for a in frames])
        keep = np.ones(n, bool)
        for _ in range(3):
            ref = np.median(X[keep], axis=0)
            d = np.abs(X - ref).mean(axis=(1, 2, 3))
            nk = d <= thr
            if nk.sum() < max(3, 0.2 * n) or (nk == keep).all():
                keep = nk if nk.sum() >= max(3, 0.2 * n) else keep
                break
            keep = nk
        return list(keep)
    except Exception:
        return [True] * n


def _parse_name(path):
    b = os.path.basename(path).lower()
    step = None
    m = re.search(r'step[_-]?(\d+)', b)
    if m:
        step = int(m.group(1))
    idx = None
    m = re.search(r'frame[_-]?(\d+)', b)
    if m:
        idx = int(m.group(1))
    if idx is None:
        nums = _NUM.findall(b)
        if nums:
            idx = int(nums[0])
    cam = 'front' if 'front' in b else ('wrist' if 'wrist' in b else None)
    kind = 'depth' if 'depth' in b else 'rgb'
    phase = None
    for ph in ('demo', 'video', 'reset', 'conditioning', 'cond', 'exec', 'step', 'obs'):
        if re.search(r'(^|[_\-.])' + ph + r'([_\-.]|$)', b):
            phase = ph
            break
    return dict(path=path, step=step, idx=idx, cam=cam, kind=kind, phase=phase, name=b)


def _load_rgb(path):
    from PIL import Image
    im = Image.open(path)
    im.load()
    a = np.asarray(im.convert('RGB'))
    h, w = a.shape[:2]
    if w >= 1.8 * h or h >= 1.8 * w:   # mosaic of cameras: keep the front-looking tile
        n = int(round(max(w / h, h / w)))
        tiles = [a[:, i * (w // n):(i + 1) * (w // n)] for i in range(n)] if w > h else \
                [a[i * (h // n):(i + 1) * (h // n)] for i in range(n)]
        tiles = [np.asarray(Image.fromarray(t).resize((256, 256))) for t in tiles]
        a = min(tiles, key=front_score)
    if a.shape[:2] != (256, 256):
        a = np.asarray(Image.fromarray(a).resize((256, 256)))
    from mcpparse import FLIP_STATE
    if FLIP_STATE.get('flip'):
        a = np.ascontiguousarray(a[::-1, ::-1])
    return a


def _candidate_files(log):
    pats = ['/workspace/runtime/autonomous_controller/runs/*/frames/**/*',
            '/workspace/runtime/autonomous_controller/**/frames/**/*',
            '/workspace/runtime/*/frames/**/*',
            '/workspace/runtime/**/*demo*',
            '/workspace/output/**/frames/**/*']
    files = set()
    for p in pats:
        try:
            for f in glob.glob(p, recursive=True):
                fl = f.lower()
                if '/experts/' in fl:
                    continue
                if os.path.isfile(f) and re.search(r'\.(png|jpg|jpeg)$', fl):
                    files.add(f)
        except Exception as e:  # pragma: no cover
            log('glob error %s %r' % (p, e))
    return sorted(files)


def _group_by_dir(files):
    d = {}
    for f in files:
        # group by run directory (the component after runs/ if present)
        m = re.search(r'(.*/runs/[^/]+)/', f)
        key = m.group(1) if m else os.path.dirname(f)
        d.setdefault(key, []).append(f)
    return d


def frames_from_files(files, log):
    infos = [_parse_name(f) for f in files]
    infos = [i for i in infos if i['kind'] == 'rgb']
    if not infos:
        return None
    if any(i['cam'] for i in infos):
        fr = [i for i in infos if i['cam'] == 'front']
    else:
        fr = infos
    phases = set(i['phase'] for i in fr if i['phase'])
    for ph in ('demo', 'video', 'conditioning', 'cond', 'reset'):
        if ph in phases:
            fr = [i for i in fr if i['phase'] == ph]
            break
    if not fr:
        return None

    def key(i):
        return (i['step'] if i['step'] is not None else -1, i['idx'] if i['idx'] is not None else -1, i['name'])
    fr.sort(key=key)
    loaded = []
    for i in fr:
        try:
            loaded.append((i, _load_rgb(i['path'])))
        except Exception:
            continue
    untag = [k for k, (i, a) in enumerate(loaded) if i['cam'] is None]
    drop = set()
    if untag:
        km = front_keep_mask([loaded[k][1] for k in untag])
        drop = set(k for k, ok in zip(untag, km) if not ok)   # wrist images without a camera tag
    frames, steps, kept = [], [], []
    for k, (i, a) in enumerate(loaded):
        if k in drop:
            continue
        frames.append(a)
        steps.append(i['step'])
        kept.append(i['name'])
    if not frames:
        return None
    if any(s is None for s in steps):
        steps = None
    log('video files: %d front frames, first=%s last=%s' % (len(frames), kept[0], kept[-1]))
    return frames, steps


def frames_from_video_file(path, log):
    try:
        import cv2
        cap = cv2.VideoCapture(path)
        frames = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            a = fr[..., ::-1]
            if a.shape[:2] != (256, 256):
                a = cv2.resize(a, (256, 256))
            frames.append(np.ascontiguousarray(a))
        log('video file %s: %d frames' % (path, len(frames)))
        return frames
    except Exception as e:
        log('video decode failed %s %r' % (path, e))
        return None


def split_combined(frames):
    """If frames are side-by-side front|wrist mosaics, keep the front half."""
    return frames


def estimate_steps(n):
    stride = int(np.clip(round(925.0 / max(n, 1)), 1, 60))
    return list(range(0, stride * n, stride)), stride


def find_video(meta_list, extra_images, log, wait_s=20.0):
    """meta_list: metadata dicts from early replies; extra_images: list of RGB arrays that came
    with the first reply beyond the current cameras.  Returns (frames, steps, source)."""
    from mcpparse import find_paths
    # 1. referenced paths
    for meta in meta_list:
        for k, p in find_paths(meta):
            cand = p if os.path.isabs(p) else os.path.join('/workspace', p)
            if os.path.isdir(cand):
                files = [f for f in glob.glob(os.path.join(cand, '**', '*'), recursive=True)
                         if re.search(r'\.(png|jpg|jpeg)$', f.lower())]
                r = frames_from_files(sorted(files), log)
                if r and len(r[0]) >= 20:
                    return r[0], r[1], 'meta-dir:' + cand
            elif os.path.isfile(cand) and re.search(r'\.(mp4|webm|avi|gif)$', cand.lower()):
                fr = frames_from_video_file(cand, log)
                if fr and len(fr) >= 20:
                    return fr, None, 'meta-video:' + cand
            elif os.path.isfile(cand) and cand.lower().endswith(('.npy', '.npz')):
                try:
                    arr = np.load(cand)
                    if hasattr(arr, 'files'):
                        arr = arr[arr.files[0]]
                    if arr.ndim == 4 and arr.shape[-1] == 3:
                        return [a for a in arr.astype(np.uint8)], None, 'meta-npy:' + cand
                except Exception:
                    pass
    # 2. extra images in replies
    if extra_images and len(extra_images) >= 20:
        km = front_keep_mask(list(extra_images))
        fr = [a for a, ok in zip(extra_images, km) if ok]
        if len(fr) >= 20:
            return fr, None, 'reply-images'
    # 3. files on disk
    t0 = time.time()
    best = None
    while True:
        files = _candidate_files(log)
        groups = _group_by_dir(files)
        if groups:
            # newest group first
            order = sorted(groups.items(), key=lambda kv: -max(os.path.getmtime(f) for f in kv[1]))
            for key, fl in order:
                # wait until the file set is stable (frames may still be written)
                for _ in range(5):
                    time.sleep(1.0)
                    fl2 = [f for f in _candidate_files(log) if f.startswith(key)]
                    if len(fl2) == len(fl):
                        break
                    fl = fl2
                r = frames_from_files(sorted(fl), log)
                if r and len(r[0]) >= 20:
                    return r[0], r[1], 'files:' + key
                if r and (best is None or len(r[0]) > len(best[0])):
                    best = (r[0], r[1], 'files-short:' + key)
        if time.time() - t0 > wait_s:
            break
        time.sleep(2.0)
    if best is not None:
        return best
    return None, None, 'none'

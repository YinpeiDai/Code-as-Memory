"""Locate the conditioning video frames from every plausible source."""
import os, re, glob, time
import numpy as np
from obsparse import (reply_images, reply_json, is_front, collect_paths, b64_images_in_json,
                      decode_image_bytes)

RUNS = os.environ.get('PL_RUNS_DIR', '/workspace/runtime/autonomous_controller/runs')
IMG_EXT = ('.png', '.jpg', '.jpeg')
VID_EXT = ('.mp4', '.avi', '.webm', '.gif', '.mkv', '.mov')


def natural_key(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', s)]


def load_file(p):
    try:
        if p.lower().endswith(IMG_EXT):
            with open(p, 'rb') as fh:
                return decode_image_bytes(fh.read())
        if p.lower().endswith('.npy'):
            a = np.load(p, allow_pickle=False)
            return a
    except Exception:
        return None
    return None


def split_views(a):
    """A frame may hold several camera views side by side; return the front-like parts."""
    if a is None or a.ndim != 3:
        return []
    a = a[..., :3]
    if a.shape[:2] == (256, 256):
        return [a] if is_front(a) else []
    if is_front(a):
        return [a]
    h, w = a.shape[:2]
    parts = []
    if w >= 2 * h - 2:
        n = int(round(w / h))
        parts = [a[:, i * h:(i + 1) * h] for i in range(n)]
    elif h >= 2 * w - 2:
        n = int(round(h / w))
        parts = [a[i * w:(i + 1) * w] for i in range(n)]
    return [p for p in parts if p.shape[0] > 16 and is_front(p)][:1]


def frames_from_video(p, log, max_frames=3000):
    out = []
    try:
        import cv2
        cap = cv2.VideoCapture(p)
        n = 0
        while n < max_frames:
            ok, fr = cap.read()
            if not ok:
                break
            n += 1
            out.extend(split_views(fr[..., ::-1].copy()))
        cap.release()
        log('video %s: %d frames read, %d front' % (p, n, len(out)))
    except Exception as e:
        log('video %s failed: %r' % (p, e))
    return out


def frames_from_dir(d, log, before_time=None, max_files=4000):
    """Front frames found under directory d (recursive), ordered."""
    files = []
    for root, dirs, fs in os.walk(d):
        for f in fs:
            if f.lower().endswith(IMG_EXT):
                files.append(os.path.join(root, f))
        if len(files) > max_files:
            break
    vids = []
    for root, dirs, fs in os.walk(d):
        for f in fs:
            if f.lower().endswith(VID_EXT) and 'wrist' not in f.lower():
                vids.append(os.path.join(root, f))
    if not files:
        for v in sorted(vids, key=natural_key):
            fr = frames_from_video(v, log)
            if len(fr) >= 3:
                return fr
        return []
    low = [os.path.relpath(f, d).lower() for f in files]
    # Prefer files explicitly marked as conditioning/demo/reset video.
    marks = ('demo', 'condition', 'video', 'reset', 'prelude', 'context')
    marked = [f for f, l in zip(files, low) if any(m in l for m in marks) and 'wrist' not in l]
    pool = marked if marked else [f for f, l in zip(files, low) if 'wrist' not in l]
    if before_time is not None and not marked:
        early = [f for f in pool if os.path.getmtime(f) <= before_time + 0.5]
        if len(early) >= 3:
            pool = early
    pool.sort(key=lambda f: natural_key(os.path.relpath(f, d)))
    log('frames_from_dir %s: %d files, %d marked, pool %d; first %s last %s' % (
        d, len(files), len(marked), len(pool), pool[:2], pool[-2:]))
    out = []
    for f in pool:
        a = load_file(f)
        if a is not None and a.ndim == 3 and a.shape[2] >= 3:
            a = a[..., :3]
            if 'front' in os.path.basename(f).lower() and a.shape[:2] == (256, 256):
                out.append(a)
            else:
                out.extend(split_views(a))
    log('  -> %d front frames' % len(out))
    if len(out) < 3 and vids:
        for v in sorted(vids, key=natural_key):
            fr = frames_from_video(v, log)
            if len(fr) >= 3:
                return fr
    return out


def candidate_sources(first_reply, status_reply, log, t_start):
    """Yield (name, frames) in priority order."""
    # 1) images carried in the first observe reply (if more than the 2 live cameras)
    imgs = reply_images(first_reply) if first_reply else []
    fr = [p for _, a, _ in imgs for p in split_views(a)]
    log('observe reply: %d images, %d front-like' % (len(imgs), len(fr)))
    if len(fr) >= 3:
        yield 'observe_images', fr
    for name, rep in (('observe', first_reply), ('status', status_reply)):
        js = reply_json(rep) if rep else {}
        b = [a for _, a in b64_images_in_json(js) if is_front(a)]
        if len(b) >= 3:
            yield name + '_json_b64', b
        for key, p in collect_paths(js):
            q = p if os.path.isabs(p) else os.path.join('/workspace', p)
            if os.path.isdir(q):
                fr = frames_from_dir(q, log)
                if len(fr) >= 3:
                    yield name + '_dir:' + key, fr
            elif os.path.isfile(q):
                d = os.path.dirname(q)
                fr = frames_from_dir(d, log)
                if len(fr) >= 3:
                    yield name + '_filedir:' + key, fr
    # 2) run directories
    try:
        runs = [os.path.join(RUNS, r) for r in os.listdir(RUNS)]
        runs = [r for r in runs if os.path.isdir(r)]
        runs.sort(key=lambda r: -os.path.getmtime(r))
    except Exception:
        runs = []
    log('run dirs: %s' % runs[:5])
    for r in runs[:3]:
        fd = os.path.join(r, 'frames')
        for d in ([fd] if os.path.isdir(fd) else []) + [r]:
            fr = frames_from_dir(d, log, before_time=t_start)
            if len(fr) >= 3:
                yield 'run:' + d, fr
    # 3) anything else under runtime (excluding expert demonstrations)
    for d in ('/workspace/runtime/autonomous_controller', '/workspace/output'):
        if os.path.isdir(d):
            fr = frames_from_dir(d, log, before_time=t_start)
            if len(fr) >= 3:
                yield 'scan:' + d, fr

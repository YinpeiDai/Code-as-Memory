"""Locate the conditioning video frames (front RGB) without knowing the exact delivery format."""
import glob, json, os, re
import numpy as np

RUNS = os.environ.get('UNMASK_RUNS_DIR', '/workspace/runtime/autonomous_controller/runs')


def _load_rgb(path):
    from PIL import Image
    im = Image.open(path)
    im.load()
    if im.mode not in ('RGB', 'RGBA', 'P', 'L'):
        return None
    im = im.convert('RGB')
    if im.size != (256, 256):
        im = im.resize((256, 256))
    a = np.asarray(im)
    if float((a.max(-1).astype(int) - a.min(-1)).mean()) < 8:   # grey/depth-like image
        return None
    return a


def _order_key(p):
    b = os.path.basename(p)
    m = re.search(r'frame[_-]?(\d+)', b)
    nums = [int(x) for x in re.findall(r'\d+', b)]
    s = re.search(r'step[_-]?(\d+)', b)
    return (int(m.group(1)) if m else (nums[0] if nums else 0), int(s.group(1)) if s else 0, b)


def _step_of(p):
    s = re.search(r'step[_-]?(\d+)', os.path.basename(p))
    return int(s.group(1)) if s else None


def candidate_dirs(meta_obj, log):
    dirs = []
    # paths mentioned in reply metadata
    def walk(o):
        if isinstance(o, dict):
            for v in o.values():
                yield from walk(v)
        elif isinstance(o, list):
            for v in o:
                yield from walk(v)
        elif isinstance(o, str):
            yield o
    for s in walk(meta_obj):
        if len(s) > 300 or ('/' not in s):
            continue
        for p in (s, os.path.join('/workspace', s)):
            if os.path.isdir(p):
                dirs.append(p)
            elif os.path.isfile(p):
                dirs.append(os.path.dirname(p))
    runs = sorted(glob.glob(os.path.join(RUNS, '*')), key=lambda p: os.path.getmtime(p), reverse=True)
    for r in runs[:3]:
        dirs.append(r)
    # broader: any recently modified 'frames' directory under /workspace/runtime (not the demos)
    try:
        extra = []
        for root, ds, fs in os.walk('/workspace/runtime'):
            if '/runtime/experts' in root:
                ds[:] = []; continue
            if root.count(os.sep) > 7:
                ds[:] = []; continue
            if os.path.basename(root) in ('frames', 'video', 'reset', 'conditioning'):
                extra.append(root)
        extra.sort(key=lambda p: os.path.getmtime(p), reverse=True)
        dirs += extra[:3]
    except Exception as e:
        log(f'video: walk failed {e}')
    out = []
    for d in dirs:
        d = os.path.abspath(d)
        if d not in out:
            out.append(d)
    log(f'video: candidate dirs {out[:8]}')
    return out


def list_front_frames(dirs, log):
    for d in dirs:
        got = _list_front_frames([d], log)
        if len(got) >= 5:
            return got
    return []


def _list_front_frames(dirs, log):
    files = []
    for d in dirs:
        if '/runtime/experts' in d:
            continue
        for ext in ('png', 'jpg', 'jpeg'):
            files += glob.glob(os.path.join(d, '**', f'*.{ext}'), recursive=True)
    files = sorted(set(files))
    log(f'video: {len(files)} image files; sample {[os.path.relpath(f, "/workspace") for f in files[:6]]}')
    if not files:
        return []
    low = [f.lower() for f in files]
    bad = ('depth', 'seg', 'mask', 'wrist', 'hand')
    keep = [f for f, l in zip(files, low) if not any(b in os.path.basename(l) for b in bad)]
    if any('front' in os.path.basename(f).lower() for f in keep):
        keep = [f for f in keep if 'front' in os.path.basename(f).lower()]
    elif any('front' in f.lower() for f in keep):
        keep = [f for f in keep if 'front' in f.lower()]
    # group by directory: pick the directory with most frames
    by_dir = {}
    for f in keep:
        by_dir.setdefault(os.path.dirname(f), []).append(f)
    if not by_dir:
        return []
    best = max(by_dir.values(), key=len)
    best.sort(key=_order_key)
    # if 'demo'/'exec'/'reset' tags exist keep demo + first exec
    tags = [os.path.basename(f).lower() for f in best]
    if any('demo' in t or 'video' in t or 'reset' in t or 'cond' in t for t in tags):
        vid = [f for f, t in zip(best, tags) if ('demo' in t or 'video' in t or 'reset' in t or 'cond' in t)]
        rest = [f for f, t in zip(best, tags) if f not in vid]
        best = vid + rest[:1]
    log(f'video: chose {len(best)} frames from {os.path.relpath(os.path.dirname(best[0]), "/workspace")}: '
        f'{[os.path.basename(f) for f in best[:3]]} ... {[os.path.basename(f) for f in best[-2:]]}')
    return best


def load_video_files(dirs, log):
    files = list_front_frames(dirs, log)
    frames, steps = [], []
    for f in files:
        try:
            a = _load_rgb(f)
        except Exception as e:
            log(f'video: failed {f}: {e}'); continue
        if a is not None:
            frames.append(a); steps.append(_step_of(f))
    # also try mp4/gif videos
    if len(frames) < 5:
        vids = []
        for d in dirs:
            for ext in ('mp4', 'avi', 'gif', 'webm'):
                vids += glob.glob(os.path.join(d, '**', f'*.{ext}'), recursive=True)
        vids = [v for v in vids if 'wrist' not in os.path.basename(v).lower() and 'depth' not in v.lower()]
        for v in vids[:1]:
            try:
                import cv2
                cap = cv2.VideoCapture(v); fr = []
                while True:
                    ok, im = cap.read()
                    if not ok:
                        break
                    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
                    if im.shape[:2] != (256, 256):
                        im = cv2.resize(im, (256, 256))
                    fr.append(im)
                log(f'video: {len(fr)} frames from {v}')
                if len(fr) > len(frames):
                    frames, steps = fr, [None] * len(fr)
            except Exception as e:
                log(f'video: mp4 read failed {e}')
    return frames, steps

"""Locate the conditioning-video front frames available to the controller."""
import glob
import os
import re
import time

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
_REF = None
IMG_EXT = ('.png', '.jpg', '.jpeg', '.webp')
DEMO_TAGS = ('demo', 'video', 'reset', 'condition', 'context', 'prefix')


def ref_thumb():
    global _REF
    if _REF is None:
        _REF = np.asarray(Image.open(os.path.join(HERE, 'front_ref.png')).convert('RGB').resize((32, 32), Image.BILINEAR), float)
    return _REF


def thumb(a):
    return np.asarray(Image.fromarray(a).resize((32, 32), Image.BILINEAR), float)


TRANSFORMS = {
    'id': lambda a: a,
    'flipud': lambda a: a[::-1],
    'fliplr': lambda a: a[:, ::-1],
    'rot180': lambda a: a[::-1, ::-1],
}


def front_score(a):
    """(best distance, transform name) of an RGB image to the reference front view."""
    if a is None or a.ndim != 3 or a.shape[0] < 32:
        return 1e9, 'id'
    if a.shape[:2] != (256, 256):
        a = np.asarray(Image.fromarray(a).resize((256, 256), Image.BILINEAR))
    r = ref_thumb()
    best = (1e9, 'id')
    for n, f in TRANSFORMS.items():
        d = float(np.abs(thumb(np.ascontiguousarray(f(a))) - r).mean())
        if d < best[0]:
            best = (d, n)
    return best


def to_front(a, tname):
    a = np.ascontiguousarray(TRANSFORMS[tname](a))
    if a.shape[:2] != (256, 256):
        a = np.asarray(Image.fromarray(a).resize((256, 256), Image.BILINEAR))
    return a


def _nums(name):
    return [int(x) for x in re.findall(r'\d+', name)]


def _step_of(name):
    m = re.search(r'step[_-]?(\d+)', name)
    return int(m.group(1)) if m else None


def candidate_dirs(extra_strings=()):
    dirs = []
    for s in extra_strings:
        if not isinstance(s, str) or len(s) > 500:
            continue
        for p in (s, os.path.join('/workspace', s)):
            if os.path.isdir(p):
                dirs.append(p)
            elif os.path.isfile(p) and p.lower().endswith(IMG_EXT):
                dirs.append(os.path.dirname(p))
    runs = glob.glob('/workspace/runtime/autonomous_controller/runs/*')
    runs = sorted([r for r in runs if os.path.isdir(r)], key=lambda r: os.path.getmtime(r), reverse=True)
    dirs += runs[:3]
    for d in ('/workspace/runtime/autonomous_controller', '/workspace/runtime/demonstrations'):
        if os.path.isdir(d):
            dirs.append(d)
    seen, out = set(), []
    for d in dirs:
        d = os.path.realpath(d)
        if d not in seen:
            seen.add(d)
            out.append(d)
    return out


def list_images(d, limit=20000, t_max=None):
    out = []
    for root, _, files in os.walk(d):
        if '/experts' in root:
            continue
        for f in files:
            if f.lower().endswith(IMG_EXT):
                p = os.path.join(root, f)
                try:
                    if t_max is not None and os.path.getmtime(p) > t_max:
                        continue
                except OSError:
                    continue
                out.append(p)
                if len(out) >= limit:
                    return out
    return out


def load_rgb(p):
    try:
        im = Image.open(p)
        if im.mode not in ('RGB', 'RGBA', 'P'):
            return None
        return np.asarray(im.convert('RGB'))
    except Exception:
        return None


def _select(d, files, log):
    """Pick the best group of front video frames among image files under d."""
    groups = {}
    for f in files:
        groups.setdefault(os.path.dirname(f), []).append(f)
    best = None
    for g, fs in groups.items():
        names = [os.path.basename(f).lower() for f in fs]
        rel = os.path.relpath(g, d).lower()
        front = [f for f, b in zip(fs, names) if 'front' in b and 'depth' not in b and 'wrist' not in b]
        if 'front' in rel and not front:
            front = [f for f, b in zip(fs, names) if 'depth' not in b and 'wrist' not in b]
        tagged = [f for f in front if any(t in os.path.basename(f).lower() or t in rel for t in DEMO_TAGS)]
        chosen = tagged if len(tagged) >= 3 else front
        if len(chosen) < 3:
            cls = []
            for f in sorted(fs)[:2000]:
                if 'wrist' in os.path.basename(f).lower() or 'depth' in os.path.basename(f).lower():
                    continue
                a = load_rgb(f)
                if a is not None and front_score(a)[0] < 12:
                    cls.append(f)
            chosen = cls
        score = (len(tagged) >= 3, 'frame' in rel, len(chosen))
        log('  group %s: %d files, %d front, %d tagged' % (rel, len(fs), len(front), len(tagged)))
        if len(chosen) >= 3 and (best is None or score > best[0]):
            best = (score, chosen)
    return best[1] if best else []


def discover_frames(log, extra_strings=(), t_start=None):
    """Return list of (step, front_rgb) for the conditioning video, ordered; plus info dict."""
    info = {}
    for tm in ((t_start, None) if t_start is not None else (None,)):
        for d in candidate_dirs(extra_strings):
            files = list_images(d, t_max=tm)
            if not files:
                continue
            info.setdefault('dirs', []).append((d, len(files)))
            log('frames dir %s: %d images; sample %s' % (d, len(files), [os.path.relpath(f, d) for f in files[:3]]))
            chosen = _select(d, files, log)
            if len(chosen) < 3:
                continue

            def key(f):
                b = os.path.basename(f)
                st = _step_of(b)
                n = _nums(b)
                return (st if st is not None else (n[0] if n else 0), n, os.path.getmtime(f))
            chosen = sorted(chosen, key=key)
            frames = []
            tname = None
            for f in chosen:
                a = load_rgb(f)
                if a is None:
                    continue
                if tname is None:
                    sc, tname = front_score(a)
                    info['transform'] = (tname, sc)
                frames.append([_step_of(os.path.basename(f)), to_front(a, tname), f])
            if len(frames) < 3:
                continue
            if any(fr[0] is None for fr in frames) or len(set(fr[0] for fr in frames)) < len(frames):
                s = 900.0 / max(1, len(frames) - 1)
                for i, fr in enumerate(frames):
                    fr[0] = int(round(i * s))
            info['source'] = d
            info['n'] = len(frames)
            info['first'] = frames[0][2]
            info['last'] = frames[-1][2]
            return [(fr[0], fr[1]) for fr in frames], info
    return [], info


def frames_from_reply(reply_images, log):
    """Use extra inline images of a reply as the video if there are many (front-like ones)."""
    fr = []
    for idx, a in reply_images:
        s, t = front_score(a)
        if s < 12:
            fr.append(to_front(a, t))
    if len(fr) >= 6:
        s = 900.0 / max(1, len(fr) - 1)
        return [(int(round(i * s)), a) for i, a in enumerate(fr)]
    return []

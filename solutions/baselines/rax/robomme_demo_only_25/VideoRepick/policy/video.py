"""Locate and load the conditioning video's front-camera frames."""
import glob
import json
import os
import re

import numpy as np
from PIL import Image

import mcpio

IMG_EXT = ('.png', '.jpg', '.jpeg', '.webp', '.bmp')
VID_EXT = ('.mp4', '.avi', '.webm', '.mkv', '.mov')
RUNS = os.environ.get('REPICK_RUNS_DIR', '/workspace/runtime/autonomous_controller/runs')


def _natkey(s):
    return [int(t) if t.isdigit() else t for t in re.split(r'(\d+)', s)]


def _strings(obj):
    for path, v in mcpio.walk(obj):
        if isinstance(v, str):
            yield path, v


def _resolve(p, base_dirs):
    cands = [p] if os.path.isabs(p) else [os.path.join('/workspace', p)] + [os.path.join(b, p) for b in base_dirs]
    for c in cands:
        if os.path.exists(c):
            return c
    return None


def _load_rgb(path):
    try:
        im = Image.open(path)
        if im.mode not in ('RGB', 'RGBA', 'P'):
            return None
        arr = np.asarray(im.convert('RGB'))
        if arr.ndim != 3 or arr.shape[0] < 64:
            return None
        return arr
    except Exception:
        return None


def _load_video_file(path):
    try:
        import cv2
        cap = cv2.VideoCapture(path)
        out = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            out.append(fr[..., ::-1].copy())
        cap.release()
        return out
    except Exception:
        return []


def _camera_of(name):
    n = name.lower()
    if 'depth' in n or 'seg' in n or 'mask' in n:
        return 'other'
    if 'wrist' in n or 'hand' in n:
        return 'wrist'
    if 'front' in n or 'base' in n or 'third' in n or 'agent' in n:
        return 'front'
    return 'unknown'


def _phase_of(name):
    n = os.path.basename(name).lower()
    if re.search(r'(^|[_\-.\s])(demo|video|conditioning|reset|context)([_\-.\s]|$)', n):
        return 'demo'
    if re.search(r'(^|[_\-.\s])(exec|execution|obs)([_\-.\s]|$)', n):
        return 'exec'
    return 'unknown'


def _from_manifest(mpath, log):
    try:
        man = json.load(open(mpath))
    except Exception as e:
        log(f'manifest unreadable {mpath}: {e}')
        return []
    base = os.path.dirname(mpath)
    entries = []
    # entries: dicts with path-like strings and maybe camera / phase / index fields
    for path, v in mcpio.walk(man):
        if isinstance(v, dict):
            imgs = [(k, x) for k, x in v.items() if isinstance(x, str) and x.lower().endswith(IMG_EXT + VID_EXT)]
            if not imgs:
                continue
            idx = None
            for ik in ('frame_index', 'index', 'frame', 'step', 'i', 't'):
                if isinstance(v.get(ik), (int, float)) and not isinstance(v.get(ik), bool):
                    idx = float(v[ik])
                    break
            cam0 = v.get('camera', v.get('cam', v.get('view', '')))
            ph = str(v.get('phase', v.get('kind', v.get('tag', v.get('stage', '')))))
            for k, x in imgs:
                cam = (str(cam0) + ' ' if cam0 else '') + k + ' ' + os.path.basename(x)
                entries.append((x, cam, ph + ' ' + os.path.basename(x), idx, len(entries)))
    if entries and all(e[3] is not None for e in entries):
        entries.sort(key=lambda e: (e[3], e[4]))
    entries = [(p, cam, ph) for p, cam, ph, _, _ in entries]
    if not entries:
        for path, x in _strings(man):
            if x.lower().endswith(IMG_EXT + VID_EXT):
                entries.append((x, x, x))
    out = []
    seen = set()
    for p, cam, ph in entries:
        rp = _resolve(p, [base, os.path.dirname(base)])
        if rp is None or rp in seen:
            continue
        seen.add(rp)
        out.append((rp, _camera_of(cam), _phase_of(ph)))
    return out


def gather_candidates(metas, log=print):
    """Return list of (sequence_name, [(path, camera, phase)]) candidates, best first."""
    seqs = []
    # 1) paths mentioned in replies
    mentioned = []
    for m in metas:
        for path, s in _strings(m):
            if ('/' in s or s.endswith(IMG_EXT + VID_EXT + ('.json',))) and len(s) < 400:
                mentioned.append(s)
    for s in mentioned:
        rp = _resolve(s, [])
        if rp is None:
            continue
        if rp.endswith('.json'):
            ent = _from_manifest(rp, log)
            if ent:
                seqs.append(('reply-manifest:' + rp, ent))
        elif os.path.isdir(rp):
            for mp in sorted(glob.glob(os.path.join(rp, '**', 'manifest.json'), recursive=True)):
                ent = _from_manifest(mp, log)
                if ent:
                    seqs.append(('reply-dir-manifest:' + mp, ent))
    # 2) run directories on disk
    runs = sorted(glob.glob(os.path.join(RUNS, '*')), key=lambda p: os.path.getmtime(p), reverse=True)
    for run in runs[:3]:
        mans = glob.glob(os.path.join(run, '**', 'manifest.json'), recursive=True)
        mans.sort(key=lambda p: (os.path.getmtime(p), _natkey(p)))
        for mp in mans:
            ent = _from_manifest(mp, log)
            if ent:
                seqs.append(('run-manifest:' + mp, ent))
        # loose image files grouped by directory
        dirs = {}
        for p in glob.glob(os.path.join(run, '**', '*'), recursive=True):
            if p.lower().endswith(IMG_EXT + VID_EXT):
                dirs.setdefault(os.path.dirname(p), []).append(p)
        for d, files in sorted(dirs.items(), key=lambda kv: min(os.path.getmtime(f) for f in kv[1])):
            files.sort(key=_natkey)
            seqs.append(('run-dir:' + d, [(f, _camera_of(os.path.basename(f)), _phase_of(f)) for f in files]))
    return seqs


def score_sequence(name, ent):
    n = name.lower()
    s = 0
    if any(k in n for k in ('reset', 'demo', 'video', 'conditioning', 'context')):
        s += 50
    if any(ph == 'demo' for _, _, ph in ent):
        s += 40
    nf = sum(1 for _, cam, _ in ent if cam in ('front', 'unknown'))
    s += min(nf, 400) / 10.0
    return s


def load_front_frames(metas, log=print, max_frames=1500):
    seqs = gather_candidates(metas, log)
    log(f'video: {len(seqs)} candidate sequences: ' + '; '.join(f'{nm} ({len(e)})' for nm, e in seqs[:8]))
    if not seqs:
        return [], 'none'
    best = None
    for idx, (nm, ent) in enumerate(seqs):
        sc = score_sequence(nm, ent) - 0.01 * idx
        if best is None or sc > best[0]:
            best = (sc, nm, ent)
    _, nm, ent = best
    # choose front frames; if phases are tagged keep demo frames plus the first exec frame
    has_front = any(cam == 'front' for _, cam, _ in ent)
    sel = [e for e in ent if (e[1] == 'front' if has_front else e[1] in ('unknown',))]
    if any(ph == 'demo' for _, _, ph in sel):
        demo = [e for e in sel if e[2] == 'demo']
        ex = [e for e in sel if e[2] == 'exec']
        sel = demo + ex[:1]
    frames = []
    for p, cam, ph in sel[:max_frames]:
        if p.lower().endswith(VID_EXT):
            frames.extend(_load_video_file(p))
            continue
        a = _load_rgb(p)
        if a is None:
            continue
        frames.append(a)
    # drop wrist-looking frames if camera names were unknown
    if not has_front:
        kept = [f for f in frames if not mcpio.is_wrist_view(f)]
        if len(kept) >= 5:
            frames = kept
    log(f'video: using {nm}: {len(frames)} front frames')
    return frames, nm

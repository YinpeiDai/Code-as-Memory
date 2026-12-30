"""Locate the conditioning video and estimate the cube positions it shows.

The live format was never observed (no exploration episodes). Sources tried, in order:
  1. extra RGB image blocks in the first observe reply (or any reply passed in),
  2. file paths named in reply JSON,
  3. frames saved under /workspace/runtime/autonomous_controller/runs/<run>/frames/ (newest run).
Expert demonstration data (runtime/experts, runtime/demonstrations) is never read.
"""
import json
import os
import time

import numpy as np
import cv2

import percep
import obs as O

RUN_ROOTS = ['/workspace/runtime/autonomous_controller/runs', '/workspace/runtime/autonomous_controller']
if os.environ.get('UNMASK_TEST_RUNS'):  # offline tests only
    RUN_ROOTS = [os.environ['UNMASK_TEST_RUNS'], os.environ['UNMASK_TEST_RUNS']]
EXCLUDE = ('experts', 'demonstrations', '/code/')
IMG_EXT = ('.png', '.jpg', '.jpeg', '.webp', '.bmp')
VID_EXT = ('.mp4', '.avi', '.webm', '.mkv', '.gif')
MAX_FILES = 4000


def log(*a):
    print('[video]', *a, flush=True)


def classify_cam(im):
    """'wrist' if the gripper fingers occupy the bottom-left corner, else 'front'."""
    try:
        h = percep.hsv(im)
        H, W = im.shape[:2]
        reg = h[int(H * 0.78):, :]
        low_sat = (reg[..., 1] < 60).mean()
        # demos: front 0.00 always, wrist 0.32-0.92 (gripper in the bottom band)
        return 'wrist' if low_sat > 0.12 else 'front'
    except Exception:
        return 'front'


def to256(im):
    if im is None:
        return None
    if im.ndim == 2:
        return None
    if im.shape[0] != 256 or im.shape[1] != 256:
        im = cv2.resize(im, (256, 256), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(im[:, :, :3])


def cam_from_name(name):
    n = name.lower()
    if 'depth' in n or 'seg' in n or 'mask' in n:
        return 'skip'
    if 'front' in n or 'base' in n or 'third' in n or 'agent' in n:
        return 'front'
    if 'wrist' in n or 'hand' in n or 'eye' in n:
        return 'wrist'
    return None


def load_image(path):
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if im is None or im.ndim != 3 or im.dtype != np.uint8:
        return None
    im = cv2.cvtColor(im[:, :, :3], cv2.COLOR_BGR2RGB)
    return to256(im)


def load_video(path, maxf=400):
    out = []
    try:
        cap = cv2.VideoCapture(path)
        while len(out) < maxf:
            ok, fr = cap.read()
            if not ok:
                break
            out.append(to256(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)))
        cap.release()
    except Exception as e:
        log('video read fail', path, e)
    return out


def load_array_file(path):
    out = []
    try:
        if path.endswith('.npy'):
            arrs = [np.load(path, allow_pickle=False)]
        else:
            z = np.load(path, allow_pickle=False)
            arrs = [z[k] for k in z.files]
        for a in arrs:
            if a.dtype != np.uint8:
                continue
            if a.ndim == 3 and a.shape[-1] == 3:
                out.append(to256(a))
            elif a.ndim == 4 and a.shape[-1] == 3:
                out.extend(to256(x) for x in a[:400])
    except Exception as e:
        log('array read fail', path, e)
    return out


def candidate_files(extra_paths=()):
    files = []
    seen = set()

    def add_dir(d):
        for root, dirs, fs in os.walk(d):
            if any(x in root for x in EXCLUDE):
                dirs[:] = []
                continue
            dirs.sort()
            for f in sorted(fs):
                p = os.path.join(root, f)
                if p not in seen:
                    seen.add(p)
                    files.append(p)
                if len(files) > MAX_FILES:
                    return

    for p in extra_paths:
        q = p if os.path.isabs(p) else os.path.join('/workspace', p)
        if any(x in q for x in EXCLUDE):
            continue
        try:
            if os.path.isdir(q):
                add_dir(q)
            elif os.path.isfile(q) and q not in seen:
                seen.add(q)
                files.append(q)
                # the containing directory probably holds the other frames
                add_dir(os.path.dirname(q))
        except Exception:
            pass
    runs_root = RUN_ROOTS[0]
    run_dirs = []
    try:
        if os.path.isdir(runs_root):
            run_dirs = [os.path.join(runs_root, d) for d in os.listdir(runs_root)]
            run_dirs = [d for d in run_dirs if os.path.isdir(d)]
            run_dirs.sort(key=lambda d: os.path.getmtime(d), reverse=True)
    except Exception as e:
        log('list runs fail', e)
    # A fresh container holds only its own run; otherwise prefer the newest.
    for d in run_dirs[:1]:
        add_dir(d)
    if not run_dirs:
        try:
            add_dir(RUN_ROOTS[1])
        except Exception:
            pass
    return files


def gather_frames(replies=(), extra_paths=()):
    """Return list of (source, cam, rgb) frames that may belong to the conditioning video."""
    frames = []
    for r in replies:
        try:
            for i, hint, im in O.image_blocks(r):
                if im.ndim == 3 and im.dtype == np.uint8:
                    im = to256(im)
                    c = cam_from_name(hint) or classify_cam(im)
                    if c != 'skip':
                        frames.append(('reply', c, im))
        except Exception as e:
            log('reply images fail', e)
    paths = list(extra_paths)
    for r in replies:
        try:
            paths += O.find_paths(O.text_json(r))
        except Exception:
            pass
    files = candidate_files(paths)
    log('candidate files', len(files), files[:5])
    t0 = time.time()
    for p in files:
        if time.time() - t0 > 240:
            log('frame loading time cap')
            break
        pl = p.lower()
        name = os.path.basename(pl)
        try:
            if pl.endswith(IMG_EXT):
                c = cam_from_name(name) or cam_from_name(os.path.dirname(pl)[-40:])
                if c == 'skip':
                    continue
                im = load_image(p)
                if im is None:
                    continue
                frames.append((p, c or classify_cam(im), im))
            elif pl.endswith(VID_EXT):
                c = cam_from_name(name)
                if c == 'skip':
                    continue
                for im in load_video(p):
                    frames.append((p, c or classify_cam(im), im))
            elif pl.endswith(('.npy', '.npz')):
                for im in load_array_file(p):
                    frames.append((p, cam_from_name(name) or classify_cam(im), im))
            elif name == 'manifest.json':
                try:
                    with open(p) as fh:
                        txt = fh.read(4000)
                    log('manifest', p, txt[:600].replace('\n', ' '))
                except Exception:
                    pass
        except Exception as e:
            log('load fail', p, e)
    return frames


# Cube blob size limits (pixels) seen in demos: front 84-190 at home view, wrist similar.
CUBE_AREA = {'front': (25, 600), 'wrist': (25, 900)}


def wood_fraction(im):
    h = percep.hsv(im)
    m = (h[..., 0] >= 3) & (h[..., 0] <= 25) & (h[..., 1] > 80) & (h[..., 2] > 60)
    return float(m.mean())  # demos: front >= 0.75, wrist >= 0.60


def estimate_cubes(frames):
    """{color: (x, y)} world positions of cubes, median over frames showing them."""
    per = {c: {'front': [], 'wrist': []} for c in O.COLORS}
    used = 0
    for src, cam, im in frames:
        try:
            if wood_fraction(im) < 0.3:  # not a camera view of this table (e.g. colour-mapped depth)
                continue
            cubes = percep.find_cubes(im)
        except Exception:
            continue
        if not cubes:
            continue
        lo, hi = CUBE_AREA.get(cam, (25, 900))
        good = {c: v for c, v in cubes.items() if lo <= v[2] <= hi}
        if not good:
            continue
        used += 1
        for c, (u, v, a, bb) in good.items():
            if cam == 'wrist':
                p = percep.ray_plane(u, v, percep.CUBE_Z, percep.WRIST_K, percep.WRIST_E_HOME)
            else:
                p = percep.ray_plane(u, v, percep.CUBE_Z)
            if abs(p[0]) < 0.5 and abs(p[1]) < 0.5:
                per[c][cam].append(p[:2])
    res = {}
    for c in O.COLORS:
        for cam in ('front', 'wrist'):
            pts = per[c][cam]
            if len(pts) >= 1:
                arr = np.array(pts)
                med = np.median(arr, axis=0)
                # robust: keep points near the median (cube does not move in the video)
                keep = arr[np.linalg.norm(arr - med, axis=1) < 0.02]
                if len(keep):
                    med = keep.mean(0)
                res.setdefault(c, (float(med[0]), float(med[1]), cam, len(pts)))
    log('frames with cubes', used, 'estimates', res)
    return res

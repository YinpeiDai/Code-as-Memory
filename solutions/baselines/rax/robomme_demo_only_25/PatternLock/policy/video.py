"""Locate and load the conditioning-video frames without knowing their exact delivery format."""
import base64, io, json, os, re, time
import numpy as np
from PIL import Image

import perception as P

IMG_EXT = ('.png', '.jpg', '.jpeg', '.webp', '.bmp')


def decode_b64_image(data):
    try:
        im = Image.open(io.BytesIO(base64.b64decode(data)))
        return to_rgb(im)
    except Exception:
        return None


def to_rgb(im):
    if im.mode not in ('RGB', 'RGBA'):
        return None
    a = np.asarray(im.convert('RGB'))
    if a.ndim != 3 or a.shape[2] != 3 or a.shape[0] < 64:
        return None
    return a


def load_image(path):
    try:
        with Image.open(path) as im:
            return to_rgb(im)
    except Exception:
        return None


def is_front(img):
    """Front camera images show the button grid exactly at the projected node pixels on a wood table."""
    if img is None:
        return False
    try:
        if img.shape[0] != img.shape[1]:
            return False
        best = max(P.button_score(img, g) for g in P.GRIDS)
        # wood check: lower-middle of the image is orange-brown table
        h = img.shape[0]
        patch = img[int(0.6 * h):int(0.9 * h), int(0.2 * h):int(0.8 * h)].reshape(-1, 3).astype(int)
        wood = np.mean((patch[:, 0] > patch[:, 1] + 25) & (patch[:, 1] > patch[:, 2] + 10))
        return best > 0.35 and wood > 0.5
    except Exception:
        return False


def _num_key(path):
    name = os.path.basename(path)
    nums = [int(n) for n in re.findall(r'\d+', name)]
    return (nums, name)


def files_under(root, max_files=20000):
    out = []
    for dp, dn, fn in os.walk(root):
        for f in fn:
            if f.lower().endswith(IMG_EXT):
                out.append(os.path.join(dp, f))
                if len(out) >= max_files:
                    return out
    return out


def candidate_run_dirs(log):
    """Run directories that might belong to this episode, newest first."""
    roots = []
    for base in ['/workspace/runtime/autonomous_controller/runs', '/workspace/runtime/autonomous_controller']:
        if os.path.isdir(base):
            try:
                for d in os.listdir(base):
                    p = os.path.join(base, d)
                    if os.path.isdir(p) and d != 'runs':
                        roots.append(p)
            except Exception as e:
                log(f'listdir {base} failed: {e}')
    roots.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return roots


def frames_from_files(log, exclude_names=('exec',)):
    """Return list of front RGB frames in order from the newest run dir that has them."""
    for root in candidate_run_dirs(log):
        files = files_under(root)
        if not files:
            continue
        log(f'run dir {root}: {len(files)} image files; sample {[os.path.relpath(f, root) for f in files[:4]]}')
        named_front = [f for f in files if 'front' in os.path.basename(f).lower()]
        demo_like = [f for f in named_front if re.search(r'demo|reset|condition|video|context', f.lower())]
        groups = []
        if demo_like:
            groups.append(('demo-named', demo_like))
        if named_front:
            groups.append(('front-named', [f for f in named_front
                                           if not any(x in os.path.basename(f).lower() for x in exclude_names)] or named_front))
        groups.append(('all', [f for f in files if 'wrist' not in os.path.basename(f).lower()
                               and 'depth' not in os.path.basename(f).lower()]))
        for label, group in groups:
            # sort by directory then numeric content of filename
            group = sorted(set(group), key=lambda f: (os.path.dirname(f), _num_key(f)))
            imgs = []
            for f in group:
                a = load_image(f)
                if a is not None and is_front(a):
                    imgs.append(a)
            log(f'  group {label}: {len(group)} files -> {len(imgs)} front frames')
            if len(imgs) >= 3:
                return imgs, f'{root}:{label}'
    return [], None


def walk_json(obj, fn, depth=0):
    if depth > 12:
        return
    fn(obj)
    if isinstance(obj, dict):
        for v in obj.values():
            walk_json(v, fn, depth + 1)
    elif isinstance(obj, list):
        for v in obj:
            walk_json(v, fn, depth + 1)


def frames_from_reply(reply, log):
    """Images embedded in an MCP reply (image blocks or base64/paths in the JSON)."""
    imgs = []
    paths = []
    for b in reply.get('content', []) if isinstance(reply, dict) else []:
        t = b.get('type')
        if t == 'image' and b.get('data'):
            a = decode_b64_image(b['data'])
            if a is not None:
                imgs.append(a)
        elif t == 'text':
            try:
                js = json.loads(b.get('text', ''))
            except Exception:
                continue

            def visit(o):
                if isinstance(o, str) and o.lower().endswith(IMG_EXT):
                    paths.append(o)
            walk_json(js, visit)
        elif t == 'resource' and isinstance(b.get('resource'), dict):
            r = b['resource']
            if r.get('blob'):
                a = decode_b64_image(r['blob'])
                if a is not None:
                    imgs.append(a)
    for p in paths:
        full = p if os.path.isabs(p) else os.path.join('/workspace', p)
        a = load_image(full)
        if a is not None:
            imgs.append(a)
    fronts = [a for a in imgs if is_front(a)]
    log(f'reply: {len(imgs)} images ({len(paths)} paths) -> {len(fronts)} front')
    return fronts

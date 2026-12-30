"""MCP reply parsing: JSON meta + decoded images (RGB uint8, depth metres)."""
import base64, json, glob, os
import numpy as np
import cv2

ROOT = '/workspace'


def parse(reply):
    content = reply.get('content', []) if isinstance(reply, dict) else reply
    meta, blobs = None, []
    for b in content:
        if b.get('type') == 'text' and meta is None:
            try:
                meta = json.loads(b['text'])
            except Exception:
                pass
        elif b.get('type') == 'image':
            blobs.append(b)
    if meta is None and isinstance(reply, dict) and 'structuredContent' in reply:
        meta = reply['structuredContent']
    meta = meta or {}
    imgs = {}
    for att in meta.get('attachments', []):
        idx = att.get('content_index')
        if idx is None or idx - 1 >= len(blobs) or idx < 1:
            continue
        raw = base64.b64decode(blobs[idx - 1]['data'])
        arr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
        if arr is None:
            continue
        key = f"{att['camera']}_{att['kind']}"
        if att['kind'] == 'rgb':
            if arr.ndim == 3:
                arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB if arr.shape[2] == 3 else cv2.COLOR_BGRA2RGB)
        else:
            mpu = (meta.get('depth', {}).get(att['camera'], {}) or {}).get('meters_per_unit', 0.001)
            if arr.ndim == 3:
                arr = arr[..., 0]
            arr = arr.astype(np.float64) * mpu
        imgs[key] = arr
    return meta, imgs


def load_rgb(path):
    p = path if os.path.isabs(path) else os.path.join(ROOT, path)
    a = cv2.imread(p, cv2.IMREAD_COLOR)
    return None if a is None else cv2.cvtColor(a, cv2.COLOR_BGR2RGB)


def load_depth(path, mpu=0.001):
    p = path if os.path.isabs(path) else os.path.join(ROOT, path)
    a = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    if a is None:
        return None
    if a.ndim == 3:
        a = a[..., 0]
    return a.astype(np.float64) * mpu


def find_manifest(meta):
    """Manifest of the conditioning video: a frame sequence that contains 'demo' frames.
    Prefer the run named by the reply's frame_sequence, else the newest run."""
    runs = []
    fs = meta.get('frame_sequence') or {}
    mp = fs.get('manifest_path')
    if mp:
        mp = mp if os.path.isabs(mp) else os.path.join(ROOT, mp)
        runs.append(os.path.dirname(os.path.dirname(mp)))
    for r in sorted(glob.glob(os.path.join(ROOT, 'runtime/autonomous_controller/runs/*/frames')),
                    key=os.path.getmtime, reverse=True):
        if r not in runs:
            runs.append(r)
    for r in runs:
        for c in sorted(glob.glob(os.path.join(r, 'sequence_*/manifest.json'))):
            try:
                m = json.load(open(c))
            except Exception:
                continue
            if any(f.get('phase') == 'demo' for f in m.get('frames', [])):
                return c, m
    return None, None

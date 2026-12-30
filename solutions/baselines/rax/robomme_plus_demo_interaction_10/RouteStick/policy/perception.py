import base64, io, glob, json, os
import numpy as np
from PIL import Image
from geom import backproject
from scene import detect

def decode_obs(reply):
    """Return dict(meta, front_rgb, wrist_rgb, front_depth, wrist_depth) from an observe/step reply."""
    content = reply.get('content', [])
    meta = {}
    for b in content:
        if b.get('type') == 'text':
            try:
                meta = json.loads(b['text']); break
            except Exception:
                pass
    out = dict(meta=meta)
    for a in meta.get('attachments', []) or []:
        idx = a.get('content_index')
        if idx is None or idx >= len(content):
            continue
        b = content[idx]
        if b.get('type') != 'image':
            continue
        im = np.array(Image.open(io.BytesIO(base64.b64decode(b['data']))))
        key = f"{a.get('camera')}_{a.get('kind')}"
        if a.get('kind') == 'depth':
            im = im.astype(np.float64) * float((meta.get('depth', {}).get(a.get('camera'), {}) or {}).get('meters_per_unit', 0.001))
        out[key] = im
    return out

def cam(meta, name):
    cp = meta['camera_poses'][name]
    K = np.array(meta['camera_intrinsics'][name]['matrix'], float)
    return K, np.array(cp['position_m'], float), np.array(cp['quaternion_wxyz'], float)

def find_video_manifest(roots=('/workspace/runtime/autonomous_controller/runs',)):
    cands = []
    for r in roots:
        cands += glob.glob(os.path.join(r, '*', 'frames', '*', 'manifest.json'))
    best = None
    for p in cands:
        try:
            m = json.load(open(p))
        except Exception:
            continue
        frames = m.get('frames', [])
        nd = sum(1 for f in frames if f.get('phase') == 'demo')
        if nd == 0:
            continue
        key = (os.path.getmtime(p), nd)
        if best is None or key > best[0]:
            best = (key, p, m)
    return (best[1], best[2]) if best else (None, None)

def load_frame(manifest_path, frame, kinds=('front_rgb', 'front_depth', 'wrist_depth')):
    out = dict(meta=frame)
    base = os.path.dirname(manifest_path)
    files = {f"{f['camera']}_{f['kind']}": f['path'] for f in frame.get('files', [])}
    for k in kinds:
        p = files.get(k)
        cand = []
        if p:
            cand += [p, os.path.join('/workspace', p), os.path.join(base, os.path.basename(p))]
        cand.append(os.path.join(base, 'frame_%06d_%s.png' % (frame['frame_index'], k)))
        for c in cand:
            if os.path.exists(c):
                im = np.array(Image.open(c))
                if k.endswith('depth'):
                    im = im.astype(np.float64) * 0.001
                out[k] = im
                break
    return out

def scene_of(obs):
    K, pos, q = cam(obs['meta'], 'front')
    return detect(obs['front_rgb'], obs['front_depth'], K, pos, q)

def stick_dz(obs):
    m = obs['meta']; tcp = np.array(m['state'][:3])
    K, pos, q = cam(m, 'wrist')
    d = obs['wrist_depth']
    mask = (d > 0) & (d < 0.3)
    if mask.sum() < 50:
        return None
    P, vs, us = backproject(d, K, pos, q, mask)
    zs = np.sort(P[:, 2] - tcp[2])
    return float(zs[min(5, len(zs) - 1)])

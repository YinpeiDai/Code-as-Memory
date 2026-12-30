"""Parse the conditioning video (front + wrist RGB-D): where each coloured cube was hidden."""
import json, os
import numpy as np
from PIL import Image
from scipy import ndimage
import robot as rb
import percept as pc
from robot import log

MERGE = 0.04
MIN_Z = 0.012
MIN_HITS = 8


def load_manifest(meta):
    fs = meta.get('frame_sequence') or {}
    mp = fs.get('manifest_path')
    for p in ([mp, os.path.join('/workspace', mp)] if mp else []):
        if os.path.exists(p):
            with open(p) as f:
                return json.load(f), os.path.dirname(p), fs.get('frame_path_pattern')
    return None, None, None


def frame_path(d, pattern, idx, cam, kind):
    if pattern:
        p = pattern.format(frame_index=idx, camera=cam, kind=kind)
        for q in (p, os.path.join('/workspace', p)):
            if os.path.exists(q):
                return q
    return os.path.join(d, 'frame_%06d_%s_%s.png' % (idx, cam, kind))


def in_workspace(xyz):
    return -0.45 < xyz[0] < 0.25 and abs(xyz[1]) < 0.45


def detect_cubes(rgb, P):
    """Cube detections in one image: chromatic (hue), black, white (low white blobs)."""
    out = []
    for c in pc.cubes(rgb, P):
        if 'xyz' in c and c['n'] >= 8 and MIN_Z < c['xyz'][2] < 0.06 and in_workspace(c['xyz']):
            out.append((c['color'], c['xyz'], c['n']))
    a = rgb.astype(int)
    z = P[..., 2]
    dark = (a.max(-1) < 60) & (z < 0.05) & (z > 0.004)
    lab, n = ndimage.label(dark)
    for k in range(1, n + 1):
        s = lab == k
        if s.sum() >= 12:
            xyz = np.median(P[s], 0)
            if in_workspace(xyz) and xyz[2] > MIN_Z:
                out.append(('black', xyz, int(s.sum())))
    wh = (a.min(-1) > 150) & ((a.max(-1) - a.min(-1)) < 35) & (z > 0.004) & (z < 0.1)
    lab, n = ndimage.label(wh)
    for k in range(1, n + 1):
        s = lab == k
        if s.sum() >= 15:
            pts = P[s]
            if pts[:, 2].max() < 0.045:
                xyz = np.median(pts, 0)
                if in_workspace(xyz) and xyz[2] > MIN_Z:
                    out.append(('white', xyz, int(s.sum())))
    return out


def analyse(meta, stride=2):
    man, d, pattern = load_manifest(meta)
    if man is None:
        log('video: manifest not found', (meta.get('frame_sequence') or {}).get('manifest_path'))
        return None
    frames = man.get('frames', [])
    n = len(frames)
    log('video: frames', n)
    tracks = []
    idxs = list(range(0, n, stride))
    if idxs[-1] != n - 1:
        idxs.append(n - 1)
    for t in idxs:
        fr = frames[t]
        fi = fr.get('frame_index', t)
        for cam in ('front', 'wrist'):
            try:
                rgb = np.array(Image.open(frame_path(d, pattern, fi, cam, 'rgb')))[..., :3]
                dep = np.array(Image.open(frame_path(d, pattern, fi, cam, 'depth'))).astype(float)
                dep *= float(((fr.get('depth') or {}).get(cam) or {}).get('meters_per_unit', 0.001))
                K = (fr.get('camera_intrinsics') or meta.get('camera_intrinsics'))[cam]['matrix']
                pose = (fr.get('camera_poses') or meta.get('camera_poses'))[cam]
                P = rb.backproject(dep, K, pose)
            except Exception as e:
                log('video: frame load failed', fi, cam, e)
                continue
            for color, xyz, npx in detect_cubes(rgb, P):
                best = None
                for tr in tracks:
                    if tr['color'] == color and np.linalg.norm(tr['xyz'][:2] - xyz[:2]) < MERGE:
                        best = tr
                        break
                if best is None:
                    tracks.append({'color': color, 'xyz': xyz, 'n': npx, 'first': t, 'last': t, 'cams': {cam}, 'hits': 1})
                else:
                    best['last'] = max(best['last'], t)
                    best['hits'] += 1
                    best['cams'].add(cam)
                    if npx > best['n']:
                        best['xyz'], best['n'] = xyz, npx
    end = idxs[-1]
    hidden = []
    for tr in tracks:
        samples = (tr['last'] - tr['first']) / stride + 1
        tr['density'] = tr['hits'] / samples
        tr['hidden'] = bool(tr['last'] < end - 3 * stride and tr['hits'] >= MIN_HITS and tr['density'] >= 0.6)
        log('video cube:', tr['color'], np.round(tr['xyz'], 3).tolist(), 'frames', tr['first'], tr['last'],
            'hits', tr['hits'], 'dens', round(tr['density'], 2), 'cams', sorted(tr['cams']), 'hidden', tr['hidden'])
        if tr['hidden']:
            hidden.append(tr)
    return hidden

"""Conditioning-video analysis from the frame-sequence manifest (cam_robomme_plus).

The manifest lists every frame (phase 'demo' for the video, then the first 'exec' frame) with
the robot state.  Placements = gripper releases at low height over a target; target identities
are tracked through the shuffles with track.detect_bullseyes + track.track_points.
"""
import glob
import json
import os
import time

import numpy as np

import track

WS = '/workspace'


def _find_manifest(fs, log):
    cands = []
    if fs and fs.get('manifest_path'):
        p = fs['manifest_path']
        cands.append(p if os.path.isabs(p) else os.path.join(WS, p))
    for p in sorted(glob.glob(WS + '/runtime/autonomous_controller/runs/*/frames/sequence_000000/manifest.json'),
                    key=lambda p: -os.path.getmtime(p)):
        if p not in cands:
            cands.append(p)
    for p in cands:
        if os.path.isfile(p):
            return p
    log('manifest not found; candidates', cands[:3])
    return None


def _load_rgb(path):
    from PIL import Image
    return np.asarray(Image.open(path).convert('RGB'))


def load(fs, log, wait_s=30.0):
    t0 = time.time()
    man = None
    while time.time() - t0 < wait_s:
        man = _find_manifest(fs, log)
        if man:
            break
        time.sleep(2.0)
    if not man:
        return None
    m = json.load(open(man))
    d = os.path.dirname(man)
    frames = [f for f in m['frames'] if f.get('phase') == 'demo']
    if not frames:
        frames = m['frames'][:-1]
    pat = os.path.join(d, 'frame_%06d_front_rgb.png')
    out = []
    for f in frames:
        p = pat % f['frame_index']
        fl = f.get('files')
        if isinstance(fl, dict):
            for k, v in fl.items():
                if 'front' in k and 'rgb' in k and isinstance(v, str):
                    p = v if os.path.isabs(v) else os.path.join(WS, v)
        out.append((f['frame_index'], p, f.get('state')))
    log('manifest', man, 'demo frames', len(out))
    return out


def release_events(states, z_max=0.06):
    """Indices where the gripper opens (finger sum rises through the midpoint) at low height."""
    S = np.array([s if s is not None else [np.nan] * 8 for s in states], float)
    g = S[:, 6] + S[:, 7]
    hi = np.nanmax(g)
    ev = []
    closed = g < hi - 0.012
    for i in range(1, len(S)):
        if closed[i - 1] and not closed[i]:
            ev.append(i)
    return [(i, S[i, :3]) for i in ev if S[i, 2] < z_max], S


def _cube_colour_at(img, xyz):
    import perception as pc
    uv = pc.project(np.asarray(xyz, float))
    m = pc.color_masks(img)
    best = None
    vv, uu = np.mgrid[0:256, 0:256]
    disk = (uu - uv[0]) ** 2 + (vv - uv[1]) ** 2 <= 9 ** 2
    for c in ('red', 'green', 'blue'):
        n = int((m[c] & disk).sum())
        if best is None or n > best[1]:
            best = (c, n)
    return best if best and best[1] >= 6 else (None, 0)


def analyse(fs, color, nth, log):
    t0 = time.time()
    fr = load(fs, log)
    if not fr:
        return None
    # wait until the files exist
    for _ in range(20):
        if all(os.path.isfile(p) for _, p, _ in fr[-3:]):
            break
        time.sleep(1.0)
    dets = []
    imgs_keep = {}
    rel, S = release_events([s for _, _, s in fr])
    need = set()
    for i, _ in rel:
        for k in (i + 20, i + 30, i + 40):
            if k < len(fr):
                need.add(k)
    for k, (_, p, _) in enumerate(fr):
        try:
            img = _load_rgb(p)
        except Exception:
            dets.append([])
            continue
        dets.append(track.detect_bullseyes(img, thresh=0.05))
        if k in need:
            imgs_keep[k] = img
    log('bullseye detection %.1fs, frames %d' % (time.time() - t0, len(dets)))
    P, F = track.track_points(dets)
    slots = P[0]
    # consistency: at rest, identities should occupy distinct positions
    final = P[-1]
    log('tracks init', np.round(slots, 3).tolist(), 'final', np.round(final, 3).tolist(),
        'coast frames', (F == 2).sum(0).tolist(), 'heals', getattr(track.track_points, 'heals', None))
    places = []
    for i, xyz in rel:
        dist = np.linalg.norm(P[i] - xyz[:2], axis=1)
        t = int(np.argmin(dist))
        col = (None, 0)
        for k in (i + 30, i + 20, i + 40):
            if k in imgs_keep:
                col = _cube_colour_at(imgs_keep[k], [xyz[0], xyz[1], 0.02])
                if col[0]:
                    break
        log('release frame %d at %s -> target %d dist %.3f colour %s' % (i, np.round(xyz, 3).tolist(), t, dist[t], col))
        if dist[t] < 0.045:
            places.append(dict(frame=i, target=t, dist=float(dist[t]), colour=col[0]))
    sel = [p for p in places if p['colour'] in (None, color)]
    if any(p['colour'] == color for p in places):
        sel = [p for p in places if p['colour'] == color]
    log('placements', [(p['frame'], p['target'], p['colour']) for p in places], 'selected', len(sel))
    res = dict(places=sel, all_places=places, final=final.tolist(), answer_xy=None)
    if sel:
        k = len(sel) if nth == -1 else min(max(nth, 1), len(sel))
        if nth > len(sel):
            log('WARNING nth %d > placements %d' % (nth, len(sel)))
        t = sel[k - 1]['target']
        res['answer_target'] = t
        res['answer_xy'] = final[t].tolist()
    log('video answer', res.get('answer_target'), res['answer_xy'], 'time %.1fs' % (time.time() - t0))
    return res

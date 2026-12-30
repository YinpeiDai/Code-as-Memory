"""Classify the manner shown in the conditioning video from its manifest states (+ frame-0 cube position)."""
import json, os, glob
import numpy as np
from PIL import Image
from perception import View, cube_center, find_tools, ball_center

def find_manifest(meta):
    fs = (meta or {}).get('frame_sequence') or {}
    p = fs.get('manifest_path')
    cands = []
    if p:
        cands += [p, os.path.join('/workspace', p)]
    for c in cands:
        if os.path.exists(c): return c
    # fallback: newest sequence_000000 manifest under runs
    g = sorted(glob.glob('/workspace/runtime/autonomous_controller/runs/*/frames/sequence_000000/manifest.json'), key=os.path.getmtime)
    return g[-1] if g else None

def classify(manifest_path, log=print):
    m = json.load(open(manifest_path)); base = os.path.dirname(manifest_path)
    fr = [f for f in m['frames'] if f.get('phase') == 'demo' and f.get('state')]
    S = np.array([f['state'] for f in fr]); w = S[:,6] + S[:,7]
    info = dict(n=len(fr), w_min=float(w.min()) if len(w) else None)
    # demo frame-0 cube
    cube0 = None
    try:
        f0 = fr[0]; idx = f0['frame_index']
        rgb = np.array(Image.open(os.path.join(base, 'frame_%06d_wrist_rgb.png' % idx)))
        dep = np.array(Image.open(os.path.join(base, 'frame_%06d_wrist_depth.png' % idx)))
        c, n = cube_center(View(f0, 'wrist', rgb, dep))
        if c is not None: cube0 = c
    except Exception as e:
        log('demo cube0 failed', e)
    info['cube0'] = None if cube0 is None else [round(float(x),3) for x in cube0]
    # first close event: w drops below 0.07
    closed = np.nonzero(w < 0.07)[0]
    if len(closed) == 0:
        info['manner'] = 'push'; info['why'] = 'never closed'; return info
    i0 = closed[0]
    # settled width: median of w over next 40 frames after close start + 15
    seg = w[min(i0+15, len(w)-1): min(i0+60, len(w))]
    wc = float(np.median(seg)) if len(seg) else float(w[i0])
    pos = S[min(i0+15, len(S)-1), :3]
    info.update(close_frame=int(i0), w_closed=wc, close_pos=[round(float(x),3) for x in pos])
    d_cube = None if cube0 is None else float(np.linalg.norm(pos[:2]-cube0[:2]))
    info['d_cube'] = d_cube
    if wc < 0.012:
        info['manner'] = 'push'; info['why'] = 'closed empty'
    elif wc > 0.034:
        info['manner'] = 'pick'; info['why'] = 'cube-width grasp'
    elif wc > 0.0255:
        info['manner'] = 'hook'; info['why'] = 'hook-handle-width grasp'
    else:
        info['manner'] = 'peg'; info['why'] = 'peg-handle-width grasp'
    if d_cube is not None:
        if info['manner'] in ('hook', 'peg') and d_cube < 0.03: info['manner'] = 'pick'; info['why'] += ' but at cube -> pick'
        if info['manner'] == 'pick' and d_cube > 0.08: info['manner'] = 'hook'; info['why'] += ' but far from cube -> hook'
    return info


def _frame_views(base, f):
    out = {}
    for cam in ('wrist', 'front'):
        try:
            idx = f['frame_index']
            rgb = np.array(Image.open(os.path.join(base, 'frame_%06d_%s_rgb.png' % (idx, cam))))
            dep = np.array(Image.open(os.path.join(base, 'frame_%06d_%s_depth.png' % (idx, cam))))
            out[cam] = View(f, cam, rgb, dep)
        except Exception:
            pass
    return out

def classify2(manifest_path, log=print):
    """Manner = type of the object the demo grasps first (nearest object in demo frame 0 to the TCP at closing)."""
    info = classify(manifest_path, log=log)
    try:
        m = json.load(open(manifest_path)); base = os.path.dirname(manifest_path)
        fr = [f for f in m['frames'] if f.get('phase') == 'demo' and f.get('state')]
        if 'close_pos' not in info: return info
        cp = np.array(info['close_pos'][:2])
        V = _frame_views(base, fr[0])
        objs = []
        for cam in ('wrist', 'front'):
            v = V.get(cam)
            if v is None: continue
            c, n = cube_center(v)
            if c is not None and n >= 8: objs.append(('pick', c[:2], cam))
            b, nb = ball_center(v)
            if b is not None and nb >= 8: objs.append(('ball', b[:2], cam))
            for t in find_tools(v):
                objs.append((t['type'], t['grip'], cam))
        # cue lever: grasp high on a vertical dark post at the end of a pivoting rod
        try:
            from perception import find_lever
            lv = find_lever(V)
            if lv is not None:
                info['lever_post'] = [round(float(x), 3) for x in lv['post']]
                if np.linalg.norm(lv['post'] - cp) < 0.04 and info['close_pos'][2] > 0.07:
                    info['manner_width'] = info['manner']; info['manner'] = 'lever'
                    info['why'] = 'grasp on lever post (%.3f) at z %.3f' % (np.linalg.norm(lv['post'] - cp), info['close_pos'][2])
                    return info
        except Exception as e:
            log('lever check failed', repr(e))
        if not objs: return info
        d = [(float(np.linalg.norm(o[1] - cp)), o) for o in objs]
        d.sort(key=lambda x: x[0])
        info['objects'] = [(o[0], [round(float(x), 3) for x in o[1]], o[2], round(dd, 3)) for dd, o in d[:5]]
        dd, o = d[0]
        if dd < 0.06:
            # if both cams agree on the nearest type, trust it; else take the nearest
            info['manner_width'] = info['manner']
            info['manner'] = o[0]; info['why'] = 'nearest object at grasp: %s (%.3f)' % (o[0], dd)
    except Exception as e:
        log('classify2 failed', repr(e))
    return info

"""Conditioning-video analysis: picked object from the robot state, then track it through the swaps."""
import glob, json, os
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment as lsa

from robot2 import world_points
import percep


def find_manifest(meta, log=print):
    cands = []
    fs = (meta or {}).get('frame_sequence') or {}
    mp = fs.get('manifest_path')
    if mp:
        cands += [mp, os.path.join(os.getcwd(), mp), os.path.join('/workspace', mp)]
    for c in cands:
        if os.path.isfile(c):
            return c
    g = sorted(glob.glob('/workspace/runtime/autonomous_controller/runs/*/frames/sequence_000000/manifest.json'),
               key=os.path.getmtime)
    if g:
        log(f'[video] manifest from glob: {g[-1]}')
        return g[-1]
    return None


def grey_mask(rgb):
    im = rgb[..., :3].astype(np.int16)
    return (im.min(-1) > 110) & (im.max(-1) - im.min(-1) < 40)


class Frames:
    def __init__(self, mpath):
        self.dir = os.path.dirname(mpath)
        self.m = json.load(open(mpath))
        self.fr = self.m['frames']

    def _file(self, i, cam, kind):
        f = self.fr[i]
        files = f.get('files')
        if isinstance(files, dict):
            for k, v in files.items():
                if cam in k and kind in k:
                    p = v if os.path.isabs(v) else None
                    if p and os.path.isfile(p):
                        return p
        return os.path.join(self.dir, f'frame_{self.fr[i]["frame_index"]:06d}_{cam}_{kind}.png')

    def rgb(self, i, cam):
        return np.array(Image.open(self._file(i, cam, 'rgb')).convert('RGB'))

    def button(self, i=0):
        f = self.fr[i]; cam = 'front'
        d = np.array(Image.open(self._file(i, cam, 'depth'))).astype(np.float32)
        mpu = ((f.get('depth') or {}).get(cam) or {}).get('meters_per_unit', 0.001)
        P = world_points(d * mpu, f['camera_poses'][cam], f['camera_intrinsics'][cam]['matrix'])
        return percep.find_button(P, self.rgb(i, cam), d)

    def points_grey(self, i, cam):
        f = self.fr[i]
        d = np.array(Image.open(self._file(i, cam, 'depth'))).astype(np.float32)
        mpu = ((f.get('depth') or {}).get(cam) or {}).get('meters_per_unit', 0.001)
        P = world_points(d * mpu, f['camera_poses'][cam], f['camera_intrinsics'][cam]['matrix'])
        valid = d > 0
        g = percep.lowsat_mask(self.rgb(i, cam))
        return P[valid], g[valid]

    def points(self, i, cam, drop_grey=False):
        f = self.fr[i]
        d = np.array(Image.open(self._file(i, cam, 'depth'))).astype(np.float32)
        mpu = ((f.get('depth') or {}).get(cam) or {}).get('meters_per_unit', 0.001)
        P = world_points(d * mpu, f['camera_poses'][cam], f['camera_intrinsics'][cam]['matrix'])
        valid = d > 0
        if drop_grey:
            rgb = np.array(Image.open(self._file(i, cam, 'rgb')).convert('RGB'))
            valid &= ~grey_mask(rgb)
        return P[valid]

    def dets(self, i, unit=None, button=None):
        pts = []; grs = []
        for cam in ('front', 'wrist'):
            try:
                P, g = self.points_grey(i, cam)
                pts.append(P); grs.append(g)
            except Exception:
                pass
        G, H = percep.occ_grid(pts, grey_sets=grs)
        G = percep.mask_button(G, H, button)
        D = percep.detect(G, H, unit=unit)
        if unit:
            D = [d for d in D if d['n'] >= 0.2 * unit]
        return D


def pick_events(frames):
    ev = []; prev = None
    for i, f in enumerate(frames):
        s = f['state']; g = s[6] + s[7]
        if prev is not None and s[2] < 0.10:
            if prev > 0.07 >= g:
                ev.append(('close', i, np.array(s[:3])))
            if prev < 0.07 <= g:
                ev.append(('open', i, np.array(s[:3])))
        prev = g
    return ev


def analyse(mpath, log=print, stride=1):
    V = Frames(mpath)
    fr = V.fr
    demo_idx = [i for i, f in enumerate(fr) if f.get('phase', 'demo') == 'demo'] or list(range(len(fr)))
    last = len(fr) - 1
    ev = pick_events(fr[:demo_idx[-1] + 1])
    log(f'[video] {len(fr)} frames, events: ' + ', '.join(f'{e[0]}@{e[1]}({e[2][0]:.3f},{e[2][1]:.3f},{e[2][2]:.3f})' for e in ev))
    closes = [e for e in ev if e[0] == 'close']
    if not closes:
        # no grasp seen: use the TCP xy at the lowest point of the video
        zs = [f['state'][2] for f in fr]
        i = int(np.argmin(zs)); xy = np.array(fr[i]['state'][:2])
        log(f'[video] no close event; lowest TCP at frame {i} xy {xy}')
        start = i
        ref = xy
    else:
        c = closes[0]
        opens = [e for e in ev if e[0] == 'open' and e[1] > c[1]]
        if opens:
            ref = opens[0][2][:2]; start = opens[0][1]
        else:
            ref = c[2][:2]; start = c[1]
    # first frame after the release with the arm well above the objects
    s = start
    while s < last and fr[s]['state'][2] < 0.12:
        s += 1
    btn = V.button(0)
    log(f'[video] button {None if btn is None else (np.round(btn[0], 3).tolist(), round(btn[1], 3), btn[2])}')
    D = V.dets(s, button=btn)
    if not D:
        return {'target': ref, 'ok': False, 'reason': 'no detections'}
    ns = sorted(d['n'] for d in D)
    unit = float(np.median(ns))
    D = V.dets(s, unit=unit, button=btn)
    T = np.array([d['xy'] for d in D]); Vel = np.zeros_like(T)
    dist = np.linalg.norm(T - ref, axis=1)
    tgt = int(np.argmin(dist))
    log(f'[video] tracking from frame {s}: {len(T)} objects, unit {unit:.0f} cells, release xy '
        f'({ref[0]:.3f},{ref[1]:.3f}) -> object {tgt} at ({T[tgt][0]:.3f},{T[tgt][1]:.3f}) d={dist[tgt]:.3f}')
    miss = 0; mism = 0; maxjump = 0.0; moved = 0.0
    idx = list(range(s + 1, last + 1, stride))
    if idx and idx[-1] != last:
        idx.append(last)
    for i in idx:
        D = V.dets(i, unit=unit, button=btn)
        if not D:
            miss += 1; continue
        P = np.array([d['xy'] for d in D])
        pred = T + Vel
        C = np.linalg.norm(pred[:, None] - P[None], axis=2)
        r, c = lsa(C)
        asg = {a: b for a, b in zip(r, c) if C[a, b] < 0.03 * stride ** 0.5 + 0.01 * (stride - 1)}
        if len(P) != len(T):
            mism += 1
        for k in range(len(T)):
            if k in asg:
                n = P[asg[k]]
                if k == tgt:
                    maxjump = max(maxjump, float(np.linalg.norm(n - pred[k])))
                    moved += float(np.linalg.norm(n - T[k]))
                Vel[k] = 0.5 * Vel[k] + 0.5 * (n - T[k]); T[k] = n
            else:
                T[k] = pred[k]; Vel[k] *= 0.5
                if k == tgt:
                    miss += 1
    log(f'[video] final target ({T[tgt][0]:.3f},{T[tgt][1]:.3f}); target path {moved:.3f} m, max pred err '
        f'{maxjump:.4f}, count mismatches {mism}, target unmatched {miss}')
    return {'target': T[tgt].copy(), 'all': T.copy(), 'tgt': tgt, 'ok': True, 'unit': unit,
            'mismatch': mism, 'miss': miss, 'start': s, 'button': btn}

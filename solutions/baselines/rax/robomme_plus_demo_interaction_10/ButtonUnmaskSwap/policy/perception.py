import colorsys

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

TOP_Z = (0.058, 0.092)
WS = ((-0.45, 0.195), (-0.34, 0.34))


def world_points(cam, depth_mm):
    return cam.backproject(depth_mm.astype(float) / 1000.0)


def in_ws(P, ws=WS):
    return (P[..., 0] > ws[0][0]) & (P[..., 0] < ws[0][1]) & (P[..., 1] > ws[1][0]) & (P[..., 1] < ws[1][1])


def blobs(mask, P, min_px):
    lab, n = ndimage.label(mask)
    out = []
    if n == 0:
        return out, lab
    idx = ndimage.find_objects(lab)
    for i, sl in enumerate(idx, 1):
        s = lab[sl] == i
        k = int(s.sum())
        if k < min_px:
            continue
        pts = P[sl][s]
        out.append(dict(xy=pts[:, :2].mean(0), n=k, ext=np.ptp(pts[:, :2], 0), pts=pts, label=i))
    return out, lab


def color_name(rgb):
    r, g, b = [float(x) / 255 for x in rgb]
    mx, mn = max(r, g, b), min(r, g, b)
    if mx - mn < 0.18:
        return 'black' if mx < 0.4 else 'white'
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    h *= 360
    if h < 20 or h >= 330:
        return 'red'
    if h < 48:
        return 'orange'
    if h < 75:
        return 'yellow'
    if h < 170:
        return 'green'
    if h < 255:
        return 'blue'
    return 'purple'


def detect_cubes(cam, rgb, depth_mm):
    P = world_points(cam, depth_mm)
    z = P[..., 2]
    m = (z > 0.022) & (z < 0.05) & in_ws(P) & (depth_mm > 0)
    out = []
    bl, lab = blobs(m, P, 8)
    for b in bl:
        if b['ext'].max() > 0.06:
            continue
        col = rgb[lab == b['label']].reshape(-1, 3).astype(float)
        med = np.median(col, 0)
        name = color_name(med)
        # buttons caps are gray (~150-165) and sit on a wide base: reject gray mid-level near buttons later
        out.append(dict(xy=b['xy'], color=name, rgb=med, n=b['n']))
    return out


def detect_buttons(cam, depth_mm, rgb):
    P = world_points(cam, depth_mm)
    z = P[..., 2]
    base = (z > 0.008) & (z < 0.022) & in_ws(P) & (P[..., 0] > -0.42)
    bl, lab = blobs(base, P, 25)
    out = []
    for b in bl:
        e = b['ext']
        if not (0.045 < e.max() < 0.1 and e.min() > 0.035):
            continue
        ctr = (b['pts'][:, :2].max(0) + b['pts'][:, :2].min(0)) / 2
        cap = (z > 0.024) & (z < 0.045) & (np.linalg.norm(P[..., :2] - ctr, axis=-1) < 0.03)
        if cap.sum() >= 8:
            ctr = P[cap][:, :2].mean(0)
        col = rgb[lab == b['label']].reshape(-1, 3).astype(float)
        med = np.median(col, 0)
        if med.max() - med.min() > 40:
            continue
        out.append(dict(xy=ctr, n=b['n']))
    return out


def detect_containers(cam, depth_mm, rgb=None, exclude_xy=None, exclude_r=0.0, min_depth_mm=0, pix_mask=None):
    P = world_points(cam, depth_mm)
    z = P[..., 2]
    m = (z > TOP_Z[0]) & (z < TOP_Z[1]) & in_ws(P) & (depth_mm > min_depth_mm)
    if pix_mask is not None:
        m &= ~pix_mask
    if rgb is not None:
        g = rgb.astype(int)
        m &= (g.min(2) > 80) & ((g.max(2) - g.min(2)) < 50)
    if exclude_xy is not None and exclude_r > 0:
        m &= np.linalg.norm(P[..., :2] - np.asarray(exclude_xy), axis=-1) > exclude_r
    bl, _ = blobs(m, P, 10)
    out = []
    for b in bl:
        e = b['ext']
        if e.max() > 0.075:   # merged blobs: split by k-means into 2
            pts = b['pts'][:, :2]
            c = [pts[np.argmin(pts[:, 0] + pts[:, 1])], pts[np.argmax(pts[:, 0] + pts[:, 1])]]
            if e[0] < e[1] * 0.6 or e[1] < e[0] * 0.6:
                ax = int(np.argmax(e))
                c = [pts[np.argmin(pts[:, ax])], pts[np.argmax(pts[:, ax])]]
            c = np.array(c)
            for _ in range(8):
                lab = np.argmin(np.linalg.norm(pts[:, None] - c[None], axis=2), 1)
                c = np.array([pts[lab == j].mean(0) if np.any(lab == j) else c[j] for j in range(2)])
            for j in range(2):
                sel = pts[lab == j]
                if len(sel) >= 10:
                    out.append(dict(xy=sel.mean(0), n=len(sel), pts=sel, merged=True))
            continue
        if e.max() < 0.015:
            continue
        out.append(dict(xy=b['xy'], n=b['n'], pts=b['pts'][:, :2], merged=False))
    return out


def fuse(dets_list, r=0.04):
    """Merge detection lists in priority order: later lists only add detections not near earlier ones."""
    out = []
    for dets in dets_list:
        add = [d for d in dets if all(np.linalg.norm(o['xy'] - d['xy']) > r for o in out)]
        out.extend(add)
    return out


class Track:
    def __init__(self, i, xy):
        self.id = i
        self.xy = np.array(xy, float)
        self.v = np.zeros(2)
        self.miss = 0
        self.content = None
        self.held = False
        self.last_pts = None
        self.history = []


class Tracker:
    def __init__(self, log):
        self.log = log
        self.tracks = []
        self.cubes = {}          # color -> list of xy (from the first frames)
        self.cube_obs = []
        self.button_xy = []
        self.clutter = []
        self.unused = []
        self.frozen = False
        self.max_gate = 0.2
        self.full_view = False
        self.stable_count = 0
        self.last_n = -1
        self.initialized = False
        self.still = 0
        self.t = 0

    def add_cubes(self, cubes):
        self.cube_obs.append(cubes)

    def _init_tracks(self, dets):
        self.tracks = [Track(i, d['xy']) for i, d in enumerate(dets)]
        # cube colour per container: Hungarian between containers and accumulated cube detections
        cubes = {}
        for obs in self.cube_obs[:4]:
            for c in obs:
                if any(np.linalg.norm(c['xy'] - b) < 0.05 for b in self.button_xy):
                    continue
                key = None
                for k, v in cubes.items():
                    if np.linalg.norm(v['xy'] - c['xy']) < 0.02:
                        key = k
                if key is None:
                    cubes[len(cubes)] = dict(xy=c['xy'].copy(), votes={c['color']: 1})
                else:
                    cubes[key]['votes'][c['color']] = cubes[key]['votes'].get(c['color'], 0) + 1
        cl = list(cubes.values())
        for c in cl:
            c['color'] = max(c['votes'], key=c['votes'].get)
        self.cube_list = cl
        if cl and self.tracks:
            D = np.array([[np.linalg.norm(t.xy - c['xy']) for c in cl] for t in self.tracks])
            r, cidx = linear_sum_assignment(D)
            for i, j in zip(r, cidx):
                if D[i, j] < 0.05:
                    self.tracks[i].content = cl[j]['color']
        self.log('tracks init:', [(t.id, t.xy.round(3).tolist(), t.content) for t in self.tracks],
                 'cubes:', [(c['color'], c['xy'].round(3).tolist()) for c in cl])
        self.initialized = True

    def update(self, dets, t, held_xy=None):
        self.t = t
        if self.clutter and dets:
            dets = [d for d in dets if min(np.linalg.norm(d["xy"] - c) for c in self.clutter) > 0.05]
        if not self.initialized:
            n = len(dets)
            if n >= 2 and n == self.last_n:
                self.stable_count += 1
            else:
                self.stable_count = 0
            self.last_n = n
            if self.stable_count >= 2 and len(self.cube_obs) > 0:
                self._init_tracks(dets)
            return
        act = [tr for tr in self.tracks if not tr.held]
        for tr in self.tracks:
            if tr.held and held_xy is not None:
                tr.xy = np.array(held_xy[:2], float)
        if self.frozen:
            return
        if not act:
            return
        pred = np.array([tr.xy + tr.v for tr in act])
        matched = set()
        used = set()
        if dets:
            DX = np.array([d['xy'] for d in dets])
            D = np.linalg.norm(pred[:, None] - DX[None], axis=2)
            for stage in (0, 1):
                ti = [i for i, tr in enumerate(act) if i not in matched and (stage == 1 or tr.miss <= 2)]
                dj = [j for j in range(len(dets)) if j not in used]
                if not ti or not dj:
                    continue
                gate = np.array([0.03 if stage == 0 else min(self.max_gate, 0.03 + 0.006 * act[i].miss) for i in ti])
                C = D[np.ix_(ti, dj)].copy()
                C[C > gate[:, None]] = 1e3
                r, c = linear_sum_assignment(C)
                for a, b in zip(r, c):
                    if C[a, b] >= 1e3:
                        continue
                    i, j = ti[a], dj[b]
                    tr = act[i]
                    if tr.miss >= 3:
                        self.log(f'reacq t={t} track {tr.id}/{tr.content} after miss {tr.miss} jump {np.linalg.norm(dets[j]["xy"] - tr.xy):.3f} at {np.round(dets[j]["xy"], 3).tolist()}')
                    nv = dets[j]['xy'] - tr.xy
                    if tr.miss > 0:
                        nv = np.zeros(2)
                    tr.v = 0.6 * tr.v + 0.4 * nv
                    tr.xy = dets[j]['xy'].copy()
                    tr.miss = 0
                    tr.last_pts = dets[j].get('pts')
                    matched.add(i); used.add(j)
            # stage 2: elimination in a full top-down view; leftover lost tracks take leftover detections
            if self.full_view:
                ti = [i for i, tr in enumerate(act) if i not in matched]
                dj = [j for j in range(len(dets)) if j not in used]
                if ti and len(ti) == len(dj) and all(act[i].miss >= 3 for i in ti):
                    C = D[np.ix_(ti, dj)].copy()
                    C[C > 0.45] = 1e3
                    r, c = linear_sum_assignment(C)
                    for a, b in zip(r, c):
                        if C[a, b] >= 1e3:
                            continue
                        i, j = ti[a], dj[b]
                        tr = act[i]
                        self.log(f'elim t={t} track {tr.id}/{tr.content} after miss {tr.miss} jump {np.linalg.norm(dets[j]["xy"] - tr.xy):.3f} at {np.round(dets[j]["xy"], 3).tolist()}')
                        tr.v = np.zeros(2)
                        tr.xy = dets[j]['xy'].copy()
                        tr.miss = 0
                        tr.last_pts = dets[j].get('pts')
                        matched.add(i); used.add(j)
        for i, tr in enumerate(act):
            if i not in matched:
                tr.miss += 1
                if tr.miss <= 6:
                    tr.xy = tr.xy + tr.v
                else:
                    tr.v *= 0.0
        self.unused = [dets[j] for j in range(len(dets)) if j not in used] if dets else []
        sp = max(np.linalg.norm(tr.v) for tr in act if tr.miss == 0) if any(tr.miss == 0 for tr in act) else 1.0
        self.still = self.still + 1 if sp < 0.0006 else 0

    def by_color(self, color):
        for tr in self.tracks:
            if tr.content == color:
                return tr
        return None

    def summary(self):
        return [(tr.id, tr.content, tr.xy.round(3).tolist(), round(float(np.linalg.norm(tr.v)), 4), tr.miss) for tr in self.tracks]

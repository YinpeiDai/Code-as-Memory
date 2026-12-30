"""Perception for ButtonUnmaskSwap (wood-table variant): cubes, buttons, container heightmap tracking."""
import math
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment

COLORS = {
    'red': (231, 5, 5), 'green': (8, 231, 8), 'blue': (6, 6, 231), 'yellow': (231, 231, 4),
    'orange': (231, 161, 9), 'purple': (176, 81, 214), 'white': (222, 222, 222), 'black': (54, 54, 54),
    'cyan': (6, 231, 231), 'magenta': (231, 6, 231), 'pink': (231, 120, 180), 'brown': (120, 70, 30),
    'gray': (150, 150, 150), 'grey': (150, 150, 150),
}
X0, X1, Y0, Y1, CELL = -0.45, 0.25, -0.33, 0.33, 0.0025
NX, NY = int(round((X1 - X0) / CELL)), int(round((Y1 - Y0) / CELL))


def color_name(rgb):
    import colorsys
    r, g, b = [float(x) / 255 for x in rgb]
    mx, mn = max(r, g, b), min(r, g, b)
    if mx - mn < 0.16:
        return 'white' if mx > 0.7 else ('black' if mx < 0.35 else 'gray')
    h = colorsys.rgb_to_hsv(r, g, b)[0] * 360
    for lim, name in ((15, 'red'), (45, 'orange'), (75, 'yellow'), (160, 'green'), (200, 'cyan'), (255, 'blue'),
                      (290, 'purple'), (335, 'magenta'), (361, 'red')):
        if h < lim:
            if name == 'magenta' and mx - mn < 0.5:
                return 'pink'
            return name
    return 'red'


def _color_name_old(rgb):
    rgb = np.asarray(rgb, float)
    best, bd = None, 1e9
    for k, c in COLORS.items():
        if k in ('grey',):
            continue
        d = np.sum((rgb - np.array(c)) ** 2)
        if d < bd:
            best, bd = k, d
    return best


def detect_objects(o, cam='front'):
    """Return (cubes, buttons). cubes: list of dict(color, rgb, xy, z, npx). buttons: list of dict(xy)."""
    P = o.backproject(cam)
    rgb = o.rgb[cam].astype(int)
    m = (P[..., 2] > 0.012) & (P[..., 2] < 0.06) & (np.abs(P[..., 1]) < 0.4) & (P[..., 0] > -0.5) & (P[..., 0] < 0.3)
    lab, n = ndi.label(m)
    cubes, buttons = [], []
    for i in range(1, n + 1):
        vv, uu = np.nonzero(lab == i)
        if len(vv) < 8:
            continue
        p = P[vv, uu]
        med = np.median(p, 0)
        c = np.median(rgb[vv, uu], 0)
        if med[2] < 0.026 and len(vv) > 60:
            buttons.append(dict(xy=med[:2].copy(), npx=len(vv), uv=(uu.mean(), vv.mean())))
        else:
            top = p[:, 2] > p[:, 2].max() - 0.006
            cubes.append(dict(color=color_name(c), rgb=c.tolist(), xy=np.median(p[top, :2], 0), z=float(p[:, 2].max()),
                              npx=len(vv), uv=(uu.mean(), vv.mean())))
    return cubes, buttons


def initial_scene(o):
    """Cubes and buttons from wrist (top view) merged with front."""
    cw, bw = detect_objects(o, 'wrist') if 'wrist' in o.depth else ([], [])
    cf, bf = detect_objects(o, 'front')
    cubes = [c for c in cw if c['color'] != 'gray' and c['xy'][0] < 0.17]
    for c in cf:
        if c['color'] == 'gray' or c['xy'][0] > 0.17:
            continue
        if all(np.linalg.norm(c['xy'] - d['xy']) > 0.025 for d in cubes):
            cubes.append(c)
    buttons = list(bw)
    for b in bf:
        if all(np.linalg.norm(b['xy'] - d['xy']) > 0.03 for d in buttons):
            buttons.append(b)
    return cubes, buttons


def heightmap(o, cams=('front', 'wrist'), exclude_xy=None, exclude_r=0.0):
    H = np.zeros((NX, NY), np.float32)
    for cam in cams:
        if cam not in o.depth:
            continue
        P = o.backproject(cam).reshape(-1, 3)
        ok = (P[:, 0] > X0) & (P[:, 0] < X1 - 1e-6) & (P[:, 1] > Y0) & (P[:, 1] < Y1 - 1e-6) & (P[:, 2] < 0.12)
        if exclude_xy is not None and exclude_r > 0:
            ok &= np.hypot(P[:, 0] - exclude_xy[0], P[:, 1] - exclude_xy[1]) > exclude_r
        P = P[ok]
        ix = ((P[:, 0] - X0) / CELL).astype(int)
        iy = ((P[:, 1] - Y0) / CELL).astype(int)
        np.maximum.at(H, (ix, iy), P[:, 2])
    return H


def rect_yaw(xs, ys):
    """Yaw (deg, in [-45,45)) of min-area bounding square of points."""
    pts = np.stack([xs, ys], 1).astype(float)
    pts -= pts.mean(0)
    best, ba = 0.0, 1e9
    for a in np.arange(-45, 45, 1.0):
        t = math.radians(a)
        c, s = math.cos(t), math.sin(t)
        u = pts[:, 0] * c + pts[:, 1] * s
        v = -pts[:, 0] * s + pts[:, 1] * c
        area = (u.max() - u.min()) * (v.max() - v.min())
        if area < ba:
            ba, best = area, a
    return best


def detect_containers(H, zmin=0.06, minarea=40, static=None):
    m = H > zmin
    if static is not None:
        m &= ~static
    m = ndi.binary_closing(m, iterations=2)
    lab, n = ndi.label(m)
    out = []
    for i in range(1, n + 1):
        xs, ys = np.nonzero(lab == i)
        if len(xs) < minarea:
            continue
        x = X0 + (xs.mean() + 0.5) * CELL
        y = Y0 + (ys.mean() + 0.5) * CELL
        zt = float(np.percentile(H[xs, ys], 90))
        out.append(dict(xy=np.array([x, y]), area=len(xs), ztop=zt, cells=(xs, ys)))
    return out


class Tracker:
    """Track identical moving containers. Each track carries the cube colour it hides."""

    def __init__(self, log=print):
        self.tracks = []   # dict(id, xy, v, color, miss, last_t)
        self.log = log
        self.t = None
        self.typ_area = None
        self.events = []
        self.decay = 0.9

    def init_from_cubes(self, dets, cubes, t):
        # associate each detection with nearest cube
        C = np.array([c['xy'] for c in cubes])
        D = np.array([d['xy'] for d in dets])
        cost = np.linalg.norm(D[:, None] - C[None], axis=2)
        r, c = linear_sum_assignment(cost)
        self.tracks = []
        for i, j in zip(r, c):
            if cost[i, j] > 0.06:
                continue
            self.tracks.append(dict(id=len(self.tracks), xy=D[i].copy(), v=np.zeros(2), color=cubes[j]['color'],
                                    miss=0, last_t=t, d0=float(cost[i, j])))
        self.t = t
        self.log('tracker init', [(tr['color'], np.round(tr['xy'], 3).tolist(), round(tr['d0'], 3)) for tr in self.tracks])

    def update(self, dets, t, gate=0.03):
        dt = max(1, t - self.t) if self.t is not None else 1
        self.t = t
        if not self.tracks:
            return
        if self.typ_area is None and len(dets) == len(self.tracks):
            self.typ_area = float(np.median([d['area'] for d in dets]))
        for tr in self.tracks:
            tr['pred'] = tr['xy'] + tr['v'] * dt
        D = np.array([d['xy'] for d in dets]) if dets else np.zeros((0, 2))
        # columns: each detection once, big (merged) ones twice
        cols = list(range(len(dets)))
        if self.typ_area:
            cols += [k for k, d in enumerate(dets) if d['area'] > 1.6 * self.typ_area]
        used_cols = set()
        assigned = {}
        # stage 1: recently seen tracks, tight gate
        act = [i for i, tr in enumerate(self.tracks) if tr['miss'] <= 3]
        if act and cols:
            Pp = np.array([self.tracks[i]['pred'] for i in act])
            cost = np.linalg.norm(Pp[:, None] - D[cols][None], axis=2)
            g = gate * dt + 0.01 * np.array([self.tracks[i]['miss'] for i in act])[:, None]
            cost2 = np.where(cost > g, 1e3, cost)
            r, c = linear_sum_assignment(cost2)
            for a, b in zip(r, c):
                if cost2[a, b] < 1e3:
                    assigned[act[a]] = b; used_cols.add(b)
        # stage 2: lost tracks vs remaining detections (not already used by any track)
        used_dets = {cols[b] for b in used_cols}
        lost = [i for i, tr in enumerate(self.tracks) if i not in assigned]
        rem = [b for b in range(len(cols)) if b not in used_cols and (cols[b] not in used_dets or cols.count(cols[b]) > 1)]
        if lost and rem:
            Pl = np.array([self.tracks[i]['xy'] for i in lost])
            cost = np.linalg.norm(Pl[:, None] - D[[cols[b] for b in rem]][None], axis=2)
            g = np.array([min(0.6, 0.04 + 0.012 * max(1, self.tracks[i]['miss']) * dt) for i in lost])[:, None]
            cost2 = np.where(cost > g, 1e3, cost)
            r, c = linear_sum_assignment(cost2)
            for a, b in zip(r, c):
                if cost2[a, b] < 1e3:
                    i = lost[a]
                    if self.tracks[i]['miss'] > 3:
                        self.events.append((t, self.tracks[i]['color'], self.tracks[i]['miss'], float(cost[a, b])))
                        self.log('reacquire', self.tracks[i]['color'], 'miss', self.tracks[i]['miss'], 'jump', round(float(cost[a, b]), 3), 't', t)
                        self.tracks[i]['v'] = np.zeros(2)
                    assigned[i] = rem[b]
        cnt = {}
        for i, b in assigned.items():
            cnt[cols[b]] = cnt.get(cols[b], 0) + 1
        for i, tr in enumerate(self.tracks):
            if i in assigned:
                k = cols[assigned[i]]
                if cnt[k] > 1:      # shares a merged blob: keep prediction
                    tr['xy'] = tr['pred'] if tr['miss'] <= 3 else tr['xy']
                    tr['miss'] = min(tr['miss'], 1)
                    continue
                newxy = D[k]
                if tr['miss'] <= 3:
                    tr['v'] = 0.5 * tr['v'] + 0.5 * (newxy - tr['xy']) / dt
                tr['xy'] = newxy.copy(); tr['miss'] = 0; tr['last_t'] = t
            else:
                tr['xy'] = np.clip(tr['pred'], [X0 + 0.1, Y0 + 0.05], [X1 - 0.1, Y1 - 0.05])
                tr['v'] = tr['v'] * self.decay
                tr['miss'] += 1

    def speed(self):
        return max((np.linalg.norm(tr['v']) for tr in self.tracks if tr['miss'] <= 3), default=0.0)

    def nlost(self):
        return sum(1 for tr in self.tracks if tr['miss'] > 3)

    def find(self, color):
        for tr in self.tracks:
            if tr['color'] == color:
                return tr
        return None

    def summary(self):
        return ' '.join(f"{tr['color'][:3]}({tr['xy'][0]:+.3f},{tr['xy'][1]:+.3f}|{tr['miss']})" for tr in self.tracks)

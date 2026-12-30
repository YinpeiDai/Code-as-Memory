"""Shell-game tracker in world x-y fusing front + wrist RGB-D views.
A view is (rgb uint8 HxWx3, depth_m float HxW, Cam)."""
import numpy as np
from geom import Cam

X0, X1, Y0, Y1, CELL = -0.45, 0.30, -0.40, 0.40, 0.005
NX, NY = int(round((X1 - X0) / CELL)), int(round((Y1 - Y0) / CELL))
CZ_LO, CZ_HI = 0.055, 0.095      # container band (container height 0.074, cubes < 0.045)
KZ_LO, KZ_HI = 0.008, 0.045      # cube band

def hsv(rgb):
    rgb = np.asarray(rgb, float) / 255.0
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx = rgb.max(-1); mn = rgb.min(-1); d = mx - mn + 1e-9
    h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60
    s = np.where(mx > 0, (mx - mn) / (mx + 1e-9), 0)
    return h, s, mx

def colour_name(rgb_mean):
    h, s, v = hsv(np.asarray(rgb_mean, float).reshape(1, 3))
    h, s, v = float(h[0]), float(s[0]), float(v[0])
    if s < 0.3:
        return 'white' if v > 0.4 else 'black'
    if h < 20 or h >= 330: return 'red'
    if h < 50: return 'orange'
    if h < 75: return 'yellow'
    if h < 170: return 'green'
    if h < 260: return 'blue'
    return 'purple'

def label(mask):
    try:
        from scipy import ndimage
        return ndimage.label(mask, structure=np.ones((3, 3)))
    except Exception:
        lab = np.zeros(mask.shape, int); n = 0
        H, W = mask.shape
        for i, j in zip(*np.nonzero(mask)):
            if lab[i, j]: continue
            n += 1; st = [(i, j)]; lab[i, j] = n
            while st:
                a, b = st.pop()
                for da in (-1, 0, 1):
                    for db in (-1, 0, 1):
                        x, y = a + da, b + db
                        if 0 <= x < H and 0 <= y < W and mask[x, y] and not lab[x, y]:
                            lab[x, y] = n; st.append((x, y))
        return lab, n

def dilate(mask, it=1):
    m = mask.copy()
    for _ in range(it):
        n = m.copy()
        n[1:] |= m[:-1]; n[:-1] |= m[1:]; n[:, 1:] |= m[:, :-1]; n[:, :-1] |= m[:, 1:]
        m = n
    return m

def to_cells(xy):
    ix = ((xy[:, 0] - X0) / CELL).astype(int)
    iy = ((xy[:, 1] - Y0) / CELL).astype(int)
    ok = (ix >= 0) & (ix < NX) & (iy >= 0) & (iy < NY)
    return ix, iy, ok

def view_points(view, zlo, zhi):
    rgb, depth_m, cam = view
    P = cam.backproject(depth_m)
    m = (depth_m > 0.02) & (P[..., 2] > zlo) & (P[..., 2] < zhi) & \
        (P[..., 0] > X0) & (P[..., 0] < X1) & (P[..., 1] > Y0) & (P[..., 1] < Y1)
    return P[m], rgb[m]

def occupancy(views, zlo, zhi, static=None, with_rgb=False):
    occ = np.zeros((NX, NY), bool)
    cols = [] ; cells = []
    for v in views:
        P, C = view_points(v, zlo, zhi)
        if len(P) == 0: continue
        ix, iy, ok = to_cells(P[:, :2])
        occ[ix[ok], iy[ok]] = True
        if with_rgb:
            cells.append(np.stack([ix[ok], iy[ok]], 1)); cols.append(C[ok])
    if static is not None:
        occ &= ~static
    if with_rgb:
        return occ, (np.concatenate(cells) if cells else np.zeros((0, 2), int)), \
            (np.concatenate(cols) if cols else np.zeros((0, 3)))
    return occ

def cell_xy(occ):
    ix, iy = np.nonzero(occ)
    return np.stack([X0 + (ix + 0.5) * CELL, Y0 + (iy + 0.5) * CELL], 1)

def components(occ, min_cells=4):
    lab, n = label(occ)
    out = []
    for k in range(1, n + 1):
        m = lab == k
        c = int(m.sum())
        if c >= min_cells:
            out.append((cell_xy(m), c, m))
    return out

def detect_cubes(views, static):
    occ, cells, cols = occupancy(views, KZ_LO, KZ_HI, static, with_rgb=True)
    if static is not None:
        occ = occ & ~dilate(static, 1)
    lab, n = label(dilate(occ, 1))
    raw = []
    for k in range(1, n + 1):
        m = (lab == k) & occ
        c = int(m.sum())
        if c < 5: continue
        sel = m[cells[:, 0], cells[:, 1]] if len(cells) else np.zeros(0, bool)
        col = np.median(cols[sel], 0) if sel.sum() else np.array([128., 128., 128.])
        raw.append({'xy': cell_xy(m).mean(0), 'cells': c, 'colour': colour_name(col), 'rgb': [float(x) for x in col]})
    # merge fragments of one cube (cubes are spaced well apart)
    raw.sort(key=lambda c: -c['cells'])
    out = []
    for c in raw:
        for o in out:
            if np.linalg.norm(o['xy'] - c['xy']) < 0.032:
                o['cells'] += c['cells']
                break
        else:
            out.append(dict(c))
    return [o for o in out if o['cells'] >= 10]

def kmeans_assign(xy, centres, iters=4, gate=0.04, min_pts=3):
    c = centres.copy(); support = np.zeros(len(c), int)
    if len(xy) == 0 or len(c) == 0:
        return c, support
    for _ in range(iters):
        d = np.linalg.norm(xy[:, None, :] - c[None], axis=2)
        lab = d.argmin(1); dm = d.min(1)
        for k in range(len(c)):
            sel = (lab == k) & (dm < gate)
            support[k] = sel.sum()
            if sel.sum() >= min_pts:
                c[k] = xy[sel].mean(0)
    return c, support

def split_component(pts_xy, n):
    c = [pts_xy[np.argmax(pts_xy[:, 0])]]
    for _ in range(n - 1):
        d = np.min(np.linalg.norm(pts_xy[:, None] - np.array(c)[None], axis=2), 1)
        c.append(pts_xy[np.argmax(d)])
    c, _ = kmeans_assign(pts_xy, np.array(c, float), iters=10, gate=1.0)
    return c

CELLS_PER_CONTAINER = 64.0   # 40x40 mm top at 5 mm cells


class Tracker:
    def __init__(self, log=print):
        self.log = log
        self.static = np.zeros((NX, NY), bool)
        self.static_frames = 0
        self.cubes = []
        self.centres = None; self.contents = None; self.vel = None
        self.hist = []; self.support_hist = []
        self.started = False; self.frame = -1; self.start_frame = -1; self.last_cube_frame = -1
        self.cube_votes = []

    def update(self, views):
        self.frame += 1
        occ = occupancy(views, CZ_LO, CZ_HI)
        if not self.started:
            # static tall things (occluder pillar) seen before containers exist
            occ_s = occ & ~self.static
            comps = components(occ_s, 8)
            big = [cp for cp in comps if cp[1] >= 25]
            # containers appear: many container-sized blobs at once that were not there before
            if self.static_frames >= 3 and (len(big) >= 2 or sum(cp[1] for cp in big) > 60):
                self._init_containers(views, occ & ~dilate(self.static, 1))
                return
            self.static |= occ
            self.static_frames += 1
            cs = detect_cubes(views, dilate(self.static, 1))
            if cs:
                self.cubes = cs; self.last_cube_frame = self.frame
            return
        occ = occ & ~dilate(self.static, 1)
        xy = cell_xy(occ)
        if len(xy) < 10:
            self.hist.append(self.centres.copy()); self.support_hist.append(np.zeros(len(self.centres), int)); return
        pred = self.centres + 0.8 * self.vel
        newc, sup = kmeans_assign(xy, pred, iters=4, gate=0.04)
        # tracks with too little support: hold prediction (damped)
        weak = sup < 6
        newc[weak] = self.centres[weak] + 0.5 * self.vel[weak]
        self.vel = 0.5 * self.vel + 0.5 * (newc - self.centres)
        self.vel[weak] *= 0.5
        self.centres = newc
        self.hist.append(self.centres.copy()); self.support_hist.append(sup)

    def _init_containers(self, views, occ):
        comps = components(occ, 8)
        seeds = [np.array(cb['xy'], float) for cb in self.cubes]
        cont = [cb['colour'] for cb in self.cubes]
        allxy = cell_xy(occ)
        for pts, cells, m in comps:
            dmin = min([np.min(np.linalg.norm(pts - sd, axis=1)) for sd in seeds] + [1.0])
            if dmin < 0.03:
                continue
            nn = max(1, int(round(cells / CELLS_PER_CONTAINER)))
            for cc in (split_component(pts, nn) if nn > 1 else [pts.mean(0)]):
                seeds.append(np.array(cc, float)); cont.append(None)
        self.centres = np.array(seeds, float).reshape(-1, 2)
        self.centres, _ = kmeans_assign(allxy, self.centres, iters=6, gate=0.05)
        self.contents = cont; self.vel = np.zeros_like(self.centres)
        self.started = True; self.start_frame = self.frame
        self.log(f'[track3d] containers appear at frame {self.frame} (last cube frame {self.last_cube_frame}): '
                 f'{len(self.cubes)} cubes {[c["colour"] for c in self.cubes]}; {len(self.centres)} containers; '
                 f'contents={self.contents}; static cells={int(self.static.sum())}')
        self.hist.append(self.centres.copy()); self.support_hist.append(np.zeros(len(self.centres), int))

    def motion(self, k=5):
        """max per-frame displacement over the last k frames"""
        if len(self.hist) < k + 1: return 1.0
        h = np.array(self.hist[-k - 1:])
        return float(np.linalg.norm(np.diff(h, axis=0), axis=2).max())

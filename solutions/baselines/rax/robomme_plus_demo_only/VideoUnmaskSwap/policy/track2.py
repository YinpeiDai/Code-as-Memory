"""Multi-container tracking for VideoUnmaskSwap (many containers, all moving at once).

Containers are flat shaded: upward faces have one grey level (e.g. 231), side faces another.
Upward faces of equal-height containers never occlude each other in either camera, so the
upward-face pixels of each camera, back-projected onto the plane z=TOP_Z, give compact,
non-overlapping clusters in world xy.  We track N cluster centres in world xy, fusing the
front camera (fixed) and the wrist camera (fixed during the video, known pose later).
"""
import math
import numpy as np

try:
    from scipy import ndimage
except Exception:  # pragma: no cover
    ndimage = None

TOP_Z = 0.073
CUBE_Z = 0.015

FRONT_K = np.array([[128.0, 0.0, 128.0], [0.0, 128.0, 128.0], [0.0, 0.0, 1.0]])
FRONT_EXT = np.array([[0.0, 1.0, 0.0, 0.0],
                      [0.8944272, 0.0, -0.44721365, -0.08944264],
                      [-0.44721377, 0.0, -0.8944272, 0.491935]])
# Wrist camera pose during the conditioning video (robot parked, identical in all demos).
WRIST_EXT_VIDEO = np.array([[9.1938324e-05, -1.0, -2.6118141e-07, 1.9996714e-02],
                            [-9.9999994e-01, -9.1938346e-05, 9.6559525e-05, 4.6472080e-02],
                            [-9.6559525e-05, 2.5230111e-07, -9.9999994e-01, 2.6741287e-01]])
WRIST_K = FRONT_K.copy()

# cube colour prototypes (top-face colour of flat-shaded cubes)
COLOR_PROTOS = {
    'red': (231, 5, 5), 'green': (5, 231, 5), 'blue': (7, 7, 231), 'yellow': (231, 231, 8),
    'orange': (231, 160, 7), 'purple': (176, 81, 214), 'white': (222, 222, 222),
    'black': (54, 54, 54), 'pink': (231, 120, 180), 'cyan': (5, 231, 231), 'brown': (140, 80, 30),
    'magenta': (231, 5, 231),
}


class Cam:
    def __init__(self, K, ext):
        self.K = np.asarray(K, float)
        ext = np.asarray(ext, float)
        self.R = ext[:3, :3]
        self.t = ext[:3, 3]
        self.C = -self.R.T @ self.t
        self.Kinv = np.linalg.inv(self.K)

    def to_plane(self, us, vs, h):
        us = np.asarray(us, float) + 0.5
        vs = np.asarray(vs, float) + 0.5
        d = (self.R.T @ (self.Kinv @ np.stack([us, vs, np.ones_like(us)]))).T
        with np.errstate(divide='ignore', invalid='ignore'):
            s = (h - self.C[2]) / d[:, 2]
        P = self.C[None] + s[:, None] * d
        ok = np.isfinite(s) & (s > 0)
        return P[:, :2], ok

    def project(self, p):
        pc = self.R @ np.asarray(p, float) + self.t
        uv = self.K @ pc
        return uv[:2] / uv[2]


FRONT_CAM = Cam(FRONT_K, FRONT_EXT)
WRIST_CAM_VIDEO = Cam(WRIST_K, WRIST_EXT_VIDEO)


def gray_sat(rgb):
    a = np.asarray(rgb)[..., :3].astype(np.int16)
    return a.mean(-1), a.max(-1) - a.min(-1)


def label(mask):
    if ndimage is not None:
        return ndimage.label(mask)
    h, w = mask.shape
    lab = np.zeros((h, w), np.int32); n = 0
    for y0, x0 in zip(*np.nonzero(mask)):
        if lab[y0, x0]:
            continue
        n += 1; stack = [(y0, x0)]; lab[y0, x0] = n
        while stack:
            y, x = stack.pop()
            for yy, xx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if 0 <= yy < h and 0 <= xx < w and mask[yy, xx] and not lab[yy, xx]:
                    lab[yy, xx] = n; stack.append((yy, xx))
    return lab, n


def classify_color(px):
    """px: (n,3) brightest pixels of a cube blob -> colour name."""
    c = np.median(np.asarray(px, float), 0)
    raw = c.copy()
    if c.max() > 100 and c.max() < 215:
        c = c * (231.0 / c.max())     # side faces are darker copies of the top colour
    best, bd = None, 1e9
    for name, p in COLOR_PROTOS.items():
        d = np.linalg.norm(c - np.array(p, float))
        if d < bd:
            best, bd = name, d
    return best, raw


def fg_mask(rgb, bg, thr=25):
    return np.abs(np.asarray(rgb)[..., :3].astype(np.int16) - np.asarray(bg)[..., :3].astype(np.int16)).max(-1) > thr


class Levels:
    """Grey levels of the containers' upward and side faces."""

    def __init__(self, top=231.0, side=147.0, tol=7.0):
        self.top, self.side, self.tol = top, side, tol

    @staticmethod
    def estimate(rgb, bg):
        g, s = gray_sat(rgb)
        m = fg_mask(rgb, bg) & (s <= 6)
        vals = np.round(g[m]).astype(int)
        if len(vals) < 50:
            return None
        hist = np.bincount(vals, minlength=256).astype(float)
        sm = np.convolve(hist, np.ones(5), 'same')
        # brightest strong peak = upward faces
        order = np.argsort(-sm)
        peaks = []
        for v in order[:40]:
            if sm[v] < 0.08 * sm.max():
                break
            if all(abs(v - p) > 12 for p in peaks):
                peaks.append(int(v))
        if not peaks:
            return None
        top = max(peaks[:3])
        cand = [p for p in peaks[:4] if p < top - 15]
        side = cand[0] if cand else top * 0.64
        # refine to exact mode near top
        lo, hi = max(0, top - 4), min(255, top + 5)
        top = float(lo + np.argmax(hist[lo:hi]))
        return Levels(top, float(side))

    def top_mask(self, rgb):
        g, s = gray_sat(rgb)
        return (np.abs(g - self.top) <= self.tol) & (s <= 12)


def top_points(rgb, levels, cam, static=None, step=1, h=TOP_Z, exclude=None, opening=1):
    m = levels.top_mask(rgb)
    if opening and ndimage is not None:
        # drop the thin ledge ring (z~0.05) around the solid lid top (z~0.073)
        m = ndimage.binary_opening(m, iterations=opening)
    if static is not None:
        m &= ~static
    if exclude is not None:
        m &= ~exclude
    if step > 1:
        sub = np.zeros_like(m)
        sub[::step, ::step] = True
        m &= sub
    vs, us = np.nonzero(m)
    if len(us) == 0:
        return np.zeros((0, 2))
    P, ok = cam.to_plane(us, vs, h)
    P = P[ok]
    ok2 = (np.abs(P[:, 0]) < 0.6) & (np.abs(P[:, 1]) < 0.6)
    return P[ok2]


def detect_cubes(rgb, bg, cam, levels=None, minarea=6):
    """Colour cube blobs (foreground vs background) -> list of dict(color, xy, area, rgb)."""
    a = np.asarray(rgb)[..., :3].astype(np.int16)
    fg = fg_mask(rgb, bg, 30)
    g, s = gray_sat(rgb)
    lab, n = label(fg)
    out = []
    for k in range(1, n + 1):
        vs, us = np.nonzero(lab == k)
        if len(vs) < minarea or len(vs) > 2500:
            continue
        px = a[vs, us]
        br = px.astype(float).sum(1)
        top = px[br >= np.percentile(br, 70)]
        name, c = classify_color(top)
        P, ok = cam.to_plane(np.array([us.mean()]), np.array([vs.mean()]), CUBE_Z)
        if not ok[0]:
            continue
        H, W = fg.shape
        edge = us.min() <= 1 or vs.min() <= 1 or us.max() >= W - 2 or vs.max() >= H - 2
        out.append({'color': name, 'xy': P[0], 'area': int(len(vs)), 'rgb': c.tolist(),
                    'uv': (float(us.mean()), float(vs.mean())), 'reliable': (not edge) and len(vs) >= 40})
    return out


def merge_cubes(lists, rad=0.06):
    """Merge cube detections from several cameras.  Detections from the same camera are
    distinct cubes; across cameras the same colour within rad is the same cube.  The later
    lists (wrist, top-down) give the more accurate position."""
    merged = []
    for ci, lst in enumerate(lists):
        used = set()
        for c in sorted(lst, key=lambda c: -c['area']):
            best, bd = None, rad
            for j, m in enumerate(merged):
                if j in used or ci in m['cams'] or m['color'] != c['color']:
                    continue
                d = np.linalg.norm(m['xy'] - c['xy'])
                if d < bd:
                    best, bd = j, d
            if best is not None:
                m = merged[best]
                m['cams'].add(ci); m['n'] += 1; used.add(best)
                if c.get('reliable', True):
                    m['xy'] = np.array(c['xy'], float)
            else:
                d = dict(c); d['n'] = 1; d['xy'] = np.array(c['xy'], float); d['cams'] = {ci}
                merged.append(d); used.add(len(merged) - 1)
    return merged


def grid_clusters(P, cell=0.004, min_pts=8):
    """Connected components of xy points on a grid -> list of (centre, npts, pts)."""
    if len(P) == 0:
        return []
    gi = np.floor((P + 0.6) / cell).astype(int)
    W = int(1.2 / cell) + 2
    grid = np.zeros((W, W), bool)
    grid[gi[:, 0], gi[:, 1]] = True
    if ndimage is not None:
        grid = ndimage.binary_closing(grid, iterations=1) | grid
    lab, n = label(grid)
    ids = lab[gi[:, 0], gi[:, 1]]
    out = []
    for k in range(1, n + 1):
        sel = ids == k
        if sel.sum() >= min_pts:
            out.append((P[sel].mean(0), int(sel.sum()), P[sel]))
    return out


class MultiTracker:
    """Track N container centres in world xy from upward-face points.

    Recently seen tracks claim points within GATE of their prediction (k-means like).
    Leftover points are clustered; lost tracks re-acquire leftover clusters within a
    radius that grows with the time they have been lost.
    """

    GATE = 0.032
    MIN_PTS = 6
    REACQ_BASE = 0.035
    REACQ_GROW = 0.004
    REACQ_CAP = 0.15
    REACQ_MIN = 10
    EXCL = 0.0
    COAST = 1e9

    def __init__(self, centres, contents):
        self.c = np.array(centres, float).reshape(-1, 2)
        self.v = np.zeros_like(self.c)
        self.contents = list(contents)
        self.lost = np.zeros(len(self.c), float)   # frames since last seen
        self.history = [self.c.copy()]
        self.events = []
        self.frame = 0.0

    ROBUST = False
    FULL_EXT = 0.036   # min p3..p97 extent (both axes) of a fully visible lid top

    def _centre(self, q, cams):
        """Centre from the points of one track; prefer cameras that see the whole lid."""
        if cams is None:
            return np.median(q, 0) if self.ROBUST else q.mean(0)
        good, part = [], []
        for cid in np.unique(cams):
            qq = q[cams == cid]
            if len(qq) < self.MIN_PTS:
                continue
            ext = np.percentile(qq, 97, 0) - np.percentile(qq, 3, 0)
            cen = np.median(qq, 0) if self.ROBUST else qq.mean(0)
            (good if ext.min() >= self.FULL_EXT else part).append((cen, ext.prod(), len(qq)))
        if good:
            return np.mean([g[0] for g in good], 0)
        if part:
            return max(part, key=lambda p: p[1])[0]
        return q.mean(0)

    def _refine(self, P, cur, idx, gate, iters=4, cams=None):
        got = np.zeros(len(cur), bool)
        if len(P) == 0 or len(idx) == 0:
            return cur, got, np.zeros(len(P), bool)
        claimed = np.zeros(len(P), bool)
        for it in range(iters):
            C = cur[idx]
            D = np.linalg.norm(P[:, None, :] - C[None], axis=-1)
            a = D.argmin(1)
            dm = D[np.arange(len(P)), a]
            new = cur.copy()
            got[:] = False
            claimed = dm < gate
            for jj, k in enumerate(idx):
                sel = (a == jj) & claimed
                if sel.sum() >= self.MIN_PTS:
                    new[k] = self._centre(P[sel], None if cams is None else cams[sel])
                    got[k] = True
            done = np.abs(new - cur).max() < 1e-4
            cur = new
            if done:
                break
        return cur, got, claimed

    def update(self, P, dt=1.0, cams=None):
        n = len(self.c)
        self.frame += dt
        damp = 0.93 ** dt
        pred = self.c + self.v * dt
        P = np.asarray(P, float).reshape(-1, 2)
        gate = self.GATE + 0.002 * max(0.0, dt - 1)
        recent = [k for k in range(n) if self.lost[k] <= max(2.0, dt)]
        cur, got, claimed = self._refine(P, pred.copy(), recent, gate, cams=cams)
        # re-acquire lost tracks from leftover clusters
        lostk = [k for k in range(n) if not got[k]]
        if lostk and len(P):
            rest = P[~claimed]
            cl = [c for c in grid_clusters(rest, min_pts=self.REACQ_MIN)]
            pairs = []
            for ci, (cen, npts, _) in enumerate(cl):
                for k in lostk:
                    d = np.linalg.norm(cen - pred[k])
                    lim = min(self.REACQ_CAP, self.REACQ_BASE + self.REACQ_GROW * (self.lost[k] + dt))
                    if d < lim:
                        pairs.append((d, ci, k))
            pairs.sort()
            usedc, usedk = set(), set()
            for d, ci, k in pairs:
                if ci in usedc or k in usedk:
                    continue
                usedc.add(ci); usedk.add(k)
                cur[k] = cl[ci][0]
                if self.lost[k] > 3:
                    self.events.append((self.frame, k, 'reacquired', float(d), float(self.lost[k])))
            if usedk:
                idx = recent + [k for k in usedk if k not in recent]
                cur, got2, _ = self._refine(P, cur, idx, gate, iters=2, cams=cams)
                for k in usedk:
                    got[k] = True
        if self.EXCL > 0:
            # mutual exclusion: two tracks cannot sit on one container
            for _ in range(n):
                worst = None
                for a in range(n):
                    if not got[a]:
                        continue
                    for b in range(a + 1, n):
                        if got[b] and np.linalg.norm(cur[a] - cur[b]) < self.EXCL:
                            ea = np.linalg.norm(cur[a] - pred[a]) + 0.002 * self.lost[a]
                            eb = np.linalg.norm(cur[b] - pred[b]) + 0.002 * self.lost[b]
                            worst = b if eb >= ea else a
                            break
                    if worst is not None:
                        break
                if worst is None:
                    break
                got[worst] = False
                cur[worst] = self.c[worst]
        for k in range(n):
            if got[k]:
                mv = (cur[k] - self.c[k]) / max(dt, 1e-6)
                if self.lost[k] <= dt:
                    self.v[k] = 0.5 * self.v[k] + 0.5 * mv
                else:
                    self.v[k] = 0.0
                self.lost[k] = 0
            else:
                self.v[k] *= damp
                cur[k] = pred[k] if self.lost[k] < self.COAST else self.c[k]
                self.lost[k] += dt
        self.c = cur
        self.history.append(self.c.copy())


def _box_points_scale():
    return 1.0


def analyse(fronts, wrists=None, wrist_cam=None, log=print, stride=1, wrist_step=2, times=None,
            fronts_d=None, wrists_d=None):
    """Run on the conditioning video.

    fronts: list of front RGB frames (in order); wrists: same length list (None entries allowed).
    Returns dict with tracker, levels, cubes, statics, t_cont.
    """
    wrist_cam = wrist_cam or WRIST_CAM_VIDEO
    n = len(fronts)
    bg_f = fronts[0]
    bg_w = wrists[0] if wrists is not None and wrists[0] is not None else None
    area = [int(fg_mask(f, bg_f).sum()) for f in fronts]
    # first frame with cubes, first with containers
    t_cube = next((i for i in range(n) if area[i] > 80), None)
    if t_cube is None:
        raise RuntimeError('no foreground in video')
    base = area[min(t_cube + 1, n - 1)]
    t_cont = next((i for i in range(t_cube, n) if area[i] > max(1.7 * base, base + 600)), None)
    if t_cont is None:
        raise RuntimeError('containers never appear')
    t_cubeframe = max(t_cube, t_cont - 2)
    log('video: n=%d t_cube=%d t_cont=%d area cube=%d cont=%d' % (n, t_cube, t_cont, base, area[t_cont]))
    lv = None
    for t in range(t_cont, min(n, t_cont + 5)):
        lv = Levels.estimate(fronts[t], bg_f)
        if lv is not None:
            break
    if lv is None:
        lv = Levels()
    log('levels top=%.0f side=%.0f' % (lv.top, lv.side))
    static_f = lv.top_mask(bg_f)
    if ndimage is not None:
        static_f = ndimage.binary_dilation(static_f, iterations=2)
    static_w = None
    if bg_w is not None:
        static_w = lv.top_mask(bg_w)
        if ndimage is not None:
            static_w = ndimage.binary_dilation(static_w, iterations=2)
    # cubes
    lists = [detect_cubes(fronts[t_cubeframe], bg_f, FRONT_CAM)]
    if bg_w is not None and wrists[t_cubeframe] is not None:
        lists.append(detect_cubes(wrists[t_cubeframe], bg_w, wrist_cam))
    cubes = merge_cubes(lists)
    log('cubes: ' + ', '.join('%s(%.3f,%.3f)n%d' % (c['color'], c['xy'][0], c['xy'][1], c['n']) for c in cubes))

    def points(t):
        if fronts_d is not None and fronts_d[t] is not None:
            P = [depth_points(fronts_d[t], fronts[t], FRONT_CAM, lv)]
        else:
            P = [front_points(fronts[t], lv, static_f)]
        if wrists is not None and wrists[t] is not None:
            if wrists_d is not None and wrists_d[t] is not None:
                P.append(depth_points(wrists_d[t], wrists[t], wrist_cam, lv, sub=2))
            else:
                P.append(wrist_points(wrists[t], lv, wrist_cam, static_w, step=wrist_step))
        cams = np.concatenate([np.full(len(p), i) for i, p in enumerate(P)])
        return np.concatenate(P, 0), cams

    # init containers at t_cont (+1 to be safe that they are settled)
    t0 = min(n - 1, t_cont)
    P0, C0 = points(t0)
    cl = grid_clusters(P0)
    seeds = [c['xy'] for c in cubes]
    contents = [c['color'] for c in cubes]
    for cen, npts, _ in cl:
        if all(np.linalg.norm(cen - s) > 0.07 for s in seeds) and npts >= 60:
            seeds.append(cen)
            contents.append(None)
    tr = MultiTracker(seeds, contents)
    for _ in range(3):
        tr.update(P0, dt=0.0, cams=C0)
    tr.v[:] = 0
    tr.history = [tr.c.copy()]
    log('containers init: %d (%d cubes, %d clusters)' % (len(seeds), len(cubes), len(cl)))
    last = t0
    t = t0 + stride
    while t < n:
        Pt, Ct = points(t)
        dt = float(t - last) if times is None else float(times[t] - times[last])
        tr.update(Pt, dt=max(dt, 0.0), cams=Ct)
        last = t
        t += stride
    if last != n - 1:
        Pt, Ct = points(n - 1)
        dt = float(n - 1 - last) if times is None else float(times[n - 1] - times[last])
        tr.update(Pt, dt=max(dt, 0.0), cams=Ct)
    return {'tracker': tr, 'levels': lv, 'cubes': cubes, 'static_f': static_f, 'static_w': static_w,
            't_cont': t_cont, 'points': points, 'bg_front': bg_f}


LID_Z = 0.073
LEDGE_Z = 0.050
WRIST_PLANE_Z = 0.060


def classify_lid_ledge(top, side, max_gap=6):
    """Front view: label upward-face pixels as lid (True) or ledge (False).

    Scanning down a column from a run of upward-face pixels: a lid run is followed by a
    short run of side-face pixels (the lid's front face) and then the ledge again; a ledge
    run is followed by the tall container front face and then something else.
    """
    H, W = top.shape
    lid = np.zeros_like(top)
    cols = np.nonzero(top.any(0))[0]
    for u in cols:
        t = top[:, u]
        s = side[:, u]
        v = 0
        while v < H:
            if not t[v]:
                v += 1
                continue
            v0 = v
            while v < H and t[v]:
                v += 1
            v1 = v  # run [v0, v1)
            w = v1
            while w < H and s[w] and not t[w]:
                w += 1
            gap = w - v1
            if w < H and t[w] and 1 <= gap <= max_gap:
                lid[v0:v1, u] = True
            elif gap == 0 and w < H and t[w]:
                lid[v0:v1, u] = True
    return lid


FRONT_MODE = 'lidledge'


def front_points(rgb, levels, static=None, cam=None, mode=None):
    mode = mode or FRONT_MODE
    cam = cam or FRONT_CAM
    if mode.startswith('open'):
        P = top_points(rgb, levels, cam, static, h=LID_Z, opening=int(mode[4:]))
        P[:, 0] -= FRONT_X_BIAS
        return P
    g, s = gray_sat(rgb)
    top = (np.abs(g - levels.top) <= levels.tol) & (s <= 12)
    side = (np.abs(g - levels.side) <= levels.tol + 3) & (s <= 12)
    if static is not None:
        top &= ~static
    lid = classify_lid_ledge(top, side)
    out = []
    parts = ((top & lid, LID_Z),) if mode == 'lid' else ((top & lid, LID_Z), (top & ~lid, LEDGE_Z))
    for m, h in parts:
        vs, us = np.nonzero(m)
        if len(us) == 0:
            continue
        P, ok = cam.to_plane(us, vs, h)
        out.append(P[ok])
    if not out:
        return np.zeros((0, 2))
    P = np.concatenate(out)
    P[:, 0] -= FRONT_X_BIAS
    return P[(np.abs(P[:, 0]) < 0.6) & (np.abs(P[:, 1]) < 0.6)]


FRONT_X_BIAS = 0.0034


def wrist_points(rgb, levels, cam, static=None, step=2):
    return top_points(rgb, levels, cam, static, step=step, h=WRIST_PLANE_Z, opening=0)


# ----------------------------------------------------------------------------- score-map tracker

GRID_X0, GRID_X1 = -0.40, 0.24
GRID_Y0, GRID_Y1 = -0.36, 0.36
CELL = 0.005
GW = int(round((GRID_X1 - GRID_X0) / CELL))
GH = int(round((GRID_Y1 - GRID_Y0) / CELL))
DISC_R = 0.021


def _disc(r_cells):
    k = int(math.ceil(r_cells))
    yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
    return ((xx ** 2 + yy ** 2) <= r_cells ** 2).astype(np.float32)


DISC = _disc(DISC_R / CELL)
DISC_AREA = float(DISC.sum())


def cells_of(P):
    i = np.floor((P[:, 0] - GRID_X0) / CELL).astype(int)
    j = np.floor((P[:, 1] - GRID_Y0) / CELL).astype(int)
    ok = (i >= 0) & (i < GW) & (j >= 0) & (j < GH)
    return i[ok], j[ok]


def cell_centres():
    xs = GRID_X0 + (np.arange(GW) + 0.5) * CELL
    ys = GRID_Y0 + (np.arange(GH) + 0.5) * CELL
    X, Y = np.meshgrid(xs, ys, indexing='ij')
    return X, Y


def visibility_grid(cam, vis_px, h=0.065):
    """Grid cells (lid plane) whose projection falls on a visible pixel of the camera."""
    X, Y = cell_centres()
    P = np.stack([X.ravel(), Y.ravel(), np.full(X.size, h)], 1)
    pc = (cam.R @ P.T).T + cam.t
    with np.errstate(divide='ignore', invalid='ignore'):
        uv = (cam.K @ pc.T).T
        u = uv[:, 0] / uv[:, 2]
        v = uv[:, 1] / uv[:, 2]
    H, W = vis_px.shape
    ok = (pc[:, 2] > 0.01) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    out = np.zeros(X.size, bool)
    ui = np.clip(u[ok].astype(int), 0, W - 1)
    vi = np.clip(v[ok].astype(int), 0, H - 1)
    out[np.nonzero(ok)[0]] = vis_px[vi, ui]
    return out.reshape(GW, GH)


def score_map(P, vis, lam=0.6):
    occ = np.zeros((GW, GH), np.float32)
    if len(P):
        i, j = cells_of(P)
        occ[i, j] = 1.0
    if ndimage is not None:
        occ = np.maximum(occ, ndimage.binary_closing(occ > 0, iterations=1).astype(np.float32))
        empty = (vis & (occ == 0)).astype(np.float32)
        S = ndimage.convolve(occ, DISC, mode='constant') - lam * ndimage.convolve(empty, DISC, mode='constant')
    else:  # pragma: no cover
        S = occ
    return S / DISC_AREA, occ


class ScoreTracker:
    """Each track takes the best score peak near its prediction (greedy, mutually exclusive)."""

    MIN_SCORE = 0.25
    SEP = 0.036

    def __init__(self, centres, contents):
        self.c = np.array(centres, float).reshape(-1, 2)
        self.v = np.zeros_like(self.c)
        self.contents = list(contents)
        self.lost = np.zeros(len(self.c), float)
        self.history = [self.c.copy()]
        self.events = []
        self.frame = 0.0
        X, Y = cell_centres()
        self.X, self.Y = X, Y

    def update(self, P, vis, dt=1.0):
        self.frame += dt
        S, occ = score_map(P, vis)
        n = len(self.c)
        pred = self.c + self.v * dt
        win = 0.012 + 0.0055 * dt
        order = np.argsort(self.lost)  # recently seen tracks first
        taken = np.zeros_like(S, bool)
        new = pred.copy()
        got = np.zeros(n, bool)
        cand = []
        for k in range(n):
            r = min(0.14, win + 0.004 * self.lost[k])
            d2 = (self.X - pred[k, 0]) ** 2 + (self.Y - pred[k, 1]) ** 2
            m = d2 <= r * r
            if not m.any():
                continue
            # mild prior toward the prediction
            sc = np.where(m, S - 0.15 * np.sqrt(d2) / max(r, 1e-6), -9)
            cand.append((k, sc))
        # greedy by best available score
        remaining = dict(cand)
        while remaining:
            best = None
            for k, sc in remaining.items():
                scm = np.where(taken, -9, sc)
                idx = np.unravel_index(int(np.argmax(scm)), scm.shape)
                val = scm[idx]
                if best is None or val > best[0]:
                    best = (val, k, idx)
            val, k, idx = best
            del remaining[k]
            if S[idx] < self.MIN_SCORE:
                continue
            # sub-cell refinement: score-weighted centroid around the peak
            i0, j0 = idx
            sl = (slice(max(0, i0 - 2), i0 + 3), slice(max(0, j0 - 2), j0 + 3))
            w = np.clip(S[sl] - S[idx] * 0.8, 0, None)
            if w.sum() > 0:
                cx = (self.X[sl] * w).sum() / w.sum(); cy = (self.Y[sl] * w).sum() / w.sum()
            else:
                cx, cy = self.X[idx], self.Y[idx]
            new[k] = (cx, cy)
            got[k] = True
            d2 = (self.X - cx) ** 2 + (self.Y - cy) ** 2
            taken |= d2 <= self.SEP ** 2
        for k in range(n):
            if got[k]:
                if self.lost[k] > 4:
                    self.events.append((self.frame, k, 'reacq', float(np.linalg.norm(new[k] - pred[k])), float(self.lost[k])))
                mv = (new[k] - self.c[k]) / max(dt, 1e-6)
                self.v[k] = (0.6 * self.v[k] + 0.4 * mv) if self.lost[k] <= dt else 0.0 * mv
                self.lost[k] = 0
            else:
                self.v[k] *= 0.9 ** dt
                self.lost[k] += dt
        self.c = new
        self.history.append(self.c.copy())
        return S


def ever_fg(frames, bg, step=3, dilate=3):
    m = np.zeros(np.asarray(bg).shape[:2], bool)
    for t in range(0, len(frames), step):
        if frames[t] is not None:
            m |= fg_mask(frames[t], bg)
    if ndimage is not None and dilate:
        m = ndimage.binary_dilation(m, iterations=dilate)
    return m


def analyse2(fronts, wrists=None, wrist_cam=None, log=print, wrist_step=2):
    """Score-map tracking over the conditioning video. Returns dict (see analyse)."""
    A = analyse(fronts[:0] + fronts[:_init_len(fronts)], None if wrists is None else wrists[:_init_len(fronts)],
                wrist_cam=wrist_cam, log=log, wrist_step=wrist_step)
    wrist_cam = wrist_cam or WRIST_CAM_VIDEO
    lv = A['levels']
    t0 = A['t_cont']
    vis_f_px = ever_fg(fronts, fronts[0])
    vis = visibility_grid(FRONT_CAM, vis_f_px)
    have_w = wrists is not None and wrists[0] is not None
    if have_w:
        vis_w_px = ever_fg(wrists, wrists[0])
        vis = vis | visibility_grid(wrist_cam, vis_w_px, h=WRIST_PLANE_Z)
    st = ScoreTracker(A['tracker'].c, A['tracker'].contents)
    last = t0
    for t in range(t0 + 1, len(fronts)):
        if fronts[t] is None:
            continue
        P = [front_points(fronts[t], lv, A['static_f'])]
        if have_w and wrists[t] is not None:
            P.append(wrist_points(wrists[t], lv, wrist_cam, A['static_w'], step=wrist_step))
        st.update(np.concatenate(P), vis, dt=float(t - last))
        last = t
    A['tracker'] = st
    A['vis_f_px'] = vis_f_px
    A['vis_grid_video'] = vis
    return A


def _init_len(fronts):
    """Frames needed for initialisation (through container drop + a few)."""
    n = len(fronts)
    bg = fronts[0]
    area = [int(fg_mask(f, bg).sum()) for f in fronts[:min(n, 400)]]
    t_cube = next((i for i in range(len(area)) if area[i] > 80), 0)
    base = area[min(t_cube + 1, len(area) - 1)]
    t_cont = next((i for i in range(t_cube, len(area)) if area[i] > max(1.7 * base, base + 600)), len(area) - 1)
    return min(n, t_cont + 1)


SAT_COLORS = ('red', 'green', 'blue', 'yellow', 'orange', 'purple', 'pink', 'cyan', 'magenta', 'brown')


def revealed_color(front, xy, bg=None, rad=14, min_px=12):
    """Colour of a saturated cube visible near world xy (on the table) in the front image.

    Returns (colour or None, pixel count). Only saturated colours are reported.
    """
    a = np.asarray(front)[..., :3].astype(np.int16)
    uv = FRONT_CAM.project(np.array([xy[0], xy[1], CUBE_Z]))
    u, v = int(round(uv[0])), int(round(uv[1]))
    H, W = a.shape[:2]
    u0, u1, v0, v1 = max(0, u - rad), min(W, u + rad + 1), max(0, v - rad), min(H, v + rad + 1)
    if u0 >= u1 or v0 >= v1:
        return None, 0
    win = a[v0:v1, u0:u1].reshape(-1, 3)
    sat = win.max(1) - win.min(1)
    keep = (sat > 90) & (win.max(1) > 90)
    if bg is not None:
        keep &= fg_mask(front, bg, 30)[v0:v1, u0:u1].reshape(-1)
    px = win[keep]
    if len(px) < min_px:
        return None, int(len(px))
    names = [classify_color(p[None])[0] for p in px]
    vals, cnt = np.unique(names, return_counts=True)
    k = int(np.argmax(cnt))
    if cnt[k] < max(min_px, 0.6 * len(px)):
        return None, int(len(px))
    return str(vals[k]), int(cnt[k])


def depth_to_m(d):
    d = np.asarray(d, float)
    if d.ndim == 3:
        d = d[..., 0]
    mx = np.nanmax(d) if d.size else 0
    if mx > 50:          # millimetres
        d = d / 1000.0
    return d


def depth_points(depth, rgb, cam, levels=None, sub=1, zlo=0.066, zhi=0.08):
    """World xy of container lid pixels from a z-depth image (metres or mm)."""
    d = depth_to_m(depth)
    H, W = d.shape
    v, u = np.mgrid[0:H, 0:W]
    fx, fy, cx, cy = cam.K[0, 0], cam.K[1, 1], cam.K[0, 2], cam.K[1, 2]
    pc = np.stack([(u + 0.5 - cx) / fx * d, (v + 0.5 - cy) / fy * d, d], -1)
    P = (pc - cam.t) @ cam.R
    a = np.asarray(rgb)[..., :3].astype(int)
    s = a.max(2) - a.min(2)
    g = a.mean(2)
    gmin = 180.0 if levels is None else min(180.0, levels.top - 15.0)
    m = (P[..., 2] > zlo) & (P[..., 2] < zhi) & (s < 10) & (g > gmin) & (d > 0.01)
    if sub > 1:
        m[::2] = False
    return P[m][:, :2]

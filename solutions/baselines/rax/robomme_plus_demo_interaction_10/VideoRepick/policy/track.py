"""Depth-based world-plane tracking of identical objects through the conditioning video."""
import numpy as np

try:
    from scipy import ndimage as ndi
except Exception:  # pragma: no cover
    ndi = None

EXT_DEFAULT = np.array([[0.0, 1.0, 0.0, 0.0], [0.8944272, 0.0, -0.44721365, -0.08944264],
                        [-0.44721377, 0.0, -0.8944272, 0.491935]])
K_DEFAULT = np.array([[128.0, 0, 128.0], [0, 128.0, 128.0], [0, 0, 1.0]])

XMIN, XMAX, YMIN, YMAX = -0.36, 0.26, -0.36, 0.36
ZMIN, ZMAX = 0.006, 0.10


def quat_to_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def ext_from_pose(pose):
    """OpenGL camera pose (world) -> OpenCV world->camera [R|t]."""
    Rwg = quat_to_R(pose['quaternion_wxyz'])
    Rwc = Rwg @ np.diag([1.0, -1.0, -1.0])
    c = np.asarray(pose['position_m'], float)
    R = Rwc.T
    return np.hstack([R, (-R @ c)[:, None]])


def backproject(depth_m, ext=EXT_DEFAULT, k=K_DEFAULT):
    h, w = depth_m.shape
    v, u = np.mgrid[0:h, 0:w].astype(float)
    x = (u - k[0, 2]) / k[0, 0] * depth_m
    y = (v - k[1, 2]) / k[1, 1] * depth_m
    pc = np.stack([x, y, depth_m], -1)
    R = ext[:, :3]; t = ext[:, 3]
    return (pc - t) @ R


def project(p, ext=EXT_DEFAULT, k=K_DEFAULT):
    pc = ext[:, :3] @ np.asarray(p, float) + ext[:, 3]
    uv = k @ pc
    return uv[:2] / uv[2]


def scene_points(P, rgb=None):
    """World points of raised things in the workspace (objects + button)."""
    z = P[..., 2]
    m = (z > ZMIN) & (z < ZMAX) & (P[..., 0] > XMIN) & (P[..., 0] < XMAX) & \
        (P[..., 1] > YMIN) & (P[..., 1] < YMAX)
    return m


def label(mask):
    return ndi.label(mask)


def find_button(P, rgb):
    """Button = low-saturation raised component with a low top (<5 cm). Returns (xy, ztop) or None."""
    m = scene_points(P)
    im = rgb[..., :3].astype(int)
    mx = im.max(-1); mn = im.min(-1)
    grey = (mx - mn < 40) & (mx > 110)
    lab, n = label(m & grey)
    best = None
    for i in range(1, n + 1):
        s = lab == i
        a = s.sum()
        if a < 20:
            continue
        zt = P[s][:, 2].max()
        if not (0.012 < zt < 0.05):
            continue
        pts = P[s]
        cap = pts[pts[:, 2] > zt - 0.006]
        sc = a * (2.0 if zt > 0.025 else 1.0)
        if best is None or sc > best[0]:
            best = (sc, cap[:, :2].mean(0), zt)
    if best is None:
        return None
    return best[1], best[2]


def coloured(rgb):
    im = rgb[..., :3].astype(int)
    return (im.max(-1) - im.min(-1)) >= 35


CFG = {'colour': True, 'tall': None}   # set by configure(); used by every detection
GRID = 0.005


def tall_grid(views):
    """Occupancy (set of 5 mm cells, dilated 1.5 cm) of structures taller than objects (occluders)."""
    cells = set()
    for P in views:
        z = P[..., 2]
        m = (z > 0.075) & (z < 0.40) & (P[..., 0] > XMIN) & (P[..., 0] < XMAX) & \
            (P[..., 1] > YMIN) & (P[..., 1] < YMAX)
        for x, y in np.unique(np.floor(P[m][:, :2] / GRID).astype(int), axis=0):
            cells.add((int(x), int(y)))
    r = 3
    out = set()
    for (x, y) in cells:
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                out.add((x + dx, y + dy))
    return out


def not_tall(P):
    tg = CFG.get('tall')
    if not tg:
        return np.ones(P.shape[:2], bool)
    ij = np.floor(P[..., :2] / GRID).astype(int)
    flat = ij.reshape(-1, 2)
    keep = np.array([(int(a), int(b)) not in tg for a, b in flat], bool)
    return keep.reshape(P.shape[:2])


def object_points(P, rgb, button):
    m = scene_points(P)
    if CFG.get('colour', True):
        m &= coloured(rgb)
    if CFG.get('tall'):
        idx = np.nonzero(m)
        if len(idx[0]):
            sub = P[idx]
            ij = np.floor(sub[:, :2] / GRID).astype(int)
            tg = CFG['tall']
            bad = np.array([(int(a), int(b)) in tg for a, b in ij], bool)
            m[idx[0][bad], idx[1][bad]] = False
    if button is not None:
        bxy, bz = button
        d = np.hypot(P[..., 0] - bxy[0], P[..., 1] - bxy[1])
        m &= ~((d < 0.05) & (P[..., 2] < bz + 0.004))
    return m


def components(P, m, min_px=15):
    lab, n = label(m)
    out = []
    for i in range(1, n + 1):
        s = lab == i
        if s.sum() < min_px:
            continue
        pts = P[s]
        out.append({'xy': pts[:, :2].mean(0), 'n': int(s.sum()), 'ztop': float(pts[:, 2].max()),
                    'pts': pts})
    return out


def split_merged(comps, k_ratio=1.7):
    """Split components much larger than the median into k sub-components (touching objects)."""
    if len(comps) < 2:
        return comps
    med = float(np.median([c['n'] for c in comps]))
    out = []
    for c in comps:
        k = int(round(c['n'] / med)) if c['n'] > k_ratio * med else 1
        if k <= 1:
            out.append(c); continue
        pts = c['pts']; xy = pts[:, :2]
        mu = xy.mean(0); w, V = np.linalg.eigh(np.cov((xy - mu).T)); ax = V[:, -1]
        pr = (xy - mu) @ ax
        cent = np.array([mu + q * ax for q in np.quantile(pr, [(i + 0.5) / k for i in range(k)])])
        for _ in range(10):
            a = ((xy[:, None] - cent[None]) ** 2).sum(-1).argmin(1)
            cent = np.array([xy[a == i].mean(0) if (a == i).any() else cent[i] for i in range(k)])
        for i in range(k):
            s = a == i
            out.append({'xy': cent[i], 'n': int(s.sum()), 'ztop': float(pts[s][:, 2].max()) if s.any() else 0,
                        'pts': pts[s]})
    return out


class Tracker:
    """Constant-velocity k-means tracker over world-plane object points."""

    def __init__(self, init_xy, gate=0.05):
        self.p = np.array(init_xy, float).reshape(-1, 2)
        self.v = np.zeros_like(self.p)
        self.gate = gate
        self.lost = np.zeros(len(self.p), int)
        self.hist = [self.p.copy()]

    def _centroids(self, pred, xy):
        c = pred.copy(); cnt = np.zeros(len(c), int)
        if len(xy) == 0:
            return c, cnt
        for _ in range(4):
            d = ((xy[:, None, :] - c[None]) ** 2).sum(-1)
            a = d.argmin(1)
            ok = d[np.arange(len(xy)), a] < self.gate ** 2
            newc = c.copy()
            for j in range(len(c)):
                s = ok & (a == j)
                cnt[j] = s.sum()
                newc[j] = xy[s].mean(0) if cnt[j] >= 6 else pred[j]
            c = newc
        return c, cnt

    def update_multi(self, pts_list):
        """pts_list: point sets from several cameras, highest priority first."""
        pred = self.p + self.v
        newp = pred.copy(); good = np.zeros(len(pred), bool)
        for pts in pts_list:
            if pts is None:
                continue
            c, cnt = self._centroids(pred, pts[:, :2])
            take = (~good) & (cnt >= 6)
            newp[take] = c[take]; good |= take
        self.lost = np.where(good, 0, self.lost + 1)
        vel = newp - self.p
        self.v = np.where(good[:, None], 0.5 * self.v + 0.5 * vel, self.v * 0.8)
        self.p = newp
        self.hist.append(self.p.copy())

    def update(self, pts):
        """pts: (M,3) world points of objects this frame."""
        pred = self.p + self.v
        if len(pts) == 0:
            self.p = pred; self.lost += 1; self.hist.append(self.p.copy()); return
        xy = pts[:, :2]
        c = pred.copy()
        for _ in range(4):
            d = ((xy[:, None, :] - c[None]) ** 2).sum(-1)
            a = d.argmin(1)
            ok = d[np.arange(len(xy)), a] < self.gate ** 2
            newc = c.copy()
            cnt = np.zeros(len(c), int)
            for j in range(len(c)):
                s = ok & (a == j)
                cnt[j] = s.sum()
                if cnt[j] >= 6:
                    newc[j] = xy[s].mean(0)
                else:
                    newc[j] = pred[j]
            c = newc
        newp = c
        self.lost = np.where(cnt >= 6, 0, self.lost + 1)
        vel = newp - self.p
        self.v = np.where((cnt >= 6)[:, None], 0.5 * self.v + 0.5 * vel, self.v * 0.8)
        self.p = newp
        self.hist.append(self.p.copy())


def gripper_events(states):
    """Return (close_idx, release_idx) of the first grasp in the video from 8-D states."""
    f = np.array([s[6] + s[7] for s in states])
    close = None
    for i in range(1, len(f)):
        if close is None and f[i] < f[0] - 0.015:
            close = i
        elif close is not None and f[i] > f[0] - 0.005:
            return close, i
    return close, None


def _pts(view, button):
    if view is None:
        return None
    P, rgb = view
    m = object_points(P, rgb, button)
    return P[m]


def track_video(frames, states, log=None, init_delay=15, wrist_min_z=0.12):
    """frames: list of dicts {'front': (P, rgb), 'wrist': (P, rgb) or None, 'wrist_z': float}
    for every video frame (stride 1); P = world points per pixel.  states: 8-D state per frame."""
    c_idx, r_idx = gripper_events(states)
    if c_idx is None:
        raise RuntimeError('no grasp in video')
    grasp_xy = np.array(states[c_idx][:2])
    if r_idx is None:
        r_idx = c_idx + 40
    f0 = frames[0]
    button = None
    for key in ('wrist', 'front'):
        if f0.get(key) is not None:
            b = find_button(*f0[key])
            if b is not None and (button is None or b[1] > button[1] + 0.005):
                button = b
    CFG['tall'] = tall_grid([f0[k][0] for k in ('wrist', 'front') if f0.get(k) is not None])
    cands = []
    for colour in (True, False):
        CFG['colour'] = colour
        for key in ('wrist', 'front'):
            if f0.get(key) is not None:
                P0, rgb0 = f0[key]
                cands.append((colour, key, split_merged(components(P0, object_points(P0, rgb0, button)))))
    nc = max(len(c[2]) for c in cands if c[0])
    nr = max(len(c[2]) for c in cands if not c[0])
    CFG['colour'] = not (nc < 2 or nr >= 1.5 * nc + 1)
    comps0 = max([c[2] for c in cands if c[0] == CFG['colour']], key=len)
    if log:
        log('tall cells %d; colour comps %d raw comps %d -> colour mode %s' % (
            len(CFG['tall']), nc, nr, CFG['colour']))
    xy0 = [c['xy'] for c in comps0]
    if log:
        log('button %s; frame0 comps %s; close %d release %d grasp_xy %s' % (
            None if button is None else np.round(button[0], 3), [np.round(x, 3).tolist() for x in xy0], c_idx, r_idx,
            np.round(grasp_xy, 3)))
    d = [np.hypot(*(x - grasp_xy)) for x in xy0]
    tgt = int(np.argmin(d))
    if log and d[tgt] > 0.03:
        log('WARNING grasp far from any frame-0 component: %.3f' % d[tgt])
    start = min(r_idx + init_delay, len(frames) - 1)
    rel_xy = np.array(states[r_idx][:2])
    init = [np.array(x) for x in xy0]
    fs = frames[start]
    best = None
    for key in ('wrist', 'front'):
        if fs.get(key) is None or (key == 'wrist' and fs.get('wrist_z', 1) < wrist_min_z):
            continue
        Ps, rgbs = fs[key]
        for c in components(Ps, object_points(Ps, rgbs, button)):
            dmin = min([np.hypot(*(c['xy'] - x)) for j, x in enumerate(xy0) if j != tgt] + [1.0])
            sc = min(dmin, 0.06) - 0.5 * np.hypot(*(c['xy'] - rel_xy))
            if best is None or sc > best[0]:
                best = (sc, c['xy'])
    if best is not None:
        init[tgt] = best[1]
    tr = Tracker(init)
    for i in range(start, len(frames)):
        f = frames[i]
        w = f.get('wrist') if f.get('wrist_z', 1) >= wrist_min_z else None
        tr.update_multi([_pts(w, button), _pts(f.get('front'), button)])
    return {'target_xy': tr.p[tgt].copy(), 'target_idx': tgt, 'tracks': tr.p.copy(), 'button': button,
            'tracker': tr, 'start': start, 'grasp_xy': grasp_xy}

"""Depth-based (front + wrist) shell-game tracker for VideoUnmaskSwap."""
import colorsys
import json
import math
import os
import numpy as np
from PIL import Image

CAMS = ('front', 'wrist')
ZMIN, ZMAX = 0.04, 0.12        # container body points (containers 0.0726 tall, slide on table)
XMIN = -0.45                   # robot base region excluded


def quat_to_R(q):
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def backproject(depth_m, K, pos, quat):
    h, w = depth_m.shape
    v, u = np.mgrid[0:h, 0:w].astype(np.float64)
    z = depth_m
    x = (u + 0.5 - K[0][2]) / K[0][0] * z
    y = (v + 0.5 - K[1][2]) / K[1][1] * z
    pc = np.stack([x, -y, -z], -1)
    return pc @ quat_to_R(quat).T + np.asarray(pos, float)


def color_name(rgb):
    r, g, b = [float(v) / 255.0 for v in rgb]
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    if s < 0.3:
        if v > 0.45:
            return 'white'
        if v < 0.3:
            return 'black'
        return 'gray'
    hd = h * 360
    if hd < 12 or hd >= 340:
        return 'red'
    if hd < 50:
        return 'orange'
    if hd < 72:
        return 'yellow'
    if hd < 165:
        return 'green'
    if hd < 195:
        return 'cyan'
    if hd < 255:
        return 'blue'
    if hd < 300:
        return 'purple'
    return 'pink'


def label(mask):
    from scipy import ndimage
    return ndimage.label(mask)


def kmeans(pts, centers, iters=20):
    c = np.array(centers, np.float64).copy()
    for _ in range(iters):
        d = ((pts[:, None, :] - c[None]) ** 2).sum(-1)
        a = d.argmin(1)
        new = c.copy()
        for k in range(len(c)):
            sel = a == k
            if sel.sum() >= 5:
                new[k] = pts[sel].mean(0)
        if np.abs(new - c).max() < 1e-4:
            c = new; break
        c = new
    d = ((pts[:, None, :] - c[None]) ** 2).sum(-1)
    a = d.argmin(1)
    counts = np.bincount(a, minlength=len(c))
    return c, counts


# ---------------------------------------------------------------- frames
class View:
    """One camera image back-projected to world points."""
    def __init__(self, depth_raw, rgb, K, pose):
        self.d = np.asarray(depth_raw).astype(np.float64) / 1000.0
        self.rgb = None if rgb is None else np.asarray(rgb)[..., :3]
        self.P = backproject(self.d, K, pose['position_m'], pose['quaternion_wxyz'])
        self.valid = self.d > 0


def views_from_meta(meta, getimg):
    out = {}
    for cam in CAMS:
        try:
            dep = getimg(cam, 'depth')
            if dep is None:
                continue
            rgb = getimg(cam, 'rgb')
            out[cam] = View(dep, rgb, meta['camera_intrinsics'][cam]['matrix'], meta['camera_poses'][cam])
        except Exception:
            pass
    return out


class Frames:
    def __init__(self, manifest_path, root='/workspace'):
        self.root = root
        p = manifest_path if os.path.isabs(manifest_path) else os.path.join(root, manifest_path)
        self.frames = json.load(open(p))['frames']

    def path(self, i, cam, kind):
        for f in self.frames[i].get('files', []):
            if f['camera'] == cam and f['kind'] == kind:
                p = f['path']
                return p if os.path.isabs(p) else os.path.join(self.root, p)
        return None

    def views(self, i, rgb=False):
        f = self.frames[i]

        def get(cam, kind):
            if kind == 'rgb' and not rgb:
                return None
            p = self.path(i, cam, kind)
            return None if p is None or not os.path.exists(p) else np.asarray(Image.open(p))
        return views_from_meta(f, get)


# ---------------------------------------------------------------- static scene
class Static:
    """Static geometry seen in the first video frame (robot, pillars...)."""
    def __init__(self, views0, tcp_xy=(0.0, 0.0)):
        self.ref = {c: (v.d.copy(), v.P[..., 2] > 0.045) for c, v in views0.items()}
        # world-xy footprint of static obstacles at container height (excl. robot base / gripper)
        pts = []
        for c, v in views0.items():
            z = v.P[..., 2]
            sel = (z > 0.045) & (z < ZMAX) & v.valid & (v.P[..., 0] > XMIN)
            p = v.P[sel]
            far = np.hypot(p[:, 0] - tcp_xy[0], p[:, 1] - tcp_xy[1]) > 0.07
            pts.append(p[far][:, :2])
        pts = np.concatenate(pts) if pts else np.zeros((0, 2))
        self.grid = np.zeros((400, 400), bool)
        if len(pts):
            r, c = self._rc(pts)
            ok = (r >= 0) & (r < 400) & (c >= 0) & (c < 400)
            self.grid[r[ok], c[ok]] = True
            from scipy import ndimage
            self.grid = ndimage.binary_dilation(self.grid, iterations=4)   # 1 cm margin
        self.n_obst = int(self.grid.sum())

    @staticmethod
    def _rc(xy):
        return ((xy[:, 0] + 0.5) / 0.0025).astype(int), ((xy[:, 1] + 0.5) / 0.0025).astype(int)

    def in_obstacle(self, xy):
        r, c = self._rc(xy)
        ok = (r >= 0) & (r < 400) & (c >= 0) & (c < 400)
        out = np.zeros(len(xy), bool)
        out[ok] = self.grid[r[ok], c[ok]]
        return out

    def pixel_static(self, cam, v):
        if cam not in self.ref:
            return np.zeros(v.d.shape, bool)
        d0, st = self.ref[cam]
        return st & (np.abs(v.d - d0) < 0.006)


def container_points(views, static=None, video=False, zmin=ZMIN, zmax=ZMAX, sub=None):
    pts = []
    for cam, v in views.items():
        z = v.P[..., 2]
        sel = (z > zmin) & (z < zmax) & v.valid & (v.P[..., 0] > XMIN)
        if video and static is not None:
            sel &= ~static.pixel_static(cam, v)
        p = v.P[sel]
        if cam == 'wrist' and len(p) > 1500:
            p = p[::max(1, len(p) // 1500)]
        pts.append(p)
    pts = np.concatenate(pts) if pts else np.zeros((0, 3))
    if static is not None and len(pts) and static.n_obst:
        pts = pts[~static.in_obstacle(pts[:, :2])]
    return pts


def detect_cubes(views, static):
    """Cubes on the table (z 4..35 mm), clustered in world xy over both cameras."""
    from scipy import ndimage
    P_all, C_all = [], []
    for cam, v in views.items():
        if v.rgb is None:
            continue
        z = v.P[..., 2]
        sel = (z > 0.006) & (z < 0.036) & v.valid & (v.P[..., 0] > XMIN) & ~static.pixel_static(cam, v)
        P_all.append(v.P[sel]); C_all.append(v.rgb[sel].astype(float))
    if not P_all:
        return []
    P = np.concatenate(P_all); C = np.concatenate(C_all)
    if len(P) == 0:
        return []
    keep = ~static.in_obstacle(P[:, :2]) if static.n_obst else np.ones(len(P), bool)
    P, C = P[keep], C[keep]
    cell = 0.004; G = 250
    r = ((P[:, 0] + 0.5) / cell).astype(int); c = ((P[:, 1] + 0.5) / cell).astype(int)
    ok = (r >= 0) & (r < G) & (c >= 0) & (c < G)
    P, C, r, c = P[ok], C[ok], r[ok], c[ok]
    m = np.zeros((G, G), bool); m[r, c] = True
    m = ndimage.binary_closing(m, iterations=2)
    lab, n = label(m)
    ids = lab[r, c]
    cubes = []
    for k in range(1, n + 1):
        s = ids == k
        if s.sum() < 15:
            continue
        p = P[s]
        top = p[:, 2] > p[:, 2].max() - 0.005
        xy = p[top][:, :2].mean(0) if top.sum() >= 3 else p[:, :2].mean(0)
        ext = np.ptp(p[:, :2], 0)
        if ext.max() > 0.06:   # not a cube (too large)
            continue
        col = np.median(C[s], 0)
        cubes.append({'color': color_name(col), 'rgb': col.round().tolist(), 'xy': xy.tolist(), 'n': int(s.sum())})
    # merge same-colour fragments (e.g. one cube split between cameras / occlusion)
    merged = True
    while merged:
        merged = False
        for i in range(len(cubes)):
            for j in range(i + 1, len(cubes)):
                a, b = cubes[i], cubes[j]
                if a['color'] == b['color'] and math.dist(a['xy'], b['xy']) < 0.035:
                    w = a['n'] + b['n']
                    a['xy'] = [(a['xy'][q] * a['n'] + b['xy'][q] * b['n']) / w for q in range(2)]
                    a['n'] = w; cubes.pop(j); merged = True
                    break
            if merged:
                break
    return cubes


# ---------------------------------------------------------------- tracking
class Tracker:
    """k-means tracker of container point centroids (3D); identity kept by seeding."""
    ZS = np.array([1.0, 1.0, 0.7])

    def __init__(self, tracks, vel=None):
        self.tracks = np.array(tracks, float)
        self.vel = np.zeros_like(self.tracks) if vel is None else np.array(vel, float)
        self.min_sep = 1.0
        self.lost_events = 0

    def update(self, pts, dt=1.0):
        if len(pts) < 100:
            return None
        pred = self.tracks + self.vel * dt * 0.7
        new, counts = kmeans(pts * self.ZS, pred * self.ZS)
        new = new / self.ZS
        lost = counts < 25
        self.lost_events += int(lost.sum())
        new[lost] = pred[lost]
        vel = (new - self.tracks) / dt
        vel[lost] *= 0.5
        self.vel = vel
        self.tracks = new
        D = np.sqrt(((new[:, None, :2] - new[None, :, :2]) ** 2).sum(-1)) + np.eye(len(new))
        self.min_sep = min(self.min_sep, float(D.min()))
        return float(np.abs(vel[:, :2]).max())


def analyse(manifest_path, log=print, stride=1, root='/workspace'):
    F = Frames(manifest_path, root)
    demo = [i for i, f in enumerate(F.frames) if f.get('phase') == 'demo']
    if not demo:
        demo = list(range(len(F.frames) - 1))
    v0 = F.views(demo[0], rgb=True)
    st0 = F.frames[demo[0]].get('state') or [0, 0, 0.2]
    static = Static(v0, tcp_xy=(st0[0], st0[1]))
    log(f'static obstacle cells {static.n_obst}')
    cubes, first, last_cube = None, None, demo[0]
    for i in demo:
        vs = F.views(i, rgb=False)
        pts = container_points(vs, static, video=True)
        if len(pts) > 300:
            first = i
            break
        last_cube = i
    if first is None:
        raise RuntimeError('containers never appear')
    cubes = detect_cubes(F.views(last_cube, rgb=True), static)
    log(f'cubes (frame {last_cube}): ' + ', '.join(f"{c['color']}@({c['xy'][0]:.3f},{c['xy'][1]:.3f})" for c in cubes))
    vs = F.views(first)
    pts = container_points(vs, static, video=True)
    seeds = [c['xy'] for c in cubes]
    xy = pts[:, :2]
    rest = xy
    if seeds:
        dist = np.sqrt(((xy[:, None] - np.array(seeds)[None]) ** 2).sum(-1)).min(1)
        rest = xy[dist > 0.035]
    if len(rest) > 150:
        from scipy import ndimage
        g = np.zeros((400, 400), bool)
        r = np.clip(((rest[:, 0] + 0.5) / 0.0025).astype(int), 0, 399)
        cc = np.clip(((rest[:, 1] + 0.5) / 0.0025).astype(int), 0, 399)
        g[r, cc] = True
        g = ndimage.binary_closing(g, iterations=2)
        lab, n = label(g)
        for k in range(1, n + 1):
            ys, xs = np.nonzero(lab == k)
            if len(ys) >= 60:
                seeds.append([ys.mean() * 0.0025 - 0.5, xs.mean() * 0.0025 - 0.5])
                log(f'extra container seed at {seeds[-1]} ({len(ys)} cells)')
    seeds = np.array(seeds, float)
    N = len(seeds)
    contents = [c['color'] for c in cubes] + [None] * (N - len(cubes))
    tr = np.concatenate([seeds, np.full((N, 1), 0.05)], 1)
    c, counts = kmeans(pts, tr)
    log(f'containers N={N} at frame {first}; contents {contents}; counts {counts.tolist()}')
    T = Tracker(c)
    hist = [(first, T.tracks.copy())]
    frames_idx = [i for i in demo if i > first][::stride]
    if demo[-1] not in frames_idx:
        frames_idx.append(demo[-1])
    last = first
    for i in frames_idx:
        pts = container_points(F.views(i), static, video=True)
        T.update(pts, dt=float(i - last)); last = i
        hist.append((i, T.tracks.copy()))
    log(f'video tracking done: min separation {T.min_sep:.3f} m, lost events {T.lost_events}')
    log('final tracks ' + '; '.join(f'{contents[k]}:({T.tracks[k,0]:.3f},{T.tracks[k,1]:.3f})' for k in range(N)))
    return {'tracks': T.tracks.tolist(), 'vel': T.vel.tolist(), 'contents': contents, 'cubes': cubes, 'N': N,
            'first': first, 'hist': hist, 'min_sep': T.min_sep, 'static': static}


# ---------------------------------------------------------------- live localisation
def top_points(views, static=None):
    pts = []
    for cam, v in views.items():
        z = v.P[..., 2]
        sel = (z > 0.064) & (z < 0.085) & v.valid & (v.P[..., 0] > XMIN)
        pts.append(v.P[sel])
    pts = np.concatenate(pts) if pts else np.zeros((0, 3))
    if static is not None and len(pts) and static.n_obst:
        pts = pts[~static.in_obstacle(pts[:, :2])]
    return pts


def seeded_containers(views, seeds_xy, static=None):
    """Split top-face points among seeds (k-means), return per-seed centre/yaw/size."""
    import cv2
    pts = top_points(views, static)
    seeds = np.asarray(seeds_xy, float)
    if len(pts) < 10:
        return [None] * len(seeds)
    c, counts = kmeans(pts[:, :2], seeds)
    d = ((pts[:, None, :2] - c[None]) ** 2).sum(-1); a = d.argmin(1)
    out = []
    for k in range(len(seeds)):
        p = pts[a == k][:, :2]
        if len(p) < 10:
            out.append(None); continue
        dc = np.hypot(p[:, 0] - np.median(p[:, 0]), p[:, 1] - np.median(p[:, 1]))
        p = p[dc < 0.032]
        if len(p) < 10:
            out.append(None); continue
        (cx, cy), (w, h), ang = cv2.minAreaRect((p * 1000).astype(np.float32))
        yaw = math.radians(ang) % (math.pi / 2)
        if yaw > math.pi / 4:
            yaw -= math.pi / 2
        out.append({'xy': [cx / 1000, cy / 1000], 'yaw': yaw, 'w': w, 'h': h, 'n': int(len(p))})
    return out

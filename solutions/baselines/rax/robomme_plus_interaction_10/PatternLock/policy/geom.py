"""Camera geometry and disc-grid detection from the front RGB image."""
import numpy as np
import cv2

DISC_Z = 0.016  # disc top height (measured by depth back-projection)


def quat_to_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class Camera:
    """OpenGL convention: camera looks along -z, +y up."""

    def __init__(self, pose, K):
        self.c = np.array(pose['position_m'], float)
        self.R = quat_to_R(pose['quaternion_wxyz'])
        K = np.array(K['matrix'] if isinstance(K, dict) else K, float)
        self.f, self.fy, self.cx, self.cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

    def project(self, p):
        q = self.R.T @ (np.asarray(p, float) - self.c)
        d = -q[2]
        return self.cx + self.f * q[0] / d, self.cy - self.fy * q[1] / d, d

    def ray_plane(self, u, v, z=DISC_Z):
        dc = np.array([(u - self.cx) / self.f, -(v - self.cy) / self.fy, -1.0])
        dw = self.R @ dc
        if abs(dw[2]) < 1e-9:
            return None
        t = (z - self.c[2]) / dw[2]
        if t <= 0:
            return None
        return self.c + t * dw


def red_mask(img):
    img = np.asarray(img)
    r = img[..., 0].astype(int); g = img[..., 1].astype(int); b = img[..., 2].astype(int)
    return (r > 140) & (g < 90) & (b < 90) & (r - g > 90)


def white_mask(img):
    return np.asarray(img).astype(int).min(axis=2) > 170


def _clusters(vals, gap):
    order = np.argsort(vals)
    groups, cur = [], [order[0]]
    for a, b in zip(order[:-1], order[1:]):
        if vals[b] - vals[a] > gap:
            groups.append(cur); cur = []
        cur.append(b)
    groups.append(cur)
    return groups


def detect_discs(img, cam, region=((-0.6, 0.25), (-0.4, 0.4))):
    """Return (discs list of world xy, info). Discs = white or red blobs on the table plane,
    regularised to a rectangular grid by clustering x and y."""
    m = (white_mask(img) | red_mask(img)).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    pts = []
    for i in range(1, n):
        area = st[i, 4]
        if area < 3 or area > 400:
            continue
        u, v = cen[i]
        w = cam.ray_plane(u, v)
        if w is None:
            continue
        if not (region[0][0] < w[0] < region[0][1] and region[1][0] < w[1] < region[1][1]):
            continue
        # expected apparent disc radius ~ 0.012 m; reject blobs much bigger than a disc
        _, _, d = cam.project(w)
        exp_area = np.pi * (0.012 * cam.f / d) ** 2
        if area > 4 * exp_area + 10:
            continue
        pts.append((w[0], w[1], area))
    if len(pts) < 4:
        return [], {'reason': 'few blobs', 'n': len(pts)}
    P = np.array(pts)
    # estimate pitch from nearest-neighbour distances
    D = np.linalg.norm(P[:, None, :2] - P[None, :, :2], axis=2) + np.eye(len(P)) * 9
    nn = np.median(D.min(axis=1))
    gx = _clusters(P[:, 0], nn * 0.4)
    gy = _clusters(P[:, 1], nn * 0.4)
    # keep clusters with enough members (a row/column of the grid)
    gx = [g for g in gx if len(g) >= 2]
    gy = [g for g in gy if len(g) >= 2]
    xs = sorted(float(np.mean(P[g, 0])) for g in gx)
    ys = sorted(float(np.mean(P[g, 1])) for g in gy)
    discs = []
    for x in xs:
        for y in ys:
            d = np.min(np.hypot(P[:, 0] - x, P[:, 1] - y))
            if d < nn * 0.35:
                discs.append((x, y))
    return discs, {'pitch': float(nn), 'xs': xs, 'ys': ys, 'nblobs': len(pts)}


def disc_scores(img, cam, discs, rad_m=0.009):
    """Red fraction in a window around each projected disc."""
    m = red_mask(img)
    H, W = m.shape
    out = []
    for (x, y) in discs:
        u, v, d = cam.project((x, y, DISC_Z))
        rr = max(2, int(round(rad_m * cam.f / d)))
        ui, vi = int(round(u)), int(round(v))
        win = m[max(0, vi - rr):max(0, vi + rr + 1), max(0, ui - rr):max(0, ui + rr + 1)]
        out.append(float(win.mean()) if win.size else 0.0)
    return np.array(out)


def depth_to_world(depth_m, cam):
    H, W = depth_m.shape
    u, v = np.meshgrid(np.arange(W) + 0.0, np.arange(H) + 0.0)
    dc = np.stack([(u - cam.cx) / cam.f * depth_m, -(v - cam.cy) / cam.fy * depth_m, -depth_m], -1)
    return dc @ cam.R.T + cam.c


def detect_discs_depth(depth_m, cam, zlo=0.009, zhi=0.03, region=((-0.6, 0.25), (-0.4, 0.4))):
    """Disc tops = small raised regions above the table. Returns (discs, info)."""
    P = depth_to_world(depth_m, cam)
    z = P[..., 2]
    m = (z > zlo) & (z < zhi) & (P[..., 0] > region[0][0]) & (P[..., 0] < region[0][1]) \
        & (P[..., 1] > region[1][0]) & (P[..., 1] < region[1][1]) & (depth_m > 0)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    pts = []
    for i in range(1, n):
        sel = lab == i
        if st[i, 4] < 3:
            continue
        xy = P[sel][:, :2]
        ext = xy.max(0) - xy.min(0)
        top = P[sel & (z > 0.0135)][:, :2]
        if len(top) >= 3:
            xy = top
        if ext.max() > 0.045:
            continue
        pts.append((float(xy[:, 0].mean()), float(xy[:, 1].mean()), int(st[i, 4])))
    if len(pts) < 4:
        return [], {'reason': 'few', 'n': len(pts)}
    # merge fragments closer than 2 cm
    pts.sort(key=lambda p: -p[2])
    merged = []
    for p in pts:
        for j, q in enumerate(merged):
            if np.hypot(p[0] - q[0], p[1] - q[1]) < 0.02:
                w = q[2] + p[2]
                merged[j] = ((q[0] * q[2] + p[0] * p[2]) / w, (q[1] * q[2] + p[1] * p[2]) / w, w)
                break
        else:
            merged.append(p)
    A = np.array(merged)
    D = np.linalg.norm(A[:, None, :2] - A[None, :, :2], axis=2) + np.eye(len(A)) * 9
    nn = D.min(axis=1)
    pitch = float(np.median(nn))
    keep = (nn > 0.6 * pitch) & (nn < 1.5 * pitch)
    discs = [(float(a[0]), float(a[1])) for a, k in zip(A, keep) if k]
    discs.sort()
    return discs, {'pitch': pitch, 'n_raw': len(pts), 'n_merged': len(merged), 'n': len(discs)}


def fit_grid(discs):
    """Fit a square grid: returns dict(center, pitch, theta in (-45,45] deg, idx list of (i,j)).
    Indices are relative to the grid centre (half-integers for even sizes, stored doubled as ints)."""
    A = np.array(discs, float)
    D = A[:, None, :] - A[None, :, :]
    dist = np.linalg.norm(D, axis=2) + np.eye(len(A)) * 9
    pitch = float(np.median(dist.min(axis=1)))
    vecs = []
    for i in range(len(A)):
        for j in range(len(A)):
            if i != j and 0.7 * pitch < dist[i, j] < 1.3 * pitch:
                vecs.append(D[j, i])
    vecs = np.array(vecs)
    ang = np.arctan2(vecs[:, 1], vecs[:, 0])
    th = np.angle(np.mean(np.exp(4j * ang))) / 4.0  # in (-45, 45]
    a = np.array([np.cos(th), np.sin(th)]); b = np.array([-np.sin(th), np.cos(th)])
    # refine pitch along axes
    c = A.mean(axis=0)
    u = (A - c) @ a / pitch; v = (A - c) @ b / pitch
    # centre so that indices are on a (half-)integer lattice: estimate offsets
    ou = np.angle(np.mean(np.exp(2j * np.pi * u))) / (2 * np.pi)
    ov = np.angle(np.mean(np.exp(2j * np.pi * v))) / (2 * np.pi)
    iu = np.round(u - ou).astype(int); iv = np.round(v - ov).astype(int)
    # re-centre indices on the grid's bounding box so both boards share the same index frame
    cu = (iu.max() + iu.min()) / 2.0; cv = (iv.max() + iv.min()) / 2.0
    idx = [(float(x - cu), float(y - cv)) for x, y in zip(iu, iv)]
    # least-squares refine centre and pitch
    I = np.array(idx)
    M = np.zeros((2 * len(A), 3)); rhs = np.zeros(2 * len(A))
    for k, (p, q) in enumerate(I):
        # A_k = C + s*(p*a + q*b)
        M[2 * k] = [1, 0, p * a[0] + q * b[0]]; rhs[2 * k] = A[k, 0]
        M[2 * k + 1] = [0, 1, p * a[1] + q * b[1]]; rhs[2 * k + 1] = A[k, 1]
    sol, *_ = np.linalg.lstsq(M, rhs, rcond=None)
    C = sol[:2]; s = float(sol[2])
    resid = np.linalg.norm(M @ sol - rhs) / np.sqrt(len(A))
    nu = int(iu.max() - iu.min() + 1); nv = int(iv.max() - iv.min() + 1)
    return {'center': C, 'pitch': s, 'theta': float(th), 'a': a, 'b': b, 'idx': idx,
            'size': (nu, nv), 'resid': float(resid)}


def grid_point(g, p, q):
    return g['center'] + g['pitch'] * (p * g['a'] + q * g['b'])


# Lowest visible stick points relative to the tcp in the standard grasp (measured at the home pose
# in two episodes' demo frames); the stick tip coincides with the tcp in that grasp.
STD_TIP_REL = np.array([0.0069, 0.0031, 0.0029])


def stick_tip_rel(wrist_depth, wcam, tcp, max_depth=0.3):
    """Estimate the stick's lowest point relative to the tcp from wrist depth (arm high above table)."""
    near = (wrist_depth > 0) & (wrist_depth < max_depth)
    if near.sum() < 50:
        return None, {'n': int(near.sum())}
    P = depth_to_world(wrist_depth, wcam)[near] - np.asarray(tcp, float)
    zmin = P[:, 2].min()
    lo = P[P[:, 2] < zmin + 0.005]
    return lo.mean(axis=0), {'n': int(near.sum()), 'n_low': int(len(lo)), 'zmax': float(P[:, 2].max())}


# Mean of the 15 lowest robot points seen by the front camera, relative to the tcp, in the standard grasp.
FRONT_STD_TIP_REL = np.array([0.0052, -0.0037, 0.006])


def front_tip_rel(front_depth, cam, tcp, radius=0.12, k=15):
    P = depth_to_world(front_depth, cam)
    rel = P - np.asarray(tcp, float)
    sel = (P[..., 2] > 0.03) & (np.hypot(rel[..., 0], rel[..., 1]) < radius) & (rel[..., 2] < 0.25) & (front_depth > 0)
    Q = rel[sel]
    if len(Q) < 30:
        return None
    idx = np.argsort(Q[:, 2])[:k]
    return Q[idx].mean(axis=0)

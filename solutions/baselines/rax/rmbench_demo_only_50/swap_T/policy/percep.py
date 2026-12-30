"""Red/blue T-block pose estimation from the fixed head camera."""
import numpy as np

from parse import walk, numlist, json_objs

TABLE_Z = 0.741
TOP_Z = 0.779
ROI = dict(x=(-0.32, 0.32), y=(-0.40, 0.12))


def color_masks(rgb):
    rgb = np.asarray(rgb)
    if rgb.ndim == 3 and rgb.shape[2] >= 3:
        rgb = rgb[..., :3]
    r, g, b = [rgb[..., i].astype(np.int32) for i in range(3)]
    red = (r > 110) & (r > 2 * g + 10) & (r > 2 * b + 10)
    blue = (b > 110) & (b > 2 * r + 10) & (b > g + 50)
    return {'red': red, 'blue': blue}


def backproject(u, v, z, K, E):
    x = (u - K[0, 2]) * z / K[0, 0]
    y = (v - K[1, 2]) * z / K[1, 1]
    pc = np.stack([x, y, z], 1)
    R = E[:, :3]
    t = E[:, 3]
    return (pc - t) @ R


def mask_points(mask, depth_mm, K, E):
    v, u = np.nonzero(mask)
    z = depth_mm[v, u].astype(float) / 1000.0
    ok = (z > 0.05) & (z < 5)
    return backproject(u[ok].astype(float), v[ok].astype(float), z[ok], K, E)


def roi_filter(P, zlo=TABLE_Z + 0.004, zhi=0.84):
    if len(P) == 0:
        return P
    m = ((P[:, 0] > ROI['x'][0]) & (P[:, 0] < ROI['x'][1]) & (P[:, 1] > ROI['y'][0]) &
         (P[:, 1] < ROI['y'][1]) & (P[:, 2] > zlo) & (P[:, 2] < zhi))
    return P[m]


def largest_cluster_xy(P, radius=0.012):
    """Keep points connected (in xy) to the densest cluster; tiny O(n^2) for n<3000."""
    if len(P) < 10:
        return P
    Q = P[:, :2]
    n = len(Q)
    if n > 3000:
        idx = np.random.RandomState(0).choice(n, 3000, replace=False)
        P = P[idx]
        Q = Q[idx]
        n = 3000
    lab = -np.ones(n, int)
    cur = 0
    for s in range(n):
        if lab[s] >= 0:
            continue
        stack = [s]
        lab[s] = cur
        while stack:
            i = stack.pop()
            d = np.abs(Q - Q[i]).max(1)
            nb = np.nonzero((d < radius) & (lab < 0))[0]
            lab[nb] = cur
            stack.extend(nb.tolist())
        cur += 1
    counts = np.bincount(lab)
    return P[lab == int(np.argmax(counts))]


def pose_from_points(P, min_pts=60):
    """P: Nx3 world points of one block (any faces). Returns dict or None."""
    P = roi_filter(np.asarray(P, float).reshape(-1, 3))
    if len(P) < min_pts:
        return None
    P = largest_cluster_xy(P)
    if len(P) < min_pts:
        return None
    zt = float(np.percentile(P[:, 2], 90))
    Q = P[P[:, 2] > zt - 0.006][:, :2]
    if len(Q) < min_pts * 0.6:
        return None
    return pose_from_xy(Q, zt, len(P))


def pose_from_xy(Q, zt, n_all=None):
    c = Q.mean(0)
    X = Q - c
    C = X.T @ X / len(X)
    w, V = np.linalg.eigh(C)
    a = V[:, 1]
    s = X @ a
    skew = float((s ** 3).mean() / max((s ** 2).mean(), 1e-12) ** 1.5)
    if skew < 0:
        a = -a
    th = float(np.arctan2(a[1], a[0]))
    return dict(c=c, theta=th, ztop=zt, n=len(Q), n_all=n_all or len(Q), skew=abs(skew),
                sd=np.sqrt(np.maximum(w, 0)))


def plane_points(mask, K, E, z_plane=TOP_Z):
    """Ray/plane intersection for mask pixels (no depth)."""
    v, u = np.nonzero(mask)
    if len(u) == 0:
        return np.zeros((0, 3))
    R = E[:, :3]
    t = E[:, 3]
    cam = -R.T @ t
    d = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(len(u))], 1) @ R
    s = (z_plane - cam[2]) / d[:, 2]
    return cam + d * s[:, None]


def top_face_pixels(rgb, mask):
    """Without depth: top faces are the brightest pixels of each block."""
    rgb = np.asarray(rgb)[..., :3].astype(int)
    lum = rgb.sum(2)
    vals = lum[mask]
    if len(vals) < 20:
        return mask
    thr = np.percentile(vals, 35)
    return mask & (lum >= thr)


def parse_points_reply(reply, n):
    pts = []
    objs = json_objs(reply)
    for o in objs:
        for p, v in walk(o):
            l3 = numlist(v, 3)
            if l3 is None:
                continue
            key = '/'.join(p).lower()
            if any(t in key for t in ('cam', 'pixel', 'origin', 'normal', 'ray')):
                continue
            pts.append(l3)
    if len(pts) >= max(1, n // 3):
        return np.array(pts[:n])
    # dict entries with x,y,z keys
    pts = []
    for o in objs:
        for p, v in walk(o):
            if isinstance(v, dict) and all(k in v for k in ('x', 'y', 'z')):
                try:
                    pts.append([float(v['x']), float(v['y']), float(v['z'])])
                except Exception:
                    pass
    if len(pts) >= max(1, n // 3):
        return np.array(pts[:n])
    return None

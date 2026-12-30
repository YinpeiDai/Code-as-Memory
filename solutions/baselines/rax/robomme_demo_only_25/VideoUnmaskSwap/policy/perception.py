"""Exec-time container localisation from the front camera."""
import numpy as np
from tracker import white_mask, detect_n, assign

# fixed front camera (identical in all 25 demos); used only for fallbacks
FRONT_K = np.array([[128., 0., 128.], [0., 128., 128.], [0., 0., 1.]])
FRONT_E = np.array([[0., 1., 0., 0.],
                    [0.8944272, 0., -0.4472136, -0.0894427],
                    [-0.4472136, 0., -0.8944272, 0.4919350]])
BOX_TOP_Z = 0.074
GRASP_BIAS = np.array([-0.007, 0.002])   # expert grasp - top-face centroid (front depth), mean over demos
PLANE_BIAS = np.array([-0.030, 0.005])   # expert grasp - plane-projected blob centroid


def wrap90(a):
    return (a + np.pi / 4) % (np.pi / 2) - np.pi / 4


def min_area_yaw(pts):
    best = None
    for th in np.radians(np.arange(0, 90, 1.0)):
        c, s = np.cos(th), np.sin(th)
        q = pts @ np.array([[c, s], [-s, c]]).T
        area = np.ptp(q[:, 0]) * np.ptp(q[:, 1])
        if best is None or area < best[0]:
            best = (area, th, np.ptp(q[:, 0]), np.ptp(q[:, 1]))
    return wrap90(best[1]), best[2], best[3]


def ray_plane(us, vs, h, K=FRONT_K, E=FRONT_E):
    R = E[:3, :3]; t = E[:3, 3]; C = -R.T @ t
    d = R.T @ np.stack([(np.asarray(us, float) - K[0, 2]) / K[0, 0], (np.asarray(vs, float) - K[1, 2]) / K[1, 1],
                        np.ones(len(us))])
    s = (h - C[2]) / d[2]
    return (C[:, None] + d * s).T


def cluster_pixels(rgb, cents, idx, radius=16):
    """White pixels whose nearest centroid is idx (within radius px)."""
    m = white_mask(rgb)
    vs, us = np.nonzero(m)
    P = np.stack([us, vs], 1).astype(float)
    d = ((P[:, None] - np.asarray(cents)[None]) ** 2).sum(-1)
    a = d.argmin(1)
    sel = (a == idx) & (np.sqrt(d[np.arange(len(P)), idx]) < radius)
    return us[sel], vs[sel]


def box_from_points(P, log=print):
    """P: (n,3) world points sampled on a container. Returns (xy, yaw, info) or None."""
    P = np.asarray(P, float)
    P = P[np.isfinite(P).all(1)]
    if len(P) < 6:
        return None
    ztop = np.percentile(P[:, 2], 90)
    if not (0.04 < ztop < 0.12):
        log(f'box_from_points: odd ztop {ztop:.3f}')
    top = P[(P[:, 2] > ztop - 0.008) & (P[:, 2] < ztop + 0.01)]
    if len(top) < 5:
        top = P
    med = np.median(top[:, :2], 0)
    top = top[np.linalg.norm(top[:, :2] - med, axis=1) < 0.035]
    if len(top) < 5:
        return None
    yaw, w, h = min_area_yaw(top[:, :2])
    # centre: middle of min-area rectangle (robust to sparse sampling), averaged with mean
    c, s = np.cos(yaw), np.sin(yaw)
    Rm = np.array([[c, s], [-s, c]])
    q = top[:, :2] @ Rm.T
    mid = np.array([(q[:, 0].max() + q[:, 0].min()) / 2, (q[:, 1].max() + q[:, 1].min()) / 2]) @ Rm
    xy = 0.5 * mid + 0.5 * top[:, :2].mean(0)
    return xy + GRASP_BIAS, float(yaw), dict(n=len(top), ztop=float(ztop), w=float(w), h=float(h))


def box_from_plane(us, vs):
    P = ray_plane(us, vs, BOX_TOP_Z)
    yaw, w, h = min_area_yaw(P[:, :2])
    return P[:, :2].mean(0) + PLANE_BIAS, float(yaw)

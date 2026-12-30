"""Pick / place skills using RGB-D (front + wrist) from robot2.Obs."""
import numpy as np

import perception as P
from robot2 import yaw_of, wrap

HOVER_Z = 0.15
GRASP_Z = 0.020
PLACE_Z = 0.030
CUBE_SIDE = 0.04


def _pts(o, cam, mask):
    vs, us = np.nonzero(mask)
    if len(us) == 0:
        return np.zeros((0, 3))
    D = o.depth[cam][vs, us]
    ok = D > 0.01
    us, vs, D = us[ok], vs[ok], D[ok]
    c = o.cams[cam]
    Kinv = np.linalg.inv(c.K)
    pc = (Kinv @ np.vstack([us, vs, np.ones_like(us)])) * D
    return (c.C[:, None] + c.Rcw @ pc).T


def cubes_front(o, color):
    """List of cube estimates (xy, top z, n) of a colour from the front RGB-D."""
    m = P.color_masks(o.rgb['front'])[color]
    out = []
    for b in P.blobs(m, 8, dilate=1):
        sel = np.zeros(m.shape, bool)
        sel[b['vmin']:b['vmax'] + 1, b['umin']:b['umax'] + 1] = True
        sel &= m
        pts = _pts(o, 'front', sel)
        if len(pts) < 5:
            continue
        top = pts[pts[:, 2] > pts[:, 2].max() - 0.008]
        out.append(dict(xy=top[:, :2].mean(0), ztop=float(pts[:, 2].max()), n=len(pts), area=b['area']))
    return out


def cube_wrist(o, color, near_xy=None):
    """Cube from wrist RGB-D: centre xy, top z, yaw (mod 90deg)."""
    m = P.color_masks(o.rgb['wrist'])[color]
    bl = P.blobs(m, 30, dilate=1)
    best = None
    for b in bl:
        sel = np.zeros(m.shape, bool)
        sel[b['vmin']:b['vmax'] + 1, b['umin']:b['umax'] + 1] = True
        sel &= m
        pts = _pts(o, 'wrist', sel)
        if len(pts) < 20:
            continue
        zt = np.percentile(pts[:, 2], 95)
        top = pts[pts[:, 2] > zt - 0.006]
        if len(top) < 15:
            continue
        c = top[:, :2].mean(0)
        ref = near_xy if near_xy is not None else o.pos[:2]
        d = float(np.hypot(*(c - ref)))
        if best is None or d < best[0]:
            best = (d, c, zt, top)
    if best is None:
        return None
    d, c, zt, top = best
    q = top[:, :2] - c
    ang = np.arctan2(q[:, 1], q[:, 0])
    rr2 = (q ** 2).sum(1)
    z4 = np.sum(rr2 * np.exp(4j * ang))
    yaw = np.angle(z4) / 4.0 - np.pi / 4
    yaw = (yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4
    return dict(xy=c, ztop=float(zt), yaw=float(yaw), n=len(top), dist=d)


def targets_front(o, min_area=25):
    m = P.color_masks(o.rgb['front'])['purple']
    out = []
    for b in P.blobs(m, min_area, dilate=2):
        w = P.pixel_to_plane(b['u'], b['v'], 0.006)
        out.append(dict(xy=np.array(w[:2]), u=b['u'], v=b['v'], area=b['area']))
    return out


def target_wrist(o, near_xy, max_d=0.05):
    m = P.color_masks(o.rgb['wrist'])['purple']
    best = None
    for b in P.blobs(m, 40, dilate=2):
        sel = np.zeros(m.shape, bool)
        sel[b['vmin']:b['vmax'] + 1, b['umin']:b['umax'] + 1] = True
        # fill bullseye: use bbox centre via back-projection onto the table plane
        c = o.cams['wrist']
        w = c.to_plane((b['umin'] + b['umax']) / 2.0, (b['vmin'] + b['vmax']) / 2.0, 0.006)
        if w is None:
            continue
        d = float(np.hypot(*(w[:2] - near_xy)))
        # reject blobs touching the image border (partial)
        border = b['umin'] <= 1 or b['vmin'] <= 1 or b['umax'] >= 254 or b['vmax'] >= 254
        if d < max_d and not border and (best is None or d < best[0]):
            best = (d, w[:2], b)
    return None if best is None else dict(xy=best[1], d=best[0], area=best[2]['area'])


def grasp_yaw(cube_yaw, cur_yaw):
    best = None
    for k in range(-4, 5):
        y = cube_yaw + k * np.pi / 2
        if abs(y) > np.pi * 0.75:
            continue
        d = abs(wrap(y - cur_yaw))
        if best is None or d < best[0]:
            best = (d, y)
    return best[1]

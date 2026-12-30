"""RGB-only perception fallback (used only when no depth/point query works)."""
import numpy as np
from scipy_free import label as cc_label
from geometry import WRIST_K, ray_plane, project
from perception import CAB_TOP_Z, CAB_HALF_X, CAB_HALF_Y

CAB_RGB = np.array([50.0, 43.0, 37.0])


def wrist_objects_rgb(rgb, E, cab, shrink=0.004):
    rgb = rgb[..., :3].astype(float)
    vs, us = np.mgrid[0:256, 0:256]
    uv = np.stack([us.ravel(), vs.ravel()], 1)
    P = ray_plane(WRIST_K, E, uv, CAB_TOP_Z).reshape(256, 256, 3)
    inside = (np.abs(P[..., 0] - cab['cx']) < CAB_HALF_X - shrink) & (np.abs(P[..., 1] - cab['cy']) < CAB_HALF_Y - shrink)
    inside[205:, :] = False      # gripper fingers
    dist = np.abs(rgb - CAB_RGB).sum(-1)
    m = inside & (dist > 75)
    lab, n = cc_label(m)
    comps = []
    for k in range(1, n + 1):
        mm = lab == k
        a = mm.sum()
        if a < 40:
            continue
        v, u = np.nonzero(mm)
        Q = ray_plane(WRIST_K, E, np.stack([u, v], 1), 0.687)
        c = np.array([0.5 * (np.percentile(Q[:, 0], 3) + np.percentile(Q[:, 0], 97)),
                      0.5 * (np.percentile(Q[:, 1], 3) + np.percentile(Q[:, 1], 97))])
        ext = np.percentile(Q[:, :2], 97, 0) - np.percentile(Q[:, :2], 3, 0)
        col = rgb[mm].mean(0)
        comps.append(dict(c=c, area=int(a), ext=ext, col=col))
    comps.sort(key=lambda d: -d['area'])
    return comps

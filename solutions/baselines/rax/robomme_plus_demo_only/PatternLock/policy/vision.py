"""RGB perception helpers (front camera)."""
import numpy as np
try:
    from scipy import ndimage
except Exception:  # pragma: no cover
    ndimage = None

FRONT_EXT = np.array([[0.0, 1.0, 0.0, 0.0],
                      [0.8944272, 0.0, -0.44721365, -0.08944264],
                      [-0.44721377, 0.0, -0.8944272, 0.491935]])
FRONT_K = np.array([[128.0, 0, 128.0], [0, 128.0, 128.0], [0, 0, 1]])
TOP_Z = 0.021


def project(p, ext=FRONT_EXT, K=FRONT_K):
    p = np.asarray(p, float)
    c = ext[:, :3] @ p + ext[:, 3]
    return K[0, 0] * c[0] / c[2] + K[0, 2], K[1, 1] * c[1] / c[2] + K[1, 2]


def ray_plane(u, v, z=TOP_Z, ext=FRONT_EXT, K=FRONT_K):
    R, t = ext[:, :3], ext[:, 3]
    C = -R.T @ t
    d = R.T @ np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0])
    s = (z - C[2]) / d[2]
    return C + s * d


def red_mask(img):
    img = np.asarray(img)
    r = img[..., 0].astype(int); g = img[..., 1].astype(int); b = img[..., 2].astype(int)
    return (r > 110) & (g < 75) & (b < 75) & (r - g > 70)


def disc_candidates_rgb(img, ext=FRONT_EXT, K=FRONT_K):
    """Candidate disc centres (world xy at target-top plane) from an RGB front image."""
    a = np.asarray(img).astype(int)
    mn = a.min(2); mx = a.max(2)
    white = (mn > 165) & (mx - mn < 40)
    # local contrast: discs have dark rings next to white rings
    gray = a.mean(2)
    if ndimage is None:
        return np.zeros((0, 2)), np.zeros(0)
    loc_min = ndimage.minimum_filter(gray, size=5)
    contrast = (gray - loc_min) > 35
    m = (white & contrast) | red_mask(a)
    m = ndimage.binary_closing(m, iterations=1)
    lab, n = ndimage.label(m)
    pts, w = [], []
    for k in range(1, n + 1):
        vs, us = np.nonzero(lab == k)
        if len(vs) < 2 or len(vs) > 150:
            continue
        if vs.max() - vs.min() > 14 or us.max() - us.min() > 22:
            continue
        p = ray_plane(us.mean(), vs.mean(), TOP_Z, ext, K)
        pts.append(p[:2]); w.append(len(vs))
    return np.array(pts).reshape(-1, 2), np.array(w, float)


def apply_affine(A, P):
    P = np.asarray(P, float).reshape(-1, 2)
    return np.c_[P, np.ones(len(P))] @ A


WRIST_SAMPLES = [(u, v) for v in range(140, 256, 3) for u in range(100, 256, 4)]


def stick_feature(world_pts, tcp_pos, tcp_rotvec):
    """Max tool-frame z (tool z points down at home) of points belonging to the stick."""
    from scipy.spatial.transform import Rotation as Rot
    P = np.asarray(world_pts, float).reshape(-1, 3)
    if len(P) == 0:
        return None, 0
    Rt = Rot.from_rotvec(tcp_rotvec).as_matrix()
    tool = (P - np.asarray(tcp_pos)) @ Rt
    sel = (tool[:, 2] > -0.09) & (tool[:, 2] < 0.03) & (np.abs(tool[:, 0]) < 0.04) & (np.abs(tool[:, 1]) < 0.05)
    if sel.sum() < 3:
        return None, int(sel.sum())
    z = np.sort(tool[sel, 2])
    return float(z[-2]), int(sel.sum())

"""Frame-0 perception: cabinet (middle-drawer handle), chocolate and butter features from
agentview world points. Same functions are used offline on demos and live."""
import numpy as np

CHOC_C = (-0.226, -0.324)
BUTTER_C = (0.109, -0.202)


def backproject(depth_m, K, ext):
    H, W = depth_m.shape
    v, u = np.mgrid[0:H, 0:W]
    z = depth_m.astype(np.float64)
    x = (u - K[0, 2]) / K[0, 0] * z
    y = (v - K[1, 2]) / K[1, 1] * z
    pc = np.stack([x, y, z], -1)
    Rm = ext[:, :3]; t = ext[:, 3]
    pw = (pc - t) @ Rm
    bad = ~(depth_m > 0.05) | ~np.isfinite(depth_m)
    pw[bad] = np.nan
    return pw


def _ok(P):
    return np.all(np.isfinite(P), -1)


def cab_feature(P, rgb=None, mask=None):
    """P: (...,3) world pts. Returns (p98 x, p98 y) of cabinet points, count."""
    good = _ok(P)
    Pz = np.where(good[..., None], P, 0.0)
    m = good & (Pz[..., 1] > 0.25) & (Pz[..., 2] > 0.46) & (Pz[..., 2] < 1.0) & (Pz[..., 0] > -0.2) & (Pz[..., 0] < 0.5)
    if rgb is not None:
        m &= (rgb.max(-1) < 70)
    if mask is not None:
        m &= mask
    pts = Pz[m]
    if len(pts) < 20:
        return None, int(len(pts))
    return np.array([np.percentile(pts[:, 0], 98), np.percentile(pts[:, 1], 98)]), int(len(pts))


def obj_feature(P, center, zmin, rad=0.06, mask=None):
    good = _ok(P)
    Pz = np.where(good[..., None], P, 0.0)
    d = np.hypot(Pz[..., 0] - center[0], Pz[..., 1] - center[1])
    m = good & (d < rad) & (Pz[..., 2] > zmin) & (Pz[..., 2] < 0.5)
    if mask is not None:
        m &= mask
    pts = Pz[m]
    if len(pts) < 5:
        return None, int(len(pts))
    return pts[:, :2].mean(0), int(len(pts))


def grid_mask():
    g = np.zeros((256, 256), bool)
    g[95:195:4, 165:252:4] = True
    return g


def grid_mask_obj(center_uv, half=14, step=2):
    g = np.zeros((256, 256), bool)
    u, v = center_uv
    g[max(0, v - half):v + half:step, max(0, u - half):u + half:step] = True
    return g


CHOC_UV = (88, 122)
BUTTER_UV = (99, 161)


def all_features(P, rgb=None):
    out = {}
    f, n = cab_feature(P, rgb); out['cab_color' if rgb is not None else 'cab_geom'] = f
    if rgb is not None:
        out['cab_geom'] = cab_feature(P, None)[0]
    out['choc'] = obj_feature(P, CHOC_C, 0.44)[0]
    out['butter'] = obj_feature(P, BUTTER_C, 0.437)[0]
    return out

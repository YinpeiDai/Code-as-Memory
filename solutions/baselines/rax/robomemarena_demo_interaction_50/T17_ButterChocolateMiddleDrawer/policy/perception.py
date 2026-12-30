"""Scene perception from agentview depth (world-frame point cloud)."""
import numpy as np
from robot import log

# calibrated on 50 demos (offsets: demo grasp tcp - perceived feature)
HANDLE_DX_FROM_XMAX = -0.1284
HANDLE_DY_FROM_YMIN = -0.0181
HANDLE_DZ_FROM_TOP = -0.1062
BUTTER_NOM = (0.109, -0.202)
CHOC_NOM = (-0.228, -0.324)


def cabinet(P):
    P = P.reshape(-1, 3)
    P = P[np.isfinite(P[:, 0])]
    m = (P[:, 2] > 0.69) & (P[:, 2] < 0.735) & (P[:, 1] > 0.2) & (P[:, 1] < 0.95) & (P[:, 0] > -0.3) & (P[:, 0] < 0.6)
    C = P[m]
    if len(C) < 200:
        log('cabinet: too few top points', len(C))
        return None
    ylo, yhi = np.percentile(C[:, 1], [1, 99])
    xlo, xhi = np.percentile(C[:, 0], [1, 99])
    ztop = np.median(C[:, 2])
    h = np.array([xhi + HANDLE_DX_FROM_XMAX, ylo + HANDLE_DY_FROM_YMIN, ztop + HANDLE_DZ_FROM_TOP])
    info = dict(n=len(C), ylo=ylo, yhi=yhi, xlo=xlo, xhi=xhi, ztop=ztop, handle=h)
    log('cabinet', {k: (np.round(v, 4).tolist() if hasattr(v, 'shape') else round(float(v), 4)) for k, v in info.items()})
    return info


def blob_center(P, nom, zmin, r=0.07, zmax=0.6):
    P = P.reshape(-1, 3)
    P = P[np.isfinite(P[:, 0])]
    d = np.hypot(P[:, 0] - nom[0], P[:, 1] - nom[1])
    Q = P[(d < r) & (P[:, 2] > zmin) & (P[:, 2] < zmax)]
    if len(Q) < 15:
        return None, len(Q)
    c = (np.percentile(Q[:, :2], 5, 0) + np.percentile(Q[:, :2], 95, 0)) / 2
    return c, len(Q)


def butter(P):
    c, n = blob_center(P, BUTTER_NOM, 0.438)
    if c is None:
        log('butter not found, nominal', n)
        return np.array([0.109, -0.2025, 0.433])
    g = np.array([c[0] - 0.0002, c[1] + 0.0021, 0.433])
    log('butter grasp', np.round(g, 4), n)
    return g


def chocolate(P):
    c, n = blob_center(P, CHOC_NOM, 0.449)
    if c is None:
        log('chocolate not found, nominal', n)
        return np.array([-0.228, -0.324, 0.436])
    g = np.array([c[0] - 0.0098, c[1] + 0.0046, 0.436])
    log('chocolate grasp', np.round(g, 4), n)
    return g


def drawer_opening(P, h):
    """Rough drawer-out metric from agentview depth: 0 when closed (~), ~0.156 when pulled 0.24 (demo)."""
    P = P.reshape(-1, 3)
    P = P[np.isfinite(P[:, 0])]
    m = (np.abs(P[:, 0] - h[0]) < 0.10) & (P[:, 2] > 0.56) & (P[:, 2] < 0.66) & (P[:, 1] > h[1] - 0.35) & (P[:, 1] < h[1] + 0.05)
    Q = P[m]
    if len(Q) < 30:
        return None, len(Q)
    p2 = np.percentile(Q[:, 1], 2) - h[1]
    return float(-(p2 + 0.012)), len(Q)


def object_present(P, g, zmin, r=0.035):
    """Number of elevated points near a grasp location (object still there?)."""
    P = P.reshape(-1, 3)
    P = P[np.isfinite(P[:, 0])]
    d = np.hypot(P[:, 0] - g[0], P[:, 1] - g[1])
    return int(((d < r) & (P[:, 2] > zmin) & (P[:, 2] < 0.6)).sum())

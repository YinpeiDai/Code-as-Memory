import numpy as np
from scipy import ndimage
from perception import cloud

def table_height(P):
    z = P[..., 2]
    sel = (z > 0.2) & (z < 1.2) & (np.abs(P[..., 1]) < 1.0)
    hist, edges = np.histogram(z[sel], bins=200, range=(0.2, 1.2))
    i = hist.argmax()
    zz = z[sel]; zz = zz[np.abs(zz - edges[i]) < 0.01]
    return float(np.median(zz))

def blobs(obs, cam="agentview", xr=(-0.45, 0.6), yr=(-0.75, 0.75), min_px=20, P=None):
    if P is None:
        P = cloud(obs, cam)
    tz = table_height(P)
    z = P[..., 2]
    mask = (z > tz + 0.012) & (z < tz + 0.35) & (P[..., 0] > xr[0]) & (P[..., 0] < xr[1]) & (P[..., 1] > yr[0]) & (P[..., 1] < yr[1])
    mask = ndimage.binary_opening(mask, iterations=1)
    lab, n = ndimage.label(mask)
    rgb = obs["rgb"][cam]
    out = []
    for k in range(1, n + 1):
        m = lab == k
        if m.sum() < min_px:
            continue
        pts = P[m]
        vs, us = np.nonzero(m)
        out.append(dict(mask=m, n=int(m.sum()), pts=pts, uv=(float(us.mean()), float(vs.mean())),
                        zmax=float(np.percentile(pts[:, 2], 98)), height=float(np.percentile(pts[:, 2], 98) - tz),
                        xmin=float(pts[:, 0].min()), xmax=float(pts[:, 0].max()),
                        ymin=float(pts[:, 1].min()), ymax=float(pts[:, 1].max()),
                        rgb=rgb[m].mean(0), tz=tz))
    return out, tz, P

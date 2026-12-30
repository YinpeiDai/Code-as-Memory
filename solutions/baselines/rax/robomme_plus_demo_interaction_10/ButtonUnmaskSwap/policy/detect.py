import numpy as np
from scipy import ndimage

TOP_Z = (0.058, 0.09)
WS = ((-0.42, 0.2), (-0.32, 0.32))

def container_tops(cam, depth_mm, rgb=None, min_px=12, ws=WS):
    """Return list of (xy, npix, extent) of container top faces from a depth image."""
    P = cam.backproject(depth_mm.astype(float) / 1000.0)
    z = P[..., 2]
    m = (z > TOP_Z[0]) & (z < TOP_Z[1]) & (depth_mm > 0)
    m &= (P[..., 0] > ws[0][0]) & (P[..., 0] < ws[0][1]) & (P[..., 1] > ws[1][0]) & (P[..., 1] < ws[1][1])
    if rgb is not None:
        g = rgb.astype(int)
        m &= (g.min(2) > 90) & ((g.max(2) - g.min(2)) < 50)
    lab, n = ndimage.label(m)
    out = []
    for i in range(1, n + 1):
        s = lab == i
        k = int(s.sum())
        if k < min_px:
            continue
        xy = P[s][:, :2]
        out.append((xy.mean(0), k, xy.max(0) - xy.min(0), xy))
    return out

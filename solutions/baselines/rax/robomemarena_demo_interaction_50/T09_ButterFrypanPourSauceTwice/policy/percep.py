"""Scene perception from agentview RGB-D point cloud (no learned models)."""
import numpy as np
from scipy.spatial.transform import Rotation as R

TABLE_Z_GUESS = 0.42


def cloud_from(depth_mm, K, pos, quat_wxyz):
    d = depth_mm.astype(np.float64) * 0.001
    H, W = d.shape
    vs, us = np.mgrid[0:H, 0:W]
    x = (us - K[0, 2]) / K[0, 0] * d
    y = -(vs - K[1, 2]) / K[1, 1] * d
    pc = np.stack([x, y, -d], -1).reshape(-1, 3)
    q = quat_wxyz
    rot = R.from_quat([q[1], q[2], q[3], q[0]])
    return (rot.apply(pc) + np.asarray(pos)).reshape(H, W, 3), d > 0


def table_height(P, valid):
    # central table region below the objects
    reg = P[150:230, 40:220].reshape(-1, 3)
    z = reg[:, 2]
    z = z[(z > 0.3) & (z < 0.6)]
    return float(np.median(z)) if len(z) else TABLE_Z_GUESS


def components(mask):
    from scipy import ndimage
    lab, n = ndimage.label(mask)
    return lab, n


def scene(P, valid, rgb=None):
    """Return dict with sauce, pan, drainer, butter estimates (world xyz) + diagnostics."""
    from scipy import ndimage
    tz = table_height(P, valid)
    X, Y, Z = P[..., 0], P[..., 1], P[..., 2]
    on_table = valid & (X > -0.45) & (X < 0.45) & (Y > -0.6) & (Y < 0.75)
    above = on_table & (Z > tz + 0.012) & (Z < tz + 0.4)
    out = {'table_z': tz}
    lab, n = ndimage.label(above)
    objs = []
    for i in range(1, n + 1):
        m = lab == i
        cnt = int(m.sum())
        if cnt < 8:
            continue
        pts = P[m]
        objs.append(dict(n=cnt, mean=pts.mean(0), zmax=float(np.percentile(pts[:, 2], 95)),
                         xmin=pts[:, 0].min(), xmax=pts[:, 0].max(), ymin=pts[:, 1].min(), ymax=pts[:, 1].max(),
                         pts=pts, mask=m))
    out['objs'] = objs
    # sauce bottle: tall (zmax-tz 0.05..0.15), small footprint, in y<0
    def pick(cond, key):
        c = [o for o in objs if cond(o)]
        return max(c, key=key) if c else None
    sauce = pick(lambda o: o['mean'][1] < 0.05 and o['mean'][0] < 0.02 and 0.04 < o['zmax'] - tz < 0.2, lambda o: o['n'])
    butter = pick(lambda o: o['mean'][1] < 0.05 and o['mean'][0] > 0.02 and o['zmax'] - tz < 0.06, lambda o: o['n'])
    drainer = pick(lambda o: o['mean'][1] > 0.3 and o['zmax'] - tz > 0.1, lambda o: o['n'])
    pan = pick(lambda o: 0.05 < o['mean'][1] < 0.45 and o['zmax'] - tz < 0.08, lambda o: o['n'])
    out['sauce_o'], out['butter_o'], out['drainer_o'], out['pan_o'] = sauce, butter, drainer, pan
    return out


def bottle_xy(o, bias=(0.0, 0.0)):
    """Bottle axis xy from visible points: use upper part (above mid height) points."""
    pts = o['pts']
    z = pts[:, 2]
    top = pts[z > np.percentile(z, 40)]
    xy = np.median(top[:, :2], 0)
    return xy + np.asarray(bias)

"""Perception from agentview RGB-D: sauce bottle, cookies box, microwave handle (world frame)."""
import numpy as np

def quat2mat(q):
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])

def extrinsic_from_pose(pos, quat_wxyz):
    Rwc = quat2mat(quat_wxyz) @ np.diag([1, -1, -1])
    R = Rwc.T
    t = -R @ np.asarray(pos, float)
    return np.c_[R, t]

def backproject(depth_mm, K, E):
    d = depth_mm.astype(np.float64) / 1000.0
    H, W = d.shape
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    X = (u - K[0, 2]) * d / K[0, 0]
    Y = (v - K[1, 2]) * d / K[1, 1]
    P = np.stack([X, Y, d], -1).reshape(-1, 3)
    R = E[:, :3]; t = E[:, 3]
    return ((P - t) @ R).reshape(H, W, 3)

TABLE_Z = 0.43

def detect_partial(rgb, depth_mm, K, E):
    return detect(rgb, depth_mm, K, E, partial=True)


def detect(rgb, depth_mm, K, E, partial=False):
    """Return dict with raw features + derived grasp targets. Raises ValueError when not found."""
    P = backproject(depth_mm, K, E)
    x, y, z = P[..., 0], P[..., 1], P[..., 2]
    rgbf = rgb.astype(np.float64)
    out = {}
    # table points in a working region
    region = (x > -0.35) & (x < 0.45) & (y > -0.5) & (y < 0.3)
    table = region & (np.abs(z - TABLE_Z) < 0.006)
    tz = np.median(z[table]) if table.sum() > 100 else TABLE_Z
    out['table_z'] = float(tz)
    tcol = np.median(rgbf[table], 0)
    # sauce: tall object points (z > tz+0.02) in region, below robot (z<tz+0.2)
    s = region & (z > tz + 0.02) & (z < tz + 0.2)
    # cookies: low points that differ in colour from table
    cd = np.linalg.norm(rgbf - tcol, axis=-1)
    c = region & (z > tz - 0.005) & (z < tz + 0.03) & (cd > 40)
    # split by connected components-ish: use x/y clustering around candidates
    if s.sum() < 15:
        if not partial:
            raise ValueError('sauce not found (%d pts)' % s.sum())
        sxy = np.array([9.0, 9.0])
        sp = np.zeros((1, 3))
    else:
        sp = P[s]
    if s.sum() >= 15:
        sxy = np.median(sp[:, :2], 0)
    out['sauce_pts'] = int(s.sum())
    out['sauce_vis'] = sxy.tolist()
    out['sauce_top'] = float(sp[:, 2].max())
    # remove points near sauce from cookie mask (bottle base / shadow)
    near_s = np.hypot(x - sxy[0], y - sxy[1]) < 0.06
    c = c & ~near_s
    if c.sum() < 10:
        raise ValueError('cookies not found (%d pts)' % c.sum())
    cpk = None
    try:
        from scipy import ndimage
        lab, n = ndimage.label(c)
        best = None
        for i in range(1, n + 1):
            mk = lab == i
            cnt = int(mk.sum())
            if cnt < 8:
                continue
            pts = P[mk]
            ext = np.ptp(pts[:, :2], 0)
            if ext.max() > 0.15:
                continue
            # touching region border -> likely edge artefact
            if pts[:, 0].min() < -0.33 or pts[:, 0].max() > 0.43:
                continue
            if best is None or cnt > best[0]:
                best = (cnt, pts)
        if best is not None:
            cpk = best[1]
    except ImportError:
        pass
    if cpk is None:
        cp = P[c]
        cp = cp[(cp[:, 0] > -0.3) & (cp[:, 0] < 0.42)]
        cxy = np.median(cp[:, :2], 0)
        for _ in range(3):
            keep = np.hypot(cp[:, 0] - cxy[0], cp[:, 1] - cxy[1]) < 0.06
            cxy = np.median(cp[keep, :2], 0)
        cpk = cp[np.hypot(cp[:, 0] - cxy[0], cp[:, 1] - cxy[1]) < 0.06]
    if len(cpk) < 8:
        raise ValueError('cookies blob too small')
    out['cookies_pts'] = int(len(cpk))
    out['cookies_vis'] = [float((cpk[:, 0].min() + cpk[:, 0].max()) / 2), float((cpk[:, 1].min() + cpk[:, 1].max()) / 2)]
    out['cookies_med'] = np.median(cpk[:, :2], 0).tolist()
    out['cookies_bbox'] = [float(cpk[:, 0].min()), float(cpk[:, 0].max()), float(cpk[:, 1].min()), float(cpk[:, 1].max())]
    # microwave: points above table at y>0.3
    mwm = (z > tz + 0.015) & (y > 0.3) & (y < 0.8) & (x > -0.5) & (x < 0.5)
    if mwm.sum() < 200:
        raise ValueError('microwave not found')
    mp = P[mwm]
    out['mw_xmin'] = float(np.percentile(mp[:, 0], 1)); out['mw_xmax'] = float(np.percentile(mp[:, 0], 99))
    out['mw_ymin'] = float(np.percentile(mp[:, 1], 1)); out['mw_top'] = float(np.percentile(mp[:, 2], 99))
    return out

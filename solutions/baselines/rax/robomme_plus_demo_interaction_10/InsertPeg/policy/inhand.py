import numpy as np
from cam import backproject, cam_model
from rot import aa2R
def peg_in_hand(m, wdepth, log=print):
    """Measure the grasped peg axis in the tool frame from the wrist depth.
    Returns dict(y, z, yaw, n) : axis passes through tool (x, y, z) with direction (cos yaw, sin yaw, 0)."""
    K, R, t = cam_model(m, 'wrist')
    s = np.array(m['state'], float); Rt = aa2R(s[3:6]); p = s[:3]
    pw = backproject(wdepth, K, R, t, off=0.0)
    H, W = wdepth.shape
    q = (pw - p) @ Rt          # tool-frame coordinates
    ok = np.isfinite(q[..., 0]) & (wdepth > 0)
    v = np.arange(H)[:, None] * np.ones((1, W))
    sel = ok & (np.abs(q[..., 1]) < 0.02) & (q[..., 2] > -0.025) & (q[..., 2] < 0.0) & (q[..., 0] > 0.005) & (q[..., 0] < 0.09)
    if sel.sum() < 40:
        log('inhand: few px', int(sel.sum())); return None
    zt = np.percentile(q[..., 2][sel], 10)
    top = sel & (np.abs(q[..., 2] - zt) < 0.003)
    Q = q[top]
    # line fit y = a + b x
    A = np.stack([np.ones(len(Q)), Q[:, 0]], 1)
    # top face: lateral extent at each x -> centre ; use percentile edges in bins
    xs = Q[:, 0]; bins = np.linspace(np.percentile(xs, 3), np.percentile(xs, 97), 7)
    cx, cy = [], []
    for a, b in zip(bins[:-1], bins[1:]):
        mm = (xs >= a) & (xs < b)
        if mm.sum() < 8: continue
        y0, y1 = np.percentile(Q[mm, 1], [3, 97]); cx.append((a + b) / 2); cy.append((y0 + y1) / 2)
    if len(cx) < 2:
        log('inhand: no bins'); return None
    bb, aa = np.polyfit(cx, cy, 1)
    w = np.percentile(Q[:, 1], 97) - np.percentile(Q[:, 1], 3)
    res = dict(y=float(aa), z=float(zt + 0.01), yaw=float(np.arctan(bb)), n=int(top.sum()), width=float(w),
               ztop=float(zt), xr=(float(np.percentile(xs, 3)), float(np.percentile(xs, 97))))
    log('inhand', {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()})
    return res

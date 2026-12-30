import numpy as np, cv2
from cam import backproject, cam_model, quat2R
from rot import aa2R, R2aa
CAM_OFF = np.array([0.0465, -0.02, -0.0674])   # wrist cam position in tool frame
UP = np.array([0., 0., 1.])

def front_scene(m, depth_m):
    """box from front depth using live calibration"""
    import perception as P
    K, R, t = cam_model(m, 'front')
    pw = backproject(depth_m, K, R, t, off=0.0)
    box, pegs = P.parse_scene(pw)
    return box, pegs, pw

def inspect_pose(box, s, theta=np.deg2rad(40), D=0.18, zc=0.04, flip=False):
    """tool pose (p, aa) placing the wrist camera at distance D from the face centre, looking at it
    with downward tilt theta."""
    L3 = np.array([box['L'][0], box['L'][1], 0.])
    h = -s * L3
    F = np.array([box['c'][0], box['c'][1], zc]) + s * L3 * box['wh'][0] / 2
    d = h * np.cos(theta) - UP * np.sin(theta)
    e = h * np.sin(theta) + UP * np.cos(theta)
    x = -e if flip else e
    z = d; y = np.cross(z, x)
    R = np.stack([x, y, z], 1)
    cam = F - d * D
    p = cam - R @ CAM_OFF
    return p, R2aa(R), F

def find_hole(m, wdepth_m, box, s, log=print):
    """Locate the hole aperture in the insertion face from a wrist depth image.
    Returns dict(perp, z, along_face, n, width_perp, width_z, center_xy) or None."""
    K, R, t = cam_model(m, 'wrist')
    pw = backproject(wdepth_m, K, R, t, off=0.0)
    c = np.array(box['c']); L = np.array(box['L']); Pp = np.array([-L[1], L[0]])
    dxy = pw[..., :2] - c
    al = s * (dxy @ L); pe = dxy @ Pp; zz = pw[..., 2]
    fin = np.isfinite(al)
    # face pixels: near the expected face plane, inside the face rect
    half = box['wh'][0] / 2; hw = box['wh'][1] / 2
    face = fin & (np.abs(al - half) < 0.012) & (np.abs(pe) < hw - 0.003) & (zz > 0.004) & (zz < box['ztop'] - 0.004)
    if face.sum() < 50:
        log('find_hole: few face px', int(face.sum())); return None
    a_face = float(np.median(al[face]))
    # ray-plane intersection for all pixels
    H, W = wdepth_m.shape
    v, u = np.mgrid[0:H, 0:W].astype(float)
    rc = np.stack([(u - K[0, 2]) / K[0, 0], -(v - K[1, 2]) / K[1, 1], -np.ones_like(u)], -1)
    rw = rc @ R.T
    L3 = np.array([L[0], L[1], 0.]); n = s * L3
    o = t - np.array([c[0], c[1], 0.])
    # plane: n . X = a_face  (X relative to box centre at z=0)
    den = rw @ n
    lam = (a_face - o @ n) / np.where(np.abs(den) > 1e-6, den, np.nan)
    X = o + lam[..., None] * rw
    ipe = X[..., :2] @ Pp; iz = X[..., 2]
    inrect = (np.abs(ipe) < hw - 0.002) & (iz > 0.003) & (iz < box['ztop'] - 0.003) & (lam > 0)
    deeper = fin & (al < a_face - 0.002)
    hole = inrect & deeper & (wdepth_m > 0)
    nh = int(hole.sum())
    if nh < 15:
        log('find_hole: few hole px', nh, 'face', int(face.sum())); return None
    nc, lab, st, _ = cv2.connectedComponentsWithStats(hole.astype(np.uint8), connectivity=8)
    k = 1 + int(np.argmax(st[1:, 4])); hm = lab == k
    P1 = ipe[hm]; Z1 = iz[hm]
    p0, p1 = np.percentile(P1, [1, 99]); z0, z1 = np.percentile(Z1, [1, 99])
    # interior (3-D) points: floor and side walls of the hole channel
    im_ = hm & (al < a_face - 0.004)
    perp, z = (p0 + p1) / 2, (z0 + z1) / 2
    floor = wl = wr = None
    if im_.sum() >= 20:
        zi = zz[im_]; pi = pe[im_]
        zlo = np.percentile(zi, 2); fl = zi < zlo + 0.002
        if fl.sum() >= 8:
            floor = float(np.median(zi[fl]))
        wl, wr = [float(v) for v in np.percentile(pi, [2, 98])]
    zc_opts = [z]
    if floor is not None and 0.016 < z1 - floor < 0.032:
        zc_opts = [(floor + z1) / 2]
    pc_opts = [perp]
    if wl is not None and 0.016 < wr - wl < 0.032 and abs((wl + wr) / 2 - perp) < 0.003:
        pc_opts = [perp, (wl + wr) / 2]
    res = dict(perp=float(np.mean(pc_opts)), z=float(np.mean(zc_opts)), along_face=a_face, n=int(hm.sum()),
               width_perp=float(p1 - p0), width_z=float(z1 - (floor if floor is not None else z0)),
               top=float(z1), floor=floor, wall_l=wl, wall_r=wr, ap_perp=float(perp), ap_z=float(z),
               mask=hm, face=face)
    log('hole', {k2: (round(v2, 4) if isinstance(v2, float) else v2) for k2, v2 in res.items() if k2 not in ('mask', 'face')})
    return res

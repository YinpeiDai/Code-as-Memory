import numpy as np
from scipy.spatial.transform import Rotation as R

def backproject(meta, cam, depth_img, us, vs):
    """us, vs arrays of pixel coords; depth_img uint16 mm. returns Nx3 world points."""
    K = np.array(meta['camera_intrinsics'][cam]['matrix'])
    pose = meta['camera_poses'][cam]
    p = np.array(pose['position_m']); q = pose['quaternion_wxyz']
    Rc = R.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
    us = np.asarray(us, float); vs = np.asarray(vs, float)
    d = depth_img[np.clip(np.round(vs).astype(int),0,255), np.clip(np.round(us).astype(int),0,255)].astype(float) * 0.001
    x = (us - K[0, 2]) / K[0, 0]
    y = (vs - K[1, 2]) / K[1, 1]
    # OpenGL: camera looks along -z, y up, image v goes down
    pc = np.stack([x * d, -y * d, -d], -1)
    return pc @ Rc.T + p

def project(meta, cam, pts):
    K = np.array(meta['camera_intrinsics'][cam]['matrix'])
    pose = meta['camera_poses'][cam]
    p = np.array(pose['position_m']); q = pose['quaternion_wxyz']
    Rc = R.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
    pc = (np.asarray(pts) - p) @ Rc
    d = -pc[..., 2]
    u = K[0, 0] * pc[..., 0] / d + K[0, 2]
    v = -K[1, 1] * pc[..., 1] / d + K[1, 2]
    return u, v, d

import cv2

def cloud(meta, imgs, cam):
    d = imgs[cam + '_depth']
    vs, us = np.mgrid[0:256, 0:256]
    P = backproject(meta, cam, d, us.ravel(), vs.ravel()).reshape(256, 256, 3)
    valid = (d > 0)
    if cam == 'wrist':
        valid &= d > 100  # exclude gripper fingers (< 10 cm from camera)
    return P, valid, imgs[cam + '_rgb'].astype(int)

def table_height(P, valid, prior=0.431):
    z = P[..., 2][valid]
    z = z[(z > prior - 0.05) & (z < prior + 0.05)]
    if len(z) < 50:
        return prior
    hist, edges = np.histogram(z, bins=np.arange(prior - 0.05, prior + 0.0505, 0.002))
    k = np.argmax(hist)
    zz = z[(z >= edges[k] - 0.003) & (z <= edges[k + 1] + 0.003)]
    return float(np.median(zz))

def components(mask, min_px=5):
    n, lab, st, cen = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    return [(lab == i, st[i]) for i in range(1, n) if st[i, 4] >= min_px]

def scene_objects(meta, imgs):
    """Agentview overview: returns dict with butter/milk/pan candidate lists."""
    P, valid, rgb = cloud(meta, imgs, 'agentview')
    tz = table_height(P, valid & (np.abs(P[..., 1]) < 0.5) & (P[..., 0] > -0.25) & (P[..., 0] < 0.4))
    h = P[..., 2] - tz
    m = valid & (h > 0.006) & (h < 0.2) & (P[..., 0] > -0.35) & (P[..., 0] < 0.45) & (np.abs(P[..., 1]) < 0.6)
    objs = []
    for sel, st in components(m, 5):
        q = P[sel]; c = rgb[sel]
        objs.append(dict(xy=np.median(q[:, :2], 0), hmax=float(np.percentile(h[sel], 95)), npx=int(st[4]),
                         gray=float(c.mean()), rgb=c.mean(0), bbox=st[:4].tolist(),
                         redness=float((c[:, 0] - c[:, 2]).mean())))
    return tz, objs

def classify(objs):
    butter = [o for o in objs if 0.004 < o['hmax'] < 0.035 and o['npx'] < 200 and o['redness'] > 10]
    milk = [o for o in objs if 0.06 < o['hmax'] < 0.2 and o['npx'] < 600]
    pan = [o for o in objs if o['gray'] < 65 and o['npx'] > 100]
    butter.sort(key=lambda o: -o['npx']); milk.sort(key=lambda o: -o['npx']); pan.sort(key=lambda o: -o['npx'])
    return butter, milk, pan

def nearest_component(P, mask, xy, maxd=0.1, min_px=8):
    best = None
    for sel, st in components(mask, min_px):
        c = np.median(P[sel][:, :2], 0)
        dd = np.linalg.norm(c - xy)
        if dd < maxd and (best is None or dd < best[0]):
            best = (dd, sel)
    return None if best is None else best[1]

def rect_xy(pts):
    """minAreaRect on xy points in metres -> center, (w,h), angle(rad) of the long side."""
    s = 1000.0
    rect = cv2.minAreaRect((pts[:, :2] * s).astype(np.float32))
    (cx, cy), (w, hh), ang = rect
    ang = np.deg2rad(ang)
    if w < hh:
        long_ang = ang + np.pi / 2; L, W = hh, w
    else:
        long_ang = ang; L, W = w, hh
    return np.array([cx, cy]) / s, (L / s, W / s), long_ang

def wrap_half(a):
    """wrap angle to [-pi/2, pi/2)"""
    return (a + np.pi / 2) % np.pi - np.pi / 2

def wrap_quarter(a):
    return (a + np.pi / 4) % (np.pi / 2) - np.pi / 4

def refine_butter(meta, imgs, xy):
    P, valid, rgb = cloud(meta, imgs, 'wrist')
    tz = table_height(P, valid)
    h = P[..., 2] - tz
    m = valid & (h > 0.005) & (h < 0.04)
    sel = nearest_component(P, m, xy, 0.08)
    if sel is None:
        return None
    q = P[sel]
    top = q[h[sel] > np.percentile(h[sel], 90) - 0.006]
    c, (L, W), ang = rect_xy(top)
    return dict(xy=c, L=L, W=W, long_ang=float(ang), top_z=float(np.percentile(q[:, 2], 90)), tz=tz, npx=int(sel.sum()))

def refine_milk(meta, imgs, xy):
    P, valid, rgb = cloud(meta, imgs, 'wrist')
    tz = table_height(P, valid)
    h = P[..., 2] - tz
    m = valid & (h > 0.05) & (h < 0.25)
    sel = nearest_component(P, m, xy, 0.1)
    if sel is None:
        return None
    q = P[sel]
    c, (L, W), ang = rect_xy(q)
    return dict(xy=c, L=L, W=W, ang=float(ang), top_z=float(np.percentile(q[:, 2], 97)), tz=tz, npx=int(sel.sum()))

def fit_circle(q):
    A = np.c_[2 * q[:, 0], 2 * q[:, 1], np.ones(len(q))]
    b = (q[:, :2] ** 2).sum(1)
    c = np.linalg.lstsq(A, b, rcond=None)[0]
    r = np.sqrt(max(c[2] + c[0] ** 2 + c[1] ** 2, 1e-9))
    return c[:2], r

def refine_pan(meta, imgs, xy, cam='wrist', rng=None):
    P, valid, rgb = cloud(meta, imgs, cam)
    tz = table_height(P, valid)
    h = P[..., 2] - tz
    gray = rgb.mean(-1)
    m = valid & (gray < 75) & (h > 0.012) & (h < 0.08) & (np.linalg.norm(P[..., :2] - xy, axis=-1) < 0.2)
    q = P[m]
    if len(q) < 30:
        return None
    rng = rng or np.random.default_rng(0)
    best = None
    for _ in range(300):
        idx = rng.choice(len(q), 3, replace=False)
        try:
            c, r = fit_circle(q[idx])
        except Exception:
            continue
        if not (0.05 < r < 0.13):
            continue
        res = np.abs(np.linalg.norm(q[:, :2] - c, axis=1) - r)
        inl = (res < 0.008).sum()
        if best is None or inl > best[0]:
            best = (inl, c, r)
    if best is None:
        return None
    inl, c, r = best
    res = np.abs(np.linalg.norm(q[:, :2] - c, axis=1) - r)
    c, r = fit_circle(q[res < 0.008])
    return dict(xy=c, r=float(r), inliers=int(inl), n=len(q), tz=tz)

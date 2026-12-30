"""Disc detection (front RGB + z-depth) and demo->exec path mapping."""
import numpy as np
from PIL import Image
from scipy import ndimage

# front camera world->cam (OpenCV axes) and centre; verified against demo stops
RWC = np.array([[0, 1, 0], [.894427, 0, -.447214], [-.447214, 0, -.894427]])
CAM = np.array([0.3, 0.0, 0.4])


def quat_to_rwc(q_wxyz):
    """OpenGL camera quaternion (cam->world) -> world->cam rotation in OpenCV axes."""
    w, x, y, z = q_wxyz
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    R_cv = R @ np.diag([1, -1, -1])  # cam(OpenCV)->world
    return R_cv.T


def backproject(us, vs, deps, rwc=RWC, cam=CAM, f=128.0, c=128.0):
    d = np.stack([(us - c) / f, (vs - c) / f, np.ones_like(us)], 1) @ rwc  # rows: R^T x
    return cam[None] + d * deps[:, None]


def detect_discs(rgb_path, depth_path, rwc=RWC, cam=CAM):
    A = np.array(Image.open(rgb_path).convert("RGB")).astype(float)
    D = np.array(Image.open(depth_path)).astype(float) / 1000.0
    mx, mn = A.max(2), A.min(2)
    sat = (mx - mn) / np.maximum(mx, 1) * 255
    vs, us = np.mgrid[0:256, 0:256]
    P = backproject(us.ravel() + 0.5, vs.ravel() + 0.5, D.ravel(), rwc, cam).reshape(256, 256, 3)
    low = (P[..., 2] > -0.01) & (P[..., 2] < 0.03) & (D > 0)
    res = []
    for satmax, vmin in [(40, 120), (30, 140), (55, 110)]:
        m = (sat < satmax) & (mx > vmin) & low
        lab, n = ndimage.label(m)
        out = []
        for i in range(1, n + 1):
            sel = lab == i
            k = sel.sum()
            if k < 8 or k > 400:
                continue
            p = np.median(P[sel], 0)
            ext = P[sel][:, :2].max(0) - P[sel][:, :2].min(0)
            if ext.max() > 0.06:
                continue
            out.append(p)
        res.append(out)
        if len(out) == 5:
            return np.array(out), res
    return None, res


def order_line(P):
    """Sort points along the principal axis, axis oriented toward +y."""
    c = P[:, :2].mean(0)
    X = P[:, :2] - c
    _, _, vt = np.linalg.svd(X)
    e = vt[0]
    if e[1] < 0:
        e = -e
    s = X @ e
    o = np.argsort(s)
    return P[o, :2], c, e


def line_frame(Q):
    """Q ordered (5,2). Return centroid, unit dir e, normal n, disc coords s_k."""
    c = Q.mean(0)
    _, _, vt = np.linalg.svd(Q - c)
    e = vt[0]
    if np.dot(e, Q[-1] - Q[0]) < 0:
        e = -e
    n = np.array([-e[1], e[0]])
    return c, e, n, (Q - c) @ e


def make_mapper(Qd, Qe, perp_scale=False):
    cd, ed, nd, sd = line_frame(Qd)
    ce, ee, ne, se = line_frame(Qe)
    ratio = np.mean(np.diff(se)) / np.mean(np.diff(sd))

    def interp(s):
        # piecewise-linear with linear extrapolation
        if s <= sd[0]:
            return se[0] + (s - sd[0]) * (se[1] - se[0]) / (sd[1] - sd[0])
        if s >= sd[-1]:
            return se[-1] + (s - sd[-1]) * (se[-1] - se[-2]) / (sd[-1] - sd[-2])
        return float(np.interp(s, sd, se))

    def f(xy):
        s = (xy - cd) @ ed
        t = (xy - cd) @ nd
        return ce + interp(s) * ee + t * (ratio if perp_scale else 1.0) * ne

    info = dict(ratio=float(ratio), rot_deg=float(np.degrees(np.arctan2(ee[1], ee[0]) - np.arctan2(ed[1], ed[0]))),
                shift=(ce - cd).tolist())
    return f, info


def map_path(S, f, z_hi=None, z_lo=None):
    """Map demo xyz path; blend mapping in during the descent."""
    S = np.asarray(S, float)
    z_hi = S[0, 2] if z_hi is None else z_hi
    z_lo = S[:, 2].min() if z_lo is None else z_lo
    out = S.copy()
    for i, p in enumerate(S):
        w = 1.0 if z_hi - z_lo < 1e-3 else float(np.clip((z_hi - p[2]) / (z_hi - z_lo), 0, 1))
        q = f(p[:2])
        out[i, :2] = (1 - w) * p[:2] + w * q
    return out


def stick_low_offset(rgb_path, depth_path, cam_pos, cam_quat, tcp):
    """Lowest grey stick point near the tcp (wrist camera), as z - tcp_z."""
    A = np.array(Image.open(rgb_path).convert("RGB")).astype(float)
    D = np.array(Image.open(depth_path)).astype(float) / 1000.0
    rwc = quat_to_rwc(cam_quat)
    cam = np.asarray(cam_pos, float)
    tcp = np.asarray(tcp, float)
    vs, us = np.mgrid[0:256, 0:256]
    P = backproject(us.ravel() + 0.5, vs.ravel() + 0.5, D.ravel(), rwc, cam)
    a = A.reshape(-1, 3)
    mx, mn = a.max(1), a.min(1)
    grey = (mx - mn < 14) & (mx > 90) & (mx < 200) & (D.ravel() > 0)
    d = P - tcp[None]
    box = (np.abs(d[:, 0]) < 0.06) & (np.abs(d[:, 1]) < 0.06) & (d[:, 2] > -0.04) & (d[:, 2] < 0.105)
    sel = grey & box
    if sel.sum() < 30:
        return None, int(sel.sum())
    z = np.sort(d[sel, 2])
    return float(np.percentile(z, 1)), int(sel.sum())


def red_near(rgb_path, depth_path, cam_pos, cam_quat, xy, r=0.03):
    """Count red (touched-disc) pixels whose world point lies within r of xy at disc height."""
    A = np.array(Image.open(rgb_path).convert("RGB")).astype(int)
    D = np.array(Image.open(depth_path)).astype(float) / 1000.0
    msk = (A[..., 0] > 150) & (A[..., 1] < 80) & (A[..., 2] < 80) & (D > 0)
    if msk.sum() == 0:
        return 0
    vs, us = np.nonzero(msk)
    P = backproject(us + 0.5, vs + 0.5, D[vs, us], quat_to_rwc(cam_quat), np.asarray(cam_pos, float))
    ok = (np.linalg.norm(P[:, :2] - np.asarray(xy)[None], axis=1) < r) & (P[:, 2] > -0.005) & (P[:, 2] < 0.04)
    return int(ok.sum())

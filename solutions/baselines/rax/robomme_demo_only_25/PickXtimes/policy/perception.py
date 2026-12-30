"""Colour segmentation and plane back-projection for PickXtimes (RGB only, known calibration)."""
import numpy as np

K = np.array([[128., 0, 128], [0, 128., 128], [0, 0, 1]])
KINV = np.linalg.inv(K)
# Front camera world->camera extrinsic (fixed in all demos).
FRONT_E = np.array([[0, 1, 0, 0],
                    [0.8944271802902222, 0, -0.44721364974975586, -0.08944264054298401],
                    [-0.4472137689590454, 0, -0.8944271802902222, 0.49193501472473145]])
# Wrist camera pose in the TCP frame (camera->tcp), constant in all demos.
WRIST_R_TCP = np.array([[0., -1, 0], [1, 0, 0], [0, 0, 1]])
WRIST_P_TCP = np.array([0.0465, -0.02, -0.0674])
CUBE = 0.04
HUES = {'red': 0., 'green': 120., 'blue': 240.}


def hsv(img):
    P = img.astype(float) / 255
    mx = P.max(-1); mn = P.min(-1); d = mx - mn + 1e-9
    r, g, b = P[..., 0], P[..., 1], P[..., 2]
    h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60
    s = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-9), 0)
    return h, s, mx


def cube_mask(img, color, hsv_=None):
    h, s, v = hsv_ if hsv_ is not None else hsv(img)
    hc = HUES[color]
    dh = np.minimum(abs(h - hc), 360 - abs(h - hc))
    return (s > 0.8) & (dh < 12) & (v > 0.15), v


def purple_mask(img, hsv_=None):
    h, s, v = hsv_ if hsv_ is not None else hsv(img)
    return (h > 255) & (h < 320) & (s > 0.3) & (v > 0.35)


def rot_to_euler_like(R):
    return np.arctan2(R[1, 0], R[0, 0])


def wrist_extrinsic(tcp_pos, tcp_R):
    """World->camera extrinsic [R|t] for the wrist camera given TCP pose."""
    Rcw = tcp_R @ WRIST_R_TCP
    Cw = tcp_pos + tcp_R @ WRIST_P_TCP
    Rwc = Rcw.T
    return np.concatenate([Rwc, (-Rwc @ Cw)[:, None]], 1)


def backproject_plane(uu, vv, E, z):
    """Pixel coords (arrays) -> world points on plane Z=z."""
    rays_c = (KINV @ np.stack([uu + 0.5, vv + 0.5, np.ones_like(uu, dtype=float)], 0))
    Rwc = E[:, :3]; t = E[:, 3]
    C = -Rwc.T @ t
    rays_w = Rwc.T @ rays_c  # 3xN
    lam = (z - C[2]) / np.where(abs(rays_w[2]) < 1e-9, 1e-9, rays_w[2])
    P = C[:, None] + rays_w * lam
    return P.T, lam


def project(P, E):
    P = np.atleast_2d(P)
    c = (E[:, :3] @ P.T).T + E[:, 3]
    uv = (K @ c.T).T
    return uv[:, :2] / uv[:, 2:3], c[:, 2]


def components(mask, min_px=3):
    """4-connected components; returns list of (vv, uu) arrays, largest first."""
    try:
        from scipy import ndimage
        lab, n = ndimage.label(mask)
        out = []
        for i in range(1, n + 1):
            vv, uu = np.nonzero(lab == i)
            if len(vv) >= min_px:
                out.append((vv, uu))
    except Exception:
        out = _cc_py(mask, min_px)
    out.sort(key=lambda c: -len(c[0]))
    return out


def _cc_py(mask, min_px):
    H, W = mask.shape
    seen = np.zeros_like(mask, bool)
    out = []
    for v0, u0 in zip(*np.nonzero(mask)):
        if seen[v0, u0]:
            continue
        stack = [(v0, u0)]; seen[v0, u0] = True; vs = []; us = []
        while stack:
            v, u = stack.pop(); vs.append(v); us.append(u)
            for dv, du in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                a, b = v + dv, u + du
                if 0 <= a < H and 0 <= b < W and mask[a, b] and not seen[a, b]:
                    seen[a, b] = True; stack.append((a, b))
        if len(vs) >= min_px:
            out.append((np.array(vs), np.array(us)))
    return out


def square_yaw(xy):
    """Yaw in [-pi/4, pi/4) of the square best fitting the 2-D points (min bounding-box area)."""
    if len(xy) < 6:
        return None
    c = xy - xy.mean(0)
    best = None
    for a in np.deg2rad(np.arange(-45, 45, 1.0)):
        ca, sa = np.cos(a), np.sin(a)
        x = c[:, 0] * ca + c[:, 1] * sa
        y = -c[:, 0] * sa + c[:, 1] * ca
        area = (x.max() - x.min()) * (y.max() - y.min())
        if best is None or area < best[0]:
            best = (area, a)
    return float(best[1])


def locate_cube(img, color, E, hint=None, max_dist=None):
    """Return dict(xy, yaw, n_top, n_all) for the cube of `color` or None.
    Uses top-face pixels (brightest shade) projected to plane z=CUBE."""
    m, v = cube_mask(img, color)
    comps = components(m, 4)
    if not comps:
        return None
    cands = []
    for vv, uu in comps:
        vmax = v[vv, uu].max()
        top = v[vv, uu] > vmax - 0.12
        P, _ = backproject_plane(uu[top].astype(float), vv[top].astype(float), E, CUBE)
        xy = P[:, :2].mean(0)
        cands.append(dict(xy=xy, yaw=square_yaw(P[:, :2]), n_top=int(top.sum()), n_all=len(vv),
                          uv=(float(uu.mean()), float(vv.mean())),
                          uv_top=(float(uu[top].mean()), float(vv[top].mean()))))
    if hint is not None:
        cands.sort(key=lambda c: np.linalg.norm(c['xy'] - hint))
        if max_dist is not None and np.linalg.norm(cands[0]['xy'] - hint) > max_dist:
            return None
    return cands[0]


def locate_target(img, E, hsv_=None):
    m = purple_mask(img, hsv_)
    comps = components(m, 6)
    if not comps:
        return None
    vv, uu = comps[0]
    # merge components close to the largest (rings may split)
    cu, cv = uu.mean(), vv.mean()
    allv, allu = [vv], [uu]
    for v2, u2 in comps[1:]:
        if abs(u2.mean() - cu) < 25 and abs(v2.mean() - cv) < 25:
            allv.append(v2); allu.append(u2)
    vv = np.concatenate(allv); uu = np.concatenate(allu)
    P, _ = backproject_plane(uu.astype(float), vv.astype(float), E, 0.003)
    return dict(xy=P[:, :2].mean(0), n=len(vv), uv=(float(uu.mean()), float(vv.mean())))


def locate_button(img, E, z=0.014, hsv_=None):
    """Button: white square base (low sat, bright) with a gray cap inside; not touching the
    image border (gripper) and not adjacent to purple (target rings)."""
    h, s, v = hsv_ if hsv_ is not None else hsv(img)
    m = (s < 0.12) & (v > 0.82)
    pm = purple_mask(img, (h, s, v))
    try:
        from scipy import ndimage
        near_p = ndimage.binary_dilation(pm, iterations=3)
    except Exception:
        near_p = pm.copy()
        for dv in range(-3, 4):
            for du in range(-3, 4):
                near_p |= np.roll(np.roll(pm, dv, 0), du, 1)
    H, W = m.shape
    best = None
    for vv, uu in components(m, 8):
        n = len(vv)
        u0, v0, u1, v1 = uu.min(), vv.min(), uu.max() + 1, vv.max() + 1
        if u0 == 0 or v0 == 0 or u1 == W or v1 == H:
            continue
        if near_p[vv, uu].mean() > 0.05:
            continue
        fill = n / float((u1 - u0) * (v1 - v0))
        if fill < 0.4 or n > 6000:
            continue
        gray = (s[v0:v1, u0:u1] < 0.15) & (v[v0:v1, u0:u1] > 0.4) & (v[v0:v1, u0:u1] <= 0.82)
        sv, su = np.nonzero(((s[v0:v1, u0:u1] < 0.15) & (v[v0:v1, u0:u1] > 0.4)))
        P, _ = backproject_plane((su + u0).astype(float), (sv + v0).astype(float), E, z)
        cand = dict(xy=P[:, :2].mean(0), n=n, fill=fill, gray=int(gray.sum()),
                    uv=(float(uu.mean()), float(vv.mean())), bbox=(int(u0), int(v0), int(u1), int(v1)))
        score = n + 3 * gray.sum()
        if gray.sum() >= 2 and (best is None or score > best['score']):
            cand['score'] = score
            best = cand
    return best

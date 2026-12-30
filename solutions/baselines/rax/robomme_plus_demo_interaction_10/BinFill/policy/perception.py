"""Front-camera perception for BinFill: colour cubes, bin, button.

The front camera is fixed (identical calibration in all 25 demonstrations), so
pixels are back-projected to horizontal planes with the known intrinsics/extrinsics.
"""
import numpy as np

try:
    from scipy import ndimage as _ndi
except Exception:  # pragma: no cover
    _ndi = None

FRONT_K = np.array([[128.0, 0, 128.0], [0, 128.0, 128.0], [0, 0, 1]])
FRONT_E = np.array([[0.0, 1.0, 0.0, 0.0],
                    [0.894427, 0.0, -0.447214, -0.0894427],
                    [-0.447214, 0.0, -0.894427, 0.491935]])
CUBE_TOP = 0.04
CUBE_HALF = 0.02


def set_front_calibration(K=None, E=None):
    global FRONT_K, FRONT_E
    if K is not None:
        FRONT_K = np.asarray(K, float).reshape(3, 3)
    if E is not None:
        E = np.asarray(E, float)
        FRONT_E = E.reshape(-1, 4)[:3]


def cam_center():
    R, t = FRONT_E[:, :3], FRONT_E[:, 3]
    return -R.T @ t


def project(p):
    p = np.asarray(p, float)
    pc = FRONT_E[:, :3] @ p + FRONT_E[:, 3]
    uv = FRONT_K @ pc
    return uv[:2] / uv[2]


def depth_points(depth_m, ys, xs):
    """World points for pixels (row ys, col xs) of a front z-depth image in metres."""
    d = depth_m[ys, xs]
    u = xs + 0.5; v = ys + 0.5
    Kinv = np.linalg.inv(FRONT_K)
    rays_c = Kinv @ np.vstack([u, v, np.ones_like(u)])
    pc = rays_c * d[None, :]
    R, t = FRONT_E[:, :3], FRONT_E[:, 3]
    return (R.T @ (pc - t[:, None])).T


def blob_top_z(depth_m, ys, xs, default=0.04):
    """Median world z of the blob pixels from depth (None-safe)."""
    if depth_m is None:
        return default
    try:
        d = depth_m[ys, xs]
        ok = d > 0.05
        if ok.sum() < 3:
            return default
        Pw = depth_points(depth_m, ys[ok], xs[ok])
        z = float(np.median(Pw[:, 2]))
        if not (0.02 < z < 0.16):
            return default
        return z
    except Exception:
        return default


def backproject_plane(u, v, z):
    """Pixel(s) -> world points on plane Z=z. u,v arrays (pixel centres = index+0.5)."""
    u = np.asarray(u, float); v = np.asarray(v, float)
    Kinv = np.linalg.inv(FRONT_K)
    rays_c = Kinv @ np.vstack([u, v, np.ones_like(u)])
    R = FRONT_E[:, :3]
    rays_w = R.T @ rays_c
    C = cam_center()
    s = (z - C[2]) / rays_w[2]
    return (C[:, None] + rays_w * s).T


def label(mask):
    if _ndi is not None:
        lab, n = _ndi.label(mask)
        return lab, n
    # fallback BFS
    H, W = mask.shape
    lab = np.zeros((H, W), int); n = 0
    for y in range(H):
        for x in range(W):
            if mask[y, x] and not lab[y, x]:
                n += 1; stack = [(y, x)]; lab[y, x] = n
                while stack:
                    cy, cx = stack.pop()
                    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        yy, xx = cy + dy, cx + dx
                        if 0 <= yy < H and 0 <= xx < W and mask[yy, xx] and not lab[yy, xx]:
                            lab[yy, xx] = n; stack.append((yy, xx))
    return lab, n


def color_masks(img):
    im = img.astype(np.int32)
    R, G, B = im[..., 0], im[..., 1], im[..., 2]
    m = {}
    m['red'] = (R > 70) & (G * 3 < R) & (B * 3 < R)
    m['green'] = (G > 70) & (R * 3 < G) & (B * 3 < G)
    m['blue'] = (B > 70) & (R * 3 < B) & (G * 3 < B)
    return m


def _blob_info(ys, xs, color):
    us = xs + 0.5; vs = ys + 0.5
    P = backproject_plane(us, vs, CUBE_TOP)
    # The top face projects exactly; side faces fall beyond it (away from camera).
    # Use the pixels closest to the camera in x (top face front edge first) ...
    return dict(color=color, n=len(xs), u=float(us.mean()), v=float(vs.mean()),
                umin=float(xs.min()), umax=float(xs.max() + 1), vmin=float(ys.min()), vmax=float(ys.max() + 1),
                pts=P)


def detect_cubes(img, min_px=6):
    out = []
    for color, mask in color_masks(img).items():
        lab, n = label(mask)
        for i in range(1, n + 1):
            ys, xs = np.nonzero(lab == i)
            if len(xs) < min_px:
                continue
            out.append(_blob_info(ys, xs, color))
    return out


def _components(mask, min_px):
    lab, n = label(mask)
    out = []
    for i in range(1, n + 1):
        ys, xs = np.nonzero(lab == i)
        if len(xs) >= min_px:
            out.append((ys, xs))
    return out


BIN_RIM_Z = 0.034
BUTTON_Z = 0.0085


def detect_bin(img):
    """Black bin interior surrounded by a light grey rim. Returns dict with world xy or None."""
    im = img.astype(np.int32)
    mx = im.max(axis=2); mn = im.min(axis=2)
    m = (mx < 35)
    m[:12, :] = False
    R_, G_, B_ = im[..., 0], im[..., 1], im[..., 2]
    rimlike = (mn > 60) & (G_ * 10 >= R_ * 8) & (B_ * 10 >= R_ * 6)
    H, W = m.shape
    best = None
    for ys, xs in _components(m, 15):
        h = ys.max() - ys.min() + 1; w = xs.max() - xs.min() + 1
        fill = len(xs) / float(h * w)
        if fill < 0.3 or h > 60 or w > 60:
            continue
        if ys.min() <= 0 or xs.min() <= 0 or ys.max() >= H - 1 or xs.max() >= W - 1:
            continue
        y0, y1 = max(0, ys.min() - 4), min(H, ys.max() + 5)
        x0, x1 = max(0, xs.min() - 4), min(W, xs.max() + 5)
        ring = ~m[y0:y1, x0:x1]
        rim_frac = float(rimlike[y0:y1, x0:x1][ring].mean()) if ring.any() else 0.0
        if rim_frac < 0.25:
            continue
        score = len(xs) * (0.5 + rim_frac)
        if best is None or score > best[2]:
            best = (xs, ys, score)
    if best is None:
        return None
    xs, ys, _ = best
    P = backproject_plane(xs + 0.5, ys + 0.5, BIN_RIM_Z)
    c = P.mean(axis=0)
    return dict(xy=c[:2], n=len(xs), u=float(xs.mean() + .5), v=float(ys.mean() + .5))


def detect_button(img, exclude_robot_v=None):
    im = img.astype(np.int32)
    R, G, B = im[..., 0], im[..., 1], im[..., 2]
    mx = im.max(axis=2); mn = im.min(axis=2)
    m = (mx - mn < 14) & (mx > 60)
    m[:8, :] = False
    cands = []
    for ys, xs in _components(m, 8):
        h = ys.max() - ys.min() + 1; w = xs.max() - xs.min() + 1
        if h > 25 or w > 25:
            continue
        P = backproject_plane(xs + 0.5, ys + 0.5, BUTTON_Z)
        c = P.mean(axis=0)
        cands.append(dict(xy=c[:2], n=len(xs), u=float(xs.mean() + .5), v=float(ys.mean() + .5), h=h, w=w))
    return cands


def top_face_mask(img):
    """Pure-colour pixels, then per connected blob keep the brightest face (the top face).

    Lighting differs between scenes (top faces ~95 in dim scenes, >=205 in bright ones);
    sides are ~0.7x the top brightness, so a relative threshold separates them.
    """
    im = img.astype(np.int32)
    R, G, B = im[..., 0], im[..., 1], im[..., 2]
    out = {}
    for color, D, O1, O2 in (('red', R, G, B), ('green', G, R, B), ('blue', B, R, G)):
        oth = np.maximum(O1, O2)
        pure = (D >= 40) & (oth * 6 <= D) & (oth < 60)
        mask = np.zeros_like(pure)
        lab, n = label(pure)
        for i in range(1, n + 1):
            sel = lab == i
            d = D[sel]
            if d.size < 3:
                continue
            mx = np.percentile(d, 95)
            mask |= sel & (D >= 0.86 * mx)
        out[color] = mask
    return out


def _rect_fit(P):
    """P: Nx2 world points (m). Min-area bounding square search over yaw (numpy only).
    Returns center, yaw (mod pi/2 in [-pi/4,pi/4)), size(w,h)."""
    P = np.asarray(P, float)
    c0 = P.mean(0)
    Q = P - c0
    best = None
    angs = np.deg2rad(np.arange(-45.0, 45.0, 1.0))
    for a in angs:
        ca, sa = np.cos(a), np.sin(a)
        x = Q[:, 0] * ca + Q[:, 1] * sa
        y = -Q[:, 0] * sa + Q[:, 1] * ca
        w = x.max() - x.min(); h = y.max() - y.min()
        area = w * h
        if best is None or area < best[0]:
            best = (area, a, w, h, (x.max() + x.min()) / 2, (y.max() + y.min()) / 2)
    _, a, w, h, mx, my = best
    ca, sa = np.cos(a), np.sin(a)
    center = c0 + np.array([mx * ca - my * sa, mx * sa + my * ca])
    yaw = (a + np.pi / 4) % (np.pi / 2) - np.pi / 4
    return center, float(yaw), (float(w), float(h))


PIX_AREA_REF = None


def detect_tops(img, min_px=4, depth=None):
    """Top faces of cubes. Each: color, xy (world), yaw, area_m2, n, u, v, pts, ztop."""
    res = []
    for color, mask in top_face_mask(img).items():
        for ys, xs in _components(mask, min_px):
            CUBE_TOP = blob_top_z(depth, ys, xs)
            # include half-pixel dilation: use pixel corners for extent
            us = xs + 0.5; vs = ys + 0.5
            Pw = backproject_plane(us, vs, CUBE_TOP)[:, :2]
            # per-pixel world footprint (approx) from local Jacobian
            Pdx = backproject_plane(us + 1, vs, CUBE_TOP)[:, :2]
            Pdy = backproject_plane(us, vs + 1, CUBE_TOP)[:, :2]
            a = np.abs((Pdx - Pw)[:, 0] * (Pdy - Pw)[:, 1] - (Pdx - Pw)[:, 1] * (Pdy - Pw)[:, 0])
            area = float(a.sum())
            # corner points for rect fit
            corners = np.concatenate([backproject_plane(xs + dx, ys + dy, CUBE_TOP)[:, :2]
                                      for dx in (0, 1) for dy in (0, 1)])
            try:
                c, yaw, wh = _rect_fit(corners)
            except Exception:
                c, yaw, wh = Pw.mean(0), 0.0, (0.04, 0.04)
            res.append(dict(color=color, xy=Pw.mean(0), rect_xy=c, yaw=float(yaw), wh=wh, area=area, ztop=CUBE_TOP,
                            n=len(xs), u=float(us.mean()), v=float(vs.mean()), pts=Pw,
                            umin=int(xs.min()), umax=int(xs.max()), vmin=int(ys.min()), vmax=int(ys.max())))
    return res


TOP_AREA = 16.0e-4  # 4 cm cube top face, m^2


def _kmeans(P, k, iters=20):
    # farthest-point init
    C = [P[np.argmax(np.linalg.norm(P - P.mean(0), axis=1))]]
    while len(C) < k:
        d = np.min([np.linalg.norm(P - c, axis=1) for c in C], axis=0)
        C.append(P[np.argmax(d)])
    C = np.array(C)
    for _ in range(iters):
        lab = np.argmin(((P[:, None, :] - C[None]) ** 2).sum(-1), axis=1)
        newC = np.array([P[lab == j].mean(0) if np.any(lab == j) else C[j] for j in range(k)])
        if np.allclose(newC, C):
            break
        C = newC
    return C, lab


def cube_candidates(img, depth=None):
    """List of cubes: dict(color, xy, yaw, quality, area, u, v, split).

    quality: 'full' (single top face, normal area), 'split' (from a merged blob),
    'partial' (small area: occluded or far), 'big' (unsplittable).
    """
    out = []
    for b in detect_tops(img, depth=depth):
        a = b['area']
        if a < 0.35 * TOP_AREA:
            continue
        if a <= 1.35 * TOP_AREA:
            q = 'full' if a >= 0.75 * TOP_AREA else 'partial'
            out.append(dict(color=b['color'], xy=np.array(b['xy']), yaw=b['yaw'], quality=q, area=a,
                            u=b['u'], v=b['v'], split=False, wh=b['wh'], ztop=b['ztop']))
            continue
        k = int(round(a / TOP_AREA))
        k = max(2, min(k, 6))
        try:
            C, lab = _kmeans(b['pts'], k)
        except Exception:
            out.append(dict(color=b['color'], xy=np.array(b['xy']), yaw=b['yaw'], quality='big', area=a,
                            u=b['u'], v=b['v'], split=False, wh=b['wh'], ztop=b['ztop']))
            continue
        for j in range(k):
            Pj = b['pts'][lab == j]
            if len(Pj) < 4:
                continue
            try:
                _, yaw, wh = _rect_fit(Pj)
            except Exception:
                yaw, wh = b['yaw'], (0.04, 0.04)
            uv = project([Pj.mean(0)[0], Pj.mean(0)[1], b['ztop']])
            out.append(dict(color=b['color'], xy=Pj.mean(0), yaw=float(yaw), quality='split', area=a / k,
                            u=float(uv[0]), v=float(uv[1]), split=True, wh=wh, ztop=b['ztop']))
    return out


def finger_clearance(xy, grip_yaw, others, open_half=0.045):
    """Smallest distance from either finger pad to another cube centre (m)."""
    ax = np.array([-np.sin(grip_yaw), np.cos(grip_yaw)])
    pads = [xy + ax * open_half, xy - ax * open_half]
    best = 1.0
    for o in others:
        for p in pads:
            best = min(best, float(np.linalg.norm(p - o)))
    return best


def nearest_other(xy, others):
    if not others:
        return 1.0
    return float(min(np.linalg.norm(xy - o) for o in others))


BELT_Z = 0.015


def detect_belt(img):
    """Dark grey conveyor mat: largest low-saturation grey component.

    Returns dict(xmin, xmax, ymin, ymax) in world metres on the belt plane, or None."""
    im = img.astype(np.int32)
    R, G, B = im[..., 0], im[..., 1], im[..., 2]
    mx = im.max(axis=2)
    m = (np.abs(R - G) < 18) & (B >= R - 3) & (B - R < 35) & (mx > 45) & (mx < 150)
    m[:14, :] = False
    comps = _components(m, 400)
    if not comps:
        return None
    ys, xs = max(comps, key=lambda c: len(c[0]))
    if len(xs) < 1500:
        return None
    Pw = backproject_plane(xs + 0.5, ys + 0.5, BELT_Z)
    lo = np.percentile(Pw[:, :2], 0.5, axis=0)
    hi = np.percentile(Pw[:, :2], 99.5, axis=0)
    return dict(xmin=float(lo[0]), xmax=float(hi[0]), ymin=float(lo[1]), ymax=float(hi[1]), n=len(xs))

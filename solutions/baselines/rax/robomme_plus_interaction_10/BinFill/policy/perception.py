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
    m['red'] = (R > 30) & (G * 3 < R) & (B * 3 < R)
    m['green'] = (G > 30) & (R * 3 < G) & (B * 3 < G)
    m['blue'] = (B > 30) & (R * 3 < B) & (G * 3 < B)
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


def detect_bin_depth(img, W):
    """Bin = raised (z 0.021-0.075), unsaturated component whose xy footprint is a 6-20 cm rectangle."""
    f = img.astype(np.int32); z = W[..., 2]
    sat = f.max(axis=2) - f.min(axis=2)
    m = np.isfinite(z) & (z > 0.021) & (z < 0.075) & (sat < 80)
    best = None
    for ys, xs in _components(m, 25):
        Q = W[ys, xs]
        if Q[:, 0].mean() < -0.5:
            continue
        c, yaw, wh = _rect_fit(Q[:, :2])
        if not (0.06 < min(wh) and max(wh) < 0.2):
            continue
        if best is None or len(xs) > best["n"]:
            best = dict(xy=np.array(c), n=len(xs), wh=wh, yaw=yaw, u=float(xs.mean()), v=float(ys.mean()),
                        src="depth")
    return best


def detect_bin(img):
    W = _WORLD["P"]
    if W is not None:
        try:
            b = detect_bin_depth(img, W)
            if b is not None:
                return b
        except Exception:
            pass
    return detect_bin_dark(img)


def detect_bin_dark(img):
    """Black bin interior. Returns dict with world xy or None."""
    im = img.astype(np.int32)
    m = (im.max(axis=2) < 35)
    m[:12, :] = False
    best = None
    for ys, xs in _components(m, 60):
        h = ys.max() - ys.min() + 1; w = xs.max() - xs.min() + 1
        fill = len(xs) / float(h * w)
        if fill < 0.4 or h > 60 or w > 60:
            continue
        if best is None or len(xs) > len(best[0]):
            best = (xs, ys)
    if best is None:
        return None
    xs, ys = best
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
        if h > 40 or w > 40 or h < 5 or w < 5 or len(xs) < 40:
            continue
        W = _WORLD["P"]
        if W is not None:
            zz = W[ys, xs, 2]
            zz = zz[np.isfinite(zz)]
            if len(zz) and not (0.005 < float(np.median(zz)) < 0.06):
                continue
        P = backproject_plane(xs + 0.5, ys + 0.5, BUTTON_Z)
        c = P.mean(axis=0)
        if c[0] < -0.5:   # robot pedestal
            continue
        cands.append(dict(xy=c[:2], n=len(xs), u=float(xs.mean() + .5), v=float(ys.mean() + .5), h=h, w=w))
    return cands


def depth_to_world(depth_mm):
    """Front depth (z-depth, mm) -> HxWx3 world points (pixel coords as given, no +0.5)."""
    d = np.asarray(depth_mm, float) / 1000.0
    H, W = d.shape
    vv, uu = np.mgrid[0:H, 0:W].astype(float)
    K = FRONT_K
    xc = (uu - K[0, 2]) / K[0, 0] * d
    yc = (vv - K[1, 2]) / K[1, 1] * d
    pc = np.stack([xc, yc, d], -1)
    R, t = FRONT_E[:, :3], FRONT_E[:, 3]
    Pw = (pc - t) @ R          # R^T (pc - t)
    Pw[d <= 0] = np.nan
    return Pw


def up_normal_mask(Pw, min_nz=0.85):
    """Pixels whose local surface normal (from the point cloud) points up."""
    du = np.zeros_like(Pw); dv = np.zeros_like(Pw)
    du[:, 1:-1] = Pw[:, 2:] - Pw[:, :-2]
    dv[1:-1, :] = Pw[2:, :] - Pw[:-2, :]
    n = np.cross(du, dv)
    nn = np.linalg.norm(n, axis=-1) + 1e-12
    nz = np.abs(n[..., 2]) / nn
    ok = np.isfinite(nz) & (nz > min_nz)
    return ok


_WORLD = {"P": None}


def set_world(Pw):
    _WORLD["P"] = Pw


def top_face_mask(img):
    """Colour pixels on upward-facing surfaces above the table (needs set_world)."""
    Pw = _WORLD["P"]
    m = color_masks(img)
    if Pw is None:
        return m
    z = Pw[..., 2]
    up = up_normal_mask(Pw)
    high = np.isfinite(z) & (z > 0.028) & (z < 0.16)
    return {c: mk & up & high for c, mk in m.items()}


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


def _split_levels(ys, xs, z):
    """Split a component into height levels (stacked cubes); returns list of (ys, xs, ztop)."""
    out = []
    order = np.argsort(-z)
    zs = z[order]
    groups = []
    start = 0
    for i in range(1, len(zs) + 1):
        if i == len(zs) or zs[i - 1] - zs[i] > 0.012:
            groups.append(order[start:i])
            start = i
    for g in groups:
        out.append((ys[g], xs[g], float(np.median(z[g]))))
    return out


def detect_tops(img, min_px=4):
    """Top faces of cubes. Each: color, xy (world), yaw, area_m2, n, u, v, pts, ztop."""
    res = []
    Pw = _WORLD["P"]
    for color, mask in top_face_mask(img).items():
        for ys0, xs0 in _components(mask, min_px):
            if Pw is not None:
                levels = _split_levels(ys0, xs0, Pw[ys0, xs0, 2])
            else:
                levels = [(ys0, xs0, CUBE_TOP)]
            for ys, xs, zt in levels:
                if len(xs) < min_px:
                    continue
                us = xs.astype(float); vs = ys.astype(float)
                Pw2 = backproject_plane(us, vs, zt)[:, :2]
                Pdx = backproject_plane(us + 1, vs, zt)[:, :2]
                Pdy = backproject_plane(us, vs + 1, zt)[:, :2]
                a = np.abs((Pdx - Pw2)[:, 0] * (Pdy - Pw2)[:, 1] - (Pdx - Pw2)[:, 1] * (Pdy - Pw2)[:, 0])
                area = float(a.sum())
                corners = np.concatenate([backproject_plane(us + dx - 0.5, vs + dy - 0.5, zt)[:, :2]
                                          for dx in (0, 1) for dy in (0, 1)])
                try:
                    c, yaw, wh = _rect_fit(corners)
                except Exception:
                    c, yaw, wh = Pw2.mean(0), 0.0, (0.04, 0.04)
                res.append(dict(color=color, xy=Pw2.mean(0), rect_xy=c, yaw=float(yaw), wh=wh, area=area,
                                n=len(xs), u=float(us.mean()), v=float(vs.mean()), pts=Pw2, ztop=zt,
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


def cube_candidates(img):
    """List of cubes: dict(color, xy, yaw, quality, area, u, v, split).

    quality: 'full' (single top face, normal area), 'split' (from a merged blob),
    'partial' (small area: occluded or far), 'big' (unsplittable).
    """
    out = []
    for b in detect_tops(img):
        a = b['area']
        if a < 0.25 * TOP_AREA:
            continue
        if a <= 1.35 * TOP_AREA:
            q = 'full' if a >= 0.6 * TOP_AREA else 'partial'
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


def saturated_tops(img, min_px=8):
    """All colourful up-facing blobs above the support (any hue): list of (rgb_median, xy, ztop)."""
    W = _WORLD["P"]
    if W is None or img is None:
        return []
    im = img.astype(np.int32)
    sat = im.max(axis=2) - im.min(axis=2)
    m = (sat > 50) & (im.max(axis=2) > 45) & up_normal_mask(W) & np.isfinite(W[..., 2]) & (W[..., 2] > 0.028) & (W[..., 2] < 0.16)
    out = []
    for ys, xs in _components(m, min_px):
        Q = W[ys, xs]
        out.append((np.median(im[ys, xs], 0), Q[:, :2].mean(0), float(np.median(Q[:, 2]))))
    return out


def detect_belt(W):
    """Flat raised support (conveyor mat) at z 0.008-0.03: returns dict(z, xmin,xmax,ymin,ymax) or None."""
    if W is None:
        return None
    z = W[..., 2]
    up = up_normal_mask(W, 0.95)
    m = np.isfinite(z) & up & (z > 0.008) & (z < 0.03)
    best = None
    for ys, xs in _components(m, 400):
        Q = W[ys, xs]
        if best is None or len(xs) > best[0]:
            best = (len(xs), Q)
    if best is None:
        return None
    Q = best[1]
    lo = np.percentile(Q[:, :2], 1, axis=0); hi = np.percentile(Q[:, :2], 99, axis=0)
    return dict(z=float(np.median(Q[:, 2])), xmin=float(lo[0]), xmax=float(hi[0]), ymin=float(lo[1]),
                ymax=float(hi[1]), n=best[0])

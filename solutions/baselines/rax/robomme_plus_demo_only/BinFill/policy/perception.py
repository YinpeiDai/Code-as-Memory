"""Front-camera perception for BinFill: colour cubes, bin, button.

The front camera is fixed (identical calibration in all demonstrations), so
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


BIN_PLANE_Z = 0.02   # black interior centroid on this plane ~ bin centre (rim 0.036-0.051, floor 0.01-0.025)


def detect_bin(img):
    """Black bin interior. Returns dict with world xy or None."""
    im = img.astype(np.int32)
    m = (im.max(axis=2) < 35)
    m[:12, :] = False
    best = None
    for ys, xs in _components(m, 20):
        h = ys.max() - ys.min() + 1; w = xs.max() - xs.min() + 1
        fill = len(xs) / float(h * w)
        if fill < 0.4 or h > 60 or w > 60:
            continue
        if best is None or len(xs) > len(best[0]):
            best = (xs, ys)
    if best is None:
        return None
    xs, ys = best
    P = backproject_plane(xs + 0.5, ys + 0.5, BIN_PLANE_Z)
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
        if on_mat(c[:2], 0.02):
            continue
        cands.append(dict(xy=c[:2], n=len(xs), u=float(xs.mean() + .5), v=float(ys.mean() + .5), h=h, w=w))
    return cands


def top_face_mask(img):
    """Pure red/green/blue pixels (other channels < 1/4 of the dominant one), restricted per
    connected blob to the brightest shade (flat shading: top face ~1.5x brighter than sides).
    Works under dimmed light; excludes orange/yellow/cyan/magenta distractors and wood."""
    im = img.astype(np.int32)
    out = {}
    for ci, color in enumerate(("red", "green", "blue")):
        c = im[..., ci]
        o1 = im[..., (ci + 1) % 3]
        o2 = im[..., (ci + 2) % 3]
        m = (c >= 35) & (o1 * 4 < c) & (o2 * 4 < c)
        top = np.zeros_like(m)
        if m.any():
            lab, n = label(m)
            if n:
                vals = np.where(m, c, 0)
                if _ndi is not None:
                    mx = np.asarray(_ndi.maximum(vals, lab, np.arange(1, n + 1)))
                else:
                    mx = np.array([vals[lab == i].max() for i in range(1, n + 1)])
                thr = np.zeros(n + 1)
                thr[1:] = 0.86 * mx
                top = m & (c >= thr[lab]) & (lab > 0)
        out[color] = top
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


MAT = None          # dict(xmin,xmax,ymin,ymax) on the plane of the mat top, set by the controller
MAT_TOP = 0.0155
CUBE_TOP_MAT = 0.0555


def on_mat(xy, margin=0.0):
    if MAT is None:
        return False
    return (MAT["xmin"] - margin <= xy[0] <= MAT["xmax"] + margin and
            MAT["ymin"] - margin <= xy[1] <= MAT["ymax"] + margin)


def top_plane_for(us, vs):
    """Plane height of a top face: cube on the conveyor mat or on the table."""
    if MAT is not None:
        c = backproject_plane([us.mean()], [vs.mean()], CUBE_TOP_MAT)[0]
        if on_mat(c, 0.01):
            return CUBE_TOP_MAT
    return CUBE_TOP


def detect_tops(img, min_px=4):
    """Top faces of cubes. Each: color, xy (world), yaw, area_m2, n, u, v, pts, ztop."""
    res = []
    for color, mask in top_face_mask(img).items():
        for ys, xs in _components(mask, min_px):
            us = xs + 0.5; vs = ys + 0.5
            zt = top_plane_for(us, vs)
            Pw = backproject_plane(us, vs, zt)[:, :2]
            Pdx = backproject_plane(us + 1, vs, zt)[:, :2]
            Pdy = backproject_plane(us, vs + 1, zt)[:, :2]
            a = np.abs((Pdx - Pw)[:, 0] * (Pdy - Pw)[:, 1] - (Pdx - Pw)[:, 1] * (Pdy - Pw)[:, 0])
            area = float(a.sum())
            corners = np.concatenate([backproject_plane(xs + dx, ys + dy, zt)[:, :2]
                                      for dx in (0, 1) for dy in (0, 1)])
            try:
                c, yaw, wh = _rect_fit(corners)
            except Exception:
                c, yaw, wh = Pw.mean(0), 0.0, (0.04, 0.04)
            res.append(dict(color=color, xy=Pw.mean(0), rect_xy=c, yaw=float(yaw), wh=wh, area=area,
                            n=len(xs), u=float(us.mean()), v=float(vs.mean()), pts=Pw, ztop=zt,
                            umin=int(xs.min()), umax=int(xs.max()), vmin=int(ys.min()), vmax=int(ys.max())))
    return res


def all_cubes(img, min_px=12):
    """Top-face centres (world xy) of every saturated cube blob of any colour (targets and
    distractors), for finger-clearance checks. Merged blobs are split by area."""
    im = img.astype(np.float64)
    mx = im.max(axis=2); mn = im.min(axis=2)
    m = ((mx - mn) > 0.8 * mx) & (mx > 35)
    m[:10, :] = False
    out = []
    for ys, xs in _components(m, min_px):
        v = mx[ys, xs]
        sel = v >= 0.86 * v.max()
        if sel.sum() >= 4:
            ys, xs = ys[sel], xs[sel]
        us = xs + 0.5; vs = ys + 0.5
        zt = top_plane_for(us, vs)
        Pw = backproject_plane(us, vs, zt)[:, :2]
        # pixel footprint area -> number of top faces
        Pdx = backproject_plane(us + 1, vs, zt)[:, :2]
        Pdy = backproject_plane(us, vs + 1, zt)[:, :2]
        a = float(np.abs((Pdx - Pw)[:, 0] * (Pdy - Pw)[:, 1] - (Pdx - Pw)[:, 1] * (Pdy - Pw)[:, 0]).sum())
        k = int(round(a / TOP_AREA))
        if k >= 2:
            try:
                C, _ = _kmeans(Pw, min(k, 6))
                out.extend([np.array(c) for c in C])
                continue
            except Exception:
                pass
        out.append(Pw.mean(0))
    return out


def detect_mat(img):
    """Large low-saturation grey conveyor mat. Returns bounds dict on the mat-top plane or None."""
    im = img.astype(np.float64)
    mx = im.max(axis=2); mn = im.min(axis=2)
    s = (mx - mn) / (mx + 1.0)
    m = (s < 0.22) & (mx > 25) & (mx < 200)
    m[:20, :] = False
    best = None
    for ys, xs in _components(m, 1500):
        if best is None or len(xs) > len(best[0]):
            best = (xs, ys)
    if best is None:
        return None
    xs, ys = best
    Q = backproject_plane(xs + 0.5, ys + 0.5, MAT_TOP)
    xmin, xmax = np.percentile(Q[:, 0], [1, 99]); ymin, ymax = np.percentile(Q[:, 1], [1, 99])
    if not (0.15 <= (xmax - xmin) <= 0.5 and 0.3 <= (ymax - ymin) <= 0.9):
        return None
    if xmin < -0.35 or xmax > 0.35:
        return None
    return dict(xmin=float(xmin), xmax=float(xmax), ymin=float(ymin), ymax=float(ymax), n=len(xs))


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

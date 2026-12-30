"""Block segmentation, pick detection and swap tracking on front-camera RGB frames."""
import numpy as np

try:
    from scipy import ndimage as _ndi
except Exception:  # pragma: no cover
    _ndi = None

# Fixed front camera (identical in all 25 demonstrations).
EXT = np.array([[0.0, 1.0, 0.0, 0.0],
                [0.8944272, 0.0, -0.44721365, -0.08944264],
                [-0.44721377, 0.0, -0.8944272, 0.491935]])
K = np.array([[128.0, 0, 128.0], [0, 128.0, 128.0], [0, 0, 1.0]])
BLOCK_Z = 0.02  # approx block centre height (grasp TCP z in demos 0.016-0.022)


def project(p, ext=EXT, k=K):
    pc = ext[:, :3] @ np.asarray(p, float) + ext[:, 3]
    uv = k @ pc
    return uv[:2] / uv[2]


def ray_plane(u, v, z=BLOCK_Z, ext=EXT, k=K):
    R = ext[:, :3]; t = ext[:, 3]; c = -R.T @ t
    d = R.T @ np.linalg.solve(k, [u, v, 1.0])
    s = (z - c[2]) / d[2]
    return c + s * d


def rgb_to_hsv(img):
    im = img[..., :3].astype(np.float32) / 255.0
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    mx = im.max(-1); mn = im.min(-1); d = mx - mn + 1e-9
    h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60.0
    s = np.where(mx > 0, (mx - mn) / (mx + 1e-9), 0)
    return h, s, mx


OBJ = {'hue': None, 'tol': 28.0, 'ad2': None}
TABLE_V0 = 30          # rows above this are background wall / robot base in the front view


def _hdist(h, h0):
    return np.abs(((h - h0) + 180.0) % 360.0 - 180.0)


def estimate_hue(img, top=TABLE_V0):
    """Dominant saturated hue that is not the wood table (orange) or the light patches (pink/red)."""
    h, s, v = rgb_to_hsv(img)
    m = (s > 0.3) & (v > 0.15)
    m[:top] = False
    hh = h[m]
    # wood ~ 0-50 deg, light patches ~ 300-360 deg
    ok = (hh > 55) & (hh < 295)
    if ok.sum() < 30:
        return None
    hist = np.bincount((hh[ok] // 5).astype(int), minlength=72).astype(float)
    hist = np.convolve(np.r_[hist[-2:], hist, hist[:2]], np.ones(5), 'valid')
    return float(np.argmax(hist) * 5 + 2.5)


def set_object_hue(img):
    hue = estimate_hue(img)
    if hue is not None:
        OBJ['hue'] = hue
    return OBJ['hue']


def obj_mask(img, top=TABLE_V0):
    if OBJ['hue'] is None:
        set_object_hue(img)
    if OBJ['hue'] is None:
        return np.zeros(img.shape[:2], bool)
    h, s, v = rgb_to_hsv(img)
    m = (s > 0.28) & (v > 0.12) & (_hdist(h, OBJ['hue']) < OBJ['tol'])
    if top:
        m[:top] = False
    return m


def color_masks(img, top=TABLE_V0):
    return {'obj': obj_mask(img, top)}


def wood_mask(img):
    im = img[..., :3].astype(np.float32)
    R, G, B = im[..., 0], im[..., 1], im[..., 2]
    Rs = np.maximum(R, 1)
    return (R > 80) & (G / Rs > 0.42) & (G / Rs < 0.78) & (B / Rs > 0.22) & (B / Rs < 0.58)


def _label(mask):
    if _ndi is not None:
        return _ndi.label(mask)
    h, w = mask.shape
    lab = np.zeros((h, w), np.int32); n = 0
    ys, xs = np.nonzero(mask)
    for y0, x0 in zip(ys, xs):
        if lab[y0, x0]:
            continue
        n += 1; stack = [(y0, x0)]; lab[y0, x0] = n
        while stack:
            y, x = stack.pop()
            for yy, xx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if 0 <= yy < h and 0 <= xx < w and mask[yy, xx] and not lab[yy, xx]:
                    lab[yy, xx] = n; stack.append((yy, xx))
    return lab, n


_CAM_C = -EXT[:, :3].T @ EXT[:, 3]
SINGLE_AD2 = 45.0     # default area*depth^2 of one object (px*m^2); OBJ['ad2'] overrides


def _kmeans_split(ys, xs, k):
    pts = np.stack([xs, ys], 1).astype(float)
    mu = pts.mean(0); cov = np.cov((pts - mu).T)
    w, V = np.linalg.eigh(cov); ax = V[:, -1]
    proj = (pts - mu) @ ax
    qs = np.quantile(proj, [(i + 0.5) / k for i in range(k)])
    cent = np.array([mu + q * ax for q in qs])
    for _ in range(15):
        d = ((pts[:, None, :] - cent[None]) ** 2).sum(-1)
        lab = d.argmin(1)
        newc = np.array([pts[lab == i].mean(0) if (lab == i).any() else cent[i] for i in range(k)])
        if np.allclose(newc, cent):
            break
        cent = newc
    return lab


def blobs(img, minarea=12, split=True, top=TABLE_V0, svfilter=True):
    """List of dicts: color, u, v (centroid), area, mask (bool HxW), n (cubes in blob)."""
    out = []
    single = OBJ['ad2'] or SINGLE_AD2
    st = OBJ.get('sv') if svfilter else None
    if st is not None:
        _, S_, V_ = rgb_to_hsv(img)
    for c, m in color_masks(img, top).items():
        lab, n = _label(m)
        for i in range(1, n + 1):
            mm = lab == i
            a = int(mm.sum())
            if a < minarea:
                continue
            ys, xs = np.nonzero(mm)
            if st is not None and not _sv_ok(S_[ys, xs], V_[ys, xs], st):
                continue
            u, v = float(xs.mean()), float(ys.mean())
            k = 1
            if split:
                w = ray_plane(u, v); d2 = float(((w - _CAM_C) ** 2).sum())
                r = a * d2
                el = 1.0
                if a >= 20:
                    ev = np.linalg.eigvalsh(np.cov(np.stack([xs, ys]).astype(float)))
                    el = float(np.sqrt(max(ev[1], 1e-6) / max(ev[0], 1e-6)))
                if r > 1.6 * single or (el > 2.0 and r > 1.3 * single):
                    k = int(np.clip(round(r / single), 2, 4))
            if k == 1:
                out.append({'color': c, 'u': u, 'v': v, 'area': a, 'mask': mm, 'n': 1})
            else:
                sl = _kmeans_split(ys, xs, k)
                for q in range(k):
                    sel = sl == q
                    if sel.sum() < minarea:
                        continue
                    sm = np.zeros_like(mm); sm[ys[sel], xs[sel]] = True
                    out.append({'color': c, 'u': float(xs[sel].mean()), 'v': float(ys[sel].mean()),
                                'area': int(sel.sum()), 'mask': sm, 'n': 1, 'split': k})
    return out


def slot_stats(img, slots):
    """Per slot: fraction of footprint pixels showing its colour, and showing wood."""
    cm = color_masks(img); wm = wood_mask(img)
    occ, wood = [], []
    for s in slots:
        m = s['mask']; a = max(1, int(m.sum()))
        occ.append(float((cm[s['color']] & m).sum()) / a)
        wood.append(float((wm & m).sum()) / a)
    return np.array(occ), np.array(wood)


def make_slot(b):
    return {'color': b['color'], 'u': b['u'], 'v': b['v'], 'area': b['area'], 'mask': b['mask']}


def any_block_mask(img):
    m = None
    for v in color_masks(img).values():
        m = v if m is None else (m | v)
    return m


def change_counts(a, b, top=TABLE_V0):
    """(arm-like change pixels, block-related change pixels) between two frames.
    Arm-like = changed pixels that are grey (low saturation) in either frame, so moving coloured
    light patches on the wood do not count as arm motion."""
    ca = any_block_mask(a); cb = any_block_mask(b)
    d = np.abs(a[..., :3].astype(np.int16) - b[..., :3].astype(np.int16)).max(-1) > 25
    _, sa, _ = rgb_to_hsv(a); _, sb, _ = rgb_to_hsv(b)
    grey = (sa < 0.25) | (sb < 0.25)
    d[:top] = False
    return int((d & grey & ~ca & ~cb).sum()), int((d & (ca | cb)).sum())


# ---------------- wrist camera (pose derived from the TCP) -----------------
WRIST_OFF = np.array([0.046, -0.02, -0.067])        # camera centre in TCP frame
WRIST_ROT = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # R_tcp^T R_cam
CUBE_TOP_Z = 0.04


def tcp_rot(yaw):
    """TCP pointing down with given yaw: Rz(yaw) @ Rx(pi)."""
    c, s = np.cos(yaw), np.sin(yaw)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    Rx = np.array([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]])
    return Rz @ Rx


def wrist_extrinsic(tcp_pos, yaw):
    Rt = tcp_rot(yaw)
    Rc = Rt @ WRIST_ROT
    c = np.asarray(tcp_pos, float) + Rt @ WRIST_OFF
    ext = np.zeros((3, 4)); ext[:, :3] = Rc.T; ext[:, 3] = -Rc.T @ c
    return ext


def rays_to_plane(us, vs, z, ext, k=K):
    R = ext[:, :3]; t = ext[:, 3]; c = -R.T @ t
    pix = np.stack([us, vs, np.ones_like(us)], 0).astype(float)
    d = R.T @ np.linalg.solve(k, pix)            # 3xN
    s = (z - c[2]) / d[2]
    return (c[:, None] + s[None, :] * d).T       # Nx3


def min_area_rect_angle(pts):
    """Angle (rad, in [-pi/4, pi/4)) of the minimum-area bounding square/rect of 2D points."""
    best = (1e9, 0.0)
    for deg in np.arange(-45, 45, 1.0):
        a = np.deg2rad(deg); c, s = np.cos(a), np.sin(a)
        q = pts @ np.array([[c, -s], [s, c]])
        area = np.ptp(q[:, 0]) * np.ptp(q[:, 1])
        if area < best[0]:
            best = (area, a)
    # refine
    a0 = best[1]
    for a in np.linspace(a0 - np.deg2rad(1), a0 + np.deg2rad(1), 21):
        c, s = np.cos(a), np.sin(a)
        q = pts @ np.array([[c, -s], [s, c]])
        area = np.ptp(q[:, 0]) * np.ptp(q[:, 1])
        if area < best[0]:
            best = (area, a)
    a = best[1]
    return float((a + np.pi / 4) % (np.pi / 2) - np.pi / 4), best[0]


def top_face_points(img, blob, ext, z=CUBE_TOP_Z):
    """World xy points of the bright (top) face pixels of a wrist-image blob."""
    im = img[..., :3].astype(np.int16)
    ch = {'red': 0, 'green': 1, 'blue': 2}[blob['color']]
    ys, xs = np.nonzero(blob['mask'])
    val = im[ys, xs, ch]
    thr = 0.88 * np.percentile(val, 95)
    sel = val >= thr
    if sel.sum() < 15:
        sel = np.ones_like(val, bool)
    P = rays_to_plane(xs[sel].astype(float), ys[sel].astype(float), z, ext)
    return P[:, :2]


def finger_metric(wrist_img):
    """Dark finger pixels in the centre band minus those near the edges (bottom of wrist image).
    Positive -> fingers closed together; negative -> open."""
    im = wrist_img[..., :3].astype(np.int16)
    band = im[185:250]
    mx = band.max(-1); mn = band.min(-1)
    dark = (mx < 90) & (mx - mn < 25)
    centre = dark[:, 125:205].mean()
    edges = np.concatenate([dark[:, 40:110], dark[:, 215:256]], 1).mean()
    return float(centre - edges)


def _sv_ok(sv, vv, st):
    """Reject lavender-lit robot/button surfaces: object-hued but much less saturated (or much
    brighter and less saturated) than the reference objects seen at calibration."""
    ms, mv = float(np.median(sv)), float(np.median(vv))
    if ms < st['s_min'] - 0.05:
        return False
    if mv > st['v_max'] + 0.15 and ms < st['s_med']:
        return False
    return True


def calibrate_single(img):
    """Set the per-object area*depth^2 from the median unsplit blob of a front image, and the
    reference saturation/value statistics used to reject lavender-lit non-object surfaces."""
    OBJ['sv'] = None
    bl = blobs(img, split=False)
    if len(bl) >= 3:
        _, S_, V_ = rgb_to_hsv(img)
        ms = [float(np.median(S_[b['mask']])) for b in bl]
        mv = [float(np.median(V_[b['mask']])) for b in bl]
        OBJ['sv'] = {'s_min': float(np.percentile(ms, 10)), 's_med': float(np.median(ms)),
                     'v_max': float(np.percentile(mv, 90))}
    r = []
    for b in bl:
        w = ray_plane(b['u'], b['v']); r.append(b['area'] * float(((w - _CAM_C) ** 2).sum()))
    r = [x for x in r if x > 15]
    if len(r) >= 3:
        OBJ['ad2'] = float(np.median(r))
    return OBJ['ad2']


OBJ_TOP_Z = 0.042     # top face height of the objects (front depth, all demos)


def wrist_objects(img, tcp_pos, yaw, z=OBJ_TOP_Z, minarea=40):
    """Object components in a wrist image -> list of dicts with world xy centre (top-face points
    projected to plane z), the points, pixel area and the mask."""
    ext = wrist_extrinsic(tcp_pos, yaw)
    m = obj_mask(img, top=0)
    h, s, v = rgb_to_hsv(img)
    lab, n = _label(m)
    out = []
    for i in range(1, n + 1):
        ys, xs = np.nonzero(lab == i)
        if len(ys) < minarea:
            continue
        val = v[ys, xs]
        sel = val >= np.percentile(val, 40)
        if sel.sum() < 10:
            sel = np.ones_like(val, bool)
        P = rays_to_plane(xs[sel].astype(float), ys[sel].astype(float), z, ext)[:, :2]
        out.append({'xy': P.mean(0), 'pts': P, 'area': len(ys), 'u': float(xs.mean()),
                    'v': float(ys.mean()), 'touch_edge': bool(xs.min() <= 1 or xs.max() >= img.shape[1] - 2
                                                            or ys.min() <= 1 or ys.max() >= img.shape[0] - 2)})
    return out


def principal_axes(P):
    """(minor-axis angle, major extent, minor extent) of 2D points."""
    c = P - P.mean(0)
    w, Vv = np.linalg.eigh(np.cov(c.T))
    minor = Vv[:, 0]
    ang = float(np.arctan2(minor[1], minor[0]))
    q = c @ Vv
    return ang, float(np.ptp(q[:, 1])), float(np.ptp(q[:, 0]))

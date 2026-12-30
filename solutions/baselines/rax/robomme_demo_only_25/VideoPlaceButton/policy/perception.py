"""Pure-numpy perception for VideoPlaceButton (front camera colour segmentation + table-plane geometry)."""
import numpy as np

# Front camera calibration observed in all demos (world->camera [R|t], OpenCV pinhole).
FRONT_EXT = np.array([[0.0, 1.0, 0.0, 0.0],
                      [0.8944, 0.0, -0.4472, -0.0894],
                      [-0.4472, 0.0, -0.8944, 0.4919]], dtype=float)
FRONT_K = np.array([[128.0, 0, 128.0], [0, 128.0, 128.0], [0, 0, 1.0]])

COLORS = ('red', 'green', 'blue')


def world_to_pix(p, ext=FRONT_EXT, K=FRONT_K):
    p = np.asarray(p, float)
    pc = ext[:, :3] @ p + ext[:, 3]
    uvw = K @ pc
    return uvw[:2] / uvw[2]


def pix_to_plane(u, v, z, ext=FRONT_EXT, K=FRONT_K):
    """Intersect the camera ray through pixel (u,v) with the world plane Z=z."""
    R, t = ext[:, :3], ext[:, 3]
    d_cam = np.linalg.inv(K) @ np.array([u, v, 1.0])
    C = -R.T @ t                # camera centre in world
    d = R.T @ d_cam             # ray direction in world
    s = (z - C[2]) / d[2]
    return C + s * d


def color_mask(img, color):
    im = img.astype(np.int16)
    R, G, B = im[..., 0], im[..., 1], im[..., 2]
    if color == 'red':
        return (R > 90) & (G < 60) & (B < 60) & (R > 2 * G + 30)
    if color == 'green':
        return (G > 90) & (R < 110) & (B < 110) & (G > R + 50) & (G > B + 50)
    if color == 'blue':
        return (B > 90) & (R < 70) & (G < 70) & (B > R + 50)
    if color == 'purple':
        return (B > 150) & (R > 110) & (B > G + 60) & (R > G + 40)
    raise ValueError(color)


def _label(mask):
    """Connected components (8-connectivity). Returns (labels, n)."""
    try:
        import cv2
        n, lab = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
        return lab, n - 1
    except Exception:
        pass
    try:
        from scipy import ndimage
        lab, n = ndimage.label(mask, structure=np.ones((3, 3)))
        return lab, n
    except Exception:
        pass
    lab = np.zeros(mask.shape, np.int32); n = 0
    H, W = mask.shape
    for y0, x0 in zip(*np.nonzero(mask)):
        if lab[y0, x0]:
            continue
        n += 1; stack = [(y0, x0)]; lab[y0, x0] = n
        while stack:
            y, x = stack.pop()
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    yy, xx = y + dy, x + dx
                    if 0 <= yy < H and 0 <= xx < W and mask[yy, xx] and not lab[yy, xx]:
                        lab[yy, xx] = n; stack.append((yy, xx))
    return lab, n


def dilate(mask, r=2):
    out = mask.copy()
    H, W = mask.shape
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            sh = np.zeros_like(mask)
            ys = slice(max(dy, 0), H + min(dy, 0)); yd = slice(max(-dy, 0), H + min(-dy, 0))
            xs = slice(max(dx, 0), W + min(dx, 0)); xd = slice(max(-dx, 0), W + min(-dx, 0))
            sh[ys, xs] = mask[yd, xd]
            out |= sh
    return out


def blobs(mask, min_area=8, group_mask=None):
    """List of dicts {area, u, v, pix} for connected components of mask (optionally grouped by group_mask)."""
    lab, n = _label(group_mask if group_mask is not None else mask)
    out = []
    for i in range(1, n + 1):
        sel = (lab == i) & mask
        a = int(sel.sum())
        if a < min_area:
            continue
        ys, xs = np.nonzero(sel)
        out.append({'area': a, 'u': float(xs.mean()), 'v': float(ys.mean()),
                    'umin': int(xs.min()), 'umax': int(xs.max()), 'vmin': int(ys.min()), 'vmax': int(ys.max())})
    out.sort(key=lambda b: -b['area'])
    return out


def detect_targets(img, min_area=25):
    m = color_mask(img, 'purple')
    m[:12] = False
    bl = blobs(m, min_area=min_area, group_mask=dilate(m, 2))
    res = []
    for b in bl:
        # centre of the disc: midpoint of the bounding box is robust to inner rings
        u = 0.5 * (b['umin'] + b['umax']); v = 0.5 * (b['vmin'] + b['vmax'])
        w = pix_to_plane(u, v, 0.0)
        res.append({'u': u, 'v': v, 'area': b['area'], 'xy': w[:2],
                    'w': b['umax'] - b['umin'] + 1, 'h': b['vmax'] - b['vmin'] + 1})
    return res


def detect_cube(img, color, min_area=12, zc=0.02):
    m = color_mask(img, color)
    m[:12] = False
    bl = blobs(m, min_area=min_area, group_mask=dilate(m, 1))
    res = []
    for b in bl:
        w = pix_to_plane(b['u'], b['v'], zc)
        res.append({'u': b['u'], 'v': b['v'], 'area': b['area'], 'xy': w[:2],
                    'bbox': (b['umin'], b['vmin'], b['umax'], b['vmax'])})
    return res


def white_mask(img):
    im = img.astype(np.int16)
    R, G, B = im[..., 0], im[..., 1], im[..., 2]
    return (R > 185) & (G > 185) & (B > 185)


def _dist_transform(mask):
    try:
        import cv2
        return cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    except Exception:
        from scipy import ndimage
        return ndimage.distance_transform_edt(mask)


def _fill_holes(mask):
    try:
        from scipy import ndimage
        return ndimage.binary_fill_holes(mask)
    except Exception:
        return mask


def detect_targets_dt(img, min_r=2.5):
    """Target discs (purple/white rings) via distance-transform peaks; separates touching discs."""
    pm = color_mask(img, 'purple'); pm[:12] = False
    wm = white_mask(img); wm[:12] = False
    T = pm | (wm & dilate(pm, 3))
    T = dilate(T, 1)
    T = _fill_holes(T)
    lab, n = _label(T)
    res = []
    for i in range(1, n + 1):
        comp = lab == i
        npur = int((comp & pm).sum())
        if npur < 20 or npur < 0.25 * comp.sum():
            continue
        dt = _dist_transform(comp)
        # greedy peak picking
        d = dt.copy()
        while True:
            idx = np.argmax(d); vv, uu = divmod(idx, d.shape[1]); r = dt[vv, uu]
            if r < min_r or d[vv, uu] <= 0:
                break
            # refine centre: centroid of pixels with dt >= 0.8*r near the peak
            ys, xs = np.mgrid[0:d.shape[0], 0:d.shape[1]]
            near = ((ys - vv) ** 2 + (xs - uu) ** 2 <= (1.2 * r) ** 2) & comp
            core = near & (dt >= 0.75 * r)
            u = float(xs[core].mean()); v = float(ys[core].mean())
            res.append({'u': u, 'v': v, 'r_pix': float(r), 'xy': pix_to_plane(u, v, 0.0)[:2]})
            d[(ys - vv) ** 2 + (xs - uu) ** 2 <= (1.6 * r) ** 2] = 0
            if len(res) > 12:
                break
    return res


TARGET_BIAS = np.array([0.0086, 0.0021])   # empirical (demos): perception -> expert release centre
CUBE_BIAS = np.array([-0.0015, 0.0025])


def corrected_targets(img):
    tg = detect_targets_dt(img)
    for t in tg:
        t['xy'] = t['xy'] + TARGET_BIAS
    return tg


def cube_xy(img, color):
    c = detect_cube(img, color)
    if not c:
        return None
    b = c[0]
    b['xy'] = b['xy'] + CUBE_BIAS
    return b


def video_visits(frames, color, targets, near=0.025, min_area=20):
    """Sequence of target indices the colour cube rests on, in order (run-length compressed).

    frames: list of front RGB arrays in temporal order. targets: list with 'xy'.
    Returns (visits, per_frame) where visits is a list of (target_idx, run_len, first_frame).
    """
    per = []
    for im in frames:
        c = detect_cube(im, color, min_area=min_area)
        if not c:
            per.append(None); continue
        xy = c[0]['xy'] + CUBE_BIAS
        d = [np.linalg.norm(xy - t['xy']) for t in targets]
        k = int(np.argmin(d)) if d else -1
        per.append(k if (k >= 0 and d[k] < near) else -1)
    runs = []
    for i, k in enumerate(per):
        if k is None:
            continue   # occluded: does not break a run
        if runs and runs[-1][0] == k:
            runs[-1][1] += 1
        else:
            runs.append([k, 1, i])
    return runs, per


def choose_target(runs, which, min_run=2):
    """which: 'before' -> first visited target, 'after' -> second. Returns target idx or None."""
    seq = []
    for k, n, i in runs:
        if k < 0:
            continue
        if n < min_run:
            continue
        if not seq or seq[-1] != k:
            seq.append(k)
    if which == 'before':
        return (seq[0] if seq else None), seq
    return (seq[1] if len(seq) > 1 else None), seq


def choose_target_dwell(runs, which, final_xy=None, targets=None, excl=0.03):
    """Pick the two targets with the longest dwell (excluding the cube's final rest), order them by the
    start of their longest run; 'before' -> earlier, 'after' -> later."""
    dwell = {}; first = {}; best = {}
    for k, n, i in runs:
        if k < 0:
            continue
        dwell[k] = dwell.get(k, 0) + n
        if n > best.get(k, (0, 0))[0]:
            best[k] = (n, i)
    if final_xy is not None and targets is not None:
        for k in list(dwell):
            if np.linalg.norm(np.asarray(targets[k]['xy']) - final_xy) < excl:
                dwell.pop(k)
    top = sorted(dwell, key=lambda k: -dwell[k])[:2]
    info = {'dwell': dwell, 'best': best, 'top': top}
    if not top:
        return None, info
    if len(top) == 1:
        return top[0], info
    a, b = sorted(top, key=lambda k: best[k][1])
    return (a if which == 'before' else b), info


def square_angle(mask):
    """Edge orientation (radians, in [-pi/4, pi/4)) of a roughly square blob; image coords (u right, v down)."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 15:
        return None
    try:
        import cv2
        pts = np.stack([xs, ys], 1).astype(np.float32)
        (cx, cy), (w, h), ang = cv2.minAreaRect(pts)
        a = np.deg2rad(ang)
    except Exception:
        # boundary 4-fold moment
        cx, cy = xs.mean(), ys.mean()
        ph = np.arctan2(ys - cy, xs - cx); r = np.hypot(xs - cx, ys - cy)
        z = np.sum(r ** 4 * np.exp(4j * ph))
        a = np.angle(z) / 4.0 + np.pi / 4  # corners of square at 45deg from edges
    a = (a + np.pi / 4) % (np.pi / 2) - np.pi / 4
    return float(a)


def wrist_cube_mask(img, color):
    m = color_mask(img, color)
    im = img.astype(np.int16)
    # keep the brightest face (top face when looking down)
    ch = {'red': 0, 'green': 1, 'blue': 2}[color]
    if m.sum() > 0:
        vals = im[..., ch][m]
        thr = max(vals.max() - 35, 0)
        m = m & (im[..., ch] >= thr)
    return m


def largest_component(mask):
    lab, n = _label(mask)
    if n == 0:
        return mask
    sizes = [(lab == i).sum() for i in range(1, n + 1)]
    return lab == (1 + int(np.argmax(sizes)))

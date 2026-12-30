"""RGB-only perception for VideoUnmask using the fixed front camera.

All geometry uses the front camera calibration (identical in all 25 demos) and
ray-plane intersection, so no depth decoding is required.
"""
import numpy as np

FRONT_K = np.array([[128.0, 0.0, 128.0], [0.0, 128.0, 128.0], [0.0, 0.0, 1.0]])
FRONT_E = np.array([[0.0, 1.0, 0.0, 0.0],
                    [0.8944271802902222, 0.0, -0.44721364974975586, -0.08944264054298401],
                    [-0.4472137689590454, 0.0, -0.8944271802902222, 0.49193501472473145]])

CUBE_Z = 0.027        # mean height of visible cube surface
MERGE_DIST = 0.045
SPLIT = False
CONT_Z = 0.06         # effective height for container pixels (validated on demos)
# mean (expert grasp - estimate) on demos, metres
CONT_OFFSET = np.array([-0.004, 0.003])


def set_calibration(K=None, E=None):
    global FRONT_K, FRONT_E
    if K is not None:
        FRONT_K = np.asarray(K, float).reshape(3, 3)
    if E is not None:
        E = np.asarray(E, float)
        FRONT_E = E.reshape(-1, 4)[:3]


def ray_plane(u, v, z):
    K, E = FRONT_K, FRONT_E
    R, t = E[:, :3], E[:, 3]
    C = -R.T @ t
    dirc = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1)
    dw = dirc @ R
    s = (z - C[2]) / dw[..., 2]
    return C + s[..., None] * dw


def color_masks(img):
    im = img.astype(int)
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    return {
        'red': (r > 120) & (g < 70) & (b < 70),
        'green': (g > 120) & (r < 90) & (b < 90),
        'blue': (b > 120) & (r < 70) & (g < 70),
    }


def white_mask(img, strict=False):
    im = img.astype(int)
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    if strict:
        m = (r > 170) & (g > 170) & (b > 170) & (np.abs(r - b) < 40)
    else:
        mx = np.maximum(np.maximum(r, g), b)
        mn = np.minimum(np.minimum(r, g), b)
        m = (mn > 125) & (mx - mn < 30)
    m[:28] = False
    return m


def _label(mask):
    try:
        from scipy import ndimage
        return ndimage.label(mask)
    except Exception:
        return _label_py(mask)


def _label_py(mask):
    H, W = mask.shape
    lab = np.zeros((H, W), int)
    n = 0
    for y in range(H):
        for x in range(W):
            if mask[y, x] and lab[y, x] == 0:
                n += 1
                stack = [(y, x)]
                lab[y, x] = n
                while stack:
                    cy, cx = stack.pop()
                    for dy in (-1, 0, 1):
                        for dx in (-1, 0, 1):
                            ny, nx = cy + dy, cx + dx
                            if 0 <= ny < H and 0 <= nx < W and mask[ny, nx] and lab[ny, nx] == 0:
                                lab[ny, nx] = n
                                stack.append((ny, nx))
    return lab, n


def _dilate(mask, it):
    m = mask.copy()
    for _ in range(it):
        p = np.pad(m, 1)
        m = (p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
             | p[:-2, :-2] | p[:-2, 2:] | p[2:, :-2] | p[2:, 2:])
    return m


def cubes_in_frame(img, min_px=15):
    out = {}
    for c, m in color_masks(img).items():
        m = m.copy()
        m[:28] = False
        lab, n = _label(m)
        best = None
        for k in range(1, n + 1):
            vs, us = np.nonzero(lab == k)
            if len(us) >= min_px and (best is None or len(us) > len(best[0])):
                best = (us, vs)
        if best is not None:
            us, vs = best
            P = ray_plane(us.astype(float), vs.astype(float), CUBE_Z)
            out[c] = dict(xy=P[:, :2].mean(0), n=len(us), uv=(float(us.mean()), float(vs.mean())))
    return out


def rect_yaw(xy):
    c = xy - xy.mean(0)
    best = None
    for a in np.linspace(0, np.pi / 2, 91)[:-1]:
        ca, sa = np.cos(a), np.sin(a)
        p = c @ np.array([[ca, -sa], [sa, ca]])
        area = np.ptp(p[:, 0]) * np.ptp(p[:, 1])
        if best is None or area < best[0]:
            best = (area, a)
    a = best[1]
    if a > np.pi / 4:
        a -= np.pi / 2
    return float(a)


def _kmeans(X, k, iters=20):
    idx = np.linspace(0, len(X) - 1, k).astype(int)
    order = np.argsort(X[:, 0] + X[:, 1])
    C = X[order[idx]].copy()
    for _ in range(iters):
        d = ((X[:, None, :] - C[None]) ** 2).sum(-1)
        a = d.argmin(1)
        for j in range(k):
            if np.any(a == j):
                C[j] = X[a == j].mean(0)
    return a


def containers_in_frame(img, min_px=40, exclude=None, z=None):
    """Return list of dict(xy, yaw, n, uv). `exclude`: optional bool mask of pixels to ignore."""
    z = CONT_Z if z is None else z
    loose = white_mask(img)
    strict = white_mask(img, strict=True)
    if exclude is not None:
        loose &= ~exclude
        strict &= ~exclude
    lab, n = _label(_dilate(loose, 1))
    out, raw = [], []
    for k in range(1, n + 1):
        comp = lab == k
        if (comp & loose).sum() < 10:
            continue
        sel = comp & strict
        if sel.sum() < 8:
            sel = comp & loose
        vs, us = np.nonzero(sel)
        Q = ray_plane(us.astype(float), vs.astype(float), z)[:, :2]
        groups = [(Q, us, vs)]
        if SPLIT and np.ptp(Q, 0).max() > 0.09:  # two touching containers
            a = _kmeans(Q, 2)
            groups = [(Q[a == j], us[a == j], vs[a == j]) for j in range(2) if np.sum(a == j) >= 15]
        raw.extend(groups)
    # merge fragments of one container (split by a shaded band)
    merged = True
    while merged:
        merged = False
        for i in range(len(raw)):
            for j in range(i + 1, len(raw)):
                if np.linalg.norm(raw[i][0].mean(0) - raw[j][0].mean(0)) < MERGE_DIST:
                    raw[i] = tuple(np.concatenate([raw[i][q], raw[j][q]]) for q in range(3))
                    del raw[j]
                    merged = True
                    break
            if merged:
                break
    for G, gu, gv in raw:
        if len(G) < min_px:
            continue
        out.append(dict(xy=G.mean(0) + CONT_OFFSET, yaw=rect_yaw(G), n=int(len(G)),
                        uv=(float(gu.mean()), float(gv.mean())),
                        ext=[float(x) for x in np.ptp(G, 0)]))
    return out


def match_container(cube_xy, containers, used=()):
    best, bd = None, 1e9
    for i, c in enumerate(containers):
        if i in used:
            continue
        d = float(np.linalg.norm(c['xy'] - cube_xy))
        if d < bd:
            best, bd = i, d
    return best, bd


def colored_near(img, xy, radius=0.05):
    """Which cube colours are visible near world xy (for verifying a reveal)."""
    res = {}
    for c, info in cubes_in_frame(img, min_px=6).items():
        res[c] = float(np.linalg.norm(info['xy'] - xy))
    return {c: d for c, d in res.items() if d < radius}


# ---------------- wrist camera (rigidly mounted on the TCP) ----------------
WRIST_K = np.array([[128.0, 0.0, 128.0], [0.0, 128.0, 128.0], [0.0, 0.0, 1.0]])
WRIST_REL_T = np.array([0.0465, -0.02, -0.0674])   # camera centre in TCP frame
WRIST_REL_R = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # Rz(+90deg)


def tcp_rot(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def wrist_ray_plane(u, v, z, tcp_pos, tcp_R):
    Rc = tcp_R @ WRIST_REL_R
    C = np.asarray(tcp_pos) + tcp_R @ WRIST_REL_T
    K = WRIST_K
    dirc = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1)
    dw = dirc @ Rc.T
    s = (z - C[2]) / dw[..., 2]
    return C + s[..., None] * dw


_GRIP = None


def gripper_mask():
    global _GRIP
    if _GRIP is None:
        import os
        try:
            _GRIP = _dilate(np.load(os.path.join(os.path.dirname(__file__), 'wrist_gripper_mask.npy')), 3)
        except Exception:
            _GRIP = np.zeros((256, 256), bool)
            _GRIP[190:, :70] = True
            _GRIP[190:, 220:] = True
    return _GRIP


def wrist_container(img, tcp_pos, tcp_R, guess_xy, z=0.072, max_dev=0.03):
    """Refine a container's xy/yaw from a top-down wrist image. Returns dict or None."""
    strict = white_mask(img, strict=True)
    loose = white_mask(img)
    if img.shape[:2] == (256, 256):
        g = gripper_mask()
        strict &= ~g
        loose &= ~g
    lab, n = _label(_dilate(loose, 1))
    best = None
    for k in range(1, n + 1):
        comp = lab == k
        sel = comp & strict
        if sel.sum() < 60:
            continue
        vs, us = np.nonzero(sel)
        Q = wrist_ray_plane(us.astype(float), vs.astype(float), z, tcp_pos, tcp_R)[:, :2]
        c = Q.mean(0)
        d = float(np.linalg.norm(c - guess_xy))
        ext = np.ptp(Q, 0)
        if d < max_dev and ext.max() < 0.09 and (best is None or d < best['d']):
            best = dict(xy=c, yaw=rect_yaw(Q), n=int(len(Q)), d=d, ext=[float(e) for e in ext])
    return best

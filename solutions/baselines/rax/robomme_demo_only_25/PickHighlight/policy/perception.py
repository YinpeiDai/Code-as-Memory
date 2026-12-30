"""Pure-numpy perception for PickHighlight (front camera is fixed)."""
import numpy as np

# Front camera calibration (identical in all 25 demos): world->camera [R|t], K.
FRONT_E = np.array([[0.0, 1.0, 0.0, 0.0],
                    [0.8944, 0.0, -0.4472, -0.0894],
                    [-0.4472, 0.0, -0.8944, 0.4919]])
FRONT_K = np.array([[128.0, 0, 128.0], [0, 128.0, 128.0], [0, 0, 1.0]])


def label(mask):
    """Connected components (4-neighbour). scipy if present, else BFS."""
    try:
        from scipy import ndimage
        lab, n = ndimage.label(mask)
        return lab, n
    except Exception:
        H, W = mask.shape
        lab = np.zeros((H, W), int); n = 0
        ys, xs = np.nonzero(mask)
        for y0, x0 in zip(ys, xs):
            if lab[y0, x0]:
                continue
            n += 1; stack = [(y0, x0)]; lab[y0, x0] = n
            while stack:
                y, x = stack.pop()
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    yy, xx = y + dy, x + dx
                    if 0 <= yy < H and 0 <= xx < W and mask[yy, xx] and not lab[yy, xx]:
                        lab[yy, xx] = n; stack.append((yy, xx))
        return lab, n


def color_masks(im):
    im = im.astype(int)
    out = {}
    for c, name in enumerate(('red', 'green', 'blue')):
        o = [j for j in range(3) if j != c]
        out[name] = (im[:, :, c] > 100) & (im[:, :, o[0]] < 45) & (im[:, :, o[1]] < 45)
    return out


def detect_cubes(im, min_px=6):
    """Return list of dicts {color, u, v, n} for saturated R/G/B blobs."""
    res = []
    for name, m in color_masks(im).items():
        lab, n = label(m)
        for i in range(1, n + 1):
            ys, xs = np.nonzero(lab == i)
            if len(ys) >= min_px:
                res.append(dict(color=name, u=float(xs.mean()), v=float(ys.mean()), n=int(len(ys)),
                                vmax=float(ys.max()), vmin=float(ys.min())))
    return res


def white_mask(im):
    im = im.astype(int)
    return (im.min(2) > 215) & (im.max(2) - im.min(2) < 12)


def highlight_score(im, cube, r_in=0, r_out=12):
    w = white_mask(im)
    H, W = w.shape
    yy, xx = np.mgrid[:H, :W]
    d = np.hypot(yy - cube['v'], xx - cube['u'])
    return int(w[(d >= r_in) & (d < r_out)].sum())


def pixel_ray(u, v, E=FRONT_E, K=FRONT_K):
    R = E[:, :3]; t = E[:, 3]
    cam_center = -R.T @ t
    d_cam = np.linalg.inv(K) @ np.array([u, v, 1.0])
    d = R.T @ d_cam
    return cam_center, d / np.linalg.norm(d)


def pixel_to_plane(u, v, z, E=FRONT_E, K=FRONT_K):
    c, d = pixel_ray(u, v, E, K)
    s = (z - c[2]) / d[2]
    return c + s * d


def project(p, E=FRONT_E, K=FRONT_K):
    pc = E[:, :3] @ np.asarray(p, float) + E[:, 3]
    uv = K @ pc
    return uv[:2] / uv[2]


# ---------------- wrist camera model (rigid w.r.t. the TCP, learned from demos) -------------
WRIST_P_REL = np.array([0.0465, -0.02, -0.0674])
WRIST_R_REL = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
WRIST_K = np.array([[128.0, 0, 128.0], [0, 128.0, 128.0], [0, 0, 1.0]])


def rotvec_to_matrix(rv):
    rv = np.asarray(rv, float)
    th = np.linalg.norm(rv)
    if th < 1e-9:
        return np.eye(3)
    k = rv / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def matrix_to_rotvec(R):
    c = (np.trace(R) - 1) / 2
    c = min(1.0, max(-1.0, c))
    th = np.arccos(c)
    if th < 1e-6:
        return np.zeros(3)
    if np.pi - th < 1e-3:
        # near pi: axis from diagonal
        B = (R + np.eye(3)) / 2
        i = int(np.argmax(np.diag(B)))
        ax = B[:, i] / np.sqrt(max(B[i, i], 1e-12))
        return ax * th
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(th))
    return w * th


def wrist_extrinsic(tcp_pos, tcp_R):
    Rwc = tcp_R @ WRIST_R_REL
    c = np.asarray(tcp_pos, float) + tcp_R @ WRIST_P_REL
    Rcw = Rwc.T
    return np.concatenate([Rcw, (-Rcw @ c)[:, None]], 1)


def yaw_of(R):
    """Yaw of the gripper (direction of tcp x-axis projected to the table)."""
    return float(np.arctan2(R[1, 0], R[0, 0]))


def square_angle(pts):
    """Orientation (rad, in [-pi/4, pi/4)) of a square point set by min bounding-box area."""
    pts = np.asarray(pts, float)
    pts = pts - pts.mean(0)
    best = None
    for a in np.deg2rad(np.arange(-45, 45, 1.0)):
        c, s = np.cos(a), np.sin(a)
        x = pts[:, 0] * c + pts[:, 1] * s
        y = -pts[:, 0] * s + pts[:, 1] * c
        area = (x.max() - x.min()) * (y.max() - y.min())
        if best is None or area < best[0]:
            best = (area, a)
    # refine
    a0 = best[1]
    for a in a0 + np.deg2rad(np.arange(-1, 1.01, 0.1)):
        c, s = np.cos(a), np.sin(a)
        x = pts[:, 0] * c + pts[:, 1] * s
        y = -pts[:, 0] * s + pts[:, 1] * c
        area = (x.max() - x.min()) * (y.max() - y.min())
        if area < best[0]:
            best = (area, a)
    a = best[1]
    return float((a + np.pi / 4) % (np.pi / 2) - np.pi / 4)


def wrap90(a):
    return float((a + np.pi / 4) % (np.pi / 2) - np.pi / 4)


def blob_pixels(im, color, u0=None, v0=None):
    m = color_masks(im)[color]
    lab, n = label(m)
    best = None
    for i in range(1, n + 1):
        ys, xs = np.nonzero(lab == i)
        if len(ys) < 20:
            continue
        if u0 is None:
            score = -len(ys)
        else:
            score = np.hypot(xs.mean() - u0, ys.mean() - v0)
        if best is None or score < best[0]:
            best = (score, xs, ys)
    return best


def top_face_pixels(im, xs, ys):
    """Brightest part of the blob ~ the top face (lit from above)."""
    im = im.astype(int)
    val = im[ys, xs].max(1)
    thr = np.percentile(val, 40)
    keep = val >= thr
    return xs[keep], ys[keep]

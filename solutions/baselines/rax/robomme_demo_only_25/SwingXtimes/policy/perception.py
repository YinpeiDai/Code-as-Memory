"""Front/wrist camera perception for SwingXtimes (pure numpy/cv2, no I/O)."""
import numpy as np
import cv2

# Static front camera calibration (identical in all 25 demos): world->cam (OpenCV).
FRONT_K = np.array([[128., 0., 128.], [0., 128., 128.], [0., 0., 1.]])
FRONT_E = np.array([[0., 1., 0., 0.],
                    [0.894427, 0., -0.447214, -0.089443],
                    [-0.447214, 0., -0.894427, 0.491935]])
WRIST_K = FRONT_K.copy()
# wrist camera pose in tcp frame (constant in demos)
T_TCP_WRIST = np.array([[0.0, -1.0, 0.0, 0.0465],
                        [1.0, 0.0, 0.0, -0.02],
                        [0.0, 0.0, 1.0, -0.0674],
                        [0, 0, 0, 1.0]])


def hsv(im):
    return cv2.cvtColor(im, cv2.COLOR_RGB2HSV)


def color_masks(im):
    h = hsv(im).astype(np.int32)
    H, S, V = h[..., 0], h[..., 1], h[..., 2]
    m = {}
    m['red'] = (((H <= 4) | (H >= 170)) & (S > 190) & (V > 60))
    m['green'] = ((H >= 40) & (H <= 85) & (S > 120) & (V > 50))
    m['blue'] = ((H >= 100) & (H <= 135) & (S > 120) & (V > 40))
    m['white'] = ((S < 60) & (V > 110))
    return m


def components(mask, min_area=8, row_min=0):
    mask = mask.copy()
    mask[:row_min] = False
    n, lab, stats, cents = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        a = stats[i, cv2.CC_STAT_AREA]
        if a < min_area:
            continue
        ys, xs = np.nonzero(lab == i)
        out.append(dict(area=int(a), u=float(xs.mean()), v=float(ys.mean()), xs=xs, ys=ys,
                        bbox=(int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))))
    out.sort(key=lambda c: -c['area'])
    return out


def backproject_depth(u, v, d_m, K, E):
    pc = d_m * np.linalg.inv(K) @ np.array([u, v, 1.0])
    R, t = E[:, :3], E[:, 3]
    return R.T @ (pc - t)


def ray_plane(u, v, z, K, E):
    """Intersect pixel ray with world plane Z=z."""
    R, t = E[:, :3], E[:, 3]
    c = -R.T @ t
    d = R.T @ (np.linalg.inv(K) @ np.array([u, v, 1.0]))
    s = (z - c[2]) / d[2]
    return c + s * d


def project(p, K, E):
    pc = E[:, :3] @ np.asarray(p) + E[:, 3]
    uv = K @ pc
    return uv[:2] / uv[2], pc[2]


def quat_wxyz_to_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def axang_to_R(r):
    r = np.asarray(r, float)
    th = np.linalg.norm(r)
    if th < 1e-9:
        return np.eye(3)
    k = r / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def R_to_axang(Rm):
    c = (np.trace(Rm) - 1) / 2
    c = np.clip(c, -1, 1)
    th = np.arccos(c)
    if th < 1e-6:
        return np.zeros(3)
    if np.pi - th < 1e-3:
        # near pi: axis from diagonal
        A = (Rm + np.eye(3)) / 2
        k = np.sqrt(np.clip(np.diag(A), 0, None))
        i = int(np.argmax(k))
        k[i] = k[i]
        for j in range(3):
            if j != i:
                k[j] = A[i, j] / k[i] if k[i] > 1e-9 else 0
        k = k / np.linalg.norm(k)
        return k * th
    w = np.array([Rm[2, 1] - Rm[1, 2], Rm[0, 2] - Rm[2, 0], Rm[1, 0] - Rm[0, 1]]) / (2 * np.sin(th))
    return w * th


def tcp_yaw(Rm):
    """Yaw of tcp x-axis in world xy."""
    return float(np.arctan2(Rm[1, 0], Rm[0, 0]))


def wrist_extrinsic(pos, Rm):
    T = np.eye(4)
    T[:3, :3] = Rm
    T[:3, 3] = pos
    Tw = T @ T_TCP_WRIST
    return np.linalg.inv(Tw)[:3]


def wrap90(a):
    """wrap angle to [-pi/4, pi/4)."""
    return (a + np.pi / 4) % (np.pi / 2) - np.pi / 4


def wrap_pi(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def cube_from_wrist(im, color, pos, Rm, z_top=0.04, min_area=40):
    """Locate the cube top face in the wrist image; returns (xy_center, yaw_world mod 90, info) or None."""
    ms = color_masks(im)
    comps = components(ms[color], min_area=min_area)
    if not comps:
        return None
    E = wrist_extrinsic(pos, Rm)
    best = None
    for c in comps:
        pts = np.array([ray_plane(x, y, z_top, WRIST_K, E)[:2] for x, y in zip(c['xs'], c['ys'])], np.float32)
        rect = cv2.minAreaRect(pts)
        (cx, cy), (w, h), ang = rect
        side = np.sqrt(max(w * h, 1e-9))
        if best is None or c['area'] > best[3]['area']:
            # yaw from rect angle in world xy
            best = (np.array([cx, cy]), wrap90(np.deg2rad(ang)), side, c, (w, h))
    return best


def rpy_to_R(v):
    """Extrinsic xyz Euler (the demo h5 'tcp' convention): R = Rz(y) Ry(p) Rx(r)."""
    r, p, y = v
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rzm = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rzm @ Ry @ Rx

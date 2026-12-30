"""Pure geometry / perception helpers (numpy only; cv2 optional)."""
import math
import numpy as np

try:
    import cv2  # noqa
except Exception:  # pragma: no cover
    cv2 = None

# ---- static front camera (identical in all 25 demos) ----
FRONT_K = np.array([[128.0, 0, 128.0], [0, 128.0, 128.0], [0, 0, 1.0]])
FRONT_R = np.array([[0.0, 1.0, 0.0], [0.8944, 0.0, -0.4472], [-0.4472, 0.0, -0.8944]])  # world->cam
FRONT_T = np.array([0.0, -0.0894, 0.4919])
FRONT_C = -FRONT_R.T @ FRONT_T
# wrist camera relative to TCP (tcp frame)
WRIST_OFF = np.array([0.0465, -0.02, -0.0674])
WRIST_M = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # R_c2w = R_tcp @ M
WRIST_K = FRONT_K

CUBE_PLANE_Z = 0.015
CUBE_BIAS = np.array([0.0017, -0.0024])
BUTTON_PLANE_Z = 0.02
BUTTON_BIAS = np.array([0.0245, -0.0021])
WRIST_BLOB_Z = 0.07
WRIST_BLOB_BIAS = np.array([0.008, 0.002])


# ---- rotations ----
def rotvec_to_mat(v):
    v = np.asarray(v, float)
    th = np.linalg.norm(v)
    if th < 1e-9:
        return np.eye(3)
    k = v / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * Kx + (1 - math.cos(th)) * Kx @ Kx


def mat_to_rotvec(R):
    R = np.asarray(R, float)
    c = (np.trace(R) - 1) / 2
    c = min(1.0, max(-1.0, c))
    th = math.acos(c)
    if th < 1e-7:
        return np.zeros(3)
    if th > math.pi - 1e-4:
        # near pi: axis from diagonal
        A = (R + np.eye(3)) / 2
        i = int(np.argmax(np.diag(A)))
        k = A[:, i] / math.sqrt(max(A[i, i], 1e-12))
        return k / np.linalg.norm(k) * th
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * math.sin(th))
    return w * th


def Rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def Ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def Rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def euler_xyz_to_mat(e):
    # scipy 'xyz' (extrinsic): R = Rz(c) Ry(b) Rx(a)
    return Rz(e[2]) @ Ry(e[1]) @ Rx(e[0])


def yaw_of(R):
    return math.atan2(R[1, 0], R[0, 0])


def wrap_pi(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def wrap90(a):
    return (a + math.pi / 4) % (math.pi / 2) - math.pi / 4


def down_pose(yaw):
    return Rz(yaw) @ Rx(math.pi)


# ---- front camera ----
def front_ray_plane(u, v, z):
    d = FRONT_R.T @ np.array([(u - FRONT_K[0, 2]) / FRONT_K[0, 0], (v - FRONT_K[1, 2]) / FRONT_K[1, 1], 1.0])
    s = (z - FRONT_C[2]) / d[2]
    return FRONT_C + s * d


def front_project(p):
    q = FRONT_R @ np.asarray(p, float) + FRONT_T
    return np.array([FRONT_K[0, 0] * q[0] / q[2] + FRONT_K[0, 2], FRONT_K[1, 1] * q[1] / q[2] + FRONT_K[1, 2]])


# ---- wrist camera ----
def wrist_cam(pos, R_tcp):
    return np.asarray(pos, float) + R_tcp @ WRIST_OFF, R_tcp @ WRIST_M


def wrist_project(pos, R_tcp, p):
    C, Rc = wrist_cam(pos, R_tcp)
    q = Rc.T @ (np.asarray(p, float) - C)
    return np.array([128 + 128 * q[0] / q[2], 128 + 128 * q[1] / q[2]])


def wrist_ray_plane(pos, R_tcp, u, v, z):
    C, Rc = wrist_cam(pos, R_tcp)
    d = Rc @ np.array([(u - 128) / 128.0, (v - 128) / 128.0, 1.0])
    s = (z - C[2]) / d[2]
    return C + s * d


# ---- segmentation ----
def color_masks(rgb):
    r = rgb[..., 0].astype(int)
    g = rgb[..., 1].astype(int)
    b = rgb[..., 2].astype(int)
    return {
        'red': (r > 120) & (g < 60) & (b < 60),
        'green': (g > 120) & (r < 80) & (b < 80),
        'blue': (b > 120) & (r < 60) & (g < 60),
    }


def rgb_to_sv(rgb):
    x = rgb.astype(np.float32)
    mx = x.max(-1)
    mn = x.min(-1)
    s = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6) * 255.0, 0)
    return s, mx


def white_mask(rgb):
    s, v = rgb_to_sv(rgb)
    return (s < 60) & (v > 120)


def components(mask):
    """Return list of (area, (cu, cv), pixel_index_arrays (vs, us))."""
    mask = mask.astype(np.uint8)
    out = []
    if cv2 is not None:
        n, lab, st, cen = cv2.connectedComponentsWithStats(mask)
        for j in range(1, n):
            vs, us = np.nonzero(lab == j)
            out.append((int(st[j, 4]), (float(cen[j][0]), float(cen[j][1])), (vs, us)))
        return out
    # fallback BFS
    H, W = mask.shape
    seen = np.zeros_like(mask, bool)
    for v0 in range(H):
        for u0 in range(W):
            if mask[v0, u0] and not seen[v0, u0]:
                stack = [(v0, u0)]
                seen[v0, u0] = True
                pts = []
                while stack:
                    v, u = stack.pop()
                    pts.append((v, u))
                    for dv, du in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        vv, uu = v + dv, u + du
                        if 0 <= vv < H and 0 <= uu < W and mask[vv, uu] and not seen[vv, uu]:
                            seen[vv, uu] = True
                            stack.append((vv, uu))
                a = np.array(pts)
                out.append((len(pts), (float(a[:, 1].mean()), float(a[:, 0].mean())), (a[:, 0], a[:, 1])))
    return out


def min_area_angle(us, vs):
    """Angle (rad) of a side of the min-area rectangle around points, in image (u,v) coords."""
    pts = np.stack([us, vs], 1).astype(np.float32)
    if cv2 is not None:
        rect = cv2.minAreaRect(pts)
        return math.radians(rect[2]), rect[1]
    best = None
    c = pts.mean(0)
    p = pts - c
    for deg in np.arange(0, 90, 0.5):
        a = math.radians(deg)
        rot = p @ np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        w = rot[:, 0].max() - rot[:, 0].min()
        h = rot[:, 1].max() - rot[:, 1].min()
        if best is None or w * h < best[0]:
            best = (w * h, a, (w, h))
    return best[1], best[2]


# ---- detectors ----
def detect_cubes(front_rgb, min_px=20):
    """color -> dict(xy, px, uv) using largest component of each color."""
    res = {}
    for c, m in color_masks(front_rgb).items():
        m = m.copy()
        m[:30] = False  # robot region at top
        comps = [cc for cc in components(m) if cc[0] >= min_px]
        if not comps:
            continue
        comps.sort(key=lambda cc: -cc[0])
        area, (u, v), _ = comps[0]
        p = front_ray_plane(u, v, CUBE_PLANE_Z)
        xy = p[:2] - CUBE_BIAS
        res[c] = {'xy': xy, 'px': area, 'uv': (u, v)}
    return res


def detect_button(front_rgb):
    m = white_mask(front_rgb)
    m[:35] = False
    comps = [cc for cc in components(m) if 60 <= cc[0] <= 1500 and cc[1][1] > 35]
    if not comps:
        return None
    # farthest from the camera (smallest v) is the button
    comps.sort(key=lambda cc: cc[1][1])
    area, (u, v), _ = comps[0]
    p = front_ray_plane(u, v, BUTTON_PLANE_Z)
    xy = p[:2] - BUTTON_BIAS
    return {'xy': xy, 'px': area, 'uv': (u, v)}


def front_white_blobs(front_rgb):
    m = white_mask(front_rgb)
    m[:35] = False
    out = []
    for area, (u, v), _ in components(m):
        if area < 60:
            continue
        out.append({'px': area, 'uv': (u, v), 'xy': front_ray_plane(u, v, 0.04)[:2]})
    return out


def wrist_container(wrist_rgb, pos, R_tcp, target_xy, max_px_dist=40):
    """Find the white blob nearest the projected target; return yaw (world, mod 90) and xy estimate."""
    m = white_mask(wrist_rgb)
    pu = wrist_project(pos, R_tcp, np.array([target_xy[0], target_xy[1], WRIST_BLOB_Z]))
    comps = [cc for cc in components(m) if cc[0] >= 200]
    if not comps:
        return None
    comps.sort(key=lambda cc: math.hypot(cc[1][0] - pu[0], cc[1][1] - pu[1]))
    area, (u, v), (vs, us) = comps[0]
    dist = math.hypot(u - pu[0], v - pu[1])
    if dist > max_px_dist:
        return {'ok': False, 'dist': dist, 'pu': pu.tolist(), 'area': area}
    ang, size = min_area_angle(us, vs)
    du, dv = math.cos(ang), math.sin(ang)
    Rc = wrist_cam(pos, R_tcp)[1]
    wd = Rc @ np.array([du, dv, 0.0])
    yaw = wrap90(math.atan2(wd[1], wd[0]))
    p = wrist_ray_plane(pos, R_tcp, u, v, WRIST_BLOB_Z)
    xy = p[:2] - WRIST_BLOB_BIAS
    touches_edge = bool(us.min() <= 1 or vs.min() <= 1 or us.max() >= 254 or vs.max() >= 254)
    return {'ok': True, 'yaw': yaw, 'xy': xy, 'area': area, 'dist': dist, 'size': [float(size[0]), float(size[1])],
            'edge': touches_edge, 'uv': (u, v), 'pu': pu.tolist()}

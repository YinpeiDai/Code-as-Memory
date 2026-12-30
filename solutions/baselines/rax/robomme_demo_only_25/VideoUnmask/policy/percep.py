"""Pure perception helpers (numpy/cv2), shared by controller and offline tests."""
import numpy as np
import cv2

# Static front camera (identical across all 25 demos): K and world->camera extrinsic.
FRONT_K = np.array([[128., 0, 128.], [0, 128., 128.], [0, 0, 1]])
FRONT_E = np.array([[0., 1., 0., 0.],
                    [0.894427, 0., -0.447214, -0.0894427],
                    [-0.447214, 0., -0.894427, 0.491935]])

def hsv(img):
    return cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_RGB2HSV)

def color_masks(img):
    """Saturated red/green/blue cube masks."""
    im = img.astype(int); r, g, b = im[..., 0], im[..., 1], im[..., 2]
    m = {}
    m['red'] = (r > 120) & (r > 2.2 * g + 20) & (r > 2.2 * b + 20)
    m['green'] = (g > 90) & (g > 1.6 * r + 20) & (g > 1.6 * b + 20)
    m['blue'] = (b > 90) & (b > 1.6 * r + 20) & (b > 1.4 * g + 20)
    return m

def blobs(mask, min_area=4):
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    out = []
    for i in range(1, n):
        a = stats[i, cv2.CC_STAT_AREA]
        if a >= min_area:
            out.append({'area': int(a), 'u': float(cent[i][0]), 'v': float(cent[i][1]),
                        'bbox': [int(x) for x in stats[i, :4]], 'label': i})
    return out, lab

def find_cubes(img, min_area=6):
    """Return {color: (u, v, area)} of the largest blob of each cube colour."""
    res = {}
    for c, m in color_masks(img).items():
        bl, _ = blobs(m, min_area)
        if bl:
            b = max(bl, key=lambda x: x['area'])
            res[c] = (b['u'], b['v'], b['area'], b['bbox'])
    return res

def white_mask(img):
    h = hsv(img); s = h[..., 1].astype(int); v = h[..., 2].astype(int)
    return (s < 45) & (v > 150)

def ray_plane(u, v, z, K=FRONT_K, E=FRONT_E):
    R = E[:, :3]; t = E[:, 3]
    d_cam = np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0])
    c = -R.T @ t; d = R.T @ d_cam
    s = (z - c[2]) / d[2]
    return c + s * d

def project(p, K=FRONT_K, E=FRONT_E):
    pc = E[:, :3] @ np.asarray(p, float) + E[:, 3]
    return np.array([K[0, 0] * pc[0] / pc[2] + K[0, 2], K[1, 1] * pc[1] / pc[2] + K[1, 2]])

def find_containers_front(img, min_area=40, vmax=200):
    """White container blobs in front image, restricted to rows below the robot base region."""
    m = white_mask(img)
    m[:30, :] = False  # robot base / back wall
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    bl, lab = blobs(m, min_area)
    return [b for b in bl if b['v'] < vmax], lab

# Wrist camera at the home pose during the conditioning video (identical across demos).
WRIST_K = FRONT_K.copy()
WRIST_E_HOME = np.array([[9.2236e-05, -1.0, -1.4671e-07, 0.0200024],
                         [-1.0, -9.2236e-05, 9.6440e-05, -0.0140567],
                         [-9.6440e-05, 1.3782e-07, -1.0, 0.5884976]])
CUBE_Z = 0.022

CONT_TOP_Z = 0.075

def wrap90(a):
    return (a + np.pi / 4) % (np.pi / 2) - np.pi / 4

def window_pixels(xy, half=11, z=CONT_TOP_Z, stride=1):
    """Front-image pixels around the projection of a container top centre at xy."""
    uc, vc = project([xy[0], xy[1], z])
    us = np.arange(int(round(uc)) - half, int(round(uc)) + half + 1, stride)
    vs = np.arange(int(round(vc)) - half, int(round(vc)) + half + 1, stride)
    px = [(int(u), int(v)) for v in vs for u in us if 0 <= u < 256 and 0 <= v < 256]
    return px

def container_from_points(pts, xy, radius=0.04, zmin=0.068, zmax=0.09):
    """pts: Nx3 world points. Returns (cx, cy, yaw, n, w, h) or None."""
    pts = np.asarray([p for p in pts if p is not None], float).reshape(-1, 3)
    if len(pts) == 0:
        return None
    d = np.linalg.norm(pts[:, :2] - np.asarray(xy)[None], axis=1)
    sel = pts[(d < radius) & (pts[:, 2] > zmin) & (pts[:, 2] < zmax)]
    if len(sel) < 6:
        return None
    (cx, cy), (w, h), ang = cv2.minAreaRect(sel[:, :2].astype(np.float32))
    return float(cx), float(cy), float(wrap90(np.deg2rad(ang))), int(len(sel)), float(w), float(h)

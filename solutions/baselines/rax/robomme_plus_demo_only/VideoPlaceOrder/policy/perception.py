"""Pure perception helpers for VideoPlaceOrder (numpy/scipy only)."""
import numpy as np
from scipy import ndimage

# Fixed front camera (identical in all 25 demos); world->camera OpenCV [R|t].
FRONT_K = np.array([[128.0, 0, 128.0], [0, 128.0, 128.0], [0, 0, 1.0]])
FRONT_E = np.array([[0.0, 1.0, 0.0, 0.0],
                    [0.8944, 0.0, -0.4472, -0.0894],
                    [-0.4472, 0.0, -0.8944, 0.4919]])


def set_front_calibration(K=None, E=None):
    global FRONT_K, FRONT_E
    if K is not None:
        FRONT_K = np.asarray(K, float).reshape(3, 3)
    if E is not None:
        E = np.asarray(E, float)
        if E.shape == (4, 4):
            E = E[:3]
        FRONT_E = E.reshape(3, 4)


def project(X, K=None, E=None):
    K = FRONT_K if K is None else K
    E = FRONT_E if E is None else E
    c = E[:, :3] @ np.asarray(X, float) + E[:, 3]
    p = K @ c
    return p[:2] / p[2]


def pixel_to_plane(u, v, z=0.0, K=None, E=None):
    """Intersect the ray of pixel (u,v) with world plane Z=z."""
    K = FRONT_K if K is None else K
    E = FRONT_E if E is None else E
    R, t = E[:, :3], E[:, 3]
    d_cam = np.linalg.inv(K) @ np.array([u, v, 1.0])
    C = -R.T @ t
    d = R.T @ d_cam
    s = (z - C[2]) / d[2]
    return C + s * d


def color_masks(img):
    im = img.astype(np.int16)
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    m = {}
    m['red'] = (r > 70) & (g * 4 < r) & (b * 4 < r)
    m['green'] = (g > 70) & (r * 3 < g) & (b * 3 < g)
    m['blue'] = (b > 70) & (r * 3 < b) & (g * 3 < b)
    m['purple'] = (b - g > 45) & (r - g > 20) & (b > 90)   # lighting-robust (hard-demo coloured light)
    return m


def blobs(mask, min_area, dilate=0):
    if dilate:
        mk = ndimage.binary_dilation(mask, iterations=dilate)
    else:
        mk = mask
    lab, n = ndimage.label(mk)
    out = []
    for i in range(1, n + 1):
        sel = (lab == i) & mask
        a = int(sel.sum())
        if a < min_area:
            continue
        vs, us = np.nonzero(sel)
        out.append(dict(u=float(us.mean()), v=float(vs.mean()), area=a,
                        umin=int(us.min()), umax=int(us.max()), vmin=int(vs.min()), vmax=int(vs.max())))
    return out


def detect_targets(img, min_area=15):
    m = color_masks(img)['purple']
    bl = blobs(m, min_area, dilate=2)
    for b in bl:
        b['world'] = pixel_to_plane(b['u'], b['v'], 0.0).tolist()
    return bl


def detect_cubes(img, color, min_area=12):
    m = color_masks(img)[color]
    bl = blobs(m, min_area, dilate=1)
    for b in bl:
        # cube centre ~ 0.02 m above the table; top face centroid dominates
        b['world'] = pixel_to_plane(b['u'], b['v'], 0.03).tolist()
    return bl


def cube_top_from_wrist(img, color, tcp_pos, R_tcp, top_z=0.04, min_area=30):
    """Locate the instructed cube in a wrist image; return world centre of the top face and
    the cube yaw (mod pi/2) from back-projected top-face pixels.  None if not seen."""
    from geometry import wrist_pixel_to_plane
    m = color_masks(img)[color]
    bl = blobs(m, min_area, dilate=1)
    if not bl:
        return None
    # choose blob whose plane point is nearest to the point under the TCP
    best = None
    for b in bl:
        w = wrist_pixel_to_plane(b['u'], b['v'], top_z, tcp_pos, R_tcp)
        if w is None:
            continue
        d = np.hypot(w[0] - tcp_pos[0], w[1] - tcp_pos[1])
        if best is None or d < best[0]:
            best = (d, b, w)
    if best is None:
        return None
    _, b, _ = best
    # top face = brightest pixels of the blob (side faces are shaded)
    im = img.astype(np.int16)
    ch = {'red': 0, 'green': 1, 'blue': 2}[color]
    sel = np.zeros(m.shape, bool)
    sel[b['vmin']:b['vmax'] + 1, b['umin']:b['umax'] + 1] = True
    sel &= m
    vals = im[..., ch][sel]
    if vals.size < 10:
        return None
    thr = max(vals.max() - 25, np.percentile(vals, 40))
    top = sel & (im[..., ch] >= thr)
    vs, us = np.nonzero(top)
    if len(us) < 10:
        vs, us = np.nonzero(sel)
    pts = []
    for u, v in zip(us, vs):
        w = wrist_pixel_to_plane(u + 0.5 - 0.5, v, top_z, tcp_pos, R_tcp)
        if w is not None:
            pts.append(w[:2])
    if len(pts) < 10:
        return None
    pts = np.array(pts)
    c = pts.mean(0)
    # yaw mod 90deg: maximise 4-fold symmetric moment of the boundary-ish point cloud
    d = pts - c
    ang = np.arctan2(d[:, 1], d[:, 0])
    rr = np.hypot(d[:, 0], d[:, 1])
    wgt = rr ** 2
    z4 = np.sum(wgt * np.exp(4j * ang))
    # square corners lie at yaw+45deg (+k*90): corners dominate rr^2-weighted 4th harmonic
    yaw = (np.angle(z4) / 4.0) - np.pi / 4
    yaw = (yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4
    return dict(center=[float(c[0]), float(c[1]), top_z], yaw=float(yaw), npts=int(len(pts)),
                u=b['u'], v=b['v'], area=b['area'], blob_count=len(bl))


def targets_from_wrist(img, tcp_pos, R_tcp, plane_z=0.005, min_area=25):
    """Purple target blobs in a wrist image back-projected to the table plane."""
    from geometry import wrist_pixel_to_plane
    m = color_masks(img)['purple']
    out = []
    for b in blobs(m, min_area, dilate=2):
        # skip blobs cut by the image border (centroid biased)
        cut = b['umin'] <= 1 or b['vmin'] <= 1 or b['umax'] >= 254 or b['vmax'] >= 254
        w = wrist_pixel_to_plane(b['u'], b['v'], plane_z, tcp_pos, R_tcp)
        if w is None:
            continue
        b['world'] = w.tolist()
        b['cut'] = bool(cut)
        out.append(b)
    return out

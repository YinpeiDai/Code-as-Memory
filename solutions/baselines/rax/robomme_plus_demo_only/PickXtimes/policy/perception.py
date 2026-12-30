"""Colour segmentation and object localisation (numpy only)."""
import numpy as np

FRONT_K = np.array([[128.0, 0, 128.0], [0, 128.0, 128.0], [0, 0, 1.0]])
FRONT_EXT = np.array([[0.0, 1.0, 0.0, 0.0],
                      [0.894427, 0.0, -0.447214, -0.089443],
                      [-0.447214, 0.0, -0.894427, 0.491935]])  # world->cv camera
WRIST_IN_TCP_P = np.array([0.0465, -0.02, -0.0674])
WRIST_IN_TCP_R = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def masks(rgb):
    im = rgb.astype(np.int32)
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    out = {
        'red': (r > 80) & (g < 0.3 * r) & (b < 0.3 * r),
        'green': (g > r + 40) & (g > b + 40),
        'blue': (b > r + 40) & (b > g + 20) & (r < 0.5 * b),
        'purple': (r > 120) & (b > 150) & (g < 0.8 * b) & (b > r - 30),
        'yellow': (r > 120) & (g > 120) & (b < 0.45 * g) & (np.abs(r - g) < 0.25 * r),
        # the button renders in exactly neutral greys; table textures (marble) are only near-neutral
        'white': (r > 200) & (np.abs(r - g) <= 2) & (np.abs(g - b) <= 2) & (np.abs(r - b) <= 2),
        'grey': (r > 90) & (r <= 200) & (np.abs(r - g) <= 2) & (np.abs(g - b) <= 2) & (np.abs(r - b) <= 2),
    }
    return out


def components(mask, min_size=1):
    """4-connected components -> list of arrays of (v,u) pixel coords, largest first."""
    H, W = mask.shape
    lab = np.zeros((H, W), np.int32)
    comps = []
    pts = np.argwhere(mask)
    n = 0
    for v0, u0 in pts:
        if lab[v0, u0]:
            continue
        n += 1
        stack = [(v0, u0)]
        lab[v0, u0] = n
        cur = []
        while stack:
            v, u = stack.pop()
            cur.append((v, u))
            for dv, du in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                a, b2 = v + dv, u + du
                if 0 <= a < H and 0 <= b2 < W and mask[a, b2] and not lab[a, b2]:
                    lab[a, b2] = n
                    stack.append((a, b2))
        if len(cur) >= min_size:
            comps.append(np.array(cur))
    comps.sort(key=len, reverse=True)
    return comps


def dilate(mask, r=1):
    m = mask.copy()
    for _ in range(r):
        n = m.copy()
        n[1:] |= m[:-1]; n[:-1] |= m[1:]; n[:, 1:] |= m[:, :-1]; n[:, :-1] |= m[:, 1:]
        m = n
    return m


def sample_pixels(comp, k=32, rng=None):
    if len(comp) <= k:
        return comp
    idx = np.linspace(0, len(comp) - 1, k).astype(int)
    return comp[idx]


def ray_plane_front(u, v, z):
    """Intersect the front-camera pixel ray with the horizontal plane at height z."""
    R = FRONT_EXT[:, :3]; t = FRONT_EXT[:, 3]
    C = -R.T @ t
    d = R.T @ np.array([(u - 128.0) / 128.0, (v - 128.0) / 128.0, 1.0])
    s = (z - C[2]) / d[2]
    return C + s * d


def detect_front(rgb, robot_exclude=True):
    """Pixel-level detections in the front image: dict name -> list of components."""
    M = masks(rgb)
    H, W = M['red'].shape
    excl = np.zeros((H, W), bool)
    if robot_exclude:
        excl[:28, 100:156] = True  # robot base at the top centre in the home pose
    res = {}
    for c in ('red', 'green', 'blue', 'yellow'):
        res[c] = [p for p in components(M[c] & ~excl, 15)]
    res['purple'] = components(M['purple'] & ~excl, 4)
    # button: white/grey blob not attached to the purple target
    near_t = dilate(M['purple'], 3)
    for comp in res['purple'][:1]:
        pass
    bt = (M['white'] | M['grey']) & ~excl & ~near_t
    bt[:12] = False
    res['button'] = components(bt, 15)
    return res, M


def top_face_xy(points, band=0.008):
    P = np.asarray(points, float)
    P = P[np.isfinite(P).all(1)]
    if len(P) == 0:
        return None
    zt = np.percentile(P[:, 2], 90)
    sel = P[P[:, 2] > zt - band]
    return np.array([sel[:, 0].mean(), sel[:, 1].mean(), zt])


def square_yaw(xy):
    """Yaw (mod pi/2, in (-pi/4, pi/4]) of a square from 2-D points via min-area box."""
    P = np.asarray(xy, float)
    P = P - P.mean(0)
    best, ba = None, 1e9
    for a in np.linspace(0, np.pi / 2, 91)[:-1]:
        c, s = np.cos(a), np.sin(a)
        x = P @ np.array([c, s]); y = P @ np.array([-s, c])
        area = (x.max() - x.min()) * (y.max() - y.min())
        if area < ba:
            ba, best = area, a
    if best > np.pi / 4:
        best -= np.pi / 2
    return best

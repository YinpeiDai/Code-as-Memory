"""Perception for VideoPlaceButton: front-camera geometry, targets, cubes, video analysis."""
import numpy as np
import cv2

# Fixed front camera (identical in all 25 demos); OpenCV convention, world->camera.
K = np.array([[128., 0, 128], [0, 128., 128], [0, 0, 1]])
E = np.array([[0, 1, 0, 0],
              [0.8944272, 0, -0.44721365, -0.08944264],
              [-0.44721377, 0, -0.8944272, 0.491935]])
R = E[:, :3]
T = E[:, 3]
C = -R.T @ T
KINV = np.linalg.inv(K)
CUBE_TOP = 0.04
# Systematic offset of top-face centroid vs. true cube centre (measured over 25 demos).
CUBE_BIAS = np.array([0.0033, -0.0023])
HUE = {'red': 0, 'green': 60, 'blue': 120}


def set_calibration(Kn, En):
    global K, E, R, T, C, KINV
    K = np.asarray(Kn, float).reshape(3, 3)
    E = np.asarray(En, float).reshape(3, 4)
    R, T = E[:, :3], E[:, 3]
    C = -R.T @ T
    KINV = np.linalg.inv(K)


def pix2world(u, v, h=0.0):
    d = R.T @ KINV @ np.array([u, v, 1.0])
    s = (h - C[2]) / d[2]
    return C + s * d


def world2pix(p):
    pc = R @ np.asarray(p, float) + T
    uv = K @ pc
    return uv[:2] / uv[2]


def purple_mask(im):
    hsv = cv2.cvtColor(im, cv2.COLOR_RGB2HSV)
    return ((hsv[..., 0] >= 128) & (hsv[..., 0] <= 158) & (hsv[..., 1] >= 60)
            & (hsv[..., 2] >= 80)).astype(np.uint8)


def detect_targets(im, min_top=20):
    """Targets = clusters of concentric purple components. Returns list of dicts."""
    m = purple_mask(im)
    m[:min_top] = 0
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, connectivity=4)
    comps = [(cen[i], st[i]) for i in range(1, n) if st[i][4] >= 3]
    comps.sort(key=lambda c: -c[1][4])
    used = [False] * len(comps)
    targets = []
    for i, (c, s) in enumerate(comps):
        if used[i]:
            continue
        group = [i]
        used[i] = True
        for j, (c2, s2) in enumerate(comps):
            if not used[j] and np.hypot(*(c2 - c)) <= 4.0:
                group.append(j)
                used[j] = True
        outer = comps[group[0]]
        area = sum(comps[g][1][4] for g in group)
        w, h = outer[1][2], outer[1][3]
        if area < 40 or w < 9 or h < 7 or w > 40 or h > 36:
            continue
        if len(group) < 2 and area < 80:
            continue
        u, v = outer[0]
        targets.append({'u': float(u), 'v': float(v), 'area': int(area), 'w': int(w), 'h': int(h)})
    # pixel masks of outer components for occupancy tests
    for t in targets:
        t['world'] = pix2world(t['u'], t['v'], 0.0)[:2]
    return targets


def target_masks(im, targets, rad_scale=1.0):
    """Reference purple pixels belonging to each target (ellipse around its centre)."""
    m = purple_mask(im)
    out = []
    H, W = m.shape
    yy, xx = np.mgrid[0:H, 0:W]
    for t in targets:
        a = t['w'] / 2.0 * rad_scale + 0.5
        b = t['h'] / 2.0 * rad_scale + 0.5
        ell = ((xx - t['u']) / a) ** 2 + ((yy - t['v']) / b) ** 2 <= 1.0
        out.append(ell & (m > 0))
    return out


def cube_mask(im, col):
    hsv = cv2.cvtColor(im, cv2.COLOR_RGB2HSV)
    h = hsv[..., 0].astype(int)
    dh = np.minimum(np.abs(h - HUE[col]), 180 - np.abs(h - HUE[col]))
    return ((dh < 12) & (hsv[..., 1] > 200) & (hsv[..., 2] > 90)).astype(np.uint8), hsv[..., 2]


def find_cube(im, col, min_top=30, min_area=40, near=None):
    """Largest cube-coloured blob. Returns dict with world xy (centre), yaw, pixel stats."""
    m, v = cube_mask(im, col)
    m[:min_top] = 0
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return None
    cands = [i for i in range(1, n) if st[i][4] >= min_area]
    if not cands:
        return None
    if near is not None:
        i = min(cands, key=lambda i: np.hypot(cen[i][0] - near[0], cen[i][1] - near[1]))
    else:
        i = max(cands, key=lambda i: st[i][4])
    comp = lab == i
    top = comp & (v > 200)
    ys, xs = np.nonzero(top)
    if len(xs) < 8:
        ys, xs = np.nonzero(comp)
        topok = False
    else:
        topok = True
    u, vv = xs.mean(), ys.mean()
    w = pix2world(u, vv, CUBE_TOP)[:2] - CUBE_BIAS
    yaw = 0.0
    if topok and len(xs) >= 12:
        pts = np.array([pix2world(x, y, CUBE_TOP)[:2] for x, y in zip(xs, ys)], np.float32) * 1000.0
        rect = cv2.minAreaRect(pts)
        ang = float(rect[2])
        yaw = ((ang + 45.0) % 90.0) - 45.0
        yaw = np.radians(yaw)
    return {'u': float(u), 'v': float(vv), 'area': int(st[i][4]), 'world': w, 'yaw': float(yaw),
            'top_ok': topok, 'bbox': [int(x) for x in st[i][:4]]}


def parse_instruction(text):
    t = (text or '').lower()
    col = None
    best = 10 ** 9
    for c in HUE:
        k = t.find(c + ' cube')
        if k < 0:
            k = t.find(c)
        if 0 <= k < best:
            best, col = k, c
    when = None
    if 'before' in t and 'after' in t:
        when = 'before' if t.find('before') < t.find('after') else 'after'
    elif 'before' in t:
        when = 'before'
    elif 'after' in t:
        when = 'after'
    order = None
    if 'first' in t:
        order = 'first'
    elif 'last' in t or 'final' in t or 'most recent' in t:
        order = 'last'
    return col, when, order


def all_cubes(im, min_top=30, min_area=40):
    """World xy of every cube-coloured blob (any colour)."""
    out = []
    for col in HUE:
        m, v = cube_mask(im, col)
        m[:min_top] = 0
        n, lab, st, cen = cv2.connectedComponentsWithStats(m)
        for i in range(1, n):
            if st[i][4] < min_area:
                continue
            comp = lab == i
            top = comp & (v > 200)
            ys, xs = np.nonzero(top)
            if len(xs) < 5:
                ys, xs = np.nonzero(comp)
            w = pix2world(xs.mean(), ys.mean(), CUBE_TOP)[:2] - CUBE_BIAS
            out.append({'col': col, 'world': w, 'u': float(xs.mean()), 'v': float(ys.mean())})
    return out


def finger_clearance(center, yaw, others, reach=0.05):
    """Min distance from the two finger positions (closing axis at gripper yaw) to other cubes."""
    ax = np.array([-np.sin(yaw), np.cos(yaw)])
    best = 1.0
    for o in others:
        for sgn in (-1, 1):
            fp = np.asarray(center) + sgn * reach * ax
            best = min(best, float(np.linalg.norm(fp - o['world'])))
    return best

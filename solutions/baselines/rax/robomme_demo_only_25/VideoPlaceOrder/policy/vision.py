"""Pure-numpy perception for VideoPlaceOrder (front camera, fixed calibration fallback)."""
import numpy as np
from scipy import ndimage

# Default front camera (identical in all 25 demonstrations); overridden by live calibration if parsed.
FRONT_E = np.array([[0, 1, 0, 0], [0.894427, 0, -0.447214, -0.0894427],
                    [-0.447214, 0, -0.894427, 0.491935]], dtype=float)
FRONT_K = np.array([[128, 0, 128], [0, 128, 128], [0, 0, 1.]])
HOME = np.array([-0.10, 0.0])
NAREA = (10.0, 54.0)  # area*depth^2 band of a cube resting on the table
CH = {'red': 0, 'green': 1, 'blue': 2}


def proj(p, E=FRONT_E, K=FRONT_K):
    p = np.asarray(p, float)
    if p.shape[-1] == 2:
        p = np.concatenate([p, np.zeros(p.shape[:-1] + (1,))], -1)
    c = p @ E[:, :3].T + E[:, 3]
    uv = c @ K.T
    return uv[..., :2] / uv[..., 2:3]


def backproj(u, v, z=0.0, E=FRONT_E, K=FRONT_K):
    R = E[:, :3]; t = E[:, 3]; C = -R.T @ t
    d = R.T @ np.linalg.inv(K) @ np.array([u, v, 1.0])
    s = (z - C[2]) / d[2]
    return C + s * d


def color_mask(im, color):
    im = im[..., :3].astype(int)
    c = CH[color]
    o = [i for i in range(3) if i != c]
    v = im[..., c]
    return (v > 45) & (im[..., o[0]] < 0.35 * v) & (im[..., o[1]] < 0.35 * v)


def purple_mask(im):
    im = im[..., :3].astype(int); r, g, b = im[..., 0], im[..., 1], im[..., 2]
    return (b > 150) & (r > 120) & (g < r - 25) & (g < b - 25)


def blobs(mask, minarea=8):
    lab, n = ndimage.label(mask)
    out = []
    for i in range(1, n + 1):
        ys, xs = np.where(lab == i)
        if len(xs) >= minarea:
            out.append(dict(u=float(xs.mean()), v=float(ys.mean()), area=int(len(xs)),
                             vmax=float(ys.max()), vmin=float(ys.min())))
    return out


def find_cube(im, color, minarea=12):
    """Largest blob of the cube colour: dict(u,v,area,...) or None."""
    m = color_mask(im, color)
    m = ndimage.binary_opening(m, iterations=1) if m.sum() > 40 else m
    b = blobs(m, minarea)
    if not b:
        return None
    return max(b, key=lambda x: x['area'])


def cube_world(blob, E=FRONT_E, K=FRONT_K, z=0.02):
    """Approximate world xy of a cube resting on the table from its blob centroid."""
    return backproj(blob['u'], blob['v'], z, E, K)[:2]


def find_rings(im, E=FRONT_E, K=FRONT_K, minarea=40):
    m = purple_mask(im)
    m = ndimage.binary_closing(m, iterations=2)
    m = ndimage.binary_fill_holes(m)
    out = []
    for b in blobs(m, minarea):
        w = backproj(b['u'], b['v'], 0.0, E, K)[:2]
        b['xy'] = w
        out.append(b)
    return out


def rest_segments(track, still_tol=0.012, min_len_steps=25):
    """track: list of (step, xy or None). Return list of (start_step, end_step, mean_xy, n)
    for maximal runs where the cube xy stays within still_tol of the run's anchor."""
    segs = []
    cur = None
    for step, xy in track:
        if xy is None:
            continue
        xy = np.asarray(xy)
        if cur is not None and np.linalg.norm(xy - cur['anchor']) < still_tol:
            cur['pts'].append(xy); cur['end'] = step
            cur['anchor'] = np.mean(cur['pts'], 0)
        else:
            if cur is not None:
                segs.append(cur)
            cur = dict(start=step, end=step, pts=[xy], anchor=xy)
    if cur is not None:
        segs.append(cur)
    out = []
    for s in segs:
        out.append(dict(start=s['start'], end=s['end'], xy=np.mean(s['pts'], 0), n=len(s['pts'])))
    if min_len_steps < 0:
        return out
    return [s for s in out if s['end'] - s['start'] >= min_len_steps and s['n'] >= 2]


def placement_order(frames, color, E=FRONT_E, K=FRONT_K, snap=0.035, log=None, narea=NAREA, sparse_tol=0.022):
    """frames: list of (step, rgb HxWx3) of the conditioning video in order.
    Returns (ordered list of ring xy visited, rings, debug)."""
    if not frames:
        return [], [], {}
    # rings: union over a few early frames (max ring count)
    rings = []
    for st, im in frames[:min(5, len(frames))]:
        r = find_rings(im, E, K)
        if len(r) > len(rings):
            rings = r
    # Also add rings seen later that are not yet known (initially occluded)
    for st, im in frames[::max(1, len(frames) // 20)]:
        for r in find_rings(im, E, K):
            if r['area'] > 80 and all(np.linalg.norm(r['xy'] - q['xy']) > 0.04 for q in rings):
                rings.append(r)
    rxy = np.array([r['xy'] for r in rings]) if rings else np.zeros((0, 2))
    steps = [st for st, _ in frames]
    stride = float(np.median(np.diff(steps))) if len(steps) > 1 else 1.0
    sparse = stride > 12
    track = []
    for st, im in frames:
        b = find_cube(im, color)
        xy = None
        if b is not None:
            xy = cube_world(b, E, K)
            c = E[:, :3] @ np.r_[xy, 0.02] + E[:, 3]
            na = b['area'] * c[2] ** 2 * (K[0, 0] / 128.0) ** -2
            if sparse and not (narea[0] <= na <= narea[1]):
                xy = None
        track.append((st, xy))
    if not sparse:
        segs = rest_segments(track)
        tol = snap
    else:  # sparse video: single frames close to a ring count as rests
        segs = rest_segments(track, min_len_steps=-1)
        segs = [s for s in segs if s['n'] >= 2 or True]
        tol = sparse_tol
    seq = []
    dbg = []
    for s in segs:
        if len(rxy) == 0:
            continue
        d = np.linalg.norm(rxy - s['xy'], axis=1)
        j = int(np.argmin(d))
        dbg.append((s['start'], s['end'], s['xy'].round(3).tolist(), j, round(float(d[j]), 3)))
        if d[j] < tol:
            if not seq or seq[-1] != j:
                seq.append(j)
    return [rxy[j] for j in seq], rings, dict(segs=dbg, seq=seq)


def cube_pose(im, color, E=FRONT_E, K=FRONT_K, near=None, near_tol=0.08, top_z=0.04):
    """Cube centre xy (from top face back-projected to z=top_z) and yaw (rad, wrapped to [-pi/4, pi/4]).
    near: optional xy prior; picks the colour blob closest to it. Returns dict or None."""
    import cv2
    m = color_mask(im, color)
    lab, n = ndimage.label(m)
    best = None
    for i in range(1, n + 1):
        ys, xs = np.where(lab == i)
        if len(xs) < 12:
            continue
        xy = backproj(xs.mean(), ys.mean(), 0.02, E, K)[:2]
        score = len(xs) if near is None else -np.linalg.norm(xy - near)
        if near is not None and np.linalg.norm(xy - near) > near_tol:
            continue
        if best is None or score > best[0]:
            best = (score, xs, ys)
    if best is None:
        return None
    _, xs, ys = best
    c = CH[color]
    vals = im[ys, xs, c].astype(int)
    top = vals >= max(np.percentile(vals, 60), vals.max() - 25)
    if top.sum() < 6:
        top = np.ones(len(xs), bool)
    pts = np.array([backproj(u, v, top_z, E, K)[:2] for u, v in zip(xs[top], ys[top])])
    rect = cv2.minAreaRect((pts * 1000).astype(np.float32))
    ang = np.radians(rect[2])
    ang = (ang + np.pi / 4) % (np.pi / 2) - np.pi / 4
    return dict(xy=pts.mean(0), yaw=float(ang), size=tuple(np.round(rect[1], 1)), area=len(xs),
                u=float(xs.mean()), v=float(ys.mean()))

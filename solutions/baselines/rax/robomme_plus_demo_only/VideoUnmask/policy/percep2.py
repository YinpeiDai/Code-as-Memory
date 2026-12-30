"""Perception for the 'permanence' VideoUnmask variant (cubes revealed one at a time,
covered by containers, distractor colours, occluding pillars, projected light).

Pure functions; robot I/O is injected (backproject callback) so they can be tested
offline against demonstration depth.
"""
import re
import numpy as np

import perception as P

K = np.array([[128.0, 0.0, 128.0], [0.0, 128.0, 128.0], [0.0, 0.0, 1.0]])
# wrist camera pose during the conditioning video (identical in all demos):
# TCP at (0, 0, 0.2), gripper down, yaw 0
VIDEO_TCP = np.array([0.0, 0.0, 0.2])
RX_PI = np.array([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]])
WRIST_CUBE_Z = 0.028
FRONT_CUBE_Z = 0.020
CONT_TOP_Z = 0.072
TOP_BAND = (0.055, 0.092)
COLORS = ('red', 'green', 'blue')


# ---------------- colour ----------------
def hsv(im):
    im = im.astype(float)
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    mx = im.max(2)
    mn = im.min(2)
    d = mx - mn + 1e-6
    h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60
    return h, d / (mx + 1e-6), mx


def cube_masks(im):
    h, s, v = hsv(im)
    base = (s > 0.45) & (v > 25)
    return {'red': base & ((h < 8) | (h > 350)),
            'green': base & (h > 90) & (h < 160),
            'blue': base & (h > 215) & (h < 255)}


def blobs(im, min_px=12, top_cut=0, exclude=None):
    out = []
    for c, m in cube_masks(im).items():
        if top_cut:
            m[:top_cut] = False
        if exclude is not None:
            m &= ~exclude
        lab, n = P._label(m)
        for i in range(1, n + 1):
            mm = lab == i
            k = int(mm.sum())
            if k < min_px:
                continue
            v, u = np.nonzero(mm)
            out.append((c, u.mean() + 0.5, v.mean() + 0.5, k))
    return out


# ---------------- geometry ----------------
def front_ray_plane(u, v, z):
    E = P.FRONT_E
    R, t = E[:, :3], E[:, 3]
    c = -R.T @ t
    d = R.T @ np.array([(u - 128) / 128.0, (v - 128) / 128.0, 1.0])
    s = (z - c[2]) / d[2]
    return (c + s * d)[:2]


def wrist_pixel_ray(u, v, tcp_pos, tcp_R, z):
    return P.wrist_ray_plane(np.array([float(u)]), np.array([float(v)]), z, tcp_pos, tcp_R)[0]


def wrist_project(pt, tcp_pos, tcp_R):
    Rc = tcp_R @ P.WRIST_REL_R
    C = np.asarray(tcp_pos) + tcp_R @ P.WRIST_REL_T
    pc = Rc.T @ (np.asarray(pt, float) - C)
    if pc[2] <= 1e-6:
        return None
    return 128.0 + 128.0 * pc[0] / pc[2], 128.0 + 128.0 * pc[1] / pc[2]


# ---------------- video ----------------
def video_tracks(frames):
    """frames: ordered list of (cls, img) with cls in {'front','wrist'}.
    Returns list of cubes: dict(color, xy, t0, src, px)."""
    tracks = []
    grip = P.gripper_mask()
    for t, (cls, im) in enumerate(frames):
        if im is None or im.shape[:2] != (256, 256):
            continue
        if cls == 'wrist':
            bl = blobs(im, min_px=15, exclude=grip)
        elif cls == 'front':
            bl = blobs(im, min_px=12, top_cut=28)
        else:
            continue
        for c, u, v, k in bl:
            if cls == 'wrist':
                xy = wrist_pixel_ray(u, v, VIDEO_TCP, RX_PI, WRIST_CUBE_Z)[:2]
                q = min(1.0, k / 400.0)
            else:
                xy = front_ray_plane(u, v, FRONT_CUBE_Z)
                q = min(1.0, k / 110.0) * 0.9
            hit = None
            for tr in tracks:
                if tr['color'] == c and np.linalg.norm(tr['xy'] - xy) < 0.035:
                    hit = tr
                    break
            if hit is None:
                tracks.append(dict(color=c, xy=np.array(xy), t0=t, t1=t, q=q, src=cls, px=k, n=1, srcs={cls}))
            else:
                hit['n'] += 1
                hit['t1'] = t
                hit['srcs'].add(cls)
                if q > hit['q'] + 1e-9:
                    hit.update(xy=np.array(xy), q=q, src=cls, px=k)
    # drop spurious single-frame specks when the video is long
    if len(frames) > 20:
        tracks = [tr for tr in tracks if tr['n'] >= 2 or tr['px'] >= 60]
    return tracks


# ---------------- instruction ----------------
def parse_instruction(instr):
    """-> list of (color, 'all'|'one') in order."""
    if not instr:
        return []
    s = instr.lower()
    out = []
    for m in re.finditer(r'(all\s+(?:of\s+the\s+)?containers?\s+|the\s+one\s+|the\s+containers?\s+|containers?\s+|one\s+)?'
                         r'hiding\s+(?:the\s+|a\s+|an\s+|all\s+)?(red|green|blue|yellow|purple|orange|\w+)\s+cube(s?)', s):
        pre, col, pl = m.group(1) or '', m.group(2), m.group(3)
        mode = 'all' if ('all' in pre or pl == 's') else 'one'
        out.append((col, mode))
    return out


# ---------------- containers from depth points ----------------
def cluster_points(uv, P3, band=TOP_BAND, link=0.012):
    """uv: (N,2) pixels, P3: (N,3) world. Returns clusters of top-face points (list of index arrays)."""
    ok = np.array([p is not None and np.all(np.isfinite(p)) and band[0] < p[2] < band[1] for p in P3])
    idx = np.nonzero(ok)[0]
    if len(idx) == 0:
        return []
    X = np.array([P3[i][:2] for i in idx])
    lab = -np.ones(len(idx), int)
    cur = 0
    for i in range(len(idx)):
        if lab[i] >= 0:
            continue
        stack = [i]
        lab[i] = cur
        while stack:
            j = stack.pop()
            d = np.linalg.norm(X - X[j], axis=1)
            for k in np.nonzero((d < link) & (lab < 0))[0]:
                lab[k] = cur
                stack.append(k)
        cur += 1
    return [idx[lab == c] for c in range(cur)]


def grid(u0, v0, half, step, mask=None):
    pts = []
    for dv in np.arange(-half, half + 1e-9, step):
        for du in np.arange(-half, half + 1e-9, step):
            u, v = u0 + du, v0 + dv
            if 1 <= u < 255 and 1 <= v < 255:
                if mask is not None and mask[int(v), int(u)]:
                    continue
                pts.append((float(u), float(v)))
    return pts


def locate_container_depth(backproject, tcp_pos, tcp_R, guess_xy, max_dev=0.045,
                           half1=None, step1=None, log=None):
    """Two-pass depth-grid localisation of the container top face near guess_xy.
    backproject(list of (u,v)) -> list of 3-vectors or None.
    Returns dict(xy, yaw, n, d) or None."""
    pr = wrist_project([guess_xy[0], guess_xy[1], CONT_TOP_Z], tcp_pos, tcp_R)
    if pr is None:
        return None
    u0, v0 = pr
    h = (tcp_pos[2] + 0.0674) - CONT_TOP_Z          # camera height above container top
    mpp = h / 128.0                                    # metres per pixel
    if half1 is None:
        half1 = min(70.0, max(10.0, (max_dev + 0.03) / mpp))
    if step1 is None:
        step1 = max(1.0, min(8.0, 0.008 / mpp))
    grip = P.gripper_mask()
    uv = grid(u0, v0, half1, step1, grip)
    if not uv:
        return None
    P3 = backproject(uv)
    cl = cluster_points(np.array(uv), P3)
    best = None
    for c in cl:
        if len(c) < 2:
            continue
        xy = np.mean([P3[i][:2] for i in c], 0)
        d = float(np.linalg.norm(xy - guess_xy))
        if d < max_dev and (best is None or d < best[0]):
            best = (d, xy, c)
    if log:
        log('depth pass1: %d pts, %d clusters, best %s' % (len(uv), len(cl), None if best is None else np.round(best[1], 4)))
    if best is None:
        return None
    # pass 2: dense around the cluster
    pr2 = wrist_project([best[1][0], best[1][1], CONT_TOP_Z], tcp_pos, tcp_R)
    half2 = min(40.0, 0.032 / mpp)
    step2 = max(1.0, min(4.0, 0.0035 / mpp))
    uv2 = grid(pr2[0], pr2[1], half2, step2, grip)
    P32 = backproject(uv2)
    cl2 = cluster_points(np.array(uv2), P32, link=max(0.006, 2.2 * step2 * mpp))
    best2 = None
    for c in cl2:
        if len(c) < 4:
            continue
        Q = np.array([P32[i][:2] for i in c])
        xy = Q.mean(0)
        d = float(np.linalg.norm(xy - best[1]))
        if best2 is None or d < best2[0]:
            best2 = (d, Q)
    if best2 is None:
        return dict(xy=best[1], yaw=None, n=len(best[2]), d=best[0])
    Q = best2[1]
    return dict(xy=Q.mean(0), yaw=P.rect_yaw(Q), n=len(Q), d=float(np.linalg.norm(Q.mean(0) - guess_xy)),
                ext=np.ptp(Q, 0).tolist())


def locate_container_rgb(img, tcp_pos, tcp_R, guess_xy, max_dev=0.04):
    """Fallback without depth: low-saturation blobs, top-face plane ray-cast."""
    h, s, v = hsv(img)
    m = (s < 0.22) & (v > 60)
    m &= ~P.gripper_mask()
    lab, n = P._label(m)
    best = None
    for k in range(1, n + 1):
        comp = lab == k
        if comp.sum() < 40:
            continue
        vs, us = np.nonzero(comp)
        # keep the brightest part (top face is the most lit, usually)
        vals = v[comp]
        sel = vals >= np.percentile(vals, 40)
        Q = P.wrist_ray_plane(us[sel].astype(float) + 0.5, vs[sel].astype(float) + 0.5, CONT_TOP_Z, tcp_pos, tcp_R)[:, :2]
        c = Q.mean(0)
        ext = np.ptp(Q, 0)
        d = float(np.linalg.norm(c - guess_xy))
        if d < max_dev and ext.max() < 0.08 and (best is None or d < best['d']):
            best = dict(xy=c, yaw=P.rect_yaw(Q), n=int(len(Q)), d=d)
    return best

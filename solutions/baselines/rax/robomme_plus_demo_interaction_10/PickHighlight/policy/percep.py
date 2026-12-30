"""Depth+colour perception for PickHighlight (wrist or front camera)."""
import numpy as np
from scipy import ndimage as ndi
import robo


def hsv(im):
    x = im.astype(np.float32)/255.0
    mx = x.max(-1); mn = x.min(-1); d = mx-mn
    s = np.where(mx > 1e-6, d/np.maximum(mx, 1e-6), 0)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    h = np.zeros_like(mx); m = d > 1e-6
    rm = m & (mx == r); gm = m & (mx == g) & ~rm; bm = m & ~rm & ~gm
    h[rm] = ((g-b)[rm]/d[rm]) % 6; h[gm] = ((b-r)[gm]/d[gm])+2; h[bm] = ((r-g)[bm]/d[bm])+4
    return h*60.0, s, mx   # h deg 0..360, s 0..1, v 0..1


def world_map(o, cam):
    d = o.depth[cam]; H, W = d.shape
    v, u = np.mgrid[0:H, 0:W].astype(float)
    K = o.K[cam]; R, t = o.cam[cam]
    pc = np.stack([(u-K[0, 2])/K[0, 0]*d, (v-K[1, 2])/K[1, 1]*d, d], -1)
    return pc @ R.T + t


def cube_mask(o, cam, pw=None):
    h, s, v = hsv(o.rgb[cam])
    if pw is None:
        pw = world_map(o, cam)
    z = pw[..., 2]
    col = (s > 0.15) & (v > 0.12)
    return col & (z > 0.022) & (z < 0.065), pw


def white_mask(o, cam, pw):
    h, s, v = hsv(o.rgb[cam])
    return (s < 0.12) & (v > 0.80) & (pw[..., 2] > -0.01) & (pw[..., 2] < 0.025)


def detect(o, cam="wrist", min_pts=8, exclude_xy=None, rmax=0.75):
    """Return list of cubes dict(xy, ztop, yaw, n, hl) in world frame."""
    m, pw = cube_mask(o, cam)
    lab, n = ndi.label(m)
    cubes = []
    for i in range(1, n+1):
        ys, xs = np.nonzero(lab == i)
        if len(ys) < min_pts:
            continue
        P = pw[ys, xs]; ok = np.isfinite(P).all(1); P = P[ok]
        if len(P) < min_pts:
            continue
        cubes.append(P)
    # merge/split by xy clustering (components touching -> split by greedy 2cm clustering)
    pts = np.concatenate(cubes, 0) if cubes else np.zeros((0, 3))
    out = []
    for P in cubes:
        for Q in split_cluster(P):
            g = geom(Q)
            if g is not None:
                out.append(g)
    if exclude_xy is not None:
        out = [c for c in out if np.linalg.norm(c["xy"]-exclude_xy) > 0.035]
    wm = white_mask(o, cam, pw)
    W = pw[wm]; W = W[np.isfinite(W).all(1)]
    for c in out:
        c["hl"], c["hl_n"] = ring_score(c["xy"], W)
    return out, W


def split_cluster(P, cell=0.04):
    """Split a point blob into cubes if it spans more than one cube footprint."""
    span = np.ptp(P[:, :2], 0).max()
    if span < 0.065:
        return [P]
    # k-means with k by footprint area estimate
    k = int(np.clip(round(span/0.045), 2, 4))
    best = None
    rng = np.random.default_rng(0)
    for trial in range(5):
        C = P[rng.choice(len(P), k, replace=False), :2]
        for _ in range(20):
            lab = np.argmin(((P[:, None, :2]-C[None])**2).sum(-1), 1)
            C = np.array([P[lab == j, :2].mean(0) if np.any(lab == j) else C[j] for j in range(k)])
        cost = ((P[:, :2]-C[lab])**2).sum()
        if best is None or cost < best[0]:
            best = (cost, lab)
    return [P[best[1] == j] for j in range(k) if np.sum(best[1] == j) >= 6]


def square_yaw(xy):
    c = xy-xy.mean(0); best = (1e9, 0.0)
    for th in np.deg2rad(np.arange(0, 90, 1.0)):
        p = c @ np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]]).T
        a = np.ptp(p[:, 0])*np.ptp(p[:, 1])
        if a < best[0]:
            best = (a, th)
    th0 = best[1]
    for th in th0+np.deg2rad(np.arange(-1, 1.01, 0.1)):
        p = c @ np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]]).T
        a = np.ptp(p[:, 0])*np.ptp(p[:, 1])
        if a < best[0]-1e-12:
            best = (a, th)
    return float((best[1]+np.pi/4) % (np.pi/2)-np.pi/4)


def geom(P):
    zmax = np.percentile(P[:, 2], 95)
    top = P[P[:, 2] > zmax-0.006]
    if len(top) < 4:
        return None
    yaw = square_yaw(top[:, :2]) if len(top) >= 10 else 0.0
    R = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
    p = top[:, :2] @ R.T
    cen = (p.min(0)+p.max(0))/2 if len(top) >= 10 else np.median(p, 0)
    xy = cen @ R
    return {"xy": xy, "ztop": float(zmax), "yaw": yaw, "n": int(len(P)), "ntop": int(len(top))}


def ring_score(xy, W, r0=0.026, r1=0.045, nsec=12):
    """Fraction of angular sectors around the cube with white table points."""
    if len(W) == 0:
        return 0.0, 0
    d = W[:, :2]-xy; r = np.hypot(d[:, 0], d[:, 1])
    sel = (r > r0) & (r < r1)
    if not np.any(sel):
        return 0.0, 0
    ang = np.arctan2(d[sel, 1], d[sel, 0])
    sec = ((ang+np.pi)/(2*np.pi)*nsec).astype(int) % nsec
    return len(np.unique(sec))/nsec, int(sel.sum())


def find_button(o, cam, pw=None):
    """Grey cap of button: low-sat mid-grey pts with z in (0.015,0.05) surrounded by white base."""
    if pw is None:
        pw = world_map(o, cam)
    h, s, v = hsv(o.rgb[cam]); z = pw[..., 2]
    grey = (s < 0.12) & (v > 0.25) & (v < 0.75) & (z > 0.012) & (z < 0.06)
    lab, n = ndi.label(grey)
    best = None
    for i in range(1, n+1):
        ys, xs = np.nonzero(lab == i)
        if len(ys) < 5:
            continue
        P = pw[ys, xs]; P = P[np.isfinite(P).all(1)]
        if len(P) < 5:
            continue
        if np.ptp(P[:, :2], 0).max() > 0.06:
            continue
        sc = len(P)
        if best is None or sc > best["n"]:
            best = {"xy": np.median(P[:, :2], 0), "ztop": float(np.percentile(P[:, 2], 95)), "n": len(P)}
    return best

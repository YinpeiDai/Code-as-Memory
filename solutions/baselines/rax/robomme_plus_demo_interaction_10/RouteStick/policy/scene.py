"""Scene perception from the front camera: targets (discs) and boards."""
import numpy as np
from geom import backproject

def _components(mask):
    """4-connected components; returns list of (vs, us) arrays."""
    H, W = mask.shape
    lab = np.zeros((H, W), np.int32)
    comps = []
    cur = 0
    vs0, us0 = np.nonzero(mask)
    for v0, u0 in zip(vs0, us0):
        if lab[v0, u0]:
            continue
        cur += 1
        stack = [(v0, u0)]; lab[v0, u0] = cur
        cv, cu = [], []
        while stack:
            v, u = stack.pop(); cv.append(v); cu.append(u)
            for dv, du in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                a, b = v + dv, u + du
                if 0 <= a < H and 0 <= b < W and mask[a, b] and not lab[a, b]:
                    lab[a, b] = cur; stack.append((a, b))
        comps.append((np.array(cv), np.array(cu)))
    return comps

def detect(rgb, depth_m, K, pos, quat):
    """Returns dict with targets (N,3) world centers, red flags, boards list."""
    H, W = depth_m.shape
    P, vs, us = backproject(depth_m, K, pos, quat, np.ones_like(depth_m, bool))
    X = np.full((H, W, 3), np.nan); X[vs, us] = P
    z = X[..., 2]
    rgbf = rgb.astype(float)
    mx = rgbf.max(2); mn = rgbf.min(2)
    sat = (mx - mn) / np.maximum(mx, 1)
    r, g, b = rgbf[..., 0], rgbf[..., 1], rgbf[..., 2]
    inws = (np.abs(X[..., 0]) < 0.6) & (np.abs(X[..., 1]) < 0.6)
    low = (z > 0.002) & (z < 0.03) & inws
    grey = low & (sat < 0.18) & (mx > 120)
    red = low & (r > 120) & (g < 0.55 * r) & (b < 0.55 * r)
    tmask = grey | red
    targets = []
    for cv, cu in _components(tmask):
        if len(cv) < 3:
            continue
        pts = X[cv, cu]
        c = np.nanmedian(pts, 0)
        isred = red[cv, cu].mean()
        targets.append(dict(c=c, n=len(cv), red=float(isred), uv=(float(cu.mean()), float(cv.mean()))))
    # merge components closer than 3 cm (red/white rings split)
    merged = []
    for t in sorted(targets, key=lambda t: -t['n']):
        for m in merged:
            if np.linalg.norm(m['c'][:2] - t['c'][:2]) < 0.03:
                w = m['n'] + t['n']
                m['c'] = (m['c'] * m['n'] + t['c'] * t['n']) / w
                m['red'] = (m['red'] * m['n'] + t['red'] * t['n']) / w
                m['n'] = w
                break
        else:
            merged.append(dict(t))
    tall = (z > 0.03) & (z < 0.25) & inws
    boards = []
    for cv, cu in _components(tall):
        if len(cv) < 15:
            continue
        pts = X[cv, cu]
        boards.append(dict(c=np.nanmedian(pts, 0), zmax=float(np.nanmax(pts[:, 2])), n=len(cv),
                           xy=pts[:, :2], uv=(float(cu.mean()), float(cv.mean())),
                           rgb=np.median(rgbf[cv, cu], 0)))
    return dict(targets=merged, boards=boards, X=X)


def board_displacements(rgb, depth_m, K, pos, quat, boards0, ctol=28.0):
    """For each initial board, centroid displacement (m) of same-coloured tall pixels near it.
    Returns list of (disp or None, npix)."""
    H, W = depth_m.shape
    P, vs, us = backproject(depth_m, K, pos, quat, np.ones_like(depth_m, bool))
    X = np.full((H, W, 3), np.nan); X[vs, us] = P
    rgbf = rgb.astype(float)
    z = X[..., 2]
    tall = (z > 0.02) & (z < 0.16)
    out = []
    for b in boards0:
        c0 = b['c'][:2]
        near = tall & (np.hypot(X[..., 0] - c0[0], X[..., 1] - c0[1]) < 0.13)
        col = np.abs(rgbf - b['rgb'][None, None]).max(2) < ctol
        m = near & col
        n = int(m.sum())
        if n < max(25, 0.15 * b['n']):
            out.append((None, n)); continue
        cxy = np.nanmedian(X[m][:, :2], 0)
        out.append((float(np.linalg.norm(cxy - c0)), n))
    return out

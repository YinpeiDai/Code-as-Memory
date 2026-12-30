"""Scene perception from the fixed front camera (RGB only): targets, red visited-target marker,
board footprints and wood/non-wood tests."""
import numpy as np
import scene
from scene import _label, K_FRONT, E_FRONT, ray_plane

_R = E_FRONT[:, :3]; _t = E_FRONT[:, 3]


def project(P):
    P = np.asarray(P, float)
    pc = P @ _R.T + _t
    return np.stack([K_FRONT[0, 0] * pc[..., 0] / pc[..., 2] + K_FRONT[0, 2],
                     K_FRONT[1, 1] * pc[..., 1] / pc[..., 2] + K_FRONT[1, 2]], -1)


def px_to_world(u, v, h):
    return ray_plane(u - 0.5, v - 0.5, h)  # ray_plane adds 0.5 internally


def find_targets(img, n=5, sp_lo=0.12, sp_hi=0.19):
    """Five collinear, evenly spaced targets ordered along +y-ish direction. Returns (K,2) or None."""
    ds = scene.detect_discs(img)
    pts = np.array([d['xy'] for d in ds]) if ds else np.zeros((0, 2))
    pts = pts[pts[:, 0] > -0.45] if len(pts) else pts
    best = None
    m = len(pts)
    for i in range(m):
        for j in range(m):
            if i == j:
                continue
            a, b = pts[i], pts[j]
            sp = np.linalg.norm(b - a)
            if not (sp_lo <= sp <= sp_hi):
                continue
            u = (b - a) / sp
            # lattice a + k*sp*u, k = 0..n-1 ; count matched points
            lat = a[None] + np.arange(n)[:, None] * sp * u[None]
            dd = np.linalg.norm(lat[:, None] - pts[None], axis=-1)
            match = dd.min(1) < 0.012
            score = match.sum() - 10 * dd.min(1)[match].sum()
            if best is None or score > best[0]:
                best = (score, lat, dd, match)
    if best is None or best[3].sum() < 3:
        return None, pts
    _, lat, dd, match = best
    out = lat.copy()
    for k in range(n):
        if match[k]:
            out[k] = pts[np.argmin(dd[k])]
    # refine lattice by least squares fit through matched points (keeps unmatched consistent)
    ks = np.where(match)[0]
    if len(ks) >= 2:
        A = np.stack([np.ones(len(ks)), ks], 1)
        coef, *_ = np.linalg.lstsq(A, out[ks], rcond=None)
        fit = coef[0][None] + np.arange(n)[:, None] * coef[1][None]
        for k in range(n):
            if not match[k]:
                out[k] = fit[k]
    d = out[-1] - out[0]
    if d[1] < 0:
        out = out[::-1]
    return out, pts


def red_marker(img, min_px=4):
    a = np.asarray(img)[..., :3].astype(int)
    m = (a[..., 0] > 170) & (a[..., 1] < 80) & (a[..., 2] < 80)
    m[:15] = False
    if m.sum() < min_px:
        return None
    lab, k = _label(m)
    best = None
    for j in range(1, k + 1):
        ys, xs = np.nonzero(lab == j)
        if best is None or len(xs) > len(best[0]):
            best = (xs, ys)
    xs, ys = best
    if len(xs) < min_px:
        return None
    return px_to_world(xs.mean() + 0.5, ys.max() + 0.5, 0.0)[:2]


def marker_index(img, tg, tol=0.03):
    p = red_marker(img)
    if p is None or tg is None:
        return None
    d = np.linalg.norm(np.asarray(tg) - p, axis=1)
    k = int(np.argmin(d))
    return k if d[k] < tol else None


def wood_mask(img):
    a = np.asarray(img)[..., :3].astype(int)
    return (a[..., 0] > a[..., 1] + 25) & (a[..., 1] > a[..., 2] + 10)


def board_window(A, B, H=256, W=256, half_u=10, z0=0.035, z1=0.12):
    """Pixel window covering the board between targets A and B (projected vertical segment)."""
    m = (np.asarray(A) + np.asarray(B)) / 2
    top = project(np.array([m[0], m[1], z1])); bot = project(np.array([m[0], m[1], z0]))
    u0 = int(max(0, min(top[0], bot[0]) - half_u)); u1 = int(min(W, max(top[0], bot[0]) + half_u + 1))
    v0 = int(max(0, top[1] - 3)); v1 = int(min(H, bot[1] + 3))
    return v0, v1, u0, u1


def board_ref(img, A, B):
    v0, v1, u0, u1 = board_window(A, B)
    nonwood = ~wood_mask(img)[v0:v1, u0:u1]
    return dict(win=(v0, v1, u0, u1), mask=nonwood, n=int(nonwood.sum()))


def board_moved_frac(img, ref):
    v0, v1, u0, u1 = ref['win']
    if ref['n'] < 15:
        return 0.0
    wood = wood_mask(img)[v0:v1, u0:u1]
    return float((wood & ref['mask']).sum()) / ref['n']

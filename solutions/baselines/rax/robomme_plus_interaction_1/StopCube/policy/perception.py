"""Geometry and colour helpers (pure functions, testable offline)."""
import numpy as np


def fit_projection(pix, world):
    """DLT camera matrix P (3x4) from >= 6 pixel/world correspondences."""
    pix = np.asarray(pix, float)
    world = np.asarray(world, float)
    ok = np.all(np.isfinite(world), axis=1) & np.all(np.isfinite(pix), axis=1)
    pix, world = pix[ok], world[ok]
    if len(pix) < 12:
        return None, float("inf")
    mu_p, sp = pix.mean(0), pix.std() + 1e-9
    mu_w, sw = world.mean(0), world.std() + 1e-9
    Tp = np.array([[1 / sp, 0, -mu_p[0] / sp], [0, 1 / sp, -mu_p[1] / sp], [0, 0, 1]])
    Tw = np.eye(4)
    Tw[:3, :3] /= sw
    Tw[:3, 3] = -mu_w / sw
    pn = (pix - mu_p) / sp
    wn = (world - mu_w) / sw
    n = len(pn)
    A = np.zeros((2 * n, 12))
    Xh = np.hstack([wn, np.ones((n, 1))])
    A[0::2, 0:4] = Xh
    A[0::2, 8:12] = -pn[:, :1] * Xh
    A[1::2, 4:8] = Xh
    A[1::2, 8:12] = -pn[:, 1:2] * Xh
    _, _, vt = np.linalg.svd(A, full_matrices=False)
    Pn = vt[-1].reshape(3, 4)
    P = np.linalg.inv(Tp) @ Pn @ Tw
    err = reproj_error(P, pix, world)
    return P, err


def project(P, X):
    X = np.atleast_2d(np.asarray(X, float))
    Xh = np.hstack([X, np.ones((len(X), 1))])
    p = Xh @ P.T
    return p[:, :2] / p[:, 2:3]


def reproj_error(P, pix, world):
    e = np.linalg.norm(project(P, world) - pix, axis=1)
    return float(np.median(e))


def backproject_plane(P, u, v, z0):
    """World (x, y) where pixel (u, v)'s ray meets plane z = z0."""
    r0 = P[0] - u * P[2]
    r1 = P[1] - v * P[2]
    A = np.array([[r0[0], r0[1]], [r1[0], r1[1]]])
    b = -np.array([r0[2] * z0 + r0[3], r1[2] * z0 + r1[3]])
    try:
        return np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return np.array([np.nan, np.nan])


def rgb_to_hsv(rgb):
    a = np.asarray(rgb, float) / 255.0
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    mx = a.max(-1)
    mn = a.min(-1)
    d = mx - mn
    h = np.zeros_like(mx)
    m = d > 1e-6
    rm = m & (mx == r)
    gm = m & (mx == g) & ~rm
    bm = m & ~rm & ~gm
    h[rm] = ((g[rm] - b[rm]) / d[rm]) % 6
    h[gm] = (b[gm] - r[gm]) / d[gm] + 2
    h[bm] = (r[bm] - g[bm]) / d[bm] + 4
    h = h * 60.0
    s = np.where(mx > 1e-6, d / np.maximum(mx, 1e-6), 0)
    return h, s, mx


def chroma(rgb):
    a = np.asarray(rgb, float)
    return a / (a.sum(-1, keepdims=True) + 30.0)


def grid_components(valid, pts, link=0.035, gap=1):
    """Connected components over a 2-D grid of cells (valid mask HxW, pts HxWx3).

    Neighbours within `gap` cells whose 3-D distance < link are joined."""
    H, W = valid.shape
    lab = -np.ones((H, W), int)
    comps = []
    for i in range(H):
        for j in range(W):
            if not valid[i, j] or lab[i, j] >= 0:
                continue
            cid = len(comps)
            stack = [(i, j)]
            lab[i, j] = cid
            members = []
            while stack:
                a, b = stack.pop()
                members.append((a, b))
                for da in range(-gap, gap + 1):
                    for db in range(-gap, gap + 1):
                        x, y = a + da, b + db
                        if 0 <= x < H and 0 <= y < W and valid[x, y] and lab[x, y] < 0:
                            if np.linalg.norm(pts[x, y] - pts[a, b]) < link * max(abs(da), abs(db)):
                                lab[x, y] = cid
                                stack.append((x, y))
            comps.append(members)
    return lab, comps


def mask_components(mask):
    """8-connected components of a boolean image; list of (rows, cols) arrays."""
    try:
        from scipy import ndimage
        lab, n = ndimage.label(mask, structure=np.ones((3, 3)))
        out = []
        if n == 0:
            return out
        idx = ndimage.find_objects(lab)
        for k, sl in enumerate(idx, start=1):
            sub = lab[sl] == k
            rr, cc = np.nonzero(sub)
            out.append((rr + sl[0].start, cc + sl[1].start))
        return out
    except Exception:
        rr, cc = np.nonzero(mask)
        return [(rr, cc)] if len(rr) else []


class ColourModel:
    """Chromaticity + brightness model of an object's pixels."""

    def __init__(self, pixels_rgb):
        p = np.asarray(pixels_rgb, float).reshape(-1, 3)
        c = chroma(p)
        self.mean = np.median(c, 0)
        self.spread = np.maximum(np.percentile(np.abs(c - self.mean), 90, axis=0), 0.012)
        br = p.sum(1)
        self.bmin = float(np.percentile(br, 3)) * 0.6
        self.bmax = float(np.percentile(br, 97)) * 1.35 + 20
        self.rgb = np.median(p, 0)

    def tol(self):
        return np.maximum(2.2 * self.spread, 0.035)

    def mask(self, img):
        a = img[..., :3].astype(float)
        c = chroma(a)
        br = a.sum(-1)
        m = np.all(np.abs(c - self.mean) < self.tol(), axis=-1)
        return m & (br >= self.bmin) & (br <= self.bmax)

    def describe(self):
        return {"chroma": [round(float(x), 3) for x in self.mean],
                "tol": [round(float(x), 3) for x in self.tol()],
                "rgb": [int(x) for x in self.rgb], "bright": [int(self.bmin), int(self.bmax)]}


def fit_velocity(ts, xs):
    """Least-squares slope (per step) of xs (k x d) over ts."""
    ts = np.asarray(ts, float)
    xs = np.asarray(xs, float)
    if len(ts) < 2:
        return None
    t = ts - ts.mean()
    den = float((t * t).sum())
    if den <= 0:
        return None
    return (t[:, None] * (xs - xs.mean(0))).sum(0) / den

"""Colour-mask perception on 256x256 RGB images (front camera calibrated, fixed)."""
import numpy as np

FRONT_E = np.array([[0.0, 1.0, 0.0, 0.0],
                    [0.8944, 0.0, -0.4472, -0.0894],
                    [-0.4472, 0.0, -0.8944, 0.4919]])
FRONT_K = np.array([[128.0, 0, 128.0], [0, 128.0, 128.0], [0, 0, 1.0]])
# Biases measured against expert waypoints in the 25 demos (true - perceived).
CUBE_BIAS = np.array([0.0018, 0.0019])
TARGET_BIAS = np.array([0.0044, 0.0025])


def set_front_calibration(E=None, K=None):
    global FRONT_E, FRONT_K
    if E is not None:
        FRONT_E = np.asarray(E, float).reshape(3, 4)
    if K is not None:
        FRONT_K = np.asarray(K, float).reshape(3, 3)


def backproject_plane(u, v, z):
    ray = np.linalg.inv(FRONT_K) @ np.array([u, v, 1.0])
    R = FRONT_E[:, :3]; t = FRONT_E[:, 3]
    C = -R.T @ t; d = R.T @ ray
    s = (z - C[2]) / d[2]
    return C + s * d


def backproject_many(xs, ys, z):
    Kinv = np.linalg.inv(FRONT_K)
    R = FRONT_E[:, :3]; t = FRONT_E[:, 3]
    C = -R.T @ t
    pts = np.stack([xs, ys, np.ones_like(xs)], 0).astype(float)
    d = R.T @ (Kinv @ pts)
    s = (z - C[2]) / d[2]
    return (C[:, None] + s * d).T


def project(p):
    pc = FRONT_E[:, :3] @ np.asarray(p, float) + FRONT_E[:, 3]
    uv = FRONT_K @ pc
    return uv[:2] / uv[2]


def _label(mask):
    try:
        from scipy import ndimage
        lab, n = ndimage.label(mask)
        return lab, n
    except Exception:
        # simple BFS labelling fallback
        h, w = mask.shape
        lab = np.zeros((h, w), int); n = 0
        for y0 in range(h):
            for x0 in range(w):
                if mask[y0, x0] and lab[y0, x0] == 0:
                    n += 1; stack = [(y0, x0)]; lab[y0, x0] = n
                    while stack:
                        y, x = stack.pop()
                        for yy, xx in ((y+1, x), (y-1, x), (y, x+1), (y, x-1)):
                            if 0 <= yy < h and 0 <= xx < w and mask[yy, xx] and lab[yy, xx] == 0:
                                lab[yy, xx] = n; stack.append((yy, xx))
        return lab, n


def largest(mask, min_px=1):
    if mask.sum() < min_px:
        return None
    lab, n = _label(mask)
    if n == 0:
        return None
    sizes = np.bincount(lab.ravel())[1:]
    m = lab == (1 + int(np.argmax(sizes)))
    if m.sum() < min_px:
        return None
    return m


def masks(img):
    a = img[..., :3].astype(int); R, G, B = a[..., 0], a[..., 1], a[..., 2]
    red = (R > 120) & (G < 50) & (B < 50)
    peg = (R > 170) & (R - G > 70) & (B > 0.72 * G) & (G > 70) & (G < 150) & (B < 130)
    purple = (B > 150) & (R > 120) & (G < 130) & (B - G > 60)
    return red, peg, purple


def dark_grey(img):
    a = img[..., :3].astype(int); mx = a.max(-1); mn = a.min(-1)
    return (mx < 80) & (mx - mn < 20)


def wrap(a, period=2 * np.pi):
    return (a + period / 2) % period - period / 2


def perceive_front(img):
    """Return dict with cube (xy, yaw), target xy, peg (center xy, angle mod pi) or None entries."""
    red, peg, pur = masks(img)
    out = {"cube": None, "cube_yaw": 0.0, "target": None, "peg": None, "peg_angle": None,
           "n_cube": 0, "n_top": 0, "n_target": 0, "n_peg": 0}
    r = largest(red, 15)
    if r is not None:
        out["n_cube"] = int(r.sum())
        a = img[..., 0].astype(int)
        top = r & (a > 215)
        ys, xs = np.nonzero(top)
        out["n_top"] = len(xs)
        if len(xs) >= 8:
            c = backproject_plane(xs.mean(), ys.mean(), 0.04)[:2] + CUBE_BIAS
            P = backproject_many(xs.astype(float), ys.astype(float), 0.04)[:, :2]
            best = None
            for th in np.linspace(0, np.pi / 2, 91)[:-1]:
                cs, sn = np.cos(th), np.sin(th)
                Q = P @ np.array([[cs, -sn], [sn, cs]])
                area = np.ptp(Q[:, 0]) * np.ptp(Q[:, 1])
                if best is None or area < best[0]:
                    best = (area, th)
            out["cube_yaw"] = float(wrap(best[1], np.pi / 2))
        else:
            ys, xs = np.nonzero(r)
            c = backproject_plane(xs.mean(), ys.mean(), 0.03)[:2] + np.array([-0.005, 0.001])
        out["cube"] = c
    p = largest(pur, 15)
    if p is not None:
        ys, xs = np.nonzero(p)
        out["n_target"] = len(xs)
        out["target"] = backproject_plane(xs.mean(), ys.mean(), 0.0)[:2] + TARGET_BIAS
    g = largest(peg, 15)
    if g is not None:
        ys, xs = np.nonzero(g)
        out["n_peg"] = len(xs)
        W = backproject_many(xs.astype(float), ys.astype(float), 0.01)[:, :2]
        c = W.mean(0)
        ev, evec = np.linalg.eigh(np.cov((W - c).T))
        d = evec[:, 1]
        proj = (W - c) @ d
        out["peg"] = c
        out["peg_angle"] = float(wrap(np.arctan2(d[1], d[0]), np.pi))
        out["peg_len"] = float(proj.max() - proj.min())
    return out


# ---------------- manner classification from the conditioning video -------------
def wrist_features(wrist_frames):
    pegf, held = [], []
    for w in wrist_frames:
        _, p, _ = masks(w)
        pegf.append(p.mean())
        held.append(dark_grey(w)[180:, 100:156].mean())
    pegf = np.array(pegf); held = np.array(held)
    return {"peg_frac": float(np.mean(pegf > 0.08)), "held_frac": float(np.mean(held > 0.1)),
            "n": len(wrist_frames)}


def front_features(front_frames):
    def cube_w(img):
        red, _, _ = masks(img)
        r = largest(red, 10)
        if r is None:
            return None
        ys, xs = np.nonzero(r)
        return backproject_plane(xs.mean(), ys.mean(), 0.03)[:2]

    def peg_w(img):
        _, peg, _ = masks(img)
        g = largest(peg, 10)
        if g is None:
            return None
        ys, xs = np.nonzero(g)
        return backproject_plane(xs.mean(), ys.mean(), 0.01)[:2]
    out = {"peg_move": None, "cube_dev": None, "n": len(front_frames)}
    if len(front_frames) < 3:
        return out
    p0 = peg_w(front_frames[0]); pl = peg_w(front_frames[-1])
    if p0 is not None and pl is not None:
        out["peg_move"] = float(np.linalg.norm(pl - p0))
    sizes = []
    for x in front_frames:
        r = largest(masks(x)[0], 10)
        sizes.append(0 if r is None else int(r.sum()))
    if sizes[0] > 0:
        out["size_ratio"] = float(max(sizes) / sizes[0])
    cw = [cube_w(x) for x in front_frames]
    valid = [c for c in cw if c is not None]
    if cw[0] is not None and len(valid) >= 3:
        c0 = cw[0]; cl = valid[-1]
        seg = cl - c0; L = np.linalg.norm(seg)
        if L > 0.02:
            u = seg / L
            dev = [abs((c - c0)[0] * u[1] - (c - c0)[1] * u[0]) for c in valid]
            out["cube_dev"] = float(max(dev))
        out["cube_move"] = float(L)
    return out


def classify(wrist_frames, front_frames, n_steps=None):
    """Return (manner, votes dict). manner in {'peg','pick','push'} or None."""
    votes = {"peg": 0.0, "pick": 0.0, "push": 0.0}
    info = {}
    if wrist_frames is not None and len(wrist_frames) >= 6:
        wf = wrist_features(wrist_frames); info["wrist"] = wf
        if wf["peg_frac"] > 0.45:
            votes["peg"] += 2
        elif wf["held_frac"] > 0.15:
            votes["pick"] += 2
        else:
            votes["push"] += 2
    if front_frames is not None and len(front_frames) >= 6:
        ff = front_features(front_frames); info["front"] = ff
        if (ff.get("cube_dev") or 0) > 0.05 or (ff.get("size_ratio") or 0) > 1.31:
            votes["pick"] += 1.5
        elif ff["peg_move"] is not None and ff["peg_move"] > 0.10:
            votes["peg"] += 1.0
        else:
            votes["push"] += 1.0
    if n_steps is not None:
        info["n_steps"] = n_steps
        if n_steps < 200:
            votes["push"] += 1.0
        else:
            votes["peg"] += 0.5; votes["pick"] += 0.5
    info["votes"] = votes
    if max(votes.values()) <= 0:
        return None, info
    return max(votes, key=votes.get), info

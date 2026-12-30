"""Grey target discs on the table from the front RGB image (fixed, known front calibration)."""
import numpy as np
try:
    from scipy import ndimage
    _label = ndimage.label
except Exception:  # pragma: no cover - fallback connected components (4-neighbour)
    def _label(m):
        H, W = m.shape; lab = np.zeros((H, W), int); n = 0
        for y0 in range(H):
            for x0 in range(W):
                if m[y0, x0] and not lab[y0, x0]:
                    n += 1; st = [(y0, x0)]; lab[y0, x0] = n
                    while st:
                        y, x = st.pop()
                        for yy, xx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                            if 0 <= yy < H and 0 <= xx < W and m[yy, xx] and not lab[yy, xx]:
                                lab[yy, xx] = n; st.append((yy, xx))
        return lab, n

K_FRONT = np.array([[128., 0, 128.], [0, 128., 128.], [0, 0, 1.]])
E_FRONT = np.array([[0., 1., 0., 0.], [0.8944272, 0., -0.4472136, -0.0894427], [-0.4472136, 0., -0.8944272, 0.4919350]])
DISC_Z = 0.014


def ray_plane(u, v, h, K=K_FRONT, E=E_FRONT):
    R = E[:, :3]; t = E[:, 3]; C = -R.T @ t
    d = np.array([(u + 0.5 - K[0, 2]) / K[0, 0], (v + 0.5 - K[1, 2]) / K[1, 1], 1.0])
    dw = R.T @ d; s = (h - C[2]) / dw[2]
    return C + s * dw


def detect_discs(img, min_px=12, max_px=220):
    a = np.asarray(img)[..., :3].astype(int)
    sat = a.max(-1) - a.min(-1); val = a.mean(-1)
    m = (sat < 14) & (val > 120) & (val < 235)
    m[:20] = False  # background wall / robot base
    lab, n = _label(m)
    out = []
    for j in range(1, n + 1):
        ys, xs = np.nonzero(lab == j)
        if not (min_px <= len(xs) <= max_px):
            continue
        h = ys.max() - ys.min() + 1; w = xs.max() - xs.min() + 1
        if w < 4 or h < 2 or w / h > 4.5 or h / w > 1.6:
            continue
        P = ray_plane(xs.mean(), ys.mean(), DISC_Z)
        out.append(dict(xy=P[:2], px=len(xs), uv=(xs.mean(), ys.mean()), wh=(w, h)))
    return out


def theta_from_discs(S, discs, step=0.14, tol=0.025, kmax=4):
    """Line angles implied by discs lying on S + k*step*u. Returns list of (theta, weight)."""
    S = np.asarray(S, float); res = []
    for d in discs:
        v = d['xy'] - S; r = np.linalg.norm(v)
        k = int(round(r / step))
        if k < 1 or k > kmax or abs(r - k * step) > tol:
            continue
        th = np.arctan2(v[0], v[1])
        # fold to a line angle in (-pi/2, pi/2]
        if th > np.pi / 2:
            th -= np.pi
        elif th <= -np.pi / 2:
            th += np.pi
        res.append((th, k))
    return res


def theta_prior(S, discs, max_abs_deg=36.0):
    """Robust line angle from detected discs; None if no consistent disc."""
    ths = theta_from_discs(S, discs)
    ths = [(t, k) for t, k in ths if abs(np.degrees(t)) <= max_abs_deg]
    if not ths:
        return None, 0
    vals = np.array([t for t, _ in ths]); w = np.array([k for _, k in ths], float)
    med = np.median(vals)
    keep = np.abs(vals - med) < np.radians(4)
    if not keep.any():
        return None, 0
    return float(np.sum(vals[keep] * w[keep]) / np.sum(w[keep])), int(keep.sum())

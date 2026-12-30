"""Disc detection from world points and 5x5 similarity-grid fitting."""
import numpy as np

N = 5


def merge_points(pts, w=None, radius=0.02):
    """Greedy weighted merge of 2-D points closer than radius."""
    pts = np.asarray(pts, float).reshape(-1, 2)
    w = np.ones(len(pts)) if w is None else np.asarray(w, float)
    order = np.argsort(-w)
    used = np.zeros(len(pts), bool)
    out, ow = [], []
    for i in order:
        if used[i]:
            continue
        d = np.linalg.norm(pts - pts[i], axis=1)
        sel = (d < radius) & ~used
        used |= sel
        out.append((pts[sel] * w[sel, None]).sum(0) / w[sel].sum())
        ow.append(w[sel].sum())
    return np.array(out), np.array(ow)


def fit_grid(pts, w=None, spacing=None, angle=None, region=None):
    """Fit a 5x5 similarity grid to candidate disc centres.

    Returns dict(center, a1, a2, cells{(i,j): xy}, score, inliers) with i along a1 (~+x), j along a2 (~+y),
    indices 1..5. spacing/angle can be fixed (e.g. video grid: 0.09, 0).
    """
    pts = np.asarray(pts, float).reshape(-1, 2)
    if len(pts) < 4:
        return None
    w = np.ones(len(pts)) if w is None else np.asarray(w, float)
    # nearest-neighbour vectors -> spacing and angle
    D = np.linalg.norm(pts[:, None] - pts[None], axis=2)
    np.fill_diagonal(D, np.inf)
    nn = D.argmin(1)
    vecs = pts[nn] - pts
    lens = np.linalg.norm(vecs, axis=1)
    if spacing is None:
        good = lens < 0.2
        spacing = float(np.median(lens[good])) if good.any() else 0.09
    if angle is None:
        sel = np.abs(lens - spacing) < 0.25 * spacing
        ang = np.arctan2(vecs[sel, 1], vecs[sel, 0]) if sel.any() else np.array([0.0])
        # mod 90 deg, circular mean of 4*angle
        a4 = np.angle(np.mean(np.exp(4j * ang))) / 4.0
        angle = float(a4)
    best = None
    for it in range(3):
        c, s = np.cos(angle), np.sin(angle)
        a1 = spacing * np.array([c, s]); a2 = spacing * np.array([-s, c])
        A = np.stack([a1, a2], 1)
        # choose origin from a reference point: try each point as some lattice node
        Ainv = np.linalg.inv(A)
        frac_ref = None
        q = (pts - pts[0]) @ Ainv.T
        # robust phase: circular mean of fractional parts
        ph = np.angle(np.sum(w[:, None] * np.exp(2j * np.pi * q), 0)) / (2 * np.pi)
        origin = pts[0] + A @ ph
        q = (pts - origin) @ Ainv.T
        qi = np.round(q)
        resid = np.linalg.norm((q - qi) @ A.T, axis=1)
        inl = resid < 0.3 * spacing
        # choose 5x5 window maximising inlier weight
        best = None
        for i0 in range(int(qi[inl, 0].min()) - 4 if inl.any() else -4, int(qi[inl, 0].max()) + 1 if inl.any() else 1):
            for j0 in range(int(qi[inl, 1].min()) - 4 if inl.any() else -4, int(qi[inl, 1].max()) + 1 if inl.any() else 1):
                inwin = inl & (qi[:, 0] >= i0) & (qi[:, 0] < i0 + N) & (qi[:, 1] >= j0) & (qi[:, 1] < j0 + N)
                sc = w[inwin].sum()
                if region is not None:
                    pass
                if best is None or sc > best[0]:
                    best = (sc, i0, j0, inwin)
        sc, i0, j0, inwin = best
        idx = qi[inwin] - np.array([i0, j0])
        P = pts[inwin]
        if len(P) >= 3:
            # least squares similarity: P = C + u*idx0 + v*perp(idx0), idx centred at 2
            I = idx - 2.0
            # unknowns: cx, cy, p, q where a1=(p,q), a2=(-q,p)
            M = np.zeros((2 * len(P), 4)); b = P.reshape(-1)
            M[0::2, 0] = 1; M[1::2, 1] = 1
            M[0::2, 2] = I[:, 0]; M[0::2, 3] = -I[:, 1]
            M[1::2, 2] = I[:, 1]; M[1::2, 3] = I[:, 0]
            sol, *_ = np.linalg.lstsq(M, b, rcond=None)
            centre = sol[:2]; p_, q_ = sol[2], sol[3]
            spacing_new = float(np.hypot(p_, q_)); angle_new = float(np.arctan2(q_, p_))
        else:
            centre = origin + A @ np.array([i0 + 2, j0 + 2]); spacing_new, angle_new = spacing, angle
        spacing, angle = spacing_new, angle_new
    # canonicalise angle to (-45, 45]
    while angle > np.pi / 4: angle -= np.pi / 2
    while angle <= -np.pi / 4: angle += np.pi / 2
    c, s = np.cos(angle), np.sin(angle)
    a1 = spacing * np.array([c, s]); a2 = spacing * np.array([-s, c])
    cells = {(i, j): centre + (i - 3) * a1 + (j - 3) * a2 for i in range(1, 6) for j in range(1, 6)}
    # final inliers
    C = np.array(list(cells.values()))
    dmin = np.min(np.linalg.norm(pts[:, None] - C[None], axis=2), axis=1)
    inl = dmin < 0.3 * spacing
    return dict(center=centre, spacing=spacing, angle=angle, a1=a1, a2=a2, cells=cells,
                n_inliers=int(inl.sum()), n_points=len(pts), rms=float(np.sqrt(np.mean(dmin[inl] ** 2))) if inl.any() else 1.0)

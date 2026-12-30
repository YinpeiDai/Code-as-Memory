"""Route planning: map the demo stick-tip path into the execution layout."""
import numpy as np

WS_XMIN = -0.45  # exclude robot base
CF_B = 1.38

def line_targets(targets):
    """Filter targets to the disc line, order along the line (+y oriented). Returns (N,2) array."""
    pts = np.array([t['c'][:2] for t in targets if t['c'][0] > WS_XMIN and abs(t['c'][1]) < 0.55])
    if len(pts) < 2:
        return pts
    c = pts.mean(0)
    U, S, Vt = np.linalg.svd(pts - c)
    d = Vt[0]
    if d[1] < 0:
        d = -d
    order = np.argsort((pts - c) @ d)
    return pts[order]

def stick_dz_raw(wrist_depth_m, K, pos, quat, tcp):
    """Height of the lowest visible stick point above the tcp (robot high above table)."""
    from geom import backproject
    m = (wrist_depth_m > 0) & (wrist_depth_m < 0.3)
    if m.sum() < 50:
        return None
    P, vs, us = backproject(wrist_depth_m, K, pos, quat, m)
    zs = np.sort(P[:, 2])
    low = zs[min(5, len(zs) - 1)]
    return float(low - tcp[2]), P

def similarity(A, B):
    """Find s,R,t with B ~ s R A + t (2D)."""
    A = np.asarray(A, float); B = np.asarray(B, float)
    ma, mb = A.mean(0), B.mean(0)
    A0, B0 = A - ma, B - mb
    H = A0.T @ B0
    U, S, Vt = np.linalg.svd(H)
    D = np.eye(2)
    if np.linalg.det(Vt.T @ U.T) < 0:
        D[1, 1] = -1
    R = Vt.T @ D @ U.T
    s = np.trace(np.diag(S) @ D) / max((A0 ** 2).sum(), 1e-9)
    t = mb - s * R @ ma
    res = np.sqrt(((s * A @ R.T + t - B) ** 2).sum(1)).max()
    return s, R, t, res

def match_discs(Dd, De):
    """Correspond demo and exec disc lists (ordered). Handles equal counts; else best offset."""
    nd, ne = len(Dd), len(De)
    best = None
    n = min(nd, ne)
    for od in range(nd - n + 1):
        for oe in range(ne - n + 1):
            s, R, t, res = similarity(Dd[od:od + n], De[oe:oe + n])
            if best is None or res < best[-1]:
                best = (s, R, t, res)
    return best

def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi

def segment_demo(tip, D, z_low, near=0.025):
    """tip: (T,3) demo tip path. D: (N,2) ordered demo discs.
    Returns start_index, list of visits [(frame, disc_idx)]."""
    T = len(tip)
    low = np.nonzero(tip[:, 2] < z_low + 0.012)[0]
    if len(low) == 0:
        return None, []
    s = int(low[0])
    dist = np.linalg.norm(tip[:, None, :2] - D[None], axis=2)  # T,N
    j = np.argmin(dist, 1); dmin = dist[np.arange(T), j]
    visits = []
    t = s
    while t < T:
        if dmin[t] < near and tip[t, 2] < z_low + 0.03:
            k = j[t]; t2 = t
            while t2 + 1 < T and j[t2 + 1] == k and dist[t2 + 1, k] < near:
                t2 += 1
            seg = np.arange(t, t2 + 1)
            tb = int(seg[np.argmin(dist[seg, k])])
            if not visits or visits[-1][1] != k:
                visits.append((tb, int(k)))
            t = t2 + 1
        else:
            t += 1
    return s, visits

def resample(pts, step):
    """Resample polyline (N,d>=2) by xy arc length."""
    pts = np.asarray(pts, float)
    if len(pts) < 2:
        return pts
    seg = np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    L = s[-1]
    n = max(2, int(np.ceil(L / step)) + 1)
    q = np.linspace(0, L, n)
    return np.stack([np.interp(q, s, pts[:, c]) for c in range(pts.shape[1])], 1)

def build_plan(demo_tcp, dz_demo, D_demo, D_exec, B_exec, dz_exec, yaw_mode, z_tip=None,
               step=0.008, log=print, rmin_pad=0.003, ellipse=True):
    """Return list of segments. Each segment dict(kind=..., ...).
    Waypoints are (x, y, z_tcp, yaw) for the tcp."""
    tip = np.array(demo_tcp, float).copy(); tip[:, 2] += dz_demo
    z_low = float(np.percentile(tip[:, 2], 5))
    if z_tip is None:
        z_tip = z_low
    s0, visits = segment_demo(tip, D_demo, z_low)
    sim = match_discs(D_demo, D_exec)
    sc, R, t, res = sim
    log('similarity s=%.3f yaw=%.2fdeg res=%.4f visits=%s' % (sc, np.degrees(np.arctan2(R[1, 0], R[0, 0])), res,
                                                             [v[1] for v in visits]))
    M = lambda xy: sc * np.asarray(xy) @ R.T + t
    Dm = M(D_demo)
    # line angle in exec
    ld = D_exec[-1] - D_exec[0]
    alpha = np.arctan2(ld[1], ld[0]) % np.pi  # [0, pi)
    segs = []
    if not visits:
        return segs, dict(sim=sim, visits=visits, z_tip=z_tip)
    start_xy = M(tip[visits[0][0], :2])
    segs.append(dict(kind='start', xy=start_xy, disc=visits[0][1]))
    for a in range(len(visits) - 1):
        f0, i0 = visits[a]; f1, i1 = visits[a + 1]
        pts = tip[f0:f1 + 1, :2]
        P = M(pts)
        P = resample(P, step)
        # board centre: detected board nearest the mid of the two discs, else midpoint
        Dx = D_exec if len(D_exec) == len(D_demo) else Dm
        bc = 0.5 * (Dx[i0] + Dx[i1])   # board centre = midpoint of the two discs
        if yaw_mode and ellipse:
            a_ = 0.5 * np.linalg.norm(Dx[i1] - Dx[i0])
            e1 = (Dx[i1] - Dx[i0]) / (2 * a_); e2 = np.array([-e1[1], e1[0]])
            v = (P - bc) @ e2
            sgn = 1.0 if v[np.argmax(np.abs(v))] > 0 else -1.0
            b_ = float(np.clip(max(np.max(np.abs(v)), CF_B * a_), 0.6 * a_, 2.0 * a_))
            e2 = e2 * sgn
            tt = np.linspace(0, np.pi, 400)
            P = bc[None] - (a_ + rmin_pad) * np.cos(tt)[:, None] * e1[None] + b_ * np.sin(tt)[:, None] * e2[None]
            P[0] = Dx[i0]; P[-1] = Dx[i1]
            P = resample(P, step)
            log('  ellipse %d->%d a=%.3f b=%.3f side=%+d' % (i0, i1, a_, b_, sgn))
        r = P - bc
        rn = np.linalg.norm(r, axis=1)
        rmin = 0.5 * np.linalg.norm(Dx[i1] - Dx[i0]) + rmin_pad
        if rmin_pad > -1 and not (yaw_mode and ellipse):
            sc_ = np.maximum(rn, rmin) / np.maximum(rn, 1e-6)
            P = bc + r * sc_[:, None]
            P = resample(P, step)
            r = P - bc
        phi = np.unwrap(np.arctan2(r[:, 1], r[:, 0]))
        sweep = phi[-1] - phi[0]
        if yaw_mode:
            # hand long axis along the direction of motion: yaw = heading + pi/2 (mod pi),
            # shifted by k*pi so the mid-arc yaw is near alpha - pi/2, clipped to [alpha-pi, alpha]
            n = len(P); h = 3
            v = P[np.minimum(np.arange(n) + h, n - 1)] - P[np.maximum(np.arange(n) - h, 0)]
            head = np.unwrap(np.arctan2(v[:, 1], v[:, 0])) + np.pi / 2
            midv = 0.5 * (head[0] + head[-1])
            k = np.round((alpha - np.pi / 2 - midv) / np.pi)
            yaw = np.clip(head + k * np.pi, alpha - np.pi, alpha)
        else:
            yaw = np.zeros(len(P))
        W = np.column_stack([P, np.full(len(P), z_tip - dz_exec), yaw])
        segs.append(dict(kind='arc', W=W, i0=i0, i1=i1, sweep=float(sweep), board=bc))
    return segs, dict(sim=sim, visits=visits, z_tip=z_tip, alpha=alpha, start=s0)

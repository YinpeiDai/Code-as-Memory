"""Button-lattice perception from the front depth camera (helpers shared by policy.py)."""

BTN_Z_LO = 0.008     # button tops sit ~0.015-0.018 m above the table (z=0)
BTN_Z_HI = 0.035
CLUSTER_R = 0.025    # m, greedy xy clustering radius for button pixels
MIN_PIX = 5


def _world_points(depth, K, E):
    d = np.asarray(depth, dtype=float) / 1000.0
    K = np.asarray(K, dtype=float)
    E = np.asarray(E, dtype=float)
    h, w = d.shape
    v, u = np.mgrid[0:h, 0:w]
    m = d > 0
    x = (u - K[0, 2]) / K[0, 0] * d
    y = (v - K[1, 2]) / K[1, 1] * d
    pc = np.stack([x, y, d], -1)
    pw = (pc - E[:, 3]) @ E[:, :3]
    return pw, m


def _clusters(P):
    """Greedy xy clustering; P (N,3). Returns list of (centre_xyz, count)."""
    sums = []
    cnts = []
    cents = np.zeros((0, 2))
    for p in P:
        if len(cents):
            dd = np.hypot(cents[:, 0] - p[0], cents[:, 1] - p[1])
            k = int(np.argmin(dd))
            if dd[k] < CLUSTER_R:
                sums[k] = sums[k] + p
                cnts[k] += 1
                cents[k] = sums[k][:2] / cnts[k]
                continue
        sums.append(p.copy())
        cnts.append(1)
        cents = np.vstack([cents, p[None, :2]])
    return [(sums[k] / cnts[k], cnts[k]) for k in range(len(cnts)) if cnts[k] >= MIN_PIX]


def _fit_lattice(frame):
    """Detect the button lattice in one frame.

    Returns dict(ok, centers [[x,y],..], spacing, theta, center [x,y], top_z, n) or ok=False.
    theta is the lattice axis angle folded into (-45deg, 45deg].
    """
    depth = getattr(frame, "front_depth", None)
    K = getattr(frame, "front_K", None)
    E = getattr(frame, "front_extrinsic", None)
    if depth is None or K is None or E is None:
        return {"ok": False, "reason": "no depth"}
    pw, m = _world_points(depth, K, E)
    sel = m & (pw[..., 2] > BTN_Z_LO) & (pw[..., 2] < BTN_Z_HI)
    P = pw[sel]
    if len(P) < 50:
        return {"ok": False, "reason": "few pixels"}
    if len(P) > 6000:
        P = P[:: int(math.ceil(len(P) / 6000.0))]
    cl = _clusters(P)
    if len(cl) < 4:
        return {"ok": False, "reason": "few clusters"}
    C = np.array([c[0] for c in cl])
    xy = C[:, :2]
    D = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
    D[np.arange(len(xy)), np.arange(len(xy))] = 9.0
    nn = D.min(axis=1)
    s0 = float(np.median(nn))
    # keep clusters with >=2 neighbours at about the lattice spacing
    nb = ((D > 0.75 * s0) & (D < 1.25 * s0)).sum(axis=1)
    keep = (np.abs(nn - s0) < 0.25 * s0) & (nb >= 2)
    if keep.sum() < 4:
        return {"ok": False, "reason": "lattice not found"}
    xy = xy[keep]
    Z = C[keep, 2]
    D = D[keep][:, keep]
    angs = []
    dists = []
    for i in range(len(xy)):
        for j in range(len(xy)):
            if i != j and 0.75 * s0 < D[i, j] < 1.25 * s0:
                dv = xy[j] - xy[i]
                angs.append(math.atan2(dv[1], dv[0]))
                dists.append(D[i, j])
    a4 = np.array(angs) * 4.0
    theta = math.atan2(float(np.mean(np.sin(a4))), float(np.mean(np.cos(a4)))) / 4.0
    s = float(np.median(dists))
    # Integer lattice indices relative to one button; the lattice centre is the middle of the
    # index range (robust to a few occluded buttons, unlike the plain mean).
    ax = np.array([math.cos(theta), math.sin(theta)])
    ay = np.array([-math.sin(theta), math.cos(theta)])
    rel = xy - xy[0]
    gi = np.round(rel @ ax / s)
    gj = np.round(rel @ ay / s)
    base = xy - np.outer(gi, ax) * s - np.outer(gj, ay) * s
    b0 = base.mean(axis=0)
    mi = 0.5 * (gi.min() + gi.max())
    mj = 0.5 * (gj.min() + gj.max())
    cen = b0 + ax * s * mi + ay * s * mj
    return {"ok": True, "centers": xy.tolist(), "spacing": s, "theta": theta,
            "center": [float(cen[0]), float(cen[1])], "top_z": float(np.median(Z)), "n": int(len(xy)),
            "dims": [int(gi.max() - gi.min() + 1), int(gj.max() - gj.min() + 1)]}


def _to_grid(lat, p):
    c, s, t = lat["center"], lat["spacing"], lat["theta"]
    dx, dy = p[0] - c[0], p[1] - c[1]
    return ((dx * math.cos(t) + dy * math.sin(t)) / s, (-dx * math.sin(t) + dy * math.cos(t)) / s)


def _from_grid(lat, g):
    c, s, t = lat["center"], lat["spacing"], lat["theta"]
    u, v = g[0] * s, g[1] * s
    return (c[0] + u * math.cos(t) - v * math.sin(t), c[1] + u * math.sin(t) + v * math.cos(t))


def _snap_center(lat, p, frac=0.35):
    """Nearest detected button centre within frac*spacing of p, else p itself."""
    best = None
    bd = 9.0
    for q in lat["centers"]:
        d = math.hypot(q[0] - p[0], q[1] - p[1])
        if d < bd:
            bd, best = d, q
    if best is not None and bd < frac * lat["spacing"]:
        return [float(best[0]), float(best[1])], bd
    return [float(p[0]), float(p[1])], bd


def _map_nodes(nodes, lat_demo, lat_exec):
    """Map demo-board nodes onto the execution board through integer lattice coordinates.

    The demo TCP dwell points sit at a small world-frame offset from the depth-detected button
    centroids (front-camera side-wall bias plus stick offset, ~3-5 mm); that mean offset is
    measured on the demo and re-applied on the execution board (clipped to 1 cm).
    """
    snapped = []
    offs = []
    info = []
    for p in nodes:
        q, d0 = _snap_center(lat_demo, p)
        g = _to_grid(lat_demo, q)
        gi = (int(round(g[0])), int(round(g[1])))
        w = _from_grid(lat_exec, gi)
        r, d1 = _snap_center(lat_exec, w)
        snapped.append(r)
        if d0 < 0.35 * lat_demo["spacing"]:
            offs.append([p[0] - q[0], p[1] - q[1]])
        info.append([gi[0], gi[1], round(d0, 4), round(d1, 4)])
    off = np.mean(np.array(offs), axis=0) if offs else np.zeros(2)
    nrm = float(np.linalg.norm(off))
    if nrm > 0.01:
        off = off * (0.01 / nrm)
    out = [[float(r[0] + off[0]), float(r[1] + off[1])] for r in snapped]
    return out, info, [float(off[0]), float(off[1])], snapped


def _stick_tip_offset(frame):
    """Stick tip minus measured TCP (world xyz, m) from wrist depth, or None.

    Stick pixels: back-projected wrist depth points more than 0.1 m above the table and within
    0.15 m (xy) of the TCP, valid when the TCP is high above the board (start pose). The tip is
    the mean of points within 3 mm of the lowest one.
    """
    depth = getattr(frame, "wrist_depth", None)
    K = getattr(frame, "wrist_K", None)
    E = getattr(frame, "wrist_extrinsic", None)
    if depth is None or K is None or E is None:
        return None
    t = [float(v) for v in frame.tcp[:3]]
    if t[2] < 0.2:
        return None
    pw, m = _world_points(depth, K, E)
    sel = m & (pw[..., 2] > 0.1) & (np.hypot(pw[..., 0] - t[0], pw[..., 1] - t[1]) < 0.15)
    P = pw[sel]
    if len(P) < 30:
        return None
    zmin = float(P[:, 2].min())
    tip = P[P[:, 2] < zmin + 0.003].mean(axis=0)
    return [float(tip[0] - t[0]), float(tip[1] - t[1]), float(tip[2] - t[2])]

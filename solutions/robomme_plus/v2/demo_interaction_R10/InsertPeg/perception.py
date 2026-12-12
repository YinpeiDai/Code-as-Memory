"""Wrist RGB-D hole/peg perception for InsertPeg (depth only; robust to lighting changes).

Geometry is expressed in a TCP-anchored frame: a = along insertion direction u (xy unit),
b = lateral (u rotated +90 deg), z = world height.  Calibrated on assigned demos 0-2
(demo and execution phases) and the R001 demo phase: final successful TCP height equals
(hole floor + peg width + 1.9 mm) - (peg top - TCP) within ~0.8 mm; lateral offset after
correcting the peg-axis slope within ~1 mm.
"""

_Z_CLEAR = 0.0019      # peg-top target above (floor + peg width), fitted on 7 successful insertions


def _backproject(depth, K, E):
    d = np.asarray(depth, dtype=float) / 1000.0
    H, W = d.shape
    vv, uu = np.mgrid[0:H, 0:W]
    K = np.asarray(K, dtype=float)
    E = np.asarray(E, dtype=float)
    R = E[:, :3]
    t = E[:, 3]
    C = -R.T @ t
    rays = np.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], np.ones((H, W))], -1) @ R
    P = C + rays * d[..., None]
    return P, rays, C, d > 0


def _analyze(depth, K, E, tcp, u):
    P, rays, C, valid = _backproject(depth, K, E)
    u = np.asarray(u, dtype=float)
    v = np.array([-u[1], u[0]])
    rel = P[..., :2] - tcp[:2]
    a = rel @ u
    b = rel @ v
    z = P[..., 2]
    peg = valid & (np.abs(b) < 0.03) & (z > tcp[2]) & (z < tcp[2] + 0.03) & (a > -0.03) & (a < 0.2)
    sel = valid & (z > 0.015) & (a > 0.0) & (a < 0.25) & ~peg
    if sel.sum() < 200:
        return None
    hist, edges = np.histogram(a[sel], bins=np.arange(0.0, 0.25, 0.002))
    af = edges[int(np.argmax(hist))] + 0.001
    face = sel & (np.abs(a - af) < 0.004)
    if face.sum() < 100:
        return None
    coef = np.array([af, 0.0, 0.0])
    for k in range(4):
        A = np.stack([np.ones(int(face.sum())), b[face], z[face]], 1)
        coef = np.linalg.lstsq(A, a[face], rcond=None)[0]
        res = a - (coef[0] + coef[1] * b + coef[2] * z)
        face = sel & (np.abs(res) < 0.0025)
        if face.sum() < 100:
            return None
    res = a - (coef[0] + coef[1] * b + coef[2] * z)
    beyond = valid & (res > 0.004) & ~peg
    front = valid & (res < -0.004)
    ca = (C[:2] - tcp[:2]) @ u
    cb = (C[:2] - tcp[:2]) @ v
    cz = C[2]
    ra = rays[..., :2] @ u
    rb = rays[..., :2] @ v
    rz = rays[..., 2]
    den = ra - coef[1] * rb - coef[2] * rz
    den = np.where(np.abs(den) > 1e-9, den, 1e-9)
    s = (coef[0] + coef[1] * cb + coef[2] * cz - ca) / den
    qb = cb + s * rb
    qz = cz + s * rz
    return {"coef": coef, "qb": qb, "qz": qz, "face": face, "beyond": beyond, "front": front,
            "peg": peg, "a": a, "b": b, "z": z}


def _plane_grid(r, b0, b1, z0, z1, res):
    nb = int(round((b1 - b0) / res))
    nz = int(round((z1 - z0) / res))
    G = np.zeros((nz, nb), dtype=int)
    for cls, val in ((r["beyond"], 2), (r["front"], 3), (r["face"], 1)):
        bi = ((r["qb"][cls] - b0) / res).astype(int)
        zi = ((r["qz"][cls] - z0) / res).astype(int)
        ok = (bi >= 0) & (bi < nb) & (zi >= 0) & (zi < nz)
        G[zi[ok], bi[ok]] = val
    return G


def _hole_rows(G, b0, z0, res):
    nz, nb = G.shape
    rows = []
    for zi in range(nz):
        row = G[zi]
        bi = 0
        while bi < nb:
            if row[bi] == 2:
                bj = bi
                while bj + 1 < nb and (row[bj + 1] == 2 or row[bj + 1] == 0):
                    bj += 1
                while bj > bi and row[bj] == 0:
                    bj -= 1
                L = bi - 1
                Rr = bj + 1
                lf = L >= 0 and bool((row[max(0, L - 2):L + 1] == 1).any())
                rf = Rr < nb and bool((row[Rr:min(nb, Rr + 3)] == 1).any())
                w = (bj - bi + 1) * res
                if lf and rf and 0.008 < w < 0.06:
                    rows.append((z0 + (zi + 0.5) * res, b0 + bi * res, b0 + (bj + 1) * res))
                bi = bj + 1
            else:
                bi += 1
    return rows


def _detect_once(frame, u):
    tcp = np.asarray(frame.tcp, dtype=float).ravel()
    depth = getattr(frame, "wrist_depth", None)
    K = getattr(frame, "wrist_K", None)
    E = getattr(frame, "wrist_extrinsic", None)
    if depth is None or K is None or E is None:
        return {"ok": False, "why": "no wrist depth"}
    r = _analyze(depth, K, E, tcp, u)
    if r is None:
        return {"ok": False, "why": "no face plane"}
    af = float(r["coef"][0])
    out = {"ok": False, "af": af, "plane_c1": float(r["coef"][1]), "why": ""}
    res = 0.001
    b0, z0 = -0.06, 0.0
    G = _plane_grid(r, b0, 0.07, z0, 0.12, res)
    rows = _hole_rows(G, b0, z0, res)
    if len(rows) < 3:
        out["why"] = "hole not visible"
        return out
    rows = np.array(rows)
    cb = (rows[:, 1] + rows[:, 2]) / 2.0
    rows = rows[np.abs(cb - np.median(cb)) < 0.006]
    if len(rows) < 3:
        out["why"] = "hole rows inconsistent"
        return out
    bl = float(np.median(rows[:, 1]))
    br = float(np.median(rows[:, 2]))
    zt = float(rows[:, 0].max() + res / 2)
    a, b, z = r["a"], r["b"], r["z"]
    pg = r["peg"] & (a > 0.02) & (a < af - 0.003)
    if pg.sum() < 30:
        out["why"] = "peg not visible"
        return out
    ptop = float(np.percentile(z[pg], 90))
    top = pg & (np.abs(z - ptop) < 0.002)
    sl = []
    for aa in np.arange(0.02, af, 0.005):
        m = top & (np.abs(a - aa) < 0.0025)
        if m.sum() > 10:
            sl.append((aa, np.percentile(b[m], 1), np.percentile(b[m], 99)))
    if len(sl) < 2:
        out["why"] = "peg top too small"
        return out
    sl = np.array(sl)
    cen = (sl[:, 1] + sl[:, 2]) / 2.0
    pw = float(np.median(sl[:, 2] - sl[:, 1]))
    p = np.polyfit(sl[:, 0], cen, 1)
    peg_b_face = float(np.polyval(p, af))
    bm = r["beyond"] & (r["qb"] > bl + 0.002) & (r["qb"] < br - 0.002) & (z > 0.005) & (r["qz"] < zt + 0.01)
    if bm.sum() < 10:
        out["why"] = "hole floor not visible"
        return out
    floor = float(np.percentile(z[bm], 10))
    out.update({"ok": True, "hole_bl": bl, "hole_br": br, "hole_w": br - bl, "floor": floor,
                "peg_top": ptop, "peg_w": pw, "peg_slope": float(p[0]), "peg_b_face": peg_b_face,
                "db": (bl + br) / 2.0 - peg_b_face,
                "dz": (floor + pw + _Z_CLEAR) - ptop,
                "tcp": [float(x) for x in tcp[:6]]})
    return out


def _detect(frame, u):
    """Two passes: the second uses the peg axis (u rotated by the measured slope) as insertion axis."""
    u = np.asarray(u, dtype=float)
    u = u / max(1e-9, float(np.linalg.norm(u)))
    d1 = _detect_once(frame, u)
    if not d1.get("ok"):
        d1["u"] = [float(u[0]), float(u[1])]
        return d1
    th = math.atan(d1["peg_slope"])
    c, s = math.cos(th), math.sin(th)
    u2 = np.array([c * u[0] - s * u[1], s * u[0] + c * u[1]])
    d2 = _detect_once(frame, u2)
    if not d2.get("ok"):
        d1["u"] = [float(u2[0]), float(u2[1])]
        return d1
    d2["u"] = [float(u2[0]), float(u2[1])]
    return d2


def perceive_hole(obs, axis):
    """Measure hole and held peg in the latest wrist depth frame. axis: [ux, uy] approximate
    insertion direction. Returns db (lateral, along axis rotated +90 deg), dz (height) TCP
    corrections, face distance af, refined axis u and diagnostics."""
    return _detect(obs.current, axis)


def _peg_roll(frame, u):
    """Lateral slope dz/db of the held peg's top face (rad, small angle) in the frame of axis u,
    from wrist depth; None when the peg top is not visible."""
    tcp = np.asarray(frame.tcp, dtype=float).ravel()
    depth = getattr(frame, "wrist_depth", None)
    K = getattr(frame, "wrist_K", None)
    E = getattr(frame, "wrist_extrinsic", None)
    if depth is None or K is None or E is None:
        return None
    P, rays, C, valid = _backproject(depth, K, E)
    u = np.asarray(u, dtype=float)
    u = u / max(1e-9, float(np.linalg.norm(u)))
    v = np.array([-u[1], u[0]])
    rel = P[..., :2] - tcp[:2]
    a = rel @ u
    b = rel @ v
    z = P[..., 2]
    pg = valid & (np.abs(b) < 0.03) & (z > tcp[2]) & (z < tcp[2] + 0.03) & (a > 0.025) & (a < 0.075)
    if pg.sum() < 200:
        return None
    top = float(np.percentile(z[pg], 90))
    sel = pg & (np.abs(z - top) < 0.003)
    if sel.sum() < 200:
        return None
    A = np.stack([np.ones(int(sel.sum())), a[sel], b[sel]], 1)
    c = np.linalg.lstsq(A, z[sel], rcond=None)[0]
    return float(c[2])

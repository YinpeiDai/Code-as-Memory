"""Perception helpers for MoveCube: RGB-D back-projection, colour classes,
connected components and object extraction in world coordinates."""

_DEF_K = [[128.0, 0.0, 128.0], [0.0, 128.0, 128.0], [0.0, 0.0, 1.0]]
_DEF_E = [[0.0, 1.0, 0.0, 0.0], [0.894427, 0.0, -0.447214, -0.089443],
          [-0.447214, 0.0, -0.894427, 0.491935]]


def _arr(frame, name, default=None):
    v = getattr(frame, name, None)
    if v is None:
        return None if default is None else np.asarray(default, dtype=float)
    return np.asarray(v)


def _backproject(frame):
    """World XYZ for every front-camera pixel (H,W,3) and validity mask."""
    depth = _arr(frame, "front_depth")
    if depth is None:
        return None, None
    K = _arr(frame, "front_K", _DEF_K).astype(float).reshape(3, 3)
    E = _arr(frame, "front_extrinsic", _DEF_E).astype(float).reshape(3, 4)
    H, W = depth.shape[:2]
    v, u = np.mgrid[0:H, 0:W]
    z = depth.astype(float) / 1000.0
    x = (u + 0.5 - K[0, 2]) * z / K[0, 0]
    y = (v + 0.5 - K[1, 2]) * z / K[1, 1]
    pc = np.stack([x, y, z], -1)
    P = (pc - E[:, 3]) @ E[:, :3]
    return P, depth > 0


def _project(frame, pts):
    """Project world points (N,3) to front pixel (u,v) arrays."""
    K = _arr(frame, "front_K", _DEF_K).astype(float).reshape(3, 3)
    E = _arr(frame, "front_extrinsic", _DEF_E).astype(float).reshape(3, 4)
    pts = np.asarray(pts, dtype=float).reshape(-1, 3)
    pc = pts @ E[:, :3].T + E[:, 3]
    zc = np.maximum(pc[:, 2], 1e-6)
    u = K[0, 0] * pc[:, 0] / zc + K[0, 2] - 0.5
    v = K[1, 1] * pc[:, 1] / zc + K[1, 2] - 0.5
    return u, v


def _classes(rgb, P, valid):
    r = rgb[..., 0].astype(int)
    g = rgb[..., 1].astype(int)
    b = rgb[..., 2].astype(int)
    h = P[..., 2]
    obj = valid & (h > 0.004) & (h < 0.3) & (P[..., 0] > -0.52)
    L = {}
    L["red"] = obj & (r > 110) & (g < 70) & (b < 70) & (r > 2 * g + 30)
    L["purple"] = valid & (h > -0.01) & (h < 0.03) & (b > 150) & (r > 100) & (b > g + 60) & (r > g + 30)
    L["yellow"] = obj & (r > 130) & (g > 100) & (b < 100) & (r - b > 80) & (g - b > 60)
    L["teal"] = obj & (g > r + 25) & (b > r + 20) & (np.abs(g - b) < 30) & (r < 110)
    low = valid & (h > 0.0015) & (h < 0.3) & (P[..., 0] > -0.52)
    L["pink"] = low & (r > 150) & (r > g + 40) & (b > 100) & (g > 90) & (r - b > 40) & (r - b < 130)
    L["blue"] = obj & (b > r + 50) & (b >= g) & (g > r + 30)
    L["gray"] = obj & (np.abs(r - g) < 20) & (np.abs(g - b) < 30) & (r < 150)
    L["tan"] = obj & (r > 150) & (g > 120) & (b > 80) & (r - b > 50) & (r - b < 130) & (g - b > 30) & ~L["pink"]
    return L, obj


def _components(mask, minpix=3):
    """8-connected components of a boolean image; list of index arrays (flat)."""
    H, W = mask.shape
    idx = np.flatnonzero(mask.ravel())
    if len(idx) == 0:
        return []
    pos = {int(k): n for n, k in enumerate(idx)}
    parent = list(range(len(idx)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for n, k in enumerate(idx):
        k = int(k)
        r, c = divmod(k, W)
        for dr, dc in ((0, 1), (1, -1), (1, 0), (1, 1)):
            rr, cc = r + dr, c + dc
            if 0 <= rr < H and 0 <= cc < W:
                m = pos.get(rr * W + cc)
                if m is not None:
                    a, b2 = find(n), find(m)
                    if a != b2:
                        parent[a] = b2
    groups = {}
    for n in range(len(idx)):
        groups.setdefault(find(n), []).append(int(idx[n]))
    out = [np.array(v) for v in groups.values() if len(v) >= minpix]
    out.sort(key=lambda a: -len(a))
    return out


def _top_center(pts, band=0.005):
    """XY centre of the points within `band` of the highest point."""
    zmax = float(pts[:, 2].max())
    top = pts[pts[:, 2] >= zmax - band]
    return [float(top[:, 0].mean()), float(top[:, 1].mean())], zmax


def _sphere_fit(pts):
    """Algebraic sphere fit; returns ([cx, cy], r) or None."""
    if len(pts) < 12:
        return None
    A = np.concatenate([2.0 * pts, np.ones((len(pts), 1))], 1)
    b = (pts ** 2).sum(1)
    sol = np.linalg.lstsq(A, b, rcond=None)[0]
    r2 = float(sol[3] + (sol[:3] ** 2).sum())
    if r2 <= 0:
        return None
    return [float(sol[0]), float(sol[1])], math.sqrt(r2)


def _pca_axis(xy):
    c = xy.mean(0)
    if len(xy) < 3:
        return c, np.array([1.0, 0.0]), 0.0, 0.0
    cov = np.cov((xy - c).T)
    w, V = np.linalg.eigh(cov)
    a = V[:, 1]
    s = (xy - c) @ a
    n = (xy - c) @ np.array([-a[1], a[0]])
    return c, a, float(s.max() - s.min()), float(n.max() - n.min())


def _segment_line_support(frame, objmask, p0, p1, z=0.012, n=24):
    """Fraction of points along the world segment p0->p1 (at height z) that
    project onto object pixels (3x3 neighbourhood)."""
    H, W = objmask.shape
    t = np.linspace(0.15, 0.85, n)
    pts = np.stack([p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1]), np.full(n, z)], -1)
    u, v = _project(frame, pts)
    hit = 0
    for uu, vv in zip(u, v):
        ui, vi = int(round(uu)), int(round(vv))
        if 2 <= ui < W - 2 and 2 <= vi < H - 2 and objmask[vi - 2:vi + 3, ui - 2:ui + 3].any():
            hit += 1
    return hit / float(n)


def _scene(frame):
    """Extract objects from one frame: cube, target, ball, ramp, tools."""
    P, valid = _backproject(frame)
    if P is None:
        return None
    rgb = np.asarray(frame.front_rgb)
    L, obj = _classes(rgb, P, valid)
    flatP = P.reshape(-1, 3)
    sc = {"cube": None, "target": None, "ball": None, "ramp": None, "tools": []}
    reds = _components(L["red"], 6)
    if reds:
        pts = flatP[reds[0]]
        c, zt = _top_center(pts, 0.006)
        top = pts[pts[:, 2] >= zt - 0.006][:, :2]
        best_a, best_area = 0.0, 1e9
        for k in range(30):
            a = k * (math.pi / 2.0) / 30.0
            ca, sa = math.cos(a), math.sin(a)
            p1 = top[:, 0] * ca + top[:, 1] * sa
            p2 = -top[:, 0] * sa + top[:, 1] * ca
            area = float((p1.max() - p1.min()) * (p2.max() - p2.min()))
            if area < best_area:
                best_a, best_area = a, area
        sc["cube"] = {"xy": c, "top": zt, "n": int(len(reds[0])), "yaw": best_a}
    purp = _components(L["purple"], 4)
    if purp:
        pts = flatP[purp[0]]
        c0 = pts[:, :2].mean(0)
        allp = flatP[np.flatnonzero(L["purple"].ravel())]
        near = allp[np.linalg.norm(allp[:, :2] - c0, axis=1) < 0.06]
        c = near[:, :2].mean(0)
        sc["target"] = {"xy": [float(c[0]), float(c[1])], "n": int(len(near))}
    yel = _components(L["yellow"], 8)
    if yel:
        pts = flatP[yel[0]]
        c, zt = _top_center(pts, 0.006)
        fit = _sphere_fit(pts)
        if fit is not None and _dist(fit[0], c) < 0.02 and 0.6 * zt / 2.0 < fit[1] < 1.4 * zt / 2.0:
            c = fit[0]
        sc["ball"] = {"xy": c, "top": zt, "r": zt / 2.0, "n": int(len(yel[0]))}
    hb = _components(L["teal"] | L["blue"], 4)
    handles = []
    for comp in hb:
        pts = flatP[comp]
        if len(comp) > 400 and pts[:, 2].max() > 0.05:
            if sc["ramp"] is None:
                sc["ramp"] = _ramp_model(pts)
            continue
        if len(comp) < 20 or pts[:, 2].max() > 0.06:
            continue
        top = pts[pts[:, 2] >= pts[:, 2].max() - 0.006]
        c, a, ls, ln = _pca_axis(top[:, :2])
        handles.append({"xy": [float(c[0]), float(c[1])], "top": float(pts[:, 2].max()),
                        "axis": [float(a[0]), float(a[1])], "n": int(len(comp))})
    pinks = []
    for comp in _components(L["pink"], 5):
        pts = flatP[comp]
        pinks.append({"pts": pts, "xy": pts[:, :2].mean(0), "zmax": float(pts[:, 2].max()), "n": int(len(comp))})
    # pair handles with pink heads: the head must touch the handle's axis ray
    # and the ray between them must be covered by object pixels (the shaft)
    pairs = []
    geo = {}
    for i, hd in enumerate(handles):
        h0 = np.array(hd["xy"])
        for sgn in (1.0, -1.0):
            a = sgn * np.array(hd["axis"])
            pa = np.array([-a[1], a[0]])
            for j, pk in enumerate(pinks):
                rel = pk["pts"][:, :2] - h0
                s = rel @ a
                nn = rel @ pa
                on = (np.abs(nn) < 0.014) & (s > 0.04)
                if on.sum() < 1:
                    continue
                sj = float(s[on].min())
                if sj > 0.5:
                    continue
                p1 = h0 + a * max(0.045, sj - 0.01)
                sup = _segment_line_support(frame, obj, h0 + a * 0.035, p1, 0.010)
                if sup >= 0.6:
                    pairs.append((sup + 0.2 * float(on.sum() > 2), i, j, sgn, sj))
                    geo[(i, j)] = (sgn, sj)
    pairs = [q for q in pairs]
    chosen = _best_matching(pairs, len(handles), len(pinks))
    for i, j in chosen:
        hd, pk = handles[i], pinks[j]
        sgn, sj = geo[(i, j)]
        h0 = np.array(hd["xy"])
        u = sgn * np.array(hd["axis"])
        u = _refine_axis(flatP, L, h0, u, sj)
        nrm = np.array([-u[1], u[0]])
        rel = pk["pts"][:, :2] - h0
        s = rel @ u
        nn = rel @ nrm
        kind, feat = _head_kind(pk["pts"], s, nn)
        length = float(np.linalg.norm(pk["xy"] - h0))
        sub = pk["pts"][::max(1, len(pk["pts"]) // 80)]
        sc["tools"].append({"kind": kind, "grip": hd["xy"], "grip_top": hd["top"],
                            "axis": [float(u[0]), float(u[1])], "head": [float(pk["xy"][0]), float(pk["xy"][1])],
                            "length": length, "feat": feat, "junction": float(sj),
                            "head_sn": [[float(a2), float(b2), float(c2)] for a2, b2, c2 in
                                        zip((sub[:, :2] - h0) @ u, (sub[:, :2] - h0) @ nrm, sub[:, 2])]})
    cue = _cue_model(L, flatP)
    if cue is not None:
        sc["tools"].append(cue)
    return sc


def _refine_axis(flatP, L, h0, u, sj):
    """Refine a tool axis direction with shaft points (gray/teal) along the ray."""
    m = (L["gray"] | L["teal"] | L["blue"]).ravel()
    pts = flatP[np.flatnonzero(m)]
    if len(pts) == 0:
        return u
    rel = pts[:, :2] - h0
    s = rel @ u
    nn = rel @ np.array([-u[1], u[0]])
    sel = (s > 0.03) & (s < sj - 0.005) & (np.abs(nn) < 0.012) & (pts[:, 2] < 0.04)
    if sel.sum() < 8:
        return u
    q = rel[sel]
    w = q / np.maximum(1e-6, np.linalg.norm(q, axis=1))[:, None]
    v = (w * (s[sel][:, None])).sum(0)
    v = v / max(1e-9, float(np.linalg.norm(v)))
    if float(v @ u) < 0.95:
        return u
    return v


def _best_matching(pairs, nh, npk):
    """Maximum-total-score matching between handles and heads (small brute force)."""
    best = [0.0, []]

    def rec(k, used_h, used_p, total, chosen):
        if total > best[0]:
            best[0] = total
            best[1] = list(chosen)
        for m in range(k, len(pairs)):
            sc, i, j = pairs[m][0], pairs[m][1], pairs[m][2]
            if i in used_h or j in used_p:
                continue
            chosen.append((i, j))
            rec(m + 1, used_h | {i}, used_p | {j}, total + sc, chosen)
            chosen.pop()

    if len(pairs) <= 14:
        rec(0, set(), set(), 0.0, [])
        return best[1]
    pairs = sorted(pairs, key=lambda q: -q[0])
    out, uh, up = [], set(), set()
    for q in pairs:
        if q[1] not in uh and q[2] not in up:
            out.append((q[1], q[2]))
            uh.add(q[1])
            up.add(q[2])
    return out


def _head_kind(pts, s, nn):
    """Classify a pink tool head from its world geometry (relative to handle axis).
    Returns kind and features; scores for every kind are kept in feat."""
    s_ext = float(s.max() - s.min())
    n_ext = float(nn.max() - nn.min())
    zmax = float(pts[:, 2].max())
    zspread = float(pts[:, 2].max() - pts[:, 2].min())
    cells = set()
    for a, b in zip(s, nn):
        cells.add((int(math.floor(a / 0.006)), int(math.floor(b / 0.006))))
    box = max(1.0, (s_ext / 0.006 + 1.0) * (n_ext / 0.006 + 1.0))
    fill = min(1.0, len(cells) / box)
    smin = float(s.min())
    feat = {"s_ext": s_ext, "n_ext": n_ext, "zmax": zmax, "zspread": zspread, "fill": fill,
            "s_near": smin, "n": int(len(pts))}
    score = {
        "ballstick": 2.0 * min(1.0, max(0.0, (zmax - 0.018) / 0.012)) + (1.0 if n_ext < 0.05 else 0.0) + (0.5 if smin > 0.2 else 0.0),
        "spatula": (1.5 if smin < 0.12 else 0.0) + 1.5 * fill + (0.5 if zmax < 0.024 else 0.0),
        "hook": (1.0 if n_ext > 0.05 else 0.0) + 1.0 * (1.0 - fill) + (1.0 if zmax < 0.024 else 0.0) + (0.5 if smin > 0.15 else 0.0),
    }
    feat["score"] = score
    kind = max(score, key=lambda k: score[k])
    return kind, feat


def _cue_model(L, flatP):
    """Cue/club: elevated gray handle (z up to ~0.14) attached to a tan shaft lying on the table."""
    tans = _components(L["tan"], 15)
    grays = _components(L["gray"], 30)
    best = None
    for gcomp in grays:
        gp = flatP[gcomp]
        if gp[:, 2].max() < 0.07 or gp[:, 0].mean() < -0.5:
            continue
        for tcomp in tans:
            tp = flatP[tcomp]
            c, a, ls, ln = _pca_axis(tp[:, :2])
            if ls < 0.08:
                continue
            ends = [c + a * ls / 2.0, c - a * ls / 2.0]
            gxy = gp[:, :2].mean(0)
            dists = [float(np.linalg.norm(e - gxy)) for e in ends]
            k = int(np.argmin(dists))
            if dists[k] > 0.15:
                continue
            # tip = far end from the gray handle; projection extremes along the axis
            s = (tp[:, :2] - c) @ a
            far = ends[1 - k]
            sgn = 1.0 if (far - c) @ a > 0 else -1.0
            tip_s = float(s.max()) if sgn > 0 else float(s.min())
            tip = c + a * tip_s
            ax = (tip - ends[k]) / max(1e-6, float(np.linalg.norm(tip - ends[k])))
            # grasp point: upper part of the elevated gray handle
            zt = float(gp[:, 2].max())
            band = gp[(gp[:, 2] > zt - 0.04) & (gp[:, 2] < zt - 0.01)]
            if len(band) < 3:
                band = gp[gp[:, 2] > zt - 0.04]
            gxy2 = band[:, :2].mean(0)
            cand = {"kind": "cue", "grip": [float(gxy2[0]), float(gxy2[1])],
                    "grip_top": float(band[:, 2].mean()), "axis": [float(ax[0]), float(ax[1])],
                    "head": [float(tip[0]), float(tip[1])], "length": float(np.linalg.norm(tip - gxy2)),
                    "feat": {"shaft_len": ls, "handle_top": zt, "n": int(len(gcomp))},
                    "head_pts": []}
            if best is None or len(tcomp) > best[0]:
                best = (len(tcomp), cand)
    return None if best is None else best[1]


def _ramp_model(pts):
    """Fit a plane to the sloped ramp surface; return downslope dir and extent."""
    sel = pts[pts[:, 2] > 0.008]
    if len(sel) < 30:
        sel = pts
    keep = np.ones(len(sel), bool)
    coef = np.zeros(3)
    for it in range(6):
        A = np.stack([sel[keep, 0], sel[keep, 1], np.ones(int(keep.sum()))], 1)
        coef = np.linalg.lstsq(A, sel[keep, 2], rcond=None)[0]
        res = np.abs(sel[:, 0] * coef[0] + sel[:, 1] * coef[1] + coef[2] - sel[:, 2])
        thr = max(0.004, float(np.percentile(res[keep], 60)))
        keep = res < thr
        if keep.sum() < 20:
            keep = res < 2 * thr
    grad = np.array([coef[0], coef[1]])
    gn = float(np.linalg.norm(grad))
    down = -grad / gn if gn > 1e-6 else np.array([1.0, 0.0])
    surf = sel[keep]
    return {"plane": [float(coef[0]), float(coef[1]), float(coef[2])], "down": [float(down[0]), float(down[1])],
            "slope": gn, "center": [float(surf[:, 0].mean()), float(surf[:, 1].mean())],
            "zmax": float(pts[:, 2].max()),
            "surf_pts": [[float(p[0]), float(p[1]), float(p[2])] for p in surf[::max(1, len(surf) // 80)]]}

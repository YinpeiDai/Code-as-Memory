"""Perception helpers: depth -> world points, colour blobs, cube/target/tool detection (front camera)."""

def _world(frame, cam="front"):
    D = np.asarray(getattr(frame, cam + "_depth"), dtype=float) / 1000.0
    K = np.asarray(getattr(frame, cam + "_K"), dtype=float)
    E = np.asarray(getattr(frame, cam + "_extrinsic"), dtype=float)
    R = E[:, :3]
    t = E[:, 3]
    h, w = D.shape
    vv, uu = np.mgrid[0:h, 0:w]
    x = (uu - K[0, 2]) / K[0, 0] * D
    y = (vv - K[1, 2]) / K[1, 1] * D
    P = np.stack([x, y, D], -1)
    W = (P - t) @ R
    return W, D > 0


def _masks(frame, cam="front"):
    rgb = np.asarray(getattr(frame, cam + "_rgb")).astype(float)
    r = rgb[..., 0]
    g = rgb[..., 1]
    b = rgb[..., 2]
    rr = np.maximum(r, 1.0)
    return {
        "red": (r > 120) & (g < 0.3 * r) & (b < 0.3 * r),
        "purple": (b > 150) & (r > 110) & (g < 0.62 * b) & (b > r),
        "teal": (g > 60) & (np.abs(g - b) <= 7) & (g > 1.55 * rr),
        "pink": (r > 120) & (g > 0.63 * rr) & (g < 0.76 * rr) & (b > 0.5 * rr) & (b < 0.66 * rr),
    }


def _components(mask, min_px=1):
    """4-connected components of a boolean mask -> list of (rows, cols) arrays."""
    pts = np.argwhere(mask)
    if len(pts) == 0:
        return []
    h, w = mask.shape
    idx = {}
    for k in range(len(pts)):
        idx[int(pts[k][0]) * w + int(pts[k][1])] = k
    seen = np.zeros(len(pts), dtype=bool)
    out = []
    for k0 in range(len(pts)):
        if seen[k0]:
            continue
        stack = [k0]
        seen[k0] = True
        comp = []
        while stack:
            k = stack.pop()
            comp.append(k)
            r0 = int(pts[k][0])
            c0 = int(pts[k][1])
            for nb in ((r0 - 1) * w + c0, (r0 + 1) * w + c0, r0 * w + c0 - 1, r0 * w + c0 + 1):
                j = idx.get(nb)
                if j is not None and not seen[j]:
                    if abs(int(pts[j][1]) - c0) <= 1:
                        seen[j] = True
                        stack.append(j)
        if len(comp) >= min_px:
            sel = pts[np.array(comp)]
            out.append((sel[:, 0], sel[:, 1]))
    out.sort(key=lambda c: -len(c[0]))
    return out


def _blob_stats(W, comp):
    P = W[comp[0], comp[1]]
    zmax = float(P[:, 2].max())
    top = P[P[:, 2] > zmax - 0.008]
    c = top[:, :2].mean(0) if len(top) >= 3 else P[:, :2].mean(0)
    q = P[:, :2] - P[:, :2].mean(0)
    cov = q.T @ q / max(len(q), 1)
    w, v = np.linalg.eigh(cov)
    return {"c": c, "zmax": zmax, "n": len(P), "axis": v[:, 1], "major": float(math.sqrt(max(w[1], 0))),
            "minor": float(math.sqrt(max(w[0], 0))), "mean": P.mean(0)}


def _find_cube(frame):
    W, ok = _world(frame)
    m = _masks(frame)["red"] & ok
    comps = _components(m, 5)
    best = None
    for comp in comps:
        s = _blob_stats(W, comp)
        if s["zmax"] < 0.012 or s["zmax"] > 0.12:
            continue
        if best is None or s["n"] > best["n"]:
            best = s
    if best is None:
        return None
    return [float(best["c"][0]), float(best["c"][1]), float(best["zmax"])]


def _find_target(frame):
    W, ok = _world(frame)
    m = _masks(frame)["purple"] & ok & (W[..., 2] < 0.03)
    comps = _components(m, 2)
    if not comps:
        return None
    # cluster: biggest component seeds; include all purple pixels within 6 cm
    s0 = _blob_stats(W, comps[0])
    P = W[m][:, :2]
    d = np.linalg.norm(P - s0["c"], axis=1)
    P = P[d < 0.06]
    lo = P.min(0)
    hi = P.max(0)
    c = 0.5 * (lo + hi)
    return [float(c[0]), float(c[1]), 0.0]


def _tool_type(p):
    if p["major"] < 0.012:
        return "ball"
    if p["minor"] > 0.7 * p["major"]:
        return "scoop"
    return "hook"


def _find_tools(frame):
    """Teal handle blobs paired (one-to-one) with a pink end blob roughly along the handle axis.
    type: 'ball' (small round pink tip, straight peg) or 'hook' (larger pink L end)."""
    W, ok = _world(frame)
    M = _masks(frame)
    teals = [_blob_stats(W, c) for c in _components(M["teal"] & ok, 25)]
    pinks = [_blob_stats(W, c) for c in _components(M["pink"] & ok, 8)]
    pairs = []
    for ti, t in enumerate(teals):
        if t["zmax"] > 0.1:
            continue
        for pi, p in enumerate(pinks):
            if p["zmax"] > 0.1:
                continue
            rel = p["mean"][:2] - t["c"]
            dist = float(np.linalg.norm(rel))
            if dist < 0.08 or dist > 0.45:
                continue
            ax = t["axis"]
            perp = abs(float(rel[0] * ax[1] - rel[1] * ax[0]))
            score = perp / dist
            if score > 0.5:
                continue
            pairs.append((score, ti, pi, perp, dist))
    pairs.sort(key=lambda x: x[0])
    used_t = set()
    used_p = set()
    tools = []
    for score, ti, pi, perp, dist in pairs:
        if ti in used_t or pi in used_p:
            continue
        used_t.add(ti)
        used_p.add(pi)
        t = teals[ti]
        p = pinks[pi]
        rel = p["mean"][:2] - t["c"]
        tools.append({"handle": [float(t["c"][0]), float(t["c"][1]), t["zmax"]],
                      "angle": float(math.atan2(rel[1], rel[0])),
                      "end": [float(p["mean"][0]), float(p["mean"][1]), float(p["zmax"])],
                      "end_major": p["major"], "end_n": p["n"], "perp": perp, "dist": dist,
                      "end_minor": p["minor"],
                      "type": _tool_type(p)})
    return tools + _find_swords(frame)


def _find_swords(frame):
    """Upright dark-grey grip (z extent > 6 cm) with a tan blade on the table; angle points grip -> blade."""
    W, ok = _world(frame)
    rgb = np.asarray(frame.front_rgb).astype(float)
    r = rgb[..., 0]
    g = rgb[..., 1]
    b = rgb[..., 2]
    rr = np.maximum(r, 1.0)
    dark = (r < 110) & (g < 120) & (b < 130) & (b >= r) & (np.abs(g - r) < 25) & ok & (W[..., 2] > 0.01)
    tan = (r > 140) & (g > 0.76 * rr) & (g < 0.9 * rr) & (b > 0.5 * rr) & (b < 0.7 * rr) & ok & (W[..., 2] < 0.06)
    T = W[tan]
    out = []
    for comp in _components(dark, 30)[:4]:
        P = W[comp[0], comp[1]]
        zr = float(P[:, 2].max() - P[:, 2].min())
        if zr < 0.06:
            continue
        top = P[P[:, 2] > P[:, 2].max() - 0.03]
        c = top[:, :2].mean(0)
        ang = 0.0
        end = [float(c[0]), float(c[1]), 0.0]
        if len(T) > 10:
            d = np.linalg.norm(T[:, :2] - c, axis=1)
            near = T[d < 0.35]
            if len(near) > 10:
                e = near[:, :2].mean(0)
                ang = float(math.atan2(e[1] - c[1], e[0] - c[0]))
                end = [float(e[0]), float(e[1]), float(near[:, 2].max())]
        out.append({"handle": [float(c[0]), float(c[1]), float(P[:, 2].max())], "angle": ang, "end": end,
                    "end_major": 0.0, "end_minor": 0.0, "end_n": int(len(T)), "perp": 0.0,
                    "dist": float(math.hypot(end[0] - c[0], end[1] - c[1])), "type": "sword"})
    return out


def _pink_near(frame, tcp, o_pred, tol=0.05, zmin=0.06):
    """Pink blob offset (gripper-yaw frame) nearest to the predicted offset o_pred, or None."""
    W, ok = _world(frame)
    M = _masks(frame)
    best = None
    for comp in _components(M["pink"] & ok, 6)[:6]:
        s = _blob_stats(W, comp)
        if s["mean"][2] < zmin:
            continue
        rel = s["mean"][:2] - tcp[:2]
        c = math.cos(-tcp[5])
        sn = math.sin(-tcp[5])
        o = [c * rel[0] - sn * rel[1], sn * rel[0] + c * rel[1]]
        e = math.hypot(o[0] - o_pred[0], o[1] - o_pred[1])
        if e < tol and (best is None or e < best[0]):
            best = (e, o)
    return None if best is None else best[1]


def perceive_scene(obs, which="current"):
    """Report cube, target and tool detections in world metres for the current (or first) frame."""
    f = obs.current if which == "current" else obs.frames[0]
    return {"cube": _find_cube(f), "target": _find_target(f), "tools": _find_tools(f)}


def _cam_xy(frame, cam="front"):
    E = np.asarray(getattr(frame, cam + "_extrinsic"), dtype=float)
    C = -E[:, :3].T @ E[:, 3]
    return C


def _find_ball(frame, cam="front", radius=0.019):
    """Yellow ball centre [x, y, zc, ztop]; front-camera estimate shifted away from the camera by 0.6 r."""
    W, ok = _world(frame, cam)
    rgb = np.asarray(getattr(frame, cam + "_rgb")).astype(float)
    r = rgb[..., 0]
    g = rgb[..., 1]
    b = rgb[..., 2]
    m = (r > 140) & (g > 0.75 * r) & (b < 0.45 * r) & ok & (W[..., 2] < 0.12) & (W[..., 2] > 0.003)
    comps = _components(m, 6)
    if not comps:
        return None
    P = W[comps[0][0], comps[0][1]]
    c = P[:, :2].mean(0)
    ztop = float(P[:, 2].max())
    if cam == "front":
        C = _cam_xy(frame, cam)
        v = c - C[:2]
        n = float(np.linalg.norm(v))
        if n > 1e-6:
            c = c + 0.6 * radius * v / n
    return [float(c[0]), float(c[1]), max(ztop - radius, 0.01), ztop]


def _find_ramp(frame):
    """Plane fit z = a x + b y + c over the ramp's light-blue top; returns dict or None."""
    W, ok = _world(frame)
    rgb = np.asarray(getattr(frame, "front_rgb")).astype(float)
    R = rgb[..., 0]
    G = rgb[..., 1]
    B = rgb[..., 2]
    m = (B > 150) & (B - R > 50) & (G > 130) & (B - G > 15) & (B - G < 45) & ok & (W[..., 2] > 0.01)
    P = W[m]
    if len(P) < 50:
        return None
    A = np.stack([P[:, 0], P[:, 1], np.ones(len(P))], 1)
    coef = np.linalg.lstsq(A, P[:, 2], rcond=None)[0]
    gvec = coef[:2]
    gn = float(np.linalg.norm(gvec))
    if gn < 0.05:
        return None
    return {"coef": [float(v) for v in coef], "down": [float(-gvec[0] / gn), float(-gvec[1] / gn)], "grad": gn,
            "lo": [float(v) for v in P[:, :2].min(0)], "hi": [float(v) for v in P[:, :2].max(0)],
            "zmax": float(P[:, 2].max()), "pts": P[::7, :2].tolist()}

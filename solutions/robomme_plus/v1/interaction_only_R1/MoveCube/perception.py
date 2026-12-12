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


def _find_tools(frame):
    """Teal handle blobs paired with a pink end blob along the handle axis."""
    W, ok = _world(frame)
    M = _masks(frame)
    teals = [_blob_stats(W, c) for c in _components(M["teal"] & ok, 25)]
    pinks = [_blob_stats(W, c) for c in _components(M["pink"] & ok, 8)]
    tools = []
    for t in teals:
        if t["zmax"] > 0.1:
            continue
        best = None
        for p in pinks:
            rel = p["mean"][:2] - t["c"]
            dist = float(np.linalg.norm(rel))
            if dist < 0.12 or dist > 0.45:
                continue
            ax = t["axis"]
            along = float(rel @ ax)
            perp = abs(float(rel[0] * ax[1] - rel[1] * ax[0]))
            score = perp / dist
            if score > 0.45:
                continue
            if best is None or score < best[0]:
                best = (score, p, along, perp, dist)
        if best is None:
            continue
        score, p, along, perp, dist = best
        ax = t["axis"] if along > 0 else -t["axis"]
        tools.append({"handle": [float(t["c"][0]), float(t["c"][1]), t["zmax"]],
                      "angle": float(math.atan2(ax[1], ax[0])),
                      "end": [float(p["mean"][0]), float(p["mean"][1]), float(p["zmax"])],
                      "end_major": p["major"], "end_n": p["n"], "perp": perp, "dist": dist})
    return tools


def perceive_scene(obs, which="current"):
    """Report cube, target and tool detections in world metres for the current (or first) frame."""
    f = obs.current if which == "current" else obs.frames[0]
    return {"cube": _find_cube(f), "target": _find_target(f), "tools": _find_tools(f)}

"""Perception helpers for StopCube (RoboMME-Plus): geometry-only, colour independent.

Front depth -> world height map; raised connected components; the button and the target
disc are the static components (button tall ~3.4 cm, target thin ~1.7 cm); the cube is the
moving raised object whose top rises clearly above the target-disc top.
"""

TABLE_X = (-0.47, 0.42)
TABLE_Y = (-0.50, 0.50)
RAISE_MIN = 0.004      # pixels above this height (m) count as an object
RAISE_MAX = 0.08       # above this: robot arm / base
THIN_MAX = 0.024       # static component with top below this = target disc


def _world_map(depth, K, E):
    """Back-project an aligned depth image (int16 mm) into world XYZ (HxWx3) and a valid mask."""
    d = np.asarray(depth).astype(float) / 1000.0
    H, W = d.shape
    v, u = np.mgrid[0:H, 0:W]
    K = np.asarray(K, dtype=float)
    E = np.asarray(E, dtype=float)
    x = (u - K[0, 2]) / K[0, 0] * d
    y = (v - K[1, 2]) / K[1, 1] * d
    pc = np.stack([x, y, d], -1).reshape(-1, 3)
    R = E[:, :3]
    t = E[:, 3]
    P = ((pc - t) @ R).reshape(H, W, 3)
    return P, d > 0


def _frame_map(fr):
    return _world_map(fr.front_depth, fr.front_K, fr.front_extrinsic)


def _components(mask, min_pixels=12):
    """4-connected components of a boolean mask; returns list of (rows, cols) index arrays."""
    H, W = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    rs, cs = np.nonzero(mask)
    comps = []
    for r0, c0 in zip(rs.tolist(), cs.tolist()):
        if seen[r0, c0]:
            continue
        stack = [(r0, c0)]
        seen[r0, c0] = True
        pr = []
        pcl = []
        while stack:
            r, c = stack.pop()
            pr.append(r)
            pcl.append(c)
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                rr = r + dr
                cc = c + dc
                if 0 <= rr < H and 0 <= cc < W and mask[rr, cc] and not seen[rr, cc]:
                    seen[rr, cc] = True
                    stack.append((rr, cc))
        if len(pr) >= min_pixels:
            comps.append((np.array(pr), np.array(pcl)))
    return comps


def _raised_comps(P, valid):
    """Raised table objects of one frame: list of dicts (xy centroid, top xy, zmax, n, ...)."""
    X, Y, Z = P[..., 0], P[..., 1], P[..., 2]
    m = (valid & (Z > RAISE_MIN) & (Z < RAISE_MAX) & (X > TABLE_X[0]) & (X < TABLE_X[1])
         & (Y > TABLE_Y[0]) & (Y < TABLE_Y[1]))
    out = []
    for rr, cc in _components(m, 12):
        z = Z[rr, cc]
        if float(z.max()) > 0.06:
            continue
        zt = float(np.percentile(z, 97))
        top = z > zt - 0.003
        out.append({"xy": [float(X[rr, cc].mean()), float(Y[rr, cc].mean())],
                    "top": [float(X[rr[top], cc[top]].mean()), float(Y[rr[top], cc[top]].mean())],
                    "ztop": zt, "n": int(len(rr)),
                    "ext": [float(X[rr, cc].min()), float(X[rr, cc].max()),
                            float(Y[rr, cc].min()), float(Y[rr, cc].max())]})
    return out


def _identify(frames, prefer=None):
    """Find static button / target from several front frames (colour independent).

    Components from all frames are clustered by top centroid and top height; a cluster seen
    in >= 60% of the frames (and >= 2) is static.  The moving cube never stays in place, and a
    frame where the cube overlaps the disc merely drops one vote.  Button = largest tall static
    cluster, target = largest thin static cluster.
    """
    lists = []
    for fr in frames:
        P, valid = _frame_map(fr)
        lists.append(_raised_comps(P, valid))
    clusters = []
    for fi, comps in enumerate(lists):
        for c in comps:
            hit = None
            for cl in clusters:
                r = cl["rep"]
                if (math.hypot(r["top"][0] - c["top"][0], r["top"][1] - c["top"][1]) < 0.008
                        and abs(r["ztop"] - c["ztop"]) < 0.004):
                    hit = cl
                    break
            if hit is None:
                clusters.append({"rep": c, "frames": {fi}, "members": [c]})
            else:
                hit["frames"].add(fi)
                hit["members"].append(c)
    need = max(2, int(math.ceil(0.6 * len(lists))))
    static = []
    for cl in clusters:
        if len(cl["frames"]) >= need:
            ms = cl["members"]
            static.append({"top": [float(np.median([m["top"][0] for m in ms])),
                                   float(np.median([m["top"][1] for m in ms]))],
                           "xy": [float(np.median([m["xy"][0] for m in ms])),
                                  float(np.median([m["xy"][1] for m in ms]))],
                           "ztop": float(np.median([m["ztop"] for m in ms])),
                           "n": int(np.median([m["n"] for m in ms])),
                           "ext": ms[0]["ext"], "votes": len(cl["frames"])})
    thin = [c for c in static if c["ztop"] < THIN_MAX]
    tall = [c for c in static if c["ztop"] >= THIN_MAX]
    if tall and prefer is not None:
        button = min(tall, key=lambda c: math.hypot(c["top"][0] - prefer[0], c["top"][1] - prefer[1]))
        if math.hypot(button["top"][0] - prefer[0], button["top"][1] - prefer[1]) > 0.03:
            button = max(tall, key=lambda c: c["n"])
    else:
        button = max(tall, key=lambda c: c["n"]) if tall else None
    target = max(thin, key=lambda c: c["n"]) if thin else None
    return {"button": button, "target": target, "n_static": len(static),
            "n_comps": [len(l) for l in lists]}


def _guess_button(fr):
    """Single-frame guess: tall raised component with mostly unsaturated (white/gray) colour."""
    P, valid = _frame_map(fr)
    comps = _raised_comps(P, valid)
    X, Y, Z = P[..., 0], P[..., 1], P[..., 2]
    im = np.asarray(fr.front_rgb).astype(int)
    sat = im.max(-1) - im.min(-1)
    best = None
    for c in comps:
        if c["ztop"] < THIN_MAX:
            continue
        e = c["ext"]
        m = valid & (X >= e[0]) & (X <= e[1]) & (Y >= e[2]) & (Y <= e[3]) & (Z > RAISE_MIN)
        s = float((sat[m] < 30).mean()) if m.any() else 0.0
        score = s * c["n"]
        if best is None or score > best[0]:
            best = (score, c)
    return best[1] if best else None


def _cube_xy(fr, button_xy, z_lo, excl_r=0.075):
    """Cube top centroid (world xy) in one frame: raised pixels above z_lo, away from the button.

    Returns (xy or None, n_pixels).
    """
    P, valid = _frame_map(fr)
    X, Y, Z = P[..., 0], P[..., 1], P[..., 2]
    m = (valid & (Z > z_lo) & (Z < 0.06) & (X > TABLE_X[0]) & (X < TABLE_X[1])
         & (Y > TABLE_Y[0]) & (Y < TABLE_Y[1])
         & (np.hypot(X - button_xy[0], Y - button_xy[1]) > excl_r))
    if int(m.sum()) < 6:
        return None, int(m.sum())
    comps = _components(m, 6)
    if not comps:
        return None, 0
    rr, cc = max(comps, key=lambda q: len(q[0]))
    z = Z[rr, cc]
    top = z > z.max() - 0.006
    return [float(X[rr[top], cc[top]].mean()), float(Y[rr[top], cc[top]].mean())], int(len(rr))

"""Perception helpers: front-camera RGB-D -> world points, cube colours, buttons, multi-container tracking."""

REGION = (-0.42, 0.26, -0.38, 0.38)   # x0, x1, y0, y1 world metres searched for containers
CELL = 0.01
COLOR_WORDS = ("red", "green", "blue", "yellow", "orange", "purple", "pink", "cyan", "white", "black", "gray",
               "grey", "brown", "magenta", "violet")
GATE = 0.035            # metres: a visible point belongs to the nearest tracked container within this radius
MIN_PTS = 12            # points needed to call a container measured in one frame
SPAWN_PTS = 60          # unexplained blob size that starts a new (unlabelled) track


def _cloud(depth, K, E):
    """World XYZ (HxWx3) of every pixel and valid-depth mask."""
    z = np.asarray(depth, dtype=np.float64) / 1000.0
    H, W = z.shape
    v, u = np.mgrid[0:H, 0:W]
    x = (u - K[0][2]) * z / K[0][0]
    y = (v - K[1][2]) * z / K[1][1]
    P = np.stack([x, y, z], -1)
    E = np.asarray(E, dtype=np.float64)
    R = E[:, :3]
    t = E[:, 3]
    return (P - t) @ R, z > 0


def _frame_cloud(f):
    return _cloud(f.front_depth, np.asarray(f.front_K, dtype=np.float64), f.front_extrinsic)


def _wrist_cloud(f):
    return _cloud(f.wrist_depth, np.asarray(f.wrist_K, dtype=np.float64), f.wrist_extrinsic)


def _clouds(f):
    """[(world XYZ, valid mask, rgb)] for the front and the wrist camera."""
    out = [(_frame_cloud(f), np.asarray(f.front_rgb))]
    if getattr(f, "wrist_depth", None) is not None:
        out.append((_wrist_cloud(f), np.asarray(f.wrist_rgb)))
    return out


def _hand_mask(P, tcp):
    """Points belonging to the robot hand (oriented box around the TCP, at or above the fingertips)."""
    c, s = math.cos(float(tcp[5])), math.sin(float(tcp[5]))
    dx = P[:, 0] - tcp[0]
    dy = P[:, 1] - tcp[1]
    u = dx * c + dy * s
    v = -dx * s + dy * c
    hand = (np.abs(u) < 0.06) & (np.abs(v) < 0.14) & (P[:, 2] > tcp[2] - 0.015)
    arm = (np.hypot(dx, dy) < 0.16) & (P[:, 2] > tcp[2] + 0.04)
    return hand | arm


def _container_points(f, obstacles=None, clouds=None, zmin=0.05):
    """XYZ of points zmin-13 cm above the table in the container region seen by the front and wrist cameras,
    robot hand and static obstacles removed."""
    if clouds is None:
        clouds = _clouds(f)
    x0, x1, y0, y1 = REGION
    parts = []
    for (Wp, ok), _ in clouds:
        m = ok & (Wp[..., 2] > zmin) & (Wp[..., 2] < 0.13) & (Wp[..., 0] > x0) & (Wp[..., 0] < x1)
        m = m & (Wp[..., 1] > y0) & (Wp[..., 1] < y1)
        parts.append(Wp[m])
    P = np.concatenate(parts, 0)
    if len(P):
        tcp = np.asarray(f.tcp, dtype=np.float64)
        P = P[~_hand_mask(P, tcp)]
    if obstacles:
        for b in obstacles:
            inside = (P[:, 0] > b[0]) & (P[:, 0] < b[1]) & (P[:, 1] > b[2]) & (P[:, 1] < b[3])
            P = P[~inside]
    return P


def _components(P, min_pts=60, cell=CELL):
    """Connected blobs of an XY occupancy grid; returns list of [x, y, npts]."""
    if len(P) == 0:
        return []
    x0, x1, y0, y1 = REGION
    x0 -= 0.1
    y0 -= 0.1
    x1 += 0.1
    y1 += 0.1
    nx = int(round((x1 - x0) / cell)) + 1
    ny = int(round((y1 - y0) / cell)) + 1
    ix = np.clip(((P[:, 0] - x0) / cell).astype(int), 0, nx - 1)
    iy = np.clip(((P[:, 1] - y0) / cell).astype(int), 0, ny - 1)
    G = np.zeros((nx, ny), dtype=np.int32)
    np.add.at(G, (ix, iy), 1)
    occ = G >= 1
    lab = -np.ones((nx, ny), dtype=np.int32)
    k = 0
    for c in np.argwhere(occ):
        a, b = int(c[0]), int(c[1])
        if lab[a, b] >= 0:
            continue
        stack = [(a, b)]
        lab[a, b] = k
        while stack:
            p, q = stack.pop()
            for dp in (-1, 0, 1):
                for dq in (-1, 0, 1):
                    pp, qq = p + dp, q + dq
                    if 0 <= pp < nx and 0 <= qq < ny and occ[pp, qq] and lab[pp, qq] < 0:
                        lab[pp, qq] = k
                        stack.append((pp, qq))
        k += 1
    out = []
    cid = lab[ix, iy]
    for j in range(k):
        sel = cid == j
        n = int(sel.sum())
        if n >= min_pts:
            out.append([float(P[sel, 0].mean()), float(P[sel, 1].mean()), n])
    return out


def _color_name(rgb):
    """Colour word of a median RGB triple (hue / saturation / value rules)."""
    r, g, b = [float(v) / 255.0 for v in rgb]
    mx, mn = max(r, g, b), min(r, g, b)
    v = mx
    s = 0.0 if mx <= 1e-6 else (mx - mn) / mx
    if s < 0.3:
        if v > 0.7:
            return "white"
        if v < 0.35:
            return "black"
        return "gray"
    d = mx - mn
    if mx == r:
        h = (60.0 * ((g - b) / d)) % 360.0
    elif mx == g:
        h = 60.0 * ((b - r) / d) + 120.0
    else:
        h = 60.0 * ((r - g) / d) + 240.0
    if h < 15 or h >= 335:
        return "red"
    if h < 45:
        return "orange"
    if h < 70:
        return "yellow"
    if h < 165:
        return "green"
    if h < 195:
        return "cyan"
    if h < 255:
        return "blue"
    if h < 300:
        return "purple"
    return "pink"


def _low_blobs(f, clouds=None):
    """Low objects on the table (cubes, buttons) seen by either camera: dicts with xy, n, top z, median colour."""
    if clouds is None:
        clouds = _clouds(f)
    x0, x1, y0, y1 = REGION
    found = []
    for ci, ((Wp, ok), rgbimg) in enumerate(clouds):
        rgb = np.asarray(rgbimg).astype(np.int32)
        m = ok & (Wp[..., 2] > 0.008) & (Wp[..., 2] < 0.045) & (Wp[..., 0] > x0) & (Wp[..., 0] < x1)
        m = m & (Wp[..., 1] > y0) & (Wp[..., 1] < y1)
        P = Wp[m]
        C = rgb[m]
        if len(P):
            tcp = np.asarray(f.tcp, dtype=np.float64)
            keep = ~_hand_mask(P, tcp)
            P = P[keep]
            C = C[keep]
        for c in _components(P, min_pts=5):
            d = np.hypot(P[:, 0] - c[0], P[:, 1] - c[1])
            s = d < 0.03
            if int(s.sum()) < 5:
                continue
            col = np.median(C[s], 0)
            found.append({"x": c[0], "y": c[1], "n": int(s.sum()), "top": float(np.percentile(P[s, 2], 95)),
                          "rgb": [float(v) for v in col], "pts": P[s], "cam": ci})
    out = []
    for b in sorted(found, key=lambda b: (b["cam"], -b["n"])):
        dup = None
        for o in out:
            if math.hypot(o["x"] - b["x"], o["y"] - b["y"]) < 0.03:
                dup = o
        if dup is None:
            out.append(b)
        elif dup["cam"] != b["cam"] and b["n"] > dup["n"] and b["cam"] == 1:
            dup["rgb"] = b["rgb"]
    return out


def _static_obstacles(f, W=None):
    """XY boxes of tall static objects (e.g. an occluding pillar) seen by the front camera, robot excluded."""
    if W is None:
        W = _frame_cloud(f)
    Wp, ok = W
    tcp = np.asarray(f.tcp, dtype=np.float64)
    x0, x1, y0, y1 = REGION
    m = ok & (Wp[..., 2] > 0.14) & (Wp[..., 2] < 0.6) & (Wp[..., 0] > x0 - 0.05) & (Wp[..., 0] < x1 + 0.2)
    m = m & (Wp[..., 1] > y0) & (Wp[..., 1] < y1)
    P = Wp[m]
    if len(P) == 0:
        return []
    d = np.hypot(P[:, 0] - tcp[0], P[:, 1] - tcp[1])
    P = P[(d > 0.2) & (P[:, 0] > -0.4)]
    out = []
    for c in _components(P, min_pts=30):
        dd = np.hypot(P[:, 0] - c[0], P[:, 1] - c[1])
        Q = P[dd < 0.15]
        out.append([float(Q[:, 0].min()) - 0.02, float(Q[:, 0].max()) + 0.06,
                    float(Q[:, 1].min()) - 0.02, float(Q[:, 1].max()) + 0.02])
    return out


def _buttons_from_blobs(blobs):
    """The two buttons: largest low-saturation low blobs nearest the robot; returns cap-centre XY, +y first."""
    cands = []
    for b in blobs:
        r, g, bb = b["rgb"]
        sat = (max(r, g, bb) - min(r, g, bb)) / max(max(r, g, bb), 1.0)
        if b["x"] < -0.08 and sat < 0.3:
            cands.append(b)
    if len(cands) < 2:
        cands = sorted(blobs, key=lambda b: b["x"])[:2]
    cands = sorted(cands, key=lambda b: b["x"])[:2]
    out = []
    for b in cands:
        P = b["pts"]
        cap = P[P[:, 2] > 0.025]
        if len(cap) < 10:
            cap = P
        xs = np.percentile(cap[:, 0], [3, 97])
        ys = np.percentile(cap[:, 1], [3, 97])
        out.append([float(xs.mean()), float(ys.mean())])
    out.sort(key=lambda p: -p[1])
    return out, cands


def _occluded(f, xy, z=0.06):
    """For each world XY (at height z): True when something nearer than it hides it from the front camera
    (or it projects outside the image)."""
    E = np.asarray(f.front_extrinsic, dtype=np.float64)
    K = np.asarray(f.front_K, dtype=np.float64)
    D = np.asarray(f.front_depth, dtype=np.float64) / 1000.0
    H, W = D.shape
    out = []
    for p in xy:
        q = E[:, :3] @ np.array([p[0], p[1], z]) + E[:, 3]
        if q[2] <= 0.01:
            out.append(True)
            continue
        u = int(round(K[0][0] * q[0] / q[2] + K[0][2]))
        v = int(round(K[1][1] * q[1] / q[2] + K[1][2]))
        if u < 0 or v < 0 or u >= W or v >= H:
            out.append(True)
            continue
        win = D[max(v - 1, 0):v + 2, max(u - 1, 0):u + 2]
        win = win[win > 0]
        out.append(bool(len(win) > 0 and float(np.median(win)) < q[2] - 0.04))
    return out


BOUNDS = (-0.34, 0.17, -0.27, 0.27)   # observed extent of container motion (x0, x1, y0, y1)


def _track_step(P, C, V, L, labels, f=None):
    """One frame of multi-container tracking.  C, V: Kx2 arrays (centre of visible points, velocity per frame),
    L: frames since last measurement.  Lost tracks coast with their velocity while hidden (occluder, robot);
    a lost track whose predicted spot is visibly empty stops at its last position.  Unexplained blobs
    re-acquire the nearest plausible lost track or start a new unlabelled one.
    Returns C, V, L, labels, per-track point counts (negative = re-acquired)."""
    K = len(C)
    pred = C + V
    Cn = pred.copy()
    Vn = V.copy()
    Ln = L + 1
    cnt = np.zeros(K, dtype=np.int64)
    if K == 0:
        return Cn, Vn, Ln, labels, cnt
    if len(P) == 0:
        return C.copy(), V * 0.9, Ln, labels, cnt
    xy = P[:, :2]
    tracked = L == 0
    used = np.zeros(len(xy), dtype=bool)
    if tracked.any():
        d = np.sqrt(((xy[:, None, :] - pred[None, :, :]) ** 2).sum(-1))
        dt = np.where(tracked[None, :], d, 9.0)
        a = dt.argmin(1)
        da = dt[np.arange(len(xy)), a]
        for k in np.nonzero(tracked)[0]:
            s = (a == k) & (da < GATE)
            n = int(s.sum())
            if n >= MIN_PTS:
                mu = xy[s].mean(0)
                Vn[k] = 0.7 * V[k] + 0.3 * (mu - C[k])
                Cn[k] = mu
                Ln[k] = 0
                cnt[k] = n
        dn = np.sqrt(((xy[:, None, :] - Cn[None, :, :]) ** 2).sum(-1))
        dn = np.where((Ln == 0)[None, :], dn, 9.0)
        used = dn.min(1) < 0.04
    Q = xy[~used]
    lost = [k for k in range(K) if Ln[k] > 0]
    uj = set()
    comps = []
    if len(Q) >= MIN_PTS and lost:
        comps = _components(np.concatenate([Q, np.zeros((len(Q), 1))], 1), min_pts=MIN_PTS)
        pairs = []
        for j, c in enumerate(comps):
            for k in lost:
                dd = min(math.hypot(c[0] - Cn[k][0], c[1] - Cn[k][1]), math.hypot(c[0] - C[k][0], c[1] - C[k][1]))
                gate = 0.04 + 0.006 * min(int(L[k]), 40)
                if dd < gate:
                    pairs.append((dd / gate, k, j))
        pairs.sort()
        uk = set()
        for _, k, j in pairs:
            if k in uk or j in uj:
                continue
            uk.add(k)
            uj.add(j)
            c = comps[j]
            s = np.hypot(Q[:, 0] - c[0], Q[:, 1] - c[1]) < 0.03
            mu = Q[s].mean(0) if int(s.sum()) >= MIN_PTS else np.array([c[0], c[1]])
            Vn[k] = V[k] if L[k] <= 3 else 0.0 * V[k]
            Cn[k] = mu
            Ln[k] = 0
            cnt[k] = -int(s.sum())
    # lost tracks still unmeasured: coast only while their predicted spot is hidden
    still = [k for k in range(K) if Ln[k] > 0]
    if still and f is not None:
        hid = _occluded(f, [Cn[k] for k in still])
        tcp = np.asarray(f.tcp, dtype=np.float64)
        for k, h in zip(still, hid):
            under_hand = bool(_hand_mask(np.array([[Cn[k][0], Cn[k][1], 0.07]]), tcp)[0])
            if not (h or under_hand):
                Cn[k] = C[k]
                Vn[k] = 0.0 * V[k]
            elif L[k] > 25:
                Vn[k] = V[k] * 0.9
    for k in range(K):
        Cn[k][0] = min(max(Cn[k][0], BOUNDS[0]), BOUNDS[1])
        Cn[k][1] = min(max(Cn[k][1], BOUNDS[2]), BOUNDS[3])
    # new unlabelled tracks for large blobs nobody explains (only when no labelled track is missing: a
    # missing labelled container must not be replaced by a fresh unlabelled track)
    missing = [k for k in range(len(Cn)) if Ln[k] > 0 and labels[k] != "unknown"]
    if len(Q) >= SPAWN_PTS and not missing:
        if not comps:
            comps = _components(np.concatenate([Q, np.zeros((len(Q), 1))], 1), min_pts=MIN_PTS)
        for j, c in enumerate(comps):
            if j in uj or c[2] < SPAWN_PTS or len(Cn) >= 16:
                continue
            dmin = min([math.hypot(c[0] - p[0], c[1] - p[1]) for p in Cn] + [9.0])
            if dmin < 0.06:
                continue
            Cn = np.concatenate([Cn, [[c[0], c[1]]]], 0)
            Vn = np.concatenate([Vn, [[0.0, 0.0]]], 0)
            Ln = np.concatenate([Ln, [0]])
            cnt = np.concatenate([cnt, [c[2]]])
            labels = list(labels) + ["unknown"]
    # two tracks on one container: the unlabelled / longer-lost one is dropped
    keep = list(range(len(Cn)))
    for i in range(len(Cn)):
        for j in range(i + 1, len(Cn)):
            if i in keep and j in keep and math.hypot(Cn[i][0] - Cn[j][0], Cn[i][1] - Cn[j][1]) < 0.03:
                if labels[j] == "unknown" or (labels[i] != "unknown" and Ln[j] >= Ln[i]):
                    drop = j
                else:
                    drop = i
                if labels[drop] == "unknown":
                    keep.remove(drop)
                else:
                    other = i if drop == j else j
                    if Ln[drop] > 0:
                        Cn[drop] = C[drop] if drop < len(C) else Cn[drop]
    if len(keep) < len(Cn):
        Cn = Cn[keep]
        Vn = Vn[keep]
        Ln = Ln[keep]
        cnt = cnt[keep]
        labels = [labels[k] for k in keep]
    return Cn, Vn, Ln, labels, cnt


def _container_top(f, center, radius=0.04, clouds=None, obstacles=None):
    """Centre XY and yaw (mod pi/2) of the container top near `center`, from the highest points seen by both
    cameras (robot hand removed)."""
    if clouds is None:
        clouds = _clouds(f)
    parts = []
    for (Wp, ok), _ in clouds:
        m = ok & (Wp[..., 2] > 0.05) & (Wp[..., 2] < 0.12)
        m = m & (np.abs(Wp[..., 0] - center[0]) < radius) & (np.abs(Wp[..., 1] - center[1]) < radius)
        parts.append(Wp[m])
    P = np.concatenate(parts, 0)
    if len(P) == 0:
        return None
    tcp = np.asarray(f.tcp, dtype=np.float64)
    P = P[~_hand_mask(P, tcp)]
    d = np.hypot(P[:, 0] - center[0], P[:, 1] - center[1])
    P = P[d < radius]
    if len(P) < 20:
        return None
    ztop = float(np.percentile(P[:, 2], 95))
    T = P[P[:, 2] > ztop - 0.006]
    if len(T) < 15:
        return None
    best = None
    for k in range(45):
        a = k * (math.pi / 2) / 45
        c, s = math.cos(a), math.sin(a)
        u = T[:, 0] * c + T[:, 1] * s
        v = -T[:, 0] * s + T[:, 1] * c
        lo_u, hi_u = np.percentile(u, [2, 98])
        lo_v, hi_v = np.percentile(v, [2, 98])
        area = (hi_u - lo_u) * (hi_v - lo_v)
        if best is None or area < best[0]:
            cu, cv = (lo_u + hi_u) / 2, (lo_v + hi_v) / 2
            best = (area, a, cu * c - cv * s, cu * s + cv * c, hi_u - lo_u, hi_v - lo_v)
    return {"x": float(best[2]), "y": float(best[3]), "yaw": float(best[1]), "ztop": ztop,
            "size": [float(best[4]), float(best[5])], "n": int(len(T))}


def _pixel_color_counts(rgb):
    """Vectorised _color_name over an Nx3 RGB array: dict colour -> pixel count."""
    a = np.asarray(rgb, dtype=np.float64) / 255.0
    if len(a) == 0:
        return {}
    r, g, b = a[:, 0], a[:, 1], a[:, 2]
    mx = a.max(1)
    mn = a.min(1)
    d = np.maximum(mx - mn, 1e-6)
    sat = np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    h = np.where(mx == r, (60.0 * ((g - b) / d)) % 360.0,
                 np.where(mx == g, 60.0 * ((b - r) / d) + 120.0, 60.0 * ((r - g) / d) + 240.0))
    names = ["gray", "white", "black", "red", "orange", "yellow", "green", "cyan", "blue", "purple", "pink"]
    code = np.zeros(len(a), dtype=np.int64)
    lo = sat < 0.3
    code[lo & (mx > 0.7)] = 1
    code[lo & (mx < 0.35)] = 2
    hi = ~lo
    bins = [(15, 3), (45, 4), (70, 5), (165, 6), (195, 7), (255, 8), (300, 9), (335, 10), (361, 3)]
    prev = 0.0
    for edge, c in bins:
        code[hi & (h >= prev) & (h < edge)] = c
        prev = edge
    cnt = np.bincount(code, minlength=len(names))
    out = {}
    for i, n in enumerate(names):
        if int(cnt[i]) > 0:
            out[n] = out.get(n, 0) + int(cnt[i])
    return out


def _peek_color(f, x, y, radius=0.03, clouds=None):
    """Pixel colour counts of the low points (0.8-3.8 cm above the table) within `radius` of (x, y), i.e. the
    cube under a container lifted at least ~6 cm, seen by either camera (the view with most points wins)."""
    if clouds is None:
        clouds = _clouds(f)
    best = {}
    nb = 0
    for (Wp, ok), rgbimg in clouds:
        near = ok & (np.hypot(Wp[..., 0] - x, Wp[..., 1] - y) < radius)
        if int((near & (Wp[..., 2] > 0.042) & (Wp[..., 2] < 0.062)).sum()) > 20:
            continue   # something (a container wall) still stands here: not a clear view of a cube
        m = near & (Wp[..., 2] > 0.008) & (Wp[..., 2] < 0.038)
        n = int(m.sum())
        if n > nb:
            best = _pixel_color_counts(np.asarray(rgbimg)[m])
            nb = n
    return best


def _peek_verdict(counts, target):
    """'match', 'mismatch' (with the seen colour) or 'unsure' for the pixel colour counts of the cube under a
    lifted container.  At peek height only the cube is inside the 0.8-3.8 cm band, so a clear majority of
    any colour (unsaturated white/black/gray included) is trusted; white and gray count as one pale class."""
    def norm(c):
        c = str(c).rstrip("!")
        if c in ("grey", "gray", "white"):
            return "pale"
        return {"violet": "purple", "magenta": "pink"}.get(c, c)
    merged = {}
    for k, v in counts.items():
        merged[norm(k)] = merged.get(norm(k), 0) + int(v)
    t = norm(target)
    total = sum(merged.values())
    tgt = merged.get(t, 0)
    unsat = ("pale", "black")
    if t not in unsat and tgt >= 8:
        return "match", target
    if t in unsat and tgt >= 30 and tgt * 2 >= total:
        return "match", target
    others = {k: v for k, v in merged.items() if k != t}
    if others:
        best = max(others, key=others.get)
        n = others[best]
        if (best not in unsat and n >= 15) or (n >= 30 and n * 2 >= total):
            name = best
            if best == "pale":
                w = counts.get("white", 0)
                g = counts.get("gray", 0) + counts.get("grey", 0)
                name = "white" if w >= g else "gray"
            return "mismatch", name
    return "unsure", None

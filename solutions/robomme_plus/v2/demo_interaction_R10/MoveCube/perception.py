"""Perception helpers for MoveCube (front RGB-D -> world-frame object facts)."""

TABLE_OBJ_H = 0.004      # metres above table counted as an object
CAM_XY_HINT = (0.30, 0.0)  # front camera horizontal position (from the extrinsics, constant across demos)
BASE_X_MIN = -0.50       # ignore points closer to the robot base than this


def _frame_field(frame, name):
    return getattr(frame, name, None)


def _world_points(frame, cam="front"):
    """Back-project an aligned depth image to world XYZ (H,W,3) and a valid mask."""
    depth = _frame_field(frame, cam + "_depth")
    K = np.asarray(_frame_field(frame, cam + "_K"), dtype=float)
    E = np.asarray(_frame_field(frame, cam + "_extrinsic"), dtype=float)
    z = np.asarray(depth, dtype=float) / 1000.0
    H, W = z.shape
    u = np.arange(W, dtype=float)[None, :].repeat(H, 0)
    v = np.arange(H, dtype=float)[:, None].repeat(W, 1)
    x = (u - K[0, 2]) / K[0, 0] * z
    y = (v - K[1, 2]) / K[1, 1] * z
    pc = np.stack([x, y, z], -1)
    R = E[:, :3]
    t = E[:, 3]
    pw = (pc - t) @ R
    return pw, z > 0


def _project(frame, p, cam="front"):
    K = np.asarray(_frame_field(frame, cam + "_K"), dtype=float)
    E = np.asarray(_frame_field(frame, cam + "_extrinsic"), dtype=float)
    pc = E[:, :3] @ np.asarray(p, dtype=float) + E[:, 3]
    uv = K @ pc
    return uv[:2] / uv[2]


def _hsv(rgb):
    """OpenCV-style HSV (H in 0..180, S,V in 0..255) as int arrays."""
    a = np.asarray(rgb, dtype=float)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    d = mx - mn
    s = np.where(mx > 0, d / np.maximum(mx, 1e-9) * 255.0, 0.0)
    dd = np.maximum(d, 1e-9)
    h = np.where(mx == r, 60.0 * (g - b) / dd,
                 np.where(mx == g, 120.0 + 60.0 * (b - r) / dd, 240.0 + 60.0 * (r - g) / dd))
    h = np.where(d > 0, h, 0.0)
    h = np.where(h < 0, h + 360.0, h) / 2.0
    return h, s, mx


def _color_masks(rgb):
    h, s, v = _hsv(rgb)
    a = np.asarray(rgb, dtype=float)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    m = {}
    m["red"] = (r > 70) & (g < 0.35 * r) & (b < 0.35 * r) & (s > 170)
    m["purple"] = (h >= 125) & (h <= 160) & (s > 60) & (v > 80)
    m["yellow"] = (h >= 20.5) & (h <= 26) & (s > 110) & (v > 70)
    m["wedge"] = (h >= 97.5) & (h <= 104) & (s >= 92) & (s <= 128)
    m["teal"] = (h >= 84) & (h <= 96) & (s > 95) & (v < 160)
    m["slate"] = (s >= 30) & (s <= 80) & (v >= 45) & (v <= 115) & (h >= 90) & (h <= 115)
    return m


def _components(mask, min_size=1):
    """8-connected components of a boolean image. Returns (labels, sizes)."""
    H, W = mask.shape
    lab = np.zeros((H, W), dtype=int)
    ys, xs = np.nonzero(mask)
    order = list(zip(ys.tolist(), xs.tolist()))
    mk = mask.tolist()
    lb = [[0] * W for _ in range(H)]
    sizes = [0]
    cur = 0
    for (y0, x0) in order:
        if lb[y0][x0]:
            continue
        cur += 1
        lb[y0][x0] = cur
        stack = [(y0, x0)]
        n = 0
        while stack:
            y, x = stack.pop()
            n += 1
            for dy in (-1, 0, 1):
                yy = y + dy
                if yy < 0 or yy >= H:
                    continue
                rowm = mk[yy]
                rowl = lb[yy]
                for dx in (-1, 0, 1):
                    xx = x + dx
                    if 0 <= xx < W and rowm[xx] and not rowl[xx]:
                        rowl[xx] = cur
                        stack.append((yy, xx))
        sizes.append(n)
    lab = np.array(lb, dtype=int)
    return lab, sizes


def _scene(frame):
    """Detect cube, target and candidate tools in one front RGB-D frame.

    Returns a dict with world-frame facts (metres, radians)."""
    pw, valid = _world_points(frame)
    rgb = np.asarray(frame.front_rgb)
    hz = pw[..., 2]
    cm = _color_masks(rgb)
    inside = valid & (pw[..., 0] > BASE_X_MIN) & (hz < 0.35) & (np.abs(pw[..., 1]) < 0.7) & (pw[..., 0] < 0.45)
    obj = inside & (hz > TABLE_OBJ_H)
    out = {"cube": None, "target": None, "tools": [], "ball": None, "ramp": None}
    # cube: red pixels above the table
    red = cm["red"] & inside & (hz > 0.003)
    if red.sum() >= 4:
        p = pw[red]
        top = p[:, 2] > p[:, 2].max() - 0.012
        q = p[top] if top.sum() >= 4 else p
        out["cube"] = {"xy": [float(q[:, 0].mean()), float(q[:, 1].mean())],
                       "ztop": float(np.percentile(p[:, 2], 95)), "n": int(red.sum()),
                       "yaw": _cube_yaw(q[:, :2])}
    pur = cm["purple"] & inside & (hz < 0.03)
    if pur.sum() >= 4:
        p = pw[pur]
        out["target"] = {"xy": [float(np.median(p[:, 0])), float(np.median(p[:, 1]))], "n": int(pur.sum())}
    out["ball"] = _ball(frame, pw, valid, cm)
    out["ramp"] = _ramp(frame, pw, valid, cm)
    # tools: components of elevated pixels, excluding cube/target/ball/wedge colours
    excl = cm["red"] | cm["purple"] | cm["yellow"] | cm["wedge"]
    tm = obj & ~excl
    lab, sizes = _components(tm)
    handle = (cm["teal"] | cm["slate"]) & tm
    for k in range(1, len(sizes)):
        if sizes[k] < 25:
            continue
        sel = lab == k
        p = pw[sel]
        hsel = handle & sel
        nt = int((cm["teal"] & sel).sum())
        ns = int((cm["slate"] & sel).sum())
        if nt + ns < 8:
            continue
        tool = _tool_desc(p, pw[hsel], nt, ns, rgb[sel])
        if tool is not None:
            tool["comp"] = k
            out["tools"].append(tool)
    out["_lab"] = lab
    out["_pw"] = pw
    out["_obj"] = obj & ~cm["red"] & ~cm["purple"]
    return out


def _obstacles(scene, exclude_comp=None, max_pts=1400, cell=0.012):
    """Elevated non-cube/non-target points (xy + z) as a compact list, optionally excluding one tool."""
    pw = scene["_pw"]
    m = scene["_obj"] & (pw[..., 2] > 0.008)
    if exclude_comp is not None:
        m = m & (scene["_lab"] != exclude_comp)
    P = pw[m]
    if len(P) == 0:
        return []
    # grid-subsample at 1 cm keeping the max height per cell
    key = np.floor(P[:, 0] / cell).astype(int) * 100000 + np.floor(P[:, 1] / cell).astype(int)
    order = np.argsort(key)
    key = key[order]
    P = P[order]
    first = np.ones(len(key), dtype=bool)
    first[1:] = key[1:] != key[:-1]
    idx = np.nonzero(first)[0]
    zmax = np.maximum.reduceat(P[:, 2], idx)
    pts = P[idx]
    pts[:, 2] = zmax
    if len(pts) > max_pts:
        sel = np.linspace(0, len(pts) - 1, max_pts).astype(int)
        pts = pts[sel]
    out = [[round(float(a), 3), round(float(b), 3), round(float(c), 3)] for a, b, c in pts]
    # the ball's hidden back half is not observed: add its full footprint (disk r=2.2 cm)
    bl = scene.get("ball")
    if bl is not None:
        bx, by = bl["xyz"][0], bl["xyz"][1]
        bt = max(0.035, bl["ztop"])
        for rr in (0.0, 0.011, 0.022):
            for k in range(8 if rr > 0 else 1):
                a = 2 * math.pi * k / 8.0
                out.append([round(bx + rr * math.cos(a), 3), round(by + rr * math.sin(a), 3), round(bt, 3)])
    return out


def _cube_yaw(xy):
    """Estimate cube yaw (mod pi/2) from top-face points using second moments of edge directions."""
    if len(xy) < 6:
        return 0.0
    c = xy - xy.mean(0)
    best, by = 1e9, 0.0
    for i in range(45):
        a = i * (math.pi / 2) / 45.0
        u = np.array([math.cos(a), math.sin(a)])
        w = np.array([-math.sin(a), math.cos(a)])
        ext = (np.ptp(c @ u)) * (np.ptp(c @ w))
        if ext < best:
            best, by = ext, a
    return float(by)


def _tool_desc(p, ph, nt, ns, rgb):
    """Geometry of one tool point cloud: handle centre, shaft axis, tip, end-shape features."""
    if len(ph) < 5:
        return None
    xy = p[:, :2]
    hc = ph[:, :2].mean(0)
    d = np.linalg.norm(xy - hc, axis=1)
    L = float(d.max())
    if L < 0.06:
        return None
    far = d > 0.85 * L
    fc = xy[far].mean(0)
    ax = fc - hc
    ax = ax / max(np.linalg.norm(ax), 1e-9)
    # refine the axis with the shaft (middle section) when it is long enough
    s0 = (xy - hc) @ ax
    mid = (s0 > 0.2 * L) & (s0 < 0.7 * L)
    if mid.sum() >= 8 and L > 0.15:
        q = xy[mid] - xy[mid].mean(0)
        ev, evec = np.linalg.eigh(q.T @ q)
        a2 = evec[:, 1]
        if float(a2 @ ax) < 0:
            a2 = -a2
        if float(a2 @ ax) > 0.9:
            ax = a2
    lat = np.array([-ax[1], ax[0]])
    s = (xy - hc) @ ax
    w = (xy - hc) @ lat
    smax = float(s.max())
    end = s > smax - 0.05
    endw = float(w[end].max() - w[end].min())
    endz = float(p[end, 2].max())
    front = s > smax - 0.015
    mids = (s > 0.25 * smax) & (s < 0.7 * smax)
    shaft_w = float(np.median(w[mids])) if mids.sum() >= 3 else 0.0
    # one-sided hook at the end (crossbar + return arm) -> pocket usable for pulling
    hook = None
    wr = w - shaft_w
    for side in (1.0, -1.0):
        ext = (wr * side > 0.02) & (s > smax - 0.09)
        opp = float((-(wr * side))[s > smax - 0.09].max()) if (s > smax - 0.09).sum() else 0.0
        if ext.sum() >= 6 and opp < 0.025:
            wout = float((wr * side)[ext].max())
            arm = ext & (wr * side > wout - 0.02)
            if wout > 0.055 and arm.sum() >= 3:
                hook = {"side": side, "w_out": wout, "s_arm": float(s[arm].min())}
            break
    low = (p[:, 2] < 0.03) & (s > 0.0)
    s_low = float(s[low].min()) if low.sum() >= 3 else 0.0
    # handle geometry
    hxy = ph[:, :2]
    hcen = hxy - hxy.mean(0)
    cov = hcen.T @ hcen / max(len(hcen), 1)
    evals, evecs = np.linalg.eigh(cov)
    hax = evecs[:, 1]
    elong = float(math.sqrt(max(evals[1], 0) / max(evals[0], 1e-12)))
    if float(hax @ ax) < 0:
        hax = -hax
    dh = np.linalg.norm(hxy - hc, axis=1)
    near = dh < 0.015
    htop = float(np.percentile(ph[near, 2], 90)) if near.sum() >= 3 else float(np.percentile(ph[:, 2], 90))
    slate_frac = ns / float(max(nt + ns, 1))
    # tall (raised / tilted) handle: grasp near the top of the bar, xy from the bar cross-section there
    hz_max = float(np.percentile(ph[:, 2], 98))
    tall = None
    if hz_max > 0.06:
        zg = hz_max - 0.025
        band = (ph[:, 2] > zg - 0.012) & (ph[:, 2] < zg + 0.012)
        if band.sum() >= 4:
            bxy = ph[band, :2].mean(0)
            # visible-face bias: shift ~1 cm away from the front camera (horizontal direction)
            vdir = bxy - np.array(CAM_XY_HINT)
            vdir = vdir / max(np.linalg.norm(vdir), 1e-9)
            bxy = bxy + 0.010 * vdir
            tall = {"xy": [float(bxy[0]), float(bxy[1])], "z": float(zg), "top": hz_max}
    return {
        "handle": [float(hc[0]), float(hc[1])],
        "handle_top": htop,
        "handle_axis": [float(hax[0]), float(hax[1])],
        "handle_elong": elong,
        "axis": [float(ax[0]), float(ax[1])],
        "length": L,
        "smax": smax,
        "tip_lat": float(w[front].mean()),
        "tip_lat_min": float(w[end].min()),
        "tip_lat_max": float(w[end].max()),
        "shaft_w": shaft_w,
        "s_low": s_low,
        "hook": hook,
        "tall": tall,
        "end_width": endw,
        "end_z": endz,
        "zmax": float(p[:, 2].max()),
        "slate_frac": slate_frac,
        "n": int(len(p)),
    }


def _tool_features(t):
    return [t["slate_frac"] * 3.0, t["length"] / 0.06, t["end_width"] / 0.025, t["end_z"] / 0.008]


def _tool_distance(a, b):
    fa, fb = _tool_features(a), _tool_features(b)
    return float(math.sqrt(sum((x - y) ** 2 for x, y in zip(fa, fb))))


CAM_POS_HINT = None


def _camera_center(frame, cam="front"):
    E = np.asarray(_frame_field(frame, cam + "_extrinsic"), dtype=float)
    return -E[:, :3].T @ E[:, 3]


def _ball(frame, pw=None, valid=None, cm=None):
    """Yellow ball centre (world) from elevated yellow pixels, corrected for visible-side bias."""
    if pw is None:
        pw, valid = _world_points(frame)
    if cm is None:
        cm = _color_masks(np.asarray(frame.front_rgb))
    m = cm["yellow"] & valid & (pw[..., 2] > 0.005) & (pw[..., 0] > BASE_X_MIN - 0.1)
    if m.sum() < 6:
        return None
    lab, sizes = _components(m)
    k = int(np.argmax(np.array(sizes[1:]))) + 1 if len(sizes) > 1 else 0
    if k == 0:
        return None
    p = pw[lab == k]
    c = p.mean(0)
    cc = _camera_center(frame)
    v = c - cc
    v = v / max(np.linalg.norm(v), 1e-9)
    c = c + 0.010 * v
    return {"xyz": [float(c[0]), float(c[1]), float(c[2])], "n": int(len(p)), "ztop": float(p[:, 2].max())}


def _ramp(frame, pw=None, valid=None, cm=None):
    """Fit the ramp's sloped face (RANSAC plane on wedge-coloured elevated pixels)."""
    if pw is None:
        pw, valid = _world_points(frame)
    if cm is None:
        cm = _color_masks(np.asarray(frame.front_rgb))
    m = cm["wedge"] & valid & (pw[..., 2] > 0.004)
    P = pw[m]
    if len(P) < 150:
        return None
    rs = np.random.RandomState(7)
    best = None
    sub = P if len(P) <= 3000 else P[rs.choice(len(P), 3000, replace=False)]
    for _ in range(250):
        idx = rs.choice(len(sub), 3, replace=False)
        a, b, c = sub[idx[0]], sub[idx[1]], sub[idx[2]]
        n = np.cross(b - a, c - a)
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n = n / nn
        if n[2] < 0:
            n = -n
        if n[2] < 0.5 or n[2] > 0.985:
            continue
        cnt = int((np.abs((sub - a) @ n) < 0.003).sum())
        if best is None or cnt > best[0]:
            best = (cnt, n, a)
    if best is None:
        return None
    _, n, a = best
    inl = np.abs((P - a) @ n) < 0.004
    Q = P[inl]
    if len(Q) < 80:
        return None
    # refine by least squares z = c0 + c1 x + c2 y
    A = np.stack([np.ones(len(Q)), Q[:, 0], Q[:, 1]], 1)
    coef = np.linalg.lstsq(A, Q[:, 2], rcond=None)[0]
    grad = np.array([coef[1], coef[2]])
    g = float(np.linalg.norm(grad))
    if g < 1e-3:
        return None
    fall = -grad / g
    lat = np.array([-fall[1], fall[0]])
    s = Q[:, :2] @ fall
    w = Q[:, :2] @ lat
    return {"coef": [float(coef[0]), float(coef[1]), float(coef[2])],
            "fall": [float(fall[0]), float(fall[1])],
            "slope": float(math.atan(g)),
            "s_range": [float(np.percentile(s, 1)), float(np.percentile(s, 99))],
            "w_range": [float(np.percentile(w, 2)), float(np.percentile(w, 98))],
            "top": float(np.percentile(Q[:, 2], 99)),
            "ztop_all": float(np.percentile(P[:, 2], 99.5)),
            "n": int(len(Q))}


def _ramp_z(ramp, xy):
    c = ramp["coef"]
    return c[0] + c[1] * xy[0] + c[2] * xy[1]


def _cube_only(frame, cam="front"):
    """Fast cube centre estimate (red elevated pixels) from one camera."""
    pw, valid = _world_points(frame, cam)
    rgb = np.asarray(getattr(frame, cam + "_rgb"))
    a = rgb.astype(float)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    red = (r > 70) & (g < 0.3 * r) & (b < 0.3 * r) & valid & (pw[..., 2] > 0.003) & (pw[..., 2] < 0.08)
    n = int(red.sum())
    if n < 4:
        return None
    p = pw[red]
    top = p[:, 2] > p[:, 2].max() - 0.012
    q = p[top] if top.sum() >= 4 else p
    return {"xy": [float(q[:, 0].mean()), float(q[:, 1].mean())], "n": n, "ztop": float(np.percentile(p[:, 2], 95))}


def _measure_tip(frame, predicted, d, tcp_xy, radius=0.07):
    """Locate the front of the held tool near its predicted contact point (front camera).

    Returns the mean xy of the tool points that are furthest along push direction d, or None."""
    pw, valid = _world_points(frame)
    rgb = np.asarray(frame.front_rgb)
    cm = _color_masks(rgb)
    z = pw[..., 2]
    m = valid & (z > 0.0105) & (z < 0.07) & ~cm["red"] & ~cm["purple"] & ~cm["yellow"] & ~cm["wedge"]
    dx = pw[..., 0] - predicted[0]
    dy = pw[..., 1] - predicted[1]
    m = m & (dx * dx + dy * dy < radius * radius)
    tx = pw[..., 0] - tcp_xy[0]
    ty = pw[..., 1] - tcp_xy[1]
    m = m & (tx * tx + ty * ty > 0.05 * 0.05)
    if m.sum() < 6:
        return None
    P = pw[m][:, :2]
    proj = P @ np.array(d)
    front = proj > proj.max() - 0.008
    if front.sum() < 2:
        return None
    q = P[front].mean(0)
    return [float(q[0]), float(q[1]), int(m.sum())]

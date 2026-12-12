"""Perception helpers for MoveCube (front RGB-D camera only; no simulator state)."""

TABLE_Z = 0.004


def _cloud(frame):
    """World XYZ (H,W,3) of every front-camera pixel from depth (mm) and calibration."""
    K = np.asarray(frame.front_K, dtype=float)
    E = np.asarray(frame.front_extrinsic, dtype=float)
    d = np.asarray(frame.front_depth, dtype=float) / 1000.0
    H, W = d.shape
    v, u = np.mgrid[0:H, 0:W]
    x = (u + 0.5 - K[0, 2]) / K[0, 0] * d
    y = (v + 0.5 - K[1, 2]) / K[1, 1] * d
    c = np.stack([x, y, d], -1)
    R = E[:, :3]
    t = E[:, 3]
    w = (c - t) @ R
    w[d <= 0] = np.nan
    return w


def _masks(rgb, W):
    rgb = np.asarray(rgb).astype(int)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    z = np.nan_to_num(W[..., 2], nan=-1.0)
    x = np.nan_to_num(W[..., 0], nan=-9.0)
    above = (z > TABLE_Z) & (x > -0.56)
    M = {}
    M["red"] = (r > 110) & (g < 45) & (b < 45) & (z > 0.002)
    M["purple"] = (b > 120) & (r > 90) & (g < 130) & (b - g > 60) & (z < 0.016) & (z > -0.01)
    M["teal"] = above & (g - r > 30) & (np.abs(g - b) < 12) & (g > 60)
    M["pink"] = above & (r - g > 45) & (b > 60) & (g > 70) & (r - b > 70)
    M["yellow"] = above & (r > 130) & (g > 110) & (b < 95) & (r - g < 50)
    M["dark"] = above & (r < 110) & (g < 115) & (b < 120) & (np.abs(g - r) < 20) & (np.abs(b - g) < 15)
    M["blue"] = above & (b - r > 40) & (b - g > 12)
    M["gray"] = above & (np.abs(r - g) < 16) & (np.abs(b - g) < 16) & (r > 105)
    M["wood"] = above & (r - g > 20) & (r - g < 45) & (g - b > 25) & (z < 0.06) & ~M["yellow"]
    M["above"] = above
    return M


def _components(mask, minpix=3):
    """8-connected components of a boolean image; list of (N,2) pixel arrays."""
    H, Wd = mask.shape
    lab = np.zeros((H, Wd), dtype=np.int32)
    out = []
    ys, xs = np.nonzero(mask)
    m = mask
    n = 0
    for k in range(len(ys)):
        y0 = int(ys[k])
        x0 = int(xs[k])
        if lab[y0, x0]:
            continue
        n += 1
        lab[y0, x0] = n
        stack = [(y0, x0)]
        pix = []
        while stack:
            y, x = stack.pop()
            pix.append((y, x))
            for dy in (-1, 0, 1):
                yy = y + dy
                if yy < 0 or yy >= H:
                    continue
                for dx in (-1, 0, 1):
                    xx = x + dx
                    if xx < 0 or xx >= Wd:
                        continue
                    if m[yy, xx] and not lab[yy, xx]:
                        lab[yy, xx] = n
                        stack.append((yy, xx))
        if len(pix) >= minpix:
            out.append(np.array(pix))
    return out


def _blobs(mask, W, minpix=3):
    res = []
    for p in _components(mask, minpix):
        pts = W[p[:, 0], p[:, 1]]
        pts = pts[np.isfinite(pts).all(1)]
        if len(pts) < minpix:
            continue
        res.append({"n": len(pts), "pts": pts, "c": pts.mean(0), "zmax": float(pts[:, 2].max()),
                    "lo": pts.min(0), "hi": pts.max(0)})
    return res


def _mind(A, B):
    """Minimum XY distance between two point sets."""
    if len(A) == 0 or len(B) == 0:
        return 9.0
    a = A[:, :2]
    b = B[:, :2]
    if len(a) > 400:
        a = a[:: int(len(a) / 400) + 1]
    if len(b) > 400:
        b = b[:: int(len(b) / 400) + 1]
    d = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1))
    return float(d.min())


def _cube_target(frame, W=None, M=None):
    if W is None:
        W = _cloud(frame)
    if M is None:
        M = _masks(frame.front_rgb, W)
    cube = None
    red = _blobs(M["red"], W, 8)
    if red:
        b = max(red, key=lambda q: q["n"])
        P = b["pts"]
        top = P[P[:, 2] > P[:, 2].max() - 0.006]
        cube = [float(top[:, 0].mean()), float(top[:, 1].mean()), float(P[:, 2].max()), int(b["n"])]
    target = None
    pur = _blobs(M["purple"], W, 4)
    if pur:
        allp = np.concatenate([q["pts"] for q in pur], 0)
        best = max(pur, key=lambda q: q["n"])
        near = allp[np.sqrt(((allp[:, :2] - best["c"][:2]) ** 2).sum(1)) < 0.05]
        target = [float(near[:, 0].mean()), float(near[:, 1].mean()), int(len(near))]
    return cube, target


def _axis2(P):
    X = P[:, :2] - P[:, :2].mean(0)
    if len(X) < 3:
        return np.array([1.0, 0.0])
    C = X.T @ X
    w, V = np.linalg.eigh(C)
    a = V[:, 1]
    return a / (np.linalg.norm(a) + 1e-9)


def _scene(frame):
    """Detect cube, target, teal-handled tools (hook/ballstick/spatula), club, yellow ball, ramp."""
    W = _cloud(frame)
    M = _masks(frame.front_rgb, W)
    cube, target = _cube_target(frame, W, M)
    S = {"cube": cube, "target": target, "tools": [], "balls": [], "ramp": None}
    teal = [b for b in _blobs(M["teal"], W, 12)]
    gray = [b for b in _blobs(M["gray"] & (np.nan_to_num(W[..., 2], nan=1) < 0.035), W, 6)]
    pink = [b for b in _blobs(M["pink"], W, 4)]
    for h in teal:
        P = h["pts"]
        top = P[P[:, 2] > h["zmax"] - 0.008]
        c = top[:, :2].mean(0)
        a = _axis2(top)
        shafts = [s for s in gray if _mind(s["pts"], P) < 0.02]
        sp = np.concatenate([s["pts"] for s in shafts], 0) if shafts else np.zeros((0, 3))
        # direction of the tool: towards the shaft
        if len(sp):
            far = sp[np.argmax(((sp[:, :2] - c) ** 2).sum(1))]
            if np.dot(far[:2] - c, a) < 0:
                a = -a
        ends = []
        for pk in pink:
            rel = pk["c"][:2] - c
            s = float(rel @ a)
            l = float(rel @ np.array([-a[1], a[0]]))
            dsh = _mind(pk["pts"], sp) if len(sp) else 9.0
            if 0.04 < s < 0.45 and abs(l) < 0.12 and (dsh < 0.03 or abs(l) < 0.03):
                ends.append((dsh + abs(l) * 0.5, pk, s, l))
        if not ends:
            continue
        ends.sort(key=lambda q: q[0])
        _, pk, s, l = ends[0]
        ext = pk["hi"] - pk["lo"]
        if s < 0.17:
            kind = "spatula"
        elif pk["zmax"] >= 0.024 and max(ext[0], ext[1]) < 0.05:
            kind = "ballstick"
        else:
            kind = "hook"
        tool = {"kind": kind, "grasp": [float(c[0]), float(c[1]), float(h["zmax"])],
                "axis": [float(a[0]), float(a[1])], "end_pts": pk["pts"], "shaft_pts": sp,
                "handle_pts": P, "end_c": pk["c"]}
        S["tools"].append(tool)
    dark = _blobs(M["dark"], W, 30)
    wood = _blobs(M["wood"], W, 10)
    blue = _blobs(M["blue"], W, 3)
    for d in dark:
        if d["zmax"] < 0.09:
            continue
        P = d["pts"]
        top = P[P[:, 2] > d["zmax"] - 0.03]
        c = top[:, :2].mean(0)
        ws = [w for w in wood if _mind(w["pts"], P) < 0.08]
        if not ws:
            continue
        wp = np.concatenate([w["pts"] for w in ws], 0)
        far = wp[np.argmax(((wp[:, :2] - c) ** 2).sum(1))]
        tips = [b for b in blue if b["n"] < 80 and np.linalg.norm(b["c"][:2] - far[:2]) < 0.04]
        tip = tips[0]["c"] if tips else far
        S["tools"].append({"kind": "club", "grasp": [float(c[0]), float(c[1]), float(d["zmax"])],
                           "axis": [float(tip[0] - c[0]), float(tip[1] - c[1])], "end_pts": np.array([tip]),
                           "shaft_pts": wp, "handle_pts": P, "end_c": np.array(tip)})
    for y in _blobs(M["yellow"], W, 25):
        ext = y["hi"] - y["lo"]
        if 0.025 < y["zmax"] < 0.08 and ext[0] < 0.08 and ext[1] < 0.08:
            P = y["pts"]
            rad = 0.5 * float(y["zmax"])
            # visible surface faces the camera (+x); shift centre away from the camera
            c = P[:, :2].mean(0)
            S["balls"].append({"c": [float(c[0]) - 0.35 * rad, float(c[1]), float(rad)], "n": y["n"],
                               "pts": P})
    big = [b for b in blue if b["n"] > 400]
    if big:
        S["ramp"] = _ramp_fit(frame, W)
    S["W"] = W
    S["M"] = M
    return S


def _ramp_fit(frame, W):
    rgb = np.asarray(frame.front_rgb).astype(int)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    z = np.nan_to_num(W[..., 2], nan=-1)
    m = (z > 0.006) & (b - r > 40) & (b > 150)
    P = W[m]
    if len(P) < 100:
        return None
    A = np.c_[P[:, 0], P[:, 1], np.ones(len(P))]
    sel = np.ones(len(P), bool)
    coef = np.zeros(3)
    for _ in range(6):
        coef = np.linalg.lstsq(A[sel], P[sel, 2], rcond=None)[0]
        res = np.abs(A @ coef - P[:, 2])
        sel = res < 0.004
        if sel.sum() < 50:
            return None
    up = np.array([coef[0], coef[1]])
    gg = float(np.linalg.norm(up))
    if gg < 0.1:
        return None
    u = up / gg
    v = np.array([-u[1], u[0]])
    Q = P[sel]
    s = Q[:, :2] @ u
    lat = Q[:, :2] @ v
    allb = W[(z > 0.006) & (b - r > 30)]
    return {"coef": [float(q) for q in coef], "up": [float(u[0]), float(u[1])], "slope": gg,
            "top": float(s.max()), "bot": float(s.min()), "latc": float((lat.max() + lat.min()) / 2),
            "lat_lo": float(lat.min()), "lat_hi": float(lat.max()), "zmax": float(Q[:, 2].max()),
            "pts": allb}

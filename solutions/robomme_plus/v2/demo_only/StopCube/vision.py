"""Perception helpers for StopCube (RoboMME-Plus): front RGB-D -> world height map,
static scene parsing (button, target disc) and per-frame cube localisation.

Geometry only (no colour rules): Plus episodes vary cube/target colours (tan, pink,
purple cube; purple or blue target).  Measured heights on all 3 demos:
button cap top ~0.034 m on a ~7.6 cm base (top ~0.017), target disc top ~0.0166 m,
cube top ~0.0315 m.  The button is the static tall object, the cube the moving one.
"""

TABLE_X = (-0.52, 0.45)    # robot base occupies x < -0.548 in the front view
TABLE_Y = (-0.60, 0.60)
OBJ_ZMIN = 0.008
OBJ_ZMAX = 0.08
TALL_Z = 0.026          # objects whose top exceeds this: button cap or cube
TALL_ZMAX = 0.045       # anything higher (robot links) is not a scene object
CUBE_BAND = (0.022, 0.045)
DISC_BAND = (0.0125, 0.021)
BUTTON_EXCL = 0.045     # cube pixels must be this far from the button centre
DISC_BUTTON_EXCL = 0.062
DISC_CUBE_EXCL = 0.045


def _world_map(depth, K, E):
    """Back-project aligned depth (int16 mm along optical axis) to world XYZ (HxWx3) + valid mask."""
    d = np.asarray(depth).astype(float)
    if d.ndim == 3:
        d = d[..., 0]
    d = d / 1000.0
    H, W = d.shape
    v, u = np.mgrid[0:H, 0:W]
    K = np.asarray(K, dtype=float)
    E = np.asarray(E, dtype=float)
    x = (u - K[0, 2]) / K[0, 0] * d
    y = (v - K[1, 2]) / K[1, 1] * d
    pc = np.stack([x, y, d], -1).reshape(-1, 3)
    R = E[:3, :3]
    t = E[:3, 3]
    P = ((pc - t) @ R).reshape(H, W, 3)
    return P, d > 0


def _frame_world(frame):
    """World map of one frame's front camera, or (None, None) when depth/calibration is missing."""
    depth = getattr(frame, "front_depth", None)
    K = getattr(frame, "front_K", None)
    E = getattr(frame, "front_extrinsic", None)
    if depth is None or K is None or E is None:
        return None, None
    return _world_map(depth, K, E)


def _in_table(P, valid):
    X, Y = P[..., 0], P[..., 1]
    return valid & (X > TABLE_X[0]) & (X < TABLE_X[1]) & (Y > TABLE_Y[0]) & (Y < TABLE_Y[1])


def _components(mask, min_pixels=15):
    """8-connected components of a sparse boolean mask -> list of (rows, cols) arrays."""
    rs, cs = np.nonzero(mask)
    n = len(rs)
    if n == 0:
        return []
    H, W = mask.shape
    lab = np.full((H, W), -1, dtype=int)
    lab[rs, cs] = np.arange(n)
    seen = np.zeros(n, dtype=bool)
    out = []
    for s in range(n):
        if seen[s]:
            continue
        seen[s] = True
        stack = [s]
        members = []
        while stack:
            k = stack.pop()
            members.append(k)
            r = int(rs[k])
            c = int(cs[k])
            for dr in (-1, 0, 1):
                rr = r + dr
                if rr < 0 or rr >= H:
                    continue
                for dc in (-1, 0, 1):
                    cc = c + dc
                    if cc < 0 or cc >= W or (dr == 0 and dc == 0):
                        continue
                    j = int(lab[rr, cc])
                    if j >= 0 and not seen[j]:
                        seen[j] = True
                        stack.append(j)
        if len(members) >= min_pixels:
            m = np.array(members)
            out.append((rs[m], cs[m]))
    return out


def _objects(P, valid):
    """Raised objects on the table: list of dicts with top height, top-face centroid and size."""
    Z = P[..., 2]
    mask = _in_table(P, valid) & (Z > OBJ_ZMIN) & (Z < OBJ_ZMAX)
    objs = []
    for rr, cc in _components(mask):
        pts = P[rr, cc]
        z = pts[:, 2]
        ztop = float(np.percentile(z, 98))
        top = z > ztop - 0.004
        c = pts[top, :2].mean(0)
        objs.append({"ztop": ztop, "xy": [float(c[0]), float(c[1])], "n": int(len(rr)),
                     "ntop": int(top.sum())})
    return objs


def _dist(a, b):
    return float(math.hypot(a[0] - b[0], a[1] - b[1]))


def _parse_scene(worlds):
    """Identify the button (static tall object) and the target disc from a list of (P, valid).

    Returns dict(button=[x,y] or None, target=[x,y] or None, verified=bool, why=str).
    verified=True when the button choice was confirmed by comparing two frames
    (the cube moved, the button did not)."""
    worlds = [w for w in worlds if w[0] is not None]
    if not worlds:
        return {"button": None, "target": None, "verified": False, "why": "no depth"}
    first = _objects(*worlds[0])
    tall0 = [o for o in first if TALL_Z < o["ztop"] < TALL_ZMAX]
    button = None
    verified = False
    why = ""
    if len(worlds) >= 2 and tall0:
        lastobjs = [o for o in _objects(*worlds[-1]) if TALL_Z < o["ztop"] < TALL_ZMAX]
        static = []
        moving = []
        for o in tall0:
            ok = any(_dist(o["xy"], q["xy"]) < 0.004 and abs(o["ztop"] - q["ztop"]) < 0.0025
                     for q in lastobjs)
            (static if ok else moving).append(o)
        if len(static) >= 1 and len(moving) >= 1:
            button = max(static, key=lambda o: o["ztop"])
            verified = True
            why = "static-vs-moving"
        elif len(static) >= 1:
            button = max(static, key=lambda o: o["ztop"])
            why = "all static; highest"
    if button is None and tall0:
        button = max(tall0, key=lambda o: (o["ztop"], o["n"]))
        why = why or "highest tall object"
    bxy = button["xy"] if button is not None else None
    targets = []
    for P, valid in worlds:
        cube = _cube_xy(P, valid, bxy) if bxy is not None else None
        t = _target_xy(P, valid, bxy, cube)
        if t is not None:
            targets.append(t)
    target = None
    if targets:
        T = np.array(targets)
        target = [float(np.median(T[:, 0])), float(np.median(T[:, 1]))]
    return {"button": bxy, "target": target, "verified": verified, "why": why,
            "button_ztop": None if button is None else button["ztop"]}


def _cube_xy(P, valid, button_xy):
    """Cube top-face centroid (world xy) in one frame, or None."""
    Z = P[..., 2]
    m = _in_table(P, valid) & (Z > CUBE_BAND[0]) & (Z < CUBE_BAND[1])
    if button_xy is not None:
        m &= np.hypot(P[..., 0] - button_xy[0], P[..., 1] - button_xy[1]) > BUTTON_EXCL
    rs, cs = np.nonzero(m)
    if len(rs) < 8:
        return None
    pts = P[rs, cs]
    med = np.median(pts[:, :2], 0)
    keep = np.hypot(pts[:, 0] - med[0], pts[:, 1] - med[1]) < 0.035
    if keep.sum() < 8:
        return None
    pts = pts[keep]
    z = pts[:, 2]
    top = z > z.max() - 0.006
    c = pts[top, :2].mean(0)
    return [float(c[0]), float(c[1])]


def _target_xy(P, valid, button_xy, cube_xy):
    """Target disc top-face centroid when it is visible apart from the cube, else None."""
    Z = P[..., 2]
    m = _in_table(P, valid) & (Z > DISC_BAND[0]) & (Z < DISC_BAND[1])
    X, Y = P[..., 0], P[..., 1]
    if button_xy is not None:
        m &= np.hypot(X - button_xy[0], Y - button_xy[1]) > DISC_BUTTON_EXCL
    if cube_xy is not None:
        m &= np.hypot(X - cube_xy[0], Y - cube_xy[1]) > DISC_CUBE_EXCL
    rs, cs = np.nonzero(m)
    if len(rs) < 30:
        return None
    pts = P[rs, cs]
    med = np.median(pts[:, :2], 0)
    keep = np.hypot(pts[:, 0] - med[0], pts[:, 1] - med[1]) < 0.045
    if keep.sum() < 30:
        return None
    pts = pts[keep]
    # a cube occluding/touching the disc leaves a lopsided blob: require compactness
    c = pts[:, :2].mean(0)
    spread = float(np.sqrt(np.mean(np.sum((pts[:, :2] - c) ** 2, 1))))
    if spread > 0.03:
        return None
    if cube_xy is not None and _dist(c, cube_xy) < 0.085:
        return None
    return [float(c[0]), float(c[1])]

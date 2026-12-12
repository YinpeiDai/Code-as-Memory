"""Perception helpers: front-camera RGB-D -> world points, cube colours, buttons, container tracking."""

REGION = (-0.34, 0.34, -0.46, 0.46)   # x0, x1, y0, y1 world metres searched for cubes/containers
CELL = 0.01

# nominal RGB of colour words that may appear in goals; cubes are matched to the nearest prototype
COLOR_PROTOS = {
    "red": (220, 10, 10), "green": (10, 220, 10), "blue": (10, 10, 220), "yellow": (224, 224, 10),
    "orange": (225, 140, 10), "purple": (165, 75, 205), "violet": (165, 75, 205), "magenta": (220, 10, 220),
    "pink": (240, 120, 180), "cyan": (10, 210, 210), "black": (45, 45, 45), "white": (225, 225, 225),
    "gray": (128, 128, 128), "grey": (128, 128, 128), "brown": (130, 75, 30),
}


def _cloud(depth, K, E):
    """World XYZ (HxWx3) of every pixel and valid-depth mask."""
    z = np.asarray(depth, dtype=np.float64) / 1000.0
    H, W = z.shape
    v, u = np.mgrid[0:H, 0:W]
    K = np.asarray(K, dtype=np.float64)
    x = (u - K[0][2]) * z / K[0][0]
    y = (v - K[1][2]) * z / K[1][1]
    P = np.stack([x, y, z], -1)
    E = np.asarray(E, dtype=np.float64)
    return (P - E[:, 3]) @ E[:, :3], z > 0


def _frame_cloud(f):
    return _cloud(f.front_depth, f.front_K, f.front_extrinsic)


def _in_region(Wp, ok):
    x0, x1, y0, y1 = REGION
    return ok & (Wp[..., 0] > x0) & (Wp[..., 0] < x1) & (Wp[..., 1] > y0) & (Wp[..., 1] < y1)


def _container_points(f, zlo=0.045, zhi=0.09):
    """XY of container upper-part points (4.5-9 cm above the table); points near a low gripper removed."""
    Wp, ok = _frame_cloud(f)
    m = _in_region(Wp, ok) & (Wp[..., 2] > zlo) & (Wp[..., 2] < zhi)
    P = Wp[m]
    tcp = np.asarray(f.tcp, dtype=np.float64)
    if len(P) and tcp[2] < 0.3:
        d = np.hypot(P[:, 0] - tcp[0], P[:, 1] - tcp[1])
        P = P[~((d < 0.07) & (P[:, 2] > tcp[2] - 0.03))]
    return P[:, :2]


def _components(P, min_pts=60):
    """Connected blobs of an XY occupancy grid; returns list of [x, y, npts]."""
    if len(P) == 0:
        return []
    x0, x1, y0, y1 = REGION
    nx = int(round((x1 - x0) / CELL)) + 1
    ny = int(round((y1 - y0) / CELL)) + 1
    ix = np.clip(((P[:, 0] - x0) / CELL).astype(int), 0, nx - 1)
    iy = np.clip(((P[:, 1] - y0) / CELL).astype(int), 0, ny - 1)
    G = np.zeros((nx, ny), dtype=np.int32)
    np.add.at(G, (ix, iy), 1)
    occ = G >= 2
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


def _cubes(f, buttons=None):
    """Small coloured objects on the table: list of {"xy", "rgb", "n"} (before containers cover them)."""
    Wp, ok = _frame_cloud(f)
    m = _in_region(Wp, ok) & (Wp[..., 2] > 0.006) & (Wp[..., 2] < 0.06)
    P = Wp[m]
    C = np.asarray(f.front_rgb)[m].astype(np.float64)
    out = []
    for c in _components(P[:, :2], min_pts=8):
        if buttons and min(math.hypot(c[0] - b[0], c[1] - b[1]) for b in buttons) < 0.05:
            continue
        d = np.hypot(P[:, 0] - c[0], P[:, 1] - c[1])
        s = d < 0.03
        if int(s.sum()) < 8:
            continue
        zt = float(np.percentile(P[s, 2], 85))
        if zt < 0.012 or zt > 0.06:
            continue
        top = s & (P[:, 2] > zt - 0.005)
        rgb = np.median(C[top], 0) if int(top.sum()) >= 4 else np.median(C[s], 0)
        out.append({"xy": [c[0], c[1]], "rgb": [float(v) for v in rgb], "n": int(s.sum()), "z": zt})
    return out


def _color_dist(rgb, name):
    p = np.asarray(COLOR_PROTOS[name], dtype=np.float64)
    q = np.asarray(rgb, dtype=np.float64)
    # chromaticity plus brightness, so moderate lighting changes do not flip hues
    sp, sq = p.sum() + 1.0, q.sum() + 1.0
    chrom = np.abs(p / sp - q / sq).sum() * 3.0
    bright = abs(sp - sq) / 765.0
    return float(chrom + 0.6 * bright)


def _name_color(rgb):
    best = None
    for n in COLOR_PROTOS:
        d = _color_dist(rgb, n)
        if best is None or d < best[0]:
            best = (d, n)
    return best[1]


BUTTON_REGION = (-0.34, -0.12, -0.3, 0.3)


def _buttons(f):
    """XY of the button bodies (low objects behind the containers), sorted by descending y."""
    Wp, ok = _frame_cloud(f)
    x0, x1, y0, y1 = BUTTON_REGION
    m = ok & (Wp[..., 2] > 0.004) & (Wp[..., 2] < 0.06) & (Wp[..., 0] > x0) & (Wp[..., 0] < x1)
    m = m & (Wp[..., 1] > y0) & (Wp[..., 1] < y1)
    P = Wp[m]
    out = []
    while len(P) > 8 and len(out) < 4:
        H, xe, ye = np.histogram2d(P[:, 0], P[:, 1], bins=[np.arange(x0, x1 + 0.01, 0.02), np.arange(y0, y1 + 0.01, 0.02)])
        i, j = np.unravel_index(int(H.argmax()), H.shape)
        if H[i, j] < 6:
            break
        c = np.array([(xe[i] + xe[i + 1]) / 2, (ye[j] + ye[j + 1]) / 2])
        for _ in range(4):
            d = np.hypot(P[:, 0] - c[0], P[:, 1] - c[1])
            sel = d < 0.035
            c = P[sel, :2].mean(0)
        d = np.hypot(P[:, 0] - c[0], P[:, 1] - c[1])
        sel = d < 0.035
        top = float(np.percentile(P[sel, 2], 95))
        out.append([float(c[0]), float(c[1]), top, int(sel.sum())])
        P = P[d >= 0.05]
    out = [b for b in out if b[3] >= 15 and b[2] < 0.045]
    out.sort(key=lambda b: -b[1])
    return out


def _track_step(P, C, V, gate=0.045):
    """One constant-velocity k-means tracking step. Returns new centres, velocities, observed flags."""
    n = len(C)
    pred = C + V
    got = np.zeros(n, dtype=bool)
    if len(P) == 0 or n == 0:
        return pred, V * 0.9, got
    cur = pred.copy()
    for _ in range(4):
        d = ((P[:, None, :] - cur[None]) ** 2).sum(-1)
        a = d.argmin(1)
        dist = np.sqrt(d[np.arange(len(P)), a])
        for k in range(n):
            s = (a == k) & (dist < gate)
            if int(s.sum()) > 25:
                cur[k] = P[s].mean(0)
                got[k] = True
            else:
                cur[k] = pred[k]
                got[k] = False
    for i in range(n):
        for j in range(i + 1, n):
            if math.hypot(pred[i][0] - pred[j][0], pred[i][1] - pred[j][1]) < 0.035:
                cur[i] = pred[i]
                cur[j] = pred[j]
    dv = cur - C
    V2 = np.where(got[:, None], 0.6 * V + 0.4 * dv, V * 0.9)
    return cur, V2, got


def _container_top(f, center, radius=0.04):
    """Centre XY and yaw (mod pi/2) of the container top near `center`, from points above 6 cm."""
    Wp, ok = _frame_cloud(f)
    m = ok & (Wp[..., 2] > 0.05) & (Wp[..., 2] < 0.12)
    P = Wp[m]
    if len(P) == 0:
        return None
    d = np.hypot(P[:, 0] - center[0], P[:, 1] - center[1])
    P = P[d < radius]
    if len(P) < 20:
        return None
    ztop = float(np.percentile(P[:, 2], 90))
    T = P[P[:, 2] > ztop - 0.012]
    if len(T) < 15:
        T = P
    best = None
    for k in range(45):
        a = k * (math.pi / 2) / 45
        c, s = math.cos(a), math.sin(a)
        u = T[:, 0] * c + T[:, 1] * s
        v = -T[:, 0] * s + T[:, 1] * c
        lo_u, hi_u = np.percentile(u, [3, 97])
        lo_v, hi_v = np.percentile(v, [3, 97])
        area = (hi_u - lo_u) * (hi_v - lo_v)
        if best is None or area < best[0]:
            cu, cv = (lo_u + hi_u) / 2, (lo_v + hi_v) / 2
            best = (area, a, cu * c - cv * s, cu * s + cv * c, hi_u - lo_u, hi_v - lo_v)
    return {"x": float(best[2]), "y": float(best[3]), "yaw": float(best[1]), "ztop": ztop,
            "size": [float(best[4]), float(best[5])], "n": int(len(T))}

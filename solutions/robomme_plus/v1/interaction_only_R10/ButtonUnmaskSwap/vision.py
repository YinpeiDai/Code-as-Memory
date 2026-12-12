"""Perception helpers: fused front+wrist RGB-D -> world points, cube colours, container-top tracking."""

COLORS = ("red", "green", "blue", "yellow", "orange", "purple", "pink", "cyan", "magenta", "brown",
          "white", "gray", "black")
SYNONYMS = {"grey": "gray", "silver": "gray", "violet": "purple", "teal": "cyan", "lime": "green"}
# normalised chromaticity (rgb / max) and value (max channel, 0-255) prototypes
PROTOS = {"red": (1.0, 0.03, 0.03, 230), "green": (0.04, 1.0, 0.04, 230), "blue": (0.03, 0.03, 1.0, 230),
          "yellow": (1.0, 1.0, 0.03, 230), "orange": (1.0, 0.68, 0.03, 200), "purple": (0.8, 0.38, 1.0, 214),
          "pink": (1.0, 0.55, 0.75, 230), "cyan": (0.03, 1.0, 1.0, 230), "magenta": (1.0, 0.03, 1.0, 230),
          "brown": (1.0, 0.6, 0.3, 120), "white": (1.0, 1.0, 1.0, 235), "gray": (1.0, 1.0, 1.0, 150),
          "black": (1.0, 1.0, 1.0, 55)}
TOP_ZLO = 0.060        # container top faces observed at z 0.068-0.075 m
TOP_ZHI = 0.085
AREA = (-0.40, 0.26, -0.37, 0.37)   # x0, x1, y0, y1 of the tracked table area


def _cloud(depth, K, E):
    """World XYZ (HxWx3) of every pixel and valid-depth mask."""
    z = np.asarray(depth, dtype=np.float64) / 1000.0
    K = np.asarray(K, dtype=np.float64)
    H, W = z.shape
    v, u = np.mgrid[0:H, 0:W]
    x = (u - K[0][2]) * z / K[0][0]
    y = (v - K[1][2]) * z / K[1][1]
    P = np.stack([x, y, z], -1)
    E = np.asarray(E, dtype=np.float64)
    R = E[:, :3]
    t = E[:, 3]
    return (P - t) @ R, z > 0


def _frame_cloud(f, cam="front"):
    return _cloud(getattr(f, cam + "_depth"), getattr(f, cam + "_K"), getattr(f, cam + "_extrinsic"))


def _band_points(f, zlo, zhi, cams=("front", "wrist"), with_rgb=False, obst=None, tcp_excl=True):
    """World points (N x 3) with zlo < z < zhi inside AREA from the given cameras, gripper excluded and
    points within 1.2 cm of any obstacle cell centre (tall static objects) dropped."""
    x0, x1, y0, y1 = AREA
    tcp = np.asarray(f.tcp, dtype=np.float64)
    outs, cols = [], []
    for cam in cams:
        if not hasattr(f, cam + "_depth"):
            continue
        Wp, ok = _frame_cloud(f, cam)
        m = ok & (Wp[..., 2] > zlo) & (Wp[..., 2] < zhi) & (Wp[..., 0] > x0) & (Wp[..., 0] < x1)
        m = m & (Wp[..., 1] > y0) & (Wp[..., 1] < y1)
        P = Wp[m]
        C = np.asarray(getattr(f, cam + "_rgb"))[m] if with_rgb else None
        if len(P):
            d = np.hypot(P[:, 0] - tcp[0], P[:, 1] - tcp[1])
            rad = 0.11 if tcp[2] < 0.20 else 0.065
            if tcp_excl:
                keep = ~((d < rad) & (P[:, 2] > tcp[2] - 0.02))
            else:
                keep = np.ones(len(P), dtype=bool)
            if obst:
                O = np.asarray(obst, dtype=np.float64)[:, :2]
                for j in range(0, len(O), 64):
                    dd = np.sqrt(((P[:, None, :2] - O[None, j:j + 64]) ** 2).sum(-1)).min(1)
                    keep = keep & (dd > 0.012)
            P = P[keep]
            if with_rgb:
                C = C[keep]
        outs.append(P)
        if with_rgb:
            cols.append(C)
    P = np.concatenate(outs, 0) if outs else np.zeros((0, 3))
    if with_rgb:
        C = np.concatenate(cols, 0) if cols else np.zeros((0, 3))
        return P, C
    return P


def _top_points(f, obst=None):
    return _band_points(f, TOP_ZLO, TOP_ZHI, obst=obst)


def _grip_top_points(f, obst=None):
    """Container-top band points with only the two finger regions removed (used while the open gripper is
    lowered around a container, when the generic gripper exclusion would hide the target)."""
    P = _band_points(f, TOP_ZLO, TOP_ZHI, obst=obst, tcp_excl=False)
    if len(P) == 0:
        return P
    t = np.asarray(f.tcp, dtype=np.float64)
    yaw = float(t[5])
    dx, dy = -math.sin(yaw), math.cos(yaw)
    half = max(0.01, float(np.sum(f.fingers)) / 2.0)
    keep = np.ones(len(P), dtype=bool)
    if t[2] < 0.13:
        for sg in (-1.0, 1.0):
            fx, fy = t[0] + sg * half * dx, t[1] + sg * half * dy
            keep = keep & (np.hypot(P[:, 0] - fx, P[:, 1] - fy) > 0.016)
    return P[keep]


def _obstacles(f):
    """Centres of 1 cm cells occupied by tall static things (points 9-40 cm high away from the gripper),
    e.g. a pillar placed in the scene; container tracking ignores points near them."""
    P = _band_points(f, 0.09, 0.40)
    if len(P) == 0:
        return []
    x0, x1, y0, y1 = AREA
    ix = ((P[:, 0] - x0) / 0.01).astype(int)
    iy = ((P[:, 1] - y0) / 0.01).astype(int)
    cnt = {}
    top = {}
    for a, b, z in zip(ix.tolist(), iy.tolist(), P[:, 2].tolist()):
        cnt[(a, b)] = cnt.get((a, b), 0) + 1
        top[(a, b)] = max(top.get((a, b), 0.0), z)
    out = []
    for (a, b), n in cnt.items():
        if n >= 3:
            out.append([x0 + (a + 0.5) * 0.01, y0 + (b + 0.5) * 0.01, top[(a, b)]])
    return out[:400]


def _grid_components(P, cell=0.005, min_pts=10):
    """Connected blobs (8-connected occupancy grid over AREA); returns list of index arrays into P."""
    if len(P) == 0:
        return []
    x0, x1, y0, y1 = AREA
    nx = int(round((x1 - x0) / cell)) + 2
    ny = int(round((y1 - y0) / cell)) + 2
    ix = np.clip(((P[:, 0] - x0) / cell).astype(int), 0, nx - 1)
    iy = np.clip(((P[:, 1] - y0) / cell).astype(int), 0, ny - 1)
    occ = np.zeros((nx, ny), dtype=bool)
    occ[ix, iy] = True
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
    cid = lab[ix, iy]
    out = []
    for j in range(k):
        idx = np.nonzero(cid == j)[0]
        if len(idx) >= min_pts:
            out.append(idx)
    return out


def _container_blobs(f, obst=None, pts=None):
    """[x, y, n] of container-top blobs in a frame (front+wrist fused). `pts` optionally gives the frame's
    precomputed 6-40 cm band points. Blobs with tall (> 9 cm) points over them are rejected (not containers)."""
    S = _band_points(f, TOP_ZLO, 0.40, obst=obst) if pts is None else pts
    P = S[(S[:, 2] > TOP_ZLO) & (S[:, 2] < TOP_ZHI)]
    T = S[S[:, 2] > 0.09]
    out = []
    for idx in _grid_components(P, 0.005, 25):
        Q = P[idx]
        if np.ptp(Q[:, 0]) < 0.075 and np.ptp(Q[:, 1]) < 0.075:
            cx, cy = float(Q[:, 0].mean()), float(Q[:, 1].mean())
            if len(T) and int((np.hypot(T[:, 0] - cx, T[:, 1] - cy) < 0.03).sum()) >= 5:
                continue
            out.append([cx, cy, int(len(idx))])
    return out


def _classify_rgb(rgb):
    """Nearest colour prototype name for a median RGB triple."""
    r, g, b = [float(v) for v in rgb]
    v = max(r, g, b, 1.0)
    n = (r / v, g / v, b / v)
    sat = (v - min(r, g, b)) / v
    best, bd = None, 1e9
    for name, p in PROTOS.items():
        chrom = math.sqrt((n[0] - p[0]) ** 2 + (n[1] - p[1]) ** 2 + (n[2] - p[2]) ** 2)
        d = chrom
        if name in ("white", "gray", "black"):
            d = chrom + abs(v - p[3]) / 255.0 * (2.0 if sat < 0.25 else 0.5)
        elif sat < 0.25:
            d = chrom + 0.5
        if d < bd:
            best, bd = name, d
    return best


def _proto_dist(a, b):
    pa, pb = PROTOS.get(a), PROTOS.get(b)
    if pa is None or pb is None:
        return 9.0
    return math.sqrt(sum((pa[i] - pb[i]) ** 2 for i in range(3))) + abs(pa[3] - pb[3]) / 255.0


def _cubes(f, obst=None, buttons=None):
    """List of [colour, x, y, npts] for small coloured objects 0.8-4.5 cm high (cubes before covering),
    front+wrist fused. Low objects in the button strip (x < -0.12) are ignored."""
    P, C = _band_points(f, 0.008, 0.045, with_rgb=True, obst=obst)
    sel = P[:, 0] > -0.125
    P, C = P[sel], C[sel]
    out = []
    for idx in _grid_components(P, 0.005, 12):
        Q = P[idx]
        if np.ptp(Q[:, 0]) > 0.06 or np.ptp(Q[:, 1]) > 0.06:
            continue
        if buttons and min(math.hypot(Q[:, 0].mean() - b[0], Q[:, 1].mean() - b[1]) for b in buttons) < 0.06:
            continue
        rgb = np.median(C[idx].astype(np.float64), 0)
        out.append([_classify_rgb(rgb), float(Q[:, 0].mean()), float(Q[:, 1].mean()), int(len(idx))])
    return out


def _track_step(P, C, V, R=0.03, min_pts=20):
    """One tracking update of K container tops from fused top points P (N x 2).
    Returns new centres, velocities and per-tracker point counts (coasting trackers keep a decayed velocity)."""
    C = np.asarray(C, dtype=np.float64)
    V = np.asarray(V, dtype=np.float64)
    K = len(C)
    pred = C + V
    if len(P) == 0 or K == 0:
        return pred, V * 0.5, [0] * K
    d = np.sqrt(((P[:, None, :] - pred[None, :, :]) ** 2).sum(-1))
    a = d.argmin(1)
    dm = d[np.arange(len(P)), a]
    newC = C.copy()
    newV = V.copy()
    cnt = []
    for k in range(K):
        s = (a == k) & (dm < R)
        n = int(s.sum())
        cnt.append(n)
        if n >= min_pts:
            c = P[s].mean(0)
            d2 = np.hypot(P[:, 0] - c[0], P[:, 1] - c[1])
            s2 = (a == k) & (d2 < R)
            if int(s2.sum()) >= min_pts:
                c = P[s2].mean(0)
            newC[k] = c
            newV[k] = 0.5 * V[k] + 0.5 * (c - C[k])
        else:
            newC[k] = C[k] + 0.5 * V[k]
            newV[k] = 0.7 * V[k]
    return newC, newV, cnt


def _container_top(f, center, radius=0.04, obst=None):
    """Centre XY and yaw (mod pi/2) of the container top near `center`, from fused top-band points."""
    P = _top_points(f, obst)
    if len(P) == 0:
        return None
    d = np.hypot(P[:, 0] - center[0], P[:, 1] - center[1])
    T = P[d < radius]
    if len(T) < 20:
        return None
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
    return {"x": float(best[2]), "y": float(best[3]), "yaw": float(best[1]),
            "size": [float(best[4]), float(best[5])], "n": int(len(T))}


BUTTON_REGION = (-0.34, -0.12, -0.3, 0.3)


def _buttons(f):
    """XY of the button bodies (low objects in the strip behind the cubes), sorted by descending y."""
    Wp, ok = _frame_cloud(f, "front")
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
    out = [b for b in out if b[3] >= 15]
    out.sort(key=lambda b: -b[1])
    return out

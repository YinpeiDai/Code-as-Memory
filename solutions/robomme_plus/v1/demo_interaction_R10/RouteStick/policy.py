"""RouteStick (RoboMME-Plus) policy: reproduce the video route relative to the scene.

Evidence (task_analysis.md): the table holds a line of 5 flat coins (top z~0.017 m)
alternating with 4 tall sticks (top z~0.131 m). The instruction video moves the
stick tip from coin to adjacent coin, passing each in-between stick on one side.
In RoboMME-Plus medium/hard episodes the scene is moved (translation, small
rotation, coin spacing change of ~5-10%) between the video and execution, so the
raw video TCP route is wrong. The policy therefore
  1. extracts the video TCP route (tcp -> wrist extrinsic -> front-depth fallback);
  2. detects coins and sticks with front depth in the first video frame and in the
     current execution frame, orders them along the line;
  3. splits the video route at coin visits and maps every coin-to-coin segment with
     the 2D similarity that sends its two video coins to the matching execution coins;
  4. tracks the mapped route with pure pursuit on measured TCP at the video height.
"""

TCP_IN_WRIST_CAM = [0.02, 0.0465, 0.114]
FRONT_TIP_BIAS = [0.0045, -0.003]
WORK_X = [-0.40, 0.20]
WORK_Y = 0.40
MIN_EXTENT = 0.02
SPACING = 0.004
LOOKAHEAD = 0.009
CORNER_DEG = 40.0
CORNER_TOL = 0.003
MAX_LEAD = 0.015
ROUTE_Z_DEFAULT = 0.07
STICK_Z = 0.035          # points above this are stick
COIN_ZLO, COIN_ZHI = 0.006, 0.03
COIN_EXCL = 0.035        # low points this close to a stick top are stick base, not coin
VISIT_R = 0.02           # route point within this of a coin centre = coin visit
NEAR_MM = 250            # wrist-depth range containing only the stick at the home pose
DZ_GAIN = 0.9            # expert lowered tcp by 0.90/0.89 x the measured wrist-depth shortening (ep1, ep2)
DWELL = 12               # steps to hold at each coin passage once settled (expert dwelled ~12 at start)
SHORT_TOOL = -0.02       # tool-offset change below this => hand is low: orient hand along the path
YAW_LO, YAW_HI = -1.6, 2.4   # commanded yaw window (expert used -1.49..2.17; q7 ~ 0.785 - yaw)
REORIENT_TOL = 0.25      # yaw error at a segment start that requires lift-rotate-lower
LIFT = 0.12              # tcp lift for in-air re-orientation (expert 0.035; R6: 0.05 hit a stick)
YAW_RATE = 0.25          # max commanded yaw lead per step (rad); R5: lead 0.12 gave only ~0.045 rad/step
YAW_SLOW = 0.12          # yaw error (rad) above which translation slows, stopping at +0.25
BLEND = 10               # route points (4 mm) to blend coin-perpendicular yaw into path tangent


# ---------------------------------------------------------------- route extraction
def _as_xyz(v):
    return np.asarray(v, dtype=float).reshape(-1)[:3]


def _extent(P):
    if len(P) < 2:
        return 0.0
    P = np.asarray(P, dtype=float)
    return float(np.max(np.linalg.norm(P[:, :2] - P[0, :2], axis=1)))


def _route_from_tcp(frames):
    out = []
    for f in frames:
        tcp = getattr(f, "tcp", None)
        if tcp is None:
            continue
        a = np.asarray(tcp, dtype=float).reshape(-1)
        if a.size >= 3 and np.all(np.isfinite(a[:3])):
            out.append(a[:3])
    return out


def _route_from_wrist(frames):
    out = []
    c = np.array(TCP_IN_WRIST_CAM)
    for f in frames:
        E = getattr(f, "wrist_extrinsic", None)
        if E is None:
            continue
        E = np.asarray(E, dtype=float)
        if E.shape[0] < 3 or E.shape[1] < 4 or not np.all(np.isfinite(E)):
            continue
        out.append(E[:3, :3].T @ (c - E[:3, 3]))
    return out


def _cloud(D, K, E):
    H, W = D.shape
    v, u = np.mgrid[0:H, 0:W]
    z = D.astype(float) / 1000.0
    x = (u - K[0, 2]) * z / K[0, 0]
    y = (v - K[1, 2]) * z / K[1, 1]
    C = np.stack([x, y, z], -1).reshape(-1, 3)
    return ((C - E[:3, 3]) @ E[:3, :3]).reshape(H, W, 3)


def _route_from_front_depth(frames):
    fr = [f for f in frames if getattr(f, "front_depth", None) is not None]
    if len(fr) < 5:
        return []
    K = np.asarray(fr[0].front_K, dtype=float)
    E = np.asarray(fr[0].front_extrinsic, dtype=float)
    Ds = np.array([np.asarray(f.front_depth, dtype=float) for f in fr])
    med = np.median(Ds, 0)
    out = []
    for D in Ds:
        P = _cloud(D, K, E)
        m = ((np.abs(D - med) > 15) & (D > 0) & (P[..., 2] > 0.03) & (P[..., 2] < 0.15)
             & (P[..., 0] > WORK_X[0]) & (P[..., 0] < WORK_X[1]) & (np.abs(P[..., 1]) < WORK_Y))
        if m.sum() < 3:
            continue
        zmin = np.percentile(P[..., 2][m], 2)
        sel = m & (P[..., 2] < zmin + 0.012)
        xy = P[sel][:, :2].mean(0) - np.array(FRONT_TIP_BIAS)
        out.append(np.array([xy[0], xy[1], ROUTE_Z_DEFAULT]))
    if len(out) >= 5:
        A = np.array(out)
        S = A.copy()
        for i in range(len(A)):
            S[i, :2] = np.median(A[max(0, i - 2):i + 3, :2], 0)
        out = list(S)
    return out


def _video_route(demo):
    for name, fn in (("tcp", _route_from_tcp), ("wrist_extrinsic", _route_from_wrist),
                     ("front_depth", _route_from_front_depth)):
        P = fn(demo)
        if len(P) >= 2 and _extent(P) >= MIN_EXTENT:
            Z = np.array(P)
            if not (np.all(Z[:, 2] > 0.02) and np.all(Z[:, 2] < 0.6)):
                continue
            return [np.asarray(p, dtype=float) for p in P], name
    return [], "none"


def _tool_offset(frame):
    """tcp_z - (lowest stick point z) from the wrist depth while the arm is high; None if unknown.

    The stick is the only surface within NEAR_MM of the wrist camera at the home pose.
    """
    D = getattr(frame, "wrist_depth", None)
    K = getattr(frame, "wrist_K", None)
    E = getattr(frame, "wrist_extrinsic", None)
    tcp = getattr(frame, "tcp", None)
    if D is None or K is None or E is None or tcp is None:
        return None
    tcp = np.asarray(tcp, dtype=float).reshape(-1)
    if tcp.size < 3 or tcp[2] < 0.3:
        return None
    D = np.asarray(D, dtype=float)
    if D.ndim == 3:
        D = D[..., 0]
    m = (D > 0) & (D < NEAR_MM)
    if m.sum() < 30:
        return None
    P = _cloud(D, np.asarray(K, dtype=float), np.asarray(E, dtype=float))[m]
    return float(tcp[2] - np.percentile(P[:, 2], 0.5))


def _resample(P):
    P = [np.asarray(p, dtype=float) for p in P]
    if not P:
        return []
    clean = [P[0]]
    for p in P[1:]:
        if np.linalg.norm(p[:2] - clean[-1][:2]) > 0.0008:
            clean.append(p)
    if len(clean) < 2:
        return [clean[0].tolist()]
    A = np.array(clean)
    seg = np.linalg.norm(np.diff(A[:, :2], axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    n = max(2, int(math.ceil(s[-1] / SPACING)) + 1)
    q = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(q, s, A[:, k]) for k in range(3)], 1).tolist()


# ---------------------------------------------------------------- scene perception
def _components(mask):
    """4-connected components of a boolean image; list of (rows, cols) index arrays."""
    H, W = mask.shape
    lab = np.zeros((H, W), dtype=int)
    pts = np.argwhere(mask)
    comps = []
    n = 0
    for p in pts:
        i, j = int(p[0]), int(p[1])
        if lab[i, j]:
            continue
        n += 1
        lab[i, j] = n
        st = [(i, j)]
        rr, cc = [], []
        while st:
            a, b = st.pop()
            rr.append(a)
            cc.append(b)
            for c, d in ((a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)):
                if 0 <= c < H and 0 <= d < W and mask[c, d] and not lab[c, d]:
                    lab[c, d] = n
                    st.append((c, d))
        comps.append((np.array(rr), np.array(cc)))
    return comps


def _detect_scene(frame):
    """Coins and sticks (world xy) from one frame's front depth; None if unavailable."""
    D = getattr(frame, "front_depth", None)
    K = getattr(frame, "front_K", None)
    E = getattr(frame, "front_extrinsic", None)
    if D is None or K is None or E is None:
        return None
    D = np.asarray(D, dtype=float)
    if D.ndim == 3:
        D = D[..., 0]
    P = _cloud(D, np.asarray(K, dtype=float), np.asarray(E, dtype=float))
    base = ((D > 0) & (P[..., 0] > -0.5) & (P[..., 0] < 0.3) & (np.abs(P[..., 1]) < 0.5)
            & (P[..., 2] < 0.3))
    sticks = []
    for rr, cc in _components(base & (P[..., 2] > STICK_Z)):
        if len(rr) < 15:
            continue
        Q = P[rr, cc]
        zt = float(Q[:, 2].max())
        if zt > 0.2:          # robot parts, not sticks
            continue
        top = Q[Q[:, 2] > zt - 0.008]
        sticks.append(top[:, :2].mean(0))
    lo = base & (P[..., 2] > COIN_ZLO) & (P[..., 2] < COIN_ZHI)
    if sticks:
        S = np.array(sticks)
        dd = np.min(np.linalg.norm(P[..., None, :2] - S[None, None], axis=-1), -1)
        lo = lo & (dd > COIN_EXCL)
    coins = []
    for rr, cc in _components(lo):
        if len(rr) < 8:
            continue
        Q = P[rr, cc]
        top = Q[Q[:, 2] > Q[:, 2].max() - 0.003]   # top face only: side faces bias toward the camera
        coins.append((top if len(top) >= 5 else Q)[:, :2].mean(0))
    return {"coins": coins, "sticks": sticks}


def _order(pts):
    """Order points along their principal axis, direction of increasing world y."""
    A = np.asarray(pts, dtype=float).reshape(-1, 2)
    if len(A) < 2:
        return A
    c = A.mean(0)
    d = np.linalg.svd(A - c)[2][0]
    if d[1] < 0:
        d = -d
    return A[np.argsort((A - c) @ d)]


def _sim_from_pairs(a0, a1, b0, b1):
    """Similarity (M 2x2, t) mapping a0->b0 and a1->b1: p' = M p + t."""
    va = np.asarray(a1, dtype=float) - np.asarray(a0, dtype=float)
    vb = np.asarray(b1, dtype=float) - np.asarray(b0, dtype=float)
    na = float(np.dot(va, va))
    if na < 1e-12:
        M = np.eye(2)
    else:
        c = float(np.dot(va, vb)) / na
        s = float(va[0] * vb[1] - va[1] * vb[0]) / na
        M = np.array([[c, -s], [s, c]])
    t = np.asarray(b0, dtype=float) - M @ np.asarray(a0, dtype=float)
    return M, t


def _sim_fit(A, B):
    """Least-squares similarity A->B: (M, t)."""
    A = np.asarray(A, dtype=float).reshape(-1, 2)
    B = np.asarray(B, dtype=float).reshape(-1, 2)
    ma, mb = A.mean(0), B.mean(0)
    X, Y = A - ma, B - mb
    den = float(np.sum(X * X))
    if den < 1e-12:
        M = np.eye(2)
    else:
        c = float(np.sum(X * Y)) / den
        s = float(np.sum(X[:, 0] * Y[:, 1] - X[:, 1] * Y[:, 0])) / den
        M = np.array([[c, -s], [s, c]])
    return M, mb - M @ ma


def _shift(d):
    return np.eye(2), np.asarray(d, dtype=float)


def _apply(st, p):
    M, t = st
    q = M @ np.asarray(p, dtype=float)[:2] + t
    return [float(q[0]), float(q[1])]


def _scene_ok(sc):
    return sc is not None and len(sc["coins"]) >= 2


def _map_route(raw, demo_sc, exec_sc, zv, z, ellipse=False):
    """Map the video route into the execution scene. Returns (route, label)."""
    R = np.asarray(raw, dtype=float)
    if not (_scene_ok(demo_sc) and _scene_ok(exec_sc)):
        return [[p[0], p[1], z] for p in R[R[:, 2] < zv + 0.03]] or R.tolist(), "raw_noscene"
    Cd = _order(demo_sc["coins"])
    Ce = _order(exec_sc["coins"])
    Sd = _order(demo_sc["sticks"]) if demo_sc["sticks"] else np.zeros((0, 2))
    Se = _order(exec_sc["sticks"]) if exec_sc["sticks"] else np.zeros((0, 2))
    if len(Cd) == len(Ce):
        Ae, Ad = Ce, Cd
        if len(Sd) == len(Se) and len(Sd):
            glob = _sim_fit(np.concatenate([Cd, Sd]), np.concatenate([Ce, Se]))
        else:
            glob = _sim_fit(Cd, Ce)
        label = "coins%d" % len(Cd)
    elif len(Sd) == len(Se) and len(Sd) >= 2:
        glob = _sim_fit(Sd, Se)
        Ad = Cd
        Ae = np.array([_apply(glob, c) for c in Cd])
        label = "sticks%d_coinmismatch" % len(Sd)
    else:
        return [[p[0], p[1], z] for p in R[R[:, 2] < zv + 0.03]] or R.tolist(), "raw_mismatch"
    # coin visit runs of the low part of the route
    low = R[:, 2] < zv + 0.02
    run = []           # [coin, first_idx, last_idx]
    for i in range(len(R)):
        if not low[i]:
            continue
        dd = np.linalg.norm(Ad - R[i, :2], axis=1)
        k = int(np.argmin(dd))
        if dd[k] < VISIT_R:
            if run and run[-1][0] == k:
                run[-1][2] = i
            else:
                run.append([k, i, i])
    out = []
    if not run:
        for p in R[low]:
            q = _apply(glob, p)
            out.append([q[0], q[1], z])
        return out, label + "_global"
    out.append([float(Ae[run[0][0]][0]), float(Ae[run[0][0]][1]), z])
    for a, b in zip(run[:-1], run[1:]):
        if a[0] == b[0]:
            st = _shift(Ae[a[0]] - Ad[a[0]])
        else:
            st = _sim_from_pairs(Ad[a[0]], Ad[b[0]], Ae[a[0]], Ae[b[0]])
        seg = [_apply(st, R[i]) for i in range(a[2] + 1, b[1])]
        if ellipse and abs(a[0] - b[0]) == 1 and len(seg) >= 3:
            seg = _ellipse_arc(Ae[a[0]], Ae[b[0]], seg)
        for q in seg:
            out.append([q[0], q[1], z])
        out.append([float(Ae[b[0]][0]), float(Ae[b[0]][1]), z])
    last = run[-1]
    if last[2] + 1 < len(R) and len(run) >= 2:
        a, b = run[-2], run[-1]
        st = (_sim_from_pairs(Ad[a[0]], Ad[b[0]], Ae[a[0]], Ae[b[0]]) if a[0] != b[0] else glob)
        for i in range(last[2] + 1, len(R)):
            if low[i]:
                q = _apply(st, R[i])
                out.append([q[0], q[1], z])
    return out, label + "_runs%d" % len(run)


def _ellipse_arc(ca, cb, seg):
    """Semi-ellipse from coin ca to coin cb on the same side and with the same bulge as `seg`.

    Centred between the coins (where the stick stands), it leaves and reaches the coins perpendicular to
    the coin line, so the distance to the stick never drops below half the coin spacing. The video arcs
    leave at ~63 deg and pass ~6.2 cm from the stick ~3.4 cm after the coin, exactly where R6/R9 hit it
    with the low hand (expert exec arcs leave at ~79 deg).
    """
    ca = np.asarray(ca, dtype=float)
    cb = np.asarray(cb, dtype=float)
    L = float(np.linalg.norm(cb - ca))
    if L < 1e-6:
        return seg
    u = (cb - ca) / L
    n = np.array([-u[1], u[0]])
    S = np.asarray(seg, dtype=float)
    off = (S - ca) @ n
    k = int(np.argmax(np.abs(off)))
    bulge = float(abs(off[k]))
    if bulge < 0.3 * L:
        return seg
    side = 1.0 if off[k] > 0 else -1.0
    ax, bx = L / 2.0, max(bulge, 0.525 * L)
    c = (ca + cb) / 2.0
    m = max(8, int(math.ceil(math.pi * (ax + bx) / 2.0 / 0.003)))
    out = []
    for i in range(1, m):
        t = math.pi * i / m
        p = c - ax * math.cos(t) * u + side * bx * math.sin(t) * n
        out.append([float(p[0]), float(p[1])])
    return out


def _coin_stops(route, coins):
    """Route indices where the path passes a coin centre (local minima < 6 mm; start/end within 1 cm)."""
    R = np.asarray(route, dtype=float)
    N = len(R)
    C = np.asarray(coins, dtype=float).reshape(-1, 2) if coins is not None and len(coins) else np.zeros((0, 2))
    out = set()
    for c in C:
        d = np.linalg.norm(R[:, :2] - c, axis=1)
        if d[0] < 0.01:
            out.add(0)
        if d[-1] < 0.01:
            out.add(N - 1)
        for i in range(1, N - 1):
            if d[i] < 0.006 and d[i] <= d[i - 1] and d[i] <= d[i + 1]:
                out.add(i)
    merged = []
    for b in sorted(out):
        if merged and b - merged[-1] < 4:
            continue
        merged.append(b)
    return merged


def _yaw_plan(route, coins):
    """Per-point yaw (hand long axis tangent to the path, mod pi) and segment-start indices.

    Segments break at coin passages and sharp corners; inside a segment the yaw is continuous and
    shifted by k*pi to fit [YAW_LO, YAW_HI], preferring continuity with the previous segment.
    """
    R = np.asarray(route, dtype=float)
    N = len(R)
    if N < 3:
        return [0.0] * N, [0]
    C = np.asarray(coins, dtype=float).reshape(-1, 2) if coins is not None and len(coins) else np.zeros((0, 2))
    at_coin = set(_coin_stops(R, C))
    brk = set([0]) | set(b for b in at_coin if b < N - 1)
    lang = None
    if len(C) >= 2:
        A = _order(C)
        d = A[-1] - A[0]
        lang = math.atan2(d[1], d[0])
    for i in _corners(R):
        brk.add(i)
    brk = sorted(b for b in brk if b < N - 2)
    merged = []
    for b in brk:
        if merged and b - merged[-1] < 4:
            continue
        merged.append(b)
    head = np.zeros(N)
    for i in range(N):
        a, b = max(0, i - 3), min(N - 1, i + 3)
        v = R[b, :2] - R[a, :2]
        head[i] = math.atan2(v[1], v[0]) if np.linalg.norm(v) > 1e-6 else (head[i - 1] if i else 0.0)
    # headings must not mix across a break: recompute one-sided near segment borders
    bounds = merged + [N]
    for si in range(len(merged)):
        s0, s1 = bounds[si], bounds[si + 1]
        for i in range(s0, s1):
            a, b = max(s0, i - 3), min(s1 - 1, i + 3)
            if b > a:
                v = R[b, :2] - R[a, :2]
                if np.linalg.norm(v) > 1e-6:
                    head[i] = math.atan2(v[1], v[0])
    yaw = np.zeros(N)
    prev = 0.0
    for si in range(len(merged)):
        s0, s1 = bounds[si], bounds[si + 1]
        y = head[s0:s1] - math.pi / 2
        u = [y[0]]
        for k in range(1, len(y)):
            d = (y[k] - u[-1] + math.pi / 2) % math.pi - math.pi / 2
            u.append(u[-1] + d)
        u = np.array(u)
        # at coins the hand is turned perpendicular to the coin line (expert: within 0.02 rad),
        # blending to the path tangent over BLEND points, so its long axis never points at a neighbour stick
        if lang is not None:
            n = len(u)
            nb = min(BLEND, max(1, n // 3))
            if s0 in at_coin:
                p0 = u[0] + ((lang - u[0] + math.pi / 2) % math.pi - math.pi / 2)
                for i in range(min(nb, n)):
                    w = i / float(nb)
                    u[i] = p0 * (1 - w) + u[i] * w
            if (s1 in at_coin) or (s1 == N and np.min(np.linalg.norm(C - R[-1, :2], axis=1)) < 0.01 if len(C) else False):
                p1 = u[-1] + ((lang - u[-1] + math.pi / 2) % math.pi - math.pi / 2)
                for i in range(min(nb, n)):
                    w = i / float(nb)
                    u[n - 1 - i] = p1 * (1 - w) + u[n - 1 - i] * w
        best, bkey = None, None
        for k in range(-4, 5):
            w = u + k * math.pi
            viol = max(0.0, YAW_LO - w.min()) + max(0.0, w.max() - YAW_HI)
            key = (round(viol, 3), abs(w[0] - prev))
            if bkey is None or key < bkey:
                best, bkey = w, key
        yaw[s0:s1] = np.clip(best, YAW_LO, YAW_HI)
        prev = float(yaw[s1 - 1])
    if (N - 1) in at_coin:
        merged = merged + [N - 1]       # dwell on the final coin as well
    return yaw.tolist(), merged


def perceive_route(obs):
    """Video route mapped into the current scene, plus the hand-yaw plan when the stick is short.

    Returns {"route": [[x,y,z],...] (4 mm), "yaws": [...], "breaks": [...], "source": label, "n_demo": n}.
    """
    frames = list(obs.frames)
    demo = [f for f in frames if getattr(f, "phase", "") == "demo"]
    if not demo:
        return {"route": [], "yaws": [], "breaks": [], "source": "none", "n_demo": 0}
    raw, src = _video_route(demo)
    if not raw:
        return {"route": [], "yaws": [], "breaks": [], "source": "none", "n_demo": len(demo)}
    R = np.array(raw)
    zlow = float(np.percentile(R[:, 2], 10))
    z = zlow if 0.03 < zlow < 0.12 else ROUTE_Z_DEFAULT
    execf = [f for f in frames if getattr(f, "phase", "") != "demo"]
    cur = execf[-1] if execf else obs.current
    dsc = _detect_scene(demo[0])
    esc = _detect_scene(cur)
    # the stick length may differ between video and execution: keep the stick TIP at the video height
    ld = _tool_offset(demo[0])
    le = _tool_offset(cur)
    dz = 0.0
    if ld is not None and le is not None and abs(le - ld) < 0.15:
        dz = DZ_GAIN * (le - ld)
    short = dz < SHORT_TOOL
    route, how = _map_route(R, dsc, esc, z, z + dz, ellipse=short)
    route = _resample(route)
    how = how + "|dz%.3f" % dz
    if short and len(route) >= 3:
        yaws, breaks = _yaw_plan(route, esc["coins"] if esc else None)
        how = how + "|tangent"
    else:
        y0 = float(np.asarray(cur.tcp, dtype=float).reshape(-1)[5]) if getattr(cur, "tcp", None) is not None else 0.0
        yaws = [y0] * len(route)
        breaks = _coin_stops(route, esc["coins"] if esc else None) or [0]
        how = how + "|fixedyaw"
    info = "%s|%s|dc%d ds%d ec%d es%d" % (src, how,
                                          len(dsc["coins"]) if dsc else -1, len(dsc["sticks"]) if dsc else -1,
                                          len(esc["coins"]) if esc else -1, len(esc["sticks"]) if esc else -1)
    return {"route": route, "yaws": yaws, "breaks": breaks, "source": info, "n_demo": len(demo)}


# ---------------------------------------------------------------- decision
def _parse_last(last):
    if isinstance(last, dict):
        p = last.get("progress")
        return (int(p) if isinstance(p, (int, float)) else None), bool(last.get("finished"))
    if not isinstance(last, str) or '"progress"' not in last:
        return None, False
    i = last.find('"progress"') + len('"progress"')
    rest = last[i:].lstrip(" :")
    num = ""
    for ch in rest:
        if ch.isdigit():
            num += ch
        else:
            break
    fin = ('"finished": true' in last) or ('"finished":true' in last)
    return (int(num) if num else None), fin


MEM_FIELDS = ("route", "yaws", "breaks", "source", "progress", "follow_calls", "done")


def perceive_decide(obs, goal, memory, last):
    """Map the video route into the scene once, follow it from stored progress, then hold.

    Memory: route (positions), yaws (list of numbers), breaks (list of indices), source (label),
    progress (count), follow_calls (count), done (boolean).
    """
    mem = dict(memory)
    for k in MEM_FIELDS:
        mem.setdefault(k, None)
    if mem["route"] is None:
        r = perceive_route(obs)
        mem["route"] = r["route"]
        mem["yaws"] = r["yaws"]
        mem["breaks"] = r["breaks"]
        mem["source"] = r["source"]
        mem["progress"] = 0
        mem["follow_calls"] = 0
        mem["done"] = False
    prog, fin = _parse_last(last)
    if prog is not None:
        mem["progress"] = prog
    if fin:
        mem["done"] = True
    route = mem["route"] or []
    calls = int(mem["follow_calls"] or 0)
    if len(route) >= 2 and not mem["done"] and calls < 4:
        mem["follow_calls"] = calls + 1
        return {"memory": mem, "act": {"tool": "act_follow_route",
                                       "args": {"route": route, "yaws": mem["yaws"] or [],
                                                "breaks": mem["breaks"] or [0],
                                                "start": int(mem["progress"] or 0)}}}
    mem["done"] = True
    return {"memory": mem, "act": {"tool": "act_hold", "args": {"steps": 40}}}


# ---------------------------------------------------------------- control
def _cmd(robot, p, rpy):
    robot.step(float(p[0]), float(p[1]), float(p[2]), float(rpy[0]), float(rpy[1]), float(rpy[2]), -1.0)
    return np.asarray(robot.now().tcp, dtype=float).reshape(-1)


def _corners(R):
    N = len(R)
    out = []
    for i in range(2, N - 2):
        a = R[i, :2] - R[i - 2, :2]
        b = R[i + 2, :2] - R[i, :2]
        na = np.linalg.norm(a)
        nb = np.linalg.norm(b)
        if na < 1e-6 or nb < 1e-6:
            continue
        if float(np.dot(a, b) / (na * nb)) < math.cos(math.radians(CORNER_DEG)):
            out.append(i)
    merged = []
    for i in out:
        if merged and i - merged[-1][-1] <= 3:
            merged[-1].append(i)
        else:
            merged.append([i])
    res = []
    for grp in merged:
        best, bc = grp[0], 2.0
        for i in grp:
            a = R[i, :2] - R[i - 2, :2]
            b = R[i + 2, :2] - R[i, :2]
            c = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
            if c < bc:
                best, bc = i, c
        res.append(best)
    return res


def _yaw_step(robot, ycur, ydes):
    """Rate-limited yaw command toward ydes, refusing to push joint 7 past its limit."""
    d = max(-YAW_RATE, min(YAW_RATE, ydes - ycur))
    q = getattr(robot.now(), "joints", None)
    if q is not None:
        q = np.asarray(q, dtype=float).reshape(-1)
        if q.size >= 7 and ((q[6] < -2.75 and d > 0) or (q[6] > 2.75 and d < 0)):
            d = 0.0
    return ycur + d


def _move_to(robot, tcp, T, yaw_des, rp, steps, limit, tol=0.004, vmax=0.02):
    """Straight move to T (xyz) while turning to yaw_des. Returns (tcp, steps, ok)."""
    while steps < limit:
        dp = T - tcp[:3]
        L = float(np.linalg.norm(dp))
        dy = abs(yaw_des - tcp[5])
        if L < tol and dy < 0.03:
            return tcp, steps, True
        tgt = tcp[:3] + dp * min(1.0, vmax / max(L, 1e-9))
        tcp = _cmd(robot, tgt, [rp[0], rp[1], _yaw_step(robot, tcp[5], yaw_des)])
        steps += 1
    return tcp, steps, False


def _dwell(robot, tcp, P, yaw, rp, steps, limit):
    """Settle on coin point P (2.5 mm, 60 steps max) and hold DWELL steps so the coin registers."""
    tcp, steps, _ = _move_to(robot, tcp, np.asarray(P, dtype=float).copy(), yaw, rp, steps,
                             min(limit, steps + 60), tol=0.0025, vmax=0.01)
    for _ in range(DWELL):
        if steps >= limit:
            break
        tcp = _cmd(robot, P, [rp[0], rp[1], _yaw_step(robot, tcp[5], yaw)])
        steps += 1
    return tcp, steps


def act_follow_route(robot, route, yaws=None, breaks=None, start=0):
    """Track route ([[x,y,z],...]) from index `start` with pure pursuit and TCP feedback.

    yaws: per-point yaw plan (hand tangent to path); breaks: segment-start indices where the hand is
    re-oriented in the air (lift, rotate, lower) if the yaw error exceeds REORIENT_TOL.
    Approach: move at a safe height above the start point while turning, then descend.
    Returns {"progress", "finished", "steps", "final_err", "max_dev", "reorients", "error"}.
    """
    R = np.asarray(route, dtype=float)
    N = len(R)
    Y = np.asarray(yaws, dtype=float) if yaws is not None and len(yaws) == N else None
    tcp = np.asarray(robot.now().tcp, dtype=float).reshape(-1)
    rp = tcp[3:5].copy()
    if Y is None:
        Y = np.full(N, float(tcp[5]))
    B = sorted(int(b) for b in (breaks or [0]))
    seg = np.linalg.norm(np.diff(R[:, :2], axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    j = max(0, min(int(start), N - 1))
    steps = 0
    reor = 0
    err = ""
    LIM = 1440
    # approach
    if tcp[2] > R[j, 2] + 0.02 or np.linalg.norm(tcp[:2] - R[j, :2]) > 0.006:
        safe_z = max(float(R[j, 2]) + 0.10, 0.17)
        if np.linalg.norm(tcp[:2] - R[j, :2]) > 0.02 or abs(Y[j] - tcp[5]) > REORIENT_TOL:
            T = np.array([R[j, 0], R[j, 1], max(safe_z, min(tcp[2], 0.3))])
            try:
                tcp, steps, _ = _move_to(robot, tcp, T, float(Y[j]), rp, steps, 300)
            except Exception as e:
                return {"progress": j, "finished": False, "steps": steps, "final_err": -1,
                        "max_dev": -1, "reorients": reor, "error": str(e)[:200]}
        try:
            tcp, steps, _ = _move_to(robot, tcp, R[j].copy(), float(Y[j]), rp, steps, 600, vmax=0.015)
        except Exception as e:
            return {"progress": j, "finished": False, "steps": steps, "final_err": -1,
                    "max_dev": -1, "reorients": reor, "error": str(e)[:200]}
    if j in B:
        try:
            tcp, steps = _dwell(robot, tcp, R[j], float(Y[j]), rp, steps, LIM)
        except Exception as e:
            return {"progress": j, "finished": False, "steps": steps, "final_err": -1,
                    "max_dev": -1, "reorients": reor, "error": str(e)[:200]}
    corners = [c for c in _corners(R) if c > j] + [N - 1]
    pend = [b for b in B if b > j]
    stall = 0
    yhold = 0
    maxdev = 0.0
    while steps < LIM:
        # segment start reached: re-orient in the air if the planned yaw jumps
        if pend and j >= pend[0] - 1 and np.linalg.norm(tcp[:2] - R[pend[0], :2]) < 0.006:
            b = pend.pop(0)
            j = max(j, b)
            try:
                # register the coin first, keeping the arrival yaw (no rotation at low height)
                tcp, steps = _dwell(robot, tcp, R[b], float(tcp[5]), rp, steps, LIM)
                if abs(Y[b] - tcp[5]) > REORIENT_TOL:
                    # re-orient well above the obstacle tops (R6: a 5 cm lift still hit a stick)
                    reor += 1
                    up = R[b].copy()
                    up[2] += LIFT
                    tcp, steps, _ = _move_to(robot, tcp, up, float(tcp[5]), rp, steps, LIM, tol=0.006, vmax=0.03)
                    tcp, steps, _ = _move_to(robot, tcp, up, float(Y[b]), rp, steps, LIM, tol=0.006, vmax=0.03)
                    tcp, steps, _ = _move_to(robot, tcp, R[b].copy(), float(Y[b]), rp, steps, LIM, vmax=0.02)
                    tcp, steps, _ = _move_to(robot, tcp, R[b].copy(), float(Y[b]), rp, steps,
                                             min(LIM, steps + 30), tol=0.0025, vmax=0.01)
            except Exception as e:
                err = str(e)[:200]
                break
            continue
        while len(corners) > 1 and (j > corners[0] or (j >= corners[0] - 1 and np.linalg.norm(tcp[:2] - R[corners[0], :2]) < CORNER_TOL)):
            corners = corners[1:]
        stop = min(corners[0], pend[0]) if pend else corners[0]
        lo, hi = j, min(N, j + 12, stop + 1)
        dist = np.linalg.norm(R[lo:hi, :2] - tcp[:2], axis=1)
        jn = lo + int(np.argmin(dist))
        maxdev = max(maxdev, float(np.min(dist)))
        stall = stall + 1 if jn == j else 0
        j = jn
        if stall > 6 and j < stop:
            j += 1
            stall = 0
        if j >= N - 1 and np.linalg.norm(tcp[:2] - R[-1, :2]) < 0.003:
            break
        k = j
        while k < stop and s[k] - s[j] < LOOKAHEAD:
            k += 1
        tgt = R[k].copy()
        ky = k if not (pend and k >= pend[0]) else max(j, pend[0] - 1)   # Y at a break belongs to the next segment
        # translation waits for the hand yaw: never let the hand lag the path tangent (R5 collision)
        yerr = abs(float(Y[ky]) - float(tcp[5]))
        scale = min(1.0, max(0.0, 1.0 - (yerr - YAW_SLOW) / 0.25))
        if scale < 0.05 and yhold < 40:
            yhold += 1
            stall = 0
            scale = 0.0
        elif scale >= 0.05:
            yhold = 0
        else:
            scale = 0.3
        lead = MAX_LEAD * scale
        d = tgt - tcp[:3]
        L = np.linalg.norm(d)
        if L > lead:
            tgt = tcp[:3] + d * (lead / max(L, 1e-9))
        try:
            tcp = _cmd(robot, tgt, [rp[0], rp[1], _yaw_step(robot, tcp[5], float(Y[ky]))])
        except Exception as e:
            err = str(e)[:200]
            break
        steps += 1
        if j >= N - 1 and stall > 20:
            break
        if j >= stop and stall > 20:
            if pend and stop == pend[0]:
                pend = pend[1:]
            elif len(corners) > 1:
                corners = corners[1:]
            stall = 0
    fe = float(np.linalg.norm(tcp[:2] - R[-1, :2]))
    return {"progress": int(j), "finished": bool(j >= N - 1 and fe < 0.01 and not err),
            "steps": steps, "final_err": fe, "max_dev": maxdev, "reorients": reor, "error": err}


def act_hold(robot, steps=40):
    """Hold the current pose for `steps` control steps (after the route is done)."""
    tcp = np.asarray(robot.now().tcp, dtype=float).reshape(-1)
    n = 0
    for _ in range(int(steps)):
        _cmd(robot, tcp[:3], tcp[3:6])
        n += 1
    return {"held": n}

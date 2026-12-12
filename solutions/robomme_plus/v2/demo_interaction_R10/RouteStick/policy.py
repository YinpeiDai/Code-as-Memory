"""RouteStick (RoboMME-Plus) policy: re-draw the video's route in the *current* scene.

Evidence (demos 0-2, see task_analysis.md):
  * The scene is a row of 5 flat disks (top z~0.017 m) alternating with 4 tall
    obstacles (top z~0.131 m).  The video moves the stick tip from disk to an
    adjacent disk along a bowed arc (lateral bulge ~0.10 m) passing the obstacle
    between them on one side.
  * In Plus medium/hard episodes the scene is moved/rotated between the video and
    execution, so absolute replay is wrong; the route must be re-expressed as
    (disk index -> disk index, side) and re-built on the disks seen now.
  * The stick length varies.  Normal stick: tip ~= TCP, expert draws with TCP
    z=0.07 and fixed yaw.  Short stick (tip 5-6 cm above TCP): expert lowers the
    TCP so the tip stays at ~0.0787 m and turns yaw with the radial direction
    around the obstacle (hand long axis tangent), lifting 3.5 cm at disks to
    unwind the yaw by 180 deg.
"""

TCP_IN_WRIST_CAM = [0.02, 0.0465, 0.114]
FRONT_TIP_BIAS = [0.0045, -0.003]
LATERAL = 0.10            # arc bulge measured in demos (0.094-0.103 m)
SQUARENESS = 1.0          # 1 = semi-ellipse (expert); <1 boxier
SHORT_LATERAL = 0.10      # short stick arc = expert semi-ellipse; widening to 0.12/sq 1.2 (v4) failed
SHORT_SQ = 1.0            # in hard at the apex (R009), so the expert geometry is kept
Z_NORMAL = 0.07           # TCP height with the normal stick (R010: at 0.122 no visit registered)
TIP_Z_SHORT = 0.0787      # tip height kept by the expert with a short stick
SHORT_MIN = 0.012         # stick shortening above which the short-stick mode is used
LIFT = 0.035              # lift used while unwinding yaw at a disk
HOVER_Z = 0.13            # approach height above the first disk
YAW_CENTER = 0.15         # preferred centre of a 180 deg yaw sweep (rad)
PATH_DS = 0.002
LOOKAHEAD_PTS = 7         # 14 mm pure-pursuit lookahead
MAX_LEAD = 0.016
DISK_BIAS = [0.0, 0.002]  # mean (dwell point - top-face estimate) over 11 demo disks
DWELL = 12                # steps held still on every disk (video dwells ~9 frames; R001 showed
                          # visits are not registered when passing through without stopping)


# ----------------------------------------------------------------- geometry
def _cloud(D, K, E):
    H, W = D.shape
    v, u = np.mgrid[0:H, 0:W]
    z = D.astype(float) / 1000.0
    x = (u - K[0, 2]) * z / K[0, 0]
    y = (v - K[1, 2]) * z / K[1, 1]
    C = np.stack([x, y, z], -1).reshape(-1, 3)
    R = E[:3, :3]
    t = E[:3, 3]
    return ((C - t) @ R).reshape(H, W, 3)


def _clusters(pts, r):
    n = len(pts)
    lab = -np.ones(n, dtype=int)
    c = 0
    for i in range(n):
        if lab[i] >= 0:
            continue
        lab[i] = c
        st = [i]
        while st:
            j = st.pop()
            d = np.abs(pts[:, 0] - pts[j, 0]) + np.abs(pts[:, 1] - pts[j, 1])
            nb = np.nonzero((d < r) & (lab < 0))[0]
            lab[nb] = c
            st.extend(nb.tolist())
        c += 1
    return lab, c


def _order(ds):
    """Sort disks along the row's principal axis (oriented towards +y)."""
    if len(ds) < 2:
        return ds
    c = ds.mean(0)
    U, S, Vt = np.linalg.svd(ds - c)
    ax = Vt[0]
    if abs(ax[1]) >= abs(ax[0]):
        if ax[1] < 0:
            ax = -ax
    elif ax[0] < 0:
        ax = -ax
    key = (ds - c) @ ax
    return ds[np.argsort(key)]


def _scene(frame):
    """Disks (flat, top < 4 cm) and obstacles (tall) from front depth. Returns lists of [x,y]."""
    D = getattr(frame, "front_depth", None)
    K = getattr(frame, "front_K", None)
    E = getattr(frame, "front_extrinsic", None)
    if D is None or K is None or E is None:
        return [], []
    D = np.asarray(D, dtype=float)
    P = _cloud(D, np.asarray(K, dtype=float), np.asarray(E, dtype=float))
    z = P[..., 2]
    m = ((D > 0) & (np.abs(P[..., 1]) < 0.5) & (P[..., 0] > -0.5) & (P[..., 0] < 0.4)
         & (z > 0.005) & (z < 0.2))
    pts = P[m]
    if len(pts) > 20000:
        pts = pts[::2]
    if len(pts) == 0:
        return [], []
    lab, c = _clusters(pts, 0.012)
    ds, ob = [], []
    for k in range(c):
        q = pts[lab == k]
        if len(q) < 8:
            continue
        zt = float(q[:, 2].max())
        if zt < 0.04:
            if len(q) <= 400:
                qt = q[q[:, 2] > zt - 0.003]   # top face only (side faces bias the mean)
                ds.append(qt[:, :2].mean(0) + np.array(DISK_BIAS))
        elif zt < 0.2:
            ob.append(q[:, :2].mean(0))
    ds = _order(np.array(ds)) if ds else np.zeros((0, 2))
    return ds.tolist(), [list(map(float, o)) for o in ob]


# --------------------------------------------------------- video route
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
             & (P[..., 0] > -0.4) & (P[..., 0] < 0.2) & (np.abs(P[..., 1]) < 0.4))
        if m.sum() < 3:
            continue
        zmin = np.percentile(P[..., 2][m], 2)
        sel = m & (P[..., 2] < zmin + 0.012)
        xy = P[sel][:, :2].mean(0) - np.array(FRONT_TIP_BIAS)
        out.append(np.array([xy[0], xy[1], 0.07]))
    return out


def _extent(P):
    if len(P) < 2:
        return 0.0
    A = np.asarray(P, dtype=float)
    return float(np.max(np.linalg.norm(A[:, :2] - A[0, :2], axis=1)))


def _symbolic(P, ds, thr, zmax):
    """Disk visit sequence and per-move side from a demo TCP route.

    Returns list of [i, j, side] with side=+1 when the path bulges to the left of i->j.
    """
    P = np.asarray(P, dtype=float)
    ds = np.asarray(ds, dtype=float)
    visits = []
    for t in range(len(P)):
        if P[t, 2] > zmax:
            continue
        d = np.linalg.norm(ds - P[t, :2], axis=1)
        k = int(np.argmin(d))
        if d[k] < thr and (not visits or visits[-1][0] != k):
            visits.append([k, t])
    moves = []
    for (k1, t1), (k2, t2) in zip(visits[:-1], visits[1:]):
        A, B = ds[k1], ds[k2]
        ax = (B - A) / max(np.linalg.norm(B - A), 1e-9)
        nrm = np.array([-ax[1], ax[0]])
        seg = P[t1:t2 + 1, :2]
        seg = seg[P[t1:t2 + 1, 2] <= zmax]
        if len(seg) == 0:
            continue
        lat = (seg - A) @ nrm
        i = int(np.argmax(np.abs(lat)))
        moves.append([k1, k2, 1 if lat[i] >= 0 else -1, round(float(abs(lat[i])), 4)])
    return visits, moves


def _stick_shortening(frame):
    """Height of the lowest visible stick point above the TCP (m), robot pointing down."""
    D = getattr(frame, "wrist_depth", None)
    K = getattr(frame, "wrist_K", None)
    E = getattr(frame, "wrist_extrinsic", None)
    tcp = getattr(frame, "tcp", None)
    if D is None or K is None or E is None:
        return None
    D = np.asarray(D, dtype=float)
    E = np.asarray(E, dtype=float)
    if tcp is not None:
        tz = float(np.asarray(tcp, dtype=float).reshape(-1)[2])
    else:
        tz = float((E[:3, :3].T @ (np.array(TCP_IN_WRIST_CAM) - E[:3, 3]))[2])
    m = (D > 0) & (D < 250)
    if m.sum() < 30:
        return None
    P = _cloud(D, np.asarray(K, dtype=float), E)[m]
    zlow = float(np.percentile(P[:, 2], 0.5))
    return zlow - tz


def perceive_plan(obs):
    """Build the execution plan from the instruction video and the current scene.

    Returns {"moves": [[ax,ay,bx,by,side],...], "start": [x,y], "z_draw", "short",
    "rotate", "source", "seq", "info"}.
    """
    frames = list(obs.frames)
    demo = [f for f in frames if getattr(f, "phase", "") == "demo"]
    cur = obs.current
    info = []
    ds_now, _ = _scene(cur)
    ds_demo, _ = _scene(demo[0]) if demo else ([], [])
    info.append("disks_now=%d disks_demo=%d" % (len(ds_now), len(ds_demo)))
    if len(ds_demo) < 2:
        ds_demo = ds_now
    if len(ds_now) < 2:
        ds_now = ds_demo
    source, moves_idx, seq = "none", [], []
    for name, fn, thr, zmax in (("tcp", _route_from_tcp, 0.02, 0.10),
                                ("wrist_extrinsic", _route_from_wrist, 0.02, 0.10),
                                ("front_depth", _route_from_front_depth, 0.03, 0.2)):
        if not demo or len(ds_demo) < 2:
            break
        P = fn(demo)
        if len(P) < 5 or _extent(P) < 0.02:
            continue
        visits, mv = _symbolic(P, ds_demo, thr, zmax)
        if mv:
            source, moves_idx, seq = name, mv, [v[0] for v in visits]
            break
    # map demo disk indices to current disks
    A_demo = np.asarray(ds_demo, dtype=float)
    A_now = np.asarray(ds_now, dtype=float)
    if len(A_now) == len(A_demo):
        idx_map = list(range(len(A_demo)))
    else:
        # align centroids, then nearest neighbour
        sh = A_now.mean(0) - A_demo.mean(0)
        idx_map = [int(np.argmin(np.linalg.norm(A_now - (p + sh), axis=1))) for p in A_demo]
        info.append("count mismatch, nearest mapping")
    moves = []
    for k1, k2, side, lat in moves_idx:
        a = A_now[idx_map[k1]]
        b = A_now[idx_map[k2]]
        moves.append([float(a[0]), float(a[1]), float(b[0]), float(b[1]), float(side)])
    start = [moves[0][0], moves[0][1]] if moves else None
    s = _stick_shortening(cur)
    short = float(s) if s is not None else 0.0
    if short > SHORT_MIN:
        z_draw = max(0.008, TIP_Z_SHORT - short)
        rotate = True
    else:
        z_draw = Z_NORMAL
        rotate = False
    info.append("short=%.4f" % short)
    return {"moves": moves, "start": start, "z_draw": z_draw, "short": short,
            "rotate": rotate, "source": source, "seq": seq, "info": "; ".join(info)}


# ------------------------------------------------------------- planning
def _arc(ax, ay, bx, by, side, lateral=LATERAL, sq=SQUARENESS):
    """Super-elliptic arc A->B (semi-axes |AB|/2 and `lateral`, exponent 2/sq) and yaw along it.

    sq=1 is the expert's semi-ellipse.  The expert's short-stick yaw equals the path heading
    + 90 deg (finger axis tangent to the path; mean error 0.4/1.9 deg in demos 1/2,
    scratch/yawfit.py); yaw is defined modulo pi and the branch is chosen so the 180 deg sweep
    is centred near YAW_CENTER.
    """
    A = np.array([ax, ay], dtype=float)
    B = np.array([bx, by], dtype=float)
    L = float(np.linalg.norm(B - A))
    ax_ = (B - A) / max(L, 1e-9)
    nrm = np.array([-ax_[1], ax_[0]])
    M = (A + B) / 2.0
    t = np.linspace(math.pi, 0.0, 600)
    c = np.cos(t)
    u = np.sign(c) * np.power(np.abs(c), sq) * (L / 2.0)
    lat = side * lateral * np.power(np.sin(t), sq)
    P = M[None, :] + u[:, None] * ax_[None, :] + lat[:, None] * nrm[None, :]
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    cs = np.concatenate([[0.0], np.cumsum(seg)])
    m = max(3, int(math.ceil(cs[-1] / PATH_DS)) + 1)
    q = np.linspace(0.0, cs[-1], m)
    R = np.stack([np.interp(q, cs, P[:, 0]), np.interp(q, cs, P[:, 1])], 1)
    # heading: central differences of the dense curve, interpolated by arc length
    dP = np.gradient(P, axis=0)
    hd = np.unwrap(np.arctan2(dP[:, 1], dP[:, 0]))
    head = np.interp(q, cs, hd)
    th = head + math.pi / 2.0
    best, bk = None, 0
    for k in range(-3, 4):
        y = th + k * math.pi
        cc = 0.5 * (y.min() + y.max())
        sc = abs(cc - YAW_CENTER)
        if best is None or sc < best:
            best, bk = sc, k
    yaw = th + bk * math.pi
    return R, yaw


def _start_yaw(ax, ay, bx, by, side):
    R, yaw = _arc(ax, ay, bx, by, side)
    return float(yaw[0])


# ------------------------------------------------------------- control
def _tcp(robot):
    return np.asarray(robot.now().tcp, dtype=float).reshape(-1)


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _cmd(robot, x, y, z, yaw):
    robot.step(float(x), float(y), float(z), math.pi, 0.0, float(_wrap(yaw)), -1.0)
    return _tcp(robot)


def _goto(robot, tgt_xyz, yaw, tol=0.004, max_steps=200, lead=MAX_LEAD, yaw_rate=0.2):
    """Move gradually to tgt_xyz while turning to yaw. Returns (tcp, steps)."""
    tcp = _tcp(robot)
    tgt = np.asarray(tgt_xyz, dtype=float)
    n = 0
    while n < max_steps:
        d = tgt - tcp[:3]
        dy = _wrap(yaw - tcp[5])
        if np.linalg.norm(d) < tol and abs(dy) < 0.04:
            break
        L = np.linalg.norm(d)
        p = tcp[:3] + d * min(1.0, lead / max(L, 1e-9))
        cy = tcp[5] + max(-yaw_rate, min(yaw_rate, dy))
        tcp = _cmd(robot, p[0], p[1], p[2], cy)
        n += 1
    return tcp, n


def _dwell(robot, x, y, z, yaw, n):
    tcp = _tcp(robot)
    for _ in range(int(n)):
        tcp = _cmd(robot, x, y, z, yaw)
    return tcp, int(n)


def act_approach(robot, x, y, z_draw, yaw=0.0, rotate=False):
    """Move from the start pose to above disk (x,y), turn to `yaw` if rotate, then lower to z_draw.

    Returns {"steps", "err_xy", "z", "yaw"}.
    """
    tcp = _tcp(robot)
    tyaw = float(yaw) if rotate else float(tcp[5])
    hz = max(HOVER_Z, float(z_draw) + 0.06)
    steps = 0
    tcp, n = _goto(robot, [x, y, hz], float(tcp[5]), tol=0.006, max_steps=300, lead=0.03)
    steps += n
    if rotate:
        tcp, n = _goto(robot, [x, y, hz], tyaw, tol=0.006, max_steps=200, lead=0.01)
        steps += n
    tcp, n = _goto(robot, [x, y, float(z_draw)], tyaw, tol=0.002, max_steps=250, lead=0.012)
    steps += n
    tcp, n = _dwell(robot, x, y, float(z_draw), tyaw, DWELL)
    steps += n
    return {"steps": steps, "err_xy": float(np.linalg.norm(tcp[:2] - np.array([x, y]))),
            "z": float(tcp[2]), "yaw": float(tcp[5])}


def act_move(robot, ax, ay, bx, by, side, z_draw, rotate=False, lateral=LATERAL, sq=SQUARENESS):
    """Draw one arc from disk (ax,ay) to disk (bx,by) bulging to `side` (+1 left of A->B).

    With rotate=True the yaw follows the radial direction around the midpoint (expert
    short-stick behaviour); if the needed start yaw differs from the current one the
    stick is lifted by LIFT, turned, and lowered first.  Resumes from the closest path
    point when called again.  Returns {"reached", "err_xy", "steps", "unwound", "max_dev"}.
    """
    R, yaw = _arc(ax, ay, bx, by, side, float(lateral), float(sq))
    N = len(R)
    tcp = _tcp(robot)
    z = float(z_draw)
    steps = 0
    unwound = False
    d0 = np.linalg.norm(R - tcp[:2], axis=1)
    j = int(np.argmin(d0[: max(1, N - 3)]))
    if not rotate:
        yaw = np.full(N, float(tcp[5]))
    if d0[j] > 0.02:
        tcp, n = _goto(robot, [tcp[0], tcp[1], z + LIFT], tcp[5], tol=0.004, max_steps=80)
        steps += n
        tcp, n = _goto(robot, [R[j, 0], R[j, 1], z + LIFT], yaw[j], tol=0.004, max_steps=250)
        steps += n
        tcp, n = _goto(robot, [R[j, 0], R[j, 1], z], yaw[j], tol=0.003, max_steps=120)
        steps += n
    if rotate and abs(_wrap(yaw[j] - tcp[5])) > 0.35:
        unwound = True
        p = tcp[:2].copy()
        tcp, n = _goto(robot, [p[0], p[1], z + LIFT], tcp[5], tol=0.004, max_steps=80, lead=0.01)
        steps += n
        # turn without wrapping through +-pi: step along the straight difference
        for _ in range(200):
            dy = yaw[j] - tcp[5]
            if abs(dy) < 0.04:
                break
            cy = tcp[5] + max(-0.2, min(0.2, dy))
            tcp = _cmd(robot, p[0], p[1], z + LIFT, cy)
            steps += 1
        tcp, n = _goto(robot, [R[j, 0], R[j, 1], z], yaw[j], tol=0.003, max_steps=80, lead=0.01)
        steps += n
    max_dev = 0.0
    stall = 0
    while steps < 1300:
        hi = min(N, j + 30)
        dist = np.linalg.norm(R[j:hi] - tcp[:2], axis=1)
        jn = j + int(np.argmin(dist))
        max_dev = max(max_dev, float(dist.min()))
        stall = stall + 1 if jn <= j else 0
        j = jn
        if stall > 8 and j < N - 1:
            j += 1
            stall = 0
        eB = float(np.linalg.norm(tcp[:2] - R[-1]))
        if j >= N - 3 and eB < 0.004:
            break
        k = min(N - 1, j + LOOKAHEAD_PTS)
        tgt = np.array([R[k, 0], R[k, 1], z])
        d = tgt - tcp[:3]
        L = np.linalg.norm(d)
        if L > MAX_LEAD:
            tgt = tcp[:3] + d * (MAX_LEAD / L)
        cy = yaw[k]
        dy = cy - tcp[5]
        if abs(dy) > 0.3:
            cy = tcp[5] + 0.3 * (1 if dy > 0 else -1)
        tcp = _cmd(robot, tgt[0], tgt[1], tgt[2], cy)
        steps += 1
        if j >= N - 3 and stall > 25:
            break
    tcp, n = _goto(robot, [R[-1, 0], R[-1, 1], z], yaw[-1], tol=0.002, max_steps=40, lead=0.008)
    steps += n
    tcp, n = _dwell(robot, R[-1, 0], R[-1, 1], z, yaw[-1], DWELL)
    steps += n
    eB = float(np.linalg.norm(tcp[:2] - R[-1]))
    return {"reached": bool(eB < 0.01), "err_xy": eB, "steps": steps, "unwound": unwound,
            "max_dev": max_dev, "yaw": float(tcp[5]), "z": float(tcp[2])}


def act_hold(robot, steps=20):
    """Hold the current pose for `steps` control steps."""
    tcp = _tcp(robot)
    n = 0
    for _ in range(int(steps)):
        _cmd(robot, tcp[0], tcp[1], tcp[2], tcp[5])
        n += 1
    return {"held": n}


# ------------------------------------------------------------- decision
FIELDS = ("moves", "start", "z_draw", "rotate", "short", "source", "seq", "info",
          "stage", "move_idx", "retries", "calls")


def perceive_decide(obs, goal, memory, last):
    """Plan once from the video + current scene, then approach, draw each move, then hold.

    Progress is verified from the observed TCP (within 1.5 cm of the move's end disk).
    """
    mem = {k: memory.get(k) for k in FIELDS}
    if mem["stage"] is None:
        p = perceive_plan(obs)
        mem.update({"moves": p["moves"], "start": p["start"], "z_draw": p["z_draw"],
                    "rotate": p["rotate"], "short": p["short"], "source": p["source"],
                    "seq": [str(s) for s in p["seq"]], "info": p["info"],
                    "stage": "approach" if p["moves"] else "done",
                    "move_idx": 0, "retries": 0, "calls": 0})
    mem["calls"] = int(mem["calls"] or 0) + 1
    moves = mem["moves"] or []
    z = float(mem["z_draw"])
    rot = bool(mem["rotate"])
    tcp = np.asarray(obs.current.tcp, dtype=float).reshape(-1)
    if mem["stage"] == "approach":
        if mem["retries"] and np.linalg.norm(tcp[:2] - np.array(mem["start"])) < 0.015 and tcp[2] < z + 0.01:
            mem["stage"], mem["retries"] = "moves", 0
        elif int(mem["retries"] or 0) >= 2:
            mem["stage"], mem["retries"] = "moves", 0
        else:
            mem["retries"] = int(mem["retries"] or 0) + 1
            m0 = moves[0]
            y0 = _start_yaw(m0[0], m0[1], m0[2], m0[3], m0[4]) if rot else 0.0
            return {"memory": mem, "act": {"tool": "act_approach", "args": {
                "x": m0[0], "y": m0[1], "z_draw": z, "yaw": y0, "rotate": rot}}}
    if mem["stage"] == "moves":
        i = int(mem["move_idx"] or 0)
        if mem["calls"] > 2 and i < len(moves):
            # did the previous move call end at its target disk?
            m = moves[i]
            if int(mem["retries"] or 0) > 0 and np.linalg.norm(tcp[:2] - np.array(m[2:4])) < 0.015:
                i += 1
                mem["retries"] = 0
            elif int(mem["retries"] or 0) >= 3:
                i += 1
                mem["retries"] = 0
        mem["move_idx"] = i
        if i < len(moves):
            m = moves[i]
            mem["retries"] = int(mem["retries"] or 0) + 1
            return {"memory": mem, "act": {"tool": "act_move", "args": {
                "ax": m[0], "ay": m[1], "bx": m[2], "by": m[3], "side": m[4],
                "z_draw": z, "rotate": rot,
                "lateral": SHORT_LATERAL if rot else LATERAL,
                "sq": SHORT_SQ if rot else SQUARENESS}}}
        mem["stage"] = "done"
    return {"memory": mem, "act": {"tool": "act_hold", "args": {"steps": 20}}}

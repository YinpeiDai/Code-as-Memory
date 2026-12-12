"""RouteStick (RoboMME-Plus) policy: reproduce the video's drawn route in the CURRENT layout.

Evidence (assigned demos 0,1,2; see task_analysis.md):
  * The scene is a line of N flat target discs (5 in all demos) alternating with N-1 tall
    obstacle sticks.  The video robot moves the stick tip (= measured TCP, verified in the
    wrist camera and by the white trail it draws on the table) from disc to adjacent disc,
    passing either side of the stick in between, at constant z ~0.07 with fixed orientation.
  * easy (demo 0): the execution layout equals the video layout.  medium/hard (demos 1,2):
    the disc/stick line is shifted, rotated and re-spaced between video and execution, so the
    raw video TCP route is wrong.  The expert visits the SAME disc sequence on the SAME sides.
  * Mapping every video segment disc_a->disc_b with the 2-D similarity that sends the video
    discs (a,b) to the current discs (a,b) reproduces the expert's execution route to within
    ~1-1.5 cm (mean 4-10 mm) on demos 1,2 and 0.2 mm on demo 0.

Policy: extract the video TCP route (tcp -> wrist extrinsic -> front-depth fallbacks), detect
the discs from front depth in the first video frame and in the current frame, order them along
the line, map the route segment-by-segment, then track it with pure pursuit and TCP feedback.
"""

TCP_IN_WRIST_CAM = [0.02, 0.0465, 0.114]   # constant in all demo frames
FRONT_TIP_BIAS = [0.0045, -0.003]          # depth-tracker fallback bias (regular RoboMME)
WORK_X = [-0.40, 0.20]
WORK_Y = 0.40
MIN_EXTENT = 0.02
SPACING = 0.004
LOOKAHEAD = 0.009
CORNER_DEG = 40.0
CORNER_TOL = 0.003
MAX_LEAD = 0.015
DISC_TOP_Z = [0.010, 0.024]     # disc tops measured at z~0.016-0.017
TALL_Z = [0.03, 0.20]           # obstacle sticks reach z~0.13
DISC_CLEAR = 0.03               # disc centre must be this far (xy) from any tall point
DISC_PLANE_Z = 0.016            # for the RGB-only fallback (ray / plane intersection)
VISIT_R = 0.022                 # route point within this of a disc = visiting it
APPROACH_LIFT = 0.04            # approach above the first route point, then descend
MAX_FOLLOW_CALLS = 5
STEPS_PER_CALL = 1400


def _as_xyz(v):
    a = np.asarray(v, dtype=float).reshape(-1)
    return a[:3]


def _extent(P):
    if len(P) < 2:
        return 0.0
    P = np.asarray(P, dtype=float)
    return float(np.max(np.linalg.norm(P[:, :2] - P[0, :2], axis=1)))


# ----------------------------------------------------------------------------- video route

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
        if E.ndim != 2 or E.shape[0] < 3 or E.shape[1] < 4 or not np.all(np.isfinite(E)):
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
        out.append(np.array([xy[0], xy[1], 0.07]))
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
            if not (np.all(Z[:, 2] > 0.0) and np.all(Z[:, 2] < 0.6)):
                continue
            return P, name
    return [], "none"


# ----------------------------------------------------------------------------- disc detection

def _components(mask):
    """8-connected components of a boolean image -> list of (rows, cols) index arrays."""
    H, W = mask.shape
    rs, cs = np.nonzero(mask)
    todo = set(zip(rs.tolist(), cs.tolist()))
    comps = []
    while todo:
        seed = todo.pop()
        stack = [seed]
        comp = [seed]
        while stack:
            r, c = stack.pop()
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    q = (r + dr, c + dc)
                    if q in todo:
                        todo.discard(q)
                        stack.append(q)
                        comp.append(q)
        a = np.array(comp)
        comps.append((a[:, 0], a[:, 1]))
    return comps


def _discs_depth(frame):
    D = getattr(frame, "front_depth", None)
    K = getattr(frame, "front_K", None)
    E = getattr(frame, "front_extrinsic", None)
    if D is None or K is None or E is None:
        return None
    D = np.asarray(D, dtype=float)
    K = np.asarray(K, dtype=float)
    E = np.asarray(E, dtype=float)
    if D.ndim != 2 or K.shape != (3, 3) or E.shape[0] < 3 or E.shape[1] < 4:
        return None
    P = _cloud(D, K, E)
    z = P[..., 2]
    ok = (D > 0) & (P[..., 0] > -0.45) & (P[..., 0] < 0.45) & (np.abs(P[..., 1]) < 0.6)
    tall = P[ok & (z > TALL_Z[0]) & (z < TALL_Z[1])][:, :2]
    low = ok & (z > DISC_TOP_Z[0]) & (z < DISC_TOP_Z[1])
    if low.sum() > 6000:
        return None
    out = []
    for rr, cc in _components(low):
        if len(rr) < 4:
            continue
        Q = P[rr, cc]
        c = Q[:, :2].mean(0)
        if float(np.ptp(Q[:, 0])) > 0.06 or float(np.ptp(Q[:, 1])) > 0.06:
            continue
        if len(tall) and float(np.min(np.linalg.norm(tall - c, axis=1))) < DISC_CLEAR:
            continue
        out.append([float(c[0]), float(c[1])])
    return out


def _discs_rgb(frame):
    """Fallback without depth: whitish blobs intersected with the disc-top plane."""
    rgb = getattr(frame, "front_rgb", None)
    K = getattr(frame, "front_K", None)
    E = getattr(frame, "front_extrinsic", None)
    if rgb is None or K is None or E is None:
        return []
    rgb = np.asarray(rgb, dtype=float)
    K = np.asarray(K, dtype=float)
    E = np.asarray(E, dtype=float)
    if rgb.ndim != 3:
        return []
    mx = rgb.max(-1)
    mn = rgb.min(-1)
    m = (mn > 140) & (mx - mn < 40)
    R = E[:3, :3]
    t = E[:3, 3]
    cam = -R.T @ t
    out = []
    for rr, cc in _components(m):
        if len(rr) < 3 or len(rr) > 400:
            continue
        u = float(cc.mean())
        v = float(rr.mean())
        d = R.T @ np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0])
        if abs(d[2]) < 1e-6:
            continue
        s = (DISC_PLANE_Z - cam[2]) / d[2]
        if s <= 0:
            continue
        p = cam + s * d
        if -0.45 < p[0] < 0.45 and abs(p[1]) < 0.6:
            out.append([float(p[0]), float(p[1])])
    return out


def _clean_line(d):
    """Drop detections far (> 2 cm) from the line through the others (needs >= 4 points)."""
    A = [list(p) for p in d]
    while len(A) >= 4:
        X = np.asarray(A, dtype=float)
        c = X.mean(0)
        _, _, Vt = np.linalg.svd(X - c)
        res = np.abs((X - c) @ np.array([-Vt[0][1], Vt[0][0]]))
        k = int(np.argmax(res))
        if res[k] <= 0.02:
            break
        A.pop(k)
    return A


def _detect_discs(frame):
    d = _discs_depth(frame)
    if d is None or len(d) < 2:
        d = _discs_rgb(frame)
    return _clean_line(d)


def _order(d, ref=None):
    """Sort discs along their principal axis; orient the axis like `ref` (or +y)."""
    A = np.asarray(d, dtype=float)
    if len(A) < 2:
        return A, np.array([0.0, 1.0])
    c = A.mean(0)
    _, _, Vt = np.linalg.svd(A - c)
    ax = Vt[0]
    r = np.array([0.0, 1.0]) if ref is None else np.asarray(ref, dtype=float)
    if float(np.dot(ax, r)) < 0:
        ax = -ax
    return A[np.argsort((A - c) @ ax)], ax


def _line_ok(A):
    """Discs should form a roughly straight line with similar gaps."""
    if len(A) < 2:
        return False
    if len(A) == 2:
        return float(np.linalg.norm(A[1] - A[0])) > 0.05
    g = np.linalg.norm(np.diff(A, axis=0), axis=1)
    if g.min() < 0.05 or g.max() > 2.0 * g.min() + 1e-9:
        return False
    c = A.mean(0)
    _, s, _ = np.linalg.svd(A - c)
    return bool(s[1] < 0.25 * s[0])


# ----------------------------------------------------------------------------- route mapping

def _visits(P, discs):
    """[[disc, first, last], ...] for route points at drawing height within VISIT_R of a disc."""
    P = np.asarray(P, dtype=float)
    zdraw = float(np.min(P[:, 2]))
    ev = []
    for i, p in enumerate(P):
        if p[2] > zdraw + 0.01:
            continue
        d = np.linalg.norm(discs - p[:2], axis=1)
        k = int(np.argmin(d))
        if d[k] < VISIT_R:
            if not ev or ev[-1][0] != k:
                ev.append([k, i, i])
            else:
                ev[-1][2] = i
    return ev


def _lin(a, b, a2, b2):
    """2x2 rotation*scale sending vector b-a to b2-a2 (identity if degenerate)."""
    u = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    v = np.asarray(b2, dtype=float) - np.asarray(a2, dtype=float)
    L = float(np.linalg.norm(u))
    L2 = float(np.linalg.norm(v))
    if L < 1e-6 or L2 < 1e-6:
        return np.eye(2)
    ang = math.atan2(v[1], v[0]) - math.atan2(u[1], u[0])
    c = math.cos(ang) * L2 / L
    s_ = math.sin(ang) * L2 / L
    return np.array([[c, -s_], [s_, c]])


def _sim(a, b, a2, b2, Q):
    """Similarity sending a->a2, b->b2 applied to Q (Mx2)."""
    M = _lin(a, b, a2, b2)
    return a2 + (np.asarray(Q, dtype=float) - a) @ M.T


def _map_route(P, dv, dx):
    """Map the video route P (Nx3) from video discs dv to current discs dx (ordered, same N).

    Segments between consecutive disc visits use the similarity of their two discs; points
    dwelling at a disc are mapped about that disc with the local similarity of the line.
    Returns (points from the first visit on, visit labels) or (None, []) if no disc is visited.
    """
    P = np.asarray(P, dtype=float)
    dv = np.asarray(dv, dtype=float)
    dx = np.asarray(dx, dtype=float)
    ev = _visits(P, dv)
    if not ev:
        return None, []
    ax = dv[-1] - dv[0]
    ax = ax / max(float(np.linalg.norm(ax)), 1e-9)
    nrm = np.array([-ax[1], ax[0]])
    n = len(dv)
    out = []
    labels = []
    for j, (k, i0, i1) in enumerate(ev):
        if j + 1 < len(ev):
            kn = ev[j + 1][0]
        elif j > 0:
            kn = ev[j - 1][0]
        else:
            kn = k + 1 if k + 1 < n else k - 1
        M = _lin(dv[k], dv[kn], dx[k], dx[kn]) if 0 <= kn < n and kn != k else np.eye(2)
        seg = P[i0:i1 + 1].copy()
        seg[:, :2] = dx[k] + (seg[:, :2] - dv[k]) @ M.T
        out.append(seg)
        lab = "d%d" % k
        if j + 1 < len(ev):
            k2, j0 = ev[j + 1][0], ev[j + 1][1]
            if j0 > i1 + 1:
                seg = P[i1 + 1:j0].copy()
                off = float(np.mean((seg[:, :2] - dv[k]) @ nrm))
                seg[:, :2] = _sim(dv[k], dv[k2], dx[k], dx[k2], seg[:, :2])
                out.append(seg)
                lab += "+" if off > 0 else "-"
        labels.append(lab)
    tail = P[ev[-1][2] + 1:].copy()
    if len(tail):
        k = ev[-1][0]
        tail[:, :2] = dx[k] + (tail[:, :2] - dv[k]) @ M.T
        out.append(tail)
    return np.concatenate(out, 0), labels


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
    out = np.stack([np.interp(q, s, A[:, k]) for k in range(3)], 1)
    return out.tolist()


def perceive_route(obs):
    """Extract the video route and re-target it to the current disc layout.

    Returns {"route": [[x,y,z],...] (4 mm spacing), "source": label, "video_discs": [[x,y]..],
    "scene_discs": [[x,y]..], "visits": ["d1+", ...], "n_demo": count}.
    """
    frames = list(obs.frames)
    demo = [f for f in frames if getattr(f, "phase", "") == "demo"]
    res = {"route": [], "source": "none", "video_discs": [], "scene_discs": [], "visits": [],
           "n_demo": len(demo)}
    if not demo:
        return res
    P, src = _video_route(demo)
    if not P:
        return res
    P = np.array(P, dtype=float)
    live = [f for f in frames if getattr(f, "phase", "") != "demo"]
    cur = live[-1] if live else obs.current
    dx = _detect_discs(cur)
    # video layout: first video frame (robot parked); if its disc count differs from the
    # current one (e.g. occlusion), try a few later video frames
    n = len(demo)
    dv = []
    for idx in (0, 1, n // 4, n // 2, (3 * n) // 4, n - 1):
        d = _detect_discs(demo[max(0, min(idx, n - 1))])
        if len(d) >= 2 and len(dv) < 2:
            dv = d
        if len(d) >= 2 and len(d) == len(dx) and _line_ok(_order(d)[0]):
            dv = d
            break
    res["video_discs"] = [list(map(float, p)) for p in dv]
    res["scene_discs"] = [list(map(float, p)) for p in dx]
    mapped = None
    if len(dv) >= 2 and len(dv) == len(dx):
        Av, axv = _order(dv)
        Ax, _ = _order(dx, axv)
        if _line_ok(Av) and _line_ok(Ax):
            res["video_discs"] = Av.tolist()
            res["scene_discs"] = Ax.tolist()
            mapped, labels = _map_route(P, Av, Ax)
            res["visits"] = labels
    if mapped is not None and len(mapped) >= 2 and _extent(mapped) >= MIN_EXTENT:
        res["route"] = _resample(mapped)
        res["source"] = src + "+discmap"
    else:
        res["route"] = _resample(P)
        res["source"] = src + "+raw"
    return res


# ----------------------------------------------------------------------------- decision

def _parse_last(last):
    """(progress, finished) from the previous act_follow_route outcome text/dict."""
    if isinstance(last, dict):
        p = last.get("progress")
        return (int(p) if isinstance(p, (int, float)) else None), bool(last.get("finished"))
    if not isinstance(last, str) or not last.startswith("act_follow_route") or '"progress"' not in last:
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


MEMORY_FIELDS = ("route", "source", "video_discs", "scene_discs", "visits", "progress",
                 "follow_calls", "done")


def perceive_decide(obs, goal, memory, last):
    """Build the re-targeted route once, follow it from stored progress, then hold.

    Memory: route (positions), source (label), video_discs/scene_discs (positions),
    visits (list), progress (count), follow_calls (count), done (boolean).
    """
    mem = {}
    for k in MEMORY_FIELDS:
        mem[k] = memory.get(k) if isinstance(memory, dict) else None
    if mem["route"] is None:
        r = perceive_route(obs)
        mem["route"] = r["route"]
        mem["source"] = r["source"]
        mem["video_discs"] = r["video_discs"]
        mem["scene_discs"] = r["scene_discs"]
        mem["visits"] = r["visits"]
        mem["progress"] = 0
        mem["follow_calls"] = 0
        mem["done"] = False
    for k, v in (("progress", 0), ("follow_calls", 0), ("done", False),
                 ("source", "none"), ("video_discs", []), ("scene_discs", []), ("visits", [])):
        if mem[k] is None:
            mem[k] = v
    prog, fin = _parse_last(last)
    if prog is not None:
        mem["progress"] = prog
    if fin:
        mem["done"] = True
    route = mem["route"] or []
    calls = int(mem["follow_calls"])
    if len(route) >= 2 and not mem["done"] and calls < MAX_FOLLOW_CALLS:
        mem["follow_calls"] = calls + 1
        start = max(0, min(int(mem["progress"]), len(route) - 1))
        return {"memory": mem, "act": {"tool": "act_follow_route",
                                       "args": {"route": route, "start": start}}}
    mem["done"] = True
    return {"memory": mem, "act": {"tool": "act_hold", "args": {"steps": 40}}}


# ----------------------------------------------------------------------------- control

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


def _goto(robot, tcp, goal, rpy, tol, budget):
    """Straight-line move with at most MAX_LEAD lead; returns (tcp, steps)."""
    n = 0
    goal = np.asarray(goal, dtype=float)
    while n < budget and np.linalg.norm(tcp[:3] - goal) > tol:
        d = goal - tcp[:3]
        L = np.linalg.norm(d)
        _ = _cmd(robot, tcp[:3] + d * min(1.0, MAX_LEAD / max(L, 1e-9)), rpy)
        tcp = np.asarray(robot.now().tcp, dtype=float).reshape(-1)
        n += 1
    return tcp, n


def act_follow_route(robot, route, start=0):
    """Track route ([[x,y,z],...]) from index `start` with pure pursuit and TCP feedback.

    Keeps the initial orientation. From high above, first moves to APPROACH_LIFT above the
    start point, then descends. Returns {"progress", "finished", "steps", "final_err", "error"}.
    """
    R = np.asarray(route, dtype=float)
    N = len(R)
    tcp = np.asarray(robot.now().tcp, dtype=float).reshape(-1)
    rpy = tcp[3:6].copy()
    seg = np.linalg.norm(np.diff(R[:, :2], axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    j = max(0, min(int(start), N - 1))
    steps = 0
    err = ""
    try:
        if tcp[2] > R[j, 2] + APPROACH_LIFT:
            above = R[j].copy()
            above[2] = R[j, 2] + APPROACH_LIFT
            tcp, n = _goto(robot, tcp, above, rpy, 0.006, 400)
            steps += n
        tcp, n = _goto(robot, tcp, R[j], rpy, 0.004, 300)
        steps += n
    except Exception as e:
        return {"progress": j, "finished": False, "steps": steps, "final_err": -1, "error": str(e)[:200]}
    corners = [c for c in _corners(R) if c > j] + [N - 1]
    stall = 0
    while steps < STEPS_PER_CALL:
        while len(corners) > 1 and (j > corners[0] or (j >= corners[0] - 1 and np.linalg.norm(tcp[:2] - R[corners[0], :2]) < CORNER_TOL)):
            corners = corners[1:]
        lo, hi = j, min(N, j + 12, corners[0] + 1)
        dist = np.linalg.norm(R[lo:hi, :2] - tcp[:2], axis=1)
        jn = lo + int(np.argmin(dist))
        stall = stall + 1 if jn == j else 0
        j = jn
        if stall > 6 and j < corners[0]:
            j += 1
            stall = 0
        if j >= N - 1 and np.linalg.norm(tcp[:2] - R[-1, :2]) < 0.003:
            break
        k = j
        while k < corners[0] and s[k] - s[j] < LOOKAHEAD:
            k += 1
        tgt = R[k].copy()
        d = tgt - tcp[:3]
        L = np.linalg.norm(d)
        if L > MAX_LEAD:
            tgt = tcp[:3] + d * (MAX_LEAD / L)
        try:
            tcp = _cmd(robot, tgt, rpy)
        except Exception as e:
            err = str(e)[:200]
            break
        steps += 1
        if j >= N - 1 and stall > 20:
            break
        if j >= corners[0] and len(corners) > 1 and stall > 20:
            corners = corners[1:]
            stall = 0
    fe = float(np.linalg.norm(tcp[:2] - R[-1, :2]))
    return {"progress": int(j), "finished": bool(j >= N - 1 and fe < 0.01 and not err),
            "steps": steps, "final_err": fe, "error": err}


def act_hold(robot, steps=40):
    """Hold the current pose for `steps` control steps (after the route is done)."""
    tcp = np.asarray(robot.now().tcp, dtype=float).reshape(-1)
    n = 0
    for _ in range(int(steps)):
        _cmd(robot, tcp[:3], tcp[3:6])
        n += 1
    return {"held": n}

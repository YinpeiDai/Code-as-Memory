"""RouteStick (RoboMME-Plus) policy: reproduce the video's route *relative to the scene*.

Scene (all assigned demos): a row of 5 flat discs (top z~0.016 m, diameter ~0.04 m)
alternating with 4 tall sticks (top z~0.131 m).  The task video moves the stick tool
from disc to adjacent disc along a half-circle on one side of the stick in between.
In RoboMME-Plus the whole row may be translated/rotated between the video and the
execution (demo 1: ~5 cm shift, demo 2: shift + rotation), so replaying the video TCP
path is wrong.  The policy therefore:
  1. extracts the video TCP route (tcp > wrist extrinsic > front-depth tracker),
  2. detects the discs in the video scene (front depth + calibration),
  3. converts the route into symbolic moves (from disc, to disc, side of the line),
  4. detects the discs again in the current execution scene,
  5. plans half-circles (centre = midpoint of the two discs, radius = half the gap)
     on the same side, at a constant tool height, and tracks them with feedback.
"""

ROUTE_Z = 0.025          # tool height on the route (experts used 0.016 / 0.0255 / 0.07)
HOVER_Z = 0.17           # safe height above stick tops (0.131) for approaches
WORK_X = [-0.45, 0.30]   # table work volume (world metres)
WORK_Y = 0.45
DISC_ZMAX = 0.04         # a flat cluster: max height below this is a disc
STICK_ZMIN = 0.07        # a tall cluster: a stick
ROW_TOL = 0.035          # discs farther than this from the fitted row line are dropped
VISIT_TOL = 0.028        # video TCP within this of a disc centre = visit
SPACING = 0.004          # planned route spacing
LOOKAHEAD = 0.012        # pure-pursuit lookahead (m)
MAX_LEAD = 0.016         # commanded target at most this far from measured tcp
NODE_TOL = 0.004         # must pass within this of every disc node
TCP_IN_WRIST_CAM = [0.02, 0.0465, 0.114]
FRONT_TIP_BIAS = [0.0045, -0.003]


# ---------------------------------------------------------------- geometry helpers
def _cloud(D, K, E):
    D = np.asarray(D, dtype=float)
    K = np.asarray(K, dtype=float)
    E = np.asarray(E, dtype=float)
    H, W = D.shape
    v, u = np.mgrid[0:H, 0:W]
    z = D / 1000.0
    x = (u - K[0, 2]) * z / K[0, 0]
    y = (v - K[1, 2]) * z / K[1, 1]
    C = np.stack([x, y, z], -1).reshape(-1, 3)
    R = E[:3, :3]
    t = E[:3, 3]
    return ((C - t) @ R).reshape(H, W, 3)


def _clusters(pts, r=0.012):
    """Greedy xy connected components; returns list of index arrays."""
    n = len(pts)
    lab = -np.ones(n, dtype=int)
    out = []
    c = 0
    for i in range(n):
        if lab[i] >= 0:
            continue
        lab[i] = c
        st = [i]
        mem = [i]
        while st:
            j = st.pop()
            dd = np.hypot(pts[:, 0] - pts[j, 0], pts[:, 1] - pts[j, 1])
            nb = np.where((dd < r) & (lab < 0))[0]
            lab[nb] = c
            st.extend(nb.tolist())
            mem.extend(nb.tolist())
        out.append(np.array(mem, dtype=int))
        c += 1
    return out


def _layout(frame):
    """Discs (sorted along the row) and sticks from one frame's front depth, or None."""
    D = getattr(frame, "front_depth", None)
    K = getattr(frame, "front_K", None)
    E = getattr(frame, "front_extrinsic", None)
    if D is None or K is None or E is None:
        return None
    D = np.asarray(D, dtype=float)
    if D.ndim != 2:
        return None
    P = _cloud(D, K, E)
    m = ((D > 0) & (P[..., 2] > 0.004) & (P[..., 2] < 0.30) & (P[..., 0] > WORK_X[0])
         & (P[..., 0] < WORK_X[1]) & (np.abs(P[..., 1]) < WORK_Y))
    pts = P[m]
    if len(pts) < 10 or len(pts) > 20000:
        return None
    discs, sticks = [], []
    for idx in _clusters(pts):
        q = pts[idx]
        if len(q) < 8:
            continue
        zmax = float(np.percentile(q[:, 2], 98))
        ext = q[:, :2].max(0) - q[:, :2].min(0)
        if zmax < DISC_ZMAX:
            top = q[q[:, 2] > 0.6 * zmax]
            if len(top) >= 5 and 0.015 < max(ext) < 0.07 and min(ext) > 0.01:
                discs.append(top[:, :2].mean(0))
        elif zmax > STICK_ZMIN and max(ext) < 0.12:
            sticks.append(q[:, :2].mean(0))
    if len(discs) < 2:
        return None
    A = np.array(discs)
    c = A.mean(0)
    _, _, Vt = np.linalg.svd(A - c)
    ax = Vt[0]
    if len(A) >= 4:   # drop flat blobs off the disc row (e.g. drawn trail pieces)
        perp = np.abs((A - c) @ np.array([-ax[1], ax[0]]))
        keep = perp < ROW_TOL
        if keep.sum() >= 2 and keep.sum() < len(A):
            A = A[keep]
            c = A.mean(0)
            _, _, Vt = np.linalg.svd(A - c)
            ax = Vt[0]
    if ax[1] < 0:
        ax = -ax
    order = np.argsort((A - c) @ ax)
    A = A[order]
    return {"discs": A.tolist(), "sticks": [list(map(float, s)) for s in sticks],
            "axis": ax.tolist()}


def _best_layout(frames):
    """Layout of the earliest frame (scene before any drawn trail) with >= 2 discs."""
    for f in frames:
        L = _layout(f)
        if L is not None:
            return L
    return None


# ---------------------------------------------------------------- video route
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
    return out


def _video_route(demo):
    for name, fn in (("tcp", _route_from_tcp), ("wrist_extrinsic", _route_from_wrist),
                     ("front_depth", _route_from_front_depth)):
        P = fn(demo)
        if len(P) < 2:
            continue
        Z = np.array(P)
        ext = float(np.max(np.linalg.norm(Z[:, :2] - Z[0, :2], axis=1)))
        if ext < 0.02 or not (np.all(Z[:, 2] > -0.05) and np.all(Z[:, 2] < 0.8)):
            continue
        return Z, name
    return None, "none"


def _segment(route, discs, low_z=0.10):
    """Disc visits of a route and the moves between them: [(a, b, side)], start disc."""
    A = np.asarray(discs, dtype=float)
    events = []
    cur = None
    for i in range(len(route)):
        p = route[i]
        if p[2] > low_z:
            continue
        d = np.hypot(A[:, 0] - p[0], A[:, 1] - p[1])
        k = int(np.argmin(d))
        if d[k] < VISIT_TOL and cur != k:
            events.append((i, k))
            cur = k
    moves = []
    for (i0, a), (i1, b) in zip(events[:-1], events[1:]):
        seg = route[i0:i1 + 1, :2]
        u = A[b] - A[a]
        L = np.linalg.norm(u)
        if L < 1e-6:
            continue
        u = u / L
        n = np.array([-u[1], u[0]])
        off = (seg - A[a]) @ n
        side = float(off[int(np.argmax(np.abs(off)))])
        moves.append((int(a), int(b), 1 if side >= 0 else -1))
    start = events[0][1] if events else None
    return start, moves


def _map_index(k, n_video, n_exec):
    """Disc index in the execution row for video index k (same order; centred if counts differ)."""
    if n_video == n_exec:
        return k
    return int(k + int(round((n_exec - n_video) / 2.0)))


def _plan(start, moves, discs, z):
    """Half-circle route over the execution discs; returns (points, node indices)."""
    A = np.asarray(discs, dtype=float)
    pts = [[float(A[start, 0]), float(A[start, 1]), z]]
    nodes = [0]
    for a, b, s in moves:
        P, Q = A[a], A[b]
        c = (P + Q) / 2.0
        r = float(np.linalg.norm(Q - P) / 2.0)
        if r < 1e-4:
            continue
        u = (P - c) / r                       # unit vector centre -> start disc
        d = (Q - P) / (2.0 * r)               # travel direction
        n = np.array([-d[1], d[0]])           # left normal of travel direction
        n_steps = max(8, int(math.ceil(math.pi * r / SPACING)))
        for i in range(1, n_steps + 1):
            phi = math.pi * i / n_steps
            q = c + r * (u * math.cos(phi) + s * n * math.sin(phi))
            pts.append([float(q[0]), float(q[1]), z])
        nodes.append(len(pts) - 1)
    return pts, nodes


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


def perceive_route(obs):
    """Build the execution route from the task video and the current scene.

    Returns {"route": [[x,y,z],...], "nodes": [route indices of disc visits],
    "moves": ["a>b:+1",...], "start": video start disc, "source": label,
    "n_video_discs": n, "n_exec_discs": n, "note": text}.
    """
    frames = list(obs.frames)
    demo = [f for f in frames if getattr(f, "phase", "") == "demo"]
    live = [f for f in frames if getattr(f, "phase", "") != "demo"]
    res = {"route": [], "nodes": [], "moves": [], "start": -1, "source": "none",
           "n_video_discs": 0, "n_exec_discs": 0, "note": ""}
    if not demo:
        res["note"] = "no video frames"
        return res
    R, src = _video_route(demo)
    res["source"] = src
    if R is None:
        res["note"] = "no video route"
        return res
    vlay = _best_layout(demo[:5])
    elay = _best_layout(live[:3] + live[-1:]) if live else None
    start, moves = (None, [])
    if vlay is not None:
        start, moves = _segment(R, vlay["discs"])
    if vlay is None or start is None:
        # no symbolic route: replay the video path itself (no scene change assumed)
        res["route"] = _resample([p for p in R if p[2] < 0.10]) or _resample(list(R))
        res["nodes"] = [len(res["route"]) - 1] if res["route"] else []
        res["note"] = "fallback replay of video path"
        return res
    nv = len(vlay["discs"])
    res["n_video_discs"] = nv
    if elay is None:
        elay = vlay
        res["note"] = "exec layout not detected; using video layout"
    ne = len(elay["discs"])
    res["n_exec_discs"] = ne
    mv = []
    ok = True
    for a, b, s in moves:
        ea, eb = _map_index(a, nv, ne), _map_index(b, nv, ne)
        if not (0 <= ea < ne and 0 <= eb < ne):
            ok = False
            break
        mv.append((ea, eb, s))
    es = _map_index(start, nv, ne)
    if not ok or not (0 <= es < ne):
        elay = vlay
        ne = nv
        mv = list(moves)
        es = start
        res["note"] = "disc index mapping failed; using video layout"
    pts, nodes = _plan(es, mv, elay["discs"], ROUTE_Z)
    res["route"] = pts
    res["nodes"] = nodes
    res["moves"] = ["%d>%d:%+d" % (a, b, s) for a, b, s in mv]
    res["start"] = int(start)
    return res


# ---------------------------------------------------------------- decision
def _last_dict(last):
    """Integers/bools reported by the previous act call (dict, or 'tool -> {json}' text)."""
    out = {}
    if isinstance(last, dict):
        for k in ("progress", "node"):
            v = last.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                out[k] = int(v)
        out["finished"] = bool(last.get("finished"))
        return out
    if not isinstance(last, str):
        return out
    for k in ("progress", "node"):
        key = '"' + k + '"'
        i = last.find(key)
        if i < 0:
            continue
        rest = last[i + len(key):].lstrip(" :")
        num = ""
        for ch in rest:
            if ch.isdigit():
                num += ch
            else:
                break
        if num:
            out[k] = int(num)
    out["finished"] = ('"finished": true' in last) or ('"finished":true' in last)
    return out


FIELDS = ("route", "nodes", "moves", "source", "progress", "node", "follow_calls", "done")


def perceive_decide(obs, goal, memory, last):
    """Plan once from the video and current scene, follow the plan, then hold.

    Memory: route (positions), nodes (list of route indices of disc visits),
    moves (list "a>b:side"), source (label), progress (count), node (count),
    follow_calls (count), done (boolean).
    """
    mem = {}
    for k in FIELDS:
        mem[k] = memory.get(k) if isinstance(memory, dict) else None
    if mem["route"] is None:
        r = perceive_route(obs)
        mem["route"] = r["route"]
        mem["nodes"] = [str(int(i)) for i in r["nodes"]]
        mem["moves"] = r["moves"]
        mem["source"] = r["source"] + ("|" + r["note"] if r["note"] else "")
        mem["progress"] = 0
        mem["node"] = 0
        mem["follow_calls"] = 0
        mem["done"] = False
    info = _last_dict(last)
    if "progress" in info:
        mem["progress"] = info["progress"]
    if "node" in info:
        mem["node"] = info["node"]
    if info.get("finished"):
        mem["done"] = True
    route = mem["route"] or []
    nodes = [int(v) for v in (mem["nodes"] or [])]
    calls = int(mem["follow_calls"] or 0)
    if len(route) >= 2 and not mem["done"] and calls < 4:
        mem["follow_calls"] = calls + 1
        return {"memory": mem, "act": {"tool": "act_follow_route",
                                       "args": {"route": route, "nodes": nodes,
                                                "start": int(mem["progress"] or 0),
                                                "node": int(mem["node"] or 0)}}}
    mem["done"] = True
    return {"memory": mem, "act": {"tool": "act_hold", "args": {"steps": 40}}}


# ---------------------------------------------------------------- control
def _rpy0(tcp):
    r = float(tcp[3])
    if abs(abs(r) - math.pi) < 0.1:
        r = math.pi
    return [r, float(tcp[4]), float(tcp[5])]


def _cmd(robot, p, rpy):
    robot.step(float(p[0]), float(p[1]), float(p[2]), float(rpy[0]), float(rpy[1]),
               float(rpy[2]), -1.0)
    return np.asarray(robot.now().tcp, dtype=float).reshape(-1)


def _goto(robot, tcp, goal, rpy, budget, tol=0.004):
    """Straight gradual move to goal; returns (tcp, steps)."""
    goal = np.asarray(goal, dtype=float)
    n = 0
    best = 1e9
    still = 0
    while n < budget:
        d = goal - tcp[:3]
        L = float(np.linalg.norm(d))
        if L < tol:
            break
        if L < best - 1e-4:
            best = L
            still = 0
        else:
            still += 1
            if still > 40:
                break
        tgt = tcp[:3] + d * min(1.0, 0.02 / max(L, 1e-9))
        tcp = _cmd(robot, tgt, rpy)
        n += 1
    return tcp, n


def act_follow_route(robot, route, nodes=None, start=0, node=0):
    """Track route ([[x,y,z],...]) passing every node (route indices of disc visits).

    Approaches route[start] from above (hover above stick tops, then vertical descent),
    then pure pursuit with measured-TCP feedback, keeping the initial orientation.
    Returns {"progress", "node", "finished", "steps", "final_err", "error"}.
    """
    R = np.asarray(route, dtype=float)
    N = len(R)
    tcp = np.asarray(robot.now().tcp, dtype=float).reshape(-1)
    rpy = _rpy0(tcp)
    nd = sorted(set([int(v) for v in (nodes or []) if 0 <= int(v) < N] + [N - 1]))
    seg = np.linalg.norm(np.diff(R[:, :2], axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    j = max(0, min(int(start), N - 1))
    k = 0
    while k < len(nd) - 1 and nd[k] < j:
        k += 1
    kn = max(0, min(int(node), len(nd) - 1))
    if nd[kn] >= j:
        k = max(k, kn)
    steps = 0
    err = ""
    try:
        if np.linalg.norm(tcp[:2] - R[j, :2]) > 0.01 or abs(tcp[2] - R[j, 2]) > 0.02:
            hz = max(HOVER_Z, float(R[j, 2]))
            if tcp[2] < hz - 0.01:
                tcp, n = _goto(robot, tcp, [tcp[0], tcp[1], hz], rpy, 150)
                steps += n
            tcp, n = _goto(robot, tcp, [R[j, 0], R[j, 1], hz], rpy, 300)
            steps += n
            tcp, n = _goto(robot, tcp, R[j], rpy, 200, tol=0.003)
            steps += n
    except Exception as e:
        return {"progress": int(j), "node": int(k), "finished": False, "steps": steps,
                "final_err": -1, "error": str(e)[:200]}
    if nd[k] == j and np.linalg.norm(tcp[:2] - R[j, :2]) < NODE_TOL * 2 and k < len(nd) - 1:
        k += 1
    stall = 0
    best = 1e9
    jbest = j
    while steps < 1450:
        goal_i = nd[k]
        lo, hi = j, min(N, j + 15, goal_i + 1)
        dist = np.linalg.norm(R[lo:hi, :2] - tcp[:2], axis=1)
        j = lo + int(np.argmin(dist))
        dg = float(np.linalg.norm(tcp[:2] - R[goal_i, :2]))
        if j >= goal_i - 1 and dg < NODE_TOL:
            j = goal_i
            if k == len(nd) - 1:
                break
            k += 1
            best = 1e9
            stall = 0
            continue
        if dg < best - 2e-4 or j > jbest:
            best = min(best, dg)
            jbest = max(jbest, j)
            stall = 0
        else:
            stall += 1
        if stall > 60:
            if dg < 0.012:          # close enough and not improving: accept the node
                j = goal_i
                if k == len(nd) - 1:
                    break
                k += 1
                best = 1e9
                stall = 0
                continue
            err = "stalled"
            break
        t = j
        while t < goal_i and s[t] - s[j] < LOOKAHEAD:
            t += 1
        tgt = R[t].copy()
        d = tgt - tcp[:3]
        L = float(np.linalg.norm(d))
        if L > MAX_LEAD:
            tgt = tcp[:3] + d * (MAX_LEAD / L)
        try:
            tcp = _cmd(robot, tgt, rpy)
        except Exception as e:
            err = str(e)[:200]
            break
        steps += 1
    fe = float(np.linalg.norm(tcp[:2] - R[-1, :2]))
    fin = bool(k == len(nd) - 1 and j >= N - 1 and fe < 0.012 and not err)
    return {"progress": int(j), "node": int(k), "finished": fin, "steps": steps,
            "final_err": fe, "error": err}


def act_hold(robot, steps=40):
    """Hold the current pose for `steps` control steps (after the route is done)."""
    tcp = np.asarray(robot.now().tcp, dtype=float).reshape(-1)
    rpy = _rpy0(tcp)
    n = 0
    for _ in range(int(steps)):
        _cmd(robot, tcp[:3], rpy)
        n += 1
    return {"held": n}

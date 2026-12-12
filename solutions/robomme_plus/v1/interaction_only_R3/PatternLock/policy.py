"""PatternLock (RoboMME-Plus) policy.

The task-provided video shows the drawing stick descending from a high start pose onto a
button lattice and visiting buttons in order. We recover the visited nodes from the measured
TCP path of the demo frames (dwell points at drawing height), then reproduce: travel above the
first node, descend vertically to the demonstrated drawing height, and draw straight segments.
"""

LOW_BAND = 0.010       # TCP z within this of the demo's drawing height counts as "on the board"
STILL_SPEED = 0.0012   # m/frame below which the demo TCP is dwelling on a node
MERGE_DIST = 0.03      # dwell points closer than this are the same node (keep the later, corrected one)
TRAVEL_STEP = 0.014    # m per control step in free space (episodes allow ~450 exec steps)
DRAW_STEP = 0.011      # m per control step while drawing (demo ~5-6 mm/frame, too slow for the budget)
DESCEND_STEP = 0.005   # m per control step for the final vertical descent
APPROACH_DZ = 0.04     # height above drawing z at which we arrive over the first node
MIN_DRAW_Z = -0.03     # never command the TCP below this world z


def _rdp(pts, eps):
    n = len(pts)
    if n < 3:
        return list(range(n))
    a, b = pts[0], pts[-1]
    ab = b - a
    L = float(np.linalg.norm(ab))
    if L < 1e-9:
        d = np.linalg.norm(pts - a, axis=1)
    else:
        d = np.abs(ab[0] * (pts[:, 1] - a[1]) - ab[1] * (pts[:, 0] - a[0])) / L
    i = int(np.argmax(d))
    if d[i] > eps:
        left = _rdp(pts[:i + 1], eps)
        right = _rdp(pts[i:], eps)
        return left[:-1] + [x + i for x in right]
    return [0, n - 1]


def _extract_nodes(tcp):
    """tcp: (T,>=3) demo TCP. Returns (nodes [[x,y],...], draw_z, info)."""
    z = tcp[:, 2]
    zmin = float(np.percentile(z, 2))
    low = np.where(z < zmin + LOW_BAND)[0]
    if len(low) < 3:
        return [], None, {"reason": "no low segment"}
    seg = tcp[low[0]:low[-1] + 1, :3]
    xy = seg[:, :2]
    draw_z = float(np.median(seg[:, 2]))
    sp = np.r_[np.linalg.norm(np.diff(xy, axis=0), axis=1), 0.0]
    still = sp < STILL_SPEED
    clusters = []
    cur = []
    for i in range(len(still)):
        if still[i]:
            cur.append(i)
        elif cur:
            clusters.append(cur)
            cur = []
    if cur:
        clusters.append(cur)
    cand = [(c[-1], xy[c].mean(axis=0)) for c in clusters]
    # Corners without a dwell (robustness): RDP vertices far from every dwell point.
    for i in _rdp(xy, 0.008)[1:-1]:
        if all(float(np.linalg.norm(xy[i] - v)) > MERGE_DIST for _, v in cand):
            cand.append((i, xy[i]))
    # Path end is always a node.
    cand.append((len(xy) - 1, xy[-1]))
    cand.sort(key=lambda t: t[0])
    out = []
    for i, v in cand:
        if out and float(np.linalg.norm(v - out[-1][1])) < MERGE_DIST:
            out[-1] = (i, v)
        else:
            out.append((i, v))
    # The first contact can land off-node and be corrected; the settled point after it is kept by the merge.
    nodes = [[float(v[0]), float(v[1])] for _, v in out]
    return nodes, draw_z, {"zmin": zmin, "n_low": int(len(low)), "first_low": int(low[0])}


def perceive_pattern(obs):
    """Measure the demonstrated pattern and map it onto the current (execution) board.

    Nodes come from the demo TCP dwell points. The button lattice is detected from front depth in
    the first demo frame and in the latest frame; RoboMME-Plus may move/rotate/rescale the board
    between the video and execution, so nodes are transferred through integer lattice indices.
    Returns {"nodes": exec-board [[x,y],...], "demo_nodes", "grid": ["i,j",...], "draw_z",
    "n_demo", "info"}.
    """
    demo = [f for f in obs.frames if f.phase == "demo"]
    res = {"nodes": [], "demo_nodes": [], "grid": [], "draw_z": None, "n_demo": len(demo), "info": {}}
    if len(demo) < 5:
        return res
    tcp = np.array([[float(v) for v in f.tcp[:3]] for f in demo])
    nodes, draw_z, info = _extract_nodes(tcp)
    res["demo_nodes"] = nodes
    res["draw_z"] = draw_z
    res["nodes"] = nodes
    if not nodes:
        res["info"] = info
        return res
    ld = _fit_lattice(demo[0])
    le = _fit_lattice(obs.current)
    info["lat_demo"] = {k: v for k, v in ld.items() if k != "centers"}
    info["lat_exec"] = {k: v for k, v in le.items() if k != "centers"}
    if ld.get("ok") and le.get("ok"):
        mapped, gidx, off = _map_nodes(nodes, ld, le)
        res["nodes"] = mapped
        res["grid"] = [str(g[0]) + "," + str(g[1]) for g in gidx]
        res["draw_z"] = draw_z + (le["top_z"] - ld["top_z"])
        info["offset"] = off
        info["snap"] = gidx
    # RoboMME-Plus can change the stick between video and execution (observed: 3-6 cm shorter,
    # tip shifted laterally by ~1-2 cm). Keep the stick TIP on the demonstrated tip path.
    od = _stick_tip_offset(demo[0])
    oe = _stick_tip_offset(obs.current)
    info["tip_demo"] = od
    info["tip_exec"] = oe
    if od is not None and oe is not None:
        dx = max(-0.03, min(0.03, od[0] - oe[0]))
        dy = max(-0.03, min(0.03, od[1] - oe[1]))
        dz = max(-0.12, min(0.03, od[2] - oe[2]))
        res["nodes"] = [[p[0] + dx, p[1] + dy] for p in res["nodes"]]
        res["draw_z"] = res["draw_z"] + dz
        info["tip_corr"] = [dx, dy, dz]
    res["draw_z"] = max(MIN_DRAW_Z, res["draw_z"])
    res["info"] = info
    return res


def perceive_decide(obs, goal, memory, last):
    """Decide the next action for PatternLock.

    First execution decision: extract the demonstrated node sequence, map it to the current board
    and store it in memory, then call act_trace_pattern once. Afterwards hold position.
    """
    names = ("plan", "demo_nodes", "grid", "draw_z", "board", "traced", "decisions")
    mem = {k: memory.get(k) for k in names}
    mem["decisions"] = int(mem["decisions"] or 0) + 1
    cur = obs.current
    if cur.phase == "demo":
        return {"memory": mem, "act": {"tool": "act_hold", "args": {"steps": 1}}}
    if not mem["plan"]:
        info = perceive_pattern(obs)
        if info["nodes"]:
            mem["plan"] = info["nodes"]
            mem["demo_nodes"] = info["demo_nodes"]
            mem["grid"] = info["grid"]
            mem["draw_z"] = info["draw_z"]
            le = info["info"].get("lat_exec", {})
            ld = info["info"].get("lat_demo", {})
            ii = info["info"]
            mem["board"] = ("demo " + str(ld) + " exec " + str(le) + " offset " + str(ii.get("offset"))
                            + " tip_demo " + str(ii.get("tip_demo")) + " tip_exec " + str(ii.get("tip_exec"))
                            + " tip_corr " + str(ii.get("tip_corr")))[:2000]
    if mem["plan"] and not mem["traced"]:
        mem["traced"] = True
        return {"memory": mem, "act": {"tool": "act_trace_pattern",
                                       "args": {"nodes": mem["plan"], "draw_z": mem["draw_z"]}}}
    return {"memory": mem, "act": {"tool": "act_hold", "args": {"steps": 20}}}


def _step(robot, p, rpy):
    robot.step(float(p[0]), float(p[1]), float(p[2]), rpy[0], rpy[1], rpy[2], -1.0)


def _tcp(robot):
    f = robot.now()
    return np.array([float(f.tcp[0]), float(f.tcp[1]), float(f.tcp[2])])


def _line(robot, goal, rpy, step_len, tol=0.004, settle=1, max_extra=30):
    """Straight-line Cartesian move to goal (xyz) with interpolated targets, then settle."""
    start = _tcp(robot)
    goal = np.array(goal, dtype=float)
    dist = float(np.linalg.norm(goal - start))
    n = max(1, int(math.ceil(dist / step_len)))
    used = 0
    for k in range(1, n + 1):
        _step(robot, start + (goal - start) * (k / n), rpy)
        used += 1
    ok = 0
    for _ in range(max_extra):
        err = float(np.linalg.norm(_tcp(robot) - goal))
        if err < tol:
            ok += 1
            if ok > settle:
                break
        _step(robot, goal, rpy)
        used += 1
    return used, float(np.linalg.norm(_tcp(robot) - goal))


def act_trace_pattern(robot, nodes, draw_z):
    """Reproduce the node sequence [[x,y],...] with the stick at height draw_z.

    Travels above the first node, descends vertically, then draws straight segments node to node.
    Returns per-node xy errors (m), steps used and the final TCP.
    """
    f = robot.now()
    rpy = (float(f.tcp[3]), float(f.tcp[4]), float(f.tcp[5]))
    z = float(draw_z)
    total = 0
    n0 = nodes[0]
    u, _ = _line(robot, [n0[0], n0[1], z + APPROACH_DZ], rpy, TRAVEL_STEP, tol=0.012, settle=0)
    total += u
    u, e = _line(robot, [n0[0], n0[1], z], rpy, DESCEND_STEP)
    total += u
    errs = [e]
    for nd in nodes[1:]:
        u, e = _line(robot, [nd[0], nd[1], z], rpy, DRAW_STEP)
        total += u
        errs.append(e)
    return {"node_errors": errs, "steps": total, "n_nodes": len(nodes),
            "tcp": [float(v) for v in robot.now().tcp[:3]]}


def act_hold(robot, steps=10):
    """Hold the current pose for `steps` control steps."""
    f = robot.now()
    p = [float(v) for v in f.tcp]
    for _ in range(int(max(1, min(steps, 200)))):
        robot.step(p[0], p[1], p[2], p[3], p[4], p[5], -1.0)
    return {"held": int(steps)}

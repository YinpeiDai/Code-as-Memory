"""PatternLock (RoboMME-Plus) policy.

The task-provided video shows the drawing stick descending from a high start pose onto a
button lattice and visiting buttons in order. We recover the visited nodes from the measured
TCP path of the demo frames (dwell points at drawing height), then reproduce: travel above the
first node, descend vertically to the demonstrated drawing height, and draw straight segments.
"""

LOW_BAND = 0.010       # TCP z within this of the demo's drawing height counts as "on the board"
STILL_SPEED = 0.0012   # m/frame below which the demo TCP is dwelling on a node
MERGE_DIST = 0.03      # dwell points closer than this are the same node (keep the later, corrected one)
TRAVEL_STEP = 0.020    # m per control step in free space (episodes allow ~450 exec steps)
DRAW_STEP = 0.016      # m per control step while drawing (demo ~5-6 mm/frame, too slow for the budget)
DESCEND_STEP = 0.005   # m per control step for the final vertical descent
APPROACH_DZ = 0.04     # height above drawing z at which we arrive over the first node
MIN_DRAW_Z = -0.05     # never command the TCP below this world z
DWELL_MIN = 3          # steps held on a node before checking the button light
DWELL_MAX = 11         # cap on steps held on a node (demo lights 4-6 frames after arrival)
LIT_FRAC = 0.2         # red fraction in the wrist patch around the stick tip that counts as lit
LIT_PATCH = 10         # half-size (px) of that wrist patch
PRESS_DZ = -0.003      # press mode: visible stick tip this far above (negative: into) the button top
SEARCH_DWELL = 9       # dwell per activation hypothesis on the first node (R007: lit after <=5)
FRONT_RED_NEW = 15     # new red pixels in the front image that count as a lit button (demo ~39/button)
WRIST_RED_NEW = 120    # new red pixels in the wrist image that count as a lit button
LIFT_DZ = 0.025        # press mode: lift between buttons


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
    # Drawing height = TCP z while dwelling on nodes (when the demo buttons light).
    zs = [float(seg[i, 2]) for c in clusters for i in c]
    if zs:
        draw_z = float(np.median(np.array(zs)))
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
    Returns {"buttons": exec button centres [[x,y],...], "demo_nodes", "grid": ["i,j",...],
    "off": demo dwell minus button centroid, "draw_z", "top_z", "tip_corr": demo tip offset minus
    exec tip offset [dx,dy,dz], "tip_z": exec tip z minus TCP z, "n_demo", "info"}.
    """
    demo = [f for f in obs.frames if f.phase == "demo"]
    res = {"buttons": [], "demo_nodes": [], "grid": [], "off": [0.0, 0.0], "draw_z": None,
           "top_z": 0.0154, "tip_corr": [0.0, 0.0, 0.0], "tip_z": 0.002, "n_demo": len(demo), "info": {}}
    if len(demo) < 5:
        return res
    tcp = np.array([[float(v) for v in f.tcp[:3]] for f in demo])
    nodes, draw_z, info = _extract_nodes(tcp)
    res["demo_nodes"] = nodes
    res["draw_z"] = draw_z
    res["buttons"] = nodes
    if not nodes:
        res["info"] = info
        return res
    ld = _fit_lattice(demo[0])
    le = _fit_lattice(obs.current)
    info["lat_demo"] = {k: v for k, v in ld.items() if k != "centers"}
    info["lat_exec"] = {k: v for k, v in le.items() if k != "centers"}
    if ld.get("ok") and le.get("ok"):
        mapped, gidx, off, centres = _map_nodes(nodes, ld, le)
        res["buttons"] = centres
        res["off"] = off
        res["grid"] = [str(g[0]) + "," + str(g[1]) for g in gidx]
        res["draw_z"] = draw_z + (le["top_z"] - ld["top_z"])
        res["top_z"] = le["top_z"]
    od = _stick_tip_offset(demo[0])
    oe = _stick_tip_offset(obs.current)
    info["tip_demo"] = od
    info["tip_exec"] = oe
    if od is not None and oe is not None:
        res["tip_corr"] = [max(-0.03, min(0.03, od[0] - oe[0])), max(-0.03, min(0.03, od[1] - oe[1])),
                           max(-0.12, min(0.03, od[2] - oe[2]))]
        res["tip_z"] = oe[2]
    res["info"] = info
    return res


def perceive_decide(obs, goal, memory, last):
    """Decide the next action for PatternLock.

    First execution decision: extract the demonstrated node sequence, map it to the current board
    and store it in memory, then call act_trace_pattern once. Afterwards hold position.
    """
    names = ("plan", "demo_nodes", "grid", "off", "draw_z", "top_z", "tip_corr", "tip_z", "board",
             "traced", "decisions")
    mem = {k: memory.get(k) for k in names}
    mem["decisions"] = int(mem["decisions"] or 0) + 1
    cur = obs.current
    if cur.phase == "demo":
        return {"memory": mem, "act": {"tool": "act_hold", "args": {"steps": 1}}}
    if not mem["plan"]:
        info = perceive_pattern(obs)
        if info["buttons"]:
            for k in ("demo_nodes", "grid", "off", "draw_z", "top_z", "tip_corr", "tip_z"):
                mem[k] = info[k]
            mem["plan"] = info["buttons"]
            ii = info["info"]
            mem["board"] = ("demo " + str(ii.get("lat_demo")) + " exec " + str(ii.get("lat_exec"))
                            + " tip_demo " + str(ii.get("tip_demo")) + " tip_exec "
                            + str(ii.get("tip_exec")))[:2000]
    if mem["plan"] and not mem["traced"]:
        mem["traced"] = True
        return {"memory": mem, "act": {"tool": "act_trace_pattern", "args": {
            "buttons": mem["plan"], "off": mem["off"], "draw_z": mem["draw_z"], "top_z": mem["top_z"],
            "tip_corr": mem["tip_corr"], "tip_z": mem["tip_z"], "world": mem["demo_nodes"]}}}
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


def _lit(frame, btn, top_z):
    """Red fraction of the wrist-camera patch around the button centre btn=[x,y] at height top_z."""
    K = getattr(frame, "wrist_K", None)
    E = getattr(frame, "wrist_extrinsic", None)
    im = getattr(frame, "wrist_rgb", None)
    if K is None or E is None or im is None:
        return None
    E = np.asarray(E, dtype=float)
    pc = E[:, :3] @ np.array([float(btn[0]), float(btn[1]), float(top_z)]) + E[:, 3]
    if pc[2] <= 1e-6:
        return None
    uv = np.asarray(K, dtype=float) @ pc
    u, v = int(round(uv[0] / uv[2])), int(round(uv[1] / uv[2]))
    h, w = im.shape[0], im.shape[1]
    r = LIT_PATCH
    if u < 0 or v < 0 or u >= w or v >= h:
        return None
    p = im[max(0, v - r):v + r + 1, max(0, u - r):u + r + 1].astype(int)
    red = (p[..., 0] > 140) & (p[..., 1] < 90) & (p[..., 2] < 90)
    return float(red.mean())


def _red_count(frame):
    """Saturated-red pixel counts (front, wrist): lit buttons are the only strongly red objects."""
    out = []
    for name in ("front_rgb", "wrist_rgb"):
        im = getattr(frame, name, None)
        if im is None:
            out.append(0)
            continue
        im = np.asarray(im).astype(int)
        out.append(int(((im[..., 0] > 150) & (im[..., 1] < 80) & (im[..., 2] < 80)).sum()))
    return out


def _dwell(robot, goal, rpy, btn, top_z, n_max):
    """Hold goal until a button lights (patch at btn in the wrist camera, or a new red blob in
    front/wrist images), at most n_max steps. Returns (steps, lit)."""
    f0 = robot.now()
    lit0 = _lit(f0, btn, top_z)
    r0 = _red_count(f0)
    used = 0
    for k in range(n_max):
        _step(robot, goal, rpy)
        used += 1
        fr = robot.now()
        v = _lit(fr, btn, top_z)
        rc = _red_count(fr)
        if k + 1 >= DWELL_MIN:
            if v is not None and v > LIT_FRAC and (lit0 is None or v > lit0 + 0.1):
                return used, True
            if rc[0] > r0[0] + FRONT_RED_NEW or rc[1] > r0[1] + WRIST_RED_NEW:
                return used, True
    return used, False


def _target(hyp, i, buttons, world, off, draw_z, top_z, tc, tip_z):
    """TCP target for node i under hypothesis hyp = (frame, mode).

    frame "board": button centre detected on the execution board + demo dwell offset.
    frame "world": the demo TCP dwell position itself (activation ignoring the visual board move).
    mode tcp: demo TCP height (worked in ep0, R007); tcpxy_tipz: TCP xy, z lowered by the stick
    tip height change; tip: visible stick tip at its demo pose; press: visible tip pressed into the
    button top.
    """
    frame, mode = hyp
    if frame == "world":
        x, y = world[i][0], world[i][1]
    else:
        x, y = buttons[i][0] + off[0], buttons[i][1] + off[1]
    if mode == "tcp":
        return [x, y, draw_z]
    if mode == "tcpxy_tipz":
        return [x, y, draw_z + tc[2]]
    if mode == "tip":
        return [x + tc[0], y + tc[1], draw_z + tc[2]]
    return [x + tc[0], y + tc[1], max(MIN_DRAW_Z, top_z + PRESS_DZ - tip_z)]


def _hypotheses(buttons, world, tc):
    hyps = [("board", "tcp")]
    moved = max(math.hypot(b[0] - w[0], b[1] - w[1]) for b, w in zip(buttons, world)) > 0.02
    stick = abs(tc[2]) > 0.004
    if moved:
        hyps.append(("world", "tcp"))
    if stick:
        hyps.append(("board", "tcpxy_tipz"))
        if moved:
            hyps.append(("world", "tcpxy_tipz"))
        hyps.append(("board", "tip"))
    hyps.append(("board", "press"))
    return hyps


def act_trace_pattern(robot, buttons, off, draw_z, top_z, tip_corr, tip_z, world=None):
    """Reproduce the button sequence buttons=[[x,y],...] (execution-board centres).

    world = demo TCP dwell points. Travels above the first node, descends, and holds until a button
    lights red. If none lights, tries the next activation hypothesis (see _target/_hypotheses) on the
    first node and keeps the first one that lights (default: board/tcp). Then draws straight
    segments node to node (press mode lifts between nodes), holding each until lit or a step cap.
    Returns the chosen hypothesis, per-node lit flags and steps used.
    """
    f = robot.now()
    rpy = (float(f.tcp[3]), float(f.tcp[4]), float(f.tcp[5]))
    tc = [float(v) for v in tip_corr]
    if not world or len(world) != len(buttons):
        world = [[b[0] + off[0], b[1] + off[1]] for b in buttons]
    hyps = _hypotheses(buttons, world, tc)
    args = (buttons, world, off, draw_z, top_z, tc, tip_z)
    total = 0
    g = _target(hyps[0], 0, *args)
    u, _ = _line(robot, [g[0], g[1], g[2] + APPROACH_DZ], rpy, TRAVEL_STEP, tol=0.012, settle=0)
    total += u
    hyp = None
    tried = []
    for h in hyps:
        g = _target(h, 0, *args)
        p = _tcp(robot)
        # move between hypotheses above the board, then descend onto the target
        u, _ = _line(robot, [g[0], g[1], max(p[2], g[2] + 0.01)], rpy, DESCEND_STEP * 2, tol=0.005, settle=0)
        total += u
        u, _ = _line(robot, g, rpy, 0.003 if h[1] == "press" else DESCEND_STEP, tol=0.003)
        total += u
        u, lit = _dwell(robot, g, rpy, buttons[0], top_z, SEARCH_DWELL if len(hyps) > 1 else DWELL_MAX)
        total += u
        tried.append([h[0] + "/" + h[1], lit, u])
        if lit:
            hyp = h
            break
    lits = [hyp is not None]
    if hyp is None:
        hyp = hyps[0]
        g = _target(hyp, 0, *args)
        p = _tcp(robot)
        u, _ = _line(robot, [p[0], p[1], max(p[2], g[2])], rpy, DESCEND_STEP, tol=0.005, settle=0)
        total += u
    for i in range(1, len(buttons)):
        g = _target(hyp, i, *args)
        if hyp[1] == "press":
            p = _tcp(robot)
            u, _ = _line(robot, [p[0], p[1], g[2] + LIFT_DZ], rpy, DESCEND_STEP, tol=0.005, settle=0)
            total += u
            u, _ = _line(robot, [g[0], g[1], g[2] + LIFT_DZ], rpy, DRAW_STEP, tol=0.005, settle=0)
            total += u
            u, _ = _line(robot, g, rpy, 0.003, tol=0.003)
        else:
            u, _ = _line(robot, g, rpy, DRAW_STEP, tol=0.004, settle=0)
        total += u
        u, lit = _dwell(robot, g, rpy, buttons[i], top_z, DWELL_MAX)
        total += u
        lits.append(lit)
    return {"hyp": hyp[0] + "/" + hyp[1], "tried": tried, "lit": lits, "steps": total,
            "n_nodes": len(buttons), "tcp": [float(v) for v in robot.now().tcp[:3]]}


def act_hold(robot, steps=10):
    """Hold the current pose for `steps` control steps."""
    f = robot.now()
    p = [float(v) for v in f.tcp]
    for _ in range(int(max(1, min(steps, 200)))):
        robot.step(p[0], p[1], p[2], p[3], p[4], p[5], -1.0)
    return {"held": int(steps)}

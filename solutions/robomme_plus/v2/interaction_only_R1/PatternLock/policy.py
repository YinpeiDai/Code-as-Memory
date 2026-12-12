"""PatternLock (RoboMME-Plus) policy.

The reset video shows the stick leaving a high home pose, descending onto the button lattice and
pressing a sequence of buttons. Execution again starts at the home pose. The policy:
  1. detects button centres from the front depth image (back-projected to world, top-surface band),
  2. snaps the low (pressing-height) part of the video TCP path to those buttons -> ordered node plan,
  3. flies above the first node, descends vertically to the observed pressing height and retraces
     the plan in straight segments at that height, then lifts.
"""

SNAP_TOL = 0.025     # TCP within this xy distance of a button centre counts as visiting it (m)
LOW_BAND = 0.012     # demo frames with z < min_z + LOW_BAND are pressing-height frames (m)
STEP_FAST = 0.007    # per-step advance for transit moves (m)
STEP_DRAW = 0.005    # per-step advance while drawing on the lattice (m)
HOVER = 0.05         # height above pressing z used for the approach (m)
CLUSTER_R = 0.022    # radius for grouping top-surface points into one button (m)


def _backproject(depth, K, E):
    d = np.asarray(depth, dtype=float) / 1000.0
    K = np.asarray(K, dtype=float)
    E = np.asarray(E, dtype=float)
    H, W = d.shape
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    pc = np.stack([(u - K[0, 2]) / K[0, 0] * d, (v - K[1, 2]) / K[1, 1] * d, d], -1).reshape(-1, 3)
    pw = (pc - E[:, 3]) @ E[:, :3]
    return pw[d.reshape(-1) > 0]


def _detect_buttons(frame):
    """Button centres [[x,y],...] and top height from one frame's front depth, lattice-filtered."""
    dep = getattr(frame, "front_depth", None)
    K = getattr(frame, "front_K", None)
    E = getattr(frame, "front_extrinsic", None)
    if dep is None or K is None or E is None:
        return [], None
    pw = _backproject(dep, K, E)
    z = pw[:, 2]
    band = pw[(z > 0.006) & (z < 0.05)]
    if len(band) < 20:
        return [], None
    zt = float(np.percentile(band[:, 2], 90))
    pts = pw[(z > zt - 0.004) & (z < zt + 0.008)][:, :2]
    cents = []
    rem = pts.copy()
    it = 0
    while len(rem) and it < 200:
        it += 1
        c = rem[0]
        for _ in range(5):
            m = np.linalg.norm(rem - c, axis=1) < CLUSTER_R
            c = rem[m].mean(0)
        m = np.linalg.norm(rem - c, axis=1) < CLUSTER_R
        if m.sum() >= 4:
            cents.append([float(c[0]), float(c[1])])
        rem = rem[~m]
    if len(cents) < 3:
        return cents, zt
    C = np.array(cents)
    D = np.linalg.norm(C[:, None, :] - C[None, :, :], axis=2)
    np.fill_diagonal(D, 9.0)
    nn = D.min(1)
    s = float(np.median(nn))
    keep = []
    for i in range(len(C)):
        near = ((D[i] > 0.8 * s) & (D[i] < 1.2 * s)).sum()
        if nn[i] > 0.8 * s and near >= 2:
            keep.append(cents[i])
    return keep, zt


def _dwell_nodes(path):
    """Fallback without vision: cluster slow pressing-height TCP samples in temporal order."""
    nodes = []
    for k in range(1, len(path) - 1):
        sp = math.hypot(path[k + 1][0] - path[k - 1][0], path[k + 1][1] - path[k - 1][1]) / 2
        if sp > 0.0015:
            continue
        p = path[k]
        if nodes and math.hypot(p[0] - nodes[-1][0], p[1] - nodes[-1][1]) < 0.03:
            continue
        nodes.append([p[0], p[1]])
    return nodes


def _path_nodes(path, buttons):
    seq = []
    B = np.array(buttons, dtype=float)
    for p in path:
        d = np.hypot(B[:, 0] - p[0], B[:, 1] - p[1])
        k = int(np.argmin(d))
        if d[k] < SNAP_TOL and (not seq or seq[-1] != k):
            seq.append(k)
    # drop immediate back-and-forth duplicates (A,B,A where B was a brush) are kept: they are real moves
    return [[float(B[k, 0]), float(B[k, 1])] for k in seq]


def perceive_pattern(obs):
    """Measure the demonstrated pattern from reset-video ("demo") frames.

    Returns {"plan": [[x,y],...] ordered nodes, "press_z": TCP z while pressing, "buttons": n detected,
    "source": "vision+tcp" | "tcp_dwell" | "none", "n_demo": demo frame count}.
    """
    demo = [f for f in obs.frames if f.phase == "demo"]
    out = {"plan": [], "press_z": None, "buttons": 0, "source": "none", "n_demo": len(demo)}
    if not demo:
        return out
    buttons, zt = [], None
    for f in (demo[0], demo[len(demo) // 2], demo[-1]):
        b, z = _detect_buttons(f)
        if len(b) > len(buttons):
            buttons, zt = b, z
    out["buttons"] = len(buttons)
    zs = np.array([float(f.tcp[2]) for f in demo])
    zmin = float(zs.min())
    low = [f for f in demo if float(f.tcp[2]) < zmin + LOW_BAND]
    out["press_z"] = float(np.median([float(f.tcp[2]) for f in low])) if low else None
    path = [(float(f.tcp[0]), float(f.tcp[1])) for f in low]
    if len(buttons) >= 4 and path:
        plan = _path_nodes(path, buttons)
        if len(plan) >= 2:
            out["plan"], out["source"] = plan, "vision+tcp"
            return out
    plan = _dwell_nodes(path)
    if len(plan) >= 2:
        out["plan"], out["source"] = plan, "tcp_dwell"
    return out


def perceive_decide(obs, goal, memory, last):
    """Decide the next PatternLock action.

    First decision with reset-video frames: extract the plan and pressing height into memory, then call
    act_trace_pattern once. Afterwards hold the pose (lifted) and wait for the episode to end.
    """
    names = ("plan", "press_z", "source", "traced", "decisions")
    mem = {k: memory.get(k) for k in names}
    mem["decisions"] = int(mem["decisions"] or 0) + 1
    cur = obs.current
    if not mem["plan"]:
        info = perceive_pattern(obs)
        if info["n_demo"] > 0:
            mem["plan"] = info["plan"]
            mem["press_z"] = info["press_z"]
            mem["source"] = info["source"] + " buttons=%d" % info["buttons"]
    if cur.phase == "demo":
        return {"memory": mem, "act": {"tool": "act_hold", "args": {"steps": 1}}}
    if mem["plan"] and not mem["traced"]:
        mem["traced"] = True
        pz = mem["press_z"] if mem["press_z"] is not None else 0.07
        return {"memory": mem, "act": {"tool": "act_trace_pattern",
                                       "args": {"nodes": mem["plan"], "press_z": pz}}}
    return {"memory": mem, "act": {"tool": "act_hold", "args": {"steps": 20}}}


def _go(robot, target, rpy, step_len, tol=0.004, settle=2, max_extra=60):
    """Straight-line Cartesian move to target [x,y,z] with per-step interpolation, then settle."""
    f = robot.now()
    start = np.array([float(f.tcp[0]), float(f.tcp[1]), float(f.tcp[2])])
    goal = np.array([float(v) for v in target])
    dist = float(np.linalg.norm(goal - start))
    n = max(1, int(math.ceil(dist / step_len)))
    used = 0
    for k in range(1, n + 1):
        p = start + (goal - start) * (k / n)
        robot.step(p[0], p[1], p[2], rpy[0], rpy[1], rpy[2], -1.0)
        used += 1
    ok = 0
    for _ in range(max_extra):
        f = robot.now()
        err = float(np.linalg.norm(np.array([float(f.tcp[0]), float(f.tcp[1]), float(f.tcp[2])]) - goal))
        if err < tol:
            ok += 1
            if ok >= settle:
                break
        robot.step(goal[0], goal[1], goal[2], rpy[0], rpy[1], rpy[2], -1.0)
        used += 1
    f = robot.now()
    err = float(np.linalg.norm(np.array([float(f.tcp[0]), float(f.tcp[1]), float(f.tcp[2])]) - goal))
    return used, err


def act_trace_pattern(robot, nodes, press_z=0.07):
    """Retrace node sequence [[x,y],...]: fly to hover above the first node, descend to press_z,
    draw straight segments node to node at press_z, then lift by HOVER. Returns errors and steps."""
    f = robot.now()
    rpy = (float(f.tcp[3]), float(f.tcp[4]), float(f.tcp[5]))
    hz = press_z + HOVER
    total = 0
    errs = []
    used, e = _go(robot, [nodes[0][0], nodes[0][1], hz], rpy, STEP_FAST)
    total += used
    used, e = _go(robot, [nodes[0][0], nodes[0][1], press_z], rpy, STEP_DRAW, settle=3)
    total += used
    errs.append(e)
    for nd in nodes[1:]:
        used, e = _go(robot, [nd[0], nd[1], press_z], rpy, STEP_DRAW, settle=3)
        total += used
        errs.append(e)
    used, e = _go(robot, [nodes[-1][0], nodes[-1][1], hz], rpy, STEP_DRAW)
    total += used
    return {"node_errors": errs, "steps": total, "n_nodes": len(nodes)}


def act_hold(robot, steps=10):
    """Hold the current pose for `steps` control steps."""
    f = robot.now()
    p = [float(v) for v in f.tcp]
    for _ in range(int(max(1, min(steps, 200)))):
        robot.step(p[0], p[1], p[2], p[3], p[4], p[5], -1.0)
    return {"held": int(steps)}

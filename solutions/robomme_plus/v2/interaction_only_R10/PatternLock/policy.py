"""PatternLock (RoboMME-Plus) policy.

The reset video shows the stick leaving a high home pose, descending onto the button lattice and
pressing a sequence of buttons. Execution again starts at the home pose. The policy:
  1. detects button centres from the front depth image (back-projected to world, top-surface band),
  2. snaps the low (pressing-height) part of the video TCP path to those buttons -> ordered node plan,
  3. flies above the first node, descends vertically to the observed pressing height and retraces
     the plan in straight segments at that height, then lifts.
"""

LOW_BAND = 0.012     # demo frames with z < min_z + LOW_BAND are pressing-height frames (m)
STEP_FAST = 0.015    # per-step advance for transit moves (m); exec phase is capped at ~450 steps
STEP_DRAW = 0.014    # per-step advance while drawing (m); long patterns need >3 m of drawing in <450 steps
BUDGET = 425         # execution steps assumed available (R001/R004 timeout at 433, R002/R003 end at 450)
ARRIVE_TOL = 0.0025  # xy settle tolerance on each node (m); video expert holds nodes within ~3 mm
DWELL_MIN = 3        # steps held on each node at least (video: button lights ~4-5 frames after arrival)
DWELL_MAX = 10       # steps held on each node at most unless it lights earlier (R007: lit 6-9 steps after settling)
DWELL_FIRST = 14     # first node: longer hold (R007 node 1 needed 9 steps; R005 left after 9 and stayed dark)
LIT_PX = 12          # red pixels in the 11x11 front patch meaning "lit" (video: lit 32-40, unlit 0-3)
PROBE_DZ = 0.01      # first-node height probe step (m)
PROBE_FLOOR = 0.008  # probe no lower than this above the button tops (m)
PROBE_DWELL = 6      # steps held at each probe height
PROBE_COST = 60      # steps the probe may cost
PRIMARY_VIDEO_WORLD = True  # press nodes at video-board world positions first (see CHANGELOG v8)
HOVER = 0.05         # height above pressing z used for the approach (m)
CLUSTER_R = 0.022    # radius for grouping top-surface points into one button (m)
STICK_DEPTH = 0.14   # wrist-depth pixels nearer than this (m) belong to the drawing stick (camera-rigid)
PRESS_MARGIN = 0.0   # TCP press height = median video pressing height minus this (m)
USE_TIP_COMP = True  # shift TCP targets by the measured video-vs-exec stick-tip offset (only hypothesis left, v10)
DWELL_SPEED = 0.0015 # video TCP speed (m/frame) below which the stick is considered stopped on a node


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


def _fit_lattice(cents):
    """Fit centre = o + i*a + j*b to button centres. Returns dict(o,a,b,ij,s,err) or None.

    Axis a is the lattice direction closest to world +x (rotation assumed < 45 deg); indices are
    shifted so the smallest i and j are 0 (needs the full board visible in the fitted frame).
    """
    if len(cents) < 4:
        return None
    C = np.array(cents, dtype=float)
    D = np.linalg.norm(C[:, None, :] - C[None, :, :], axis=2)
    np.fill_diagonal(D, 9.0)
    s = float(np.median(D.min(1)))
    angs = []
    for i in range(len(C)):
        for j in range(len(C)):
            if i != j and 0.8 * s < D[i, j] < 1.2 * s:
                v = C[j] - C[i]
                angs.append(math.atan2(v[1], v[0]))
    if not angs:
        return None
    A4 = np.array(angs) * 4.0
    th = math.atan2(float(np.sin(A4).mean()), float(np.cos(A4).mean())) / 4.0
    u = np.array([math.cos(th), math.sin(th)])
    v = np.array([-u[1], u[0]])
    o = C.mean(0)
    a, b = u * s, v * s
    I = J = None
    for _ in range(3):
        P = C - o
        M = np.array([[a[0], b[0]], [a[1], b[1]]])
        ij = np.linalg.solve(M, P.T).T
        I = np.round(ij[:, 0])
        J = np.round(ij[:, 1])
        A = np.stack([np.ones_like(I), I, J], 1)
        X = np.linalg.lstsq(A, C, rcond=None)[0]
        o, a, b = X[0], X[1], X[2]
    err = float(np.linalg.norm(A @ X - C, axis=1).max())
    i0, j0 = int(I.min()), int(J.min())
    o = o + i0 * a + j0 * b
    return {"o": [float(o[0]), float(o[1])], "a": [float(a[0]), float(a[1])], "b": [float(b[0]), float(b[1])],
            "ni": int(I.max()) - i0 + 1, "nj": int(J.max()) - j0 + 1,
            "s": float((np.linalg.norm(a) + np.linalg.norm(b)) / 2), "err": err}


def _lat_xy(L, i, j):
    return [L["o"][0] + i * L["a"][0] + j * L["b"][0], L["o"][1] + i * L["a"][1] + j * L["b"][1]]


def _shift(p, comp, res):
    return [p[0] + res[0] + comp[0], p[1] + res[1] + comp[1]]


def _lat_ij(L, p):
    M = np.array([[L["a"][0], L["b"][0]], [L["a"][1], L["b"][1]]])
    ij = np.linalg.solve(M, np.array([p[0] - L["o"][0], p[1] - L["o"][1]]))
    i, j = int(round(float(ij[0]))), int(round(float(ij[1])))
    q = _lat_xy(L, i, j)
    return i, j, math.hypot(p[0] - q[0], p[1] - q[1])


def _dwell_points(path):
    """Pressing-height TCP samples where the video stick is (nearly) stationary, in temporal order."""
    out = []
    for k in range(1, len(path) - 1):
        sp = math.hypot(path[k + 1][0] - path[k - 1][0], path[k + 1][1] - path[k - 1][1]) / 2
        if sp <= DWELL_SPEED:
            out.append(path[k])
    return out


def _tip_offset(frame):
    """World offset (stick tip - TCP) from the wrist depth: mean of the farthest 2% stick pixels.

    The stick is rigid with the wrist camera, so its pixels are the near ones (depth < STICK_DEPTH).
    RoboMME-Plus may give the execution robot a different (e.g. shorter) stick than the video robot.
    """
    d = getattr(frame, "wrist_depth", None)
    K = getattr(frame, "wrist_K", None)
    E = getattr(frame, "wrist_extrinsic", None)
    if d is None or K is None or E is None:
        return None
    d = np.asarray(d, dtype=float) / 1000.0
    K = np.asarray(K, dtype=float)
    E = np.asarray(E, dtype=float)
    m = (d > 0) & (d < STICK_DEPTH)
    if int(m.sum()) < 30:
        return None
    ys, xs = np.nonzero(m)
    dd = d[m]
    k = dd >= np.percentile(dd, 98)
    z = float(dd[k].mean())
    u = float(xs[k].mean())
    v = float(ys[k].mean())
    pc = np.array([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z])
    pw = E[:, :3].T @ (pc - E[:, 3])
    t = frame.tcp
    return [float(pw[0] - t[0]), float(pw[1] - t[1]), float(pw[2] - t[2])]


def _best_board(frames):
    best, zt = [], None
    for f in frames:
        b, z = _detect_buttons(f)
        if len(b) > len(best):
            best, zt = b, z
    return best, zt


def perceive_pattern(obs):
    """Measure the demonstrated pattern and map it onto the execution board.

    Video board and execution board may differ in position, rotation and spacing, so the pattern is
    stored as lattice indices [i,j] of the video board (stationary pressing points of the video TCP),
    then placed on the lattice fitted to the current (execution) board.
    Returns {"plan_ij", "plan" (exec world xy), "press_z", "source", "n_demo", diagnostics}.
    """
    demo = [f for f in obs.frames if f.phase == "demo"]
    execs = [f for f in obs.frames if f.phase != "demo"]
    out = {"plan_ij": [], "plan": [], "press_z": None, "source": "none", "n_demo": len(demo)}
    if not demo:
        return out
    db, dzt = _best_board([demo[0], demo[len(demo) // 2]])
    eb, ezt = _best_board(execs[-2:] if execs else [demo[0]])
    DL = _fit_lattice(db)
    EL = _fit_lattice(eb)
    zs = np.array([float(f.tcp[2]) for f in demo])
    zmin = float(zs.min())
    low = [f for f in demo if float(f.tcp[2]) < zmin + LOW_BAND]
    pz = float(np.median([float(f.tcp[2]) for f in low])) if low else 0.07
    out["board_z"] = ezt if ezt is not None else dzt
    if dzt is not None and ezt is not None:
        pz = pz + (ezt - dzt)
    d_off = None
    for f in (demo[0], demo[len(demo) // 2]):
        d_off = _tip_offset(f)
        if d_off is not None:
            break
    e_off = _tip_offset(execs[-1]) if execs else None
    if d_off is None or e_off is None:
        comp = [0.0, 0.0, 0.0]
    else:
        comp = [d_off[0] - e_off[0], d_off[1] - e_off[1], d_off[2] - e_off[2]]
    # Diagnostic only: R005 showed that placing the exec stick tip where the video tip was (TCP moved by
    # this compensation) lights nothing, while the video lights a button when the TCP itself rests on it.
    # The exec stick change is treated as visual; TCP targets are not compensated (USE_TIP_COMP = False).
    if not USE_TIP_COMP:
        comp = [0.0, 0.0, 0.0] if d_off is None or e_off is None else comp
        out["comp_measured"] = comp
        comp = [0.0, 0.0, 0.0]
    pz = pz + comp[2] - PRESS_MARGIN
    out["press_z"] = pz
    out["comp"] = comp
    path = [(float(f.tcp[0]), float(f.tcp[1])) for f in low]
    dw = _dwell_points(path)
    out["diag"] = "demo_btn=%d exec_btn=%d" % (len(db), len(eb))
    if DL is not None:
        ij = []
        rs = []
        for p in dw:
            i, j, d = _lat_ij(DL, p)
            if d < 0.45 * DL["s"] and 0 <= i < DL["ni"] and 0 <= j < DL["nj"]:
                q = _lat_xy(DL, i, j)
                if d < 0.008:
                    rs.append([p[0] - q[0], p[1] - q[1]])
                if not ij or ij[-1] != [i, j]:
                    ij.append([i, j])
        out["plan_ij"] = ij
        # mean video TCP residual from the button centre while stopped (kept in exec, small)
        res = [float(np.median([r[0] for r in rs])), float(np.median([r[1] for r in rs]))] if rs else [0.0, 0.0]
        if math.hypot(res[0], res[1]) > 0.006:
            res = [0.0, 0.0]
        out["res"] = res
        out["diag"] += " demo s=%.4f err=%.4f %dx%d" % (DL["s"], DL["err"], DL["ni"], DL["nj"])
        if EL is not None and len(ij) >= 2:
            out["diag"] += " exec s=%.4f err=%.4f %dx%d" % (EL["s"], EL["err"], EL["ni"], EL["nj"])
            out["plan_btn"] = [_lat_xy(EL, q[0], q[1]) for q in ij]
            out["plan"] = [_shift(_lat_xy(EL, q[0], q[1]), comp, res) for q in ij]
            out["alt_btn"] = [_lat_xy(DL, q[0], q[1]) for q in ij]
            out["alt"] = [_shift(_lat_xy(DL, q[0], q[1]), [0.0, 0.0, 0.0], res) for q in ij]
            out["lattice"] = [EL["o"], EL["a"], EL["b"]]
            out["lattice_n"] = EL["ni"] if EL["ni"] == EL["nj"] else 0
            out["res"] = res
            out["tip_comp"] = [comp[0], comp[1]]
            # Same board pose in video and execution -> identity first; otherwise the execution board may be
            # turned by a multiple of 90 deg that the symmetric button grid cannot reveal (R006/R008).
            same = (math.hypot(EL["o"][0] - DL["o"][0], EL["o"][1] - DL["o"][1]) < 0.01
                    and abs(EL["s"] - DL["s"]) < 0.004
                    and abs(math.atan2(EL["a"][1], EL["a"][0]) - math.atan2(DL["a"][1], DL["a"][0])) < 0.03)
            # v10: identity first in all cases (stick-tip compensation is the leading hypothesis); the turned
            # maps remain as red-feedback fallbacks if the first node stays dark.
            out["order"] = ["id", "r90", "r270", "r180"]
            out["same_board"] = bool(same)
            out["source"] = "lattice_map"
            return out
        if len(ij) >= 2:
            out["plan_btn"] = [_lat_xy(DL, q[0], q[1]) for q in ij]
            out["plan"] = [_shift(_lat_xy(DL, q[0], q[1]), comp, res) for q in ij]
            out["source"] = "demo_lattice"
            return out
    nodes = []
    for p in dw:
        if not nodes or math.hypot(p[0] - nodes[-1][0], p[1] - nodes[-1][1]) > 0.03:
            nodes.append([p[0], p[1]])
    if len(nodes) >= 2:
        out["plan"], out["source"] = [[q[0] + comp[0], q[1] + comp[1]] for q in nodes], "tcp_dwell"
    return out


def perceive_decide(obs, goal, memory, last):
    """Decide the next PatternLock action.

    First decision in the execution phase: extract the pattern (video-board lattice indices), map it
    to the execution board, store it in memory, then call act_trace_pattern once. Afterwards hold.
    """
    names = ("plan_ij", "plan", "lattice", "lattice_n", "res", "order", "press_z", "board_z", "source",
             "traced", "decisions")
    mem = {k: memory.get(k) for k in names}
    mem["decisions"] = int(mem["decisions"] or 0) + 1
    cur = obs.current
    if cur.phase == "demo":
        return {"memory": mem, "act": {"tool": "act_hold", "args": {"steps": 1}}}
    if not mem["plan"]:
        info = perceive_pattern(obs)
        if info["n_demo"] > 0:
            mem["plan_ij"] = info["plan_ij"]
            mem["plan"] = info["plan"]
            mem["lattice"] = info.get("lattice", [])
            mem["lattice_n"] = info.get("lattice_n", 0)
            mem["res"] = info.get("res", [0.0, 0.0])
            tc = info.get("tip_comp", [0.0, 0.0])
            mem["res"] = [mem["res"][0] + tc[0], mem["res"][1] + tc[1]]
            mem["order"] = info.get("order", ["id"])
            mem["press_z"] = info["press_z"]
            mem["board_z"] = info.get("board_z")
            c = info.get("comp_measured", info.get("comp", [0, 0, 0]))
            mem["source"] = info["source"] + " " + info.get("diag", "") + " tipcomp=%.4f,%.4f,%.4f" % (c[0], c[1], c[2])
    if mem["plan"] and not mem["traced"]:
        mem["traced"] = True
        pz = mem["press_z"] if mem["press_z"] is not None else 0.07
        bz = mem["board_z"] if mem["board_z"] is not None else 0.0168
        if mem["lattice"] and mem["plan_ij"]:
            return {"memory": mem, "act": {"tool": "act_trace_lattice", "args": {
                "plan_ij": mem["plan_ij"], "lattice": mem["lattice"], "n": mem["lattice_n"] or 0,
                "res": mem["res"] or [0.0, 0.0], "order": mem["order"] or ["id"], "press_z": pz,
                "button_z": bz}}}
        return {"memory": mem, "act": {"tool": "act_trace_pattern", "args": {
            "nodes": mem["plan"], "press_z": pz, "buttons": [], "button_z": bz}}}
    return {"memory": mem, "act": {"tool": "act_hold", "args": {"steps": 20}}}


def _xyz(f):
    return np.array([float(f.tcp[0]), float(f.tcp[1]), float(f.tcp[2])])


def _cmd(robot, p, rpy):
    robot.step(float(p[0]), float(p[1]), float(p[2]), rpy[0], rpy[1], rpy[2], -1.0)


def _sweep(robot, target, rpy, step_len):
    """Command a straight line from the current TCP to target at step_len per step (no settling)."""
    start = _xyz(robot.now())
    goal = np.array([float(v) for v in target])
    n = max(1, int(math.ceil(float(np.linalg.norm(goal - start)) / step_len)))
    for k in range(1, n + 1):
        _cmd(robot, start + (goal - start) * (k / n), rpy)
    return n


def _arrive(robot, target, rpy, tol, max_steps):
    """Keep commanding target until the TCP is within tol (xy) and 3 mm (z); returns steps, xy error."""
    goal = np.array([float(v) for v in target])
    used = 0
    while used < max_steps:
        e = _xyz(robot.now()) - goal
        if math.hypot(e[0], e[1]) < tol and abs(e[2]) < 0.003:
            break
        _cmd(robot, goal, rpy)
        used += 1
    e = _xyz(robot.now()) - goal
    return used, math.hypot(e[0], e[1])


def _lit(frame, btn, bz):
    """Red pixels in a small front-camera patch around the projected button top (video highlight colour)."""
    K = getattr(frame, "front_K", None)
    E = getattr(frame, "front_extrinsic", None)
    im = getattr(frame, "front_rgb", None)
    if K is None or E is None or im is None or btn is None:
        return 0
    K = np.asarray(K, dtype=float)
    E = np.asarray(E, dtype=float)
    pc = E[:, :3] @ np.array([btn[0], btn[1], bz]) + E[:, 3]
    if pc[2] <= 1e-6:
        return 0
    uv = K @ pc
    u, v = int(round(uv[0] / uv[2])), int(round(uv[1] / uv[2]))
    h, w = im.shape[0], im.shape[1]
    r = 5
    if u < r or v < r or u >= w - r or v >= h - r:
        return 0
    p = np.asarray(im[v - r:v + r + 1, u - r:u + r + 1], dtype=int)
    return int(((p[..., 0] > 150) & (p[..., 1] < 90) & (p[..., 2] < 90)).sum())


def _lit_any(frame, sets, k, bz):
    best = 0
    for bs in sets:
        if bs and k < len(bs):
            best = max(best, _lit(frame, bs[k], bz))
    return best


def _press(robot, target, z, rpy, tol, max_arrive, dwell, sets, k, bz, early=True):
    """Arrive on target at height z and dwell up to `dwell` steps; returns (steps, xy err, red px)."""
    used, e = _arrive(robot, [target[0], target[1], z], rpy, tol, max_arrive)
    best = 0
    for q in range(dwell):
        _cmd(robot, [target[0], target[1], z], rpy)
        used += 1
        best = max(best, _lit_any(robot.now(), sets, k, bz))
        if early and q + 1 >= DWELL_MIN and best >= LIT_PX:
            break
    return used, e, best


def act_trace_pattern(robot, nodes, press_z=0.07, buttons=None, button_z=0.0168, alt_nodes=None,
                      alt_buttons=None):
    """Retrace TCP node targets [[x,y],...] (primary plan): fly to hover above the first node, descend to
    press_z, sweep straight segments at press_z, settle on each node (<2.5 mm) and dwell until the button
    turns red (front camera patch at `buttons` or `alt_buttons` of that node) or DWELL_MAX steps.
    If the first node does not light, the same node of the alternative plan `alt_nodes` is tried, then
    lower heights; whichever lights is kept for the remaining nodes. A step budget keeps long patterns
    inside the ~450-step execution limit. Returns per-node errors, red counts, steps, chosen plan."""
    f = robot.now()
    rpy = (float(f.tcp[3]), float(f.tcp[4]), float(f.tcp[5]))
    sets = [buttons or [], alt_buttons or []]
    used = 0
    errs, lits = [], []
    probe_z = None
    frame_used = "primary"
    pts = [np.array([nd[0], nd[1]]) for nd in nodes]
    used += _sweep(robot, [nodes[0][0], nodes[0][1], press_z + HOVER], rpy, STEP_FAST)
    used += _sweep(robot, [nodes[0][0], nodes[0][1], press_z], rpy, STEP_DRAW)
    for k in range(len(nodes)):
        nd = nodes[k]
        if k > 0:
            used += _sweep(robot, [nd[0], nd[1], press_z], rpy, STEP_DRAW)
        rest = sum(float(np.linalg.norm(pts[q + 1] - pts[q])) for q in range(k, len(pts) - 1))
        need = rest / STEP_DRAW + (3 + DWELL_MIN) * (len(pts) - 1 - k) + 12
        slack = BUDGET - used - need
        tol = ARRIVE_TOL if slack > 20 else 0.004
        dmax = DWELL_MAX if slack > 40 else (DWELL_MIN if slack > 5 else 1)
        n, e, best = _press(robot, nd, press_z, rpy, tol, 15 if slack > 20 else 6, dmax, sets, k, button_z)
        used += n
        if k == 0 and best < LIT_PX and any(sets):
            if (alt_nodes and len(alt_nodes) == len(nodes) and slack > 50
                    and math.hypot(alt_nodes[0][0] - nd[0], alt_nodes[0][1] - nd[1]) > 0.01):
                a0 = alt_nodes[0]
                used += _sweep(robot, [a0[0], a0[1], press_z], rpy, STEP_DRAW)
                n, e2, b2 = _press(robot, a0, press_z, rpy, tol, 15, DWELL_MAX + 2, sets, k, button_z)
                used += n
                if b2 >= LIT_PX:
                    frame_used = "alternative"
                    nodes = alt_nodes
                    pts = [np.array([q2[0], q2[1]]) for q2 in nodes]
                    best, e, nd = b2, e2, a0
                else:
                    used += _sweep(robot, [nd[0], nd[1], press_z], rpy, STEP_DRAW)
            if best < LIT_PX and slack > PROBE_COST + 20:
                z = press_z
                while best < LIT_PX and z - PROBE_DZ >= button_z + PROBE_FLOOR:
                    z -= PROBE_DZ
                    n, e, best = _press(robot, nd, z, rpy, tol, 10, PROBE_DWELL, sets, k, button_z)
                    used += n
                if best >= LIT_PX:
                    probe_z = z
                    press_z = z
                else:
                    used += _sweep(robot, [nd[0], nd[1], press_z], rpy, STEP_DRAW)
        errs.append(round(e, 4))
        lits.append(best)
    used += _sweep(robot, [nodes[-1][0], nodes[-1][1], press_z + HOVER], rpy, STEP_DRAW)
    return {"node_errors": errs, "lit": lits, "steps": used, "n_nodes": len(nodes), "probe_z": probe_z,
            "press_z": press_z, "plan_used": frame_used}


def _tf(name, i, j, n):
    if name == "r90":
        return n - 1 - j, i
    if name == "r180":
        return n - 1 - i, n - 1 - j
    if name == "r270":
        return j, n - 1 - i
    return i, j


def act_trace_lattice(robot, plan_ij, lattice, n, res, order, press_z=0.07, button_z=0.0168):
    """Press the demonstrated lattice nodes plan_ij [[i,j],...] on the execution board lattice
    [[ox,oy],[ax,ay],[bx,by]] (n x n, n=0 if not square), TCP at node + res, height press_z.

    The board's 90-degree orientation is ambiguous, so candidate index maps `order` (subset of
    id/r90/r180/r270) are kept while the pressed nodes keep lighting. At each node the first remaining
    candidate's target is pressed (arrive <2.5 mm, dwell until the button turns red); a dark target
    removes every candidate mapping that node there and the next candidate is tried. Movement between
    nodes is a straight sweep at press_z. Returns chosen mapping, red counts and steps."""
    f = robot.now()
    rpy = (float(f.tcp[3]), float(f.tcp[4]), float(f.tcp[5]))
    o, a, b = lattice[0], lattice[1], lattice[2]
    cands = [c for c in order if c == "id" or (n and c in ("r90", "r180", "r270"))] or ["id"]

    def pos(c, k):
        i, j = _tf(c, int(plan_ij[k][0]), int(plan_ij[k][1]), int(n))
        return [o[0] + i * a[0] + j * b[0], o[1] + i * a[1] + j * b[1]]

    def tgt(c, k):
        q = pos(c, k)
        return [q[0] + res[0], q[1] + res[1]]

    used = 0
    lits, tries = [], []
    t0 = tgt(cands[0], 0)
    used += _sweep(robot, [t0[0], t0[1], press_z + HOVER], rpy, STEP_FAST)
    used += _sweep(robot, [t0[0], t0[1], press_z], rpy, STEP_DRAW)
    confirmed = False
    for k in range(len(plan_ij)):
        lit_here = 0
        while True:
            c = cands[0]
            t = tgt(c, k)
            used += _sweep(robot, [t[0], t[1], press_z], rpy, STEP_DRAW)
            pts = [np.array(tgt(c, q)) for q in range(k, len(plan_ij))]
            rest = sum(float(np.linalg.norm(pts[q + 1] - pts[q])) for q in range(len(pts) - 1))
            need = rest / STEP_DRAW + (3 + DWELL_MIN) * (len(pts) - 1) + 12
            slack = BUDGET - used - need
            tol = ARRIVE_TOL if slack > 20 else 0.004
            dwell = DWELL_FIRST if (k == 0 and c == cands[0] and not tries) else DWELL_MAX + (2 if len(cands) > 1 else 0)
            if slack <= 40:
                dwell = DWELL_MIN if slack > 5 else 1
            n_used, e, best = _press(robot, t, press_z, rpy, tol, 15 if slack > 20 else 6, dwell,
                                     [[pos(c, k)]], 0, button_z)
            used += n_used
            tries.append([c, k, best])
            if best >= LIT_PX:
                lit_here = best
                same = [d for d in cands if math.hypot(pos(d, k)[0] - pos(c, k)[0], pos(d, k)[1] - pos(c, k)[1]) < 0.01]
                cands = same
                confirmed = True
                break
            other = [d for d in cands if math.hypot(pos(d, k)[0] - pos(c, k)[0], pos(d, k)[1] - pos(c, k)[1]) >= 0.01]
            # keep searching only while unconfirmed, other mappings remain and the budget allows a retry
            if confirmed or not other or slack < 60:
                break
            cands = other
        lits.append(lit_here)
    t = tgt(cands[0], len(plan_ij) - 1)
    used += _sweep(robot, [t[0], t[1], press_z + HOVER], rpy, STEP_DRAW)
    return {"mapping": cands[0], "lit": lits, "tries": tries[:20], "steps": used}


def act_hold(robot, steps=10):
    """Hold the current pose for `steps` control steps."""
    f = robot.now()
    p = [float(v) for v in f.tcp]
    for _ in range(int(max(1, min(steps, 200)))):
        robot.step(p[0], p[1], p[2], p[3], p[4], p[5], -1.0)
    return {"held": int(steps)}

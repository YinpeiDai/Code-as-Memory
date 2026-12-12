"""PatternLock (RoboMME-Plus) policy.

Video phase: the stick (tip == native TCP) visits a sequence of buttons on a 5x5 lattice.
Execution phase (Plus): the button lattice is rotated / rescaled / shifted and the drawing
stick is re-mounted on the gripper (tilted, different length). The policy
  1. reads the demonstrated node sequence as lattice indices (TCP dwell points snapped to the
     lattice measured from the first video frame's front depth),
  2. measures the execution lattice from the first execution frame's front depth,
  3. measures the stick tip (tool frame) from the wrist depth at the execution start,
  4. tilts the hand so the stick is vertical and moves the stick TIP over each node in order
     (same tip height as in the video), dwelling until the button turns red in the wrist view;
     a small local search corrects residual tip-offset errors and the found correction is
     carried to the next nodes through memory.
"""

STICK_MAX_DEPTH = 250          # mm; wrist-depth pixels closer than this are the robot's own stick
TIP_CORR = (-0.0021, 0.0053, 0.0012)   # visible-surface -> stick-axis tip correction (tool frame, m)
PIVOT = (0.004, 0.003, -0.092)         # approx. stick mount point in tool frame (m), used for the axis
NOMINAL_TIP = (0.0, 0.0, 0.0)          # video-phase stick tip == native TCP
MAX_TILT = 0.80                        # rad, cap on stick-vertical correction
BTN_ZMIN, BTN_ZMAX = 0.006, 0.05       # button-top height window in world z (m)
HOVER = 0.15                           # m above dwell height for the approach
CRUISE = 0.009                         # m per control step along segments
DESCEND = 0.006                        # m per control step for the vertical descent
ANG_STEP = 0.03                        # rad per control step for orientation changes
RED_LIT = 0.2                          # red fraction in a button patch => lit
SEARCH_RADII = (0.004, 0.008)


# ----------------------------------------------------------------------------- geometry

def _rpy2R(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def _R2rpy(R):
    p = math.asin(max(-1.0, min(1.0, -float(R[2, 0]))))
    r = math.atan2(float(R[2, 1]), float(R[2, 2]))
    y = math.atan2(float(R[1, 0]), float(R[0, 0]))
    return [r, p, y]


def _rotvec2R(w):
    w = np.asarray(w, dtype=float)
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * Kx + (1 - math.cos(th)) * (Kx @ Kx)


def _R2rotvec(R):
    c = max(-1.0, min(1.0, (float(np.trace(R)) - 1.0) / 2.0))
    th = math.acos(c)
    if th < 1e-9:
        return np.zeros(3)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * math.sin(th))
    return v * th


def _cmd_rpy(rpy):
    """Roll near +-pi is sent in the expert's [0, 2pi) convention to stay continuous."""
    r, p, y = float(rpy[0]), float(rpy[1]), float(rpy[2])
    if r < -math.pi / 2:
        r += 2 * math.pi
    return [r, p, y]


def _backproject(depth, K, E, mask):
    v, u = np.nonzero(mask)
    z = depth[v, u].astype(float) / 1000.0
    K = np.asarray(K, dtype=float)
    E = np.asarray(E, dtype=float)
    x = (u - K[0, 2]) / K[0, 0] * z
    y = (v - K[1, 2]) / K[1, 1] * z
    pc = np.stack([x, y, z], 1)
    pw = (pc - E[:, 3]) @ E[:, :3]
    return pw, u, v


def _project(K, E, p):
    E = np.asarray(E, dtype=float)
    K = np.asarray(K, dtype=float)
    pc = E[:, :3] @ np.asarray(p, dtype=float) + E[:, 3]
    if pc[2] <= 1e-6:
        return None
    uv = K @ pc
    return (float(uv[0] / uv[2]), float(uv[1] / uv[2]), float(pc[2]))


# ----------------------------------------------------------------------------- perception

def _cluster(pts, r=0.03):
    cs = []
    ns = []
    for p in pts:
        if cs:
            C = np.array(cs) / np.array(ns)[:, None]
            d = np.linalg.norm(C - p, axis=1)
            k = int(np.argmin(d))
            if d[k] < r:
                cs[k] = cs[k] + p
                ns[k] += 1
                continue
        cs.append(p.copy())
        ns.append(1)
    return [(cs[k] / ns[k], ns[k]) for k in range(len(cs))]


def _lattice(frame):
    """Fit origin o, axis vectors u, v (xy, m) of the button lattice from one frame's front depth."""
    d = getattr(frame, "front_depth", None)
    K = getattr(frame, "front_K", None)
    E = getattr(frame, "front_extrinsic", None)
    if d is None or K is None or E is None:
        return None
    d = np.asarray(d)
    pw, _, _ = _backproject(d, K, E, d > 0)
    m = (pw[:, 2] > BTN_ZMIN) & (pw[:, 2] < BTN_ZMAX) & (pw[:, 0] > -0.5) & (pw[:, 0] < 0.4) & (np.abs(pw[:, 1]) < 0.6)
    pts = pw[m]
    if len(pts) < 30:
        return None
    cl = [c for c in _cluster(pts) if c[1] >= 3]
    if len(cl) < 4:
        return None
    B = np.array([c[0] for c in cl])
    XY = B[:, :2]
    D = np.linalg.norm(XY[:, None] - XY[None], axis=2)
    D[D < 1e-9] = 9.0
    nn = D.min(1)
    s0 = float(np.median(nn))
    keep = np.array([np.sum((D[k] > 0.8 * s0) & (D[k] < 1.25 * s0)) >= 1 for k in range(len(XY))])
    B, XY = B[keep], XY[keep]
    if len(XY) < 4:
        return None
    D = np.linalg.norm(XY[:, None] - XY[None], axis=2)
    vecs = []
    for a in range(len(XY)):
        for b in range(len(XY)):
            if a != b and 0.8 * s0 < D[a, b] < 1.25 * s0:
                vecs.append(XY[b] - XY[a])
    vecs = np.array(vecs)
    ang = np.arctan2(vecs[:, 1], vecs[:, 0])
    th = math.atan2(float(np.sin(4 * ang).mean()), float(np.cos(4 * ang).mean())) / 4.0
    u0 = s0 * np.array([math.cos(th), math.sin(th)])
    v0 = s0 * np.array([-math.sin(th), math.cos(th)])
    c = XY.mean(0)
    ij = np.round(np.linalg.solve(np.stack([u0, v0], 1), (XY - c).T).T)
    ij = ij - ij.min(0)
    A = np.concatenate([np.ones((len(XY), 1)), ij], 1)
    sol = np.linalg.lstsq(A, XY, rcond=None)[0]
    res = np.linalg.norm(A @ sol - XY, axis=1)
    dims = (ij.max(0) + 1).astype(int)
    return {"o": [float(sol[0, 0]), float(sol[0, 1])], "u": [float(sol[1, 0]), float(sol[1, 1])],
            "v": [float(sol[2, 0]), float(sol[2, 1])], "z": float(np.median(B[:, 2])),
            "n": int(len(XY)), "dims": [int(dims[0]), int(dims[1])], "res": float(res.max()),
            "theta": float(th), "spacing": s0}


def _node_xy(lat, i, j):
    return [lat["o"][0] + i * lat["u"][0] + j * lat["v"][0], lat["o"][1] + i * lat["u"][1] + j * lat["v"][1]]


def _frac_ij(lat, xy):
    M = np.array([[lat["u"][0], lat["v"][0]], [lat["u"][1], lat["v"][1]]])
    return np.linalg.solve(M, np.array([xy[0] - lat["o"][0], xy[1] - lat["o"][1]]))


def _stick(frame):
    """Stick tip (tool frame) and axis from the wrist depth while the hand is high above the table."""
    d = getattr(frame, "wrist_depth", None)
    K = getattr(frame, "wrist_K", None)
    E = getattr(frame, "wrist_extrinsic", None)
    if d is None or K is None or E is None:
        return None
    d = np.asarray(d)
    m = (d > 0) & (d < STICK_MAX_DEPTH)
    if int(m.sum()) < 30:
        return None
    pw, u, v = _backproject(d, K, E, m)
    tcp = [float(x) for x in frame.tcp]
    Rt = _rpy2R(tcp[3], tcp[4], tcp[5])
    Q = (pw - np.array(tcp[:3])) @ Rt
    zt = float(np.percentile(Q[:, 2], 99.5))
    sel = Q[:, 2] > zt - 0.004
    tip = Q[sel].mean(0) + np.array(TIP_CORR)
    h, w = d.shape[0], d.shape[1]
    us, vs = u[sel], v[sel]
    clipped = bool(np.any((us <= 0) | (us >= w - 1) | (vs <= 0)))
    ax = tip - np.array(PIVOT)
    L = float(np.linalg.norm(ax))
    axis = ax / L if L > 0.012 else np.array([0.0, 0.0, 1.0])
    return {"tip": [float(x) for x in tip], "axis": [float(x) for x in axis], "n": int(m.sum()),
            "clipped": clipped, "extent": float(Q[:, 2].max() - Q[:, 2].min())}


def _demo_pattern(demo, lat, tip_tool):
    """Ordered lattice indices where the video stick tip dwelt (pass-through nodes are excluded).

    Low frames are grouped into visits of the nearest lattice node (within 0.3 lattice units);
    a visit counts as a pattern node when the tip was slow (< 1.5 mm per control step) for at
    least 3 control steps (frame-rate independent via the frame step counter).
    Returns (index sequence, world xy of those nodes, median dwell tip height).
    """
    if not demo:
        return [], [], None
    tips, steps = [], []
    for f in demo:
        t = [float(x) for x in f.tcp]
        tips.append(np.array(t[:3]) + _rpy2R(t[3], t[4], t[5]) @ np.array(tip_tool))
        try:
            steps.append(float(f.step))
        except (TypeError, ValueError):
            steps.append(float(len(steps)))
    tips = np.array(tips)
    n = len(tips)
    zlow = float(tips[:, 2].min())
    low = tips[:, 2] < zlow + 0.012
    slow_w = np.zeros(n)
    for k in range(1, n):
        ds = max(1.0, steps[k] - steps[k - 1])
        if float(np.linalg.norm(tips[k] - tips[k - 1])) / ds < 0.0015:
            slow_w[k] = ds
    seq, world, zs = [], [], []
    if lat is not None:
        keys = []
        for k in range(n):
            key = None
            if low[k]:
                f = _frac_ij(lat, tips[k, :2])
                r = np.round(f)
                if float(np.max(np.abs(f - r))) <= 0.3:
                    key = (int(r[0]), int(r[1]))
            keys.append(key)
        k = 0
        while k < n:
            if keys[k] is None:
                k += 1
                continue
            j = k
            while j + 1 < n and keys[j + 1] == keys[k]:
                j += 1
            dwell = float(slow_w[k:j + 1].sum())
            if dwell >= 3:
                key = [keys[k][0], keys[k][1]]
                sl = [q for q in range(k, j + 1) if slow_w[q] > 0]
                zs.append(float(np.median(tips[sl, 2])))
                if not seq or seq[-1] != key:
                    seq.append(key)
                    world.append(_node_xy(lat, key[0], key[1]))
            k = j + 1
    else:
        k = 0
        while k < n:
            if low[k] and slow_w[k] > 0:
                j = k
                while j + 1 < n and low[j + 1] and slow_w[j + 1] > 0:
                    j += 1
                if float(slow_w[k:j + 1].sum()) >= 3:
                    p = tips[k:j + 1].mean(0)
                    zs.append(float(p[2]))
                    q = [float(p[0]), float(p[1])]
                    if world and math.hypot(q[0] - world[-1][0], q[1] - world[-1][1]) < 0.03:
                        world[-1] = q          # later (settled) dwell at the same place
                    else:
                        world.append(q)
                k = j + 1
            else:
                k += 1
    tip_z = float(np.median(zs)) if zs else None
    return seq, world, tip_z


def _target_orientation(rpy_now, axis_tool):
    """Minimal rotation of the current hand pose that makes the stick axis point straight down."""
    R0 = _rpy2R(*rpy_now)
    d0 = R0 @ np.asarray(axis_tool, dtype=float)
    d0 = d0 / np.linalg.norm(d0)
    down = np.array([0.0, 0.0, -1.0])
    k = np.cross(d0, down)
    s = float(np.linalg.norm(k))
    ang = math.atan2(s, float(np.dot(d0, down)))
    if s < 1e-9:
        return [float(x) for x in rpy_now], 0.0
    ang_c = min(ang, MAX_TILT)
    Rm = _rotvec2R(k / s * ang_c)
    return _R2rpy(Rm @ R0), float(ang)


def perceive_scene(obs):
    """Measure everything the trace needs from the current observations.

    Returns {"plan": [[i,j],...] demonstrated lattice nodes, "plan_world": [[x,y],...] video dwell
    points, "demo_lattice", "exec_lattice", "stick", "tip_z_demo", "n_demo", "has_exec"}.
    """
    demo = [f for f in obs.frames if f.phase == "demo"]
    execs = [f for f in obs.frames if f.phase != "demo"]
    out = {"plan": [], "plan_world": [], "demo_lattice": None, "exec_lattice": None, "stick": None,
           "tip_z_demo": None, "n_demo": len(demo), "has_exec": bool(execs)}
    if demo:
        lat_d = _lattice(demo[0])
        out["demo_lattice"] = lat_d
        st_d = _stick(demo[0])
        tip_d = NOMINAL_TIP
        if st_d is not None and not st_d["clipped"] and abs(st_d["tip"][2]) < 0.15:
            tip_d = st_d["tip"]
        seq, world, tz = _demo_pattern(demo, lat_d, tip_d)
        out["plan"], out["plan_world"], out["tip_z_demo"] = seq, world, tz
    if execs:
        f = execs[0]
        out["exec_lattice"] = _lattice(f)
        out["stick"] = _stick(f) if float(f.tcp[2]) > 0.3 else None
    return out


def _parse_offset(last):
    """Read "found_offset": [dx, dy] from the previous act result text."""
    if not isinstance(last, str):
        return None
    k = last.find('"found_offset": [')
    if k < 0:
        return None
    s = last[k + len('"found_offset": ['):]
    e = s.find("]")
    if e < 0:
        return None
    parts = s[:e].split(",")
    if len(parts) != 2:
        return None
    try:
        return [float(parts[0]), float(parts[1])]
    except ValueError:
        return None


FIELDS = ("plan", "plan_world", "tip_dz", "targets", "buttons", "rpy", "tip", "correction",
          "progress", "stage", "decisions", "lit_count", "miss_count", "notes")


def perceive_decide(obs, goal, memory, last):
    """Decide the next PatternLock action.

    While video frames are present: store the demonstrated node sequence (lattice indices), the
    raw dwell points and the video tip height above the buttons. With the first execution frame:
    measure the execution lattice and the re-mounted stick, store per-node tip targets, the
    stick-vertical hand orientation and the tool-frame tip; visit node 0 with an approach from
    above, then one node per decision with act_visit (chunks if decisions run short). Then hold.
    """
    mem = {k: memory.get(k) for k in FIELDS}
    mem["decisions"] = int(mem["decisions"] or 0) + 1
    if mem["stage"] is None:
        mem["stage"] = "init"
    if mem["progress"] is None:
        mem["progress"] = 0
    if mem["correction"] is None:
        mem["correction"] = [0.0, 0.0]
    if mem["notes"] is None:
        mem["notes"] = ""
    if mem["lit_count"] is None:
        mem["lit_count"] = 0
    if mem["miss_count"] is None:
        mem["miss_count"] = 0
    cur = obs.current
    if mem["stage"] == "init":
        info = perceive_scene(obs)
        if info["n_demo"] > 0 and not mem["plan"] and not mem["plan_world"]:
            mem["plan"] = info["plan"]
            mem["plan_world"] = info["plan_world"]
            lat_d = info["demo_lattice"]
            if info["tip_z_demo"] is not None:
                mem["tip_dz"] = info["tip_z_demo"] - (lat_d["z"] if lat_d is not None else 0.015)
            mem["notes"] = "video: n=%d plan=%s dz=%s lat=%s" % (
                info["n_demo"], info["plan"], mem["tip_dz"], None if lat_d is None else lat_d["dims"])
        if cur.phase == "demo" or not info["has_exec"]:
            return {"memory": mem, "act": {"tool": "act_hold", "args": {"steps": 1}}}
        lat_e = info["exec_lattice"]
        dz = mem["tip_dz"] if mem["tip_dz"] is not None else 0.055
        targets, buttons = [], []
        if lat_e is not None and mem["plan"]:
            for ij in mem["plan"]:
                xy = _node_xy(lat_e, ij[0], ij[1])
                targets.append([xy[0], xy[1], lat_e["z"] + dz])
                buttons.append([xy[0], xy[1], lat_e["z"]])
        elif mem["plan_world"]:
            bz = lat_e["z"] if lat_e is not None else 0.015
            for p in mem["plan_world"]:
                targets.append([p[0], p[1], bz + dz])
                buttons.append([p[0], p[1], bz])
        st = info["stick"]
        rpy_now = [float(cur.tcp[3]), float(cur.tcp[4]), float(cur.tcp[5])]
        if st is not None:
            tip = st["tip"]
            rpy, tilt = _target_orientation(rpy_now, st["axis"])
        else:
            tip = list(NOMINAL_TIP)
            rpy, tilt = rpy_now, 0.0
        mem["targets"], mem["buttons"], mem["tip"], mem["rpy"] = targets, buttons, tip, rpy
        mem["notes"] = mem["notes"] + " | exec lat=%s stick=%s tilt=%.3f" % (
            None if lat_e is None else [lat_e["dims"], round(lat_e["theta"], 3), round(lat_e["spacing"], 4)],
            None if st is None else [[round(x, 4) for x in st["tip"]], st["clipped"]], tilt)
        mem["stage"] = "trace"
        mem["progress"] = 0
        if not targets:
            mem["stage"] = "done"
            return {"memory": mem, "act": {"tool": "act_hold", "args": {"steps": 5}}}
    else:
        off = _parse_offset(last)
        if off is not None:
            mem["correction"] = [float(mem["correction"][0]) + off[0], float(mem["correction"][1]) + off[1]]
        if isinstance(last, str) and last.startswith("act_visit"):
            mem["lit_count"] = int(mem["lit_count"]) + last.count("[true,")
            mem["miss_count"] = int(mem["miss_count"]) + last.count("[false,")
    if mem["stage"] == "trace":
        k = int(mem["progress"])
        n = len(mem["targets"])
        if k < n:
            left = max(1, 40 - mem["decisions"])
            chunk = max(1, int(math.ceil((n - k) / float(left))))
            idx = list(range(k, min(n, k + chunk)))
            c = mem["correction"]
            tips = [[mem["targets"][i][0] + c[0], mem["targets"][i][1] + c[1], mem["targets"][i][2]] for i in idx]
            btns = [[mem["buttons"][i][0] + c[0], mem["buttons"][i][1] + c[1], mem["buttons"][i][2]] for i in idx]
            mem["progress"] = idx[-1] + 1
            if mem["progress"] >= n:
                mem["stage"] = "done"
            return {"memory": mem, "act": {"tool": "act_visit", "args": {
                "tips": tips, "buttons": btns, "rpy": mem["rpy"], "tip_tool": mem["tip"],
                "approach": k == 0, "search": k == 0 or int(mem["lit_count"]) > 0}}}
        mem["stage"] = "done"
    return {"memory": mem, "act": {"tool": "act_hold", "args": {"steps": 20}}}


# ----------------------------------------------------------------------------- control

def _step(robot, p, rpy):
    r = _cmd_rpy(rpy)
    try:
        robot.step(float(p[0]), float(p[1]), float(p[2]), r[0], r[1], r[2], -1.0)
        return True
    except Exception:
        return False


def _tcp_for_tip(tip_world, R, tip_tool):
    return np.asarray(tip_world, dtype=float) - R @ np.asarray(tip_tool, dtype=float)


def _measured_tip(robot, tip_tool):
    f = robot.now()
    t = [float(x) for x in f.tcp]
    return np.array(t[:3]) + _rpy2R(t[3], t[4], t[5]) @ np.asarray(tip_tool, dtype=float)


def _move(robot, p_goal, rpy_goal, lin_step, budget):
    """Interpolate from the measured pose to (p_goal, rpy_goal); returns steps used and failures."""
    f = robot.now()
    t = [float(x) for x in f.tcp]
    p0 = np.array(t[:3])
    R0 = _rpy2R(t[3], t[4], t[5])
    R1 = _rpy2R(*rpy_goal)
    w = _R2rotvec(R1 @ R0.T)
    dist = float(np.linalg.norm(np.asarray(p_goal) - p0))
    n = max(1, int(math.ceil(max(dist / lin_step, float(np.linalg.norm(w)) / ANG_STEP))))
    n = min(n, budget)
    used, fails = 0, 0
    for k in range(1, n + 1):
        s = k / float(n)
        p = p0 + (np.asarray(p_goal) - p0) * s
        rpy = _R2rpy(_rotvec2R(w * s) @ R0)
        if not _step(robot, p, rpy):
            fails += 1
            if fails > 5:
                break
        used += 1
    return used, fails


def _red_at(frame, xyz):
    best = 0.0
    for cam in ("wrist", "front"):
        im = getattr(frame, cam + "_rgb", None)
        K = getattr(frame, cam + "_K", None)
        E = getattr(frame, cam + "_extrinsic", None)
        if im is None or K is None or E is None:
            continue
        pr = _project(K, E, xyz)
        if pr is None:
            continue
        u, v, dep = pr
        h, w = im.shape[0], im.shape[1]
        ui, vi = int(round(u)), int(round(v))
        if ui < 0 or vi < 0 or ui >= w or vi >= h:
            continue
        rad = max(2, int(0.008 * float(np.asarray(K)[0, 0]) / max(dep, 0.05)))
        p = np.asarray(im[max(0, vi - rad):vi + rad + 1, max(0, ui - rad):ui + rad + 1]).astype(int)
        if p.size == 0:
            continue
        red = (p[..., 0] > 150) & (p[..., 1] < 90) & (p[..., 2] < 90)
        best = max(best, float(red.mean()))
    return best


def _settle(robot, p_goal, rpy, tip_goal, tip_tool, button, max_steps, dwell_after_lit=2, calm_needed=None):
    """Hold the goal until the button looks lit (or calm_needed settled steps); returns (lit, steps, tip_error)."""
    used = 0
    calm = 0
    lit = False
    prev = _measured_tip(robot, tip_tool)
    while used < max_steps:
        _step(robot, p_goal, rpy)
        used += 1
        tip = _measured_tip(robot, tip_tool)
        err = float(np.linalg.norm(tip[:2] - np.asarray(tip_goal[:2])))
        spd = float(np.linalg.norm(tip - prev))
        prev = tip
        calm = calm + 1 if (err < 0.004 and spd < 0.0015) else 0
        if _red_at(robot.now(), button) > RED_LIT:
            lit = True
            break
        if calm_needed is not None and calm >= calm_needed:
            break
    for _ in range(dwell_after_lit if lit else 0):
        _step(robot, p_goal, rpy)
        used += 1
    tip = _measured_tip(robot, tip_tool)
    return lit, used, float(np.linalg.norm(tip[:2] - np.asarray(tip_goal[:2])))


def _visit_one(robot, tip_goal, button, R, rpy, tip_tool, approach, search):
    used = 0
    tip_goal = np.asarray(tip_goal, dtype=float)
    p_goal = _tcp_for_tip(tip_goal, R, tip_tool)
    if float(_measured_tip(robot, tip_tool)[2]) - float(tip_goal[2]) > 0.05:
        approach = True            # still high (e.g. an earlier action failed): come down vertically
    if approach:
        hov = p_goal + np.array([0.0, 0.0, HOVER])
        u, _ = _move(robot, hov, rpy, 0.012, 400)
        used += u
        for _ in range(15):
            _step(robot, hov, rpy)
            used += 1
        u, _ = _move(robot, p_goal, rpy, DESCEND, 200)
        used += u
    else:
        u, _ = _move(robot, p_goal, rpy, CRUISE, 600)
        used += u
    lit, u, err = _settle(robot, p_goal, rpy, tip_goal, tip_tool, button, 30 if search else 40,
                          calm_needed=None if search else 12)
    used += u
    found = [0.0, 0.0]
    if not lit and search:
        for r in SEARCH_RADII:
            for a in range(8):
                ang = a * math.pi / 4.0
                d = np.array([r * math.cos(ang), r * math.sin(ang), 0.0])
                g = tip_goal + d
                pg = _tcp_for_tip(g, R, tip_tool)
                u, _ = _move(robot, pg, rpy, 0.004, 10)
                used += u
                lit, u, err = _settle(robot, pg, rpy, g, tip_tool, button, 12)
                used += u
                if lit:
                    found = [float(d[0]), float(d[1])]
                    break
            if lit:
                break
        if not lit:
            u, _ = _move(robot, p_goal, rpy, 0.004, 10)
            used += u
            lit, u, err = _settle(robot, p_goal, rpy, tip_goal, tip_tool, button, 10)
            used += u
    return {"lit": lit, "steps": used, "tip_err": err, "offset": found}


def act_visit(robot, tips, buttons, rpy, tip_tool, approach=False, search=True):
    """Move the stick TIP to each target [x,y,z] in order with the hand at orientation rpy.

    tip_tool is the tip position in the TCP frame. approach=True first rotates and moves the hand
    above the first target and descends vertically. At each node it dwells until the button at
    `buttons[k]` turns red (wrist/front view); if search, an unlit node triggers a +-4/8 mm ring
    search, otherwise it only dwells 12 settled steps.
    Returns per-node lit flags, steps and the summed "found_offset" [dx, dy] (m).
    """
    R = _rpy2R(*rpy)
    res = []
    total = [0.0, 0.0]
    steps = 0
    for k in range(len(tips)):
        r = _visit_one(robot, [tips[k][0] + total[0], tips[k][1] + total[1], tips[k][2]],
                       [buttons[k][0] + total[0], buttons[k][1] + total[1], buttons[k][2]],
                       R, rpy, tip_tool, approach and k == 0, search)
        total = [total[0] + r["offset"][0], total[1] + r["offset"][1]]
        steps += r["steps"]
        res.append([bool(r["lit"]), round(r["tip_err"], 4)])
    return {"nodes": res, "steps": steps, "found_offset": [round(total[0], 4), round(total[1], 4)]}


def act_hold(robot, steps=10):
    """Hold the current pose for `steps` control steps (gripper closed)."""
    f = robot.now()
    p = [float(v) for v in f.tcp]
    for _ in range(int(max(1, min(int(steps), 200)))):
        _step(robot, p[:3], p[3:])
    return {"held": int(steps)}

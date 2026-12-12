"""PatternLock (RoboMME-Plus) policy.

Video phase: the instruction video shows a stick-tip pattern over a 5x5 button lattice.
Execution phase: the lattice may be rotated / rescaled / moved and the drawing stick may be
mounted with a different length and angle. The policy therefore
  1. detects the button lattice in the first video frame and in the first execution frame
     (front RGB-D back-projection, top-surface centroids, lattice indexing),
  2. fits a flat-ended cylinder (the stick) to wrist-depth points to get the tip position and
     stick axis in the tool frame (video and execution separately),
  3. extracts the pattern as the ordered lattice indices where the video stick tip dwells
     (cross-checked by the order in which buttons light red),
  4. maps indices to the execution lattice, orients the hand so the stick points straight down,
     and moves the stick tip over each node at a constant hover height, dwelling at each node.
"""

ROT_R = 0.0085          # stick radius (m) measured from the standard stick in the video
HOVER = 0.0535          # tip height above button tops while pressing (expert: 0.0697 - 0.0162)
APPROACH = 0.05         # extra height above hover for the descent onto the first node
SPEED = 0.007           # tip advance per control step while tracing (expert peak 0.006-0.008)
DESCENT_SPEED = 0.01    # tip advance per control step while descending from home
FINAL_DESCENT = 0.005   # tip speed for the last 5 cm onto the first node
DWELL = 10              # control steps held on each node after arriving (expert ~9-12)
SETTLE_TOL = 0.0025     # measured tip error (m) that counts as arrived
DWELL_SPEED = 0.0015    # video tip speed (m/step) under which the stick is dwelling
MAX_TILT = math.radians(55.0)
BUTTON_BIAS = (-0.0015, 0.0025)  # expert tip minus front-camera top centroid (video, standard stick)


# ---------------------------------------------------------------- geometry helpers
def _rpy2R(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def _R2rpy(R):
    p = -math.asin(max(-1.0, min(1.0, float(R[2, 0]))))
    r = math.atan2(float(R[2, 1]), float(R[2, 2]))
    y = math.atan2(float(R[1, 0]), float(R[0, 0]))
    return [r, p, y]


def _axis_angle_R(axis, ang):
    n = np.linalg.norm(axis)
    if n < 1e-12 or abs(ang) < 1e-12:
        return np.eye(3)
    k = axis / n
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(ang) * Kx + (1 - math.cos(ang)) * (Kx @ Kx)


def _R_log(R):
    c = max(-1.0, min(1.0, (np.trace(R) - 1) / 2))
    ang = math.acos(c)
    if ang < 1e-9:
        return np.zeros(3), 0.0
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if np.linalg.norm(v) < 1e-9:
        # 180 deg: pick axis from the diagonal
        d = np.diag(R)
        i = int(np.argmax(d))
        v = np.zeros(3)
        v[i] = 1.0
        return v, ang
    return v / np.linalg.norm(v), ang


def _field(f, name):
    return getattr(f, name, None)


def _backproject(depth, K, E):
    depth = np.asarray(depth)
    K = np.asarray(K, dtype=float)
    E = np.asarray(E, dtype=float)
    h, w = depth.shape[0], depth.shape[1]
    v, u = np.mgrid[0:h, 0:w]
    z = depth.astype(float) / 1000.0
    x = (u - K[0, 2]) * z / K[0, 0]
    y = (v - K[1, 2]) * z / K[1, 1]
    pc = np.stack([x, y, z], -1).reshape(-1, 3)
    pw = (pc - E[:, 3]) @ E[:, :3]
    return pw.reshape(h, w, 3), depth > 0


def _project(K, E, p):
    E = np.asarray(E, dtype=float)
    K = np.asarray(K, dtype=float)
    pc = E[:, :3] @ np.asarray(p, dtype=float) + E[:, 3]
    if pc[2] <= 1e-6:
        return None
    uv = K @ pc
    return uv[0] / uv[2], uv[1] / uv[2]


# ---------------------------------------------------------------- button lattice
def _cluster(P, r):
    cents = []
    rem = P
    while len(rem):
        c = rem[0]
        for _ in range(5):
            m = np.linalg.norm(rem[:, :2] - c[:2], axis=1) < r
            c = rem[m].mean(0)
        m = np.linalg.norm(rem[:, :2] - c[:2], axis=1) < r
        if m.sum() == 0:
            m[0] = True
        cents.append((c, int(m.sum())))
        rem = rem[~m]
    return cents


def _buttons(frame):
    """Button top centres [[x,y,ztop],...] from the front RGB-D camera of one frame, plus table z."""
    d = _field(frame, "front_depth")
    K = _field(frame, "front_K")
    E = _field(frame, "front_extrinsic")
    if d is None or K is None or E is None:
        return np.zeros((0, 3)), 0.0
    pw, valid = _backproject(d, K, E)
    X, Y, Z = pw[..., 0], pw[..., 1], pw[..., 2]
    reg = valid & (X > -0.5) & (X < 0.45) & (np.abs(Y) < 0.6)
    zt = float(np.median(Z[reg & (Z < 0.2)])) if np.any(reg & (Z < 0.2)) else 0.0
    m = reg & (Z > zt + 0.004) & (Z < zt + 0.045)
    P = pw[m]
    out = []
    if len(P) == 0:
        return np.zeros((0, 3)), zt
    cents = [c for c, n in _cluster(P, 0.025) if n >= 5]
    merged = []
    for c in cents:
        if all(np.linalg.norm(c[:2] - q[:2]) > 0.03 for q in merged):
            merged.append(c)
    for c in merged:
        mm = np.linalg.norm(P[:, :2] - c[:2], axis=1) < 0.025
        Q = P[mm]
        top = float(np.percentile(Q[:, 2], 90))
        T = Q[Q[:, 2] > top - 0.003]
        if len(T) < 3:
            continue
        out.append([float(T[:, 0].mean()), float(T[:, 1].mean()), top])
    return np.array(out).reshape(-1, 3), zt


def _lattice(B):
    """Index the buttons of a (possibly rotated) square lattice.

    Returns dict(idx: int array Nx2, theta, spacing, origin, a1, a2) where a button with
    indices (i, j) sits near origin + i*a1 + j*a2. Axis 0 follows the lattice direction
    closest to world +x, axis 1 the direction closest to world +y (|rotation| <= 45 deg).
    """
    P = np.asarray(B)[:, :2]
    n = len(P)
    acc = 0j
    ds = []
    for k in range(n):
        d = np.linalg.norm(P - P[k], axis=1)
        d[k] = 1e9
        for j in np.argsort(d)[:4]:
            v = P[j] - P[k]
            acc += np.exp(4j * math.atan2(v[1], v[0]))
        ds.append(float(np.min(d)))
    th = math.atan2(acc.imag, acc.real) / 4.0
    s = float(np.median(ds))
    ct, st = math.cos(th), math.sin(th)
    c = P.mean(0)
    Q = (P - c) @ np.array([[ct, -st], [st, ct]])
    F = Q / s
    off = []
    for ax in range(2):
        a = np.angle(np.mean(np.exp(2j * np.pi * F[:, ax]))) / (2 * np.pi)
        off.append(a)
    idx = np.round(F - np.array(off)).astype(int)
    idx = idx - idx.min(0)
    # least-squares lattice model p = o + i*a1 + j*a2
    A = np.c_[np.ones(n), idx[:, 0], idx[:, 1]]
    sol = np.linalg.lstsq(A, P, rcond=None)[0]
    res = np.linalg.norm(A @ sol - P, axis=1)
    return {"idx": idx, "theta": th, "spacing": s, "origin": sol[0], "a1": sol[1], "a2": sol[2],
            "res": float(res.max()) if n else 0.0}


def _node_xy(B, L, ij):
    pred = L["origin"] + ij[0] * L["a1"] + ij[1] * L["a2"]
    hit = np.nonzero((L["idx"][:, 0] == ij[0]) & (L["idx"][:, 1] == ij[1]))[0]
    if len(hit):
        p = B[hit[0], :2]
        if np.linalg.norm(p - pred) < 0.3 * L["spacing"]:
            return [float(p[0]), float(p[1])], True
    return [float(pred[0]), float(pred[1])], False


# ---------------------------------------------------------------- stick model
def _udir(a, b):
    return np.array([math.sin(b), -math.sin(a) * math.cos(b), math.cos(a) * math.cos(b)])


def _sdf(P, T, u, r):
    d = P - T
    s = d @ u
    lat = d - np.outer(s, u)
    rho = np.sqrt((lat ** 2).sum(1))
    q0 = rho - r
    inside = np.minimum(np.maximum(q0, s), 0.0)
    outside = np.sqrt(np.maximum(q0, 0.0) ** 2 + np.maximum(s, 0.0) ** 2)
    return inside + outside


def _robust_cost(res, f):
    return float(np.sum(2 * f * f * (np.sqrt(1 + (res / f) ** 2) - 1)))


def _stick_points(frame):
    d = _field(frame, "wrist_depth")
    K = _field(frame, "wrist_K")
    E = _field(frame, "wrist_extrinsic")
    if d is None or K is None or E is None:
        return np.zeros((0, 3))
    tcp = np.asarray(frame.tcp, dtype=float)
    pw, valid = _backproject(d, K, E)
    m = valid & (np.asarray(d) < 250)
    P = pw[m]
    R = _rpy2R(tcp[3], tcp[4], tcp[5])
    Pt = (P - tcp[:3]) @ R
    keep = (np.abs(Pt[:, 0]) < 0.08) & (np.abs(Pt[:, 1]) < 0.08) & (Pt[:, 2] > -0.11) & (Pt[:, 2] < 0.06)
    return Pt[keep]


def _fit_stick(frame):
    """Fit a flat-ended cylinder (radius ROT_R) to wrist-depth stick points (tool frame).

    Returns {"tip": [x,y,z] tool-frame cap centre, "axis": unit tool-frame direction to the tip,
    "cost", "n"}; falls back to the standard stick (tip at the TCP, axis +z) if too few points.
    """
    P = _stick_points(frame)
    n = len(P)
    if n < 40:
        return {"tip": [0.0, 0.0, 0.0], "axis": [0.0, 0.0, 1.0], "cost": -1.0, "n": n}
    if n > 900:
        P = P[np.linspace(0, n - 1, 900).astype(int)]
    f = 0.001
    best = None
    for a0d in (-45, -30, -15, 0, 15, 30, 45):
        for b0d in (-30, -15, -5, 5, 15, 30):
            a0, b0 = math.radians(a0d), math.radians(b0d)
            u0 = _udir(a0, b0)
            T0 = P[int(np.argmax(P @ u0))]
            x = np.r_[a0, b0, T0]
            res = _sdf(P, x[2:], _udir(x[0], x[1]), ROT_R)
            cost = _robust_cost(res, f)
            lam = 1e-3
            for _ in range(30):
                w = 1.0 / np.sqrt(1 + (res / f) ** 2)
                J = np.zeros((len(P), 5))
                for k in range(5):
                    dx = np.zeros(5)
                    dx[k] = 1e-5
                    xk = x + dx
                    J[:, k] = (_sdf(P, xk[2:], _udir(xk[0], xk[1]), ROT_R) - res) / 1e-5
                JW = J * w[:, None]
                H = JW.T @ J
                g = JW.T @ res
                improved = False
                for _t in range(6):
                    step = -np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-12), g)
                    xn = x + step
                    rn = _sdf(P, xn[2:], _udir(xn[0], xn[1]), ROT_R)
                    cn = _robust_cost(rn, f)
                    if cn < cost:
                        x, res, cost = xn, rn, cn
                        lam = max(lam / 3, 1e-7)
                        improved = True
                        break
                    lam *= 4
                if not improved or np.linalg.norm(step) < 1e-7:
                    break
            if best is None or cost < best[1]:
                best = (x.copy(), cost)
    x = best[0]
    u = _udir(x[0], x[1])
    return {"tip": [float(v) for v in x[2:]], "axis": [float(v) for v in u],
            "cost": float(best[1] / len(P)), "n": n}


def _tip_world(frame, tip):
    tcp = np.asarray(frame.tcp, dtype=float)
    return tcp[:3] + _rpy2R(tcp[3], tcp[4], tcp[5]) @ np.asarray(tip, dtype=float)


# ---------------------------------------------------------------- pattern extraction
def _red_buttons(frame, B, L, ztop):
    """Indices (i,j) of buttons showing a red highlight in the front camera."""
    rgb = _field(frame, "front_rgb")
    d = _field(frame, "front_depth")
    K = _field(frame, "front_K")
    E = _field(frame, "front_extrinsic")
    if rgb is None or d is None or K is None or E is None or len(B) == 0:
        return []
    im = np.asarray(rgb).astype(int)
    m = (im[..., 0] > 150) & (im[..., 1] < 90) & (im[..., 2] < 90) & (np.asarray(d) > 0)
    if m.sum() < 3:
        return []
    vs, us = np.nonzero(m)
    K = np.asarray(K, dtype=float)
    E = np.asarray(E, dtype=float)
    z = np.asarray(d)[vs, us].astype(float) / 1000.0
    pc = np.stack([(us - K[0, 2]) * z / K[0, 0], (vs - K[1, 2]) * z / K[1, 1], z], -1)
    pw = (pc - E[:, 3]) @ E[:, :3]
    pw = pw[(pw[:, 2] > ztop - 0.013) & (pw[:, 2] < ztop + 0.03)]
    out = []
    if len(pw) < 3:
        return out
    cnt = np.zeros(len(B))
    for p in pw:
        dd = np.linalg.norm(B[:, :2] - p[:2], axis=1)
        j = int(np.argmin(dd))
        if dd[j] < 0.4 * L["spacing"]:
            cnt[j] += 1
    for j in np.nonzero(cnt >= 3)[0]:
        out.append([int(L["idx"][j, 0]), int(L["idx"][j, 1])])
    return out


def _lit_at(frame, xy, ztop, radius=0.022):
    """Number of red front-camera pixels whose 3-D point lies on the button at world xy."""
    rgb = _field(frame, "front_rgb")
    d = _field(frame, "front_depth")
    K = _field(frame, "front_K")
    E = _field(frame, "front_extrinsic")
    if rgb is None or d is None or K is None or E is None:
        return -1
    im = np.asarray(rgb).astype(int)
    m = (im[..., 0] > 150) & (im[..., 1] < 90) & (im[..., 2] < 90) & (np.asarray(d) > 0)
    if m.sum() == 0:
        return 0
    vs, us = np.nonzero(m)
    K = np.asarray(K, dtype=float)
    E = np.asarray(E, dtype=float)
    z = np.asarray(d)[vs, us].astype(float) / 1000.0
    pc = np.stack([(us - K[0, 2]) * z / K[0, 0], (vs - K[1, 2]) * z / K[1, 1], z], -1)
    pw = (pc - E[:, 3]) @ E[:, :3]
    ok = (pw[:, 2] > ztop - 0.013) & (pw[:, 2] < ztop + 0.03)
    ok &= np.sqrt((pw[:, 0] - xy[0]) ** 2 + (pw[:, 1] - xy[1]) ** 2) < radius
    return int(ok.sum())


def perceive_pattern(obs):
    """Measure the pattern shown in the instruction video ("demo" frames).

    Returns {"dwell": [[i,j],...] lattice indices where the video stick tip dwells, in order,
    "lit": [[i,j],...] order in which buttons first light red, "n_demo", "n_buttons",
    "spacing", "video_tip": tool-frame tip of the video stick}.
    """
    demo = [f for f in obs.frames if f.phase == "demo"]
    out = {"dwell": [], "lit": [], "n_demo": len(demo), "n_buttons": 0, "spacing": 0.0, "video_tip": [0, 0, 0]}
    if len(demo) < 3:
        return out
    f0 = demo[0]
    B, zt = _buttons(f0)
    out["n_buttons"] = len(B)
    if len(B) < 4:
        return out
    L = _lattice(B)
    s = L["spacing"]
    out["spacing"] = s
    ztop = float(np.median(B[:, 2]))
    st = _fit_stick(f0)
    out["video_tip"] = st["tip"]
    tips = np.array([_tip_world(f, st["tip"]) for f in demo])
    steps = np.array([float(f.step) for f in demo])
    seq = []
    for i in range(1, len(demo) - 1):
        dt = max(1.0, steps[i + 1] - steps[i - 1])
        v = np.linalg.norm(tips[i + 1, :2] - tips[i - 1, :2]) / dt
        if v > DWELL_SPEED or tips[i, 2] > ztop + 0.08:
            continue
        dd = np.linalg.norm(B[:, :2] - tips[i, :2], axis=1)
        j = int(np.argmin(dd))
        if dd[j] > 0.3 * s:
            continue
        ij = [int(L["idx"][j, 0]), int(L["idx"][j, 1])]
        if not seq or seq[-1] != ij:
            seq.append(ij)
    out["dwell"] = seq
    lit = []
    for f in demo[::2] + [demo[-1]]:
        for ij in _red_buttons(f, B, L, ztop):
            if ij not in lit:
                lit.append(ij)
    out["lit"] = lit
    return out


def perceive_scene(obs):
    """Measure the execution scene in the latest frame: button lattice and stick geometry.

    Returns {"buttons": [[x,y,ztop],...], "lattice": {...}, "stick": {...}, "ztop"}.
    """
    f = obs.current
    B, zt = _buttons(f)
    st = _fit_stick(f)
    res = {"n_buttons": len(B), "stick": st, "ztop": float(np.median(B[:, 2])) if len(B) else zt + 0.0165}
    if len(B) >= 4:
        L = _lattice(B)
        res["lattice"] = {"theta_deg": math.degrees(L["theta"]), "spacing": L["spacing"], "res": L["res"]}
    return res


def _choose_seq(dwell, lit):
    if dwell and len(dwell) >= 2:
        return dwell, "dwell"
    if lit and len(lit) >= 2:
        return lit, "lit"
    return (dwell or lit or []), "short"


def _target_orientation(tcp, axis):
    """Hand orientation (rpy) that keeps the current yaw sense and points the stick axis straight down."""
    Rh = _rpy2R(tcp[3], tcp[4], tcp[5])
    w = Rh @ np.asarray(axis, dtype=float)
    w = w / np.linalg.norm(w)
    down = np.array([0.0, 0.0, -1.0])
    ang = math.acos(max(-1.0, min(1.0, float(w @ down))))
    ax = np.cross(w, down)
    ang = min(ang, MAX_TILT)
    Rm = _axis_angle_R(ax, ang)
    return _R2rpy(Rm @ Rh)


def perceive_decide(obs, goal, memory, last):
    """Decide the next PatternLock action.

    First execution decision: extract the video pattern (lattice indices), detect the execution
    lattice and stick, store tip targets in memory.plan and the stick model in memory.
    Then: act_move_tip to the approach point above the first node, onto each node in order
    (dwelling on each), and finally hold.
    """
    names = ("plan", "plan_idx", "video_lit", "tip_tool", "stick_axis", "target_rpy",
             "next_node", "stage", "decisions", "log", "ztop", "retried")
    mem = {k: memory.get(k) for k in names}
    mem["decisions"] = int(mem["decisions"] or 0) + 1
    log = list(mem["log"] or [])
    cur = obs.current
    if cur.phase == "demo":
        return {"memory": mem, "act": {"tool": "act_hold", "args": {"steps": 1}}}
    if not mem["stage"]:
        pat = perceive_pattern(obs)
        seq, src = _choose_seq(pat["dwell"], pat["lit"])
        B, zt = _buttons(cur)
        st = _fit_stick(cur)
        plan = []
        if len(B) >= 4 and seq:
            L = _lattice(B)
            ztop = float(np.median(B[:, 2]))
            for ij in seq:
                xy, ok = _node_xy(B, L, ij)
                plan.append([xy[0] + BUTTON_BIAS[0], xy[1] + BUTTON_BIAS[1], ztop + HOVER])
            log.append("exec lattice n=%d theta=%.1fdeg s=%.4f res=%.4f" % (
                len(B), math.degrees(L["theta"]), L["spacing"], L["res"]))
        log.append("video n_buttons=%d dwell=%s lit=%s src=%s" % (
            pat["n_buttons"], pat["dwell"], pat["lit"], src))
        log.append("stick tip=%s axis=%s cost=%.2e n=%d" % (
            [round(v, 4) for v in st["tip"]], [round(v, 3) for v in st["axis"]], st["cost"], st["n"]))
        tcp = np.asarray(cur.tcp, dtype=float)
        mem["plan"] = plan
        mem["plan_idx"] = ["%d,%d" % (a, b) for a, b in seq]
        mem["video_lit"] = ["%d,%d" % (a, b) for a, b in pat["lit"]]
        mem["tip_tool"] = st["tip"]
        mem["stick_axis"] = st["axis"]
        mem["target_rpy"] = _target_orientation(tcp, st["axis"])
        mem["next_node"] = 0
        mem["ztop"] = float(np.median(B[:, 2])) if len(B) else 0.0166
        mem["retried"] = []
        mem["stage"] = "approach" if plan else "done"
    if mem["stage"] == "approach":
        p = mem["plan"][0]
        mem["stage"] = "trace"
        mem["log"] = log
        return {"memory": mem, "act": {"tool": "act_move_tip", "args": {
            "target": [p[0], p[1], p[2] + APPROACH], "rpy": mem["target_rpy"], "tip": mem["tip_tool"],
            "speed": DESCENT_SPEED, "dwell": 0}}}
    if mem["stage"] == "trace":
        k = int(mem["next_node"] or 0)
        if k > 0 and last:
            q = mem["plan"][k - 1]
            nlit = _lit_at(cur, [q[0] - BUTTON_BIAS[0], q[1] - BUTTON_BIAS[1]], float(mem["ztop"]))
            log.append("node %d lit=%d: %s" % (k - 1, nlit, str(last)[-120:]))
            retried = list(mem["retried"] or [])
            if nlit == 0 and (k - 1) not in retried and k < len(mem["plan"]):
                # The press did not show: hold on the same node a little longer (no advance).
                retried.append(k - 1)
                mem["retried"] = retried
                mem["log"] = log[-40:]
                return {"memory": mem, "act": {"tool": "act_move_tip", "args": {
                    "target": q, "rpy": mem["target_rpy"], "tip": mem["tip_tool"],
                    "speed": 0.003, "dwell": DWELL}}}
        if k < len(mem["plan"]):
            p = mem["plan"][k]
            mem["next_node"] = k + 1
            mem["log"] = log[-40:]
            return {"memory": mem, "act": {"tool": "act_move_tip", "args": {
                "target": p, "rpy": mem["target_rpy"], "tip": mem["tip_tool"],
                "speed": SPEED if k > 0 else FINAL_DESCENT, "dwell": DWELL}}}
        mem["stage"] = "done"
    mem["log"] = log[-40:]
    return {"memory": mem, "act": {"tool": "act_hold", "args": {"steps": 30}}}


# ---------------------------------------------------------------- actions
def act_move_tip(robot, target, rpy, tip, speed=0.006, dwell=0, tol=SETTLE_TOL, max_settle=60):
    """Move the stick tip in a straight line to `target` [x,y,z] (world, m) with hand orientation
    `rpy` reached gradually along the way. `tip` is the tool-frame stick-tip offset. After the
    line, keep commanding the goal until the measured tip is within `tol`, then hold `dwell` steps.
    Returns measured final tip, error (m) and steps used.
    """
    f = robot.now()
    tcp = np.asarray(f.tcp, dtype=float)
    T = np.asarray(tip, dtype=float)
    R0 = _rpy2R(tcp[3], tcp[4], tcp[5])
    R1 = _rpy2R(float(rpy[0]), float(rpy[1]), float(rpy[2]))
    axis, ang = _R_log(R1 @ R0.T)
    p0 = tcp[:3] + R0 @ T
    p1 = np.asarray(target, dtype=float)
    dist = float(np.linalg.norm(p1 - p0))
    n = max(1, int(math.ceil(dist / max(1e-4, float(speed)))), int(math.ceil(ang / 0.02)))
    used = 0

    def _cmd(p, R):
        q = p - R @ T
        e = _R2rpy(R)
        robot.step(float(q[0]), float(q[1]), float(q[2]), e[0], e[1], e[2], -1.0)

    for k in range(1, n + 1):
        a = k / n
        Rk = _axis_angle_R(axis, ang * a) @ R0
        _cmd(p0 + (p1 - p0) * a, Rk)
        used += 1
    err = 1.0
    for _ in range(int(max_settle)):
        g = robot.now()
        err = float(np.linalg.norm(_tip_world(g, T) - p1))
        if err < tol:
            break
        _cmd(p1, R1)
        used += 1
    for _ in range(int(dwell)):
        _cmd(p1, R1)
        used += 1
    g = robot.now()
    final = _tip_world(g, T)
    err = float(np.linalg.norm(final - p1))
    return {"tip": [round(float(v), 4) for v in final], "err": round(err, 4), "steps": used}


def act_hold(robot, steps=10):
    """Hold the current pose for `steps` control steps."""
    f = robot.now()
    p = [float(v) for v in f.tcp]
    for _ in range(int(max(1, min(steps, 200)))):
        robot.step(p[0], p[1], p[2], p[3], p[4], p[5], -1.0)
    return {"held": int(steps)}

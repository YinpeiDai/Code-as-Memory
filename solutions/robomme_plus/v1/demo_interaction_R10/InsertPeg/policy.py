"""InsertPeg policy: imitate the task-provided demonstration video.

Evidence (25 assigned recordings): the execution scene is reset to exactly the
same configuration as the instruction video, and the expert execution repeats
the demo trajectory (TCP deviation <= 5.6 cm max, typically < 1 mm).  The
policy therefore reconstructs the demonstrated TCP path (from the demo frames'
tcp, or from the wrist-camera extrinsic through a fixed hand-eye transform)
and the grasp moment (finger widths), then tracks that path with a small
velocity lead and a final push along the demonstrated insertion direction.
"""

# Hand-eye: wrist camera pose expressed in the TCP frame (derived from recordings,
# std 0 over all 25 episodes).  cam_R_in_tcp maps camera axes to TCP axes.
_CAM_OFF = [0.0465, -0.0200, -0.0674]
_CAM_R = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
_OPEN_W = 0.04          # finger width when open
_CLOSE_THR = 0.03       # finger width below which the demo gripper is closed
_LEAD = 0.5             # velocity lead fitted on expert commands vs measured tcp
_PUSH_EXTRA = 0.05      # extra push beyond the demonstrated end (m)
_PUSH_STEP = 0.0015     # push increment per control step (m)


def _rpy_to_R(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _R_to_rpy(R):
    p = math.asin(max(-1.0, min(1.0, -float(R[2, 0]))))
    r = math.atan2(float(R[2, 1]), float(R[2, 2]))
    y = math.atan2(float(R[1, 0]), float(R[0, 0]))
    return [r, p, y]


def _wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _tcp_from_wrist_extrinsic(E):
    """World TCP pose [x,y,z,r,p,y] from a 3x4 world-to-wrist-camera matrix."""
    E = np.asarray(E, dtype=float)
    Rw, tw = E[:, :3], E[:, 3]
    Rc = Rw.T
    pc = -Rw.T @ tw
    Rt = Rc @ np.array(_CAM_R).T
    pt = pc - Rt @ np.array(_CAM_OFF)
    return [float(pt[0]), float(pt[1]), float(pt[2])] + _R_to_rpy(Rt)


def _frame_pose(f, source):
    if source == "tcp":
        v = getattr(f, "tcp", None)
        if v is None:
            return None
        v = np.asarray(v, dtype=float).ravel()
        if v.size < 6 or not np.isfinite(v[:6]).all():
            return None
        return [float(x) for x in v[:6]]
    E = getattr(f, "wrist_extrinsic", None)
    if E is None:
        return None
    E = np.asarray(E, dtype=float)
    if E.shape != (3, 4) or not np.isfinite(E).all():
        return None
    return _tcp_from_wrist_extrinsic(E)


def _finger(f):
    v = getattr(f, "fingers", None)
    if v is None:
        return None
    v = np.asarray(v, dtype=float).ravel()
    if v.size == 0 or not np.isfinite(v).all():
        return None
    return float(np.mean(v))


def _unwrap_rows(P):
    P = np.array(P, dtype=float)
    for k in (3, 4, 5):
        for i in range(1, len(P)):
            P[i, k] = P[i - 1, k] + _wrap(P[i, k] - P[i - 1, k])
    return P


def _build_reference(demo_frames):
    """Per-control-step reference [x,y,z,r,p,y,closed] and close index from demo frames."""
    for source in ("tcp", "wrist"):
        rows = []
        for f in demo_frames:
            pose = _frame_pose(f, source)
            if pose is None:
                continue
            rows.append((int(f.step), pose, _finger(f)))
        if len(rows) < 10:
            continue
        rows.sort(key=lambda r: r[0])
        steps, poses, fing = [], [], []
        for s, p, w in rows:
            if steps and s == steps[-1]:
                continue
            steps.append(s); poses.append(p); fing.append(w)
        P = _unwrap_rows(poses)
        travel = float(np.sum(np.linalg.norm(np.diff(P[:, :3], axis=0), axis=1)))
        if travel < 0.05:
            continue                    # no informative motion in this source
        st = np.array(steps, dtype=float)
        grid = np.arange(st[0], st[-1] + 1.0)
        Q = np.stack([np.interp(grid, st, P[:, k]) for k in range(6)], 1)
        if all(w is not None for w in fing):
            W = np.interp(grid, st, np.array(fing, dtype=float))
            idx = [i for i in range(len(W)) if W[i] < _CLOSE_THR]
            close = idx[0] if idx else -1
        else:
            close = -1
        if close < 0:
            # no finger evidence: grasp at the first lowest-z dwell in the first half
            half = max(2, len(Q) // 2)
            close = int(np.argmin(Q[:half, 2])) + 3
        ref = []
        for i in range(len(Q)):
            ref.append([float(v) for v in Q[i]] + [1.0 if i >= close else 0.0])
        return {"source": source, "ref": ref, "close": int(close), "travel": travel}
    return None


def _push_plan(ref):
    """Final insertion push: (unit xy direction, low-segment start index, insertion z).

    The demonstrated insertion happens after the last transport (z > 0.1 m) and
    descent; the peg slides along the gripper's yaw axis, the sign is taken from
    the demonstrated low-height displacement."""
    P = _unwrap_rows([r[:6] for r in ref])
    n = len(P)
    hi = [i for i in range(n) if P[i, 2] > 0.1]
    k = hi[-1] if hi else 0
    low = P[k:, 2]
    zmin = float(np.min(low))
    j = k
    while j < n - 1 and P[j, 2] > zmin + 0.006:
        j += 1
    zins = float(np.median(P[j:min(n, j + 10), 2]))
    yaw = float(P[j, 5])
    u = np.array([math.cos(yaw), math.sin(yaw)])
    disp = P[-1, :2] - P[j, :2]
    if float(np.linalg.norm(disp)) < 0.01:
        return None, j, zins
    sgn = 1.0 if float(disp @ u) >= 0 else -1.0
    return [float(sgn * u[0]), float(sgn * u[1])], int(j), zins


def _cmd(robot, pose, grip, stats):
    try:
        return robot.step(pose[0], pose[1], pose[2], pose[3], pose[4], pose[5], grip)
    except Exception as e:     # IK/motion rejection; EpisodeEnd is not an Exception
        stats["rejected"] += 1
        stats["last_error"] = str(e)[:120]
        if "1500" in str(e):
            raise
        return robot.now()


def _pos_err(f, pose):
    return float(np.linalg.norm(np.asarray(f.tcp, dtype=float)[:3] - np.asarray(pose[:3])))




# ---------------------------------------------------------------------------
# Hole perception (RoboMME-Plus): the box hole in the execution scene can be
# displaced by ~0.5-1 cm (lateral and vertical) from where it is in the
# instruction video (evidence: H5 demos 0-2 and rollout R001, see
# task_analysis.md).  The wrist depth camera sees the box face from the
# pre-descent look pose; the hole appears as a ~2x2 cm gap in the face.  We
# measure the hole shift between the demo frame and the live frame in the
# insertion frame (s along push direction, l lateral, z up) by template matching
# and offset the insertion part of the demonstrated path accordingly.
# ---------------------------------------------------------------------------
_G = 0.0025                      # grid cell (m)
_L0, _L1 = -0.08, 0.08           # lateral window around insertion start
_Z0, _Z1 = 0.012, 0.10           # height window (box face)
_MAXS = 12                       # max shift searched (cells) = 3 cm
_LOOK_BACK = 10                  # look pose: this many steps before the last high (z>0.1) point


def _world_points(depth, K, E):
    d = np.asarray(depth)
    v, u = np.nonzero(d > 0)
    z = d[v, u].astype(float) / 1000.0
    K = np.asarray(K, dtype=float)
    E = np.asarray(E, dtype=float)
    x = (u + 0.5 - K[0, 2]) * z / K[0, 0]
    y = (v + 0.5 - K[1, 2]) * z / K[1, 1]
    pc = np.stack([x, y, z], 1)
    return (pc - E[:, 3]) @ E[:, :3]


def _grid(P, org, u):
    u = np.asarray(u, dtype=float)
    lv = np.array([-u[1], u[0]])
    d = P[:, :2] - np.asarray(org[:2], dtype=float)
    s = d @ u
    l = d @ lv
    z = P[:, 2]
    m = (z > _Z0) & (z < _Z1) & (l > _L0) & (l < _L1) & (s > 0.02) & (s < 0.45)
    nl = int(round((_L1 - _L0) / _G))
    nz = int(round((_Z1 - _Z0) / _G))
    G = np.full((nz, nl), np.inf)
    il = ((l[m] - _L0) / _G).astype(int)
    iz = ((z[m] - _Z0) / _G).astype(int)
    ok = (il >= 0) & (il < nl) & (iz >= 0) & (iz < nz)
    np.minimum.at(G, (iz[ok], il[ok]), s[m][ok])
    return G


def _classify(G):
    """0 empty, 1 face (on fitted plane), 2 behind face, 3 in front of face."""
    nz, nl = G.shape
    fin = np.isfinite(G)
    if fin.sum() < 30:
        return None
    med = float(np.median(G[fin]))
    ZZ, LL = np.meshgrid(np.arange(nz), np.arange(nl), indexing="ij")
    inl = fin & (np.abs(np.where(fin, G, 1e3) - med) < 0.012)
    res = None
    for _ in range(3):
        if inl.sum() < 20:
            return None
        A = np.stack([np.ones(int(inl.sum())), LL[inl], ZZ[inl]], 1).astype(float)
        c = np.linalg.lstsq(A, G[inl], rcond=None)[0]
        plane = c[0] + c[1] * LL + c[2] * ZZ
        res = np.where(fin, G - plane, 0.0)
        inl = fin & (np.abs(res) < 0.004)
    C = np.zeros(G.shape, dtype=int)
    C[inl] = 1
    C[fin & (res > 0.004)] = 2
    C[fin & (res < -0.004)] = 3
    return C


def _enclosed_components(C, reach=16):
    nz, nl = C.shape
    face = C == 1
    cand = (C == 0) | (C == 2)
    enc = np.zeros(C.shape, dtype=bool)
    for i in range(nz):
        for j in range(nl):
            if not cand[i, j]:
                continue
            if (face[i, max(0, j - reach):j].any() and face[i, j + 1:j + 1 + reach].any()
                    and face[max(0, i - reach):i, j].any() and face[i + 1:i + 1 + reach, j].any()):
                enc[i, j] = True
    lab = np.zeros(C.shape, dtype=int)
    comps = []
    n = 0
    for i in range(nz):
        for j in range(nl):
            if enc[i, j] and lab[i, j] == 0:
                n += 1
                st = [(i, j)]
                lab[i, j] = n
                cells = []
                while st:
                    a, b = st.pop()
                    cells.append([a, b])
                    for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        p, q = a + da, b + db
                        if 0 <= p < nz and 0 <= q < nl and enc[p, q] and lab[p, q] == 0:
                            lab[p, q] = n
                            st.append((p, q))
                comps.append(cells)
    return comps


def _frame_class(f, org, u):
    d = getattr(f, "wrist_depth", None)
    K = getattr(f, "wrist_K", None)
    E = getattr(f, "wrist_extrinsic", None)
    if d is None or K is None or E is None:
        return None
    P = _world_points(d, K, E)
    if len(P) < 100:
        return None
    return _classify(_grid(P, org, u))


def _hole_template(f, org, u):
    """Largest enclosed gap (>=12 cells) in the box face seen in a demo frame."""
    C = _frame_class(f, org, u)
    if C is None:
        return None
    comps = [c for c in _enclosed_components(C) if 12 <= len(c) <= 400]
    if not comps:
        return None
    comps.sort(key=lambda c: -len(c))
    return comps[0]


def _match_shift(Cx, hole):
    """Best (dz, dl) cell shift of the demo hole template in the live class map,
    with parabolic sub-cell refinement; returns (dz, dl, score_ratio)."""
    nz, nl = Cx.shape
    H = np.zeros(Cx.shape, dtype=bool)
    for a, b in hole:
        H[int(a), int(b)] = True
    R = np.zeros(Cx.shape, dtype=bool)
    for a, b in hole:
        a, b = int(a), int(b)
        R[max(0, a - 2):a + 3, max(0, b - 2):b + 3] = True
    R &= ~H
    hi = np.argwhere(H)
    ri = np.argwhere(R)
    n = 2 * _MAXS + 1
    S = np.full((n, n), -1e9)

    def vals(idx, dz, dl):
        p = idx[:, 0] + dz
        q = idx[:, 1] + dl
        ok = (p >= 0) & (p < nz) & (q >= 0) & (q < nl)
        v = np.full(len(idx), -1)
        v[ok] = Cx[p[ok], q[ok]]
        return v

    for a in range(n):
        for b in range(n):
            hv = vals(hi, a - _MAXS, b - _MAXS)
            rv = vals(ri, a - _MAXS, b - _MAXS)
            S[a, b] = (np.sum((hv == 0) | (hv == 2)) - 2.0 * np.sum(hv == 1)
                       + np.sum(rv == 1) - 0.5 * np.sum(rv == 2))
    best = None
    for a in range(n):
        for b in range(n):
            key = (S[a, b], -((a - _MAXS) ** 2 + (b - _MAXS) ** 2))
            if best is None or key > best[0]:
                best = (key, a, b)
    a, b = best[1], best[2]

    def refine(sm, s0, sp):
        den = sm - 2.0 * s0 + sp
        if den >= 0:
            return 0.0
        return max(-0.5, min(0.5, 0.5 * (sm - sp) / den))

    fa = refine(S[a - 1, b], S[a, b], S[a + 1, b]) if 0 < a < n - 1 else 0.0
    fb = refine(S[a, b - 1], S[a, b], S[a, b + 1]) if 0 < b < n - 1 else 0.0
    border = a in (0, n - 1) or b in (0, n - 1)
    ratio = float(S[a, b]) / float(len(hi) + len(ri))
    return (a - _MAXS + fa), (b - _MAXS + fb), ratio, border


def _insert_geometry(ref):
    """Indices and frame of the insertion: (look index, low-start j, u, org)."""
    P = _unwrap_rows([r[:6] for r in ref])
    n = len(P)
    hi = [i for i in range(n) if P[i, 2] > 0.1]
    k = hi[-1] if hi else 0
    zmin = float(np.min(P[k:, 2]))
    j = k
    while j < n - 1 and P[j, 2] > zmin + 0.006:
        j += 1
    yaw = float(P[j, 5])
    u = np.array([math.cos(yaw), math.sin(yaw)])
    disp = P[-1, :2] - P[j, :2]
    if float(disp @ u) < 0:
        u = -u
    look = max(0, k - _LOOK_BACK)
    return look, j, [float(u[0]), float(u[1])], [float(P[j, 0]), float(P[j, 1])]


def _demo_templates(demo, ref):
    look, j, u, org = _insert_geometry(ref)
    by_step = {}
    for f in demo:
        by_step[int(f.step)] = f
    s0 = min(by_step) if by_step else 0
    temps = []
    for off in (-4, 0, 4):
        f = by_step.get(s0 + look + off)
        if f is None:
            continue
        h = _hole_template(f, org, u)
        if h is not None:
            temps.append(h)
    return look, temps


def perceive_decide(obs, goal, memory, last):
    """Stage machine: (1) parse demo video -> reference path + hole templates,
    follow path to the pre-descent look pose; (2) measure hole shift with the
    wrist depth camera and follow the rest of the path with that offset;
    (3) push along the peg axis; (4) hold."""
    mem = {}
    for k in ("ref", "close_index", "source", "stage", "look_index", "hole_cells", "offset", "n_templates"):
        mem[k] = memory.get(k)
    if mem["stage"] is None:
        demo = [f for f in obs.frames if getattr(f, "phase", "") == "demo"]
        built = _build_reference(demo) if demo else None
        if built is None:
            mem["stage"] = "no_demo"
            return {"memory": mem, "act": {"tool": "act_hold", "args": {"steps": 30}}}
        mem["ref"] = built["ref"]
        mem["close_index"] = built["close"]
        mem["source"] = built["source"]
        look, temps = _demo_templates(demo, built["ref"])
        mem["look_index"] = int(look)
        mem["n_templates"] = len(temps)
        cells = []
        for ti, h in enumerate(temps):
            for a, b in h:
                cells.append([float(ti), float(a), float(b)])
        mem["hole_cells"] = cells
        mem["offset"] = [0.0, 0.0, 0.0]
        mem["stage"] = "to_look"
        return {"memory": mem, "act": {"tool": "act_follow_demo",
                                       "args": {"ref": built["ref"][:look + 1], "close_index": built["close"],
                                                "settle": True}}}
    if mem["stage"] == "to_look":
        ref = mem["ref"]
        look, j, u, org = _insert_geometry(ref)
        shifts = []
        f = obs.current
        Cx = _frame_class(f, org, u)
        if Cx is not None and mem["hole_cells"]:
            nt = int(mem["n_templates"] or 0)
            for ti in range(nt):
                h = [[int(c[1]), int(c[2])] for c in mem["hole_cells"] if int(c[0]) == ti]
                if len(h) < 12:
                    continue
                dz, dl, ratio, border = _match_shift(Cx, h)
                if ratio > 0.55 and not border:
                    shifts.append([dz * _G, dl * _G])
        if shifts:
            S = np.array(shifts)
            dz = float(np.median(S[:, 0]))
            dl = float(np.median(S[:, 1]))
            lv = [-u[1], u[0]]
            mem["offset"] = [dl * lv[0], dl * lv[1], dz]
        else:
            mem["offset"] = [0.0, 0.0, 0.0]
        mem["stage"] = "insert"
        return {"memory": mem, "act": {"tool": "act_follow_demo",
                                       "args": {"ref": ref[look:], "close_index": mem["close_index"] - look,
                                                "offset": mem["offset"], "ramp_to": int(j - look),
                                                "settle": False, "stall_u": u}}}
    if mem["stage"] == "insert" and mem["ref"]:
        mem["stage"] = "search"
        cue = 1.0
        if isinstance(last, dict):
            res = last.get("result", last)
            if isinstance(res, dict) and res.get("yaw_dev") is not None:
                cue = 1.0 if float(res["yaw_dev"]) >= 0 else -1.0
        return {"memory": mem, "act": {"tool": "act_insert_search",
                                       "args": {"ref": mem["ref"], "offset": mem["offset"], "cue": cue,
                                                "extra": _PUSH_EXTRA}}}
    mem["stage"] = "hold"
    return {"memory": mem, "act": {"tool": "act_hold", "args": {"steps": 40}}}


def act_follow_demo(robot, ref, close_index, offset=None, ramp_to=0, settle=False, stall_u=None):
    """Track the demonstrated per-step TCP reference [x,y,z,r,p,y,closed] with a
    velocity lead; waits at the grasp pose before closing. `offset` [dx,dy,dz]
    is added to the positions, ramped in linearly over the first `ramp_to`
    rows. With settle=True, holds the final pose until reached (<=25 steps).
    With stall_u=[ux,uy] (insertion direction), stops early once the TCP lags
    the command along u by >3 mm without progress (peg jammed at the hole)."""
    stats = {"rejected": 0, "last_error": None, "steps": 0, "grasp_wait": 0, "stalled": False}
    hist = []
    R = _unwrap_rows([r[:6] for r in ref])
    closed = [r[6] > 0.5 for r in ref]
    n = len(R)
    if offset is not None:
        off = np.array([float(v) for v in offset], dtype=float)
        for i in range(n):
            a = 1.0 if ramp_to <= 0 else min(1.0, i / float(ramp_to))
            R[i, :3] = R[i, :3] + a * off
    f = robot.now()
    cur = np.array([float(v) for v in f.tcp[:6]])
    g0 = 1.0
    w = _finger(f)
    if w is not None and w < _CLOSE_THR:
        g0 = -1.0
    gap = _pos_err(f, R[0])
    nap = int(min(200, max(0, math.ceil(gap / 0.004))))
    for j in range(nap):
        a = (j + 1.0) / nap
        p = cur.copy()
        p[:3] = (1 - a) * cur[:3] + a * R[0, :3]
        for k in (3, 4, 5):
            p[k] = cur[k] + a * _wrap(R[0, k] - cur[k])
        _cmd(robot, p, g0, stats); stats["steps"] += 1
    for i in range(n - 1):
        nxt = R[i + 1]
        tgt = nxt + _LEAD * (nxt - R[i])
        grip = -1.0 if closed[i + 1] else 1.0
        if closed[i + 1] and not closed[i]:
            # settle precisely at the grasp pose before closing: closing while
            # still descending (1.5 mm high in R003/R006) tilts the peg in hand
            prev = np.asarray(robot.now().tcp, dtype=float)[:3]
            for w in range(40):
                _cmd(robot, R[i + 1], 1.0, stats); stats["grasp_wait"] += 1; stats["steps"] += 1
                now = np.asarray(robot.now().tcp, dtype=float)[:3]
                still = float(np.linalg.norm(now - prev)) < 0.0002
                prev = now
                if _pos_err(robot.now(), R[i + 1]) < 0.0008 and still:
                    break
            stats["grasp_err"] = round(_pos_err(robot.now(), R[i + 1]), 5)
        _cmd(robot, tgt, grip, stats); stats["steps"] += 1
        if stall_u is not None and i >= ramp_to:
            uu = np.array([float(stall_u[0]), float(stall_u[1])])
            tc = np.asarray(robot.now().tcp, dtype=float)
            st = float(tc[:2] @ uu)
            lag = float(nxt[:2] @ uu) - st
            hist.append(st)
            if len(hist) > 14 and lag > 0.003 and hist[-1] - hist[-15] < 0.0006:
                stats["stalled"] = True
                stats["stall_index"] = i
                break
    if settle:
        grip = -1.0 if closed[-1] else 1.0
        for w in range(25):
            if _pos_err(robot.now(), R[-1]) < 0.0015:
                break
            _cmd(robot, R[-1], grip, stats); stats["steps"] += 1
        for w in range(3):
            _cmd(robot, R[-1], grip, stats); stats["steps"] += 1
    f = robot.now()
    stats["final_err"] = _pos_err(f, R[-1])
    stats["fingers"] = _finger(f)
    stats["tcp"] = [round(float(v), 4) for v in f.tcp[:3]]
    return stats


def act_push(robot, ref, extra=0.08, offset=None):
    """Continue the demonstrated final insertion push along the peg axis by
    `extra` metres beyond the demonstrated end (gripper closed), then hold."""
    stats = {"rejected": 0, "last_error": None, "steps": 0}
    R = _unwrap_rows([r[:6] for r in ref])
    off = np.zeros(3)
    if offset is not None:
        off = np.array([float(v) for v in offset], dtype=float)
    d, j, zins = _push_plan(ref)
    last = R[-1].copy()
    last[:3] = last[:3] + off
    zins = zins + off[2]
    ori = R[j, 3:6]
    if d is None:
        for i in range(30):
            _cmd(robot, last, -1.0, stats); stats["steps"] += 1
        stats["pushed"] = 0.0
        return stats
    nstep = int(max(1, math.ceil(extra / _PUSH_STEP)))
    p = list(last)
    for i in range(nstep):
        s = (i + 1.0) * _PUSH_STEP
        p = [last[0] + d[0] * s, last[1] + d[1] * s, zins, ori[0], ori[1], ori[2]]
        _cmd(robot, p, -1.0, stats); stats["steps"] += 1
    for i in range(40):
        _cmd(robot, p, -1.0, stats); stats["steps"] += 1
    stats["pushed"] = extra
    stats["dir"] = d
    stats["tcp"] = [round(float(v), 4) for v in robot.now().tcp[:3]]
    return stats


def act_hold(robot, steps=30):
    """Hold the current TCP pose (gripper state from finger width) for `steps` steps."""
    f = robot.now()
    w = _finger(f)
    grip = -1.0 if (w is not None and w < _CLOSE_THR) else 1.0
    p = [float(v) for v in f.tcp[:6]]
    stats = {"rejected": 0, "last_error": None, "steps": 0}
    for j in range(int(max(1, min(200, steps)))):
        _cmd(robot, p, grip, stats); stats["steps"] += 1
    return stats


_SEARCH = [(0.8, 0.0), (-0.8, 0.0), (0.0, 0.8), (0.0, -0.8), (1.6, 0.0), (-1.6, 0.0), (0.8, 0.8),
           (-0.8, 0.8), (0.8, -0.8), (-0.8, -0.8), (0.0, 1.6), (0.0, -1.6), (2.4, 0.0), (-2.4, 0.0)]
# (lateral*cue, z) mm; R009: the jam at the entry cleared at -0.8 mm lateral (window < 1.6 mm wide)


def act_insert_search(robot, ref, offset, cue=1.0, extra=0.05, tries=14):
    """Closed-loop insertion along the demonstrated peg axis at the measured hole
    offset. Pushes with a capped lead (<=4 mm ahead of the TCP); on a stall
    (no progress for 10 steps) retracts 8 mm, lets the wrist relax, shifts the
    line by the next small (lateral, z) search offset and pushes again.
    `cue` (+1/-1) orders lateral tries (from the yaw deflection at the jam)."""
    stats = {"rejected": 0, "last_error": None, "steps": 0, "tries": [], "done": False}
    R = _unwrap_rows([r[:6] for r in ref])
    look, j, u, org = _insert_geometry(ref)
    d, jj, zins = _push_plan(ref)
    u = np.array(u, dtype=float)
    lv = np.array([-u[1], u[0]])
    off = np.array([float(v) for v in offset], dtype=float)
    o = np.array(org, dtype=float) + off[:2]
    z0 = zins + off[2]
    l0 = 0.0
    ori = [float(v) for v in R[j, 3:6]]
    s_end = float((R[-1, :2] + off[:2] - o) @ u) + extra
    c = 1.0 if cue >= 0 else -1.0

    # demonstrated insertion path (from the low-start j to the end) as a
    # function of progress s along u; linear extrapolation beyond its end
    Pl = R[j:, :3] + off
    Ol = R[j:, 3:6]
    S = (Pl[:, :2] - o) @ u
    S = np.maximum.accumulate(S)
    keep = [0] + [i for i in range(1, len(S)) if S[i] > S[i - 1] + 1e-5]
    S, Pl, Ol = S[keep], Pl[keep], Ol[keep]
    if len(S) >= 2:
        dirv = (Pl[-1] - Pl[0]) / max(1e-6, float(S[-1] - S[0]))
    else:
        dirv = np.array([u[0], u[1], 0.0])
    dirv[2] = 0.0

    def pose(s, dl, dz):
        if len(S) >= 2 and s <= S[-1]:
            q = np.array([np.interp(s, S, Pl[:, k]) for k in range(3)])
        elif len(S) >= 1:
            q = Pl[-1] + (s - S[-1]) * dirv
        else:
            q = np.array([o[0] + s * u[0], o[1] + s * u[1], z0])
        q[2] = z0 if len(S) < 2 else q[2]
        xy = q[:2] + (l0 + dl) * lv
        if len(S) >= 2:
            sc = min(max(s, float(S[0])), float(S[-1]))
            oo = [float(np.interp(sc, S, Ol[:, k])) for k in range(3)]
        else:
            oo = ori
        return [float(xy[0]), float(xy[1]), float(q[2]) + dz] + oo

    def s_now():
        return float((np.asarray(robot.now().tcp, dtype=float)[:2] - o) @ u)

    def yaw_dev():
        return _wrap(float(robot.now().tcp[5]) - pose(s_now(), 0.0, 0.0)[5])

    def push(dl, dz, budget):
        s_cmd = s_now()
        hist = []
        for k in range(budget):
            st = s_now()
            s_cmd = min(s_cmd + 0.0005, st + 0.004)
            _cmd(robot, pose(s_cmd, dl, dz), -1.0, stats); stats["steps"] += 1
            st = s_now()
            hist.append(st)
            if st >= s_end - 0.002:
                return "end", st
            if len(hist) > 8 and hist[-1] - hist[-9] < 0.0005 and s_cmd - st > 0.0025:
                return "stall", st
        return "budget", s_now()

    def move_to(s, dl, dz, nsteps):
        f = robot.now()
        cur = np.asarray(f.tcp, dtype=float)
        tgt = np.array(pose(s, dl, dz))
        for k in range(nsteps):
            a = (k + 1.0) / nsteps
            p = list(cur[:3] * (1 - a) + tgt[:3] * a) + list(tgt[3:6])
            _cmd(robot, p, -1.0, stats); stats["steps"] += 1

    dl, dz = 0.0, 0.0
    res, st = push(dl, dz, 300)
    stats["tries"].append([0.0, 0.0, res, round(st, 4), round(yaw_dev(), 3)])
    if res != "stall":
        stats["done"] = True
    else:
        if abs(yaw_dev()) > 0.01:
            c = 1.0 if yaw_dev() > 0 else -1.0
        stats["cue"] = c
        for t in range(int(min(tries, len(_SEARCH)))):
            s_back = st - 0.006
            move_to(s_back, dl, dz, 8)
            for k in range(3):
                _cmd(robot, pose(s_back, dl, dz), -1.0, stats); stats["steps"] += 1
            dl = c * _SEARCH[t][0] * 0.001
            dz = _SEARCH[t][1] * 0.001
            move_to(s_back, dl, dz, 5)
            res, st2 = push(dl, dz, 120)
            stats["tries"].append([round(dl, 4), round(dz, 4), res, round(st2, 4), round(yaw_dev(), 3)])
            if res != "stall":
                stats["done"] = True
                break
            st = max(st2, st - 0.004)
    p = list(robot.now().tcp[:3]) + ori
    for k in range(30):
        _cmd(robot, p, -1.0, stats); stats["steps"] += 1
    stats["tcp"] = [round(float(v), 4) for v in robot.now().tcp[:3]]
    return stats

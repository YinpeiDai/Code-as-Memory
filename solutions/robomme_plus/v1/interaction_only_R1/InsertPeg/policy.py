"""InsertPeg policy (RoboMME-Plus): imitate the demo video, but re-locate the hole.

Plus evidence (attempt 1): the reset scene equals the video scene, yet the box hole in
execution was ~1 cm away from where the video peg went in.  The policy therefore follows the
demonstrated path only up to a stand-off pose in front of the box, measures the hole floor in
the wrist depth image in both the demo frame and the live frame at that same pose, shifts the
remaining insertion path by the measured hole displacement and inserts with stall detection.

Original RoboMME notes:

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
_PUSH_EXTRA = 0.08     # extra push beyond the demonstrated end (m)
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




# --------------------------------------------------------------------------------------
# Plus additions: hole localisation from wrist depth and offset-corrected insertion
# --------------------------------------------------------------------------------------
_SETTLE = 12            # hold steps before a depth measurement
_STALL = 0.008          # along-axis lag (m) that counts as a jam
_INSERT_EXTRA = 0.02    # push beyond demonstrated end (m)
_MAX_OFF = 0.03         # largest believable hole displacement (m)
_RETRACT = 0.025        # back-off distance after a jam (m)


def _backproject(depth, K, E):
    """World points (N,3) of valid pixels of an int16-mm optical-axis depth image."""
    D = np.asarray(depth, dtype=float)
    K = np.asarray(K, dtype=float)
    E = np.asarray(E, dtype=float)
    H, W = D.shape
    z = D / 1000.0
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    x = (u - K[0, 2]) / K[0, 0] * z
    y = (v - K[1, 2]) / K[1, 1] * z
    pc = np.stack([x.ravel(), y.ravel(), z.ravel()], 1)
    ok = D.ravel() > 0
    pc = pc[ok]
    return (pc - E[:, 3]) @ E[:, :3]


def _axes(u):
    u3 = np.array([u[0], u[1], 0.0])
    u3 = u3 / max(1e-9, float(np.linalg.norm(u3)))
    v3 = np.array([-u3[1], u3[0], 0.0])
    return u3, v3


def _hole_measure(f, u):
    """Hole floor seen through the opening ahead of the held peg (wrist depth).

    Returns {hv: world coordinate of hole centre along v (horizontal, perpendicular to the
    insertion axis u), hz: floor height, width, n} or None.  The floor is the largest
    horizontal patch below the TCP height, ahead of the TCP, lying beyond the box-face line."""
    dep = getattr(f, "wrist_depth", None)
    K = getattr(f, "wrist_K", None)
    E = getattr(f, "wrist_extrinsic", None)
    T = getattr(f, "tcp", None)
    if dep is None or K is None or E is None or T is None:
        return None
    T = np.asarray(T, dtype=float).ravel()
    Q = _backproject(dep, K, E)
    u3, v3 = _axes(u)
    rel = Q - T[:3]
    qu = rel @ u3
    qv = rel @ v3
    qz = Q[:, 2]
    zt = float(T[2])
    sel = (np.abs(qv) < 0.04) & (qz > 0.012) & (qz < zt - 0.002) & (qu > 0.02) & (qu < 0.25)
    if int(sel.sum()) < 30 or zt - 0.002 - 0.012 < 0.003:
        return None
    bins = np.arange(0.012, zt - 0.002 + 1e-9, 0.001)
    h, b = np.histogram(qz[sel], bins=bins)
    best = None
    for k in np.argsort(-h)[:4]:
        zm = b[k] + 0.0005
        c = sel & (np.abs(qz - zm) < 0.0012)
        if int(c.sum()) < 30:
            continue
        u0 = float(np.percentile(qu[c], 2))
        u1 = float(np.percentile(qu[c], 98))
        if u1 - u0 < 0.006:
            continue
        fl = c & (qu > u0 + 0.003)
        if int(fl.sum()) < 20:
            continue
        uf = float(np.percentile(qu[fl], 2))
        near = fl & (qu < uf + 0.008)
        vv = qv[near] if int(near.sum()) > 10 else qv[fl]
        lo = float(np.percentile(vv, 3))
        hi = float(np.percentile(vv, 97))
        n = int(fl.sum())
        if best is None or n > best["n"]:
            best = {"hv": float(T[:3] @ v3) + 0.5 * (lo + hi), "hz": float(np.median(qz[fl])),
                    "width": hi - lo, "n": n, "uf": uf}
    return best


def _insert_axis(ref, j):
    """Unit horizontal insertion axis from the demonstrated low segment ref[j:]."""
    P = np.array([r[:3] for r in ref], dtype=float)
    disp = P[-1, :2] - P[j, :2]
    if float(np.linalg.norm(disp)) < 0.01:
        return None
    d = disp / float(np.linalg.norm(disp))
    return [float(d[0]), float(d[1])]


def _demo_measure_point(demo_frames, j, u, step0):
    """Pick the demo frame in the insertion segment where the hole floor is best visible."""
    cands = [f for f in demo_frames if int(f.step) - step0 >= j]
    best = None
    for f in cands[::2]:
        m = _hole_measure(f, u)
        if m is None or m["width"] < 0.012 or m["width"] > 0.035:
            continue
        if best is None or m["n"] > best[1]["n"]:
            best = (int(f.step) - step0, m)
    return best


def _median_measure(frames, u, count=5):
    ms = []
    for f in list(frames)[-count:]:
        m = _hole_measure(f, u)
        if m is not None and 0.010 < m["width"] < 0.035:
            ms.append(m)
    if not ms:
        return None
    return {"hv": float(np.median([m["hv"] for m in ms])), "hz": float(np.median([m["hz"] for m in ms])),
            "width": float(np.median([m["width"] for m in ms])), "n": int(np.median([m["n"] for m in ms])),
            "count": len(ms)}


def _offset_from(meas, demo_hole, u):
    _, v3 = _axes(u)
    dv = float(np.clip(meas["hv"] - demo_hole[0], -_MAX_OFF, _MAX_OFF))
    dz = float(np.clip(meas["hz"] - demo_hole[1], -_MAX_OFF, _MAX_OFF))
    return [float(dv * v3[0]), float(dv * v3[1]), dz]


_FIELDS = ("ref", "close_index", "source", "stage", "axis", "k_meas", "demo_hole", "offset", "tries", "notes")


def perceive_decide(obs, goal, memory, last):
    """Stage machine: follow the demo to a stand-off pose before the box (act_follow_demo),
    measure the hole there and compare with the demo frame at the same pose, shift and verify
    (act_move_to), insert along the demonstrated axis with jam detection (act_insert); on a
    jam back off (act_retract), re-measure and retry; finally hold."""
    mem = {k: memory.get(k) for k in _FIELDS}
    stage = mem["stage"]
    if stage is None:
        demo = [f for f in obs.frames if getattr(f, "phase", "") == "demo"]
        built = _build_reference(demo) if demo else None
        if built is None:
            mem["stage"] = "no_demo"
            return {"memory": mem, "act": {"tool": "act_hold", "args": {"steps": 30}}}
        ref = built["ref"]
        step0 = int(min(int(f.step) for f in demo))
        _, j, _ = _push_plan(ref)
        axis = _insert_axis(ref, j)
        mem.update(ref=ref, close_index=built["close"], source=built["source"], tries=0, notes="")
        bestm = _demo_measure_point(demo, j, axis, step0) if axis is not None else None
        if bestm is None:
            # no hole evidence: fall back to the original replay + push
            mem["stage"] = "follow"
            return {"memory": mem, "act": {"tool": "act_follow_demo",
                                           "args": {"ref": ref, "close_index": built["close"]}}}
        k, m = bestm
        mem.update(axis=[axis[0], axis[1], 0.0], k_meas=int(k),
                   demo_hole=[m["hv"], m["hz"], m["width"]], stage="measure")
        return {"memory": mem, "act": {"tool": "act_follow_demo",
                                       "args": {"ref": ref, "close_index": built["close"],
                                                "end_index": int(k), "settle": _SETTLE}}}
    if stage == "follow":
        mem["stage"] = "push"
        return {"memory": mem, "act": {"tool": "act_push", "args": {"ref": mem["ref"], "extra": 0.03}}}
    ref, k, u = mem["ref"], mem["k_meas"], mem["axis"]
    if stage in ("measure", "verify", "remeasure"):
        meas = _median_measure(obs.frames, u)
        if meas is None:
            off = mem["offset"] or [0.0, 0.0, 0.0]
            mem["notes"] = (mem["notes"] or "") + "|nomeas:" + stage
        else:
            new = _offset_from(meas, mem["demo_hole"], u)
            if stage == "verify" and mem["offset"]:
                off = [0.5 * (a + b) for a, b in zip(mem["offset"], new)]
            else:
                off = new
            mem["notes"] = (mem["notes"] or "") + "|%s:%.4f,%.4f,%.4f w%.4f" % (stage, new[0], new[1], new[2], meas["width"])
        mem["offset"] = [float(x) for x in off]
        if stage == "measure":
            tgt = [ref[k][i] + (off[i] if i < 3 else 0.0) for i in range(6)]
            mem["stage"] = "verify"
            return {"memory": mem, "act": {"tool": "act_move_to",
                                           "args": {"pose": tgt, "grip": -1.0, "settle": _SETTLE}}}
        mem["stage"] = "insert"
        return {"memory": mem, "act": {"tool": "act_insert",
                                       "args": {"ref": ref, "start": int(k), "offset": mem["offset"],
                                                "axis": u, "extra": _INSERT_EXTRA}}}
    if stage == "insert":
        jam = isinstance(last, str) and '"stalled": true' in last
        if jam and (mem["tries"] or 0) < 2:
            mem["tries"] = (mem["tries"] or 0) + 1
            mem["stage"] = "remeasure"
            return {"memory": mem, "act": {"tool": "act_retract",
                                           "args": {"axis": u, "dist": _RETRACT, "settle": _SETTLE}}}
        mem["stage"] = "hold"
        return {"memory": mem, "act": {"tool": "act_hold", "args": {"steps": 40}}}
    mem["stage"] = "hold"
    return {"memory": mem, "act": {"tool": "act_hold", "args": {"steps": 40}}}


def act_follow_demo(robot, ref, close_index, end_index=-1, settle=0):
    """Track the demonstrated per-step TCP reference [x,y,z,r,p,y,closed] with a velocity
    lead up to ref[end_index] (whole path if -1), waiting at the grasp pose before closing,
    then hold the last pose for `settle` steps."""
    stats = {"rejected": 0, "last_error": None, "steps": 0, "grasp_wait": 0}
    R = _unwrap_rows([r[:6] for r in ref])
    closed = [r[6] > 0.5 for r in ref]
    n = len(R) if int(end_index) < 0 else min(len(R), int(end_index) + 1)
    f = robot.now()
    cur = np.array([float(v) for v in f.tcp[:6]])
    gap = _pos_err(f, R[0])
    nap = int(min(200, max(0, math.ceil(gap / 0.004))))
    for j in range(nap):
        a = (j + 1.0) / nap
        p = cur.copy()
        p[:3] = (1 - a) * cur[:3] + a * R[0, :3]
        for kk in (3, 4, 5):
            p[kk] = cur[kk] + a * _wrap(R[0, kk] - cur[kk])
        _cmd(robot, p, 1.0, stats); stats["steps"] += 1
    for i in range(n - 1):
        nxt = R[i + 1]
        tgt = nxt + _LEAD * (nxt - R[i])
        grip = -1.0 if closed[i + 1] else 1.0
        if closed[i + 1] and not closed[i]:
            for w in range(40):
                if _pos_err(robot.now(), R[i + 1]) < 0.003:
                    break
                _cmd(robot, R[i + 1], 1.0, stats); stats["grasp_wait"] += 1; stats["steps"] += 1
        _cmd(robot, tgt, grip, stats); stats["steps"] += 1
    last_grip = -1.0 if closed[n - 1] else 1.0
    for i in range(int(max(0, settle))):
        _cmd(robot, R[n - 1], last_grip, stats); stats["steps"] += 1
    f = robot.now()
    stats["final_err"] = _pos_err(f, R[n - 1])
    stats["fingers"] = _finger(f)
    return stats


def act_move_to(robot, pose, grip=-1.0, speed=0.002, settle=10):
    """Move the TCP linearly to absolute pose [x,y,z,r,p,y] at `speed` m/step with gripper
    command `grip`, then hold for `settle` steps. Reports final position error."""
    stats = {"rejected": 0, "last_error": None, "steps": 0}
    f = robot.now()
    cur = np.array([float(v) for v in f.tcp[:6]])
    tgt = np.array([float(v) for v in pose[:6]])
    dist = float(np.linalg.norm(tgt[:3] - cur[:3]))
    n = int(min(300, max(1, math.ceil(dist / max(1e-4, speed)))))
    for j in range(n):
        a = (j + 1.0) / n
        p = cur.copy()
        p[:3] = (1 - a) * cur[:3] + a * tgt[:3]
        for kk in (3, 4, 5):
            p[kk] = cur[kk] + a * _wrap(tgt[kk] - cur[kk])
        _cmd(robot, p, grip, stats); stats["steps"] += 1
    for j in range(int(max(0, settle))):
        _cmd(robot, tgt, grip, stats); stats["steps"] += 1
    stats["final_err"] = _pos_err(robot.now(), tgt)
    stats["fingers"] = _finger(robot.now())
    return stats


def act_insert(robot, ref, start, offset, axis, extra=0.02):
    """Insert: follow ref[start:] shifted by world `offset` [dx,dy,dz] (gripper closed), then
    push `extra` m further along horizontal `axis`.  Stops when the TCP lags the commanded
    along-axis progress by more than the jam threshold (reports stalled=true and depth)."""
    stats = {"rejected": 0, "last_error": None, "steps": 0, "stalled": False}
    R = _unwrap_rows([r[:6] for r in ref])
    off = np.array([float(offset[0]), float(offset[1]), float(offset[2])])
    u3, _ = _axes(axis)
    path = []
    # start from the reference index nearest (along the axis) to the current TCP
    f = robot.now()
    p0 = np.asarray(f.tcp[:3], dtype=float)
    s = int(start)
    while s < len(R) - 1 and float((R[s + 1, :3] + off - p0) @ u3) <= 0.0:
        s += 1
    for i in range(s, len(R)):
        q = R[i].copy()
        q[:3] = q[:3] + off
        path.append(q)
    last = path[-1].copy()
    nex = int(max(0, math.ceil(float(extra) / _PUSH_STEP)))
    for i in range(nex):
        q = last.copy()
        q[:3] = last[:3] + u3 * (i + 1.0) * _PUSH_STEP
        path.append(q)
    base = p0.copy()
    prev = path[0]
    held = None
    for i in range(len(path)):
        q = path[i]
        tgt = q.copy()
        if i > 0:
            tgt[:3] = q[:3] + _LEAD * (q[:3] - prev[:3])
        prev = q
        _cmd(robot, tgt, -1.0, stats); stats["steps"] += 1
        now = np.asarray(robot.now().tcp[:3], dtype=float)
        lag = float((q[:3] - base) @ u3) - float((now - base) @ u3)
        if lag > _STALL:
            stats["stalled"] = True
            held = now
            break
    now = np.asarray(robot.now().tcp[:6], dtype=float)
    if held is not None:
        hp = list(path[0])
        hp[:3] = [float(x) for x in now[:3]]
        for i in range(10):
            _cmd(robot, hp, -1.0, stats); stats["steps"] += 1
    else:
        for i in range(20):
            _cmd(robot, path[-1], -1.0, stats); stats["steps"] += 1
    stats["depth"] = float((np.asarray(robot.now().tcp[:3]) - base) @ u3)
    stats["start_index"] = s
    stats["fingers"] = _finger(robot.now())
    return stats


def act_retract(robot, axis, dist=0.025, settle=10):
    """Back the TCP off by `dist` m against horizontal `axis` (gripper kept closed), hold."""
    stats = {"rejected": 0, "last_error": None, "steps": 0}
    u3, _ = _axes(axis)
    f = robot.now()
    cur = np.array([float(v) for v in f.tcp[:6]])
    n = int(max(1, math.ceil(float(dist) / 0.002)))
    p = cur.copy()
    for j in range(n):
        p = cur.copy()
        p[:3] = cur[:3] - u3 * float(dist) * (j + 1.0) / n
        _cmd(robot, p, -1.0, stats); stats["steps"] += 1
    for j in range(int(max(0, settle))):
        _cmd(robot, p, -1.0, stats); stats["steps"] += 1
    stats["fingers"] = _finger(robot.now())
    return stats
def act_push(robot, ref, extra=0.08):
    """Continue the demonstrated final insertion push along the peg axis by
    `extra` metres beyond the demonstrated end (gripper closed), then hold."""
    stats = {"rejected": 0, "last_error": None, "steps": 0}
    R = _unwrap_rows([r[:6] for r in ref])
    d, j, zins = _push_plan(ref)
    last = R[-1].copy()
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

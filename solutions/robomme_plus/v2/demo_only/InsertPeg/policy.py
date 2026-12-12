"""InsertPeg (RoboMME-Plus) policy: reproduce the task-provided demonstration video.

Evidence (3 assigned Plus recordings, see task_analysis.md): the execution scene
is reset to the same geometry as the instruction video (front depth identical
at reset, same start joints); only the lighting/appearance differs.  The expert
execution reproduces the video's TCP path exactly up to and after the grasp.
The policy reconstructs the demonstrated per-step TCP path from the demo frames
(measured tcp, or the wrist-camera extrinsic through a fixed hand-eye
transform) and the grasp instant (finger widths).  It then recovers feed-forward
pose commands from that path with an inverse controller model fitted on the
demos' (measured tcp, expert command) pairs, adds a small position feedback
term, and finishes with a push along the demonstrated insertion axis followed
by small offset retries if the episode has not ended.
"""

# Hand-eye: wrist camera pose expressed in the TCP frame (verified on the Plus
# recordings: max position error 8e-6 m, angle error 1.1e-4 rad).
_CAM_OFF = [0.0465, -0.0200, -0.0674]
_CAM_R = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
_CLOSE_THR = 0.03       # finger width below which the demo gripper is closed
_LOST_THR = 0.003       # closed finger width below which no peg is held
# Inverse controller model fitted on demo data (scratch/fit_ctrl.py):
#   cmd[t] = P[t] + K1 (P[t+1]-P[t]) + K0 (P[t]-P[t-1]) + K2 (P[t+2]-P[t+1])
# recovers recorded expert commands with 0.4 mm mean / 3 mm max error.
_K1 = 2.3819
_K0 = -0.4604
_K2 = 0.6053
_KFB = 0.3              # position feedback gain on (reference - measured)
_FB_CLIP = 0.01         # max feedback correction (m)
_PUSH_STEP = 0.0015     # push increment per control step (m)
_STEP_BUDGET = 1400     # stay below the 1500 step calls per action
# (lateral, vertical) offsets in metres for successive insertion retries
_RETRY = [[0.0, 0.0], [0.0, 0.0025], [0.0, -0.0025], [0.0025, 0.0], [-0.0025, 0.0],
          [0.0, 0.005], [0.0, -0.005]]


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


def _frame_order_steps(rows):
    """Steps used as the time axis; falls back to frame order if steps are unusable."""
    st = [r[0] for r in rows]
    ok = all(st[i + 1] > st[i] for i in range(len(st) - 1))
    if ok and len(st) > 1 and (st[-1] - st[0]) <= 4 * len(st):
        return [float(s) for s in st]
    return [float(i) for i in range(len(st))]


def _build_reference(demo_frames):
    """Per-control-step reference [x,y,z,r,p,y,closed] and close index from demo frames."""
    for source in ("tcp", "wrist"):
        rows = []
        for idx, f in enumerate(demo_frames):
            pose = _frame_pose(f, source)
            if pose is None:
                continue
            s = getattr(f, "step", None)
            try:
                s = int(s)
            except (TypeError, ValueError):
                s = idx
            rows.append((s, idx, pose, _finger(f)))
        if len(rows) < 10:
            continue
        rows.sort(key=lambda r: (r[0], r[1]))
        dedup = []
        for r in rows:
            if dedup and r[0] == dedup[-1][0]:
                continue
            dedup.append(r)
        if len(dedup) < 10:
            dedup = sorted(rows, key=lambda r: r[1])
            dedup = [(i, r[1], r[2], r[3]) for i, r in enumerate(dedup)]
        steps = _frame_order_steps(dedup)
        P = _unwrap_rows([r[2] for r in dedup])
        fing = [r[3] for r in dedup]
        travel = float(np.sum(np.linalg.norm(np.diff(P[:, :3], axis=0), axis=1)))
        if travel < 0.05:
            continue                    # no informative motion in this source
        st = np.array(steps, dtype=float)
        grid = np.arange(st[0], st[-1] + 0.5)
        Q = np.stack([np.interp(grid, st, P[:, k]) for k in range(6)], 1)
        close = -1
        if all(w is not None for w in fing):
            W = np.interp(grid, st, np.array(fing, dtype=float))
            idx = [i for i in range(len(W)) if W[i] < _CLOSE_THR]
            close = idx[0] if idx else -1
        if close < 1:
            # no finger evidence: grasp at the lowest z in the first half (+ settle)
            half = max(2, len(Q) // 2)
            close = min(len(Q) - 1, int(np.argmin(Q[:half, 2])) + 3)
        ref = []
        for i in range(len(Q)):
            ref.append([float(v) for v in Q[i]] + [1.0 if i >= close else 0.0])
        return {"source": source, "ref": ref, "close": int(close), "travel": travel}
    return None


def _ff_commands(R):
    """Feed-forward pose commands that reproduce the measured path R (n x 6)."""
    R = np.asarray(R, dtype=float)
    n = len(R)
    k = min(5, n - 1)
    v = (R[-1] - R[-1 - k]) / max(1, k) if k > 0 else np.zeros(6)
    # pad: one copy before the start; continue the final velocity after the end
    ext = np.vstack([R[:1], R, R[-1:] + v, R[-1:] + 2.0 * v])
    C = np.zeros_like(R)
    for i in range(n):
        pm, p0, p1, p2 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
        C[i] = p0 + _K1 * (p1 - p0) + _K0 * (p0 - pm) + _K2 * (p2 - p1)
    return C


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
    """One native step towards an absolute pose; angles are wrapped to [-pi, pi)."""
    if stats["steps"] >= _STEP_BUDGET:
        stats["budget_hit"] = True
        return robot.now()
    stats["steps"] += 1
    a = [float(pose[0]), float(pose[1]), float(pose[2]),
         _wrap(float(pose[3])), _wrap(float(pose[4])), _wrap(float(pose[5]))]
    try:
        return robot.step(a[0], a[1], a[2], a[3], a[4], a[5], float(grip))
    except Exception as e:     # IK/motion rejection; EpisodeEnd is not an Exception
        stats["rejected"] += 1
        stats["last_error"] = str(e)[:120]
        if "limit exceeded" in str(e):
            stats["budget_hit"] = True
            stats["steps"] = _STEP_BUDGET
        return robot.now()


def _pos(f):
    v = getattr(f, "tcp", None)
    if v is None:
        return None
    v = np.asarray(v, dtype=float).ravel()
    if v.size < 3 or not np.isfinite(v[:3]).all():
        return None
    return v[:3]


def _pos_err(f, pose):
    p = _pos(f)
    if p is None:
        return 0.0
    return float(np.linalg.norm(p - np.asarray(pose[:3], dtype=float)))


def _scene_diff(frames):
    """Fraction of front-depth pixels that differ by >10 mm between the first demo
    frame and the latest execution frame (diagnostic: is the reset the same scene?)."""
    demo = [f for f in frames if getattr(f, "phase", "") == "demo"]
    ex = [f for f in frames if getattr(f, "phase", "") != "demo"]
    if not demo or not ex:
        return None
    a = getattr(demo[0], "front_depth", None)
    b = getattr(ex[-1], "front_depth", None)
    if a is None or b is None:
        return None
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape or a.size == 0:
        return None
    m = (a > 0) & (b > 0)
    if int(m.sum()) == 0:
        return None
    return float(np.mean(np.abs(a[m] - b[m]) > 10.0))


def _last_status(last):
    if isinstance(last, dict):
        return last
    return {}


def perceive_decide(obs, goal, memory, last):
    """First decision: extract the demonstrated TCP path from the instruction video
    and track it with act_follow_demo.  Then push along the insertion axis
    (act_push, with small offset retries) until the episode ends; finally hold."""
    mem = {}
    for k in ("ref", "close_index", "source", "stage", "push_round", "scene_diff"):
        mem[k] = memory.get(k) if isinstance(memory, dict) else None
    if mem["stage"] is None:
        frames = list(obs.frames)
        demo = [f for f in frames if getattr(f, "phase", "") == "demo"]
        built = _build_reference(demo) if demo else None
        mem["scene_diff"] = _scene_diff(frames)
        mem["push_round"] = 0
        if built is None:
            mem["stage"] = "no_demo"
            return {"memory": mem, "act": {"tool": "act_hold", "args": {"steps": 30}}}
        mem["ref"] = built["ref"]
        mem["close_index"] = int(built["close"])
        mem["source"] = built["source"]
        mem["stage"] = "follow"
        return {"memory": mem, "act": {"tool": "act_follow_demo",
                                       "args": {"ref": built["ref"], "close_index": int(built["close"])}}}
    ref = mem["ref"]
    rnd = mem["push_round"] if isinstance(mem["push_round"], int) else 0
    holding = True
    w = _finger(obs.current) if obs.frames else None
    if w is not None and w < _LOST_THR:
        holding = False          # gripper closed on nothing: the peg was lost
    if mem["stage"] in ("follow", "push") and ref and holding and rnd < len(_RETRY):
        off = _RETRY[rnd]
        mem["stage"] = "push"
        mem["push_round"] = rnd + 1
        return {"memory": mem, "act": {"tool": "act_push",
                                       "args": {"ref": ref, "extra": 0.03 if rnd == 0 else 0.04,
                                                "lateral": float(off[0]), "vertical": float(off[1]),
                                                "retract": 0.0 if rnd == 0 else 0.04}}}
    mem["stage"] = "hold"
    return {"memory": mem, "act": {"tool": "act_hold", "args": {"steps": 40}}}


def act_follow_demo(robot, ref, close_index):
    """Reproduce the demonstrated per-step TCP reference [x,y,z,r,p,y,closed]:
    model-inverted feed-forward commands plus small position feedback; waits at
    the grasp pose until reached before closing the gripper."""
    stats = {"rejected": 0, "last_error": None, "steps": 0, "grasp_wait": 0,
             "budget_hit": False, "max_err": 0.0}
    R = _unwrap_rows([r[:6] for r in ref])
    closed = [r[6] > 0.5 for r in ref]
    n = len(R)
    C = _ff_commands(R)
    # approach the first reference pose if the robot starts elsewhere
    f = robot.now()
    cur = np.array([float(v) for v in f.tcp[:6]])
    gap = _pos_err(f, R[0])
    nap = int(min(200, max(0, math.ceil(gap / 0.004)))) if gap > 0.003 else 0
    for j in range(nap):
        a = (j + 1.0) / nap
        p = cur.copy()
        p[:3] = (1 - a) * cur[:3] + a * R[0, :3]
        for k in (3, 4, 5):
            p[k] = cur[k] + a * _wrap(R[0, k] - cur[k])
        _cmd(robot, p, 1.0, stats)
    if nap:
        for j in range(20):
            if _pos_err(robot.now(), R[0]) < 0.002:
                break
            _cmd(robot, R[0], 1.0, stats)
    for i in range(n - 1):
        if stats["budget_hit"]:
            break
        grip = -1.0 if closed[i + 1] else 1.0
        if closed[i + 1] and not closed[i]:
            # make sure we are at the grasp pose before closing
            for w in range(40):
                if _pos_err(robot.now(), R[i + 1]) < 0.003:
                    break
                _cmd(robot, R[i + 1], 1.0, stats)
                stats["grasp_wait"] += 1
        p = _pos(robot.now())
        tgt = np.array(C[i], dtype=float)
        if p is not None:
            e = R[i, :3] - p
            en = float(np.linalg.norm(e))
            stats["max_err"] = max(stats["max_err"], en)
            corr = _KFB * e
            cn = float(np.linalg.norm(corr))
            if cn > _FB_CLIP:
                corr = corr * (_FB_CLIP / cn)
            tgt[:3] = tgt[:3] + corr
        _cmd(robot, tgt, grip, stats)
    f = robot.now()
    stats["final_err"] = _pos_err(f, R[-1])
    stats["fingers"] = _finger(f)
    return stats


def act_push(robot, ref, extra=0.03, lateral=0.0, vertical=0.0, retract=0.0):
    """Insertion push along the demonstrated peg axis (gripper closed).
    Optionally first retract `retract` m along the axis, shift by `lateral`
    (perpendicular, horizontal) and `vertical` metres, then push to `extra`
    metres beyond the demonstrated end, and hold."""
    stats = {"rejected": 0, "last_error": None, "steps": 0, "budget_hit": False}
    R = _unwrap_rows([r[:6] for r in ref])
    d, j, zins = _push_plan(ref)
    last = R[-1].copy()
    ori = R[-1, 3:6]
    if d is None:
        for i in range(30):
            _cmd(robot, last, -1.0, stats)
        stats["pushed"] = 0.0
        return stats
    perp = [-d[1], d[0]]
    f = robot.now()
    cp = _pos(f)
    start = np.array(cp if cp is not None else last[:3], dtype=float)
    base = np.array([last[0], last[1], last[2]])
    # current displacement along the axis relative to the demonstrated end
    s_cur = float((start[0] - base[0]) * d[0] + (start[1] - base[1]) * d[1])
    path = []
    s = s_cur
    if retract > 0:
        while s > s_cur - retract:
            s -= _PUSH_STEP
            path.append((s, 0.0))
        nshift = 10
        for i in range(nshift):
            path.append((s, (i + 1.0) / nshift))
    while s < extra:
        s += _PUSH_STEP
        path.append((s, 1.0))
    p = [float(v) for v in start[:3]] + [float(v) for v in ori]
    for s, a in path:
        if stats["budget_hit"]:
            break
        x = base[0] + d[0] * s + a * lateral * perp[0]
        y = base[1] + d[1] * s + a * lateral * perp[1]
        z = base[2] + a * vertical
        p = [x, y, z, float(ori[0]), float(ori[1]), float(ori[2])]
        _cmd(robot, p, -1.0, stats)
    for i in range(30):
        _cmd(robot, p, -1.0, stats)
    f = robot.now()
    stats["pushed"] = extra
    stats["dir"] = d
    stats["fingers"] = _finger(f)
    stats["final_err"] = _pos_err(f, p)
    return stats


def act_hold(robot, steps=30):
    """Hold the current TCP pose (gripper state from finger width) for `steps` steps."""
    f = robot.now()
    w = _finger(f)
    grip = -1.0 if (w is not None and w < _CLOSE_THR) else 1.0
    v = getattr(f, "tcp", None)
    stats = {"rejected": 0, "last_error": None, "steps": 0, "budget_hit": False}
    if v is None or len(v) < 6:
        stats["error"] = "no tcp"
        return stats
    p = [float(x) for x in v[:6]]
    for j in range(int(max(1, min(200, steps)))):
        _cmd(robot, p, grip, stats)
    return stats

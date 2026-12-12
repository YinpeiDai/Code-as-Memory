"""InsertPeg policy (RoboMME-Plus): imitate the task video up to the pre-insertion pose,
then align the held peg with the box hole using wrist depth, and insert along the peg axis.

Evidence: execution scene starts identical to the video and replaying the demonstrated TCP
path reproduces the grasp exactly (demos 0-2, R001).  But the hole position at insertion time
differs from the video (R001: hole 6-7 mm lower and ~10 mm lateral; recorded expert executions
insert 5-8 mm lower than their videos), so the final insertion is closed-loop on wrist depth
(see perception.py).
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
        return {"source": source, "ref": ref, "close": int(close), "travel": travel, "step0": int(st[0])}
    return None



_LAT_BIAS = -0.0009     # lateral perception bias fitted on 7 successful insertions (m)
_MEAS_AF = 0.11         # preferred face distance ahead of TCP for measuring (m)
_MEAS_REMAIN = 0.07     # stop following when the demo has this much axial travel left (m)
_ALIGN_TOL = 0.0012     # accept alignment when |db|,|dz| below this (m)
_MAX_ALIGN = 4
_GRASP_TOL = 0.0007     # close only when within 0.7 mm of the demonstrated grasp pose and settled
_ROLL_TOL = 0.005       # rad; re-roll the TCP when the held peg's roll differs from the video's
_MAX_RETRY = 2
_SEARCH = [[0.0, 0.0], [0.0005, 0.0], [-0.0005, 0.0], [0.0, -0.0005], [0.0, 0.0005],
           [0.001, 0.0], [-0.001, 0.0], [0.0, -0.001], [0.0, 0.001], [0.0005, -0.0005],
           [-0.0005, -0.0005], [0.0015, 0.0], [-0.0015, 0.0], [0.0, -0.0015], [0.0, 0.0015],
           [0.0, -0.003], [0.003, 0.0], [-0.003, 0.0]]


def _insert_plan(ref):
    """Low insertion segment of the demonstrated path: start index j, axis direction w (unit xy,
    from the last 3 cm of demonstrated travel), stop index for measuring, final pose."""
    P = _unwrap_rows([r[:6] for r in ref])
    n = len(P)
    hi = [i for i in range(n) if P[i, 2] > 0.1]
    k = hi[-1] if hi else 0
    zmin = float(np.min(P[k:, 2]))
    j = k
    while j < n - 1 and P[j, 2] > zmin + 0.006:
        j += 1
    fin = P[-1]
    # direction of the last ~3 cm of travel
    i0 = n - 1
    while i0 > j and float(np.linalg.norm(P[i0, :2] - fin[:2])) < 0.03:
        i0 -= 1
    d = fin[:2] - P[i0, :2]
    if float(np.linalg.norm(d)) < 0.005:
        d = fin[:2] - P[j, :2]
    if float(np.linalg.norm(d)) < 0.005:
        yaw = float(P[j, 5])
        d = np.array([math.cos(yaw), math.sin(yaw)])
    w = d / float(np.linalg.norm(d))
    stop = n - 1
    for i in range(j, n):
        if float((fin[:2] - P[i, :2]) @ w) <= _MEAS_REMAIN:
            stop = i
            break
    stop = max(stop, j)
    yaw = float(P[stop, 5])
    u = np.array([math.cos(yaw), math.sin(yaw)])
    if float(u @ w) < 0:
        u = -u
    return {"j": int(j), "stop": int(stop), "w": [float(w[0]), float(w[1])],
            "axis": [float(u[0]), float(u[1])], "ori": [float(x) for x in P[stop, 3:6]],
            "remain": float((fin[:2] - P[stop, :2]) @ w)}


def _rotate_about_axis(ori, axis, ang):
    """Orientation [r,p,y] rotated by ang (rad) about the horizontal world axis [ux,uy]."""
    u = np.array([float(axis[0]), float(axis[1]), 0.0])
    u = u / max(1e-9, float(np.linalg.norm(u)))
    K = np.array([[0.0, -u[2], u[1]], [u[2], 0.0, -u[0]], [-u[1], u[0], 0.0]])
    Rr = np.eye(3) + math.sin(ang) * K + (1.0 - math.cos(ang)) * (K @ K)
    R = Rr @ _rpy_to_R(float(ori[0]), float(ori[1]), float(ori[2]))
    out = _R_to_rpy(R)
    out[0] = float(ori[0]) + _wrap(out[0] - float(ori[0]))
    out[2] = float(ori[2]) + _wrap(out[2] - float(ori[2]))
    return [float(x) for x in out]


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



def _mem_defaults(memory):
    mem = dict(memory)
    for k in ("ref", "close_index", "source", "stage", "axis", "ori", "align", "retries",
              "fails", "log", "last_af", "roll_ref", "rolls"):
        mem.setdefault(k, None)
    return mem


def _note(mem, s):
    t = (mem.get("log") or "") + s + "; "
    mem["log"] = t[-1500:]


def perceive_decide(obs, goal, memory, last):
    """Decision stages: follow (replay the demo to the pre-insertion pose) -> align (wrist-depth
    hole/peg measurement and corrective moves) -> insert (push along the peg axis; on a block
    back off and re-align) -> hold."""
    mem = _mem_defaults(memory)
    if mem["stage"] is None:
        demo = [f for f in obs.frames if getattr(f, "phase", "") == "demo"]
        built = _build_reference(demo) if demo else None
        if built is None:
            mem["stage"] = "no_demo"
            return {"memory": mem, "act": {"tool": "act_hold", "args": {"steps": 30}}}
        plan = _insert_plan(built["ref"])
        mem["ref"] = built["ref"]
        mem["close_index"] = built["close"]
        mem["source"] = built["source"]
        mem["axis"] = plan["axis"]
        mem["ori"] = plan["ori"]
        mem["align"] = 0
        mem["retries"] = 0
        mem["fails"] = 0
        mem["last_af"] = None
        mem["stage"] = "align"
        mem["rolls"] = 0
        mem["roll_ref"] = None
        target_step = built["step0"] + plan["stop"]
        cand = [f for f in demo if int(f.step) == target_step]
        if cand:
            mem["roll_ref"] = _peg_roll(cand[0], plan["axis"])
        _note(mem, "plan stop=%d of %d remain=%.3f roll_ref=%s" % (plan["stop"], len(built["ref"]), plan["remain"],
              "%.4f" % mem["roll_ref"] if mem["roll_ref"] is not None else "-"))
        return {"memory": mem, "act": {"tool": "act_follow_demo",
                                       "args": {"ref": built["ref"][:plan["stop"] + 1],
                                                "close_index": built["close"], "settle": 8}}}
    if mem["stage"] == "align":
        f = obs.current
        tcp = [float(x) for x in np.asarray(f.tcp, dtype=float).ravel()[:6]]
        ori = mem["ori"]
        if mem["roll_ref"] is not None and mem["rolls"] < 2:
            roll_now = _peg_roll(f, mem["axis"])
            if roll_now is not None:
                dr = float(mem["roll_ref"] - roll_now)
                _note(mem, "roll now=%.4f d=%.4f" % (roll_now, dr))
                if abs(dr) > _ROLL_TOL:
                    mem["rolls"] += 1
                    new_ori = _rotate_about_axis(ori, mem["axis"], dr)
                    mem["ori"] = new_ori
                    tgt = tcp[:3] + list(new_ori)
                    return {"memory": mem, "act": {"tool": "act_move", "args": {"target": tgt, "settle": 10}}}
            mem["rolls"] = 2
        det = _detect(f, mem["axis"])
        if det.get("ok"):
            mem["axis"] = det["u"]
            u = np.array(det["u"])
            v = np.array([-u[1], u[0]])
            db = det["db"] + _LAT_BIAS
            dz = det["dz"]
            af = det["af"]
            mem["last_af"] = af
            _note(mem, "det db=%.4f dz=%.4f af=%.3f" % (db, dz, af))
            if (abs(db) < _ALIGN_TOL and abs(dz) < _ALIGN_TOL and mem["align"] >= 1) or mem["align"] >= _MAX_ALIGN:
                mem["stage"] = "insert"
                return {"memory": mem, "act": {"tool": "act_insert", "args": {
                    "axis": det["u"], "dist": float(af - 0.02), "ori": ori, "slow_from": float(max(0.0, af - 0.085)),
                    "lateral": [float(v[0] * db), float(v[1] * db), float(dz)], "offsets": _SEARCH}}}
            da = float(min(0.03, max(-0.02, af - _MEAS_AF)))
            tgt = [tcp[0] + db * v[0] + da * u[0], tcp[1] + db * v[1] + da * u[1], tcp[2] + dz] + list(ori)
            mem["align"] += 1
            return {"memory": mem, "act": {"tool": "act_move", "args": {"target": tgt}}}
        mem["fails"] += 1
        af = det.get("af")
        _note(mem, "nodet %s af=%s" % (det.get("why"), "%.3f" % af if af is not None else "-"))
        u = np.array(mem["axis"])
        if mem["fails"] > 4:
            mem["stage"] = "insert"
            dist = float((mem["last_af"] or 0.11) - 0.02)
            return {"memory": mem, "act": {"tool": "act_insert", "args": {
                "axis": mem["axis"], "dist": dist, "ori": ori, "slow_from": float(max(0.0, dist - 0.065)),
                "lateral": [0.0, 0.0, 0.0], "offsets": _SEARCH}}}
        if af is not None and af > 0.125:
            da = float(min(0.04, af - _MEAS_AF))
        elif af is not None and af < 0.09:
            da = -0.02
        else:
            da = -0.012
        dz = 0.004 if mem["fails"] % 2 == 0 else 0.0
        tgt = [tcp[0] + da * u[0], tcp[1] + da * u[1], tcp[2] + dz] + list(ori)
        return {"memory": mem, "act": {"tool": "act_move", "args": {"target": tgt}}}
    if mem["stage"] == "insert":
        res = last if isinstance(last, dict) else {}
        mem["retries"] += 1
        _note(mem, "insert end retries=%d" % mem["retries"])
        if mem["retries"] <= _MAX_RETRY:
            mem["stage"] = "align"
            mem["align"] = 0
            mem["fails"] = 0
            f = obs.current
            tcp = [float(x) for x in np.asarray(f.tcp, dtype=float).ravel()[:6]]
            u = np.array(mem["axis"])
            back = 0.015
            tgt = [tcp[0] - back * u[0], tcp[1] - back * u[1], tcp[2]] + list(mem["ori"])
            return {"memory": mem, "act": {"tool": "act_move", "args": {"target": tgt}}}
        mem["stage"] = "hold"
    return {"memory": mem, "act": {"tool": "act_hold", "args": {"steps": 40}}}

def act_follow_demo(robot, ref, close_index, settle=0):
    """Track the demonstrated per-step TCP reference [x,y,z,r,p,y,closed] with a
    velocity lead; waits at the grasp pose until reached before closing."""
    stats = {"rejected": 0, "last_error": None, "steps": 0, "grasp_wait": 0}
    R = _unwrap_rows([r[:6] for r in ref])
    closed = [r[6] > 0.5 for r in ref]
    n = len(R)
    # approach the first reference pose if the robot starts elsewhere
    f = robot.now()
    cur = np.array([float(v) for v in f.tcp[:6]])
    gap = _pos_err(f, R[0])
    nap = int(min(200, max(0, math.ceil(gap / 0.004))))
    for j in range(nap):
        a = (j + 1.0) / nap
        p = cur.copy()
        p[:3] = (1 - a) * cur[:3] + a * R[0, :3]
        for k in (3, 4, 5):
            p[k] = cur[k] + a * _wrap(R[0, k] - cur[k])
        _cmd(robot, p, 1.0, stats); stats["steps"] += 1
    for i in range(n - 1):
        nxt = R[i + 1]
        tgt = nxt + _LEAD * (nxt - R[i])
        grip = -1.0 if closed[i + 1] else 1.0
        if closed[i + 1] and not closed[i]:
            # make sure we are at the grasp pose before closing
            prev = np.asarray(robot.now().tcp[:3], dtype=float)
            for w in range(40):
                curp = np.asarray(robot.now().tcp[:3], dtype=float)
                moving = float(np.linalg.norm(curp - prev))
                prev = curp
                if _pos_err(robot.now(), R[i + 1]) < _GRASP_TOL and (w > 0 and moving < 0.0003):
                    break
                _cmd(robot, R[i + 1], 1.0, stats); stats["grasp_wait"] += 1; stats["steps"] += 1
        _cmd(robot, tgt, grip, stats); stats["steps"] += 1
    for k in range(int(max(0, min(60, settle)))):
        _cmd(robot, R[-1], -1.0 if closed[-1] else 1.0, stats); stats["steps"] += 1
    f = robot.now()
    stats["final_err"] = _pos_err(f, R[-1])
    stats["fingers"] = _finger(f)
    return stats



def act_move(robot, target, speed=0.0015, settle=8):
    """Move the TCP in a straight line to target [x,y,z,roll,pitch,yaw] with the gripper closed,
    at most `speed` m per step, then hold `settle` steps. Returns the final position error."""
    stats = {"rejected": 0, "last_error": None, "steps": 0}
    f = robot.now()
    cur = np.array([float(v) for v in f.tcp[:6]])
    tgt = np.array([float(v) for v in target[:6]])
    dist = float(np.linalg.norm(tgt[:3] - cur[:3]))
    rot = max(abs(_wrap(tgt[k] - cur[k])) for k in (3, 4, 5))
    n = int(min(200, max(1, math.ceil(dist / max(1e-4, speed)), math.ceil(rot / 0.004))))
    for j in range(n):
        a = (j + 1.0) / n
        p = cur.copy()
        p[:3] = (1 - a) * cur[:3] + a * tgt[:3]
        for k in (3, 4, 5):
            p[k] = cur[k] + a * _wrap(tgt[k] - cur[k])
        _cmd(robot, p, -1.0, stats); stats["steps"] += 1
    for j in range(int(max(0, min(60, settle)))):
        _cmd(robot, tgt, -1.0, stats); stats["steps"] += 1
    stats["final_err"] = _pos_err(robot.now(), tgt)
    stats["fingers"] = _finger(robot.now())
    return stats


def _push_once(robot, st, u, o, dist, slow_from, fast, slow, stats):
    """Push from st along u; blocked when, over the last 6 steps, the TCP advanced < 25 % of the
    commanded advance while lagging > 3 mm.  Returns (blocked, progress, last pose)."""
    s = 0.0
    p = [float(st[0]), float(st[1]), float(st[2])] + o
    blocked = False
    hs, hp = [], []
    n = 0
    while s < dist and n < 300:
        s = min(dist, s + (fast if s < slow_from else slow))
        q = st + s * u
        p = [float(q[0]), float(q[1]), float(q[2])] + o
        _cmd(robot, p, -1.0, stats); stats["steps"] += 1; n += 1
        prog = float((np.asarray(robot.now().tcp[:3], dtype=float) - st) @ u)
        hs.append(s); hp.append(prog)
        if n >= 8 and s - prog > 0.003 and (hp[-1] - hp[-7]) < 0.25 * (hs[-1] - hs[-7]):
            blocked = True
            break
    prog = float((np.asarray(robot.now().tcp[:3], dtype=float) - st) @ u)
    return blocked, prog, p


def act_insert(robot, axis, dist, ori, slow_from=0.03, lateral=None, offsets=None,
               fast=0.0015, slow=0.0006, max_tries=18):
    """Apply the residual `lateral` [dx,dy,dz] correction, then push the held peg along the unit
    xy `axis` for `dist` m (fast until `slow_from`, then slow) at fixed orientation `ori`.
    If blocked (TCP stalls while lagging the command), retreat to the start shifted by the
    next small search offset [d_lateral, d_z] (m, lateral = axis rotated +90 deg) and push again,
    up to max_tries pushes.  Success ends the episode inside this call."""
    stats = {"rejected": 0, "last_error": None, "steps": 0, "tries": []}
    f = robot.now()
    st0 = np.array([float(v) for v in f.tcp[:3]])
    if lateral is not None:
        st0 = st0 + np.array([float(v) for v in lateral[:3]])
    u = np.array([float(axis[0]), float(axis[1]), 0.0])
    u = u / max(1e-9, float(np.linalg.norm(u)))
    vl = np.array([-u[1], u[0], 0.0])
    ez = np.array([0.0, 0.0, 1.0])
    o = [float(v) for v in ori[:3]]
    offs = offsets if offsets else [[0.0, 0.0]]
    p = list(st0) + o
    prog = 0.0
    for k in range(int(min(max_tries, len(offs)))):
        st = st0 + float(offs[k][0]) * vl + float(offs[k][1]) * ez
        pre = 0.0
        if k > 0:
            # restart 12 mm before the contact point found by the previous push
            pre = max(0.0, prog - 0.012)
            st = st + pre * u
            # retreat along the axis, then move to the shifted start
            cur = np.asarray(robot.now().tcp[:3], dtype=float)
            back = cur - 0.006 * u
            for j in range(5):
                _cmd(robot, list(back) + o, -1.0, stats); stats["steps"] += 1
            cur = np.asarray(robot.now().tcp[:3], dtype=float)
            dd = float(np.linalg.norm(st - cur))
            nn = int(max(1, math.ceil(dd / fast)))
            for j in range(nn):
                a = (j + 1.0) / nn
                q = (1 - a) * cur + a * st
                _cmd(robot, [float(q[0]), float(q[1]), float(q[2])] + o, -1.0, stats); stats["steps"] += 1
            for j in range(4):
                _cmd(robot, list(st) + o, -1.0, stats); stats["steps"] += 1
        blocked, prog1, p = _push_once(robot, st, u, o, dist - pre, slow_from - pre, fast, slow, stats)
        prog = pre + prog1
        stats["tries"].append([round(float(offs[k][0]), 4), round(float(offs[k][1]), 4), round(prog, 4), bool(blocked)])
        if not blocked:
            for j in range(30):
                _cmd(robot, p, -1.0, stats); stats["steps"] += 1
            break
    stats["fingers"] = _finger(robot.now())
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

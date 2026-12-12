"""InsertPeg (RoboMME-Plus) policy: imitate the task video, re-locate the hole.

Evidence (3 assigned Plus recordings, see task_analysis.md):
* The execution scene starts identical to the video (front depth differs in <8
  pixels) and the expert's execution repeats the video TCP path exactly (0.0 mm)
  through grasp, lift and re-orientation.
* Only the insertion differs: the exec expert's insertion TCP is shifted by
  0.5-1.0 cm (lateral and vertical) w.r.t. the video.  The box exterior is
  unchanged but the HOLE in its side face is at a different place; the shift
  measured on the hole from wrist RGB-D (exec minus video, same viewpoint)
  equals the expert's insertion shift to ~1 mm in all three recordings.
So the policy (1) reconstructs the video TCP path, grasp moment and insertion
axis, (2) replays it with the fitted controller lead up to a pre-insertion
viewpoint where the hole is visible, (3) measures hole (and peg-in-hand)
displacement between the video frames and the live frames at the same
viewpoint, (4) finishes the demonstrated descent/insertion shifted by that
displacement, plus a short push along the insertion axis.
"""

_CAM_OFF = [0.0465, -0.0200, -0.0674]
_CAM_R = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
_CLOSE_THR = 0.03       # finger width below which the gripper is closed
_EMPTY_THR = 0.004      # finger width below which the gripper holds nothing
_LEAD = 0.52            # C[i] = X[i+2] + L (X[i+2]-X[i+1]) fitted on Plus expert commands
_HAND_MM = 85           # wrist-depth pixels closer than this belong to hand/peg
_MAX_OFF = 0.03         # largest plausible hole displacement (m)
_STEP_CAP = 1450        # per-action step guard (limit 1500)
_SEARCH = [(0.0, 0.0025), (0.0, -0.0025), (0.0025, 0.0), (-0.0025, 0.0)]   # (dv, dz) retry perturbations


# ----------------------------------------------------------------- geometry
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


# ---------------------------------------------------------- video reference
def _build_reference(demo_frames):
    """Per-step reference [x,y,z,r,p,y,closed], close index and source."""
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
            continue
        st = np.array(steps, dtype=float)
        grid = np.arange(st[0], st[-1] + 1.0)
        Q = np.stack([np.interp(grid, st, P[:, k]) for k in range(6)], 1)
        close = -1
        if all(w is not None for w in fing):
            W = np.interp(grid, st, np.array(fing, dtype=float))
            idx = [i for i in range(len(W)) if W[i] < _CLOSE_THR]
            close = idx[0] if idx else -1
        if close < 1:
            half = max(2, len(Q) // 2)
            close = int(np.argmin(Q[:half, 2])) + 3
        ref = []
        for i in range(len(Q)):
            ref.append([float(v) for v in Q[i]] + [1.0 if i >= close else 0.0])
        # map grid index -> demo frame (for later perception on video frames)
        fmap = {}
        for f in demo_frames:
            fmap[int(f.step) - int(st[0])] = f
        return {"source": source, "ref": ref, "close": int(close), "fmap": fmap}
    return None


def _insertion_plan(ref):
    """(unit horizontal insertion axis, low-phase start j, last-high index k)."""
    P = np.array([r[:3] for r in ref], dtype=float)
    n = len(P)
    hi = [i for i in range(n) if P[i, 2] > 0.1]
    k = hi[-1] if hi else 0
    zmin = float(np.min(P[k:, 2]))
    j = k
    while j < n - 1 and P[j, 2] > zmin + 0.006:
        j += 1
    d = P[-1, :2] - P[j, :2]
    if float(np.linalg.norm(d)) < 0.01:
        return None, j, k
    d = d / float(np.linalg.norm(d))
    return [float(d[0]), float(d[1]), 0.0], int(j), int(k)


# ------------------------------------------------------------- perception
def _wrist_data(f):
    d = getattr(f, "wrist_depth", None)
    K = getattr(f, "wrist_K", None)
    E = getattr(f, "wrist_extrinsic", None)
    if d is None or K is None or E is None:
        return None
    d = np.asarray(d)
    K = np.asarray(K, dtype=float)
    E = np.asarray(E, dtype=float)
    if d.ndim != 2 or K.shape != (3, 3) or E.shape != (3, 4):
        return None
    if not np.isfinite(K).all() or not np.isfinite(E).all():
        return None
    return d.astype(float), K, E


def _rays(shape, K, E):
    H, W = shape
    vv, uu = np.mgrid[0:H, 0:W]
    R = E[:, :3]
    C = -R.T @ E[:, 3]
    dirs = np.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1],
                     np.ones((H, W))], -1) @ R          # world direction per unit optical depth
    return C, dirs


def _hole_measure(f, axis, ref_pt):
    """Hole opening centre in face coordinates (v, z) from one wrist RGB-D frame.

    Face plane: dominant constant s = p.axis among scene points near the
    expected box location.  Hole: pixels seen BEHIND the face plane whose ray
    crosses the plane inside the face extent.  Returns dict or None."""
    wd = _wrist_data(f)
    if wd is None:
        return None
    d, K, E = wd
    C, dirs = _rays(d.shape, K, E)
    z_m = d / 1000.0
    P = C + dirs * z_m[..., None]
    valid = d > _HAND_MM
    u = np.array(axis, dtype=float)
    w = np.array([-u[1], u[0], 0.0])
    s = P @ u
    v = P @ w
    z = P[..., 2]
    s0 = float(np.dot(ref_pt, u))
    v0 = float(np.dot(ref_pt, w))
    win = valid & (np.abs(v - v0) < 0.08) & (z > 0.008) & (z < 0.15) & (s > s0 - 0.05) & (s < s0 + 0.2)
    if int(win.sum()) < 60:
        return None
    sv = s[win]
    edges = np.arange(float(sv.min()), float(sv.max()) + 0.004, 0.002)
    if len(edges) < 2:
        return None
    hist, edges = np.histogram(sv, bins=edges)
    sf = float(edges[int(np.argmax(hist))]) + 0.001
    near = sv[np.abs(sv - sf) < 0.003]
    if near.size > 0:
        sf = float(np.median(near))
    face = win & (np.abs(s - sf) < 0.003)
    nface = int(face.sum())
    if nface < 120:
        return None
    den = dirs @ u
    den = np.where(np.abs(den) > 1e-6, den, 1e-6)
    lam = (sf - float(C @ u)) / den
    I = C + lam[..., None] * dirs
    iv = I @ w
    iz = I[..., 2]
    fv, fz = v[face], z[face]
    vlo, vhi = float(np.percentile(fv, 2)), float(np.percentile(fv, 98))
    zlo, zhi = float(np.percentile(fz, 2)), float(np.percentile(fz, 98))
    if vhi - vlo < 0.02 or zhi - zlo < 0.02:
        return None
    behind = valid & (s > sf + 0.004) & (lam > 0)
    inside = (iv > vlo + 0.003) & (iv < vhi - 0.003) & (iz > zlo + 0.003) & (iz < zhi - 0.003)
    hole = behind & inside
    nh = int(hole.sum())
    if nh < 15:
        return None
    hv, hz = iv[hole], iz[hole]
    if float(hv.max() - hv.min()) < 0.006 or float(hz.max() - hz.min()) < 0.004:
        return None
    return {"v": float(np.mean(hv)), "z": float(np.mean(hz)), "n": nh, "sf": sf, "nface": nface}


def _peg_measure(f):
    """Peg-in-hand signature: median depth (mm) of the peg top surface and its
    mean image column, using hand pixels (depth < 85 mm) above the fingers."""
    wd = _wrist_data(f)
    if wd is None:
        return None
    d = wd[0]
    sub = d[30:180, :]
    m = (sub > 0) & (sub < _HAND_MM)
    if int(m.sum()) < 200:
        return None
    vals = sub[m].astype(int)
    mode = int(np.argmax(np.bincount(vals)))
    top = m & (np.abs(sub - mode) <= 4)
    if int(top.sum()) < 150:
        return None
    ys, xs = np.nonzero(top)
    return {"depth": float(np.median(sub[top])), "col": float(np.mean(xs)), "n": int(top.sum())}


def _pose_err(f, row):
    t = _frame_pose(f, "tcp")
    if t is None:
        t = _frame_pose(f, "wrist")
    if t is None:
        return 1e9
    t = np.asarray(t, dtype=float)
    dp = float(np.linalg.norm(t[:3] - np.asarray(row[:3])))
    da = max(abs(_wrap(float(t[k]) - float(row[k]))) for k in (3, 4, 5))
    return dp + 0.05 * da


def _demo_observations(ref, fmap, axis, k, close):
    """Hole/peg measurements on video frames before the descent."""
    end_pt = np.array(ref[-1][:3])
    rows = []
    lo = max(close + 15, k - 66)
    for i in range(lo, k - 2, 3):
        f = fmap.get(i)
        if f is None:
            continue
        h = _hole_measure(f, axis, end_pt)
        if h is None or h["n"] < 20:
            continue
        p = _peg_measure(f)
        rows.append([float(i), h["v"], h["z"], float(h["n"]), h["sf"],
                     p["depth"] if p else -1.0, p["col"] if p else -1.0])
    return rows


def _estimate_offset(frames, ref, axis, demo_obs):
    """World TCP correction from (live - video) hole and peg displacement."""
    u = np.array(axis, dtype=float)
    w = np.array([-u[1], u[0], 0.0])
    end_pt = np.array(ref[-1][:3])
    dvs, dzs, dss, pegd, pegc, used = [], [], [], [], [], []
    cam_axes = None
    for row in demo_obs:
        i = int(row[0])
        if i < 0 or i >= len(ref):
            continue
        best, be = None, 1e9
        for f in frames:
            e = _pose_err(f, ref[i])
            if e < be:
                best, be = f, e
        if best is None or be > 0.008:
            continue
        h = _hole_measure(best, axis, end_pt)
        if h is None or h["n"] < 10:
            continue
        dvs.append(h["v"] - row[1]); dzs.append(h["z"] - row[2]); used.append(i)
        dss.append(h["sf"] - row[4])
        p = _peg_measure(best)
        if p is not None and row[5] > 0:
            pegd.append(p["depth"] - row[5]); pegc.append(p["col"] - row[6])
            wd = _wrist_data(best)
            if wd is not None:
                R = wd[2][:, :3]
                cam_axes = (R[0, :], R[2, :], float(wd[1][0, 0]), p["depth"])
    info = {"pairs": len(dvs), "used": used}
    if not dvs:
        info["reason"] = "no hole match"
        return [0.0, 0.0, 0.0], info
    dv, dz = float(np.median(dvs)), float(np.median(dzs))
    info["dv"] = dv; info["dz"] = dz
    info["dv_spread"] = float(np.max(dvs) - np.min(dvs)); info["dz_spread"] = float(np.max(dzs) - np.min(dzs))
    if abs(dv) > _MAX_OFF or abs(dz) > _MAX_OFF:
        info["reason"] = "implausible hole shift"
        return [0.0, 0.0, 0.0], info
    off = dv * w + np.array([0.0, 0.0, dz])
    ds = float(np.median(dss))
    info["ds"] = ds
    # face moved along the insertion axis (not seen in the assigned recordings)
    ds_used = ds if (0.003 < abs(ds) < _MAX_OFF) else 0.0
    if pegd and cam_axes is not None:
        dd = float(np.median(pegd)) / 1000.0
        dc = float(np.median(pegc))
        cx, cz, fx, depth = cam_axes
        shift = dd * cz + (dc * depth / 1000.0 / fx) * cx
        shift = shift - float(shift @ u) * u
        info["peg_shift"] = [float(x) for x in shift]
        spread = float(np.max(pegd) - np.min(pegd)) / 1000.0
        if float(np.linalg.norm(shift)) < 0.006 and spread < 0.002:
            off = off - shift
        else:
            info["peg_ignored"] = True
    off = off - float(off @ u) * u + ds_used * u
    return [float(off[0]), float(off[1]), float(off[2])], info


# ------------------------------------------------------------------- policy
def _blank(memory):
    names = ("ref", "close_index", "stop_index", "stage", "source", "axis", "demo_obs",
             "offset", "offset_info", "retries", "low_index", "search")
    mem = {}
    for k in names:
        mem[k] = memory.get(k) if isinstance(memory, dict) else None
    return mem


def perceive_decide(obs, goal, memory, last):
    """Decision 1: build the video reference + hole observations and replay to
    the pre-insertion viewpoint.  Decision 2: measure the hole displacement in
    the live frames and finish the insertion shifted by it.  Then push, hold."""
    mem = _blank(memory)
    stage = mem["stage"]
    if stage is None:
        demo = [f for f in obs.frames if getattr(f, "phase", "") == "demo"]
        built = _build_reference(demo) if demo else None
        mem["retries"] = 0
        mem["search"] = 0
        mem["low_index"] = -1
        mem["offset"] = [0.0, 0.0, 0.0]
        mem["offset_info"] = ""
        if built is None:
            mem["stage"] = "no_demo"
            mem["ref"] = []; mem["close_index"] = -1; mem["stop_index"] = -1
            mem["source"] = "none"; mem["axis"] = [0.0, 0.0, 0.0]; mem["demo_obs"] = []
            return {"memory": mem, "act": {"tool": "act_hold", "args": {"steps": 30}}}
        ref = built["ref"]
        mem["ref"] = ref
        mem["close_index"] = built["close"]
        mem["source"] = built["source"]
        axis, j, k = _insertion_plan(ref)
        mem["axis"] = axis if axis is not None else [0.0, 0.0, 0.0]
        mem["low_index"] = int(j) if axis is not None else -1
        rows = []
        if axis is not None and k > built["close"]:
            rows = _demo_observations(ref, built["fmap"], axis, k, built["close"])
        mem["demo_obs"] = rows
        if rows:
            stop = int(max(r[0] for r in rows))
            mem["stop_index"] = stop
            mem["stage"] = "approach"
            return {"memory": mem, "act": {"tool": "act_follow_demo", "args": {
                "ref": ref, "close_index": built["close"], "start": 0, "stop": stop,
                "offset": [0.0, 0.0, 0.0], "blend": 1, "hold": 6}}}
        mem["stop_index"] = -1
        mem["stage"] = "insert"
        mem["offset_info"] = "no hole visible in video; plain replay"
        return {"memory": mem, "act": {"tool": "act_follow_demo", "args": {
            "ref": ref, "close_index": built["close"], "start": 0, "stop": len(ref) - 1,
            "offset": [0.0, 0.0, 0.0], "blend": 1, "hold": 10}}}

    ref = mem["ref"] or []
    if stage == "approach" and ref:
        stop = int(mem["stop_index"])
        w = _finger(obs.current)
        retries = int(mem["retries"] or 0)
        if w is not None and w < _EMPTY_THR and retries < 1:
            # grasp missed: open, return above the grasp and replay the grasp again
            mem["retries"] = retries + 1
            c = int(mem["close_index"])
            P = [r[2] for r in ref]
            pre = c
            while pre > 0 and P[pre] < P[c] + 0.06:
                pre -= 1
            return {"memory": mem, "act": {"tool": "act_follow_demo", "args": {
                "ref": ref, "close_index": c, "start": int(pre), "stop": stop,
                "offset": [0.0, 0.0, 0.0], "blend": 1, "hold": 6}}}
        off, info = _estimate_offset(list(obs.frames), ref, mem["axis"], mem["demo_obs"] or [])
        mem["offset"] = off
        mem["offset_info"] = str(info)[:600]
        mem["stage"] = "insert"
        return {"memory": mem, "act": {"tool": "act_follow_demo", "args": {
            "ref": ref, "close_index": int(mem["close_index"]), "start": stop,
            "stop": len(ref) - 1, "offset": off, "blend": 30, "hold": 10}}}
    if stage == "insert" and ref:
        mem["stage"] = "push"
        return {"memory": mem, "act": {"tool": "act_push", "args": {
            "ref": ref, "offset": mem["offset"] or [0.0, 0.0, 0.0],
            "axis": mem["axis"] or [0.0, 0.0, 0.0], "extra": 0.015}}}
    if stage in ("push", "search") and ref and mem["low_index"] is not None and int(mem["low_index"]) > 0:
        # still running after the insertion: assume a jam at the face and retry
        # with small perpendicular perturbations of the measured offset
        n = int(mem["search"] or 0)
        axis = mem["axis"] or [0.0, 0.0, 0.0]
        if n < len(_SEARCH) and float(np.linalg.norm(np.array(axis, dtype=float))) > 0.5:
            u = np.array(axis, dtype=float)
            wv = np.array([-u[1], u[0], 0.0])
            dv, dz = _SEARCH[n]
            base = np.array(mem["offset"] or [0.0, 0.0, 0.0], dtype=float)
            trial = base + dv * wv + np.array([0.0, 0.0, dz])
            mem["search"] = n + 1
            mem["stage"] = "search"
            return {"memory": mem, "act": {"tool": "act_retry_insert", "args": {
                "ref": ref, "offset": [float(x) for x in trial], "axis": axis,
                "low_index": int(mem["low_index"]), "extra": 0.015}}}
    mem["stage"] = "hold"
    return {"memory": mem, "act": {"tool": "act_hold", "args": {"steps": 40}}}


# ------------------------------------------------------------------ actions
def _cmd(robot, pose, grip, stats):
    if stats["steps"] >= _STEP_CAP:
        return robot.now()
    stats["steps"] += 1
    try:
        return robot.step(pose[0], pose[1], pose[2], pose[3], pose[4], pose[5], grip)
    except Exception as e:     # motion rejection; EpisodeEnd is a BaseException and passes
        msg = str(e)
        stats["rejected"] += 1
        stats["last_error"] = msg[:120]
        if "limit" in msg:
            raise
        return robot.now()


def _pos_err(f, pose):
    return float(np.linalg.norm(np.asarray(f.tcp, dtype=float)[:3] - np.asarray(pose[:3], dtype=float)))


def act_follow_demo(robot, ref, close_index, start=0, stop=-1, offset=None, blend=1, hold=6):
    """Track ref rows [x,y,z,r,p,y,closed] from index `start` to `stop` with the
    fitted controller lead, adding world `offset` (ramped in over `blend`
    steps); waits at the grasp pose before closing; holds `hold` steps at the end."""
    stats = {"rejected": 0, "last_error": None, "steps": 0, "grasp_wait": 0}
    R = _unwrap_rows([r[:6] for r in ref])
    closed = [r[6] > 0.5 for r in ref]
    n = len(R)
    if n == 0:
        return stats
    start = int(max(0, min(n - 1, start)))
    stop = int(n - 1 if stop is None or stop < 0 else min(n - 1, stop))
    off = np.zeros(6)
    if offset is not None and len(offset) >= 3:
        off[:3] = np.asarray(offset[:3], dtype=float)
    blend = max(1, int(blend))

    def tgt(i):
        i = min(stop, max(start, i))
        a = min(1.0, (i - start) / float(blend))
        return R[i] + a * off

    f = robot.now()
    cur = np.array([float(v) for v in f.tcp[:6]])
    g0 = 1.0 if not closed[start] else -1.0
    first = tgt(start)
    gap = _pos_err(f, first)
    if gap > 0.004:
        nap = int(min(200, math.ceil(gap / 0.004)))
        for s in range(nap):
            a = (s + 1.0) / nap
            p = cur.copy()
            p[:3] = (1 - a) * cur[:3] + a * first[:3]
            for kk in (3, 4, 5):
                p[kk] = cur[kk] + a * _wrap(first[kk] - cur[kk])
            _cmd(robot, p, g0, stats)
        for s in range(30):
            if _pos_err(robot.now(), first) < 0.002:
                break
            _cmd(robot, first, g0, stats)
    for i in range(start, stop):
        if closed[i + 1] and not closed[i]:
            gp = tgt(i + 1)
            if _pos_err(robot.now(), tgt(i)) > 0.0025:
                for s in range(40):
                    if _pos_err(robot.now(), gp) < 0.0015:
                        break
                    _cmd(robot, gp, 1.0, stats); stats["grasp_wait"] += 1
        a, b = tgt(i + 1), tgt(i + 2)
        c = b + _LEAD * (b - a)
        grip = -1.0 if closed[i + 1] else 1.0
        _cmd(robot, c, grip, stats)
    gl = -1.0 if closed[stop] else 1.0
    for s in range(int(max(0, hold))):
        _cmd(robot, tgt(stop), gl, stats)
    f = robot.now()
    stats["final_err"] = _pos_err(f, tgt(stop))
    stats["fingers"] = _finger(f)
    stats["tcp"] = [float(v) for v in f.tcp[:6]]
    return stats


def act_push(robot, ref, offset, axis, extra=0.015):
    """Continue along the insertion `axis` by `extra` metres beyond the shifted
    demonstrated end (gripper closed, 1 mm/step), then hold."""
    stats = {"rejected": 0, "last_error": None, "steps": 0}
    R = _unwrap_rows([r[:6] for r in ref])
    last = R[-1].copy()
    if offset is not None and len(offset) >= 3:
        last[:3] = last[:3] + np.asarray(offset[:3], dtype=float)
    u = np.asarray(axis if axis is not None else [0.0, 0.0, 0.0], dtype=float)[:3]
    if float(np.linalg.norm(u)) < 0.5:
        for s in range(30):
            _cmd(robot, last, -1.0, stats)
        stats["pushed"] = 0.0
        return stats
    u = u / float(np.linalg.norm(u))
    nstep = int(max(1, math.ceil(max(0.0, extra) / 0.001)))
    p = last.copy()
    for s in range(nstep):
        p = last.copy()
        p[:3] = last[:3] + u * (s + 1.0) * 0.001
        _cmd(robot, p, -1.0, stats)
    for s in range(40):
        _cmd(robot, p, -1.0, stats)
    stats["pushed"] = float(extra)
    stats["tcp"] = [float(v) for v in robot.now().tcp[:6]]
    return stats


def act_retry_insert(robot, ref, offset, axis, low_index, extra=0.015):
    """Withdraw along the insertion axis to the shifted pre-insertion pose
    ref[low_index]+offset (1.5 mm/step), re-run the demonstrated insertion
    ref[low_index:]+offset with the gripper closed, then push `extra` metres."""
    stats = {"rejected": 0, "last_error": None, "steps": 0}
    R = _unwrap_rows([r[:6] for r in ref])
    n = len(R)
    j = int(max(0, min(n - 1, low_index)))
    off = np.zeros(6)
    off[:3] = np.asarray(offset[:3], dtype=float)
    u = np.asarray(axis, dtype=float)[:3]
    f = robot.now()
    cur = np.array([float(v) for v in f.tcp[:6]])
    first = R[j] + off
    # withdraw first along -axis (out of the hole), then move to the pre-insertion pose
    back = cur.copy()
    if float(np.linalg.norm(u)) > 0.5:
        u = u / float(np.linalg.norm(u))
        dist = float((cur[:3] - first[:3]) @ u)
        if dist > 0:
            back[:3] = cur[:3] - u * dist
    for seg_a, seg_b in ((cur, back), (back, first)):
        gap = float(np.linalg.norm(seg_b[:3] - seg_a[:3]))
        nap = int(min(300, max(1, math.ceil(gap / 0.0015))))
        for s in range(nap):
            a = (s + 1.0) / nap
            p = seg_a.copy()
            p[:3] = (1 - a) * seg_a[:3] + a * seg_b[:3]
            for kk in (3, 4, 5):
                p[kk] = seg_a[kk] + a * _wrap(seg_b[kk] - seg_a[kk])
            _cmd(robot, p, -1.0, stats)
    for s in range(30):
        if _pos_err(robot.now(), first) < 0.0015:
            break
        _cmd(robot, first, -1.0, stats)
    for i in range(j, n - 1):
        a = R[min(n - 1, i + 1)] + off
        b = R[min(n - 1, i + 2)] + off
        _cmd(robot, b + _LEAD * (b - a), -1.0, stats)
    last = R[n - 1] + off
    p = last.copy()
    if float(np.linalg.norm(u)) > 0.5:
        for s in range(int(max(0, math.ceil(extra / 0.001)))):
            p = last.copy()
            p[:3] = last[:3] + u * (s + 1.0) * 0.001
            _cmd(robot, p, -1.0, stats)
    for s in range(30):
        _cmd(robot, p, -1.0, stats)
    stats["tcp"] = [float(v) for v in robot.now().tcp[:6]]
    return stats


def act_hold(robot, steps=30):
    """Hold the current TCP pose (gripper state from finger width) for `steps` steps."""
    f = robot.now()
    w = _finger(f)
    grip = -1.0 if (w is not None and w < _CLOSE_THR) else 1.0
    p = [float(v) for v in f.tcp[:6]]
    stats = {"rejected": 0, "last_error": None, "steps": 0}
    for j in range(int(max(1, min(200, steps)))):
        _cmd(robot, p, grip, stats)
    return stats

"""RouteStick policy (RoboMME-Plus): reproduce the route shown in the task video.

v1 (Plus): time-indexed replay of the demonstrated TCP trajectory, so that the
dwell on every target disc is reproduced (a disc visit only registers when the
tip stays on it; pure pursuit skipped the dwell and failed).

The instruction video (phase 'demo' frames) shows the stick robot weaving around
sticks on the table. Execution in every recorded episode retraces exactly the
same TCP route from the same start pose, at constant height z~0.07 m.  The
policy therefore extracts the demonstrated TCP route from the video frames and
tracks it with a pure-pursuit controller using measured TCP feedback.

Route sources, in order of preference:
  1. tcp of demo frames (native TCP, same frame as execution);
  2. wrist_extrinsic of demo frames (TCP is fixed in the wrist-camera frame);
  3. front depth + calibration: the lowest moving 3D point in the work volume.
"""

TCP_IN_WRIST_CAM = [0.02, 0.0465, 0.114]   # measured, constant over all 25 episodes
FRONT_TIP_BIAS = [0.0045, -0.003]          # mean (estimate - tcp) of depth tracker, metres
WORK_X = [-0.40, 0.20]                      # table work volume for the depth tracker
WORK_Y = 0.40
MIN_EXTENT = 0.02                           # a route must span at least 2 cm
SPACING = 0.004                             # resampled route spacing, metres
LOOKAHEAD = 0.009                           # pure-pursuit lookahead, metres
CORNER_DEG = 40.0                           # turn sharper than this is a waypoint to reach
CORNER_TOL = 0.003                          # must pass within this of each corner
MAX_LEAD = 0.015                            # commanded target at most this far from tcp


def _as_xyz(v):
    a = np.asarray(v, dtype=float).reshape(-1)
    return a[:3]


def _extent(P):
    if len(P) < 2:
        return 0.0
    P = np.asarray(P, dtype=float)
    return float(np.max(np.linalg.norm(P[:, :2] - P[0, :2], axis=1)))


def _route_from_tcp(frames):
    out = []
    for f in frames:
        tcp = getattr(f, "tcp", None)
        if tcp is None:
            continue
        a = np.asarray(tcp, dtype=float).reshape(-1)
        if a.size >= 3 and np.all(np.isfinite(a[:3])):
            out.append(a[:3])
    return out


def _route_from_wrist(frames):
    out = []
    c = np.array(TCP_IN_WRIST_CAM)
    for f in frames:
        E = getattr(f, "wrist_extrinsic", None)
        if E is None:
            continue
        E = np.asarray(E, dtype=float)
        if E.shape[0] < 3 or E.shape[1] < 4 or not np.all(np.isfinite(E)):
            continue
        R = E[:3, :3]
        t = E[:3, 3]
        out.append(R.T @ (c - t))
    return out


def _cloud(D, K, E):
    H, W = D.shape
    v, u = np.mgrid[0:H, 0:W]
    z = D.astype(float) / 1000.0
    x = (u - K[0, 2]) * z / K[0, 0]
    y = (v - K[1, 2]) * z / K[1, 1]
    C = np.stack([x, y, z], -1).reshape(-1, 3)
    R = E[:3, :3]
    t = E[:3, 3]
    return ((C - t) @ R).reshape(H, W, 3)


def _route_from_front_depth(frames):
    fr = [f for f in frames if getattr(f, "front_depth", None) is not None]
    if len(fr) < 5:
        return []
    K = np.asarray(fr[0].front_K, dtype=float)
    E = np.asarray(fr[0].front_extrinsic, dtype=float)
    Ds = np.array([np.asarray(f.front_depth, dtype=float) for f in fr])
    med = np.median(Ds, 0)
    out = []
    for D in Ds:
        P = _cloud(D, K, E)
        m = ((np.abs(D - med) > 15) & (D > 0) & (P[..., 2] > 0.03) & (P[..., 2] < 0.15)
             & (P[..., 0] > WORK_X[0]) & (P[..., 0] < WORK_X[1]) & (np.abs(P[..., 1]) < WORK_Y))
        if m.sum() < 3:
            continue
        zmin = np.percentile(P[..., 2][m], 2)
        sel = m & (P[..., 2] < zmin + 0.012)
        xy = P[sel][:, :2].mean(0) - np.array(FRONT_TIP_BIAS)
        out.append(np.array([xy[0], xy[1], 0.07]))
    if len(out) >= 5:  # light median smoothing of the noisy visual track
        A = np.array(out)
        S = A.copy()
        for i in range(len(A)):
            S[i, :2] = np.median(A[max(0, i - 2):i + 3, :2], 0)
        out = list(S)
    return out


def _resample(P):
    """Drop stationary duplicates and resample the polyline at SPACING."""
    P = [np.asarray(p, dtype=float) for p in P]
    if not P:
        return []
    clean = [P[0]]
    for p in P[1:]:
        if np.linalg.norm(p[:2] - clean[-1][:2]) > 0.0008:
            clean.append(p)
    if len(clean) < 2:
        return [clean[0].tolist()]
    A = np.array(clean)
    seg = np.linalg.norm(np.diff(A[:, :2], axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    n = max(2, int(math.ceil(s[-1] / SPACING)) + 1)
    q = np.linspace(0.0, s[-1], n)
    out = np.stack([np.interp(q, s, A[:, k]) for k in range(3)], 1)
    return out.tolist()


def perceive_route(obs):
    """Extract the demonstrated TCP route from instruction-video frames.

    Returns {"route": [[x,y,z],...] resampled at 4 mm, "source": label, "n_demo": count}.
    """
    demo = [f for f in obs.frames if getattr(f, "phase", "") == "demo"]
    if not demo:
        return {"route": [], "source": "none", "n_demo": 0}
    for name, fn in (("tcp", _route_from_tcp), ("wrist_extrinsic", _route_from_wrist),
                     ("front_depth", _route_from_front_depth)):
        P = fn(demo)
        if len(P) >= 2 and _extent(P) >= MIN_EXTENT:
            Z = np.array(P)
            if not (np.all(Z[:, 2] > 0.02) and np.all(Z[:, 2] < 0.3)):
                continue
            return {"route": _resample(P), "source": name, "n_demo": len(demo)}
    return {"route": [], "source": "none", "n_demo": len(demo)}



DWELL_SPEED = 0.0012     # m/step: demo points slower than this belong to a dwell
DWELL_MIN = 5            # consecutive slow demo steps that form a dwell on a target
DWELL_TOL = 0.0015       # must be within this of the dwell point before leaving it
DWELL_EXTRA = 4          # extra hold steps at each dwell after convergence
ALPHA0 = 0.40            # measured first-order response per control step
FF_GAIN = 0.95           # fraction of the inverse-model correction applied
MAX_CMD = 0.03           # commanded target at most this far from tcp (m)
STEP_BUDGET = 1400       # step calls used per act call (cap 1500)


def _parse_last(last):
    """(progress, finished) from the previous act outcome (dict or JSON text)."""
    if isinstance(last, dict):
        p = last.get("progress")
        return (int(p) if isinstance(p, (int, float)) else None), bool(last.get("finished"))
    if not isinstance(last, str) or '"progress"' not in last:
        return None, False
    i = last.find('"progress"') + len('"progress"')
    rest = last[i:].lstrip(" :")
    num = ""
    for ch in rest:
        if ch.isdigit():
            num += ch
        else:
            break
    fin = ('"finished": true' in last) or ('"finished":true' in last)
    return (int(num) if num else None), fin


def perceive_track(obs):
    """Time-indexed demonstrated TCP track (one point per demo frame, no resampling).

    Returns {"track": [[x,y,z],...], "source": label, "n_demo": count}.
    """
    demo = [f for f in obs.frames if getattr(f, "phase", "") == "demo"]
    if not demo:
        return {"track": [], "source": "none", "n_demo": 0}
    for name, fn in (("tcp", _route_from_tcp), ("wrist_extrinsic", _route_from_wrist),
                     ("front_depth", _route_from_front_depth)):
        P = fn(demo)
        if len(P) >= 2 and _extent(P) >= MIN_EXTENT:
            Z = np.array(P)
            if not (np.all(Z[:, 2] > 0.02) and np.all(Z[:, 2] < 0.6)):
                continue
            return {"track": [list(map(float, p)) for p in P], "source": name, "n_demo": len(demo)}
    return {"track": [], "source": "none", "n_demo": len(demo)}


def perceive_decide(obs, goal, memory, last):
    """Extract the video track once, replay it from the stored progress, then hold.

    Memory: route (time-indexed demo TCP positions), source (label), progress (count
    index into route), follow_calls (count), done (boolean).
    """
    mem = dict(memory)
    for k in ("route", "source", "progress", "follow_calls", "done"):
        mem.setdefault(k, None)
    if mem["route"] is None:
        r = perceive_track(obs)
        mem["route"] = r["track"]
        mem["source"] = r["source"]
        mem["progress"] = 0
        mem["follow_calls"] = 0
        mem["done"] = False
    prog, fin = _parse_last(last)
    if prog is not None:
        mem["progress"] = prog
    if fin:
        mem["done"] = True
    route = mem["route"] or []
    calls = int(mem["follow_calls"] or 0)
    if len(route) >= 2 and not mem["done"] and calls < 4:
        mem["follow_calls"] = calls + 1
        return {"memory": mem, "act": {"tool": "act_replay_route",
                                       "args": {"route": route, "start": int(mem["progress"] or 0)}}}
    mem["done"] = True
    return {"memory": mem, "act": {"tool": "act_hold", "args": {"steps": 40}}}


def _cmd(robot, p, rpy):
    robot.step(float(p[0]), float(p[1]), float(p[2]), float(rpy[0]), float(rpy[1]), float(rpy[2]), -1.0)
    return np.asarray(robot.now().tcp, dtype=float).reshape(-1)


def _dwell_ends(R):
    """{end_index: (start_index, point)} for runs of >= DWELL_MIN slow demo steps near the table."""
    N = len(R)
    v = np.zeros(N)
    v[1:] = np.linalg.norm(np.diff(R, axis=0), axis=1)
    out = {}
    i = 1
    while i < N:
        if v[i] < DWELL_SPEED:
            j = i
            while j < N and v[j] < DWELL_SPEED:
                j += 1
            if j - i >= DWELL_MIN and R[i, 2] < 0.12:
                out[j - 1] = (i, R[j - 1].copy())
            i = j
        else:
            i += 1
    return out


def act_replay_route(robot, route, start=0):
    """Replay the time-indexed demo track ([[x,y,z],...] one point per demo step) from index `start`.

    Inverse first-order feedforward on measured TCP; at every demo dwell (target disc) waits
    until within DWELL_TOL and holds DWELL_EXTRA more steps. Keeps the initial orientation.
    Returns {"progress", "finished", "steps", "final_err", "dwells", "max_err", "alpha", "error"}.
    """
    R = np.asarray(route, dtype=float)
    N = len(R)
    tcp = np.asarray(robot.now().tcp, dtype=float).reshape(-1)
    rpy = tcp[3:6].copy()
    dw = _dwell_ends(R)
    alpha = ALPHA0
    steps = 0
    err = ""
    max_err = 0.0
    nd = 0
    i = max(0, min(int(start), N - 1))

    def go(target, tcp, alpha):
        x = tcp[:3]
        c = x + (target - x) * (FF_GAIN / alpha)
        d = c - x
        L = float(np.linalg.norm(d))
        if L > MAX_CMD:
            c = x + d * (MAX_CMD / L)
        nt = _cmd(robot, c, rpy)
        g = c - x
        gg = float(np.dot(g, g))
        if gg > 4e-6:
            a = float(np.dot(nt[:3] - x, g) / gg)
            if 0.15 < a < 1.0:
                alpha = 0.8 * alpha + 0.2 * a
        return nt, alpha

    while i < N - 1 and steps < STEP_BUDGET:
        i += 1
        try:
            tcp, alpha = go(R[i], tcp, alpha)
        except Exception as e:
            err = str(e)[:200]
            break
        steps += 1
        if R[i, 2] < 0.1:
            max_err = max(max_err, float(np.linalg.norm(tcp[:2] - R[i, :2])))
        if i in dw:
            p = dw[i][1]
            k = 0
            while steps < STEP_BUDGET and k < 40 and np.linalg.norm(tcp[:3] - p) > DWELL_TOL:
                tcp, alpha = go(p, tcp, alpha)
                steps += 1
                k += 1
            for _ in range(DWELL_EXTRA):
                if steps >= STEP_BUDGET:
                    break
                tcp, alpha = go(p, tcp, alpha)
                steps += 1
            nd += 1
        if err:
            break
    fe = float(np.linalg.norm(tcp[:3] - R[-1]))
    return {"progress": int(i), "finished": bool(i >= N - 1 and not err), "steps": steps,
            "final_err": fe, "dwells": nd, "max_err": max_err, "alpha": alpha, "error": err}


def act_hold(robot, steps=40):
    """Hold the current pose for `steps` control steps (after the route is done)."""
    tcp = np.asarray(robot.now().tcp, dtype=float).reshape(-1)
    n = 0
    for _ in range(int(steps)):
        _cmd(robot, tcp[:3], tcp[3:6])
        n += 1
    return {"held": n}

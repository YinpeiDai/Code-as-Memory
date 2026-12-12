"""RouteStick (RoboMME-Plus) policy: reproduce the stick route shown in the task video.

Observed (training episode 0, attempt 1): the instruction video ('demo' frames) shows
the drawing stick descending from the start pose to a start target disc and then
moving at z~0.07 m between target discs, going around the upright sticks.  At every
target the demo pauses (speed ~0 for several frames).  Retracing the demo route with
a corner-cutting pursuit controller missed a turnaround target by ~11 mm and the
episode failed.  This version therefore:
  * extracts the demonstrated TCP route from the video frames;
  * detects the pause points (targets) in the demo and keeps them as exact vertices;
  * tracks the route with a short-lookahead pursuit that never looks past the next
    target and must reach each target within STOP_TOL before continuing.

Route sources, in order of preference: tcp of demo frames; wrist extrinsic (TCP is
fixed in the wrist-camera frame); front depth tracker (coarse fallback).
"""

TCP_IN_WRIST_CAM = [0.02, 0.0465, 0.114]   # TCP position expressed in the wrist camera frame
FRONT_TIP_BIAS = [0.0045, -0.003]          # mean (estimate - tcp) of depth tracker, metres
WORK_X = [-0.40, 0.20]
WORK_Y = 0.40
MIN_EXTENT = 0.02            # a route must span at least 2 cm
SPACING = 0.002              # resampled route spacing, metres
STOP_SPEED = 0.0008          # demo speed (m/frame) below which the stick is pausing
LOW_Z = 0.085                # stops only count at drawing height
LOOKAHEAD = 0.040            # maximum pursuit lookahead along the route, metres
MIN_LOOK = 0.008             # minimum lookahead (unless the next stop is nearer)
DEV_TOL = 0.0015             # lookahead chord may deviate at most this far from the route
MAX_LEAD = 0.040             # commanded target at most this far from tcp
STOP_TOL = 0.0015            # must come this close to each demo pause point
DWELL = 3                    # steps to hold at each pause point
STEP_BUDGET = 1400           # step calls per act (cap 1500)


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
        out.append(E[:3, :3].T @ (c - E[:3, 3]))
    return out


def _cloud(D, K, E):
    H, W = D.shape
    v, u = np.mgrid[0:H, 0:W]
    z = D.astype(float) / 1000.0
    x = (u - K[0, 2]) * z / K[0, 0]
    y = (v - K[1, 2]) * z / K[1, 1]
    C = np.stack([x, y, z], -1).reshape(-1, 3)
    return ((C - E[:3, 3]) @ E[:3, :3]).reshape(H, W, 3)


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
    if len(out) >= 5:
        A = np.array(out)
        S = A.copy()
        for i in range(len(A)):
            S[i, :2] = np.median(A[max(0, i - 2):i + 3, :2], 0)
        out = list(S)
    return out


def _stop_frames(P):
    """Frame indices where the demo stick pauses at drawing height (one per pause)."""
    A = np.asarray(P, dtype=float)
    n = len(A)
    if n < 5:
        return []
    v = np.zeros(n)
    for i in range(n):
        a, b = max(0, i - 1), min(n - 1, i + 1)
        v[i] = np.linalg.norm(A[b] - A[a]) / max(1, b - a)
    slow = (v < STOP_SPEED) & (A[:, 2] < LOW_Z)
    # do not treat the initial stationary frames as a target unless already low
    out = []
    i = 0
    while i < n:
        if slow[i]:
            k = i
            while k + 1 < n and slow[k + 1]:
                k += 1
            seg = list(range(i, k + 1))
            best = seg[int(np.argmin(v[i:k + 1]))]
            out.append(best)
            i = k + 1
        else:
            i += 1
    return out


def _resample_seg(A):
    """Resample polyline A (m x 3) at SPACING, keeping both ends exactly."""
    if len(A) < 2:
        return [A[0]]
    seg = np.linalg.norm(np.diff(A, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] < 1e-6:
        return [A[0]]
    n = max(2, int(math.ceil(s[-1] / SPACING)) + 1)
    q = np.linspace(0.0, s[-1], n)
    return list(np.stack([np.interp(q, s, A[:, k]) for k in range(3)], 1))


def _build_route(P):
    """Resampled route plus indices (into it) of demo pause points."""
    A = np.asarray(P, dtype=float)
    stops = _stop_frames(A)
    marks = sorted(set([0] + stops + [len(A) - 1]))
    route = [A[0]]
    stop_idx = []
    for a, b in zip(marks[:-1], marks[1:]):
        seg = A[a:b + 1]
        keep = [seg[0]]
        for p in seg[1:-1]:
            if np.linalg.norm(p - keep[-1]) > 0.0005:
                keep.append(p)
        if np.linalg.norm(seg[-1] - keep[0]) > 1e-6 or len(keep) > 1:
            keep.append(seg[-1])
        rs = _resample_seg(np.array(keep))
        for p in rs[1:]:
            if np.linalg.norm(p - route[-1]) > 1e-5:
                route.append(p)
        if b in stops:
            if not stop_idx or stop_idx[-1] != len(route) - 1:
                stop_idx.append(len(route) - 1)
    end = len(route) - 1
    if not stop_idx or stop_idx[-1] != end:
        stop_idx.append(end)
    return [list(map(float, p)) for p in route], stop_idx


def perceive_route(obs):
    """Extract the demonstrated route and its pause points from instruction-video frames.

    Returns {"route": [[x,y,z],...] at 2 mm spacing, "stops": [route indices of pauses],
    "source": label, "n_demo": count}.
    """
    demo = [f for f in obs.frames if getattr(f, "phase", "") == "demo"]
    if not demo:
        return {"route": [], "stops": [], "source": "none", "n_demo": 0}
    for name, fn in (("tcp", _route_from_tcp), ("wrist_extrinsic", _route_from_wrist),
                     ("front_depth", _route_from_front_depth)):
        P = fn(demo)
        if len(P) >= 2 and _extent(P) >= MIN_EXTENT:
            Z = np.array(P)
            if not (np.all(Z[:, 2] > 0.02) and np.all(Z[:, 2] < 0.6)):
                continue
            route, stops = _build_route(P)
            return {"route": route, "stops": stops, "source": name, "n_demo": len(demo)}
    return {"route": [], "stops": [], "source": "none", "n_demo": len(demo)}


STICK_NEAR = 0.2             # wrist-depth pixels nearer than this (m) at the high start pose are the stick
TIP_FRAC = 0.005             # deepest fraction of stick pixels averaged as its far end
MIN_STICK_PX = 30


def _stick_tip_offset(frame):
    """Stick far-end minus TCP, in the wrist-camera frame (m), from one wrist RGB-D frame."""
    D = getattr(frame, "wrist_depth", None)
    K = getattr(frame, "wrist_K", None)
    E = getattr(frame, "wrist_extrinsic", None)
    tcp = getattr(frame, "tcp", None)
    if D is None or K is None or E is None or tcp is None:
        return None
    D = np.asarray(D, dtype=float) / 1000.0
    K = np.asarray(K, dtype=float)
    E = np.asarray(E, dtype=float)
    m = (D > 0.005) & (D < STICK_NEAR)
    if int(m.sum()) < MIN_STICK_PX:
        return None
    v, u = np.where(m)
    z = D[v, u]
    x = (u - K[0, 2]) * z / K[0, 0]
    y = (v - K[1, 2]) * z / K[1, 1]
    n = max(4, int(len(z) * TIP_FRAC))
    order = np.argsort(-z)[:n]
    tip = np.array([x[order].mean(), y[order].mean(), z[order].mean()])
    t = np.asarray(tcp, dtype=float).reshape(-1)[:3]
    tcp_cam = E[:3, :3] @ t + E[:3, 3]
    return tip - tcp_cam, E[:3, :3]


def perceive_stick_offset(obs):
    """World offset (m) to add to the TCP to get the execution stick tip, relative to the demo stick.

    Compares the wrist-depth stick far end in the first demo frame with the current execution
    frame (both normally at the same high start pose).  Returns {"offset": [dx,dy,dz],
    "demo_tip_cam": [...], "exec_tip_cam": [...], "ok": bool}.  The policy commands
    TCP = demo_route - offset so the actual stick tip retraces the demonstrated tip path.
    """
    demo = [f for f in obs.frames if getattr(f, "phase", "") == "demo"]
    ex = [f for f in obs.frames if getattr(f, "phase", "") != "demo"]
    if not demo or not ex:
        return {"offset": [0.0, 0.0, 0.0], "ok": False}
    a = _stick_tip_offset(demo[0])
    b = _stick_tip_offset(ex[-1])
    if a is None or b is None:
        return {"offset": [0.0, 0.0, 0.0], "ok": False}
    dc = b[0] - a[0]
    dw = b[1].T @ dc
    if float(np.linalg.norm(dw)) < 0.004 or float(np.linalg.norm(dw)) > 0.15:
        dw = np.zeros(3)
    return {"offset": [float(q) for q in dw], "demo_tip_cam": [float(q) for q in a[0]],
            "exec_tip_cam": [float(q) for q in b[0]], "ok": True}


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


def perceive_decide(obs, goal, memory, last):
    """Extract the video route once, follow it target by target from stored progress, then hold.

    Memory: route (positions), stops (list of route indices), source (label),
    tip_offset (position, stick-tip shift exec vs demo), progress (count), follow_calls (count), done (boolean).
    """
    mem = dict(memory)
    for k in ("route", "stops", "source", "tip_offset", "progress", "follow_calls", "done"):
        mem.setdefault(k, None)
    if mem["route"] is None:
        mem["tip_offset"] = perceive_stick_offset(obs)["offset"]
        r = perceive_route(obs)
        mem["route"] = r["route"]
        mem["stops"] = r["stops"]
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
    if len(route) >= 2 and not mem["done"] and calls < 6:
        mem["follow_calls"] = calls + 1
        return {"memory": mem, "act": {"tool": "act_follow_route",
                                       "args": {"route": route, "stops": list(mem["stops"] or []),
                                                "start": int(mem["progress"] or 0),
                                                "offset": list(mem["tip_offset"] or [0.0, 0.0, 0.0])}}}
    mem["done"] = True
    return {"memory": mem, "act": {"tool": "act_hold", "args": {"steps": 40}}}


def _cmd(robot, p, rpy):
    robot.step(float(p[0]), float(p[1]), float(p[2]), float(rpy[0]), float(rpy[1]), float(rpy[2]), -1.0)
    return np.asarray(robot.now().tcp, dtype=float).reshape(-1)


def _lookahead(R, s, j, nxt):
    """Furthest route index k<=nxt within LOOKAHEAD whose chord from R[j] stays within DEV_TOL."""
    k = j
    while k < nxt and s[k + 1] - s[j] <= LOOKAHEAD:
        c = k + 1
        if s[c] - s[j] > MIN_LOOK and c - j >= 2:
            a = R[j]
            d = R[c] - a
            L = float(np.linalg.norm(d))
            if L > 1e-9:
                u = d / L
                Q = R[j + 1:c] - a
                perp = Q - np.outer(Q @ u, u)
                if float(np.max(np.linalg.norm(perp, axis=1))) > DEV_TOL:
                    break
        k = c
    return k


def act_follow_route(robot, route, stops=None, start=0, offset=None):
    """Track route ([[x,y,z],...]) from index `start`, stopping exactly at each index in `stops`.

    `offset` (world, m) is the execution stick tip minus the demo stick tip relative to the TCP;
    the commanded TCP path is route - offset so the real stick tip follows the demo tip path.

    Pursuit lookahead never passes the next stop; each stop must be reached within
    STOP_TOL (then held DWELL steps) before continuing.  Keeps the initial orientation.
    Returns {"progress": index, "finished": bool, "steps": n, "stops_hit": k,
    "stop_errs_mm": [...], "error": text}.
    """
    R = np.asarray(route, dtype=float)
    if offset is not None and len(offset) == 3:
        R = R - np.asarray(offset, dtype=float)[None, :]
    N = len(R)
    tcp = np.asarray(robot.now().tcp, dtype=float).reshape(-1)
    rpy = tcp[3:6].copy()
    seg = np.linalg.norm(np.diff(R, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    stops = sorted(set([int(i) for i in (stops or []) if 0 <= int(i) < N] + [N - 1]))
    j = max(0, min(int(start), N - 1))
    steps = 0
    err = ""
    errs = []
    hit = 0
    # gradual approach to the start/resume point if far from it
    while steps < 300 and np.linalg.norm(tcp[:3] - R[j]) > 0.006:
        d = R[j] - tcp[:3]
        L = np.linalg.norm(d)
        tgt = tcp[:3] + d * min(1.0, MAX_LEAD / max(L, 1e-9))
        tcp = _cmd(robot, tgt, rpy)
        steps += 1
    pending = [k for k in stops if k > j]
    stall = 0
    best = 1e9
    while steps < STEP_BUDGET and pending:
        nxt = pending[0]
        hi = min(nxt + 1, j + 25)
        dist = np.linalg.norm(R[j:hi] - tcp[:3], axis=1)
        jn = j + int(np.argmin(dist))
        j = max(j, jn)
        k = _lookahead(R, s, j, nxt)
        de = float(np.linalg.norm(tcp[:3] - R[nxt]))
        if k >= nxt and de < STOP_TOL:
            for _ in range(DWELL):
                if steps >= STEP_BUDGET:
                    break
                tcp = _cmd(robot, R[nxt], rpy)
                steps += 1
            errs.append(round(float(np.linalg.norm(tcp[:3] - R[nxt])) * 1000, 1))
            hit += 1
            j = nxt
            pending = pending[1:]
            stall = 0
            best = 1e9
            continue
        if k >= nxt:
            # final approach: converge on the stop; watch for stalling
            if de < best - 1e-4:
                best = de
                stall = 0
            else:
                stall += 1
            if stall > 40:
                errs.append(round(de * 1000, 1))
                j = nxt
                pending = pending[1:]
                stall = 0
                best = 1e9
                continue
        tgt = R[k].copy()
        d = tgt - tcp[:3]
        L = np.linalg.norm(d)
        if L > MAX_LEAD:
            tgt = tcp[:3] + d * (MAX_LEAD / L)
        tcp = _cmd(robot, tgt, rpy)
        steps += 1
    fe = float(np.linalg.norm(tcp[:3] - R[-1]))
    return {"progress": int(j), "finished": bool(not pending), "steps": steps, "stops_hit": hit,
            "stop_errs_mm": errs[:40], "final_err": fe, "error": err}


def act_hold(robot, steps=40):
    """Hold the current pose for `steps` control steps (after the route is done)."""
    tcp = np.asarray(robot.now().tcp, dtype=float).reshape(-1)
    n = 0
    for _ in range(int(steps)):
        _cmd(robot, tcp[:3], tcp[3:6])
        n += 1
    return {"held": n}

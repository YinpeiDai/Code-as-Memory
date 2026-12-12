"""RouteStick policy (RoboMME-Plus): reproduce the drawn route shown in the task video.

Perception (first decision only, stored in memory):
  * demonstrated TCP track from the 'demo' frames (tcp; fallbacks wrist extrinsic, front depth);
  * target discs in the first demo frame and the first execution frame (front RGB-D: flat, low
    saturation blobs 6-22 mm above the table), ordered along the row;
  * demo disc visits (tip within 12 mm of a disc for >= 3 frames);
  * stick length change: lowest wrist-depth stick point at the high start pose, video vs execution.
Long stick (no length change): the demo track is mapped piecewise onto the execution disc layout
(disc-pair similarities), time-compressed and replayed with an inverse first-order controller, holding
>= 18 steps on every visited disc (a disc registers only after ~12-14 steps there in easy episodes).
Short stick: the hand must go down by the length difference, which puts it below the obstacle tops;
the hand is yawed with its long axis across the disc row and the stroke between discs is a flattened
lobe on the video arc's side (max 0.115 m from the row), pen down throughout.
"""

TCP_IN_WRIST_CAM = [0.02, 0.0465, 0.114]   # measured TCP position in the wrist-camera frame
FRONT_TIP_BIAS = [0.0045, -0.003]          # mean (estimate - tcp) of depth tracker, metres
WORK_X = [-0.40, 0.20]                      # table work volume for the depth tracker
WORK_Y = 0.40
MIN_EXTENT = 0.02                           # a route must span at least 2 cm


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


DWELL_SPEED = 0.0012     # m/step: demo points slower than this belong to a dwell
DWELL_MIN = 5            # consecutive slow demo steps that form a dwell on a target
DWELL_TOL = 0.0015       # must be within this of the dwell point before leaving it
DWELL_EXTRA = 2          # extra hold steps at each dwell after convergence
NEAR_R = 0.015           # tip within this of a visit point counts toward registration
NEAR_STEPS = 18          # consecutive near steps required at each visit (registration ~12-14)
SPEED_PENUP = 2.2        # time compression between visits when travelling pen-up (short stick)
NEAR_STEPS_PENUP = 16    # low near steps at each visit in pen-up mode
OVERSHOOT = 0.012        # command at most this far beyond the current target (m)
YAW_RATE = 0.06          # rad per step
Z_RATE = 0.012           # m per step for the vertical dip in pen-up mode
BOX_OUT = 0.115          # short stick: max stroke offset from the row (m); R008 failed at 0.122, ok at 0.110
BOX_LEG = 0.105          # short stick: straight perpendicular leg length at each disc (m)
BOX_IN = 0.005           # short stick: along-row inset of the rounded corner (m)
BOX_SPEED = 0.015        # short stick: stroke speed (m/step)
BOX_SLOW = 0.006         # short stick: speed near stroke corners (m/step)
BOX_SLOW_R = 0.020       # distance to a corner under which BOX_SLOW applies (m)
Z_SAFE = 0.10            # TCP height for the approach above the first disc (hand above obstacles)
NEAR_STEPS_BOX = 12      # low near steps at each visit in short-stick mode
ALPHA0 = 0.40            # measured first-order response per control step
FF_GAIN = 0.95           # fraction of the inverse-model correction applied
MAX_CMD = 0.04           # commanded target at most this far from tcp (m)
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


DISC_Z = [0.006, 0.022]   # disc top band above the table (table z~0.001, disc top ~0.017)
TALL_Z = 0.024            # sticks / robot: anything taller is excluded (with a dilation margin)
DISC_PIX = [6, 400]       # disc blob size in the 256x256 front image
VISIT_R = 0.012           # demo tip within this of a disc = visiting it
VISIT_MIN = 3             # frames for a visit run
STICK_NEAR_MM = 200       # wrist-depth pixels nearer than this at the high start pose are the stick
MAX_DROP = 0.066          # never lower the drawing height by more than this (m)
SPEED_DESCENT = 2.0       # time compression of the approach before the first visit
SPEED_MOVE = 1.6          # time compression between visits


def _front_points(fr):
    D = np.asarray(fr.front_depth, dtype=float)
    P = _cloud(D, np.asarray(fr.front_K, dtype=float), np.asarray(fr.front_extrinsic, dtype=float))
    return D, P


def _dilate(m, r):
    out = m.copy()
    H, W = m.shape
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            s = np.zeros_like(m)
            s[max(0, dy):H + min(0, dy), max(0, dx):W + min(0, dx)] = \
                m[max(0, -dy):H - max(0, dy), max(0, -dx):W - max(0, dx)]
            out |= s
    return out


def _blobs(m):
    """4-connected components of a boolean mask -> list of (rows, cols) index arrays."""
    H, W = m.shape
    seen = np.zeros_like(m)
    out = []
    ys, xs = np.nonzero(m)
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if seen[y0, x0]:
            continue
        stack = [(y0, x0)]
        seen[y0, x0] = True
        pts = []
        while stack:
            y, x = stack.pop()
            pts.append((y, x))
            for yy, xx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if 0 <= yy < H and 0 <= xx < W and m[yy, xx] and not seen[yy, xx]:
                    seen[yy, xx] = True
                    stack.append((yy, xx))
        a = np.array(pts)
        out.append((a[:, 0], a[:, 1]))
    return out


def _detect_discs(fr):
    """World XY of the flat target discs in one front RGB-D frame, ordered along the row."""
    if getattr(fr, "front_depth", None) is None:
        return []
    D, P = _front_points(fr)
    Z = P[..., 2]
    valid = (D > 0) & (P[..., 0] > -0.45) & (P[..., 0] < 0.3) & (np.abs(P[..., 1]) < 0.5)
    tall = valid & (Z > TALL_Z) & (Z < 0.4)
    band = valid & (Z > DISC_Z[0]) & (Z < DISC_Z[1]) & ~_dilate(tall, 2)
    rgb = getattr(fr, "front_rgb", None)
    masks = []
    if rgb is not None:
        c = np.asarray(rgb, dtype=float)
        mx = c.max(-1)
        mn = c.min(-1)
        sat = (mx - mn) / np.maximum(mx, 1.0)
        masks.append(band & (sat < 0.25) & (mx > 110))
    masks.append(band)
    best = []
    for m in masks:
        found = []
        for r, cidx in _blobs(m):
            if DISC_PIX[0] <= len(r) <= DISC_PIX[1]:
                found.append(P[r, cidx, :2].mean(0))
        if len(found) >= 2:
            best = found
            break
    if len(best) < 2:
        return []
    A = np.array(best)
    c = A.mean(0)
    U, S, Vt = np.linalg.svd(A - c)
    ax = Vt[0]
    if ax[1] < 0:
        ax = -ax
    order = np.argsort((A - c) @ ax)
    return [A[i].tolist() for i in order]


def _similarity(p0, p1, q0, q1):
    """2D similarity (s*R, t) mapping p0->q0 and p1->q1."""
    p0, p1, q0, q1 = [np.asarray(v, dtype=float)[:2] for v in (p0, p1, q0, q1)]
    a = p1 - p0
    b = q1 - q0
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na < 1e-6 or nb < 1e-6:
        return np.eye(2), q0 - p0
    s = nb / na
    th = math.atan2(b[1], b[0]) - math.atan2(a[1], a[0])
    M = s * np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    return M, q0 - M @ p0


def _visits(P, discs):
    """[(disc_index, time_index)] demo visits: runs within VISIT_R of one disc, time of min speed."""
    D = np.asarray(discs, dtype=float)
    N = len(P)
    dist = np.linalg.norm(P[:, None, :2] - D[None], axis=2)
    k = dist.argmin(1)
    d = dist.min(1)
    v = np.zeros(N)
    v[1:] = np.linalg.norm(np.diff(P[:, :3], axis=0), axis=1)
    near = (d < VISIT_R) & (P[:, 2] < 0.1)
    out = []
    i = 0
    while i < N:
        if near[i]:
            j = i
            while j < N and near[j] and k[j] == k[i]:
                j += 1
            if j - i >= VISIT_MIN:
                t = i + int(np.argmin(v[i:j] + 0.05 * d[i:j]))
                if out and out[-1][0] == int(k[i]) and i - out[-1][1] < 25:
                    out[-1] = (int(k[i]), t)
                else:
                    out.append((int(k[i]), t))
            i = j
        else:
            i += 1
    return out


def _map_track(P, dd, de, visits):
    """Map the demo track to the execution layout piecewise by disc-pair similarities."""
    P = np.asarray(P, dtype=float)
    Q = P.copy()
    dd = np.asarray(dd, dtype=float)
    de = np.asarray(de, dtype=float)
    if not visits:
        return Q
    k0, t0 = visits[0]
    off = de[k0] - dd[k0]
    for t in range(0, t0 + 1):
        w = t / max(t0, 1)
        Q[t, :2] = P[t, :2] + w * off
    for (ka, ta), (kb, tb) in zip(visits[:-1], visits[1:]):
        if ka == kb:
            M, tr = np.eye(2), de[ka] - dd[ka]
        else:
            M, tr = _similarity(dd[ka], dd[kb], de[ka], de[kb])
        for t in range(ta, tb + 1):
            Q[t, :2] = M @ P[t, :2] + tr
    kl, tl = visits[-1]
    Q[tl:, :2] = P[tl:, :2] + (de[kl] - dd[kl])
    return Q


def _stick_low(fr):
    """Lowest stick point relative to TCP z (m) from wrist depth at a high pose, or None."""
    D = getattr(fr, "wrist_depth", None)
    tcp = getattr(fr, "tcp", None)
    if D is None or tcp is None:
        return None
    D = np.asarray(D, dtype=float)
    m = (D > 0) & (D < STICK_NEAR_MM)
    if m.sum() < 30:
        return None
    P = _cloud(D, np.asarray(fr.wrist_K, dtype=float), np.asarray(fr.wrist_extrinsic, dtype=float))
    t = np.asarray(tcp, dtype=float).reshape(-1)
    Q = P[m]
    near = np.linalg.norm(Q[:, :2] - t[:2], axis=1) < 0.03
    if near.sum() < 30:
        return None
    return float(Q[near, 2].min() - t[2])


def _lower(Q, dz):
    """Lower the track by dz, blended by height during the descent from the start pose."""
    Q = np.asarray(Q, dtype=float).copy()
    if dz <= 0:
        return Q
    z0 = Q[0, 2]
    zl = float(Q[:, 2].min())
    span = max(z0 - zl, 1e-6)
    w = np.clip((z0 - Q[:, 2]) / span, 0.0, 1.0)
    Q[:, 2] = Q[:, 2] - dz * w
    return Q


def _compress(Q, vt, s_desc, s_move):
    """Resample a time-indexed track faster; returns (track, new visit indices)."""
    Q = np.asarray(Q, dtype=float)
    N = len(Q)
    keys = [0] + [int(t) for t in vt if 0 < int(t) < N] + [N - 1]
    keys = sorted(set(keys))
    out = [Q[0]]
    newv = []
    for j in range(len(keys) - 1):
        a, b = keys[j], keys[j + 1]
        s = s_desc if j == 0 and vt else s_move
        n = max(1, int(math.ceil((b - a) / s)))
        for k in range(1, n + 1):
            t = a + (b - a) * k / n
            i0 = int(math.floor(t))
            i1 = min(i0 + 1, N - 1)
            f = t - i0
            out.append(Q[i0] * (1 - f) + Q[i1] * f)
        if b in vt:
            newv.append(len(out) - 1)
    return np.array(out), newv


def _box_route(start, de, P, vis, z_lo, z_hi):
    """Short-stick stroke: from each disc go out perpendicular to the row (on the side the video's arc
    took) by BOX_LEG, round the corner to BOX_OUT, run along the row past the stick(s), and come back
    symmetrically to the next disc (a flattened lobe, max offset BOX_OUT).

    Returns (points, visit_indices, sides).
    """
    A = np.asarray(de, dtype=float)
    r = A[-1] - A[0]
    r = r / max(np.linalg.norm(r), 1e-9)
    n = np.array([-r[1], r[0]])
    sides = []
    for (ka, ta), (kb, tb) in zip(vis[:-1], vis[1:]):
        seg = np.asarray(P[ta:tb + 1], dtype=float)[:, :2] - A[ka]
        off = seg @ n
        j = int(np.argmax(np.abs(off)))
        sides.append(1.0 if off[j] >= 0 else -1.0)
    wps = []   # (xyz, slow_corner, is_visit)
    k0 = vis[0][0]
    wps.append((np.array([A[k0][0], A[k0][1], z_hi]), True, False))
    wps.append((np.array([A[k0][0], A[k0][1], z_lo]), True, True))
    for (ka, ta), (kb, tb), sd in zip(vis[:-1], vis[1:], sides):
        if ka == kb:
            wps.append((np.array([A[kb][0], A[kb][1], z_lo]), True, True))
            continue
        e = A[kb] - A[ka]
        e = e / max(np.linalg.norm(e), 1e-9)
        w = sd * n
        for q in (A[ka] + BOX_LEG * w, A[ka] + BOX_IN * e + BOX_OUT * w,
                  A[kb] - BOX_IN * e + BOX_OUT * w, A[kb] + BOX_LEG * w):
            wps.append((np.array([q[0], q[1], z_lo]), True, False))
        wps.append((np.array([A[kb][0], A[kb][1], z_lo]), True, True))
    pts = [np.asarray(start, dtype=float)[:3]]
    vidx = []
    for w, slow, isv in wps:
        a = pts[-1]
        L = float(np.linalg.norm(w - a))
        dpos = 0.0
        while L - dpos > 1e-6:
            rem = L - dpos
            v = BOX_SPEED if (rem > BOX_SLOW_R and dpos > BOX_SLOW_R) else BOX_SLOW
            dpos = min(L, dpos + v)
            pts.append(a + (w - a) * (dpos / max(L, 1e-9)))
        if isv:
            vidx.append(len(pts) - 1)
    return np.array(pts), vidx, sides


def perceive_track(obs):
    """Demonstrated TCP track mapped onto the current (execution) disc layout.

    Detects target discs in the first demo frame and the latest execution frame (front RGB-D),
    finds the demo's disc visits, and maps each demo segment by the similarity of its two discs.
    Lowers the track by the stick-length difference (wrist depth) and time-compresses it.
    Returns {"track", "source", "n_demo", "demo_discs", "exec_discs", "visits", "mapped",
    "stick_drop", "visit_steps"}.
    """
    demo = [f for f in obs.frames if getattr(f, "phase", "") == "demo"]
    exe = [f for f in obs.frames if getattr(f, "phase", "") != "demo"]
    res = {"track": [], "source": "none", "n_demo": len(demo), "demo_discs": [],
           "exec_discs": [], "visits": [], "mapped": False, "stick_drop": 0.0, "visit_steps": [],
           "yaw": 0.0}
    if not demo:
        return res
    P = []
    for name, fn in (("tcp", _route_from_tcp), ("wrist_extrinsic", _route_from_wrist),
                     ("front_depth", _route_from_front_depth)):
        P = fn(demo)
        if len(P) >= 2 and _extent(P) >= MIN_EXTENT:
            Z = np.array(P)
            if np.all(Z[:, 2] > 0.02) and np.all(Z[:, 2] < 0.6):
                res["source"] = name
                break
        P = []
    if not P:
        return res
    P = np.array(P, dtype=float)
    dd = _detect_discs(demo[0])
    de = _detect_discs(exe[0] if exe else obs.current)
    res["demo_discs"] = dd
    res["exec_discs"] = de
    if len(dd) >= 2 and len(dd) == len(de):
        vis = _visits(P, dd)
        res["visits"] = [[int(a), int(b)] for a, b in vis]
        if vis:
            P = _map_track(P, dd, de, vis)
            res["mapped"] = True
    elif len(dd) >= 2:
        res["visits"] = [[int(a), int(b)] for a, b in _visits(P, dd)]
    lo_d = _stick_low(demo[0])
    lo_e = _stick_low(exe[0] if exe else obs.current)
    dz = 0.0
    if lo_d is not None and lo_e is not None:
        dz = max(0.0, min(MAX_DROP, lo_e - lo_d))
        if dz < 0.004:
            dz = 0.0
    res["stick_drop"] = dz
    vt = [int(v[1]) for v in res["visits"]]
    res["yaw"] = 0.0
    if dz > 0 and len(de) >= 2:
        A = np.asarray(de, dtype=float)
        r = A[-1] - A[0]
        psi = math.atan2(r[1], r[0])
        while psi >= math.pi / 2:
            psi -= math.pi
        while psi < -math.pi / 2:
            psi += math.pi
        res["yaw"] = psi
    res["mode"] = "video"
    if dz > 0 and res["mapped"] and len(res["visits"]) >= 1:
        start = np.asarray((exe[-1] if exe else obs.current).tcp, dtype=float).reshape(-1)[:3]
        zl = float(np.min(P[:, 2])) - dz
        zh = max(Z_SAFE, float(np.min(P[:, 2])) + 0.03)
        vis = [(int(a), int(b)) for a, b in res["visits"]]
        P, nv, sides = _box_route(start, de, P, vis, zl, zh)
        res["mode"] = "box"
        res["sides"] = sides
    else:
        P, nv = _compress(P, vt, SPEED_DESCENT, SPEED_PENUP if dz > 0 else SPEED_MOVE)
    res["visit_steps"] = nv
    res["track"] = [list(map(float, p)) for p in P]
    return res


def perceive_decide(obs, goal, memory, last):
    """Extract and map the video track once, replay it from the stored progress, then hold.

    Memory: route (time-indexed TCP targets in the execution layout), source (label),
    progress (count), follow_calls (count), done (boolean), demo_discs / exec_discs (positions),
    dwell_times (list of demo time indices of target visits).
    """
    mem = dict(memory)
    for k in ("route", "source", "progress", "follow_calls", "done", "demo_discs",
              "exec_discs", "dwell_times", "drop", "yaw"):
        mem.setdefault(k, None)
    if mem["route"] is None:
        r = perceive_track(obs)
        mem["route"] = r["track"]
        mem["source"] = (r["source"] + ("+mapped" if r["mapped"] else "+raw")
                         + "+drop%.1fmm" % (1000.0 * r["stick_drop"]))
        mem["demo_discs"] = r["demo_discs"]
        mem["exec_discs"] = r["exec_discs"]
        mem["dwell_times"] = [str(v) for v in r["visit_steps"]]
        mem["drop"] = float(r["stick_drop"]) if r.get("mode") != "box" else 0.0
        mem["source"] = mem["source"] + "+" + r.get("mode", "video")
        mem["yaw"] = float(r["yaw"])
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
        dw = [int(s) for s in (mem["dwell_times"] or [])]
        return {"memory": mem, "act": {"tool": "act_replay_route",
                                       "args": {"route": route, "start": int(mem["progress"] or 0),
                                                "dwell_times": dw, "drop": float(mem["drop"] or 0.0),
                                                "yaw": float(mem["yaw"] or 0.0),
                                                "need": NEAR_STEPS_BOX if "+box" in str(mem["source"])
                                                else None}}}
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


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def act_replay_route(robot, route, start=0, dwell_times=None, drop=0.0, yaw=0.0, need=None):
    """Replay the time-indexed track ([[x,y,z],...] one point per step) from index `start`.

    Inverse first-order feedforward on measured TCP (clamped near the target). At every visit
    (dwell_times) converges on the disc and holds until the tip has been within NEAR_R for enough
    consecutive steps. drop>0 (short stick): the track is followed pen-up at the video height with the
    hand yawed by `yaw` (long axis across the disc row); at each visit the tool dips vertically by
    `drop`, dwells, and rises again.
    Returns {"progress", "finished", "steps", "final_err", "dwells", "max_err", "alpha", "error"}.
    """
    need_arg = need
    R = np.asarray(route, dtype=float)
    N = len(R)
    tcp = np.asarray(robot.now().tcp, dtype=float).reshape(-1)
    rpy0 = tcp[3:6].copy()
    yaw_goal = float(rpy0[2]) + float(yaw)
    drop = max(0.0, float(drop))
    zmin = float(R[:, 2].min()) - drop - 0.003
    dw = _dwell_ends(R) if need is None else {}
    for t in (dwell_times or []):
        t = int(t)
        if 0 < t < N and R[t, 2] < 0.12 and not any(abs(t - e) <= 12 for e in dw):
            dw[t] = (t, R[t].copy())
    if drop > 0:
        dw = {}
        for t in (dwell_times or []):
            t = int(t)
            if 0 < t < N:
                dw[t] = (t, R[t].copy())
    st = {"alpha": ALPHA0, "yaw": float(tcp[5]), "tcp": tcp}

    def go(target):
        x = st["tcp"][:3]
        target = np.asarray(target, dtype=float)
        c = x + (target - x) * (FF_GAIN / st["alpha"])
        e = c - target
        L = float(np.linalg.norm(e))
        if L > OVERSHOOT:
            c = target + e * (OVERSHOOT / L)
        d = c - x
        L = float(np.linalg.norm(d))
        if L > MAX_CMD:
            c = x + d * (MAX_CMD / L)
        c[2] = max(c[2], zmin)
        dy = _wrap(yaw_goal - st["yaw"])
        st["yaw"] = st["yaw"] + max(-YAW_RATE, min(YAW_RATE, dy))
        nt = _cmd(robot, c, [rpy0[0], rpy0[1], st["yaw"]])
        g = c - x
        gg = float(np.dot(g, g))
        if gg > 4e-6:
            a = float(np.dot(nt[:3] - x, g) / gg)
            if 0.15 < a < 1.0:
                st["alpha"] = 0.8 * st["alpha"] + 0.2 * a
        st["tcp"] = nt
        return nt

    steps = 0
    err = ""
    max_err = 0.0
    nd = 0
    i = max(0, min(int(start), N - 1))
    vis = sorted(dw.keys())
    near = 0
    need = NEAR_STEPS_PENUP if drop > 0 else NEAR_STEPS
    if need_arg is not None:
        need = int(need_arg)
    while i < N - 1 and steps < STEP_BUDGET:
        i += 1
        try:
            tcp = go(R[i])
        except Exception as e:
            err = str(e)[:200]
            break
        steps += 1
        if R[i, 2] < 0.1:
            max_err = max(max_err, float(np.linalg.norm(tcp[:2] - R[i, :2])))
        nxt = [v for v in vis if v >= i]
        if drop == 0 and nxt and np.linalg.norm(tcp[:2] - R[nxt[0], :2]) < NEAR_R:
            near += 1
        else:
            near = 0
        if i in dw:
            p = dw[i][1].copy()
            k = 0
            while steps < STEP_BUDGET and k < 15 and np.linalg.norm(tcp[:3] - p) > DWELL_TOL:
                tcp = go(p)
                steps += 1
                k += 1
                if drop == 0:
                    near = near + 1 if np.linalg.norm(tcp[:2] - p[:2]) < NEAR_R else 0
            zhi = float(p[2])
            zlo = zhi - drop
            if drop > 0:
                near = 0
                z = zhi
                k = 0
                while steps < STEP_BUDGET and k < 30 and (z > zlo or tcp[2] > zlo + 0.003):
                    z = max(zlo, z - Z_RATE)
                    tcp = go([p[0], p[1], z])
                    steps += 1
                    k += 1
            h = 0
            while steps < STEP_BUDGET and (h < DWELL_EXTRA or near < need) and h < 60:
                tcp = go([p[0], p[1], zlo])
                steps += 1
                h += 1
                low = drop == 0 or tcp[2] < zlo + 0.008
                near = near + 1 if (low and np.linalg.norm(tcp[:2] - p[:2]) < NEAR_R) else 0
            if drop > 0:
                z = zlo
                k = 0
                while steps < STEP_BUDGET and k < 30 and (z < zhi or tcp[2] < zhi - 0.004):
                    z = min(zhi, z + Z_RATE)
                    tcp = go([p[0], p[1], z])
                    steps += 1
                    k += 1
            near = 0
            nd += 1
        if err:
            break
    fe = float(np.linalg.norm(tcp[:3] - R[-1]))
    return {"progress": int(i), "finished": bool(i >= N - 1 and not err), "steps": steps,
            "final_err": fe, "dwells": nd, "max_err": max_err, "alpha": st["alpha"], "error": err}


def act_hold(robot, steps=40):
    """Hold the current pose for `steps` control steps (after the route is done)."""
    tcp = np.asarray(robot.now().tcp, dtype=float).reshape(-1)
    n = 0
    for _ in range(int(steps)):
        _cmd(robot, tcp[:3], tcp[3:6])
        n += 1
    return {"held": n}

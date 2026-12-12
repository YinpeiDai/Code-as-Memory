"""VideoRepick (RoboMME-Plus) policy.

Watch the reset video: find the object the robot picks (finger/TCP proprioception), follow it through the
subsequent shuffle of identical objects with front+wrist RGB-D multi-object tracking, then pick it up and put it back
down N times (N parsed from the goal), and finally press the button."""

GRASP_Z = 0.019        # grasp / release TCP height (demo grasp at 0.0194 m)
HOVER_Z = 0.15         # transit height
LOOK_Z = 0.12          # wrist-camera refinement height
STEP_XY = 0.008        # max translation per control step
STEP_YAW = 0.06
ROLL = math.pi
OBJ_ZMIN = 0.012       # objects: any pixel whose 3-D point lies 1.2-7 cm above the table
OBJ_ZMAX = 0.07
BUTTON_HALF = 0.045    # half-size of the excluded button footprint (plate is ~7 cm square)
TRACK_R = 0.04         # pixel-to-track gating radius (objects are ~4.5 cm wide)
FINGER_REACH = 0.045   # open finger distance from the TCP along the closing axis
NUMBERS = {"once": 1, "one": 1, "two": 2, "twice": 2, "three": 3, "thrice": 3, "four": 4, "five": 5, "six": 6}


def _backproject(depth, K, E):
    H, W = depth.shape
    v, u = np.mgrid[0:H, 0:W]
    z = depth.astype(float) / 1000.0
    x = (u - K[0][2]) * z / K[0][0]
    y = (v - K[1][2]) * z / K[1][1]
    pc = np.stack([x, y, z], -1).reshape(-1, 3)
    E = np.asarray(E, float)
    pw = (pc - E[:, 3]) @ E[:, :3]
    return pw.reshape(H, W, 3), z > 0


def _cam(frame, cam):
    rgb = np.asarray(getattr(frame, cam + "_rgb"))
    K = np.asarray(getattr(frame, cam + "_K"), float)
    E = np.asarray(getattr(frame, cam + "_extrinsic"), float)
    P, ok = _backproject(np.asarray(getattr(frame, cam + "_depth")), K, E)
    return rgb, P, ok


def _obj_mask(frame, cam="front", excl=None, blocked=None):
    """Boolean mask + world points of object pixels (colour-agnostic): 3-D point 1.2-7 cm above the table, inside
    the workspace, outside the button footprint (excl, 2*BUTTON_HALF square) and outside tall static structures
    (blocked: list of 2 cm cell centres)."""
    rgb, P, ok = _cam(frame, cam)
    z = P[..., 2]
    m = ok & (z > OBJ_ZMIN) & (z < OBJ_ZMAX) & _smooth_depth(frame, cam)
    m = m & (P[..., 0] > -0.45) & (P[..., 0] < 0.35) & (np.abs(P[..., 1]) < 0.4)
    if excl is not None:
        m = m & ~((np.abs(P[..., 0] - excl[0]) < BUTTON_HALF) & (np.abs(P[..., 1] - excl[1]) < BUTTON_HALF))
    if blocked:
        for c in blocked:
            m = m & ~((np.abs(P[..., 0] - c[0]) < 0.02) & (np.abs(P[..., 1] - c[1]) < 0.02))
    return m, P


def _smooth_depth(frame, cam, tol=8):
    """False at depth discontinuities (any 4-neighbour differs by > tol mm): removes 'flying' edge pixels."""
    d = np.asarray(getattr(frame, cam + "_depth")).astype(int)
    p = np.pad(d, 1, mode="edge")
    c = p[1:-1, 1:-1]
    dd = np.maximum(np.maximum(np.abs(c - p[:-2, 1:-1]), np.abs(c - p[2:, 1:-1])),
                    np.maximum(np.abs(c - p[1:-1, :-2]), np.abs(c - p[1:-1, 2:])))
    return dd <= tol


def _obj_points(frame, cam="both", excl=None, blocked=None):
    """Object points from one camera, or from both ("both"; the wrist camera only while the TCP is >= 9 cm up)."""
    cams = ("front", "wrist") if cam == "both" else (cam,)
    out = []
    for c in cams:
        if c == "wrist" and cam == "both" and float(frame.tcp[2]) < 0.09:
            continue
        m, P = _obj_mask(frame, c, excl, blocked)
        out.append(P[m])
    if not out:
        return np.zeros((0, 3))
    return np.concatenate(out, 0)


def _blocked_cells(frame):
    """2 cm cells (dilated by one cell) containing tall static structure (points 7.5-45 cm high) while the robot is up."""
    cells = set()
    for c in ("front", "wrist"):
        rgb, P, ok = _cam(frame, c)
        z = P[..., 2]
        m = ok & (z > 0.075) & (z < min(0.45, float(frame.tcp[2]) - 0.06))
        m = m & (P[..., 0] > -0.45) & (P[..., 0] < 0.35) & (np.abs(P[..., 1]) < 0.4)
        s = P[m]
        if len(s) < 10:
            continue
        ij = np.floor(s[:, :2] / 0.02).astype(int)
        u, cnt = np.unique(ij, axis=0, return_counts=True)
        for (a, b), n in zip(u.tolist(), cnt.tolist()):
            if n >= 3:
                for da in (-1, 0, 1):
                    for db in (-1, 0, 1):
                        cells.add((a + da, b + db))
    return [[(a + 0.5) * 0.02, (b + 0.5) * 0.02] for a, b in sorted(cells)]


def _components(mask):
    """Connected-component labels (4-neighbour) of a boolean mask, cropped for speed."""
    ys, xs = np.nonzero(mask)
    out = np.full(mask.shape, -1)
    if len(ys) == 0:
        return out
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    m = mask[y0:y1, x0:x1]
    big = m.size + 1
    lab = np.where(m, np.arange(m.size).reshape(m.shape), big)
    for _ in range(400):
        p = np.pad(lab, 1, constant_values=big)
        n = np.minimum(np.minimum(np.minimum(p[1:-1, 1:-1], p[:-2, 1:-1]), np.minimum(p[2:, 1:-1], p[1:-1, :-2])), p[1:-1, 2:])
        n = np.where(m, n, big)
        if (n == lab).all():
            break
        lab = n
    out[y0:y1, x0:x1] = np.where(m, lab, -1)
    return out


def _kmeans_split(pts, k, iters=10):
    """Split world points of one blob into k clusters (farthest-point init)."""
    c = [pts[0, :2]]
    for _ in range(k - 1):
        d = np.min(np.stack([np.hypot(pts[:, 0] - q[0], pts[:, 1] - q[1]) for q in c], 1), 1)
        c.append(pts[int(np.argmax(d)), :2])
    c = np.array(c, float)
    for _ in range(iters):
        d = np.stack([np.hypot(pts[:, 0] - q[0], pts[:, 1] - q[1]) for q in c], 1)
        a = np.argmin(d, 1)
        for j in range(k):
            if (a == j).sum() > 0:
                c[j] = pts[a == j, :2].mean(0)
    return [list(map(float, q)) for q in c]


GRID = 0.006


def _detect_objects(frame, cam="both", excl=None, blocked=None, min_cells=8):
    """Object centres [[x, y, cells], ...]: connected components of a 6 mm world-xy occupancy grid of object points;
    blobs with > 1.7x the median footprint are split by k-means."""
    pts = _obj_points(frame, cam, excl, blocked)
    if len(pts) < 10:
        return []
    ij = np.floor((pts[:, :2] - np.array([-0.45, -0.4])) / GRID).astype(int)
    W = int(0.85 / GRID) + 2
    H = int(0.8 / GRID) + 2
    occ = np.zeros((W, H), bool)
    ij[:, 0] = np.clip(ij[:, 0], 0, W - 1)
    ij[:, 1] = np.clip(ij[:, 1], 0, H - 1)
    occ[ij[:, 0], ij[:, 1]] = True
    lab = _components(occ)
    pl = lab[ij[:, 0], ij[:, 1]]
    blobs = []
    for l in np.unique(pl):
        area = int((lab == l).sum())
        if area >= min_cells:
            blobs.append((area, pts[pl == l]))
    if not blobs:
        return []
    med = float(np.median([b[0] for b in blobs]))
    out = []
    for area, s in blobs:
        k = int(round(area / med)) if area > 1.7 * med else 1
        if k > 1:
            for q in _kmeans_split(s, k):
                out.append([q[0], q[1], int(area // k)])
        else:
            xy = s[:, :2].mean(0)
            out.append([float(xy[0]), float(xy[1]), area])
    return out


def _kstep(pts, cen, iters=3, rmax=TRACK_R):
    """Nearest-centre assignment of object points to tracks; returns updated centres and point counts."""
    cen = np.array(cen, float)
    cnt = np.zeros(len(cen), int)
    if len(pts) == 0 or len(cen) == 0:
        return cen, cnt
    for _ in range(iters):
        d = np.hypot(pts[:, None, 0] - cen[None, :, 0], pts[:, None, 1] - cen[None, :, 1])
        a = np.argmin(d, 1)
        dm = d[np.arange(len(pts)), a]
        new = cen.copy()
        for k in range(len(cen)):
            s = pts[(a == k) & (dm < rmax)]
            cnt[k] = len(s)
            if len(s) >= 5:
                new[k] = s[:, :2].mean(0)
        cen = new
    return cen, cnt


def _fingers(frame):
    f = getattr(frame, "fingers", None)
    if f is None:
        return None
    return float(np.mean(np.asarray(f, float)))


def _in_workspace(xy):
    return xy is not None and -0.42 < xy[0] < 0.32 and abs(xy[1]) < 0.37


def _track_demo(frames, excl=None, blocked=None):
    """Identify the object grasped in the demo and follow it through the shuffle (front + wrist RGB-D points).

    Grasp = first demo frame with fingers < 0.03 and TCP z < 0.06; release = next frame with fingers > 0.035.
    Tracks are initialised from the first demo frame, re-fitted once the robot is back up (z >= 0.15), and the
    target is the track nearest the release TCP. Lost tracks coast with decaying velocity.
    Returns dict(found, xy, objects, note)."""
    demo = [f for f in frames if getattr(f, "phase", "") == "demo"]
    if len(demo) < 5:
        return {"found": False, "note": "no demo frames"}
    g = None
    rel = None
    for i, f in enumerate(demo):
        fw = _fingers(f)
        if fw is None:
            continue
        if g is None and fw < 0.03 and f.tcp[2] < 0.06:
            g = i
        if g is not None and i > g and fw > 0.035:
            rel = i
            break
    if g is None or rel is None:
        return {"found": False, "note": "no grasp/release in demo"}
    start = rel
    while start < len(demo) - 1 and demo[start].tcp[2] < 0.15:
        start += 1
    init = _detect_objects(demo[start], "both", excl, blocked)
    if not init:
        init = _detect_objects(demo[0], "both", excl, blocked)
    if not init:
        return {"found": False, "note": "no objects detected in demo"}
    cen = np.array([[o[0], o[1]] for o in init], float)
    cen, cnt = _kstep(_obj_points(demo[start], "both", excl, blocked), cen, 5)
    rxy = np.array(demo[rel].tcp[:2], float)
    dists = np.hypot(cen[:, 0] - rxy[0], cen[:, 1] - rxy[1])
    order = np.argsort(dists)
    t = int(order[0])
    if len(order) > 1 and dists[order[1]] < max(0.04, 1.5 * dists[order[0]]):
        # ambiguous: prefer the candidate that moved since the first frame (only the picked object was handled)
        first = _detect_objects(demo[0], "both", excl, blocked)
        if first:
            def _moved(k):
                return min(math.hypot(o[0] - cen[k][0], o[1] - cen[k][1]) for o in first)
            a, b = int(order[0]), int(order[1])
            if _moved(b) > 0.01 and _moved(a) < 0.005:
                t = b
    vel = np.zeros_like(cen)
    lost = 0
    minsep = 1.0
    spawned = 0
    for j, f in enumerate(demo[start + 1:]):
        pts = _obj_points(f, "both", excl, blocked)
        new, cnt = _kstep(pts, cen + vel, 3)
        seen = (cnt >= 5)[:, None]
        vel = np.where(seen, 0.6 * vel + 0.4 * (new - cen), 0.5 * vel)
        cen = new
        if j % 25 == 24:
            # objects emerging from occlusion get their own track so they cannot capture an existing one
            for d in _detect_objects(f, "both", excl, blocked):
                if np.min(np.hypot(cen[:, 0] - d[0], cen[:, 1] - d[1])) > 0.045:
                    cen = np.concatenate([cen, [[d[0], d[1]]]], 0)
                    vel = np.concatenate([vel, [[0.0, 0.0]]], 0)
                    spawned += 1
        if cnt[t] < 5:
            lost += 1
        others = [math.hypot(cen[k][0] - cen[t][0], cen[k][1] - cen[t][1]) for k in range(len(cen)) if k != t]
        if others:
            minsep = min(minsep, min(others))
    note = "N=%d g=%d rel=%d start=%d d0=%.3f lost=%d minsep=%.3f spawned=%d" % (len(init), g, rel, start, float(dists[t]),
                                                                                 lost, minsep, spawned)
    return {"found": True, "xy": [float(cen[t][0]), float(cen[t][1])],
            "objects": [[float(c[0]), float(c[1])] for c in cen], "note": note}


BUTTON_DEFAULT = [-0.2, 0.01]   # seen at (-0.202, 0.009) and (-0.207, 0.0) in two training episodes
CAP_Z = 0.034                   # button cap top (flat), button plate top ~0.0165


def _flat_points(frame, cam):
    """World points of locally horizontal surfaces (4-neighbour world-z variation < 1.5 mm)."""
    rgb, P, ok = _cam(frame, cam)
    z = P[..., 2]
    dz = np.ones_like(z)
    c = z[1:-1, 1:-1]
    dz[1:-1, 1:-1] = np.maximum(np.maximum(np.abs(c - z[:-2, 1:-1]), np.abs(c - z[2:, 1:-1])),
                                np.maximum(np.abs(c - z[1:-1, :-2]), np.abs(c - z[1:-1, 2:])))
    okk = ok.copy()
    okk[0, :] = False
    okk[-1, :] = False
    okk[:, 0] = False
    okk[:, -1] = False
    m = okk & (dz < 0.0015) & (z > 0.005) & (z < 0.06) & (P[..., 0] > -0.45) & (P[..., 0] < 0.4) & (np.abs(P[..., 1]) < 0.4)
    return P[m]


def _detect_button(frame, cam="front"):
    """Button centre [x, y] from geometry (colour-agnostic): a flat cap disk at z~0.034 surrounded by a flat
    plate at z~0.0165. Returns None if no such two-level structure is seen."""
    pts = _flat_points(frame, cam)
    if len(pts) == 0:
        return None
    cap = pts[np.abs(pts[:, 2] - CAP_Z) < 0.003][:, :2]
    plate = pts[np.abs(pts[:, 2] - 0.0165) < 0.003][:, :2]
    if len(cap) < 4 or len(plate) < 4:
        return None
    best = None
    for q in cap[:: max(1, len(cap) // 60)]:
        nc = int((np.hypot(cap[:, 0] - q[0], cap[:, 1] - q[1]) < 0.02).sum())
        npl = int((np.hypot(plate[:, 0] - q[0], plate[:, 1] - q[1]) < 0.045).sum())
        sc = min(nc, 40) + min(npl, 60)
        if npl >= 4 and (best is None or sc > best[0]):
            best = (sc, q)
    if best is None:
        return None
    q = best[1]
    s = cap[np.hypot(cap[:, 0] - q[0], cap[:, 1] - q[1]) < 0.02]
    c = (np.percentile(s, 5, axis=0) + np.percentile(s, 95, axis=0)) / 2.0
    s = cap[np.hypot(cap[:, 0] - c[0], cap[:, 1] - c[1]) < 0.02]
    c = (np.percentile(s, 5, axis=0) + np.percentile(s, 95, axis=0)) / 2.0
    return [float(c[0]), float(c[1])]


def _locate_button(frames):
    """Median button estimate over up to 12 frames spread over the video (front camera; wrist when TCP > 0.3 m)."""
    n = len(frames)
    idx = sorted(set([int(i * (n - 1) / 11) for i in range(12)] + [n - 1])) if n > 1 else [0]
    got = []
    for i in idx:
        b = _detect_button(frames[i], "front")
        if b is not None:
            got.append(b)
        if float(frames[i].tcp[2]) > 0.3:
            b = _detect_button(frames[i], "wrist")
            if b is not None:
                got.append(b)
    if not got:
        for i in idx:
            b = _detect_white_button(frames[i])
            if b is not None:
                got.append(b)
    if not got:
        return None
    return [float(np.median([b[0] for b in got])), float(np.median([b[1] for b in got]))]


def _detect_white_button(frame, cam="front"):
    """Fallback: largest near-white low-elevation blob (the regular RoboMME button base) or None."""
    rgb, P, ok = _cam(frame, cam)
    ri = rgb.astype(int)
    mx = ri.max(-1)
    mn = ri.min(-1)
    m = ok & (mn > 150) & (mx - mn < 25) & (P[..., 2] > 0.003) & (P[..., 2] < 0.05)
    m = m & (P[..., 0] > -0.45) & (P[..., 0] < 0.4) & (np.abs(P[..., 1]) < 0.4)
    if m.sum() < 15:
        return None
    lab = _components(m)
    ls = lab[m]
    pts = P[m]
    vals, counts = np.unique(ls, return_counts=True)
    s = pts[ls == vals[int(np.argmax(counts))]]
    if len(s) < 15:
        return None
    c = (np.percentile(s[:, :2], 4, axis=0) + np.percentile(s[:, :2], 96, axis=0)) / 2.0
    return [float(c[0]), float(c[1])]


def _parse_count(goal):
    g = (goal or "").lower().replace(",", " ").replace(".", " ")
    words = g.split()
    for i, w in enumerate(words):
        if w in ("times", "time") and i > 0:
            p = words[i - 1]
            if p.isdigit():
                return int(p)
            if p in NUMBERS:
                return NUMBERS[p]
    for w in words:
        if w in ("twice", "thrice", "once"):
            return NUMBERS[w]
    return 1


def _refine(frame, xy, cam="both", radius=0.035, excl=None, blocked=None):
    """Object centre near xy. Points are shared competitively with the other detected objects (nearest-centre
    assignment), so a touching neighbour cannot pull the estimate. Returns {"xy", "n"} or None."""
    pts = _obj_points(frame, cam, excl, blocked)
    if len(pts) < 8:
        return None
    dets = _detect_objects(frame, cam, excl, blocked)
    dd = [math.hypot(d[0] - xy[0], d[1] - xy[1]) for d in dets]
    k = int(np.argmin(dd)) if dets else -1
    if k >= 0 and dd[k] <= radius:
        cen = [[dets[k][0], dets[k][1]]] + [[d[0], d[1]] for i, d in enumerate(dets) if i != k]
    else:
        cen = [[float(xy[0]), float(xy[1])]] + [[d[0], d[1]] for i, d in enumerate(dets) if dd[i] > 0.03]
    c, cnt = _kstep(pts, cen, 4, rmax=0.035)
    if cnt[0] < 8 or math.hypot(c[0][0] - xy[0], c[0][1] - xy[1]) > radius + 0.01:
        return None
    return {"xy": [float(c[0][0]), float(c[0][1])], "n": int(cnt[0])}


def _choose_yaw(frame, xy, cam="both", excl=None, blocked=None):
    """Gripper yaw whose finger paths are farthest from neighbouring objects (closing axis is world y at yaw 0).
    Returns (yaw, clearance in metres)."""
    pts = _obj_points(frame, cam, excl, blocked)
    if len(pts) == 0:
        return 0.0, 1.0
    d = np.hypot(pts[:, 0] - xy[0], pts[:, 1] - xy[1])
    oth = pts[d > 0.033][:, :2]
    if len(oth) == 0:
        return 0.0, 1.0
    best = None
    for k in range(-6, 7):
        a = k * math.pi / 12
        ax = np.array([-math.sin(a), math.cos(a)])
        clear = 1.0
        for sgn in (-1.0, 1.0):
            for r in (0.03, 0.04, 0.05):
                p = np.array(xy) + sgn * r * ax
                clear = min(clear, float(np.min(np.hypot(oth[:, 0] - p[0], oth[:, 1] - p[1]))))
        score = min(clear, 0.03) - 0.002 * abs(k)
        if best is None or score > best[0]:
            best = (score, a, clear)
    return best[1], best[2]


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _move(robot, x, y, z, yaw, grip, tol=0.004, settle=40, max_steps=300):
    """Gradual straight-line motion to an absolute TCP target with TCP feedback."""
    f = robot.now()
    cur = np.array(f.tcp[:3], float)
    cyaw = float(f.tcp[5])
    goal = np.array([x, y, z], float)
    cmd = cur.copy()
    cmd_yaw = cyaw
    n = 0
    while n < max_steps:
        dvec = goal - cmd
        dist = float(np.linalg.norm(dvec))
        if dist > STEP_XY:
            cmd = cmd + dvec * (STEP_XY / dist)
        else:
            cmd = goal.copy()
        dy = _wrap(yaw - cmd_yaw)
        cmd_yaw = cmd_yaw + max(-STEP_YAW, min(STEP_YAW, dy))
        f = robot.step(float(cmd[0]), float(cmd[1]), float(cmd[2]), ROLL, 0.0, float(cmd_yaw), grip)
        n += 1
        if dist <= STEP_XY and abs(_wrap(yaw - cmd_yaw)) < 1e-6:
            break
    for _ in range(settle):
        err = float(np.linalg.norm(np.array(f.tcp[:3], float) - goal))
        if err < tol:
            break
        f = robot.step(float(goal[0]), float(goal[1]), float(goal[2]), ROLL, 0.0, float(yaw), grip)
        n += 1
    return f, n


def _grip(robot, grip, steps=12):
    f = robot.now()
    t = f.tcp
    for _ in range(steps):
        f = robot.step(float(t[0]), float(t[1]), float(t[2]), ROLL, 0.0, float(t[5]), grip)
    return f


def _num_after(txt, key):
    i = txt.find('"' + key + '":')
    if i < 0:
        return None
    j = i + len(key) + 3
    k = j
    while k < len(txt) and txt[k] in " -+.0123456789eE":
        k += 1
    t = txt[j:k].strip()
    if not t:
        return None
    try:
        return float(t)
    except ValueError:
        return None


def _parse_last(last):
    """The prior tool outcome, as a dict (dict passthrough, or the JSON text the harness returns)."""
    if isinstance(last, dict):
        return last
    if not isinstance(last, str):
        return None
    out = {}
    if '"grasped": true' in last:
        out["grasped"] = True
    elif '"grasped": false' in last:
        out["grasped"] = False
    for key in ("x", "y"):
        out[key] = _num_after(last, key)
    return out


FIELDS = ("stage", "target", "button", "blocked", "count", "done", "attempts", "notes")


def perceive_decide(obs, goal, memory, last):
    """VideoRepick state machine.

    First call: parse the repeat count from the goal, locate the button (geometry) and tall static structures,
    find the object grasped in the demo video (TCP/finger proprioception), follow it through the shuffle of
    identical objects with front+wrist RGB-D multi-object tracking. Then issue act_repick (one pick-and-put-down
    per call, retried on a miss) until the count is met, then act_press_button."""
    mem = {k: memory.get(k) for k in FIELDS}
    cur = obs.current
    if mem["stage"] is None:
        frames = list(obs.frames)
        mem["count"] = _parse_count(goal)
        mem["button"] = _locate_button(frames)
        mem["blocked"] = _blocked_cells(frames[0])
        tr = _track_demo(frames, mem["button"], mem["blocked"])
        notes = [tr.get("note", ""), "blocked=%d" % len(mem["blocked"])]
        tgt = tr.get("xy") if tr.get("found") else None
        if tgt is not None and _in_workspace(tgt):
            ref = _refine(cur, tgt, "both", excl=mem["button"], blocked=mem["blocked"])
            if ref is not None and math.hypot(ref["xy"][0] - tgt[0], ref["xy"][1] - tgt[1]) < 0.03:
                tgt = ref["xy"]
            else:
                notes.append("target not confirmed in current frame")
        else:
            dets = _detect_objects(cur, "both", excl=mem["button"], blocked=mem["blocked"])
            if dets:
                ref = tgt if tgt is not None else [0.0, 0.0]
                k = int(np.argmin([math.hypot(d[0] - ref[0], d[1] - ref[1]) for d in dets]))
                tgt = [dets[k][0], dets[k][1]]
            else:
                tgt = [-0.05, 0.0]
            notes.append("no valid demo target; nearest detected object")
        mem["target"] = [float(tgt[0]), float(tgt[1])]
        mem["done"] = 0
        mem["attempts"] = 0
        mem["stage"] = "repick"
        mem["notes"] = "; ".join(n for n in notes if n)
    else:
        res = _parse_last(last)
        if mem["stage"] == "repick" and res is not None and "grasped" in res:
            mem["attempts"] = int(mem["attempts"] or 0) + 1
            if res["grasped"]:
                mem["done"] = int(mem["done"] or 0) + 1
            if res.get("x") is not None and res.get("y") is not None and _in_workspace([res["x"], res["y"]]):
                if math.hypot(res["x"] - mem["target"][0], res["y"] - mem["target"][1]) < 0.05:
                    mem["target"] = [float(res["x"]), float(res["y"])]
        if mem["stage"] == "repick" and (int(mem["done"] or 0) >= int(mem["count"] or 1)
                                         or int(mem["attempts"] or 0) >= int(mem["count"] or 1) + 3):
            mem["stage"] = "press"
            if mem["button"] is None:
                mem["button"] = _detect_button(cur, "front")
    if mem["stage"] == "repick":
        act = {"tool": "act_repick", "args": {"x": mem["target"][0], "y": mem["target"][1],
                                              "button": mem["button"], "blocked": mem["blocked"]}}
    else:
        b = mem["button"] or BUTTON_DEFAULT
        act = {"tool": "act_press_button", "args": {"x": b[0], "y": b[1]}}
    return {"memory": mem, "act": act}


def act_repick(robot, x, y, button=None, blocked=None):
    """Pick the object centred near world (x, y) (metres) and put it back down at the same place.

    Refines the centre with front+wrist RGB-D, picks a yaw whose finger paths avoid neighbours, re-refines from
    LOOK_Z with the wrist camera, grasps at GRASP_Z, lifts to HOVER_Z, lowers and releases. button: optional
    [x, y] footprint and blocked: tall-structure cells, both excluded from object points.
    Returns {"grasped", "x", "y", "yaw", "fingers", ...}."""
    cx, cy = float(x), float(y)
    ex = [float(button[0]), float(button[1])] if button else None
    bl = blocked or None
    f = robot.now()
    ref = _refine(f, [cx, cy], "both", excl=ex, blocked=bl)
    if ref is not None and math.hypot(ref["xy"][0] - cx, ref["xy"][1] - cy) < 0.04:
        cx, cy = ref["xy"]
    yaw, clear = _choose_yaw(f, [cx, cy], "both", excl=ex, blocked=bl)
    f, _ = _move(robot, cx, cy, HOVER_Z, yaw, 1.0)
    f, _ = _move(robot, cx, cy, LOOK_Z, yaw, 1.0)
    ref = _refine(f, [cx, cy], "wrist", excl=ex, blocked=bl)
    wrist_shift = None
    if ref is not None and math.hypot(ref["xy"][0] - cx, ref["xy"][1] - cy) < 0.03:
        wrist_shift = [ref["xy"][0] - cx, ref["xy"][1] - cy]
        cx, cy = ref["xy"]
        yaw2, clear2 = _choose_yaw(f, [cx, cy], "both", excl=ex, blocked=bl)
        if clear2 > clear + 0.005 or abs(_wrap(yaw2 - yaw)) < 1e-6:
            yaw, clear = yaw2, clear2
    f, _ = _move(robot, cx, cy, 0.06, yaw, 1.0)
    f, _ = _move(robot, cx, cy, GRASP_Z, yaw, 1.0, tol=0.003)
    f = _grip(robot, -1.0, 18)
    fw = _fingers(f)
    if fw is not None and fw < 0.004:
        f = _grip(robot, 1.0, 10)
        f, _ = _move(robot, cx, cy, HOVER_Z, yaw, 1.0, tol=0.01, settle=10)
        nxt = _refine(f, [cx, cy], "both", radius=0.05, excl=ex, blocked=bl)
        nx, ny = (nxt["xy"] if nxt is not None else [cx, cy])
        return {"grasped": False, "x": nx, "y": ny, "yaw": yaw, "fingers_closed": fw, "clear": clear,
                "wrist_shift": wrist_shift}
    f, _ = _move(robot, cx, cy, HOVER_Z, yaw, -1.0, tol=0.01, settle=10)
    fw2 = _fingers(f)
    grasped = fw2 is None or fw2 > 0.004
    if not grasped:
        # slipped during the lift: open, look again, and report a miss
        f = _grip(robot, 1.0, 10)
        nxt = _refine(f, [cx, cy], "both", radius=0.06, excl=ex, blocked=bl)
        nx, ny = (nxt["xy"] if nxt is not None else [cx, cy])
        return {"grasped": False, "x": nx, "y": ny, "yaw": yaw, "fingers": fw2, "fingers_closed": fw,
                "clear": clear, "wrist_shift": wrist_shift, "slipped": True}
    f, _ = _move(robot, cx, cy, 0.05, yaw, -1.0, tol=0.01, settle=5)
    f, _ = _move(robot, cx, cy, GRASP_Z + 0.003, yaw, -1.0, tol=0.003, settle=20)
    f = _grip(robot, 1.0, 12)
    f, _ = _move(robot, cx, cy, HOVER_Z, yaw, 1.0, tol=0.01, settle=10)
    nxt = _refine(f, [cx, cy], "both", excl=ex, blocked=bl)
    nx, ny = (nxt["xy"] if nxt is not None else [cx, cy])
    return {"grasped": bool(grasped), "x": nx, "y": ny, "yaw": yaw, "fingers": fw2, "fingers_closed": fw,
            "clear": clear, "wrist_shift": wrist_shift}


def act_press_button(robot, x, y):
    """Close the gripper, move above the button at world (x, y) (front-camera estimate), press down and lift."""
    f = robot.now()
    bx, by = float(x), float(y)
    f, _ = _move(robot, bx, by, HOVER_Z, 0.0, -1.0, tol=0.006)
    f, _ = _move(robot, bx, by, 0.05, 0.0, -1.0, tol=0.006)
    zs = []
    for k in range(60):
        f = robot.step(bx, by, 0.005, ROLL, 0.0, 0.0, -1.0)
        zs.append(float(f.tcp[2]))
        if len(zs) > 8 and abs(zs[-1] - zs[-8]) < 0.0007:
            break
    zmin = min(zs)
    f, _ = _move(robot, bx, by, HOVER_Z, 0.0, -1.0, tol=0.01, settle=5)
    for _ in range(20):
        f = robot.step(bx, by, HOVER_Z, ROLL, 0.0, 0.0, -1.0)
    return {"pressed_to_z": zmin, "x": bx, "y": by}

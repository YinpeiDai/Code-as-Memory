"""VideoRepick (RoboMME-Plus): follow the object picked in the task video through the shell-game shuffle,
then pick it up and put it down N times and press the button.

Objects are identical (same colour/shape), so identity comes only from continuous tracking.  Perception is purely
geometric (RGB-D height above the table, fused front + wrist cameras) so it is insensitive to colour/lighting
variations; static items (button, tall distractors) are masked out."""

CELL = 0.005           # top-down occupancy grid resolution (m)
LIM = 0.36             # grid half-extent (m), x and y in [-LIM, LIM)
ZLO = 0.015            # object points: height band above the table (objects seen so far are ~0.041 m tall)
ZHI = 0.06
TALL_Z = 0.07          # anything taller than this (not the robot) is a static distractor
R_ASSIGN = 0.028       # cell-to-track assignment radius
MIN_CELLS = 5          # cells needed to update a track
SPAWN_SEP = 0.04       # new-track minimum distance to existing tracks
SPAWN_MIN = 14         # smoothed occupancy needed to spawn / initialise a track
HOVER_Z = 0.16
GRASP_Z = 0.022
LIFT_Z = 0.13
STEP_XY = 0.008
STEP_YAW = 0.06
ROLL = math.pi
FINGER_OPEN = 0.037
NUMBERS = {"once": 1, "one": 1, "two": 2, "twice": 2, "three": 3, "thrice": 3, "four": 4, "five": 5, "six": 6}


# ----------------------------------------------------------------------------------------------- geometry

def _cloud(frame, cam):
    """World points (N,3) of valid depth pixels of one camera, or None without depth."""
    d = getattr(frame, cam + "_depth", None)
    K = getattr(frame, cam + "_K", None)
    E = getattr(frame, cam + "_extrinsic", None)
    if d is None or K is None or E is None:
        return None
    d = np.asarray(d)
    if d.ndim == 3:
        d = d[..., 0]
    K = np.asarray(K, float)
    E = np.asarray(E, float)
    H, W = d.shape
    v, u = np.mgrid[0:H, 0:W]
    z = d.astype(float).ravel() / 1000.0
    ok = z > 0
    u = u.ravel()[ok]
    v = v.ravel()[ok]
    z = z[ok]
    pc = np.stack([(u - K[0][2]) * z / K[0][0], (v - K[1][2]) * z / K[1][1], z], -1)
    return (pc - E[:, 3]) @ E[:, :3]


def _grid_idx(xy):
    r = np.floor((xy[:, 0] + LIM) / CELL).astype(int)
    c = np.floor((xy[:, 1] + LIM) / CELL).astype(int)
    n = int(round(2 * LIM / CELL))
    k = (r >= 0) & (r < n) & (c >= 0) & (c < n)
    return r, c, k, n


def _occupancy(frame, cams=("front", "wrist"), zlo=ZLO, zhi=ZHI, excl=None):
    """Union top-down occupancy grid (bool n x n) of object-height points from the given cameras."""
    n = int(round(2 * LIM / CELL))
    occ = np.zeros((n, n), bool)
    for cam in cams:
        P = _cloud(frame, cam)
        if P is None:
            continue
        m = (P[:, 2] > zlo) & (P[:, 2] < zhi)
        P = P[m]
        if len(P) == 0:
            continue
        r, c, k, _ = _grid_idx(P[:, :2])
        occ[r[k], c[k]] = True
    if excl is not None:
        occ = occ & ~excl
    return occ


def _cell_xy(occ):
    r, c = np.nonzero(occ)
    return np.stack([(r + 0.5) * CELL - LIM, (c + 0.5) * CELL - LIM], -1)


def _box_sum(a, k):
    """Sum over a (2k+1)^2 window (zero padded)."""
    p = np.pad(a.astype(float), k)
    cs = p.cumsum(0).cumsum(1)
    cs = np.pad(cs, ((1, 0), (1, 0)))
    n0, n1 = a.shape
    w = 2 * k + 1
    return cs[w:w + n0, w:w + n1] - cs[0:n0, w:w + n1] - cs[w:w + n0, 0:n1] + cs[0:n0, 0:n1]


def _dilate(a, k):
    return _box_sum(a, k) > 0


def _peaks(occ, min_val=SPAWN_MIN, sep=SPAWN_SEP, avoid=None):
    """Object-sized blobs of an occupancy grid: greedy non-maximum suppression on a 3.5 cm box filter."""
    s = _box_sum(occ, 3)
    r, c = np.nonzero(s >= min_val)
    if len(r) == 0:
        return []
    vals = s[r, c]
    order = np.argsort(-vals, kind="stable")
    xy = np.stack([(r + 0.5) * CELL - LIM, (c + 0.5) * CELL - LIM], -1)
    out = [] if avoid is None else [list(a) for a in avoid]
    base = len(out)
    for i in order:
        p = xy[i]
        if all(math.hypot(p[0] - q[0], p[1] - q[1]) >= sep for q in out):
            out.append([float(p[0]), float(p[1])])
    return out[base:]


def _refine(cells, tracks, iters=3, radius=R_ASSIGN, min_cells=MIN_CELLS):
    """Nearest-centre assignment of occupied cells to track predictions; returns (new centres, counts)."""
    T = np.asarray(tracks, float).reshape(-1, 2)
    cnt = np.zeros(len(T), int)
    if len(T) == 0 or len(cells) == 0:
        return T, cnt
    C = T.copy()
    for _ in range(iters):
        d = np.hypot(cells[:, None, 0] - C[None, :, 0], cells[:, None, 1] - C[None, :, 1])
        a = np.argmin(d, 1)
        dm = d[np.arange(len(cells)), a]
        newC = C.copy()
        for k in range(len(C)):
            s = cells[(a == k) & (dm < radius)]
            cnt[k] = len(s)
            if len(s) >= min_cells:
                newC[k] = s.mean(0)
        C = newC
    return C, cnt


# ----------------------------------------------------------------------------------------------- video

def _fingers(frame):
    f = getattr(frame, "fingers", None)
    if f is None:
        return None
    return float(np.mean(np.asarray(f, float)))


def _tcp(frame):
    t = getattr(frame, "tcp", None)
    if t is None:
        return None
    return np.asarray(t, float)


def _static_mask(frames):
    """Cells of static non-object structure: tall distractors (seen while the robot is high) and the button area."""
    n = int(round(2 * LIM / CELL))
    tall = np.zeros((n, n), bool)
    zs = []
    for f in frames[:3]:
        t = _tcp(f)
        for cam in ("front", "wrist"):
            P = _cloud(f, cam)
            if P is None:
                continue
            m = (P[:, 2] > TALL_Z) & (P[:, 2] < 0.40)
            if t is not None:
                near = np.hypot(P[:, 0] - t[0], P[:, 1] - t[1]) < 0.16
                m = m & ~(near & (P[:, 2] > t[2] - 0.15))
                m = m & (P[:, 2] < t[2] - 0.08)
            P = P[m]
            if len(P) == 0:
                continue
            r, c, k, _ = _grid_idx(P[:, :2])
            tall[r[k], c[k]] = True
            zs.append(P[k][:, 2])
    # drop isolated noise
    tall = tall & (_box_sum(tall, 1) >= 3)
    top = 0.0
    if tall.any() and zs:
        z = np.concatenate(zs)
        if len(z) >= 20:
            top = float(np.percentile(z, 98))
    pts = _cell_xy(tall)
    if len(pts) > 40:
        pts = pts[:: int(math.ceil(len(pts) / 40.0))]
    return _dilate(tall, 2), top, [[float(p[0]), float(p[1])] for p in pts]


def _find_button(frame, excl=None, prior=(-0.2, 0.0)):
    """Button cap centre: a flat plateau ~0.015-0.02 m high (base) with a cap at ~0.03-0.036 m, no point above
    0.038 m. Returns [x, y] or None."""
    pts = []
    for cam in ("front", "wrist"):
        P = _cloud(frame, cam)
        if P is not None:
            pts.append(P[(P[:, 2] > 0.004) & (P[:, 2] < 0.1)])
    if not pts:
        return None
    P = np.concatenate(pts, 0)
    base = P[(P[:, 2] > 0.012) & (P[:, 2] < 0.022)]
    if len(base) < 20:
        return None
    occ = np.zeros((int(round(2 * LIM / CELL)),) * 2, bool)
    r, c, k, _ = _grid_idx(base[:, :2])
    occ[r[k], c[k]] = True
    s = _box_sum(occ, 5)            # 5.5 cm window; a button base fills it
    best = None
    rr, cc = np.nonzero(s >= 40)
    for i in range(len(rr)):
        x = (rr[i] + 0.5) * CELL - LIM
        y = (cc[i] + 0.5) * CELL - LIM
        score = s[rr[i], cc[i]] - 200.0 * math.hypot(x - prior[0], y - prior[1])
        if best is None or score > best[0]:
            best = (score, x, y)
    if best is None:
        return None
    bx, by = best[1], best[2]
    d = np.hypot(P[:, 0] - bx, P[:, 1] - by)
    cap = P[(d < 0.045) & (P[:, 2] > 0.027) & (P[:, 2] < 0.037)]
    if len(cap) >= 8:
        c = cap[:, :2].mean(0)
        d2 = np.hypot(cap[:, 0] - c[0], cap[:, 1] - c[1])
        cap = cap[d2 < 0.025]
        if len(cap) >= 8:
            c = cap[:, :2].mean(0)
            return [float(c[0]), float(c[1])]
    b = base[np.hypot(base[:, 0] - bx, base[:, 1] - by) < 0.045]
    c = b[:, :2].mean(0)
    return [float(c[0]), float(c[1])]


def _button_mask(button):
    n = int(round(2 * LIM / CELL))
    m = np.zeros((n, n), bool)
    if button is None:
        return m
    xs = (np.arange(n) + 0.5) * CELL - LIM
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    return (np.abs(X - button[0]) < 0.042) & (np.abs(Y - button[1]) < 0.042)


def _video_events(demo):
    """Indices (grasp, release, init) of the demonstrated pick in the video from proprioception."""
    g = None
    for i, f in enumerate(demo):
        fw, t = _fingers(f), _tcp(f)
        if fw is None or t is None:
            return None
        if fw < FINGER_OPEN and t[2] < 0.1:
            g = i
            break
    if g is None:
        return None
    r = None
    for i in range(g + 1, len(demo)):
        if _fingers(demo[i]) > FINGER_OPEN:
            r = i
            break
    if r is None:
        return None
    # start tracking as soon as the opened gripper has risen ~5 cm above the release height (objects may start
    # moving while the arm is still returning home; the tracker copes with the moving hand occluding views)
    init = None
    zr = float(_tcp(demo[r])[2])
    for i in range(r + 1, len(demo)):
        if float(_tcp(demo[i])[2]) > zr + 0.05:
            init = i
            break
    if init is None:
        init = min(len(demo) - 1, r + 20)
    return g, r, init


def _track(frames, start, tracks, excl, target, log):
    """Follow all object tracks through frames[start:]; returns final tracks (list of [x, y]) and target index."""
    T = np.asarray(tracks, float).reshape(-1, 2)
    V = np.zeros_like(T)
    miss = np.zeros(len(T), int)
    last_step = None
    for i in range(start, len(frames)):
        f = frames[i]
        st = getattr(f, "step", None)
        gap = 1
        if isinstance(st, (int, float)) and last_step is not None:
            gap = max(1, int(st) - int(last_step))
        last_step = st
        occ = _occupancy(f, excl=excl)
        cells = _cell_xy(occ)
        pred = T + V * gap
        C, cnt = _refine(cells, pred, iters=3 if gap < 3 else 5, radius=min(0.045, R_ASSIGN + 0.003 * (gap - 1)))
        upd = cnt >= MIN_CELLS
        newV = np.where(upd[:, None], 0.5 * V + 0.5 * (C - T) / gap, V * 0.7)
        T = np.where(upd[:, None], C, pred)
        V = newV
        miss = np.where(upd, 0, miss + 1)
        if target is not None and not upd[target]:
            log["target_missing_frames"] = log.get("target_missing_frames", 0) + 1
        # spawn tracks for unexplained object-sized blobs (objects that were hidden at initialisation)
        if len(cells):
            d = np.hypot(cells[:, None, 0] - T[None, :, 0], cells[:, None, 1] - T[None, :, 1]).min(1) if len(T) else np.full(len(cells), 9.0)
            free = cells[d > SPAWN_SEP - 0.005]
            if len(free) >= SPAWN_MIN:
                occf = np.zeros_like(occ)
                r = np.floor((free[:, 0] + LIM) / CELL).astype(int)
                c = np.floor((free[:, 1] + LIM) / CELL).astype(int)
                occf[r, c] = True
                for p in _peaks(occf, avoid=T.tolist()):
                    T = np.concatenate([T, [p]], 0)
                    V = np.concatenate([V, [[0.0, 0.0]]], 0)
                    miss = np.concatenate([miss, [0]])
                    log["spawned"] = log.get("spawned", 0) + 1
    return T, target


def _track_video(frames):
    """Find the object picked in the video and follow it to the end of the observed frames.

    Returns dict(target=[x, y] or None, others=[[x, y], ...], button=[x, y] or None, note=str)."""
    demo = [f for f in frames if getattr(f, "phase", "") == "demo"]
    log = {}
    if len(demo) < 5:
        return {"target": None, "others": [], "button": _find_button(frames[-1]), "note": "no video frames"}
    static, tall_top, tall_xy = _static_mask(demo)
    log["tall_top"] = round(tall_top, 3)
    ev = _video_events(demo)
    if ev is None:
        g, r, init = None, None, 0
        log["events"] = "none"
    else:
        g, r, init = ev
    # button from the first video frame (arm parked high, least occlusion; 3-4 mm vs expert press points)
    button = _find_button(demo[0], excl=static) or _find_button(demo[-1], excl=static)
    excl = static | _button_mask(button)
    occ = _occupancy(demo[init], excl=excl)
    tracks = _peaks(occ)
    tracks = [list(p) for p in _refine(_cell_xy(occ), tracks)[0]] if tracks else []
    target = None
    if r is not None and tracks:
        rel = _tcp(demo[r])[:2]
        d = [math.hypot(p[0] - rel[0], p[1] - rel[1]) for p in tracks]
        k = int(np.argmin(d))
        log["release_offset"] = round(float(d[k]), 4)
        if d[k] < 0.06:
            target = k
    if target is None and tracks:
        # fallback: object nearest the lowest TCP position of the video's first part
        best = None
        for f in demo[: max(1, len(demo) // 3)]:
            t = _tcp(f)
            if t is not None and (best is None or t[2] < best[2]):
                best = t
        if best is not None:
            d = [math.hypot(p[0] - best[0], p[1] - best[1]) for p in tracks]
            target = int(np.argmin(d))
            log["fallback"] = "lowest-tcp"
        else:
            target = 0
            log["fallback"] = "first"
    if target is None:
        return {"target": None, "others": [], "button": button, "note": "no objects"}
    log["n_init"] = len(tracks)
    # follow through the rest of the video and any execution frames already observed
    allf = list(frames)
    start = allf.index(demo[init]) + 1 if demo[init] in allf else 0
    T, target = _track(allf, start, tracks, excl, target, log)
    tgt = [float(T[target][0]), float(T[target][1])]
    others = [[float(p[0]), float(p[1])] for j, p in enumerate(T) if j != target]
    note = ";".join(k + "=" + str(v) for k, v in log.items())
    return {"target": tgt, "others": others, "button": button, "note": note, "tall_top": tall_top,
            "tall_xy": tall_xy}


# ----------------------------------------------------------------------------------------------- goal parsing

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


# ----------------------------------------------------------------------------------------------- motion

def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _move(robot, x, y, z, yaw, grip, tol=0.004, settle=40, max_steps=300, step=STEP_XY):
    """Gradual straight-line motion to an absolute TCP target with TCP feedback."""
    f = robot.now()
    cur = np.array(f.tcp[:3], float)
    cmd = cur.copy()
    cmd_yaw = float(f.tcp[5])
    goal = np.array([x, y, z], float)
    n = 0
    while n < max_steps:
        dvec = goal - cmd
        dist = float(np.linalg.norm(dvec))
        if dist > step:
            cmd = cmd + dvec * (step / dist)
        else:
            cmd = goal.copy()
        dy = _wrap(yaw - cmd_yaw)
        cmd_yaw = cmd_yaw + max(-STEP_YAW, min(STEP_YAW, dy))
        f = robot.step(float(cmd[0]), float(cmd[1]), float(cmd[2]), ROLL, 0.0, float(cmd_yaw), grip)
        n += 1
        if dist <= step and abs(_wrap(yaw - cmd_yaw)) < 1e-6:
            break
    for _ in range(settle):
        err = float(np.linalg.norm(np.array(f.tcp[:3], float) - goal))
        if err < tol:
            break
        f = robot.step(float(goal[0]), float(goal[1]), float(goal[2]), ROLL, 0.0, float(yaw), grip)
        n += 1
    return f, n


def _seg_dist(p, a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    p = np.asarray(p, float).reshape(-1, 2)
    ab = b - a
    L = float(ab @ ab)
    s = np.clip(((p - a) @ ab) / L, 0.0, 1.0) if L > 1e-12 else np.zeros(len(p))
    q = a + s[:, None] * ab
    return np.hypot(p[:, 0] - q[:, 0], p[:, 1] - q[:, 1])


def _transit(robot, x, y, z, yaw, grip, travel_z, tall_xy=None):
    """Move to (x, y, z). If the straight xy path passes within 0.12 m of a tall distractor, travel above it
    (vertical up to travel_z, level, then down)."""
    f = robot.now()
    t = f.tcp
    near = False
    if tall_xy:
        near = float(np.min(_seg_dist(tall_xy, [float(t[0]), float(t[1])], [x, y]))) < 0.12
    if near and travel_z > HOVER_Z + 0.01 and math.hypot(float(t[0]) - x, float(t[1]) - y) > 0.03:
        if float(t[2]) < travel_z - 0.01:
            f, _ = _move(robot, float(t[0]), float(t[1]), travel_z, float(t[5]), grip, tol=0.01, settle=10)
        f, _ = _move(robot, x, y, max(travel_z, min(float(f.tcp[2]), 0.45)), yaw, grip, tol=0.01, settle=10)
    return _move(robot, x, y, z, yaw, grip, tol=0.006)


def _object_top(frame, xy):
    """95th-percentile height of wrist points within 1.8 cm of xy (object top), or None."""
    P = _cloud(frame, "wrist")
    if P is None:
        return None
    d = np.hypot(P[:, 0] - xy[0], P[:, 1] - xy[1])
    z = P[(d < 0.018) & (P[:, 2] > 0.008) & (P[:, 2] < 0.12), 2]
    if len(z) < 10:
        return None
    return float(np.percentile(z, 95))


def _grip(robot, grip, steps=12):
    f = robot.now()
    t = f.tcp
    for _ in range(steps):
        f = robot.step(float(t[0]), float(t[1]), float(t[2]), ROLL, 0.0, float(t[5]), grip)
    return f


def _hold(robot, n=10, vtol=0.0006):
    """Hold the current command until the TCP is still (camera pose and image are then consistent)."""
    f = robot.now()
    t = np.array(f.tcp, float)
    for k in range(n):
        f = robot.step(float(t[0]), float(t[1]), float(t[2]), ROLL, 0.0, float(t[5]), float(_grip_cmd(f)))
        t2 = np.array(f.tcp, float)
        if k >= 2 and np.linalg.norm(t2[:3] - t[:3]) < vtol:
            break
        t = t2
    return f


def _grip_cmd(frame):
    fw = _fingers(frame)
    return 1.0 if fw is None or fw > 0.03 else -1.0


def _wrist_locate_still(robot, xy, others, max_shift=0.04):
    """Wrist refinement after the arm has stopped; median of three consecutive still frames."""
    f = _hold(robot)
    res = []
    last = None
    for k in range(3):
        if k > 0:
            t = f.tcp
            f = robot.step(float(t[0]), float(t[1]), float(t[2]), ROLL, 0.0, float(t[5]), float(_grip_cmd(f)))
        last = _wrist_locate(f, xy, others, max_shift)
        if last[0] is not None:
            res.append(last[0])
    if not res:
        return None, last[1], last[2], f
    m = np.median(np.asarray(res, float), 0)
    return [float(m[0]), float(m[1])], last[1], last[2], f


def _wrist_locate(frame, xy, others, max_shift=0.04):
    """Refine the target centre from the wrist camera, sharing cells with neighbouring objects.
    Returns (xy, n_cells, neighbour_cells) ; xy is None if the target is not seen."""
    occ = _occupancy(frame, cams=("wrist",))
    cells = _cell_xy(occ)
    near = [list(p) for p in (others or []) if math.hypot(p[0] - xy[0], p[1] - xy[1]) < 0.15]
    if len(cells):
        # also seed any unexplained blob near the target so it cannot pull the target centre
        d = np.hypot(cells[:, 0] - xy[0], cells[:, 1] - xy[1])
        local = cells[d < 0.15]
        occl = np.zeros_like(occ)
        if len(local):
            r = np.floor((local[:, 0] + LIM) / CELL).astype(int)
            c = np.floor((local[:, 1] + LIM) / CELL).astype(int)
            occl[r, c] = True
            for p in _peaks(occl, avoid=[list(xy)] + near):
                near.append(p)
    seeds = [list(xy)] + near
    C, cnt = _refine(cells, seeds, iters=4)
    if cnt[0] < MIN_CELLS or math.hypot(C[0][0] - xy[0], C[0][1] - xy[1]) > max_shift:
        return None, int(cnt[0]), cells
    tc = C[0]
    if len(cells):
        d = np.hypot(cells[:, None, 0] - C[None, :, 0], cells[:, None, 1] - C[None, :, 1])
        a = np.argmin(d, 1)
        other_cells = cells[(a != 0) | (d[:, 0] > 0.03)]
    else:
        other_cells = cells
    return [float(tc[0]), float(tc[1])], int(cnt[0]), other_cells


def _choose_yaw(c, other_cells, current):
    """Gripper yaw whose finger pads (along the closing axis (sin y, -cos y)) keep the most clearance from
    neighbouring objects; ties broken toward the current yaw."""
    if other_cells is None or len(other_cells) == 0:
        return 0.0, 1.0
    oc = other_cells[np.hypot(other_cells[:, 0] - c[0], other_cells[:, 1] - c[1]) < 0.09]
    if len(oc) == 0:
        return 0.0, 1.0
    best = None
    for k in range(-6, 6):
        yaw = k * math.pi / 12
        ax = np.array([math.sin(yaw), -math.cos(yaw)])
        pe = np.array([math.cos(yaw), math.sin(yaw)])
        clear = 9.0
        for s in (-1.0, 1.0):
            for w in (-0.01, 0.0, 0.01):
                for r in (0.03, 0.045):
                    p = np.array(c) + s * r * ax + w * pe
                    clear = min(clear, float(np.min(np.hypot(oc[:, 0] - p[0], oc[:, 1] - p[1]))))
        score = min(clear, 0.03) - 0.002 * abs(_wrap(yaw - current))
        if best is None or score > best[0]:
            best = (score, yaw, clear)
    return best[1], best[2]


# ----------------------------------------------------------------------------------------------- policy

def _parse_last(last):
    if isinstance(last, dict):
        return last
    if not isinstance(last, str):
        return None
    out = {}
    for key in ("grasped", "held"):
        if '"' + key + '": true' in last:
            out[key] = True
        elif '"' + key + '": false' in last:
            out[key] = False
    for key in ("x", "y"):
        i = last.find('"' + key + '":')
        if i >= 0:
            j = i + len(key) + 3
            k = j
            while k < len(last) and last[k] in " -+.0123456789eE":
                k += 1
            try:
                out[key] = float(last[j:k].strip())
            except ValueError:
                out[key] = None
    return out


def perceive_decide(obs, goal, memory, last):
    """VideoRepick state machine.

    First call: parse the repeat count, find the object grasped in the task video (TCP/finger proprioception),
    follow every object through the shuffle with fused front+wrist RGB-D height tracking, and locate the button.
    Then call act_repick (one pick-and-put-down per call, retried after a miss) until the count is met, then
    act_press_button."""
    mem = dict(memory)
    for k in ("stage", "target", "others", "button", "count", "done", "attempts", "travel_z", "tall", "notes"):
        mem.setdefault(k, None)
    if mem["stage"] is None:
        mem["count"] = _parse_count(goal)
        tr = _track_video(list(obs.frames))
        tgt = tr.get("target")
        notes = [tr.get("note", "")]
        if tgt is None:
            occ = _occupancy(obs.current, excl=_button_mask(tr.get("button")))
            pk = _peaks(occ)
            tgt = pk[0] if pk else [0.0, 0.1]
            notes.append("no tracked target; guessed")
            tr["others"] = pk[1:]
        mem["target"] = [float(tgt[0]), float(tgt[1])]
        mem["others"] = [[float(p[0]), float(p[1])] for p in tr.get("others", [])]
        mem["button"] = tr.get("button") or _find_button(obs.current)
        tt = float(tr.get("tall_top") or 0.0)
        mem["travel_z"] = min(0.42, tt + 0.08) if tt > 0.1 else HOVER_Z
        mem["tall"] = tr.get("tall_xy") or []
        mem["done"] = 0
        mem["attempts"] = 0
        mem["stage"] = "repick"
        mem["notes"] = "; ".join(n for n in notes if n)
    else:
        res = _parse_last(last)
        if mem["stage"] == "repick" and res is not None and "held" in res:
            mem["attempts"] = int(mem["attempts"] or 0) + 1
            if res["held"]:
                mem["done"] = int(mem["done"] or 0) + 1
            if res.get("x") is not None and res.get("y") is not None:
                if math.hypot(res["x"] - mem["target"][0], res["y"] - mem["target"][1]) < 0.05:
                    mem["target"] = [float(res["x"]), float(res["y"])]
        if mem["stage"] == "repick" and (int(mem["done"] or 0) >= int(mem["count"] or 1)
                                         or int(mem["attempts"] or 0) >= int(mem["count"] or 1) + 3):
            mem["stage"] = "press"
    if mem["stage"] == "repick":
        act = {"tool": "act_repick", "args": {"x": mem["target"][0], "y": mem["target"][1],
                                              "others": mem["others"] or [],
                                              "travel_z": float(mem["travel_z"] or HOVER_Z),
                                              "tall_xy": mem["tall"] or []}}
    else:
        b = mem["button"] or [-0.2, 0.0]
        act = {"tool": "act_press_button", "args": {"x": b[0], "y": b[1],
                                                    "travel_z": float(mem["travel_z"] or HOVER_Z),
                                              "tall_xy": mem["tall"] or []}}
    return {"memory": mem, "act": act}


def act_repick(robot, x, y, others=None, travel_z=0.16, tall_xy=None):
    """Pick up the object centred near world (x, y) (metres) and put it back down in place.

    others: [[x, y], ...] other object centres (neighbours are kept out of the finger paths). Refines the target
    with the wrist RGB-D from above, picks a collision-free gripper yaw, grasps, lifts, lowers, releases and
    re-measures the object. travel_z / tall_xy: transit height and footprint cells of tall distractors.
    Returns {"grasped", "held", "x", "y", "yaw", "fingers_closed", "fingers_lifted", "top", "grasp_z"}."""
    cx, cy = float(x), float(y)
    others = others or []
    f, _ = _transit(robot, cx, cy, HOVER_Z, 0.0, 1.0, float(travel_z), tall_xy)
    info = {}
    loc, n, oc, f = _wrist_locate_still(robot, [cx, cy], others)
    info["seen_hover"] = n
    if loc is not None:
        cx, cy = loc
    yaw, clear = _choose_yaw([cx, cy], oc, float(f.tcp[5]))
    info["clearance"] = round(clear, 4)
    f, _ = _move(robot, cx, cy, 0.09, yaw, 1.0, tol=0.004)
    loc, n, oc, f = _wrist_locate_still(robot, [cx, cy], others, max_shift=0.02)
    info["seen_low"] = n
    if loc is not None:
        cx, cy = loc
    top = _object_top(f, [cx, cy])
    gz = GRASP_Z if top is None else min(0.025, max(0.012, top - 0.019))
    info["top"] = top
    info["grasp_z"] = gz
    f, _ = _move(robot, cx, cy, 0.05, yaw, 1.0, tol=0.004)
    f, _ = _move(robot, cx, cy, gz, yaw, 1.0, tol=0.003, step=0.005)
    f = _grip(robot, -1.0, 15)
    fw = _fingers(f)
    grasped = fw is None or fw > 0.002
    f, _ = _move(robot, cx, cy, LIFT_Z, yaw, -1.0, tol=0.006, settle=25, step=0.006)
    fw2 = _fingers(f)
    held = grasped and (fw2 is None or fw2 > 0.002)
    if held:
        f, _ = _move(robot, cx, cy, 0.06, yaw, -1.0, tol=0.006, settle=10)
        f, _ = _move(robot, cx, cy, gz + 0.002, yaw, -1.0, tol=0.004, settle=20, step=0.004)
    f = _grip(robot, 1.0, 12)
    f, _ = _move(robot, cx, cy, HOVER_Z, yaw, 1.0, tol=0.01, settle=10)
    loc, n, _, f = _wrist_locate_still(robot, [cx, cy], others, max_shift=0.05)
    if loc is not None:
        cx, cy = loc
    out = {"grasped": bool(grasped), "held": bool(held), "x": cx, "y": cy, "yaw": yaw,
           "fingers_closed": fw, "fingers_lifted": fw2, "seen_after": n}
    out.update(info)
    return out


def act_press_button(robot, x, y, travel_z=0.16, tall_xy=None):
    """Close the gripper, move above the button near world (x, y) (travelling above tall distractors at
    travel_z), centre on its cap with the wrist camera, press down and lift."""
    bx, by = float(x), float(y)
    f, _ = _transit(robot, bx, by, 0.15, 0.0, -1.0, float(travel_z), tall_xy)
    f = _hold(robot)
    P = _cloud(f, "wrist")
    refined = False
    if P is not None:
        d = np.hypot(P[:, 0] - bx, P[:, 1] - by)
        cap = P[(d < 0.05) & (P[:, 2] > 0.027) & (P[:, 2] < 0.037)]
        if len(cap) >= 10:
            c = cap[:, :2].mean(0)
            cap = cap[np.hypot(cap[:, 0] - c[0], cap[:, 1] - c[1]) < 0.025]
            if len(cap) >= 10:
                c = cap[:, :2].mean(0)
                bx, by = float(c[0]), float(c[1])
                refined = True
    f, _ = _move(robot, bx, by, 0.06, 0.0, -1.0, tol=0.005)
    zs = []
    for k in range(80):
        f = robot.step(bx, by, 0.005, ROLL, 0.0, 0.0, -1.0)
        zs.append(float(f.tcp[2]))
        if len(zs) > 10 and abs(zs[-1] - zs[-8]) < 0.0007:
            break
    zmin = min(zs)
    f, _ = _move(robot, bx, by, 0.15, 0.0, -1.0, tol=0.01, settle=5)
    return {"pressed_to_z": zmin, "x": bx, "y": by, "refined": refined}

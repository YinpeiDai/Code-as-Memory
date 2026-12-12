"""VideoUnmask (RoboMME-Plus) policy.

Memory idea: the instruction video shows coloured cubes that are then covered by
identical white containers.  While the video frames are available (first
decision only) we locate every red/green/blue cube in world XY from BOTH
cameras (RGB + depth + calibration; the front view may be blocked by occluder
pillars), cluster detections over time, and map each cube to the container top
that later covers it (segmented from the first execution frame, where the wrist
camera looks down from ~0.5 m).  The goal text is parsed into ordered clauses
("the one hiding the X cube" = one container, "all containers hiding X cubes" =
every container of that colour).  Each container is then picked in that order;
all but the last are put back down."""

COLORS = ("red", "green", "blue")
HUE_RANGES = {"red": ((335.0, 360.0), (0.0, 18.0)),
              "green": ((90.0, 150.0),),
              "blue": ((210.0, 265.0),)}
MIN_SAT = 0.45
MIN_VAL = 0.15
TCP_OFFSET = (-0.006, -0.001)   # measured expert TCP minus container-top centre (all 13 demo grasps)
GRASP_DEPTH = 0.011           # expert closes ~0.011 m below the 0.073 m container top
SAFE_Z = 0.20                 # expert transfer height
DEFAULT_TOP = 0.073
ROLL, PITCH = math.pi, 0.0
MISS_WIDTH = 0.008            # mean finger width below this after closing = empty grasp
X_MIN, X_MAX = -0.33, 0.15    # occluder pillars stand at x ~ 0.18-0.22; stay clear
Y_LIM = 0.33
CONT_SIDE_LO, CONT_SIDE_HI = 0.031, 0.049   # container top is 0.04 x 0.04 m


# ----------------------------------------------------------------- goal parsing
def _words(goal):
    text = str(goal).lower()
    out = []
    cur = ""
    for ch in text:
        if "a" <= ch <= "z":
            cur += ch
        else:
            if cur:
                out.append(cur)
            cur = ""
    if cur:
        out.append(cur)
    return out


def _goal_clauses(goal):
    """Ordered [(colour, take_all)] from the instruction text."""
    w = _words(goal)
    clauses = []
    prev = -1
    for i, word in enumerate(w):
        if word not in COLORS:
            continue
        seg = w[prev + 1:i]
        nxt = w[i + 1] if i + 1 < len(w) else ""
        take_all = any(s in ("all", "every", "each") for s in seg) or nxt == "cubes"
        clauses.append([word, bool(take_all)])
        prev = i
    return clauses


# ----------------------------------------------------------------- geometry
def _cam(frame, name):
    rgb = getattr(frame, name + "_rgb", None)
    dep = getattr(frame, name + "_depth", None)
    K = getattr(frame, name + "_K", None)
    E = getattr(frame, name + "_extrinsic", None)
    if rgb is None or dep is None or K is None or E is None:
        return None
    return rgb, dep, np.asarray(K, dtype=float), np.asarray(E, dtype=float)


def _pix_world(dep, K, E, vs, us):
    """World XYZ of selected pixels (rows vs, cols us); returns pts, valid."""
    d = dep[vs, us].astype(float) / 1000.0
    x = (us + 0.5 - K[0, 2]) * d / K[0, 0]
    y = (vs + 0.5 - K[1, 2]) * d / K[1, 1]
    pc = np.stack([x, y, d], -1)
    w = (pc - E[:, 3]) @ E[:, :3]
    return w, d > 0


def _cloud(cam):
    rgb, dep, K, E = cam
    H, W = dep.shape
    v, u = np.mgrid[0:H, 0:W]
    w, ok = _pix_world(dep, K, E, v.reshape(-1), u.reshape(-1))
    return w[ok]


def _hue_sat_val(rgb):
    x = rgb.astype(float) / 255.0
    mx = x.max(-1)
    mn = x.min(-1)
    d = mx - mn
    s = np.where(mx > 0, d / np.maximum(mx, 1e-6), 0.0)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    dd = np.maximum(d, 1e-6)
    h = np.where(mx == b, (r - g) / dd + 4.0, 0.0)
    h = np.where(mx == g, (b - r) / dd + 2.0, h)
    h = np.where(mx == r, ((g - b) / dd) % 6.0, h)
    h = np.where(d < 1e-6, 0.0, h) * 60.0
    return h, s, mx


def _color_mask(hsv, color):
    h, s, v = hsv
    hm = np.zeros(h.shape, dtype=bool)
    for lo, hi in HUE_RANGES[color]:
        hm = hm | ((h >= lo) & (h <= hi))
    return hm & (s > MIN_SAT) & (v > MIN_VAL)


def _greedy_clusters(p, radius=0.025, min_pts=4):
    """Split world points into blobs; returns [(x, y, npts)]."""
    out = []
    rem = p
    guard = 0
    while len(rem) >= min_pts and guard < 20:
        guard += 1
        c = np.median(rem[:, :2], 0)
        for _ in range(3):
            sel = np.hypot(rem[:, 0] - c[0], rem[:, 1] - c[1]) < radius
            if sel.sum() == 0:
                break
            c = rem[sel, :2].mean(0)
        sel = np.hypot(rem[:, 0] - c[0], rem[:, 1] - c[1]) < radius + 0.005
        if sel.sum() >= min_pts:
            out.append((float(c[0]), float(c[1]), int(sel.sum())))
        if sel.sum() == 0:
            break
        rem = rem[~sel]
    return out


def _frame_cube_detections(frame, colors):
    """[(colour, x, y, npts, cam)] for cubes visible in one frame (both cameras)."""
    dets = []
    for cname in ("front", "wrist"):
        cam = _cam(frame, cname)
        if cam is None:
            continue
        rgb, dep, K, E = cam
        hsv = _hue_sat_val(rgb)
        for col in colors:
            m = _color_mask(hsv, col)
            if int(m.sum()) < 4:
                continue
            vs, us = np.nonzero(m)
            w, ok = _pix_world(dep, K, E, vs, us)
            w = w[ok]
            w = w[(w[:, 2] > 0.003) & (w[:, 2] < 0.06)
                  & (np.abs(w[:, 0]) < 0.45) & (np.abs(w[:, 1]) < 0.45)]
            for (x, y, n) in _greedy_clusters(w):
                dets.append((col, x, y, n, cname))
    return dets


def _cube_tracks(frames, colors):
    """Cluster cube detections over the video into persistent cubes."""
    tracks = []
    for fi, f in enumerate(frames):
        for (col, x, y, n, cname) in _frame_cube_detections(f, colors):
            best, bd = None, 0.03
            for tr in tracks:
                if tr["color"] != col:
                    continue
                dd = math.hypot(tr["x"] - x, tr["y"] - y)
                if dd < bd:
                    best, bd = tr, dd
            if best is None:
                tracks.append({"color": col, "x": x, "y": y, "w": float(n),
                               "frames": [fi], "first": fi})
            else:
                wt = best["w"] + n
                best["x"] = (best["x"] * best["w"] + x * n) / wt
                best["y"] = (best["y"] * best["w"] + y * n) / wt
                best["w"] = wt
                if best["frames"][-1] != fi:
                    best["frames"].append(fi)
    return [t for t in tracks if len(t["frames"]) >= 3]


def _rect_fit(xy):
    """Minimum-area rectangle: (angle in [0, pi/2), centre xy, side lengths)."""
    mean = xy.mean(0)
    q = xy - mean
    best = None
    for k in range(0, 90):
        a = math.radians(k)
        c, s = math.cos(a), math.sin(a)
        Rm = np.array([[c, -s], [s, c]])
        r = q @ Rm
        lo, hi = r.min(0), r.max(0)
        area = (hi[0] - lo[0]) * (hi[1] - lo[1])
        if best is None or area < best[0]:
            best = (area, a, ((lo + hi) / 2.0) @ Rm.T + mean, hi - lo)
    a0 = best[1]
    for k in range(-10, 11):
        a = a0 + math.radians(k * 0.1)
        c, s = math.cos(a), math.sin(a)
        Rm = np.array([[c, -s], [s, c]])
        r = q @ Rm
        lo, hi = r.min(0), r.max(0)
        area = (hi[0] - lo[0]) * (hi[1] - lo[1])
        if area < best[0]:
            best = (area, a, ((lo + hi) / 2.0) @ Rm.T + mean, hi - lo)
    return best[1], best[2], best[3]


def _wrap_quarter(a):
    """Map an angle to [-pi/4, pi/4) (square container symmetry)."""
    return (a + math.pi / 4) % (math.pi / 2) - math.pi / 4


def _segment_tops(pts, res=0.005):
    """Container top faces from a world point cloud: list of
    {"xy", "yaw", "sides", "n", "z"} via grid connected components."""
    p = pts[(pts[:, 2] > 0.045) & (pts[:, 2] < 0.12)
            & (pts[:, 0] > X_MIN - 0.03) & (pts[:, 0] < X_MAX + 0.02)
            & (np.abs(pts[:, 1]) < Y_LIM + 0.03)]
    if len(p) < 15:
        return []
    hist, edges = np.histogram(p[:, 2], bins=np.arange(0.045, 0.1225, 0.004))
    ztop = float(edges[int(np.argmax(hist))]) + 0.002
    p = p[(p[:, 2] > ztop - 0.008) & (p[:, 2] < ztop + 0.01)]
    if len(p) < 15:
        return []
    org = np.array([X_MIN - 0.05, -Y_LIM - 0.05])
    ij = np.floor((p[:, :2] - org) / res).astype(int)
    nx = int((X_MAX - X_MIN + 0.12) / res) + 2
    ny = int((2 * Y_LIM + 0.12) / res) + 2
    ij[:, 0] = np.clip(ij[:, 0], 0, nx - 1)
    ij[:, 1] = np.clip(ij[:, 1], 0, ny - 1)
    occ = np.zeros((nx, ny), dtype=bool)
    occ[ij[:, 0], ij[:, 1]] = True
    lab = np.where(occ, np.arange(nx * ny).reshape(nx, ny) + 1, 0)
    for _ in range(80):
        pad = np.pad(lab, 1)
        m = lab.copy()
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                m = np.maximum(m, pad[1 + dx:1 + dx + nx, 1 + dy:1 + dy + ny])
        m = np.where(occ, m, 0)
        if (m == lab).all():
            break
        lab = m
    pl = lab[ij[:, 0], ij[:, 1]]
    out = []
    for L in np.unique(pl):
        q = p[pl == L]
        if len(q) < 15:
            continue
        ang, mid, sides = _rect_fit(q[:, :2])
        out.append({"xy": [float(mid[0]), float(mid[1])], "yaw": float(_wrap_quarter(ang)),
                    "sides": [float(sides[0]), float(sides[1])], "n": int(len(q)),
                    "z": float(np.percentile(q[:, 2], 90))})
    return out


def _good_top(o, min_n=25):
    return (o["n"] >= min_n and min(o["sides"]) > CONT_SIDE_LO and max(o["sides"]) < CONT_SIDE_HI
            and X_MIN - 0.02 < o["xy"][0] < X_MAX + 0.01)


def _containers(frame, cams=("wrist", "front")):
    """Complete container tops seen in a frame (wrist first, then front)."""
    found = []
    for cname in cams:
        cam = _cam(frame, cname)
        if cam is None:
            continue
        for o in _segment_tops(_cloud(cam)):
            if not _good_top(o):
                continue
            if any(math.hypot(o["xy"][0] - g["xy"][0], o["xy"][1] - g["xy"][1]) < 0.02 for g in found):
                continue
            o["cam"] = cname
            found.append(o)
    return found


def _local_container(frame, xy):
    """Fallback: rectangle fit of high points within 3 cm of xy (any camera)."""
    best = None
    for cname in ("wrist", "front"):
        cam = _cam(frame, cname)
        if cam is None:
            continue
        p = _cloud(cam)
        p = p[(p[:, 2] > 0.045) & (p[:, 2] < 0.12)]
        sel = p[np.hypot(p[:, 0] - xy[0], p[:, 1] - xy[1]) < 0.03]
        if len(sel) < 20:
            continue
        zt = float(np.percentile(sel[:, 2], 95))
        top = sel[sel[:, 2] > zt - 0.006]
        if len(top) < 15:
            continue
        ang, mid, sides = _rect_fit(top[:, :2])
        cand = {"xy": [float(mid[0]), float(mid[1])], "yaw": float(_wrap_quarter(ang)),
                "sides": [float(sides[0]), float(sides[1])], "n": int(len(top)), "z": zt}
        if best is None or cand["n"] > best["n"]:
            best = cand
    return best


# ----------------------------------------------------------------- planning
def perceive_scene(obs, goal):
    """Facts for the goal: ordered clauses, cube tracks from the instruction video
    and the planned container list [x, y, z_top, yaw, colour] in pick order."""
    clauses = _goal_clauses(goal)
    colors = sorted(set(c for c, _ in clauses))
    video = [f for f in obs.frames if getattr(f, "phase", "") == "demo"]
    if not video:
        video = [obs.current]
    tracks = _cube_tracks(video, colors) if colors else []
    cur = obs.current
    conts = _containers(cur)
    tcp = getattr(cur, "tcp", None)
    pos = [float(tcp[0]), float(tcp[1])] if tcp is not None else [0.0, 0.0]
    plan = []
    used = []
    for col, take_all in clauses:
        cand = [t for t in tracks if t["color"] == col]
        if not cand:
            continue
        if not take_all:
            cand = [max(cand, key=lambda t: (len(t["frames"]), t["w"]))]
        items = []
        for tr in cand:
            best, bd = None, 0.03
            for o in conts:
                dd = math.hypot(o["xy"][0] - tr["x"], o["xy"][1] - tr["y"])
                if dd < bd:
                    best, bd = o, dd
            if best is None:
                best = _local_container(cur, [tr["x"], tr["y"]])
                if best is not None and math.hypot(best["xy"][0] - tr["x"], best["xy"][1] - tr["y"]) > 0.03:
                    best = None
            if best is None:
                items.append([tr["x"], tr["y"], DEFAULT_TOP, 0.0, col])
            else:
                zt = best["z"] if 0.05 < best["z"] < 0.11 else DEFAULT_TOP
                items.append([best["xy"][0], best["xy"][1], zt, best["yaw"], col])
        uniq = []
        for it in items:
            if any(math.hypot(it[0] - u[0], it[1] - u[1]) < 0.02 for u in used + uniq):
                continue
            uniq.append(it)
        items = uniq
        # greedy nearest-first order within a clause (matches all expert demos)
        while items:
            k = min(range(len(items)), key=lambda j: math.hypot(items[j][0] - pos[0], items[j][1] - pos[1]))
            it = items.pop(k)
            plan.append(it)
            used.append(it)
            pos = [it[0], it[1]]
    summary = [[t["color"], round(t["x"], 3), round(t["y"], 3), len(t["frames"])] for t in tracks]
    return {"clauses": clauses, "tracks": summary, "n_containers": len(conts), "plan": plan}


def _last_grasped(last):
    if last is None:
        return False
    text = str(last).lower().replace("'", '"').replace(" ", "")
    return '"grasped":true' in text


def perceive_decide(obs, goal, memory, last):
    """Plan once from the instruction video and first execution frame, then pick
    each goal container in order (put back all but the last); retry a missed
    grasp up to 3 times, a little lower each time."""
    mem = {}
    for k in ("colors", "targets", "yaws", "stage", "attempts", "status", "notes"):
        mem[k] = memory.get(k) if isinstance(memory, dict) else None
    if mem["targets"] is None:
        scene = perceive_scene(obs, goal)
        plan = scene["plan"]
        mem["colors"] = [p[4] for p in plan]
        mem["targets"] = [[round(float(p[0]), 4), round(float(p[1]), 4), round(float(p[2]), 4)] for p in plan]
        mem["yaws"] = ",".join("%.4f" % float(p[3]) for p in plan)
        mem["stage"] = 0
        mem["attempts"] = 0
        mem["status"] = "planned"
        mem["notes"] = ("clauses=%s cubes=%s containers=%d"
                        % (scene["clauses"], scene["tracks"], scene["n_containers"]))[:600]
    else:
        if mem["stage"] is None:
            mem["stage"] = 0
        if mem["attempts"] is None:
            mem["attempts"] = 0
        if mem["status"] == "picking" and last is not None:
            if _last_grasped(last):
                mem["stage"] = int(mem["stage"]) + 1
                mem["attempts"] = 0
            else:
                mem["attempts"] = int(mem["attempts"]) + 1
                if int(mem["attempts"]) >= 3:
                    mem["stage"] = int(mem["stage"]) + 1
                    mem["attempts"] = 0
    targets = mem["targets"] or []
    n = len(targets)
    stage = int(mem["stage"] or 0)
    if stage >= n:
        mem["status"] = "done"
        return {"memory": mem, "act": {"tool": "act_hold", "args": {"steps": 30}}}
    t = targets[stage]
    yaws = str(mem["yaws"] or "").split(",")
    yaw = float(yaws[stage]) if stage < len(yaws) and yaws[stage] != "" else 0.0
    mem["status"] = "picking"
    args = {"x": float(t[0]), "y": float(t[1]), "z_top": float(t[2]), "yaw": yaw,
            "put_back": bool(stage < n - 1),
            "extra_depth": float(min(0.004, 0.002 * int(mem["attempts"])))}
    return {"memory": mem, "act": {"tool": "act_pick_container", "args": args}}


# ----------------------------------------------------------------- control
def _go(robot, x, y, z, yaw, grip, speed=0.012, yaw_speed=0.06, settle=15, tol=0.004):
    """Linear Cartesian interpolation from the measured pose, then settle."""
    f = robot.now()
    p0 = np.array(f.tcp[:3], dtype=float)
    y0 = float(f.tcp[5])
    dyaw = (yaw - y0 + math.pi) % (2 * math.pi) - math.pi
    goal = np.array([x, y, z], dtype=float)
    n = int(max(1, math.ceil(max(np.linalg.norm(goal - p0) / speed, abs(dyaw) / yaw_speed))))
    for i in range(1, n + 1):
        s = i / n
        p = p0 + (goal - p0) * s
        robot.step(p[0], p[1], p[2], ROLL, PITCH, y0 + dyaw * s, grip)
    for _ in range(settle):
        f = robot.now()
        err = np.linalg.norm(np.array(f.tcp[:3], dtype=float) - goal)
        if err < tol:
            break
        robot.step(x, y, z, ROLL, PITCH, y0 + dyaw, grip)
    return robot.now()


def _hold(robot, grip, steps, x, y, z, yaw):
    for _ in range(steps):
        robot.step(x, y, z, ROLL, PITCH, yaw, grip)
    return robot.now()


def _near_yaw(yaw, ref):
    """Representative of yaw (mod pi/2) closest to ref."""
    return ref + _wrap_quarter(yaw - ref)


def _refine(robot, cx, cy, yaw):
    """Re-measure the target container top from the wrist camera at hover;
    accept only a complete top within 1.5 cm of the plan."""
    found = _containers(robot.now(), cams=("wrist",))
    best, bd = None, 0.015
    for o in found:
        dd = math.hypot(o["xy"][0] - cx, o["xy"][1] - cy)
        if dd < bd:
            best, bd = o, dd
    if best is None:
        return cx, cy, yaw, False
    return best["xy"][0], best["xy"][1], _near_yaw(best["yaw"], yaw), True


def act_pick_container(robot, x, y, z_top, yaw, put_back=False, extra_depth=0.0):
    """Pick the container whose top-face centre is (x, y) at height z_top with
    gripper yaw `yaw`: rise to transfer height, hover, refine the centre from the
    wrist camera, descend, close, lift to 0.20 m. If put_back, lower it to where
    it was, release and rise again. Returns grasped (finger width) and details."""
    cx = float(np.clip(x, X_MIN, X_MAX))
    cy = float(np.clip(y, -Y_LIM, Y_LIM))
    yaw = float(yaw)
    zg = float(max(0.04, z_top - GRASP_DEPTH - extra_depth))
    yaw = float(_wrap_quarter(yaw))
    f = robot.now()
    if float(f.tcp[2]) < SAFE_Z - 0.02:
        _go(robot, f.tcp[0], f.tcp[1], SAFE_Z, f.tcp[5], 1.0, settle=5)
    _go(robot, cx + TCP_OFFSET[0], cy + TCP_OFFSET[1], SAFE_Z, yaw, 1.0, settle=10, tol=0.006)
    nx, ny, nyaw, refined = _refine(robot, cx, cy, yaw)
    shift = math.hypot(nx - cx, ny - cy)
    if refined:
        cx = float(np.clip(nx, X_MIN, X_MAX))
        cy = float(np.clip(ny, -Y_LIM, Y_LIM))
        yaw = float(_wrap_quarter(nyaw))
    tx, ty = cx + TCP_OFFSET[0], cy + TCP_OFFSET[1]
    _go(robot, tx, ty, zg + 0.04, yaw, 1.0, speed=0.012, settle=5)
    _go(robot, tx, ty, zg, yaw, 1.0, speed=0.006, settle=20, tol=0.003)
    f = _hold(robot, -1.0, 8, tx, ty, zg, yaw)
    width_closed = float(np.mean(f.fingers))
    if width_closed <= MISS_WIDTH:
        _hold(robot, 1.0, 8, tx, ty, zg, yaw)
        _go(robot, tx, ty, SAFE_Z, yaw, 1.0, settle=3)
        return {"grasped": False, "width": width_closed, "z_grasp": zg, "refined": refined,
                "shift": shift}
    f = _go(robot, tx, ty, SAFE_Z, yaw, -1.0, speed=0.01, settle=8)
    width_lift = float(np.mean(f.fingers))
    grasped = width_lift > MISS_WIDTH
    if grasped and put_back:
        _go(robot, tx, ty, zg + 0.007, yaw, -1.0, speed=0.01, settle=12, tol=0.003)
        _hold(robot, 1.0, 8, tx, ty, zg + 0.007, yaw)
        _go(robot, tx, ty, SAFE_Z, yaw, 1.0, speed=0.012, settle=3)
    elif grasped:
        _hold(robot, -1.0, 10, tx, ty, SAFE_Z, yaw)
    return {"grasped": bool(grasped), "width": width_lift, "z_grasp": zg, "put_back": bool(put_back),
            "refined": refined, "shift": shift, "x": cx, "y": cy}


def act_hold(robot, steps=30):
    """Hold the current pose and gripper state for `steps` control steps."""
    f = robot.now()
    grip = -1.0 if float(np.mean(f.fingers)) < 0.03 else 1.0
    t = f.tcp
    _hold(robot, grip, int(max(1, min(int(steps), 200))), t[0], t[1], t[2], t[5])
    return {"held": int(steps)}

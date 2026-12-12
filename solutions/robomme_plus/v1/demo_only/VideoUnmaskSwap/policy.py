"""VideoUnmaskSwap (RoboMME-Plus) policy.

Shell game: coloured cubes are covered by identical containers that then slide around (through the whole task
video AND roughly the first 60 execution steps).  The policy tracks every container in world XY using fused
front + wrist depth (geometry only, no container colour), remembers which cube colour each container covered,
waits until the shuffle stops, then lifts the containers hiding the requested colours in goal order.  All but the
last lifted container are put back down.
"""

HOVER_Z = 0.20
GRASP_Z = 0.062          # expert commanded 0.0614, measured TCP 0.060-0.0645 at closing
RELEASE_Z = 0.068        # expert released at commanded 0.066-0.070
RETREAT_Z = 0.15
GRASP_OFFSET = (-0.0064, 0.0)   # m, median (measured TCP at expert grasp - visual top-face centre), 11 grasps
RES = 0.004              # m, XY occupancy cell
BAND_LO = 0.008          # m, container body band (table ~0, container top 0.0725)
BAND_HI = 0.085
TOP_LO = 0.05            # m, upper band used to count / separate containers at initialisation
TALL_LO = 0.09           # m, anything in [TALL_LO, TALL_HI] is an occluder (pillar), not a container
TALL_HI = 0.17
CUBE_LO = 0.012          # m, cube points (cube top ~0.033)
CUBE_HI = 0.045
ROI_X = (-0.5, 0.35)
ROI_Y = 0.42
TRACK_R = 0.035          # m, assignment radius around a track
STILL_EPS = 0.0008       # m, per-frame displacement below which the scene counts as static
STILL_NEED = 6           # static execution frames required before picking
MAX_WAIT = 400           # total wait steps before picking anyway
COLOR_WORDS = ("red", "green", "blue", "yellow", "orange", "purple", "black", "white", "pink", "gray", "grey",
               "brown", "cyan")


# ----------------------------------------------------------------------------------------------- goal parsing
def _goal_targets(goal):
    """Ordered list of [colour, 'all'|'one'] requests parsed from the instruction."""
    text = str(goal).lower().replace(",", " , ").replace(".", " . ").replace(";", " ; ")
    words = text.split()
    out = []
    for i, w in enumerate(words):
        c = w.strip(",.;:!?\"'")
        if c == "grey":
            c = "gray"
        if c not in COLOR_WORDS:
            continue
        nxt = words[i + 1].strip(",.;:") if i + 1 < len(words) else ""
        if nxt not in ("cube", "cubes", "block", "blocks", "one", "ones"):
            # colour word not describing a hidden cube (e.g. "white containers"): ignore unless nothing else found
            continue
        # clause start: go back to the previous comma / clause keyword
        j = i - 1
        clause = []
        while j >= 0 and words[j] not in (",", ";", ".", "then", "followed", "finally", "next", "after"):
            clause.append(words[j])
            j -= 1
        plural = (nxt in ("cubes", "blocks", "ones")) or any(k in clause for k in ("all", "every", "each", "containers"))
        out.append([c, "all" if plural else "one"])
    if not out:
        for i, w in enumerate(words):
            c = w.strip(",.;:!?\"'")
            if c in COLOR_WORDS and [c, "one"] not in out:
                out.append([c, "one"])
    return out


# ----------------------------------------------------------------------------------------------- geometry
def _world(frame, view):
    """(H*W, 3) world points and (H*W,) validity for one camera of a frame, or (None, None)."""
    depth = getattr(frame, view + "_depth", None)
    K = getattr(frame, view + "_K", None)
    E = getattr(frame, view + "_extrinsic", None)
    if depth is None or K is None or E is None:
        return None, None
    d = np.asarray(depth).astype(float)
    if d.ndim != 2 or (d > 0).sum() < 100:
        return None, None
    K = np.asarray(K, dtype=float)
    E = np.asarray(E, dtype=float)
    H, W = d.shape
    v, u = np.mgrid[0:H, 0:W]
    z = d / 1000.0
    x = (u + 0.5 - K[0, 2]) * z / K[0, 0]
    y = (v + 0.5 - K[1, 2]) * z / K[1, 1]
    P = np.stack([x, y, z], -1).reshape(-1, 3)
    R = E[:, :3]
    t = E[:, 3]
    Wp = (P - t) @ R
    valid = (d.reshape(-1) > 0) & (Wp[:, 0] > ROI_X[0]) & (Wp[:, 0] < ROI_X[1]) & (np.abs(Wp[:, 1]) < ROI_Y)
    return Wp, valid


def _views(frame):
    out = []
    for view in ("front", "wrist"):
        Wp, valid = _world(frame, view)
        if Wp is not None:
            out.append((view, Wp, valid))
    return out


def _tall_xy(views):
    pts = []
    for _, Wp, valid in views:
        z = Wp[:, 2]
        m = valid & (z > TALL_LO) & (z < TALL_HI)
        if m.any():
            pts.append(Wp[m][:, :2])
    if not pts:
        return np.zeros((0, 2))
    T = np.concatenate(pts, 0)
    return (np.unique(np.floor(T / 0.01).astype(int), axis=0) + 0.5) * 0.01


def _band_cells(views, lo, hi, tall):
    pts = []
    for _, Wp, valid in views:
        z = Wp[:, 2]
        m = valid & (z > lo) & (z < hi)
        if m.any():
            pts.append(Wp[m][:, :2])
    if not pts:
        return np.zeros((0, 2))
    P = np.concatenate(pts, 0)
    key = np.unique(np.floor(P / RES).astype(int), axis=0)
    C = (key + 0.5) * RES
    if len(tall) and len(C):
        dmin = np.min(np.linalg.norm(C[:, None, :] - tall[None, :, :], axis=2), 1)
        C = C[dmin > 0.015]
    return C


def _components(C, min_n=20):
    """8-connected components of XY cells; list of (N, 2) arrays."""
    if len(C) == 0:
        return []
    key = np.floor(C / RES + 1e-6).astype(int)
    key = key - key.min(0) + 1
    H, W = key.max(0) + 2
    g = np.zeros((H, W), dtype=bool)
    g[key[:, 0], key[:, 1]] = True
    big = H * W + 1
    lab = np.where(g, np.arange(H * W).reshape(H, W), big)
    for _ in range(600):
        p = np.pad(lab, 1, constant_values=big)
        nb = np.minimum(np.minimum(np.minimum(p[:-2, 1:-1], p[2:, 1:-1]), np.minimum(p[1:-1, :-2], p[1:-1, 2:])),
                        np.minimum(np.minimum(p[:-2, :-2], p[2:, 2:]), np.minimum(p[:-2, 2:], p[2:, :-2])))
        new = np.where(g, np.minimum(lab, nb), big)
        if (new == lab).all():
            break
        lab = new
    ids = lab[key[:, 0], key[:, 1]]
    out = []
    for u in np.unique(ids):
        s = ids == u
        if s.sum() >= min_n:
            out.append(C[s])
    return out


def _classify(rgb):
    r, g, b = [float(x) for x in rgb]
    mx = max(r, g, b)
    mn = min(r, g, b)
    if mx < 80:
        return "black"
    if mx - mn < 0.25 * mx or mx - mn < 30:
        return "white" if mn > 110 else "gray"
    if mx == r:
        h = (60.0 * ((g - b) / (mx - mn))) % 360.0
    elif mx == g:
        h = 60.0 * ((b - r) / (mx - mn)) + 120.0
    else:
        h = 60.0 * ((r - g) / (mx - mn)) + 240.0
    if h < 18 or h >= 335:
        return "pink" if (mn > 120 and r > 200) else "red"
    if h < 45:
        return "orange"
    if h < 72:
        return "yellow"
    if h < 165:
        return "green"
    if h < 200:
        return "cyan"
    if h < 255:
        return "blue"
    return "purple"


def _cube_votes(frames, cents):
    """Colour votes (dict per container) from cube pixels within 3 cm of each container centre, using frames in
    which the cubes were still uncovered."""
    votes = [dict() for _ in range(len(cents))]
    for f in frames:
        views = _views(f)
        tall = _tall_xy(views)
        for view, Wp, valid in views:
            rgb = getattr(f, view + "_rgb", None)
            if rgb is None:
                continue
            rgb = np.asarray(rgb).reshape(-1, 3)
            z = Wp[:, 2]
            m = valid & (z > CUBE_LO) & (z < CUBE_HI)
            if not m.any():
                continue
            P = Wp[m][:, :2]
            Cc = rgb[m]
            if len(tall):
                keep = np.min(np.linalg.norm(P[:, None, :] - tall[None, :, :], axis=2), 1) > 0.02
                P = P[keep]
                Cc = Cc[keep]
            for k, c in enumerate(cents):
                s = np.nonzero(np.linalg.norm(P - np.asarray(c), axis=1) < 0.03)[0]
                if len(s) < 4:
                    continue
                step = max(1, len(s) // 80)
                for q in s[::step]:
                    lab = _classify(Cc[q])
                    votes[k][lab] = votes[k].get(lab, 0) + 1
    return votes


def _orientation(P2):
    """Yaw (rad, in (-pi/4, pi/4]) of a square footprint from XY points via min-area box."""
    if len(P2) < 5:
        return 0.0
    Q0 = P2 - P2.mean(0)
    best = None
    for a in range(0, 90):
        r = math.radians(a)
        R = np.array([[math.cos(r), math.sin(r)], [-math.sin(r), math.cos(r)]])
        Q = Q0 @ R.T
        ext = Q.max(0) - Q.min(0)
        area = ext[0] * ext[1]
        if best is None or area < best[0]:
            best = (area, a)
    a = best[1]
    if a > 45:
        a -= 90
    return math.radians(a)


def _top_points(frame, view="wrist"):
    Wp, valid = _world(frame, view)
    if Wp is None:
        return None
    z = Wp[:, 2]
    m = valid & (z > 0.06) & (z < 0.08)
    return Wp[m]


def _locate(frame, x, y, radius=0.035, view="wrist"):
    """Top-face centre [x, y, yaw, n] of the container near (x, y) from one camera, or None."""
    Q = _top_points(frame, view)
    if Q is None or len(Q) < 20:
        return None
    c = np.array([x, y], dtype=float)
    sel = None
    for _ in range(4):
        sel = Q[np.linalg.norm(Q[:, :2] - c, axis=1) < radius]
        if len(sel) < 15:
            return None
        c = sel[:, :2].mean(0)
    return [float(c[0]), float(c[1]), float(_orientation(sel[:, :2])), int(len(sel))]


# ----------------------------------------------------------------------------------------------- tracking
def _track_step(C, cents, vel):
    """One k-means style update of all tracks from body cells C. Returns new centres, velocities, supports."""
    n = len(cents)
    c = cents + vel
    sup = np.zeros(n)
    if len(C) == 0:
        return cents.copy(), vel * 0.5, sup
    for _ in range(4):
        d = np.linalg.norm(C[:, None, :] - c[None, :, :], axis=2)
        lab = d.argmin(1)
        dm = d.min(1)
        new = c.copy()
        for k in range(n):
            s = (lab == k) & (dm < TRACK_R)
            sup[k] = s.sum()
            if sup[k] >= 8:
                new[k] = C[s].mean(0)
        c = new
    nv = 0.5 * vel + 0.5 * (c - cents)
    return c, nv, sup


def _frame_label(f):
    return str(getattr(f, "phase", "")) + ":" + str(getattr(f, "step", ""))


def _update_tracking(frames, mem):
    """Advance the container tracker over `frames` (in order). Initialises it at the first frame whose upper band
    shows containers, voting cube colours on the preceding (uncovered) frames."""
    tracks = mem.get("tracks")
    vel = mem.get("track_vel")
    still = mem.get("still") or 0
    info = {}
    n = len(frames)
    stride = 1 if n <= 1200 else 2   # keeps the first (video) decision well inside the perceive time limit
    pre = []
    i = 0
    processed = 0
    while i < n:
        f = frames[i]
        if tracks is None:
            views = _views(f)
            tall = _tall_xy(views)
            top = _band_cells(views, TOP_LO, BAND_HI, tall)
            if len(top) < 50:
                pre.append(f)
                i += 1
                continue
            comps = _components(top)
            if not comps:
                pre.append(f)
                i += 1
                continue
            cents = np.array([cc.mean(0) for cc in comps])
            src = pre[-6:][::2] if pre else []
            votes = _cube_votes(src, cents)
            mem["votes"] = [[[k, int(v)] for k, v in sorted(vd.items(), key=lambda kv: -kv[1])] for vd in votes]
            mem["colors"] = [(max(vd.items(), key=lambda kv: kv[1])[0] if vd else "unknown") for vd in votes]
            tracks = cents
            vel = np.zeros_like(cents)
            info["init_frame"] = _frame_label(f)
            info["n_containers"] = int(len(cents))
            i += stride
            processed += 1
            continue
        tracks = np.asarray(tracks, dtype=float)
        vel = np.asarray(vel, dtype=float)
        views = _views(f)
        if not views:
            i += stride
            continue
        tall = _tall_xy(views)
        C = _band_cells(views, BAND_LO, BAND_HI, tall)
        newc, newv, sup = _track_step(C, tracks, vel)
        disp = float(np.max(np.linalg.norm(newc - tracks, axis=1))) if len(tracks) else 0.0
        if disp >= STILL_EPS:
            still = 0
        elif str(getattr(f, "phase", "")) != "demo":
            still += 1   # only execution frames count: a pause inside the video must not trigger picking
        tracks, vel = newc, newv
        processed += 1
        i += stride
    if tracks is not None:
        mem["tracks"] = [[float(p[0]), float(p[1])] for p in np.asarray(tracks)]
        mem["track_vel"] = [[float(p[0]), float(p[1])] for p in np.asarray(vel)]
    mem["still"] = int(still)
    info["processed"] = processed
    return info


# ----------------------------------------------------------------------------------------------- planning
def _plan(mem, goal, frame):
    """Ordered pick targets [[x, y, yaw], ...] from tracked containers, their cube colours and the goal."""
    tracks = mem.get("tracks") or []
    colors = mem.get("colors") or []
    votes = mem.get("votes") or []
    reqs = _goal_targets(goal)
    used = set()
    order = []
    for col, mode in reqs:
        cand = [k for k in range(len(tracks)) if k < len(colors) and colors[k] == col and k not in used]
        if not cand:
            # best partial evidence: largest share of this colour among the unused containers
            best = None
            for k in range(len(tracks)):
                if k in used or k >= len(votes):
                    continue
                tot = sum(v for _, v in votes[k]) or 1
                share = sum(v for lab, v in votes[k] if lab == col) / float(tot)
                if share > 0 and (best is None or share > best[0]):
                    best = (share, k)
            cand = [best[1]] if best is not None else []
        if not cand:
            # containers whose cube colour was never observed are the only remaining candidates
            cand = [k for k in range(len(tracks)) if k not in used and (k >= len(colors) or colors[k] == "unknown")]
            cand = cand[:1]
        if not cand:
            continue
        if mode == "one":
            cand = cand[:1]
        # visit several same-colour containers by greedy nearest neighbour from the previous target
        cur = np.array(tracks[order[-1]]) if order else np.array([-0.06, 0.0])
        rest = list(cand)
        while rest:
            j = min(rest, key=lambda k: float(np.linalg.norm(np.array(tracks[k]) - cur)))
            order.append(j)
            used.add(j)
            rest.remove(j)
            cur = np.array(tracks[j])
    targets = []
    for k in order:
        x, y = tracks[k]
        ref = _locate(frame, x, y, radius=0.035) if frame is not None else None
        if ref is not None and math.hypot(ref[0] - x, ref[1] - y) < 0.03:
            targets.append([ref[0], ref[1], ref[2]])
        else:
            targets.append([float(x), float(y), 0.0])
    return targets, order, reqs


# ----------------------------------------------------------------------------------------------- decision
FIELDS = ("stage", "tracks", "track_vel", "colors", "votes", "still", "waited", "last_label", "targets",
          "order", "next_index", "attempts", "pending", "note")


def _last_text(last):
    if last is None:
        return ""
    return str(last).lower().replace(" ", "")


def perceive_decide(obs, goal, memory, last):
    """Track containers through the video and the start of execution, wait until the shuffle has stopped, then
    lift the containers hiding the requested cube colours in goal order (all but the last are put back)."""
    mem = {k: memory.get(k) for k in FIELDS}
    frames = list(obs.frames)
    if mem["stage"] is None:
        mem["stage"] = "track"
        mem["still"] = 0
        mem["waited"] = 0
        mem["next_index"] = 0
        mem["attempts"] = 0
        mem["pending"] = "none"
        mem["note"] = ""
    # skip frames already processed (defensive; obs.frames should only hold new frames)
    lbl = mem.get("last_label")
    if lbl is not None:
        for q in range(len(frames)):
            if _frame_label(frames[q]) == lbl:
                frames = frames[q + 1:]
                break
    if frames:
        mem["last_label"] = _frame_label(frames[-1])
    cur = obs.current

    if mem["stage"] == "track":
        info = _update_tracking(frames, mem)
        executing = str(getattr(cur, "phase", "")) != "demo"
        waited = mem.get("waited") or 0
        if mem.get("tracks") is None:
            # no container has been seen yet (none in the video): wait briefly, then hold with nothing to pick
            mem["note"] = ("no tracks " + str(info))[:300]
            if waited < 60:
                mem["waited"] = waited + 20
                mem["pending"] = "wait"
                return {"memory": mem, "act": {"tool": "act_wait", "args": {"max_steps": 20}}}
            mem["stage"] = "pick"
            mem["targets"] = []
            mem["order"] = []
        elif (mem.get("still") or 0) < STILL_NEED and waited < MAX_WAIT:
            mem["note"] = ("tracking " + str(info) + " colors=" + str(mem.get("colors")))[:300]
            mem["pending"] = "wait"
            mem["waited"] = waited + 60
            return {"memory": mem, "act": {"tool": "act_wait", "args": {"max_steps": 60}}}
        else:
            targets, order, reqs = _plan(mem, goal, cur)
            mem["targets"] = targets
            mem["order"] = [str(k) for k in order]
            mem["stage"] = "pick"
            mem["next_index"] = 0
            mem["attempts"] = 0
            mem["pending"] = "none"
            mem["note"] = ("plan reqs=" + str(reqs) + " order=" + str(order) + " colors=" + str(mem.get("colors"))
                           + " exec=" + str(executing))[:300]

    targets = mem.get("targets") or []
    nxt = mem.get("next_index") or 0
    attempts = mem.get("attempts") or 0
    text = _last_text(last)
    if mem.get("pending") == "pick" and text:
        if '"grasped":true' in text:
            nxt += 1
            attempts = 0
        else:
            attempts += 1
            if attempts >= 3:
                nxt += 1
                attempts = 0
    mem["next_index"] = nxt
    mem["attempts"] = attempts
    if nxt >= len(targets):
        mem["pending"] = "hold"
        return {"memory": mem, "act": {"tool": "act_hold", "args": {"gripper": -1.0 if targets else 1.0}}}
    t = targets[nxt]
    final = nxt == len(targets) - 1
    mem["pending"] = "pick"
    return {"memory": mem, "act": {"tool": "act_pick_container",
                                   "args": {"x": float(t[0]), "y": float(t[1]), "yaw": float(t[2]),
                                            "put_back": (not final)}}}


# ----------------------------------------------------------------------------------------------- control
def _roll(f):
    r = float(f.tcp[3])
    return -math.pi if r < 0 else math.pi


def _yaw_near(target, cur):
    """Equivalent (mod pi/2, square container) yaw closest to the current gripper yaw."""
    k = round((cur - target) / (math.pi / 2))
    return target + k * (math.pi / 2)


def _move(robot, target, yaw, grip, max_lin=0.012, max_yaw=0.06, tol=0.003, settle=25):
    f = robot.now()
    roll = _roll(f)
    p = np.array(f.tcp[:3], dtype=float)
    y0 = float(f.tcp[5])
    goal = np.array(target, dtype=float)
    dy = (yaw - y0 + math.pi) % (2 * math.pi) - math.pi
    n = int(max(1, math.ceil(max(np.linalg.norm(goal - p) / max_lin, abs(dy) / max_yaw))))
    for i in range(1, n + 1):
        q = p + (goal - p) * i / n
        robot.step(q[0], q[1], q[2], roll, 0.0, y0 + dy * i / n, grip)
    for _ in range(settle):
        f = robot.now()
        if np.linalg.norm(np.array(f.tcp[:3], dtype=float) - goal) < tol:
            break
        robot.step(goal[0], goal[1], goal[2], roll, 0.0, y0 + dy, grip)
    return robot.now()


def _hold(robot, n, grip):
    f = robot.now()
    p = [float(v) for v in f.tcp]
    roll = _roll(f)
    for _ in range(n):
        robot.step(p[0], p[1], p[2], roll, 0.0, p[5], grip)
    return robot.now()


def act_wait(robot, max_steps=60):
    """Hold the current pose (gripper open) while the containers are still moving. Returns early once the front
    depth image has been identical for 8 consecutive steps. Returns steps used and whether the scene was static."""
    f = robot.now()
    p = [float(v) for v in f.tcp]
    roll = _roll(f)
    prev = getattr(f, "front_depth", None)
    prev = None if prev is None else np.asarray(prev)
    same = 0
    used = 0
    for _ in range(int(max_steps)):
        robot.step(p[0], p[1], p[2], roll, 0.0, p[5], 1.0)
        used += 1
        g = robot.now()
        d = getattr(g, "front_depth", None)
        if d is not None and prev is not None:
            d = np.asarray(d)
            if d.shape == prev.shape and int(np.abs(d.astype(int) - prev.astype(int)).max()) <= 1:
                same += 1
            else:
                same = 0
            prev = d
        if same >= 8:
            break
    return {"steps": used, "static": bool(same >= 8)}


def act_pick_container(robot, x, y, yaw, put_back=False):
    """Hover above (x, y) at 0.2 m, refine the container top-face centre/yaw from the wrist depth view, descend to
    grasp height, close, lift to 0.2 m. If put_back, lower it again, open and retreat to 0.15 m. Returns grasped."""
    y_cur = float(robot.now().tcp[5])
    yaw = _yaw_near(yaw, y_cur)
    _move(robot, [x, y, HOVER_Z], yaw, 1.0)
    ref = _locate(robot.now(), x, y)
    if ref is not None and math.hypot(ref[0] - x, ref[1] - y) < 0.03:
        x, y = ref[0], ref[1]
        yaw = _yaw_near(ref[2], float(robot.now().tcp[5]))
        _move(robot, [x, y, HOVER_Z], yaw, 1.0, settle=10)
        ref2 = _locate(robot.now(), x, y, radius=0.03)
        if ref2 is not None and math.hypot(ref2[0] - x, ref2[1] - y) < 0.015:
            x, y = ref2[0], ref2[1]
            yaw = _yaw_near(ref2[2], float(robot.now().tcp[5]))
    gx = x + GRASP_OFFSET[0]
    gy = y + GRASP_OFFSET[1]
    _move(robot, [gx, gy, HOVER_Z], yaw, 1.0, settle=10)
    _move(robot, [gx, gy, GRASP_Z + 0.04], yaw, 1.0)
    _move(robot, [gx, gy, GRASP_Z], yaw, 1.0, max_lin=0.006, tol=0.002)
    f = _hold(robot, 15, -1.0)
    width = float(np.mean(f.fingers))
    if width <= 0.004:
        _hold(robot, 8, 1.0)
        _move(robot, [gx, gy, HOVER_Z], yaw, 1.0)
        return {"grasped": False, "finger": width, "x": x, "y": y, "yaw": yaw}
    _move(robot, [gx, gy, HOVER_Z], yaw, -1.0)
    f = _hold(robot, 10, -1.0)
    width2 = float(np.mean(f.fingers))
    if width2 <= 0.004:
        _hold(robot, 8, 1.0)
        return {"grasped": False, "dropped": True, "finger": width2, "x": x, "y": y}
    if put_back:
        _move(robot, [gx, gy, RELEASE_Z], yaw, -1.0, max_lin=0.01)
        _hold(robot, 12, 1.0)
        _move(robot, [gx, gy, RETREAT_Z], yaw, 1.0)
    return {"grasped": True, "finger": width2, "x": x, "y": y, "yaw": yaw, "put_back": bool(put_back)}


def act_hold(robot, gripper=1.0):
    """Hold the current pose for a few steps with the given gripper command (-1 keeps a grasp closed)."""
    _hold(robot, 10, -1.0 if gripper < 0 else 1.0)
    return {"held": True}

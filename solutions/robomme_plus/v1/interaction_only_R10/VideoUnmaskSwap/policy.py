"""VideoUnmaskSwap (RoboMME-Plus) policy.

Shell game with many containers. During the task video, coloured cubes are visible on the table, then identical
white containers appear over them and slide around. We work in world coordinates: every frame's front and wrist depth
images are back-projected, container points (height band above the cubes) from both cameras are fused, and one track
per container is followed frame by frame (nearest-centre assignment). Cubes seen before the containers appear give
each track its hidden colour. The goal lists colours in order ("red, then all green, finally blue"); every container
hiding each listed colour is picked in that order; all but the last are put back down.
"""

HOVER_Z = 0.20
GRASP_Z = 0.063
RELEASE_Z = 0.068
GRASP_OFFSET = (-0.006, 0.0)   # m, kept from the supplied RoboMME policy (expert grasp minus top-face centre)
TOP_BAND = 0.008               # m below the highest point treated as the top face
TABLE_R = 0.45                 # |x|, |y| bound of the workspace (m)
CONT_ZLO = 0.045               # container points: above cube tops (0.034 m) and below container top (0.073 m)
CONT_ZHI = 0.10
CUBE_ZLO = 0.004
CUBE_ZHI = 0.045
OBST_ZLO = 0.105               # m, anything in this band (away from the gripper) is a tall prop, not a container
OBST_ZHI = 0.17
ROBOT_R = 0.08                 # m, xy radius around the TCP ignored by the obstacle test (gripper fingers)
CELL = 0.01                    # m, obstacle grid cell
GATE = 0.045                   # m, points farther than this from every track are ignored
COLOR_WORDS = ("red", "orange", "yellow", "green", "cyan", "blue", "purple", "violet", "pink", "magenta", "brown", "white",
               "black", "gray", "grey")


# ----------------------------------------------------------------------------------------------------------- geometry

def _world(frame, view):
    depth = getattr(frame, view + "_depth", None)
    if depth is None:
        return None, None
    d = np.asarray(depth)
    valid = d > 0
    if valid.sum() < 100:
        return None, None
    K = np.asarray(getattr(frame, view + "_K"), dtype=float)
    E = np.asarray(getattr(frame, view + "_extrinsic"), dtype=float)
    H, W = d.shape
    v, u = np.mgrid[0:H, 0:W]
    z = d.astype(float) / 1000.0
    x = (u + 0.5 - K[0, 2]) * z / K[0, 0]
    y = (v + 0.5 - K[1, 2]) * z / K[1, 1]
    P = np.stack([x, y, z], -1)
    return (P - E[:, 3]) @ E[:, :3], valid


def _obstacle_cells(Ws, tcp):
    """Set of 1 cm xy cells occupied by objects taller than a container (static props such as pillars), excluding
    the area below the gripper. Returned as a sorted int array of cell keys."""
    keys = []
    for W, valid in Ws:
        m = valid & (W[..., 2] > OBST_ZLO) & (W[..., 2] < OBST_ZHI) & (np.abs(W[..., 0]) < TABLE_R) & \
            (np.abs(W[..., 1]) < TABLE_R)
        P = W[m]
        if len(P) == 0:
            continue
        far = np.hypot(P[:, 0] - tcp[0], P[:, 1] - tcp[1]) > ROBOT_R
        P = P[far]
        if len(P) == 0:
            continue
        ij = np.floor(P[:, :2] / CELL).astype(int)
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                keys.append((ij[:, 0] + di) * 1000 + (ij[:, 1] + dj))
    if not keys:
        return np.zeros(0, dtype=int)
    return np.unique(np.concatenate(keys))


def _band_points(frame, zlo, zhi, views=("front", "wrist"), with_rgb=False):
    pts, cols = [], []
    Ws = []
    for view in views:
        W, valid = _world(frame, view)
        if W is None:
            continue
        Ws.append((W, valid, view))
    obst = _obstacle_cells([(w[0], w[1]) for w in Ws], np.asarray(frame.tcp, dtype=float))
    for W, valid, view in Ws:
        m = valid & (W[..., 2] > zlo) & (W[..., 2] < zhi) & (np.abs(W[..., 0]) < TABLE_R) & (np.abs(W[..., 1]) < TABLE_R)
        if len(obst):
            ij = np.floor(W[..., :2] / CELL).astype(int)
            m = m & ~np.isin(ij[..., 0] * 1000 + ij[..., 1], obst)
        pts.append(W[m])
        if with_rgb:
            cols.append(np.asarray(getattr(frame, view + "_rgb"))[m].astype(float))
    if not pts:
        z = np.zeros((0, 3))
        return (z, z) if with_rgb else z
    P = np.concatenate(pts, 0)
    if with_rgb:
        return P, np.concatenate(cols, 0)
    return P


def _greedy_clusters(P, r, minpts):
    """Mean-shift-like greedy clustering of (N, 2) points. Returns list of (centre, member index array)."""
    rem = np.arange(len(P))
    out = []
    guard = 0
    while len(rem) > minpts and guard < 60:
        guard += 1
        c = P[rem[0]]
        for _ in range(8):
            s = rem[np.linalg.norm(P[rem] - c, axis=1) < r]
            if len(s) == 0:
                break
            c = P[s].mean(0)
        s = rem[np.linalg.norm(P[rem] - c, axis=1) < r]
        if len(s) > minpts:
            out.append((c, s))
        if len(s) == 0:
            rem = rem[1:]
        else:
            keep = np.ones(len(rem), dtype=bool)
            keep[np.isin(rem, s)] = False
            rem = rem[keep]
    return out


def _hue_name(rgb):
    r, g, b = [float(c) / 255.0 for c in rgb]
    mx, mn = max(r, g, b), min(r, g, b)
    if mx < 0.12:
        return "black"
    s = (mx - mn) / mx if mx > 0 else 0.0
    if s < 0.25:
        # the front camera renders surfaces ~0.64x as bright as the wrist camera: white ~0.56-0.9, black ~0.2
        if mx >= 0.43:
            return "white"
        if mx < 0.31:
            return "black"
        return "gray"
    if mx == r:
        h = (60.0 * ((g - b) / (mx - mn))) % 360.0
    elif mx == g:
        h = 60.0 * ((b - r) / (mx - mn)) + 120.0
    else:
        h = 60.0 * ((r - g) / (mx - mn)) + 240.0
    if h < 15 or h >= 340:
        return "red"
    if h < 51:
        return "orange"
    if h < 75:
        return "yellow"
    if h < 165:
        return "green"
    if h < 195:
        return "cyan"
    if h < 255:
        return "blue"
    if h < 300:
        return "purple"
    return "pink"


def _cubes(frame):
    """Saturated low objects (cubes) on the table: list of [x, y, colour]."""
    P, C = _band_points(frame, CUBE_ZLO, CUBE_ZHI, with_rgb=True)
    if len(P) < 10:
        return []
    groups = []
    for c, s in _greedy_clusters(P[:, :2], 0.03, 12):
        for g in groups:
            if np.linalg.norm(g[0] - c) < 0.035:
                g[1] = np.concatenate([g[1], s])
                g[0] = P[g[1], :2].mean(0)
                break
        else:
            groups.append([c, s])
    out = []
    for c, s in groups:
        if len(s) >= 20:
            rgb = np.median(C[s], axis=0)
            out.append([float(c[0]), float(c[1]), _hue_name(rgb), [float(v) for v in rgb]])
    return out


def _container_xy(frame):
    P = _band_points(frame, CONT_ZLO, CONT_ZHI)
    return P[:, :2]


def _top_faces(frame, centres, radius=0.03):
    """Refine container centres to top-face centres (and yaw) using both cameras of one frame."""
    P = _band_points(frame, CONT_ZLO, CONT_ZHI)
    out = []
    for c in centres:
        c = np.array(c[:2], dtype=float)
        res = None
        for _ in range(3):
            Q = P[np.linalg.norm(P[:, :2] - c, axis=1) < radius]
            if len(Q) < 15:
                break
            top = Q[Q[:, 2] > Q[:, 2].max() - TOP_BAND]
            if len(top) < 10:
                break
            c = top[:, :2].mean(0)
            res = [float(c[0]), float(c[1]), float(_orientation(top[:, :2])), float(Q[:, 2].max()), int(len(top))]
        out.append(res)
    return out


def _orientation(P2):
    """Yaw (rad, in (-pi/4, pi/4]) of a square footprint from xy points via min-area box."""
    best = None
    mu = P2.mean(0)
    Q0 = P2 - mu
    for a in range(0, 90, 2):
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


# ----------------------------------------------------------------------------------------------------------- tracking

def _track_init(frames):
    """Find the first frame with containers; seed one track per cube seen just before (plus unexplained blobs).
    Returns (state, index of the first frame to update from) or (None, None)."""
    last_cubes = []
    for i, f in enumerate(frames):
        P = _container_xy(f)
        if len(P) < 60:
            cb = _cubes(f)
            if cb:
                last_cubes = cb
            continue
        seeds = [[c[0], c[1]] for c in last_cubes]
        if seeds:
            S = np.array(seeds, dtype=float)
            d = np.linalg.norm(P[:, None, :] - S[None], axis=2).min(1)
            extra = P[d > 0.05]
        else:
            extra = P
        for c, s in _greedy_clusters(extra, 0.03, 40):
            seeds.append([float(c[0]), float(c[1])])
        if not seeds:
            continue
        colours = [c[2] for c in last_cubes] + ["none"] * (len(seeds) - len(last_cubes))
        rgbs = [c[3] for c in last_cubes] + [[-1.0, -1.0, -1.0]] * (len(seeds) - len(last_cubes))
        state = {"tracks": seeds, "vel": [[0.0, 0.0] for _ in seeds], "colour": colours, "rgb": rgbs,
                 "cubes": [[round(c[0], 3), round(c[1], 3), c[2]] for c in last_cubes]}
        return state, i
    return None, None


def _track_update(state, frames):
    """Advance container tracks through consecutive frames (nearest-centre assignment with a gate and a damped
    constant-velocity prediction). Points near a low gripper are ignored. Returns (state, stats)."""
    cent = np.array(state["tracks"], dtype=float)
    vel = np.array(state["vel"], dtype=float)
    jumps = 0.0
    min_sep = 9.0
    n = 0
    for f in frames:
        P = _container_xy(f)
        tcp = np.asarray(f.tcp, dtype=float)
        if tcp[2] < 0.17 and len(P):
            P = P[np.hypot(P[:, 0] - tcp[0], P[:, 1] - tcp[1]) > 0.07]
        if len(P) < 30:
            continue
        pred = cent + vel
        new = pred.copy()
        for _ in range(3):
            d = np.linalg.norm(P[:, None, :] - new[None], axis=2)
            lab = d.argmin(1)
            dm = d.min(1)
            for k in range(len(new)):
                s = (lab == k) & (dm < GATE)
                if s.sum() > 15:
                    new[k] = P[s].mean(0)
        jumps = max(jumps, float(np.linalg.norm(new - cent, axis=1).max()))
        vel = 0.6 * (new - cent)
        cent = new
        n += 1
        if len(cent) > 1:
            dd = np.linalg.norm(cent[:, None] - cent[None], axis=2) + np.eye(len(cent))
            min_sep = min(min_sep, float(dd.min()))
    out = dict(state)
    out["tracks"] = [[float(c[0]), float(c[1])] for c in cent]
    out["vel"] = [[float(v[0]), float(v[1])] for v in vel]
    return out, {"frames": n, "max_jump": round(jumps, 4), "min_sep": round(min_sep, 4)}


def _goal_colours(goal):
    """Ordered cube colours of the goal (first-mention order, no repeats). A colour word counts when a cube noun
    follows within two words ("the red cube", "green cubes"); words describing containers are ignored. If no
    colour+cube phrase exists, every colour word not followed by a container noun is used."""
    text = str(goal).lower()
    for ch in ",.;:!?()":
        text = text.replace(ch, " ")
    words = text.split()
    norm = {"grey": "gray", "magenta": "pink", "violet": "purple"}
    cube_nouns = ("cube", "cubes", "block", "blocks")
    cont_nouns = ("container", "containers", "cup", "cups", "bowl", "bowls")
    strict, loose = [], []
    for i, w in enumerate(words):
        if w not in COLOR_WORDS:
            continue
        c = norm.get(w, w)
        nxt = words[i + 1:i + 3]
        if any(n in cube_nouns for n in nxt) and c not in strict:
            strict.append(c)
        if not any(n in cont_nouns for n in words[i + 1:i + 2]) and c not in loose:
            loose.append(c)
    return strict if strict else loose


# ----------------------------------------------------------------------------------------------------------- decide

def _last_text(last):
    if last is None:
        return ""
    return str(last).lower().replace(" ", "")


REF_RGB = {"red": (230, 0, 0), "orange": (230, 150, 0), "yellow": (230, 230, 0), "green": (0, 200, 0),
           "cyan": (0, 200, 200), "blue": (0, 0, 200), "purple": (170, 80, 210), "pink": (230, 100, 180),
           "white": (230, 230, 230), "black": (40, 40, 40), "gray": (120, 120, 120), "brown": (140, 80, 30)}


def _closest_colour_track(state, col, goal_cols):
    """Fallback when no cube was named `col`: the track whose cube colour (brightness-normalised) is closest to the
    reference colour, among tracks whose own colour name is not another goal colour."""
    ref = REF_RGB.get(col)
    if ref is None:
        return None
    r = np.array(ref, dtype=float)
    r = r / max(r.max(), 1.0)
    best = None
    for k, rgb in enumerate(state.get("rgb") or []):
        if rgb[0] < 0 or state["colour"][k] in goal_cols:
            continue
        q = np.array(rgb, dtype=float)
        q = q / max(q.max(), 1.0)
        d = float(np.linalg.norm(q - r))
        if best is None or d < best[0]:
            best = (d, k)
    return best[1] if best is not None else None


def _state_from(mem):
    return {"tracks": mem.get("tracks") or [], "vel": mem.get("track_vel") or [],
            "colour": mem.get("track_colours") or [], "rgb": mem.get("track_rgb") or []}


def _store(mem, state):
    mem["tracks"] = state["tracks"]
    mem["track_vel"] = state["vel"]
    mem["track_colours"] = state["colour"]
    mem["track_rgb"] = state.get("rgb") or []


def _target_args(state, k, frame, final):
    c = state["tracks"][k]
    top = _top_faces(frame, [c])[0]
    if top is not None and math.hypot(top[0] - c[0], top[1] - c[1]) < 0.03:
        x, y, yaw = top[0], top[1], top[2]
    else:
        x, y, yaw = c[0], c[1], 0.0
    return {"x": float(x), "y": float(y), "yaw": float(yaw), "put_back": (not final)}


def perceive_decide(obs, goal, memory, last):
    """Decision 1: track containers through the task video in world coordinates (front+wrist depth), seeded at the
    cubes seen before the containers appear (each track keeps that cube's colour), then watch (robot still at its
    high start pose) while the containers keep sliding at the start of execution. Every later decision continues
    tracking through the frames of the previous action. Once the scene is static, pick the containers hiding the
    goal colours in goal order (all same-colour containers for each colour); all but the last are put back down.
    A missed grasp is retried from an overview pose."""
    frames = list(obs.frames)
    mem = dict(memory)
    text = _last_text(last)
    if mem.get("tracks") is None:
        demo = [f for f in frames if getattr(f, "phase", "exec") == "demo"]
        seq = demo + [frames[-1]] if demo else list(frames)
        state, i0 = _track_init(seq)
        info = {"goal_colours": _goal_colours(goal), "n_demo": len(demo)}
        if state is None:
            state = {"tracks": [], "vel": [], "colour": []}
            info["error"] = "no containers"
        else:
            state, st = _track_update(state, seq[i0:])
            info.update(st)
            info["cubes"] = state.get("cubes")
        _store(mem, state)
        mem["order"] = []
        mem["stage"] = "watch"
        mem["watch_count"] = 0
        mem["next_index"] = 0
        mem["attempts"] = 0
        mem["pending"] = "init"
        mem["note"] = str(info)[:1200]
    else:
        state = _state_from(mem)
        if state["tracks"]:
            state, st = _track_update(state, frames)
            _store(mem, state)
    state = _state_from(mem)
    if not state["tracks"]:
        mem["pending"] = "hold"
        return {"memory": mem, "act": {"tool": "act_hold", "args": {"gripper": 1.0}}}
    stage = mem.get("stage") or "watch"
    if stage == "watch":
        wc = mem.get("watch_count") or 0
        static = '"static":true' in text
        if (not static) and wc < 3:
            mem["watch_count"] = wc + 1
            mem["pending"] = "watch"
            return {"memory": mem, "act": {"tool": "act_watch", "args": {"max_steps": 160}}}
        # scene static: order the targets
        order = []
        cur = np.array(frames[-1].tcp[:2], dtype=float)
        goal_cols = _goal_colours(goal)
        for col in goal_cols:
            group = [k for k, c in enumerate(state["colour"]) if c == col]
            if not group:
                k = _closest_colour_track(state, col, goal_cols)
                group = [k] if k is not None else []
            while group:
                d = [math.hypot(state["tracks"][k][0] - cur[0], state["tracks"][k][1] - cur[1]) for k in group]
                j = int(np.argmin(d))
                order.append(group[j])
                cur = np.array(state["tracks"][group[j]])
                group.pop(j)
        mem["order"] = order
        mem["stage"] = "pick"
        mem["next_index"] = 0
        mem["attempts"] = 0
        mem["pending"] = "none"
        mem["note"] = (str(mem.get("note") or "") + " | order " + str(order) + " cols " +
                       str([state["colour"][k] for k in order]) + " at " +
                       str([[round(state["tracks"][k][0], 3), round(state["tracks"][k][1], 3)] for k in order]))[:1500]
    order = mem.get("order") or []
    nxt = mem.get("next_index") or 0
    attempts = mem.get("attempts") or 0
    pending = mem.get("pending")
    if pending == "pick" and text:
        if '"grasped":true' in text:
            nxt += 1
            attempts = 0
        else:
            attempts += 1
            if attempts >= 5:
                nxt += 1
                attempts = 0
    mem["next_index"] = nxt
    mem["attempts"] = attempts
    if nxt >= len(order):
        mem["stage"] = "done"
        mem["pending"] = "hold"
        return {"memory": mem, "act": {"tool": "act_hold", "args": {"gripper": -1.0 if order else 1.0}}}
    if attempts > 0 and attempts % 2 == 0 and pending == "pick":
        mem["pending"] = "overview"
        return {"memory": mem, "act": {"tool": "act_overview", "args": {}}}
    k = int(order[nxt])
    final = nxt == len(order) - 1
    mem["pending"] = "pick"
    return {"memory": mem, "act": {"tool": "act_pick_container", "args": _target_args(state, k, frames[-1], final)}}


# ----------------------------------------------------------------------------------------------------------- control

def _move(robot, target, yaw, grip, max_lin=0.012, max_yaw=0.06, tol=0.003, settle=25):
    f = robot.now()
    p = np.array(f.tcp[:3], dtype=float)
    y0 = float(f.tcp[5])
    goal = np.array(target, dtype=float)
    dy = (yaw - y0 + math.pi) % (2 * math.pi) - math.pi
    n = int(max(1, math.ceil(max(np.linalg.norm(goal - p) / max_lin, abs(dy) / max_yaw))))
    for i in range(1, n + 1):
        q = p + (goal - p) * i / n
        robot.step(q[0], q[1], q[2], math.pi, 0.0, y0 + dy * i / n, grip)
    for _ in range(settle):
        f = robot.now()
        if np.linalg.norm(np.array(f.tcp[:3]) - goal) < tol:
            break
        robot.step(goal[0], goal[1], goal[2], math.pi, 0.0, y0 + dy, grip)
    return robot.now()


def _hold(robot, n, grip):
    f = robot.now()
    p = f.tcp
    for _ in range(n):
        robot.step(p[0], p[1], p[2], math.pi, 0.0, p[5], grip)
    return robot.now()


def _yaw_near(yaw, ref):
    """Equivalent square yaw (mod 90 deg) closest to ref."""
    q = math.pi / 2
    return yaw + q * round((ref - yaw) / q)


def act_pick_container(robot, x, y, yaw, put_back=False):
    """Hover above (x, y) at 0.2 m, refine the container top-face centre/yaw from both depth cameras, descend to
    grasp height, close, lift to 0.2 m. If put_back, lower it again, open and retreat to 0.15 m. Returns grasped."""
    f0 = robot.now()
    yaw = _yaw_near(yaw, float(f0.tcp[5]))
    _move(robot, [x, y, HOVER_Z], yaw, 1.0)
    ref = _top_faces(robot.now(), [[x, y]])[0]
    refined = 0
    if ref is not None and math.hypot(ref[0] - x, ref[1] - y) < 0.03:
        x, y, yaw = ref[0], ref[1], _yaw_near(ref[2], float(robot.now().tcp[5]))
        refined = 1
        _move(robot, [x, y, HOVER_Z], yaw, 1.0)
        ref2 = _top_faces(robot.now(), [[x, y]])[0]
        if ref2 is not None and math.hypot(ref2[0] - x, ref2[1] - y) < 0.015:
            x, y, yaw = ref2[0], ref2[1], _yaw_near(ref2[2], float(robot.now().tcp[5]))
            refined = 2
    gx = x + GRASP_OFFSET[0]
    gy = y + GRASP_OFFSET[1]
    _move(robot, [gx, gy, HOVER_Z], yaw, 1.0)
    _move(robot, [gx, gy, GRASP_Z + 0.04], yaw, 1.0)
    _move(robot, [gx, gy, GRASP_Z], yaw, 1.0, max_lin=0.006, tol=0.002)
    f = _hold(robot, 15, -1.0)
    width = float(np.mean(f.fingers))
    if width <= 0.004:
        _hold(robot, 8, 1.0)
        _move(robot, [gx, gy, HOVER_Z], yaw, 1.0)
        return {"grasped": False, "finger": width, "x": gx, "y": gy, "yaw": yaw, "refined": refined}
    _move(robot, [gx, gy, HOVER_Z], yaw, -1.0)
    f = _hold(robot, 10, -1.0)
    width2 = float(np.mean(f.fingers))
    if width2 < 0.004:
        _hold(robot, 8, 1.0)
        return {"grasped": False, "dropped": True, "finger": width2, "x": gx, "y": gy, "refined": refined}
    if put_back:
        _move(robot, [gx, gy, RELEASE_Z], yaw, -1.0, max_lin=0.01)
        _hold(robot, 12, 1.0)
        _move(robot, [gx, gy, 0.15], yaw, 1.0)
    return {"grasped": True, "finger": width2, "x": gx, "y": gy, "yaw": yaw, "put_back": bool(put_back),
            "refined": refined}


def _scene_change(a, b):
    """Number of front/wrist depth pixels that changed by more than 3 mm between two frames."""
    n = 0
    for view in ("front", "wrist"):
        da = getattr(a, view + "_depth", None)
        db = getattr(b, view + "_depth", None)
        if da is None or db is None:
            continue
        diff = np.abs(np.asarray(da).astype(int) - np.asarray(db).astype(int))
        n += int((diff > 3).sum())
    return n


def act_watch(robot, max_steps=160, still_frames=12):
    """Hold the current pose with the gripper open and watch the scene until the depth images stop changing for
    `still_frames` consecutive steps (containers settled) or max_steps pass. Returns static flag and step count."""
    f0 = robot.now()
    p = [float(v) for v in f0.tcp]
    prev = f0
    still = 0
    steps = 0
    changes = []
    for i in range(int(max_steps)):
        f = robot.step(p[0], p[1], p[2], math.pi, 0.0, p[5], 1.0)
        steps += 1
        c = _scene_change(prev, f)
        changes.append(c)
        prev = f
        still = still + 1 if c <= 5 else 0
        if still >= still_frames and steps >= 20:
            return {"static": True, "steps": steps, "last_changes": changes[-3:]}
    return {"static": False, "steps": steps, "last_changes": changes[-3:]}


def act_overview(robot):
    """Move to a high overview pose above the table centre (both cameras see all containers) and hold briefly."""
    _move(robot, [-0.06, 0.0, 0.45], 0.0, 1.0, max_lin=0.02)
    _hold(robot, 10, 1.0)
    return {"overview": True}


def act_hold(robot, gripper=1.0):
    """Hold the current pose for a few steps with the given gripper command (-1 keeps a grasp closed)."""
    _hold(robot, 10, -1.0 if gripper < 0 else 1.0)
    return {"held": True}

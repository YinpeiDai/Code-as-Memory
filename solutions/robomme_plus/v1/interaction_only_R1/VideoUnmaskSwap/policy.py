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
GATE = 0.045                   # m, points farther than this from every track are ignored
COLOR_WORDS = ("red", "orange", "yellow", "green", "cyan", "blue", "purple", "pink", "magenta", "brown", "white",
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


def _band_points(frame, zlo, zhi, views=("front", "wrist"), with_rgb=False):
    pts, cols = [], []
    for view in views:
        W, valid = _world(frame, view)
        if W is None:
            continue
        m = valid & (W[..., 2] > zlo) & (W[..., 2] < zhi) & (np.abs(W[..., 0]) < TABLE_R) & (np.abs(W[..., 1]) < TABLE_R)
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
        return "white" if mx > 0.7 else "gray"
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
    mx = C.max(1)
    mn = C.min(1)
    sat = (mx - mn) / np.maximum(mx, 1.0)
    keep = (sat > 0.45) & (mx > 50)
    P, C = P[keep], C[keep]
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
            out.append([float(c[0]), float(c[1]), _hue_name(np.median(C[s], axis=0))])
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

def _track(frames):
    """Track containers through the frames. Returns dict(tracks=[[x, y]], colour=[name or None], info)."""
    last_cubes = []
    cent = None
    vel = None
    n_frames = 0
    jumps = 0.0
    min_sep = 9.0
    for f in frames:
        P = _container_xy(f)
        if cent is None:
            if len(P) < 60:
                cb = _cubes(f)
                if cb:
                    last_cubes = cb
                continue
            # containers appeared: one track per cube, plus tracks for unexplained container points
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
            cent = np.array(seeds, dtype=float)
            vel = np.zeros_like(cent)
            colours = [c[2] for c in last_cubes] + [None] * (len(seeds) - len(last_cubes))
            first = True
        else:
            first = False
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
        if not first:
            jumps = max(jumps, float(np.linalg.norm(new - cent, axis=1).max()))
            vel = 0.6 * (new - cent)
        cent = new
        n_frames += 1
        if len(cent) > 1:
            dd = np.linalg.norm(cent[:, None] - cent[None], axis=2) + np.eye(len(cent))
            min_sep = min(min_sep, float(dd.min()))
    if cent is None:
        return None
    return {"tracks": cent.tolist(), "colour": colours, "frames": n_frames, "max_jump": round(jumps, 4),
            "min_sep": round(min_sep, 4), "cubes": [[round(c[0], 3), round(c[1], 3), c[2]] for c in last_cubes]}


def _goal_colours(goal):
    """Ordered colour words of the goal (first mention order, no repeats)."""
    text = str(goal).lower()
    for ch in ",.;:!?()":
        text = text.replace(ch, " ")
    words = text.split()
    out = []
    for w in words:
        w2 = w[:-1] if w.endswith("s") and w[:-1] in COLOR_WORDS else w
        if w2 == "grey":
            w2 = "gray"
        if w2 == "magenta":
            w2 = "pink"
        if w2 in COLOR_WORDS and w2 not in out:
            out.append(w2)
    return out


def _plan(frames, goal):
    colours = _goal_colours(goal)
    demo = [f for f in frames if getattr(f, "phase", "exec") == "demo"]
    seq = demo + [frames[-1]] if demo else list(frames)
    tr = _track(seq)
    info = {"goal_colours": colours, "n_demo": len(demo)}
    if tr is None:
        info["error"] = "no containers tracked"
        return [], info
    tops = _top_faces(frames[-1], tr["tracks"])
    info.update({k: tr[k] for k in ("frames", "max_jump", "min_sep", "cubes")})
    info["n_tracks"] = len(tr["tracks"])
    cur = np.array(frames[-1].tcp[:2], dtype=float)
    targets = []
    for col in colours:
        group = []
        for k, c in enumerate(tr["colour"]):
            if c == col:
                t = tops[k] if tops[k] is not None else [tr["tracks"][k][0], tr["tracks"][k][1], 0.0]
                group.append([float(t[0]), float(t[1]), float(t[2])])
        # visit same-colour containers in nearest-neighbour order
        while group:
            d = [math.hypot(g[0] - cur[0], g[1] - cur[1]) for g in group]
            j = int(np.argmin(d))
            targets.append(group[j])
            cur = np.array(group[j][:2])
            group.pop(j)
    info["targets"] = [[round(t[0], 3), round(t[1], 3)] for t in targets]
    return targets, info


# ----------------------------------------------------------------------------------------------------------- decide

def _last_text(last):
    if last is None:
        return ""
    return str(last).lower().replace(" ", "")


def perceive_decide(obs, goal, memory, last):
    """First decision: track containers through the task video in world coordinates (front+wrist depth), assign
    each the colour of the cube it covered and list the containers to lift in goal order. Then pick each target;
    all but the last are put back down. A missed grasp is retried (up to 3 times) after re-perception."""
    frames = list(obs.frames)
    mem = dict(memory)
    targets = mem.get("targets")
    if targets is None:
        targets, info = _plan(frames, goal)
        mem["targets"] = targets
        mem["next_index"] = 0
        mem["attempts"] = 0
        mem["note"] = str(info)[:1500]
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
    if not targets:
        mem["pending"] = "hold"
        return {"memory": mem, "act": {"tool": "act_hold", "args": {"gripper": 1.0}}}
    if nxt >= len(targets):
        mem["pending"] = "hold"
        return {"memory": mem, "act": {"tool": "act_hold", "args": {"gripper": -1.0}}}
    t = targets[nxt]
    final = nxt == len(targets) - 1
    mem["pending"] = "pick"
    return {"memory": mem, "act": {"tool": "act_pick_container",
                                   "args": {"x": float(t[0]), "y": float(t[1]), "yaw": float(t[2]),
                                            "put_back": (not final)}}}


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


def act_hold(robot, gripper=1.0):
    """Hold the current pose for a few steps with the given gripper command (-1 keeps a grasp closed)."""
    _hold(robot, 10, -1.0 if gripper < 0 else 1.0)
    return {"held": True}

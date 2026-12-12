"""VideoUnmaskSwap (RoboMME-Plus) policy.

Video: cubes sit on the table, identical containers drop over them, then all containers wander around.
Perception uses the static FRONT camera + depth (world coordinates) for the whole video: cubes are detected in the
last cube-only frame, containers are tracked frame-to-frame by seeded k-means on their elevated top points, and each
container inherits the colour of the cube it covered. Execution lifts the containers hiding the requested colours in
goal order (all containers of a colour when several exist); every pick but the last is put back down.
"""

HOVER_Z = 0.20
TRANSIT_Z = 0.30
GRASP_Z = 0.063
RELEASE_Z = 0.068
TABLE_R = 0.40           # m, |x|,|y| bound of the workspace of interest
GRASP_OFFSET = (-0.006, 0.0)
TOP_BAND = 0.010
HUES = {"red": 0.0, "orange": 30.0, "yellow": 60.0, "green": 120.0, "cyan": 180.0, "blue": 240.0,
        "purple": 280.0, "pink": 320.0}
COLOR_WORDS = ("red", "orange", "yellow", "green", "cyan", "blue", "purple", "pink", "magenta", "violet",
               "white", "black", "gray", "grey")
ALIASES = {"magenta": "pink", "violet": "purple", "grey": "gray"}


# ----------------------------------------------------------------------------------------------- goal parsing
def _goal_colors(goal):
    """Ordered list of requested cube colours (order of first mention). A colour word counts when 'cube'/'block'
    follows within two words (so container colour words are ignored); fallback: any colour word."""
    text = str(goal).lower()
    for ch in ",.;:!?()":
        text = text.replace(ch, " ")
    words = text.split()
    strict, loose = [], []
    filler = ("and", "or", "the", "a", "an", "&")
    for i, w in enumerate(words):
        base = w[:-1] if (w.endswith("s") and w[:-1] in COLOR_WORDS) else w
        if base not in COLOR_WORDS:
            continue
        base = ALIASES.get(base, base)
        cube = False
        for n in words[i + 1:i + 7]:
            if n.startswith("cube") or n.startswith("block"):
                cube = True
                break
            nb = n[:-1] if (n.endswith("s") and n[:-1] in COLOR_WORDS) else n
            if nb not in COLOR_WORDS and n not in filler:
                break
        if cube and base not in strict:
            strict.append(base)
        if base not in loose:
            loose.append(base)
    return strict if strict else loose


# ----------------------------------------------------------------------------------------------- geometry
def _backproject(depth, K, E):
    H, W = depth.shape
    v, u = np.mgrid[0:H, 0:W]
    z = depth.astype(float) / 1000.0
    x = (u + 0.5 - K[0, 2]) * z / K[0, 0]
    y = (v + 0.5 - K[1, 2]) * z / K[1, 1]
    P = np.stack([x, y, z], -1)
    R = np.asarray(E, dtype=float)[:, :3]
    t = np.asarray(E, dtype=float)[:, 3]
    return (P - t) @ R


def _world(frame, view):
    depth = getattr(frame, view + "_depth", None)
    if depth is None:
        return None, None
    d = np.asarray(depth)
    if (d > 0).sum() < 100:
        return None, None
    W = _backproject(d, np.asarray(getattr(frame, view + "_K"), dtype=float),
                     np.asarray(getattr(frame, view + "_extrinsic"), dtype=float))
    return W, d > 0


def _elevated(W, valid, zlo, zhi=0.15):
    return valid & (np.abs(W[..., 0]) < TABLE_R) & (np.abs(W[..., 1]) < TABLE_R) & (W[..., 2] > zlo) & (W[..., 2] < zhi)


def _cc(P, r):
    """Euclidean connected components of 2-D points (radius r). Returns labels, count."""
    n = len(P)
    lab = -np.ones(n, dtype=int)
    k = 0
    for j in range(n):
        if lab[j] >= 0:
            continue
        stack = [j]
        lab[j] = k
        while stack:
            a = stack.pop()
            d = np.abs(P[:, 0] - P[a, 0]) + np.abs(P[:, 1] - P[a, 1])
            nb = np.nonzero((d < r) & (lab < 0))[0]
            lab[nb] = k
            stack.extend(nb.tolist())
        k += 1
    return lab, k


def _subsample(P, n):
    if len(P) <= n:
        return P
    step = int(math.ceil(len(P) / float(n)))
    return P[::step]


def _hue(rgb):
    r, g, b = [float(c) / 255.0 for c in rgb]
    mx, mn = max(r, g, b), min(r, g, b)
    if mx - mn < 1e-6:
        return 0.0, 0.0
    if mx == r:
        h = (60.0 * ((g - b) / (mx - mn))) % 360.0
    elif mx == g:
        h = 60.0 * ((b - r) / (mx - mn)) + 120.0
    else:
        h = 60.0 * ((r - g) / (mx - mn)) + 240.0
    return h, (mx - mn) / mx


def _color_name(rgb):
    h, s = _hue(rgb)
    if s < 0.25:
        v = max(rgb) / 255.0
        if v > 0.45:
            return "white"
        if v < 0.3:
            return "black"
        return "gray"
    best, bd = None, 1e9
    for name, hh in HUES.items():
        d = abs((h - hh + 180.0) % 360.0 - 180.0)
        if d < bd:
            best, bd = name, d
    return best


# ----------------------------------------------------------------------------------------------- video analysis
VIEWS = ("front", "wrist")
FG_MM = 8        # a pixel is foreground when it is this much closer than the pre-container background


def _pix_world(frame, view, mask):
    """World xyz of the pixels in mask (H x W bool) for one view."""
    d = np.asarray(getattr(frame, view + "_depth"))
    K = np.asarray(getattr(frame, view + "_K"), dtype=float)
    E = np.asarray(getattr(frame, view + "_extrinsic"), dtype=float)
    vs, us = np.nonzero(mask)
    z = d[vs, us].astype(float) / 1000.0
    x = (us + 0.5 - K[0, 2]) * z / K[0, 0]
    y = (vs + 0.5 - K[1, 2]) * z / K[1, 1]
    P = np.stack([x, y, z], -1)
    return (P - E[:, 3]) @ E[:, :3]


def _cube_clusters(frame, view, zmax):
    """Elevated blobs (cube candidates) in one view: list of (xy, median rgb of saturated px, n_px, top z)."""
    W, valid = _world(frame, view)
    if W is None:
        return []
    m = _elevated(W, valid, 0.004, 0.15)
    P = W[m]
    im = np.asarray(getattr(frame, view + "_rgb")).astype(int)[m]
    if len(P) < 5:
        return []
    tall = P[:, 2] > zmax
    if tall.any():
        # drop points on/against tall static scenery (pillars, robot) so adjacent cubes stay separate
        T = _subsample(P[tall][:, :2], 1500)
        keep = np.ones(len(P), dtype=bool)
        for a in range(0, len(P), 500):
            d = ((P[a:a + 500, None, :2] - T[None]) ** 2).sum(-1).min(1)
            keep[a:a + 500] = d > 0.008 ** 2
        keep &= ~tall
        P, im = P[keep], im[keep]
        if len(P) < 5:
            return []
    lab, k = _cc(P[:, :2], 0.01)
    out = []
    for c in range(k):
        s = lab == c
        if s.sum() < 5:
            continue
        Q = P[s]
        cols = im[s]
        sat = (cols.max(-1) - cols.min(-1)) > 60
        rgb = np.median(cols[sat], axis=0) if sat.sum() >= 3 else np.median(cols, axis=0)
        out.append((Q[:, :2].mean(0), rgb, int(s.sum()), float(Q[:, 2].max())))
    return out


def _cubes_fused(frame, zmax):
    """Cube list [(xy, colour)] merged over views (clusters within 3.5 cm are the same cube)."""
    allc = []
    for v in VIEWS:
        for xy, rgb, n, zt in _cube_clusters(frame, v, zmax):
            allc.append([xy, rgb, n])
    allc.sort(key=lambda t: -t[2])
    merged = []
    for xy, rgb, n in allc:
        for m in merged:
            if np.linalg.norm(m[0] - xy) < 0.035:
                break
        else:
            merged.append([xy, rgb, n])
    return [(m[0], _color_name(m[1])) for m in merged]


def _fg_points(frame, bg, zlo, zhi, per_view=1500):
    pts = []
    for v in VIEWS:
        if v not in bg:
            continue
        d = np.asarray(getattr(frame, v + "_depth")).astype(int)
        m = (d > 0) & ((bg[v] - d) > FG_MM)
        if m.sum() < 5:
            continue
        P = _pix_world(frame, v, m)
        P = P[(P[:, 2] > zlo) & (P[:, 2] < zhi) & (np.abs(P[:, 0]) < TABLE_R) & (np.abs(P[:, 1]) < TABLE_R)]
        if len(P):
            pts.append(_subsample(P, per_view))
    if not pts:
        return np.zeros((0, 3))
    return np.concatenate(pts, 0)


def _seeds_from(P, cubes):
    Q = _subsample(P, 2500)
    lab, k = _cc(Q[:, :2], 0.008)
    cents, sizes = [], []
    for c in range(k):
        s = lab == c
        if s.sum() >= 8:
            cents.append(Q[s][:, :2].mean(0))
            sizes.append(int(s.sum()))
    merged = []
    for c, n in sorted(zip(cents, sizes), key=lambda t: -t[1]):
        for m in merged:
            if np.linalg.norm(m[0] - c) < 0.03:
                m[0] = (m[0] * m[1] + c * n) / (m[1] + n)
                m[1] += n
                break
        else:
            merged.append([c, n])
    seeds = []
    if merged:
        big = max(mm[1] for mm in merged)
        seeds = [m[0] for m in merged if m[1] >= 0.15 * big]
    for xy, col in cubes:
        if not seeds or min(np.linalg.norm(s - xy) for s in seeds) > 0.035:
            seeds.append(np.array(xy, dtype=float))
    return np.array(seeds)


def _kstep(P, cent, iters=6, rad=0.04):
    c = cent.copy()
    cnt = np.zeros(len(c), dtype=int)
    for _ in range(iters):
        d = ((P[:, None, :] - c[None]) ** 2).sum(-1)
        lab = d.argmin(1)
        ok = d.min(1) < rad * rad
        newc = []
        for k in range(len(c)):
            s = (lab == k) & ok
            cnt[k] = int(s.sum())
            newc.append(P[s].mean(0) if s.sum() > 6 else c[k])
        c = np.array(newc)
    return c, cnt


def _band_points(frame, zlo, zhi, obstacle, per_view=1500):
    """Container-top points from both views without a background image (execution phase): elevated band, minus
    points within 1.2 cm of the static-obstacle footprint."""
    pts = []
    for v in VIEWS:
        W, valid = _world(frame, v)
        if W is None:
            continue
        P = W[_elevated(W, valid, zlo, zhi)]
        if len(P) == 0:
            continue
        P = _subsample(P, per_view * 2)
        if obstacle is not None and len(obstacle):
            keep = np.ones(len(P), dtype=bool)
            for s in range(0, len(P), 500):
                d = ((P[s:s + 500, None, :2] - obstacle[None]) ** 2).sum(-1).min(1)
                keep[s:s + 500] = d > 0.012 ** 2
            P = P[keep]
        if len(P):
            pts.append(_subsample(P, per_view))
    if not pts:
        return np.zeros((0, 3))
    return np.concatenate(pts, 0)


def _track_step(P, cent, vel):
    c, cnt = _kstep(P[:, :2], cent + vel)
    vel = np.clip(0.5 * vel + 0.5 * (c - cent), -0.01, 0.01)
    vel[cnt <= 6] = 0.0
    return c, vel, cnt


def _analyze_video(frames):
    """Track containers through the task video (front + wrist depth, background-subtracted against the last
    cube-only frame) and through any execution frames supplied. Returns (state dict, info)."""
    demo = [f for f in frames if getattr(f, "phase", "exec") == "demo"]
    execf = [f for f in frames if getattr(f, "phase", "exec") != "demo"]
    info = {"n_demo": len(demo)}
    if len(demo) < 5:
        return None, info
    views = [v for v in VIEWS if getattr(demo[0], v + "_depth", None) is not None]
    # container appearance = largest sudden jump of foreground pixels w.r.t. the first frame (front view)
    ref = np.asarray(demo[0].front_depth).astype(int)
    fgc = []
    for f in demo:
        d = np.asarray(f.front_depth).astype(int)
        fgc.append(int(((d > 0) & ((ref - d) > FG_MM)).sum()))
    fgc = np.array(fgc)
    jumps = np.diff(fgc)
    j = int(np.argmax(jumps))
    if jumps[j] < 200:
        info["error"] = "no container appearance"
        return None, info
    start = j + 1
    info["start"] = start
    pre = demo[start - 1]
    bg = {v: np.asarray(getattr(pre, v + "_depth")).astype(int) for v in views}
    P0 = _fg_points(demo[start], bg, 0.004, 0.3, per_view=4000)
    if len(P0) < 50:
        info["error"] = "no container points"
        return None, info
    h = float(np.percentile(P0[:, 2], 98))
    info["h"] = round(h, 3)
    cubes = _cubes_fused(pre, 0.75 * h)
    info["cubes"] = [[round(float(c[0][0]), 3), round(float(c[0][1]), 3), c[1]] for c in cubes]
    zlo, zhi = 0.55 * h, h + 0.015
    # static obstacle footprint: anything already standing in the container band before the containers appeared
    obs_pts = []
    for v in views:
        W, valid = _world(pre, v)
        if W is not None:
            Q = W[_elevated(W, valid, zlo, 0.15)]
            if len(Q):
                obs_pts.append(Q[:, :2])
    obstacle = _subsample(np.concatenate(obs_pts, 0), 300) if obs_pts else np.zeros((0, 2))
    P0 = _fg_points(demo[start], bg, zlo, zhi, per_view=4000)
    seeds = _seeds_from(P0, cubes)
    cent = seeds.copy()
    vel = np.zeros_like(cent)
    lost = 0
    for f in demo[start:]:
        P = _fg_points(f, bg, zlo, zhi)
        if len(P) < 20:
            continue
        cent, vel, cnt = _track_step(P, cent, vel)
        lost += int((cnt <= 6).sum())
    colors = [None] * len(cent)
    for xy, col in cubes:
        d = np.linalg.norm(seeds - xy, axis=1)
        k = int(d.argmin())
        if d[k] < 0.04:
            colors[k] = col
    state = {"tracks": cent, "vel": vel, "colors": colors, "obstacle": obstacle, "zband": [zlo, zhi]}
    still, moved = _track_exec(execf, state)
    info["n_containers"] = len(cent)
    info["lost"] = lost
    info["n_obstacle"] = len(obstacle)
    return state, info


def _track_exec(frames, state):
    """Continue tracking through execution frames (in place). Returns (# trailing still frames, max step)."""
    cent = np.asarray(state["tracks"], dtype=float)
    vel = np.asarray(state["vel"], dtype=float)
    obstacle = np.asarray(state["obstacle"], dtype=float).reshape(-1, 2)
    zlo, zhi = state["zband"]
    still = int(state.get("still", 0))
    mx = 0.0
    for f in frames:
        P = _band_points(f, zlo, zhi, obstacle)
        if len(P) < 20:
            continue
        c, vel, cnt = _track_step(P, cent, vel)
        step = float(np.linalg.norm(c - cent, axis=1).max())
        mx = max(mx, step)
        still = still + 1 if step < 0.0015 else 0
        cent = c
    state["tracks"], state["vel"], state["still"] = cent, vel, still
    return still, mx


def _plan_order(tracks, colors, want):
    """Ordered list of track indices to pick."""
    order = []
    last = None
    for col in want:
        idx = [k for k, c in enumerate(colors) if c == col and k not in order]
        while idx:
            if last is None:
                k = idx[0]
            else:
                k = min(idx, key=lambda j: math.hypot(tracks[j][0] - last[0], tracks[j][1] - last[1]))
            idx.remove(k)
            order.append(k)
            last = tracks[k]
    return order


def _plan_targets(frames, goal):
    """Offline helper: (targets [[x, y, 0]], info) from frames + goal."""
    want = _goal_colors(goal)
    st, info = _analyze_video(frames)
    info["want"] = want
    if st is None:
        return [], info
    info["colors"] = st["colors"]
    order = _plan_order(st["tracks"], st["colors"], want)
    return [[float(st["tracks"][k][0]), float(st["tracks"][k][1]), 0.0] for k in order], info


# ----------------------------------------------------------------------------------------------- local refinement
def _orientation(P2):
    best = None
    for a in range(0, 90, 2):
        r = math.radians(a)
        R = np.array([[math.cos(r), math.sin(r)], [-math.sin(r), math.cos(r)]])
        Q = P2 @ R.T
        ext = Q.max(0) - Q.min(0)
        area = ext[0] * ext[1]
        if best is None or area < best[0]:
            best = (area, a)
    a = best[1]
    if a > 45:
        a -= 90
    return math.radians(a)


def _locate_near(frame, x, y, radius=0.035, h=0.073, obstacle=None):
    """Container top-face centre/yaw from the wrist depth view near the expected (x, y). Only points in the
    container-top band [h - 1.2 cm, h + 0.8 cm] count, minus points next to the static-obstacle footprint."""
    W, valid = _world(frame, "wrist")
    if W is None:
        return None
    m = _elevated(W, valid, h - 0.012, h + 0.008)
    Q = W[m]
    if len(Q) < 20:
        return None
    Q = Q[np.linalg.norm(Q[:, :2] - np.array([x, y]), axis=1) < radius]
    if obstacle is not None and len(obstacle) and len(Q):
        ob = np.asarray(obstacle, dtype=float).reshape(-1, 2)
        d = ((Q[:, None, :2] - ob[None]) ** 2).sum(-1).min(1)
        Q = Q[d > 0.012 ** 2]
    if len(Q) < 20:
        return None
    zt = float(np.percentile(Q[:, 2], 99))
    top = Q[Q[:, 2] > zt - TOP_BAND]
    if len(top) < 15:
        return None
    xy = top[:, :2].mean(0)
    for _ in range(2):
        Q2 = top[np.linalg.norm(top[:, :2] - xy, axis=1) < 0.03]
        if len(Q2) >= 15:
            xy = Q2[:, :2].mean(0)
    Q2 = top[np.linalg.norm(top[:, :2] - xy, axis=1) < 0.03]
    if len(Q2) >= 15:
        top = Q2
    return [float(xy[0]), float(xy[1]), float(_orientation(top[:, :2])), zt, int(len(top))]


def _last_text(last):
    if last is None:
        return ""
    return str(last).lower().replace(" ", "").replace('"', "").replace("'", "")


def _to_list(a):
    return [[float(v) for v in row] for row in np.asarray(a, dtype=float).reshape(len(a), -1)] if len(a) else []


def perceive_decide(obs, goal, memory, last):
    """1st decision: track containers through the task video and the execution frames so far. While the containers
    are still moving (they keep shuffling after the video ends), hold still and keep tracking from the new frames.
    Once settled (30 still frames), lift the containers hiding the requested colours in goal order (all containers of a
    colour group, nearest-first); every pick but the last is put back. Missed grasps are retried (3 attempts)."""
    frames = list(obs.frames)
    mem = dict(memory)
    text = _last_text(last)
    if mem.get("tracks") is None:
        st, info = _analyze_video(frames)
        want = _goal_colors(goal)
        info["want"] = want
        mem["note"] = str(info)[:700]
        mem["next_index"] = 0
        mem["attempts"] = 0
        mem["waits"] = 0
        if st is None:
            mem["tracks"], mem["vel"], mem["colors"], mem["obstacle"] = [], [], [], []
            mem["zband"], mem["still"], mem["order"] = [0.04, 0.09], 0, []
        else:
            mem["tracks"], mem["vel"] = _to_list(st["tracks"]), _to_list(st["vel"])
            mem["colors"] = [c if c is not None else "none" for c in st["colors"]]
            mem["obstacle"] = [[round(p[0], 4), round(p[1], 4)] for p in _to_list(st["obstacle"])]
            mem["zband"] = [float(st["zband"][0]), float(st["zband"][1])]
            mem["still"] = int(st.get("still", 0))
            mem["order"] = []
    elif mem.get("pending") == "wait" and mem.get("tracks"):
        st = {"tracks": mem["tracks"], "vel": mem["vel"], "obstacle": mem["obstacle"] or [],
              "zband": mem["zband"], "still": mem.get("still") or 0}
        _track_exec(frames, st)
        mem["tracks"], mem["vel"], mem["still"] = _to_list(st["tracks"]), _to_list(st["vel"]), int(st["still"])
    tracks = mem.get("tracks") or []
    # still moving -> wait and keep tracking
    if tracks and not mem.get("order") and (mem.get("still") or 0) < 30 and (mem.get("waits") or 0) < 20:
        mem["waits"] = (mem.get("waits") or 0) + 1
        mem["pending"] = "wait"
        return {"memory": mem, "act": {"tool": "act_wait", "args": {"steps": 40}}}
    if tracks and not mem.get("order"):
        mem["order"] = _plan_order(tracks, mem["colors"], _goal_colors(goal))
        mem["targets"] = [[tracks[k][0], tracks[k][1], 0.0] for k in mem["order"]]
        mem["note"] = (str(mem.get("note") or "") + " | order=" + str(mem["order"]) + " waits=" +
                       str(mem.get("waits")))[:900]
    targets = mem.get("targets") or []
    nxt = mem.get("next_index") or 0
    attempts = mem.get("attempts") or 0
    if mem.get("pending") == "pick" and text:
        if "grasped:true" in text:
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
                                            "put_back": (not final),
                                            "h": float((mem.get("zband") or [0.04, 0.088])[1] - 0.015),
                                            "obstacle": mem.get("obstacle") or []}}}


# ----------------------------------------------------------------------------------------------- control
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
    """Equivalent square yaw (mod pi/2) closest to ref."""
    q = math.pi / 2
    return yaw + q * round((ref - yaw) / q)


def act_pick_container(robot, x, y, yaw, put_back=False, h=0.073, obstacle=None):
    """Hover above (x, y) at 0.2 m, refine the container centre/yaw from the wrist depth view, descend to grasp
    height, close, lift to 0.2 m. If put_back, lower it again, open and retreat to 0.15 m. Returns grasped flag."""
    x0, y0 = x, y
    cur = robot.now().tcp
    if math.hypot(cur[0] - x, cur[1] - y) > 0.03 and obstacle:
        # transit above tall scenery: rise, travel, then descend vertically to the hover pose
        _move(robot, [cur[0], cur[1], max(float(cur[2]), TRANSIT_Z)], float(cur[5]), 1.0, settle=5)
        _move(robot, [x, y, TRANSIT_Z], float(cur[5]), 1.0, max_lin=0.015, settle=5)
    _move(robot, [x, y, HOVER_Z], float(robot.now().tcp[5]), 1.0)
    refs = []
    grasp_z = GRASP_Z + (h - 0.073)
    release_z = RELEASE_Z + (h - 0.073)
    ref = _locate_near(robot.now(), x, y, h=h, obstacle=obstacle)
    if ref is not None and math.hypot(ref[0] - x, ref[1] - y) < 0.035:
        refs.append(ref)
        x, y = ref[0], ref[1]
        yaw = _yaw_near(ref[2], 0.0)
        _move(robot, [x, y, HOVER_Z], yaw, 1.0)
        ref2 = _locate_near(robot.now(), x, y, radius=0.03, h=h, obstacle=obstacle)
        if ref2 is not None and math.hypot(ref2[0] - x, ref2[1] - y) < 0.02:
            refs.append(ref2)
            x, y = ref2[0], ref2[1]
            yaw = _yaw_near(ref2[2], yaw)
    x = x + GRASP_OFFSET[0]
    y = y + GRASP_OFFSET[1]
    _move(robot, [x, y, HOVER_Z], yaw, 1.0)
    _move(robot, [x, y, grasp_z + 0.04], yaw, 1.0)
    _move(robot, [x, y, grasp_z], yaw, 1.0, max_lin=0.006, tol=0.002)
    f = _hold(robot, 15, -1.0)
    width = float(np.mean(f.fingers))
    info = {"x": round(x, 4), "y": round(y, 4), "yaw": round(yaw, 3), "x0": round(x0, 4), "y0": round(y0, 4),
            "refs": [[round(v, 4) for v in r[:4]] + [r[4]] for r in refs]}
    if width <= 0.004:
        _hold(robot, 8, 1.0)
        _move(robot, [x, y, HOVER_Z], yaw, 1.0)
        info.update({"grasped": False, "finger": width})
        return info
    _move(robot, [x, y, HOVER_Z], yaw, -1.0)
    f = _hold(robot, 10, -1.0)
    width2 = float(np.mean(f.fingers))
    if width2 < 0.004:
        _hold(robot, 8, 1.0)
        info.update({"grasped": False, "dropped": True, "finger": width2})
        return info
    if put_back:
        _move(robot, [x, y, release_z], yaw, -1.0, max_lin=0.01)
        _hold(robot, 12, 1.0)
        _move(robot, [x, y, 0.15], yaw, 1.0)
    info.update({"grasped": True, "finger": width2, "put_back": bool(put_back)})
    return info


def act_wait(robot, steps=40):
    """Hold the current pose with the gripper open for `steps` native steps (observation only)."""
    _hold(robot, int(max(1, min(steps, 200))), 1.0)
    return {"waited": int(steps)}


def act_hold(robot, gripper=1.0):
    """Hold the current pose for a few steps with the given gripper command (-1 keeps a grasp closed)."""
    _hold(robot, 10, -1.0 if gripper < 0 else 1.0)
    return {"held": True}

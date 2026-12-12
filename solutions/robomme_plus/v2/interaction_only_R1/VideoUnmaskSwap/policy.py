"""VideoUnmaskSwap (RoboMME-Plus) policy.

Video: cubes sit on the table, identical containers drop over them, then all containers wander around.
Perception uses the static FRONT camera + depth (world coordinates) for the whole video: cubes are detected in the
last cube-only frame, containers are tracked frame-to-frame by seeded k-means on their elevated top points, and each
container inherits the colour of the cube it covered. Execution lifts the containers hiding the requested colours in
goal order (all containers of a colour when several exist); every pick but the last is put back down.
"""

HOVER_Z = 0.20
GRASP_Z = 0.063
RELEASE_Z = 0.068
TABLE_R = 0.40           # m, |x|,|y| bound of the workspace of interest
GRASP_OFFSET = (-0.006, 0.0)
TOP_BAND = 0.010
HUES = {"red": 0.0, "orange": 30.0, "yellow": 60.0, "green": 120.0, "cyan": 180.0, "blue": 240.0,
        "purple": 280.0, "pink": 320.0}
COLOR_WORDS = ("red", "orange", "yellow", "green", "cyan", "blue", "purple", "pink", "magenta", "violet")
ALIASES = {"magenta": "pink", "violet": "purple"}


# ----------------------------------------------------------------------------------------------- goal parsing
def _goal_colors(goal):
    """Ordered list of requested colours (duplicates removed, order of first mention)."""
    text = str(goal).lower()
    for ch in ",.;:!?()":
        text = text.replace(ch, " ")
    words = text.split()
    out = []
    for w in words:
        base = w
        if base.endswith("s") and base[:-1] in COLOR_WORDS:
            base = base[:-1]
        if base in COLOR_WORDS:
            base = ALIASES.get(base, base)
            if base not in out:
                out.append(base)
    return out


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
        return "unknown"
    best, bd = None, 1e9
    for name, hh in HUES.items():
        d = abs((h - hh + 180.0) % 360.0 - 180.0)
        if d < bd:
            best, bd = name, d
    return best


# ----------------------------------------------------------------------------------------------- video analysis
def _cubes_in(frame):
    """Coloured cubes on the table: elevated, saturated blobs in the front view. Returns list of (xy, colour, n)."""
    W, valid = _world(frame, "front")
    if W is None:
        return []
    im = np.asarray(frame.front_rgb).astype(int)
    sat = (im.max(-1) - im.min(-1)) > 60
    m = _elevated(W, valid, 0.004) & sat
    P = W[m]
    cols = im[m]
    if len(P) < 10:
        return []
    lab, k = _cc(P[:, :2], 0.012)
    out = []
    for c in range(k):
        s = lab == c
        if s.sum() < 12:
            continue
        rgb = np.median(cols[s], axis=0)
        out.append((P[s][:, :2].mean(0), _color_name(rgb), int(s.sum())))
    return out


def _top_points(frame, zlo):
    W, valid = _world(frame, "front")
    if W is None:
        return np.zeros((0, 3))
    return W[_elevated(W, valid, zlo)]


def _container_seeds(P, cubes):
    """Initial container centres from the first container frame (top points P, Nx3)."""
    Q = _subsample(P, 1500)
    lab, k = _cc(Q[:, :2], 0.008)
    cents = []
    sizes = []
    for c in range(k):
        s = lab == c
        if s.sum() >= 8:
            cents.append(Q[s][:, :2].mean(0))
            sizes.append(int(s.sum()))
    # merge fragments closer than 3 cm
    merged = []
    for c, n in sorted(zip(cents, sizes), key=lambda t: -t[1]):
        for m in merged:
            if np.linalg.norm(m[0] - c) < 0.03:
                m[0] = (m[0] * m[1] + c * n) / (m[1] + n)
                m[1] += n
                break
        else:
            merged.append([c, n])
    seeds = [m[0] for m in merged if m[1] >= 0.2 * max(mm[1] for mm in merged)]
    # every cube must have a container above it: add the cube position if no seed is near
    for xy, col, n in cubes:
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


def _analyze_video(frames):
    """Returns dict(containers=[[x, y]], colors=[name|None], info) from the task video (front camera)."""
    demo = [f for f in frames if getattr(f, "phase", "exec") == "demo"]
    info = {"n_demo": len(demo)}
    if len(demo) < 5:
        return None, info
    # elevated point counts per frame (cheap: front depth only)
    counts = []
    hmax = []
    for f in demo:
        P = _top_points(f, 0.004)
        counts.append(len(P))
        hmax.append(float(np.percentile(P[:, 2], 98)) if len(P) > 20 else 0.0)
    counts = np.array(counts, dtype=float)
    hmax = np.array(hmax)
    base = max(counts[0], 1.0)
    start = None
    for i in range(1, len(demo)):
        if counts[i] > 1.8 * base + 100 and hmax[i] > hmax[0] + 0.01:
            start = i
            break
    if start is None:
        info["error"] = "no container appearance"
        return None, info
    cubes = _cubes_in(demo[start - 1])
    info["start"] = start
    info["cubes"] = [[round(float(c[0][0]), 3), round(float(c[0][1]), 3), c[1]] for c in cubes]
    h = float(np.median(hmax[start:start + 10]))
    zlo = max(0.02, 0.62 * h)
    info["h"] = round(h, 3)
    P0 = _top_points(demo[start], zlo)
    cent = _container_seeds(P0, cubes)
    vel = np.zeros_like(cent)
    min_cnt = 10 ** 6
    for f in demo[start:] + [f for f in frames if getattr(f, "phase", "exec") != "demo"][:1]:
        P = _top_points(f, zlo)
        if len(P) < 20:
            continue
        P = _subsample(P[:, :2], 2500)
        c, cnt = _kstep(P, cent + vel)
        vel = 0.5 * vel + 0.5 * (c - cent)
        vel = np.clip(vel, -0.01, 0.01)
        cent = c
        min_cnt = min(min_cnt, int(cnt.min()))
    # colour of each container: cube nearest to its seed (cubes stay inside their container)
    seeds = _container_seeds(P0, cubes)
    colors = [None] * len(cent)
    for xy, col, n in cubes:
        d = np.linalg.norm(seeds - xy, axis=1)
        k = int(d.argmin())
        if d[k] < 0.04 and len(seeds) == len(cent):
            colors[k] = col
    info["n_containers"] = len(cent)
    info["min_cnt"] = min_cnt
    return {"containers": [[float(c[0]), float(c[1])] for c in cent], "colors": colors}, info


def _plan_targets(frames, goal):
    want = _goal_colors(goal)
    res, info = _analyze_video(frames)
    info["want"] = want
    targets = []
    if res is None:
        return targets, info
    info["colors"] = res["colors"]
    used = set()
    last = None
    for col in want:
        idx = [k for k, c in enumerate(res["colors"]) if c == col and k not in used]
        # within a colour group go nearest-first from the previous pick
        while idx:
            if last is None:
                k = idx[0]
            else:
                k = min(idx, key=lambda j: math.hypot(res["containers"][j][0] - last[0],
                                                     res["containers"][j][1] - last[1]))
            idx.remove(k)
            used.add(k)
            xy = res["containers"][k]
            targets.append([xy[0], xy[1], 0.0])
            last = xy
    info["n_targets"] = len(targets)
    return targets, info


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


def _locate_near(frame, x, y, radius=0.035):
    """Container top-face centre/yaw from the wrist depth view near the expected (x, y)."""
    W, valid = _world(frame, "wrist")
    if W is None:
        return None
    m = _elevated(W, valid, 0.035, 0.12)
    Q = W[m]
    if len(Q) < 20:
        return None
    Q = Q[np.linalg.norm(Q[:, :2] - np.array([x, y]), axis=1) < radius]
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
    return str(last).lower().replace(" ", "")


# ----------------------------------------------------------------------------------------------- decision
def perceive_decide(obs, goal, memory, last):
    """First decision: analyse the task video (front camera tracking) and plan the ordered pick list. Then pick each
    target container; all but the last are put back. A missed grasp is retried (max 3 attempts per target)."""
    frames = list(obs.frames)
    mem = dict(memory)
    targets = mem.get("targets")
    if targets is None:
        targets, info = _plan_targets(frames, goal)
        mem["targets"] = targets
        mem["next_index"] = 0
        mem["attempts"] = 0
        mem["note"] = str(info)[:600]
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


def act_pick_container(robot, x, y, yaw, put_back=False):
    """Hover above (x, y) at 0.2 m, refine the container centre/yaw from the wrist depth view, descend to grasp
    height, close, lift to 0.2 m. If put_back, lower it again, open and retreat to 0.15 m. Returns grasped flag."""
    x0, y0 = x, y
    _move(robot, [x, y, HOVER_Z], float(robot.now().tcp[5]), 1.0)
    refs = []
    ref = _locate_near(robot.now(), x, y)
    if ref is not None and math.hypot(ref[0] - x, ref[1] - y) < 0.035:
        refs.append(ref)
        x, y = ref[0], ref[1]
        yaw = _yaw_near(ref[2], 0.0)
        _move(robot, [x, y, HOVER_Z], yaw, 1.0)
        ref2 = _locate_near(robot.now(), x, y, radius=0.03)
        if ref2 is not None and math.hypot(ref2[0] - x, ref2[1] - y) < 0.02:
            refs.append(ref2)
            x, y = ref2[0], ref2[1]
            yaw = _yaw_near(ref2[2], yaw)
    x = x + GRASP_OFFSET[0]
    y = y + GRASP_OFFSET[1]
    _move(robot, [x, y, HOVER_Z], yaw, 1.0)
    _move(robot, [x, y, GRASP_Z + 0.04], yaw, 1.0)
    _move(robot, [x, y, GRASP_Z], yaw, 1.0, max_lin=0.006, tol=0.002)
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
        _move(robot, [x, y, RELEASE_Z], yaw, -1.0, max_lin=0.01)
        _hold(robot, 12, 1.0)
        _move(robot, [x, y, 0.15], yaw, 1.0)
    info.update({"grasped": True, "finger": width2, "put_back": bool(put_back)})
    return info


def act_hold(robot, gripper=1.0):
    """Hold the current pose for a few steps with the given gripper command (-1 keeps a grasp closed)."""
    _hold(robot, 10, -1.0 if gripper < 0 else 1.0)
    return {"held": True}

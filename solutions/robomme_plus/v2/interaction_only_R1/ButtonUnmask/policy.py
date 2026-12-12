"""ButtonUnmask (RoboMME-Plus) policy.

Observed Plus timeline (training episode 0): no cubes at reset; a first set of coloured cubes
appears for ~30 steps and is then covered in one step by white containers; later a second set
appears and is covered too (plus empty decoy containers). Picking a container that does not hide
the requested cube ends the episode as a failure.

Strategy: watch from the start pose and memorize every coloured cube (hue class + world xy) in
every observed frame; when no cube has been visible for a quiet window, press the button; watch
again briefly; then lift the containers over the goal cubes in goal order (putting back all but
the last)."""

COLORS = ("red", "orange", "yellow", "green", "cyan", "blue", "purple", "pink")
COLOR_WORDS = {"red": "red", "orange": "orange", "yellow": "yellow", "green": "green",
               "cyan": "cyan", "teal": "cyan", "blue": "blue", "purple": "purple",
               "violet": "purple", "magenta": "pink", "pink": "pink"}
CUBE_Z_LO = 0.012           # cube top faces at z~0.03 (table at 0, button base 0.015 is white)
CUBE_Z_HI = 0.055
BIN_TOP_LO = 0.060          # container top surface is at z~0.071 m
BIN_TOP_HI = 0.09
BIN_RADIUS = 0.028
GRASP_DX = -0.0085
PRESS_DX = -0.0125
GRASP_Z = 0.063
HOVER_Z = 0.20
PRESS_HOVER_Z = 0.15
PRESS_Z = 0.010
DEFAULT_BUTTON = [-0.19, -0.017]
QUIET_STEPS = 60            # no visible cube for this many steps => reveal phase over
WATCH_MAX = 420


def _cloud(depth, K, E):
    """Back-project an aligned optical-axis depth image to world XYZ (H,W,3) and validity mask."""
    H, W = depth.shape
    v, u = np.mgrid[0:H, 0:W]
    z = depth.astype(float) / 1000.0
    x = (u + 0.5 - K[0][2]) / K[0][0] * z
    y = (v + 0.5 - K[1][2]) / K[1][1] * z
    pc = np.stack([x, y, z], -1)
    E = np.asarray(E, dtype=float)
    pw = (pc - E[:, 3]) @ E[:, :3]
    return pw, z > 0


def _hue_class(h):
    """Hue in degrees -> colour name."""
    if h < 15 or h >= 345:
        return "red"
    if h < 48:
        return "orange"
    if h < 75:
        return "yellow"
    if h < 165:
        return "green"
    if h < 200:
        return "cyan"
    if h < 255:
        return "blue"
    if h < 305:
        return "purple"
    return "pink"


def _cube_pixels(frame, cam="front"):
    """World points and hue (deg) of saturated pixels at cube height."""
    rgb = getattr(frame, cam + "_rgb").astype(float) / 255.0
    P, ok = _cloud(getattr(frame, cam + "_depth"), getattr(frame, cam + "_K"),
                   getattr(frame, cam + "_extrinsic"))
    mx = rgb.max(2)
    mn = rgb.min(2)
    s = (mx - mn) / np.maximum(mx, 1e-6)
    m = ok & (P[..., 2] > CUBE_Z_LO) & (P[..., 2] < CUBE_Z_HI) & (s > 0.45) & (mx > 0.25) \
        & (np.abs(P[..., 0]) < 0.5) & (np.abs(P[..., 1]) < 0.5)
    if int(m.sum()) == 0:
        return np.zeros((0, 3)), np.zeros(0)
    r, g, b = rgb[..., 0][m], rgb[..., 1][m], rgb[..., 2][m]
    mxm, mnm = mx[m], mn[m]
    d = np.maximum(mxm - mnm, 1e-6)
    h = np.where(mxm == r, ((g - b) / d) % 6.0,
                 np.where(mxm == g, (b - r) / d + 2.0, (r - g) / d + 4.0)) * 60.0
    return P[m], h


def _detect_cubes(frame, cam="front", min_pix=12):
    """List of [colour, x, y, npix] for coloured cube blobs visible in a frame."""
    pts, hue = _cube_pixels(frame, cam)
    out = []
    if len(pts) < min_pix:
        return out
    names = [_hue_class(float(x)) for x in hue]
    names = np.array(names)
    for c in COLORS:
        q = pts[names == c][:, :2]
        while len(q) >= min_pix:
            seed = np.median(q, 0)
            for _ in range(3):
                sel = np.linalg.norm(q - seed, axis=1) < 0.03
                if int(sel.sum()) == 0:
                    break
                seed = q[sel].mean(0)
            sel = np.linalg.norm(q - seed, axis=1) < 0.03
            n = int(sel.sum())
            if n >= min_pix:
                out.append([c, float(seed[0]), float(seed[1]), n])
            if n == 0:
                break
            q = q[~sel]
    return out


def _any_cube(frame):
    return len(_detect_cubes(frame, "front")) > 0


def _detect_button(frame):
    """World XY of the white button base (flat top at z~0.015) near the robot side of the table."""
    P, ok = _cloud(frame.front_depth, frame.front_K, frame.front_extrinsic)
    rgb = frame.front_rgb
    m = (rgb.min(2) > 170) & ok & (P[..., 2] > 0.004) & (P[..., 2] < 0.03) \
        & (P[..., 0] > -0.40) & (P[..., 0] < -0.06) & (np.abs(P[..., 1]) < 0.15)
    if int(m.sum()) < 15:
        return None
    q = P[m]
    zt = float(np.percentile(q[:, 2], 95))
    top = q[q[:, 2] > zt - 0.004]
    c = np.median(top[:, :2], 0)
    near = top[np.linalg.norm(top[:, :2] - c, axis=1) < 0.06]
    if len(near) < 10:
        near = top
    return [float(near[:, 0].mean()), float(near[:, 1].mean())]


def _rect_angle(xy):
    """Yaw (rad, in [-pi/4, pi/4)) of the minimum-area square fitting the points."""
    c = xy.mean(0)
    best = None
    for deg in range(0, 90):
        a = math.radians(deg)
        ca, sa = math.cos(a), math.sin(a)
        p0 = (xy[:, 0] - c[0]) * ca + (xy[:, 1] - c[1]) * sa
        p1 = -(xy[:, 0] - c[0]) * sa + (xy[:, 1] - c[1]) * ca
        e0 = np.percentile(p0, 97) - np.percentile(p0, 3)
        e1 = np.percentile(p1, 97) - np.percentile(p1, 3)
        area = e0 * e1
        if best is None or area < best[0]:
            best = (area, a)
    a = best[1]
    if a >= math.pi / 4:
        a -= math.pi / 2
    return a


def _bin_from_cloud(P, ok, guess, min_pts):
    """Mean-shift on container-top points around guess; returns (xy, yaw, npts) or None."""
    m = ok & (P[..., 2] > BIN_TOP_LO) & (P[..., 2] < BIN_TOP_HI)
    pts = P[m][:, :2]
    if len(pts) < min_pts:
        return None
    c = np.array(guess, dtype=float)
    sel = pts[np.linalg.norm(pts - c, axis=1) < 0.045]
    if len(sel) < min_pts:
        return None
    for radius in (0.04, 0.032, BIN_RADIUS, BIN_RADIUS):
        sel = pts[np.linalg.norm(pts - c, axis=1) < radius]
        if len(sel) < min_pts:
            return None
        c = sel.mean(0)
    sel = pts[np.linalg.norm(pts - c, axis=1) < BIN_RADIUS + 0.002]
    return [float(c[0]), float(c[1])], _rect_angle(sel), int(len(sel))


def _bin_front(frame, guess):
    P, ok = _cloud(frame.front_depth, frame.front_K, frame.front_extrinsic)
    return _bin_from_cloud(P, ok, guess, 25)


def _bin_wrist(frame, guess):
    P, ok = _cloud(frame.wrist_depth, frame.wrist_K, frame.wrist_extrinsic)
    return _bin_from_cloud(P, ok, guess, 150)


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _move(robot, target, grip, step=0.012, rstep=0.06, settle=40, tol=0.004):
    """Interpolate the TCP to target [x,y,z,yaw] with roll=pi, pitch=0, then settle."""
    f = robot.now()
    cur = np.array(f.tcp[:3], dtype=float)
    yaw0 = float(f.tcp[5])
    tgt = np.array(target[:3], dtype=float)
    dyaw = _wrap(float(target[3]) - yaw0)
    n = int(max(1, math.ceil(max(np.linalg.norm(tgt - cur) / step, abs(dyaw) / rstep))))
    for i in range(1, n + 1):
        s = i / n
        p = cur + (tgt - cur) * s
        robot.step(p[0], p[1], p[2], math.pi, 0.0, yaw0 + dyaw * s, grip)
    for _ in range(settle):
        f = robot.now()
        err = np.linalg.norm(np.array(f.tcp[:3]) - tgt)
        if err < tol and abs(_wrap(float(f.tcp[5]) - float(target[3]))) < 0.03:
            break
        robot.step(tgt[0], tgt[1], tgt[2], math.pi, 0.0, float(target[3]), grip)
    return robot.now()


def _hold(robot, grip, n):
    f = robot.now()
    t = f.tcp
    for _ in range(n):
        robot.step(t[0], t[1], t[2], math.pi, 0.0, t[5], grip)
    return robot.now()


def _words(goal):
    g = (goal or "").lower()
    w = ""
    for ch in g:
        w += ch if ch.isalpha() else " "
    return w.split()


def _parse_goal(goal):
    """Colours of the cubes whose containers must be picked, in goal order."""
    ws = _words(goal)
    found = []
    for i, w in enumerate(ws):
        if w == "hiding" or w == "covering" or w == "hides" or w == "covers":
            for v in ws[i + 1:i + 6]:
                if v in COLOR_WORDS:
                    found.append(COLOR_WORDS[v])
                    break
    if not found:
        found = [COLOR_WORDS[v] for v in ws if v in COLOR_WORDS]
    return found


def _merge_cubes(cubes, dets):
    """cubes: list of [colour, x, y, npix]. Keep one entry per colour (first sighting), refined by
    larger nearby observations; a far same-colour blob is kept as an extra entry."""
    for d in dets:
        hit = False
        for c in cubes:
            if c[0] == d[0] and math.hypot(c[1] - d[1], c[2] - d[2]) < 0.04:
                hit = True
                if d[3] > c[3]:
                    c[1], c[2], c[3] = d[1], d[2], d[3]
                break
        if not hit:
            cubes.append([d[0], d[1], d[2], d[3]])
    return cubes


def act_watch(robot, min_steps=0, quiet=QUIET_STEPS, max_steps=WATCH_MAX, no_sight_max=150):
    """Hold the current pose (gripper open) and watch the front camera. Returns once at least
    min_steps passed, a cube was seen and none has been visible for `quiet` consecutive steps;
    or after no_sight_max steps without any cube; or after max_steps. Reports counts of steps with visible cubes."""
    f = robot.now()
    t = [float(v) for v in f.tcp]
    seen = 0
    since = 0
    n = 0
    events = 0
    prev = _any_cube(f)
    while n < max_steps:
        f = robot.step(t[0], t[1], t[2], math.pi, 0.0, t[5], 1.0)
        n += 1
        vis = _any_cube(f)
        if vis != prev:
            events += 1
        prev = vis
        if vis:
            seen += 1
            since = 0
        else:
            since += 1
        if seen > 0 and n >= min_steps and since >= quiet:
            break
        if seen == 0 and n >= max(min_steps, no_sight_max):
            break
    return {"watched": n, "visible_steps": seen, "changes": events, "quiet": since}


def act_press_button(robot, x, y):
    """Close the gripper above the button base centre (x,y), push down until blocked, rise again."""
    yaw = 0.0
    px, py = x + PRESS_DX, y
    _move(robot, [px, py, PRESS_HOVER_Z, yaw], 1.0)
    _hold(robot, -1.0, 8)
    last_z = robot.now().tcp[2]
    stall = 0
    z = float(last_z)
    for _ in range(80):
        z = max(PRESS_Z, z - 0.008)
        f = robot.step(px, py, z, math.pi, 0.0, yaw, -1.0)
        tz = float(f.tcp[2])
        if tz < 0.035 and abs(tz - last_z) < 0.0015:
            stall += 1
        else:
            stall = 0
        last_z = tz
        if stall >= 3 or (z <= PRESS_Z and tz < 0.03):
            break
    _hold(robot, -1.0, 6)
    bottom = float(robot.now().tcp[2])
    _move(robot, [px, py, PRESS_HOVER_Z, yaw], -1.0)
    _hold(robot, 1.0, 8)
    return {"pressed": True, "bottom_z": bottom}


def act_pick_container(robot, x, y, put_back=False):
    """Lift the container covering world point (x,y). Measures the container top in the
    front view, hovers, refines centre/yaw with the wrist view, descends, grasps and lifts.
    put_back=True lowers it again and releases (used before a further pick)."""
    guess = [float(x), float(y)]
    est = _bin_front(robot.now(), guess)
    src = "front"
    if est is None:
        est = (guess, 0.0, 0)
        src = "cube_only"
    xy, yaw, npts = est
    _move(robot, [xy[0] + GRASP_DX, xy[1], HOVER_Z, yaw], 1.0)
    if npts < 60:
        for _ in range(2):
            w = _bin_wrist(robot.now(), xy)
            if w is None or np.linalg.norm(np.array(w[0]) - np.array(guess)) > 0.04:
                break
            xy, yaw = w[0], w[1]
            src = "wrist"
            _move(robot, [xy[0] + GRASP_DX, xy[1], HOVER_Z, yaw], 1.0, settle=15)
    gx, gy = xy[0] + GRASP_DX, xy[1]
    _move(robot, [gx, gy, GRASP_Z + 0.03, yaw], 1.0, step=0.01)
    _move(robot, [gx, gy, GRASP_Z, yaw], 1.0, step=0.005, settle=20)
    f = _hold(robot, -1.0, 12)
    width = float(np.sum(f.fingers))
    held = width > 0.01
    _move(robot, [gx, gy, HOVER_Z, yaw], -1.0, step=0.01, settle=10)
    f = robot.now()
    width2 = float(np.sum(f.fingers))
    held = held and width2 > 0.01
    if put_back and held:
        _move(robot, [gx, gy, GRASP_Z + 0.007, yaw], -1.0, step=0.01, settle=10)
        _hold(robot, 1.0, 10)
        _move(robot, [gx, gy, PRESS_HOVER_Z, yaw], 1.0, step=0.01, settle=5)
    elif not held:
        _hold(robot, 1.0, 8)
    return {"held": bool(held), "finger_width": width2, "xy": xy,
            "yaw": yaw, "source": src}


def act_observe(robot):
    """Hold the current pose with an open gripper for a few steps."""
    _hold(robot, 1.0, 5)
    return {"observed": True}


FIELDS = ("stage", "targets", "cube_colors", "cube_positions", "button", "next_index",
          "retries", "notes")


def perceive_decide(obs, goal, memory, last):
    """State machine: watch (memorize every coloured cube in every frame) -> press button ->
    short watch -> pick each goal container in goal order (put back all but the last)."""
    mem = {k: memory.get(k) for k in FIELDS}
    if mem["targets"] is None:
        mem["targets"] = _parse_goal(goal)
    cubes = [[c, float(p[0]), float(p[1]), int(p[2]) if len(p) > 2 else 0]
             for c, p in zip(mem["cube_colors"] or [], mem["cube_positions"] or [])]
    frames = list(obs.frames)
    if mem["button"] is None:
        b = _detect_button(frames[0])
        mem["button"] = b if b is not None else list(DEFAULT_BUTTON)
    for fr in frames:
        cubes = _merge_cubes(cubes, _detect_cubes(fr, "front"))
    mem["cube_colors"] = [c[0] for c in cubes]
    mem["cube_positions"] = [[c[1], c[2], c[3]] for c in cubes]
    stage = mem["stage"]
    if stage is None:
        mem["stage"] = "watch"
        mem["next_index"] = 0
        mem["retries"] = 0
        return {"memory": mem, "act": {"tool": "act_watch", "args": {"min_steps": 30}}}
    if stage == "watch":
        mem["stage"] = "press"
        bx, by = mem["button"]
        return {"memory": mem, "act": {"tool": "act_press_button", "args": {"x": bx, "y": by}}}
    if stage == "press":
        mem["stage"] = "settle"
        return {"memory": mem, "act": {"tool": "act_watch",
                                       "args": {"min_steps": 0, "quiet": 25, "max_steps": 300,
                                                "no_sight_max": 25}}}
    targets = mem["targets"] or []
    i = int(mem["next_index"] or 0)
    lt = str(last) if last is not None else ""
    if stage == "pick" and "held" in lt:
        if '"held": true' in lt:
            i += 1
            mem["retries"] = 0
        else:
            mem["retries"] = int(mem["retries"] or 0) + 1
            if mem["retries"] > 2:
                i += 1
                mem["retries"] = 0
        mem["next_index"] = i
    mem["stage"] = "pick"
    if i >= len(targets):
        mem["notes"] = "all targets attempted"
        return {"memory": mem, "act": {"tool": "act_observe", "args": {}}}
    c = targets[i]
    pos = None
    for cc in cubes:
        if cc[0] == c:
            pos = [cc[1], cc[2]]
            break
    if pos is None:
        mem["notes"] = "cube " + c + " not seen"
        return {"memory": mem, "act": {"tool": "act_observe", "args": {}}}
    put_back = i < len(targets) - 1
    return {"memory": mem, "act": {"tool": "act_pick_container",
                                   "args": {"x": float(pos[0]), "y": float(pos[1]),
                                            "put_back": put_back}}}

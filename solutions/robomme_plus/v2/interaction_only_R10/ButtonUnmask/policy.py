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
CUBE_Z_LO = 0.022           # cube top faces at z~0.030-0.035; button base top z~0.015 (may be coloured)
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
DEFAULT_BUTTON = [-0.17, 0.0]
BUTTON_EXCLUDE = 0.05       # coloured blobs this close to the button centre are the button base
QUIET_STEPS = 60            # no visible cube for this many steps => reveal phase over
WATCH_MAX = 420
WATCH_POSE = [-0.10, 0.03, 0.40]   # wrist camera (90 deg FOV, looking down) sees the table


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


def _detect_cubes(frame, cam="front", min_pix=12, button=None):
    """List of [colour, x, y, npix] for coloured cube blobs visible in a frame (blobs within
    BUTTON_EXCLUDE of the button centre are ignored)."""
    pts, hue = _cube_pixels(frame, cam)
    out = []
    if button is not None and len(pts):
        keep = np.hypot(pts[:, 0] - button[0], pts[:, 1] - button[1]) > BUTTON_EXCLUDE
        pts, hue = pts[keep], hue[keep]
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


def _any_cube(frame, button=None):
    """True when a coloured cube is visible in the front or wrist camera."""
    if len(_detect_cubes(frame, "front", 12, button)) > 0:
        return True
    return len(_detect_cubes(frame, "wrist", 40, button)) > 0


def _detect_button(frame):
    """World XY of the button cap centre from an early frame (before containers exist): the cap
    top is the only low structure at z~0.033 near the robot side; colour is not used because the
    base colour varies. Falls back to the base top (z~0.015)."""
    P, ok = _cloud(frame.front_depth, frame.front_K, frame.front_extrinsic)
    rgb = frame.front_rgb.astype(float) / 255.0
    mx = rgb.max(2)
    s = (mx - rgb.min(2)) / np.maximum(mx, 1e-6)
    region = ok & (P[..., 0] > -0.45) & (P[..., 0] < 0.05) & (np.abs(P[..., 1]) < 0.35)
    for lo, hi, sat_ok in ((0.027, 0.04, False), (0.011, 0.021, True)):
        m = region & (P[..., 2] > lo) & (P[..., 2] < hi)
        if not sat_ok:
            m = m & (s < 0.45)
        q = P[m][:, :2]
        if len(q) < 15:
            continue
        c = np.median(q, 0)
        for _ in range(4):
            sel = q[np.linalg.norm(q - c, axis=1) < 0.04]
            if len(sel) < 10:
                break
            c = sel.mean(0)
        if len(sel) >= 10:
            return [float(c[0]), float(c[1])]
    return None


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
    """Goal colours in pick order. A colour preceded by "all"/"every"/"each" in its clause (e.g.
    "all containers hiding green cubes") is returned as "all:green" meaning every cube of that
    colour. "hiding the red and blue cubes" yields both colours."""
    ws = _words(goal)
    found = []
    skip = ("the", "a", "an", "and", "or", "both", "two", "three")
    for i, w in enumerate(ws):
        if w in ("hiding", "covering", "hides", "covers", "conceals", "concealing", "over"):
            clause = ws[max(0, i - 4):i]
            every = ("all" in clause) or ("every" in clause) or ("each" in clause)
            got = []
            j = i + 1
            while j < len(ws) and j < i + 10:
                v = ws[j]
                if v in COLOR_WORDS:
                    got.append(("all:" if every else "") + COLOR_WORDS[v])
                elif v in skip:
                    pass
                else:
                    break
                j += 1
            found.extend(got)
    if not found:
        found = [COLOR_WORDS[v] for v in ws if v in COLOR_WORDS]
    return found


def _containers(frame):
    """Container-top clusters [x, y, npts] from the front and wrist depth (tops z~0.071);
    clusters under tall structures (pillar occluder, arm) are dropped."""
    pts = []
    tall = []
    for cam in ("front", "wrist"):
        P, ok = _cloud(getattr(frame, cam + "_depth"), getattr(frame, cam + "_K"),
                       getattr(frame, cam + "_extrinsic"))
        tq = P[ok & (P[..., 2] > 0.10) & (P[..., 2] < 0.32) & (np.abs(P[..., 0]) < 0.5)
               & (np.abs(P[..., 1]) < 0.5)][:, :2]
        if len(tq):
            tall.append(tq[::max(1, len(tq) // 3000)])
        m = ok & (P[..., 2] > BIN_TOP_LO) & (P[..., 2] < BIN_TOP_HI) & (np.abs(P[..., 0]) < 0.5) \
            & (np.abs(P[..., 1]) < 0.5)
        q = P[m][:, :2]
        if cam == "wrist" and len(q) > 4000:
            q = q[::max(1, len(q) // 4000)]
        if len(q):
            pts.append(q)
    if not pts:
        return []
    q = np.concatenate(pts, 0)
    out = []
    while len(q) >= 15:
        c = q[0]
        for _ in range(4):
            sel = np.linalg.norm(q - c, axis=1) < 0.03
            c = q[sel].mean(0)
        sel = np.linalg.norm(q - c, axis=1) < 0.03
        n = int(sel.sum())
        hi = 0
        for tq in tall:
            hi += int((np.linalg.norm(tq - c, axis=1) < 0.03).sum())
        if n >= 15 and hi < 10:
            out.append([float(c[0]), float(c[1]), n])
        if n == 0:
            q = q[1:]
        else:
            q = q[~sel]
    return out


def _plan(targets, cubes, containers=None):
    """Expand goal targets to concrete cube instances: list of [colour, x, y, source].
    If a target colour was never seen, fall back to a container that does not cover any
    memorized cube (a guess; source "guess")."""
    out = []
    used = set()
    taken = []
    for t in targets:
        every = t.startswith("all:")
        c = t[4:] if every else t
        n0 = len(out)
        for k, cc in enumerate(cubes):
            if cc[0] == c and k not in used:
                out.append([c, cc[1], cc[2], "seen"])
                used.add(k)
                if not every:
                    break
        if len(out) == n0 and containers:
            for b in containers:
                near = min([math.hypot(b[0] - cc[1], b[1] - cc[2]) for cc in cubes] + [1.0])
                again = min([math.hypot(b[0] - p[0], b[1] - p[1]) for p in taken] + [1.0])
                if near > 0.035 and again > 0.035:
                    out.append([c, b[0], b[1], "guess"])
                    taken.append([b[0], b[1]])
                    break
    return out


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


def act_watch(robot, min_steps=0, quiet=QUIET_STEPS, max_steps=WATCH_MAX, no_sight_max=150,
              bx=None, by=None):
    """Hold the current pose (gripper open) and watch the front camera. Returns once at least
    min_steps passed, a cube was seen and none has been visible for `quiet` consecutive steps;
    or after no_sight_max steps without any cube; or after max_steps. Reports counts of steps with visible cubes."""
    f = robot.now()
    t = [float(v) for v in f.tcp]
    seen = 0
    since = 0
    n = 0
    events = 0
    button = [bx, by] if bx is not None and by is not None else None
    prev = _any_cube(f, button)
    while n < max_steps:
        f = robot.step(t[0], t[1], t[2], math.pi, 0.0, t[5], 1.0)
        n += 1
        vis = _any_cube(f, button)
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


def act_press_button(robot, x, y, wait_cover=True, seen_steps=8, latest_start=50, fast=0.025):
    """Watch-and-press. Move (slowly) to a high pose over the button cap (x,y) where the wrist
    camera sees the whole table; if wait_cover, wait there until a first set of cubes has been
    visible for seen_steps steps, or was covered again, or frame step >= latest_start; then descend
    fast with the gripper closed, push the cap down until blocked, and rise fast to a high central
    watch pose (so later reveals are seen from above by the wrist camera)."""
    yaw = 0.0
    high = [x, y, 0.45, yaw]
    _move(robot, high, 1.0, step=0.012, settle=5, tol=0.01)
    seen = False
    waited = 0
    if wait_cover:
        nseen = 0
        while int(robot.now().step) < latest_start:
            vis = _any_cube(robot.now(), [x, y])
            if vis:
                seen = True
                nseen += 1
                if nseen >= seen_steps:
                    break
            elif seen:
                break
            robot.step(x, y, 0.45, math.pi, 0.0, yaw, 1.0)
            waited += 1
    start_step = int(robot.now().step)
    _move(robot, [x, y, 0.06, yaw], -1.0, step=fast, settle=4, tol=0.01)
    last_z = float(robot.now().tcp[2])
    stall = 0
    z = last_z
    contact = None
    for _ in range(60):
        z = max(PRESS_Z, z - 0.006)
        f = robot.step(x, y, z, math.pi, 0.0, yaw, -1.0)
        tz = float(f.tcp[2])
        if tz < 0.04 and abs(tz - last_z) < 0.0015:
            stall += 1
            if contact is None:
                contact = int(f.step)
        else:
            stall = 0
        last_z = tz
        if stall >= 3 or (z <= PRESS_Z and tz < 0.03):
            break
    _hold(robot, -1.0, 4)
    bottom = float(robot.now().tcp[2])
    _move(robot, [x, y, 0.12, yaw], -1.0, step=fast, settle=0)
    _move(robot, [WATCH_POSE[0], WATCH_POSE[1], WATCH_POSE[2], yaw], 1.0, step=fast, settle=8,
          tol=0.01)
    return {"pressed": True, "bottom_z": bottom, "first_set_seen": seen, "waited": waited,
            "descent_start_step": start_step, "contact_step": contact,
            "end_step": int(robot.now().step)}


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


FIELDS = ("stage", "targets", "cube_colors", "cube_positions", "button", "last_seen_step",
          "plan_colors", "plan_positions", "next_index", "retries", "notes")


def perceive_decide(obs, goal, memory, last):
    """State machine: (1) act_press_button: watch the first reveal from a high pose, then press the
    button cap (the Plus episode fails if it is not pressed by ~step 88) and rise to a high watch
    pose; (2) watch until no cube has been visible for QUIET_STEPS; (3) pick each goal container
    in goal order (put back all but the last). Every frame of every action is scanned (front and
    wrist cameras) to memorize cube colour + xy before the containers cover them."""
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
        dets = _detect_cubes(fr, "front", 12, mem["button"])
        wd = [[d[0], d[1], d[2], 1] for d in _detect_cubes(fr, "wrist", 40, mem["button"])]
        if dets or wd:
            mem["last_seen_step"] = int(fr.step)
        cubes = _merge_cubes(cubes, dets)
        cubes = _merge_cubes(cubes, wd)
    mem["cube_colors"] = [c[0] for c in cubes]
    mem["cube_positions"] = [[c[1], c[2], c[3]] for c in cubes]
    stage = mem["stage"]
    cur = int(obs.current.step)
    if stage is None:
        mem["stage"] = "press"
        mem["next_index"] = 0
        mem["retries"] = 0
        bx, by = mem["button"]
        return {"memory": mem, "act": {"tool": "act_press_button", "args": {"x": bx, "y": by}}}
    if stage == "press":
        mem["stage"] = "watch"
        ls = mem["last_seen_step"]
        if ls is None:
            return {"memory": mem, "act": {"tool": "act_watch",
                                           "args": {"min_steps": 0, "bx": mem["button"][0],
                                                    "by": mem["button"][1]}}}
        need = QUIET_STEPS - (cur - int(ls))
        if need > 0:
            return {"memory": mem, "act": {"tool": "act_watch",
                                           "args": {"min_steps": need, "quiet": need,
                                                    "no_sight_max": need,
                                                    "bx": mem["button"][0],
                                                    "by": mem["button"][1]}}}
        stage = "watch"
    if stage == "watch" and mem["plan_colors"] is None:
        conts = None
        need_guess = [t for t in (mem["targets"] or [])
                      if not any(cc[0] == t.replace("all:", "") for cc in cubes)]
        if need_guess:
            conts = _containers(obs.current)
        plan = _plan(mem["targets"] or [], cubes, conts)
        mem["plan_colors"] = [p[0] for p in plan]
        mem["plan_positions"] = [[p[1], p[2]] for p in plan]
        mem["notes"] = "plan " + ",".join(p[0] + "/" + p[3] for p in plan) + \
            " from targets " + ",".join(mem["targets"] or [])
    pcs = mem["plan_colors"] or []
    pps = mem["plan_positions"] or []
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
    if i >= len(pcs):
        mem["notes"] = (mem["notes"] or "") + "; all targets attempted"
        return {"memory": mem, "act": {"tool": "act_observe", "args": {}}}
    pos = pps[i]
    put_back = i < len(pcs) - 1
    return {"memory": mem, "act": {"tool": "act_pick_container",
                                   "args": {"x": float(pos[0]), "y": float(pos[1]),
                                            "put_back": put_back}}}

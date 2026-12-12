"""VideoUnmask (RoboMME-Plus) policy.

Instruction video: cubes appear a few at a time (goal colours plus distractor
colours, possibly several cubes of one colour) and are covered by white
containers; extra empty containers and tall occluding pillars may be present.
Cubes are detected in BOTH the front and the wrist camera (depth -> world),
accumulated as colour instances over the whole video. At execution start the
containers are localised (wrist camera looks down from high up), every goal cube
instance is bound to its covering container, and the goal containers are picked
in the stated order, each put back down except the very last one.
"""

COLORS = ("red", "orange", "yellow", "green", "blue", "purple", "pink", "cyan", "black")
GRASP_X_OFFSET = -0.006      # container rect-centre -> TCP offset (regular policy; grasps worked R001/R002)
GRASP_DEPTH = 0.015          # TCP below container top when closing
SAFE_Z = 0.20                # transfer height
RETREAT_Z = 0.145            # height after putting a container back down
ROLL, PITCH = math.pi, 0.0
MISS_WIDTH = 0.008           # finger width below this after closing = empty grasp
TABLE_LIMIT = 0.35
CONT_ZMIN, CONT_ZMAX = 0.045, 0.12   # container points (observed top ~0.073 m)
TOP_ZMIN, TOP_ZMAX = 0.06, 0.09      # container top-face band for centres
TALL_Z = 0.095                       # anything above this near a cluster = pillar / robot
CUBE_ZMIN, CUBE_ZMAX = 0.008, 0.06   # cube band (observed top ~0.034 m)
SAME_CUBE = 0.03                     # same-colour detections closer than this = one cube
BIND_DIST = 0.05                     # cube -> covering container max distance


# ---------------------------------------------------------------- goal parsing
def _goal_plan(goal):
    """Ordered list of (colour, want_all) for every colour mention in the goal.
    want_all is True when the clause says 'all ...' / plural 'cubes'."""
    text = str(goal).lower()
    found = []
    for c in COLORS:
        start = 0
        while True:
            i = text.find(c, start)
            if i < 0:
                break
            found.append((i, c))
            start = i + 1
    found.sort()
    plan = []
    for k, (i, c) in enumerate(found):
        prev_end = found[k - 1][0] + len(found[k - 1][1]) if k > 0 else 0
        before = text[prev_end:i]
        after = text[i + len(c):i + len(c) + 8]
        want_all = (" all " in " " + before + " ") or after.strip().startswith("cubes")
        plan.append((c, bool(want_all)))
    return plan


# ---------------------------------------------------------------- geometry
def _cloud(frame, cam):
    """HxWx3 world points from `cam` depth/calibration, plus validity mask."""
    depth = getattr(frame, cam + "_depth", None)
    K = getattr(frame, cam + "_K", None)
    E = getattr(frame, cam + "_extrinsic", None)
    if depth is None or K is None or E is None:
        return None, None
    K = np.asarray(K, dtype=float)
    E = np.asarray(E, dtype=float)
    H, W = depth.shape
    v, u = np.mgrid[0:H, 0:W]
    d = depth.astype(float) / 1000.0
    x = (u + 0.5 - K[0, 2]) * d / K[0, 0]
    y = (v + 0.5 - K[1, 2]) * d / K[1, 1]
    pc = np.stack([x, y, d], -1).reshape(-1, 3)
    w = (pc - E[:, 3]) @ E[:, :3]
    return w.reshape(H, W, 3), d > 0


def _clusters(xy, radius, min_pts):
    """Greedy clustering of 2-D points (seed = densest remaining point)."""
    out = []
    if len(xy) == 0:
        return out
    alive = np.ones(len(xy), dtype=bool)
    d2 = ((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1)
    near = d2 < radius * radius
    while alive.any():
        counts = (near & alive[None, :]).sum(1)
        counts[~alive] = -1
        s = int(np.argmax(counts))
        if counts[s] < min_pts:
            break
        members = np.nonzero(near[s] & alive)[0]
        c = xy[members].mean(0)
        members = np.nonzero(alive & (np.hypot(xy[:, 0] - c[0], xy[:, 1] - c[1]) < radius))[0]
        if len(members) == 0:
            break
        alive[members] = False
        out.append(members)
    return out


def _sub(a, b, cap):
    if len(a) > cap:
        st = int(math.ceil(len(a) / float(cap)))
        return a[::st], (b[::st] if b is not None else None)
    return a, b


def _hue_name(rgb):
    """Colour name of a mean RGB triple (None for white/grey)."""
    r, g, b = [float(v) for v in rgb]
    mx, mn = max(r, g, b), min(r, g, b)
    if mx < 70 and (mx - mn) < 25:
        return "black"
    if mx < 40 or (mx - mn) < 0.35 * mx:
        return None
    d = mx - mn
    if mx == r:
        h = (60.0 * (g - b) / d) % 360.0
    elif mx == g:
        h = 60.0 * (b - r) / d + 120.0
    else:
        h = 60.0 * (r - g) / d + 240.0
    if h < 15 or h >= 345:
        return "red"
    if h < 52:   # observed orange cube hue 41-46 under flickering light, yellow ~60
        return "orange"
    if h < 72:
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


def _cubes_in(frame, cam):
    """[(colour, x, y, npix)] for coloured / black cubes seen by `cam`."""
    w, valid = _cloud(frame, cam)
    rgb = getattr(frame, cam + "_rgb", None)
    if w is None or rgb is None:
        return []
    z = w[..., 2]
    rgb = rgb.astype(np.int32)
    mx, mn = rgb.max(-1), rgb.min(-1)
    band = valid & (z > CUBE_ZMIN) & (z < CUBE_ZMAX) & (np.abs(w[..., 0]) < 0.4) & (np.abs(w[..., 1]) < 0.4)
    tops = w[valid & (z > TOP_ZMIN) & (z < TOP_ZMAX)][:, :2]
    tops, _ = _sub(tops, None, 3000)
    out = []
    for kind in ("colour", "dark"):
        if kind == "colour":
            m = band & ((mx - mn) > 60)
        else:
            m = band & (mx < 70) & ((mx - mn) < 25)
        if m.sum() < 5:
            continue
        pts, cols = _sub(w[m][:, :2], rgb[m], 2500)
        for idx in _clusters(pts, 0.025, 15):
            name = _hue_name(cols[idx].mean(0))
            if name is None or (kind == "dark") != (name == "black"):
                continue
            c = pts[idx].mean(0)
            if len(tops) and (np.hypot(tops[:, 0] - c[0], tops[:, 1] - c[1]) < 0.025).sum() > 10:
                continue  # under / against a container top: shading or partly covered
            out.append((name, float(c[0]), float(c[1]), int(len(idx))))
    return out


def _video_cubes(frames, stride=2):
    """Cube instances over the instruction video: list of [colour, x, y, npix]."""
    demo = [f for f in frames if f.phase == "demo"]
    picks = list(range(0, len(demo), stride))
    if demo and picks[-1] != len(demo) - 1:
        picks.append(len(demo) - 1)
    inst = []
    for k in picks:
        for cam in ("wrist", "front"):
            for (name, x, y, n) in _cubes_in(demo[k], cam):
                hit = None
                for e in inst:
                    if e[0] == name and math.hypot(e[1] - x, e[2] - y) < SAME_CUBE:
                        hit = e
                        break
                if hit is None:
                    inst.append([name, x, y, n])
                elif n > hit[3]:
                    hit[1], hit[2], hit[3] = x, y, n
    return inst


def _containers_in(frame, cam):
    """Container centres [[x, y, npts]] seen by `cam` (pillars rejected)."""
    w, valid = _cloud(frame, cam)
    if w is None:
        return []
    z = w[..., 2]
    inside = valid & (np.abs(w[..., 0]) < 0.4) & (np.abs(w[..., 1]) < 0.4)
    km = inside & (z > TOP_ZMIN) & (z < TOP_ZMAX)
    if km.sum() < 15:
        return []
    tall = w[inside & (z > TALL_Z)][:, :2]
    tall, _ = _sub(tall, None, 4000)
    pts, _ = _sub(w[km][:, :2], None, 2500)
    out = []
    for idx in _clusters(pts, 0.035, 15):
        c = pts[idx].mean(0)
        if len(tall) and (np.hypot(tall[:, 0] - c[0], tall[:, 1] - c[1]) < 0.03).sum() > 8:
            continue
        out.append([float(c[0]), float(c[1]), int(len(idx))])
    return out


def _all_containers(frame):
    """Merge wrist + front container centres (wrist preferred when duplicated)."""
    res = []
    for cam in ("wrist", "front"):
        for c in _containers_in(frame, cam):
            if all(math.hypot(c[0] - r[0], c[1] - r[1]) > 0.04 for r in res):
                res.append(c)
    return res


def _rect_fit(xy):
    """Minimum-area rectangle: (angle in [0, pi/2), centre xy, side lengths)."""
    mean = xy.mean(0)
    q = xy - mean
    best = None
    for deg in range(0, 90):
        a = math.radians(deg)
        c, s = math.cos(a), math.sin(a)
        Rm = np.array([[c, -s], [s, c]])
        r = q @ Rm
        lo, hi = r.min(0), r.max(0)
        area = (hi[0] - lo[0]) * (hi[1] - lo[1])
        if best is None or area < best[0]:
            mid = ((lo + hi) / 2.0) @ Rm.T + mean
            best = (area, a, mid, hi - lo)
    a0 = best[1]
    for k in range(-10, 11):
        a = a0 + math.radians(k * 0.1)
        c, s = math.cos(a), math.sin(a)
        Rm = np.array([[c, -s], [s, c]])
        r = q @ Rm
        lo, hi = r.min(0), r.max(0)
        area = (hi[0] - lo[0]) * (hi[1] - lo[1])
        if area < best[0]:
            mid = ((lo + hi) / 2.0) @ Rm.T + mean
            best = (area, a, mid, hi - lo)
    return best[1], best[2], best[3]


def _wrap_quarter(a):
    """Map an angle to (-pi/4, pi/4] (square container symmetry)."""
    return (a + math.pi / 4) % (math.pi / 2) - math.pi / 4


def _near_yaw(a, ref):
    """Equivalent of a (mod pi/2) closest to ref."""
    return ref + _wrap_quarter(a - ref)


def _container_near(frame, xy, cam):
    """Container top-face pose near xy from `cam`: [x, y, ztop, yaw, npts] or None."""
    w, valid = _cloud(frame, cam)
    if w is None:
        return None
    p = w[valid]
    p = p[(p[:, 2] > CONT_ZMIN) & (p[:, 2] < CONT_ZMAX)]
    centre = np.array(xy, dtype=float)
    result = None
    for rad in (0.04, 0.032, 0.03):
        sel = p[np.hypot(p[:, 0] - centre[0], p[:, 1] - centre[1]) < rad]
        if len(sel) < 25:
            return result
        ztop = float(np.percentile(sel[:, 2], 95))
        top = sel[sel[:, 2] > ztop - 0.008]
        if len(top) < 20:
            return result
        ang, mid, sides = _rect_fit(top[:, :2])
        centre = mid
        result = [float(mid[0]), float(mid[1]), ztop, float(_wrap_quarter(ang)), int(len(top))]
    return result


def _best_pose(frame, xy):
    """Container pose near xy, preferring the camera that sees more top points."""
    best = None
    for cam in ("wrist", "front"):
        r = _container_near(frame, xy, cam)
        if r is not None and (best is None or r[4] > best[4]):
            best = r
    return best


# ---------------------------------------------------------------- planning
def perceive_scene(obs, goal):
    """Goal plan, cube instances from the video, current containers, and the
    ordered list of container targets [x, y, ztop, yaw, colour]."""
    plan = _goal_plan(goal)
    cubes = _video_cubes(obs.frames)
    cur = obs.current
    if not cubes:  # no video: cubes may still be visible now
        for cam in ("wrist", "front"):
            for (name, x, y, n) in _cubes_in(cur, cam):
                cubes.append([name, x, y, n])
    conts = _all_containers(cur)
    used_cubes = set()
    tcp = np.asarray(cur.tcp, dtype=float)
    pos = [float(tcp[0]), float(tcp[1])]
    targets = []
    for (colour, want_all) in plan:
        cand = [i for i, e in enumerate(cubes) if e[0] == colour and i not in used_cubes]
        if not cand:
            cand = [i for i, e in enumerate(cubes) if e[0] == colour]
        group = []
        while cand:
            cand.sort(key=lambda i: math.hypot(cubes[i][1] - pos[0], cubes[i][2] - pos[1]))
            i = cand.pop(0)
            group.append(i)
            pos = [cubes[i][1], cubes[i][2]]
            if not want_all:
                break
        for i in group:
            used_cubes.add(i)
            xy = [cubes[i][1], cubes[i][2]]
            best, bd = None, 1e9
            for c in conts:
                d = math.hypot(c[0] - xy[0], c[1] - xy[1])
                if d < bd:
                    best, bd = c, d
            if best is not None and bd < BIND_DIST:
                xy = best[:2]
            pose = _best_pose(cur, xy)
            if pose is None:
                pose = [xy[0], xy[1], 0.073, 0.0, 0]
            if any(math.hypot(pose[0] - t[0], pose[1] - t[1]) < 0.03 for t in targets):
                continue  # same container twice in a row-free plan
            targets.append([pose[0], pose[1], pose[2], pose[3], colour])
    return {"plan": plan, "cubes": cubes, "containers": conts, "targets": targets}


def perceive_decide(obs, goal, memory, last):
    """Plan once at execution start; then pick each target in order, putting
    back all but the last; retry a missed grasp a little lower (max 3)."""
    mem = dict(memory)
    for k in ("colors", "targets", "yaws", "stage", "attempts", "status"):
        mem.setdefault(k, None)
    if mem["targets"] is None:
        scene = perceive_scene(obs, goal)
        tg = scene["targets"]
        if not tg:
            c = scene["containers"]
            tg = [[c[0][0], c[0][1], 0.073, 0.0, "?"]] if c else [[0.0, 0.0, 0.073, 0.0, "?"]]
        mem["colors"] = [t[4] for t in tg]
        mem["targets"] = [[round(t[0], 4), round(t[1], 4), round(t[2], 4)] for t in tg]
        mem["yaws"] = ",".join("%.4f" % t[3] for t in tg)
        mem["stage"] = 0
        mem["attempts"] = 0
        mem["status"] = "planned"
    elif last is not None:
        text = str(last).lower().replace("'", '"').replace(" ", "")
        grasped = '"grasped":true' in text
        if mem["status"] == "picking":
            if grasped:
                mem["stage"] = int(mem["stage"]) + 1
                mem["attempts"] = 0
            else:
                mem["attempts"] = int(mem["attempts"]) + 1
                if mem["attempts"] > 3:
                    mem["stage"] = int(mem["stage"]) + 1
                    mem["attempts"] = 0
    n = len(mem["targets"])
    stage = int(mem["stage"])
    if stage >= n:
        mem["status"] = "done"
        return {"memory": mem, "act": {"tool": "act_hold", "args": {"steps": 30}}}
    t = mem["targets"][stage]
    yaw = float(str(mem["yaws"]).split(",")[stage])
    mem["status"] = "picking"
    args = {"cx": float(t[0]), "cy": float(t[1]), "z_top": float(t[2]),
            "yaw": yaw, "put_back": stage < n - 1,
            "extra_depth": min(0.01, 0.005 * int(mem["attempts"]))}
    return {"memory": mem, "act": {"tool": "act_pick_container", "args": args}}


# ---------------------------------------------------------------- control
def _go(robot, x, y, z, yaw, grip, speed=0.01, yaw_speed=0.05, settle=20, tol=0.004):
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
        robot.step(x, y, z, ROLL, PITCH, yaw, grip)
    return robot.now()


def _hold(robot, grip, steps, pose=None):
    t = list(robot.now().tcp) if pose is None else list(pose)
    for _ in range(steps):
        robot.step(t[0], t[1], t[2], ROLL, PITCH, t[5], grip)
    return robot.now()


def act_pick_container(robot, cx, cy, z_top, yaw, put_back=False, extra_depth=0.0):
    """Open, move above container centre (cx, cy) at transfer height, re-localise
    the container in the wrist view from there, descend to z_top - 0.015 -
    extra_depth (TCP offset GRASP_X_OFFSET in x), close, lift. If put_back,
    lower it again, release and retreat. Returns grasped (finger width check)."""
    cx = float(np.clip(cx, -TABLE_LIMIT, TABLE_LIMIT))
    cy = float(np.clip(cy, -TABLE_LIMIT, TABLE_LIMIT))
    f = robot.now()
    if float(f.tcp[2]) < SAFE_Z - 0.02:
        _go(robot, f.tcp[0], f.tcp[1], SAFE_Z, f.tcp[5], 1.0, settle=5)
    _go(robot, cx + GRASP_X_OFFSET, cy, SAFE_Z, yaw, 1.0, speed=0.016, settle=10)
    refined = False
    pose = _container_near(robot.now(), [cx, cy], "wrist")
    if pose is not None and math.hypot(pose[0] - cx, pose[1] - cy) < 0.03 and pose[4] >= 60:
        cx, cy, z_top = pose[0], pose[1], pose[2]
        yaw = _near_yaw(pose[3], yaw)
        refined = True
    x, y = cx + GRASP_X_OFFSET, cy
    zg = float(max(0.04, z_top - GRASP_DEPTH - extra_depth))
    _go(robot, x, y, zg + 0.04, yaw, 1.0, speed=0.01)
    _go(robot, x, y, zg, yaw, 1.0, speed=0.005, settle=25, tol=0.003)
    f = _hold(robot, -1.0, 15, [x, y, zg, 0, 0, yaw])
    width_closed = float(np.mean(f.fingers))
    grasped = width_closed > MISS_WIDTH
    info = {"cx": round(cx, 4), "cy": round(cy, 4), "yaw": round(yaw, 4), "refined": refined}
    if not grasped:
        _hold(robot, 1.0, 10, [x, y, zg, 0, 0, yaw])
        _go(robot, x, y, SAFE_Z, yaw, 1.0, speed=0.012, settle=5)
        info.update({"grasped": False, "width": width_closed, "z_grasp": zg})
        return info
    f = _go(robot, x, y, SAFE_Z, yaw, -1.0, speed=0.01, settle=10)
    width_lift = float(np.mean(f.fingers))
    grasped = width_lift > MISS_WIDTH
    if grasped and put_back:
        _go(robot, x, y, zg + 0.005, yaw, -1.0, speed=0.01, settle=15)
        _hold(robot, 1.0, 12, [x, y, zg + 0.005, 0, 0, yaw])
        _go(robot, x, y, RETREAT_Z, yaw, 1.0, speed=0.01, settle=5)
    elif grasped:
        _hold(robot, -1.0, 10, [x, y, SAFE_Z, 0, 0, yaw])
    info.update({"grasped": bool(grasped), "width": width_lift, "z_grasp": zg, "put_back": bool(put_back)})
    return info


def act_hold(robot, steps=30):
    """Hold the current pose and gripper state for `steps` control steps."""
    f = robot.now()
    grip = -1.0 if float(np.mean(f.fingers)) < 0.03 else 1.0
    _hold(robot, grip, int(max(1, min(steps, 200))))
    return {"held": int(steps)}

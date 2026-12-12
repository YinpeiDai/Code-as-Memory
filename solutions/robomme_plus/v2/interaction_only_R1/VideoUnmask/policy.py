"""VideoUnmask (RoboMME-Plus) policy: in the instruction video cubes appear a few
at a time (including distractor colours) and are covered one after another by
white containers. Remember where each goal-colour cube was last seen, follow the
container that covered it through the remaining video, then pick the goal
containers in the stated order (putting each back down except the last)."""

COLORS = ("red", "orange", "yellow", "green", "blue", "purple", "pink", "cyan")
GRASP_X_OFFSET = -0.006      # rect-centre -> TCP offset carried over from the regular policy
GRASP_DEPTH = 0.015          # TCP below container top when closing
SAFE_Z = 0.20                # transfer height
RETREAT_Z = 0.145            # height after putting a container back down
ROLL, PITCH = math.pi, 0.0
MISS_WIDTH = 0.008           # finger width below this after closing = empty grasp
TABLE_LIMIT = 0.35
CONT_ZMIN, CONT_ZMAX = 0.045, 0.12   # container top band (observed top ~0.073 m)
CONT_TOP_ZMIN = 0.06                 # top-face band used for container centres
CUBE_ZMIN, CUBE_ZMAX = 0.008, 0.06   # cube band (observed top ~0.034 m)


def _goal_colors(goal):
    """Colours in the order they are mentioned in the goal text."""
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
    return [c for _, c in found]


def _hue_name(rgb):
    """Colour name of a mean RGB triple (None for unsaturated)."""
    r, g, b = [float(v) for v in rgb]
    mx, mn = max(r, g, b), min(r, g, b)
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
    if h < 42:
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


def _world_cloud(frame):
    """HxWx3 world points from front depth and calibration, plus validity mask."""
    depth = getattr(frame, "front_depth", None)
    if depth is None:
        return None, None
    K = np.asarray(frame.front_K, dtype=float)
    E = np.asarray(frame.front_extrinsic, dtype=float)
    H, W = depth.shape
    v, u = np.mgrid[0:H, 0:W]
    d = depth.astype(float) / 1000.0
    x = (u + 0.5 - K[0, 2]) * d / K[0, 0]
    y = (v + 0.5 - K[1, 2]) * d / K[1, 1]
    pc = np.stack([x, y, d], -1).reshape(-1, 3)
    w = (pc - E[:, 3]) @ E[:, :3]
    return w.reshape(H, W, 3), d > 0


def _clusters(xy, radius, min_pts):
    """Greedy clustering of 2-D points: repeatedly seed at the densest remaining
    point and take everything within `radius`. Returns list of index arrays."""
    out = []
    if len(xy) == 0:
        return out
    if len(xy) > 3000:
        xy = xy  # caller subsamples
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


def _scene_objects(frame):
    """Cubes {colour: [x, y, npix]} and container centres [[x, y], ...] in one frame."""
    w, valid = _world_cloud(frame)
    cubes, conts = {}, []
    if w is None:
        return cubes, conts
    z = w[..., 2]
    inside = valid & (np.abs(w[..., 0]) < 0.4) & (np.abs(w[..., 1]) < 0.4)
    rgb = frame.front_rgb.astype(np.int32)
    sat = rgb.max(-1) - rgb.min(-1)
    cm = inside & (z > CUBE_ZMIN) & (z < CUBE_ZMAX) & (sat > 60)
    if cm.sum() >= 5:
        pts = w[cm][:, :2]
        cols = rgb[cm]
        if len(pts) > 2500:
            sel = np.arange(0, len(pts), int(math.ceil(len(pts) / 2500.0)))
            pts, cols = pts[sel], cols[sel]
        for idx in _clusters(pts, 0.025, 5):
            name = _hue_name(cols[idx].mean(0))
            if name is None:
                continue
            c = pts[idx].mean(0)
            if name not in cubes or len(idx) > cubes[name][2]:
                cubes[name] = [float(c[0]), float(c[1]), int(len(idx))]
    km = inside & (z > CONT_TOP_ZMIN) & (z < CONT_ZMAX)
    if km.sum() >= 20:
        pts = w[km][:, :2]
        if len(pts) > 2500:
            pts = pts[:: int(math.ceil(len(pts) / 2500.0))]
        for idx in _clusters(pts, 0.035, 15):
            c = pts[idx].mean(0)
            conts.append([float(c[0]), float(c[1])])
    return cubes, conts


def _nearest(points, xy):
    best, bd = None, 1e9
    for p in points:
        d = math.hypot(p[0] - xy[0], p[1] - xy[1])
        if d < bd:
            best, bd = p, d
    return best, bd


def _track_video(frames, colors, stride=2):
    """Follow each goal colour: cube position while visible, then the container
    that covers it (nearest-neighbour tracking through later video frames)."""
    demo = [f for f in frames if f.phase == "demo"]
    if not demo:
        return {}
    picks = list(range(0, len(demo), stride))
    if picks[-1] != len(demo) - 1:
        picks.append(len(demo) - 1)
    track = {}   # colour -> {"xy": [x, y], "mode": "cube"/"container"}
    for k in picks:
        cubes, conts = _scene_objects(demo[k])
        for c in colors:
            if c in cubes:
                track[c] = {"xy": cubes[c][:2], "mode": "cube"}
                continue
            if c not in track:
                continue
            t = track[c]
            near, d = _nearest(conts, t["xy"])
            if near is None:
                continue
            lim = 0.035 if t["mode"] == "cube" else 0.05
            if d < lim:
                t["xy"] = near[:2]
                t["mode"] = "container"
    return {c: track[c]["xy"] for c in track}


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


def _container_near(frame, xy):
    """Container top-face pose near xy: [x, y, ztop, yaw, npoints] or None."""
    w, valid = _world_cloud(frame)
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


def perceive_scene(obs, goal):
    """Ordered goal colours, their tracked XY from the video, and the covering
    container pose in the latest frame."""
    colors = _goal_colors(goal)
    track = _track_video(obs.frames, colors)
    cur_cubes, cur_conts = _scene_objects(obs.current)
    targets = []
    for c in colors:
        xy = track.get(c)
        if xy is None and c in cur_cubes:
            xy = cur_cubes[c][:2]
        if xy is None:
            targets.append(None)
            continue
        near, d = _nearest(cur_conts, xy)
        if near is not None and d < 0.05:
            xy = near
        cont = _container_near(obs.current, xy)
        if cont is None:
            targets.append([xy[0], xy[1], 0.074, 0.0])
        else:
            targets.append(cont[:4])
    return {"colors": colors, "track": track, "targets": targets, "containers": cur_conts}


def perceive_decide(obs, goal, memory, last):
    """Plan once from the instruction video and first execution frame, then pick
    each goal container in order; retry a missed grasp a little lower."""
    mem = dict(memory)
    for k in ("colors", "targets", "yaws", "stage", "attempts", "status"):
        mem.setdefault(k, None)
    if mem["targets"] is None:
        scene = perceive_scene(obs, goal)
        tg = list(scene["targets"])
        used = [t for t in tg if t is not None]
        spare = [c for c in scene["containers"]
                 if all(math.hypot(c[0] - u[0], c[1] - u[1]) > 0.03 for u in used)]
        for i in range(len(tg)):
            if tg[i] is None:
                if spare:
                    s = spare.pop(0)
                    tg[i] = [s[0], s[1], 0.074, 0.0]
                elif used:
                    tg[i] = used[0]
                else:
                    tg[i] = [0.0, 0.0, 0.074, 0.0]
        if not tg:
            tg = [[0.0, 0.0, 0.074, 0.0]]
        mem["colors"] = scene["colors"]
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
    t = list(mem["targets"][stage])
    yaw = float(str(mem["yaws"]).split(",")[stage])
    # refine against the latest view (container may have shifted after a put-back)
    if stage > 0 or int(mem["attempts"]) > 0:
        cont = _container_near(obs.current, t[:2])
        if cont is not None and math.hypot(cont[0] - t[0], cont[1] - t[1]) < 0.03:
            t = [cont[0], cont[1], cont[2]]
            yaw = cont[3]
    mem["status"] = "picking"
    args = {"x": float(t[0]) + GRASP_X_OFFSET, "y": float(t[1]), "z_top": float(t[2]),
            "yaw": yaw, "put_back": stage < n - 1,
            "extra_depth": min(0.01, 0.005 * int(mem["attempts"]))}
    return {"memory": mem, "act": {"tool": "act_pick_container", "args": args}}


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


def act_pick_container(robot, x, y, z_top, yaw, put_back=False, extra_depth=0.0):
    """Open, move above (x, y) at transfer height with gripper yaw `yaw`, descend
    to z_top - 0.015 - extra_depth, close, lift. If put_back, lower it again,
    release and retreat. Returns grasped (finger width check) and widths."""
    x = float(np.clip(x, -TABLE_LIMIT, TABLE_LIMIT))
    y = float(np.clip(y, -TABLE_LIMIT, TABLE_LIMIT))
    zg = float(max(0.04, z_top - GRASP_DEPTH - extra_depth))
    f = robot.now()
    if float(f.tcp[2]) < SAFE_Z - 0.02:
        _go(robot, f.tcp[0], f.tcp[1], SAFE_Z, f.tcp[5], 1.0, settle=5)
    _go(robot, x, y, SAFE_Z, yaw, 1.0, speed=0.012)
    _go(robot, x, y, zg + 0.04, yaw, 1.0, speed=0.01)
    _go(robot, x, y, zg, yaw, 1.0, speed=0.005, settle=25, tol=0.003)
    f = _hold(robot, -1.0, 15, [x, y, zg, 0, 0, yaw])
    width_closed = float(np.mean(f.fingers))
    grasped = width_closed > MISS_WIDTH
    if not grasped:
        _hold(robot, 1.0, 10, [x, y, zg, 0, 0, yaw])
        _go(robot, x, y, SAFE_Z, yaw, 1.0, speed=0.012, settle=5)
        return {"grasped": False, "width": width_closed, "z_grasp": zg}
    f = _go(robot, x, y, SAFE_Z, yaw, -1.0, speed=0.01, settle=10)
    width_lift = float(np.mean(f.fingers))
    grasped = width_lift > MISS_WIDTH
    if grasped and put_back:
        _go(robot, x, y, zg + 0.005, yaw, -1.0, speed=0.01, settle=15)
        _hold(robot, 1.0, 12, [x, y, zg + 0.005, 0, 0, yaw])
        _go(robot, x, y, RETREAT_Z, yaw, 1.0, speed=0.01, settle=5)
    elif grasped:
        _hold(robot, -1.0, 10, [x, y, SAFE_Z, 0, 0, yaw])
    return {"grasped": bool(grasped), "width": width_lift, "z_grasp": zg, "put_back": bool(put_back)}


def act_hold(robot, steps=30):
    """Hold the current pose and gripper state for `steps` control steps."""
    f = robot.now()
    grip = -1.0 if float(np.mean(f.fingers)) < 0.03 else 1.0
    _hold(robot, grip, int(max(1, min(steps, 200))))
    return {"held": int(steps)}

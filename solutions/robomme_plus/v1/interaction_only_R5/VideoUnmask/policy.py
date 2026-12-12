"""VideoUnmask policy: remember where each coloured cube was in the instruction
video, then pick up the container that now covers it (and, for two-target goals,
put the first container back down before picking the second)."""

COLORS = ("red", "orange", "yellow", "green", "cyan", "blue", "purple", "pink")
# hue windows (degrees) measured from video cubes in R001/R002: red 0, orange 41,
# yellow 60, green 120, blue 240, purple 283; others are assumptions.
HUE_BINS = {"red": [(0, 15), (345, 361)], "orange": [(22, 50)], "yellow": [(52, 72)],
            "green": [(85, 160)], "cyan": [(170, 200)], "blue": [(205, 258)],
            "purple": [(262, 305)], "pink": [(310, 342)]}
NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "both": 2}
GRASP_X_OFFSET = -0.006      # rect-centre -> expert TCP offset (demo median, metres)
GRASP_DEPTH = 0.015          # TCP below container top when closing
SAFE_Z = 0.20                # transfer height used by the expert
RETREAT_Z = 0.145            # height after putting a container back down
ROLL, PITCH = math.pi, 0.0
MISS_WIDTH = 0.008           # finger width below this after closing = empty grasp
TABLE_LIMIT = 0.35
CUBE_Z = (0.008, 0.06)       # cube surface heights above the table (containers top ~0.072)
MIN_CUBE_PIX = 8


def _goal_requests(goal):
    """Ordered [colour, count] requests from the goal; count -1 means 'all'.

    "the container hiding the green cube" -> 1; "all containers hiding blue
    cubes" -> all; "two containers hiding red cubes" -> 2; plural without a
    number -> all."""
    text = str(goal).lower().replace(",", " , ").replace(".", " . ")
    words = text.split()
    out = []
    for i, w in enumerate(words):
        if w not in COLORS:
            continue
        if i > 0 and words[i - 1] in ("light", "dark"):
            pass
        nxt = words[i + 1] if i + 1 < len(words) else ""
        prev = words[max(0, i - 6):i]
        count = 1
        if "all" in prev or "every" in prev or "each" in prev:
            count = -1
        else:
            for p in prev:
                if p in NUMBER_WORDS:
                    count = NUMBER_WORDS[p]
            if count == 1 and nxt.endswith("s") and nxt not in ("is", "was"):
                count = -1
        out.append([w, count])
    return out


def _goal_colors(goal):
    return [c for c, _ in _goal_requests(goal)]


def _hsv(rgb):
    x = rgb.astype(float) / 255.0
    mx = x.max(-1)
    mn = x.min(-1)
    d = mx - mn
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    dd = np.where(d > 1e-6, d, 1.0)
    h = np.where(mx == r, ((g - b) / dd) % 6, np.where(mx == g, (b - r) / dd + 2, (r - g) / dd + 4)) * 60.0
    s = np.where(mx > 0, d / np.where(mx > 0, mx, 1.0), 0.0)
    return np.where(d > 1e-6, h, -1.0), s, mx


def _color_mask(rgb, color):
    h, s, v = _hsv(rgb)
    m = np.zeros(h.shape, dtype=bool)
    for lo, hi in HUE_BINS.get(color, []):
        m |= (h >= lo) & (h < hi)
    return m & (s > 0.45) & (v > 0.2)


def _world_cloud(frame, cam="front"):
    """HxWx3 world points from a camera's depth and calibration, plus validity mask."""
    depth = getattr(frame, cam + "_depth", None)
    if depth is None:
        return None, None
    K = np.asarray(getattr(frame, cam + "_K"), dtype=float)
    E = np.asarray(getattr(frame, cam + "_extrinsic"), dtype=float)
    H, W = depth.shape
    v, u = np.mgrid[0:H, 0:W]
    d = depth.astype(float) / 1000.0
    x = (u + 0.5 - K[0, 2]) * d / K[0, 0]
    y = (v + 0.5 - K[1, 2]) * d / K[1, 1]
    pc = np.stack([x, y, d], -1).reshape(-1, 3)
    w = (pc - E[:, 3]) @ E[:, :3]
    return w.reshape(H, W, 3), d > 0


def _cluster_xy(pts, rad):
    """Greedy XY clustering: list of (centre xyz, count)."""
    out = []
    if len(pts) == 0:
        return out
    used = np.zeros(len(pts), dtype=bool)
    for i in range(len(pts)):
        if used[i]:
            continue
        c = pts[i]
        for _ in range(3):
            sel = (~used) & (np.hypot(pts[:, 0] - c[0], pts[:, 1] - c[1]) < rad)
            if not sel.any():
                break
            c = pts[sel].mean(0)
        sel = (~used) & (np.hypot(pts[:, 0] - c[0], pts[:, 1] - c[1]) < rad)
        if not sel.any():
            used[i] = True
            continue
        used |= sel
        out.append((pts[sel].mean(0), int(sel.sum())))
    return out


def _frame_cubes(frame, colors):
    """Coloured cube blobs in one frame from front and wrist RGB-D:
    list of [colour, x, y, pixels]."""
    out = []
    for cam in ("front", "wrist"):
        rgb = getattr(frame, cam + "_rgb", None)
        w, valid = _world_cloud(frame, cam)
        if rgb is None or w is None:
            continue
        zok = valid & (w[..., 2] > CUBE_Z[0]) & (w[..., 2] < CUBE_Z[1])
        h, s, v = _hsv(rgb)
        sat = zok & (s > 0.45) & (v > 0.2)
        if sat.sum() < MIN_CUBE_PIX:
            continue
        for c in colors:
            m = np.zeros(h.shape, dtype=bool)
            for lo, hi in HUE_BINS.get(c, []):
                m |= (h >= lo) & (h < hi)
            m &= sat
            if m.sum() < MIN_CUBE_PIX:
                continue
            for cen, n in _cluster_xy(w[m], 0.03):
                if n >= MIN_CUBE_PIX:
                    out.append([c, float(cen[0]), float(cen[1]), n])
    return out


def _video_cubes(frames, colors, stride=2):
    """Track cube instances over the instruction video: per colour a list of
    [x, y, support, last_index] (latest position of each instance)."""
    tracks = {c: [] for c in colors}
    demo = [f for f in frames if f.phase == "demo"]
    idx = list(range(0, len(demo), stride))
    if demo and idx[-1] != len(demo) - 1:
        idx.append(len(demo) - 1)
    for k in idx:
        for c, x, y, n in _frame_cubes(demo[k], colors):
            best = None
            for t in tracks[c]:
                d = math.hypot(t[0] - x, t[1] - y)
                if d < 0.035 and (best is None or d < best[0]):
                    best = (d, t)
            if best is None:
                tracks[c].append([x, y, n, k, k])
            else:
                t = best[1]
                t[0], t[1] = x, y
                t[2] += n
                t[4] = k
    return tracks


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
    # refine around the best angle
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


def _scene_points(frame):
    """Merged world points (front + wrist) in the container-top height band."""
    pts = []
    for cam in ("front", "wrist"):
        w, valid = _world_cloud(frame, cam)
        if w is None:
            continue
        p = w[valid]
        pts.append(p[(p[:, 2] > 0.045) & (p[:, 2] < 0.12)])
    if not pts:
        return np.zeros((0, 3))
    return np.concatenate(pts, 0)


def _container_near(p, xy):
    """Container top-face pose near xy: [x, y, ztop, yaw, npoints] or None."""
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
        if math.hypot(mid[0] - xy[0], mid[1] - xy[1]) > 0.035:
            return result
        centre = mid
        result = [float(mid[0]), float(mid[1]), ztop, float(_wrap_quarter(ang)), int(len(top))]
    return result


def perceive_scene(obs, goal):
    """Facts for the goal: ordered requests, cube instances tracked over the
    instruction video (front + wrist RGB-D), and the covering container pose
    of each requested instance in the latest frame (merged front + wrist)."""
    req = _goal_requests(goal)
    colors = []
    for c, _ in req:
        if c not in colors:
            colors.append(c)
    tracks = _video_cubes(obs.frames, colors)
    if not any(tracks[c] for c in colors):  # no video: cubes may still be visible
        for c, x, y, n in _frame_cubes(obs.current, colors):
            tracks[c].append([x, y, n, 0, 0])
    p = _scene_points(obs.current)
    targets, labels = [], []
    used = set()
    for c, count in req:
        inst = [t for t in tracks.get(c, []) if t[2] >= 3 * MIN_CUBE_PIX]
        if not inst:
            inst = list(tracks.get(c, []))
        inst = [t for t in inst if (round(t[0], 3), round(t[1], 3)) not in used]
        if count > 0:
            inst = sorted(inst, key=lambda t: -t[2])[:count]
        inst = sorted(inst, key=lambda t: t[3])  # order of appearance in the video
        for t in inst:
            used.add((round(t[0], 3), round(t[1], 3)))
            cont = _container_near(p, [t[0], t[1]])
            tg = [t[0], t[1], 0.074, 0.0] if cont is None else cont[:4]
            # two tracks resolving to the same container are one cube instance
            if any(math.hypot(tg[0] - q[0], tg[1] - q[1]) < 0.025 for q in targets):
                continue
            targets.append(tg)
            labels.append(c)
    return {"requests": req, "colors": labels, "targets": targets,
            "tracks": {c: [[round(v, 3) for v in t] for t in tracks[c]] for c in colors}}


def _refit_target(obs, mem):
    """After a missed grasp, re-fit the current target container (it may have
    been nudged) in the latest frame; keep the old pose unless a fit is found."""
    stage = int(mem["stage"])
    if stage >= len(mem["targets"]):
        return
    t = mem["targets"][stage]
    cont = _container_near(_scene_points(obs.current), [float(t[0]), float(t[1])])
    if cont is None or math.hypot(cont[0] - t[0], cont[1] - t[1]) > 0.03:
        return
    if abs(cont[2] - float(t[2])) > 0.015:
        return
    mem["targets"][stage] = [round(cont[0], 4), round(cont[1], 4), round(cont[2], 4)]
    ys = str(mem["yaws"]).split(",")
    ys[stage] = "%.4f" % cont[3]
    mem["yaws"] = ",".join(ys)


def perceive_decide(obs, goal, memory, last):
    """Plan once from the instruction video and first execution frame, then pick
    each goal container in order; retry a missed grasp a little lower."""
    mem = dict(memory)
    for k in ("colors", "targets", "yaws", "stage", "attempts", "status"):
        mem.setdefault(k, None)
    if mem["targets"] is None:
        scene = perceive_scene(obs, goal)
        tg = scene["targets"]
        if not tg:
            tg = [[0.0, 0.0, 0.074, 0.0]]
        mem["colors"] = scene["colors"] or ["unknown"]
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
                else:
                    _refit_target(obs, mem)
    n = len(mem["targets"])
    stage = int(mem["stage"])
    if stage >= n:
        mem["status"] = "done"
        return {"memory": mem, "act": {"tool": "act_hold", "args": {"steps": 30}}}
    t = mem["targets"][stage]
    yaw = float(str(mem["yaws"]).split(",")[stage])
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

"""VideoUnmask (RoboMME-Plus) policy.

1. From the task-provided video (front + wrist RGB-D), detect every red / green /
   blue cube in world XY and remember it (cubes are later covered by containers;
   Plus adds distractor colours, several cubes per colour, occluding pillars,
   textures and lighting changes).
2. Survey: lift the wrist camera to an overhead pose and detect every container
   top face (z ~ 0.073 m) from wrist depth.
3. Match each remembered target cube to its nearest container, then pick the
   containers in goal-colour order; every container except the last is put back
   down. Each pick re-measures the container from the wrist camera at hover height.
"""

COLORS = ("red", "green", "blue")
GRASP_X_OFFSET = -0.006      # container-centre -> expert TCP x offset (demo median)
GRASP_DEPTH = 0.012          # TCP below container top when closing (expert ~0.010)
SAFE_Z = 0.20                # transfer height used by the expert
SURVEY = (-0.06, 0.0, 0.52)  # overhead wrist-camera survey pose used by the expert
ROLL, PITCH = math.pi, 0.0
MISS_WIDTH = 0.008           # finger width below this after closing = empty grasp
TABLE_LIMIT = 0.35
CUBE_ZMAX = 0.05
CONT_ZMIN, CONT_ZMAX = 0.055, 0.095
MATCH_RADIUS = 0.045


# ---------------------------------------------------------------- goal parsing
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
    out = []
    for _, c in found:
        if c not in out:
            out.append(c)
    return out


# ---------------------------------------------------------------- geometry
def _cloud(depth, K, E):
    """HxWx3 world points from optical-axis depth (mm) and calibration."""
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


def _cam_cloud(frame, cam):
    depth = getattr(frame, cam + "_depth", None)
    K = getattr(frame, cam + "_K", None)
    E = getattr(frame, cam + "_extrinsic", None)
    if depth is None or K is None or E is None:
        return None, None
    return _cloud(np.asarray(depth), K, E)


def _hsv(rgb):
    x = np.asarray(rgb).astype(float) / 255.0
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    mx = x.max(-1)
    mn = x.min(-1)
    d = mx - mn
    dd = np.maximum(d, 1e-6)
    h = np.where(mx == r, ((g - b) / dd) % 6.0,
                 np.where(mx == g, (b - r) / dd + 2.0, (r - g) / dd + 4.0)) * 60.0
    h = np.where(d > 1e-6, h, -1.0)
    s = np.where(mx > 0, d / np.maximum(mx, 1e-6), 0.0)
    return h, s, mx


def _hue_mask(h, color):
    if color == "red":
        return ((h >= 0) & (h < 12)) | (h > 345)
    if color == "green":
        return (h > 90) & (h < 160)
    return (h > 215) & (h < 262)


def _clusters(pts, rad=0.03):
    """Greedy mean-shift-like XY clustering: list of (centre_xy, n, indices)."""
    pts = np.asarray(pts, dtype=float)
    out = []
    rem = np.ones(len(pts), dtype=bool)
    while rem.any():
        idx = np.flatnonzero(rem)
        c = pts[idx[0], :2]
        sel = idx[:1]
        for _ in range(6):
            d = np.hypot(pts[idx, 0] - c[0], pts[idx, 1] - c[1])
            s2 = idx[d < rad]
            if len(s2) == 0:
                break
            sel = s2
            c = np.median(pts[sel, :2], 0)
        out.append((c, len(sel), sel))
        rem[sel] = False
        rem[idx[0]] = False
    return out


def _frame_cubes(frame, colors):
    """Per-camera cube detections [(color, x, y, npix, cam)] in one frame."""
    out = []
    for cam in ("wrist", "front"):
        rgb = getattr(frame, cam + "_rgb", None)
        if rgb is None:
            continue
        w, valid = _cam_cloud(frame, cam)
        if w is None:
            continue
        h, s, v = _hsv(rgb)
        base = valid & (w[..., 2] > 0.003) & (w[..., 2] < CUBE_ZMAX) & (s > 0.45) & (v > 0.15)
        for c in colors:
            m = base & _hue_mask(h, c)
            if m.sum() < 4:
                continue
            p = w[m]
            for cen, n, sel in _clusters(p, 0.025):
                if n < 4:
                    continue
                q = p[sel]
                top = q[q[:, 2] > q[:, 2].max() - 0.006]
                if len(top) >= 4:
                    cen = top[:, :2].mean(0)
                out.append((c, float(cen[0]), float(cen[1]), int(n), cam))
    return out


def _video_cubes(frames, colors, stride=2):
    """Aggregate cube detections across video frames into tracks per colour.
    Returns list of dicts {color, x, y, first, nframes} ordered by first sighting."""
    tracks = []
    vid = [f for f in frames if f.phase == "demo"]
    for k in range(0, len(vid), stride):
        for c, x, y, n, cam in _frame_cubes(vid[k], colors):
            best = None
            for tr in tracks:
                if tr["color"] != c:
                    continue
                d = math.hypot(tr["x"] - x, tr["y"] - y)
                if d < 0.03 and (best is None or d < best[0]):
                    best = (d, tr)
            # wrist sees the top face; bigger blobs give better centroids
            wgt = (3.0 if cam == "wrist" else 1.0) * min(n, 100)
            if best is None:
                tracks.append({"color": c, "x": x, "y": y, "w": wgt, "first": k,
                               "frames": [k], "npix": n})
            else:
                tr = best[1]
                tr["x"] = (tr["x"] * tr["w"] + x * wgt) / (tr["w"] + wgt)
                tr["y"] = (tr["y"] * tr["w"] + y * wgt) / (tr["w"] + wgt)
                tr["w"] += wgt
                tr["npix"] = max(tr["npix"], n)
                if k not in tr["frames"]:
                    tr["frames"].append(k)
    good = [t for t in tracks if len(t["frames"]) >= 3 and t["npix"] >= 6]
    for c in colors:
        # a goal colour with no confident track: accept its strongest weak track
        if not any(t["color"] == c for t in good):
            weak = [t for t in tracks if t["color"] == c]
            weak.sort(key=lambda t: -(len(t["frames"]) * t["npix"]))
            if weak:
                good.append(weak[0])
    good.sort(key=lambda t: t["first"])
    return [{"color": t["color"], "x": round(t["x"], 4), "y": round(t["y"], 4),
             "first": t["first"], "nframes": len(t["frames"])} for t in good]


def _rect_fit(xy):
    """Minimum-area rectangle: (angle in [0, pi/2), centre xy, side lengths)."""
    mean = xy.mean(0)
    q = xy - mean
    best = None
    for deg in range(0, 90, 2):
        a = math.radians(deg)
        c, s = math.cos(a), math.sin(a)
        Rm = np.array([[c, -s], [s, c]])
        r = q @ Rm
        lo, hi = r.min(0), r.max(0)
        area = (hi[0] - lo[0]) * (hi[1] - lo[1])
        if best is None or area < best[0]:
            best = (area, a, ((lo + hi) / 2.0) @ Rm.T + mean, hi - lo)
    a0 = best[1]
    for k in range(-10, 11):
        a = a0 + math.radians(k * 0.2)
        c, s = math.cos(a), math.sin(a)
        Rm = np.array([[c, -s], [s, c]])
        r = q @ Rm
        lo, hi = r.min(0), r.max(0)
        area = (hi[0] - lo[0]) * (hi[1] - lo[1])
        if area < best[0]:
            best = (area, a, ((lo + hi) / 2.0) @ Rm.T + mean, hi - lo)
    return best[1], best[2], best[3]


def _wrap_quarter(a):
    """Map an angle to (-pi/4, pi/4] (square container symmetry)."""
    return (a + math.pi / 4) % (math.pi / 2) - math.pi / 4


def _top_pose(p, centre):
    """Refine a container top face near centre from points p (N,3)."""
    centre = np.array(centre, dtype=float)
    result = None
    for rad in (0.035, 0.03, 0.028):
        sel = p[np.hypot(p[:, 0] - centre[0], p[:, 1] - centre[1]) < rad]
        if len(sel) < 15:
            return result
        ztop = float(np.percentile(sel[:, 2], 90))
        top = sel[sel[:, 2] > ztop - 0.006]
        if len(top) < 12:
            return result
        ang, mid, sides = _rect_fit(top[:, :2])
        centre = mid
        result = [float(mid[0]), float(mid[1]), ztop, float(_wrap_quarter(ang)), int(len(top)),
                  float(sides[0]), float(sides[1])]
    return result


def _container_points(frame, cams=("wrist",)):
    pts = []
    for cam in cams:
        w, valid = _cam_cloud(frame, cam)
        if w is None:
            continue
        p = w[valid]
        p = p[(p[:, 2] > CONT_ZMIN) & (p[:, 2] < CONT_ZMAX)
              & (np.abs(p[:, 0]) < 0.4) & (np.abs(p[:, 1]) < 0.4)]
        pts.append(p)
    if not pts:
        return np.zeros((0, 3))
    return np.concatenate(pts, 0)


def _containers(frame, cams=("wrist",)):
    """All container top-face poses visible in one frame."""
    p = _container_points(frame, cams)
    out = []
    if len(p) < 15:
        return out
    for cen, n, sel in _clusters(p, 0.03):
        if n < 30:
            continue
        pose = _top_pose(p, cen)
        if pose is None:
            continue
        # reject the pillars / robot: containers are ~4-5 cm squares
        if max(pose[5], pose[6]) > 0.07 or min(pose[5], pose[6]) < 0.02:
            continue
        if any(math.hypot(pose[0] - o[0], pose[1] - o[1]) < 0.025 for o in out):
            continue
        out.append(pose)
    return out


# ---------------------------------------------------------------- perception tools
def perceive_scene(obs, goal):
    """Facts for debugging: goal colours, cubes from the video, containers now."""
    colors = _goal_colors(goal)
    cubes = _video_cubes(obs.frames, colors)
    conts = _containers(obs.current, ("wrist", "front"))
    return {"colors": colors, "cubes": cubes, "containers": [c[:4] for c in conts]}


def _match(cubes, colors, conts):
    """Ordered target list [(x, y, ztop, yaw, color)] by goal colour then sighting."""
    out = []
    used = []
    for c in colors:
        for cb in [k for k in cubes if k["color"] == c]:
            best = None
            for j, ct in enumerate(conts):
                if j in used:
                    continue
                d = math.hypot(ct[0] - cb["x"], ct[1] - cb["y"])
                if best is None or d < best[0]:
                    best = (d, j)
            if best is not None and best[0] < MATCH_RADIUS:
                used.append(best[1])
                ct = conts[best[1]]
                out.append([ct[0], ct[1], ct[2], ct[3], c])
            else:
                out.append([cb["x"], cb["y"], 0.073, 0.0, c])
    return out


def perceive_decide(obs, goal, memory, last):
    """Stage machine: video cubes -> overhead survey -> ordered picks."""
    mem = {}
    for k in ("colors", "cubes", "targets", "yaws", "stage", "attempts", "status", "log"):
        mem[k] = memory.get(k) if isinstance(memory, dict) else None
    if mem["status"] is None:
        colors = _goal_colors(goal)
        cubes = _video_cubes(obs.frames, colors)
        mem["colors"] = colors
        mem["cubes"] = [[c["x"], c["y"], COLORS.index(c["color"])] for c in cubes]
        mem["stage"] = 0
        mem["attempts"] = 0
        mem["status"] = "survey"
        mem["log"] = "cubes:" + ";".join("%s@%.3f,%.3f" % (c["color"], c["x"], c["y"]) for c in cubes)
        return {"memory": mem, "act": {"tool": "act_survey", "args": {}}}
    if mem["status"] == "survey":
        frames = [f for f in obs.frames if f.phase != "demo"]
        conts = []
        for f in frames[-3:]:
            cs = _containers(f, ("wrist",))
            if len(cs) > len(conts):
                conts = cs
        cubes = [{"color": COLORS[int(c[2])], "x": c[0], "y": c[1]} for c in (mem["cubes"] or [])]
        tg = _match(cubes, mem["colors"] or [], conts)
        if not tg:
            mem["status"] = "done"
            mem["targets"] = []
            mem["yaws"] = ""
            mem["log"] = str(mem["log"]) + " | no targets"
            return {"memory": mem, "act": {"tool": "act_hold", "args": {"steps": 30}}}
        mem["targets"] = [[round(t[0], 4), round(t[1], 4), round(t[2], 4)] for t in tg]
        mem["yaws"] = ",".join("%.4f" % t[3] for t in tg)
        mem["status"] = "picking"
        mem["log"] = str(mem["log"]) + " | containers:%d targets:%d" % (len(conts), len(tg))
    elif last is not None and mem["status"] == "picking":
        text = str(last).lower().replace("'", '"').replace(" ", "")
        if '"grasped":true' in text:
            mem["stage"] = int(mem["stage"]) + 1
            mem["attempts"] = 0
        else:
            mem["attempts"] = int(mem["attempts"]) + 1
            if mem["attempts"] > 3:
                mem["stage"] = int(mem["stage"]) + 1
                mem["attempts"] = 0
    n = len(mem["targets"] or [])
    stage = int(mem["stage"] or 0)
    if stage >= n:
        mem["status"] = "done"
        return {"memory": mem, "act": {"tool": "act_hold", "args": {"steps": 30}}}
    t = mem["targets"][stage]
    yaw = float(str(mem["yaws"]).split(",")[stage])
    args = {"x": float(t[0]), "y": float(t[1]), "z_top": float(t[2]),
            "yaw": yaw, "put_back": stage < n - 1,
            "extra_depth": min(0.008, 0.004 * int(mem["attempts"]))}
    return {"memory": mem, "act": {"tool": "act_pick_container", "args": args}}


# ---------------------------------------------------------------- motion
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
        robot.step(x, y, z, ROLL, PITCH, y0 + dyaw, grip)
    return robot.now()


def _hold(robot, grip, steps, pose=None):
    t = list(robot.now().tcp) if pose is None else list(pose)
    for _ in range(steps):
        robot.step(t[0], t[1], t[2], ROLL, PITCH, t[5], grip)
    return robot.now()


def act_survey(robot):
    """Raise the wrist camera to the overhead survey pose and hold it still so
    the next decision can detect every container top face from wrist depth."""
    f = robot.now()
    _go(robot, f.tcp[0], f.tcp[1], SAFE_Z, 0.0, 1.0, settle=3)
    _go(robot, SURVEY[0], SURVEY[1], SURVEY[2], 0.0, 1.0, speed=0.02, settle=30, tol=0.004)
    f = _hold(robot, 1.0, 6, [SURVEY[0], SURVEY[1], SURVEY[2], 0, 0, 0.0])
    return {"tcp": [float(v) for v in f.tcp[:3]]}


def _refine(robot, x, y, z_top, yaw, accept=0.04):
    """Re-measure the container nearest (x, y) from the current wrist view:
    cluster all container top faces in view and take the nearest one within
    `accept` metres (containers are >= ~8 cm apart in the demos)."""
    best = None
    for f in robot.frames()[-3:]:
        for pose in _containers(f, ("wrist",)):
            d = math.hypot(pose[0] - x, pose[1] - y)
            if d > accept:
                continue
            if best is None or d < best[0] - 0.003 or (abs(d - best[0]) <= 0.003 and pose[4] > best[1][4]):
                best = (d, pose)
    if best is None:
        return x, y, z_top, yaw, False
    p = best[1]
    return p[0], p[1], p[2], p[3], True


def act_pick_container(robot, x, y, z_top, yaw, put_back=False, extra_depth=0.0):
    """Container centre (x, y), top height z_top, yaw: move above it at transfer
    height, re-measure it with the wrist camera, descend, close, lift. If
    put_back, lower it to where it was, release and retreat. Returns grasped
    (finger width check), widths and the refined pose."""
    x = float(np.clip(x, -TABLE_LIMIT, TABLE_LIMIT))
    y = float(np.clip(y, -TABLE_LIMIT, TABLE_LIMIT))
    f = robot.now()
    if float(f.tcp[2]) < SAFE_Z - 0.03:
        _go(robot, f.tcp[0], f.tcp[1], SAFE_Z, f.tcp[5], 1.0, speed=0.015, settle=2)
    _go(robot, x + GRASP_X_OFFSET, y, SAFE_Z, yaw, 1.0, speed=0.02, settle=12, tol=0.004)
    _hold(robot, 1.0, 2, [x + GRASP_X_OFFSET, y, SAFE_Z, 0, 0, yaw])
    x2, y2, z2, yaw2, refined = _refine(robot, x, y, z_top, yaw)
    if refined:
        x, y, z_top, yaw = x2, y2, z2, yaw2
    gx = x + GRASP_X_OFFSET
    zg = float(max(0.045, min(z_top, 0.085) - GRASP_DEPTH - extra_depth))
    _go(robot, gx, y, zg + 0.03, yaw, 1.0, speed=0.012, settle=3)
    _go(robot, gx, y, zg, yaw, 1.0, speed=0.006, settle=15, tol=0.003)
    f = _hold(robot, -1.0, 12, [gx, y, zg, 0, 0, yaw])
    width_closed = float(np.mean(f.fingers))
    grasped = width_closed > MISS_WIDTH
    info = {"x": gx, "y": y, "z_grasp": zg, "yaw": yaw, "refined": bool(refined),
            "tcp_at_close": [float(v) for v in f.tcp[:3]]}
    if not grasped:
        _hold(robot, 1.0, 8, [gx, y, zg, 0, 0, yaw])
        _go(robot, gx, y, SAFE_Z, yaw, 1.0, speed=0.015, settle=2)
        info.update({"grasped": False, "width": width_closed})
        return info
    f = _go(robot, gx, y, SAFE_Z, yaw, -1.0, speed=0.012, settle=6)
    width_lift = float(np.mean(f.fingers))
    grasped = width_lift > MISS_WIDTH
    if grasped and put_back:
        _go(robot, gx, y, zg + 0.006, yaw, -1.0, speed=0.012, settle=10)
        _hold(robot, 1.0, 10, [gx, y, zg + 0.006, 0, 0, yaw])
        _go(robot, gx, y, zg + 0.06, yaw, 1.0, speed=0.012, settle=1)
    elif grasped:
        _hold(robot, -1.0, 10, [gx, y, SAFE_Z, 0, 0, yaw])
    info.update({"grasped": bool(grasped), "width": width_lift, "put_back": bool(put_back),
                 "steps": len(robot.frames())})
    return info


def act_hold(robot, steps=30):
    """Hold the current pose and gripper state for `steps` control steps."""
    f = robot.now()
    grip = -1.0 if float(np.mean(f.fingers)) < 0.03 else 1.0
    _hold(robot, grip, int(max(1, min(steps, 200))))
    return {"held": int(steps)}

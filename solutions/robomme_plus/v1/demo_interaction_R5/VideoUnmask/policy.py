"""VideoUnmask (RoboMME-Plus) policy.

During the task video, coloured cubes appear on the table and are then covered
by containers.  We localise every coloured cube in the video with the wrist and
front RGB-D cameras, remember them, then at the first execution frame (a high
survey pose) we localise every container top from depth and associate each
remembered target cube with the container covering it.  Containers are picked
in goal order (one / all of a colour); every container except the last is put
back down where it was.
"""

COLOR_NAMES = ("red", "orange", "yellow", "green", "cyan", "blue", "purple",
               "pink", "black", "white")
COLOR_ALIASES = {"violet": "purple", "magenta": "pink", "grey": "white",
                 "gray": "white"}
COUNT_WORDS = {"both": 2, "two": 2, "three": 3, "four": 4, "five": 5}
GRASP_X_OFFSET = -0.006      # container centre -> commanded TCP x (demo: wp - measured)
GRASP_DEPTH = 0.011          # TCP below container top when closing (demo 0.073 -> 0.062)
PLACE_DEPTH = 0.004          # TCP below container top when releasing (demo 0.07 cmd)
SAFE_Z = 0.20                # transfer height used by the expert
RETREAT_Z = 0.15             # height after putting a container back down
ROLL, PITCH = math.pi, 0.0
MISS_WIDTH = 0.008           # finger width below this after closing = empty grasp
TABLE_LIMIT = 0.33
CUBE_MERGE = 0.035           # detections of one cube are closer than this
ASSOC_MAX = 0.045            # cube -> container association radius
EXPLORE_MISS_FIRST = True   # TEMPORARY exploration (rollout 6): first grasp 3 cm too high
CONT_SIDE = 0.06             # container top-face side (demo measurement)


# ---------------------------------------------------------------- goal parsing
def _goal_spec(goal):
    """[(colour, count)] in goal order; count -1 means 'all'."""
    text = " " + str(goal).lower().replace(",", " , ").replace(".", " . ") + " "
    for a, b in COLOR_ALIASES.items():
        text = text.replace(" " + a + " ", " " + b + " ")
    words = text.split()
    spec = []
    clause_start = 0
    for i, wd in enumerate(words):
        base = wd[:-1] if wd.endswith("s") and wd[:-1] in COLOR_NAMES else wd
        if wd in (",", ".", "followed", "finally", "then", "and"):
            clause_start = i + 1
            continue
        if base not in COLOR_NAMES:
            continue
        # colour words must describe a cube (next word cube/cubes)
        nxt = words[i + 1] if i + 1 < len(words) else ""
        if not nxt.startswith("cube"):
            continue
        clause = words[clause_start:i]
        count = 1
        if any(w in ("all", "every", "each") for w in clause) or nxt == "cubes":
            count = -1
        for w in clause:
            if w in COUNT_WORDS:
                count = COUNT_WORDS[w]
            if w.isdigit():
                count = int(w)
        spec.append((base, count))
        clause_start = i + 1
    return spec


# ---------------------------------------------------------------- geometry
def _cloud(frame, cam):
    """HxWx3 world points of camera `cam` ('front'/'wrist') and validity mask."""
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


def _hsv(rgb):
    r = rgb[..., 0].astype(float) / 255.0
    g = rgb[..., 1].astype(float) / 255.0
    b = rgb[..., 2].astype(float) / 255.0
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    d = mx - mn + 1e-9
    h = np.where(mx == r, ((g - b) / d) % 6.0,
                 np.where(mx == g, (b - r) / d + 2.0, (r - g) / d + 4.0)) * 60.0
    s = (mx - mn) / (mx + 1e-9)
    return h, s, mx


def _color_mask(h, s, v, color):
    chrom = (s > 0.4) & (v > 0.12)
    if color == "red":
        return chrom & ((h < 15) | (h >= 345))
    if color == "orange":
        return chrom & (h >= 15) & (h < 50)
    if color == "yellow":
        return chrom & (h >= 50) & (h < 75)
    if color == "green":
        return chrom & (h >= 75) & (h < 165)
    if color == "cyan":
        return chrom & (h >= 165) & (h < 200)
    if color == "blue":
        return chrom & (h >= 200) & (h < 260)
    if color == "purple":
        return chrom & (h >= 260) & (h < 320)
    if color == "pink":
        return chrom & (h >= 320) & (h < 345)
    if color == "black":
        return v < 0.16
    if color == "white":
        return (s < 0.15) & (v > 0.7)
    return np.zeros(h.shape, bool)


def _components(ix, iy, n):
    """Connected components (8-neighbour) of occupied grid cells; label per point."""
    occ = {}
    for k in range(len(ix)):
        occ.setdefault((int(ix[k]), int(iy[k])), []).append(k)
    lab = -np.ones(len(ix), int)
    seen = {}
    comp = 0
    for cell in occ:
        if cell in seen:
            continue
        stack = [cell]
        seen[cell] = comp
        while stack:
            a, b = stack.pop()
            for k in occ[(a, b)]:
                lab[k] = comp
            for da in (-1, 0, 1):
                for db in (-1, 0, 1):
                    c2 = (a + da, b + db)
                    if c2 in occ and c2 not in seen:
                        seen[c2] = comp
                        stack.append(c2)
        comp += 1
    return lab, comp


def _rect_fit(xy):
    """Minimum-area rectangle: (angle in [0, pi/2), centre xy, side lengths)."""
    mean = xy.mean(0)
    q = xy - mean
    best = None
    for deg in range(0, 90, 2):
        a = math.radians(deg)
        c, s = math.cos(a), math.sin(a)
        r = q @ np.array([[c, -s], [s, c]])
        lo, hi = r.min(0), r.max(0)
        area = (hi[0] - lo[0]) * (hi[1] - lo[1])
        if best is None or area < best[0]:
            best = (area, a)
    a0 = best[1]
    best = None
    for k in range(-10, 11):
        a = a0 + math.radians(k * 0.2)
        c, s = math.cos(a), math.sin(a)
        Rm = np.array([[c, -s], [s, c]])
        r = q @ Rm
        lo, hi = r.min(0), r.max(0)
        area = (hi[0] - lo[0]) * (hi[1] - lo[1])
        if best is None or area < best[0]:
            best = (area, a, ((lo + hi) / 2.0) @ Rm.T + mean, hi - lo)
    return best[1], best[2], best[3]


def _wrap_quarter(a):
    """Map an angle to [-pi/4, pi/4) (square container symmetry)."""
    return (a + math.pi / 4) % (math.pi / 2) - math.pi / 4


# ---------------------------------------------------------------- cubes
def _cube_dets(frame, colors):
    """Cube detections [colour, x, y, quality] from both cameras of one frame."""
    out = []
    for cam in ("wrist", "front"):
        w, valid = _cloud(frame, cam)
        if w is None:
            continue
        rgb = getattr(frame, cam + "_rgb")
        h, s, v = _hsv(rgb)
        band = valid & (w[..., 2] > 0.004) & (w[..., 2] < 0.065) & \
            (np.abs(w[..., 0]) < 0.4) & (np.abs(w[..., 1]) < 0.4)
        for c in colors:
            m = band & _color_mask(h, s, v, c)
            if m.sum() < 8:
                continue
            p = w[m]
            lab, nc = _components(np.floor(p[:, 0] / 0.006), np.floor(p[:, 1] / 0.006), 0)
            for k in range(nc):
                q = p[lab == k]
                if len(q) < 8:
                    continue
                zt = float(q[:, 2].max())
                if zt > 0.045 or zt < 0.02:
                    continue          # not a cube top (pillar texture, table, container)
                ext = q[:, :2].max(0) - q[:, :2].min(0)
                if ext.max() > 0.06:
                    continue
                top = q[q[:, 2] > zt - 0.004]
                if len(top) < 5:
                    continue
                ang, mid, sides = _rect_fit(top[:, :2])
                qual = float(min(sides.min() / 0.03, 1.0)) * min(len(top) / 30.0, 1.0)
                out.append([c, float(mid[0]), float(mid[1]), qual, cam])
    return out


def _merge_cubes(dets):
    """Cluster detections per colour: [colour, x, y, hits, best_quality]."""
    cubes = []
    for d in dets:
        best = None
        for cb in cubes:
            if cb["c"] != d[0]:
                continue
            dist = math.hypot(cb["x"] - d[1], cb["y"] - d[2])
            if dist < CUBE_MERGE and (best is None or dist < best[0]):
                best = (dist, cb)
        if best is None:
            cubes.append({"c": d[0], "x": d[1], "y": d[2], "pts": [d], "hits": 1})
        else:
            cb = best[1]
            cb["pts"].append(d)
            cb["hits"] += 1
            qmax = max(p[3] for p in cb["pts"])
            good = [p for p in cb["pts"] if p[3] >= 0.8 * qmax]
            cb["x"] = float(np.mean([p[1] for p in good]))
            cb["y"] = float(np.mean([p[2] for p in good]))
    out = []
    for cb in cubes:
        out.append([cb["c"], round(cb["x"], 4), round(cb["y"], 4), cb["hits"],
                    round(max(p[3] for p in cb["pts"]), 3)])
    return out


def _suppress_cross_color(cubes):
    """Drop a cube cluster when a different-colour cluster at the same place
    has more evidence (hits x quality)."""
    keep = []
    for cb in cubes:
        score = cb[3] * (0.2 + cb[4])
        beaten = False
        for other in cubes:
            if other is cb or other[0] == cb[0]:
                continue
            if math.hypot(other[1] - cb[1], other[2] - cb[2]) < CUBE_MERGE and \
                    other[3] * (0.2 + other[4]) > score:
                beaten = True
        if not beaten:
            keep.append(cb)
    return keep


# ---------------------------------------------------------------- containers
def _containers_cam(frame, cam, region=None):
    """Container tops [x, y, ztop, yaw, n] seen by one camera."""
    w, valid = _cloud(frame, cam)
    if w is None:
        return []
    p = w[valid]
    p = p[(p[:, 2] > 0.04) & (p[:, 2] < 0.09) & (np.abs(p[:, 0]) < 0.4) & (np.abs(p[:, 1]) < 0.4)]
    if region is not None:
        p = p[np.hypot(p[:, 0] - region[0], p[:, 1] - region[1]) < region[2]]
    if len(p) < 15:
        return []
    lab, nc = _components(np.floor(p[:, 0] / 0.004), np.floor(p[:, 1] / 0.004), 0)
    out = []
    for k in range(nc):
        q = p[lab == k]
        if len(q) < 15:
            continue
        ang, mid, sides = _rect_fit(q[:, :2])
        if sides.max() > 0.075 or sides.min() < 0.035:
            continue
        ztop = float(np.percentile(q[:, 2], 95))
        if ztop > 0.082:
            continue
        out.append([float(mid[0]), float(mid[1]), ztop, float(_wrap_quarter(ang)),
                    int(len(q)), float(sides.min()), float(sides.max())])
    return out


def _containers(frame):
    """Wrist detections first (unoccluded survey); front fills in what is missing."""
    found = []
    for cam in ("wrist", "front"):
        for c in _containers_cam(frame, cam):
            full = c[5] > 0.05
            dup = [f for f in found if math.hypot(f[0] - c[0], f[1] - c[1]) < 0.04]
            if dup:
                continue
            if not full and cam == "front":
                continue
            found.append(c)
    return found


# ---------------------------------------------------------------- planning
def perceive_scene(obs, goal):
    """Goal spec, cubes remembered from the video, containers in the latest
    frame and the resulting ordered pick plan."""
    spec = _goal_spec(goal)
    # detect every colour class so that a cube seen in two neighbouring hue classes
    # (e.g. orange/yellow under coloured light) is given to its dominant class only
    colors = list(COLOR_NAMES)
    dets = []
    demo = [f for f in obs.frames if f.phase == "demo"]
    for k, f in enumerate(demo):
        if k % 2 == 0:
            dets.extend(_cube_dets(f, colors))
    if not demo:
        dets = _cube_dets(obs.current, colors)
    cubes = _suppress_cross_color(_merge_cubes(dets))
    conts = _containers(obs.current)
    plan = []
    used = set()
    pos = (float(obs.current.tcp[0]), float(obs.current.tcp[1]))
    for color, count in spec:
        same = [cb for cb in cubes if cb[0] == color]
        top_hits = max([cb[3] for cb in same] + [0])
        # a real cube is visible for many video frames; drop rare spurious blobs
        cands = [cb for cb in same if cb[3] >= max(3, 0.25 * top_hits)]
        if not cands:
            cands = same
        cands = sorted(cands, key=lambda cb: -cb[3] * (0.5 + cb[4]))
        if count > 0:
            cands = cands[:count]
        group = []
        for cb in cands:
            best = None
            for j, ct in enumerate(conts):
                if j in used:
                    continue
                dist = math.hypot(ct[0] - cb[1], ct[1] - cb[2])
                if dist < ASSOC_MAX and (best is None or dist < best[0]):
                    best = (dist, j)
            if best is None:
                group.append([color, cb[1], cb[2], 0.073, 0.0, -1])
            else:
                used.add(best[1])
                ct = conts[best[1]]
                group.append([color, ct[0], ct[1], ct[2], ct[3], best[1]])
        # visit an 'all' group in nearest-neighbour order
        while group:
            group.sort(key=lambda g: math.hypot(g[1] - pos[0], g[2] - pos[1]))
            g = group.pop(0)
            plan.append(g)
            pos = (g[1], g[2])
    return {"spec": spec, "cubes": cubes, "containers": [[round(v, 4) for v in c[:4]] for c in conts],
            "plan": plan}


def perceive_decide(obs, goal, memory, last):
    """Plan once from the instruction video and first execution frame, then pick
    each goal container in order; retry a missed grasp."""
    mem = dict(memory)
    for k in ("colors", "targets", "yaws", "stage", "attempts", "status", "scene"):
        mem.setdefault(k, None)
    if mem["targets"] is None:
        scene = perceive_scene(obs, goal)
        plan = scene["plan"]
        if not plan:
            plan = [["none", 0.0, 0.0, 0.073, 0.0, -1]]
        mem["colors"] = [g[0] for g in plan]
        mem["targets"] = [[round(g[1], 4), round(g[2], 4), round(g[3], 4)] for g in plan]
        mem["yaws"] = ",".join("%.4f" % g[4] for g in plan)
        mem["stage"] = 0
        mem["attempts"] = 0
        mem["status"] = "planned"
        mem["scene"] = str({"spec": scene["spec"], "cubes": scene["cubes"],
                            "n_containers": len(scene["containers"]),
                            "assoc": [g[5] for g in plan]})[:1500]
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
    args = {"x": float(t[0]), "y": float(t[1]), "z_top": float(t[2]),
            "yaw": yaw, "put_back": stage < n - 1,
            "extra_depth": min(0.008, 0.004 * int(mem["attempts"]))}
    if EXPLORE_MISS_FIRST and stage == 0 and int(mem["attempts"]) == 0:
        args["extra_depth"] = -0.03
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
        robot.step(x, y, z, ROLL, PITCH, y0 + dyaw, grip)
    return robot.now()


def _hold(robot, grip, steps, pose):
    for _ in range(steps):
        robot.step(pose[0], pose[1], pose[2], ROLL, PITCH, pose[3], grip)
    return robot.now()


def _refine(frame, x, y):
    """Re-measure the container nearest (x, y) with the wrist camera."""
    best = None
    for c in _containers_cam(frame, "wrist", region=(x, y, 0.06)):
        if c[5] < 0.05:
            continue
        d = math.hypot(c[0] - x, c[1] - y)
        if d < 0.025 and (best is None or d < best[0]):
            best = (d, c)
    return None if best is None else best[1]


def _near_yaw(yaw, ref):
    """Square symmetry: choose yaw + k*pi/2 closest to ref."""
    k = round((ref - yaw) / (math.pi / 2))
    return yaw + k * math.pi / 2


def act_pick_container(robot, x, y, z_top, yaw, put_back=False, extra_depth=0.0):
    """Open, move above container centre (x, y) at transfer height, re-measure
    the container with the wrist camera, descend to z_top - grasp depth, close,
    lift. If put_back, lower it to where it was, release and retreat.
    Returns grasped (finger width check), widths and the refined pose."""
    x = float(np.clip(x, -TABLE_LIMIT, TABLE_LIMIT))
    y = float(np.clip(y, -TABLE_LIMIT, TABLE_LIMIT))
    yaw = _near_yaw(float(yaw), 0.0)
    f = robot.now()
    if float(f.tcp[2]) < SAFE_Z - 0.02:
        _go(robot, f.tcp[0], f.tcp[1], SAFE_Z, f.tcp[5], 1.0, settle=5)
    _go(robot, x + GRASP_X_OFFSET, y, SAFE_Z, yaw, 1.0, speed=0.012, settle=10)
    refined = _refine(robot.now(), x, y)
    if refined is not None:
        x, y = refined[0], refined[1]
        z_top = 0.5 * (z_top + refined[2])
        yaw = _near_yaw(refined[3], yaw)
    zg = float(max(0.045, z_top - GRASP_DEPTH - extra_depth))
    gx = x + GRASP_X_OFFSET
    _go(robot, gx, y, zg + 0.04, yaw, 1.0, speed=0.012, settle=5)
    _go(robot, gx, y, zg, yaw, 1.0, speed=0.006, settle=20, tol=0.003)
    f = _hold(robot, -1.0, 15, [gx, y, zg, yaw])
    width_closed = float(np.mean(f.fingers))
    if width_closed <= MISS_WIDTH:
        _hold(robot, 1.0, 8, [gx, y, zg, yaw])
        _go(robot, gx, y, SAFE_Z, yaw, 1.0, speed=0.012, settle=5)
        return {"grasped": False, "width": width_closed, "z_grasp": zg,
                "refined": refined is not None, "x": x, "y": y, "yaw": yaw}
    f = _go(robot, gx, y, SAFE_Z, yaw, -1.0, speed=0.01, settle=10)
    width_lift = float(np.mean(f.fingers))
    grasped = width_lift > MISS_WIDTH
    if grasped and put_back:
        zp = z_top - PLACE_DEPTH
        _go(robot, gx, y, zp + 0.01, yaw, -1.0, speed=0.01, settle=5)
        _go(robot, gx, y, zp, yaw, -1.0, speed=0.004, settle=10)
        _hold(robot, 1.0, 12, [gx, y, zp, yaw])
        _go(robot, gx, y, RETREAT_Z, yaw, 1.0, speed=0.01, settle=5)
    elif grasped:
        _hold(robot, -1.0, 20, [gx, y, SAFE_Z, yaw])
    return {"grasped": bool(grasped), "width": width_lift, "z_grasp": zg,
            "put_back": bool(put_back), "refined": refined is not None,
            "x": round(x, 4), "y": round(y, 4), "yaw": round(yaw, 4)}


def act_hold(robot, steps=30):
    """Hold the current pose and gripper state for `steps` control steps."""
    f = robot.now()
    grip = -1.0 if float(np.mean(f.fingers)) < 0.03 else 1.0
    _hold(robot, grip, int(max(1, min(steps, 200))), [f.tcp[0], f.tcp[1], f.tcp[2], f.tcp[5]])
    return {"held": int(steps)}

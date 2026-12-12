"""VideoUnmask (RoboMME-Plus) policy.

Instruction video: coloured cubes appear and are covered by identical white
containers. Execution: pick up the containers hiding the cubes named in the
goal, group by group, in goal order ("the one hiding the X cube" = one
container, "all containers hiding X cubes" = every X cube seen).  Every
container except the last is lifted and put back where it was; the last one is
lifted and held.

Perception uses both cameras with depth: coloured pixels that are elevated
above the table (z 4-60 mm) are clustered into cube instances in world XY and
tracked across all video frames.  Container tops are then found in the first
execution frame (wrist camera looks down from ~0.59 m) near each cube.
"""

COLOR_WORDS = ("red", "orange", "yellow", "green", "blue", "purple")
SAFE_Z = 0.20                # transfer / lift height used by the expert
RETREAT_Z = 0.15             # height after putting a container back down
ROLL, PITCH = math.pi, 0.0
GRASP_X_OFFSET = -0.006      # measured container-top centre -> expert TCP (mean of 13 demo grasps)
GRASP_DEPTH = 0.012          # TCP below container top when closing (expert ~0.061 for top ~0.073)
MISS_WIDTH = 0.008           # finger width below this after closing = empty grasp
XY_LIMIT = 0.32
CUBE_Z = (0.004, 0.06)       # elevated-pixel band for cubes
CONT_Z = (0.04, 0.088)       # container body band (tops z~0.073; occluder pillars reach down to z~0.094)


# ----------------------------------------------------------------- goal ----

def _goal_groups(goal):
    """[[colour, take_all], ...] in the order the colours are mentioned."""
    text = " " + str(goal).lower().replace(",", " , ").replace(".", " . ") + " "
    hits = []
    for c in COLOR_WORDS:
        start = 0
        while True:
            i = text.find(c, start)
            if i < 0:
                break
            hits.append((i, c))
            start = i + 1
    hits.sort()
    groups = []
    prev_end = 0
    for i, c in hits:
        before = text[prev_end:i]
        after = text[i + len(c):i + len(c) + 8]
        take_all = (" all " in before) or (" every " in before) or after.strip().startswith("cubes")
        groups.append([c, bool(take_all)])
        prev_end = i + len(c)
    return groups


# ----------------------------------------------------------- geometry ----

def _cam(frame, cam):
    """(rgb, depth, K, E) of a camera, or None when depth/calibration is missing."""
    rgb = getattr(frame, cam + "_rgb", None)
    dep = getattr(frame, cam + "_depth", None)
    K = getattr(frame, cam + "_K", None)
    E = getattr(frame, cam + "_extrinsic", None)
    if rgb is None or dep is None or K is None or E is None:
        return None
    return rgb, dep, np.asarray(K, dtype=float), np.asarray(E, dtype=float)


def _cloud(dep, K, E):
    """HxWx3 world points from optical-axis depth (mm) and world->camera extrinsic."""
    H, W = dep.shape
    v, u = np.mgrid[0:H, 0:W]
    d = dep.astype(float) / 1000.0
    x = (u + 0.5 - K[0, 2]) * d / K[0, 0]
    y = (v + 0.5 - K[1, 2]) * d / K[1, 1]
    pc = np.stack([x, y, d], -1).reshape(-1, 3)
    w = (pc - E[:, 3]) @ E[:, :3]
    return w.reshape(H, W, 3), d > 0


def _hsv(rgb):
    a = rgb.astype(float)
    mx = a.max(-1)
    mn = a.min(-1)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    d = mx - mn + 1e-9
    h = np.where(mx == r, np.mod((g - b) / d, 6.0), np.where(mx == g, (b - r) / d + 2.0, (r - g) / d + 4.0)) * 60.0
    s = (mx - mn) / (mx + 1e-9)
    return h, s, mx


def _hue_mask(h, color):
    """Hue bands; demo cube hues are red 0, orange 41, yellow 60, green 120,
    blue 240, purple 282 degrees under every recorded lighting variation."""
    if color == "red":
        return (h < 20) | (h > 330)
    if color == "orange":
        return (h >= 20) & (h < 50)
    if color == "yellow":
        return (h >= 50) & (h < 80)
    if color == "green":
        return (h >= 80) & (h < 170)
    if color == "blue":
        return (h >= 200) & (h < 262)
    if color == "purple":
        return (h >= 262) & (h <= 330)
    return np.zeros(h.shape, dtype=bool)


def _clusters(p, rad):
    """Greedy XY clustering of an Nx3 point array -> list of point arrays."""
    out = []
    while len(p):
        c = p[0, :2]
        for _ in range(4):
            m = np.hypot(p[:, 0] - c[0], p[:, 1] - c[1]) < rad
            if not m.any():
                break
            c = p[m, :2].mean(0)
        m = np.hypot(p[:, 0] - c[0], p[:, 1] - c[1]) < rad
        if not m.any():
            m = np.zeros(len(p), dtype=bool)
            m[int(np.argmin(np.hypot(p[:, 0] - c[0], p[:, 1] - c[1])))] = True
        out.append(p[m])
        p = p[~m]
    return out


def _cube_detections(frame, colors):
    """[(colour, x, y, weight)] of elevated coloured blobs seen by either camera."""
    out = []
    for cam in ("wrist", "front"):
        c = _cam(frame, cam)
        if c is None:
            continue
        rgb, dep, K, E = c
        w, valid = _cloud(dep, K, E)
        h, s, v = _hsv(rgb)
        base = valid & (w[..., 2] > CUBE_Z[0]) & (w[..., 2] < CUBE_Z[1]) & (s > 0.4) & (v > 30)
        base = base & (np.abs(w[..., 0]) < 0.45) & (np.abs(w[..., 1]) < 0.45)
        if base.sum() < 6:
            continue
        for col in colors:
            m = base & _hue_mask(h, col)
            if m.sum() < 6:
                continue
            for p in _clusters(w[m], 0.03):
                if len(p) < 6 or not (0.012 < float(p[:, 2].max()) < 0.05):
                    continue   # cube tops are at z~0.034; taller blobs are not cubes
                top = p[p[:, 2] > p[:, 2].max() - 0.006]
                pts = top if len(top) >= 4 else p
                out.append((col, float(pts[:, 0].mean()), float(pts[:, 1].mean()), float(len(p))))
    return out


def _track_cubes(frames, colors):
    """Cube instances [colour, x, y, weight, n_frames, first_frame_index] over the video."""
    inst = []
    for k, f in enumerate(frames):
        for col, x, y, wt in _cube_detections(f, colors):
            best, bd = None, 0.03
            for it in inst:
                if it[0] != col:
                    continue
                d = math.hypot(it[1] - x, it[2] - y)
                if d < bd:
                    best, bd = it, d
            if best is None:
                inst.append([col, x, y, wt, 1, k])
            else:
                W = best[3] + wt
                best[1] = (best[1] * best[3] + x * wt) / W
                best[2] = (best[2] * best[3] + y * wt) / W
                best[3] = W
                best[4] += 1
    # merge same-colour instances closer than a container width
    merged = []
    for it in sorted(inst, key=lambda r: -r[3]):
        hit = None
        for m in merged:
            if m[0] == it[0] and math.hypot(m[1] - it[1], m[2] - it[2]) < 0.035:
                hit = m
                break
        if hit is None:
            merged.append(list(it))
        else:
            W = hit[3] + it[3]
            hit[1] = (hit[1] * hit[3] + it[1] * it[3]) / W
            hit[2] = (hit[2] * hit[3] + it[2] * it[3]) / W
            hit[3] = W
            hit[4] += it[4]
            hit[5] = min(hit[5], it[5])
    return [m for m in merged if m[4] >= 2 and m[3] >= 30]


def _rect_fit(xy):
    """Minimum-area rectangle: (angle in [0, pi/2), centre xy, side lengths)."""
    mean = xy.mean(0)
    q = xy - mean
    best = None
    for k in range(0, 90, 2):
        a = math.radians(k)
        best = _rect_eval(q, mean, a, best)
    a0 = best[1]
    for k in range(-20, 21):
        best = _rect_eval(q, mean, a0 + math.radians(k * 0.1), best)
    return best[1] % (math.pi / 2), best[2], best[3]


def _rect_eval(q, mean, a, best):
    c, s = math.cos(a), math.sin(a)
    Rm = np.array([[c, -s], [s, c]])
    r = q @ Rm
    lo = np.percentile(r, 2, axis=0)
    hi = np.percentile(r, 98, axis=0)
    area = (hi[0] - lo[0]) * (hi[1] - lo[1])
    if best is None or area < best[0]:
        mid = ((lo + hi) / 2.0) @ Rm.T + mean
        return (area, a, mid, hi - lo)
    return best


def _wrap_quarter(a):
    """Map an angle to [-pi/4, pi/4) (square container symmetry)."""
    return (a + math.pi / 4) % (math.pi / 2) - math.pi / 4


def _scene_points(frames, zlo, zhi):
    """Merged world points (both cameras, given frames) with zlo < z < zhi."""
    pts = []
    for f in frames:
        for cam in ("wrist", "front"):
            c = _cam(f, cam)
            if c is None:
                continue
            w, valid = _cloud(c[1], c[2], c[3])
            p = w[valid]
            p = p[(p[:, 2] > zlo) & (p[:, 2] < zhi) & (np.abs(p[:, 0]) < 0.45) & (np.abs(p[:, 1]) < 0.45)]
            pts.append(p)
    if not pts:
        return np.zeros((0, 3))
    return np.concatenate(pts, 0)


def _container_at(p, xy, max_shift=0.03):
    """Container top pose [x, y, ztop, yaw, n] nearest xy from body points p, or None."""
    centre = np.array(xy, dtype=float)
    result = None
    for rad in (0.04, 0.032, 0.028, 0.028):
        sel = p[np.hypot(p[:, 0] - centre[0], p[:, 1] - centre[1]) < rad]
        if len(sel) < 25:
            return result
        ztop = float(np.percentile(sel[:, 2], 97))
        if ztop < 0.06:
            return result
        top = sel[sel[:, 2] > ztop - 0.01]
        if len(top) < 20:
            return result
        ang, mid, sides = _rect_fit(top[:, :2])
        if math.hypot(mid[0] - xy[0], mid[1] - xy[1]) > max_shift:
            return result
        centre = mid
        result = [float(mid[0]), float(mid[1]), ztop, float(_wrap_quarter(ang)), int(len(top))]
    return result


def _all_containers(p):
    """Every container top in body points p: list of [x, y, ztop, yaw, n]."""
    top = p[p[:, 2] > 0.06]
    out = []
    for cl in _clusters(top, 0.025):
        if len(cl) < 30:
            continue
        c = _container_at(p, cl[:, :2].mean(0))
        if c is not None and all(math.hypot(c[0] - o[0], c[1] - o[1]) > 0.03 for o in out):
            out.append(c)
    return out


# ----------------------------------------------------------- planning ----

def perceive_scene(obs, goal):
    """Goal groups, cube instances from the instruction video and the container
    pose covering each requested cube in the latest frames. Moves nothing."""
    groups = _goal_groups(goal)
    video = [f for f in obs.frames if getattr(f, "phase", "") == "demo"]
    live = [f for f in obs.frames if getattr(f, "phase", "") != "demo"]
    if not live:
        live = [obs.current]
    colors = list(COLOR_WORDS)
    cubes = _track_cubes(video, colors) if video else []
    if not cubes:  # no video: cubes might still be visible now
        cubes = _track_cubes(live[-3:] * 2, colors)
    body = _scene_points([live[0], live[-1]] if len(live) > 1 else live, CONT_Z[0], CONT_Z[1])
    conts = _all_containers(body) if len(body) else []
    # assign each cube to a container
    claimed = []
    for cb in cubes:
        c = _container_at(body, cb[1:3]) if len(body) else None
        if c is None:
            c = [cb[1], cb[2], 0.073, 0.0, 0]
        cb.append(c)
        claimed.append(c)
    free = [c for c in conts if all(math.hypot(c[0] - k[0], c[1] - k[1]) > 0.03 for k in claimed)]
    targets, tcolors, used = [], [], []
    for col, take_all in groups:
        mine = [cb for cb in cubes if cb[0] == col and all(cb is not u for u in used)]
        mine.sort(key=lambda r: -r[3])
        if not take_all:
            mine = mine[:1]
        sel = []
        for cb in mine:
            used.append(cb)
            c = cb[6]
            taken = [x for grp in targets for x in grp] + sel
            if all(math.hypot(c[0] - k[0], c[1] - k[1]) > 0.02 for k in taken):
                sel.append(c)   # never plan the same container twice
        if not sel and free:  # colour never seen: best guess is an unclaimed container
            sel = [free.pop(0)]
        tcolors.extend([col] * len(sel))
        targets.append(sel)
    return {"groups": groups, "cubes": [[c[0], round(c[1], 4), round(c[2], 4), round(c[3], 1), c[4], c[5]] for c in cubes],
            "targets": targets, "colors": tcolors, "n_containers": len(conts), "free": free,
            "containers": conts}


def _order_groups(targets, start_xy):
    """Flatten target groups; inside each group visit the nearest container first
    (consistent with the expert order in all four multi-container groups)."""
    out = []
    cur = [float(start_xy[0]), float(start_xy[1])]
    for grp in targets:
        rest = list(grp)
        while rest:
            k = min(range(len(rest)), key=lambda i: math.hypot(rest[i][0] - cur[0], rest[i][1] - cur[1]))
            t = rest.pop(k)
            out.append(t)
            cur = [t[0], t[1]]
    return out


def perceive_decide(obs, goal, memory, last):
    """Plan once from the instruction video and first execution frame, then pick
    each goal container in order (put back all but the last); retry misses."""
    mem = {}
    for k in ("colors", "targets", "yaws", "stage", "attempts", "status", "cubes"):
        mem[k] = memory.get(k) if isinstance(memory, dict) else None
    if mem["targets"] is None or mem["stage"] is None:
        scene = perceive_scene(obs, goal)
        tcp = getattr(obs.current, "tcp", None)
        start = [float(tcp[0]), float(tcp[1])] if tcp is not None else [0.0, 0.0]
        flat_t = []
        flat_c = []
        for grp, (col, _) in zip(scene["targets"], scene["groups"]):
            for t in _order_groups([grp], start if not flat_t else flat_t[-1][:2]):
                flat_t.append(t)
                flat_c.append(col)
        if not flat_t:  # nothing parsed/detected: guess one container if any is seen
            fb = scene["free"][:1] or scene["containers"][:1]
            flat_t = fb
            flat_c = ["unknown"] * len(fb)
        mem["colors"] = flat_c
        mem["targets"] = [[round(t[0], 4), round(t[1], 4), round(t[2], 4)] for t in flat_t]
        mem["yaws"] = ",".join("%.4f" % t[3] for t in flat_t)
        mem["cubes"] = ";".join("%s@%.3f,%.3f" % (c[0], c[1], c[2]) for c in scene["cubes"])
        mem["stage"] = 0
        mem["attempts"] = 0
        mem["status"] = "planned"
    elif last is not None and mem["status"] == "picking":
        text = str(last).lower().replace("'", '"').replace(" ", "")
        if '"grasped":true' in text:
            mem["stage"] = int(mem["stage"]) + 1
            mem["attempts"] = 0
        else:
            mem["attempts"] = int(mem["attempts"] or 0) + 1
            if mem["attempts"] > 3:
                mem["stage"] = int(mem["stage"]) + 1
                mem["attempts"] = 0
    n = len(mem["targets"])
    stage = int(mem["stage"])
    if stage >= n:
        mem["status"] = "done"
        return {"memory": mem, "act": {"tool": "act_hold", "args": {"steps": 40}}}
    t = mem["targets"][stage]
    yaws = str(mem["yaws"]).split(",")
    yaw = float(yaws[stage]) if stage < len(yaws) and yaws[stage] else 0.0
    mem["status"] = "picking"
    att = int(mem["attempts"] or 0)
    args = {"x": float(t[0]), "y": float(t[1]), "z_top": float(t[2]), "yaw": yaw,
            "put_back": stage < n - 1, "extra_depth": min(0.008, 0.004 * att),
            "refine": att < 2}
    return {"memory": mem, "act": {"tool": "act_pick_container", "args": args}}


# ------------------------------------------------------------- control ----

def _go(robot, x, y, z, yaw, grip, speed=0.012, yaw_speed=0.05, settle=20, tol=0.004):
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


def _refine(frame, x, y, yaw):
    """Re-measure the container top near (x, y) from the current frame."""
    body = _scene_points([frame], CONT_Z[0], CONT_Z[1])
    if len(body) < 25:
        return None
    c = _container_at(body, [x, y], max_shift=0.015)
    if c is None or c[4] < 40:
        return None
    return c


def act_pick_container(robot, x, y, z_top, yaw, put_back=False, extra_depth=0.0, refine=True):
    """Open, move above (x, y) at transfer height (z 0.20) with gripper yaw `yaw`,
    optionally re-measure the container from the hover view, descend to
    z_top - 0.012 - extra_depth, close, lift to 0.20. If put_back, lower it to
    where it was, release and retreat to 0.15; otherwise keep holding it up.
    Returns grasped (finger width check), widths and the pose used."""
    x = float(np.clip(x, -XY_LIMIT, XY_LIMIT))
    y = float(np.clip(y, -XY_LIMIT, XY_LIMIT))
    f = robot.now()
    if float(f.tcp[2]) < SAFE_Z - 0.03:
        _go(robot, f.tcp[0], f.tcp[1], SAFE_Z, f.tcp[5], 1.0, settle=5)
    cx, cy = x, y                      # container-top centre
    x = cx + GRASP_X_OFFSET            # commanded TCP
    _go(robot, x, y, SAFE_Z, yaw, 1.0, speed=0.018, settle=25)
    refined = None
    if refine:
        _hold(robot, 1.0, 3, [x, y, SAFE_Z, 0, 0, yaw])
        refined = _refine(robot.now(), cx, cy, yaw)
        if refined is not None:
            cx, cy = refined[0], refined[1]
            x, y = cx + GRASP_X_OFFSET, cy
            if abs(_wrap_quarter(refined[3] - yaw)) < 0.35:   # both estimates ~0.07 rad noise: average
                yaw = yaw + 0.5 * _wrap_quarter(refined[3] - yaw)
            z_top = 0.5 * (z_top + refined[2]) if abs(refined[2] - z_top) < 0.01 else z_top
    zg = float(max(0.045, z_top - GRASP_DEPTH - extra_depth))
    _go(robot, x, y, zg + 0.04, yaw, 1.0, speed=0.012, settle=10)
    _go(robot, x, y, zg, yaw, 1.0, speed=0.005, settle=25, tol=0.003)
    f = _hold(robot, -1.0, 15, [x, y, zg, 0, 0, yaw])
    width_closed = float(np.mean(f.fingers))
    if width_closed <= MISS_WIDTH:
        _hold(robot, 1.0, 10, [x, y, zg, 0, 0, yaw])
        _go(robot, x, y, SAFE_Z, yaw, 1.0, speed=0.012, settle=5)
        return {"grasped": False, "width": width_closed, "x": x, "y": y, "z_grasp": zg,
                "refined": refined is not None}
    f = _go(robot, x, y, SAFE_Z, yaw, -1.0, speed=0.008, settle=10)
    width_lift = float(np.mean(f.fingers))
    grasped = width_lift > MISS_WIDTH
    if grasped and put_back:
        _go(robot, x, y, zg + 0.006, yaw, -1.0, speed=0.01, settle=15)
        _hold(robot, 1.0, 12, [x, y, zg + 0.006, 0, 0, yaw])
        _go(robot, x, y, RETREAT_Z, yaw, 1.0, speed=0.01, settle=5)
    elif grasped:
        _hold(robot, -1.0, 20, [x, y, SAFE_Z, 0, 0, yaw])
    return {"grasped": bool(grasped), "width": width_lift, "x": x, "y": y, "z_grasp": zg,
            "yaw": yaw, "put_back": bool(put_back), "refined": refined is not None}


def act_hold(robot, steps=40):
    """Hold the current pose and gripper state for `steps` control steps."""
    f = robot.now()
    grip = -1.0 if float(np.mean(f.fingers)) < 0.03 else 1.0
    _hold(robot, grip, int(max(1, min(steps, 200))))
    return {"held": int(steps)}

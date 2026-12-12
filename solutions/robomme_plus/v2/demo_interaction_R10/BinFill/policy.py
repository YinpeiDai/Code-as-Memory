"""BinFill (RoboMME-Plus) policy.

Parse the goal's colour counts; locate the bin (rim rectangle) and button (cap top)
once from the front RGB-D camera; estimate the conveyor velocity from consecutive
front frames (zero on a static table); then, per decision, wait for a cube of a
still-needed colour, intercept it on the moving belt (constant-velocity prediction,
wrist-camera refinement), grasp while tracking, carry it into the bin and count it
in memory.  When every requested cube is placed, press the button."""

COLORS = ("red", "green", "blue", "yellow", "orange", "cyan", "magenta")
COLOR_ALIASES = {"purple": "magenta", "pink": "magenta", "violet": "magenta", "teal": "cyan"}
NUMBERS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
           "a": 1, "an": 1, "single": 1, "1": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6}
# measured TCP sits a few mm in -x of the perceived object centre in expert grasps
TCP_OFFSET_X = -0.006
BUTTON_OFFSET_X = -0.008
HOVER_Z = 0.14
BIN_Z = 0.16
CUBE_HALF = 0.02
READY = (-0.06, 0.0, 0.30)
ROLL = math.pi
LEAD = 2           # controller lag (steps) compensated when tracking a moving cube
XY_SPEED = 0.016   # max commanded xy change per step while pursuing


# ----------------------------------------------------------------------------- goal

def _parse_goal(goal):
    text = str(goal).lower().replace(",", " ").replace(".", " ").replace(";", " ")
    words = text.split()
    want = []
    for i, w in enumerate(words):
        base = w[:-1] if w.endswith("s") else w
        if base == "cube" and i >= 2 and words[i - 2] in NUMBERS:
            col = COLOR_ALIASES.get(words[i - 1], words[i - 1])
            if col in COLORS:
                want.extend([col] * NUMBERS[words[i - 2]])
    return want


# ----------------------------------------------------------------------------- perception

def _color_masks(rgb):
    im = rgb.astype(float)
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    return {"red": (r > 50) & (g < 0.35 * r) & (b < 0.35 * r),
            "green": (g > 50) & (g > 1.5 * r) & (g > 1.5 * b),
            "blue": (b > 50) & (b > 1.5 * r) & (b > 1.3 * g),
            "orange": (r > 50) & (g > 0.5 * r) & (g < 0.85 * r) & (b < 0.3 * r),
            "yellow": (r > 50) & (g >= 0.85 * r) & (g < 1.2 * r) & (b < 0.3 * r),
            "cyan": (g > 50) & (b > 0.8 * g) & (b < 1.25 * g) & (r < 0.3 * g),
            "magenta": (r > 50) & (b > 0.8 * r) & (b < 1.25 * r) & (g < 0.3 * r)}


def _saturated(rgb):
    im = rgb.astype(float)
    mx, mn = im.max(2), im.min(2)
    return (mx > 50) & (mx - mn > 0.55 * mx)


def _world_points(K, E, depth):
    """HxWx3 world points from optical-axis depth (mm); invalid depth gives NaN."""
    K = np.asarray(K, float)
    E = np.asarray(E, float)
    H, W = depth.shape
    d = depth.astype(float) / 1000.0
    v, u = np.mgrid[0:H, 0:W].astype(float)
    x = (u + 0.5 - K[0, 2]) / K[0, 0] * d
    y = (v + 0.5 - K[1, 2]) / K[1, 1] * d
    pc = np.stack([x, y, d], -1) - E[:, 3]
    P = pc @ E[:, :3]
    P[d <= 0] = np.nan
    return P


def _cam_center(E):
    E = np.asarray(E, float)
    return -E[:, :3].T @ E[:, 3]


def _label(mask):
    """4-connected component labels of a boolean mask (0 = background)."""
    H, W = mask.shape
    lab = np.where(mask, np.arange(1, H * W + 1).reshape(H, W), 0)
    for _ in range(600):
        m = lab.copy()
        m[1:, :] = np.maximum(m[1:, :], lab[:-1, :])
        m[:-1, :] = np.maximum(m[:-1, :], lab[1:, :])
        m[:, 1:] = np.maximum(m[:, 1:], lab[:, :-1])
        m[:, :-1] = np.maximum(m[:, :-1], lab[:, 1:])
        m = np.where(mask, m, 0)
        if np.array_equal(m, lab):
            break
        lab = m
    return lab


def _components(mask, minpix):
    if not mask.any():
        return []
    lab = _label(mask)
    ids, counts = np.unique(lab[lab > 0], return_counts=True)
    return [lab == i for i, c in zip(ids, counts) if c >= minpix]


def _rect_angle(xy):
    """Edge angle (rad, in [-pi/4, pi/4)) of a square from its points (min-area rectangle)."""
    c = xy.mean(0)
    best = None
    for deg in range(-45, 45, 2):
        a = math.radians(deg)
        ca, sa = math.cos(a), math.sin(a)
        p = (xy - c) @ np.array([[ca, -sa], [sa, ca]])
        area = float(np.ptp(p[:, 0]) * np.ptp(p[:, 1]))
        if best is None or area < best[0]:
            best = (area, a)
    a0 = best[1]
    for deg in (-1.0, 1.0):
        a = a0 + math.radians(deg)
        ca, sa = math.cos(a), math.sin(a)
        p = (xy - c) @ np.array([[ca, -sa], [sa, ca]])
        area = float(np.ptp(p[:, 0]) * np.ptp(p[:, 1]))
        if area < best[0]:
            best = (area, a)
    return best[1]


def _rect_center(xy):
    a = _rect_angle(xy)
    ca, sa = math.cos(a), math.sin(a)
    R = np.array([[ca, -sa], [sa, ca]])
    c0 = xy.mean(0)
    p = (xy - c0) @ R
    cc = (p.min(0) + p.max(0)) / 2.0
    c = c0 + R @ cc
    return [float(c[0]), float(c[1])], a, (p.max(0) - p.min(0))


def _nan9(a):
    return np.nan_to_num(a, nan=9.0)


def _detect_bin_button(frame):
    """Bin centre (rim-top rectangle around the dark interior) and button centre (cap top)."""
    P = _world_points(frame.front_K, frame.front_extrinsic, frame.front_depth)
    im = frame.front_rgb.astype(float)
    mx, mn = im.max(2), im.min(2)
    X, Y, Z = _nan9(P[..., 0]), _nan9(P[..., 1]), _nan9(P[..., 2])
    sat = mx - mn > 0.5 * mx
    dark = (mx < 40) & (Z > -0.005) & (Z < 0.045) & (X > -0.5)
    bin_xy = None
    comps = _components(dark, 20)
    if comps:
        big = max(comps, key=lambda m: int(m.sum()))
        pts = P[big]
        dc = [float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1]))]
        bin_xy = dc
        near = np.hypot(X - dc[0], Y - dc[1]) < 0.085
        rim = near & (Z > 0.02) & (Z < 0.09) & (~sat) & (~dark)
        if rim.sum() > 30:
            zr = float(np.percentile(Z[rim], 98))
            top = rim & (Z > zr - 0.004)
            if top.sum() > 30:
                c, _, ext = _rect_center(P[top][:, :2])
                if 0.05 < float(max(ext)) < 0.16 and math.hypot(c[0] - dc[0], c[1] - dc[1]) < 0.05:
                    bin_xy = c
    button_xy = None
    lowsat = (mx - mn < 0.12 * mx + 6) & (mx > 25)
    cap = lowsat & (Z > 0.025) & (Z < 0.045) & (X > -0.52) & (X < 0.25) & (np.abs(Y) < 0.45)
    if bin_xy is not None:
        cap = cap & (np.hypot(X - bin_xy[0], Y - bin_xy[1]) > 0.085)
    comps = _components(cap, 10)
    best = None
    for comp in comps:
        pts = P[comp]
        n = len(pts)
        ext = float(max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1])))
        if ext > 0.09:
            continue
        zt = float(np.max(pts[:, 2]))
        plate = lowsat & (Z > 0.008) & (Z < 0.024) & (np.hypot(X - pts[:, 0].mean(), Y - pts[:, 1].mean()) < 0.05)
        score = n + 0.5 * int(plate.sum())
        if best is None or score > best[0]:
            topp = pts[pts[:, 2] > zt - 0.004]
            best = (score, [float(topp[:, 0].mean()), float(topp[:, 1].mean())])
    if best is not None:
        button_xy = best[1]
    return bin_xy, button_xy


def _detect_belt_end(frame, bin_xy, button_xy, v):
    """Largest belt-surface coordinate along the belt motion direction (None when no belt)."""
    vn = float(math.hypot(v[0], v[1]))
    if vn < 1e-4:
        return None
    d = np.array([v[0], v[1]]) / vn
    P = _world_points(frame.front_K, frame.front_extrinsic, frame.front_depth)
    im = frame.front_rgb.astype(float)
    mx, mn = im.max(2), im.min(2)
    X, Y, Z = _nan9(P[..., 0]), _nan9(P[..., 1]), _nan9(P[..., 2])
    m = (Z > 0.010) & (Z < 0.024) & (mx - mn < 0.25 * mx + 8) & (X > -0.45) & (X < 0.4)
    for c in (bin_xy, button_xy):
        if c is not None:
            m = m & (np.hypot(X - c[0], Y - c[1]) > 0.09)
    if m.sum() < 1500:
        return None
    s = X[m] * d[0] + Y[m] * d[1]
    return float(np.percentile(s, 99.5))


def _cube_list(P, rgb, colors, zlo=0.028, zhi=0.08, minpix=6):
    """Cube top faces of given colours ('any' = any saturated colour): colour, xy, top z, n, pts."""
    Z = _nan9(P[..., 2])
    band = (Z > zlo) & (Z < zhi)
    masks = _color_masks(rgb)
    out = []
    for c in colors:
        cm = _saturated(rgb) if c == "any" else masks[c]
        for comp in _components(cm & band, minpix):
            pts = P[comp]
            zt = float(np.percentile(pts[:, 2], 90))
            top = pts[pts[:, 2] > zt - 0.006]
            if len(top) < 3:
                top = pts
            col = rgb[comp].astype(float).mean(0)
            out.append({"color": c, "xy": [float(np.mean(top[:, 0])), float(np.mean(top[:, 1]))],
                        "z": zt, "n": int(len(pts)), "pts": top[:, :2], "rgb": col})
    return out


def _erode(mask):
    m = mask.copy()
    m[1:, :] &= mask[:-1, :]
    m[:-1, :] &= mask[1:, :]
    m[:, 1:] &= mask[:, :-1]
    m[:, :-1] &= mask[:, 1:]
    m[0, :] = False
    m[-1, :] = False
    m[:, 0] = False
    m[:, -1] = False
    return m


def _split_cubes(P, rgb, color, zlo=0.028, zhi=0.08, minpix=25):
    """Like _cube_list for one colour, but separates touching same-colour cubes by erosion
    when a blob's top face is wider than one cube (wrist close-up use)."""
    out = []
    for c in _cube_list(P, rgb, [color], zlo, zhi, minpix):
        _, _, ext = _rect_center(c["pts"]) if len(c["pts"]) >= 5 else (None, None, np.zeros(2))
        if float(max(ext)) <= 0.056:
            out.append(c)
            continue
        Z = _nan9(P[..., 2])
        X, Y = _nan9(P[..., 0]), _nan9(P[..., 1])
        m = _color_masks(rgb)[color] & (Z > c["z"] - 0.006) & (Z < zhi)
        m = m & (np.hypot(X - c["xy"][0], Y - c["xy"][1]) < 0.09)
        parts = []
        for _ in range(14):
            m = _erode(m)
            parts = _components(m, 15)
            if len(parts) >= 2 or not parts:
                break
        if len(parts) >= 2:
            for comp in parts:
                pts = P[comp]
                out.append({"color": color, "xy": [float(pts[:, 0].mean()), float(pts[:, 1].mean())],
                            "z": c["z"], "n": int(c["n"] / len(parts)), "pts": pts[:, :2], "rgb": c["rgb"],
                            "split": True})
        else:
            out.append(c)
    return out


def _front_cubes(frame, colors):
    P = _world_points(frame.front_K, frame.front_extrinsic, frame.front_depth)
    return _cube_list(P, frame.front_rgb, colors)


def _obstacles(P, zlo=0.026, zhi=0.09):
    Z = _nan9(P[..., 2])
    m = (Z > zlo) & (Z < zhi)
    pts = P[m][:, :2]
    if len(pts) > 4000:
        pts = pts[::max(1, len(pts) // 4000)]
    return pts


def _estimate_velocity(frames):
    """Belt velocity (m/step) from two front frames of the same phase ~10 steps apart."""
    if not frames:
        return None, 0
    cur = frames[-1]
    best = None
    for f in frames[:-1]:
        if f.phase != cur.phase:
            continue
        dt = int(cur.step) - int(f.step)
        if 4 <= dt <= 40:
            if best is None or abs(dt - 10) < abs(best[0] - 10):
                best = (dt, f)
    if best is None:
        return None, 0
    dt, prev = best
    a = _front_cubes(prev, ["any"])
    b = _front_cubes(cur, ["any"])
    a = [c for c in a if c["n"] < 400 and c["z"] < 0.075]
    b = [c for c in b if c["n"] < 400 and c["z"] < 0.075]
    disp = []
    for c in a:
        bestm = None
        for q in b:
            dcol = float(np.linalg.norm(np.asarray(q["rgb"]) / (max(q["rgb"]) + 1) - np.asarray(c["rgb"]) / (max(c["rgb"]) + 1)))
            d = math.hypot(q["xy"][0] - c["xy"][0], q["xy"][1] - c["xy"][1])
            if dcol < 0.25 and d < 0.006 * dt + 0.01 and abs(q["z"] - c["z"]) < 0.006:
                if bestm is None or d < bestm[0]:
                    bestm = (d, q)
        if bestm is not None:
            q = bestm[1]
            disp.append([(q["xy"][0] - c["xy"][0]) / dt, (q["xy"][1] - c["xy"][1]) / dt])
    if len(disp) < 2:
        return None, len(disp)
    D = np.array(disp)
    d = np.median(D, 0)
    inl = np.hypot(D[:, 0] - d[0], D[:, 1] - d[1]) < 0.0006
    if int(inl.sum()) < 2 or inl.sum() < 0.6 * len(D):
        return None, 0
    d = D[inl].mean(0)
    if math.hypot(d[0], d[1]) < 0.0003:
        d = np.zeros(2)
    return [float(d[0]), float(d[1])], int(inl.sum())


# ----------------------------------------------------------------------------- decision

def _last_text(last):
    if last is None:
        return ""
    return str(last)


def perceive_decide(obs, goal, memory, last):
    """Parse the goal once, locate bin/button and the belt velocity, then pick-place each
    remaining cube colour in turn (counting only verified releases), finally press the button."""
    f = obs.current
    mem = dict(memory)
    if mem.get("remaining") is None:
        mem["remaining"] = _parse_goal(goal)
        mem["placed"] = []
        mem["failures"] = 0
        mem["status"] = "start"
    if mem.get("bin") is None or mem.get("button") is None:
        b, k = _detect_bin_button(f)
        if mem.get("bin") is None and b is not None:
            mem["bin"] = b
        if mem.get("button") is None and k is not None:
            mem["button"] = k
    v, n = _estimate_velocity(list(obs.frames))
    if v is not None and (mem.get("belt_v") is None or n >= 3):
        mem["belt_v"] = v
        mem["belt_end"] = _detect_belt_end(f, mem.get("bin"), mem.get("button"), v)
    remaining = list(mem["remaining"])
    text = _last_text(last)
    if "placed_color" in text:
        for c in COLORS:
            if ('"placed_color": "%s"' % c) in text and c in remaining:
                remaining.remove(c)
                mem["placed"] = list(mem["placed"]) + [c]
                break
    elif "grasp_failed" in text:
        mem["failures"] = int(mem["failures"] or 0) + 1
    mem["remaining"] = remaining

    def out(tool, args, status):
        mem["status"] = status
        return {"memory": {"remaining": mem["remaining"], "placed": mem["placed"], "bin": mem.get("bin"),
                           "button": mem.get("button"), "failures": mem["failures"],
                           "belt_v": mem.get("belt_v"), "belt_end": mem.get("belt_end"),
                           "status": status},
                "act": {"tool": tool, "args": args}}

    if mem.get("bin") is None or mem.get("button") is None:
        return out("act_observe", {"wait": 8}, "looking for bin/button")
    if not remaining:
        return out("act_press_button", {"button_xy": mem["button"]}, "pressing button")
    if mem.get("belt_v") is None:
        return out("act_observe", {"wait": 10}, "measuring belt motion")
    colors = sorted(set(remaining))
    return out("act_pick_place", {"colors": colors, "bin_xy": mem["bin"], "button_xy": mem["button"],
                                  "belt_v": mem["belt_v"], "belt_end": mem.get("belt_end")},
               "picking one of %s" % ",".join(colors))


# ----------------------------------------------------------------------------- control

def _cmd(robot, x, y, z, yaw, grip):
    return robot.step(float(x), float(y), float(z), ROLL, 0.0, float(yaw), float(grip))


def _move(robot, target, yaw, grip, speed=0.014, tol=0.004, settle=12):
    """Carrot-interpolated straight-line move of the TCP to a static target."""
    f = robot.now()
    start = np.array(f.tcp[:3], float)
    yaw0 = float(f.tcp[5])
    goal = np.array(target, float)
    dist = float(np.linalg.norm(goal - start))
    dyaw = math.atan2(math.sin(yaw - yaw0), math.cos(yaw - yaw0))
    n = max(1, int(math.ceil(max(dist / speed, abs(dyaw) / 0.08))))
    for i in range(1, n + 1):
        s = i / n
        p = start + (goal - start) * s
        _cmd(robot, p[0], p[1], p[2], yaw0 + dyaw * s, grip)
    for _ in range(settle):
        f = robot.now()
        if np.linalg.norm(np.array(f.tcp[:3]) - goal) < tol:
            break
        _cmd(robot, goal[0], goal[1], goal[2], yaw0 + dyaw, grip)
    return robot.now()


def _hold(robot, grip, n):
    f = robot.now()
    p = f.tcp
    for _ in range(n):
        _cmd(robot, p[0], p[1], p[2], p[5], grip)
    return robot.now()


def _choose_yaw(center, angle, others):
    """Grasp yaw (cube edge angle mod 90 deg) whose finger sweep has most clearance."""
    best = None
    for k in (-1, 0, 1):
        yaw = angle + k * math.pi / 2
        if abs(yaw) > math.radians(100):
            continue
        d = np.array([math.sin(yaw), -math.cos(yaw)])
        nrm = np.array([math.cos(yaw), math.sin(yaw)])
        conflicts = 0
        if len(others):
            rel = others - np.array(center)
            far = np.hypot(rel[:, 0], rel[:, 1]) > 0.032
            along = np.abs(rel @ d)
            perp = np.abs(rel @ nrm)
            conflicts = int(np.sum(far & (along < 0.075) & (perp < 0.022)))
        cost = conflicts * 1.0 + 0.01 * abs(yaw)
        if best is None or cost < best[0]:
            best = (cost, yaw, conflicts)
    return best[1], best[2]


def _wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def _track(robot, st, z_goal, yaw_goal, grip, steps, until=None, zspeed=0.012):
    """Step while the commanded xy follows the predicted cube position (+ TCP offset).
    st: dict with p0, s0, v, cmd (commanded xyz), yaw (commanded yaw)."""
    v = st["v"]
    for i in range(steps):
        f = robot.now()
        s = int(f.step)
        gx = st["p0"][0] + v[0] * (s + LEAD - st["s0"]) + TCP_OFFSET_X
        gy = st["p0"][1] + v[1] * (s + LEAD - st["s0"])
        c = st["cmd"]
        dx, dy = gx - c[0], gy - c[1]
        dn = math.hypot(dx, dy)
        lim = XY_SPEED + math.hypot(v[0], v[1])
        if dn > lim:
            dx, dy = dx * lim / dn, dy * lim / dn
        dz = max(-zspeed, min(zspeed, z_goal - c[2]))
        dyaw = max(-0.08, min(0.08, _wrap(yaw_goal - st["yaw"])))
        st["cmd"] = [c[0] + dx, c[1] + dy, c[2] + dz]
        st["yaw"] = st["yaw"] + dyaw
        _cmd(robot, st["cmd"][0], st["cmd"][1], st["cmd"][2], st["yaw"], grip)
        if until is not None and until(robot.now(), st):
            return True
    return False


def _pred(st, s):
    return [st["p0"][0] + st["v"][0] * (s - st["s0"]), st["p0"][1] + st["v"][1] * (s - st["s0"])]


def _select_target(cubes, tcp, v, belt_end, bin_xy, button_xy, others):
    """Feasible cube (reachable before the belt end) with the earliest interception."""
    vn = math.hypot(v[0], v[1])
    best = None
    for cb in cubes:
        xy = cb["xy"]
        if cb["n"] < 8 or cb["z"] > 0.075:
            continue
        if bin_xy is not None and math.hypot(xy[0] - bin_xy[0], xy[1] - bin_xy[1]) < 0.075:
            continue
        if button_xy is not None and math.hypot(xy[0] - button_xy[0], xy[1] - button_xy[1]) < 0.05:
            continue
        # crude interception time: travel + refine + descend + close
        t_need = 0.0
        p = list(xy)
        for _ in range(4):
            dist = math.hypot(p[0] - tcp[0], p[1] - tcp[1])
            t_need = dist / XY_SPEED + abs(tcp[2] - HOVER_Z) / 0.014 + 34
            p = [xy[0] + v[0] * t_need, xy[1] + v[1] * t_need]
        if p[0] < -0.30 or p[0] > 0.20 or abs(p[1]) > 0.32:
            continue
        if vn > 1e-4:
            s_end = (p[0] * v[0] + p[1] * v[1]) / vn
            lim = belt_end if belt_end is not None else 0.28
            if s_end > lim - 0.05:
                continue
            if (xy[0] * v[0] + xy[1] * v[1]) / vn < -0.32:
                continue
        if len(others):
            d = np.hypot(others[:, 0] - xy[0], others[:, 1] - xy[1])
            d = d[d > 0.035]
            clear = float(d.min()) if len(d) else 1.0
        else:
            clear = 1.0
        score = t_need - 300.0 * min(clear, 0.06)
        if best is None or score < best[0]:
            best = (score, cb, t_need)
    return None if best is None else best[1]


def act_observe(robot, wait=8):
    """Hold the arm at a high ready pose (clear front view) with the gripper open for `wait` steps."""
    f = robot.now()
    if np.linalg.norm(np.array(f.tcp[:3]) - np.array(READY)) > 0.02:
        _move(robot, READY, 0.0, 1.0, speed=0.018, settle=4)
    _hold(robot, 1.0, int(max(2, min(60, wait))))
    return {"observed": True, "step": int(robot.now().step)}


def act_pick_place(robot, colors, bin_xy, button_xy=None, belt_v=None, belt_end=None, max_wait=420):
    """Wait (at the ready pose) for a cube of one of `colors` that can be intercepted, follow it
    on the belt (velocity `belt_v` m/step), refine with the wrist camera, grasp while tracking,
    carry it above `bin_xy` and release. Returns placed_color on a verified release, otherwise
    grasp_failed / no_target with a reason."""
    v = [float(belt_v[0]), float(belt_v[1])] if belt_v else [0.0, 0.0]
    f = robot.now()
    if f.tcp[2] < 0.12:
        _move(robot, [f.tcp[0], f.tcp[1], HOVER_Z + 0.02], float(f.tcp[5]), 1.0, speed=0.014, settle=2)
    waited = 0
    found = False
    misses = 0
    while not found:
        tgt = None
        while True:
            f = robot.now()
            cubes = _front_cubes(f, list(colors))
            P = _world_points(f.front_K, f.front_extrinsic, f.front_depth)
            others = _obstacles(P)
            tgt = _select_target(cubes, f.tcp, v, belt_end, bin_xy, button_xy, others)
            if tgt is not None:
                break
            if waited >= max_wait:
                return {"no_target": True, "waited": waited, "wrist_misses": misses}
            if np.linalg.norm(np.array(f.tcp[:3]) - np.array(READY)) > 0.03:
                _move(robot, READY, 0.0, 1.0, speed=0.018, settle=2)
            else:
                _hold(robot, 1.0, 4)
            waited += 4
        color = tgt["color"]
        f = robot.now()
        st = {"p0": list(tgt["xy"]), "s0": int(f.step), "v": v,
              "cmd": [float(f.tcp[0]), float(f.tcp[1]), float(f.tcp[2])], "yaw": _wrap(float(f.tcp[5]))}

        def near_hover(fr, s):
            p = _pred(s, int(fr.step))
            return (math.hypot(fr.tcp[0] - p[0] - TCP_OFFSET_X, fr.tcp[1] - p[1]) < 0.008
                    and abs(fr.tcp[2] - HOVER_Z) < 0.01)

        _track(robot, st, HOVER_Z, st["yaw"], 1.0, 90, until=near_hover, zspeed=0.016)
        # wrist refinement (two looks)
        topz, angle = (0.056 if math.hypot(v[0], v[1]) > 1e-4 else 0.04), 0.0
        surf = None
        others = np.zeros((0, 2))
        for look in range(2):
            _track(robot, st, HOVER_Z, st["yaw"], 1.0, 2)
            f = robot.now()
            P = _world_points(f.wrist_K, f.wrist_extrinsic, f.wrist_depth)
            cand = _split_cubes(P, f.wrist_rgb, color, zlo=0.028, zhi=0.08, minpix=25)
            p = _pred(st, int(f.step))
            cand = [c for c in cand if math.hypot(c["xy"][0] - p[0], c["xy"][1] - p[1]) < 0.05 and c["n"] >= 60]
            if not cand:
                continue
            c = min(cand, key=lambda c: math.hypot(c["xy"][0] - p[0], c["xy"][1] - p[1]))
            xyc, ang, ext = _rect_center(c["pts"])
            if float(max(ext)) > 0.056:   # still merged: fall back to the mean
                xyc = c["xy"]
            st["p0"], st["s0"] = list(xyc), int(f.step)
            topz, angle, found = c["z"], ang, True
            Z = _nan9(P[..., 2])
            dd = np.hypot(_nan9(P[..., 0]) - xyc[0], _nan9(P[..., 1]) - xyc[1])
            ring = (dd > 0.035) & (dd < 0.07) & (Z < topz - 0.025) & (Z > -0.02)
            surf = float(np.median(Z[ring])) if ring.sum() > 50 else None
            others = _obstacles(P)
            _track(robot, st, HOVER_Z, st["yaw"], 1.0, 3, until=near_hover)
        if not found:
            misses += 1
            if misses >= 3:
                return {"grasp_failed": True, "reason": "cube not seen by wrist camera", "color": color}
            ff = robot.now()
            _move(robot, [ff.tcp[0], ff.tcp[1], READY[2]], float(ff.tcp[5]), 1.0, speed=0.018, settle=2)
    obst = [others]
    for c0, half in ((bin_xy, 0.055), (button_xy, 0.038)):
        if c0 is not None:
            s = np.linspace(-half, half, 12)
            ring = [[c0[0] + a, c0[1] + b] for a in s for b in (-half, half)] + \
                   [[c0[0] + b, c0[1] + a] for a in s for b in (-half, half)]
            pr = _pred(st, int(robot.now().step))
            # static obstacles expressed relative to the moving cube are ignored when far away
            ring = [q for q in ring if math.hypot(q[0] - pr[0], q[1] - pr[1]) < 0.15]
            if ring:
                obst.append(np.array(ring))
    rel_obst = np.concatenate(obst, 0)
    pnow = _pred(st, int(robot.now().step))
    yaw, conflicts = _choose_yaw(pnow, angle, rel_obst)
    gz = topz - CUBE_HALF - 0.001
    if surf is not None and 0.03 < topz - surf < 0.05:
        gz = surf + 0.019          # expert grasp height: table 0.019-0.021, belt (0.016) 0.035
    gz = max(0.012, min(0.06, gz))
    # rotate while hovering, then descend while tracking
    _track(robot, st, HOVER_Z, yaw, 1.0, 30, until=lambda fr, s: abs(_wrap(fr.tcp[5] - yaw)) < 0.05 and abs(_wrap(s["yaw"] - yaw)) < 1e-6)
    # mid-descent wrist look: correct the position and (if consistent) the belt velocity
    hover_p, hover_s = list(st["p0"]), int(st["s0"])
    _track(robot, st, gz + 0.06, yaw, 1.0, 20, until=lambda fr, s: fr.tcp[2] < gz + 0.065)
    v_wrist = None
    f = robot.now()
    P = _world_points(f.wrist_K, f.wrist_extrinsic, f.wrist_depth)
    cand = _split_cubes(P, f.wrist_rgb, color, zlo=0.028, zhi=0.08, minpix=60)
    p = _pred(st, int(f.step))
    cand = [c for c in cand if math.hypot(c["xy"][0] - p[0], c["xy"][1] - p[1]) < 0.02 and c["n"] >= 300]
    if cand:
        c = min(cand, key=lambda c: math.hypot(c["xy"][0] - p[0], c["xy"][1] - p[1]))
        xyc, ang, ext = _rect_center(c["pts"])
        if float(max(ext)) <= 0.046 and float(min(ext)) >= 0.03:
            ds = int(f.step) - hover_s
            if ds >= 6:
                vw = [(xyc[0] - hover_p[0]) / ds, (xyc[1] - hover_p[1]) / ds]
                if math.hypot(vw[0] - st["v"][0], vw[1] - st["v"][1]) < 0.001:
                    v_wrist = vw
                    st["v"] = [0.5 * (st["v"][0] + vw[0]), 0.5 * (st["v"][1] + vw[1])]
            st["p0"], st["s0"] = list(xyc), int(f.step)
    _track(robot, st, gz + 0.04, yaw, 1.0, 30, until=lambda fr, s: fr.tcp[2] < gz + 0.045)
    _track(robot, st, gz, yaw, 1.0, 20, until=lambda fr, s: fr.tcp[2] < gz + 0.004, zspeed=0.008)
    _track(robot, st, gz, yaw, 1.0, 2)
    _track(robot, st, gz, yaw, -1.0, 7)
    _track(robot, st, gz + 0.03, yaw, -1.0, 3)
    f = _move(robot, [robot.now().tcp[0], robot.now().tcp[1], HOVER_Z + 0.02], yaw, -1.0, speed=0.014, settle=2)
    width = float(np.mean(f.fingers))
    if width < 0.008:
        _hold(robot, 1.0, 4)
        return {"grasp_failed": True, "reason": "empty gripper", "color": color, "finger": width,
                "conflicts": conflicts}
    target = [bin_xy[0] + TCP_OFFSET_X, bin_xy[1], BIN_Z]
    f = _move(robot, target, yaw, -1.0, speed=0.016, tol=0.006, settle=10)
    width = float(np.mean(f.fingers))
    if width < 0.008:
        _hold(robot, 1.0, 4)
        return {"grasp_failed": True, "reason": "cube dropped in transit", "color": color}
    _hold(robot, 1.0, 10)
    return {"placed_color": color, "yaw": float(yaw), "finger_before_release": width,
            "conflicts": conflicts, "grasp_z": float(gz), "top_z": float(topz),
            "surface_z": surf, "step": int(robot.now().step), "v_wrist": v_wrist,
            "mid_look": bool(cand)}


def act_press_button(robot, button_xy):
    """Close the gripper above the button, push its cap down to z~0.02 and come back up."""
    f = robot.now()
    bx, by = button_xy[0] + BUTTON_OFFSET_X, button_xy[1]
    if f.tcp[2] < 0.12:
        _move(robot, [f.tcp[0], f.tcp[1], 0.15], float(f.tcp[5]), 1.0, speed=0.012, settle=3)
    _move(robot, [bx, by, 0.15], 0.0, -1.0, speed=0.016, tol=0.005, settle=10)
    _hold(robot, -1.0, 4)
    _move(robot, [bx, by, 0.07], 0.0, -1.0, speed=0.012, settle=2)
    _move(robot, [bx, by, 0.020], 0.0, -1.0, speed=0.005, tol=0.003, settle=10)
    _hold(robot, -1.0, 6)
    _move(robot, [bx, by, 0.15], 0.0, -1.0, speed=0.012, settle=3)
    return {"pressed": True}

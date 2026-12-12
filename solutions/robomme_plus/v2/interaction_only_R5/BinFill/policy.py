"""BinFill policy: parse the goal's colour counts, put exactly that many cubes of each
colour into the bin (front RGB-D for coarse localisation, wrist RGB-D for the final
centre/yaw), count placements in memory, then press the button."""

COLORS = ("red", "green", "blue")
NUMBERS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
           "a": 1, "an": 1, "1": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6}
# measured TCP sits ~5 mm in -x of the perceived object centre in every expert grasp
TCP_OFFSET_X = -0.002
BUTTON_OFFSET_X = -0.008
HOVER_Z = 0.15
BIN_Z = 0.20
CUBE_HALF = 0.02
HOME = (-0.06, 0.0, 0.40)
ROLL = math.pi


def _parse_goal(goal):
    text = str(goal).lower().replace(",", " ").replace(".", " ")
    words = text.split()
    want = []
    for i, w in enumerate(words):
        base = w[:-1] if w.endswith("s") else w
        if base == "cube" and i >= 2 and words[i - 1] in COLORS and words[i - 2] in NUMBERS:
            want.extend([words[i - 1]] * NUMBERS[words[i - 2]])
    return want


def _color_masks(rgb):
    """Lighting-tolerant colour masks (ratio tests with a low brightness floor)."""
    im = rgb.astype(float)
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    return {"red": (r > 28) & (g < 0.35 * r) & (b < 0.35 * r),
            "green": (g > 28) & (g > 1.5 * r) & (g > 1.5 * b),
            "blue": (b > 28) & (b > 1.5 * r) & (b > 1.3 * g)}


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


def _label(mask):
    """4-connected component labels of a boolean mask (0 = background)."""
    H, W = mask.shape
    lab = np.where(mask, np.arange(1, H * W + 1).reshape(H, W), 0)
    for _ in range(400):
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
    lab = _label(mask)
    ids, counts = np.unique(lab[lab > 0], return_counts=True)
    return [lab == i for i, c in zip(ids, counts) if c >= minpix]


def _rect_angle(xy):
    """Edge angle (rad, in [-pi/4, pi/4)) of a square from its top-face points."""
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


def _detect_bin_button(frame):
    """Bin centre (dark interior above the table) and button centre (low-saturation plate with a
    raised cap) from the front camera, using geometry plus saturation (robust to lighting)."""
    P = _world_points(frame.front_K, frame.front_extrinsic, frame.front_depth)
    im = frame.front_rgb.astype(float)
    mx, mn = im.max(2), im.min(2)
    zf = np.nan_to_num(P[..., 2], nan=9.0)
    xs = np.nan_to_num(P[..., 0], nan=-9.0)
    ys = np.nan_to_num(P[..., 1], nan=9.0)
    inside = (xs > -0.42) & (xs < 0.3) & (np.abs(ys) < 0.4)
    dark = (mx < 28) & (zf > 0.008) & (zf < 0.045) & inside
    grey = (mx - mn <= 0.15 * mx + 6) & (mx > 20) & (zf > 0.006) & (zf < 0.07) & inside
    bin_xy = None
    comps = _components(dark, 30)
    if comps:
        big = max(comps, key=lambda m: int(m.sum()))
        pts = P[big]
        bin_xy = [float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1]))]
    else:
        rim = [c for c in _components(grey & (zf > 0.04), 30)]
        if rim:
            big = max(rim, key=lambda m: int(m.sum()))
            lo, hi = P[big][:, :2].min(0), P[big][:, :2].max(0)
            bin_xy = [float((lo[0] + hi[0]) / 2), float((lo[1] + hi[1]) / 2)]
    button_xy = None
    cand = grey
    if bin_xy is not None:
        cand = cand & (np.hypot(xs - bin_xy[0], ys - bin_xy[1]) > 0.075)
    best = None
    for comp in _components(cand, 12):
        pts = P[comp]
        ztop = float(np.percentile(pts[:, 2], 95))
        lo, hi = pts[:, :2].min(0), pts[:, :2].max(0)
        size = float(max(hi - lo))
        if size > 0.09 or ztop < 0.02 or ztop > 0.05:
            continue
        score = len(pts)
        if best is None or score > best[0]:
            best = (score, [float((lo[0] + hi[0]) / 2), float((lo[1] + hi[1]) / 2)])
    if best is None:
        # fallback when the plate touches another grey surface (e.g. a belt): the raised cap alone
        for comp in _components(cand & (zf > 0.022) & (zf < 0.05), 6):
            pts = P[comp]
            lo, hi = pts[:, :2].min(0), pts[:, :2].max(0)
            if float(max(hi - lo)) > 0.05:
                continue
            if best is None or len(pts) > best[0]:
                best = (len(pts), [float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1]))])
    if best is not None:
        button_xy = best[1]
    return bin_xy, button_xy


def _detect_cubes(rgb, depth, K, E, colors, zlo=0.028, zhi=0.06, split=False):
    """Cube top faces of the given colours: list of dicts with colour, xy, top z, points."""
    P = _world_points(K, E, depth)
    zf = np.nan_to_num(P[..., 2], nan=9.0)
    top = (zf > zlo) & (zf < zhi)
    out = []
    masks = _color_masks(rgb)
    for c in colors:
        comps = _components(masks[c] & top, 6)
        if split:
            comps = [s for comp in comps for s in _split(comp, P)]
        for comp in comps:
            pts = P[comp]
            zt = float(np.percentile(pts[:, 2], 90))
            topf = pts[pts[:, 2] > zt - 0.007]
            if len(topf) >= 4:
                pts = topf
            out.append({"color": c, "xy": [float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1]))],
                        "z": float(np.median(pts[:, 2])), "n": int(len(pts)), "pts": pts[:, :2]})
    return out


def _extent(xy):
    a = _rect_angle(xy)
    ca, sa = math.cos(a), math.sin(a)
    p = (xy - xy.mean(0)) @ np.array([[ca, -sa], [sa, ca]])
    return max(float(np.ptp(p[:, 0])), float(np.ptp(p[:, 1])))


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


def _split(comp, P):
    """Separate touching same-colour top faces by erosion when the blob is wider than one cube."""
    pts = P[comp][:, :2]
    if len(pts) < 20 or _extent(pts) < 0.052:
        return [comp]
    m = comp
    for _ in range(12):
        m = _erode(m)
        parts = _components(m, 15)
        if len(parts) >= 2:
            return parts
        if not parts:
            break
    return [comp]


def _all_colored_points(rgb, depth, K, E):
    """xy of every saturated (any hue, incl. distractor colours) point raised >2.5 cm: cube bodies."""
    P = _world_points(K, E, depth)
    zf = np.nan_to_num(P[..., 2], nan=9.0)
    im = rgb.astype(float)
    mx, mn = im.max(2), im.min(2)
    m = _color_masks(rgb)
    sat = (mx > 30) & (mx - mn > 0.45 * mx)
    anyc = (m["red"] | m["green"] | m["blue"] | sat) & (zf > 0.025) & (zf < 0.12)
    return P[anyc][:, :2]


def _match_velocity(fa, fb):
    """Per-step xy displacement of cubes between two front frames (median over colour-matched
    nearest neighbours). Returns (v, n_matches)."""
    ds = fb.step - fa.step
    if ds <= 0:
        return None, 0
    A = _detect_cubes(fa.front_rgb, fa.front_depth, fa.front_K, fa.front_extrinsic, COLORS, zhi=0.075)
    B = _detect_cubes(fb.front_rgb, fb.front_depth, fb.front_K, fb.front_extrinsic, COLORS, zhi=0.075)
    A = [c for c in A if c["n"] >= 40]
    B = [c for c in B if c["n"] >= 40]
    ds_list = []
    for b in B:
        best = None
        for a in A:
            if a["color"] != b["color"]:
                continue
            d = np.array(b["xy"]) - np.array(a["xy"])
            dist = float(np.hypot(d[0], d[1]))
            if dist < 0.004 * ds + 0.006 and (best is None or dist < best[0]):
                best = (dist, d)
        if best is not None:
            ds_list.append(best[1] / ds)
    if not ds_list:
        return None, 0
    arr = np.array(ds_list)
    return [float(np.median(arr[:, 0])), float(np.median(arr[:, 1]))], len(ds_list)


def _choose_target(cubes, others_xy, bin_xy, avoid, vel, lookahead):
    """Best graspable cube: away from the bin, inside the workspace at the predicted grasp time
    (conveyor-aware), not a recent failure, with the most clearance from other cubes."""
    v = np.array(vel if vel is not None else [0.0, 0.0], float)
    moving = float(np.hypot(v[0], v[1])) > 0.0003
    best = None
    for cb in cubes:
        xy = np.array(cb["xy"])
        fut = xy + v * lookahead
        if bin_xy is not None and np.hypot(*(xy - np.array(bin_xy))) < 0.075:
            continue
        if xy[0] < -0.33 or xy[0] > 0.2 or abs(xy[1]) > 0.3:
            continue
        if moving and (abs(fut[1]) > 0.25 or fut[0] < -0.33 or fut[0] > 0.2):
            continue
        if not moving and any(np.hypot(*(xy - np.array(a))) < 0.02 for a in (avoid or [])):
            continue
        if len(others_xy):
            d = np.hypot(others_xy[:, 0] - xy[0], others_xy[:, 1] - xy[1])
            d = d[d > 0.035]
            clear = float(d.min()) if len(d) else 1.0
        else:
            clear = 1.0
        score = min(clear, 0.1) + 0.0001 * cb["n"]
        if moving:
            # cubes that leave the belt may make the goal impossible: take the most downstream
            # cube that can still be caught first
            vh = v / float(np.hypot(v[0], v[1]))
            score = float(fut @ vh) + 0.3 * min(clear, 0.1)
        if best is None or score > best[0]:
            best = (score, cb)
    return None if best is None else best[1]


MEMORY_FIELDS = ("remaining", "placed", "bin", "button", "failures", "avoid", "status", "conveyor", "vel_samples")


def perceive_decide(obs, goal, memory, last):
    """Parse the goal once, locate bin/button once, estimate the conveyor velocity from the
    front frames, then pick-place each remaining cube colour in turn (counting only verified
    releases), and finally press the button."""
    f = obs.current
    mem = dict(memory)
    if mem.get("remaining") is None:
        mem["remaining"] = _parse_goal(goal)
        mem["placed"] = []
        mem["failures"] = 0
        mem["avoid"] = []
        mem["status"] = "start"
        mem["conveyor"] = None
        mem["vel_samples"] = 0
    if mem.get("bin") is None or mem.get("button") is None:
        b, k = _detect_bin_button(f)
        if mem.get("bin") is None and b is not None:
            mem["bin"] = b
        if mem.get("button") is None and k is not None:
            mem["button"] = k
    # conveyor velocity (per native step) from two front frames of the last action
    frames = obs.frames
    if len(frames) >= 6:
        fa = frames[max(0, len(frames) - 13)]
        v, n = _match_velocity(fa, f)
        if v is not None:
            k = int(mem.get("vel_samples") or 0)
            old = mem.get("conveyor")
            w = float(n)
            if old is None or k == 0:
                mem["conveyor"] = v
                mem["vel_samples"] = n
            else:
                mem["conveyor"] = [(old[0] * k + v[0] * w) / (k + w), (old[1] * k + v[1] * w) / (k + w)]
                mem["vel_samples"] = min(30, k + n)
    remaining = list(mem["remaining"])
    last = _last_text(last)
    if "placed_color" in last:
        for c in COLORS:
            if ('"placed_color": "%s"' % c) in last and c in remaining:
                remaining.remove(c)
                mem["placed"] = list(mem["placed"]) + [c]
                mem["avoid"] = []
                break
    elif "grasp_failed_at" in last:
        mem["failures"] = int(mem["failures"] or 0) + 1
        try:
            i = last.index("[", last.index("grasp_failed_at"))
            j = last.index("]", i)
            xy = [float(v) for v in last[i + 1:j].split(",")[:2]]
            mem["avoid"] = (list(mem["avoid"] or []) + [xy])[-3:]
        except (ValueError, IndexError):
            pass
    mem["remaining"] = remaining

    def out(tool, args, status):
        mem["status"] = status
        return {"memory": {k: mem.get(k) for k in MEMORY_FIELDS}, "act": {"tool": tool, "args": args}}

    if mem.get("bin") is None or mem.get("button") is None:
        return out("act_view_home", {"wait": 5}, "looking for bin/button")
    if not remaining:
        return out("act_press_button", {"button_xy": mem["button"]}, "pressing button")
    if mem.get("conveyor") is None:
        return out("act_view_home", {"wait": 10}, "observing to estimate conveyor motion")
    vel = mem.get("conveyor") or [0.0, 0.0]
    colors = sorted(set(remaining))
    cubes = _detect_cubes(f.front_rgb, f.front_depth, f.front_K, f.front_extrinsic, colors, zhi=0.075)
    others = _all_colored_points(f.front_rgb, f.front_depth, f.front_K, f.front_extrinsic)
    big = [c for c in cubes if c["n"] >= 10]
    tcp = np.array(f.tcp[:3], float)
    look = 60.0
    tgt = _choose_target(big, others, mem["bin"], mem["avoid"], vel, look)
    if tgt is None:
        tgt = _choose_target(cubes, others, mem["bin"], mem["avoid"], vel, look)
    if tgt is None:
        if "viewed_home" in last:
            return out("act_view_home", {"wait": 10}, "waiting for target cubes")
        return out("act_view_home", {"wait": 3}, "no target visible; viewing from home")
    return out("act_pick_place", {"color": tgt["color"], "xy": tgt["xy"], "step": int(f.step),
                                  "vel": [float(vel[0]), float(vel[1])], "bin_xy": mem["bin"],
                                  "button_xy": mem["button"]},
               "picking %s" % tgt["color"])


def _cmd(robot, x, y, z, yaw, grip):
    return robot.step(float(x), float(y), float(z), ROLL, 0.0, float(yaw), float(grip))


def _move(robot, target, yaw, grip, speed=0.014, tol=0.004, settle=12):
    """Carrot-interpolated straight-line move of the TCP to target with fixed gripper command."""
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


def _gripper(robot, grip, n):
    f = robot.now()
    p = f.tcp
    for _ in range(n):
        _cmd(robot, p[0], p[1], p[2], p[5], grip)
    return robot.now()


def _choose_yaw(center, angle, others, cur_yaw):
    """Pick the grasp yaw (cube edge angle mod 90 deg) whose finger sweep has most clearance."""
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


def _cam_offset(frame, yaw):
    """World xy offset of the wrist camera from the TCP if the TCP had this yaw."""
    E = np.asarray(frame.wrist_extrinsic, float)
    cam = -E[:, :3].T @ E[:, 3]
    d = cam[:2] - np.asarray(frame.tcp[:2], float)
    a = yaw - float(frame.tcp[5])
    ca, sa = math.cos(a), math.sin(a)
    return [ca * d[0] - sa * d[1], sa * d[0] + ca * d[1]]


def _last_text(last):
    if last is None:
        return ""
    if isinstance(last, dict):
        parts = []
        for k, v in last.items():
            parts.append('"%s": %s' % (k, ('"%s"' % v) if isinstance(v, str) else str(v)))
        return "{" + ", ".join(parts) + "}"
    return str(last)


def act_view_home(robot, wait=5):
    """Move the arm high near the base (clear front view) with the gripper open and wait `wait` steps."""
    f = robot.now()
    _move(robot, HOME, 0.0, 1.0, speed=0.018, settle=6)
    _gripper(robot, 1.0, int(max(1, min(60, wait))))
    return {"viewed_home": True}


def _wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def _chase(robot, goal_fn, yaw, grip, speed, tol, max_steps, lead=3, min_steps=0, yaw_rate=0.08):
    """Carrot-follow a (possibly moving) goal: goal_fn(step) -> [x, y, z]. The carrot moves at most
    `speed` m/step toward goal(step + lead) (lead compensates the controller lag) and yaw turns at
    most `yaw_rate` rad/step. Stops when the measured TCP is within `tol` of goal(now)."""
    f = robot.now()
    carrot = np.array(f.tcp[:3], float)
    yc = float(f.tcp[5])
    for i in range(int(max_steps)):
        g = np.array(goal_fn(f.step + lead), float)
        d = g - carrot
        n = float(np.linalg.norm(d))
        carrot = g if n <= speed else carrot + d * (speed / n)
        dy = _wrap(yaw - yc)
        yc = yc + max(-yaw_rate, min(yaw_rate, dy))
        f = _cmd(robot, carrot[0], carrot[1], carrot[2], yc, grip)
        err = float(np.linalg.norm(np.array(f.tcp[:3]) - np.array(goal_fn(f.step), float)))
        if i + 1 >= min_steps and err < tol and abs(_wrap(yaw - float(f.tcp[5]))) < 0.06:
            break
    return f


def _reachable(p):
    """Grasp xy inside the safe workspace (the belt carries cubes away beyond |y|~0.3)."""
    return -0.33 < float(p[0]) < 0.2 and abs(float(p[1])) < 0.29


def _wrist_find(f, color, near, radius=0.05):
    cubes = _detect_cubes(f.wrist_rgb, f.wrist_depth, f.wrist_K, f.wrist_extrinsic, [color],
                          zlo=0.028, zhi=0.08, split=True)
    cand = [c for c in cubes if c["n"] >= 25 and np.hypot(c["xy"][0] - near[0], c["xy"][1] - near[1]) < radius]
    if not cand:
        return None
    return min(cand, key=lambda c: np.hypot(c["xy"][0] - near[0], c["xy"][1] - near[1]))


def act_pick_place(robot, color, xy, bin_xy, step=None, vel=None, button_xy=None):
    """Grasp the `color` cube seen at `xy` (front camera, native step `step`; it moves with the
    conveyor velocity `vel` [m/step]): hover the wrist camera over its predicted position,
    refine centre/yaw/velocity with the wrist RGB-D, descend while tracking, close, verify by
    finger width, carry above `bin_xy` and release.
    Returns placed_color on a verified release, otherwise grasp_failed_at [x, y]."""
    f = robot.now()
    s0 = int(f.step if step is None else step)
    p0 = np.array(xy, float)
    v = np.array(vel if vel is not None else [0.0, 0.0], float)
    yaw_now = float(f.tcp[5])
    if f.tcp[2] < 0.12:
        _move(robot, [f.tcp[0], f.tcp[1], HOVER_Z], yaw_now, 1.0, speed=0.012, settle=3)
    f = robot.now()
    off = np.array(_cam_offset(f, 0.0))

    def pred(s):
        return p0 + v * (s - s0)

    def hover_goal(s):
        p = pred(s) - off
        return [p[0], p[1], HOVER_Z]

    f = _chase(robot, hover_goal, 0.0, 1.0, 0.022, 0.006, 70)
    if not _reachable(pred(f.step + 25)):
        return {"grasp_failed_at": [float(p0[0]), float(p0[1])], "reason": "cube leaving workspace"}
    angle, topz = 0.0, 0.04
    found = 0
    others = np.zeros((0, 2))
    seen = []
    for attempt in range(4):
        f = _chase(robot, hover_goal, 0.0, 1.0, 0.012, 0.004, 12, min_steps=2)
        c = _wrist_find(f, color, pred(f.step))
        if c is None:
            break
        seen.append((int(f.step), np.array(c["xy"], float)))
        p0, s0 = np.array(c["xy"], float), int(f.step)
        topz = c["z"]
        angle = _rect_angle(c["pts"])
        others = _all_colored_points(f.wrist_rgb, f.wrist_depth, f.wrist_K, f.wrist_extrinsic)
        found += 1
        if len(seen) >= 2:
            (sa, pa), (sb, pb) = seen[0], seen[-1]
            if sb - sa >= 6:
                vw = (pb - pa) / float(sb - sa)
                if float(np.hypot(v[0], v[1])) < 0.0003 and float(np.hypot(vw[0], vw[1])) > 0.0008:
                    v = vw
            dist = float(np.hypot(*(pred(f.step) - off - np.array(f.tcp[:2]))))
            if dist < 0.012:
                break
    if not found:
        return {"grasp_failed_at": [float(p0[0]), float(p0[1])], "reason": "cube not seen by wrist camera"}
    obst = [others]
    moving = float(np.hypot(v[0], v[1])) > 0.0003
    for c0, half in ((bin_xy, 0.055), (button_xy, 0.038)):
        if c0 is not None and not moving:
            sl = np.linspace(-half, half, 12)
            ring = [[c0[0] + a, c0[1] + b] for a in sl for b in (-half, half)] + \
                   [[c0[0] + b, c0[1] + a] for a in sl for b in (-half, half)]
            obst.append(np.array(ring))
    others = np.concatenate(obst, 0)
    yaw, conflicts = _choose_yaw(list(p0), angle, others, yaw_now)
    gz = max(0.015, min(0.07, topz - CUBE_HALF - 0.001))

    def grasp_goal(z):
        def g(s):
            p = pred(s)
            return [p[0] + TCP_OFFSET_X, p[1], z]
        return g

    if not _reachable(pred(robot.now().step + 20)):
        return {"grasp_failed_at": [float(p0[0]), float(p0[1])], "reason": "cube leaving workspace"}
    _chase(robot, grasp_goal(HOVER_Z), yaw, 1.0, 0.014, 0.005, 25)
    _chase(robot, grasp_goal(gz + 0.04), yaw, 1.0, 0.016, 0.006, 20)
    f = _chase(robot, grasp_goal(gz), yaw, 1.0, 0.008, 0.003, 14, min_steps=4)
    track_err = [float(f.tcp[0] - grasp_goal(gz)(f.step)[0]), float(f.tcp[1] - grasp_goal(gz)(f.step)[1]),
                 float(f.tcp[2] - gz)]
    f = _chase(robot, grasp_goal(gz), yaw, -1.0, 0.008, 0.0, 6, min_steps=6)
    f = _chase(robot, grasp_goal(gz + 0.05), yaw, -1.0, 0.012, 0.006, 8)
    f = _move(robot, [f.tcp[0], f.tcp[1], HOVER_Z], yaw, -1.0, speed=0.014, settle=3)
    width = float(np.mean(f.fingers))
    if width < 0.008:
        _gripper(robot, 1.0, 5)
        return {"grasp_failed_at": [float(p0[0]), float(p0[1])], "reason": "empty gripper",
                "finger": width, "conflicts": conflicts, "track_err": track_err, "gz": gz,
                "wrist_fixes": found}
    target = [bin_xy[0] + TCP_OFFSET_X, bin_xy[1], BIN_Z]
    f = _move(robot, target, yaw, -1.0, speed=0.022, tol=0.006, settle=10)
    width = float(np.mean(f.fingers))
    if width < 0.008:
        _gripper(robot, 1.0, 5)
        return {"grasp_failed_at": [float(p0[0]), float(p0[1])], "reason": "cube dropped in transit"}
    f = _gripper(robot, 1.0, 8)
    return {"placed_color": color, "grasp_xy": [float(p0[0]), float(p0[1])], "yaw": float(yaw),
            "finger_before_release": width, "track_err": track_err, "gz": gz, "wrist_fixes": found,
            "vel": [float(v[0]), float(v[1])]}


def act_press_button(robot, button_xy):
    """Close the gripper above the button, push its cap down to z~0.02 and come back up."""
    f = robot.now()
    bx, by = button_xy[0] + BUTTON_OFFSET_X, button_xy[1]
    if f.tcp[2] < 0.12:
        _move(robot, [f.tcp[0], f.tcp[1], 0.15], float(f.tcp[5]), 1.0, speed=0.012, settle=3)
    _move(robot, [bx, by, 0.15], 0.0, -1.0, speed=0.016, tol=0.005, settle=10)
    _gripper(robot, -1.0, 4)
    _move(robot, [bx, by, 0.06], 0.0, -1.0, speed=0.012, settle=2)
    _move(robot, [bx, by, 0.022], 0.0, -1.0, speed=0.005, tol=0.003, settle=10)
    _gripper(robot, -1.0, 6)
    _move(robot, [bx, by, 0.15], 0.0, -1.0, speed=0.012, settle=3)
    return {"pressed": True}

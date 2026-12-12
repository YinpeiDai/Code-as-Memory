"""BinFill policy: parse the goal's colour counts, put exactly that many cubes of each
colour into the bin (front RGB-D for coarse localisation, wrist RGB-D for the final
centre/yaw), count placements in memory, then press the button."""

COLORS = ("red", "green", "blue", "yellow", "orange", "cyan", "magenta")
ALIASES = {"purple": "magenta", "pink": "magenta", "violet": "magenta"}
NUMBERS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
           "a": 1, "an": 1, "1": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6}
# measured TCP sits ~5 mm in -x of the perceived object centre in every expert grasp
TCP_OFFSET_X = -0.005
BUTTON_OFFSET_X = -0.008
HOVER_Z = 0.15
BIN_Z = 0.20
CUBE_HALF = 0.02
HOME = (-0.06, 0.0, 0.40)
ROLL = math.pi


def _parse_goal(goal):
    text = str(goal).lower().replace(",", " ").replace(".", " ")
    words = [ALIASES.get(w, w) for w in text.split()]
    want = []
    for i, w in enumerate(words):
        base = w[:-1] if w.endswith("s") else w
        if base == "cube" and i >= 2 and words[i - 1] in COLORS and words[i - 2] in NUMBERS:
            want.extend([words[i - 1]] * NUMBERS[words[i - 2]])
    return want


def _color_masks(rgb):
    """Boolean masks of the saturated cube colours (ratio tests, so lighting level does not matter)."""
    im = rgb.astype(float)
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    return {"red": (r > 50) & (g < 0.35 * r) & (b < 0.35 * r),
            "green": (g > 50) & (g > 1.5 * r) & (g > 1.5 * b),
            "blue": (b > 50) & (b > 1.5 * r) & (b > 1.3 * g),
            "yellow": (r > 50) & (g > 0.88 * r) & (g < 1.15 * r) & (b < 0.25 * r),
            "orange": (r > 50) & (g > 0.55 * r) & (g < 0.85 * r) & (b < 0.2 * r),
            "cyan": (g > 50) & (b > 0.8 * g) & (b < 1.25 * g) & (r < 0.3 * g),
            "magenta": (r > 50) & (b > 0.8 * r) & (b < 1.25 * r) & (g < 0.3 * r)}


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
    """Bin centre (dark interior) and button centre (white plate) from the front camera."""
    P = _world_points(frame.front_K, frame.front_extrinsic, frame.front_depth)
    im = frame.front_rgb.astype(float)
    mx, mn = im.max(2), im.min(2)
    z = P[..., 2]
    zf = np.nan_to_num(z, nan=9.0)
    dark = (mx < 40) & (zf > 0.0) & (zf < 0.045)
    bin_xy = None
    comps = _components(dark, 30)
    bin_z = None
    if comps:
        big = max(comps, key=lambda m: int(m.sum()))
        pts = P[big]
        bin_xy = [float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1]))]
        # the near wall hides part of the dark floor; centre on the rim's bounding box instead
        dd = np.hypot(np.nan_to_num(P[..., 0], nan=9.0) - bin_xy[0], np.nan_to_num(P[..., 1], nan=9.0) - bin_xy[1])
        near = P[(dd < 0.08) & (zf > 0.003) & (zf < 0.12)]
        if len(near) > 30:
            zt = float(np.max(near[:, 2]))
            rim = near[near[:, 2] > zt - 0.006]
            if len(rim) > 20:
                lo, hi = rim[:, :2].min(0), rim[:, :2].max(0)
                if float(np.max(hi - lo)) < 0.16:
                    bin_xy = [float((lo[0] + hi[0]) / 2), float((lo[1] + hi[1]) / 2)]
                    bin_z = zt
    button_xy = None
    xs = np.nan_to_num(P[..., 0], nan=-9.0)
    # Plus: lighting varies, so the button plate is found by low saturation + height, not brightness
    grey = (mx - mn < 14) & (mx > 25) & (zf > 0.003) & (zf < 0.05) & (xs > -0.4)
    if bin_xy is not None:
        dist = np.hypot(np.nan_to_num(P[..., 0], nan=9.0) - bin_xy[0], np.nan_to_num(P[..., 1], nan=9.0) - bin_xy[1])
        grey = grey & (dist > 0.075)
    comps = [m for m in _components(grey, 15) if _plate_like(P[m])]
    if comps:
        big = max(comps, key=lambda m: int(m.sum()))
        pts = P[big]
        cap = pts[pts[:, 2] > 0.02]
        if len(cap) >= 8:
            button_xy = [float(np.mean(cap[:, 0])), float(np.mean(cap[:, 1]))]
        else:
            lo, hi = pts[:, :2].min(0), pts[:, :2].max(0)
            button_xy = [float((lo[0] + hi[0]) / 2), float((lo[1] + hi[1]) / 2)]
    return bin_xy, button_xy, bin_z


def _plate_like(pts):
    """A button base: a compact (<0.11 m) grey blob standing a few cm off the table."""
    ext = pts[:, :2].max(0) - pts[:, :2].min(0)
    return bool(ext.max() < 0.11 and ext.max() > 0.02 and pts[:, 2].max() > 0.01)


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
    P = _world_points(K, E, depth)
    zf = np.nan_to_num(P[..., 2], nan=9.0)
    m = _color_masks(rgb)
    anyc = np.zeros(zf.shape, bool)
    for c in COLORS:
        anyc = anyc | m[c]
    anyc = anyc & (zf > 0.004) & (zf < 0.12)
    return P[anyc][:, :2]


def _choose_target(cubes, others_xy, bin_xy, avoid):
    best = None
    for cb in cubes:
        xy = np.array(cb["xy"])
        if bin_xy is not None and np.hypot(*(xy - np.array(bin_xy))) < 0.075:
            continue
        if xy[0] < -0.33 or xy[0] > 0.2 or abs(xy[1]) > 0.3:
            continue
        if any(np.hypot(*(xy - np.array(a))) < 0.02 for a in (avoid or [])):
            continue
        if len(others_xy):
            d = np.hypot(others_xy[:, 0] - xy[0], others_xy[:, 1] - xy[1])
            d = d[d > 0.035]
            clear = float(d.min()) if len(d) else 1.0
        else:
            clear = 1.0
        score = min(clear, 0.1) + 0.0001 * cb["n"]
        if best is None or score > best[0]:
            best = (score, cb)
    return None if best is None else best[1]


def _match_velocity(fa, fb, colors, vguess=None):
    """Median per-step xy displacement of cube tops matched between two front frames
    (nearest same-colour match, around the displacement predicted by vguess when given)."""
    dt = int(fb.step) - int(fa.step)
    if dt < 2:
        return None, 0
    a = _detect_cubes(fa.front_rgb, fa.front_depth, fa.front_K, fa.front_extrinsic, colors)
    b = _detect_cubes(fb.front_rgb, fb.front_depth, fb.front_K, fb.front_extrinsic, colors)
    a = [c for c in a if c["n"] >= 25]
    b = [c for c in b if c["n"] >= 25]
    shift = np.zeros(2) if vguess is None else np.array(vguess, float) * dt
    tol = 0.02 if vguess is not None else 0.006 * dt + 0.008
    vs = []
    for ca in a:
        best = None
        for cb in b:
            if cb["color"] != ca["color"]:
                continue
            d = np.array(cb["xy"]) - np.array(ca["xy"])
            n = float(np.hypot(d[0] - shift[0], d[1] - shift[1]))
            if n < tol and (best is None or n < best[0]):
                best = (n, d)
        if best is not None:
            vs.append(best[1] / dt)
    if len(vs) < 1:
        return None, 0
    return [float(np.median([v[0] for v in vs])), float(np.median([v[1] for v in vs]))], len(vs)


def _estimate_velocity(frames, colors):
    """Cube velocity [m/step] from the frames since the last action: a 3-step baseline seeds a
    longer (up to 15-step) baseline for precision."""
    f = frames[-1]
    if len(frames) < 4:
        return None, 0
    v, n = _match_velocity(frames[len(frames) - 4], f, colors)
    if v is None:
        return None, 0
    j = max(0, len(frames) - 1 - 15)
    if len(frames) - 1 - j >= 6:
        v2, n2 = _match_velocity(frames[j], f, colors, v)
        if v2 is not None and n2 >= max(1, n // 2):
            return v2, n2
    return v, n


def _intercept(tcp, xy, v, age, speed=0.02, overhead=22):
    """Steps until the gripper can be above a cube moving with v (per step), and where."""
    T = 0.0
    p = np.array(xy, float)
    for _ in range(8):
        p = np.array(xy, float) + np.array(v, float) * (age + T)
        d = float(np.hypot(p[0] - tcp[0], p[1] - tcp[1]))
        dz = abs(float(tcp[2]) - 0.13)
        T = max(d, dz) / speed + overhead
    return T, p


def perceive_decide(obs, goal, memory, last):
    """Parse the goal once, locate bin/button once, estimate cube (conveyor) velocity from
    recent front frames, then pick-place each remaining colour (counting only verified
    releases), and finally press the button."""
    f = obs.current
    mem = dict(memory)
    if mem.get("remaining") is None:
        mem["remaining"] = _parse_goal(goal)
        mem["placed"] = []
        mem["failures"] = 0
        mem["avoid"] = []
        mem["status"] = "start"
    if mem.get("bin") is None or mem.get("button") is None:
        b, k, bz = _detect_bin_button(f)
        if mem.get("bin") is None and b is not None:
            mem["bin"] = b
            mem["bin_z"] = bz
        if mem.get("button") is None and k is not None:
            mem["button"] = k
    remaining = list(mem["remaining"])
    last = _last_text(last)
    print("LAST step=%s %s" % (f.step, last[:600]))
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
            mem["avoid"] = (list(mem["avoid"] or []) + [xy + [float(f.step)]])[-3:]
        except (ValueError, IndexError):
            pass
    mem["remaining"] = remaining
    colors_all = list(COLORS)
    # conveyor / motion estimate from frames since the last action
    frames = obs.frames
    if len(frames) >= 4:
        v, n = _estimate_velocity(frames, colors_all)
        if v is not None:
            old = mem.get("belt_v")
            if old is None or n >= 2:
                mem["belt_v"] = v

    def out(tool, args, status):
        mem["status"] = status
        mem["decisions"] = int(mem.get("decisions") or 0) + 1
        m = {k: mem.get(k) for k in ("remaining", "placed", "bin", "bin_z", "button", "belt_v",
                                      "failures", "avoid", "status", "decisions")}
        print("DECISION step=%s %s %s mem=%s" % (f.step, tool, status, m))
        return {"memory": m, "act": {"tool": tool, "args": args}}

    if mem.get("bin") is None or mem.get("button") is None:
        return out("act_view_home", {"wait": 5}, "looking for bin/button")
    if not remaining:
        return out("act_press_button", {"button_xy": mem["button"]}, "pressing button")
    # idle waits get longer as the 40-decision budget is used up
    used = int(mem.get("decisions") or 0)
    wait_short = 12 if used < 16 else (20 if used < 26 else 35)
    wait_long = 20 if used < 16 else 35
    colors = sorted(set(remaining))
    cubes = _detect_cubes(f.front_rgb, f.front_depth, f.front_K, f.front_extrinsic, colors)
    if mem.get("belt_v") is None:
        if cubes:
            return out("act_view_home", {"wait": 4}, "estimating cube motion")
        return out("act_view_home", {"wait": wait_long}, "waiting for target cubes")
    v = mem["belt_v"]
    moving = math.hypot(v[0], v[1]) > 0.0003
    others = _all_colored_points(f.front_rgb, f.front_depth, f.front_K, f.front_extrinsic)
    best = None
    for cb in cubes:
        if cb["n"] < 10:
            continue
        xy = np.array(cb["xy"])
        if np.hypot(*(xy - np.array(mem["bin"]))) < 0.075:
            continue
        T, p = _intercept(f.tcp, cb["xy"], v if moving else [0.0, 0.0], 0.0)
        pg = p + np.array(v) * 20 if moving else p   # where it is when the grasp closes
        if p[0] < -0.33 or p[0] > 0.2 or abs(p[1]) > 0.3 or abs(pg[1]) > 0.24 or pg[0] < -0.33 or pg[0] > 0.2:
            continue
        bad = False
        for a in (mem["avoid"] or []):
            ap = np.array(a[:2]) + (np.array(v) * (float(f.step) - a[2]) if moving and len(a) > 2 else 0.0)
            if np.hypot(*(xy - ap)) < 0.025:
                bad = True
        if bad:
            continue
        if len(others):
            d = np.hypot(others[:, 0] - xy[0], others[:, 1] - xy[1])
            d = d[d > 0.035]
            clear = float(d.min()) if len(d) else 1.0
        else:
            clear = 1.0
        score = (-T * 0.002 if moving else 0.0) + min(clear, 0.1) + 0.0001 * cb["n"]
        if best is None or score > best[0]:
            best = (score, cb)
    if best is None:
        return out("act_view_home", {"wait": wait_short if moving else wait_long}, "no reachable target cube")
    tgt = best[1]
    return out("act_pick_place", {"color": tgt["color"], "xy": tgt["xy"], "top_z": tgt["z"],
                                  "vel": v if moving else [0.0, 0.0], "t0": int(f.step),
                                  "bin_xy": mem["bin"], "bin_z": mem.get("bin_z"),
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


def _choose_yaw(center, angle, others, vel=None):
    """Grasp yaw (cube edge angle mod 90 deg) whose finger sweep has most clearance; on a
    moving belt prefer fingers closing along the motion (tolerant to timing error)."""
    best = None
    sp = 0.0 if vel is None else math.hypot(vel[0], vel[1])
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
        cost = min(conflicts, 30) * 1.0 + 0.01 * abs(yaw)
        if sp > 0.0003:
            align = abs(d[0] * vel[0] + d[1] * vel[1]) / sp
            cost += 0.0 if align > 0.7 else 5.0
        if best is None or cost < best[0]:
            best = (cost, yaw, conflicts)
    return best[1], best[2]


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
    _move(robot, HOME, 0.0, 1.0, speed=0.02, settle=6)
    _gripper(robot, 1.0, int(max(1, min(60, wait))))
    return {"viewed_home": True}


def _locate(frame, cam, color, pred, topz, radius):
    """Centroid [x, y, n] of `color` top-face points within `radius` of pred in one camera."""
    rgb = getattr(frame, cam + "_rgb")
    P = _world_points(getattr(frame, cam + "_K"), getattr(frame, cam + "_extrinsic"), getattr(frame, cam + "_depth"))
    zf = np.nan_to_num(P[..., 2], nan=9.0)
    d = np.hypot(np.nan_to_num(P[..., 0], nan=9.0) - pred[0], np.nan_to_num(P[..., 1], nan=9.0) - pred[1])
    m = _color_masks(rgb)[color] & (zf > topz - 0.008) & (zf < topz + 0.01) & (d < radius)
    pts = P[m]
    if len(pts) == 0:
        return None
    return [float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1])), int(len(pts))]


def _wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def act_pick_place(robot, color, xy, bin_xy, top_z=0.04, vel=None, t0=None, bin_z=None, button_xy=None):
    """Intercept the `color` cube seen at `xy` (front camera, frame step t0) that moves with
    `vel` [m/step] (zero when static): pursue it above, refine centre/yaw with the wrist camera,
    descend while tracking, grasp, verify by finger width, carry above `bin_xy` and release.
    Returns placed_color on a verified release, otherwise grasp_failed_at [x, y]."""
    v = np.array(vel if vel is not None else [0.0, 0.0], float)
    moving = float(np.hypot(v[0], v[1])) > 0.0003
    f = robot.now()
    tref = float(t0 if t0 is not None else f.step)
    pref = np.array(xy, float)
    topz = float(top_z)
    hover_z = max(0.12, topz + 0.08)
    log = {"color": color, "moving": moving}

    def pred(t):
        return pref + v * (t - tref)

    cmd = np.array(f.tcp[:3], float)
    yaw_c = float(f.tcp[5])
    if cmd[2] < 0.10:
        cmd[2] = min(hover_z, cmd[2] + 0.0)
    # ---- phase 1: pursue to above the cube (TCP over the cube centre + offset)
    yaw_t = 0.0
    refined = False
    angle = 0.0
    others = np.zeros((0, 2))
    lead = 2.0 if moving else 0.0
    for it in range(120):
        f = robot.now()
        t = float(f.step)
        p = pred(t + 1 + lead)
        goal = np.array([p[0] + TCP_OFFSET_X, p[1], hover_z])
        meas = np.array(f.tcp[:3], float)
        err = float(np.hypot(meas[0] - goal[0], meas[1] - goal[1]))
        if not refined and err < 0.03 and abs(meas[2] - hover_z) < 0.02:
            cubes = _detect_cubes(f.wrist_rgb, f.wrist_depth, f.wrist_K, f.wrist_extrinsic, [color],
                                  zlo=topz - 0.012, zhi=topz + 0.015, split=True)
            pc = pred(t)
            cand = [c for c in cubes if c["n"] >= 25 and np.hypot(c["xy"][0] - pc[0], c["xy"][1] - pc[1]) < 0.04]
            if not cand:
                return {"grasp_failed_at": [float(pc[0]), float(pc[1])], "reason": "cube not seen by wrist camera",
                        "pred": [float(pc[0]), float(pc[1])], "step": int(t)}
            c = min(cand, key=lambda c: np.hypot(c["xy"][0] - pc[0], c["xy"][1] - pc[1]))
            log["wrist_correction"] = [float(c["xy"][0] - pc[0]), float(c["xy"][1] - pc[1])]
            pref = np.array(c["xy"], float)
            tref = t
            topz = float(c["z"])
            angle = _rect_angle(c["pts"])
            others = _all_colored_points(f.wrist_rgb, f.wrist_depth, f.wrist_K, f.wrist_extrinsic)
            obst = [others]
            for c0, half in ((bin_xy, 0.055), (button_xy, 0.038)):
                if c0 is not None and not moving:
                    s = np.linspace(-half, half, 12)
                    ring = [[c0[0] + a, c0[1] + b] for a in s for b in (-half, half)] + \
                           [[c0[0] + b, c0[1] + a] for a in s for b in (-half, half)]
                    obst.append(np.array(ring))
            others = np.concatenate(obst, 0)
            yaw_t, conflicts = _choose_yaw(list(pref), angle, others, v if moving else None)
            log["yaw"] = float(yaw_t)
            log["conflicts"] = conflicts
            refined = True
            continue
        pc = pred(t)
        down = float(pc[0] * v[0] + pc[1] * v[1]) / max(1e-9, float(np.hypot(v[0], v[1])))
        if moving and (down > 0.27 or pc[0] < -0.35 or pc[0] > 0.22):
            log.update({"grasp_failed_at": [float(pc[0]), float(pc[1])], "reason": "cube left reach window",
                        "step": int(t)})
            return log
        cgap = float(np.hypot(cmd[0] - goal[0], cmd[1] - goal[1]))
        if refined and cgap < 0.004 and err < 0.012 and abs(meas[2] - hover_z) < 0.01 \
                and abs(_wrap(yaw_t - float(f.tcp[5]))) < 0.1:
            break
        dxy = goal - cmd
        step_max = 0.02 + float(np.hypot(v[0], v[1]))
        n = float(np.linalg.norm(dxy))
        if n > step_max:
            dxy = dxy * (step_max / n)
        cmd = cmd + dxy
        dy = _wrap(yaw_t - yaw_c)
        yaw_c = yaw_c + max(-0.1, min(0.1, dy)) if refined else yaw_c + max(-0.1, min(0.1, _wrap(0.0 - yaw_c)))
        _cmd(robot, cmd[0], cmd[1], cmd[2], yaw_c, 1.0)
    if not refined:
        pc = pred(float(robot.now().step))
        return {"grasp_failed_at": [float(pc[0]), float(pc[1])], "reason": "could not reach above cube"}
    # ---- phase 2: descend while tracking, close, lift
    gz = max(0.015, min(0.08, topz - CUBE_HALF - 0.001))
    zc = float(cmd[2])
    closed = 0
    blocked = 0
    for it in range(60):
        f = robot.now()
        t = float(f.step)
        p = pred(t + 1 + lead)
        if zc > gz + 0.0005:
            zc = max(gz, zc - 0.015)
            grip = 1.0
        else:
            if abs(float(f.tcp[2]) - gz) > 0.006 and closed == 0 and it < 40:
                blocked += 1
                if blocked > 8 and float(f.tcp[2]) > gz + 0.012:
                    # fingers resting on something (another cube / cube top): back off, do not push
                    _move(robot, [f.tcp[0], f.tcp[1], max(hover_z, 0.15)], yaw_t, 1.0, speed=0.015, settle=2)
                    pc = pred(float(robot.now().step))
                    log.update({"grasp_failed_at": [float(pc[0]), float(pc[1])], "reason": "descent blocked",
                                "blocked_z": float(f.tcp[2])})
                    return log
                _cmd(robot, p[0] + TCP_OFFSET_X, p[1], zc, yaw_t, 1.0)
                continue
            grip = -1.0
            closed += 1
        cmd = np.array([p[0] + TCP_OFFSET_X, p[1], zc])
        _cmd(robot, cmd[0], cmd[1], cmd[2], yaw_t, grip)
        if closed >= 5:
            break
    log["close_z"] = float(robot.now().tcp[2])
    f = _move(robot, [cmd[0], cmd[1], max(hover_z, 0.15)], yaw_t, -1.0, speed=0.015, settle=2)
    width = float(np.mean(f.fingers))
    log["finger_after_lift"] = width
    if width < 0.008:
        _gripper(robot, 1.0, 4)
        pc = pred(float(robot.now().step))
        log.update({"grasp_failed_at": [float(pc[0]), float(pc[1])], "reason": "empty gripper"})
        return log
    bz = 0.2 if bin_z is None else max(0.15, float(bin_z) + 0.11)
    target = [bin_xy[0] + TCP_OFFSET_X, bin_xy[1], bz]
    f = _move(robot, target, yaw_t, -1.0, speed=0.024, tol=0.008, settle=10)
    width = float(np.mean(f.fingers))
    if width < 0.008:
        _gripper(robot, 1.0, 4)
        log.update({"grasp_failed_at": [float(xy[0]), float(xy[1])], "reason": "cube dropped in transit"})
        return log
    f = _gripper(robot, 1.0, 5)
    log.update({"placed_color": color, "finger_before_release": width})
    return log


def act_press_button(robot, button_xy):
    """Close the gripper above the button, push its cap down to z~0.02 and come back up."""
    f = robot.now()
    bx, by = button_xy[0] + BUTTON_OFFSET_X, button_xy[1]
    if f.tcp[2] < 0.12:
        _move(robot, [f.tcp[0], f.tcp[1], 0.15], float(f.tcp[5]), 1.0, speed=0.012, settle=3)
    _move(robot, [bx, by, 0.15], 0.0, -1.0, speed=0.02, tol=0.005, settle=10)
    _gripper(robot, -1.0, 4)
    _move(robot, [bx, by, 0.06], 0.0, -1.0, speed=0.012, settle=2)
    _move(robot, [bx, by, 0.022], 0.0, -1.0, speed=0.005, tol=0.003, settle=10)
    _gripper(robot, -1.0, 6)
    _move(robot, [bx, by, 0.15], 0.0, -1.0, speed=0.012, settle=3)
    return {"pressed": True}

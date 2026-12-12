"""BinFill (RoboMME-Plus) policy.

Goal: put exactly N cubes of each named colour into the bin, then press the button.
Plus variants seen in the demos: static table with cubes that appear over time (easy), and a
conveyor belt (medium/hard) that carries cubes in +y (~2.5 mm/step) among distractor colours
(yellow, orange, cyan, magenta); cubes vanish at the belt end. Perception uses front RGB-D for
bin/button/cube discovery and velocity, and the wrist RGB-D for closed-loop tracking before the
grasp. Memory counts verified releases per colour.
"""

COLORS = ("red", "green", "blue")
NUMBERS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
           "eight": 8, "nine": 9, "a": 1, "an": 1, "single": 1, "1": 1, "2": 2, "3": 3,
           "4": 4, "5": 5, "6": 6, "7": 7, "8": 8, "9": 9}
# expert grasps/presses sit ~5 mm (cubes, wrist estimate) / ~8 mm (button, front estimate) in -x
TCP_OFFSET_X = -0.004
BUTTON_OFFSET_X = -0.008
ROLL = math.pi
WATCH = (-0.08, 0.0, 0.32)
ROBOT_BASE = (-0.615, 0.0)
LEAD = 2.0  # controller lag (steps) compensated when tracking a moving cube
MAX_WAIT = 700


# ----------------------------------------------------------------------------- parsing
def _parse_goal(goal):
    text = str(goal).lower()
    for ch in ",.;:!?()":
        text = text.replace(ch, " ")
    words = text.split()
    want = []
    for i, w in enumerate(words):
        if w not in ("cube", "cubes", "block", "blocks"):
            continue
        if i >= 1 and words[i - 1] in COLORS:
            n = 1
            if i >= 2 and words[i - 2] in NUMBERS:
                n = NUMBERS[words[i - 2]]
            want.extend([words[i - 1]] * n)
    return want


def _last_text(last):
    if last is None:
        return ""
    if isinstance(last, dict):
        parts = []
        for k, v in last.items():
            parts.append('"%s": %s' % (k, ('"%s"' % v) if isinstance(v, str) else str(v)))
        return "{" + ", ".join(parts) + "}"
    return str(last)


def _num(v, default):
    if v is None:
        return default
    try:
        if isinstance(default, int):
            return int(v)
        return float(v)
    except (TypeError, ValueError):
        return default


# ----------------------------------------------------------------------------- geometry
def _world_points(K, E, depth):
    """HxWx3 world points from optical-axis depth (mm); invalid depth gives NaN."""
    K = np.asarray(K, float)
    E = np.asarray(E, float)
    H, W = depth.shape
    d = np.asarray(depth).astype(float) / 1000.0
    v, u = np.mgrid[0:H, 0:W].astype(float)
    x = (u + 0.5 - K[0, 2]) / K[0, 0] * d
    y = (v + 0.5 - K[1, 2]) / K[1, 1] * d
    pc = np.stack([x, y, d], -1) - E[:, 3]
    P = pc @ E[:, :3]
    P[d <= 0] = np.nan
    return P


def _xyz(P):
    return (np.nan_to_num(P[..., 0], nan=9.0), np.nan_to_num(P[..., 1], nan=9.0),
            np.nan_to_num(P[..., 2], nan=9.0))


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
    if int(mask.sum()) == 0:
        return []
    lab = _label(mask)
    ids, counts = np.unique(lab[lab > 0], return_counts=True)
    return [lab == i for i, c in zip(ids, counts) if c >= minpix]


def _color_masks(rgb):
    im = np.asarray(rgb).astype(float)
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    return {"red": (r > 40) & (g < 0.35 * r) & (b < 0.35 * r),
            "green": (g > 40) & (g > 1.5 * r) & (g > 1.5 * b),
            "blue": (b > 40) & (b > 1.5 * r) & (b > 1.3 * g)}


def _saturated(rgb):
    im = np.asarray(rgb).astype(float)
    mx, mn = im.max(2), im.min(2)
    return (mx - mn > 0.45 * mx + 5) & (mx > 30)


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
    a = best[1]
    if a >= math.pi / 4:
        a -= math.pi / 2
    return a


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
    """Separate touching same-colour blobs by erosion when wider than one cube."""
    pts = P[comp][:, :2]
    if len(pts) < 20 or _extent(pts) < 0.052:
        return [comp]
    m = comp
    for _ in range(12):
        m = _erode(m)
        parts = _components(m, 4)
        if len(parts) >= 2:
            return parts
        if not parts:
            break
    return [comp]


# ----------------------------------------------------------------------------- perception
def _detect_bin_button(rgb, depth, K, E):
    """Bin [x, y, rim_z] from its dark interior + rim bounding box, button [x, y, cap_z] from
    the small low-saturation raised blob (cap) away from the bin. Either may be None."""
    P = _world_points(K, E, depth)
    im = np.asarray(rgb).astype(float)
    mx, mn = im.max(2), im.min(2)
    X, Y, Z = _xyz(P)
    valid = (X > -0.55) & (X < 0.3) & (np.abs(Y) < 0.6)
    tab = valid & (np.abs(Z) < 0.006)
    bright = float(np.median(mx[tab])) if int(tab.sum()) > 50 else 100.0
    dark = valid & (mx < max(20.0, 0.3 * bright)) & (Z > 0.002) & (Z < 0.045)
    bin_info = None
    comps = _components(dark, 20)
    if comps:
        big = max(comps, key=lambda m: int(m.sum()))
        c = P[big][:, :2].mean(0)
        sat = (mx - mn) > 0.45 * mx + 5
        found = False
        for _ in range(3):
            d = np.hypot(X - c[0], Y - c[1])
            near = valid & (d < 0.11) & (Z > 0.015) & (Z < 0.09) & ~sat
            if int(near.sum()) < 20:
                break
            ztop = float(np.percentile(Z[near], 97))
            band = near & (Z > ztop - 0.005)
            pts = P[band][:, :2]
            if len(pts) < 10:
                break
            c = (pts.min(0) + pts.max(0)) / 2
            found = True
        if found:
            bin_info = [float(c[0]), float(c[1]), float(ztop)]
        else:
            bin_info = [float(c[0]), float(c[1]), 0.045]
    button = None
    grey = valid & ((mx - mn) < 0.2 * mx + 10) & (mx > 25) & (Z > 0.022) & (Z < 0.07)
    if bin_info is not None:
        grey = grey & (np.hypot(X - bin_info[0], Y - bin_info[1]) > 0.1)
    best = None
    for comp in _components(grey, 8):
        pts = P[comp]
        if float(np.ptp(pts[:, :2], axis=0).max()) > 0.08:
            continue
        if best is None or len(pts) > best[0]:
            best = (len(pts), pts)
    if best is not None:
        pts = best[1]
        ztop = float(np.percentile(pts[:, 2], 95))
        top = pts[pts[:, 2] > ztop - 0.006][:, :2]
        lo, hi = top.min(0), top.max(0)
        button = [float((lo[0] + hi[0]) / 2), float((lo[1] + hi[1]) / 2), ztop]
    return bin_info, button


def _scan(frame, colors, bin_xy, button_xy):
    """Front-camera cube candidates of the wanted colours plus centroids of all coloured blobs."""
    P = _world_points(frame.front_K, frame.front_extrinsic, frame.front_depth)
    X, Y, Z = _xyz(P)
    body = (Z > 0.025) & (Z < 0.09) & (X > -0.45) & (X < 0.25) & (np.abs(Y) < 0.45)
    masks = _color_masks(frame.front_rgb)
    out = []
    for c in colors:
        comps = _components(masks[c] & body, 6)
        comps = [s for comp in comps for s in _split(comp, P)]
        for comp in comps:
            pts = P[comp]
            ztop = float(np.percentile(pts[:, 2], 90))
            top = pts[pts[:, 2] > ztop - 0.006]
            if len(top) < 3:
                top = pts
            xy = top[:, :2].mean(0)
            if bin_xy is not None and math.hypot(xy[0] - bin_xy[0], xy[1] - bin_xy[1]) < 0.085:
                continue
            if button_xy is not None and math.hypot(xy[0] - button_xy[0], xy[1] - button_xy[1]) < 0.035:
                continue
            if ztop > 0.085:
                continue
            out.append({"color": c, "xy": [float(xy[0]), float(xy[1])], "z": ztop, "n": int(len(pts))})
    others = []
    for comp in _components(_saturated(frame.front_rgb) & body, 6):
        others.append(P[comp][:, :2].mean(0))
    return out, (np.array(others) if others else np.zeros((0, 2)))


def _associate(prev, cur, dt):
    """Per-cube velocity (m/step) by nearest same-colour match between two scans dt steps apart."""
    vs = []
    for c in cur:
        best = None
        for p in prev:
            if p["color"] != c["color"]:
                continue
            d = math.hypot(c["xy"][0] - p["xy"][0], c["xy"][1] - p["xy"][1])
            if d < 0.012 * dt + 0.012 and (best is None or d < best[0]):
                best = (d, p)
        if best is None:
            c["v"] = None
            c["matched"] = False
        else:
            c["matched"] = True
            p = best[1]
            c["v"] = [(c["xy"][0] - p["xy"][0]) / dt, (c["xy"][1] - p["xy"][1]) / dt]
            vs.append(c["v"])
    vm = [0.0, 0.0]
    if vs:
        vm = [float(np.median([v[0] for v in vs])), float(np.median([v[1] for v in vs]))]
    for c in cur:
        if c["v"] is None:
            c["v"] = list(vm)
        elif math.hypot(c["v"][0] - vm[0], c["v"][1] - vm[1]) < 0.0008:
            c["v"] = list(vm)
        if math.hypot(c["v"][0], c["v"][1]) < 0.0004:
            c["v"] = [0.0, 0.0]
    return vm


def _reachable(xy):
    if xy[0] < -0.32 or xy[0] > 0.13 or abs(xy[1]) > 0.26:
        return False
    return math.hypot(xy[0] - ROBOT_BASE[0], xy[1] - ROBOT_BASE[1]) < 0.76


def _plan(cube, tcp_xy, speed=0.013):
    """Steps until the TCP can hover over the (moving) cube, and the cube position then."""
    x0, y0 = cube["xy"]
    vx, vy = cube["v"]
    T = 0.0
    for _ in range(6):
        cx, cy = x0 + vx * T, y0 + vy * T
        T = math.hypot(cx - tcp_xy[0], cy - tcp_xy[1]) / speed + 6.0
    return T, [x0 + vx * T, y0 + vy * T]


def _choose_target(cands, others, tcp_xy, avoid):
    best = None
    for cb in cands:
        if not cb.get("matched", False):
            continue
        moving = math.hypot(cb["v"][0], cb["v"][1]) > 0.0004
        if not moving and any(math.hypot(cb["xy"][0] - a[0], cb["xy"][1] - a[1]) < 0.02
                              for a in (avoid or [])):
            continue
        T, hov = _plan(cb, tcp_xy)
        tg = T + 26.0
        end = [cb["xy"][0] + cb["v"][0] * tg, cb["xy"][1] + cb["v"][1] * tg]
        if not (_reachable(hov) and _reachable(end)):
            continue
        clear = 1.0
        if len(others):
            d = np.hypot(others[:, 0] - cb["xy"][0], others[:, 1] - cb["xy"][1])
            d = d[d > 0.03]
            if len(d):
                clear = float(d.min())
        score = 0.01 * tg - 10.0 * min(clear, 0.07) - 0.0005 * cb["n"]
        if best is None or score < best[0]:
            best = (score, cb, T)
    return None if best is None else (best[1], best[2])


def _wrist_cube(frame, color, pred, radius=0.04):
    """Wrist-camera top face of a `color` cube near pred: (xy, top_z, top points, others) or None."""
    P = _world_points(frame.wrist_K, frame.wrist_extrinsic, frame.wrist_depth)
    X, Y, Z = _xyz(P)
    d = np.hypot(X - pred[0], Y - pred[1])
    body = (Z > 0.02) & (Z < 0.09)
    m = _color_masks(frame.wrist_rgb)[color] & body & (d < radius)
    if int(m.sum()) < 30:
        return None
    zs = Z[m]
    ztop = float(np.percentile(zs, 90))
    top = m & (Z > ztop - 0.005)
    pts = P[top][:, :2]
    if len(pts) < 20:
        return None
    xy = pts.mean(0)
    oth = _saturated(frame.wrist_rgb) & body & (np.hypot(X - xy[0], Y - xy[1]) > 0.03)
    others = P[oth][:, :2]
    if len(others) > 3000:
        others = others[:: int(len(others) // 3000 + 1)]
    return [float(xy[0]), float(xy[1])], ztop, pts, others, int(len(pts))


def _choose_yaw(center, angle, others, cur_yaw):
    """Grasp yaw (cube edge angle mod 90 deg) whose finger sweep has most clearance."""
    best = None
    for k in (-1, 0, 1, 2):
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
        dy = abs(math.atan2(math.sin(yaw - cur_yaw), math.cos(yaw - cur_yaw)))
        cost = conflicts * 1.0 + 0.3 * dy
        if best is None or cost < best[0]:
            best = (cost, yaw, conflicts)
    return best[1], best[2]


# ----------------------------------------------------------------------------- decision
def perceive_decide(obs, goal, memory, last):
    """Parse the goal once, locate bin/button once, then pick-place each remaining cube colour
    (counting only verified releases), and finally press the button."""
    f = obs.current
    mem = dict(memory or {})
    if mem.get("remaining") is None:
        mem["remaining"] = _parse_goal(goal)
        mem["placed"] = []
    if mem.get("placed") is None:
        mem["placed"] = []
    mem["failures"] = _num(mem.get("failures"), 0)
    mem["presses"] = _num(mem.get("presses"), 0)
    mem["looks"] = _num(mem.get("looks"), 0)
    if mem.get("avoid") is None:
        mem["avoid"] = []
    if mem.get("bin") is None or mem.get("button") is None:
        b, k = _detect_bin_button(f.front_rgb, f.front_depth, f.front_K, f.front_extrinsic)
        if b is None or k is None:
            b2, k2 = _detect_bin_button(f.wrist_rgb, f.wrist_depth, f.wrist_K, f.wrist_extrinsic)
            b = b if b is not None else b2
            k = k if k is not None else k2
        if mem.get("bin") is None and b is not None:
            mem["bin"] = b
        if mem.get("button") is None and k is not None:
            mem["button"] = k
    remaining = list(mem["remaining"])
    text = _last_text(last)
    if "placed_color" in text:
        for c in COLORS:
            if ('"placed_color": "%s"' % c) in text and c in remaining:
                remaining.remove(c)
                mem["placed"] = list(mem["placed"]) + [c]
                mem["avoid"] = []
                break
    elif "grasp_failed_at" in text:
        mem["failures"] = mem["failures"] + 1
        try:
            i = text.index("[", text.index("grasp_failed_at"))
            j = text.index("]", i)
            xy = [float(v) for v in text[i + 1:j].split(",")[:2]]
            mem["avoid"] = (list(mem["avoid"]) + [xy])[-3:]
        except (ValueError, IndexError):
            pass
    elif text.startswith("error") or text.startswith("the tool failed"):
        mem["failures"] = mem["failures"] + 1
    if '"pressed": true' in text.lower():
        mem["presses"] = mem["presses"] + 1
    mem["remaining"] = remaining

    def out(tool, args, status):
        return {"memory": {"remaining": mem["remaining"], "placed": mem["placed"],
                           "bin": mem.get("bin"), "button": mem.get("button"),
                           "failures": mem["failures"], "avoid": mem["avoid"],
                           "presses": mem["presses"], "looks": mem["looks"], "status": status},
                "act": {"tool": tool, "args": args}}

    if mem.get("bin") is None or (mem.get("button") is None and mem["looks"] < 3):
        mem["looks"] = mem["looks"] + 1
        return out("act_view_home", {"wait": 5}, "looking for bin/button")
    if not remaining:
        btn = mem.get("button")
        if btn is None:
            btn = [-0.25, 0.0, 0.03]
        return out("act_press_button", {"button_xy": [btn[0], btn[1]], "attempt": mem["presses"]},
                   "pressing button")
    colors = sorted(set(remaining))
    bin_ = mem["bin"]
    btn = mem.get("button")
    return out("act_pick_place", {"colors": colors, "bin_xy": [bin_[0], bin_[1]],
                                  "bin_top": float(bin_[2]) if len(bin_) > 2 else 0.045,
                                  "button_xy": None if btn is None else [btn[0], btn[1]],
                                  "avoid": mem["avoid"]},
               "picking one of %s" % ",".join(colors))


# ----------------------------------------------------------------------------- control
def _cmd(robot, st, x, y, z, yaw, grip):
    z = max(0.008, float(z))
    robot.step(float(x), float(y), z, ROLL, 0.0, float(yaw), float(grip))
    st["k"] = st["k"] + 1
    st["cmd"] = [float(x), float(y), z, float(yaw)]
    return robot.now()


def _wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def _toward(f, target, yaw, lead_lim, yaw_lim=0.1):
    p = np.array(f.tcp[:3], float)
    d = np.array(target, float) - p
    n = float(np.linalg.norm(d))
    if n > lead_lim:
        d = d * (lead_lim / n)
    y0 = float(f.tcp[5])
    dy = _wrap(yaw - y0)
    dy = max(-yaw_lim, min(yaw_lim, dy))
    q = p + d
    return q, y0 + dy


def _move(robot, st, target, yaw, grip, lim=0.035, tol=0.006, max_steps=120):
    """Carrot move of the measured TCP to target (absolute world), fixed gripper command."""
    f = robot.now()
    for _ in range(max_steps):
        err = float(np.linalg.norm(np.array(f.tcp[:3]) - np.array(target)))
        if err < tol and abs(_wrap(yaw - float(f.tcp[5]))) < 0.05:
            break
        q, yw = _toward(f, target, yaw, lim)
        f = _cmd(robot, st, q[0], q[1], q[2], yw, grip)
    return f


def _hold(robot, st, grip, n):
    f = robot.now()
    p = list(f.tcp)
    for _ in range(n):
        f = _cmd(robot, st, p[0], p[1], p[2], p[5], grip)
    return f


def act_view_home(robot, wait=5):
    """Move the arm high (clear front view) with the gripper open and wait `wait` steps."""
    st = {"k": 0}
    f = robot.now()
    if f.tcp[2] < 0.12:
        _move(robot, st, [f.tcp[0], f.tcp[1], 0.16], float(f.tcp[5]), 1.0, tol=0.02, max_steps=30)
    _move(robot, st, list(WATCH), 0.0, 1.0, tol=0.01, max_steps=80)
    _hold(robot, st, 1.0, int(max(1, min(60, _num(wait, 5)))))
    return {"viewed_home": True, "steps": st["k"]}


def _find_target(robot, st, colors, bin_xy, button_xy, avoid, max_wait):
    """Scan the front camera (holding still) until a reachable wanted cube with a velocity
    estimate exists. Returns (cube, others) or (None, info)."""
    moved_watch = False
    waited = 0
    prev = None
    prev_k = 0
    while True:
        f = robot.now()
        cands, others = _scan(f, colors, bin_xy, button_xy)
        k = st["k"]
        if prev is not None and k > prev_k:
            _associate(prev, cands, float(k - prev_k))
            sel = _choose_target(cands, others, [f.tcp[0], f.tcp[1]], avoid)
            if sel is not None:
                cube, _T = sel
                cube["k"] = k
                return cube, others
        prev, prev_k = cands, k
        if not moved_watch and waited >= 4:
            if f.tcp[2] < 0.12:
                _move(robot, st, [f.tcp[0], f.tcp[1], 0.16], float(f.tcp[5]), 1.0, tol=0.02, max_steps=30)
            _move(robot, st, list(WATCH), 0.0, 1.0, tol=0.015, max_steps=80)
            moved_watch = True
            prev = None
            continue
        if waited >= max_wait:
            return None, {"waited": waited, "seen": [c["color"] for c in cands]}
        _hold(robot, st, 1.0, 4)
        waited += 4


def act_pick_place(robot, colors, bin_xy, bin_top=0.045, button_xy=None, avoid=None, max_wait=MAX_WAIT):
    """Wait (up to max_wait steps) for a reachable cube of one of `colors`, intercept it (static
    or on the conveyor) using front-camera velocity and wrist-camera tracking, grasp, verify by
    finger width, carry above `bin_xy` and release. Returns placed_color on a verified release,
    grasp_failed_at [x, y] on failure, or no_target when nothing reachable appeared."""
    st = {"k": 0}
    colors = [c for c in (colors or []) if c in COLORS]
    if not colors:
        return {"no_target": True, "reason": "no colours"}
    f = robot.now()
    if f.tcp[2] < 0.10:
        _move(robot, st, [f.tcp[0], f.tcp[1], 0.16], float(f.tcp[5]), 1.0, tol=0.02, max_steps=30)
    elif float(np.mean(f.fingers)) < 0.035:
        _hold(robot, st, 1.0, 4)
    cube, others = _find_target(robot, st, colors, bin_xy, button_xy, avoid,
                                int(max(8, min(1000, _num(max_wait, MAX_WAIT)))))
    if cube is None:
        out = {"no_target": True, "steps": st["k"]}
        out.update(others)
        return out
    color = cube["color"]
    c0 = list(cube["xy"])
    v = list(cube["v"])
    k0 = cube["k"]
    ztop = float(cube["z"])
    hover_z = max(0.11, ztop + 0.075)

    def pred(k):
        return [c0[0] + v[0] * (k - k0), c0[1] + v[1] * (k - k0)]

    # 1) approach: hover over the predicted cube position
    f = robot.now()
    yaw = float(f.tcp[5])
    if abs(yaw) > math.radians(100):
        yaw = 0.0
    for _ in range(140):
        c = pred(st["k"] + LEAD)
        tgt = [c[0] + TCP_OFFSET_X, c[1], hover_z]
        cn = pred(st["k"])
        dxy = math.hypot(f.tcp[0] - cn[0] - TCP_OFFSET_X, f.tcp[1] - cn[1])
        if dxy < 0.015 and abs(f.tcp[2] - hover_z) < 0.02:
            break
        q, yw = _toward(f, tgt, yaw, 0.035)
        f = _cmd(robot, st, q[0], q[1], q[2], yw, 1.0)
    # 2) hover-track with the wrist camera: refine position, velocity and grasp yaw
    obs_k, obs_xy = [], []
    yaw_set = None
    misses = 0
    topz = ztop
    conflicts = 0
    for i in range(30):
        c = pred(st["k"])
        w = _wrist_cube(f, color, c, 0.045 if obs_k else 0.06)
        if w is None:
            misses += 1
            if misses >= 8 and not obs_k:
                return {"grasp_failed_at": [float(c[0]), float(c[1])], "reason": "cube not seen by wrist camera",
                        "color": color, "steps": st["k"]}
        else:
            xy, zt, pts, oth, n = w
            obs_k.append(st["k"])
            obs_xy.append(xy)
            topz = zt
            if yaw_set is None and (n >= 120 or (i >= 10 and n >= 40)):
                ang = _rect_angle(pts)
                yaw_set, conflicts = _choose_yaw(xy, ang, oth, float(f.tcp[5]))
            ks = np.array(obs_k, float)
            xs = np.array(obs_xy, float)
            if len(ks) >= 4 and ks[-1] - ks[0] >= 4:
                kc = ks - ks.mean()
                den = float((kc * kc).sum())
                vx = float((kc * (xs[:, 0] - xs[:, 0].mean())).sum() / den)
                vy = float((kc * (xs[:, 1] - xs[:, 1].mean())).sum() / den)
                if math.hypot(vx, vy) < 0.0005:
                    vx, vy = 0.0, 0.0
                v = [vx, vy]
                c0 = [float(xs[:, 0].mean() + vx * (st["k"] - ks.mean())),
                      float(xs[:, 1].mean() + vy * (st["k"] - ks.mean()))]
            else:
                c0 = [xy[0], xy[1]]
            k0 = st["k"]
        ready = (len(obs_k) >= 6 and yaw_set is not None
                 and abs(_wrap(yaw_set - float(f.tcp[5]))) < 0.06)
        if ready:
            break
        if yaw_set is not None:
            yaw = yaw_set
        c = pred(st["k"] + LEAD)
        q, yw = _toward(f, [c[0] + TCP_OFFSET_X, c[1], hover_z], yaw, 0.03, 0.12)
        f = _cmd(robot, st, q[0], q[1], q[2], yw, 1.0)
    if not obs_k:
        c = pred(st["k"])
        return {"grasp_failed_at": [float(c[0]), float(c[1])], "reason": "cube not tracked",
                "color": color, "steps": st["k"]}
    if yaw_set is not None:
        yaw = yaw_set
    # 3) descend while tracking
    gz = max(0.012, min(0.07, topz - 0.02))
    z0 = float(f.tcp[2])
    nd = int(max(4, math.ceil((z0 - gz) / 0.013)))
    for i in range(1, nd + 5):
        zc = max(gz, z0 - (z0 - gz) * i / nd)
        c = pred(st["k"] + LEAD)
        f = _cmd(robot, st, c[0] + TCP_OFFSET_X, c[1], zc, yaw, 1.0)
        if i >= nd and f.tcp[2] < gz + 0.007:
            break
    # 4) close while tracking
    for i in range(7):
        c = pred(st["k"] + LEAD)
        f = _cmd(robot, st, c[0] + TCP_OFFSET_X, c[1], gz, yaw, -1.0)
    cg = pred(st["k"])
    # 5) lift
    for i in range(3):
        c = pred(st["k"] + LEAD)
        f = _cmd(robot, st, c[0] + TCP_OFFSET_X, c[1], gz + 0.02 * (i + 1), yaw, -1.0)
    carry_z = max(0.17, float(bin_top) + 0.135)
    f = _move(robot, st, [f.tcp[0], f.tcp[1], carry_z - 0.02], yaw, -1.0, lim=0.03, tol=0.02, max_steps=25)
    width = float(np.mean(f.fingers))
    if width < 0.006 or width > 0.033:
        _hold(robot, st, 1.0, 4)
        return {"grasp_failed_at": [float(cg[0]), float(cg[1])], "reason": "empty gripper",
                "finger": width, "color": color, "v": v, "steps": st["k"]}
    # 6) carry to the bin and release
    target = [bin_xy[0] + TCP_OFFSET_X, bin_xy[1], carry_z]
    f = _move(robot, st, target, yaw, -1.0, lim=0.035, tol=0.008, max_steps=120)
    f = _move(robot, st, target, yaw, -1.0, lim=0.01, tol=0.004, max_steps=8)
    width = float(np.mean(f.fingers))
    if width < 0.006 or width > 0.033:
        _hold(robot, st, 1.0, 4)
        return {"grasp_failed_at": [float(cg[0]), float(cg[1])], "reason": "cube dropped in transit",
                "color": color, "steps": st["k"]}
    off_bin = math.hypot(f.tcp[0] - target[0], f.tcp[1] - target[1])
    f = _hold(robot, st, 1.0, 8)
    return {"placed_color": color, "finger_before_release": width, "release_error": off_bin,
            "v": v, "yaw": yaw, "conflicts": conflicts, "steps": st["k"]}


def _wrist_button(frame, guess):
    P = _world_points(frame.wrist_K, frame.wrist_extrinsic, frame.wrist_depth)
    X, Y, Z = _xyz(P)
    im = np.asarray(frame.wrist_rgb).astype(float)
    mx, mn = im.max(2), im.min(2)
    m = ((mx - mn) < 0.2 * mx + 10) & (mx > 25) & (Z > 0.024) & (Z < 0.07) & \
        (np.hypot(X - guess[0], Y - guess[1]) < 0.045)
    if int(m.sum()) < 20:
        return None
    zt = float(np.percentile(Z[m], 95))
    pts = P[m & (Z > zt - 0.005)][:, :2]
    if len(pts) < 10:
        return None
    lo, hi = pts.min(0), pts.max(0)
    return [float((lo[0] + hi[0]) / 2), float((lo[1] + hi[1]) / 2)]


def act_press_button(robot, button_xy, attempt=0):
    """Close the gripper above the button (front-camera estimate `button_xy`, wrist-refined on
    repeated attempts), push the cap down slowly and come back up."""
    st = {"k": 0}
    f = robot.now()
    attempt = _num(attempt, 0)
    bx, by = float(button_xy[0]) + BUTTON_OFFSET_X, float(button_xy[1])
    if f.tcp[2] < 0.12:
        _move(robot, st, [f.tcp[0], f.tcp[1], 0.15], float(f.tcp[5]), 1.0, tol=0.02, max_steps=30)
    f = _move(robot, st, [bx, by, 0.14], 0.0, -1.0, lim=0.035, tol=0.006, max_steps=120)
    refined = None
    if attempt >= 1:
        refined = _wrist_button(f, [button_xy[0], button_xy[1]])
        if refined is not None:
            bx, by = refined[0] + 0.5 * BUTTON_OFFSET_X, refined[1]
            f = _move(robot, st, [bx, by, 0.14], 0.0, -1.0, lim=0.02, tol=0.004, max_steps=30)
    _hold(robot, st, -1.0, 3)
    _move(robot, st, [bx, by, 0.07], 0.0, -1.0, lim=0.03, tol=0.006, max_steps=30)
    low = 0.02 if attempt < 1 else (0.012 if attempt < 3 else 0.006)
    z = 0.07
    while z > low:
        z = max(low, z - 0.006)
        f = _cmd(robot, st, bx, by, z, 0.0, -1.0)
    _hold(robot, st, -1.0, 6)
    zmin = float(robot.now().tcp[2])
    _move(robot, st, [bx, by, 0.15], 0.0, -1.0, lim=0.03, tol=0.01, max_steps=30)
    return {"pressed": True, "at": [bx, by], "min_z": zmin, "refined": refined, "steps": st["k"]}

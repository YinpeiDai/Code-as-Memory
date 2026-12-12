"""ButtonUnmask (RoboMME-Plus) policy.

Scene (from the 3 assigned demos): cubes of several colours appear on the table in
timed waves (about 33 control steps visible each), and every wave is then covered by
white containers.  Afterwards the robot must press the button and lift the
containers hiding the goal-coloured cubes in goal order.  Clauses like "all
containers hiding green cubes" mean every cube of that colour (possibly from
different waves).  A large grey occluder may hide part of the table from the front
camera, so both cameras are used.

Strategy: (1) hold the start pose and watch the waves with front + wrist RGB-D until
no cube has been visible for a while; perceive_decide clusters coloured cube tops
(world XY from depth) from all frames into memory; (2) press the button (push until
the TCP stalls); (3) for each planned target, measure the container top that covers
the remembered cube, grasp it with the measured yaw, lift, and put it back unless
it is the final pick.
"""

COLORS = ("red", "orange", "yellow", "green", "cyan", "blue", "purple", "pink")
HUES = {"red": (345.0, 15.0), "orange": (18.0, 45.0), "yellow": (48.0, 70.0),
        "green": (90.0, 150.0), "cyan": (165.0, 200.0), "blue": (215.0, 255.0),
        "purple": (260.0, 300.0), "pink": (305.0, 340.0)}
ALIASES = {"violet": "purple", "magenta": "pink", "teal": "cyan"}
CUBE_ZLO = 0.026            # cube top faces measured at z~0.034
CUBE_ZHI = 0.045
SAT_MIN = 0.55
VAL_MIN = 0.25
TOP_ZLO = 0.067             # container top face measured at z~0.070-0.077 (shoulder ~0.05)
TOP_ZHI = 0.085
CAP_ZLO = 0.028             # button cap top measured at z~0.033
CAP_ZHI = 0.040
PLATE_ZLO = 0.010           # button base plate top measured at z~0.015
PLATE_ZHI = 0.0185
# Expert TCP minus measured centre (all 11 grasps / 3 presses in the demos):
WRIST_GRASP_DX = -0.006     # grasp TCP x = wrist-measured container top centre x - 6 mm
FRONT_GRASP_DX = -0.0093    # same relation for the front-camera measurement
WRIST_PRESS_DX = -0.005     # press TCP x relative to wrist-measured cap centre
FRONT_PRESS_DX = -0.0075
GRASP_Z = 0.063             # expert grasp TCP height
PUT_Z = 0.071               # expert release height when putting a container back
HOVER_Z = 0.20
PRESS_HOVER_Z = 0.15
PRESS_BOTTOM_CMD = 0.006    # expert commanded ~0.006, TCP stalled at ~0.0245
DEFAULT_BUTTON = [-0.18, 0.0]
BUTTON_EXCL = 0.045         # ignore coloured pixels this close to the button
MEMORY_FIELDS = ("stage", "targets", "cubes", "button", "plan", "next_index",
                 "retries", "probed", "notes")


# ----------------------------------------------------------------- geometry / vision
def _cloud(depth, K, E):
    """Back-project an aligned optical-axis depth image (mm) to world XYZ (H,W,3) + validity."""
    H, W = depth.shape
    v, u = np.mgrid[0:H, 0:W]
    z = depth.astype(float) / 1000.0
    K = np.asarray(K, dtype=float)
    x = (u + 0.5 - K[0][2]) / K[0][0] * z
    y = (v + 0.5 - K[1][2]) / K[1][1] * z
    pc = np.stack([x, y, z], -1)
    E = np.asarray(E, dtype=float)
    pw = (pc - E[:, 3]) @ E[:, :3]
    return pw, z > 0


def _frame_cloud(frame, cam):
    d = getattr(frame, cam + "_depth", None)
    K = getattr(frame, cam + "_K", None)
    E = getattr(frame, cam + "_extrinsic", None)
    rgb = getattr(frame, cam + "_rgb", None)
    if d is None or K is None or E is None or rgb is None:
        return None
    d = np.asarray(d)
    if d.ndim == 3:
        d = d[..., 0]
    P, ok = _cloud(d, K, E)
    return P, ok, np.asarray(rgb)


def _hsv(rgb):
    a = rgb[..., :3].astype(float) / 255.0
    mx = a.max(2)
    mn = a.min(2)
    d = mx - mn + 1e-9
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    h = np.where(mx == r, ((g - b) / d) % 6.0, np.where(mx == g, (b - r) / d + 2.0, (r - g) / d + 4.0)) * 60.0
    s = (mx - mn) / (mx + 1e-9)
    return h, s, mx


def _hue_mask(h, color):
    lo, hi = HUES[color]
    if lo > hi:
        return (h >= lo) | (h < hi)
    return (h >= lo) & (h < hi)


def _cube_mask(P, ok, rgb, button):
    """Saturated pixels at cube-top height, away from the button."""
    h, s, v = _hsv(rgb)
    m = ok & (s > SAT_MIN) & (v > VAL_MIN) & (P[..., 2] > CUBE_ZLO) & (P[..., 2] < CUBE_ZHI)
    m = m & (P[..., 0] > -0.45) & (P[..., 0] < 0.25) & (np.abs(P[..., 1]) < 0.45)
    if button is not None:
        dx = P[..., 0] - float(button[0])
        dy = P[..., 1] - float(button[1])
        m = m & (dx * dx + dy * dy > BUTTON_EXCL * BUTTON_EXCL)
    return m, h


def _blobs(pts, min_pts):
    """Split 2-D points into compact blobs (radius 2 cm); returns [(cx, cy, n)]."""
    out = []
    rem = np.asarray(pts, dtype=float)
    guard = 0
    while len(rem) >= min_pts and guard < 30:
        guard += 1
        if len(rem) <= 2500:
            d2 = ((rem[:, None, :] - rem[None, :, :]) ** 2).sum(-1)
            k = int(np.argmax((d2 < 0.0004).sum(1)))
            c = rem[k].copy()
        else:
            c = np.median(rem, 0)
        sel = np.linalg.norm(rem - c, axis=1) < 0.02
        for _ in range(3):
            if not sel.any():
                break
            c = rem[sel].mean(0)
            sel = np.linalg.norm(rem - c, axis=1) < 0.02
        if int(sel.sum()) >= min_pts:
            out.append((float(c[0]), float(c[1]), int(sel.sum())))
        if sel.any():
            rem = rem[~sel]
        else:
            rem = rem[1:]
    return out


def _detect_cubes(frame, button):
    """[(color, x, y, npix)] of coloured cube tops visible in the front and wrist views."""
    dets = []
    for cam in ("front", "wrist"):
        fc = _frame_cloud(frame, cam)
        if fc is None:
            continue
        P, ok, rgb = fc
        m, h = _cube_mask(P, ok, rgb, button)
        if int(m.sum()) < 5:
            continue
        for c in COLORS:
            mc = m & _hue_mask(h, c)
            if int(mc.sum()) < 5:
                continue
            for bx, by, n in _blobs(P[mc][:, :2], 5):
                dets.append((c, bx, by, n))
    return dets


def _visible_cube_pixels(frame, button):
    total = 0
    for cam in ("front", "wrist"):
        fc = _frame_cloud(frame, cam)
        if fc is None:
            continue
        P, ok, rgb = fc
        m, h = _cube_mask(P, ok, rgb, button)
        total += int(m.sum())
    return total


def _merge_cubes(cubes, dets, frame_tag):
    """cubes: list of [color, x, y, weight, sightings]; merges detections within 2.5 cm."""
    for c, x, y, n in dets:
        hit = None
        best = 0.025
        for cl in cubes:
            if cl[0] != c:
                continue
            d = math.hypot(cl[1] - x, cl[2] - y)
            if d < best:
                best = d
                hit = cl
        if hit is None:
            cubes.append([c, float(x), float(y), float(n), 1])
        else:
            w = float(hit[3])
            hit[1] = (hit[1] * w + x * n) / (w + n)
            hit[2] = (hit[2] * w + y * n) / (w + n)
            hit[3] = w + n
            hit[4] = int(hit[4]) + 1
    return cubes


def _detect_button(frame):
    """World XY of the button cap centre: cap-height points surrounded by base-plate points."""
    best = None
    for cam in ("wrist", "front"):
        fc = _frame_cloud(frame, cam)
        if fc is None:
            continue
        P, ok, rgb = fc
        reg = ok & (P[..., 0] > -0.40) & (P[..., 0] < 0.05) & (np.abs(P[..., 1]) < 0.30)
        cap = P[reg & (P[..., 2] > CAP_ZLO) & (P[..., 2] < CAP_ZHI)][:, :2]
        plate = P[reg & (P[..., 2] > PLATE_ZLO) & (P[..., 2] < PLATE_ZHI)][:, :2]
        high = P[reg & (P[..., 2] > 0.045) & (P[..., 2] < 0.12)][:, :2]
        if len(cap) < 15 or len(plate) < 30:
            continue
        for bx, by, n in _blobs(cap, 15):
            c = np.array([bx, by])
            npl = int((np.linalg.norm(plate - c, axis=1) < 0.05).sum())
            nhi = int((np.linalg.norm(high - c, axis=1) < 0.03).sum()) if len(high) else 0
            if npl < 30 or nhi > 10:
                continue
            score = npl + n
            dx = WRIST_PRESS_DX if cam == "wrist" else FRONT_PRESS_DX
            if best is None or score > best[0]:
                best = (score, [bx, by], cam, dx)
        if best is not None and best[2] == "wrist":
            break
    if best is None:
        return None
    return {"xy": best[1], "cam": best[2], "dx": best[3]}


def _square_yaw(q):
    """Side orientation (rad, in [-pi/4, pi/4)) of a square from its top-face points (4-fold moment)."""
    d = q - q.mean(0)
    z = d[:, 0] + 1j * d[:, 1]
    m = np.sum(np.abs(z) ** 4 * np.exp(4j * np.angle(z)))
    a = float(np.angle(m)) / 4.0 - math.pi / 4.0
    return (a + math.pi / 4.0) % (math.pi / 2.0) - math.pi / 4.0


def _container_top(frame, cam, guess, min_pts, search=0.02):
    """Mean-shift on container-top points near guess -> (xy, yaw, npts) or None."""
    fc = _frame_cloud(frame, cam)
    if fc is None:
        return None
    P, ok, rgb = fc
    m = ok & (P[..., 2] > TOP_ZLO) & (P[..., 2] < TOP_ZHI)
    pts = P[m][:, :2]
    if len(pts) < min_pts:
        return None
    c0 = np.array(guess, dtype=float)
    c = c0.copy()
    for r in (0.024, 0.022, 0.022, 0.022, 0.022):
        sel = pts[np.linalg.norm(pts - c, axis=1) < r]
        if len(sel) < min_pts:
            return None
        c = sel.mean(0)
        if float(np.linalg.norm(c - c0)) > search:
            return None
    sel = pts[np.linalg.norm(pts - c, axis=1) < 0.022]
    return [float(c[0]), float(c[1])], _square_yaw(sel), int(len(sel))


def _all_container_tops(frame):
    """Approximate XY of every container top seen (front + wrist), merged within 2.5 cm."""
    found = []
    for cam in ("wrist", "front"):
        fc = _frame_cloud(frame, cam)
        if fc is None:
            continue
        P, ok, rgb = fc
        m = ok & (P[..., 2] > TOP_ZLO) & (P[..., 2] < TOP_ZHI) & (P[..., 0] > -0.45) & (P[..., 0] < 0.2)
        pts = P[m][:, :2]
        if len(pts) > 3000:
            pts = pts[::max(1, len(pts) // 3000)]
        for bx, by, n in _blobs(pts, 15):
            if all(math.hypot(bx - f[0], by - f[1]) > 0.025 for f in found):
                found.append([bx, by])
    return found


def _revealed_color(frame, x, y):
    """Colour of a cube top visible within 2.5 cm of (x, y), or None."""
    best = None
    for cam in ("front", "wrist"):
        fc = _frame_cloud(frame, cam)
        if fc is None:
            continue
        P, ok, rgb = fc
        m, h = _cube_mask(P, ok, rgb, None)
        dx = P[..., 0] - x
        dy = P[..., 1] - y
        m = m & (dx * dx + dy * dy < 0.025 * 0.025)
        for c in COLORS:
            n = int((m & _hue_mask(h, c)).sum())
            if n >= 8 and (best is None or n > best[1]):
                best = (c, n)
    return best[0] if best is not None else None


# ----------------------------------------------------------------------- motion
def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _move(robot, target, grip, step=0.012, rstep=0.06, settle=40, tol=0.004):
    """Interpolate the TCP to target [x, y, z, yaw] (roll=pi, pitch=0), then settle."""
    f = robot.now()
    cur = np.array(f.tcp[:3], dtype=float)
    yaw0 = float(f.tcp[5])
    tgt = np.array(target[:3], dtype=float)
    dyaw = _wrap(float(target[3]) - yaw0)
    n = int(max(1, math.ceil(max(np.linalg.norm(tgt - cur) / step, abs(dyaw) / rstep))))
    for i in range(1, n + 1):
        s = i / n
        p = cur + (tgt - cur) * s
        robot.step(p[0], p[1], p[2], math.pi, 0.0, yaw0 + dyaw * s, grip)
    yaw_t = yaw0 + dyaw
    for _ in range(settle):
        f = robot.now()
        err = float(np.linalg.norm(np.array(f.tcp[:3], dtype=float) - tgt))
        if err < tol and abs(_wrap(float(f.tcp[5]) - yaw_t)) < 0.03:
            break
        robot.step(tgt[0], tgt[1], tgt[2], math.pi, 0.0, yaw_t, grip)
    return robot.now()


def _hold(robot, grip, n, pose=None):
    if pose is None:
        t = robot.now().tcp
        pose = [float(t[0]), float(t[1]), float(t[2]), float(t[5])]
    for _ in range(n):
        robot.step(pose[0], pose[1], pose[2], math.pi, 0.0, pose[3], grip)
    return robot.now()


def _fingers(frame):
    f = getattr(frame, "fingers", None)
    if f is None:
        return 0.0
    return float(np.sum(np.asarray(f, dtype=float)))


# ----------------------------------------------------------------------- goal parsing
def _parse_goal(goal):
    """Targets in order as labels: 'blue' (one container) or 'all:green' (every such container)."""
    g = " " + (goal or "").lower().replace(",", " , ").replace(".", " . ") + " "
    for a, b in ALIASES.items():
        g = g.replace(" " + a + " ", " " + b + " ")
    out = []
    pos = 0
    while True:
        k = g.find("hiding", pos)
        if k < 0:
            break
        rest = g[k + 6:]
        best = None
        for c in COLORS:
            j = rest.find(" " + c + " ")
            if j >= 0 and (best is None or j < best[0]):
                best = (j, c)
        if best is not None:
            seg_start = max(g.rfind(",", 0, k), g.rfind(" then ", 0, k), g.rfind(" and ", 0, k))
            before = g[max(0, seg_start):k]
            after = rest[best[0]:best[0] + len(best[1]) + 9]
            plural = (" all " in before or " both " in before or " every " in before
                      or " containers " in before or " cubes" in after)
            out.append(("all:" if plural else "") + best[1])
        pos = k + 6
    if not out:
        idx = sorted((g.find(" " + c + " "), c) for c in COLORS if g.find(" " + c + " ") >= 0)
        out = [c for _, c in idx]
    return out


# ----------------------------------------------------------------------- act tools
def act_observe_waves(robot, bx=None, by=None, min_steps=60, quiet_steps=30, max_steps=300):
    """Hold the current pose (gripper open) while cubes appear and get covered by containers.
    Stops once no coloured cube has been visible for quiet_steps (after min_steps), or when the
    visible count has stayed constant for 90 steps (static coloured distractor), or max_steps."""
    button = [bx, by] if bx is not None and by is not None else None
    t = robot.now().tcp
    pose = [float(t[0]), float(t[1]), float(t[2]), float(t[5])]
    last_vis = -1
    first_vis = -1
    events = 0
    prev_vis = False
    stable = 0
    prev_cnt = -1
    i = 0
    cnt = _visible_cube_pixels(robot.now(), button)
    while i < max_steps:
        robot.step(pose[0], pose[1], pose[2], math.pi, 0.0, pose[3], 1.0)
        i += 1
        cnt = _visible_cube_pixels(robot.now(), button)
        vis = cnt >= 12
        if vis:
            last_vis = i
            if first_vis < 0:
                first_vis = i
        if vis != prev_vis:
            events += 1
        prev_vis = vis
        if prev_cnt >= 0 and abs(cnt - prev_cnt) <= max(3, 0.1 * prev_cnt):
            stable += 1
        else:
            stable = 0
        prev_cnt = cnt
        if i >= min_steps and i - last_vis >= quiet_steps:
            break
        if vis and stable >= 90:
            break
    return {"observed_steps": i, "first_visible": first_vis, "last_visible": last_vis,
            "visibility_changes": events, "final_count": cnt}


def act_press_button(robot, x, y):
    """Press the button whose (already offset) TCP target is (x, y): hover, close gripper,
    push down until the TCP stalls on the button, then rise and reopen."""
    yaw = 0.0
    _move(robot, [x, y, PRESS_HOVER_Z, yaw], 1.0)
    _hold(robot, -1.0, 8)
    z = float(robot.now().tcp[2])
    last_z = z
    stall = 0
    stalled = False
    for _ in range(90):
        z = max(PRESS_BOTTOM_CMD, z - 0.007)
        f = robot.step(x, y, z, math.pi, 0.0, yaw, -1.0)
        tz = float(f.tcp[2])
        if tz < 0.045 and abs(tz - last_z) < 0.0012:
            stall += 1
        else:
            stall = 0
        last_z = tz
        if stall >= 3:
            stalled = True
            break
        if tz < 0.012:
            break
    _hold(robot, -1.0, 3, [x, y, z, yaw])
    bottom = float(robot.now().tcp[2])
    _move(robot, [x, y, HOVER_Z, yaw], -1.0, step=0.01, settle=10)
    _hold(robot, 1.0, 8)
    return {"pressed": True, "stalled": bool(stalled), "bottom_z": bottom}


def act_pick_container(robot, x, y, final=False, attempt=0):
    """Lift the container covering world point (x, y) (the remembered cube XY). Measures the
    container top (front view, then static wrist view at hover), aligns yaw, grasps at the
    expert height and lifts to 0.2 m. final=False puts it back and releases; final=True keeps
    it lifted. attempt>0 (a retry) skips the wrist refinement on odd attempts so that a retry
    uses a different estimate. Reports held, measured centre, yaw, source and the colour
    revealed underneath."""
    guess = [float(x), float(y)]
    f = robot.now()
    if float(f.tcp[2]) < HOVER_Z - 0.03:
        t = f.tcp
        _move(robot, [float(t[0]), float(t[1]), HOVER_Z, float(t[5])], 1.0, step=0.01, settle=5)
        f = robot.now()
    est = _container_top(f, "front", guess, 25)
    src = "guess"
    yaw = 0.0
    gx, gy = guess[0] + WRIST_GRASP_DX, guess[1]
    if est is not None and math.hypot(est[0][0] - guess[0], est[0][1] - guess[1]) < 0.016:
        gx, gy = est[0][0] + FRONT_GRASP_DX, est[0][1]
        yaw = est[1]
        src = "front"
    centre = [gx - (WRIST_GRASP_DX if src == "guess" else FRONT_GRASP_DX), gy]
    _move(robot, [gx, gy, HOVER_Z, yaw], 1.0, settle=30)
    anchor = list(guess)
    for _ in range(3 if int(attempt) % 2 == 0 else 0):
        f = _hold(robot, 1.0, 6, [gx, gy, HOVER_Z, yaw])
        w = _container_top(f, "wrist", centre, 150)
        if w is None or math.hypot(w[0][0] - anchor[0], w[0][1] - anchor[1]) > 0.018:
            break
        centre = w[0]
        nx, ny = w[0][0] + WRIST_GRASP_DX, w[0][1]
        nyaw = w[1]
        cands = [nyaw + k * math.pi / 2 for k in (-1, 0, 1)]
        cands = [a for a in cands if abs(a) < 1.0] or [nyaw]
        nyaw = min(cands, key=lambda a: abs(a - yaw))
        src = "wrist"
        moved = math.hypot(nx - gx, ny - gy) + 0.05 * abs(_wrap(nyaw - yaw))
        gx, gy, yaw = nx, ny, nyaw
        _move(robot, [gx, gy, HOVER_Z, yaw], 1.0, settle=30)
        if moved < 0.002:
            break
    _move(robot, [gx, gy, GRASP_Z + 0.03, yaw], 1.0, step=0.01, settle=10)
    _move(robot, [gx, gy, GRASP_Z, yaw], 1.0, step=0.004, settle=25, tol=0.003)
    f = _hold(robot, -1.0, 12, [gx, gy, GRASP_Z, yaw])
    width = _fingers(f)
    held = width > 0.012
    if not held:
        _hold(robot, 1.0, 8, [gx, gy, GRASP_Z, yaw])
        _move(robot, [gx, gy, HOVER_Z, yaw], 1.0, step=0.01, settle=5)
        return {"held": False, "finger_width": width, "xy": centre, "yaw": yaw,
                "source": src, "revealed": None, "final": bool(final)}
    _move(robot, [gx, gy, HOVER_Z, yaw], -1.0, step=0.008, settle=10)
    f = _hold(robot, -1.0, 4, [gx, gy, HOVER_Z, yaw])
    width2 = _fingers(f)
    held = width2 > 0.012
    revealed = _revealed_color(f, centre[0], centre[1])
    if final and held:
        _hold(robot, -1.0, 40, [gx, gy, HOVER_Z, yaw])
    elif held:
        _move(robot, [gx, gy, PUT_Z, yaw], -1.0, step=0.008, settle=15)
        _hold(robot, 1.0, 10, [gx, gy, PUT_Z, yaw])
        _move(robot, [gx, gy, HOVER_Z, yaw], 1.0, step=0.01, settle=5)
    else:
        _hold(robot, 1.0, 8, [gx, gy, HOVER_Z, yaw])
    return {"held": bool(held), "finger_width": width2, "xy": centre, "yaw": yaw,
            "source": src, "revealed": revealed, "final": bool(final)}


def act_hold(robot, grip=-1.0, steps=40):
    """Hold the current pose for a number of steps with the given gripper command."""
    _hold(robot, float(grip), int(steps))
    return {"held_pose": True, "fingers": _fingers(robot.now())}


# ----------------------------------------------------------------------- decision
def _build_plan(targets, cubes, button):
    """Pick list [[color, x, y, mode]] following goal order; 'all:' groups nearest-first."""
    plan = []
    used = []
    cur = list(button) if button is not None else list(DEFAULT_BUTTON)
    for tgt in targets:
        many = tgt.startswith("all:")
        c = tgt[4:] if many else tgt
        cand = [cl for cl in cubes if cl[0] == c and float(cl[3]) >= 30 and int(cl[4]) >= 2
                and all(math.hypot(cl[1] - u[0], cl[2] - u[1]) > 0.03 for u in used)]
        if not cand:
            plan.append([c, None, None, "probe"])
            continue
        if not many:
            cl = max(cand, key=lambda q: float(q[3]))
            plan.append([c, float(cl[1]), float(cl[2]), "seen"])
            used.append([cl[1], cl[2]])
            cur = [cl[1], cl[2]]
            continue
        rem = list(cand)
        while rem:
            k = min(range(len(rem)), key=lambda j: math.hypot(rem[j][1] - cur[0], rem[j][2] - cur[1]))
            cl = rem.pop(k)
            plan.append([c, float(cl[1]), float(cl[2]), "seen"])
            used.append([cl[1], cl[2]])
            cur = [cl[1], cl[2]]
    return plan


def _probe_target(frame, cubes, probed, used):
    """A container top not explained by any remembered cube and not yet probed."""
    tops = _all_container_tops(frame)
    for t in tops:
        if any(math.hypot(t[0] - c[1], t[1] - c[2]) < 0.03 for c in cubes if float(c[3]) >= 30):
            continue
        if any(math.hypot(t[0] - p[0], t[1] - p[1]) < 0.03 for p in probed + used):
            continue
        return t
    return None


def _parse_last(last):
    s = str(last) if last is not None else ""
    tool = s.split(" -> ")[0].strip() if " -> " in s else ""
    held = '"held": true' in s
    rev = None
    k = s.find('"revealed": "')
    if k >= 0:
        rev = s[k + 13:s.find('"', k + 13)]
    xy = None
    k = s.find('"xy": [')
    if k >= 0:
        e = s.find("]", k)
        parts = s[k + 7:e].split(",")
        if len(parts) == 2:
            xy = [float(parts[0]), float(parts[1])]
    return tool, held, rev, xy, s


def perceive_decide(obs, goal, memory, last):
    """Stage machine observe -> press -> pick* -> done. Cube clusters and the button are
    memorised from every observed frame until the pick plan is built."""
    mem = {k: memory.get(k) for k in MEMORY_FIELDS}
    if mem["targets"] is None:
        mem["targets"] = _parse_goal(goal)
    if mem["cubes"] is None:
        mem["cubes"] = []
    if mem["probed"] is None:
        mem["probed"] = []
    if mem["next_index"] is None:
        mem["next_index"] = 0
    if mem["retries"] is None:
        mem["retries"] = 0
    if mem["notes"] is None:
        mem["notes"] = ""
    frames = list(obs.frames)
    if mem["button"] is None:
        idx = sorted(set(list(range(0, len(frames), max(1, len(frames) // 12))) + [len(frames) - 1]))
        for i in idx:
            b = _detect_button(frames[i])
            if b is not None:
                mem["button"] = [b["xy"][0] + b["dx"], b["xy"][1], b["xy"][0], b["xy"][1]]
                break
    bcap = [mem["button"][2], mem["button"][3]] if mem["button"] is not None else None
    if mem["plan"] is None:
        stride = 2 if len(frames) <= 600 else max(2, len(frames) // 300)
        idx = sorted(set(list(range(0, len(frames), stride)) + [len(frames) - 1]))
        cubes = [list(c) for c in mem["cubes"]]
        for i in idx:
            cubes = _merge_cubes(cubes, _detect_cubes(frames[i], bcap), i)
        mem["cubes"] = cubes
    tool, held, rev, lxy, ls = _parse_last(last)

    if mem["stage"] is None:
        mem["stage"] = "observe"
        args = {"bx": bcap[0], "by": bcap[1]} if bcap is not None else {}
        return {"memory": mem, "act": {"tool": "act_observe_waves", "args": args}}

    if mem["stage"] == "observe":
        mem["stage"] = "press"
        if mem["button"] is not None:
            px, py = mem["button"][0], mem["button"][1]
        else:
            px, py = DEFAULT_BUTTON[0], DEFAULT_BUTTON[1]
            mem["notes"] = "button not detected; default used"
        return {"memory": mem, "act": {"tool": "act_press_button", "args": {"x": float(px), "y": float(py)}}}

    if mem["stage"] == "press":
        if tool == "act_press_button" and '"pressed": true' not in ls:
            # the press tool failed before finishing: try again once more
            mem["stage"] = "press_retry"
            px, py = (mem["button"][0], mem["button"][1]) if mem["button"] is not None else DEFAULT_BUTTON
            return {"memory": mem, "act": {"tool": "act_press_button", "args": {"x": float(px), "y": float(py)}}}
        mem["stage"] = "pick"
    elif mem["stage"] == "press_retry":
        mem["stage"] = "pick"

    if mem["stage"] == "pick":
        if mem["plan"] is None:
            mem["plan"] = _build_plan(mem["targets"], mem["cubes"], mem["button"])
            mem["next_index"] = 0
            mem["retries"] = 0
            tool = ""   # no pick outcome to evaluate yet
        plan = mem["plan"]
        i = int(mem["next_index"])
        if tool == "act_pick_container" and i < len(plan):
            entry = plan[i]
            if entry[3] == "probe":
                if lxy is not None:
                    mem["probed"] = list(mem["probed"]) + [lxy]
                if held and rev == entry[0]:
                    entry[1], entry[2], entry[3] = lxy[0], lxy[1], "found"
                    if i == len(plan) - 1:
                        mem["notes"] = "probe found final target; lifting again"
                    else:
                        i += 1
                        mem["retries"] = 0
                else:
                    mem["retries"] = int(mem["retries"]) + 1
                    if mem["retries"] > 3:
                        i += 1
                        mem["retries"] = 0
            elif held:
                i += 1
                mem["retries"] = 0
            else:
                mem["retries"] = int(mem["retries"]) + 1
                if mem["retries"] > 2:
                    i += 1
                    mem["retries"] = 0
            mem["next_index"] = i
            mem["plan"] = plan
            if held and i >= len(plan) and '"final": true' in ls:
                mem["stage"] = "done"
                return {"memory": mem, "act": {"tool": "act_hold", "args": {"grip": -1.0, "steps": 60}}}
        if i >= len(plan):
            mem["stage"] = "done"
            return {"memory": mem, "act": {"tool": "act_hold", "args": {"grip": -1.0, "steps": 60}}}
        entry = plan[i]
        final = i == len(plan) - 1
        if entry[3] == "probe":
            used = [[p[1], p[2]] for p in plan if p[1] is not None]
            t = _probe_target(obs.current, mem["cubes"], list(mem["probed"]), used)
            if t is None:
                mem["notes"] = "no container left to probe for " + entry[0]
                mem["next_index"] = i + 1
                if i + 1 >= len(plan):
                    mem["stage"] = "done"
                    return {"memory": mem, "act": {"tool": "act_hold", "args": {"grip": -1.0, "steps": 60}}}
                entry = plan[i + 1]
                final = i + 1 == len(plan) - 1
                if entry[3] == "probe":
                    return {"memory": mem, "act": {"tool": "act_hold", "args": {"grip": 1.0, "steps": 2}}}
                return {"memory": mem, "act": {"tool": "act_pick_container",
                                               "args": {"x": float(entry[1]), "y": float(entry[2]), "final": final}}}
            return {"memory": mem, "act": {"tool": "act_pick_container",
                                           "args": {"x": float(t[0]), "y": float(t[1]), "final": False}}}
        return {"memory": mem, "act": {"tool": "act_pick_container",
                                       "args": {"x": float(entry[1]), "y": float(entry[2]), "final": final,
                                                "attempt": int(mem["retries"])}}}

    # done
    return {"memory": mem, "act": {"tool": "act_hold", "args": {"grip": -1.0, "steps": 60}}}

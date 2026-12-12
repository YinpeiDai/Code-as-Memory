"""Motion helpers and act_* tools (absolute world TCP targets, gripper -1 close / +1 open)."""

ROLL = math.pi
PITCH = 0.0
SAFE_Z = 0.15          # travel height over buttons
HIGH_Z = 0.20          # approach height over containers
GRASP_Z = 0.063        # TCP height when closing on a container (expert: 0.061-0.064)
PLACE_Z = 0.068        # TCP height when releasing a container back on the table (expert 0.062-0.070)
PRESS_Z = 0.008        # commanded press depth; contact stops the TCP near 0.024
MAX_LIN = 0.010        # metres per control step
MAX_ANG = 0.06         # radians per control step
TOP_BIAS = (-0.006, -0.001)   # expert grasp TCP minus measured container-top centre (6 static demo grasps)
OBS_POSE = (-0.06, 0.0, 0.52)  # initial TCP: wrist camera overlooks the whole table
FAST_LIN = 0.015       # metres per step for free-space moves (expert peaks at 0.016)
PEEK_Z = 0.13          # TCP height for checking the cube under a held container (pick counts at ~0.16)
PEEK2_Z = 0.145        # side-peek height: held container clears other tops (0.075), still below ~0.16
MEAS_Z = 0.13          # lowest TCP height at which the container top is still measured
PRESS_HOVER_Z = 0.25   # hover height between presses (wrist camera still sees most of the table)


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _pose(robot):
    return np.asarray(robot.now().tcp, dtype=np.float64)


def _grip_state(robot):
    return 1.0 if float(np.sum(robot.now().fingers)) > 0.06 else -1.0


def _move(robot, x, y, z, yaw, grip, tol=0.004, settle=40, max_lin=MAX_LIN):
    """Interpolated straight-line motion to (x,y,z,yaw); returns final tcp."""
    p = _pose(robot)
    start = p[:3].copy()
    yaw0 = float(p[5])
    dyaw = _wrap(yaw - yaw0)
    dist = float(np.linalg.norm(np.array([x, y, z]) - start))
    n = max(1, int(math.ceil(max(dist / max_lin, abs(dyaw) / MAX_ANG))))
    for k in range(1, n + 1):
        s = k / n
        q = start + s * (np.array([x, y, z]) - start)
        robot.step(q[0], q[1], q[2], ROLL, PITCH, _wrap(yaw0 + s * dyaw), grip)
    for _ in range(settle):
        p = _pose(robot)
        if np.linalg.norm(p[:3] - np.array([x, y, z])) < tol:
            break
        robot.step(x, y, z, ROLL, PITCH, yaw, grip)
    return _pose(robot)


def _hold(robot, n, grip, x=None, y=None, z=None, yaw=None):
    p = _pose(robot)
    x = p[0] if x is None else x
    y = p[1] if y is None else y
    z = p[2] if z is None else z
    yaw = p[5] if yaw is None else yaw
    for _ in range(n):
        robot.step(x, y, z, ROLL, PITCH, yaw, grip)


def _scene_change(prev, cur):
    """Number of depth pixels (front + wrist) that changed by more than 4 mm between two frames."""
    n = 0
    for name in ("front_depth", "wrist_depth"):
        a = getattr(prev, name, None)
        b = getattr(cur, name, None)
        if a is None or b is None:
            continue
        a = np.asarray(a, dtype=np.int32)
        b = np.asarray(b, dtype=np.int32)
        n += int((np.abs(a - b) > 4).sum())
    return n


def act_observe(robot, max_steps=150, quiet_steps=30, x=None, y=None, z=None):
    """Hold the observation pose (default: current pose, gripper open) and watch the containers.  Returns when
    the depth images have not changed for `quiet_steps` consecutive steps or after `max_steps` steps."""
    p = _pose(robot)
    x = p[0] if x is None else x
    y = p[1] if y is None else y
    z = p[2] if z is None else z
    if math.hypot(p[0] - x, p[1] - y) + abs(p[2] - z) > 0.01:
        _move(robot, x, y, z, 0.0, 1.0)
    prev = robot.now()
    quiet = 0
    n = 0
    for n in range(1, int(max_steps) + 1):
        robot.step(x, y, z, ROLL, PITCH, 0.0, 1.0)
        cur = robot.now()
        if _scene_change(prev, cur) < 15:
            quiet += 1
        else:
            quiet = 0
        prev = cur
        if quiet >= quiet_steps:
            break
    return {"steps": n, "quiet": quiet}


def _press_one(robot, x, y, hover_z):
    """Hover over (x, y) at hover_z with the gripper closed, push down until contact stalls the TCP, rise back."""
    _move(robot, x, y, hover_z, 0.0, -1.0, max_lin=FAST_LIN, settle=10, tol=0.01)
    zmin = 1.0
    p = _pose(robot)
    z = float(p[2])
    stall = 0
    prev = z
    for _ in range(120):
        z = max(PRESS_Z, z - 0.014)
        robot.step(x, y, z, ROLL, PITCH, 0.0, -1.0)
        cz = float(_pose(robot)[2])
        zmin = min(zmin, cz)
        if cz < 0.045 and abs(prev - cz) < 0.0008:
            stall += 1
        else:
            stall = 0
        prev = cz
        if stall >= 3:
            break
    _hold(robot, 3, -1.0, x, y, z, 0.0)
    _move(robot, x, y, hover_z, 0.0, -1.0, max_lin=FAST_LIN, settle=0)
    return zmin


def act_press_buttons(robot, buttons, hover_z=PRESS_HOVER_Z):
    """Press every button in `buttons` ([[x, y], ...], in order) with the closed gripper: fast hover at
    hover_z (wrist camera keeps a wide view), push down until contact stalls the TCP, rise; afterwards return
    to the high observation pose with the gripper open.  Returns the lowest TCP z reached per button."""
    zs = []
    for b in buttons:
        zs.append(_press_one(robot, float(b[0]), float(b[1]), hover_z))
    _move(robot, OBS_POSE[0], OBS_POSE[1], OBS_POSE[2], 0.0, 1.0, max_lin=FAST_LIN, settle=10, tol=0.01)
    return {"pressed_min_z": zs, "step": int(getattr(robot.now(), "step", -1)),
            "tcp": [float(v) for v in _pose(robot)]}


def _target_now(robot, st, k, obstacles):
    """Advance the tracker over the newest frame; return the tracked centre of container k and its top."""
    f = robot.now()
    clouds = _clouds(f)
    P = _container_points(f, obstacles, clouds)
    C, V, L, labels, cnt = _track_step(P, st["C"], st["V"], st["L"], st["labels"], f)
    st["C"], st["V"], st["L"], st["labels"] = C, V, L, labels
    c = C[k]
    top = None
    if L[k] == 0:
        top = _container_top(f, [c[0], c[1]], 0.045, clouds)
        if top is not None and (math.hypot(top["x"] - c[0], top["y"] - c[1]) > 0.035 or top["n"] < 15):
            top = None
    return c, V[k], top


def _grasp_yaw(top_yaw, current):
    """Gripper yaw for a square top whose edge angle is top_yaw (world, mod pi/2); roll=pi flips the sense."""
    a = (-top_yaw) % (math.pi / 2)
    best = None
    for cand in (a - math.pi, a - math.pi / 2, a, a + math.pi / 2):
        if -2.6 < cand < 2.6:
            d = abs(_wrap(cand - current))
            if best is None or d < best[0]:
                best = (d, cand)
    return best[1]


def _side_peek(robot, gx, gy, yaw, cx, cy, expect, counts):
    """The cube under the held container was not visible (e.g. pillar shadow): raise to PEEK2_Z, slide so the
    wrist camera (offset from the TCP) is right above the cube spot (cx, cy), read its colour, slide back."""
    _move(robot, gx, gy, PEEK2_Z, yaw, -1.0, max_lin=0.006, settle=10, tol=0.003)
    f = robot.now()
    E = np.asarray(f.wrist_extrinsic, dtype=np.float64)
    cam = -E[:, :3].T @ E[:, 3]
    dx, dy = cx - float(cam[0]), cy - float(cam[1])
    n = math.hypot(dx, dy)
    if n > 0.08:
        dx, dy = dx * 0.08 / n, dy * 0.08 / n
    _move(robot, gx + dx, gy + dy, PEEK2_Z, yaw, -1.0, max_lin=0.006, settle=10, tol=0.003)
    _hold(robot, 2, -1.0, gx + dx, gy + dy, PEEK2_Z, yaw)
    c2 = {}
    for _ in range(3):
        _hold(robot, 1, -1.0, gx + dx, gy + dy, PEEK2_Z, yaw)
        for name, m in _peek_color(robot.now(), cx, cy).items():
            c2[name] = c2.get(name, 0) + m
    _move(robot, gx, gy, PEEK2_Z, yaw, -1.0, max_lin=0.006, settle=10, tol=0.003)
    verdict, seen = _peek_verdict(c2, expect)
    merged = dict(counts)
    for name, m in c2.items():
        merged["side_" + name] = m
    return verdict, seen, merged


def act_pick(robot, k, C, V, L, labels, obstacles=None, expect=None, lift_z=HIGH_Z, max_steps=700):
    """Grasp tracked container k (tracker state C, V, L, labels from memory): open, follow it at 20 cm with
    the gripper yaw aligned to its top, lower to 13 cm while following, then descend quickly to the grasp
    height using only the velocity-extrapolated last good estimate, close, lift to `lift_z`.  Tracking runs on
    every new frame so a moving container is chased.  With `expect` (goal colour) the container is first raised
    only to PEEK_Z (below the ~10 cm lift that counts as a pick) and the cube under it is checked; on a clear
    colour mismatch it is put back and released ("verdict": "mismatch", "seen": colour).
    Returns finger width, held flag, verdict and the grasp pose."""
    st = {"C": np.asarray(C, dtype=np.float64).reshape(-1, 2), "V": np.asarray(V, dtype=np.float64).reshape(-1, 2),
          "L": np.asarray(L, dtype=np.int64), "labels": list(labels)}
    k = int(k)
    p = _pose(robot)
    if p[2] < SAFE_Z - 0.01:
        _move(robot, p[0], p[1], SAFE_Z, float(p[5]), _grip_state(robot))
    p = _pose(robot)
    yaw = float(p[5])
    tx, ty = float(st["C"][k][0]), float(st["C"][k][1])
    gx, gy = tx + TOP_BIAS[0] - 0.008, ty + TOP_BIAS[1]
    vx, vy = 0.0, 0.0
    phase = "approach"
    steps = 0
    aligned = 0
    seen_top = 0
    lower_steps = 0
    yaw_goal = None
    zc = max(float(p[2]), HIGH_Z)
    moving = False
    while steps < max_steps:
        p = _pose(robot)
        c, v, top = _target_now(robot, st, k, obstacles)
        floor = 0.095 if moving else MEAS_Z - 0.01
        if top is not None and p[2] > floor and phase != "final":
            seen_top += 1
            vx = 0.6 * vx + 0.4 * float(v[0])
            vy = 0.6 * vy + 0.4 * float(v[1])
            gx = top["x"] + TOP_BIAS[0] + 2.0 * vx
            gy = top["y"] + TOP_BIAS[1] + 2.0 * vy
            yg = _grasp_yaw(top["yaw"], yaw_goal if yaw_goal is not None else yaw)
            yaw_goal = yg if yaw_goal is None else yaw_goal + 0.4 * _wrap(yg - yaw_goal)
            if phase == "approach":
                moving = math.hypot(vx, vy) > 0.001
        else:
            gx += vx
            gy += vy
        low_z = 0.10 if moving else MEAS_Z
        yaw_t = yaw if yaw_goal is None else yaw_goal
        err = math.hypot(gx - p[0], gy - p[1])
        if phase == "approach":
            zc = HIGH_Z if p[2] < HIGH_Z + 0.05 else max(HIGH_Z, p[2] - 0.012)
            tol = 0.012 if moving else 0.008
            ok = err < tol and abs(_wrap(yaw_t - p[5])) < 0.12 and abs(p[2] - HIGH_Z) < 0.012 and seen_top > 0
            aligned = aligned + 1 if ok else 0
            if aligned >= (2 if moving else 3) or (steps > 150 and err < 0.02):
                phase = "lower"
        elif phase == "lower":
            if err < (0.015 if moving else 0.012):
                zc = max(low_z, zc - (0.012 if moving else 0.008))
            lower_steps += 1
            if zc <= low_z + 1e-6 and abs(p[2] - low_z) < 0.008 and (err < (0.01 if moving else 0.006) or lower_steps > 60):
                phase = "final"
                zc = float(p[2])
        else:
            zc = max(GRASP_Z, zc - 0.015)
            if zc <= GRASP_Z + 1e-6 and p[2] < GRASP_Z + 0.005:
                break
        dx, dy = gx - p[0], gy - p[1]
        dn = math.hypot(dx, dy)
        lim = 0.016
        if dn > lim:
            dx, dy = dx * lim / dn, dy * lim / dn
        dyaw = max(-MAX_ANG, min(MAX_ANG, _wrap(yaw_t - yaw)))
        yaw = yaw + dyaw
        robot.step(p[0] + dx, p[1] + dy, zc, ROLL, PITCH, yaw, 1.0)
        steps += 1
    gx, gy = float(gx), float(gy)
    for j in range(15):
        if j < 6:
            gx += vx
            gy += vy
        robot.step(gx, gy, GRASP_Z, ROLL, PITCH, yaw, -1.0)
    p = _pose(robot)
    gx, gy = float(p[0]), float(p[1])
    width = float(np.sum(robot.now().fingers))
    held = width > 0.01
    if not held:
        _hold(robot, 10, 1.0, gx, gy, GRASP_Z, yaw)
        _move(robot, gx, gy, HIGH_Z, yaw, 1.0)
        return {"held": False, "finger_width": width, "grasp": [gx, gy, yaw], "steps": steps}
    verdict, seen, counts = "unchecked", None, {}
    if expect:
        _move(robot, gx, gy, PEEK_Z, yaw, -1.0, max_lin=0.008, settle=15, tol=0.003)
        _hold(robot, 3, -1.0, gx, gy, PEEK_Z, yaw)
        cx, cy = gx - TOP_BIAS[0], gy - TOP_BIAS[1]
        for _ in range(3):
            _hold(robot, 1, -1.0, gx, gy, PEEK_Z, yaw)
            for name, n in _peek_color(robot.now(), cx, cy).items():
                counts[name] = counts.get(name, 0) + n
        verdict, seen = _peek_verdict(counts, str(expect))
        if verdict == "unsure":
            verdict, seen, counts = _side_peek(robot, gx, gy, yaw, cx, cy, str(expect), counts)
        if verdict == "mismatch":
            _move(robot, gx, gy, PLACE_Z, yaw, -1.0, tol=0.004, max_lin=0.008)
            _hold(robot, 12, 1.0, gx, gy, PLACE_Z, yaw)
            _move(robot, gx, gy, HIGH_Z, yaw, 1.0)
            return {"held": True, "verdict": "mismatch", "seen": seen, "counts": counts,
                    "grasp": [gx, gy, yaw], "steps": steps}
    _move(robot, gx, gy, lift_z, yaw, -1.0, max_lin=0.008)
    _hold(robot, 10, -1.0, gx, gy, lift_z, yaw)
    width = float(np.sum(robot.now().fingers))
    return {"held": width > 0.01, "verdict": verdict, "seen": seen, "finger_width": width,
            "grasp": [gx, gy, yaw], "steps": steps, "tcp": [float(v) for v in _pose(robot)]}


def act_hold(robot, steps=20):
    """Hold the current pose for `steps` control steps (gripper keeps its state)."""
    _hold(robot, int(steps), _grip_state(robot))
    return {"held": int(steps)}


def act_place(robot, x, y, yaw):
    """Lower the held container back onto the table at (x, y), open the gripper and rise to 20 cm."""
    _move(robot, x, y, PLACE_Z, yaw, -1.0, tol=0.004, max_lin=0.008)
    _hold(robot, 12, 1.0, x, y, PLACE_Z, yaw)
    _move(robot, x, y, HIGH_Z, yaw, 1.0)
    return {"placed": True, "tcp": [float(v) for v in _pose(robot)]}

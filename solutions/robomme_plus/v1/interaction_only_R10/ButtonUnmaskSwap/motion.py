"""Motion helpers and act_* tools (absolute world TCP targets, gripper -1 close / +1 open)."""

ROLL = math.pi
PITCH = 0.0
SAFE_Z = 0.15          # travel height over buttons
HIGH_Z = 0.20          # approach height over containers
GRASP_Z = 0.064        # TCP height when closing on a container (expert: 0.062-0.066)
PLACE_Z = 0.070        # TCP height when releasing a container back on the table
PRESS_Z = 0.008        # commanded press depth; contact stops the TCP near 0.024
PRESS_HOLD = 8         # steps kept pressed at contact (4 also registered in attempt 8)
MAX_LIN = 0.010        # metres per control step
MAX_ANG = 0.06         # radians per control step


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _pose(robot):
    t = np.asarray(robot.now().tcp, dtype=np.float64)
    return t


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


def act_press_button(robot, x, y, approach_z=0.30, park_x=None, park_y=None, park_z=None, hold=PRESS_HOLD,
                     press_z=PRESS_Z):
    """Press the button whose cap centre is at world (x, y) quickly: travel high (approach_z) with the gripper
    closing, dive until contact stalls the TCP (commanded depth press_z), keep pressing for `hold` steps, rise
    back to approach_z, and optionally return to a park pose (park_x, park_y, park_z). Staying high keeps the
    front camera's view of the table clear."""
    p = _pose(robot)
    if p[2] < approach_z - 0.02:
        _move(robot, p[0], p[1], approach_z, 0.0, -1.0, settle=0, max_lin=0.02)
    _move(robot, x, y, approach_z, 0.0, -1.0, tol=0.006, settle=10, max_lin=0.02)
    zmin = 1.0
    z = float(_pose(robot)[2])
    stall = 0
    prev = z
    for _ in range(80):
        z = max(press_z, z - (0.02 if z > 0.08 else 0.008))
        robot.step(x, y, z, ROLL, PITCH, 0.0, -1.0)
        cz = float(_pose(robot)[2])
        zmin = min(zmin, cz)
        if cz < 0.045 and abs(prev - cz) < 0.0008:
            stall += 1
        else:
            stall = 0
        prev = cz
        if stall >= 4:
            break
    _hold(robot, int(hold), -1.0, x, y, z, 0.0)
    _move(robot, x, y, approach_z, 0.0, -1.0, settle=0, max_lin=0.02)
    if park_x is not None:
        _move(robot, park_x, park_y, park_z, 0.0, 1.0, tol=0.006, settle=10, max_lin=0.02)
    return {"pressed_min_z": zmin, "tcp": [float(v) for v in _pose(robot)]}


def act_park(robot, x, y, z, steps=10):
    """Move (gripper open) to the park pose (x, y, z) high above the table and hold it for `steps` steps."""
    _move(robot, x, y, z, 0.0, 1.0, tol=0.006, settle=10, max_lin=0.02)
    _hold(robot, int(steps), 1.0, x, y, z, 0.0)
    return {"parked": True, "tcp": [float(v) for v in _pose(robot)]}


def act_hold(robot, steps=20):
    """Hold the current pose for `steps` control steps (gripper keeps its last command) while the scene settles."""
    f = robot.now()
    grip = 1.0 if float(np.mean(f.fingers)) > 0.03 else -1.0
    _hold(robot, int(steps), grip)
    return {"held": int(steps)}


def act_pick(robot, x, y, yaw, lift_z=HIGH_Z, travel_z=HIGH_Z):
    """Grasp the container centred at world (x, y) with gripper yaw `yaw`: open, rise to `travel_z` (above any
    tall obstacle), travel, come down to 20 cm, descend to the grasp height, close, lift to `lift_z`. Returns
    finger width and whether something is held; on an empty grasp the gripper reopens and rises."""
    p = _pose(robot)
    tz = max(HIGH_Z, float(travel_z))
    if p[2] < tz - 0.01:
        _move(robot, p[0], p[1], tz, float(p[5]), 1.0, settle=0, max_lin=0.015)
    _move(robot, x, y, tz, yaw, 1.0, settle=5, max_lin=0.015)
    if tz > HIGH_Z + 0.01:
        _move(robot, x, y, HIGH_Z, yaw, 1.0, settle=5, max_lin=0.015)
    _hold(robot, 6, 1.0, x, y, HIGH_Z, yaw)
    _move(robot, x, y, GRASP_Z, yaw, 1.0, tol=0.003, max_lin=0.008)
    _hold(robot, 15, -1.0, x, y, GRASP_Z, yaw)
    width = float(np.sum(robot.now().fingers))
    held = 0.01 < width < 0.072
    if not held:
        _hold(robot, 10, 1.0, x, y, GRASP_Z, yaw)
        _move(robot, x, y, HIGH_Z, yaw, 1.0)
        return {"held": False, "finger_width": width}
    _move(robot, x, y, lift_z, yaw, -1.0, max_lin=0.008)
    _hold(robot, 10, -1.0, x, y, lift_z, yaw)
    width = float(np.sum(robot.now().fingers))
    return {"held": 0.01 < width < 0.072, "finger_width": width, "tcp": [float(v) for v in _pose(robot)]}


def act_place(robot, x, y, yaw):
    """Lower the held container back onto the table at (x, y), open the gripper and rise to 15 cm."""
    _move(robot, x, y, PLACE_Z, yaw, -1.0, tol=0.004, max_lin=0.008)
    _hold(robot, 12, 1.0, x, y, PLACE_Z, yaw)
    _move(robot, x, y, SAFE_Z, yaw, 1.0)
    return {"placed": True, "tcp": [float(v) for v in _pose(robot)]}


def _mv_measure(f, obst, cx, cy, vx, vy, near_grip):
    """One closed-loop update of a moving container estimate from its top-face points."""
    P = _grip_top_points(f, obst) if near_grip else _top_points(f, obst)
    px, py = cx + vx, cy + vy
    if len(P):
        d = np.hypot(P[:, 0] - px, P[:, 1] - py)
        s = d < 0.03
        if int(s.sum()) >= 15:
            nx, ny = float(P[s, 0].mean()), float(P[s, 1].mean())
            return nx, ny, 0.6 * vx + 0.4 * (nx - cx), 0.6 * vy + 0.4 * (ny - cy), True
    return px, py, 0.85 * vx, 0.85 * vy, False


def act_pick_moving(robot, x, y, vx, vy, yaw=0.0, obst=None, hover_z=0.16, park_x=None, park_y=None, park_z=None):
    """Fallback grasp of a container that keeps moving: hover at hover_z while tracking its top face (start
    estimate (x, y), velocity (vx, vy) m/step) and yaw, then dive and close while still tracking it (finger
    regions masked), leading it by two steps of its velocity, and lift. Returns held/finger width; on failure
    the arm returns to the park pose if given."""
    cx, cy = float(x), float(y)
    vx, vy = float(vx), float(vy)
    p = _pose(robot)
    if float(p[2]) < 0.25:
        _move(robot, p[0], p[1], 0.25, float(p[5]), 1.0, settle=0, max_lin=0.02)
    cyaw = float(_pose(robot)[5])
    yaw = float(yaw)
    close = 0
    for k in range(150):
        f = robot.now()
        cx, cy, vx, vy, seen = _mv_measure(f, obst, cx, cy, vx, vy, False)
        if k % 3 == 0:
            top = _container_top(f, [cx, cy], radius=0.035, obst=obst)
            if top is not None and top["n"] >= 25:
                a = top["yaw"]
                yaw = a + (math.pi / 2) * round((cyaw - a) / (math.pi / 2))
        t = np.asarray(f.tcp, dtype=np.float64)
        gx, gy = cx + 2 * vx, cy + 2 * vy
        ex, ey, ez = gx - t[0], gy - t[1], hover_z - t[2]
        n = math.sqrt(ex * ex + ey * ey + ez * ez)
        sc = min(1.0, 0.03 / n) if n > 0 else 1.0
        cyaw = cyaw + max(-MAX_ANG, min(MAX_ANG, _wrap(yaw - cyaw)))
        robot.step(t[0] + ex * sc, t[1] + ey * sc, t[2] + ez * sc, ROLL, PITCH, _wrap(cyaw), 1.0)
        if math.hypot(gx - t[0], gy - t[1]) < 0.012 and abs(hover_z - t[2]) < 0.015 and k >= 8:
            close += 1
            if close >= 3:
                break
        else:
            close = 0
    yaw = _wrap(cyaw)
    z = float(_pose(robot)[2])
    for k in range(22):
        f = robot.now()
        tz = float(f.tcp[2])
        if tz > 0.07:
            cx, cy, vx, vy, seen = _mv_measure(f, obst, cx, cy, vx, vy, True)
        else:
            cx, cy, vx, vy = cx + vx, cy + vy, 0.85 * vx, 0.85 * vy
        z = max(GRASP_Z, z - 0.02)
        grip = 1.0 if k < 9 else -1.0
        robot.step(cx + 2 * vx, cy + 2 * vy, z, ROLL, PITCH, yaw, grip)
    width = float(np.sum(robot.now().fingers))
    held = 0.01 < width < 0.072
    if held:
        t = _pose(robot)
        _move(robot, t[0], t[1], HIGH_Z, yaw, -1.0, settle=0, max_lin=0.01)
        _hold(robot, 8, -1.0)
        width = float(np.sum(robot.now().fingers))
        held = 0.01 < width < 0.072
    if not held:
        t = _pose(robot)
        _hold(robot, 6, 1.0, t[0], t[1], t[2], yaw)
        _move(robot, t[0], t[1], 0.25, yaw, 1.0, settle=0, max_lin=0.02)
        if park_x is not None:
            _move(robot, park_x, park_y, park_z, 0.0, 1.0, tol=0.006, settle=10, max_lin=0.02)
    t = _pose(robot)
    return {"held": held, "finger_width": width, "tcp": [float(v) for v in t]}

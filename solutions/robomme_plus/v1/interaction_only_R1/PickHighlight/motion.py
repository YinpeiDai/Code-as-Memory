"""Motion helpers and act tools for PickHighlight (RoboMME-Plus)."""

MAX_LIN = 0.014      # metres per control step along the commanded path
MAX_YAW = 0.08       # radians per control step
HOVER_Z = 0.13
PARK_Z = 0.28        # waiting height: arm stays out of the front camera's view of the cubes
GRASP_Z = 0.02       # TCP height when grasping a 4 cm cube resting on the table
LIFT_Z = 0.10
PLACE_Z = 0.03
PRESS_Z = 0.005      # commanded press depth (button stops TCP near 0.024)
# world offset: TCP command = perceived centre + offset (inherited from the regular-RoboMME policy)
CUBE_OFFSET = (-0.007, -0.001)
BUTTON_OFFSET = (-0.0155, -0.002)
FINGER_HELD = 0.007
PICK_TAIL = 48       # steps needed from closing the gripper to having released the cube and risen


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _go(robot, x, y, z, yaw, grip, settle=30, tol=0.004, lin=None):
    """Interpolate the commanded TCP to (x,y,z,yaw) then wait for convergence."""
    lin = MAX_LIN if lin is None else lin
    f = robot.now()
    p = np.array(f.tcp[:3], dtype=float)
    cyaw = float(f.tcp[5])
    goal = np.array([x, y, z], dtype=float)
    dyaw = _wrap(yaw - cyaw)
    n = int(max(np.linalg.norm(goal - p) / lin, abs(dyaw) / MAX_YAW, 1))
    for i in range(1, n + 1):
        a = i / n
        q = p + (goal - p) * a
        robot.step(q[0], q[1], q[2], math.pi, 0.0, cyaw + dyaw * a, grip)
    for _ in range(settle):
        f = robot.now()
        err = np.linalg.norm(np.array(f.tcp[:3]) - goal)
        yerr = abs(_wrap(float(f.tcp[5]) - yaw))
        if err < tol and yerr < 0.04:
            break
        robot.step(x, y, z, math.pi, 0.0, yaw, grip)
    return robot.now()


def _hold(robot, n, grip):
    f = robot.now()
    t = f.tcp
    for _ in range(n):
        robot.step(t[0], t[1], t[2], math.pi, 0.0, t[5], grip)
    return robot.now()


def _grip(robot, grip, n=10):
    """Command gripper (-1 close, +1 open) holding position."""
    return _hold(robot, n, grip)


def act_hold(robot, steps=30):
    """Keep the robot still with an open gripper for `steps` control steps (observation window)."""
    f = robot.now()
    t = f.tcp
    for _ in range(int(steps)):
        robot.step(t[0], t[1], t[2], math.pi, 0.0, t[5], 1.0)
    return {"held_steps": int(steps), "step": int(robot.now().step)}


def act_park_wait(robot, until_step, max_steps=400):
    """Rise (if low) to the parking height above the current spot, then hold with an open gripper until
    episode step `until_step` (or `max_steps` steps). Used while cubes are being swapped."""
    f = robot.now()
    start = int(f.step)
    if float(f.tcp[2]) < PARK_Z - 0.01:
        _go(robot, f.tcp[0], f.tcp[1], PARK_Z, float(f.tcp[5]), 1.0, settle=3)
    f = robot.now()
    t = f.tcp
    while int(robot.now().step) < int(until_step) and int(robot.now().step) - start < int(max_steps):
        robot.step(t[0], t[1], t[2], math.pi, 0.0, t[5], 1.0)
    return {"waited_until": int(robot.now().step)}


def act_press_button(robot, x, y):
    """Press the button whose perceived disc centre is world (x, y) with a closed gripper, then rise to
    the parking height."""
    bx, by = x + BUTTON_OFFSET[0], y + BUTTON_OFFSET[1]
    f = robot.now()
    s0 = int(f.step)
    if float(f.tcp[2]) < HOVER_Z - 0.01:
        _go(robot, f.tcp[0], f.tcp[1], HOVER_Z, float(f.tcp[5]), 1.0, settle=2)
    _go(robot, bx, by, HOVER_Z, 0.0, -1.0, settle=6)
    _go(robot, bx, by, 0.045, 0.0, -1.0, settle=2)
    zs = []
    for k in range(12):
        zc = max(PRESS_Z, 0.045 - 0.004 * (k + 1))
        f = robot.step(bx, by, zc, math.pi, 0.0, 0.0, -1.0)
        zs.append(float(f.tcp[2]))
    for _ in range(3):
        f = robot.step(bx, by, PRESS_Z, math.pi, 0.0, 0.0, -1.0)
        zs.append(float(f.tcp[2]))
    zmin = min(zs)
    _go(robot, bx, by, PARK_Z, 0.0, 1.0, settle=2)
    return {"pressed": True, "min_tcp_z": zmin, "steps": int(robot.now().step) - s0,
            "step": int(robot.now().step)}


def _refine(robot, x, y, radius=0.035):
    """Nearest colour-agnostic cube to world (x, y) seen by the wrist camera, or None."""
    f = robot.now()
    cubes = _detect_cubes(f.wrist_rgb, f.wrist_depth, f.wrist_K, f.wrist_extrinsic)
    best = None
    for c in cubes:
        d = math.hypot(c['xyz'][0] - x, c['xyz'][1] - y)
        if d < radius and (best is None or d < best[0]):
            best = (d, c)
    return None if best is None else best[1]


def _pick_yaw(cube_yaw, current):
    best = None
    for k in (-2, -1, 0, 1, 2):
        cand = cube_yaw + k * math.pi / 2
        if abs(cand) > 2.6:
            continue
        if best is None or abs(_wrap(cand - current)) < abs(_wrap(best - current)):
            best = cand
    return best if best is not None else cube_yaw


def act_pick(robot, x, y, deadline=100000):
    """Pick the cube nearest perceived world (x, y): hover, re-perceive with the wrist camera, align yaw,
    grasp, lift to LIFT_Z, lower and release it in place, rise to parking height.
    Aborts before grasping when the remaining steps would cross episode step `deadline` (next swap).
    Returns held, aborted, found, final cube x/y and finger widths."""
    f = robot.now()
    s0 = int(f.step)
    if float(f.tcp[2]) < HOVER_Z - 0.01:
        _go(robot, f.tcp[0], f.tcp[1], HOVER_Z, float(f.tcp[5]), 1.0, settle=2)
    cx, cy, cyaw = x, y, 0.0
    found = False
    _go(robot, cx + CUBE_OFFSET[0], cy + CUBE_OFFSET[1], HOVER_Z, 0.0, 1.0, settle=8)
    for _ in range(2):
        _hold(robot, 2, 1.0)
        c = _refine(robot, cx, cy)
        if c is None:
            break
        found = True
        moved = math.hypot(c['xyz'][0] - cx, c['xyz'][1] - cy)
        cx, cy, cyaw = c['xyz'][0], c['xyz'][1], c['yaw']
        if moved < 0.008:
            break
        _go(robot, cx + CUBE_OFFSET[0], cy + CUBE_OFFSET[1], HOVER_Z, 0.0, 1.0, settle=6)
    yaw = _pick_yaw(cyaw, 0.0)
    gx, gy = cx + CUBE_OFFSET[0], cy + CUBE_OFFSET[1]
    if abs(_wrap(yaw - float(robot.now().tcp[5]))) > 0.05:
        _go(robot, gx, gy, HOVER_Z, yaw, 1.0, settle=6)
        c = _refine(robot, cx, cy, radius=0.02)
        if c is not None:
            cx, cy = c['xyz'][0], c['xyz'][1]
            gx, gy = cx + CUBE_OFFSET[0], cy + CUBE_OFFSET[1]
    need = int((HOVER_Z - GRASP_Z) / MAX_LIN) + 6 + PICK_TAIL
    if not found or int(robot.now().step) + need > int(deadline):
        f = _go(robot, robot.now().tcp[0], robot.now().tcp[1], PARK_Z, float(robot.now().tcp[5]), 1.0, settle=2)
        return {"held": False, "aborted": True, "found": found, "x": cx, "y": cy,
                "step": int(f.step), "steps": int(f.step) - s0}
    _go(robot, gx, gy, GRASP_Z, yaw, 1.0, settle=6, tol=0.003, lin=0.012)
    _grip(robot, -1.0, 10)
    f = _go(robot, gx, gy, LIFT_Z, yaw, -1.0, settle=3)
    held = float(min(f.fingers)) > FINGER_HELD
    fing = [float(v) for v in f.fingers]
    if held:
        _go(robot, gx, gy, PLACE_Z, yaw, -1.0, settle=3)
    _grip(robot, 1.0, 7)
    f = _go(robot, gx, gy, PARK_Z if held else HOVER_Z, yaw, 1.0, settle=2)
    return {"held": held, "aborted": False, "found": found, "x": cx, "y": cy, "fingers": fing,
            "step": int(f.step), "steps": int(f.step) - s0}

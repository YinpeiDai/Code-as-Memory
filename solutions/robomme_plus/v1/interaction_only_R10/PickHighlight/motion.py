"""Motion helpers and act tools for PickHighlight (RoboMME-Plus)."""

MAX_LIN = 0.025      # metres per control step for free-space moves
SLOW_LIN = 0.015     # metres per control step near the table
MAX_YAW = 0.08       # radians per control step
HOVER_Z = 0.12
PARK_Z = 0.30        # waiting height: arm stays out of the front camera's view of the cubes
GRASP_Z = 0.02       # TCP height when grasping a 4 cm cube resting on the table
APPROACH_Z = 0.06
LIFT_Z = 0.10
LIFT_MIN = 0.08      # measured TCP height the held cube must reach before it is put back
PLACE_Z = 0.035
PRESS_Z = 0.005      # commanded press depth (button stops TCP near 0.024)
# world offset: TCP command = perceived centre + offset (inherited from the regular-RoboMME policy)
CUBE_OFFSET = (-0.007, -0.001)
BUTTON_OFFSET = (-0.0155, -0.002)
FINGER_HELD = 0.007
PICK_TAIL = 15       # steps from closing the gripper to having released the cube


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


def _front_motion(f0, f1):
    """Count of front-camera table-region pixels whose depth changed by > 4 mm between two frames."""
    a = np.asarray(f0.front_depth, dtype=np.int32)
    b = np.asarray(f1.front_depth, dtype=np.int32)
    h = a.shape[0]
    r0 = int(h * 0.15)
    return int((np.abs(a[r0:] - b[r0:]) > 4).sum())


def act_park_wait(robot, until_step, x=None, y=None, quiet=True, max_extra=70, need_motion=True, max_steps=400):
    """Move at parking height (above (x, y) when given, else above the current spot) with an open gripper,
    hold until episode step `until_step`; if `quiet`, keep holding (up to `max_extra` more steps) until the
    front camera has seen cube motion (a swap; skipped if not `need_motion`) and then 3 still frames. Returns the step and whether motion was seen."""
    f = robot.now()
    start = int(f.step)
    if float(f.tcp[2]) < PARK_Z - 0.01:
        _go(robot, f.tcp[0], f.tcp[1], PARK_Z, float(f.tcp[5]), 1.0, settle=2)
    if x is not None and y is not None:
        _go(robot, float(x) + CUBE_OFFSET[0], float(y) + CUBE_OFFSET[1], PARK_Z, 0.0, 1.0, settle=3)
    f = robot.now()
    t = f.tcp
    for _ in range(2):
        robot.step(t[0], t[1], t[2], math.pi, 0.0, t[5], 1.0)
    while int(robot.now().step) < int(until_step) and int(robot.now().step) - start < int(max_steps):
        robot.step(t[0], t[1], t[2], math.pi, 0.0, t[5], 1.0)
    seen = False
    calm = 0
    calm_before = 0
    mstart = None
    if quiet:
        prev = robot.now()
        for _ in range(int(max_extra)):
            cur = robot.step(t[0], t[1], t[2], math.pi, 0.0, t[5], 1.0)
            mot = _front_motion(prev, cur)
            prev = cur
            if mot >= 6:
                if not seen and calm_before >= 3:
                    mstart = int(cur.step)
                seen = True
                calm = 0
            else:
                calm += 1
                if not seen:
                    calm_before += 1
                if (seen or not need_motion) and calm >= 3:
                    break
    return {"waited_until": int(robot.now().step), "motion_seen": seen, "motion_start": mstart}


def act_press_button(robot, x, y):
    """Press the button whose perceived disc centre is world (x, y) with a closed gripper, then rise to
    the parking height."""
    bx, by = x + BUTTON_OFFSET[0], y + BUTTON_OFFSET[1]
    f = robot.now()
    s0 = int(f.step)
    if float(f.tcp[2]) < HOVER_Z - 0.01:
        _go(robot, f.tcp[0], f.tcp[1], HOVER_Z, float(f.tcp[5]), 1.0, settle=1)
    _go(robot, bx, by, 0.05, 0.0, -1.0, settle=3)
    zs = []
    for k in range(9):
        zc = max(PRESS_Z, 0.05 - 0.006 * (k + 1))
        f = robot.step(bx, by, zc, math.pi, 0.0, 0.0, -1.0)
        zs.append(float(f.tcp[2]))
    for _ in range(3):
        f = robot.step(bx, by, PRESS_Z, math.pi, 0.0, 0.0, -1.0)
        zs.append(float(f.tcp[2]))
    zmin = min(zs)
    s_rel = int(robot.now().step) - s0
    _go(robot, bx, by, PARK_Z, 0.0, 1.0, settle=1)
    return {"pressed": True, "min_tcp_z": zmin, "steps": int(robot.now().step) - s0, "release_steps": s_rel,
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
    """Pick the cube nearest perceived world (x, y): fly down, re-perceive with the wrist camera on the way
    (z 0.14 and 0.06), align yaw, grasp, lift to LIFT_Z, lower and release it in place, rise to parking
    height. Aborts before grasping when releasing would cross episode step `deadline` (next swap).
    Returns held, aborted, found, final cube x/y, finger widths and step counts."""
    f = robot.now()
    s0 = int(f.step)
    cx, cy, cyaw = x, y, 0.0
    found = False
    _go(robot, cx + CUBE_OFFSET[0], cy + CUBE_OFFSET[1], 0.14, float(f.tcp[5]), 1.0, settle=0)
    c = _refine(robot, cx, cy)
    if c is not None:
        found = True
        cx, cy, cyaw = c['xyz'][0], c['xyz'][1], c['yaw']
    yaw = _pick_yaw(cyaw, float(robot.now().tcp[5]))
    gx, gy = cx + CUBE_OFFSET[0], cy + CUBE_OFFSET[1]
    _go(robot, gx, gy, APPROACH_Z, yaw, 1.0, settle=1, tol=0.008)
    c = _refine(robot, cx, cy, radius=0.02)
    if c is not None:
        found = True
        cx, cy = c['xyz'][0], c['xyz'][1]
        gx, gy = cx + CUBE_OFFSET[0], cy + CUBE_OFFSET[1]
    need = 6 + PICK_TAIL
    if not found or int(robot.now().step) + need > int(deadline):
        f = _go(robot, robot.now().tcp[0], robot.now().tcp[1], PARK_Z, float(robot.now().tcp[5]), 1.0, settle=0)
        return {"held": False, "aborted": True, "found": found, "x": cx, "y": cy,
                "step": int(f.step), "steps": int(f.step) - s0}
    _go(robot, gx, gy, GRASP_Z, yaw, 1.0, settle=3, tol=0.004, lin=SLOW_LIN)
    _grip(robot, -1.0, 2)
    _go(robot, gx, gy, LIFT_Z, yaw, -1.0, settle=0, lin=0.025)
    zmax = float(robot.now().tcp[2])
    for _ in range(8):
        # make sure the measured lift really clears LIFT_MIN (short lifts did not count in training)
        if float(robot.now().tcp[2]) >= LIFT_MIN:
            break
        robot.step(gx, gy, LIFT_Z, math.pi, 0.0, yaw, -1.0)
    f = robot.now()
    zmax = max(zmax, float(f.tcp[2]))
    held = float(min(f.fingers)) > FINGER_HELD
    fing = [float(v) for v in f.fingers]
    if held:
        _go(robot, gx, gy, PLACE_Z, yaw, -1.0, settle=0, lin=0.025)
    _grip(robot, 1.0, 2)
    s_rel = int(robot.now().step) - s0
    f = _go(robot, gx, gy, PARK_Z, yaw, 1.0, settle=0)
    return {"held": held, "aborted": False, "found": found, "x": cx, "y": cy, "fingers": fing, "lift_z": zmax,
            "step": int(f.step), "steps": int(f.step) - s0, "release_steps": s_rel}

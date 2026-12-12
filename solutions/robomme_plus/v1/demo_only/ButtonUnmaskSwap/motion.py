"""Motion helpers and act_* tools (absolute world TCP targets, gripper -1 close / +1 open)."""

ROLL = math.pi
PITCH = 0.0
OBS_POSE = (-0.06, 0.0, 0.50)   # start pose: wrist camera sees the whole table unoccluded from above
SAFE_Z = 0.15          # minimum travel height
PRESS_TRAVEL_Z = 0.25  # hover height above a button (wrist camera keeps a wide view of the containers)
APPROACH_Z = 0.19      # hover height over a container before descending
GRASP_Z = 0.062        # TCP height when closing on a container (expert: 0.061-0.064)
LIFT_Z = 0.20          # lift height of a picked container (expert ~0.20-0.22)
PLACE_Z = 0.068        # TCP height when releasing a container back on the table (expert 0.062-0.070)
PRESS_Z = 0.008        # commanded press depth; contact stops the TCP near 0.024
MAX_LIN = 0.012        # metres per control step
MAX_ANG = 0.06         # radians per control step
TOP_BIAS = (-0.006, -0.0015)   # expert grasp TCP minus measured container-top centre (4 demo grasps)


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _pose(robot):
    return np.asarray(robot.now().tcp, dtype=np.float64)


def _width(robot):
    return float(np.sum(np.asarray(robot.now().fingers, dtype=np.float64)))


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
    for _ in range(int(n)):
        robot.step(x, y, z, ROLL, PITCH, yaw, grip)


def _grip_now(robot):
    return 1.0 if _width(robot) > 0.07 else -1.0


def act_press_button(robot, x, y):
    """Press the button whose cap centre is at world (x, y): travel at 25 cm with the gripper open, close it,
    push straight down until contact stalls the TCP, then rise back to 25 cm (gripper stays closed)."""
    p = _pose(robot)
    if p[2] < SAFE_Z - 0.01:
        _move(robot, p[0], p[1], SAFE_Z, float(p[5]), 1.0)
    _move(robot, x, y, PRESS_TRAVEL_Z, 0.0, 1.0, tol=0.005, settle=20, max_lin=0.015)
    _hold(robot, 8, -1.0, x, y, PRESS_TRAVEL_Z, 0.0)
    zmin = 1.0
    z = float(_pose(robot)[2])
    stall = 0
    prev = z
    for _ in range(90):
        z = max(PRESS_Z, z - 0.01 if z > 0.07 else z - 0.007)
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
    _hold(robot, 4, -1.0, x, y, z, 0.0)
    _move(robot, x, y, PRESS_TRAVEL_Z, 0.0, -1.0, tol=0.01, settle=10, max_lin=0.015)
    return {"pressed_min_z": zmin, "tcp": [float(v) for v in _pose(robot)]}


def act_hold(robot, steps=20):
    """Hold the current pose for `steps` control steps (gripper keeps its state) while the scene evolves."""
    grip = _grip_now(robot)
    _hold(robot, int(steps), grip)
    return {"held_steps": int(steps)}


def act_observe(robot, steps=20):
    """Move (gripper open) to the high observation pose above the table, where the wrist camera sees every
    container from above and the arm hides nothing from the front camera, then hold for `steps` steps."""
    p = _pose(robot)
    if p[2] < SAFE_Z - 0.01:
        _move(robot, p[0], p[1], SAFE_Z, float(p[5]), 1.0)
    _move(robot, OBS_POSE[0], OBS_POSE[1], OBS_POSE[2], 0.0, 1.0, tol=0.01, settle=10, max_lin=0.015)
    _hold(robot, int(steps), 1.0, OBS_POSE[0], OBS_POSE[1], OBS_POSE[2], 0.0)
    return {"observing": True, "tcp": [float(v) for v in _pose(robot)]}


def _yaw_near(a, ref=0.0):
    """Square container top: the equivalent grasp yaw a + k*pi/2 nearest to `ref` among those within
    pi/4 + 0.25 of zero (hysteresis near +-45 deg so the goal does not flip between frames)."""
    best = None
    for k in range(-3, 4):
        c = a + k * math.pi / 2
        if abs(c) > math.pi / 4 + 0.25:
            continue
        d = abs(c - ref)
        if best is None or d < best[0]:
            best = (d, c)
    return best[1] if best else 0.0


def act_pick(robot, target, tracks, vels, miss, box, max_steps=600):
    """Pick up container `target` (index into `tracks`), tracking every container live in each new frame
    (front + wrist RGB-D) so that a container that is still moving is followed. Hover at 19 cm above the target,
    wait until it is still and the gripper is centred, align yaw with its top face, descend (re-hovering if it
    starts moving), close, lift to 20 cm. Returns held flag, finger width, grasp pose and tracker summary."""
    T = [list(map(float, p)) for p in tracks]
    V = [list(map(float, v)) for v in vels]
    M = [int(m) for m in miss]
    bx = list(box) if box else []
    p0 = _pose(robot)
    cmd = [float(p0[0]), float(p0[1]), float(p0[2])]
    yaw = float(p0[5])
    goal_yaw = yaw
    if cmd[2] < SAFE_Z - 0.01:
        _move(robot, cmd[0], cmd[1], SAFE_Z, yaw, 1.0)
        p0 = _pose(robot)
        cmd = [float(p0[0]), float(p0[1]), float(p0[2])]
    still = 0
    steps = 0
    phase = "approach"
    top_xy = None
    last_target = list(T[target])
    descents = 0
    while steps < max_steps:
        f = robot.now()
        bx = _occluder_box(f, bx)
        blobs = _frame_blobs(f, bx)
        T, V, M = _track_step(blobs, T, V, M, -1)
        tx, ty = T[target]
        sp = math.hypot(tx - last_target[0], ty - last_target[1])
        last_target = [tx, ty]
        still = still + 1 if (sp < 0.0015 and M[target] == 0) else 0
        tcp = np.asarray(f.tcp, dtype=np.float64)
        top = None
        if tcp[2] > 0.1:
            top = _container_top(f, [tx, ty], bx, 0.035, ("wrist", "front"))
            if top is not None:
                # second pass centred on the first estimate, tighter so a neighbour's top is not included
                top2 = _container_top(f, [top["x"], top["y"]], bx, 0.028, ("wrist", "front"))
                if top2 is not None and top2["n"] >= 30:
                    top = top2
        if top is not None and math.hypot(top["x"] - tx, top["y"] - ty) < 0.03 and top["n"] >= 30:
            gx, gy = top["x"] + TOP_BIAS[0], top["y"] + TOP_BIAS[1]
            if still >= 2:
                goal_yaw = _yaw_near(top["yaw"], goal_yaw)
            top_xy = [top["x"], top["y"]]
        else:
            gx, gy = tx + TOP_BIAS[0], ty + TOP_BIAS[1]
        if phase == "approach":
            gz = APPROACH_Z
            aligned = math.hypot(tcp[0] - gx, tcp[1] - gy) < 0.008 and abs(tcp[2] - APPROACH_Z) < 0.02
            need = 6 if steps < 250 else 2
            if aligned and (still >= need or steps >= 400) and abs(_wrap(goal_yaw - yaw)) < 0.05:
                phase = "descend"
                descents += 1
        else:
            gz = GRASP_Z
            if sp > 0.003 and tcp[2] > 0.10 and M[target] == 0:
                phase = "approach"
                still = 0
            if tcp[2] <= 0.10:
                break
        # step the command towards the goal
        dx, dy, dz = gx - cmd[0], gy - cmd[1], gz - cmd[2]
        dxy = math.hypot(dx, dy)
        lim = MAX_LIN if phase == "approach" else 0.006
        if dxy > lim:
            dx, dy = dx * lim / dxy, dy * lim / dxy
        dzl = 0.012 if phase == "approach" else 0.007
        dz = max(-dzl, min(dzl, dz))
        cmd = [cmd[0] + dx, cmd[1] + dy, cmd[2] + dz]
        dyaw = max(-MAX_ANG, min(MAX_ANG, _wrap(goal_yaw - yaw)))
        yaw = _wrap(yaw + dyaw)
        robot.step(cmd[0], cmd[1], cmd[2], ROLL, PITCH, yaw, 1.0)
        steps += 1
    if steps >= max_steps:
        return {"held": False, "timeout": True, "steps": steps}
    # final straight descent at the committed xy
    gx, gy = cmd[0], cmd[1]
    _move(robot, gx, gy, GRASP_Z, yaw, 1.0, tol=0.003, settle=25, max_lin=0.007)
    _hold(robot, 15, -1.0, gx, gy, GRASP_Z, yaw)
    width = _width(robot)
    if width < 0.015:
        _hold(robot, 8, 1.0, gx, gy, GRASP_Z, yaw)
        _move(robot, gx, gy, APPROACH_Z, yaw, 1.0)
        return {"held": False, "finger_width": width, "x": gx, "y": gy, "yaw": yaw}
    _move(robot, gx, gy, LIFT_Z, yaw, -1.0, max_lin=0.008)
    _hold(robot, 8, -1.0, gx, gy, LIFT_Z, yaw)
    width = _width(robot)
    return {"held": bool(width > 0.015), "finger_width": width, "x": gx, "y": gy, "yaw": yaw,
            "descents": descents, "steps": steps}


def act_place(robot, x, y, yaw):
    """Lower the held container back onto the table at (x, y), open the gripper and rise to 15 cm."""
    _move(robot, x, y, PLACE_Z, yaw, -1.0, tol=0.004, max_lin=0.008)
    _hold(robot, 12, 1.0, x, y, PLACE_Z, yaw)
    _move(robot, x, y, SAFE_Z + 0.04, yaw, 1.0)
    return {"placed": True, "tcp": [float(v) for v in _pose(robot)]}

"""Motion helpers and act_* tools (absolute world TCP targets, gripper -1 close / +1 open)."""

ROLL = math.pi
PITCH = 0.0
TRAVEL_Z = 0.13        # free travel height over containers (tops at ~0.073)
LIFT_Z = 0.175         # TCP height a picked container is lifted to (counts as picked above ~0.16)
GRASP_Z = 0.064        # TCP height when closing on a container
PLACE_Z = 0.068        # TCP height when releasing a container back on the table
PRESS_Z = 0.008        # commanded press depth; contact stops the TCP near 0.025
FAST = 0.02            # metres per control step in free space
SLOW = 0.012           # metres per control step near objects
MAX_ANG = 0.08         # radians per control step
PRESS_LIN = 0.03       # metres per control step while travelling to/between/from the buttons


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _pose(robot):
    return np.asarray(robot.now().tcp, dtype=np.float64)


def _width(robot):
    return float(np.sum(robot.now().fingers))


def _move(robot, x, y, z, yaw, grip, tol=0.004, settle=12, max_lin=FAST):
    """Interpolated straight-line motion to (x,y,z,yaw); returns final tcp."""
    p = _pose(robot)
    start = p[:3].copy()
    yaw0 = float(p[5])
    dyaw = _wrap(yaw - yaw0)
    goal = np.array([x, y, z], dtype=np.float64)
    dist = float(np.linalg.norm(goal - start))
    n = max(1, int(math.ceil(max(dist / max_lin, abs(dyaw) / MAX_ANG))))
    for k in range(1, n + 1):
        s = k / n
        q = start + s * (goal - start)
        robot.step(q[0], q[1], q[2], ROLL, PITCH, _wrap(yaw0 + s * dyaw), grip)
    for _ in range(settle):
        p = _pose(robot)
        if np.linalg.norm(p[:3] - goal) < tol:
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


def _depth_change(a, b):
    a = np.asarray(a, dtype=np.int32)
    b = np.asarray(b, dtype=np.int32)
    return int((np.abs(a - b) > 8).sum())


def act_hover_wait(robot, x, y, z=0.42, max_steps=300, min_steps=5, quiet=12):
    """Move (gripper closed) to a high hover pose out of the front camera's view, from which the wrist
    camera sees the table, and hold there while the containers shuffle. Stops once at least `min_steps` steps were taken and the front depth
    image has been unchanged for `quiet` consecutive held steps, or after `max_steps` steps."""
    p0 = len(robot.frames())
    _move(robot, x, y, z, 0.0, -1.0, tol=0.006, settle=8, max_lin=0.022)
    taken = len(robot.frames()) - p0
    prev = robot.now()
    still = 0
    moving_seen = 0
    while taken < max_steps:
        robot.step(x, y, z, ROLL, PITCH, 0.0, -1.0)
        taken += 1
        cur = robot.now()
        ch = _depth_change(cur.front_depth, prev.front_depth)
        if hasattr(cur, "wrist_depth"):
            ch += _depth_change(cur.wrist_depth, prev.wrist_depth)
        prev = cur
        if ch > 20:
            still = 0
            moving_seen += 1
        else:
            still += 1
        if taken >= min_steps and still >= quiet and (moving_seen > 0 or taken >= 3 * quiet):
            break
    return {"steps": taken, "still_frames": still, "moving_frames": moving_seen}


def act_press_buttons(robot, points, travel_z=0.085, return_to=None, hold=6):
    """Press each button cap at world [x, y] in `points` in order with the closed gripper: move straight to
    `travel_z` above it, push down until contact stalls the TCP, keep pushing for `hold` steps, rise.
    If `return_to` = [x, y, z] is given, finish by moving straight there."""
    res = []
    for pt in points:
        x, y = float(pt[0]), float(pt[1])
        _move(robot, x, y, travel_z, 0.0, -1.0, tol=0.008, settle=4, max_lin=PRESS_LIN)
        z = float(_pose(robot)[2])
        zmin = 1.0
        stall = 0
        prev = z
        for _ in range(40):
            z = max(PRESS_Z, z - 0.012)
            robot.step(x, y, z, ROLL, PITCH, 0.0, -1.0)
            cz = float(_pose(robot)[2])
            zmin = min(zmin, cz)
            if cz < 0.045 and abs(prev - cz) < 0.0015:
                stall += 1
            else:
                stall = 0
            prev = cz
            if stall >= 2:
                break
        # keep the cap pressed a few steps (a 3-step press stopped the shuffle in easy/medium episodes but
        # not in the hard one), then rise
        _hold(robot, int(hold), -1.0, x, y, z, 0.0)
        _move(robot, x, y, travel_z, 0.0, -1.0, tol=0.015, settle=0, max_lin=0.025)
        res.append(round(zmin, 4))
    if return_to is not None:
        _move(robot, float(return_to[0]), float(return_to[1]), float(return_to[2]), 0.0, -1.0,
              tol=0.01, settle=3, max_lin=PRESS_LIN)
    return {"pressed_min_z": res, "tcp": [float(v) for v in _pose(robot)], "steps": len(robot.frames())}


def act_hold(robot, steps=20):
    """Hold the current pose for `steps` control steps (gripper keeps its last command)."""
    f = robot.now()
    grip = 1.0 if float(np.sum(f.fingers)) > 0.06 else -1.0
    _hold(robot, int(steps), grip)
    return {"held": int(steps)}


def act_pick(robot, x, y, yaw, lift_z=LIFT_Z):
    """Grasp the container centred at world (x, y) with gripper yaw `yaw`: open while travelling at 13 cm,
    descend to the grasp height, close until the fingers stop, lift to `lift_z`. Returns finger width and
    whether something is held; on an empty grasp the gripper reopens and rises."""
    p = _pose(robot)
    if p[2] < TRAVEL_Z - 0.01:
        _move(robot, p[0], p[1], TRAVEL_Z, float(p[5]), 1.0, settle=2, tol=0.01)
    _move(robot, x, y, TRAVEL_Z, yaw, 1.0, tol=0.005, settle=8)
    while _width(robot) < 0.07 and len(robot.frames()) < 1400:
        robot.step(x, y, TRAVEL_Z, ROLL, PITCH, yaw, 1.0)
    _move(robot, x, y, GRASP_Z, yaw, 1.0, tol=0.003, settle=8, max_lin=SLOW)
    last = _width(robot)
    for k in range(16):
        robot.step(x, y, GRASP_Z, ROLL, PITCH, yaw, -1.0)
        w = _width(robot)
        if k >= 4 and abs(w - last) < 0.0005:
            break
        last = w
    width = _width(robot)
    if width < 0.01:
        _hold(robot, 6, 1.0, x, y, GRASP_Z, yaw)
        _move(robot, x, y, TRAVEL_Z, yaw, 1.0, settle=2, tol=0.01)
        return {"held": False, "finger_width": width}
    _move(robot, x, y, lift_z, yaw, -1.0, max_lin=0.015, settle=4, tol=0.006)
    _hold(robot, 2, -1.0, x, y, lift_z, yaw)
    width = _width(robot)
    return {"held": width > 0.01, "finger_width": width, "tcp": [float(v) for v in _pose(robot)]}


def act_place(robot, x, y, yaw, rise_z=TRAVEL_Z, then=None):
    """Lower the held container back onto the table at (x, y), open the gripper and rise to `rise_z`;
    if `then` = [x, y, z] is given, finish by moving there (e.g. back to the observation pose)."""
    _move(robot, x, y, PLACE_Z, yaw, -1.0, tol=0.004, settle=8, max_lin=0.015)
    for k in range(10):
        robot.step(x, y, PLACE_Z, ROLL, PITCH, yaw, 1.0)
        if k >= 3 and _width(robot) > 0.06:
            break
    _move(robot, x, y, float(rise_z), yaw, 1.0, settle=2, tol=0.01, max_lin=0.025)
    if then is not None:
        _move(robot, float(then[0]), float(then[1]), float(then[2]), 0.0, 1.0, settle=3, tol=0.01, max_lin=0.03)
    return {"placed": True, "tcp": [float(v) for v in _pose(robot)]}


def _blob_near(robot, est, radius=0.04, wrist_only=False):
    """Centre of container-top points within `radius` of `est`: fused front/wrist robot-masked points, or
    unmasked wrist points (for a low gripper looking straight down at its target)."""
    f = robot.now()
    if wrist_only:
        P = _cloud(f.wrist_depth, f.wrist_K, f.wrist_extrinsic)
        Wp, ok = P
        m = ok & (Wp[..., 2] > 0.05) & (Wp[..., 2] < 0.09)
        P = Wp[m][:, :2]
    else:
        P = _container_points(f)
    if len(P) == 0:
        return None
    d = np.hypot(P[:, 0] - est[0], P[:, 1] - est[1])
    Q = P[d < radius]
    if len(Q) < 25:
        return None
    return [float(Q[:, 0].mean()), float(Q[:, 1].mean())]


def _near_yaw(a, ref):
    """The yaw equivalent to `a` modulo pi/2 that is closest to `ref`."""
    q = math.pi / 2
    return ref + ((a - ref + q / 2) % q) - q / 2


def act_pick_moving(robot, x, y, vx=0.0, vy=0.0, yaw=0.0, lift_z=0.18, approach_z=0.16):
    """Pick a container that may still be moving (last seen at (x, y) with velocity (vx, vy) metres/step):
    fly towards where it is going while descending to `approach_z`, follow it using the depth cameras every
    step (yaw re-measured from above), descend when aligned, close while moving with it, lift to `lift_z`.
    Fast, to keep the arm short in front of the cameras. Returns whether something is held."""
    est = [float(x), float(y)]
    vel = [float(vx), float(vy)]
    p = _pose(robot)
    z0 = float(p[2])
    z = z0
    cy = float(p[5])
    gy = _near_yaw(float(yaw), cy)
    descending = False
    for k in range(90):
        est = [est[0] + vel[0], est[1] + vel[1]]
        p = _pose(robot)
        b = _blob_near(robot, est, wrist_only=p[2] < 0.2)
        if b is not None:
            nv = [b[0] - est[0] + vel[0], b[1] - est[1] + vel[1]]
            vel = [0.6 * vel[0] + 0.4 * nv[0], 0.6 * vel[1] + 0.4 * nv[1]]
            est = b
        if p[2] > 0.14 and k % 2 == 0:
            top = _container_top(robot.now(), est, cam="wrist")
            if top is not None and top["n"] >= 15 and math.hypot(top["x"] - est[0], top["y"] - est[1]) < 0.02:
                gy = _near_yaw(top["yaw"], cy)
        tx, ty = est[0] + 3 * vel[0], est[1] + 3 * vel[1]
        dist = math.hypot(p[0] - est[0] - vel[0], p[1] - est[1] - vel[1])
        if not descending:
            z = max(approach_z, min(z0, approach_z + 1.2 * dist))
            if dist < 0.018 and p[2] < approach_z + 0.02 and abs(_wrap(gy - cy)) < 0.2:
                descending = True
        if descending:
            if dist > 0.035:
                z = min(approach_z, z + 0.015)
                descending = z < approach_z
            else:
                z = max(GRASP_Z, z - 0.03)
        cy = cy + max(-MAX_ANG, min(MAX_ANG, _wrap(gy - cy)))
        dx, dy = tx - p[0], ty - p[1]
        n = math.hypot(dx, dy)
        lim = 0.035 if n > 0.06 else 0.02
        if n > lim:
            dx, dy = dx / n * lim, dy / n * lim
        robot.step(p[0] + dx, p[1] + dy, z, ROLL, PITCH, cy, 1.0)
        if descending and z <= GRASP_Z + 1e-6 and float(_pose(robot)[2]) < GRASP_Z + 0.006:
            break
    last = _width(robot)
    for k in range(12):
        est = [est[0] + vel[0], est[1] + vel[1]]
        robot.step(est[0] + vel[0], est[1] + vel[1], GRASP_Z, ROLL, PITCH, cy, -1.0)
        w = _width(robot)
        if k >= 4 and abs(w - last) < 0.0005:
            break
        last = w
    width = _width(robot)
    if width < 0.01:
        p = _pose(robot)
        _hold(robot, 3, 1.0, p[0], p[1], GRASP_Z, cy)
        _move(robot, p[0], p[1], approach_z + 0.05, cy, 1.0, settle=1, tol=0.015, max_lin=0.03)
        return {"held": False, "finger_width": width}
    p = _pose(robot)
    # a pick only counts once the container is lifted high enough (TCP ~0.16 m in the runs so far)
    _move(robot, p[0], p[1], lift_z, cy, -1.0, max_lin=0.02, settle=8, tol=0.004)
    width = _width(robot)
    return {"held": width > 0.01, "finger_width": width, "tcp": [float(v) for v in _pose(robot)]}


def act_lift(robot, z=0.25, steps=10):
    """Raise the TCP straight up to height `z` keeping the gripper closed (a held container stays held),
    then hold for `steps` steps."""
    p = _pose(robot)
    _move(robot, p[0], p[1], float(z), float(p[5]), -1.0, max_lin=0.015, settle=6, tol=0.005)
    _hold(robot, int(steps), -1.0)
    return {"tcp": [float(v) for v in _pose(robot)], "finger_width": _width(robot)}

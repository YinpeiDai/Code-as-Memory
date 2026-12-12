"""Motion helpers and act_* tools (absolute world TCP targets, gripper -1 close / +1 open)."""

ROLL = math.pi
PITCH = 0.0
SAFE_Z = 0.15          # travel height over buttons
HIGH_Z = 0.20          # hover height over still containers / lift height (expert lifts to 0.20-0.22)
HOVER_Z = 0.15         # hover height over a container that may still move (expert: 0.13-0.15)
STILL_N = 8            # frames the target must stay within 4 mm before descending
GRASP_Z = 0.062        # TCP height when closing on a container (expert: 0.061-0.064)
PLACE_Z = 0.068        # TCP height when releasing a container back on the table (expert 0.062-0.070)
PRESS_Z = 0.008        # commanded press depth; contact stops the TCP near 0.024
MAX_LIN = 0.010        # metres per control step
MAX_ANG = 0.06         # radians per control step
GRASP_OFF = (-0.005, -0.001)  # expert grasp TCP minus fitted box centre (wrist/front fit)


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _pose(robot):
    return np.asarray(robot.now().tcp, dtype=np.float64)


def _move(robot, x, y, z, yaw, grip, tol=0.004, settle=40, max_lin=MAX_LIN, cb=None):
    """Interpolated straight-line motion to (x,y,z,yaw); `cb(frame)` is called after every step."""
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
        if cb is not None:
            cb(robot.now())
    for _ in range(settle):
        p = _pose(robot)
        if np.linalg.norm(p[:3] - np.array([x, y, z])) < tol:
            break
        robot.step(x, y, z, ROLL, PITCH, yaw, grip)
        if cb is not None:
            cb(robot.now())
    return _pose(robot)


def _hold(robot, n, grip, x=None, y=None, z=None, yaw=None, cb=None):
    p = _pose(robot)
    x = p[0] if x is None else x
    y = p[1] if y is None else y
    z = p[2] if z is None else z
    yaw = p[5] if yaw is None else yaw
    for _ in range(n):
        robot.step(x, y, z, ROLL, PITCH, yaw, grip)
        if cb is not None:
            cb(robot.now())


def _grip_cmd(robot):
    return 1.0 if float(np.sum(robot.now().fingers)) > 0.06 else -1.0


def act_observe(robot, x, y, z, steps=50):
    """Move (gripper open) to the observation pose (x, y, z) with yaw 0 if not already there, then hold it
    for `steps` control steps so the cameras watch the containers without the arm in the way."""
    p = _pose(robot)
    if math.dist([float(p[0]), float(p[1]), float(p[2])], [x, y, z]) > 0.01:
        if p[2] < SAFE_Z - 0.01:
            _move(robot, p[0], p[1], SAFE_Z, float(p[5]), 1.0)
        _move(robot, x, y, z, 0.0, 1.0, max_lin=0.012)
    _hold(robot, int(steps), 1.0, x, y, z, 0.0)
    return {"observed": int(steps), "tcp": [float(v) for v in _pose(robot)]}


def act_press_button(robot, x, y):
    """Press the button whose cap centre is at world (x, y): travel at 15 cm with the gripper open,
    close the gripper, push down until contact stalls the TCP, then lift back to 15 cm (gripper stays closed)."""
    p = _pose(robot)
    if p[2] < SAFE_Z - 0.01:
        _move(robot, p[0], p[1], SAFE_Z, 0.0, _grip_cmd(robot))
    _move(robot, x, y, SAFE_Z, 0.0, _grip_cmd(robot), max_lin=0.012)
    _hold(robot, 12, -1.0, x, y, SAFE_Z, 0.0)
    zmin = 1.0
    z = SAFE_Z
    stall = 0
    prev = _pose(robot)[2]
    for _ in range(80):
        z = max(PRESS_Z, z - 0.008)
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
    _move(robot, x, y, SAFE_Z, 0.0, -1.0, max_lin=0.012)
    return {"pressed_min_z": zmin, "tcp": [float(v) for v in _pose(robot)]}


def act_hold(robot, steps=20):
    """Hold the current pose for `steps` control steps (gripper keeps its last command)."""
    _hold(robot, int(steps), _grip_cmd(robot))
    return {"held": int(steps)}


def _revealed(f, x, y):
    """Colour of a cube visible near (x, y) (after the container above it was lifted), or 'none'."""
    best = ("none", 0.05)
    for c in _cubes(f, []):
        d = math.hypot(c[1] - x, c[2] - y)
        if d < best[1]:
            best = (c[0], d)
    return best[0]


def act_pick(robot, tracks, occ, target, final=False, frozen=False, max_wait=360):
    """Grasp and lift the tracked container `target` (index into `tracks`, a list of [x, y, vx, vy, miss]).
    Unless `frozen` (containers stopped for good), keeps tracking every container while it moves: hovers 20 cm above the target, follows
    it until it has been still for several frames, aligns the gripper yaw with the box, descends, closes and
    lifts to 20 cm. Returns held, finger width, grasp x/y/yaw, the cube colour revealed below, and
    'not_ready' if the target never stopped moving within `max_wait` steps."""
    st = {"tracks": [list(map(float, r)) for r in tracks], "occ": occ, "held": -1}

    def cb(f):
        if frozen:
            return
        PP = _frame_points(f, st["occ"])
        st["tracks"] = _track_update(st["tracks"], PP, st["held"], np.asarray(f.tcp, dtype=np.float64))

    p = _pose(robot)
    if p[2] < SAFE_Z - 0.01:
        _move(robot, p[0], p[1], SAFE_Z, float(p[5]), 1.0, cb=cb)
    hz = HIGH_Z if frozen else HOVER_Z
    # approach: go above the target; while it moves keep a fixed hover point and only re-target when the
    # target has left it (chasing every centroid wobble makes the arm's occlusion feed back into the track)
    yaw = float(_pose(robot)[5])
    r = st["tracks"][target]
    aim = [r[0], r[1]]
    hist = []
    waited = 0
    ready = False
    for i in range(max_wait):
        r = st["tracks"][target]
        if math.hypot(r[0] - aim[0], r[1] - aim[1]) > 0.015:
            aim = [r[0], r[1]]
        p = _pose(robot)
        d = np.array([aim[0], aim[1], hz]) - p[:3]
        dist = float(np.linalg.norm(d))
        q = p[:3] + (d if dist < MAX_LIN else d * (MAX_LIN / dist))
        robot.step(q[0], q[1], q[2], ROLL, PITCH, yaw, 1.0)
        cb(robot.now())
        waited += 1
        r = st["tracks"][target]
        hist.append([r[0], r[1]])
        hist = hist[-STILL_N:]
        moved = math.hypot(hist[-1][0] - hist[0][0], hist[-1][1] - hist[0][1]) if len(hist) == STILL_N else 1.0
        tcp = robot.now().tcp
        near = math.hypot(float(tcp[0]) - r[0], float(tcp[1]) - r[1]) < 0.012
        if (frozen or (moved < 0.004 and r[4] == 0)) and near and abs(float(tcp[2]) - hz) < 0.01:
            ready = True
            break
    r = st["tracks"][target]
    if not ready:
        return {"held": False, "not_ready": True, "waited": waited, "x": r[0], "y": r[1]}
    # fit the box (wrist camera looks straight down from here) for yaw and a refined centre
    f = robot.now()
    P = np.concatenate([_scene_points(f, "wrist"), _scene_points(f, "front")], 0)
    box = _box_yaw(P, [r[0], r[1]])
    gx, gy, byaw = r[0], r[1], 0.0
    if box is not None and math.hypot(box["x"] - r[0], box["y"] - r[1]) < 0.02:
        gx = 0.5 * (r[0] + box["x"] + GRASP_OFF[0])
        gy = 0.5 * (r[1] + box["y"] + GRASP_OFF[1])
        byaw = box["yaw"]
    gyaw = _wrap(-byaw)
    _move(robot, gx, gy, hz, gyaw, 1.0, tol=0.003, settle=20, cb=cb)
    # re-centre on the latest estimate and descend
    r = st["tracks"][target]
    if math.hypot(r[0] - gx, r[1] - gy) > 0.012:
        gx, gy = r[0], r[1]
    if not frozen:
        # the target may start moving again: follow it while the hand is still above it
        r0 = list(st["tracks"][target][:2])
        for _ in range(12):
            if float(_pose(robot)[2]) <= 0.11:
                break
            r = st["tracks"][target]
            p = _pose(robot)
            dx, dy = r[0] - r0[0], r[1] - r0[1]
            r0 = [r0[0] + dx, r0[1] + dy]
            dd = math.hypot(dx, dy)
            if r[4] == 0 and dd < 0.012:
                gx, gy = gx + dx, gy + dy
            robot.step(gx, gy, float(p[2]) - 0.01, ROLL, PITCH, gyaw, 1.0)
            cb(robot.now())
    end = _move(robot, gx, gy, GRASP_Z, gyaw, 1.0, tol=0.003, max_lin=0.009, settle=15, cb=cb)
    if float(end[2]) > GRASP_Z + 0.012:
        # blocked above the grasp height (finger on a box top): back off and report
        _move(robot, gx, gy, hz, gyaw, 1.0, cb=cb)
        return {"held": False, "blocked": True, "z": float(end[2]), "x": gx, "y": gy, "yaw": gyaw}
    st["held"] = target
    _hold(robot, 15, -1.0, gx, gy, GRASP_Z, gyaw, cb=cb)
    width = float(np.sum(robot.now().fingers))
    if width < 0.01:
        st["held"] = -1
        _hold(robot, 10, 1.0, gx, gy, GRASP_Z, gyaw, cb=cb)
        _move(robot, gx, gy, HIGH_Z, gyaw, 1.0, cb=cb)
        return {"held": False, "finger_width": width, "x": gx, "y": gy, "yaw": gyaw}
    _move(robot, gx, gy, HIGH_Z, gyaw, -1.0, max_lin=0.008, cb=cb)
    _hold(robot, 10, -1.0, gx, gy, HIGH_Z, gyaw, cb=cb)
    width = float(np.sum(robot.now().fingers))
    seen = _revealed(robot.now(), gx, gy)
    return {"held": width > 0.01, "finger_width": width, "x": gx, "y": gy, "yaw": gyaw,
            "revealed": seen, "waited": waited}


def act_place(robot, x, y, yaw):
    """Lower the held container back onto the table at (x, y), open the gripper and rise to 20 cm."""
    _move(robot, x, y, PLACE_Z, yaw, -1.0, tol=0.004, max_lin=0.008)
    _hold(robot, 12, 1.0, x, y, PLACE_Z, yaw)
    _move(robot, x, y, HIGH_Z, yaw, 1.0)
    return {"placed": True, "tcp": [float(v) for v in _pose(robot)]}

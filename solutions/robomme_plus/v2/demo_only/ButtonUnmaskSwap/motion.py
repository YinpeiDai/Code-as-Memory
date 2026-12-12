"""Motion helpers and act_* tools (absolute world TCP targets, gripper -1 close / +1 open)."""

ROLL = math.pi
PITCH = 0.0
SAFE_Z = 0.30          # travel height over the buttons (expert used 0.15; higher keeps the wrist camera's wide view)
TRAVEL_Z = 0.20        # travel / approach height over containers (expert: 0.20)
GRASP_Z = 0.062        # TCP height when closing on a container top (expert: 0.061-0.063)
PLACE_Z = 0.068        # TCP height when releasing a container on the table (expert: 0.063-0.070)
LIFT_Z = 0.20          # lift height after a grasp (expert: ~0.20)
MAX_LIN = 0.011        # metres per control step for interpolated moves
MAX_ANG = 0.06         # radians per control step
OBST_MARGIN = 0.07
TOP_BIAS = (-0.006, -0.001)    # expert grasp TCP minus detected top-face centre (6 easy/medium grasps)
TRACK_BIAS = (-0.010, 0.0)     # expert grasp TCP minus de-biased tracked centroid (6 easy/medium grasps)


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _pose(robot):
    return np.asarray(robot.now().tcp, dtype=np.float64)


def _grip_now(robot):
    fs = float(np.sum(np.asarray(robot.now().fingers, dtype=np.float64)))
    return 1.0 if fs > 0.06 else -1.0


def _yaw_choice(a, ref=0.0):
    """Equivalent (mod pi/2) of a square's yaw closest to ref, kept within (-pi/4 - 0.2, pi/4 + 0.2)."""
    best = None
    for m in range(-4, 5):
        b = a + m * math.pi / 2
        if abs(b) > math.pi / 4 + 0.2:
            continue
        if best is None or abs(_wrap(b - ref)) < abs(_wrap(best - ref)):
            best = b
    return 0.0 if best is None else best


def _move(robot, x, y, z, yaw, grip, tol=0.004, settle=30, max_lin=MAX_LIN):
    """Interpolated straight-line motion to (x, y, z, yaw); returns the final measured tcp."""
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
    for _ in range(int(n)):
        robot.step(x, y, z, ROLL, PITCH, yaw, grip)


def _seg_hits_box(a, b, box, margin):
    """Whether the XY segment a->b passes within `margin` of the box [x0, x1, y0, y1, ...]."""
    for i in range(21):
        s = i / 20.0
        x = a[0] + s * (b[0] - a[0])
        y = a[1] + s * (b[1] - a[1])
        if box[0] - margin < x < box[1] + margin and box[2] - margin < y < box[3] + margin:
            return True
    return False


def _travel(robot, x, y, z, yaw, grip, boxes, max_lin=MAX_LIN):
    """Horizontal travel at height z to (x, y), detouring on the robot side of tall static obstacles."""
    p = _pose(robot)
    a = [float(p[0]), float(p[1])]
    for box in boxes or []:
        if len(box) >= 5 and box[4] > z - 0.12 and _seg_hits_box(a, [x, y], box, OBST_MARGIN):
            xs = box[0] - OBST_MARGIN - 0.03
            if a[0] > xs:
                _move(robot, xs, a[1], z, float(_pose(robot)[5]), grip, max_lin=max_lin, settle=0)
            _move(robot, xs, y, z, yaw, grip, max_lin=max_lin, settle=0)
            break
    return _move(robot, x, y, z, yaw, grip, max_lin=max_lin)


def act_press_button(robot, x, y, cap_z=0.034, boxes=None):
    """Press the button whose cap centre is at world (x, y), cap top height cap_z: travel at 30 cm (wide wrist
    view), close the gripper, push down until contact stalls the TCP about 1 cm below the cap top, rise to 30 cm."""
    p = _pose(robot)
    if p[2] < SAFE_Z - 0.01:
        _move(robot, p[0], p[1], SAFE_Z, float(p[5]), _grip_now(robot), settle=0)
    _travel(robot, x, y, SAFE_Z, 0.0, -1.0, boxes)
    _hold(robot, 6, -1.0, x, y, SAFE_Z, 0.0)
    _move(robot, x, y, cap_z + 0.03, 0.0, -1.0, settle=4, max_lin=0.013)
    z = float(_pose(robot)[2])
    zmin = z
    stall = 0
    prev = z
    target = cap_z - 0.027
    for _ in range(60):
        z = max(target, z - 0.005)
        robot.step(x, y, z, ROLL, PITCH, 0.0, -1.0)
        cz = float(_pose(robot)[2])
        zmin = min(zmin, cz)
        if cz < cap_z + 0.002 and abs(prev - cz) < 0.0006:
            stall += 1
        else:
            stall = 0
        prev = cz
        if stall >= 4 or cz < cap_z - 0.014:
            break
    _hold(robot, 4, -1.0, x, y, z, 0.0)
    _move(robot, x, y, SAFE_Z, 0.0, -1.0, settle=0, max_lin=0.014)
    return {"pressed_min_z": zmin, "cap_z": cap_z, "tcp": [float(v) for v in _pose(robot)]}


def act_watch(robot, x, y, z, steps=15, boxes=None):
    """Move (gripper open) to the viewing pose (x, y, z) and hold it for `steps` control steps so both
    cameras keep observing the moving containers."""
    p = _pose(robot)
    if p[2] < z - 0.02:
        _move(robot, p[0], p[1], z, float(p[5]), 1.0, settle=0)
    p = _pose(robot)
    if math.hypot(p[0] - x, p[1] - y) > 0.01 or abs(p[2] - z) > 0.01:
        _travel(robot, x, y, z, 0.0, 1.0, boxes)
    _hold(robot, int(steps), 1.0, x, y, z, 0.0)
    return {"watched": int(steps), "tcp": [float(v) for v in _pose(robot)]}


def act_hold(robot, steps=20):
    """Hold the current pose for `steps` control steps, keeping the gripper state."""
    _hold(robot, int(steps), _grip_now(robot))
    return {"held_steps": int(steps)}


def _follow(robot, C, V, M, seen, boxes):
    """Run the tracker on the frames this action produced since index `seen`."""
    fr = robot.frames()
    for f in fr[seen:]:
        P = _band_points(f, boxes, False, True)
        C, V, M = _track(f, P, C, V, M, None, boxes)
        C = [[float(a), float(b)] for a, b in C]
        V = [[float(a), float(b)] for a, b in V]
    return C, V, M, len(fr)


def act_pick(robot, tracks, vels, miss, k, boxes=None, color="", final=False):
    """Closed-loop grasp of tracked container k (tracks/vels/miss: the tracker state from memory).

    Every control step re-tracks all containers on the new frame and servoes over container k at 20 cm,
    descends while following it, closes at the grasp height, then lifts to 20 cm while looking at the table
    spot under it for the revealed cube colour. Returns held, finger width, grasp pose and revealed colours."""
    C = [list(c) for c in tracks]
    V = [list(v) for v in vels]
    M = [int(m) for m in miss]
    boxes = boxes or []
    seen = 0

    p = _pose(robot)
    if p[2] < TRAVEL_Z - 0.03:
        _move(robot, p[0], p[1], TRAVEL_Z, float(p[5]), 1.0, settle=0)
    C, V, M, seen = _follow(robot, C, V, M, seen, boxes)
    tgt = C[k]
    yaw = _yaw_choice(_container_yaw(robot.now(), tgt) or 0.0, float(_pose(robot)[5]))
    _travel(robot, tgt[0] + V[k][0] * 8, tgt[1] + V[k][1] * 8, TRAVEL_Z, yaw, 1.0, boxes, max_lin=0.012)
    C, V, M, seen = _follow(robot, C, V, M, seen, boxes)
    # servo over the target, then descend while following it
    z_cmd = float(_pose(robot)[2])
    cmd_yaw = float(_pose(robot)[5])
    phase = "approach"
    steps = 0
    good = 0
    lock = None
    converged = False
    while steps < 320:
        steps += 1
        tcp = _pose(robot)
        vx, vy = V[k][0], V[k][1]
        moving = math.hypot(vx, vy) > 0.0015
        tx = C[k][0] + TRACK_BIAS[0] + vx * 3
        ty = C[k][1] + TRACK_BIAS[1] + vy * 3
        if tcp[2] > 0.11:
            top = _container_top(robot.now(), C[k])
            if top is not None and math.hypot(top[0] - C[k][0], top[1] - C[k][1]) < 0.03:
                tx = top[0] + TOP_BIAS[0] + vx * 3
                ty = top[1] + TOP_BIAS[1] + vy * 3
                yaw = _yaw_choice(top[2], cmd_yaw)
            lock = [tx, ty]
        elif lock is not None and not moving:
            tx, ty = lock[0], lock[1]
        err = math.hypot(tx - tcp[0], ty - tcp[1])
        if phase == "approach":
            z_cmd = max(z_cmd - 0.008, TRAVEL_Z) if z_cmd > TRAVEL_Z else TRAVEL_Z
            good = good + 1 if err < 0.012 else 0
            if good >= 3 or steps > 80:
                phase = "descend"
        elif phase == "descend":
            calm = math.hypot(vx, vy) < 0.002 or steps > 160
            if err < 0.02 and (calm or tcp[2] < 0.11):
                z_cmd = max(GRASP_Z, z_cmd - 0.008)
            elif err > 0.04 and z_cmd < 0.13:
                z_cmd = min(TRAVEL_Z, z_cmd + 0.008)
            if tcp[2] < GRASP_Z + 0.005 and err < 0.015:
                converged = True
                break
        dx, dy = tx - tcp[0], ty - tcp[1]
        dd = math.hypot(dx, dy)
        lim = 0.02
        if dd > lim:
            dx, dy = dx * lim / dd, dy * lim / dd
        cmd_yaw = cmd_yaw + max(-MAX_ANG, min(MAX_ANG, _wrap(yaw - cmd_yaw)))
        robot.step(tcp[0] + dx, tcp[1] + dy, z_cmd, ROLL, PITCH, cmd_yaw, 1.0)
        C, V, M, seen = _follow(robot, C, V, M, seen, boxes)
    tcp = _pose(robot)
    gx, gy = float(tcp[0]), float(tcp[1])
    if not converged and (tcp[2] > 0.10 or err > 0.025):
        _move(robot, gx, gy, TRAVEL_Z, cmd_yaw, 1.0, settle=0)
        return {"held": False, "reason": "target not reached", "grasp": [gx, gy, cmd_yaw], "k": int(k),
                "target": [float(C[k][0]), float(C[k][1])]}
    if tcp[2] > GRASP_Z + 0.02:
        _move(robot, gx, gy, GRASP_Z, cmd_yaw, 1.0, tol=0.003, settle=10, max_lin=0.006)
        tcp = _pose(robot)
        gx, gy = float(tcp[0]), float(tcp[1])
    _hold(robot, 14, -1.0, gx, gy, GRASP_Z, cmd_yaw)
    width = float(np.sum(np.asarray(robot.now().fingers, dtype=np.float64)))
    if width < 0.006:
        _hold(robot, 10, 1.0, gx, gy, GRASP_Z, cmd_yaw)
        _move(robot, gx, gy, TRAVEL_Z, cmd_yaw, 1.0, settle=0)
        return {"held": False, "finger_width": width, "grasp": [gx, gy, cmd_yaw], "k": int(k)}
    counts = {}
    z = GRASP_Z
    while z < LIFT_Z - 1e-6:
        z = min(LIFT_Z, z + 0.008)
        robot.step(gx, gy, z, ROLL, PITCH, cmd_yaw, -1.0)
        if z > 0.13:
            for c, n in _revealed(robot.now(), gx, gy, boxes).items():
                counts[c] = counts.get(c, 0) + n
    for _ in range(6):
        robot.step(gx, gy, LIFT_Z, ROLL, PITCH, cmd_yaw, -1.0)
        for c, n in _revealed(robot.now(), gx, gy, boxes).items():
            counts[c] = counts.get(c, 0) + n
    width = float(np.sum(np.asarray(robot.now().fingers, dtype=np.float64)))
    best = "none"
    if counts:
        bc = max(counts, key=lambda c: counts[c])
        if counts[bc] >= 15:
            best = bc
    return {"held": width > 0.006, "finger_width": width, "grasp": [gx, gy, cmd_yaw], "k": int(k),
            "revealed": best, "counts": counts}


def act_place(robot, x, y, yaw, boxes=None):
    """Carry the held container to (x, y) at 20 cm, lower it onto the table, open the gripper, rise to 20 cm."""
    p = _pose(robot)
    if p[2] < TRAVEL_Z - 0.03:
        _move(robot, p[0], p[1], TRAVEL_Z, float(p[5]), -1.0, settle=0)
    _travel(robot, x, y, TRAVEL_Z, yaw, -1.0, boxes)
    _move(robot, x, y, PLACE_Z, yaw, -1.0, tol=0.004, settle=10, max_lin=0.008)
    _hold(robot, 12, 1.0, x, y, PLACE_Z, yaw)
    _move(robot, x, y, TRAVEL_Z, yaw, 1.0, settle=0)
    return {"placed": True, "tcp": [float(v) for v in _pose(robot)]}

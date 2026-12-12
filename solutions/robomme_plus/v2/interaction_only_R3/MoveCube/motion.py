"""Motion primitives: interpolated absolute TCP moves and gripper actuation."""


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _tcp(robot):
    return [float(v) for v in robot.now().tcp]


def _fing(robot):
    return [float(v) for v in robot.now().fingers]


def _move(robot, target, grip, lin_step, rot_step, settle=6, tol=0.004):
    """Interpolate from the last commanded pose to target (x,y,z,roll,pitch,yaw); yaw unwrapped by caller."""
    cur = _tcp(robot)
    # measured yaw may carry 2pi offsets; use the representative nearest the commanded target
    cy = target[5] + _wrap(cur[5] - target[5])
    start = [cur[0], cur[1], cur[2], target[3], cur[4], cy]
    # keep roll as commanded (avoid +-pi flip); yaw interpolated along given (unwrapped) target
    dy = target[5] - start[5]
    dpos = [target[i] - start[i] for i in range(3)]
    dist = math.sqrt(sum(d * d for d in dpos))
    dp = target[4] - start[4]
    n = int(max(1, math.ceil(dist / lin_step), math.ceil(abs(dy) / rot_step), math.ceil(abs(dp) / rot_step)))
    for k in range(1, n + 1):
        t = k / n
        robot.step(start[0] + dpos[0] * t, start[1] + dpos[1] * t, start[2] + dpos[2] * t,
                   target[3], start[4] + dp * t, start[5] + dy * t, grip)
    yaw_end = start[5] + dy
    for _ in range(settle):
        c = _tcp(robot)
        e = math.sqrt(sum((c[i] - target[i]) ** 2 for i in range(3)))
        if e < tol:
            break
        robot.step(target[0], target[1], target[2], target[3], target[4], yaw_end, grip)
    return n


def act_path(robot, waypoints, grip=1.0, lin_step=0.01, rot_step=0.06, settle=8):
    """Move through absolute TCP waypoints [[x,y,z,roll,pitch,yaw],...] with fixed gripper (+1 open, -1 closed).
    Returns final measured tcp, fingers and total step count."""
    steps = 0
    for wp in waypoints:
        steps += _move(robot, [float(v) for v in wp], float(grip), lin_step, rot_step, settle)
    return {"tcp": [round(v, 4) for v in _tcp(robot)], "fingers": [round(v, 4) for v in _fing(robot)], "steps": steps}


def act_gripper(robot, grip=-1.0, steps=12):
    """Hold the current pose and command the gripper (+1 open, -1 close) for some steps; returns finger widths."""
    c = _tcp(robot)
    for _ in range(steps):
        robot.step(c[0], c[1], c[2], c[3], c[4], c[5], float(grip))
    return {"tcp": [round(v, 4) for v in _tcp(robot)], "fingers": [round(v, 4) for v in _fing(robot)]}


def act_replay(robot, traj, lin_step=0.005, rot_step=0.05, grip_hold=8):
    """Follow a re-targeted trajectory [[x,y,z,pitch,yaw,grip],...] (yaw continuous/unwrapped), at least one
    step per waypoint, holding extra steps when the gripper command changes. Returns final tcp/fingers."""
    cur = _tcp(robot)
    prev = [cur[0], cur[1], cur[2], cur[4], traj[0][4] + _wrap(cur[5] - traj[0][4]), traj[0][5]]
    steps = 0
    for w in traj:
        w = [float(v) for v in w]
        d = math.sqrt(sum((w[i] - prev[i]) ** 2 for i in range(3)))
        n = int(max(1, math.ceil(d / lin_step), math.ceil(abs(w[4] - prev[4]) / rot_step),
                    math.ceil(abs(w[3] - prev[3]) / rot_step)))
        for k in range(1, n + 1):
            t = k / n
            robot.step(prev[0] + (w[0] - prev[0]) * t, prev[1] + (w[1] - prev[1]) * t, prev[2] + (w[2] - prev[2]) * t,
                       -math.pi, prev[3] + (w[3] - prev[3]) * t, prev[4] + (w[4] - prev[4]) * t, w[5])
            steps += 1
        if w[5] != prev[5]:
            for _ in range(grip_hold):
                robot.step(w[0], w[1], w[2], -math.pi, w[3], w[4], w[5])
                steps += 1
        prev = w
    return {"tcp": [round(v, 4) for v in _tcp(robot)], "fingers": [round(v, 4) for v in _fing(robot)], "steps": steps}

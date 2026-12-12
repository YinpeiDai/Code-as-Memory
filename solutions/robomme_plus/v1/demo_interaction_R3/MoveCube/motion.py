"""Act tools: gradual absolute TCP motion with measured feedback."""

ROLL = math.pi
PITCH = 0.0


def _unwrap_near(a, ref):
    return ref + ((a - ref + math.pi) % (2 * math.pi) - math.pi)


def _go(robot, path, grip, yaw_ref, settle=6):
    """Follow waypoints [x,y,z,yaw,speed] from the measured pose; returns the last commanded yaw."""
    f = robot.now()
    tcp = np.asarray(f.tcp, dtype=float)
    cur = [float(tcp[0]), float(tcp[1]), float(tcp[2])]
    yaw = _unwrap_near(float(tcp[5]), float(yaw_ref))
    for wp in path:
        x, y, z, yw, v = [float(q) for q in wp[:5]]
        dist = math.sqrt((x - cur[0]) ** 2 + (y - cur[1]) ** 2 + (z - cur[2]) ** 2)
        n = max(1, int(math.ceil(dist / max(v, 1e-4))), int(math.ceil(abs(yw - yaw) / 0.06)))
        for i in range(1, n + 1):
            t = i / n
            robot.step(cur[0] + (x - cur[0]) * t, cur[1] + (y - cur[1]) * t, cur[2] + (z - cur[2]) * t,
                       ROLL, PITCH, yaw + (yw - yaw) * t, grip)
        cur = [x, y, z]
        yaw = yw
        conv = int(wp[5]) if len(wp) > 5 else 0
        for _ in range(conv):
            m = np.asarray(robot.now().tcp, dtype=float)
            ey = abs(_unwrap_near(float(m[5]), yaw) - yaw)
            ep = math.sqrt((m[0] - x) ** 2 + (m[1] - y) ** 2 + (m[2] - z) ** 2)
            if ep < 0.004 and ey < 0.03:
                break
            robot.step(x, y, z, ROLL, PITCH, yaw, grip)
    for _ in range(settle):
        robot.step(cur[0], cur[1], cur[2], ROLL, PITCH, yaw, grip)
    return yaw


def _report(robot, yaw):
    f = robot.now()
    tcp = [round(float(q), 4) for q in np.asarray(f.tcp, dtype=float)]
    fw = float(np.asarray(f.fingers, dtype=float).mean())
    out = {"tcp": tcp, "yaw_cmd": round(float(yaw), 4), "fingers": round(fw, 4)}
    cube, target = _cube_target(f)
    out["cube"] = None if cube is None else [round(q, 4) for q in cube[:3]]
    out["target"] = None if target is None else [round(q, 4) for q in target[:2]]
    return out


def act_move(robot, path, gripper=-1.0, yaw_ref=0.0, settle=6):
    """Move the TCP through waypoints [[x,y,z,yaw,max_step_m(,converge_steps)],...] (world, m/rad) holding the
    gripper command constant (-1 closed, +1 open). Returns measured TCP, finger width and the cube/target seen
    by the front camera afterwards."""
    yaw = _go(robot, path, gripper, yaw_ref, settle)
    return _report(robot, yaw)


def act_grasp(robot, x, y, z, yaw, yaw_ref=0.0, approach=0.12, lift=0.2):
    """Open, move above (x,y), descend to grasp height z with wrist yaw, close the gripper and lift by `lift`.
    Returns measured finger width (near zero means the grasp missed)."""
    f = robot.now()
    tcp = np.asarray(f.tcp, dtype=float)
    hz = max(float(tcp[2]), z + approach)
    yw = _go(robot, [[float(tcp[0]), float(tcp[1]), hz, yaw_ref, 0.012],
                     [x, y, hz, yaw, 0.012], [x, y, z + 0.03, yaw, 0.008], [x, y, z, yaw, 0.004]],
             1.0, yaw_ref, settle=4)
    for _ in range(14):
        robot.step(x, y, z, ROLL, PITCH, yw, -1.0)
    closed = float(np.asarray(robot.now().fingers, dtype=float).mean())
    yw = _go(robot, [[x, y, z + 0.03, yw, 0.004], [x, y, z + lift, yw, 0.010]], -1.0, yw, settle=3)
    out = _report(robot, yw)
    out["closed_width"] = round(closed, 4)
    return out


def act_release(robot, path, yaw_ref=0.0, wait=2, lift=0.15):
    """Carry the held object along waypoints [[x,y,z,yaw,max_step_m],...], open the gripper at the last one,
    then lift straight up by `lift`. Returns measured state afterwards."""
    yw = _go(robot, path, -1.0, yaw_ref, settle=3)
    f = robot.now()
    tcp = np.asarray(f.tcp, dtype=float)
    x, y, z = float(path[-1][0]), float(path[-1][1]), float(path[-1][2])
    for _ in range(wait):
        robot.step(x, y, z, ROLL, PITCH, yw, 1.0)
    yw = _go(robot, [[x, y, z + lift, yw, 0.025]], 1.0, yw, settle=2)
    for _ in range(40):
        robot.step(x, y, z + lift, ROLL, PITCH, yw, 1.0)
    return _report(robot, yw)


def act_wait(robot, steps=20, gripper=-1.0, yaw_ref=0.0):
    """Hold the current pose for `steps` native steps (lets objects settle). Returns measured state."""
    f = robot.now()
    tcp = np.asarray(f.tcp, dtype=float)
    yaw = _unwrap_near(float(tcp[5]), float(yaw_ref))
    for _ in range(int(steps)):
        robot.step(float(tcp[0]), float(tcp[1]), float(tcp[2]), ROLL, PITCH, yaw, gripper)
    return _report(robot, yaw)

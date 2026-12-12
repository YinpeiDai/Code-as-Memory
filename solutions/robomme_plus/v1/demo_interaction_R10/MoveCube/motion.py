"""Act tools: gradual absolute TCP motion with measured feedback."""

ROLL = math.pi
PITCH = 0.0


def _unwrap_near(a, ref):
    return ref + ((a - ref + math.pi) % (2 * math.pi) - math.pi)


def _go(robot, path, grip, yaw_ref, settle=6, errors=None):
    """Follow waypoints [x,y,z,yaw,speed(,converge)] from the measured pose; returns the last commanded yaw.
    A refused (unreachable) step raises inside robot.step; the motion stops there and the message is appended
    to `errors` so the policy can re-plan instead of repeating the penalised command."""
    if errors is None:
        errors = []
    try:
        return _go_raw(robot, path, grip, yaw_ref, settle)
    except Exception as e:  # MotionError (not terminal); EpisodeEnd is a BaseException and propagates
        errors.append(str(e)[:200])
        f = robot.now()
        return _unwrap_near(float(np.asarray(f.tcp, dtype=float)[5]), float(yaw_ref))


def _go_raw(robot, path, grip, yaw_ref, settle=6):
    f = robot.now()
    tcp = np.asarray(f.tcp, dtype=float)
    cur = [float(tcp[0]), float(tcp[1]), float(tcp[2])]
    yaw = _unwrap_near(float(tcp[5]), float(yaw_ref))
    for wp in path:
        x, y, z, yw, v = [float(q) for q in wp[:5]]
        wr = float(wp[6]) if len(wp) > 6 else 0.06
        dist = math.sqrt((x - cur[0]) ** 2 + (y - cur[1]) ** 2 + (z - cur[2]) ** 2)
        n = max(1, int(math.ceil(dist / max(v, 1e-4))), int(math.ceil(abs(yw - yaw) / max(wr, 1e-3))))
        lag = 0
        for i in range(1, n + 1):
            t = i / n
            cz = cur[2] + (z - cur[2]) * t
            robot.step(cur[0] + (x - cur[0]) * t, cur[1] + (y - cur[1]) * t, cz,
                       ROLL, PITCH, yaw + (yw - yaw) * t, grip)
            mz = float(np.asarray(robot.now().tcp, dtype=float)[2])
            lag = lag + 1 if mz > cz + 0.02 else 0
            if lag >= 6:
                # the held tool / fingers rest on something: stop instead of forcing it down
                raise RuntimeError("blocked: TCP z %.3f above commanded %.3f" % (mz, cz))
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


def _report(robot, yaw, errors=None):
    f = robot.now()
    tcp = [round(float(q), 4) for q in np.asarray(f.tcp, dtype=float)]
    fw = float(np.asarray(f.fingers, dtype=float).mean())
    out = {"tcp": tcp, "yaw_cmd": round(float(yaw), 4), "fingers": round(fw, 4)}
    if errors:
        out["motion_error"] = errors[0]
    cube, target = _cube_target(f)
    out["cube"] = None if cube is None else [round(q, 4) for q in cube[:3]]
    out["target"] = None if target is None else [round(q, 4) for q in target[:2]]
    return out


def act_move(robot, path, gripper=-1.0, yaw_ref=0.0, settle=6):
    """Move the TCP through waypoints [[x,y,z,yaw,max_step_m(,converge_steps(,max_yaw_step))],...] (world, m/rad) holding the
    gripper command constant (-1 closed, +1 open). Returns measured TCP, finger width and the cube/target seen
    by the front camera afterwards."""
    err = []
    yaw = _go(robot, path, gripper, yaw_ref, settle, err)
    return _report(robot, yaw, err)


def act_grasp(robot, x, y, z, yaw, yaw_ref=0.0, approach=0.12, lift=0.2):
    """Open, move (descending) to above (x,y) at z+approach with wrist yaw, descend to grasp height z, close the
    gripper and lift by `lift`. Returns measured finger width (near zero: missed; ~0.04: grasp not executed)."""
    err = []
    yw = _go(robot, [[x, y, z + approach, yaw, 0.012, 20], [x, y, z + 0.03, yaw, 0.008], [x, y, z, yaw, 0.004, 6]],
             1.0, yaw_ref, 4, err)
    if err:
        out = _report(robot, yw, err)
        out["closed_width"] = out["fingers"]
        return out
    stall_z = float(np.asarray(robot.now().tcp, dtype=float)[2])
    for _ in range(16):
        robot.step(x, y, z, ROLL, PITCH, yw, -1.0)
    closed = float(np.asarray(robot.now().fingers, dtype=float).mean())
    up = [[x, y, z + 0.03, yw, 0.004], [x, y, z + lift, yw, 0.010]] if lift > 0.03 else [[x, y, z + lift, yw, 0.004]]
    yw = _go(robot, up, -1.0, yw, 3, err)
    out = _report(robot, yw, err)
    out["closed_width"] = round(closed, 4)
    out["stall_z"] = round(stall_z, 4)
    return out


def act_release(robot, path, yaw_ref=0.0, wait=2, lift=0.15):
    """Carry the held object along waypoints [[x,y,z,yaw,max_step_m],...], open the gripper at the last one,
    then lift straight up by `lift`. Returns measured state afterwards."""
    err = []
    yw = _go(robot, path, -1.0, yaw_ref, 3, err)
    x, y, z = float(path[-1][0]), float(path[-1][1]), float(path[-1][2])
    if err:
        if "blocked" not in err[0]:
            return _report(robot, yw, err)
        # the held object already touches the support: release right here
        m = np.asarray(robot.now().tcp, dtype=float)
        x, y, z = float(m[0]), float(m[1]), float(m[2])
        err = []
    for _ in range(wait):
        robot.step(x, y, z, ROLL, PITCH, yw, 1.0)
    yw = _go(robot, [[x, y, z + lift, yw, 0.025]], 1.0, yw, 2, err)
    if not err:
        for _ in range(40):
            robot.step(x, y, z + lift, ROLL, PITCH, yw, 1.0)
    return _report(robot, yw, err)


def act_wait(robot, steps=20, gripper=-1.0, yaw_ref=0.0):
    """Hold the current pose for `steps` native steps (lets objects settle). Returns measured state."""
    f = robot.now()
    tcp = np.asarray(f.tcp, dtype=float)
    yaw = _unwrap_near(float(tcp[5]), float(yaw_ref))
    err = []
    yaw = _go(robot, [[float(tcp[0]), float(tcp[1]), float(tcp[2]), yaw, 0.01]], gripper, yaw, int(steps), err)
    return _report(robot, yaw, err)

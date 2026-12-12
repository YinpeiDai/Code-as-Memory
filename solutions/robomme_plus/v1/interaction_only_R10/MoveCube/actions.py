"""Action primitives: gradual absolute TCP moves, gripper actuation and holding."""


def _ang_diff(a, b):
    return (a - b + math.pi) % (2 * math.pi) - math.pi


def act_path(robot, waypoints):
    """Move through waypoints [x,y,z,roll,pitch,yaw,grip,speed(m/step),kind] by linear interpolation from the
    current measured pose; angles move at most 0.04 rad/step. Returns final pose and tracking error."""
    cur = np.asarray(robot.now().tcp, dtype=float)
    pose = [float(v) for v in cur]
    errs = []
    f_start = float(np.mean(np.asarray(robot.now().fingers, dtype=float)))
    for wp in waypoints:
        tgt = [float(v) for v in wp[:6]]
        grip = float(wp[6])
        speed = max(float(wp[7]), 0.0005)
        dpos = [tgt[i] - pose[i] for i in range(3)]
        dang = [_ang_diff(tgt[i], pose[i]) for i in range(3, 6)]
        dist = math.sqrt(sum(v * v for v in dpos))
        amax = max(abs(v) for v in dang)
        n = int(max(math.ceil(dist / speed), math.ceil(amax / 0.04), 1))
        for k in range(1, n + 1):
            a = k / float(n)
            cmd = [pose[i] + a * dpos[i] for i in range(3)] + [pose[3 + i] + a * dang[i] for i in range(3)]
            robot.step(*cmd, grip)
            m = np.asarray(robot.now().tcp, dtype=float)
            dev = float(np.linalg.norm(m[:3] - np.asarray(cmd[:3])))
            if dev > 0.06:
                return {"aborted": True, "deviation": round(dev, 3), "tcp": [round(float(v), 4) for v in m],
                        "steps": len(robot.frames())}
            fw = float(np.mean(np.asarray(robot.now().fingers, dtype=float)))
            if grip < 0 and f_start > 0.005 and fw < 0.002:
                return {"aborted": True, "lost_object": True, "tcp": [round(float(v), 4) for v in m],
                        "steps": len(robot.frames())}
        pose = [pose[i] + dpos[i] for i in range(3)] + [pose[3 + i] + dang[i] for i in range(3)]
        for k in range(25):
            m = np.asarray(robot.now().tcp, dtype=float)
            e = float(np.linalg.norm(m[:3] - np.asarray(pose[:3])))
            if e < 0.003:
                break
            robot.step(*pose, grip)
        m = np.asarray(robot.now().tcp, dtype=float)
        errs.append(round(float(np.linalg.norm(m[:3] - np.asarray(pose[:3]))), 4))
    m = robot.now()
    return {"tcp": [round(float(v), 4) for v in m.tcp], "errors": errs,
            "fingers": [round(float(v), 4) for v in m.fingers], "steps": len(robot.frames())}


def act_grip(robot, value, steps=20):
    """Hold the current measured pose and command the gripper (-1 close, +1 open) for `steps` steps."""
    tcp = [float(v) for v in robot.now().tcp]
    for k in range(int(steps)):
        robot.step(*tcp, float(value))
    m = robot.now()
    return {"fingers": [round(float(v), 4) for v in m.fingers], "tcp": [round(float(v), 4) for v in m.tcp]}


def act_hold(robot, steps=10, grip=None):
    """Hold the current pose for `steps` steps with gripper command `grip` (default: inferred from finger width:
    open if wider than 0.025 m per finger, else closed)."""
    m = robot.now()
    tcp = [float(v) for v in m.tcp]
    g = float(grip) if grip is not None else (1.0 if float(np.mean(np.asarray(m.fingers, dtype=float))) > 0.025 else -1.0)
    for k in range(int(steps)):
        robot.step(*tcp, g)
    return {"tcp": [round(float(v), 4) for v in robot.now().tcp]}

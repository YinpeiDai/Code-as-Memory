"""Motion helpers and act tools for SwingXtimes (absolute world TCP targets, gradual steps)."""

MAX_LIN = 0.008      # metres per control step (default)
CARRY_LIN = 0.011    # metres per step while carrying the cube between targets
FREE_LIN = 0.012     # metres per step for free-space moves with an empty gripper
MAX_YAW = 0.06       # radians per control step
ROLL = math.pi


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _tcp(robot):
    p = np.asarray(robot.now().tcp, dtype=float)
    return p


def _fingers(robot):
    f = np.asarray(robot.now().fingers, dtype=float)
    return float(np.sum(f))


def _goto(robot, x, y, z, yaw, grip, tol=0.004, max_steps=250, settle=40, speed=MAX_LIN, integ=0.3):
    """Move the TCP gradually along a straight line to (x,y,z,yaw); integral correction while settling."""
    goal = np.array([x, y, z], dtype=float)
    p = _tcp(robot)
    cmd = p[:3].copy()
    cyaw = float(p[5])
    steps = 0
    corr = np.zeros(3)
    while steps < max_steps:
        d = goal - cmd
        n = float(np.linalg.norm(d))
        if n > speed:
            cmd = cmd + d / n * speed
        else:
            cmd = goal.copy()
        dy = _wrap(yaw - cyaw)
        cyaw = cyaw + max(-MAX_YAW, min(MAX_YAW, dy))
        tgt = cmd + corr
        robot.step(float(tgt[0]), float(tgt[1]), float(tgt[2]), ROLL, 0.0, float(cyaw), grip)
        steps += 1
        if n <= speed and abs(_wrap(yaw - cyaw)) < 1e-6:
            p = _tcp(robot)
            err = goal - p[:3]
            if float(np.linalg.norm(err)) < tol:
                break
            settle -= 1
            if settle <= 0:
                break
            corr = np.clip(corr + integ * err, -0.02, 0.02)
    p = _tcp(robot)
    return {'steps': steps, 'tcp': [round(float(v), 4) for v in p[:3]],
            'err': round(float(np.linalg.norm(goal - p[:3])), 4)}


def _hold(robot, grip, n):
    p = _tcp(robot)
    for _ in range(n):
        robot.step(float(p[0]), float(p[1]), float(p[2]), ROLL, 0.0, float(p[5]), grip)


def act_move(robot, x, y, z, yaw=0.0, gripper=1.0, lift_first=False, safe_z=0.15):
    """Move the TCP gradually to world (x,y,z) with top-down orientation and yaw; gripper +1 open, -1 closed.
    lift_first raises to safe_z before travelling horizontally."""
    out = {}
    if lift_first:
        p = _tcp(robot)
        if p[2] < safe_z - 0.01:
            out['lift'] = _goto(robot, p[0], p[1], safe_z, p[5], gripper)
    out['move'] = _goto(robot, x, y, z, yaw, gripper, speed=FREE_LIN if gripper > 0 else MAX_LIN)
    out['fingers'] = round(_fingers(robot), 4)
    return out


def act_grasp(robot, x, y, yaw, grasp_z=0.02, hover_z=0.15):
    """Descend open onto a cube centred at (x,y) with the given yaw, close the gripper and lift to hover_z.
    Reports finger width sum; an empty grasp closes to about 0."""
    out = {}
    out['align'] = _goto(robot, x, y, hover_z, yaw, 1.0, max_steps=120)
    out['descend'] = _goto(robot, x, y, grasp_z, yaw, 1.0, tol=0.003, speed=0.006)
    _hold(robot, -1.0, 12)
    out['closed_fingers'] = round(_fingers(robot), 4)
    out['lift'] = _goto(robot, x, y, hover_z, yaw, -1.0, speed=0.006)
    f = _fingers(robot)
    out['fingers'] = round(f, 4)
    out['holding'] = bool(f > 0.012)
    return out


def act_carry(robot, x, y, z=0.10, yaw=0.0, avoid=None, max_steps=360, wait=20):
    """With the gripper closed on the cube, carry it over the target near (x,y) at height z. The target is tracked
    every step by geometry (thin disc in front/wrist depth), because targets slide away (~6 cm per axis) when
    approached. Finishes once the target shows the red activation ring for 3 frames with the TCP over it, or after
    `wait` settled steps without activation. Reports activation, the final target xy and steps."""
    goal = [float(x), float(y)]
    p = _tcp(robot)
    cmd = p[:3].copy()
    cyaw = float(p[5])
    corr = np.zeros(2)
    steps, act, near, lost, shift = 0, 0, 0, 0, 0.0
    red = 0.0
    while steps < max_steps:
        e = _track_target(robot.now(), goal, 0.10, avoid)
        if e is not None:
            sh = math.hypot(e['xy'][0] - goal[0], e['xy'][1] - goal[1])
            if sh < 0.15:
                if sh > 0.002:
                    shift += sh
                    goal = e['xy']
                if sh > 0.01:
                    near = 0
                    corr = np.zeros(2)
                red = e['red']
            lost = 0
        else:
            lost += 1
            red = 0.0
        g3 = np.array([goal[0], goal[1], z])
        d = g3 - cmd
        n = float(np.linalg.norm(d))
        cmd = cmd + d / n * CARRY_LIN if n > CARRY_LIN else g3
        cyaw = cyaw + max(-MAX_YAW, min(MAX_YAW, _wrap(yaw - cyaw)))
        robot.step(float(cmd[0] + corr[0]), float(cmd[1] + corr[1]), float(cmd[2]), ROLL, 0.0, float(cyaw), -1.0)
        steps += 1
        q = _tcp(robot)
        dxy = math.hypot(goal[0] - q[0], goal[1] - q[1])
        if red >= 0.2 and dxy < 0.03:
            act += 1
        if n <= CARRY_LIN:
            near += 1
            if dxy > 0.003:
                corr = np.clip(corr + 0.3 * np.array([goal[0] - q[0], goal[1] - q[1]]), -0.02, 0.02)
        if act >= 3 and dxy < 0.015:
            break
        if near >= wait:
            break
    q = _tcp(robot)
    f = _fingers(robot)
    return {'steps': steps, 'activated': bool(act >= 3), 'act_frames': act, 'target': [round(v, 4) for v in goal],
            'tcp': [round(float(v), 4) for v in q[:3]], 'tracked_shift': round(shift, 4), 'lost': lost,
            'fingers': round(f, 4), 'holding': bool(f > 0.012)}


def act_place(robot, x, y, yaw=0.0, place_z=0.05, hover_z=0.15, avoid=None):
    """Carry the held cube over the (tracked) target near (x,y), lower it to place_z, open the gripper and lift
    back to hover_z. Reports where the cube was released."""
    out = {}
    out['over'] = act_carry(robot, x, y, 0.10, yaw, avoid, max_steps=200, wait=8)
    x, y = out['over']['target'][0], out['over']['target'][1]
    out['lower'] = _goto(robot, x, y, place_z, yaw, -1.0, speed=0.005)
    _hold(robot, 1.0, 12)
    out['lift'] = _goto(robot, x, y, hover_z, yaw, 1.0, speed=0.006)
    out['fingers'] = round(_fingers(robot), 4)
    return out


def act_press(robot, x, y, press_z=0.007, hover_z=0.15):
    """Close the gripper above the button at (x,y), push straight down to press_z, then rise to hover_z."""
    out = {}
    p = _tcp(robot)
    if p[2] < hover_z - 0.01:
        out['lift'] = _goto(robot, p[0], p[1], hover_z, p[5], 1.0)
    out['over'] = _goto(robot, x, y, hover_z, 0.0, 1.0, speed=FREE_LIN)
    _hold(robot, -1.0, 10)
    out['down'] = _goto(robot, x, y, press_z, 0.0, -1.0, tol=0.004, speed=0.006, settle=15, integ=0.0)
    _hold(robot, -1.0, 5)
    out['up'] = _goto(robot, x, y, hover_z, 0.0, -1.0, speed=0.006)
    return out


def act_wait(robot, steps=5):
    """Hold the current pose (gripper state kept by sign of finger width) for a few steps."""
    p = _tcp(robot)
    g = 1.0 if _fingers(robot) > 0.07 else -1.0
    for _ in range(int(max(1, min(steps, 50)))):
        robot.step(float(p[0]), float(p[1]), float(p[2]), ROLL, 0.0, float(p[5]), g)
    return {'tcp': [round(float(v), 4) for v in _tcp(robot)[:3]]}

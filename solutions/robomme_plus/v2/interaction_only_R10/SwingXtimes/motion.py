"""Motion helpers and act tools for SwingXtimes (absolute world TCP targets, gradual steps)."""

MAX_LIN = 0.008      # metres per control step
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
    out['move'] = _goto(robot, x, y, z, yaw, gripper)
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


def _detour(p0, p1, avoid, clear=0.08):
    """Waypoint (xy) so the straight segment p0->p1 keeps `clear` metres from each xy in avoid; None if clear."""
    a = np.asarray(p0[:2], dtype=float)
    b = np.asarray(p1[:2], dtype=float)
    d = b - a
    L = float(np.linalg.norm(d))
    if L < 1e-6:
        return None
    u = d / L
    for q in (avoid or []):
        q = np.asarray(q[:2], dtype=float)
        if float(np.linalg.norm(q - a)) < 0.05 or float(np.linalg.norm(q - b)) < 0.05:
            continue  # leaving from / arriving at this point
        t = float(np.dot(q - a, u))
        if t <= 0.0 or t >= L:
            continue
        perp = (q - a) - t * u
        dist = float(np.linalg.norm(perp))
        if dist < clear:
            n = np.array([-u[1], u[0]]) if dist < 1e-6 else -perp / dist
            w = q + n * (clear + 0.02)
            return [float(w[0]), float(w[1])]
    return None


def act_carry(robot, x, y, z=0.10, yaw=0.0, visit_z=0.10, dwell=8, avoid=None, side=None, max_steps=500):
    """With the gripper closed on the cube, carry it over the target first estimated at (x,y) and hold it there
    (one target visit). Travels at height z (detouring around xy points in `avoid`), re-detects the target every
    2 steps with front/wrist depth and follows it if it slides away, then descends to visit_z and holds until the
    TCP has stayed within 6 mm of the latest target position for `dwell` steps. side ('right'/'left') lets the
    tracker re-find the target as the side-extreme blob if it is lost. Reports the final target xy."""
    out = {}
    p = _tcp(robot)
    if p[2] < z - 0.015:
        out['rise'] = _goto(robot, p[0], p[1], z, yaw, -1.0, settle=5)
        p = _tcp(robot)
    w = _detour(p, [x, y], avoid)
    if w is not None:
        out['via'] = _goto(robot, w[0], w[1], z, yaw, -1.0, tol=0.02, settle=2, speed=0.01)
    est = [float(x), float(y)]
    p = _tcp(robot)
    cmd = p[:3].copy()
    cyaw = float(p[5])
    corr = np.zeros(2)
    stable = 0
    moves = 0
    lost = 0
    steps = 0
    while steps < max_steps:
        if steps % 2 == 0:
            t = _track_target(robot.now(), est, side=side)
            if t is None:
                lost += 1
            else:
                if math.hypot(t['xy'][0] - est[0], t['xy'][1] - est[1]) > 0.012:
                    moves += 1
                    stable = 0
                est = [float(t['xy'][0]), float(t['xy'][1])]
        p = _tcp(robot)
        exy = math.hypot(est[0] - p[0], est[1] - p[1])
        gz = visit_z if exy < 0.02 else z
        goal = np.array([est[0], est[1], gz])
        d = goal - cmd
        n = float(np.linalg.norm(d))
        sp = 0.012 if exy > 0.04 else 0.006
        cmd = cmd + d / n * sp if n > sp else goal.copy()
        if n <= sp and exy < 0.03:
            corr = np.clip(corr + 0.3 * (np.array(est) - p[:2]), -0.02, 0.02)
        dy = _wrap(yaw - cyaw)
        cyaw = cyaw + max(-MAX_YAW, min(MAX_YAW, dy))
        robot.step(float(cmd[0] + corr[0]), float(cmd[1] + corr[1]), float(cmd[2]), ROLL, 0.0, float(cyaw), -1.0)
        steps += 1
        p = _tcp(robot)
        if math.hypot(est[0] - p[0], est[1] - p[1]) < 0.006 and abs(p[2] - visit_z) < 0.01:
            stable += 1
            if stable >= dwell:
                break
        else:
            stable = 0
    p = _tcp(robot)
    f = _fingers(robot)
    out.update({'steps': steps, 'target': [round(est[0], 4), round(est[1], 4)], 'moves': moves, 'lost': lost,
                'stable': stable, 'tcp': [round(float(v), 4) for v in p[:3]], 'fingers': round(f, 4),
                'holding': bool(f > 0.012)})
    return out


def act_place(robot, x, y, yaw=0.0, place_z=0.05, hover_z=0.15):
    """Lower the held cube over (x,y) to place_z, open the gripper and lift back to hover_z."""
    out = {}
    out['over'] = _goto(robot, x, y, 0.10, yaw, -1.0)
    out['lower'] = _goto(robot, x, y, place_z, yaw, -1.0, speed=0.005)
    _hold(robot, 1.0, 12)
    out['lift'] = _goto(robot, x, y, hover_z, yaw, 1.0, speed=0.006)
    out['fingers'] = round(_fingers(robot), 4)
    return out


def _button_near(robot, est, radius=0.08):
    fr = robot.now()
    wf, okf = _world_points(fr.front_depth, fr.front_K, fr.front_extrinsic)
    b = _button_geo(wf, okf)
    if b is not None and math.hypot(b[0] - est[0], b[1] - est[1]) < radius:
        return b
    return None


def act_press(robot, x, y, press_z=0.007, hover_z=0.15):
    """Close the gripper above the button at (x,y), re-detect the button (front depth) until its position is
    stable (it may move), push straight down to press_z (following the button while still high), then rise."""
    out = {}
    p = _tcp(robot)
    if p[2] < hover_z - 0.01:
        out['lift'] = _goto(robot, p[0], p[1], hover_z, p[5], 1.0)
    est = [float(x), float(y)]
    out['over'] = _goto(robot, est[0], est[1], hover_z, 0.0, 1.0)
    _hold(robot, -1.0, 8)
    moved = 0
    for _ in range(5):
        b = _button_near(robot, est)
        if b is None or math.hypot(b[0] - est[0], b[1] - est[1]) < 0.008:
            break
        moved += 1
        est = [float(b[0]), float(b[1])]
        _goto(robot, est[0], est[1], hover_z, 0.0, -1.0, settle=10)
        _hold(robot, -1.0, 6)
    out['button'] = [round(est[0], 4), round(est[1], 4)]
    out['moved'] = moved
    # descend in stages, re-checking the button while the gripper is still well above it
    for zz in (0.10, 0.06):
        _goto(robot, est[0], est[1], zz, 0.0, -1.0, tol=0.005, speed=0.006, settle=8)
        b = _button_near(robot, est)
        if b is not None and math.hypot(b[0] - est[0], b[1] - est[1]) > 0.012:
            est = [float(b[0]), float(b[1])]
            moved += 1
            _goto(robot, est[0], est[1], zz, 0.0, -1.0, settle=10)
    out['down'] = _goto(robot, est[0], est[1], press_z, 0.0, -1.0, tol=0.004, speed=0.006, settle=15, integ=0.0)
    _hold(robot, -1.0, 5)
    out['up'] = _goto(robot, est[0], est[1], hover_z, 0.0, -1.0, speed=0.008)
    out['moved'] = moved
    return out


def act_wait(robot, steps=5):
    """Hold the current pose (gripper state kept by sign of finger width) for a few steps."""
    p = _tcp(robot)
    g = 1.0 if _fingers(robot) > 0.07 else -1.0
    for _ in range(int(max(1, min(steps, 50)))):
        robot.step(float(p[0]), float(p[1]), float(p[2]), ROLL, 0.0, float(p[5]), g)
    return {'tcp': [round(float(v), 4) for v in _tcp(robot)[:3]]}

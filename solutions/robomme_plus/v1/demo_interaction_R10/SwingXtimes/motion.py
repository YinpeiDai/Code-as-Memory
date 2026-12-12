"""Motion helpers and act tools for SwingXtimes (absolute world TCP targets, gradual carrot steps)."""

ROLL = math.pi
LEAD = 0.03          # max carrot distance ahead of the measured TCP (m) -> ~1.5 cm/step travel
MAX_YAW = 0.08       # radians per control step


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _tcp(robot):
    return np.asarray(robot.now().tcp, dtype=float)


def _fingers(robot):
    return float(np.sum(np.asarray(robot.now().fingers, dtype=float)))


def _carrot(p, goal, lead):
    d = goal - p
    n = float(np.linalg.norm(d))
    if n > lead:
        return p + d / n * lead
    return goal.copy()


def _goto(robot, x, y, z, yaw, grip, tol=0.004, max_steps=300, lead=LEAD, settle=25, integ=0.3):
    """Carrot-follow the measured TCP to (x,y,z,yaw); integral correction once close."""
    goal = np.array([x, y, z], dtype=float)
    cyaw = float(_tcp(robot)[5])
    corr = np.zeros(3)
    steps = 0
    close = 0
    while steps < max_steps:
        p = _tcp(robot)[:3]
        err = goal - p
        e = float(np.linalg.norm(err))
        dy = _wrap(yaw - cyaw)
        if e < tol and abs(dy) < 0.02:
            break
        if e < 0.02:
            close += 1
            corr = np.clip(corr + integ * err, -0.02, 0.02)
            if close > settle:
                break
        cmd = _carrot(p, goal, lead) + corr
        cyaw = cyaw + max(-MAX_YAW, min(MAX_YAW, dy))
        robot.step(float(cmd[0]), float(cmd[1]), float(cmd[2]), ROLL, 0.0, float(cyaw), grip)
        steps += 1
    p = _tcp(robot)
    return {'steps': steps, 'tcp': [round(float(v), 4) for v in p[:3]],
            'err': round(float(np.linalg.norm(goal - p[:3])), 4)}


def _hold(robot, grip, n, yaw=None):
    p = _tcp(robot)
    yw = float(p[5]) if yaw is None else float(yaw)
    for _ in range(n):
        robot.step(float(p[0]), float(p[1]), float(p[2]), ROLL, 0.0, yw, grip)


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


def act_grasp(robot, x, y, yaw, grasp_z=0.018, hover_z=0.15):
    """Descend open onto a cube centred at (x,y) with the given yaw, close the gripper and lift to hover_z.
    Reports finger width sum; an empty grasp closes to about 0."""
    out = {}
    out['align'] = _goto(robot, x, y, hover_z, yaw, 1.0, max_steps=150)
    out['descend'] = _goto(robot, x, y, grasp_z, yaw, 1.0, tol=0.003, lead=0.015)
    _hold(robot, -1.0, 15, yaw)
    out['closed_fingers'] = round(_fingers(robot), 4)
    out['lift'] = _goto(robot, x, y, hover_z, yaw, -1.0, lead=0.015)
    f = _fingers(robot)
    out['fingers'] = round(f, 4)
    out['holding'] = bool(f > 0.012)
    return out


def _global_disk(fr, est, other):
    """Re-detect the wanted disk from scratch: front blobs not near the other target, nearest to est."""
    ds = [d for d in _disk_blobs(fr, 'front') if d['n'] >= 60]
    if other is not None:
        ds = [d for d in ds if math.hypot(d['xy'][0] - other[0], d['xy'][1] - other[1]) > 0.1]
    if not ds:
        return None
    return min(ds, key=lambda d: math.hypot(d['xy'][0] - est[0], d['xy'][1] - est[1]))['xy']


def act_visit(robot, x, y, ox=None, oy=None, z=0.075, yaw=0.0, max_steps=700, lead=LEAD):
    """Carry the held cube to the (possibly moving) flat target last seen near (x,y), tracking it every step
    with front+wrist depth; (ox,oy) is the other target, never to be approached. Ends when the target shows
    its red activation overlay (front depth) while the cube is close, or after a long dwell within 1.2 cm while
    the full disk is seen there. Returns activation flag, final target estimate, jumps and holding status."""
    est = [float(x), float(y)]
    other = None if ox is None or oy is None else [float(ox), float(oy)]
    g0 = _global_disk(robot.now(), est, other)
    if g0 is not None:
        est = [float(g0[0]), float(g0[1])]
    cyaw = float(_tcp(robot)[5])
    corr = np.zeros(2)
    steps = 0
    near = 0
    jumps = 0
    lost = 0
    relocs = 0
    red_steps = 0
    was_red_far = None
    activated = False
    reason = 'max_steps'
    min_d = 9.0
    while steps < max_steps:
        fr = robot.now()
        new, nf, nw, red = _track_disk(fr, est)
        seen = nf >= 8 or nw >= 150
        if seen and other is not None and math.hypot(new[0] - other[0], new[1] - other[1]) < 0.1:
            seen = False
        if seen:
            if float(np.hypot(new[0] - est[0], new[1] - est[1])) > 0.008:
                jumps += 1
            est = new
            lost = 0
        else:
            lost += 1
            red = False
            if lost >= 4:
                g = _global_disk(fr, est, other)
                if g is not None and math.hypot(g[0] - est[0], g[1] - est[1]) > 0.005:
                    est = [float(g[0]), float(g[1])]
                    relocs += 1
                lost = 0
        p = np.asarray(fr.tcp, dtype=float)
        d = float(np.hypot(est[0] - p[0], est[1] - p[1]))
        min_d = min(min_d, d)
        if was_red_far is None:
            was_red_far = bool(red)
        if red and not was_red_far and d < 0.045:
            red_steps += 1
            if red_steps >= 2:
                activated = True
                reason = 'red'
                break
        elif not red:
            was_red_far = False
            red_steps = 0
        if d < 0.012 and abs(p[2] - z) < 0.02 and nf >= 120:
            near += 1
            if near >= 25:
                reason = 'near'
                break
        else:
            near = 0
        if _fingers(robot) < 0.008:
            reason = 'dropped'
            break
        goal = np.array([est[0], est[1], z], dtype=float)
        if d < 0.02:
            corr = np.clip(corr + 0.25 * (goal[:2] - p[:2]), -0.02, 0.02)
        cmd = _carrot(p[:3], goal, lead)
        cmd[:2] = cmd[:2] + corr
        dy = _wrap(yaw - cyaw)
        cyaw = cyaw + max(-MAX_YAW, min(MAX_YAW, dy))
        robot.step(float(cmd[0]), float(cmd[1]), float(cmd[2]), ROLL, 0.0, float(cyaw), -1.0)
        steps += 1
    f = _fingers(robot)
    p = _tcp(robot)
    return {'activated': activated, 'reason': reason, 'steps': steps, 'target': [round(est[0], 4), round(est[1], 4)],
            'jumps': jumps, 'relocs': relocs, 'min_dist': round(min_d, 4),
            'tcp': [round(float(v), 4) for v in p[:3]], 'fingers': round(f, 4), 'holding': bool(f > 0.012)}


def act_place(robot, x, y, yaw=0.0, place_z=0.035, carry_z=0.09, hover_z=0.15):
    """Carry the held cube to (x,y) at carry_z, lower to place_z, open the gripper and lift to hover_z."""
    out = {}
    out['over'] = _goto(robot, x, y, carry_z, yaw, -1.0)
    out['lower'] = _goto(robot, x, y, place_z, yaw, -1.0, lead=0.012)
    _hold(robot, 1.0, 15, yaw)
    out['lift'] = _goto(robot, x, y, hover_z, yaw, 1.0, lead=0.015)
    out['fingers'] = round(_fingers(robot), 4)
    return out


def act_press(robot, x, y, press_z=0.008, hover_z=0.11):
    """Close the gripper, move above the button cap at (x,y), push straight down to press_z, then rise."""
    out = {}
    p = _tcp(robot)
    if p[2] < hover_z - 0.01:
        out['lift'] = _goto(robot, p[0], p[1], hover_z, p[5], -1.0)
    out['over'] = _goto(robot, x, y, hover_z, 0.0, -1.0)
    _hold(robot, -1.0, 8, 0.0)
    out['down'] = _goto(robot, x, y, press_z, 0.0, -1.0, tol=0.003, lead=0.012, settle=15, integ=0.0)
    _hold(robot, -1.0, 8, 0.0)
    out['up'] = _goto(robot, x, y, hover_z, 0.0, -1.0, lead=0.015)
    return out


def act_wait(robot, steps=5):
    """Hold the current pose (gripper state kept by finger width) for a few steps."""
    p = _tcp(robot)
    g = 1.0 if _fingers(robot) > 0.07 else -1.0
    for _ in range(int(max(1, min(steps, 50)))):
        robot.step(float(p[0]), float(p[1]), float(p[2]), ROLL, 0.0, float(p[5]), g)
    return {'tcp': [round(float(v), 4) for v in _tcp(robot)[:3]]}

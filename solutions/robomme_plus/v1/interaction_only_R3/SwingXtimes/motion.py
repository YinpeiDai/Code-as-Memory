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


def _goto(robot, x, y, z, yaw, grip, tol=0.004, max_steps=250, settle=40, speed=MAX_LIN, integ=0.3,
          track=None, track_every=2, track_radius=0.10, track_above=0.0):
    """Move the TCP gradually along a straight line to (x,y,z,yaw); integral correction while settling.
    track='target'/'button' re-locates that fixture in the front view every track_every steps (while the TCP is
    above track_above) and moves the goal xy with it (fixtures may shift when approached)."""
    goal = np.array([x, y, z], dtype=float)
    p = _tcp(robot)
    cmd = p[:3].copy()
    cyaw = float(p[5])
    steps = 0
    corr = np.zeros(3)
    nref = 0
    moved = 0.0
    while steps < max_steps:
        if track is not None and steps % track_every == 0 and float(_tcp(robot)[2]) > track_above:
            xy, n, _r = _track_fixture(robot.now(), [goal[0], goal[1]], track, track_radius)
            if xy is not None and n >= max(10, 0.6 * nref):
                nref = max(nref, n)
                sh = math.hypot(xy[0] - goal[0], xy[1] - goal[1])
                if 0.004 < sh < 0.12:
                    moved += sh
                    goal[0], goal[1] = xy[0], xy[1]
                    if sh > 0.01:
                        corr = np.zeros(3)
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
            'err': round(float(np.linalg.norm(goal - p[:3])), 4),
            'goal': [round(float(v), 4) for v in goal], 'tracked_shift': round(moved, 4)}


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


def _red_at(robot, xy):
    _xy, _n, red = _track_fixture(robot.now(), xy, 'target', 0.06)
    return red


def act_carry(robot, x, y, z=0.10, yaw=0.0):
    """With the gripper closed on the cube, travel to the target near (x,y) at height z, tracking the target in the
    front view (it may move when approached), and settle there. A registered visit turns the target red; if no red
    is seen the target is re-located and approached once more. Reports activation and the final target xy."""
    out = _goto(robot, x, y, z, yaw, -1.0, tol=0.004, track='target')
    g = out['goal']
    act = False
    for _ in range(8):
        _hold(robot, -1.0, 1)
        if _red_at(robot, g[:2]) >= 15:
            act = True
            break
    if not act:
        xy, n, red = _track_fixture(robot.now(), g[:2], 'target', 0.15)
        if xy is not None and n >= 20:
            out['retry'] = _goto(robot, xy[0], xy[1], z, yaw, -1.0, tol=0.003, track='target')
            g = out['retry']['goal']
        for _ in range(8):
            _hold(robot, -1.0, 1)
            if _red_at(robot, g[:2]) >= 15:
                act = True
                break
    f = _fingers(robot)
    out['activated'] = act
    out['target'] = [round(float(v), 4) for v in g[:2]]
    out['fingers'] = round(f, 4)
    out['holding'] = bool(f > 0.012)
    return out


def act_place(robot, x, y, yaw=0.0, place_z=0.05, hover_z=0.15):
    """Lower the held cube over (x,y) to place_z, open the gripper and lift back to hover_z."""
    out = {}
    out['over'] = _goto(robot, x, y, 0.10, yaw, -1.0, track='target')
    x, y = out['over']['goal'][0], out['over']['goal'][1]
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
    out['over'] = _goto(robot, x, y, hover_z, 0.0, 1.0, track='button', track_radius=0.08)
    x, y = out['over']['goal'][0], out['over']['goal'][1]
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

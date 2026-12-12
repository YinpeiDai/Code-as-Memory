"""Motion helpers and act tools for SwingXtimes (absolute world TCP targets, gradual steps)."""

MAX_LIN = 0.012      # metres per control step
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


def act_carry(robot, x, y, z=0.10, yaw=0.0):
    """With the gripper closed on the cube, travel to (x,y,z) and settle there briefly (a target visit)."""
    out = _goto(robot, x, y, z, yaw, -1.0, tol=0.004)
    _hold(robot, -1.0, 3)
    f = _fingers(robot)
    out['fingers'] = round(f, 4)
    out['holding'] = bool(f > 0.012)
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


def act_press(robot, x, y, press_z=0.007, hover_z=0.15):
    """Close the gripper above the button at (x,y), push straight down to press_z, then rise to hover_z."""
    out = {}
    p = _tcp(robot)
    if p[2] < hover_z - 0.01:
        out['lift'] = _goto(robot, p[0], p[1], hover_z, p[5], 1.0)
    out['over'] = _goto(robot, x, y, hover_z, 0.0, 1.0)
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


# ---------------- RoboMME-Plus: closed-loop target visits (targets may dodge; activation turns them red) -------------

CARRY_SPEED = 0.013


def _track(frame, est, other, button):
    """Update the desired target estimate `est` and the other target `other` from the front view.
    Returns (est, other, seen, red_front)."""
    bl = _front_targets(frame, button, 40)
    seen = False
    red = 0
    new_est, new_other = est, other
    best_e, best_o = None, None
    for b in bl:
        de = math.hypot(b['xy'][0] - est[0], b['xy'][1] - est[1])
        do = math.hypot(b['xy'][0] - other[0], b['xy'][1] - other[1])
        if de <= do and de < 0.15:
            if best_e is None or b['n'] > best_e['n']:
                best_e = b
        elif do < de and do < 0.15:
            if best_o is None or b['n'] > best_o['n']:
                best_o = b
    if best_e is not None:
        new_est = list(best_e['xy'])
        seen = True
        # activated discs are >=49% saturated red in every recorded frame, 0% otherwise; demand >=20%
        red = best_e['red'] if best_e['red'] >= 0.2 * best_e['n'] else 0
    if best_o is not None:
        new_other = list(best_o['xy'])
    return new_est, new_other, seen, red


def _seg_dist(p, a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    p = np.asarray(p, dtype=float)
    d = b - a
    L = float(d @ d)
    if L < 1e-9:
        return float(np.linalg.norm(p - a))
    s = max(0.0, min(1.0, float((p - a) @ d) / L))
    return float(np.linalg.norm(p - (a + s * d)))


def _detour(robot, start, goal, avoid, z, yaw, grip, clear=0.08):
    """If the straight xy path start->goal passes within `clear` of `avoid` (the other target), go via a waypoint
    displaced in x so the held cube does not sweep over it."""
    if avoid is None:
        return None
    if _seg_dist(avoid, start, goal) >= clear:
        return None
    if math.hypot(goal[0] - avoid[0], goal[1] - avoid[1]) < clear:
        return None
    if math.hypot(start[0] - avoid[0], start[1] - avoid[1]) < clear:
        return None
    wx = avoid[0] + 0.12 if avoid[0] < -0.12 else avoid[0] - 0.12
    return _goto(robot, wx, avoid[1], z, yaw, grip, speed=CARRY_SPEED, max_steps=200, settle=5)


def act_visit(robot, tx, ty, ox, oy, bx=None, by=None, z=0.08, yaw=0.0, max_steps=420, red_px=20, wrist_px=60,
              dwell=45):
    """Carry the held cube to the desired target (estimate tx,ty; the other target is ox,oy; button bx,by excluded
    from target detection) at height z, re-detecting the target in the front view every 2 steps and chasing it if it
    moves. Finishes when the target lights up red near the cube (activation) or, as fallback, after `dwell` steps
    on top of a stationary target. Returns done flag, reason, updated target estimates and holding state."""
    button = None if bx is None else [bx, by]
    est = [float(tx), float(ty)]
    other = [float(ox), float(oy)]
    p = _tcp(robot)
    out = {}
    if p[2] < 0.06:
        out['lift'] = _goto(robot, p[0], p[1], max(z, 0.12), p[5], -1.0, speed=0.006, max_steps=80, settle=5)
        p = _tcp(robot)
    if math.hypot(est[0] - p[0], est[1] - p[1]) > 0.15:
        d = _detour(robot, [p[0], p[1]], est, other, max(z, 0.12), yaw, -1.0)
        if d is not None:
            out['detour'] = d
    p = _tcp(robot)
    cmd = p[:3].copy()
    cyaw = float(p[5])
    est, other, seen, red = _track(robot.now(), est, other, button)
    red_start = red >= red_px
    saw_dark = not red_start
    still = 0
    last_est = list(est)
    steps = 0
    reason = 'timeout'
    done = False
    near_min = 9.0
    while steps < max_steps:
        goal = np.array([est[0], est[1], z])
        d = goal - cmd
        n = float(np.linalg.norm(d))
        cmd = cmd + d / n * CARRY_SPEED if n > CARRY_SPEED else goal.copy()
        dy = _wrap(yaw - cyaw)
        cyaw = cyaw + max(-MAX_YAW, min(MAX_YAW, dy))
        robot.step(float(cmd[0]), float(cmd[1]), float(cmd[2]), ROLL, 0.0, float(cyaw), -1.0)
        steps += 1
        if steps % 2:
            continue
        f = robot.now()
        if float(np.sum(np.asarray(f.fingers, dtype=float))) < 0.010:
            reason = 'dropped'
            break
        est, other, seen, red = _track(f, est, other, button)
        tp = np.asarray(f.tcp, dtype=float)
        dist = math.hypot(tp[0] - est[0], tp[1] - est[1])
        near_min = min(near_min, dist)
        wred = _wrist_red_near(f, est) if dist < 0.08 else 0
        if not seen and dist < 0.06:
            wt = _wrist_target_near(f, est)
            if wt is not None and math.hypot(wt['xy'][0] - est[0], wt['xy'][1] - est[1]) > 0.03:
                est = list(wt['xy'])
        # wrist red only counts when the front view cannot see the target (occluded by the arm/cube)
        lit = (red >= red_px) or ((not seen) and wred >= wrist_px)
        if not lit:
            saw_dark = True
        if lit and dist < 0.06 and (saw_dark or steps > 120):
            done = True
            reason = 'red' if red >= red_px else 'wrist_red'
            break
        if math.hypot(est[0] - last_est[0], est[1] - last_est[1]) < 0.004 and dist < 0.012:
            still += 2
        else:
            still = 0
        last_est = list(est)
        if still >= dwell:
            done = True
            reason = 'dwell'
            break
    # brief settle so the activation registers before leaving
    if done and reason != 'dwell':
        _hold(robot, -1.0, 2)
    tp = _tcp(robot)
    fsum = _fingers(robot)
    out.update({'done': done, 'reason': reason, 'steps': steps, 'target': [round(v, 4) for v in est],
                'other': [round(v, 4) for v in other], 'tcp': [round(float(v), 4) for v in tp[:3]],
                'near_min': round(near_min, 4), 'fingers': round(fsum, 4), 'holding': bool(fsum > 0.010)})
    return out


def act_putdown(robot, x, y, ox=None, oy=None, yaw=0.0, place_z=0.035, travel_z=0.12, hover_z=0.15):
    """Carry the held cube to (x,y) (detouring around the target at ox,oy), lower it to place_z, release and rise."""
    out = {}
    p = _tcp(robot)
    if p[2] < travel_z - 0.01:
        out['lift'] = _goto(robot, p[0], p[1], travel_z, p[5], -1.0, speed=0.006, max_steps=80, settle=5)
        p = _tcp(robot)
    avoid = None if ox is None else [ox, oy]
    d = _detour(robot, [p[0], p[1]], [x, y], avoid, travel_z, yaw, -1.0)
    if d is not None:
        out['detour'] = d
    out['over'] = _goto(robot, x, y, travel_z, yaw, -1.0, speed=CARRY_SPEED, settle=10)
    out['lower'] = _goto(robot, x, y, place_z, yaw, -1.0, speed=0.005, settle=15)
    _hold(robot, 1.0, 12)
    out['lift'] = _goto(robot, x, y, hover_z, yaw, 1.0, speed=0.006, settle=5)
    out['fingers'] = round(_fingers(robot), 4)
    return out

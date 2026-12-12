"""Motion helpers and act tools for SwingXtimes (absolute world TCP targets, gradual steps)."""

MAX_LIN = 0.010      # metres per control step for free moves
MAX_YAW = 0.06       # radians per control step
ROLL = math.pi
CHASE_VMAX = 0.013   # metres per step while chasing a target with the cube (expert peak ~0.015)
VISIT_R = 0.06       # TCP-target distance within which a red target counts as our visit


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _tcp(robot):
    return np.asarray(robot.now().tcp, dtype=float)


def _fingers(robot):
    return float(np.sum(np.asarray(robot.now().fingers, dtype=float)))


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


def _seg_dist(p, a, b):
    """Distance from point p to segment a-b (2D) and the segment parameter of the closest point."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    p = np.asarray(p, dtype=float)
    ab = b - a
    L2 = float(ab @ ab)
    s = 0.0 if L2 < 1e-12 else float(np.clip((p - a) @ ab / L2, 0.0, 1.0))
    return float(np.linalg.norm(a + s * ab - p)), s


def _detour(a, b, obstacle, clear=0.1):
    """Waypoint (2D) that keeps the straight path a->b at least `clear` from `obstacle`, or None."""
    if obstacle is None:
        return None
    d, s = _seg_dist(obstacle, a, b)
    if d >= clear or s <= 0.0 or s >= 1.0:
        return None
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    o = np.asarray(obstacle, dtype=float)
    ab = b - a
    n = float(np.linalg.norm(ab))
    if n < 1e-9:
        return None
    perp = np.array([-ab[1], ab[0]]) / n
    best = None
    for sg in (1.0, -1.0):
        wp = o + sg * perp * (clear + 0.03)
        cost = float(np.linalg.norm(wp - a) + np.linalg.norm(b - wp))
        if -0.4 < wp[0] < 0.2 and abs(wp[1]) < 0.45 and (best is None or cost < best[0]):
            best = (cost, wp)
    return None if best is None else best[1]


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


def act_pick(robot, x, y, yaw, color='red', grasp_z=0.018, hover_z=0.15):
    """Hover open above the cube estimate (x,y), refine centre/yaw with the wrist RGB-D, descend, close the
    gripper and lift to hover_z. Reports refined xy/yaw, finger width sum and holding flag."""
    out = {}
    p = _tcp(robot)
    if p[2] < hover_z - 0.02:
        out['lift'] = _goto(robot, p[0], p[1], hover_z, p[5], 1.0)
    out['align'] = _goto(robot, x, y, hover_z, yaw, 1.0, max_steps=200)
    _hold(robot, 1.0, 3)
    f = robot.now()
    gx, gy, gyaw = x, y, yaw
    ww, okw = _world_points(f.wrist_depth, f.wrist_K, f.wrist_extrinsic)
    c = _find_cube(ww, okw, f.wrist_rgb, color, (x, y, 0.07))
    if c is not None and c['n'] >= 30:
        gx, gy = c['xy'][0], c['xy'][1]
        gyaw = _grip_yaw(c['yaw'])
        out['refined'] = [round(gx, 4), round(gy, 4), round(gyaw, 3), c['n']]
        if abs(_wrap(gyaw - float(_tcp(robot)[5]))) > 0.05 or math.hypot(gx - x, gy - y) > 0.01:
            out['realign'] = _goto(robot, gx, gy, hover_z, gyaw, 1.0, max_steps=120)
    out['descend'] = _goto(robot, gx, gy, grasp_z, gyaw, 1.0, tol=0.003, speed=0.007)
    _hold(robot, -1.0, 14)
    out['closed_fingers'] = round(_fingers(robot), 4)
    out['lift'] = _goto(robot, gx, gy, hover_z, gyaw, -1.0, speed=0.007)
    fs = _fingers(robot)
    out['fingers'] = round(fs, 4)
    out['holding'] = bool(0.012 < fs < 0.07)
    out['xy'] = [round(gx, 4), round(gy, 4)]
    out['yaw'] = round(gyaw, 4)
    return out


def act_visit(robot, tx, ty, ox, oy, z=0.08, yaw=0.0, bx=None, by=None, max_steps=600):
    """Carry the held cube to the target last seen at (tx,ty) and keep chasing it (targets may slide away)
    using the front RGB-D every control step, until that target turns red (visit registered) while the TCP
    is near it. (ox,oy) is the other target (tracked too, so pixels are not confused); (bx,by) the button,
    excluded from target pixels. Returns visited flag, updated target positions, distance and holding."""
    centers = [[float(tx), float(ty)], [float(ox), float(oy)]]
    excl = None if bx is None or by is None else (float(bx), float(by))
    p = _tcp(robot)
    cmd = p[:3].copy()
    cyaw = float(p[5])
    corr = np.zeros(2)
    visited = False
    assumed = False
    dropped = False
    still = 0
    moves = 0
    seen_white = False
    lost_steps = 0
    steps = 0
    dist = 1.0
    red = 0.0
    while steps < max_steps:
        f = robot.now()
        w, ok = _front_world(f)
        res = _track_targets(w, ok, f.front_rgb, centers, excl)
        if res[0]['n'] < 12 or res[1]['n'] < 12:
            lost_steps += 1
            if lost_steps % 5 == 1:
                res = _reacquire(w, ok, f.front_rgb, centers, res, excl, 0.3 if lost_steps < 30 else 1.0)
            if res[0]['n'] < 12 and lost_steps > 120:
                break
        else:
            lost_steps = 0
        centers = [r['xy'] for r in res]
        g = np.array(centers[0], dtype=float)
        tcp = np.asarray(f.tcp, dtype=float)
        dist = float(np.hypot(tcp[0] - g[0], tcp[1] - g[1]))
        red = res[0]['red'] if res[0]['n'] >= 12 else 0.0
        if res[0]['n'] >= 12 and red < 0.15:
            seen_white = True
        if res[0]['moved']:
            moves += 1
            still = 0
            corr = np.zeros(2)
        if red > 0.3 and dist < VISIT_R and (seen_white or dist < 0.035):
            visited = True
            break
        fs = float(np.sum(np.asarray(f.fingers, dtype=float)))
        if fs < 0.010:
            dropped = True
            break
        if dist < 0.012 and not res[0]['moved'] and res[0]['n'] >= 60:
            still += 1
        elif dist >= 0.02:
            still = 0
        if still >= 40:
            assumed = True
            break
        goal = np.array([g[0], g[1], z])
        o = np.array(centers[1], dtype=float)
        detouring = False
        if math.hypot(g[0] - o[0], g[1] - o[1]) > 0.15 and math.hypot(cmd[0] - o[0], cmd[1] - o[1]) > 0.1:
            wp = _detour(cmd[:2], g, o, 0.09)
            if wp is not None:
                goal = np.array([wp[0], wp[1], max(z, 0.12)])
                detouring = True
        d = goal - cmd
        n = float(np.linalg.norm(d))
        v = min(CHASE_VMAX, max(0.003, 0.35 * n))
        if n > v:
            cmd = cmd + d / n * v
        else:
            cmd = goal.copy()
        if n < 0.02 and not detouring:
            err = g - tcp[:2]
            corr = np.clip(corr + 0.15 * err, -0.015, 0.015)
        dy = _wrap(yaw - cyaw)
        cyaw = cyaw + max(-MAX_YAW, min(MAX_YAW, dy))
        robot.step(float(cmd[0] + corr[0]), float(cmd[1] + corr[1]), float(cmd[2]), ROLL, 0.0, float(cyaw), -1.0)
        steps += 1
    if visited:
        _hold(robot, -1.0, 2)
    fs = _fingers(robot)
    return {'visited': visited, 'assumed': assumed, 'dropped': dropped, 'steps': steps,
            'dist': round(dist, 4), 'red': round(float(red), 2), 'target_moves': moves,
            'target': [round(float(v), 4) for v in centers[0]], 'other': [round(float(v), 4) for v in centers[1]],
            'tcp': [round(float(v), 4) for v in _tcp(robot)[:3]], 'fingers': round(fs, 4),
            'holding': bool(0.010 < fs < 0.07)}


def act_place(robot, x, y, yaw=0.0, place_z=0.03, travel_z=0.17, hover_z=0.15, avoid=None):
    """Lift the held cube straight up to travel_z, travel to (x,y) (detouring around the [x,y] points in
    `avoid`, e.g. targets), lower to place_z, open the gripper and lift back to hover_z."""
    out = {}
    p = _tcp(robot)
    if p[2] < travel_z - 0.01:
        out['lift'] = _goto(robot, p[0], p[1], travel_z, p[5], -1.0, speed=0.008)
    for ob in (avoid or []):
        p = _tcp(robot)
        if ob is None or len(ob) != 2 or math.hypot(p[0] - ob[0], p[1] - ob[1]) < 0.06:
            continue
        wp = _detour(p[:2], [x, y], ob, 0.09)
        if wp is not None:
            out['detour'] = _goto(robot, float(wp[0]), float(wp[1]), travel_z, yaw, -1.0, tol=0.01, settle=5)
    out['over'] = _goto(robot, x, y, travel_z, yaw, -1.0)
    out['lower'] = _goto(robot, x, y, place_z, yaw, -1.0, speed=0.006, settle=20)
    _hold(robot, 1.0, 12)
    out['lift_after'] = _goto(robot, x, y, hover_z, yaw, 1.0, speed=0.007)
    out['fingers'] = round(_fingers(robot), 4)
    return out


def act_release(robot):
    """Open the gripper where it is (fallback put-down) and rise slightly."""
    p = _tcp(robot)
    _hold(robot, 1.0, 12)
    out = _goto(robot, p[0], p[1], max(float(p[2]), 0.15), p[5], 1.0)
    out['fingers'] = round(_fingers(robot), 4)
    return out


def act_press(robot, x, y, press_z=0.007, hover_z=0.15):
    """Close the gripper above the button at (x,y), push straight down to press_z, then rise to hover_z."""
    out = {}
    p = _tcp(robot)
    if p[2] < hover_z - 0.01:
        out['lift'] = _goto(robot, p[0], p[1], hover_z, p[5], 1.0)
    out['over'] = _goto(robot, x, y, hover_z, 0.0, 1.0)
    _hold(robot, 1.0, 3)
    f = robot.now()
    ww, okw = _world_points(f.wrist_depth, f.wrist_K, f.wrist_extrinsic)
    b = _find_button(ww, okw, f.wrist_rgb, (x, y, 0.05))
    if b is not None:
        out['refined'] = [round(b[0], 4), round(b[1], 4)]
        if math.hypot(b[0] - x, b[1] - y) > 0.003:
            x, y = b[0], b[1]
            out['realign'] = _goto(robot, x, y, hover_z, 0.0, 1.0, max_steps=60)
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

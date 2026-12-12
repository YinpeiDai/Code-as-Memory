"""Motion helpers and act tools for SwingXtimes (absolute world TCP targets, gradual steps).
The native controller follows an absolute target with ~2.5-step lag (measured on the demos: per-step TCP
displacement ~0.4 x command lead), so commands are advanced along straight lines at bounded speed."""

MAX_LIN = 0.012      # metres per control step for free moves
CARRY_LIN = 0.016    # metres per control step while carrying (expert peaks at ~0.018)
MAX_YAW = 0.06       # radians per control step
ROLL = math.pi
CARRY_Z = 0.075      # TCP height while swinging (expert medium/hard: 0.073-0.075)
HOVER_Z = 0.15


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _tcp(robot):
    return np.asarray(robot.now().tcp, dtype=float)


def _fingers(robot):
    return float(np.sum(np.asarray(robot.now().fingers, dtype=float)))


def _is_holding_width(f):
    return 0.012 < f < 0.065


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
            out['lift'] = _goto(robot, p[0], p[1], safe_z, p[5], gripper, tol=0.01, settle=10)
    out['move'] = _goto(robot, x, y, z, yaw, gripper, tol=0.005, settle=25)
    out['fingers'] = round(_fingers(robot), 4)
    return out


def act_grasp(robot, x, y, yaw, grasp_z=0.02, hover_z=0.15):
    """Descend open onto a cube centred at (x,y) with the given yaw, close the gripper and lift to hover_z.
    Reports finger width sum; an empty grasp closes to about 0, open is 0.08."""
    out = {}
    out['align'] = _goto(robot, x, y, hover_z, yaw, 1.0, max_steps=120, tol=0.004, settle=20)
    out['descend'] = _goto(robot, x, y, grasp_z, yaw, 1.0, tol=0.003, speed=0.007, settle=25)
    _hold(robot, -1.0, 14)
    out['closed_fingers'] = round(_fingers(robot), 4)
    out['lift'] = _goto(robot, x, y, hover_z, yaw, -1.0, speed=0.008, tol=0.01, settle=10)
    f = _fingers(robot)
    out['fingers'] = round(f, 4)
    out['holding'] = bool(_is_holding_width(f))
    return out


def _seg_point_dist(a, b, p):
    """Distance from point p to segment a-b (2D) and the segment parameter of the closest point."""
    ab = np.array([b[0] - a[0], b[1] - a[1]])
    ap = np.array([p[0] - a[0], p[1] - a[1]])
    L2 = float(ab @ ab)
    u = 0.0 if L2 < 1e-12 else max(0.0, min(1.0, float(ap @ ab) / L2))
    q = np.array([a[0], a[1]]) + u * ab
    return float(np.hypot(p[0] - q[0], p[1] - q[1])), u, q


def _detour(tcp, aim, other, clear=0.08):
    """Via point that keeps the carried cube >= clear away from the non-intended target, or None."""
    if other is None:
        return None
    if math.hypot(tcp[0] - other[0], tcp[1] - other[1]) < 0.1:
        return None   # just left it (or start there): move straight away
    if math.hypot(aim[0] - other[0], aim[1] - other[1]) < 0.1:
        return None
    dist, u, q = _seg_point_dist(tcp, aim, other)
    if dist >= clear or u <= 0.0 or u >= 1.0:
        return None
    n = np.array([q[0] - other[0], q[1] - other[1]])
    nn = float(np.hypot(n[0], n[1]))
    if nn < 1e-6:
        d = np.array([aim[0] - tcp[0], aim[1] - tcp[1]])
        n = np.array([-d[1], d[0]])
        nn = float(np.hypot(n[0], n[1])) + 1e-9
    n = n / nn
    return [float(other[0] + n[0] * (clear + 0.03)), float(other[1] + n[1] * (clear + 0.03))]


def act_visit(robot, side, tx, ty, ox=None, oy=None, yaw=None, z=CARRY_Z, max_steps=450):
    """Carry the held cube to the `side` ('R' = -y, 'L' = +y) target last seen at (tx,ty) and keep tracking it
    (targets may slide away when approached) until it lights red, which marks a registered visit.
    (ox,oy) is the other target's last position, tracked too. Returns visited, both target estimates,
    holding state and steps used."""
    est = [float(tx), float(ty)]
    other = None if ox is None or oy is None else [float(ox), float(oy)]
    p = _tcp(robot)
    cmd = p[:3].copy()
    cyaw = float(p[5])
    if yaw is None:
        yaw = cyaw
    steps = 0
    visited = False
    dodges = 0
    lost = 0
    near_steps = 0
    search_k = 0
    red_seen = 0
    n_det = 0
    via = None
    detoured = False
    while steps < max_steps:
        if steps % 2 == 0:
            fr = robot.now()
            dets = _detect_targets(fr)
            prev_r = est if side == 'R' else other
            prev_l = est if side == 'L' else other
            if prev_r is None:
                prev_r = [est[0], -abs(est[1]) - 0.2]
            if prev_l is None:
                prev_l = [est[0], abs(est[1]) + 0.2]
            a = _assign_targets(dets, prev_r, prev_l)
            mine = a[side]
            oth = a['L' if side == 'R' else 'R']
            if oth is not None:
                other = list(oth['xy'])
            if mine is not None:
                n_det += 1
                if math.hypot(mine['xy'][0] - est[0], mine['xy'][1] - est[1]) > 0.02:
                    dodges += 1
                    near_steps = 0
                    search_k = 0
                est = list(mine['xy'])
                tcp = np.asarray(fr.tcp, dtype=float)
                if mine['red'] > 0.25 and math.hypot(tcp[0] - est[0], tcp[1] - est[1]) < 0.07:
                    red_seen += 1
                    if red_seen >= 1:
                        visited = True
                        break
            f = float(np.sum(np.asarray(fr.fingers, dtype=float)))
            if not _is_holding_width(f):
                lost += 1
                if lost >= 3:
                    break
            else:
                lost = 0
        # aim point: the target centre; after dwelling near it without activation, circle slowly around it
        aim = np.array([est[0], est[1], z])
        tcp = _tcp(robot)
        if steps == 0:
            via = _detour(tcp, est, other)
            detoured = via is not None
        if via is not None and math.hypot(tcp[0] - via[0], tcp[1] - via[1]) < 0.03:
            via = None
        if via is not None:
            aim = np.array([via[0], via[1], z])
        dxy = math.hypot(tcp[0] - est[0], tcp[1] - est[1])
        if dxy < 0.01 and via is None:
            near_steps += 1
        if near_steps > 25 and via is None:
            search_k += 1
            rad = min(0.006 + 0.0002 * search_k, 0.02)
            ang = 0.15 * search_k
            aim = np.array([est[0] + rad * math.cos(ang), est[1] + rad * math.sin(ang), z])
        d = aim - cmd
        n = float(np.linalg.norm(d))
        lead = float(np.linalg.norm(cmd[:2] - tcp[:2]))
        sp = min(CARRY_LIN, 0.3 * math.hypot(aim[0] - tcp[0], aim[1] - tcp[1]) + 0.002)
        if via is not None:
            sp = CARRY_LIN
        if lead > 0.05:
            sp = min(sp, 0.004)
        if n > sp:
            cmd = cmd + d / n * sp
        else:
            cmd = aim.copy()
        dyaw = _wrap(yaw - cyaw)
        cyaw = cyaw + max(-MAX_YAW, min(MAX_YAW, dyaw))
        robot.step(float(cmd[0]), float(cmd[1]), float(cmd[2]), ROLL, 0.0, float(cyaw), -1.0)
        steps += 1
    f = _fingers(robot)
    tcp = _tcp(robot)
    return {'visited': bool(visited), 'side': side, 'target': [round(v, 4) for v in est],
            'other': None if other is None else [round(v, 4) for v in other], 'dodges': int(dodges),
            'steps': int(steps), 'detections': int(n_det), 'detoured': bool(detoured), 'fingers': round(f, 4),
            'holding': bool(_is_holding_width(f)), 'tcp': [round(float(v), 4) for v in tcp[:3]]}


def act_place(robot, x, y, yaw=0.0, ox=None, oy=None, place_z=0.035, travel_z=0.10, hover_z=0.15):
    """Carry the held cube over (x,y) at travel_z (detouring around the target at (ox,oy) if the straight path
    would cross it), lower to place_z, open the gripper and lift to hover_z."""
    out = {}
    p = _tcp(robot)
    if p[2] < travel_z - 0.01:
        out['up'] = _goto(robot, p[0], p[1], travel_z, p[5], -1.0, tol=0.01, settle=5)
    p = _tcp(robot)
    other = None if ox is None or oy is None else [float(ox), float(oy)]
    via = _detour(p, [x, y], other)
    if via is not None:
        out['via'] = _goto(robot, via[0], via[1], travel_z, yaw, -1.0, speed=CARRY_LIN, tol=0.02, settle=3)
    out['over'] = _goto(robot, x, y, travel_z, yaw, -1.0, speed=CARRY_LIN, tol=0.006, settle=15)
    out['lower'] = _goto(robot, x, y, place_z, yaw, -1.0, speed=0.006, tol=0.004, settle=15)
    _hold(robot, 1.0, 12)
    out['lift'] = _goto(robot, x, y, hover_z, yaw, 1.0, speed=0.01, tol=0.01, settle=5)
    out['fingers'] = round(_fingers(robot), 4)
    return out


def act_press(robot, x, y, press_z=0.007, hover_z=0.13):
    """Go above the button at (x,y), refine its centre with the wrist depth camera, close the gripper and push
    straight down slowly to press_z (the episode normally ends on the press), then rise to hover_z."""
    out = {}
    p = _tcp(robot)
    if p[2] < hover_z - 0.01:
        out['lift'] = _goto(robot, p[0], p[1], hover_z, p[5], 1.0, tol=0.01, settle=5)
    out['over'] = _goto(robot, x, y, hover_z, 0.0, 1.0, tol=0.004, settle=20)
    fr = robot.now()
    bx, by = float(x), float(y)
    if getattr(fr, 'wrist_depth', None) is not None:
        w, ok = _world_points(fr.wrist_depth, fr.wrist_K, fr.wrist_extrinsic)
        b = _find_button(w, ok, near=[x, y], radius=0.06)
        if b is not None and math.hypot(b[0] - x, b[1] - y) < 0.04:
            bx, by = b[0], b[1]
            out['refined'] = [round(bx, 4), round(by, 4)]
            out['over2'] = _goto(robot, bx, by, hover_z, 0.0, 1.0, tol=0.003, settle=20)
    _hold(robot, -1.0, 10)
    out['down1'] = _goto(robot, bx, by, 0.06, 0.0, -1.0, speed=0.008, tol=0.004, settle=10)
    out['down'] = _goto(robot, bx, by, press_z, 0.0, -1.0, tol=0.004, speed=0.003, settle=20, integ=0.0)
    _hold(robot, -1.0, 8)
    out['up'] = _goto(robot, bx, by, hover_z, 0.0, -1.0, speed=0.008, tol=0.01, settle=5)
    return out


def act_wait(robot, steps=5):
    """Hold the current pose (gripper state kept by finger width) for a few steps."""
    p = _tcp(robot)
    g = 1.0 if _fingers(robot) > 0.07 else -1.0
    for _ in range(int(max(1, min(steps, 50)))):
        robot.step(float(p[0]), float(p[1]), float(p[2]), ROLL, 0.0, float(p[5]), g)
    return {'tcp': [round(float(v), 4) for v in _tcp(robot)[:3]]}

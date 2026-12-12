"""Motion + act tools for PickHighlight (RoboMME-Plus). Every control step feeds its new frames
to the cube tracker, so cube swaps are followed while the arm moves."""

LIN_FAST = 0.012     # m per step commanded-target advance in free space
LIN_SLOW = 0.007     # near the table
YAW_STEP = 0.07
HOVER_Z = 0.15
GRASP_Z = 0.02
PLACE_Z = 0.022
LIFT_Z = 0.12
PRESS_Z = 0.007
CUBE_OFFSET = (-0.001, -0.0007)   # demo grasp waypoint - perceived wrist centre (17 grasps)
BUTTON_OFFSET = (-0.003, 0.0)     # demo press waypoint - perceived button centre (3 demos)
FINGER_HELD = 0.006
ROLL = math.pi


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _ctx(robot, state):
    return {'st': state, 'n': len(robot.frames()), 'held': -1, 'steps': 0}


def _feed(robot, C):
    fr = robot.frames()
    new = fr[C['n']:]
    C['n'] = len(fr)
    if new:
        _process_frames(C['st'], new)


def _step(robot, C, x, y, z, yaw, g):
    robot.step(float(x), float(y), float(z), ROLL, 0.0, float(yaw), float(g))
    C['steps'] += 1
    _feed(robot, C)
    return robot.now()


def _tcp(robot):
    t = robot.now().tcp
    return [float(v) for v in t]


def _go(robot, C, x, y, z, yaw, g, lin=LIN_FAST, tol=0.004, settle=12, goal_fn=None):
    """Advance the commanded target toward (x,y,z,yaw) by <= lin per step, then hold until the
    measured TCP is within tol (or `settle` extra steps). goal_fn() may return an updated (x, y)."""
    t = _tcp(robot)
    cur = np.array(t[:3])
    cy = t[5]
    for _ in range(400):
        if goal_fn is not None:
            g2 = goal_fn()
            if g2 is not None:
                x, y = g2
        goal = np.array([x, y, z])
        d = goal - cur
        n = float(np.linalg.norm(d))
        dy = _wrap(yaw - cy)
        if n <= lin and abs(dy) <= YAW_STEP:
            cur = goal
            cy = yaw
            break
        if n > lin:
            cur = cur + d * (lin / n)
        if abs(dy) > YAW_STEP:
            cy = cy + YAW_STEP * (1 if dy > 0 else -1)
        else:
            cy = yaw
        _step(robot, C, cur[0], cur[1], cur[2], cy, g)
    for _ in range(settle + 1):
        if goal_fn is not None:
            g2 = goal_fn()
            if g2 is not None:
                x, y = g2
        f = _step(robot, C, x, y, z, yaw, g)
        err = math.sqrt((f.tcp[0] - x) ** 2 + (f.tcp[1] - y) ** 2 + (f.tcp[2] - z) ** 2)
        if err < tol and abs(_wrap(float(f.tcp[5]) - yaw)) < 0.04:
            break
    return robot.now()


def _hold(robot, C, n, g):
    t = _tcp(robot)
    for _ in range(int(n)):
        _step(robot, C, t[0], t[1], t[2], t[5], g)
    return robot.now()


def _result(C, **kw):
    out = dict(kw)
    out['steps'] = C['steps']
    out['step'] = C['st']['step']
    out['state'] = _enc_state(C['st'])
    return out


def _load_state(state):
    st = _dec_state(state) if isinstance(state, str) else None
    return st if st is not None else _new_state()


def act_observe(robot, state='', max_steps=90):
    """Hold still (gripper open) at the current pose, tracking cubes, until the highlight discs
    have been seen and have disappeared (or max_steps). Returns the tracker state."""
    st = _load_state(state)
    C = _ctx(robot, st)
    t = _tcp(robot)
    k = 0
    while k < int(max_steps):
        _step(robot, C, t[0], t[1], t[2], t[5], 1.0)
        k += 1
        if st['hl_frames'] >= 3 and st['hl_gone'] >= 2:
            break
    nhl = 0
    if not st['hl_done'] and st['hl_frames'] >= 3:
        nhl = _finalize_highlight(st)
    elif st['hl_done']:
        nhl = sum(1 for q in st['tracks'] if q[5] & HL_FLAG)
    return _result(C, highlighted=nhl, hl_frames=st['hl_frames'], ncubes=len(st['tracks']))


def act_press(robot, state='', x=None, y=None):
    """Press the button (perceived centre from the tracker state, or x/y) with a closed gripper,
    then rise and reopen. Returns min TCP z reached and the tracker state."""
    st = _load_state(state)
    C = _ctx(robot, st)
    b = st['button']
    if x is not None and y is not None:
        b = [x, y]
    if b is None:
        return _result(C, pressed=False, reason='no button')
    bx, by = b[0] + BUTTON_OFFSET[0], b[1] + BUTTON_OFFSET[1]
    t = _tcp(robot)
    if t[2] < HOVER_Z - 0.01:
        _go(robot, C, t[0], t[1], HOVER_Z, t[5], 1.0, settle=2)
    _go(robot, C, bx, by, HOVER_Z, 0.0, 1.0, settle=4, tol=0.006)
    _hold(robot, C, 5, -1.0)
    _go(robot, C, bx, by, 0.05, 0.0, -1.0, settle=0)
    zs = []
    zc = 0.05
    for _ in range(30):
        zc = max(PRESS_Z, zc - 0.004)
        f = _step(robot, C, bx, by, zc, 0.0, -1.0)
        zs.append(float(f.tcp[2]))
        if zc <= PRESS_Z and len(zs) > 3 and abs(zs[-1] - zs[-3]) < 0.0007:
            break
    _hold(robot, C, 4, -1.0)
    zmin = min(zs) if zs else None
    _go(robot, C, bx, by, HOVER_Z, 0.0, -1.0, settle=2, tol=0.008)
    _hold(robot, C, 4, 1.0)
    return _result(C, pressed=True, min_tcp_z=zmin)


def _cube_top_points(f, cx, cy, r=0.032):
    """Wrist-camera cube points (z 0.03-0.06) within r of (cx, cy)."""
    D = getattr(f, 'wrist_depth', None)
    if D is None:
        return np.zeros((0, 2))
    pw = _world_points(D, f.wrist_K, f.wrist_extrinsic)
    z = np.nan_to_num(pw[..., 2], nan=-1.0)
    m = (z > 0.03) & (z < 0.06)
    p = pw[m][:, :2]
    if len(p) == 0:
        return p
    return p[np.hypot(p[:, 0] - cx, p[:, 1] - cy) < r]


def _yaw_of(p):
    """Edge angle in (-pi/4, pi/4] of a square footprint via minimum-area bounding box."""
    q = p - p.mean(0)
    best = None
    for k in range(180):
        a = k * math.pi / 360.0
        c, s = math.cos(a), math.sin(a)
        x = q[:, 0] * c + q[:, 1] * s
        y = -q[:, 0] * s + q[:, 1] * c
        area = float(np.ptp(x) * np.ptp(y))
        if best is None or area < best[0]:
            best = (area, a)
    a = best[1]
    if a > math.pi / 4:
        a -= math.pi / 2
    return a


def _refine(robot, cx, cy):
    p = _cube_top_points(robot.now(), cx, cy)
    if len(p) < 80:
        return None
    c = np.median(p, 0)
    p2 = _cube_top_points(robot.now(), float(c[0]), float(c[1]))
    if len(p2) < 80:
        p2 = p
    c = np.median(p2, 0)
    return float(c[0]), float(c[1]), _yaw_of(p2), len(p2)


def act_pick(robot, state='', target=0, place_back=True):
    """Pick the tracked cube `target` (index into the tracker state): hover over its live tracked
    position, wait while it moves, refine centre/yaw from the wrist camera, grasp, lift, check the
    fingers and (if place_back) put it down where it was and release. Returns held + state."""
    st = _load_state(state)
    C = _ctx(robot, st)
    tr = st['tracks']
    i = int(target)
    if i < 0 or i >= len(tr):
        return _result(C, held=False, reason='bad target')

    def goal():
        q = st['tracks'][i]
        return (q[0] + CUBE_OFFSET[0], q[1] + CUBE_OFFSET[1])

    t = _tcp(robot)
    if t[2] < HOVER_Z - 0.01:
        _go(robot, C, t[0], t[1], HOVER_Z, t[5], 1.0, settle=2, tol=0.01)
    gx, gy = goal()
    t = _tcp(robot)
    _go(robot, C, gx, gy, HOVER_Z, t[5], 1.0, settle=6, tol=0.004, goal_fn=goal)
    # wait while the target is moving (swap in progress)
    waited = 0
    while waited < 70:
        q = st['tracks'][i]
        if math.hypot(q[2], q[3]) < 0.0008 and st['quiet'] >= 2:
            break
        gx, gy = goal()
        _step(robot, C, gx, gy, HOVER_Z, _tcp(robot)[5], 1.0)
        waited += 1
    gx, gy = goal()
    _go(robot, C, gx, gy, HOVER_Z, _tcp(robot)[5], 1.0, settle=4, tol=0.003, goal_fn=goal)
    q = st['tracks'][i]
    r = _refine(robot, q[0], q[1])
    yaw = _tcp(robot)[5]
    found = r is not None
    if r is not None:
        q[0], q[1] = r[0], r[1]
        yaw = r[2]
        gx, gy = r[0] + CUBE_OFFSET[0], r[1] + CUBE_OFFSET[1]
        _go(robot, C, gx, gy, HOVER_Z, yaw, 1.0, settle=4, tol=0.003)
        r2 = _refine(robot, r[0], r[1])
        if r2 is not None and math.hypot(r2[0] - r[0], r2[1] - r[1]) < 0.015:
            q[0], q[1] = r2[0], r2[1]
            gx, gy = r2[0] + CUBE_OFFSET[0], r2[1] + CUBE_OFFSET[1]
            if abs(_wrap(r2[2] - yaw)) < 0.2:
                yaw = r2[2]
    _go(robot, C, gx, gy, 0.06, yaw, 1.0, settle=0)
    _go(robot, C, gx, gy, GRASP_Z, yaw, 1.0, lin=LIN_SLOW, settle=8, tol=0.003)
    _hold(robot, C, 7, -1.0)
    st['tracks'][i][5] = st['tracks'][i][5] | HELD_FLAG
    f = _go(robot, C, gx, gy, LIFT_Z, yaw, -1.0, settle=2, tol=0.006)
    fing = [float(v) for v in f.fingers]
    held = min(fing) > FINGER_HELD
    if held and place_back:
        _go(robot, C, gx, gy, PLACE_Z + 0.03, yaw, -1.0, settle=0)
        _go(robot, C, gx, gy, PLACE_Z, yaw, -1.0, lin=LIN_SLOW, settle=6, tol=0.003)
        _hold(robot, C, 6, 1.0)
    else:
        _hold(robot, C, 5, 1.0)
    tt = _tcp(robot)
    q = st['tracks'][i]
    q[5] = q[5] & ~HELD_FLAG
    if held:
        q[5] = q[5] | DONE_FLAG
    q[0], q[1], q[2], q[3], q[6] = (tt[0] - CUBE_OFFSET[0], tt[1] - CUBE_OFFSET[1], 0.0, 0.0, 0) if held else (q[0], q[1], 0.0, 0.0, 0)
    _go(robot, C, tt[0], tt[1], HOVER_Z, yaw, 1.0, settle=0)
    return _result(C, held=held, target=i, found=found, fingers=fing, yaw=yaw, waited=waited)


def act_hold(robot, state='', steps=20):
    """Keep the robot still with an open gripper for `steps` control steps, tracking cubes."""
    st = _load_state(state)
    C = _ctx(robot, st)
    _hold(robot, C, int(steps), 1.0)
    return _result(C, held_steps=int(steps))

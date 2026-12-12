"""Motion + act tools for PickHighlight (RoboMME-Plus).

Every act tool keeps tracking all cubes on every control step (front + wrist RGB-D), because the
cubes are shuffled continuously after the highlight vanishes.  Tracker state travels between
decisions in the result field "state" (compact text, parsed by perceive_decide).
"""

VMAX = 0.013         # metres per control step for the commanded point
VMAX_SLOW = 0.006
YAW_RATE = 0.08      # radians per control step
HOVER_Z = 0.15
TRANSIT_Z = 0.17
GRASP_Z = 0.02       # TCP height for grasping a ~3.8 cm cube on the table (expert waypoint)
PLACE_Z = 0.022
PRESS_Z = 0.007      # commanded press depth (expert waypoint); the button stops the TCP ~0.024
GRASP_OFFSET = (-0.0015, -0.0008)   # TCP command = overhead wrist estimate + offset (demos)
BUTTON_OFFSET = (-0.004, -0.001)    # TCP command = perceived button disc centre + offset (demos)
HELD_MIN = 0.008     # finger width (each) above which a closed gripper holds a cube
OBS_POSE = (-0.06, 0.0, 0.50)       # high overview pose (start pose height)


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _encode(tracks):
    """Tracks as compact text: 'x,y,vx,vy,miss,gone,cr,cg;...'."""
    out = []
    for t in tracks:
        t = _norm_track(t)
        out.append(','.join(['%.5f' % t[0], '%.5f' % t[1], '%.5f' % t[2], '%.5f' % t[3],
                             str(int(t[4])), str(int(t[5])), '%.4f' % t[6], '%.4f' % t[7]]))
    return ';'.join(out)


def _new_state(robot, tracks, button):
    f = robot.now()
    t = f.tcp
    return {'tracks': [_norm_track(x) for x in (tracks or [])],
            'excl': (button[:2] if button else None), 'hold': None,
            'cmd': [float(t[0]), float(t[1]), float(t[2])], 'yaw': float(t[5]), 'n': 0, 'nf': 0}


def _absorb(robot, st, before):
    """Update tracks with the frames produced since index `before` of robot.frames()."""
    fr = robot.frames()
    new = fr[before:] if before < len(fr) else [robot.now()]
    for f in new[-2:]:
        if st['tracks']:
            st['tracks'], _ = _track_update(st['tracks'], f, ('front', 'wrist'), st['excl'], st['hold'])
            if st['hold'] is not None:
                st['tracks'][st['hold']][0] = float(f.tcp[0])
                st['tracks'][st['hold']][1] = float(f.tcp[1])
        st['nf'] += 1
    return robot.now()


def _step(robot, st, x, y, z, yaw, grip):
    before = len(robot.frames())
    robot.step(float(x), float(y), float(z), math.pi, 0.0, float(yaw), float(grip))
    st['n'] += 1
    st['cmd'] = [float(x), float(y), float(z)]
    st['yaw'] = float(yaw)
    return _absorb(robot, st, before)


def _toward(st, gx, gy, gz, gyaw, vmax):
    c = st['cmd']
    d = np.array([gx - c[0], gy - c[1], gz - c[2]])
    n = float(np.linalg.norm(d))
    if n > vmax:
        d = d * vmax / n
    dy = _wrap(gyaw - st['yaw'])
    dy = max(-YAW_RATE, min(YAW_RATE, dy))
    return c[0] + d[0], c[1] + d[1], c[2] + d[2], st['yaw'] + dy


def _goto(robot, st, gx, gy, gz, gyaw, grip, vmax=VMAX, tol=0.004, max_steps=150, settle=25, target=None):
    """Move the commanded point toward (gx, gy, gz, gyaw); if `target` (track index) is given, the
    xy goal follows that track (plus GRASP_OFFSET).  Stops when the measured TCP is within tol, or
    `settle` steps after the commanded point reached the goal, or after max_steps."""
    f = robot.now()
    since = 0
    for i in range(int(max_steps)):
        if target is not None and st['tracks']:
            tr = st['tracks'][target]
            gx, gy = tr[0] + GRASP_OFFSET[0], tr[1] + GRASP_OFFSET[1]
        x, y, z, yw = _toward(st, gx, gy, gz, gyaw, vmax)
        f = _step(robot, st, x, y, z, yw, grip)
        reached = abs(x - gx) < 1e-6 and abs(y - gy) < 1e-6 and abs(z - gz) < 1e-6 and abs(_wrap(yw - gyaw)) < 1e-6
        err = math.sqrt((f.tcp[0] - gx) ** 2 + (f.tcp[1] - gy) ** 2 + (f.tcp[2] - gz) ** 2)
        yerr = abs(_wrap(float(f.tcp[5]) - gyaw))
        if reached:
            since += 1
            if (err < tol and yerr < 0.05) or since > settle:
                break
    return f


def _hold(robot, st, n, grip):
    c = st['cmd']
    f = robot.now()
    for _ in range(int(n)):
        f = _step(robot, st, c[0], c[1], c[2], st['yaw'], grip)
    return f


def _result(st, **kw):
    out = {'state': _encode(st['tracks'])}
    out.update(kw)
    out['steps'] = st['n']
    return out


def _yaw_of(points_xy):
    """Edge angle of a square footprint, in [-pi/4, pi/4), via minimum-area box."""
    p = points_xy - points_xy.mean(0)
    best, best_a = None, 0.0
    for k in range(0, 90, 2):
        a = k * math.pi / 180.0
        c, s = math.cos(a), math.sin(a)
        x = p[:, 0] * c + p[:, 1] * s
        y = -p[:, 0] * s + p[:, 1] * c
        area = (np.percentile(x, 97) - np.percentile(x, 3)) * (np.percentile(y, 97) - np.percentile(y, 3))
        if best is None or area < best:
            best, best_a = area, a
    if best_a >= math.pi / 4:
        best_a -= math.pi / 2
    return best_a


def _overhead_cube(robot, st, x, y, radius=0.03):
    """Wrist-camera top-face estimate [x, y, yaw, npts, cr, cg] of the cube near world (x, y)."""
    f = robot.now()
    p = _top_points(f, 'wrist', tcp_excl=False, excl=st['excl'])
    if p is None or len(p) < 30:
        return None
    sel = np.hypot(p[:, 0] - x, p[:, 1] - y) < radius
    if sel.sum() < 30:
        return None
    c = p[sel, :2].mean(0)
    sel = np.hypot(p[:, 0] - c[0], p[:, 1] - c[1]) < 0.024
    q = p[sel]
    if len(q) < 30:
        return None
    c = q[:, :2].mean(0)
    return [float(c[0]), float(c[1]), float(_yaw_of(q[:, :2])), int(len(q)),
            float(np.median(q[:, 2])), float(np.median(q[:, 3]))]


def _colour_ok(track, cube):
    if track[6] < 0 or cube is None:
        return True
    return math.hypot(cube[4] - track[6], cube[5] - track[7]) <= 0.025


def _pick_yaw(cube_yaw, current):
    """Gripper yaw equivalent to the cube's (mod pi/2) closest to `current` (0 -> within +-pi/4)."""
    best = None
    for k in (-2, -1, 0, 1, 2):
        cand = cube_yaw + k * math.pi / 2
        if abs(cand) > 2.6:
            continue
        if best is None or abs(_wrap(cand - current)) < abs(_wrap(best - current)):
            best = cand
    return best if best is not None else cube_yaw


def _disc_count(frame, button):
    n = 0
    for cam in ('wrist', 'front'):
        d = _disc_points(frame, cam)
        if len(d) and button is not None:
            d = d[np.hypot(d[:, 0] - button[0], d[:, 1] - button[1]) > 0.05]
        n += len(d)
    return n


def act_observe(robot, steps=90, tracks=None, button=None, highlight=None):
    """Hold still at the current (start) pose and watch for the white highlight discs (shown from
    ~step 10 for 25-45 steps while the cubes stand still).  The cube list and highlight flags are
    taken from the highlighted frame with the most highlighted cubes; afterwards every cube is
    tracked (the shuffle starts when the discs vanish).  Returns state, highlight flags (one per
    track), button position and whether discs were seen."""
    f = robot.now()
    t = f.tcp
    hold_pose = [float(t[0]), float(t[1]), float(t[2])]
    yaw = float(t[5])
    st = _new_state(robot, tracks, button)
    btn = button
    hl = [bool(h) for h in highlight] if highlight else None
    seen = False
    after = 0
    best_n = 0
    for i in range(int(steps)):
        f = _step(robot, st, hold_pose[0], hold_pose[1], hold_pose[2], yaw, 1.0)
        if btn is None:
            b = _button_of(f)
            if b is not None:
                btn = b[:3]
                st['excl'] = btn[:2]
        cur = None
        flags = []
        if _disc_count(f, btn) >= 300:
            cur = _init_cubes(f, btn)
            flags = [_is_highlighted(c) for c in cur]
        if cur is not None and sum(flags) >= 1:
            seen = True
            after = 0
            if sum(flags) >= best_n:
                best_n = sum(flags)
                hl = flags
                st['tracks'] = _tracks_from(cur)
        elif seen:
            after += 1
            if after >= 3:
                break
    if btn is None:
        b = _button_of(robot.now())
        btn = b[:3] if b is not None else None
    if hl is None or len(hl) != len(st['tracks']):
        hl = [False] * len(st['tracks'])
    return _result(st, highlight=[1 if h else 0 for h in hl], seen=seen,
                   button=btn, ncubes=len(st['tracks']))


def act_press_button(robot, x, y, tracks=None):
    """Press the button whose perceived disc centre is world (x, y): approach at transit height with a
    closed gripper, descend to PRESS_Z, rise back.  Cubes are tracked throughout."""
    st = _new_state(robot, tracks, [x, y])
    bx, by = x + BUTTON_OFFSET[0], y + BUTTON_OFFSET[1]
    f = robot.now()
    z0 = max(float(f.tcp[2]), HOVER_Z)
    _goto(robot, st, f.tcp[0], f.tcp[1], z0, 0.0, -1.0, max_steps=40)
    _goto(robot, st, bx, by, HOVER_Z, 0.0, -1.0, max_steps=120)
    _goto(robot, st, bx, by, 0.045, 0.0, -1.0, max_steps=40, tol=0.006)
    zs = []
    for k in range(30):
        zc = max(PRESS_Z, 0.045 - 0.004 * (k + 1))
        f = _step(robot, st, bx, by, zc, 0.0, -1.0)
        zs.append(float(f.tcp[2]))
        if zc <= PRESS_Z and len(zs) > 4 and abs(zs[-1] - zs[-4]) < 0.0008:
            break
    _hold(robot, st, 3, -1.0)
    zmin = min(zs) if zs else None
    _goto(robot, st, bx, by, HOVER_Z, 0.0, -1.0, max_steps=60, tol=0.01)
    return _result(st, pressed=True, min_tcp_z=zmin)


def act_look(robot, steps=25, tracks=None, button=None):
    """Rise to the high overview pose and watch for `steps` control steps (re-acquires lost cubes)."""
    st = _new_state(robot, tracks, button)
    f = robot.now()
    _goto(robot, st, f.tcp[0], f.tcp[1], max(float(f.tcp[2]), TRANSIT_Z), 0.0, 1.0, max_steps=30, tol=0.01)
    _goto(robot, st, OBS_POSE[0], OBS_POSE[1], OBS_POSE[2], 0.0, 1.0, max_steps=80, tol=0.01)
    _hold(robot, st, int(steps), 1.0)
    return _result(st)


def act_pick(robot, target, tracks=None, button=None, place_back=True):
    """Pick the tracked cube `target` (index into tracks): follow it at hover height until it is
    under the gripper and still, align yaw from the overhead wrist view, descend, grasp, lift to
    HOVER_Z and (place_back) put it down where it was.  Returns state, held, refined position."""
    st = _new_state(robot, tracks, button)
    k = int(target)
    if not st['tracks'] or k < 0 or k >= len(st['tracks']):
        return _result(st, held=False, error='bad target')
    f = robot.now()
    if f.tcp[2] < HOVER_Z - 0.01:
        _goto(robot, st, f.tcp[0], f.tcp[1], HOVER_Z, st['yaw'], 1.0, max_steps=40, tol=0.01)
    # open the gripper while travelling
    tr = st['tracks'][k]
    far = math.hypot(tr[0] - f.tcp[0], tr[1] - f.tcp[1]) > 0.12
    if far:
        _goto(robot, st, tr[0], tr[1], TRANSIT_Z, 0.0, 1.0, max_steps=90, tol=0.03, target=k)
    _goto(robot, st, tr[0], tr[1], HOVER_Z, 0.0, 1.0, max_steps=60, tol=0.006, target=k)
    # wait until the cube is still under the gripper, following it
    still = 0
    cube = None
    for i in range(60):
        tr = st['tracks'][k]
        gx, gy = tr[0] + GRASP_OFFSET[0], tr[1] + GRASP_OFFSET[1]
        x, y, z, yw = _toward(st, gx, gy, HOVER_Z, st['yaw'], VMAX)
        f = _step(robot, st, x, y, z, yw, 1.0)
        c = _overhead_cube(robot, st, tr[0], tr[1])
        sp = math.hypot(tr[2], tr[3])
        near = math.hypot(f.tcp[0] - gx, f.tcp[1] - gy) < 0.006
        if c is not None and sp < 0.0006 and near and math.hypot(c[0] - tr[0], c[1] - tr[1]) < 0.012:
            still += 1
            cube = c
            if still >= 3:
                break
        else:
            still = 0
    if cube is None:
        tr = st['tracks'][k]
        cube = _overhead_cube(robot, st, tr[0], tr[1], radius=0.035)
    if cube is None:
        return _result(st, held=False, found=False)
    if not _colour_ok(st['tracks'][k], cube):
        # the cube under the gripper is not the tracked one: mark the track lost (re-acquire later)
        t = st['tracks'][k]
        st['tracks'][k] = [t[0], t[1], 0.0, 0.0, max(int(t[4]), 41), 3, t[6], t[7]]
        _goto(robot, st, f.tcp[0], f.tcp[1], TRANSIT_Z, st['yaw'], 1.0, max_steps=15, tol=0.02)
        return _result(st, held=False, found=False, mismatch=True)
    yaw = _pick_yaw(cube[2], 0.0)
    gx, gy = cube[0] + GRASP_OFFSET[0], cube[1] + GRASP_OFFSET[1]
    _goto(robot, st, gx, gy, HOVER_Z, yaw, 1.0, max_steps=30, tol=0.004)
    c2 = _overhead_cube(robot, st, cube[0], cube[1], radius=0.02)
    if c2 is not None and _colour_ok(st['tracks'][k], c2):
        if abs(_wrap(c2[2] - cube[2])) < 0.25:
            yaw = _pick_yaw(c2[2], 0.0)
        cube = c2
        gx, gy = cube[0] + GRASP_OFFSET[0], cube[1] + GRASP_OFFSET[1]
    st['tracks'][k][0] = cube[0]
    st['tracks'][k][1] = cube[1]
    _goto(robot, st, gx, gy, 0.06, yaw, 1.0, max_steps=40, tol=0.005)
    _goto(robot, st, gx, gy, GRASP_Z, yaw, 1.0, vmax=VMAX_SLOW, max_steps=40, tol=0.004)
    st['hold'] = k
    _hold(robot, st, 14, -1.0)
    f = _goto(robot, st, gx, gy, HOVER_Z, yaw, -1.0, max_steps=50, tol=0.008)
    f = _hold(robot, st, 2, -1.0)
    fingers = [float(v) for v in f.fingers]
    held = min(fingers) > HELD_MIN
    if held and place_back:
        _goto(robot, st, gx, gy, PLACE_Z + 0.03, yaw, -1.0, max_steps=40, tol=0.006)
        _goto(robot, st, gx, gy, PLACE_Z, yaw, -1.0, vmax=VMAX_SLOW, max_steps=25, tol=0.004)
        _hold(robot, st, 10, 1.0)
        st['hold'] = None
        _goto(robot, st, gx, gy, HOVER_Z, yaw, 1.0, max_steps=40, tol=0.01)
    elif not held:
        st['hold'] = None
        _hold(robot, st, 8, 1.0)
    st['hold'] = None
    return _result(st, held=held, found=True, x=cube[0], y=cube[1], fingers=fingers)

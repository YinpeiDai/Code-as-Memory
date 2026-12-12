"""Act tools for PickHighlight (RoboMME-Plus): observe, press button, pick-and-replace with live tracking."""

MAX_LIN = 0.011      # metres per control step (travel)
MAX_DESC = 0.010     # metres per step while descending
MAX_YAW = 0.08       # radians per control step
HOVER_Z = 0.13
LIFT_Z = 0.15
GRASP_Z = 0.020      # TCP height to grasp a 4 cm cube (demo grasps 0.018-0.021)
PLACE_Z = 0.016
PRESS_Z = 0.006      # commanded press depth (demo command); button stops the TCP near 0.024
BUTTON_OFFSET = (-0.008, 0.0)   # command = perceived grey cap centre + offset (demo press vs wrist cap)
FINGER_HELD = 0.007


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _new_state(tracks):
    tr = [[float(t[0]), float(t[1])] for t in (tracks or [])]
    return {'tracks': tr, 'vel': [[0.0, 0.0] for _ in tr], 'held': -1,
            'votes': [0 for _ in tr], 'still': 0, 'last_step': None, 'button': None}


def _mk(robot, st):
    """Controller context as a dict: commanded pose plus tracking state."""
    f = robot.now()
    return {'robot': robot, 'st': st, 'n': len(robot.frames()),
            'cmd': [float(f.tcp[0]), float(f.tcp[1]), float(f.tcp[2])],
            'yaw': float(f.tcp[5]), 'grip': 1.0}


def _tick(c, x, y, z, yaw, grip):
    """One control step to (x,y,z,yaw); then track all new frames."""
    c['cmd'] = [x, y, z]
    c['yaw'] = yaw
    c['grip'] = grip
    robot = c['robot']
    f = robot.step(x, y, z, math.pi, 0.0, yaw, grip)
    fr = robot.frames()
    new = fr[c['n']:]
    c['n'] = len(fr)
    if new:
        _run_frames(new, c['st'])
    return f


def _toward(c, gx, gy, gz, gyaw, grip, lin=MAX_LIN):
    """One rate-limited step of the command toward a goal; returns remaining command distance."""
    p = c['cmd']
    d = [gx - p[0], gy - p[1], gz - p[2]]
    n = math.sqrt(d[0] ** 2 + d[1] ** 2 + d[2] ** 2)
    s = 1.0 if n <= lin else lin / n
    dy = _wrap(gyaw - c['yaw'])
    if abs(dy) > MAX_YAW:
        dy = MAX_YAW if dy > 0 else -MAX_YAW
    _tick(c, p[0] + d[0] * s, p[1] + d[1] * s, p[2] + d[2] * s, c['yaw'] + dy, grip)
    return n * (1.0 - s)


def _goto(c, gx, gy, gz, gyaw, grip, lin=MAX_LIN, tol=0.004, settle=12):
    """Move the command to a fixed goal then wait until the measured TCP is within tol."""
    for _ in range(400):
        if _toward(c, gx, gy, gz, gyaw, grip, lin) <= 1e-9 and abs(_wrap(gyaw - c['yaw'])) < 1e-6:
            break
    for _ in range(settle):
        f = c['robot'].now()
        if math.sqrt((f.tcp[0] - gx) ** 2 + (f.tcp[1] - gy) ** 2 + (f.tcp[2] - gz) ** 2) < tol:
            break
        _tick(c, gx, gy, gz, gyaw, grip)
    return c['robot'].now()


def _hold(c, n, grip=None):
    g = c['grip'] if grip is None else grip
    for _ in range(int(n)):
        _tick(c, c['cmd'][0], c['cmd'][1], c['cmd'][2], c['yaw'], g)


def act_observe(robot, tracks=None, votes=None, hl_last=-1, hlframes=0, max_steps=110):
    """Hold still at the start pose (wide wrist view) while highlights show and the first shuffle runs.
    Stops when highlights have been seen, have vanished, and cubes have been still again for a while."""
    st = _new_state(tracks)
    if votes and len(votes) == len(st['tracks']):
        st['votes'] = [int(v) for v in votes]
    st['hlframes'] = int(hlframes or 0)
    st['hl_last'] = int(hl_last) if hl_last is not None else -1
    c = _mk(robot, st)
    f0 = robot.now()
    steps = 0
    seen_motion_after = False
    for k in range(int(max_steps)):
        _tick(c, float(f0.tcp[0]), float(f0.tcp[1]), float(f0.tcp[2]), float(f0.tcp[5]), 1.0)
        steps += 1
        f = robot.now()
        stp = int(f.step)
        hl_on = st.get('hl_last', -1) == stp
        if st.get('hlframes', 0) >= 3 and not hl_on:
            if st.get('moving_last', -1) > st.get('hl_last', -1):
                seen_motion_after = True
            if seen_motion_after and st.get('still', 0) >= 4:
                break
    return {"steps": steps, "hlframes": st.get('hlframes', 0), "ntracks": len(st['tracks']),
            "votes": st['votes'], "still": st.get('still', 0)}


def act_press_button(robot, x, y, tracks=None):
    """Press the button whose grey cap centre is perceived at world (x, y) with a closed gripper, then rise."""
    st = _new_state(tracks)
    c = _mk(robot, st)
    bx, by = x + BUTTON_OFFSET[0], y + BUTTON_OFFSET[1]
    f = robot.now()
    if f.tcp[2] < 0.09:
        _goto(c, c['cmd'][0], c['cmd'][1], 0.10, c['yaw'], c['grip'], settle=2, tol=0.01)
    _goto(c, bx, by, 0.10, 0.0, 1.0, settle=6, tol=0.004)
    _hold(c, 4, -1.0)
    _goto(c, bx, by, 0.045, 0.0, -1.0, settle=0)
    zs = []
    for k in range(16):
        zc = max(PRESS_Z, 0.045 - 0.004 * (k + 1))
        f = _tick(c, bx, by, zc, 0.0, -1.0)
        zs.append(float(f.tcp[2]))
    _hold(c, 3, -1.0)
    _goto(c, bx, by, 0.10, 0.0, -1.0, settle=0)
    _hold(c, 3, 1.0)
    return {"pressed": True, "min_tcp_z": min(zs)}


def _target_still(st, ti, hist):
    hist.append(list(st['tracks'][ti]))
    if len(hist) > 6:
        hist.pop(0)
    if len(hist) < 4:
        return False
    a = hist[-4]
    b = hist[-1]
    return math.hypot(a[0] - b[0], a[1] - b[1]) < 0.002


def act_pick(robot, tracks, target, max_steps=420, min_wait=0):
    """Pick the tracked cube `target` (index into tracks), lift it, put it back down and release.
    Tracks every cube each step (they shuffle); re-aims while the target moves and only descends
    when it is still. Returns held/placed and the final target position."""
    st = _new_state(tracks)
    ti = int(target)
    c = _mk(robot, st)
    P0 = None
    hist = []
    yaw = 0.0
    held = False
    attempts = 0
    aborts = 0
    waited = 0
    budget = int(max_steps)
    f = robot.now()
    if f.tcp[2] < HOVER_Z - 0.02:
        _goto(c, c['cmd'][0], c['cmd'][1], HOVER_Z, c['yaw'], 1.0, settle=0)
    while len(robot.frames()) < budget and attempts < 2:
        t = st['tracks'][ti]
        gx, gy = t[0] + CUBE_OFFSET[0], t[1] + CUBE_OFFSET[1]
        P = st.get('_P')
        if P is not None and len(P):
            yv = _cube_yaw(P, t)
            if yv is not None:
                yaw = yv
        still = _target_still(st, ti, hist)
        rem = _toward(c, gx, gy, HOVER_Z, yaw, 1.0)
        f = robot.now()
        exy = math.hypot(f.tcp[0] - gx, f.tcp[1] - gy)
        if not (still and rem < 0.003 and exy < 0.006 and abs(_wrap(yaw - float(f.tcp[5]))) < 0.08):
            continue
        if waited < int(min_wait):
            waited += 1
            continue
        # descend while the target stays put
        lock = list(st['tracks'][ti])
        ok = True
        far = 0
        z = c['cmd'][2]
        while z > GRASP_Z + 1e-6:
            z = max(GRASP_Z, z - MAX_DESC)
            t = st['tracks'][ti]
            if math.hypot(t[0] - lock[0], t[1] - lock[1]) > 0.006:
                far += 1
                if far >= 2:
                    ok = False
                    break
            else:
                far = 0
            ax, ay = gx, gy
            if c['cmd'][2] > 0.06:
                ax, ay = t[0] + CUBE_OFFSET[0], t[1] + CUBE_OFFSET[1]
                gx, gy = ax, ay
            _tick(c, ax, ay, z, yaw, 1.0)
        if not ok:
            aborts += 1
            _goto(c, c['cmd'][0], c['cmd'][1], HOVER_Z, yaw, 1.0, settle=0)
            hist = []
            continue
        for _ in range(4):
            f = robot.now()
            if f.tcp[2] < GRASP_Z + 0.004:
                break
            _tick(c, gx, gy, GRASP_Z, yaw, 1.0)
        _hold(c, 8, -1.0)
        attempts += 1
        f = robot.now()
        held = float(min(f.fingers)) > FINGER_HELD
        if not held:
            _hold(c, 5, 1.0)
            _goto(c, gx, gy, HOVER_Z, yaw, 1.0, settle=0)
            hist = []
            continue
        _goto(c, gx, gy, LIFT_Z, yaw, -1.0, lin=MAX_LIN, settle=2, tol=0.01)
        f = robot.now()
        still_held = float(min(f.fingers)) > FINGER_HELD
        # place back where it was taken, unless another cube moved there
        px, py = gx, gy
        for k, o in enumerate(st['tracks']):
            if k != ti and math.hypot(o[0] - (px - CUBE_OFFSET[0]), o[1] - (py - CUBE_OFFSET[1])) < 0.05:
                px, py = _free_spot(st['tracks'], ti, px, py)
                break
        _goto(c, px, py, PLACE_Z + 0.03, yaw, -1.0, settle=0)
        _goto(c, px, py, PLACE_Z, yaw, -1.0, lin=0.008, settle=4, tol=0.006)
        _hold(c, 6, 1.0)
        _goto(c, px, py, 0.10, yaw, 1.0, settle=0)
        t = st['tracks'][ti]
        return {"held": True, "lifted_held": still_held, "placed": True, "attempts": attempts,
                "aborts": aborts, "x": t[0], "y": t[1], "steps": len(robot.frames())}
    t = st['tracks'][ti]
    return {"held": False, "attempts": attempts, "aborts": aborts, "x": t[0], "y": t[1],
            "steps": len(robot.frames())}


def _free_spot(tracks, ti, px, py):
    """Nearest command point around (px,py) whose cube location is >= 6 cm from every other cube."""
    best = None
    for r in (0.0, 0.03, 0.05, 0.07, 0.09):
        for k in range(12 if r > 0 else 1):
            a = 2 * math.pi * k / 12
            qx, qy = px + r * math.cos(a), py + r * math.sin(a)
            cx, cy = qx - CUBE_OFFSET[0], qy - CUBE_OFFSET[1]
            if cx < -0.40 or cx > 0.10 or abs(cy) > 0.30:
                continue
            dmin = min([math.hypot(o[0] - cx, o[1] - cy) for k2, o in enumerate(tracks) if k2 != ti] or [1.0])
            if dmin >= 0.06:
                return qx, qy
            if best is None or dmin > best[0]:
                best = (dmin, qx, qy)
    return (best[1], best[2]) if best else (px, py)

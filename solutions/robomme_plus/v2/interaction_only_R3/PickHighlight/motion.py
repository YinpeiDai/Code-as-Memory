"""Motion helpers and act tools for PickHighlight (RoboMME-Plus).
Every act tracks all cubes live from the front camera (same code as perceive_decide) so it can
wait out cube shuffles and abort a grasp if cubes start moving."""

FAST = 0.025         # m per control step, free-space travel
SLOW = 0.01          # m per control step near the table
MAX_YAW = 0.12       # rad per control step
SAFE_Z = 0.30        # gripper above this height is outside the front camera view
APPROACH_Z = 0.07
GRASP_Z = 0.02       # TCP height to grasp a 4 cm cube resting on the table
LIFT_Z = 0.11
PLACE_Z = 0.03
PRESS_Z = 0.005
# TCP command = perceived wrist-camera centre + offset (carried over from the regular-RoboMME policy)
CUBE_OFFSET = (-0.007, -0.001)
BUTTON_OFFSET = (-0.0155, -0.002)
NEED_STATIC = 46     # steps of no shuffle wanted from descent start to release (lift done at ~30)
HELD_MIN = 0.006
HELD_MAX = 0.033


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _sync(st, robot):
    """Feed every not-yet-seen produced frame into the tracking state."""
    fs = robot.frames()
    for f in fs[st.get('nseen', 0):]:
        _feed(st, f, watch_hl=False)
    st['nseen'] = len(fs)


def _step(robot, st, x, y, z, yaw, grip):
    robot.step(x, y, z, math.pi, 0.0, yaw, grip)
    _sync(st, robot)
    return robot.now()


def _go(robot, st, x, y, z, yaw, grip, speed=FAST, settle=25, tol=0.004, abort=False):
    """Interpolate TCP to target; returns False if aborted because cubes started moving."""
    f = robot.now()
    p = np.array(f.tcp[:3], dtype=float)
    cyaw = float(f.tcp[5])
    goal = np.array([x, y, z], dtype=float)
    dyaw = _wrap(yaw - cyaw)
    n = int(max(np.linalg.norm(goal - p) / speed, abs(dyaw) / MAX_YAW, 1))
    for i in range(1, n + 1):
        a = i / n
        q = p + (goal - p) * a
        _step(robot, st, q[0], q[1], q[2], cyaw + dyaw * a, grip)
        if abort and st['moving']:
            return False
    for _ in range(settle):
        f = robot.now()
        err = float(np.linalg.norm(np.array(f.tcp[:3]) - goal))
        if err < tol and abs(_wrap(float(f.tcp[5]) - yaw)) < 0.04:
            break
        _step(robot, st, x, y, z, yaw, grip)
        if abort and st['moving']:
            return False
    return True


def _hold(robot, st, n, grip):
    t = robot.now().tcp
    for _ in range(int(n)):
        _step(robot, st, t[0], t[1], t[2], t[5], grip)


def _state(tracks, button, starts, ends, last_step, motion=None):
    mo = motion or [False, 0, 0]
    st = _new_state([list(map(float, t)) for t in tracks], button, [0] * len(tracks), starts, ends,
                    bool(mo[0]), int(mo[1]), last_step)
    st['active'] = int(mo[2])
    st['nseen'] = 0
    return st


def _next_start(st, now):
    per, dur, nxt = _timing(st)
    if nxt is None:
        return None, per, dur
    while nxt + dur < now:
        nxt += per
    return nxt, per, dur


def _safe_window(st, need):
    """True if no shuffle is running and none is predicted within `need` steps
    (need is capped by the measured static window length)."""
    if st['moving'] or st['quiet'] < 3:
        return False
    now = st['last_step']
    nxt, per, dur = _next_start(st, now)
    if nxt is None:
        return True
    need = min(need, max(28, per - dur - 10))
    if nxt <= now <= nxt + dur:
        # predicted shuffle time but nothing seen moving yet: wait a little longer
        return now > nxt + 12
    return nxt - now >= need


def _wait_safe(robot, st, need, max_wait, follow=None):
    """Hold (optionally following track `follow` at SAFE_Z) until a safe window; returns steps waited."""
    k = 0
    while k < max_wait and not _safe_window(st, need):
        f = robot.now()
        if follow is not None:
            t = st['tracks'][follow]
            _step(robot, st, t[0] + CUBE_OFFSET[0], t[1] + CUBE_OFFSET[1], SAFE_Z, float(f.tcp[5]), 1.0)
        else:
            _step(robot, st, f.tcp[0], f.tcp[1], f.tcp[2], f.tcp[5], 1.0)
        k += 1
    return k


def _wrist_cube(frame, x, y, radius=0.035):
    """Wrist-camera top-face centre and yaw of the cube nearest (x, y)."""
    pw = _world(frame, 'wrist')
    xy = _band(pw, TOP_LO, TOP_HI)
    best = None
    for idx in _grid_components(xy, cell=0.004):
        p = xy[idx]
        if len(p) < 25:
            continue
        c = p.mean(0)
        d = math.hypot(c[0] - x, c[1] - y)
        if d < radius and _extent(p) < 0.07 and (best is None or d < best[0]):
            best = (d, p)
    if best is None:
        return None
    p = best[1]
    c = p.mean(0)
    return [float(c[0]), float(c[1]), float(_yaw_of(p)), int(len(p))]


def _yaw_of(points_xy):
    """Edge angle of a square footprint in [-pi/4, pi/4) via min-area bounding box."""
    p = points_xy - points_xy.mean(0)
    best, best_a = None, 0.0
    for k in range(0, 90, 2):
        a = k * math.pi / 180.0
        c, s = math.cos(a), math.sin(a)
        u = p[:, 0] * c + p[:, 1] * s
        v = -p[:, 0] * s + p[:, 1] * c
        area = (np.percentile(u, 97) - np.percentile(u, 3)) * (np.percentile(v, 97) - np.percentile(v, 3))
        if best is None or area < best:
            best, best_a = area, a
    if best_a >= math.pi / 4:
        best_a -= math.pi / 2
    return best_a


def _choose_yaw(cube_yaw, cx, cy, others):
    """Of the two face-aligned gripper yaws, prefer the smaller rotation unless its finger positions
    come close to a neighbouring cube; then take the clearer one."""
    cands = []
    for k in (0, 1):
        yaw = _wrap(cube_yaw + k * math.pi / 2)
        if yaw > math.pi / 2:
            yaw -= math.pi
        if yaw < -math.pi / 2:
            yaw += math.pi
        ax = (-math.sin(yaw), math.cos(yaw))   # finger axis (yaw 0 -> world y)
        clear = 1.0
        for o in others:
            for sgn in (-1, 1):
                fx, fy = cx + sgn * 0.05 * ax[0], cy + sgn * 0.05 * ax[1]
                clear = min(clear, math.hypot(o[0] - fx, o[1] - fy))
        cands.append((abs(yaw), yaw, clear))
    cands.sort()
    if cands[0][2] >= 0.05 or cands[0][2] >= cands[1][2]:
        return cands[0][1], cands[0][2]
    return cands[1][1], cands[1][2]


def act_watch(robot, tracks, button, starts, ends, last_step, motion=None, max_steps=150, until_end=True):
    """Hold still with an open gripper while tracking cubes; return once a shuffle has started and
    ended (if until_end) or after max_steps."""
    st = _state(tracks, button, starts, ends, last_step, motion)
    n0 = len(st['ends'])
    f = robot.now()
    t = f.tcp
    for k in range(int(max_steps)):
        _step(robot, st, t[0], t[1], t[2], t[5], 1.0)
        if until_end and len(st['ends']) > n0 and st['quiet'] >= 5:
            break
    return {"steps": len(robot.frames()), "starts": st['starts'], "ends": st['ends']}


def act_press_button(robot, x, y, tracks, starts, ends, last_step, motion=None):
    """Press the button whose perceived cap centre is world (x, y) with a closed gripper, then
    retreat to SAFE_Z (out of the front camera view)."""
    st = _state(tracks, None, starts, ends, last_step, motion)
    bx, by = x + BUTTON_OFFSET[0], y + BUTTON_OFFSET[1]
    f = robot.now()
    if float(f.tcp[2]) < 0.2:
        _go(robot, st, f.tcp[0], f.tcp[1], 0.2, float(f.tcp[5]), 1.0, settle=1)
    _go(robot, st, bx, by, 0.12, 0.0, 1.0, settle=3)
    _go(robot, st, bx, by, 0.06, 0.0, -1.0, settle=2)
    zs = []
    for k in range(14):
        zc = max(PRESS_Z, 0.05 - 0.004 * (k + 1))
        f = _step(robot, st, bx, by, zc, 0.0, -1.0)
        zs.append(float(f.tcp[2]))
    _hold(robot, st, 3, -1.0)
    _go(robot, st, bx, by, SAFE_Z, 0.0, 1.0, settle=1)
    return {"pressed": True, "min_tcp_z": min(zs), "starts": st['starts']}


def act_pick(robot, tracks, target, button, starts, ends, last_step, motion=None, place_back=True):
    """Pick the tracked cube `target` (index into tracks), lift it, and (place_back) put it down
    where it was. Waits out cube shuffles and aborts the descent if cubes start moving."""
    st = _state(tracks, button, starts, ends, last_step, motion)
    f = robot.now()
    _go(robot, st, f.tcp[0], f.tcp[1], max(float(f.tcp[2]), SAFE_Z), float(f.tcp[5]), 1.0, settle=3)
    info = {"held": False, "aborted": 0, "lifted_z": None}
    for attempt in range(3):
        t = st['tracks'][target]
        _go(robot, st, t[0] + CUBE_OFFSET[0], t[1] + CUBE_OFFSET[1], SAFE_Z, 0.0, 1.0, settle=4)
        info['waited'] = _wait_safe(robot, st, NEED_STATIC, 450, follow=target)
        t = st['tracks'][target]
        _go(robot, st, t[0] + CUBE_OFFSET[0], t[1] + CUBE_OFFSET[1], SAFE_Z, 0.0, 1.0, settle=3, tol=0.004)
        if st['moving']:
            continue
        t = st['tracks'][target]
        w = _wrist_cube(robot.now(), t[0], t[1])
        cx, cy, cyaw = t[0], t[1], 0.0
        if w is not None:
            cx, cy, cyaw = w[0], w[1], w[2]
        others = [o for j, o in enumerate(st['tracks']) if j != target]
        yaw, clear = _choose_yaw(cyaw, cx, cy, others)
        gx, gy = cx + CUBE_OFFSET[0], cy + CUBE_OFFSET[1]
        info.update({"front": [t[0], t[1]], "wrist": w, "yaw": yaw, "clear": clear})
        info['descend_step'] = st['last_step']
        ok = _go(robot, st, gx, gy, APPROACH_Z, yaw, 1.0, speed=FAST, settle=1, abort=True)
        if ok:
            ok = _go(robot, st, gx, gy, GRASP_Z, yaw, 1.0, speed=SLOW, settle=5, tol=0.003, abort=True)
        if not ok:
            info['aborted'] += 1
            _go(robot, st, robot.now().tcp[0], robot.now().tcp[1], SAFE_Z, yaw, 1.0, settle=2)
            continue
        _hold(robot, st, 3, -1.0)
        _go(robot, st, gx, gy, LIFT_Z, yaw, -1.0, speed=0.022, settle=3)
        _hold(robot, st, 2, -1.0)
        f = robot.now()
        fw = float(min(f.fingers))
        held = HELD_MIN < fw < HELD_MAX
        info.update({"held": held, "fingers": fw, "lifted_z": float(f.tcp[2]), "grasp": [gx, gy]})
        if place_back:
            _go(robot, st, gx, gy, PLACE_Z, yaw, -1.0, speed=0.025, settle=2)
        _hold(robot, st, 3, 1.0)
        info['release_step'] = st['last_step']
        _go(robot, st, gx, gy, SAFE_Z, yaw, 1.0, settle=1)
        break
    info['starts'] = st['starts']
    return info

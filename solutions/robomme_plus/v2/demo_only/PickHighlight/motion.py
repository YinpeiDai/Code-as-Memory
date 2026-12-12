"""Motion helpers and act tools for PickHighlight (RoboMME-Plus).

Every act tool keeps tracking all cubes on every native step (front + wrist RGB-D), because
cubes swap positions periodically; tools return the updated track list so the policy memory
stays consistent with what was observed."""

MAX_LIN = 0.009      # metres per control step of the commanded path (default)
FAST_LIN = 0.013     # free-space moves (expert TCP speed p95 ~0.012 m/step)
SLOW_LIN = 0.007     # last centimetres above the table
MAX_YAW = 0.06       # radians per control step
HOVER_Z = 0.15
GRASP_Z = 0.019      # expert grasp TCP height for 4 cm cubes (measured 0.019)
PLACE_Z = 0.012      # expert release command 0.010-0.011 (TCP settles ~0.016)
PRESS_Z = 0.004      # expert press command; the cap stops the TCP near 0.025
CUBE_OFFSET = (-0.001, 0.0)       # expert grasp command - perceived top-face centre (17 demo picks)
BUTTON_OFFSET = (-0.0035, -0.001)  # expert press command - perceived cap centre (3 demos)
FINGER_HELD = 0.008  # finger width with a 4 cm cube ~0.018, empty ~0.0
STATIC_V = 0.0015    # m/frame: track considered static below this speed
MOVE_ABORT = 0.010   # abort a descent when the target drifts this far from the grasp point


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _new_state(robot, tracks, frame_idx=0, swaps=None, last_motion=None):
    """Tracker state (see perception._new_track_state) plus the commanded TCP pointer."""
    st = _new_track_state(tracks, frame_idx, swaps, last_motion)
    t = robot.now().tcp
    st['cmd'] = [float(t[0]), float(t[1]), float(t[2]), float(t[5])]
    st['n'] = 0
    st['steps'] = 0
    return st


def _absorb(robot, st):
    """Track all cubes (and swap starts) through every frame produced since the last call."""
    frames = robot.frames()
    for f in frames[st['n']:]:
        _track_step(st, f)
    st['n'] = len(frames)


def _speed(st, k, lag=3):
    """Average speed (m/frame) of track k over the last `lag` frames."""
    h = st['hist']
    if k is None or k < 0 or len(h) < 2 or k >= len(h[-1]):
        return 0.0
    j = max(0, len(h) - 1 - lag)
    d = math.hypot(h[-1][k][0] - h[j][k][0], h[-1][k][1] - h[j][k][1])
    return d / max(1, len(h) - 1 - j)


def _send(robot, st, x, y, z, yaw, grip):
    robot.step(float(x), float(y), float(z), math.pi, 0.0, float(yaw), float(grip))
    st['cmd'] = [float(x), float(y), float(z), float(yaw)]
    st['steps'] += 1
    _absorb(robot, st)


def _toward(st, x, y, z, yaw):
    """Next commanded waypoint: move the command pointer toward the goal by bounded increments
    (fast in free space, slow within 4 cm of the table)."""
    c = st['cmd']
    d = np.array([x - c[0], y - c[1], z - c[2]], dtype=float)
    n = float(np.linalg.norm(d))
    if z < c[2] - 1e-6 and c[2] < 0.06:
        vmax = SLOW_LIN          # final descent toward the table
    elif c[2] > 0.06 or z > c[2] + 1e-6:
        vmax = FAST_LIN          # free space, or rising
    else:
        vmax = MAX_LIN
    if n > vmax:
        d = d * (vmax / n)
    dy = _wrap(yaw - c[3])
    dy = max(-MAX_YAW, min(MAX_YAW, dy))
    return c[0] + d[0], c[1] + d[1], c[2] + d[2], c[3] + dy


def _go(robot, st, x, y, z, yaw, grip, settle=30, tol=0.004, max_steps=400):
    """Move the commanded TCP along a bounded-speed path to (x, y, z, yaw), then settle."""
    for _ in range(max_steps):
        c = st['cmd']
        if math.hypot(x - c[0], y - c[1]) < 1e-6 and abs(z - c[2]) < 1e-6 and abs(_wrap(yaw - c[3])) < 1e-6:
            break
        q = _toward(st, x, y, z, yaw)
        _send(robot, st, q[0], q[1], q[2], q[3], grip)
    for _ in range(settle):
        t = robot.now().tcp
        if math.sqrt((t[0] - x) ** 2 + (t[1] - y) ** 2 + (t[2] - z) ** 2) < tol and abs(_wrap(float(t[5]) - yaw)) < 0.04:
            break
        _send(robot, st, x, y, z, yaw, grip)
    return robot.now()


def _hold(robot, st, n, grip):
    c = st['cmd']
    for _ in range(int(n)):
        _send(robot, st, c[0], c[1], c[2], c[3], grip)
    return robot.now()


def _wrist_top_points(frame, x, y, r=0.026):
    P, _ = _frame_points(frame, cams=('wrist',))
    if len(P) == 0:
        return P
    return P[np.hypot(P[:, 0] - x, P[:, 1] - y) < r]


def _choose_yaw(theta, st, k, x, y):
    """Among the two gripper yaws aligned with the cube faces, prefer clearance for the fingers
    (closing axis at yaw a is (-sin a, cos a)), then the smaller rotation."""
    best = None
    for cand in (theta, theta + math.pi / 2, theta - math.pi / 2):
        if abs(cand) > 1.75:
            continue
        ax = (-math.sin(cand), math.cos(cand))
        clear = 1.0
        for j, p in enumerate(st['tracks']):
            if j == k or not st['active'][j]:
                continue
            dx, dy = p[0] - x, p[1] - y
            along = abs(dx * ax[0] + dy * ax[1])
            perp = abs(-dx * ax[1] + dy * ax[0])
            if perp < 0.045 and along < 0.11:
                clear = min(clear, along)
        score = (min(clear, 0.09), -abs(cand))
        if best is None or score > best[0]:
            best = (score, cand)
    return best[1] if best is not None else theta


def _free_spot(st, k, x, y, button):
    """Release point: the grasp point when clear of other cubes and the button, else a nearby free spot."""
    def ok(px, py):
        if not (WS_X[0] + 0.05 < px < WS_X[1] - 0.03 and WS_Y[0] + 0.04 < py < WS_Y[1] - 0.04):
            return False
        for j, p in enumerate(st['tracks']):
            if j != k and math.hypot(p[0] - px, p[1] - py) < 0.058:
                return False
        if button is not None and math.hypot(button[0] - px, button[1] - py) < 0.075:
            return False
        return True
    if ok(x, y):
        return x, y
    for r in (0.03, 0.06, 0.09, 0.12):
        for i in range(12):
            a = i * math.pi / 6
            px, py = x + r * math.cos(a), y + r * math.sin(a)
            if ok(px, py):
                return px, py
    return x, y


def _tracks_out(st):
    return [[round(p[0], 4), round(p[1], 4)] for p in st['tracks']]


def _state_out(st):
    """Tracker state reported to the policy (it becomes the next decision's memory)."""
    return {"tracks": _tracks_out(st), "frame_idx": int(st['idx']), "swaps": [int(s) for s in st['swaps'][-12:]],
            "last_motion": int(st['last_motion'])}


def _swap_soon(st, horizon):
    """True when a swap is predicted to start within `horizon` frames (or just started)."""
    ns = _next_swap(st['swaps'], st['idx'], lookback=8)
    if ns is None:
        return False
    # waits until 8 frames after the predicted start: by then the swapping cubes are moving
    return ns - st['idx'] <= horizon


STEP_BUDGET = 1350  # stay below the 1500 step calls allowed per action
LOW_PHASE = 26      # frames the arm spends low (occluding cubes) for a grasp or a release
MAX_WAIT = 85       # longest hover wait for a swap to pass (lead-in + 37-frame swap)
PLACE_WAIT = True   # also keep the arm high during swaps before releasing a lifted cube
PICK_EST = 110      # typical frames per pick without the optional release wait (synthetic runs)


def _swap_clear(st, horizon):
    """No swap in progress and none predicted within `horizon` frames."""
    return (not st['in_swap']) and not _swap_soon(st, horizon)


def _wait_clear(robot, st, k, x, y, yaw, grip, max_wait=MAX_WAIT):
    """Hover (following track k when given) until no swap is running or imminent, so the arm is
    high while cubes move. Returns the number of frames waited."""
    w = 0
    while w < max_wait and not _swap_clear(st, LOW_PHASE) and st['steps'] < STEP_BUDGET - 220:
        if k is not None:
            p = st['tracks'][k]
            x, y = p[0] + CUBE_OFFSET[0], p[1] + CUBE_OFFSET[1]
        q = _toward(st, x, y, HOVER_Z, yaw)
        _send(robot, st, q[0], q[1], q[2], q[3], grip)
        w += 1
    return w


def act_watch(robot, max_steps=150, button=None):
    """Hold still at the current pose with an open gripper while the highlight discs are shown.
    Stops 2 frames after the discs disappear (or after max_steps). Returns steps and disc counts."""
    st = _new_state(robot, [])
    seen = False
    quiet = 0
    peak = 0
    n = 0
    for n in range(1, int(max_steps) + 1):
        _hold(robot, st, 1, 1.0)
        cnt = _disc_count(robot.now(), button)
        peak = max(peak, cnt)
        if cnt > 250:
            seen = True
            quiet = 0
        elif seen:
            quiet += 1
            if quiet >= 2:
                break
    return {"steps": n, "seen": seen, "peak_disc": peak}


def act_press_button(robot, x, y, tracks=None, frame_idx=0, swaps=None, last_motion=None):
    """Press the button whose perceived cap centre is world (x, y) with a closed gripper, then
    retreat to 0.15 m and open. Tracks all cubes on every step; returns the tracker state."""
    st = _new_state(robot, tracks, frame_idx, swaps, last_motion)
    bx, by = x + BUTTON_OFFSET[0], y + BUTTON_OFFSET[1]
    t = robot.now().tcp
    if t[2] < HOVER_Z - 0.03:
        _go(robot, st, t[0], t[1], HOVER_Z, float(t[5]), 1.0, settle=3, tol=0.01)
    _go(robot, st, bx, by, HOVER_Z, 0.0, -1.0, settle=8, tol=0.006)
    waited = _wait_clear(robot, st, None, bx, by, 0.0, -1.0)
    _go(robot, st, bx, by, 0.06, 0.0, -1.0, settle=2, tol=0.01)
    zs = []
    for k in range(16):
        zc = max(PRESS_Z, 0.06 - 0.005 * (k + 1))
        _send(robot, st, bx, by, zc, 0.0, -1.0)
        zs.append(float(robot.now().tcp[2]))
    _hold(robot, st, 4, -1.0)
    zs.append(float(robot.now().tcp[2]))
    _go(robot, st, bx, by, HOVER_Z, 0.0, -1.0, settle=3, tol=0.01)
    _hold(robot, st, 4, 1.0)
    out = {"pressed": True, "min_tcp_z": round(min(zs), 4), "waited": waited, "steps": st['steps']}
    out.update(_state_out(st))
    return out


def act_pick(robot, tracks, target, place=True, button=None, frame_idx=0, swaps=None, last_motion=None,
             slack=1000):
    """Pick the cube tracked as `tracks[target]` (all cubes are tracked every step because cube
    pairs swap places periodically): follow it at 0.15 m until static, avoid descending when a
    swap is predicted, align yaw to its faces, descend, grasp, lift to 0.15 m, then (if place)
    put it back on a free spot and retreat; `slack` bounds the extra frames spent waiting for a
    swap to pass before the release. Returns `held`, the grasp point and tracker state."""
    st = _new_state(robot, tracks, frame_idx, swaps, last_motion)
    k = int(target)
    if k < 0 or k >= len(st['tracks']):
        out = {"held": False, "error": "bad target"}
        out.update(_state_out(st))
        return out
    t = robot.now().tcp
    if t[2] < HOVER_Z - 0.03:
        _go(robot, st, t[0], t[1], HOVER_Z, float(t[5]), 1.0, settle=2, tol=0.01)
    held = False
    attempts = 0
    aborts = 0
    waits = 0
    gx, gy, yaw = st['tracks'][k][0], st['tracks'][k][1], float(robot.now().tcp[5])
    fing = [0.0, 0.0]
    lost = False
    adopted = 0
    for attempt in range(3):
        if st['steps'] > STEP_BUDGET - 250:
            break
        attempts = attempt + 1
        # 1. follow the target at hover height until aligned above it, static and no swap imminent
        stable = 0
        yaw_set = False
        yaw_at = [0.0, 0.0]
        waited = 0
        unseen = 0
        for _ in range(300):
            if st['steps'] > STEP_BUDGET - 200:
                break
            p = st['tracks'][k]
            gx, gy = p[0] + CUBE_OFFSET[0], p[1] + CUBE_OFFSET[1]
            q = _toward(st, gx, gy, HOVER_Z, yaw)
            _send(robot, st, q[0], q[1], q[2], q[3], 1.0)
            tc = robot.now().tcp
            near = math.hypot(tc[0] - gx, tc[1] - gy) < 0.006 and abs(tc[2] - HOVER_Z) < 0.02
            cnt = st.get('cnt') or []
            seen_now = k < len(cnt) and cnt[k] >= MIN_PTS
            unseen = 0 if (seen_now or not near) else unseen + 1
            if unseen >= 8:
                # hovering right above the track but no cube there: the track lost its cube;
                # adopt the nearest unclaimed cube cluster, if any
                P, _ = _frame_points(robot.now())
                orph = _orphans(P, st['tracks'], st['active'])
                if not orph:
                    lost = True
                    break
                j = min(range(len(orph)), key=lambda i: math.hypot(orph[i][0] - p[0], orph[i][1] - p[1]))
                st['tracks'][k] = list(orph[j])
                st['vel'][k] = [0.0, 0.0]
                adopted += 1
                unseen = 0
                stable = 0
                yaw_set = False
                continue
            if near and _speed(st, k) < STATIC_V:
                stable += 1
            else:
                stable = 0
            if yaw_set and math.hypot(p[0] - yaw_at[0], p[1] - yaw_at[1]) > 0.015:
                yaw_set = False   # the target moved (swap): re-estimate its orientation
            if stable >= 3 and not yaw_set:
                pts = _wrist_top_points(robot.now(), p[0], p[1])
                th = _yaw_of(pts) if len(pts) >= 30 else 0.0
                yaw = _choose_yaw(th, st, k, p[0], p[1])
                yaw_set = True
                yaw_at = [p[0], p[1]]
                stable = 0
            elif stable >= 3 and yaw_set and abs(_wrap(float(tc[5]) - yaw)) < 0.05:
                if waited < MAX_WAIT and not _swap_clear(st, LOW_PHASE):
                    waited += 1
                    continue
                break
        waits += waited
        if lost:
            break
        p = st['tracks'][k]
        gx, gy = p[0] + CUBE_OFFSET[0], p[1] + CUBE_OFFSET[1]
        ref = [p[0], p[1]]
        # 2. descend, aborting if the target starts to move (a swap)
        abort = False
        for _ in range(60):
            c = st['cmd']
            if abs(c[2] - GRASP_Z) < 1e-6:
                break
            q = _toward(st, gx, gy, GRASP_Z, yaw)
            _send(robot, st, q[0], q[1], q[2], q[3], 1.0)
            cur = st['tracks'][k]
            if robot.now().tcp[2] > 0.06 and (math.hypot(cur[0] - ref[0], cur[1] - ref[1]) > MOVE_ABORT
                                              or _speed(st, k) > 0.003):
                abort = True
                break
        if not abort:
            for _ in range(10):
                tc = robot.now().tcp
                if tc[2] < GRASP_Z + 0.005:
                    break
                _send(robot, st, gx, gy, GRASP_Z, yaw, 1.0)
        if abort:
            aborts += 1
            _go(robot, st, gx, gy, HOVER_Z, yaw, 1.0, settle=0)
            continue
        # 3. grasp; freeze the target track only once the fingers report a cube, then lift
        _hold(robot, st, 7, -1.0)
        fing = [float(v) for v in robot.now().fingers]
        if min(fing) > FINGER_HELD:
            st['active'][k] = False
            _go(robot, st, gx, gy, HOVER_Z, yaw, -1.0, settle=4, tol=0.01)
            fing = [float(v) for v in robot.now().fingers]
            held = min(fing) > FINGER_HELD
            if held:
                break
            st['active'][k] = True  # slipped out during the lift
        # missed: open, rise, re-acquire the target and retry
        _hold(robot, st, 6, 1.0)
        tc = robot.now().tcp
        _go(robot, st, tc[0], tc[1], HOVER_Z, yaw, 1.0, settle=0)
    if held and place:
        px, py = _free_spot(st, k, gx - CUBE_OFFSET[0], gy - CUBE_OFFSET[1], button)
        tx, ty = px + CUBE_OFFSET[0], py + CUBE_OFFSET[1]
        _go(robot, st, tx, ty, HOVER_Z, yaw, -1.0, settle=0)
        if PLACE_WAIT:
            # optional safety wait, bounded by the episode time the policy can spare
            allow = int(slack) - max(0, st['steps'] - PICK_EST)
            if allow >= 15:
                waits += _wait_clear(robot, st, None, tx, ty, yaw, -1.0, max_wait=min(MAX_WAIT, allow))
        px, py = _free_spot(st, k, px, py, button)   # cubes may have moved while waiting
        tx, ty = px + CUBE_OFFSET[0], py + CUBE_OFFSET[1]
        _go(robot, st, tx, ty, HOVER_Z, yaw, -1.0, settle=0)
        _go(robot, st, tx, ty, 0.05, yaw, -1.0, settle=0)
        _go(robot, st, tx, ty, PLACE_Z, yaw, -1.0, settle=8, tol=0.012)
        _hold(robot, st, 7, 1.0)
        tc = robot.now().tcp
        st['tracks'][k] = [float(tc[0]) - CUBE_OFFSET[0], float(tc[1]) - CUBE_OFFSET[1]]
        st['active'][k] = True
        _go(robot, st, tc[0], tc[1], HOVER_Z, yaw, 1.0, settle=0)
    elif not held:
        st['active'][k] = True
        tc = robot.now().tcp
        if tc[2] < HOVER_Z - 0.03:
            _go(robot, st, tc[0], tc[1], HOVER_Z, float(tc[5]), 1.0, settle=0)
    out = {"held": held, "lost": lost, "adopted": adopted, "target": k, "attempts": attempts,
           "aborts": aborts, "waits": waits,
           "grasp": [round(gx, 4), round(gy, 4)], "fingers": [round(v, 4) for v in fing],
           "steps": st['steps']}
    out.update(_state_out(st))
    return out

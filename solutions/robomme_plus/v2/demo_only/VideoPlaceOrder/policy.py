"""VideoPlaceOrder (RoboMME-Plus) policy.

Decision 1 analyses the task video: fixed target slots, elliptical target swaps, the goal cube's
placements (robot-state releases checked against the goal colour), then follows the k-th placed target
through every later swap. Later decisions pick the goal cube and place it on that target, verifying
the grasp and the final cube position with bounded retries."""

GRASP_Z = 0.02            # TCP height used by the expert to grasp a resting cube (m)
PLACE_Z = 0.022           # TCP height for releasing onto a target (expert released at 0.017-0.023)
SAFE_Z = 0.15             # transit height (expert used ~0.15)
HOLD_W = (0.006, 0.034)   # mean finger width band = cube held (held ~0.018-0.021, closed empty ~0.001, open 0.04)
MAX_PICKS = 4
MAX_PLACES = 3
MEMORY_FIELDS = ("stage", "color", "k", "order", "target_pos", "cube_pos", "attempts", "places", "notes")


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _grasp_yaw(cube_yaw, cur_yaw):
    """Gripper yaw aligned with the cube faces: the one of four equivalents closest to the current yaw."""
    if cube_yaw is None:
        return float(cur_yaw)
    best = None
    for q in range(-4, 5):
        y = cube_yaw + q * math.pi / 2
        if best is None or abs(_wrap(y - cur_yaw)) < abs(_wrap(best - cur_yaw)):
            best = y
    return float(cur_yaw + _wrap(best - cur_yaw))


def _roll_of(p):
    """Top-down grasp roll. The expert always commanded roll = +pi (measured TCP roll reads about -pi)."""
    return math.pi


def _move(robot, x, y, z, yaw, grip, max_step=0.012, settle=40, tol=0.003):
    """Straight-line TCP motion in small absolute steps, then settle on the goal; returns final error (m)."""
    p = np.asarray(robot.now().tcp, float)
    roll = _roll_of(p)
    start = p[:3].copy()
    goal = np.array([x, y, z], float)
    dist = float(np.linalg.norm(goal - start))
    y0 = float(p[5])
    dyaw = _wrap(float(yaw) - y0)
    n = max(1, int(math.ceil(max(dist / max_step, abs(dyaw) / 0.06))))
    for i in range(1, n + 1):
        s = i / n
        q = start + (goal - start) * s
        robot.step(q[0], q[1], q[2], roll, 0.0, y0 + dyaw * s, grip)
    for _ in range(settle):
        cur = np.asarray(robot.now().tcp, float)
        if np.linalg.norm(cur[:3] - goal) < tol:
            break
        robot.step(x, y, z, roll, 0.0, y0 + dyaw, grip)
    cur = np.asarray(robot.now().tcp, float)
    return float(np.linalg.norm(cur[:3] - goal))


def _hold(robot, grip, n):
    p = np.asarray(robot.now().tcp, float)
    roll = _roll_of(p)
    for _ in range(n):
        robot.step(p[0], p[1], p[2], roll, 0.0, p[5], grip)


def _width(frame):
    fg = getattr(frame, "fingers", None)
    if fg is None:
        return None
    return float(np.mean(np.asarray(fg, float)))


def _is_held(w):
    return bool(w is not None and HOLD_W[0] < w < HOLD_W[1])


def act_pick(robot, x, y, yaw, z=GRASP_Z):
    """Open the gripper, rise to transit height, go above (x, y), descend to grasp height z with the
    given yaw, close, and lift to SAFE_Z. Returns the finger width after lifting (about 0.018 with a cube,
    about 0 when empty), a holding flag and the reach error at the grasp pose."""
    p = np.asarray(robot.now().tcp, float)
    _move(robot, p[0], p[1], max(SAFE_Z, float(p[2])), float(p[5]), 1.0)
    _move(robot, x, y, SAFE_Z, yaw, 1.0)
    _move(robot, x, y, z + 0.04, yaw, 1.0)
    err = _move(robot, x, y, z, yaw, 1.0, max_step=0.006)
    _hold(robot, -1.0, 10)
    _move(robot, x, y, SAFE_Z, yaw, -1.0)
    w = _width(robot.now())
    return {"finger_width": w, "holding": _is_held(w), "reach_error": err}


def act_place(robot, x, y, yaw, z=PLACE_Z):
    """Carry the held cube at SAFE_Z to above (x, y), descend to z, open the gripper and retreat upward.
    Returns the reach error at the release pose and the finger width before opening."""
    p = np.asarray(robot.now().tcp, float)
    _move(robot, p[0], p[1], max(SAFE_Z, float(p[2])), yaw, -1.0)
    _move(robot, x, y, SAFE_Z, yaw, -1.0)
    _move(robot, x, y, z + 0.04, yaw, -1.0)
    err = _move(robot, x, y, z, yaw, -1.0, max_step=0.005, settle=25)
    w = _width(robot.now())
    _hold(robot, 1.0, 12)
    _move(robot, x, y, SAFE_Z, yaw, 1.0)
    return {"placed": True, "reach_error": err, "width_before_open": w}


def act_observe(robot):
    """Hold the current pose with the gripper open for a few control steps."""
    _hold(robot, 1.0, 5)
    return {"observed": True}


def _mem_out(mem):
    out = {k: mem.get(k) for k in MEMORY_FIELDS}
    if out.get("notes") is not None:
        out["notes"] = str(out["notes"])[:2000]
    return out


def _int(v, d=0):
    return d if v is None else int(v)


def _locate_cube(cur, color, mem):
    cal = _calib(cur, None)
    c = _cube_xyz(cur, color, cal) if cal is not None else None
    if c is not None and c[4] >= 10:
        return c
    cp = mem.get("cube_pos")
    if cp is not None:
        return [float(cp[0]), float(cp[1]), 0.02, None, 0]
    return None


def _pick_decision(cur, mem):
    color = mem.get("color") or "red"
    c = _locate_cube(cur, color, mem)
    if _int(mem.get("attempts")) >= MAX_PICKS:
        mem["stage"] = "done"
        mem["notes"] = str(mem.get("notes") or "") + " | pick budget used"
        return {"memory": _mem_out(mem), "act": {"tool": "act_observe", "args": {}}}
    if c is None:
        # cube not visible (and never seen): wait one observation, bounded by the pick budget
        mem["attempts"] = _int(mem.get("attempts")) + 1
        mem["stage"] = "pick"
        mem["notes"] = str(mem.get("notes") or "") + " | cube not visible"
        return {"memory": _mem_out(mem), "act": {"tool": "act_observe", "args": {}}}
    tcp = np.asarray(cur.tcp, float)
    mem["cube_pos"] = [float(c[0]), float(c[1]), float(c[2])]
    mem["attempts"] = _int(mem.get("attempts")) + 1
    mem["stage"] = "pick"
    yaw = _grasp_yaw(c[3], float(tcp[5]))
    return {"memory": _mem_out(mem), "act": {"tool": "act_pick",
            "args": {"x": float(c[0]), "y": float(c[1]), "yaw": float(yaw)}}}


def _fallback_target(cur):
    cal = _calib(cur, None)
    now = _target_dets(cur, cal) if cal is not None else []
    if now:
        return [float(now[0][0]), float(now[0][1])]
    return None


def perceive_decide(obs, goal, memory, last):
    """Stage machine analyse -> pick -> place -> verify. The first call analyses the task video (target
    swaps and goal-cube placements) and stores the chosen target; later calls pick the goal cube (retry
    if the grasp is empty) and place it on the stored target, re-picking if the cube is seen off target."""
    mem = dict(memory or {})
    cur = obs.current
    stage = mem.get("stage") or "analyse"
    if stage == "analyse":
        info = _analyze_video(list(obs.frames), goal)
        mem["color"] = info.get("color") or "red"
        mem["k"] = int(info.get("k") or 1)
        mem["order"] = [str(p[1]) for p in info.get("placements", [])]
        t = info.get("target")
        if t is None:
            t = _fallback_target(cur)
            info["target_fallback"] = True
        mem["target_pos"] = [float(t[0]), float(t[1])] if t is not None else None
        keep = ("k", "release_source", "placements", "chosen_index", "slot_trace", "target_slot",
                "colour_filter", "target_fallback", "error", "n_demo")
        mem["notes"] = str({q: info[q] for q in keep if q in info})[:1500]
        mem["attempts"] = 0
        mem["places"] = 0
        return _pick_decision(cur, mem)

    held = _is_held(_width(cur))
    if stage == "pick":
        if held:
            stage = "place"
        else:
            return _pick_decision(cur, mem)

    if stage == "place":
        if not held:
            return _pick_decision(cur, mem)
        if _int(mem.get("places")) >= MAX_PLACES + 1:
            mem["stage"] = "done"
            return {"memory": _mem_out(mem), "act": {"tool": "act_observe", "args": {}}}
        t = mem.get("target_pos")
        if t is None:
            t = _fallback_target(cur) or [0.0, 0.0]
        mem["stage"] = "verify"
        mem["places"] = _int(mem.get("places")) + 1
        yaw = float(np.asarray(cur.tcp, float)[5])
        return {"memory": _mem_out(mem), "act": {"tool": "act_place",
                "args": {"x": float(t[0]), "y": float(t[1]), "yaw": yaw}}}

    if stage == "verify":
        # The episode normally ends on success right after the release; still running -> inspect.
        t = mem.get("target_pos")
        cal = _calib(cur, None)
        color = mem.get("color") or "red"
        if held:
            mem["stage"] = "place"
            return perceive_decide(obs, goal, mem, last)
        c = _cube_xyz(cur, color, cal) if cal is not None else None
        if t is not None and c is not None and _int(mem.get("places")) < MAX_PLACES \
                and math.hypot(c[0] - t[0], c[1] - t[1]) > 0.02:
            mem["notes"] = str(mem.get("notes") or "") + " | re-pick: cube off target"
            mem["attempts"] = min(_int(mem.get("attempts")), MAX_PICKS - 1)
            return _pick_decision(cur, mem)
        mem["stage"] = "done"
    mem["stage"] = "done"
    return {"memory": _mem_out(mem), "act": {"tool": "act_observe", "args": {}}}

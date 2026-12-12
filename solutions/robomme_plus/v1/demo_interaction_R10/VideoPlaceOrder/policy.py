"""VideoPlaceOrder (RoboMME-Plus): watch the video, track pairwise target swaps, then place the goal cube on
the target it visited k-th, wherever that target ended up after the swaps."""

GRASP_Z = 0.019           # TCP height used by the expert to grasp / release a cube
SAFE_Z = 0.15             # transit height
MAX_PICKS = 4
MEMORY_FIELDS = ("stage", "color", "order", "target_pos", "cube_pos", "attempts", "notes")


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _grasp_yaw(cube_yaw, cur_yaw):
    """Gripper yaw aligned with cube faces, the one of four equivalents closest to the current yaw."""
    if cube_yaw is None:
        return cur_yaw
    best = None
    for q in range(-4, 5):
        y = cube_yaw + q * math.pi / 2
        if best is None or abs(_wrap(y - cur_yaw)) < abs(_wrap(best - cur_yaw)):
            best = y
    return cur_yaw + _wrap(best - cur_yaw)


def _roll_of(p):
    roll = float(p[3])
    if abs(abs(roll) - math.pi) < 0.5:
        roll = math.pi
    return roll


def _move(robot, x, y, z, yaw, grip, max_step=0.01, settle=40, tol=0.003):
    p = np.asarray(robot.now().tcp, float)
    roll = _roll_of(p)
    start = p[:3].copy()
    goal = np.array([x, y, z], float)
    dist = float(np.linalg.norm(goal - start))
    y0 = float(p[5])
    dyaw = _wrap(yaw - y0)
    n = max(1, int(math.ceil(max(dist / max_step, abs(dyaw) / 0.05))))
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


def act_pick(robot, x, y, yaw, z=GRASP_Z):
    """Open gripper, go above (x, y) at SAFE_Z, descend to grasp height z, close, lift to SAFE_Z.
    Returns finger width after lifting (about 0.018 when a cube is held, ~0 when empty)."""
    p = robot.now().tcp
    _move(robot, p[0], p[1], max(SAFE_Z, float(p[2])), float(p[5]), 1.0, max_step=0.02)
    _move(robot, x, y, SAFE_Z, yaw, 1.0, max_step=0.015)
    _move(robot, x, y, z + 0.03, yaw, 1.0)
    err = _move(robot, x, y, z, yaw, 1.0, max_step=0.006)
    _hold(robot, -1.0, 12)
    _move(robot, x, y, SAFE_Z, yaw, -1.0)
    w = float(np.mean(np.asarray(robot.now().fingers, float)))
    return {"finger_width": w, "holding": bool(w > 0.006), "reach_error": err}


def act_place(robot, x, y, yaw, z=GRASP_Z):
    """Carry the held cube at SAFE_Z to above (x, y), descend to z, open, and retreat upward."""
    p = robot.now().tcp
    _move(robot, p[0], p[1], SAFE_Z, float(p[5]), -1.0)
    _move(robot, x, y, SAFE_Z, yaw, -1.0, max_step=0.015)
    _move(robot, x, y, z + 0.03, yaw, -1.0)
    err = _move(robot, x, y, z, yaw, -1.0, max_step=0.005)
    _hold(robot, 1.0, 10)
    _move(robot, x, y, SAFE_Z, yaw, 1.0)
    return {"placed": True, "reach_error": err}


def act_observe(robot):
    """Hold the current pose (gripper open) for a few control steps."""
    _hold(robot, 1.0, 5)
    return {"observed": True}


def _mem_out(mem):
    return {k: mem.get(k) for k in MEMORY_FIELDS}


def _pick_decision(mem, cur):
    color = mem.get("color") or "red"
    cal = _calib(cur)
    tcp = np.asarray(cur.tcp, float)
    near = mem.get("cube_pos")
    c = _cube_xyz(cur, color, cal) if cal is not None else None
    if c is None:
        if near is None:
            mem["stage"] = "done"
            mem["notes"] = str(mem.get("notes")) + " | cube not found"
            return {"memory": _mem_out(mem), "act": {"tool": "act_observe", "args": {}}}
        c = [near[0], near[1], near[2] if len(near) > 2 else 0.02, None]
    mem["cube_pos"] = [float(c[0]), float(c[1]), float(c[2])]
    mem["attempts"] = int(mem.get("attempts") or 0) + 1
    mem["stage"] = "pick"
    yaw = _grasp_yaw(c[3], float(tcp[5]))
    return {"memory": _mem_out(mem), "act": {"tool": "act_pick",
            "args": {"x": float(c[0]), "y": float(c[1]), "yaw": float(yaw)}}}


def perceive_decide(obs, goal, memory, last):
    """Stage machine: analyse the video once (placement order + target swaps), pick the goal-colour cube,
    place it on the remembered target; retry the pick when the grasp is empty or the cube is off target."""
    mem = dict(memory)
    stage = mem.get("stage") or "analyse"
    frames = list(obs.frames)
    cur = obs.current
    tcp = np.asarray(cur.tcp, float)
    if stage == "analyse":
        info = _analyze_video(frames, goal)
        mem["color"] = info.get("color") or "red"
        mem["order"] = [str(p[2]) for p in info.get("placed", [])]
        mem["target_pos"] = info.get("target")
        mem["notes"] = str({q: info[q] for q in info if q in (
            "k", "n_video", "n_slots", "n_swaps", "release_source", "placed", "target_slot", "target_id")})
        mem["attempts"] = 0
        return _pick_decision(mem, cur)
    held = float(np.mean(np.asarray(cur.fingers, float))) > 0.006
    if stage == "pick":
        if held:
            stage = "place"
        elif int(mem.get("attempts") or 0) < MAX_PICKS:
            return _pick_decision(mem, cur)
        else:
            stage = "done"
    if stage == "place":
        t = mem.get("target_pos")
        if t is None:
            cal = _calib(cur)
            now = _blobs(_purple_xy(cur, cal)) if cal is not None else []
            t = [now[0][0], now[0][1]] if now else [0.0, 0.0]
            mem["notes"] = str(mem.get("notes")) + " | no target from video: guessed"
        mem["stage"] = "placed"
        return {"memory": _mem_out(mem), "act": {"tool": "act_place",
                "args": {"x": float(t[0]), "y": float(t[1]), "yaw": float(tcp[5])}}}
    if stage == "placed":
        # verify the cube rests on the chosen target; otherwise pick it again (bounded attempts)
        t = mem.get("target_pos")
        cal = _calib(cur)
        if t is not None and cal is not None and int(mem.get("attempts") or 0) < MAX_PICKS:
            c = _cube_xyz(cur, mem.get("color") or "red", cal)
            if c is not None and c[2] < 0.035 and (c[0] - t[0]) ** 2 + (c[1] - t[1]) ** 2 > 0.03 ** 2:
                mem["notes"] = str(mem.get("notes")) + " | re-pick: cube off target"
                return _pick_decision(mem, cur)
        mem["stage"] = "done"
    mem["stage"] = "done"
    return {"memory": _mem_out(mem), "act": {"tool": "act_observe", "args": {}}}

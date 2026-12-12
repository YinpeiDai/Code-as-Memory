"""VideoUnmaskSwap (RoboMME-Plus) policy.

Shell game with many identical white containers. The task video shows coloured cubes, containers dropped onto
them, then continuous sliding swaps; the swaps continue for ~60 steps after execution starts. The policy tracks
every container in world xy (fused front + wrist depth), keeps tracking while holding still until the scene settles,
then lifts the containers hiding the requested colours in goal order (all but the last are put back)."""

HOVER_Z = 0.20
GRASP_Z = 0.063
RELEASE_Z = 0.068
GRASP_OFFSET = (-0.0055, 0.0)   # m, expert grasp minus wrist top-face fit centre (11 demo grasps: -0.0055 +- 0.0004)
COLOR_WORDS = {"red": "red", "green": "green", "blue": "blue", "yellow": "yellow", "purple": "purple",
               "violet": "purple", "orange": "orange", "white": "white", "black": "dark", "gray": "dark",
               "grey": "dark"}
STILL_PX = 20      # changed front pixels per frame regarded as no motion
STILL_RUN = 8      # consecutive still frames that end the watch
WATCH_MAX = 220    # steps per watch action


def _goal_plan(goal):
    """[(colour, take_all)] in goal order, e.g. 'the one hiding the red cube, followed by all containers hiding
    green cubes' -> [('red', False), ('green', True)]."""
    text = str(goal).lower().replace(",", " , ")
    for sep in ("followed by", "and finally", "finally", " then ", ","):
        text = text.replace(sep, " | ")
    out = []
    for clause in text.split("|"):
        words = [w.strip(".;:") for w in clause.split()]
        col = None
        for w in words:
            if w in COLOR_WORDS:
                col = COLOR_WORDS[w]
        if col is None:
            continue
        take_all = ("all" in words) or ("every" in words) or ("cubes" in words)
        out.append((col, bool(take_all)))
    return out


def _motion_px(f0, f1):
    a = np.asarray(f0.front_rgb).astype(int)
    b = np.asarray(f1.front_rgb).astype(int)
    return int((np.abs(a - b).max(-1) > 30).sum())


def _state_arrays(trk):
    T = np.array(trk, dtype=float).reshape(-1, 6)
    return T[:, 0:2].copy(), T[:, 2:4].copy(), T[:, 4].astype(int), T[:, 5].astype(int)


def _state_list(pos, vel, miss, age):
    return [[float(pos[k, 0]), float(pos[k, 1]), float(vel[k, 0]), float(vel[k, 1]), int(miss[k]), int(age[k])]
            for k in range(len(pos))]


def _run_tracking(frames, mem):
    """Advance cube detection / container tracking over frames. Updates mem['trk'], mem['owners'], mem['cubes']."""
    trk = mem.get("trk")
    cubes = mem.get("cubes") or []
    pos = vel = miss = age = None
    if trk:
        pos, vel, miss, age = _state_arrays(trk)
    nf = 0
    for f in frames:
        P = _top_points(f)
        if pos is None:
            if len(P) < 40:
                c = _merge_close(_all_cubes(f))
                if len(c) >= len(cubes):
                    cubes = [[str(a[0]), float(a[1]), float(a[2]), int(a[3])] for a in c]
                continue
            if cubes:
                pos = np.array([[c[1], c[2]] for c in cubes], dtype=float)
            else:
                init = _init_containers(P)
                if not init:
                    continue
                pos = np.array(init, dtype=float)
                cubes = [["unknown", float(p[0]), float(p[1]), 0] for p in pos]
            vel = np.zeros_like(pos)
            miss = np.zeros(len(pos), dtype=int)
            age = np.full(len(pos), 5, dtype=int)
        pos, vel, miss, age = _track_step2(P, pos, vel, miss, age)
        nf += 1
    mem["cubes"] = cubes
    mem["owners"] = [c[0] for c in cubes]
    mem["trk"] = _state_list(pos, vel, miss, age) if pos is not None else None
    return nf


def _make_targets(goal, mem, start_xy):
    """Goal-ordered [x, y] container targets from the tracked state."""
    trk = mem.get("trk") or []
    cubes = mem.get("cubes") or []
    plan = _goal_plan(goal)
    used = set()
    targets = []
    labels = []
    cur = np.array(start_xy, dtype=float)
    for col, take_all in plan:
        ks = [k for k in range(len(cubes)) if cubes[k][0] == col and k not in used and k < len(trk)]
        if not ks:
            continue
        if not take_all:
            ks = [max(ks, key=lambda k: cubes[k][3])]
        # nearest-neighbour order inside one colour group
        while ks:
            j = min(ks, key=lambda k: math.hypot(trk[k][0] - cur[0], trk[k][1] - cur[1]))
            ks.remove(j)
            used.add(j)
            targets.append([float(trk[j][0]), float(trk[j][1])])
            labels.append(col)
            cur = np.array(trk[j][:2])
    return targets, labels


def perceive_decide(obs, goal, memory, last):
    """Phases: 'watch' (track containers through the video and while holding still until the swaps stop),
    then 'pick' (lift each target container in goal order; all but the last are put back), then 'done'."""
    frames = list(obs.frames)
    mem = dict(memory)
    phase = mem.get("phase") or "watch"
    text = "" if last is None else str(last).lower().replace(" ", "")
    if phase == "watch":
        n = _run_tracking(frames, mem)
        rounds = int(mem.get("watch_rounds") or 0)
        settled = '"settled":true' in text
        if mem.get("trk") is None or (not settled and rounds < 3):
            mem["watch_rounds"] = rounds + 1
            mem["phase"] = "watch"
            mem["pending"] = "watch"
            miss = [t[4] for t in (mem.get("trk") or [])]
            mem["note"] = ("tracked %d frames, containers %d, lost %d, cubes %s" % (
                n, len(miss), sum(1 for m in miss if m > 0), [c[0] for c in (mem.get("cubes") or [])]))[:300]
            return {"memory": mem, "act": {"tool": "act_watch", "args": {"max_steps": WATCH_MAX}}}
        tcp = obs.current.tcp
        targets, labels = _make_targets(goal, mem, [tcp[0], tcp[1]])
        mem["targets"] = targets
        mem["next_index"] = 0
        mem["attempts"] = 0
        mem["phase"] = "pick"
        mem["note"] = ("targets %s %s" % (labels, [[round(a, 3) for a in t] for t in targets]))[:300]
        text = ""
        phase = "pick"
    targets = mem.get("targets") or []
    nxt = int(mem.get("next_index") or 0)
    attempts = int(mem.get("attempts") or 0)
    if mem.get("pending") == "pick" and text:
        if '"grasped":true' in text:
            nxt += 1
            attempts = 0
        else:
            attempts += 1
            if attempts >= 3:
                nxt += 1
                attempts = 0
    mem["next_index"] = nxt
    mem["attempts"] = attempts
    if not targets or nxt >= len(targets):
        mem["phase"] = "done"
        mem["pending"] = "hold"
        return {"memory": mem, "act": {"tool": "act_hold", "args": {"gripper": -1.0 if targets else 1.0}}}
    t = targets[nxt]
    final = nxt == len(targets) - 1
    mem["pending"] = "pick"
    return {"memory": mem, "act": {"tool": "act_pick_container",
                                   "args": {"x": float(t[0]), "y": float(t[1]), "put_back": (not final)}}}


def _move(robot, target, yaw, grip, max_lin=0.012, max_yaw=0.06, tol=0.003, settle=25):
    f = robot.now()
    p = np.array(f.tcp[:3], dtype=float)
    y0 = float(f.tcp[5])
    goal = np.array(target, dtype=float)
    dy = (yaw - y0 + math.pi) % (2 * math.pi) - math.pi
    n = int(max(1, math.ceil(max(np.linalg.norm(goal - p) / max_lin, abs(dy) / max_yaw))))
    for i in range(1, n + 1):
        q = p + (goal - p) * i / n
        robot.step(q[0], q[1], q[2], math.pi, 0.0, y0 + dy * i / n, grip)
    for _ in range(settle):
        f = robot.now()
        if np.linalg.norm(np.array(f.tcp[:3]) - goal) < tol:
            break
        robot.step(goal[0], goal[1], goal[2], math.pi, 0.0, y0 + dy, grip)
    return robot.now()


def _hold(robot, n, grip):
    f = robot.now()
    p = f.tcp
    for _ in range(n):
        robot.step(p[0], p[1], p[2], math.pi, 0.0, p[5], grip)
    return robot.now()


def act_watch(robot, max_steps=220):
    """Hold the current pose (gripper open) while the containers keep moving; stop once the front image has been
    unchanged for several consecutive steps or after max_steps. The observed frames go to the next decision for
    tracking. Returns settled flag and steps used."""
    f0 = robot.now()
    p = f0.tcp
    prev = f0
    run = 0
    n = 0
    for i in range(int(max_steps)):
        robot.step(p[0], p[1], p[2], math.pi, 0.0, p[5], 1.0)
        n += 1
        cur = robot.now()
        if _motion_px(prev, cur) < STILL_PX:
            run += 1
        else:
            run = 0
        prev = cur
        if run >= STILL_RUN:
            return {"settled": True, "steps": n}
    return {"settled": False, "steps": n}


def act_pick_container(robot, x, y, put_back=False):
    """Hover above (x, y) at 0.2 m, fit the container top face in the wrist depth view (centre + yaw), descend to
    grasp height, close, lift to 0.2 m. If put_back, lower it again, open and retreat to 0.15 m. Returns grasped."""
    f = _move(robot, [x, y, HOVER_Z], float(robot.now().tcp[5]), 1.0)
    yaw = float(f.tcp[5])
    fit = _top_face(robot.now(), x, y, radius=0.04)
    info = {"x0": x, "y0": y}
    if fit is not None and math.hypot(fit[0] - x, fit[1] - y) < 0.035:
        x, y, yaw = fit[0], fit[1], fit[2]
        _move(robot, [x, y, HOVER_Z], yaw, 1.0)
        fit2 = _top_face(robot.now(), x, y, radius=0.032)
        if fit2 is not None and math.hypot(fit2[0] - x, fit2[1] - y) < 0.015:
            x, y, yaw = fit2[0], fit2[1], fit2[2]
        info["fit"] = True
    else:
        info["fit"] = False
    gx = x + GRASP_OFFSET[0]
    gy = y + GRASP_OFFSET[1]
    _move(robot, [gx, gy, HOVER_Z], yaw, 1.0)
    _move(robot, [gx, gy, GRASP_Z + 0.04], yaw, 1.0)
    _move(robot, [gx, gy, GRASP_Z], yaw, 1.0, max_lin=0.006, tol=0.002)
    f = _hold(robot, 15, -1.0)
    width = float(np.mean(f.fingers))
    info.update({"x": gx, "y": gy, "yaw": yaw, "finger": width})
    if width <= 0.004:
        _hold(robot, 8, 1.0)
        _move(robot, [gx, gy, HOVER_Z], yaw, 1.0)
        info["grasped"] = False
        return info
    _move(robot, [gx, gy, HOVER_Z], yaw, -1.0)
    f = _hold(robot, 10, -1.0)
    width2 = float(np.mean(f.fingers))
    if width2 < 0.004:
        _hold(robot, 8, 1.0)
        info.update({"grasped": False, "dropped": True, "finger": width2})
        return info
    if put_back:
        _move(robot, [gx, gy, RELEASE_Z], yaw, -1.0, max_lin=0.01)
        _hold(robot, 12, 1.0)
        _move(robot, [gx, gy, 0.15], yaw, 1.0)
    info.update({"grasped": True, "finger": width2, "put_back": bool(put_back)})
    return info


def act_hold(robot, gripper=1.0):
    """Hold the current pose for a few steps with the given gripper command (-1 keeps a grasp closed)."""
    _hold(robot, 10, -1.0 if gripper < 0 else 1.0)
    return {"held": True}

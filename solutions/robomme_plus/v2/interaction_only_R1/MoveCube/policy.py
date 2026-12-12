"""MoveCube policy: classify demonstrated manner from the reset video, then reproduce it on the new layout."""

ROLL = -math.pi
Z_SAFE = 0.15
HOOK_PULL_Z = 0.024
HOOK_PITCH = 0.18


def _demo_frames(obs):
    return [f for f in obs.frames if f.phase == "demo"]


def _analyze_demo(frames):
    """Classify the manner: pick / push / hook, from finger closure events and grasp location."""
    if not frames:
        return {"mode": "pick", "why": "no demo frames"}
    first = frames[0]
    s0 = _scene(first)
    fw = np.array([float(np.mean(f.fingers)) for f in frames])
    tcp = np.array([[float(v) for v in f.tcp] for f in frames])
    closed = np.where(fw < 0.03)[0]
    info = {"cube0": s0["cube"]["xy"] if s0["cube"] else None,
            "target0": s0["target"]["xy"] if s0["target"] else None,
            "n_demo": len(frames)}
    if len(closed) == 0:
        info.update({"mode": "push_open", "why": "gripper never closed"})
        return info
    i = int(closed[0])
    j = min(len(frames) - 1, i + 25)
    w = float(fw[j])
    gxy = tcp[i, :2]
    info.update({"grasp_xy": [float(gxy[0]), float(gxy[1])], "grasp_z": float(tcp[i, 2]),
                 "grip_width": w, "close_index": i})
    if w < 0.004:
        info.update({"mode": "push", "why": "gripper closed on nothing"})
        return info
    if s0["cube"] is not None and float(np.linalg.norm(gxy - np.array(s0["cube"]["xy"]))) < 0.05:
        info.update({"mode": "pick", "why": "grasp at cube"})
        return info
    info.update({"mode": "hook", "why": "grasped object away from cube"})
    return info


def _pose(x, y, z, yaw, pitch=0.0):
    return [float(x), float(y), float(z), ROLL, float(pitch), float(yaw)]


def _rot(v, a):
    c, s = math.cos(a), math.sin(a)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def _plan_hook(peg, cube, target):
    """Choose grasp yaw and pull yaw; the hook axis (handle->tip) must point away from the target."""
    th = peg["axis"]
    u = np.array(target) - np.array(cube)
    dist = float(np.linalg.norm(u))
    u = u / max(dist, 1e-6)
    phi = math.atan2(-u[1], -u[0])
    best = None
    for off in (0.0, math.pi):
        pg = _wrap(th + off)
        d = _wrap(phi - th)
        for dd in (d, d - 2 * math.pi, d + 2 * math.pi):
            pp = pg + dd
            if abs(pp) > math.pi:
                continue
            cost = max(abs(pg), abs(pp)) + 0.1 * abs(dd)
            if best is None or cost < best[0]:
                best = (cost, pg, pp, off)
    _, pg, pp, off = best
    return {"yaw_grasp": pg, "yaw_pull": pp, "flip": off, "phi": phi, "u": [float(u[0]), float(u[1])], "dist": dist}


def perceive_decide(obs, goal, memory, last):
    """State machine. Stage 'init' analyses the reset video and current scene; later stages issue motions."""
    mem = {k: memory.get(k) for k in ("stage", "mode", "demo", "scene", "plan", "log", "tries")}
    stage = mem["stage"] or "init"
    cur = obs.current
    tcp = [float(v) for v in cur.tcp]
    log = mem["log"] or ""
    if stage == "init":
        demo = _analyze_demo(_demo_frames(obs))
        sc = _scene(cur)
        mem["demo"] = demo
        mem["mode"] = demo["mode"]
        mem["scene"] = {"cube": sc["cube"], "target": sc["target"], "pegs": sc["pegs"][:2]}
        mem["tries"] = 0
        log += "init mode=%s; " % demo["mode"]
        stage = "start"
    mode = mem["mode"]
    sc = mem["scene"]
    act = None
    if sc["cube"] is None or sc["target"] is None:
        mem["stage"] = "done"
        mem["log"] = log + "missing cube/target; "
        return {"memory": mem, "act": {"tool": "act_gripper", "args": {"grip": 1.0, "steps": 1}}}
    cube = sc["cube"]["xy"]
    target = sc["target"]["xy"]
    ztop = sc["cube"]["ztop"]
    if mode == "hook":
        if not sc["pegs"]:
            mode = "push"
            mem["mode"] = "push"
            log += "no peg found -> push; "
    if stage == "done":
        act = {"tool": "act_gripper", "args": {"grip": 1.0 if mode != "hook" else -1.0, "steps": 5}}
    elif mode == "hook":
        peg = sc["pegs"][0]
        if mem["plan"] is None:
            mem["plan"] = _plan_hook(peg, cube, target)
        pl = mem["plan"]
        h = peg["handle"]
        zg = max(0.010, peg["handle_ztop"] - 0.009)
        a_peg = np.array([math.cos(peg["axis"]), math.sin(peg["axis"])])
        if stage == "start":
            act = {"tool": "act_path", "args": {"waypoints": [
                _pose(tcp[0], tcp[1], max(tcp[2], Z_SAFE), pl["yaw_grasp"]),
                _pose(h[0], h[1], 0.10, pl["yaw_grasp"]),
                _pose(h[0], h[1], 0.05, pl["yaw_grasp"])], "grip": 1.0}}
            stage = "descend_peg"
        elif stage == "descend_peg":
            act = {"tool": "act_path", "args": {"waypoints": [_pose(h[0], h[1], zg, pl["yaw_grasp"])],
                                                 "grip": 1.0, "lin_step": 0.004}}
            stage = "close_peg"
        elif stage == "close_peg":
            act = {"tool": "act_gripper", "args": {"grip": -1.0, "steps": 15}}
            stage = "lift_peg"
        elif stage == "lift_peg":
            fw = float(np.mean(cur.fingers))
            log += "peg grip width %.4f; " % fw
            act = {"tool": "act_path", "args": {"waypoints": [_pose(h[0], h[1], 0.12, pl["yaw_grasp"])],
                                                 "grip": -1.0, "lin_step": 0.006}}
            stage = "to_prepull"
        elif stage == "to_prepull":
            # hook geometry in peg frame (x along handle->tip, y toward bracket side)
            contact_along = peg["tip_along"] - 0.029
            lat = peg["side"] * max(0.035, min(0.06, 0.5 * peg["lat_ext"]))
            along0 = max(0.12, peg["pink_along_min"] - 0.07)
            phi = pl["phi"]
            off = _rot([along0, lat], phi)
            start = np.array(cube) - off
            pull_len = (contact_along - along0) + pl["dist"]
            u = np.array(pl["u"])
            end = start + u * pull_len
            pl["start"] = [float(start[0]), float(start[1])]
            pl["end"] = [float(end[0]), float(end[1])]
            pl["pull_len"] = float(pull_len)
            mem["plan"] = pl
            pitch = HOOK_PITCH * (1.0 if pl["flip"] == 0.0 else -1.0)
            act = {"tool": "act_path", "args": {"waypoints": [
                _pose(h[0], h[1], 0.15, pl["yaw_grasp"]),
                _pose(start[0], start[1], 0.15, pl["yaw_pull"]),
                _pose(start[0], start[1], 0.06, pl["yaw_pull"]),
                _pose(start[0], start[1], HOOK_PULL_Z, pl["yaw_pull"]),
                _pose(start[0], start[1], HOOK_PULL_Z, pl["yaw_pull"], pitch)],
                "grip": -1.0, "lin_step": 0.008, "rot_step": 0.04}}
            stage = "pull"
        elif stage == "pull":
            pitch = HOOK_PITCH * (1.0 if pl["flip"] == 0.0 else -1.0)
            e = pl["end"]
            act = {"tool": "act_path", "args": {"waypoints": [_pose(e[0], e[1], HOOK_PULL_Z, pl["yaw_pull"], pitch)],
                                                 "grip": -1.0, "lin_step": 0.002, "rot_step": 0.04}}
            stage = "post"
        elif stage == "post":
            sc2 = _scene(cur)
            if sc2["cube"] is not None:
                log += "after pull cube=%s target=%s; " % (np.round(sc2["cube"]["xy"], 3).tolist(), np.round(target, 3).tolist())
            act = {"tool": "act_path", "args": {"waypoints": [_pose(tcp[0], tcp[1], 0.06, tcp[5])], "grip": -1.0,
                                                 "lin_step": 0.004}}
            stage = "done"
    elif mode == "pick":
        yaw = 0.0
        zc = max(0.012, ztop - 0.02)
        if stage == "start":
            act = {"tool": "act_path", "args": {"waypoints": [_pose(tcp[0], tcp[1], max(tcp[2], Z_SAFE), yaw),
                                                               _pose(cube[0], cube[1], 0.10, yaw)], "grip": 1.0}}
            stage = "descend"
        elif stage == "descend":
            act = {"tool": "act_path", "args": {"waypoints": [_pose(cube[0], cube[1], zc, yaw)], "grip": 1.0, "lin_step": 0.005}}
            stage = "close"
        elif stage == "close":
            act = {"tool": "act_gripper", "args": {"grip": -1.0, "steps": 15}}
            stage = "carry"
        elif stage == "carry":
            log += "cube grip width %.4f; " % float(np.mean(cur.fingers))
            act = {"tool": "act_path", "args": {"waypoints": [_pose(cube[0], cube[1], 0.12, yaw),
                                                               _pose(target[0], target[1], 0.12, yaw),
                                                               _pose(target[0], target[1], zc + 0.01, yaw)],
                                                 "grip": -1.0, "lin_step": 0.008}}
            stage = "release"
        elif stage == "release":
            act = {"tool": "act_gripper", "args": {"grip": 1.0, "steps": 10}}
            stage = "retreat"
        elif stage == "retreat":
            act = {"tool": "act_path", "args": {"waypoints": [_pose(target[0], target[1], 0.15, yaw)], "grip": 1.0}}
            stage = "done"
    else:  # push (closed gripper by default)
        grip = 1.0 if mode == "push_open" else -1.0
        u = np.array(target) - np.array(cube)
        dist = float(np.linalg.norm(u))
        u = u / max(dist, 1e-6)
        yaw = _wrap(math.atan2(u[1], u[0]) + math.pi / 2)  # fingers' closing axis along push direction
        if abs(yaw) > math.pi / 2:
            yaw = _wrap(yaw + math.pi)
        back = np.array(cube) - u * 0.07
        cont = np.array(target) - u * 0.03
        if stage == "start":
            act = {"tool": "act_path", "args": {"waypoints": [_pose(tcp[0], tcp[1], max(tcp[2], Z_SAFE), yaw),
                                                               _pose(back[0], back[1], 0.10, yaw)], "grip": grip}}
            stage = "descend"
        elif stage == "descend":
            act = {"tool": "act_path", "args": {"waypoints": [_pose(back[0], back[1], 0.015, yaw)], "grip": grip, "lin_step": 0.005}}
            stage = "push"
        elif stage == "push":
            act = {"tool": "act_path", "args": {"waypoints": [_pose(cont[0], cont[1], 0.015, yaw)], "grip": grip, "lin_step": 0.003}}
            stage = "post"
        elif stage == "post":
            act = {"tool": "act_path", "args": {"waypoints": [_pose(tcp[0], tcp[1], 0.10, yaw)], "grip": grip}}
            stage = "done"
    if act is None:
        act = {"tool": "act_gripper", "args": {"grip": 1.0, "steps": 3}}
        stage = "done"
    mem["stage"] = stage
    mem["log"] = log[-1500:]
    return {"memory": mem, "act": act}

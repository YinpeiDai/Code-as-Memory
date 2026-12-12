"""MoveCube policy: replicate the tool/manner shown in the reset video, then move the cube onto the target."""

SUCCESS_TOL = 0.011
MAX_PUSHES = 6
TOOL_KINDS = ("hook", "ballstick", "spatula", "club")
RAMP_HEIGHT_PER_M = 0.27


def _mem(memory):
    keys = ("phase", "manner", "video", "tool", "cube", "target", "yaw_cmd", "pushes", "notes")
    out = {}
    for k in keys:
        out[k] = memory.get(k) if isinstance(memory, dict) else None
    if out["phase"] is None:
        out["phase"] = "start"
    if out["pushes"] is None:
        out["pushes"] = 0
    if out["yaw_cmd"] is None:
        out["yaw_cmd"] = 0.0
    if out["notes"] is None:
        out["notes"] = ""
    return out


def _model_points(tool, g):
    P = [tool["handle_pts"], tool["shaft_pts"], tool["end_pts"]]
    P = [np.asarray(p, dtype=float).reshape(-1, 3) for p in P if len(p)]
    A = np.concatenate(P, 0)
    if len(A) > 80:
        A = A[:: int(len(A) / 80) + 1]
    return [[float(q[0] - g[0]), float(q[1] - g[1])] for q in A]


def _obstacles(S, tool):
    W = S["W"]
    M = S["M"]
    z = np.nan_to_num(W[..., 2], nan=-1)
    P = W[M["above"] & (z > 0.010)]
    if len(P) == 0:
        return np.zeros((0, 3))
    keep = np.ones(len(P), bool)
    if S["cube"] is not None:
        keep &= np.sqrt((P[:, 0] - S["cube"][0]) ** 2 + (P[:, 1] - S["cube"][1]) ** 2) > 0.045
    own = [np.asarray(tool[k], dtype=float).reshape(-1, 3) for k in ("handle_pts", "shaft_pts", "end_pts")
           if len(tool[k])]
    if own:
        O = np.concatenate(own, 0)
        if len(O) > 300:
            O = O[:: int(len(O) / 300) + 1]
        Q = P[keep]
        idx = np.nonzero(keep)[0]
        for i0 in range(0, len(Q), 500):
            blk = Q[i0:i0 + 500]
            d = np.sqrt(((blk[:, None, :2] - O[None, :, :2]) ** 2).sum(-1)).min(1)
            keep[idx[i0:i0 + 500][d < 0.03]] = False
    P = P[keep]
    if len(P) > 1500:
        P = P[:: int(len(P) / 1500) + 1]
    return P


def _plan_tool(S, manner, cube, target):
    """Choose the tool instance, grasp yaw and push offset with the lowest planning cost."""
    cands = [t for t in S["tools"] if t["kind"] == manner]
    if not cands:
        cands = list(S["tools"])
    best = None
    for tool in cands:
        m = _tool_model(tool)
        pts = _model_points(tool, m["grasp"])
        obst = _obstacles(S, tool)
        phia = math.atan2(tool["axis"][1], tool["axis"][0])
        home = [-0.06, 0.0]
        for base in (phia, phia + math.pi):
            for psi in _yaw_options(_wrap(base)):
                j7g = _j7_pred(J7_HOME, home, 0.0, m["grasp"], psi)
                if abs(j7g) > J7_LIM:
                    continue
                r = _choose_push(m, cube, target, psi, pts, obst, None, j7g, m["grasp"])
                if r is None:
                    continue
                cost = r[0] + 0.1 * abs(psi) + (0 if tool["kind"] == manner else 5.0)
                if best is None or cost < best[0]:
                    best = (cost, m, psi, r[1], r[2], r[4])
    return best


def _push_path(tool, cube, target, yaw_cmd, lifted, j7_now, p_now):
    m = tool["model"]
    G = _push_geometry(m, cube, target, tool["delta"])
    pk = _pick_yaw(tool["psi_g"] + G["rot"], j7_now, p_now, yaw_cmd, G["p0"], G["p1"])
    psi = pk[1]
    gz = m["grasp"][2]
    zp = gz + m["push_dz"]
    zt = gz + (0.20 if not lifted else 0.065)
    p0, p1, dh = G["p0"], G["p1"], G["dir"]
    back = 0.015
    path = [[p0[0], p0[1], zt, psi, 0.012, 25], [p0[0], p0[1], zp + 0.02, psi, 0.008, 10],
            [p0[0], p0[1], zp, psi, 0.003, 10],
            [p1[0], p1[1], zp, psi, 0.0025, 8],
            [p1[0] - back * dh[0], p1[1] - back * dh[1], zp, psi, 0.003]]
    return path, psi, G


def _wait(mem, steps, grip):
    return {"memory": mem, "act": {"tool": "act_wait", "args": {"steps": steps, "gripper": grip,
                                                               "yaw_ref": mem["yaw_cmd"]}}}


def _start(mem, obs, cur):
    manner, info = _classify_video(obs.frames)
    mem["manner"] = manner
    mem["video"] = info
    S = _scene(cur)
    cube = S["cube"]
    target = S["target"]
    mem["cube"] = None if cube is None else [cube[0], cube[1], cube[2]]
    mem["target"] = None if target is None else [target[0], target[1], 0.0]
    if cube is None or target is None:
        mem["notes"] = "cube/target not found"
        mem["phase"] = "done"
        return _wait(mem, 5, 1.0)
    if manner == "ramp" and S["balls"] and S["ramp"] is not None:
        b = max(S["balls"], key=lambda q: q["n"])
        r = S["ramp"]
        mem["tool"] = {"kind": "ball", "c": b["c"], "ramp": {k: r[k] for k in r if k != "pts"},
                       "attempt": 0, "zs": None, "cube0": mem["cube"]}
        mem["phase"] = "ball_grasped"
        mem["yaw_cmd"] = 1.5708
        return {"memory": mem, "act": {"tool": "act_grasp", "args": {
            "x": b["c"][0], "y": b["c"][1], "z": max(0.012, b["c"][2] + 0.002), "yaw": 1.5708, "yaw_ref": 0.0,
            "lift": 0.2}}}
    if manner == "pick":
        mem["tool"] = {"kind": "cube"}
        mem["phase"] = "cube_grasped"
        return {"memory": mem, "act": {"tool": "act_grasp", "args": {
            "x": cube[0] - 0.006, "y": cube[1], "z": max(0.012, cube[2] - 0.02), "yaw": 0.0, "yaw_ref": 0.0,
            "lift": 0.12}}}
    want = manner if manner in TOOL_KINDS else "ballstick"
    if manner not in TOOL_KINDS:
        mem["notes"] = "manner %s; fallback tool push" % manner
    plan = _plan_tool(S, want, cube, target)
    if plan is None:
        # no tool visible: push with the closed gripper
        m = {"kind": "gripper", "grasp": [0.0, 0.0, 0.018], "phi0": 0.0, "k": [0.0, 0.0], "r": 0.012,
             "push_dz": 0.0}
        mem["tool"] = {"model": m, "psi_g": 0.0, "delta": 0.0, "plan_cost": 0.0, "ncol": 0}
        mem["phase"] = "pushing"
        mem["notes"] += "; no tool found, gripper push"
        return _wait(mem, 3, -1.0)
    cost, m, psi, delta, yaw_push, ncol = plan
    mem["tool"] = {"model": m, "psi_g": psi, "delta": delta, "plan_cost": cost, "ncol": ncol}
    mem["phase"] = "grasped"
    mem["yaw_cmd"] = psi
    g = m["grasp"]
    return {"memory": mem, "act": {"tool": "act_grasp", "args": {
        "x": g[0], "y": g[1], "z": g[2], "yaw": psi, "yaw_ref": 0.0, "lift": 0.2}}}


def perceive_decide(obs, goal, memory, last):
    """Video -> manner; scene -> tool + plan; then grasp, push/pull (closed loop) or ball-on-ramp."""
    mem = _mem(memory)
    cur = obs.current
    phase = mem["phase"]
    if phase == "start":
        return _start(mem, obs, cur)

    tool = mem["tool"]
    cube_now, target_now = _cube_target(cur)
    if target_now is not None and target_now[2] > 30:
        mem["target"] = [target_now[0], target_now[1], 0.0]
    T = mem["target"]
    if cube_now is not None and cube_now[3] > 15:
        mem["cube"] = [cube_now[0], cube_now[1], cube_now[2]]
    C = mem["cube"]
    fw = float(np.asarray(cur.fingers, dtype=float).mean())
    tcp = np.asarray(cur.tcp, dtype=float)
    err = math.hypot(C[0] - T[0], C[1] - T[1])

    if phase in ("grasped", "pushing", "done") and tool is not None and "model" in tool:
        if phase == "grasped" and fw < 0.003 and tool["model"]["kind"] != "gripper":
            mem["notes"] += "; grasp missed"
            mem["phase"] = "start"
            return {"memory": mem, "act": {"tool": "act_move", "args": {
                "path": [[float(tcp[0]), float(tcp[1]), 0.25, mem["yaw_cmd"], 0.012]], "gripper": 1.0,
                "yaw_ref": mem["yaw_cmd"]}}}
        if err < SUCCESS_TOL or mem["pushes"] >= MAX_PUSHES:
            mem["phase"] = "done"
            return _wait(mem, 25, -1.0)
        lifted = phase != "grasped" and mem["pushes"] > 0
        j7 = float(np.asarray(cur.joints, dtype=float)[6])
        path, psi, G = _push_path(tool, C, T, mem["yaw_cmd"], lifted, j7, [float(tcp[0]), float(tcp[1])])
        if lifted:
            zl = tool["model"]["grasp"][2] + 0.065
            path = [[float(tcp[0]), float(tcp[1]), zl, mem["yaw_cmd"], 0.006]] + path
        mem["pushes"] = mem["pushes"] + 1
        mem["phase"] = "pushing"
        yaw_prev = mem["yaw_cmd"]
        mem["yaw_cmd"] = psi
        return {"memory": mem, "act": {"tool": "act_move", "args": {"path": path, "gripper": -1.0,
                                                                   "yaw_ref": yaw_prev}}}

    if phase == "cube_grasped":
        z = 0.022
        path = [[float(tcp[0]), float(tcp[1]), 0.12, mem["yaw_cmd"], 0.01], [T[0], T[1], 0.12, 0.0, 0.01, 20],
                [T[0], T[1], z + 0.03, 0.0, 0.006], [T[0], T[1], z, 0.0, 0.003, 10]]
        mem["phase"] = "done"
        return {"memory": mem, "act": {"tool": "act_release", "args": {"path": path, "yaw_ref": mem["yaw_cmd"]}}}

    if phase == "ball_grasped":
        if fw < 0.004:
            mem["notes"] += "; ball grasp missed"
            mem["phase"] = "start"
            return {"memory": mem, "act": {"tool": "act_move", "args": {
                "path": [[float(tcp[0]), float(tcp[1]), 0.25, mem["yaw_cmd"], 0.012]], "gripper": 1.0,
                "yaw_ref": mem["yaw_cmd"]}}}
        path, info = _ramp_release_path(tool, C, T, mem["yaw_cmd"])
        tool["zs"] = info["zs"]
        tool["attempt"] = tool["attempt"] + 1
        tool["release"] = info
        tool["cube0"] = [C[0], C[1]]
        mem["phase"] = "ball_rolled"
        return {"memory": mem, "act": {"tool": "act_release", "args": {"path": path, "yaw_ref": mem["yaw_cmd"]}}}

    if phase == "ball_rolled":
        # one more try if the cube is still short of the target and the ball is visible again
        if err >= SUCCESS_TOL and tool["attempt"] < 3:
            S = _scene(cur)
            balls = [b for b in S["balls"] if _reach_ok(b["c"]) and abs(b["c"][1]) < 0.45 and b["c"][0] < 0.25]
            if balls:
                b = max(balls, key=lambda q: q["n"])
                c0 = tool["cube0"]
                moved = math.hypot(C[0] - c0[0], C[1] - c0[1])
                tool["moved"] = moved
                tool["c"] = b["c"]
                mem["phase"] = "ball_grasped"
                return {"memory": mem, "act": {"tool": "act_grasp", "args": {
                    "x": b["c"][0], "y": b["c"][1], "z": max(0.012, b["c"][2] + 0.002), "yaw": mem["yaw_cmd"],
                    "yaw_ref": mem["yaw_cmd"], "lift": 0.2}}}
        mem["phase"] = "done"
        return _wait(mem, 30, 1.0)

    holding = tool is not None and "model" in tool and tool["model"]["kind"] != "gripper"
    return _wait(mem, 30, -1.0 if holding else 1.0)


def _ramp_release_path(tool, C, T, yaw_cmd):
    """Release point on the ramp: on the downhill line through the cube, slightly offset opposite to the
    target's lateral side; drop height grows with the required cube travel (fitted to the two ramp demos)."""
    r = tool["ramp"]
    u = np.array(r["up"], dtype=float)
    v = np.array([-u[1], u[0]])
    coef = r["coef"]
    c = np.array(C[:2], dtype=float)
    t = np.array(T[:2], dtype=float)
    D = float(np.linalg.norm(t - c))
    lat_c = float(c @ v)
    lat_t = float(t @ v)
    off = float(np.clip(-0.23 * (lat_t - lat_c), -0.012, 0.012))
    lat = lat_c + off
    lat = float(np.clip(lat, r["lat_lo"] + 0.03, r["lat_hi"] - 0.03))
    zs = RAMP_HEIGHT_PER_M * D
    if tool.get("zs") is not None and tool.get("moved") is not None:
        # second attempt: scale the drop height by the remaining / achieved travel
        zs = float(tool["zs"]) * float(np.clip(D / max(float(tool["moved"]), 0.02), 0.4, 2.5))
    zs = float(np.clip(zs, 0.02, r["zmax"] - 0.015))
    base = v * lat
    gs = coef[0] * u[0] + coef[1] * u[1]
    z0 = coef[0] * base[0] + coef[1] * base[1] + coef[2]
    s = (zs - z0) / gs if abs(gs) > 1e-6 else r["top"]
    s = float(np.clip(s, r["bot"] + 0.02, r["top"] - 0.03))
    p = base + u * s
    zsurf = coef[0] * p[0] + coef[1] * p[1] + coef[2]
    rad = tool["c"][2]
    zr = float(zsurf + rad + 0.006)
    path = [[float(p[0]), float(p[1]), 0.25, yaw_cmd, 0.012], [float(p[0]), float(p[1]), zr + 0.03, yaw_cmd, 0.008, 15],
            [float(p[0]), float(p[1]), zr, yaw_cmd, 0.003, 10]]
    return path, {"zs": float(zsurf), "p": [float(p[0]), float(p[1]), zr], "lat_off": off, "D": D}

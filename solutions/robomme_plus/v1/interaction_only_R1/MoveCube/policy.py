"""MoveCube policy: imitate the manner shown in the reset video (tool hook pull, pick-place, or push).

The video's robot TCP/finger trajectory is analysed at decision 0. Key poses are expressed relative to the
objects perceived in the first video frame (cube, target, grasped tool) and re-mapped onto the objects
perceived in the execution scene.
"""

PULL_BACKOFF = 0.02     # extra distance (m) behind the cube where the hook lands before pulling
TRANSIT_Z = 0.25        # TCP height for carrying a tool
FREE_Z = 0.15           # TCP height for free-space moves


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _rot(v, a):
    c = math.cos(a)
    s = math.sin(a)
    return [c * v[0] - s * v[1], s * v[0] + c * v[1]]


def _ang(v):
    return math.atan2(v[1], v[0])


def _demo_frames(obs):
    return [f for f in obs.frames if f.phase == "demo"]


def _segments(flags):
    segs = []
    start = None
    for i, fl in enumerate(flags):
        if fl and start is None:
            start = i
        if not fl and start is not None:
            segs.append((start, i - 1))
            start = None
    if start is not None:
        segs.append((start, len(flags) - 1))
    return segs


def _tool_offset_from_frames(frames):
    """Median pink-end offset in gripper-yaw frame over frames where a tool end is visible near the TCP."""
    offs = []
    for f in frames:
        tcp = np.asarray(f.tcp, dtype=float)
        W, ok = _world(f)
        M = _masks(f)
        for comp in _components(M["pink"] & ok, 8)[:4]:
            s = _blob_stats(W, comp)
            rel = s["mean"][:2] - tcp[:2]
            d = float(np.linalg.norm(rel))
            if 0.15 < d < 0.4 and s["mean"][2] > tcp[2] - 0.12:
                offs.append(_rot(rel, -tcp[5]))
                break
    if len(offs) < 1:
        return None
    o = np.median(np.asarray(offs), axis=0)
    return [float(o[0]), float(o[1])]


def _analyse_demo(obs):
    D = _demo_frames(obs)
    info = {"ok": False}
    if len(D) < 20:
        return info
    T = np.array([np.asarray(f.tcp, dtype=float) for f in D])
    Fw = np.array([float(np.mean(np.asarray(f.fingers, dtype=float))) for f in D])
    f0 = D[0]
    cube = _find_cube(f0)
    target = _find_target(f0)
    info.update({"cube": cube, "target": target, "n": len(D)})
    if cube is None or target is None:
        return info
    open_w = float(Fw[0])
    closed = [i for i in range(len(D)) if Fw[i] < open_w - 0.003]
    if not closed:
        manner = "push_open"
        g = None
    else:
        g = closed[0]
        hold = float(np.median(Fw[g + 5:g + 40])) if g + 6 < len(D) else float(Fw[-1])
        gxy = T[g, :2]
        if hold < 0.004:
            manner = "push_closed"
        elif float(np.linalg.norm(gxy - np.asarray(cube[:2]))) < 0.04:
            manner = "pick"
        else:
            manner = "tool"
    info["manner"] = manner
    info["grasp_idx"] = g
    d = np.asarray(target[:2]) - np.asarray(cube[:2])
    info["dang"] = _ang(d)
    if manner == "tool":
        tools = _find_tools(f0)
        if not tools:
            return info
        gxy = T[g, :2]
        tool = min(tools, key=lambda t: float(np.linalg.norm(np.asarray(t["handle"][:2]) - gxy)))
        info["tool"] = tool
        phi = _ang(np.asarray(tool["end"][:2]) - np.asarray(tool["handle"][:2]))
        info["phi"] = phi
        info["grasp_rel"] = _rot(list(gxy - np.asarray(tool["handle"][:2])), -phi)
        info["grasp_z"] = float(T[g, 2])
        info["grasp_rpy"] = [float(T[g, 3]), float(T[g, 4]), float(T[g, 5])]
        info["yaw_g_minus_phi"] = _wrap(float(T[g, 5]) - phi)
        # lift then first low segment = pull
        lift = None
        for i in range(g, len(D)):
            if T[i, 2] > T[g, 2] + 0.06:
                lift = i
                break
        if lift is None:
            return info
        low = [bool(i > lift and T[i, 2] < 0.06) for i in range(len(D))]
        segs = [s for s in _segments(low) if s[1] - s[0] > 10]
        if not segs:
            return info
        s0, s1 = segs[0]
        p0 = s0
        for i in range(s0, s1 + 1):
            if float(np.linalg.norm(T[i, :2] - T[s0, :2])) < 0.004:
                p0 = i
        mid = (p0 + s1) // 2
        rp = [float(np.median(T[p0:s1 + 1, 3])), float(np.median(T[p0:s1 + 1, 4]))]
        yaw1 = float(np.median(T[p0:s1 + 1, 5]))
        # tool offset in gripper frame from lifted / pulling frames
        sample = [D[i] for i in range(lift, s1 + 1, max(1, (s1 - lift) // 12))]
        o = _tool_offset_from_frames(sample)
        if o is None:
            o = _rot(list(np.asarray(tool["end"][:2]) - gxy), -float(T[g, 5]))
        info["o"] = o
        E1 = np.asarray(T[p0, :2]) + np.asarray(_rot(o, yaw1))
        E2 = np.asarray(T[s1, :2]) + np.asarray(_rot(o, float(T[s1, 5])))
        info["r1"] = _rot(list(E1 - np.asarray(cube[:2])), -info["dang"])
        info["r2"] = _rot(list(E2 - np.asarray(target[:2])), -info["dang"])
        info["kappa"] = _wrap(yaw1 + _ang(o) - info["dang"])
        info["pull_z"] = float(np.median(T[p0:s1 + 1, 2]))
        info["pull_rp"] = rp
        info["idx"] = [int(g), int(lift), int(p0), int(s1)]
        info["ok"] = True
    elif manner == "pick":
        lift = None
        info["grasp_off"] = list(T[g, :2] - np.asarray(cube[:2]))
        info["grasp_z"] = float(T[g, 2])
        info["grasp_rpy"] = [float(T[g, 3]), float(T[g, 4]), float(T[g, 5])]
        rel = [i for i in range(g + 5, len(D)) if Fw[i] > Fw[g + 5] + 0.003]
        r = rel[0] if rel else len(D) - 1
        info["place_off"] = list(T[r, :2] - np.asarray(target[:2]))
        info["place_z"] = float(T[r, 2])
        info["place_rpy"] = [float(T[r, 3]), float(T[r, 4]), float(T[r, 5])]
        info["idx"] = [int(g), int(r)]
        info["ok"] = True
    else:
        start = 0 if g is None else g
        low = [bool(i >= start and T[i, 2] < 0.06) for i in range(len(D))]
        segs = [s for s in _segments(low) if s[1] - s[0] > 10]
        if not segs:
            return info
        s0, s1 = max(segs, key=lambda s: float(np.linalg.norm(T[s[1], :2] - T[s[0], :2])))
        p0 = s0
        for i in range(s0, s1 + 1):
            if float(np.linalg.norm(T[i, :2] - T[s0, :2])) < 0.004:
                p0 = i
        info["r1"] = _rot(list(T[p0, :2] - np.asarray(cube[:2])), -info["dang"])
        info["r2"] = _rot(list(T[s1, :2] - np.asarray(target[:2])), -info["dang"])
        info["push_z"] = float(np.median(T[p0:s1 + 1, 2]))
        info["push_rpy"] = [float(np.median(T[p0:s1 + 1, 3])), float(np.median(T[p0:s1 + 1, 4])),
                            float(np.median(T[p0:s1 + 1, 5]))]
        info["grip"] = -1.0 if manner == "push_closed" else 1.0
        info["idx"] = [int(p0), int(s1)]
        info["ok"] = True
    return info


def _wp(x, y, z, rpy, grip, speed, kind=0):
    return [float(x), float(y), float(z), float(rpy[0]), float(rpy[1]), float(rpy[2]), float(grip), float(speed),
            float(kind)]


def _plan_tool_pull(info, cube, target, o_e):
    """Waypoints (from lifted state) for placing the hook behind the cube and pulling it to the target."""
    d = np.asarray(target[:2]) - np.asarray(cube[:2])
    a = _ang(d)
    yaw1 = _wrap(a + info["kappa"] - _ang(o_e))
    r1 = list(info["r1"])
    r1b = [r1[0] - PULL_BACKOFF, r1[1]]
    E1 = np.asarray(cube[:2]) + np.asarray(_rot(r1b, a))
    E2 = np.asarray(target[:2]) + np.asarray(_rot(info["r2"], a))
    oo = np.asarray(_rot(o_e, yaw1))
    G1 = E1 - oo
    G2 = E2 - oo
    rp = info["pull_rp"]
    z = info["pull_z"]
    rpy_up = [rp[0], 0.0, yaw1]
    rpy = [rp[0], rp[1], yaw1]
    return [
        _wp(G1[0], G1[1], TRANSIT_Z, rpy_up, -1, 0.008),
        _wp(G1[0], G1[1], z + 0.05, rpy, -1, 0.006),
        _wp(G1[0], G1[1], z, rpy, -1, 0.003),
        _wp(G2[0], G2[1], z, rpy, -1, 0.0025),
    ]


def perceive_decide(obs, goal, memory, last):
    """Decision 0 analyses the reset video and the scene; later decisions run the queued motion stages."""
    mem = {k: memory.get(k) for k in ("stage", "manner", "params", "queue", "notes", "tries")}
    if mem["stage"] is None:
        info = _analyse_demo(obs)
        cur = obs.current
        cube = _find_cube(cur)
        target = _find_target(cur)
        mem["stage"] = 0
        mem["tries"] = 0
        mem["manner"] = info.get("manner", "unknown")
        notes = {"demo": {k: info.get(k) for k in ("manner", "cube", "target", "idx", "o", "r1", "r2", "kappa",
                                                    "pull_z", "pull_rp", "ok")},
                 "cube": cube, "target": target}
        params = {"info": info, "cube": cube, "target": target}
        queue = []
        if info.get("ok") and cube is not None and target is not None:
            if mem["manner"] == "tool":
                tools = _find_tools(cur)
                notes["tools"] = tools
                if tools:
                    ref = info["tool"]
                    tool = min(tools, key=lambda t: abs(t["end_major"] - ref["end_major"]) / 0.01
                               + abs(t["dist"] - ref["dist"]) / 0.05)
                    phi_e = _ang(np.asarray(tool["end"][:2]) - np.asarray(tool["handle"][:2]))
                    gr = np.asarray(tool["handle"][:2]) + np.asarray(_rot(info["grasp_rel"], phi_e))
                    yaw_g = _wrap(info["grasp_rpy"][2] + phi_e - info["phi"])
                    rpy = [info["grasp_rpy"][0], info["grasp_rpy"][1], yaw_g]
                    gz = info["grasp_z"] + (tool["handle"][2] - ref["handle"][2])
                    params["tool"] = tool
                    params["yaw_g"] = yaw_g
                    params["o_table"] = _rot(list(np.asarray(tool["end"][:2]) - gr), -yaw_g)
                    queue = [
                        ["path", [_wp(gr[0], gr[1], FREE_Z, rpy, 1, 0.01), _wp(gr[0], gr[1], gz + 0.04, rpy, 1, 0.006),
                                  _wp(gr[0], gr[1], gz, rpy, 1, 0.003)]],
                        ["grip", -1.0],
                        ["path", [_wp(gr[0], gr[1], gz + 0.03, rpy, -1, 0.003),
                                  _wp(gr[0], gr[1], TRANSIT_Z, rpy, -1, 0.006)]],
                        ["plan_pull"],
                    ]
            elif mem["manner"] == "pick":
                g = np.asarray(cube[:2]) + np.asarray(info["grasp_off"])
                p = np.asarray(target[:2]) + np.asarray(info["place_off"])
                rg = info["grasp_rpy"]
                rpl = info["place_rpy"]
                queue = [
                    ["path", [_wp(g[0], g[1], FREE_Z, rg, 1, 0.01), _wp(g[0], g[1], info["grasp_z"] + 0.04, rg, 1, 0.006),
                              _wp(g[0], g[1], info["grasp_z"], rg, 1, 0.003)]],
                    ["grip", -1.0],
                    ["path", [_wp(g[0], g[1], FREE_Z, rg, -1, 0.006), _wp(p[0], p[1], FREE_Z, rpl, -1, 0.008),
                              _wp(p[0], p[1], info["place_z"], rpl, -1, 0.004)]],
                    ["grip", 1.0],
                    ["path", [_wp(p[0], p[1], FREE_Z, rpl, 1, 0.006)]],
                ]
            else:
                d = np.asarray(target[:2]) - np.asarray(cube[:2])
                a = _ang(d)
                th = a - info["dang"]
                r1 = list(info["r1"])
                r1b = [r1[0] - PULL_BACKOFF, r1[1]]
                G1 = np.asarray(cube[:2]) + np.asarray(_rot(r1b, a))
                G2 = np.asarray(target[:2]) + np.asarray(_rot(info["r2"], a))
                pr = info["push_rpy"]
                rpy = [pr[0], pr[1], _wrap(pr[2] + th)]
                gp = info["grip"]
                z = info["push_z"]
                queue = [
                    ["grip", gp],
                    ["path", [_wp(G1[0], G1[1], FREE_Z, rpy, gp, 0.01), _wp(G1[0], G1[1], z + 0.04, rpy, gp, 0.006),
                              _wp(G1[0], G1[1], z, rpy, gp, 0.003), _wp(G2[0], G2[1], z, rpy, gp, 0.003)]],
                    ["path", [_wp(G2[0], G2[1], z + 0.06, rpy, gp, 0.004)]],
                ]
        mem["params"] = params
        mem["queue"] = queue
        mem["notes"] = str(notes)[:1500]
    queue = list(mem["queue"] or [])
    params = mem["params"] or {}
    # expand re-planning stages
    while queue and queue[0][0] == "plan_pull":
        queue.pop(0)
        fingers = float(np.mean(np.asarray(obs.current.fingers, dtype=float)))
        info = params["info"]
        if fingers < 0.004:
            mem["notes"] = (str(mem["notes"]) + " | grasp failed fingers=%.4f" % fingers)[-1500:]
            mem["tries"] = (mem["tries"] or 0) + 1
            queue = []
            break
        o_air = _tool_offset_from_frames(obs.sampled(max(1, len(obs.frames) // 6))[-6:])
        o_e = o_air if o_air is not None else params.get("o_table") or info["o"]
        if o_air is not None and float(np.linalg.norm(np.asarray(o_air) - np.asarray(info["o"]))) > 0.06:
            o_e = params.get("o_table") or info["o"]
        params["o_e"] = o_e
        wps = _plan_tool_pull(info, params["cube"], params["target"], o_e)
        queue = [["path", wps[:3]], ["path", [wps[3]]], ["check_pull"]] + queue
        mem["notes"] = (str(mem["notes"]) + " | o_air=%s o_used=%s" % (str(o_air), str(o_e)))[-1500:]
    while queue and queue[0][0] == "check_pull":
        queue.pop(0)
        cube = _find_cube(obs.current)
        target = params["target"]
        tries = mem["tries"] or 0
        if cube is not None and tries < 2:
            err = float(np.linalg.norm(np.asarray(cube[:2]) - np.asarray(target[:2])))
            mem["notes"] = (str(mem["notes"]) + " | after pull cube=%s err=%.3f" % (str([round(c, 3) for c in cube]), err))[-1500:]
            if err > 0.015:
                mem["tries"] = tries + 1
                tcp = np.asarray(obs.current.tcp, dtype=float)
                wps = _plan_tool_pull(params["info"], cube, target, params["o_e"])
                up = _wp(tcp[0], tcp[1], TRANSIT_Z, [tcp[3], 0.0, tcp[5]], -1, 0.006)
                queue = [["path", [up] + wps[:3]], ["path", [wps[3]]], ["check_pull"]] + queue
    mem["stage"] = (mem["stage"] or 0) + 1
    if not queue:
        act = {"tool": "act_hold", "args": {"steps": 20}}
    else:
        item = queue.pop(0)
        if item[0] == "path":
            act = {"tool": "act_path", "args": {"waypoints": item[1]}}
        elif item[0] == "grip":
            act = {"tool": "act_grip", "args": {"value": item[1]}}
        else:
            act = {"tool": "act_hold", "args": {"steps": 5}}
    mem["queue"] = queue
    mem["params"] = params
    return {"memory": mem, "act": act}

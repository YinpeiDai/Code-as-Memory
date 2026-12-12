"""MoveCube policy: imitate the manner shown in the task video (tool push / ball roll / pick-place / gripper push)."""

BASE_XY = (-0.615, 0.0)       # Panda base (ManiSkill convention); used only for reach heuristics
REACH_MAX = 0.78
CUBE_HALF = 0.02
DONE_TOL = 0.005


def _yaw_rep(psi):
    """Representative of yaw (mod 2pi) inside the joint-7-feasible window, or None."""
    lo, hi = -1.95, 3.5
    best = None
    for k in (-2, -1, 0, 1, 2):
        v = psi + 2 * math.pi * k
        if lo <= v <= hi:
            m = min(v - lo, hi - v)
            if best is None or m > best[1]:
                best = (v, m)
    return best


def _reach(xy):
    return math.hypot(xy[0] - BASE_XY[0], xy[1] - BASE_XY[1])


def _rot(a, v):
    c, s = math.cos(a), math.sin(a)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def _footprint(tcp, theta, m):
    """World xy points covered by the held tool (shaft + end) for TCP xy and tool angle theta."""
    pts = []
    s = 0.04
    while s < m["s_tip"] - 0.03:
        pts.append(tcp + _rot(theta, (s, m["shaft_w"])))
        s += 0.025
    for w in np.linspace(m["lat_min"], m["lat_max"], 4):
        for ss in (m["s_tip"] - 0.035, m["s_tip"] - 0.005):
            pts.append(tcp + _rot(theta, (ss, float(w))))
    return np.array(pts)


def _collision_cost(tcp, theta, m, obst, push_z):
    if obst is None or len(obst) == 0:
        return 0.0
    O = obst
    fp = _footprint(tcp, theta, m) if m["s_tip"] > 0.05 else np.zeros((0, 2))
    cost = 0.0
    if len(fp):
        d2 = ((fp[:, None, :] - O[None, :, :2]) ** 2).sum(-1)
        dmin = float(np.sqrt(d2.min()))
        if dmin < 0.025:
            cost += 2.0 + 40.0 * (0.025 - dmin)
    lowo = O[O[:, 2] > push_z - 0.01]
    if len(lowo):
        df = float(np.sqrt(((lowo[:, :2] - tcp[None, :]) ** 2).sum(-1).min()))
        if df < 0.035:
            cost += 2.0 + 40.0 * (0.035 - df)
    tall = O[O[:, 2] > push_z + 0.025]
    if len(tall):
        dt = float(np.sqrt(((tall[:, :2] - tcp[None, :]) ** 2).sum(-1).min()))
        if dt < 0.07:
            cost += 2.0 + 40.0 * (0.07 - dt)
    return cost


def _side_range(m):
    end_len = 0.06 if m["end_w"] > 0.04 else 0.035
    lo = max(m.get("s_low", 0.0) + 0.03, 0.10)
    hi = m["s_tip"] - end_len - 0.02
    return lo, hi


def _candidates(m, d):
    ang = math.atan2(d[1], d[0])
    out = []
    long_tool = m["s_tip"] > 0.05
    if not long_tool:
        for k in range(4):
            out.append({"mode": "tip", "theta": ang + k * math.pi / 2, "contact": (m["s_tip"], 0.0), "pref": 0.0, "lat_tol": 0.012})
        return out
    tip_pref = 0.25 if m["end_w"] < 0.04 else 0.1
    if m.get("hook"):
        tip_pref += 2.0
    for alpha in (0.0, 0.3, -0.3, 0.6, -0.6):
        sc, wc = m["s_tip"], m["l_tip"]
        if abs(alpha) > 0.05 and m["end_w"] > 0.04:
            sc = sc - 0.004
            wc = m["lat_min"] if alpha > 0 else m["lat_max"]
        lt = 0.012 + 0.4 * max(0.0, m["end_w"] - 0.03)
        out.append({"mode": "tip", "theta": ang + alpha, "contact": (sc, wc), "pref": tip_pref + abs(alpha), "lat_tol": lt})
    hk = m.get("hook")
    if hk:
        out.append({"mode": "pull", "theta": ang + math.pi, "contact": (hk["s_in"], hk["w"]), "pref": 0.0,
                    "lat_tol": hk["tol"], "gap": max(0.03, hk["s_in"] - hk["s_arm"] + 0.02)})
    return out


def _sweep_cost(c, tcp0, th0, t0, th1, m):
    """No-lift transit (rotate in place, then slide): penalise tool footprints passing over the cube."""
    cost = 0.0
    dth = _wrap(th1 - th0)
    for k in range(7):
        fp = _footprint(np.array(tcp0), th0 + dth * k / 6.0, m)
        if float(np.min(np.linalg.norm(fp - np.array(c)[None, :], axis=1))) < 0.045:
            cost += 1.0
    for k in range(7):
        p = np.array(tcp0) + (np.array(t0) - np.array(tcp0)) * k / 6.0
        fp = _footprint(p, th1, m)
        if float(np.min(np.linalg.norm(fp - np.array(c)[None, :], axis=1))) < 0.035:
            cost += 1.0
    mv = np.array(t0) - np.array(tcp0)
    ax = np.array([math.cos(th1), math.sin(th1)])
    fwd = float(mv @ ax)
    lat = float(abs(mv @ np.array([-ax[1], ax[0]])))
    cost = min(cost, 6.0) + 2.0 * max(fwd, 0.0) + 30.0 * lat + 30.0 * max(-fwd, 0.0)
    return cost


def _plan_push(c, g, m, obst=None, push_z=0.02, banned=None, sweep_from=None):
    """Pick the push candidate (tool pose) with the lowest reach/yaw/collision/preference cost.

    banned: list of modes whose previous leg did not move the cube (penalised)."""
    e = np.array(g) - np.array(c)
    dist = float(np.linalg.norm(e))
    d = e / max(dist, 1e-9)
    O = np.array(obst, dtype=float) if obst else None
    if O is not None and len(O):
        keep = (np.linalg.norm(O[:, :2] - np.array(c)[None, :], axis=1) > 0.04) & \
               (np.linalg.norm(O[:, :2] - np.array(g)[None, :], axis=1) > 0.04)
        O = O[keep]
    best = None
    cands = _candidates(m, d)
    if sweep_from is not None and m["s_tip"] > 0.05:
        tc = np.array(sweep_from[0])
        vc = np.array(c) - tc
        th_c = math.atan2(vc[1], vc[0])
        off_c = _rot(th_c, (m["s_tip"], m["l_tip"]))
        # gap that puts the start TCP closest to the current TCP (rotation in place, no slide)
        gap = float((np.array(c) - CUBE_HALF * d - off_c - tc) @ d)
        gap = max(0.012, min(0.08, gap))
        cands.append({"mode": "tip", "theta": th_c, "contact": (m["s_tip"], m["l_tip"]), "pref": 0.1,
                      "lat_tol": 0.012, "gap": gap})
    for cand in cands:
        theta = cand["theta"]
        psi = theta - m["phi"]
        rep = _yaw_rep(psi)
        off = _rot(theta, cand["contact"])
        t0 = np.array(c) - d * (CUBE_HALF + cand.get("gap", 0.03)) - off
        t1 = np.array(g) - d * CUBE_HALF - off
        cost = cand["pref"]
        if banned:
            cost += 1.5 * banned.count(cand["mode"])
        if sweep_from is not None:
            cost += _sweep_cost(c, sweep_from[0], sweep_from[1], t0, theta, m)
            if cand["mode"] == "side":
                cost += 0.3
        cost += 10.0 if rep is None else max(0.0, 0.4 - rep[1]) * 2.0
        for t in (t0, t1):
            r = _reach(t)
            if r > REACH_MAX:
                cost += 5.0 + 20 * (r - REACH_MAX)
            if r < 0.225:
                cost += 5.0 + 20 * (0.225 - r)
            elif r < 0.27:
                cost += 1.5 * (0.27 - r) / 0.035
        fp0 = _footprint(t0, theta, m) if m["s_tip"] > 0.05 else None
        if fp0 is not None:
            body = fp0[:-8] if len(fp0) > 8 else fp0[:0]
            if len(body):
                dc = float(np.min(np.linalg.norm(body - np.array(c)[None, :], axis=1)))
                if dc < 0.035:
                    cost += 3.0 + 40.0 * (0.035 - dc)
        if O is not None and len(O):
            cost += _collision_cost(t0, theta, m, O, push_z)
            cost += _collision_cost(0.5 * (t0 + t1), theta, m, O, push_z) * 0.7
            cost += _collision_cost(t1, theta, m, O, push_z) * 0.7
        if best is None or cost < best["cost"]:
            best = {"cost": cost, "mode": cand["mode"], "theta": theta, "psi": rep[0] if rep else psi,
                    "contact": list(cand["contact"]), "lat_tol": cand["lat_tol"],
                    "start": t0.tolist(), "end": t1.tolist(), "d": d.tolist(), "dist": dist}
    return best


def _target_xy(scene, memory):
    if memory.get("target"):
        return memory["target"]
    if scene["target"]:
        return scene["target"]["xy"]
    return None


TOOL_MATCH_MAX = 2.0


def _select_tool(scene, ref):
    """Tool most similar to the video tool; None if nothing is similar enough (grasping a distractor fails)."""
    if not scene["tools"]:
        return None
    if ref is None:
        return scene["tools"][0]
    best = min(scene["tools"], key=lambda t: _tool_distance(ref, t))
    if _tool_distance(ref, best) > TOOL_MATCH_MAX:
        return None
    return best


def _finger_hits(x, y, yaw, z, O):
    """Count obstacle points inside the two open finger volumes for a top-down grasp."""
    if O is None or len(O) == 0:
        return 0
    ax = np.array([math.cos(yaw), math.sin(yaw)])
    cl = np.array([math.sin(yaw), -math.cos(yaw)])
    rel = O[:, :2] - np.array([x, y])[None, :]
    u = rel @ ax
    v = np.abs(rel @ cl)
    hit = (np.abs(u) < 0.016) & (v > 0.032) & (v < 0.064) & (O[:, 2] > z - 0.012)
    return int(hit.sum())


def _grasp_plan(tool, cube, target, obst=None, fails=None):
    """Grasp pose for a tool handle: yaw parallel to the handle, finger volumes free of other objects,
    and the 180-degree option that keeps the later push feasible."""
    hax = tool["handle_axis"] if tool["handle_elong"] > 2.6 or tool["slate_frac"] > 0.5 else tool["axis"]
    a = math.atan2(hax[1], hax[0])
    gz = tool["handle_top"] - (0.017 if tool["slate_frac"] > 0.5 else 0.011)
    gz = max(gz, 0.012)
    O = np.array(obst, dtype=float) if obst else None
    hv = np.array([math.cos(a), math.sin(a)])
    base = list(tool["handle"])
    offs = (0.0, -0.008, 0.008, -0.016, 0.016)
    if tool.get("tall"):
        base = list(tool["tall"]["xy"])
        gz = tool["tall"]["z"]
        offs = (0.0, -0.004, 0.004)
    best_pos = None
    for off in offs:
        for dyaw in (0.0, 0.15, -0.15, 0.3, -0.3):
            x = base[0] + off * hv[0]
            y = base[1] + off * hv[1]
            hits = _finger_hits(x, y, a + dyaw, gz, O)
            pen = 0.0
            for fxy in (fails or []):
                if math.hypot(fxy[0] - x, fxy[1] - y) < 0.006:
                    pen += 3.0
            key = hits * 1.0 + pen + abs(off) * 20 + abs(dyaw) * 2
            if best_pos is None or key < best_pos[0]:
                best_pos = (key, x, y, a + dyaw, hits)
    _, gx, gy, ga, hits = best_pos
    best = None
    for k in (0, 1):
        psi = ga + k * math.pi
        rep = _yaw_rep(psi)
        if rep is None:
            continue
        model = _tool_model(tool, [gx, gy], psi)
        score = min(rep[1], 0.5)
        if cube is not None and target is not None:
            pl = _plan_push(cube, target, model, obst, gz + 0.004)
            score = score - pl["cost"]
        if best is None or score > best[0]:
            best = (score, rep[0])
    if best is None:
        return None
    return {"x": gx, "y": gy, "z": gz, "yaw": best[1], "finger_hits": hits, "lift": 0.0 if tool.get("tall") else 0.12}


def _tool_model(tool, gxy, gyaw):
    """Tool geometry in the gripper frame (s along tool axis from the grasp point, w lateral)."""
    ax = np.array(tool["axis"])
    lat = np.array([-ax[1], ax[0]])
    hc = np.array(tool["handle"])
    dg = np.array(gxy) - hc
    ds, dw = float(dg @ ax), float(dg @ lat)
    tool_ang = math.atan2(ax[1], ax[0])
    phi = _wrap(tool_ang - gyaw)
    return {"s_tip": float(tool["smax"] - ds), "l_tip": float(tool["tip_lat"] - dw),
            "lat_min": float(tool["tip_lat_min"] - dw), "lat_max": float(tool["tip_lat_max"] - dw),
            "shaft_w": float(tool.get("shaft_w", 0.0) - dw), "s_low": float(tool.get("s_low", 0.0) - ds),
            "end_w": float(tool["end_width"]), "phi": float(phi), "hook": _hook_model(tool, ds, dw)}


def _hook_model(tool, ds, dw):
    h = tool.get("hook")
    if not h:
        return None
    sw = tool.get("shaft_w", 0.0)
    inner = h["w_out"] - 0.012
    wp = 0.5 * (0.006 + inner)
    return {"s_in": float(tool["smax"] - 0.012 - ds), "s_arm": float(h["s_arm"] - ds),
            "w": float(sw + h["side"] * wp - dw), "tol": float(max(0.004, (inner - 0.006) / 2 - 0.02))}


def _grasp_from_frames(frames):
    """TCP pose where the gripper closed during the previous action."""
    prev = None
    for f in frames:
        w = float(np.sum(f.fingers))
        if prev is not None and prev > 0.075 and w <= 0.075:
            t = np.asarray(f.tcp, dtype=float)
            return [float(t[0]), float(t[1]), float(t[2]), float(t[5])]
        prev = w
    t = np.asarray(frames[-1].tcp, dtype=float)
    return [float(t[0]), float(t[1]), float(t[2]), float(t[5])]


def _mem_defaults(memory):
    m = {}
    for k in ("stage", "manner", "ref_tool", "target", "model", "grasp", "attempts", "log", "ramp_top", "video", "obstacles",
              "cube_last", "fails"):
        m[k] = memory.get(k) if isinstance(memory, dict) else None
    if m["attempts"] is None:
        m["attempts"] = 0
    if m["log"] is None:
        m["log"] = ""
    return m


def _logline(mem, s):
    mem["log"] = (mem["log"] + " | " + s)[-1500:]


def perceive_decide(obs, goal, memory, last):
    """Analyse the video once, perceive the scene, and pick the next action for the inferred manner."""
    mem = _mem_defaults(memory)
    cur = obs.current
    if mem["stage"] is None:
        va = _analyse_video(obs.frames)
        mem["manner"] = va["manner"]
        rt = va["ref_tool"]
        mem["ref_tool"] = None if rt is None else {k: rt[k] for k in ("slate_frac", "length", "end_width", "end_z")}
        if mem["ref_tool"] is not None:
            mem["ref_tool"]["carry"] = bool(va.get("carry"))
        inf = va["info"]
        mem["video"] = "manner=%s width=%s dcube=%s dtool=%s dball=%s n=%s" % (
            va["manner"], _fmt(inf.get("width")), _fmt(inf.get("dcube")), _fmt(inf.get("dtool")),
            _fmt(inf.get("dball")), inf.get("n_video"))
        mem["stage"] = "plan"
        if mem["manner"] == "unknown":
            mem["manner"] = "tool"
    scene = _scene(cur)
    if mem["target"] is None and scene["target"] is not None:
        mem["target"] = scene["target"]["xy"]
    if scene["ramp"] is not None:
        mem["ramp_top"] = scene["ramp"]["ztop_all"]
    target = _target_xy(scene, mem)
    cube = None
    if scene["cube"] is not None and scene["cube"]["n"] >= 25:
        cube = scene["cube"]["xy"]
    else:
        cw = _cube_only(cur, "wrist") if getattr(cur, "wrist_depth", None) is not None else None
        if cw is not None and cw["n"] >= 30:
            cube = cw["xy"]
        elif mem["cube_last"] is not None:
            cube = mem["cube_last"]
        elif scene["cube"] is not None:
            cube = scene["cube"]["xy"]
    if cube is not None:
        mem["cube_last"] = [float(cube[0]), float(cube[1])]
    cube_yaw = scene["cube"]["yaw"] if scene["cube"] else 0.0
    if cube is not None and target is not None:
        _logline(mem, "s=%s cube=(%.3f,%.3f) err=%.3f" % (mem["stage"], cube[0], cube[1],
                                                          math.hypot(cube[0] - target[0], cube[1] - target[1])))
    manner = mem["manner"]
    mem["attempts"] = int(mem["attempts"]) + 1
    if mem["attempts"] > 38 or cube is None or target is None:
        return {"memory": mem, "act": {"tool": "act_wait", "args": {"steps": 20}}}
    clear_z = max(0.15, (mem["ramp_top"] or 0.0) + 0.06)
    if manner == "pick_place":
        return {"memory": mem, "act": {"tool": "act_pick_place", "args": {
            "cube": cube, "cube_yaw": cube_yaw, "target": target, "clear_z": clear_z}}}
    if manner == "gripper_push":
        model = {"s_tip": 0.012, "l_tip": 0.0, "lat_min": -0.01, "lat_max": 0.01, "end_w": 0.02, "phi": 0.0,
                 "shaft_w": 0.0, "s_low": 0.0}
        return {"memory": mem, "act": {"tool": "act_push", "args": {
            "target": target, "model": model, "push_z": 0.018, "lift_z": 0.10, "close_first": True, "obstacles": []}}}
    if manner == "ball":
        if mem["stage"] in ("plan", "ball"):
            ball = scene["ball"]
            ramp = scene["ramp"]
            if ball is None or ramp is None:
                return {"memory": mem, "act": {"tool": "act_wait", "args": {"steps": 10}}}
            mem["stage"] = "ball"
            plan = _ball_plan(cube, target, ramp)
            _logline(mem, "ballplan rel=(%.3f,%.3f,%.3f) h=%.3f" % (plan["x"], plan["y"], plan["z"], plan["h"]))
            print("[policy] ball plan", plan, "ball", ball["xyz"], "cube", cube, "target", target, "ramp slope %.2f fall %s" % (ramp["slope"], ramp["fall"]))
            return {"memory": mem, "act": {"tool": "act_ball_roll", "args": {
                "ball": ball["xyz"], "release": [plan["x"], plan["y"], plan["z"]], "fall": ramp["fall"],
                "clear_z": max(clear_z, ramp["ztop_all"] + 0.08)}}}
        return {"memory": mem, "act": {"tool": "act_wait", "args": {"steps": 10}}}
    # ---- tool manner ----
    width = float(np.sum(cur.fingers))
    holding = 0.008 < width < 0.07
    if mem["stage"] == "grasping":
        if holding:
            g = _grasp_from_frames(obs.frames)
            mem["grasp"] = g
            tool = mem["model"]
            model = _tool_model(tool, g[:2], g[3])
            model["grasp_z"] = g[2]
            mem["model"] = {"tool": tool, "m": model}
            mem["stage"] = "push"
            _logline(mem, "grasped w=%.3f s=%.3f l=%.3f phi=%.2f" % (width, model["s_tip"], model["l_tip"], model["phi"]))
        else:
            mem["stage"] = "plan"
            gx = mem["model"].get("grasp_xy") if isinstance(mem["model"], dict) else None
            if gx is not None:
                mem["fails"] = (mem["fails"] or []) + [gx]
            _logline(mem, "grasp failed w=%.3f" % width)
            print("[policy] grasp failed", width, gx)
            return {"memory": mem, "act": {"tool": "act_release", "args": {"lift": 0.10}}}
    if mem["stage"] == "push":
        if not holding:
            mem["stage"] = "plan"
            _logline(mem, "tool lost w=%.3f" % width)
            print("[policy] tool lost", width)
            return {"memory": mem, "act": {"tool": "act_home", "args": {}}}
        m = mem["model"]["m"]
        upd = _parse_list(last, "model_upd")
        if upd is not None and len(upd) == 5 and isinstance(last, str) and last.startswith("act_push"):
            m["s_tip"], m["l_tip"], m["lat_min"], m["lat_max"], m["shaft_w"] = upd
        err = math.hypot(cube[0] - target[0], cube[1] - target[1])
        fine = mem["log"].count("at target")
        if err < DONE_TOL + 0.001 and fine < 2:
            _logline(mem, "at target, err=%.4f" % err)
            return {"memory": mem, "act": {"tool": "act_wait", "args": {"steps": 20}}}
        gz = m["grasp_z"]
        if (mem["ref_tool"] or {}).get("carry") and not mem["model"]["tool"].get("tall"):
            return {"memory": mem, "act": {"tool": "act_scoop_carry", "args": {
                "target": target, "model": {k: m.get(k) for k in ("s_tip", "l_tip", "lat_min", "lat_max", "end_w", "phi", "shaft_w", "s_low", "hook")},
                "grasp_z": gz, "lift_z": max(gz + 0.12, clear_z), "obstacles": mem["obstacles"] or []}}}
        return {"memory": mem, "act": {"tool": "act_push", "args": {
            "target": target, "model": {k: m.get(k) for k in ("s_tip", "l_tip", "lat_min", "lat_max", "end_w", "phi", "shaft_w", "s_low", "hook")},
            "push_z": gz + (0.0 if mem["model"]["tool"].get("tall") else 0.004),
            "lift_z": max(gz + 0.12, clear_z), "obstacles": mem["obstacles"] or [],
            "no_lift": bool(mem["model"]["tool"].get("tall")),
            "done_tol": 0.002 if fine >= 2 else DONE_TOL}}}
    # plan: choose and grasp the tool
    tool = _select_tool(scene, mem["ref_tool"])
    if tool is None:
        print("[policy] no matching tool visible; moving home to re-observe")
        return {"memory": mem, "act": {"tool": "act_home", "args": {}}}
    obst = _obstacles(scene, tool["comp"])
    mem["obstacles"] = obst
    gp = _grasp_plan(tool, cube, target, obst, mem["fails"])
    if gp is None:
        return {"memory": mem, "act": {"tool": "act_wait", "args": {"steps": 10}}}
    mem["model"] = {k: v for k, v in tool.items()}
    mem["model"]["grasp_xy"] = [gp["x"], gp["y"]]
    mem["stage"] = "grasping"
    _logline(mem, "grasp tool at (%.3f,%.3f,%.3f) yaw=%.2f L=%.3f" % (gp["x"], gp["y"], gp["z"], gp["yaw"], tool["length"]))
    print("[policy] grasp", gp, "tool L=%.3f endw=%.3f slate=%.2f" % (tool["length"], tool["end_width"], tool["slate_frac"]))
    return {"memory": mem, "act": {"tool": "act_grasp", "args": {
        "x": gp["x"], "y": gp["y"], "z": gp["z"], "yaw": gp["yaw"], "approach_z": max(gp["z"] + 0.10, clear_z),
        "lift": gp["lift"]}}}


def _parse_list(text, key):
    """Extract a JSON number list after "key": from a tool result string."""
    if not isinstance(text, str):
        return None
    i = text.find('"' + key + '": [')
    if i < 0:
        return None
    j = text.find("[", i)
    k = text.find("]", j)
    if j < 0 or k < 0:
        return None
    out = []
    for tok in text[j + 1:k].split(","):
        tok = tok.strip()
        if not tok:
            continue
        try:
            out.append(float(tok))
        except ValueError:
            return None
    return out


def _fmt(v):
    return "None" if v is None else ("%.3f" % v if isinstance(v, float) else str(v))


def _ball_plan(cube, target, ramp):
    """Release point on the ramp along the ball's fall line through the cube."""
    f = np.array(ramp["fall"])
    lat = np.array([-f[1], f[0]])
    c = np.array(cube)
    g = np.array(target)
    wc = float(c @ lat)
    wt = float(g @ lat)
    steer = max(-0.015, min(0.015, -0.27 * (wt - wc)))
    w_rel = wc + steer
    w_lo, w_hi = ramp["w_range"]
    w_rel = max(w_lo + 0.025, min(w_hi - 0.025, w_rel)) if w_hi - w_lo > 0.06 else 0.5 * (w_lo + w_hi)
    D = float(np.linalg.norm(g - c))
    h = max(0.03, min(0.075, D / 3.6))
    slope = ramp["slope"]
    h = min(h, ramp["top"] - 0.02)
    # along-fall coordinate where ramp surface height = h (surface decreases along f)
    s_lo, s_hi = ramp["s_range"]
    # z(s) along the line w = w_rel: evaluate at two s values
    p_lo = f * s_lo + lat * w_rel
    p_hi = f * s_hi + lat * w_rel
    z_lo = _ramp_z(ramp, p_lo)
    z_hi = _ramp_z(ramp, p_hi)
    if abs(z_lo - z_hi) < 1e-6:
        s_rel = 0.5 * (s_lo + s_hi)
    else:
        s_rel = s_lo + (h - z_lo) * (s_hi - s_lo) / (z_hi - z_lo)
    s_rel = max(s_lo + 0.02, min(s_hi - 0.02, s_rel))
    p = f * s_rel + lat * w_rel
    zs = _ramp_z(ramp, p)
    return {"x": float(p[0]), "y": float(p[1]), "z": float(zs + 0.026), "h": float(zs)}


# ---------------------------------------------------------------- act tools

def act_wait(robot, steps=10):
    """Hold the current pose for a few steps (used when perception is missing)."""
    st = _state(robot, 1.0 if _fingers(robot) > 0.075 else -1.0)
    _hold(robot, st, int(steps))
    return {"waited": int(steps), "fingers": _fingers(robot)}


def act_home(robot):
    """Open the gripper, lift, and return to the start pose (clear camera view)."""
    st = _state(robot, 1.0)
    _hold(robot, st, 10, 1.0)
    c = st["cmd"]
    _move(robot, st, [c[0], c[1], max(c[2], 0.25)], grip=1.0, vmax=0.01)
    _move(robot, st, [-0.06, 0.0, 0.40], yaw=_choose_yaw(st, robot, 0.0), grip=1.0, vmax=0.012)
    _hold(robot, st, 5, 1.0)
    return {"home": True, "steps": st["n"]}


def act_release(robot, lift=0.12):
    """Open the gripper, then lift straight up by `lift` metres."""
    st = _state(robot, 1.0)
    _hold(robot, st, 12, 1.0)
    c = st["cmd"]
    _move(robot, st, [c[0], c[1], min(0.35, c[2] + lift)], grip=1.0)
    return {"released": True, "tcp": list(np.asarray(robot.now().tcp, dtype=float))}


def act_grasp(robot, x, y, z, yaw, approach_z=0.15, lift=0.12):
    """Open, move above (x,y), rotate to yaw, descend to z, close, then lift by `lift` m (0 = keep the tool on
    the table, used for raised/tilted handles that pivot when lifted). Returns finger width."""
    st = _state(robot, 1.0)
    c = st["cmd"]
    yaw_u = _choose_yaw(st, robot, yaw)
    if c[2] < approach_z - 0.01:
        _move(robot, st, [c[0], c[1], approach_z], grip=1.0)
    _move(robot, st, [x, y, approach_z], yaw=yaw_u, grip=1.0, vmax=0.01)
    _move(robot, st, [x, y, z + 0.03], grip=1.0, vmax=0.006)
    _move(robot, st, [x, y, z], grip=1.0, vmax=0.003, settle_max=30)
    zm = float(np.asarray(robot.now().tcp, dtype=float)[2])
    if zm > z + 0.012:
        _move(robot, st, [x, y, z + 0.10], grip=1.0, vmax=0.008)
        print("[act_grasp] blocked at z=%.3f (target %.3f)" % (zm, z))
        return {"blocked": True, "z_reached": zm, "fingers_closed": _fingers(robot), "steps": st["n"]}
    _hold(robot, st, 18, -1.0)
    w_closed = _fingers(robot)
    if lift > 0:
        _move(robot, st, [x, y, z + lift], grip=-1.0, vmax=0.005)
    _hold(robot, st, 5)
    return {"fingers_closed": w_closed, "fingers_lifted": _fingers(robot), "steps": st["n"]}


def act_pick_place(robot, cube, cube_yaw, target, clear_z=0.15):
    """Pick the cube (top-down, yaw aligned to faces), carry it and place it on the target."""
    st = _state(robot, 1.0)
    yaw_u = st["cmd"][3]
    best = None
    for k in range(4):
        cand = _choose_yaw(st, robot, cube_yaw + k * math.pi / 2)
        if best is None or abs(cand - yaw_u) < abs(best - yaw_u):
            best = cand
    c = st["cmd"]
    _move(robot, st, [c[0], c[1], max(c[2], clear_z)], grip=1.0)
    _move(robot, st, [cube[0], cube[1], clear_z], yaw=best, grip=1.0, vmax=0.01)
    _move(robot, st, [cube[0], cube[1], 0.05], grip=1.0, vmax=0.006)
    _move(robot, st, [cube[0], cube[1], 0.02], grip=1.0, vmax=0.003)
    _hold(robot, st, 18, -1.0)
    w = _fingers(robot)
    _move(robot, st, [cube[0], cube[1], clear_z], grip=-1.0, vmax=0.006)
    _move(robot, st, [target[0], target[1], clear_z], grip=-1.0, vmax=0.008)
    _move(robot, st, [target[0], target[1], 0.04], grip=-1.0, vmax=0.004)
    _move(robot, st, [target[0], target[1], 0.026], grip=-1.0, vmax=0.002)
    _hold(robot, st, 15, 1.0)
    _move(robot, st, [target[0], target[1], 0.2], grip=1.0, vmax=0.006)
    _hold(robot, st, 20)
    return {"fingers_on_cube": w, "steps": st["n"]}


def act_ball_roll(robot, ball, release, fall, clear_z=0.2):
    """Grasp the ball, carry it above the ramp release point, open the gripper and retreat upward."""
    st = _state(robot, 1.0)
    yaw = math.atan2(fall[1], fall[0])
    yaw_u = _choose_yaw(st, robot, yaw)
    alt = _choose_yaw(st, robot, yaw + math.pi)
    if abs(alt - st["cmd"][3]) < abs(yaw_u - st["cmd"][3]):
        yaw_u = alt
    c = st["cmd"]
    bz = max(0.015, min(0.03, ball[2]))
    _move(robot, st, [c[0], c[1], max(c[2], 0.15)], grip=1.0)
    _move(robot, st, [ball[0], ball[1], 0.15], yaw=yaw_u, grip=1.0, vmax=0.01)
    _move(robot, st, [ball[0], ball[1], bz + 0.04], grip=1.0, vmax=0.006)
    _move(robot, st, [ball[0], ball[1], bz], grip=1.0, vmax=0.003)
    _hold(robot, st, 18, -1.0)
    w = _fingers(robot)
    _move(robot, st, [ball[0], ball[1], clear_z], grip=-1.0, vmax=0.006)
    # measure ball offset relative to TCP while held
    b = _ball(robot.now())
    tcp = np.asarray(robot.now().tcp, dtype=float)
    off = [0.0, 0.0]
    if b is not None and abs(b["xyz"][0] - tcp[0]) < 0.03 and abs(b["xyz"][1] - tcp[1]) < 0.03:
        off = [b["xyz"][0] - tcp[0], b["xyz"][1] - tcp[1]]
    rx, ry = release[0] - off[0], release[1] - off[1]
    _move(robot, st, [rx, ry, clear_z], grip=-1.0, vmax=0.008)
    _move(robot, st, [rx, ry, release[2] + 0.03], grip=-1.0, vmax=0.005)
    _move(robot, st, [rx, ry, release[2]], grip=-1.0, vmax=0.002, settle_max=30)
    _hold(robot, st, 8, -1.0)
    # open and retreat straight up quickly
    c = st["cmd"]
    for i in range(4):
        _send(robot, st, c[0], c[1], c[2], c[3], 1.0)
    for i in range(30):
        _send(robot, st, c[0], c[1], c[2] + 0.006 * (i + 1), c[3], 1.0)
    _hold(robot, st, 60, 1.0)
    cb = _cube_only(robot.now())
    print("[act_ball_roll] fingers_on_ball %.3f offset %s cube_after %s steps %d" % (w, off, cb["xy"] if cb else None, st["n"]))
    return {"fingers_on_ball": w, "ball_offset": off, "cube_after": cb["xy"] if cb else None, "steps": st["n"]}


def _cube_obs(robot, last_xy):
    f = robot.now()
    cb = _cube_only(f)
    if cb is not None and cb["n"] >= 25:
        return cb["xy"], cb["n"]
    cw = _cube_only(f, "wrist") if getattr(f, "wrist_depth", None) is not None else None
    if cw is not None and cw["n"] >= 30:
        return cw["xy"], -cw["n"]
    if cb is not None:
        return cb["xy"], cb["n"]
    return last_xy, 0


def _calibrate_tip(robot, st, model, pl, c, g, obst, push_z):
    """Measure the held tool's contact region with the front camera; update model in place."""
    _hold(robot, st, 3)
    f = robot.now()
    mt = np.asarray(f.tcp, dtype=float)
    th = float(mt[5]) + model["phi"]
    pred = mt[:2] + _rot(th, pl["contact"])
    meas = _measure_tip(f, pred.tolist(), pl["d"], mt[:2].tolist(), 0.04 if pl["mode"] == "side" else 0.07)
    if meas is None:
        return {"note": "cal none", "moved": False}
    diff = np.array(meas[:2]) - pred
    if float(np.linalg.norm(diff)) > 0.035:
        return {"note": "cal reject %.3f" % float(np.linalg.norm(diff)), "moved": False}
    loc = _rot(-th, diff)
    if pl["mode"] == "side":
        model["shaft_w"] = float(model["shaft_w"] + 0.9 * (diff @ _rot(th, (0.0, 1.0))))
    else:
        model["s_tip"] = float(model["s_tip"] + 0.6 * loc[0])
        model["l_tip"] = float(model["l_tip"] + 0.9 * loc[1])
        model["lat_min"] = float(model["lat_min"] + 0.9 * loc[1])
        model["lat_max"] = float(model["lat_max"] + 0.9 * loc[1])
    npl = _plan_push(c.tolist(), g.tolist(), model, obst, push_z)
    moved = float(np.linalg.norm(np.array(npl["start"]) - np.array(pl["start"]))) > 0.004 or npl["mode"] != pl["mode"] \
        or abs(_wrap(npl["theta"] - pl["theta"])) > 1e-3
    return {"note": "cal %s ds=%.3f dl=%.3f" % (pl["mode"], loc[0], loc[1]), "moved": moved, "plan": npl}


def act_push(robot, target, model, push_z, lift_z, close_first=False, obstacles=None, max_legs=6, no_lift=False,
             done_tol=0.005):
    """Closed-loop push of the cube to `target` with the held tool (or the closed gripper).

    model: tool geometry in the gripper frame (s_tip/l_tip front point, shaft_w, phi = tool-axis minus TCP yaw).
    Each leg: plan a tool pose (tip or side contact) avoiding obstacles, place it behind the cube,
    calibrate the contact with the camera, then drive the contact toward a point just inside the cube's rear face."""
    st = _state(robot, -1.0)
    g = np.array(target, dtype=float)
    obst = obstacles or []
    if close_first:
        _hold(robot, st, 12, -1.0)
    c_xy, _ = _cube_obs(robot, None)
    report = []
    low_hover = push_z + 0.055
    banned = []
    for leg in range(max_legs):
        if st["n"] > 1250:
            break
        if not close_first and _fingers(robot) < 0.008:
            report.append("tool lost")
            break
        c_xy, nobs = _cube_obs(robot, c_xy)
        if c_xy is None:
            break
        c = np.array(c_xy)
        dist = float(np.linalg.norm(g - c))
        if dist < done_tol:
            report.append("done %.4f" % dist)
            break
        sw = None
        if no_lift:
            mt0 = np.asarray(robot.now().tcp, dtype=float)
            sw = (mt0[:2].tolist(), float(mt0[5]) + model["phi"])
        pl = _plan_push(c.tolist(), g.tolist(), model, obst, push_z, banned, sw)
        psi = _choose_yaw(st, robot, pl["psi"])
        start = np.array(pl["start"])
        c_leg0 = c.copy()
        report.append("leg%d %s th=%.2f d=(%.2f,%.2f) dist=%.3f cost=%.2f" % (leg, pl["mode"], pl["theta"], pl["d"][0], pl["d"][1], dist, pl["cost"]))
        cur = st["cmd"]
        near = float(np.linalg.norm(np.array(cur[:2]) - start)) < 0.12 and abs(_wrap(psi - cur[3])) < 0.3
        if no_lift:
            # tool stays on the table: rotate in place, then slide to the start pose
            _move(robot, st, [cur[0], cur[1], cur[2]], yaw=psi, vmax=0.003, wmax=0.006)
            _move(robot, st, [start[0], start[1], cur[2]], vmax=0.003)
        else:
            hover = low_hover if (near and leg > 0) else lift_z
            if cur[2] < hover - 0.01:
                _move(robot, st, [cur[0], cur[1], hover], vmax=0.01)
            _move(robot, st, [start[0], start[1], hover], yaw=psi, vmax=0.011, wmax=0.04)
            _move(robot, st, [start[0], start[1], push_z + 0.035], vmax=0.01)
            _move(robot, st, [start[0], start[1], push_z], vmax=0.003, settle_max=15)
        if model["s_tip"] > 0.05 and pl["mode"] != "pull":
            cal = _calibrate_tip(robot, st, model, pl, c, g, obst, push_z)
            report.append(cal["note"])
            if cal["moved"]:
                pl = cal["plan"]
                psi = _choose_yaw(st, robot, pl["psi"])
                st2 = np.array(pl["start"])
                _move(robot, st, [st["cmd"][0], st["cmd"][1], push_z + 0.012], vmax=0.003)
                _move(robot, st, [st2[0], st2[1], push_z + 0.012], yaw=psi, vmax=0.004, wmax=0.03)
                _move(robot, st, [st2[0], st2[1], push_z], vmax=0.003, settle_max=10)
        d = np.array(pl["d"])
        pen = 0.006
        stall = 0
        last_c = c.copy()
        result = "budget"
        best_dist = dist
        best_it = 0
        prev_c = c.copy()
        for it in range(500):
            if st["n"] > 1400:
                break
            if it % 2 == 0:
                cx, nobs = _cube_obs(robot, c.tolist())
                c = np.array(cx)
                if not close_first and _fingers(robot) < 0.008:
                    result = "tool lost"
                    break
            e = g - c
            dist = float(np.linalg.norm(e))
            if dist < done_tol:
                result = "reached %.4f" % dist
                break
            if dist < best_dist - 0.002:
                best_dist, best_it = dist, it
            elif it - best_it > 70:
                result = "no progress %.3f" % dist
                break
            dcur = e / max(dist, 1e-9)
            mt = np.asarray(robot.now().tcp, dtype=float)
            tcp = mt[:2]
            off = _rot(float(mt[5]) + model["phi"], pl["contact"])
            contact = tcp + off
            rel = c - contact
            along = float(rel @ dcur)
            lat = float(rel @ np.array([-dcur[1], dcur[0]]))
            ang_err = math.acos(max(-1.0, min(1.0, float(dcur @ d))))
            in_contact = along < CUBE_HALF + 0.008
            ang_tol = 0.5 if pl["mode"] == "pull" else 0.35
            if dist > 0.02 and (ang_err > ang_tol or (in_contact and abs(lat) > pl["lat_tol"]) or along < CUBE_HALF - 0.04
                                or abs(lat) > pl["lat_tol"] + 0.03):
                result = "replan lat=%.3f ang=%.2f along=%.3f" % (lat, ang_err, along)
                break
            if (g - c) @ d < -0.004 and dist > 0.012:
                result = "overshoot"
                break
            if dist < 0.010 and it % 6 == 0 and it > 0:
                if float(np.linalg.norm(c - prev_c)) < 0.0008:
                    result = "close %.4f" % dist
                    break
            if it % 6 == 0:
                prev_c = c.copy()
            if it % 10 == 0:
                moved = float(np.linalg.norm(c - last_c))
                if moved < 0.001 and along < CUBE_HALF + 0.004:
                    stall += 1
                    if stall >= 2:
                        pen = min(0.035, pen + 0.004)
                else:
                    stall = 0
                last_c = c.copy()
            if pl["mode"] == "side":
                # keep the cube where it is along the shaft; only push along dcur
                goal_contact = contact + dcur * (along - (CUBE_HALF - pen))
            else:
                goal_contact = c - dcur * (CUBE_HALF - pen)
            final_contact = g - dcur * (CUBE_HALF - pen)
            if (goal_contact - final_contact) @ dcur > 0:
                goal_contact = goal_contact - dcur * float((goal_contact - final_contact) @ dcur)
            delta = goal_contact - contact
            v = min(0.004, max(0.0008, 0.15 * dist))
            nd = float(np.linalg.norm(delta))
            if nd > v:
                delta = delta * (v / nd)
            nt = tcp + delta
            _send(robot, st, nt[0], nt[1], push_z, psi, st["grip"])
        report.append(result + " n=%d" % st["n"])
        if float(np.linalg.norm(c - c_leg0)) < 0.006:
            banned.append(pl["mode"])
        if result.startswith("reached") or result.startswith("close"):
            _hold(robot, st, 20)
            c_xy, _ = _cube_obs(robot, c.tolist())
            if float(np.linalg.norm(g - np.array(c_xy))) < max(done_tol + 0.002, 0.011):
                break
        # retract along -d a little, then hover just above the cube height
        cur = st["cmd"]
        back = np.array(cur[:2]) - d * 0.025
        _move(robot, st, [back[0], back[1], push_z + (0.0 if no_lift else 0.004)], vmax=0.004)
        if not no_lift:
            _move(robot, st, [back[0], back[1], low_hover], vmax=0.008)
        c_xy = c.tolist()
    cf, _ = _cube_obs(robot, c_xy)
    print("[act_push]", report, "steps", st["n"])
    return {"model_upd": [model["s_tip"], model["l_tip"], model["lat_min"], model["lat_max"], model["shaft_w"]],
            "cube": cf, "err": float(np.linalg.norm(g - np.array(cf))) if cf else None,
            "fingers": _fingers(robot), "steps": st["n"], "legs": report[-12:]}


# ---------------------------------------------------------------- scoop & carry (paddle-like tools)

def _cube_lifted(frame):
    """Cube top-face centre (xy) and heights from red pixels at any height (front camera)."""
    pw, valid = _world_points(frame)
    a = np.asarray(frame.front_rgb, dtype=float)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    red = (r > 70) & (g < 0.3 * r) & (b < 0.3 * r) & valid & (pw[..., 2] > 0.003) & (pw[..., 2] < 0.4)
    if red.sum() < 15:
        return None
    p = pw[red]
    zt = float(np.percentile(p[:, 2], 95))
    top = p[:, 2] > zt - 0.012
    q = p[top]
    return {"xy": [float(q[:, 0].mean()), float(q[:, 1].mean())], "ztop": zt, "n": int(red.sum())}


def _sendp(robot, st, x, y, z, pitch, yaw, grip):
    if st["n"] >= STEP_CAP:
        return False
    robot.step(float(x), float(y), float(z), math.pi, float(pitch), float(yaw), float(grip))
    st["n"] += 1
    st["cmd"] = [float(x), float(y), float(z), float(yaw)]
    st["pitch"] = float(pitch)
    return True


def _movep(robot, st, xyz, pitch, yaw=None, vmax=0.006, pmax=0.01, wmax=0.03, settle=6):
    """Like _move but also interpolates the pitch."""
    if yaw is None:
        yaw = st["cmd"][3]
    p0 = st.get("pitch", 0.0)
    while True:
        c = st["cmd"]
        dp = np.array([xyz[0] - c[0], xyz[1] - c[1], xyz[2] - c[2]])
        dpi = pitch - st.get("pitch", 0.0)
        dy = yaw - c[3]
        dist = float(np.linalg.norm(dp))
        if dist < 1e-6 and abs(dpi) < 1e-6 and abs(dy) < 1e-6:
            break
        f = 1.0
        if dist > vmax:
            f = min(f, vmax / dist)
        if abs(dpi) > pmax:
            f = min(f, pmax / abs(dpi))
        if abs(dy) > wmax:
            f = min(f, wmax / abs(dy))
        if not _sendp(robot, st, c[0] + f * dp[0], c[1] + f * dp[1], c[2] + f * dp[2],
                      st.get("pitch", 0.0) + f * dpi, c[3] + f * dy, -1.0):
            return False
    for _ in range(settle):
        if not _sendp(robot, st, xyz[0], xyz[1], xyz[2], pitch, yaw, -1.0):
            return False
    return True


def act_scoop_carry(robot, target, model, grasp_z, lift_z, obstacles=None, attempts=2):
    """Paddle manner seen in the video: slide the paddle under the cube (front edge tilted down), lift the cube on
    the paddle, carry it over the target, and tilt the paddle so the cube slides off onto the target."""
    st = _state(robot, -1.0)
    st["pitch"] = 0.0
    g = np.array(target, dtype=float)
    sgn = 1.0 if abs(_wrap(model["phi"])) < math.pi / 2 else -1.0   # pitch sign that lowers the paddle front
    s_tip = model["s_tip"]
    report = []
    on = False
    for k in range(attempts):
        f0 = robot.now()
        cb = _cube_lifted(f0) or _cube_only(f0)
        if cb is None:
            report.append("no cube")
            break
        c = np.array(cb["xy"])
        cy = float((_scene(f0)["cube"] or {"yaw": 0.0})["yaw"])
        # approach direction: a cube face normal, chosen for reach / joint-7 / obstacle cost
        best = None
        O = np.array(obstacles, dtype=float) if obstacles else None
        for j in range(4):
            u_ang = cy + j * math.pi / 2
            u = np.array([math.cos(u_ang), math.sin(u_ang)])
            front0 = c - u * (CUBE_HALF + 0.035)
            tcp0 = front0 - u * s_tip
            tcp1 = c + u * 0.015 - u * s_tip
            psi = u_ang - model["phi"]
            rep = _yaw_rep(psi)
            cost = 10.0 if rep is None else max(0.0, 0.4 - rep[1]) * 2.0
            for t in (tcp0, tcp1):
                r = _reach(t)
                cost += 5.0 if (r > REACH_MAX or r < 0.27) else 0.0
            if O is not None and len(O):
                keep = np.linalg.norm(O[:, :2] - c[None, :], axis=1) > 0.04
                cost += _collision_cost(tcp0, u_ang, model, O[keep], grasp_z)
            cost += 0.2 * abs(_wrap(psi - st["cmd"][3]))
            if best is None or cost < best[0]:
                best = (cost, u_ang, u, tcp0, rep[0] if rep else psi)
        _, u_ang, u, tcp0, psi = best
        psi = _choose_yaw(st, robot, psi)
        p1 = sgn * 0.13
        z1 = grasp_z + s_tip * math.sin(0.13) + 0.002
        report.append("try%d u=%.2f cost=%.2f" % (k, u_ang, best[0]))
        cur = st["cmd"]
        _movep(robot, st, [cur[0], cur[1], lift_z], 0.0, vmax=0.01)
        _movep(robot, st, [tcp0[0], tcp0[1], lift_z], 0.0, yaw=psi, vmax=0.01)
        _movep(robot, st, [tcp0[0], tcp0[1], z1 + 0.03], p1, vmax=0.008)
        _movep(robot, st, [tcp0[0], tcp0[1], z1], p1, vmax=0.003)
        # slide forward: front edge from 3.5 cm before the face to ~1.5 cm past the cube centre
        tcp_a = tcp0 + u * (0.035 + CUBE_HALF + 0.035)
        _movep(robot, st, [tcp_a[0], tcp_a[1], z1], p1, vmax=0.004)
        p2 = sgn * 0.19
        tcp_b = tcp_a + u * 0.03
        _movep(robot, st, [tcp_b[0], tcp_b[1], z1 - 0.001], p2, vmax=0.002, pmax=0.004)
        # level the paddle while raising slightly
        _movep(robot, st, [tcp_b[0], tcp_b[1], z1 + 0.025], sgn * 0.06, vmax=0.002, pmax=0.006, settle=10)
        cl = _cube_lifted(robot.now())
        zt = cl["ztop"] if cl else 0.0
        report.append("after scoop ztop=%.3f" % zt)
        if zt > 0.06:
            on = True
            break
        # back off and retry from the new cube position
        back = np.array(st["cmd"][:2]) - u * 0.08
        _movep(robot, st, [back[0], back[1], st["cmd"][2]], 0.0, vmax=0.004)
    if not on:
        print("[act_scoop_carry]", report, "steps", st["n"])
        return {"carried": False, "legs": report, "steps": st["n"]}
    # carry: lift, then move so that the predicted landing point (cube + 4.2 cm along heading) is the target
    cur = st["cmd"]
    pc = sgn * 0.06
    _movep(robot, st, [cur[0], cur[1], cur[2] + 0.10], pc, vmax=0.003, settle=8)
    for it in range(3):
        cl = _cube_lifted(robot.now())
        if cl is None:
            break
        land = np.array(cl["xy"]) + u * 0.042
        delta = g - land
        if float(np.linalg.norm(delta)) < 0.004:
            break
        cur = st["cmd"]
        _movep(robot, st, [cur[0] + delta[0], cur[1] + delta[1], cur[2]], pc, vmax=0.004, settle=10)
    cl = _cube_lifted(robot.now())
    if cl is not None:
        drop = cl["ztop"] - 0.04 - 0.07
        cur = st["cmd"]
        _movep(robot, st, [cur[0], cur[1], cur[2] - max(0.0, drop)], pc, vmax=0.003, settle=8)
    cur = st["cmd"]
    _movep(robot, st, [cur[0], cur[1], cur[2]], sgn * 0.36, vmax=0.003, pmax=0.01, settle=30)
    cb = _cube_only(robot.now())
    print("[act_scoop_carry]", report, "landed", cb["xy"] if cb else None, "steps", st["n"])
    return {"carried": True, "legs": report, "cube": cb["xy"] if cb else None, "steps": st["n"]}

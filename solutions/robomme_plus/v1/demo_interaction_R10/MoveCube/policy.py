"""MoveCube policy: replicate the tool/manner shown in the reset video, then move the cube onto the target."""

SUCCESS_TOL = 0.007
MAX_PUSHES = 6
TOOL_KINDS = ("hook", "ballstick", "spatula", "club")
RAMP_HEIGHT_PER_M = 0.27


def _mem(memory):
    keys = ("phase", "manner", "video", "tool", "cube", "target", "yaw_cmd", "pushes", "notes", "grasp_tries")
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
    if out["grasp_tries"] is None:
        out["grasp_tries"] = 0
    return out


def _model_points(tool, g):
    P = [tool["handle_pts"], tool["shaft_pts"], tool["end_pts"]]
    P = [np.asarray(p, dtype=float).reshape(-1, 3) for p in P if len(p)]
    A = np.concatenate(P, 0)
    if len(A) > 80:
        A = A[:: int(len(A) / 80) + 1]
    return [[float(q[0] - g[0]), float(q[1] - g[1])] for q in A]


def _obstacles(S, tool, zmin=0.010, own=("handle_pts", "shaft_pts", "end_pts")):
    W = S["W"]
    M = S["M"]
    z = np.nan_to_num(W[..., 2], nan=-1)
    P = W[M["above"] & (z > zmin)]
    if len(P) == 0:
        return np.zeros((0, 3))
    keep = np.ones(len(P), bool)
    if S["cube"] is not None:
        keep &= np.sqrt((P[:, 0] - S["cube"][0]) ** 2 + (P[:, 1] - S["cube"][1]) ** 2) > 0.045
    own = [np.asarray(tool[k], dtype=float).reshape(-1, 3) for k in own if len(tool[k])]
    if own:
        O = np.concatenate(own, 0)
        if len(O) > 300:
            O = O[:: int(len(O) / 300) + 1]
        Q = P[keep]
        idx = np.nonzero(keep)[0]
        for i0 in range(0, len(Q), 500):
            blk = Q[i0:i0 + 500]
            d = np.sqrt(((blk[:, None, :2] - O[None, :, :2]) ** 2).sum(-1)).min(1)
            keep[idx[i0:i0 + 500][d < (0.03 if len(own) > 1 else 0.006)]] = False
    P = P[keep]
    if len(P) > 1500:
        P = P[:: int(len(P) / 1500) + 1]
    return P


def _vias(cube, target):
    out = []
    d = [target[0] - cube[0], target[1] - cube[1]]
    D = math.hypot(d[0], d[1]) + 1e-9
    for rr in (0.08, 0.14):
        for k in range(12):
            a = 2 * math.pi * k / 12
            w = [cube[0] + rr * math.cos(a), cube[1] + rr * math.sin(a)]
            # only vias that do not move the cube much further from the target
            if math.hypot(w[0] - target[0], w[1] - target[1]) < D + 0.06:
                out.append(w)
    return out


def _plan_tool(S, manner, cube, target, tries=0):
    """Choose tool instance, grasp yaw, contact and angle offset (optionally via one intermediate cube position)
    with the lowest planning cost."""
    cands = [t for t in S["tools"] if t["kind"] == manner]
    best = None
    for tool in cands:
        obst = _obstacles(S, tool)
        # finger clearance: everything except the handle itself (the tool's own shaft / rim can block a finger,
        # R008: spatula rim under a finger -> TCP stalled at 0.035, grasp missed twice)
        fob = _obstacles(S, tool, 0.006, ("handle_pts",))
        phia = math.atan2(tool["axis"][1], tool["axis"][0])
        # grasp candidates along the handle / small yaw offsets that keep the open fingers clear of obstacles
        gcs = []
        for ds in (0.0, 0.012, -0.012, 0.02, -0.02):
            for dy in (0.0, 0.2, -0.2, 0.35, -0.35):
                m0 = _tool_model(tool, ds)
                clr = _finger_clearance(fob, m0["grasp"], phia + dy)
                pen = 0.0 if clr < m0["grasp"][2] - 0.008 else 3.0 + 50.0 * clr
                # short tools (spatula): the paddle rim sits right behind the handle; prefer the handle's free end
                pref = 2.0 * abs(ds) if tool["kind"] != "spatula" else 2.0 * abs(ds + 0.02)
                gcs.append((pen + pref + 0.3 * abs(dy), ds, dy, clr))
        gcs.sort(key=lambda q: q[0])
        gsel = gcs[min(int(tries), len(gcs) - 1)]
        m = _tool_model(tool, gsel[1])
        m["grasp_clear"] = gsel[3]
        pts = _model_points(tool, m["grasp"])
        m["poly"] = pts[:: max(1, int(len(pts) / 16))]
        # open/closed finger footprint around the TCP (perpendicular to the handle axis)
        fa = phia + gsel[2]
        for q in (0.03, 0.05, -0.03, -0.05):
            pts = pts + [[-math.sin(fa) * q, math.cos(fa) * q]]
        m["drag"] = tool["kind"] == "club"
        home = [-0.06, 0.0]
        pen_kind = 0 if tool["kind"] == manner else 5.0
        for base in (phia + gsel[2], phia + gsel[2] + math.pi):
            for psi in _yaw_options(_wrap(base)):
                j7g = _j7_pred(J7_HOME, home, 0.0, m["grasp"], psi)
                if abs(j7g) > J7_LIM or math.hypot(m["grasp"][0] - BASE_XY[0], m["grasp"][1] - BASE_XY[1]) < 0.29:
                    continue
                r = _choose_push(m, cube, target, psi, pts, obst, None, j7g, m["grasp"])
                if r is None:
                    continue
                cost = r[0] + 0.1 * abs(psi) + pen_kind + gsel[0]
                # keep wrist joint 7 centred: dragged tools (club) are rotated in place before the strike
                cost += (0.5 * abs(j7g)) if m.get("drag") else 0.2 * max(0.0, abs(j7g) - 1.5)
                m["mpts"] = pts
                m["obst"] = [[round(float(q[0]), 4), round(float(q[1]), 4), round(float(q[2]), 4)]
                             for q in obst[:: max(1, int(len(obst) / 400))]]
                cand = (cost, m, psi, r[1], r[2], r[4], r[5], [])
                if best is None or cost < best[0]:
                    best = cand
                if r[0] > 2.0:
                    for w in _vias(cube, target):
                        r1 = _choose_push(m, cube, w, psi, pts, obst, None, j7g, m["grasp"])
                        if r1 is None or r1[0] > 2.0:
                            continue
                        # chain the wrist state: joint 7 after the first stroke
                        p1 = r1[3]["p1"]
                        j71 = _j7_pred(j7g, m["grasp"], psi, p1, r1[2])
                        r2 = _choose_push(m, w, target, psi, pts, obst, None, j71 + (r1[2] - psi), p1)
                        if r2 is None:
                            continue
                        c2 = r1[0] + r2[0] + 0.6 + 0.1 * abs(psi) + pen_kind + gsel[0]
                        if c2 < best[0]:
                            best = (c2, m, psi, r1[1], r1[2], r1[4], r1[5], [w])
    return best


def _push_path(tool, cube, target, yaw_cmd, lifted, j7_now, p_now, z_now=None):
    m = tool["model"]
    ct = m["contacts"][tool["contact"]] if "contacts" in m else None
    G = _push_geometry(m, cube, target, tool["delta"], contact=ct)
    pk = _pick_yaw(tool["psi_g"] + G["rot"], j7_now, p_now, yaw_cmd, G["p0"], G["p1"])
    psi = pk[1]
    gz = m["grasp"][2]
    zp = gz + m["push_dz"]
    p0, p1, dh = G["p0"], G["p1"], G["dir"]
    back = 0.015
    ld = tool.get("last_dir")
    if lifted and ld is not None and z_now is not None and abs(z_now - zp) < 0.01 and abs(psi - yaw_cmd) < 0.12:
        cosang = ld[0] * dh[0] + ld[1] * dh[1]
        # small correction in nearly the same direction: the tool is still just behind the cube -> slide over
        # at push height to the new start instead of lifting and re-approaching (saves ~70 steps)
        if cosang > 0.94 and math.hypot(p0[0] - p_now[0], p0[1] - p_now[1]) < 0.03:
            path = [[p0[0], p0[1], zp, psi, 0.003, 8], [p1[0], p1[1], zp, psi, 0.0025, 8],
                    [p1[0] - back * dh[0], p1[1] - back * dh[1], zp, psi, 0.003]]
            return path, psi, G
    if m.get("drag"):
        # tall club: never lifted (it slips out when carried, R005); drag it on the table, choosing a transit
        # order that does not sweep the tool through the cube
        path = _drag_transit(m, tool["psi_g"], cube, p_now, yaw_cmd, p0, psi, zp, G["dir"])
        path += [[p0[0], p0[1], zp, psi, 0.004, 10], [p1[0], p1[1], zp, psi, 0.0025, 8],
                 [p1[0] - back * dh[0], p1[1] - back * dh[1], zp, psi, 0.003]]
        return path, psi, G
    short = abs(psi - yaw_cmd) < 0.4 and math.hypot(p0[0] - p_now[0], p0[1] - p_now[1]) < 0.12
    zt = gz + (0.065 if (lifted and short) else 0.20)
    path = []
    for q in _route(p_now, p0):
        path.append([q[0], q[1], zt, psi, 0.012])
    path += [[p0[0], p0[1], zt, psi, 0.012, 25], [p0[0], p0[1], zp + 0.02, psi, 0.008, 10],
             [p0[0], p0[1], zp, psi, 0.003, 10],
             [p1[0], p1[1], zp, psi, 0.0025, 8],
             [p1[0] - back * dh[0], p1[1] - back * dh[1], zp, psi, 0.003]]
    return path, psi, G


def _club_strike(tool, C, T, yaw_cmd, j7, p_now, z_now):
    """Expert-like club use (demo ep4 video + execution): turn the grasped club slowly (dragging it, never lifting)
    until its tip lies just behind the cube on the cube->target line with the shaft roughly along that line, then
    strike along the line. Strike travel = contact gap + D/2 (both demo strikes: cube travel ~2x tool travel after
    contact). Rotation in place about the grip is preferred (as in the demo execution); otherwise a very slow
    drag to the cue pose (the club slipped out when dragged faster, R010). None if no feasible pose."""
    m = tool["model"]
    k = m["k"]
    L = math.hypot(k[0], k[1])
    d = [T[0] - C[0], T[1] - C[1]]
    D = math.hypot(d[0], d[1])
    if D < 0.02:
        return None
    dh = [d[0] / D, d[1] / D]
    off = CUBE_HALF + m["r"]
    g = p_now
    cands = []
    # (a) rotation in place: tip P(b) = C - b*dh on the circle |P - g| = L
    wx, wy = C[0] - g[0], C[1] - g[1]
    bq = -2 * (wx * dh[0] + wy * dh[1])
    cq = wx * wx + wy * wy - L * L
    disc = bq * bq - 4 * cq
    if disc >= 0:
        for b in ((-bq - math.sqrt(disc)) / 2, (-bq + math.sqrt(disc)) / 2):
            if off + 0.006 <= b <= off + 0.08:
                P = [C[0] - b * dh[0], C[1] - b * dh[1]]
                ang = math.atan2(P[1] - g[1], P[0] - g[0])
                dev = abs(_wrap(math.atan2(dh[1], dh[0]) - ang))
                if dev <= 0.5:
                    cands.append((dev, g, _wrap(ang - math.atan2(k[1], k[0])), b))
    # (b) cue pose with a short slow drag
    for dl in (0.0, 0.15, -0.15, 0.3, -0.3):
        G = _push_geometry(m, C, T, dl, back=0.012, contact={"mode": "end", "k": k, "r": m["r"]})
        mv = math.hypot(G["p0"][0] - g[0], G["p0"][1] - g[1])
        cands.append((abs(dl) + 0.4 + 3.0 * mv, G["p0"], G["rot"], off + 0.012))
    cands.sort(key=lambda q: q[0])
    for cost, p0, rot, b in cands:
        pk = _pick_yaw(tool["psi_g"] + rot, j7, g, yaw_cmd, p0)
        if pk[3] > 0:
            continue
        psi = pk[1]
        n = 12
        poses = [(g[0] + (p0[0] - g[0]) * i / n, g[1] + (p0[1] - g[1]) * i / n, yaw_cmd + (psi - yaw_cmd) * i / n)
                 for i in range(n)]
        if _sweep_hits(m, tool["psi_g"], C, poses):
            continue
        travel = (b - off) + D / 2.0
        e = [p0[0] + travel * dh[0], p0[1] + travel * dh[1]]
        if not (_reach_ok(e, z_now) and _reach_ok(p0, z_now)):
            continue
        path = [[p0[0], p0[1], z_now, psi, 0.0015, 10, 0.005], [e[0], e[1], z_now, psi, 0.035, 6]]
        return path, psi
    return None


def _sweep_hits(m, psi_g, cube, poses):
    """True if the tool polyline comes within 3.5 cm of the cube centre at any sampled (xy, yaw) pose."""
    pts = m.get("poly") or []
    if not pts or cube is None:
        return False
    for (x, y, yw) in poses:
        for q in pts:
            r = _rot(q, yw - psi_g)
            if math.hypot(x + r[0] - cube[0], y + r[1] - cube[1]) < 0.035:
                return True
    return False


def _drag_transit(m, psi_g, cube, p_now, yaw_now, p0, psi, z, dh):
    """Waypoints moving a dragged tool from (p_now, yaw_now) to (p0, psi) without sweeping through the cube."""
    def samples(a, ya, b, yb, n=12):
        return [(a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n, ya + (yb - ya) * i / n)
                for i in range(n + 1)]
    plans = []
    plans.append([[p_now[0], p_now[1], yaw_now], [p0[0], p0[1], psi]])
    plans.append([[p_now[0], p_now[1], yaw_now], [p_now[0], p_now[1], psi], [p0[0], p0[1], psi]])
    plans.append([[p_now[0], p_now[1], yaw_now], [p0[0], p0[1], yaw_now], [p0[0], p0[1], psi]])
    for back in (0.05, 0.1):
        rb = [p_now[0] - back * dh[0], p_now[1] - back * dh[1]]
        plans.append([[p_now[0], p_now[1], yaw_now], [rb[0], rb[1], yaw_now], [rb[0], rb[1], psi], [p0[0], p0[1], psi]])
    for pl in plans:
        poses = []
        for a, b in zip(pl[:-1], pl[1:]):
            poses += samples(a[:2], a[2], b[:2], b[2])
        if not _sweep_hits(m, psi_g, cube, poses):
            return [[q[0], q[1], z, q[2], 0.006] for q in pl[1:]]
    pl = plans[-1]
    return [[q[0], q[1], z, q[2], 0.006] for q in pl[1:]]


def _replan_stroke(tool, C, T, yaw_cmd, j7, p_now, stalled=False):
    """For later strokes: re-choose contact/offset (same grasp) if the stored one became infeasible or the last
    stroke did not move the cube."""
    m = tool["model"]
    ct = m["contacts"][tool["contact"]] if "contacts" in m else None
    mpts = m.get("mpts")
    obst = np.array(m["obst"], dtype=float).reshape(-1, 3) if m.get("obst") else None
    if obst is not None and len(obst) and C is not None:
        obst = obst[np.sqrt((obst[:, 0] - C[0]) ** 2 + (obst[:, 1] - C[1]) ** 2) > 0.045]
    if stalled:
        tool["bad"] = (tool.get("bad") or []) + [[tool["contact"], tool["delta"]]]
        r = _choose_push(m, C, T, tool["psi_g"], mpts, obst, None, j7 + (yaw_cmd - tool["psi_g"]), p_now,
                         tool["bad"])
        if r is not None and r[0] < 10.0:
            tool["delta"] = r[1]
            tool["contact"] = r[5]
            return True
        return False
    G = _push_geometry(m, C, T, tool["delta"], contact=ct)
    pk = _pick_yaw(tool["psi_g"] + G["rot"], j7, p_now, yaw_cmd, G["p0"], G["p1"])
    gz = m["grasp"][2]
    ok = all(_reach_ok(q) and _reach_ok(q, gz) and _reach_ok(q, gz + 0.2) for q in (G["p0"], G["p1"]))
    ok = ok and pk[3] <= 0.0
    if ok and mpts is not None and obst is not None:
        ncol = sum(_collisions(_tool_poly(m, mpts, G["rot"], q), obst) for q in (G["p0"], G["p1"]))
        ok = ncol < 4
    if ok:
        return False
    r = _choose_push(m, C, T, tool["psi_g"], mpts, obst, None, j7 + (yaw_cmd - tool["psi_g"]), p_now)
    if r is not None and r[0] < 10.0:
        tool["delta"] = r[1]
        tool["contact"] = r[5]
        return True
    return False


def _wait(mem, steps, grip):
    return {"memory": mem, "act": {"tool": "act_wait", "args": {"steps": steps, "gripper": grip,
                                                               "yaw_ref": mem["yaw_cmd"]}}}


def _start(mem, obs, cur):
    if mem["manner"] is None:
        manner, info = _classify_video(obs.frames)
        mem["manner"] = manner
        mem["video"] = info
    manner = mem["manner"]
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
        # fingers must close across the downhill direction so the released ball rolls out between them
        down = math.atan2(-r["up"][1], -r["up"][0])
        pk = _pick_yaw(down, J7_HOME, [-0.06, 0.0], 0.0, b["c"][:2])
        pk2 = _pick_yaw(down + math.pi, J7_HOME, [-0.06, 0.0], 0.0, b["c"][:2])
        yaw = pk[1] if pk[0] <= pk2[0] else pk2[1]
        mem["phase"] = "ball_grasped"
        mem["yaw_cmd"] = yaw
        return {"memory": mem, "act": {"tool": "act_grasp", "args": {
            "x": b["c"][0], "y": b["c"][1], "z": max(0.012, b["c"][2] + 0.002), "yaw": yaw, "yaw_ref": 0.0,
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
    plan = _plan_tool(S, want, cube, target, mem["grasp_tries"])
    if plan is None:
        # no tool visible: push with the closed gripper
        m = {"kind": "gripper", "grasp": [0.0, 0.0, 0.018], "phi0": 0.0, "k": [0.0, 0.0], "r": 0.012,
             "push_dz": 0.0}
        mem["tool"] = {"model": m, "psi_g": 0.0, "delta": 0.0, "plan_cost": 0.0, "ncol": 0, "contact": 0, "vias": []}
        mem["phase"] = "pushing"
        mem["notes"] += "; no tool found, gripper push"
        return _wait(mem, 3, -1.0)
    cost, m, psi, delta, yaw_push, ncol, ci, vias = plan
    mem["tool"] = {"model": m, "psi_g": psi, "delta": delta, "plan_cost": cost, "ncol": ncol, "contact": ci,
                   "vias": vias}
    mem["phase"] = "grasped"
    mem["yaw_cmd"] = psi
    g = m["grasp"]
    return {"memory": mem, "act": {"tool": "act_grasp", "args": {
        "x": g[0], "y": g[1], "z": g[2], "yaw": psi, "yaw_ref": 0.0, "lift": 0.0 if m.get("drag") else 0.2}}}


def perceive_decide(obs, goal, memory, last):
    """Video -> manner; scene -> tool + plan; then grasp, push/pull (closed loop) or ball-on-ramp."""
    mem = _mem(memory)
    cur = obs.current
    phase = mem["phase"]
    if phase == "start":
        return _start(mem, obs, cur)

    tool = mem["tool"]
    cube_now, target_now = _cube_target(cur)
    if mem["target"] is None and target_now is not None and target_now[2] > 30:
        mem["target"] = [target_now[0], target_now[1], 0.0]  # the target disc never moves; the cube occludes it later
    T = mem["target"]
    if cube_now is not None and cube_now[3] > 15:
        mem["cube"] = [cube_now[0], cube_now[1], cube_now[2]]
    C = mem["cube"]
    fw = float(np.asarray(cur.fingers, dtype=float).mean())
    tcp = np.asarray(cur.tcp, dtype=float)
    err = math.hypot(C[0] - T[0], C[1] - T[1])

    motion_err = isinstance(last, str) and ("motion_error" in last or "the tool failed" in last)
    if motion_err:
        mem["notes"] += "; motion error in %s" % phase
    if phase in ("grasped", "pushing", "done") and tool is not None and "model" in tool:
        if phase == "grasped" and (fw < 0.003 or fw > 0.034) and tool["model"]["kind"] != "gripper":
            mem["notes"] += "; grasp missed (fingers %.3f)" % fw
            mem["grasp_tries"] = mem["grasp_tries"] + 1
            mem["phase"] = "start"
            return {"memory": mem, "act": {"tool": "act_move", "args": {
                "path": [[float(tcp[0]), float(tcp[1]), 0.25, mem["yaw_cmd"], 0.012]], "gripper": 1.0,
                "yaw_ref": mem["yaw_cmd"]}}}
        if phase in ("pushing", "done") and fw < 0.003 and tool["model"]["kind"] != "gripper":
            # the tool slipped out: never continue with an empty gripper near the cube; re-grasp the same kind
            mem["notes"] += "; tool lost after stroke %d" % mem["pushes"]
            mem["grasp_tries"] = mem["grasp_tries"] + 1
            mem["phase"] = "start"
            mem["pushes"] = 0
            return {"memory": mem, "act": {"tool": "act_move", "args": {
                "path": [[float(tcp[0]), float(tcp[1]), max(float(tcp[2]), 0.25), mem["yaw_cmd"], 0.01]],
                "gripper": 1.0, "yaw_ref": mem["yaw_cmd"]}}}
        goal_xy = T
        vias = tool.get("vias") or []
        if vias:
            w = vias[0]
            if math.hypot(C[0] - w[0], C[1] - w[1]) < 0.025 or mem["pushes"] >= 2:
                tool["vias"] = vias[1:]
            else:
                goal_xy = [w[0], w[1], 0.0]
        if (err < SUCCESS_TOL and not tool.get("vias")) or mem["pushes"] >= MAX_PUSHES:
            mem["phase"] = "done"
            return _wait(mem, 25, -1.0)
        lifted = phase != "grasped" and mem["pushes"] > 0
        j7 = float(np.asarray(cur.joints, dtype=float)[6])
        pnow = [float(tcp[0]), float(tcp[1])]
        stalled = False
        if lifted and tool.get("cube_before") is not None:
            cb = tool["cube_before"]
            stalled = math.hypot(C[0] - cb[0], C[1] - cb[1]) < 0.01
            if stalled:
                mem["notes"] += "; stroke %d did not move the cube" % mem["pushes"]
        if lifted:
            _replan_stroke(tool, C, goal_xy, mem["yaw_cmd"], j7, pnow, stalled)
        tool["cube_before"] = [C[0], C[1]]
        if tool["model"].get("drag") and mem["pushes"] == 0 and not tool.get("vias"):
            st = _club_strike(tool, C, T, mem["yaw_cmd"], j7, pnow, float(tcp[2]))
            if st is not None:
                mem["pushes"] = 1
                mem["phase"] = "pushing"
                tool["cube_before"] = [C[0], C[1]]
                tool["struck"] = True
                yaw_prev = mem["yaw_cmd"]
                mem["yaw_cmd"] = st[1]
                return {"memory": mem, "act": {"tool": "act_move", "args": {"path": st[0], "gripper": -1.0,
                                                                           "yaw_ref": yaw_prev, "settle": 25}}}
        path, psi, G = _push_path(tool, C, goal_xy, mem["yaw_cmd"], lifted, j7, pnow, float(tcp[2]))
        tool["last_dir"] = G["dir"]
        if lifted and not tool["model"].get("drag") and len(path) > 3:
            zl = max(tool["model"]["grasp"][2] + 0.065, min(path[0][2], float(tcp[2]) + 0.065))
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
        if fw < 0.004 or fw > 0.034:
            mem["notes"] += "; ball grasp missed"
            mem["grasp_tries"] = mem["grasp_tries"] + 1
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
        mv = float(tool["moved"])
        zs = float(tool["zs"]) * (float(np.clip(D / mv, 0.5, 2.0)) if mv > 0.02 else 1.0)
    zs = float(np.clip(zs, 0.02, r["zmax"] - 0.015))
    base = v * lat
    gs = coef[0] * u[0] + coef[1] * u[1]
    z0 = coef[0] * base[0] + coef[1] * base[1] + coef[2]
    s = (zs - z0) / gs if abs(gs) > 1e-6 else r["top"]
    s = float(np.clip(s, r["bot"] + 0.02, r["top"] - 0.03))
    rad = tool["c"][2]
    # keep the release pose reachable by the local IK (shoulder-wrist distance >= 0.315 m, see R002)
    for _ in range(40):
        p = base + u * s
        zsurf = coef[0] * p[0] + coef[1] * p[1] + coef[2]
        zr = float(zsurf + rad + 0.006)
        rr = math.hypot(p[0] - BASE_XY[0], p[1] - BASE_XY[1])
        dd = math.hypot(rr, zr + 0.21 - 0.333)
        if dd >= 0.315 or s <= r["bot"] + 0.02:
            break
        s -= 0.005 if (u[0] * (p[0] - BASE_XY[0]) + u[1] * (p[1] - BASE_XY[1])) < 0 else -0.005
    p = base + u * s
    zsurf = coef[0] * p[0] + coef[1] * p[1] + coef[2]
    zr = float(zsurf + rad + 0.006)
    path = [[float(p[0]), float(p[1]), 0.25, yaw_cmd, 0.012], [float(p[0]), float(p[1]), zr + 0.03, yaw_cmd, 0.008, 15],
            [float(p[0]), float(p[1]), zr, yaw_cmd, 0.003, 10]]
    return path, {"zs": float(zsurf), "p": [float(p[0]), float(p[1]), zr], "lat_off": off, "D": D}

"""MoveCube policy: watch the task video, identify the demonstrated manner
(which tool / object the demonstrator grasped), find the same tool in the
current scene, grasp it and move the cube onto the target with it."""

_FIELDS = ("stage", "manner", "cube", "target", "tool_world", "tool_local", "grasp_tcp",
           "ramp", "ball", "tries", "fixes", "zg", "log")
_TOOL_KINDS = ("hook", "ballstick", "spatula", "cue")


def _init_mem(memory):
    m = {}
    for k in _FIELDS:
        m[k] = memory.get(k) if isinstance(memory, dict) else None
    if m["stage"] is None:
        m["stage"] = "start"
    if m["tries"] is None:
        m["tries"] = 0
    if m["fixes"] is None:
        m["fixes"] = 0
    if m["log"] is None:
        m["log"] = ""
    return m


def _note(m, text):
    m["log"] = (m["log"] + " | " + text)[-1500:]


def _tcp_list(frame):
    return [float(v) for v in np.asarray(frame.tcp, dtype=float)]


def _finger_sum(frame):
    f = getattr(frame, "fingers", None)
    return 0.08 if f is None else float(np.sum(np.asarray(f, dtype=float)))


def _hold_act(m, steps, grip):
    return {"memory": m, "act": {"tool": "act_hold", "args": {"steps": int(steps), "grip": float(grip)}}}


def _follow(m, W):
    return {"memory": m, "act": {"tool": "act_follow", "args": {"waypoints": W}}}


def _camera_bias(xy, amount):
    """Shift a visible-surface centroid away from the front camera (horizontal)."""
    cam = [0.30, 0.0]
    v = _unit([xy[0] - cam[0], xy[1] - cam[1]])
    return [xy[0] + amount * v[0], xy[1] + amount * v[1]]


def _ramp_memory(r):
    S = np.array(r["surf_pts"], dtype=float)
    dn = _unit(r["down"])
    pp = [-dn[1], dn[0]]
    sv = S[:, 0] * dn[0] + S[:, 1] * dn[1]
    lv = S[:, 0] * pp[0] + S[:, 1] * pp[1]
    return [list(r["plane"]), [dn[0], dn[1], 0.0],
            [float(np.percentile(lv, 3)), float(np.percentile(lv, 97)), 0.0],
            [float(np.percentile(sv, 3)), float(np.percentile(sv, 97)), float(r["zmax"])]]


def _tool_keypoints(manner, tool):
    """Tool-frame keypoints (s, n, extra) relative to the handle centre."""
    H = np.array(tool.get("head_sn") or [[tool["length"], 0.0, 0.0]], dtype=float)
    if manner == "ballstick":
        zt = float(H[:, 2].max())
        top = H[H[:, 2] >= zt - 0.006]
        rb = max(0.012, min(0.03, zt / 2.0))
        return [[float(top[:, 0].mean()), float(top[:, 1].mean()), rb]]
    if manner == "hook":
        smax = float(H[:, 0].max())
        nhi, nlo = float(H[:, 1].max()), float(H[:, 1].min())
        sgn = 1.0 if abs(nhi) >= abs(nlo) else -1.0
        nfar = nhi if sgn > 0 else nlo
        inner = nfar - sgn * 0.008
        nmid = (sgn * 0.010 + inner) / 2.0
        return [[smax - 0.035, nmid, 0.0], [smax + 0.024, nfar / 2.0, 0.0], [smax, nfar, 0.0]]
    if manner == "spatula":
        return [[float(H[:, 0].mean()), float(H[:, 1].mean()), float(H[:, 0].max())]]
    if manner == "cue":
        return [[tool["length"], 0.0, 0.0]]
    return []


def _plan_start(m, manner, info, sc, tcp, c7):
    """Choose the object to grasp and return grasp waypoints (or None)."""
    C, T = m["cube"], m["target"]
    d = _unit([T[0] - C[0], T[1] - C[1]])
    y_now = tcp[5]
    if manner in _TOOL_KINDS:
        tool = _select_tool(sc, manner, info.get("tool_len"))
        if tool is None:
            _note(m, "no " + manner + " found; fallback push")
            return None
        grip = [tool["grip"][0], tool["grip"][1]]
        u = _unit(tool["axis"])
        if manner == "cue":
            grip = _camera_bias(grip, 0.012)
            zg = float(tool["grip_top"])
            tip = tool["head"]
            u = _unit([tip[0] - grip[0], tip[1] - grip[1]])
            tool = dict(tool)
            tool["length"] = _dist(grip, tip)
        else:
            off = 0.006 if manner == "spatula" else 0.008
            zg = max(0.012, float(tool["grip_top"]) - off)
        kps = _tool_keypoints(manner, tool)
        m["tool_world"] = [[grip[0], grip[1], zg], [u[0], u[1], 0.0]] + kps
        m["zg"] = zg
        if manner == "hook":
            dl = _wrap(_ang([-d[0], -d[1]]) - _ang(u))
        elif manner == "cue":
            dl = _wrap(_ang(d) - _ang(u))
        else:
            dl = 0.0
        best = None
        for yg in _yaw_options(_ang(u), y_now, math.pi):
            for dd in (dl, dl - 2 * math.pi, dl + 2 * math.pi):
                cost = abs(yg - y_now) + 0.5 * abs(dd)
                j1 = _j7_pred(c7, grip, yg)
                j2 = _j7_pred(c7, C, yg + dd)
                for j in (j1, j2):
                    if abs(j) > _J7_LIM:
                        cost += 10.0 + 5.0 * (abs(j) - _J7_LIM)
                if best is None or cost < best[0]:
                    best = (cost, yg)
        yg = best[1]
        lift = zg + 0.10 if manner == "cue" else _ZTR
        _note(m, "grasp %s at (%.3f,%.3f,%.3f) yaw %.2f" % (manner, grip[0], grip[1], zg, yg))
        return _plan_grasp(grip, zg, yg, tcp, lift, approach_z=max(0.18, zg + 0.08))
    if manner == "ramp":
        b = sc["ball"]
        r = sc["ramp"]
        if b is None or r is None:
            _note(m, "ramp/ball missing; fallback push")
            return None
        rb = max(0.012, min(0.035, b["top"] / 2.0))
        m["ball"] = [b["xy"][0], b["xy"][1], rb]
        m["ramp"] = _ramp_memory(r)
        zg = rb + 0.002
        m["zg"] = zg
        yg, _ = _choose_yaw(0.0, y_now, math.pi / 2.0, c7, [b["xy"]])
        _note(m, "grasp ball at (%.3f,%.3f) r %.3f" % (b["xy"][0], b["xy"][1], rb))
        return _plan_grasp(b["xy"], zg, yg, tcp, 0.26)
    if manner == "pick":
        cb = sc["cube"]
        zg = max(0.012, cb["top"] - 0.02)
        m["zg"] = zg
        yg, _ = _choose_yaw(cb.get("yaw", 0.0), y_now, math.pi / 2.0, c7, [C, T])
        return _plan_grasp(C, zg, yg, tcp, 0.15)
    return None


def _obstacle_points(sc, tcp, C, held_xy=None):
    """XY points of other objects on the table (other tools, ball, ramp surface),
    excluding the held tool (grip near the TCP or its original grasp point) and the cube."""
    pts = []
    if sc is None:
        return pts
    if sc.get("ball") is not None:
        pts.append(sc["ball"]["xy"])
    for t in sc["tools"]:
        if _dist(t["grip"], [tcp[0], tcp[1]]) < 0.08:
            continue
        if held_xy is not None and _dist(t["grip"], held_xy) < 0.04:
            continue
        pts.append(t["grip"])
        pts.append(t["head"])
        g = t["grip"]
        u = t["axis"]
        L = t["length"]
        for k in range(1, 6):
            pts.append([g[0] + u[0] * L * k / 6.0, g[1] + u[1] * L * k / 6.0])
    if sc.get("ramp") is not None:
        for p in sc["ramp"]["surf_pts"][::3]:
            pts.append([p[0], p[1]])
    return [p for p in pts if _dist(p, [tcp[0], tcp[1]]) > 0.08 and _dist(p, C) > 0.05]


def _plan_manip(m, tcp, c7, C, sc, T=None, partial=False, low=False):
    manner = m["manner"]
    if T is None:
        T = m["target"]
    zg = m["zg"]
    kl = m["tool_local"]
    rtop = 0.0
    if m["ramp"] is not None:
        rtop = float(m["ramp"][3][2])
    elif sc is not None and sc.get("ramp") is not None:
        rtop = float(sc["ramp"]["zmax"])
    # transit height: the tool hangs ~zg below the TCP and must clear the ramp
    ztr = max(_ZTR, rtop + 0.03 + zg)
    held_xy = None
    if m["tool_world"] is not None:
        held_xy = [m["tool_world"][0][0], m["tool_world"][0][1]]
    obs_pts = _obstacle_points(sc, tcp, C, held_xy)
    if manner == "ballstick":
        W, info = _plan_ballstick(C, T, kl, kl[0][2], zg, tcp, c7, ztr, partial, low, obs_pts)
        info["partial"] = partial
        return W, info
    if manner == "hook":
        return _plan_hook(C, T, kl, zg, tcp, c7, ztr, partial, low, obs_pts)
    if manner == "cue":
        W, info = _plan_cue(C, T, kl, zg, tcp, c7, ztr, partial, low, obs_pts)
        info["partial"] = partial
        return W, info
    if manner == "spatula":
        return _plan_spatula(C, T, kl, zg, tcp, c7, obs_pts, ztr)
    if manner == "ramp":
        return _plan_ramp_release(m["ramp"], C, T, m["ball"][2], tcp, c7)
    if manner == "pick":
        return _plan_place(T, tcp, zg)
    return _plan_gripper_push(C, T, tcp, c7)


def perceive_decide(obs, goal, memory, last):
    """Stage machine: start -> grasping -> [pushing] -> manipulated -> done (see policy.md)."""
    m = _init_mem(memory)
    cur = obs.current
    tcp = _tcp_list(cur)
    c7 = _j7_const(cur)
    fs = _finger_sum(cur)
    st = m["stage"]

    if st == "start":
        manner, info = _detect_manner(obs.frames)
        sc = _scene(cur)
        if sc is None or sc["cube"] is None or sc["target"] is None:
            m["tries"] = int(m["tries"]) + 1
            _note(m, "scene incomplete")
            if m["tries"] > 3:
                m["stage"] = "done"
            return _hold_act(m, 10, 1.0)
        m["cube"] = [float(sc["cube"]["xy"][0]), float(sc["cube"]["xy"][1])]
        m["target"] = [float(sc["target"]["xy"][0]), float(sc["target"]["xy"][1])]
        if manner == "unknown":
            manner = "push"
        m["manner"] = manner
        _note(m, "manner " + manner)
        if sc.get("ramp") is not None:
            m["ramp"] = _ramp_memory(sc["ramp"])
        W = _plan_start(m, manner, info, sc, tcp, c7)
        if W is None:
            m["manner"] = "push"
            W, inf = _plan_gripper_push(m["cube"], m["target"], tcp, c7)
            m["stage"] = "manipulated"
            return _follow(m, W)
        m["stage"] = "grasping"
        m["tries"] = 0
        return _follow(m, W)

    if st == "grasping":
        held = 0.004 < fs < 0.075
        if not held:
            m["tries"] = int(m["tries"]) + 1
            _note(m, "grasp missed (fingers %.3f)" % fs)
            sc = _scene(cur)
            if m["tries"] <= 2 and sc is not None and sc["cube"] is not None:
                W = _plan_start(m, m["manner"], {}, sc, tcp, c7)
                if W is not None:
                    W = [_wp([tcp[0], tcp[1]], max(0.2, tcp[2]), tcp[5], 1, lin=0.005, hold=10)] + W
                    return _follow(m, W)
            m["manner"] = "push"
            C = m["cube"] if (sc is None or sc["cube"] is None) else sc["cube"]["xy"]
            W, inf = _plan_gripper_push(C, m["target"], tcp, c7)
            W = [_wp([tcp[0], tcp[1]], max(0.2, tcp[2]), tcp[5], 1, lin=0.005, hold=10)] + W
            m["stage"] = "manipulated"
            return _follow(m, W)
        g = _first_grasp(list(obs.frames))
        if g is not None and g.get("tcp") is not None:
            gt = g["tcp"]
        else:
            gt = [m["tool_world"][0][0], m["tool_world"][0][1], m["zg"], math.pi, 0.0, tcp[5]] if m["tool_world"] else tcp
        m["grasp_tcp"] = [[gt[0], gt[1], gt[2]], [gt[3], gt[4], gt[5]]]
        if m["manner"] in _TOOL_KINDS:
            kl, sig, gl = _tool_local(m["tool_world"], gt)
            m["tool_local"] = kl
            _note(m, "tool local %s" % [[round(v, 3) for v in k] for k in kl])
        sc = _scene(cur)
        C = m["cube"]
        if sc is not None and sc["cube"] is not None and sc["cube"]["n"] > 60 and _dist(sc["cube"]["xy"], C) < 0.05:
            C = [float(sc["cube"]["xy"][0]), float(sc["cube"]["xy"][1])]
        T = m["target"]
        D = _dist(C, T)
        W, info = _plan_manip(m, tcp, c7, C, sc)
        pushy = m["manner"] in ("ballstick", "cue") or (m["manner"] == "hook" and info.get("mode") == "push")
        if W is not None and pushy and D > 0.08:
            # point/face pushes can drift: push 60 %, re-measure, then finish
            Tm = [C[0] + 0.6 * (T[0] - C[0]), C[1] + 0.6 * (T[1] - C[1])]
            W2, info2 = _plan_manip(m, tcp, c7, C, sc, Tm, True, False)
            if W2 is not None and info2.get("partial"):
                W, info = W2, info2
        m["stage"] = "pushing" if (W is not None and info.get("partial")) else "manipulated"
        if W is None:
            _note(m, "no feasible manipulation plan")
            m["stage"] = "done"
            return _hold_act(m, 20, -1.0)
        _note(m, "manip plan " + str({k: (round(v, 3) if isinstance(v, float) else v) for k, v in info.items() if k in ("cost", "mode", "psi", "D", "h")}))
        return _follow(m, W)

    if st == "pushing":
        # intermediate check: re-measure the cube and push the rest of the way
        sc = _scene(cur)
        T = m["target"]
        C0 = m["cube"]
        Cp = [C0[0] + 0.6 * (T[0] - C0[0]), C0[1] + 0.6 * (T[1] - C0[1])]
        C = Cp
        if sc is not None and sc["cube"] is not None and sc["cube"]["n"] >= 40 and \
                0.03 < sc["cube"]["top"] < 0.055 and _dist(sc["cube"]["xy"], Cp) < 0.07:
            C = [float(sc["cube"]["xy"][0]), float(sc["cube"]["xy"][1])]
            _note(m, "mid cube (%.3f,%.3f) predicted (%.3f,%.3f)" % (C[0], C[1], Cp[0], Cp[1]))
        else:
            _note(m, "mid cube not seen; using prediction")
        m["stage"] = "manipulated"
        W, info = _plan_manip(m, tcp, c7, C, sc, None, False, True)
        if W is None:
            m["stage"] = "done"
            return _hold_act(m, 20, -1.0)
        return _follow(m, W)

    if st == "manipulated":
        sc = _scene(cur)
        grip = -1.0 if (m["manner"] in _TOOL_KINDS or m["manner"] == "push") else 1.0
        if sc is None or sc["cube"] is None:
            m["stage"] = "done"
            return _hold_act(m, 40, grip)
        C = [float(sc["cube"]["xy"][0]), float(sc["cube"]["xy"][1])]
        T = m["target"]
        err = _dist(C, T)
        _note(m, "cube err %.3f" % err)
        can_fix = m["manner"] in _TOOL_KINDS + ("push",) and int(m["fixes"]) < 2
        if m["manner"] in _TOOL_KINDS and not (0.004 < fs < 0.075):
            can_fix = False
        if sc["cube"]["top"] > 0.055 or sc["cube"]["n"] < 25:
            can_fix = False
        if err < 0.012 or not can_fix or err > 0.35:
            m["stage"] = "done"
            return _hold_act(m, 40, grip)
        m["fixes"] = int(m["fixes"]) + 1
        if m["manner"] == "push":
            W, info = _plan_gripper_push(C, T, tcp, c7)
        else:
            W, info = _plan_manip(m, tcp, c7, C, sc, None, False, True)
        if W is None:
            m["stage"] = "done"
            return _hold_act(m, 40, grip)
        return _follow(m, W)

    grip = -1.0 if (m["manner"] in _TOOL_KINDS or m["manner"] == "push") else 1.0
    return _hold_act(m, 60, grip)


def act_follow(robot, waypoints):
    """Follow absolute TCP waypoints [x,y,z,roll,pitch,yaw,grip,lin,ang,hold] with
    linear interpolation (lin m/step, ang rad/step) and `hold` settle steps.
    Returns the final measured TCP, finger width and step count."""
    t0 = robot.now()
    p = [float(v) for v in np.asarray(t0.tcp, dtype=float)]
    cur = list(p)
    steps = 0
    maxerr = 0.0
    limit = 1450
    for w in waypoints:
        tgt = [float(v) for v in w[:6]]
        grip = float(w[6])
        lin = max(1e-4, float(w[7]))
        ang = max(1e-4, float(w[8]))
        hold = int(w[9])
        # roll/pitch are compared modulo 2*pi; yaw is planned continuously
        for i in (3, 4):
            cur[i] = tgt[i] + _wrap(cur[i] - tgt[i])
        dp = math.sqrt(sum((tgt[i] - cur[i]) ** 2 for i in range(3)))
        da = max(abs(tgt[i] - cur[i]) for i in range(3, 6))
        n = max(1, int(math.ceil(dp / lin)), int(math.ceil(da / ang)))
        for k in range(1, n + 1):
            if steps >= limit:
                break
            f = k / float(n)
            cmd = [cur[i] + (tgt[i] - cur[i]) * f for i in range(6)]
            robot.step(cmd[0], cmd[1], cmd[2], cmd[3], cmd[4], cmd[5], grip)
            steps += 1
        for k in range(hold):
            if steps >= limit:
                break
            robot.step(tgt[0], tgt[1], tgt[2], tgt[3], tgt[4], tgt[5], grip)
            steps += 1
        meas = [float(v) for v in np.asarray(robot.now().tcp, dtype=float)]
        maxerr = max(maxerr, math.sqrt(sum((meas[i] - tgt[i]) ** 2 for i in range(3))))
        cur = tgt
        if steps >= limit:
            break
    fr = robot.now()
    return {"steps": steps, "tcp": [round(float(v), 4) for v in np.asarray(fr.tcp, dtype=float)],
            "fingers": round(_finger_sum(fr), 4), "max_wp_err": round(maxerr, 4)}


def act_hold(robot, steps=50, grip=1.0):
    """Hold the current TCP pose for `steps` native steps with the given gripper command."""
    fr = robot.now()
    p = [float(v) for v in np.asarray(fr.tcp, dtype=float)]
    for k in range(int(steps)):
        robot.step(p[0], p[1], p[2], p[3], p[4], p[5], float(grip))
    fr = robot.now()
    return {"steps": int(steps), "tcp": [round(float(v), 4) for v in np.asarray(fr.tcp, dtype=float)],
            "fingers": round(_finger_sum(fr), 4)}

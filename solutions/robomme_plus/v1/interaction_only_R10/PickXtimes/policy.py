"""PickXtimes policy: perceive colored cube / target / button with RGB-D, pick-place N times, press button."""

XOFF = -0.005          # measured TCP minus perceived world x at expert grasp/press (25 demos, std 1-4 mm)
YOFF = 0.0
HOVER_Z = 0.15
MOVING_Z = 0.10        # travel height when the target moves (cube is picked wherever it was released)
REPEAT_Z = 0.12        # lift height when the cube already sits on the target
GRASP_Z = 0.02
PLACE_Z_MIN = 0.008
PRESS_Z_MIN = 0.004
HOME = (-0.06, 0.0, 0.52)
COUNT_WORDS = {"once": 1, "one": 1, "twice": 2, "two": 2, "three": 3, "thrice": 3, "four": 4, "five": 5,
               "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
               "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
               "eighteen": 18, "nineteen": 19, "twenty": 20}
COLORS = ("red", "green", "blue", "yellow", "orange", "cyan")


def _parse_goal(goal):
    g = str(goal).lower()
    color = "red"
    best = None
    for c in COLORS:
        k = g.find(c + " cube")
        if k < 0:
            k = g.find(c)
            k = k + 1000 if k >= 0 else -1
        if k >= 0 and (best is None or k < best):
            best, color = k, c
    n = 1
    words = g.replace(",", " ").split()
    for i, w in enumerate(words):
        if w in ("times", "time") and i > 0:
            p = words[i - 1]
            if p.isdigit():
                n = int(p)
            elif p in COUNT_WORDS:
                n = COUNT_WORDS[p]
        if w in ("twice", "thrice"):
            n = COUNT_WORDS[w]
    return color, max(1, n)


def _backproject(frame, cam, mask):
    depth = getattr(frame, cam + "_depth", None)
    if depth is None:
        return np.zeros((0, 3))
    K = np.asarray(getattr(frame, cam + "_K"), dtype=float)
    E = np.asarray(getattr(frame, cam + "_extrinsic"), dtype=float)
    v, u = np.nonzero(mask)
    d = np.asarray(depth)[v, u].astype(float) / 1000.0
    ok = d > 0
    u, v, d = u[ok], v[ok], d[ok]
    x = (u + 0.5 - K[0, 2]) / K[0, 0] * d
    y = (v + 0.5 - K[1, 2]) / K[1, 1] * d
    P = np.stack([x, y, d], 1)
    return (P - E[:, 3]) @ E[:, :3]


def _color_mask(rgb, name):
    """Ratio-based colour masks (robust to moderate brightness changes)."""
    rgb = np.asarray(rgb)
    r = rgb[..., 0].astype(int)
    g = rgb[..., 1].astype(int)
    b = rgb[..., 2].astype(int)
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    sat = mx - mn
    if name == "red":
        return (r > 80) & (r * 10 > g * 25) & (r * 10 > b * 25)
    if name == "green":
        return (g > 80) & (g * 10 > r * 25) & (g * 10 > b * 25)
    if name == "blue":
        return (b > 80) & (b * 10 > r * 25) & (b * 10 > g * 25)
    if name == "yellow":
        return (r > 100) & (g > 100) & (b * 10 < r * 4) & (b * 10 < g * 4) & (np.abs(r - g) * 10 < mx * 3)
    if name == "orange":
        return (r > 120) & (g * 10 > r * 3) & (g * 10 < r * 7) & (b * 10 < r * 3)
    if name == "cyan":
        return (g > 100) & (b > 100) & (r * 10 < g * 4) & (r * 10 < b * 4)
    if name == "target":
        return (b > 110) & (r > 80) & (g * 16 < b * 10) & (r * 10 > g * 14) & (sat > 50)
    return (mx > 55) & (sat * 100 < mx * 8 + 400)


def _clusters(P, rad, k=6):
    """Up to k mean-shift style clusters (largest first) of points P in the xy plane."""
    out = []
    rem = P
    for _ in range(k):
        if len(rem) == 0:
            break
        c = rem[0, :2]
        for _ in range(6):
            sel = np.linalg.norm(rem[:, :2] - c, axis=1) < rad
            c = rem[sel, :2].mean(0)
        sel = np.linalg.norm(rem[:, :2] - c, axis=1) < rad
        out.append(rem[sel])
        rem = rem[~sel]
    out.sort(key=lambda C: -len(C))
    return out


def _largest_cluster(P, rad):
    cl = _clusters(P, rad)
    return cl[0] if cl else None


def _yaw_square(xy):
    xy = xy - xy.mean(0)
    best = None
    for a in np.arange(0.0, 90.0, 0.5):
        th = math.radians(a)
        c, s = math.cos(th), math.sin(th)
        q = xy @ np.array([[c, -s], [s, c]])
        ar = float(np.ptp(q[:, 0]) * np.ptp(q[:, 1]))
        if best is None or ar < best[0]:
            best = (ar, th)
    return _wrap90(best[1])


def _wrap90(a):
    return (a + math.pi / 4) % (math.pi / 2) - math.pi / 4


def _detect(frame, color, near=None):
    """World estimates (perceived frame, before TCP offset) of cube, target, button."""
    out = {"cube": None, "cube_yaw": None, "target": None, "button": None}
    for cam in ("wrist", "front"):
        rgb = getattr(frame, cam + "_rgb", None)
        if rgb is None:
            continue
        if out["cube"] is None:
            P = _backproject(frame, cam, _color_mask(rgb, color))
            P = P[(P[:, 2] > 0.008) & (P[:, 2] < 0.07) & (P[:, 0] > -0.45)] if len(P) else P
            if len(P) >= 15:
                cands = [C for C in _clusters(P, 0.035) if len(C) >= 15]
                if near is not None and cands:
                    cands.sort(key=lambda C: float(np.linalg.norm(C[:, :2].mean(0) - np.asarray(near[:2]))))
                    if float(np.linalg.norm(cands[0][:, :2].mean(0) - np.asarray(near[:2]))) > 0.10:
                        cands = []
                if cands:
                    C = cands[0]
                    top = C[C[:, 2] > C[:, 2].max() - 0.006]
                    if len(top) >= 8:
                        out["cube"] = [float(top[:, 0].mean()), float(top[:, 1].mean()), float(C[:, 2].max())]
                        out["cube_yaw"] = float(_yaw_square(top[:, :2]))
        if out["target"] is None:
            P = _backproject(frame, cam, _color_mask(rgb, "target"))
            P = P[(P[:, 2] > -0.02) & (P[:, 2] < 0.03) & (P[:, 0] > -0.45)] if len(P) else P
            if len(P) >= 15:
                C = _largest_cluster(P, 0.06)
                if C is not None and len(C) >= 15:
                    c = (C[:, :2].min(0) + C[:, :2].max(0)) / 2
                    out["target"] = [float(c[0]), float(c[1])]
        if out["button"] is None:
            P = _backproject(frame, cam, _color_mask(rgb, "gray"))
            P = P[(P[:, 2] > 0.02) & (P[:, 2] < 0.06) & (P[:, 0] > -0.45)] if len(P) else P
            if len(P) >= 30:
                C = _largest_cluster(P, 0.05)
                if C is not None and len(C) >= 30:
                    c = (C[:, :2].min(0) + C[:, :2].max(0)) / 2
                    out["button"] = [float(c[0]), float(c[1])]
    return out


def _ang(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _move(robot, x, y, z, yaw, grip, vmax=0.012, tol=0.004, settle=40):
    """Gradual straight-line move of the setpoint, then settle on measured TCP."""
    f = robot.now()
    p = np.asarray(f.tcp[:3], dtype=float).copy()
    cy = float(f.tcp[5])
    goal = np.array([x, y, z], dtype=float)
    for _ in range(400):
        d = goal - p
        n = float(np.linalg.norm(d))
        dy = _ang(yaw - cy)
        if n < 1e-6 and abs(dy) < 1e-4:
            break
        if n > vmax:
            d = d * (vmax / n)
        p = p + d
        cy = cy + max(-0.06, min(0.06, dy))
        robot.step(p[0], p[1], p[2], math.pi, 0.0, cy, grip)
    for _ in range(settle):
        m = np.asarray(robot.now().tcp[:3], dtype=float)
        if np.linalg.norm(m - goal) < tol:
            break
        robot.step(goal[0], goal[1], goal[2], math.pi, 0.0, yaw, grip)
    return robot.now()


def _descend_until(robot, x, y, z_min, yaw, grip, vmax=0.008):
    """Lower the setpoint toward z_min; stop on reaching it or on stall (contact)."""
    z_set = float(robot.now().tcp[2])
    hist = []
    for _ in range(200):
        z_set = max(z_min, z_set - vmax)
        robot.step(x, y, z_set, math.pi, 0.0, yaw, grip)
        mz = float(robot.now().tcp[2])
        hist.append(mz)
        if mz < z_min + 0.003:
            break
        if len(hist) > 6 and hist[-6] - mz < 0.001 and (z_set <= z_min + 1e-6 or z_set < mz - 0.003):
            break
    return float(robot.now().tcp[2])


def _hold(robot, x, y, z, yaw, grip, n):
    for _ in range(n):
        robot.step(x, y, z, math.pi, 0.0, yaw, grip)


def _grip_wait(robot, x, y, z, yaw, grip, n_max, closing):
    """Hold pose while the gripper moves; stop once finger widths stop changing (min 4 steps)."""
    prev = None
    for k in range(n_max):
        robot.step(x, y, z, math.pi, 0.0, yaw, grip)
        w = float(sum(robot.now().fingers))
        if k >= (5 if closing else 3) and prev is not None and abs(w - prev) < 0.0005:
            if (not closing and w > 0.075) or closing:
                break
        prev = w


def _do_pick(robot, x, y, yaw, travel_z):
    f = robot.now()
    far = float(np.linalg.norm(np.asarray(f.tcp[:2]) - np.array([x, y]))) > 0.02
    if far and f.tcp[2] < travel_z - 0.02:
        _move(robot, f.tcp[0], f.tcp[1], travel_z, float(f.tcp[5]), 1.0, vmax=0.015)
    _move(robot, x, y, max(travel_z, GRASP_Z + 0.03), yaw, 1.0, vmax=0.015)
    _move(robot, x, y, GRASP_Z + 0.03, yaw, 1.0, vmax=0.015)
    _move(robot, x, y, GRASP_Z, yaw, 1.0, vmax=0.006, tol=0.003)
    _grip_wait(robot, x, y, GRASP_Z, yaw, -1.0, 15, True)
    _move(robot, x, y, travel_z, yaw, -1.0, vmax=0.015)
    fw = [float(v) for v in robot.now().fingers]
    return fw, bool(sum(fw) > 0.01)


def _do_place(robot, x, y, yaw, travel_z):
    _move(robot, x, y, travel_z, yaw, -1.0, vmax=0.015)
    _move(robot, x, y, 0.05, yaw, -1.0, vmax=0.015)
    z = _descend_until(robot, x, y, PLACE_Z_MIN, yaw, -1.0, vmax=0.005)
    held = bool(sum(float(v) for v in robot.now().fingers) > 0.01)
    _grip_wait(robot, x, y, z, yaw, 1.0, 14, False)
    _move(robot, x, y, travel_z, yaw, 1.0, vmax=0.015)
    return z, held


def act_pick_place(robot, cx, cy, yaw, tx, ty, travel_z=0.15, samples=None, ref=None):
    """Pick the cube at TCP grasp point (cx, cy) with gripper yaw (rad), lift to travel_z and verify the grasp by
    finger width. Then place it on the target: target motion is estimated from `samples` ([[step, x, y, n], ...]
    front-camera target detections) plus live detections; a static target gets a contact place at its centre
    (TCP point tx, ty unless the samples disagree), a moving one is tracked with the held cube and the cube is
    released when aligned. ref: reference periodic target model [per, cx0..2, cy0..2, span, res] or None.
    If the gripper already holds the cube (e.g. after an interrupted action) the pick is skipped.
    Returns holding, placed, mode, post (target paused/moved after release), cube_xy, ref and finger widths."""
    f0 = robot.now()
    fw0 = [float(v) for v in f0.fingers]
    if 0.008 < min(fw0) and max(fw0) < 0.032 and f0.tcp[2] > 0.05:
        fw, holding = fw0, True
        _move(robot, f0.tcp[0], f0.tcp[1], max(travel_z, float(f0.tcp[2])), float(f0.tcp[5]), -1.0, vmax=0.015)
        yaw = float(f0.tcp[5])
    else:
        fw, holding = _do_pick(robot, cx, cy, yaw, travel_z)
    out = {"holding": holding, "fingers": fw}
    if not holding:
        _hold(robot, cx, cy, travel_z, yaw, 1.0, 6)
        out["placed"] = False
        out["tcp"] = [float(v) for v in robot.now().tcp]
        return out
    S = [list(s) for s in (samples or [])] + _collect_samples(robot.frames(), 1)
    model = _safe_fit(S[-200:], ref)
    no_view = model is None and len(S) < 3 and tx is not None
    if no_view or (model is not None and model["kind"] == "static"):
        # static target (or the front camera never saw it: fall back to the memorised target point)
        px, py = tx, ty
        c = model["c"] if model is not None else None
        if c is not None and (tx is None or math.hypot(c[0] + XOFF - tx, c[1] + YOFF - ty) > 0.015):
            px, py = c[0] + XOFF, c[1] + YOFF
        z, held = _do_place(robot, px, py, yaw, travel_z)
        out["mode"] = "static"
        out["placed"] = held
        out["released_z"] = z
        out["cube_xy"] = [px - XOFF, py - YOFF]
    else:
        held = bool(sum(float(v) for v in robot.now().fingers) > 0.01)
        rel = _place_tracked(robot, S, yaw, travel_z, k_start=len(robot.frames()), ref=ref)
        out["mode"] = "tracked"
        out["placed"] = bool(held and not rel.get("timeout"))
        out["rel_err"] = rel.get("err")
        out["best_err"] = rel.get("best_err")
        out["model"] = rel.get("model")
        out["post"] = rel.get("post")
        out["cube_xy"] = rel.get("cube_xy")
        out["ref"] = rel.get("ref")
    out["tcp"] = [float(v) for v in robot.now().tcp]
    return out


def act_pick(robot, x, y, yaw):
    """Pick the cube whose TCP grasp point is (x, y) with gripper yaw (rad): hover, descend, close, lift.
    Returns finger widths after lifting and whether something is held."""
    fw, holding = _do_pick(robot, x, y, yaw, HOVER_Z)
    return {"fingers": fw, "holding": holding, "tcp": [float(v) for v in robot.now().tcp]}


def act_place(robot, x, y, yaw):
    """Carry the held cube over TCP point (x, y), lower until contact, open, lift back to hover."""
    z, held = _do_place(robot, x, y, yaw, HOVER_Z)
    return {"released_z": z, "placed": held, "tcp": [float(v) for v in robot.now().tcp]}


def act_press(robot, x, y):
    """Close the gripper, go above button TCP point (x, y), press down until contact, then lift."""
    f = robot.now()
    yaw = float(f.tcp[5])
    if f.tcp[2] < HOVER_Z - 0.02:
        _move(robot, f.tcp[0], f.tcp[1], HOVER_Z, yaw, -1.0)
    _hold(robot, f.tcp[0], f.tcp[1], max(HOVER_Z, float(f.tcp[2])), yaw, -1.0, 8)
    _move(robot, x, y, HOVER_Z, yaw, -1.0)
    _move(robot, x, y, 0.06, yaw, -1.0, vmax=0.010)
    z = _descend_until(robot, x, y, PRESS_Z_MIN, yaw, -1.0, vmax=0.006)
    _hold(robot, x, y, max(PRESS_Z_MIN, z - 0.01), yaw, -1.0, 6)
    _move(robot, x, y, HOVER_Z, yaw, -1.0, vmax=0.010)
    return {"pressed_z": z, "tcp": [float(v) for v in robot.now().tcp]}


def act_observe(robot):
    """Move to the high home viewpoint (gripper open) so the wrist camera sees the whole table."""
    f = robot.now()
    grip = 1.0
    if f.tcp[2] < HOVER_Z - 0.02:
        _move(robot, f.tcp[0], f.tcp[1], HOVER_Z, float(f.tcp[5]), grip)
    _move(robot, HOME[0], HOME[1], HOME[2], 0.0, grip, tol=0.01)
    _hold(robot, HOME[0], HOME[1], HOME[2], 0.0, grip, 5)
    return {"tcp": [float(v) for v in robot.now().tcp]}


def _choose_yaw(cube_yaw, cur):
    if cube_yaw is None:
        return _wrap90(cur)
    best = None
    for k in range(-4, 5):
        a = cube_yaw + k * math.pi / 2
        if -math.pi * 0.75 <= a <= math.pi * 0.75:
            if best is None or abs(_ang(a - cur)) < abs(_ang(best - cur)):
                best = a
    return best


def _last_flag(last, key):
    if isinstance(last, dict):
        return bool(last.get(key))
    if isinstance(last, str):
        return ('"' + key + '":true') in last.replace(" ", "")
    return False


def _last_tool(last):
    if isinstance(last, str):
        return last.split(" ->")[0].strip()
    return ""


def _last_list(last, key):
    if not isinstance(last, str):
        return None
    k = last.find('"' + key + '": [')
    if k < 0:
        return None
    s = last[k + len(key) + 5:]
    e = s.find("]")
    if e < 0:
        return None
    vals = []
    for p in s[:e].split(","):
        p = p.strip()
        if not p:
            continue
        try:
            vals.append(float(p))
        except ValueError:
            return None
    return vals


def perceive_decide(obs, goal, memory, last):
    """Stage machine: pick the goal-coloured cube and place it on the target N times (N parsed from the goal),
    one act_pick_place per repetition, then press the button. Perception: wrist (fallback front) RGB-D
    back-projected to world; target/button memorised from the first good view."""
    m = dict(memory)
    color, n = _parse_goal(goal)
    f = obs.current
    stage = m.get("stage") or "start"
    done = int(m.get("placed") or 0)
    fails = int(m.get("fails") or 0)
    det = _detect(f, color, near=None)
    if m.get("target") is None and det["target"] is not None:
        m["target"] = det["target"]
    if m.get("button") is None and det["button"] is not None:
        m["button"] = det["button"]
    samples = [list(s) for s in (m.get("tgt_obs") or [])] + _collect_samples(list(obs.frames), 2)
    samples = samples[-200:]
    m["tgt_obs"] = samples
    ref = m.get("tgt_ref")
    lr = _last_list(last, "ref")
    if lr is not None and len(lr) == 9:
        ref = _better_ref(ref, lr)
    model = _safe_fit(samples, ref)
    if model is not None:
        m["moving"] = model["kind"] != "static"
        if model.get("ref") is not None:
            ref = _better_ref(ref, model["ref"])
    m["tgt_ref"] = ref
    tgt, btn = m.get("target"), m.get("button")
    moving = bool(m.get("moving"))
    m["n_required"] = n
    cur_yaw = float(f.tcp[5])
    tool = _last_tool(last)

    # account for the previous action
    if stage == "picking" and tool == "act_pick_place":
        post = ""
        if isinstance(last, str):
            for p in ("paused", "moved", "unclear"):
                if ('"post": "' + p + '"') in last:
                    post = p
        if post == "paused":
            m["pause_seen"] = True
            m["no_pause"] = False
        ok = _last_flag(last, "placed")
        if ok and post == "moved":
            # moving targets seen so far (medium/hard) stop under a correctly placed cube; still moving -> miss.
            # If >= 3 such releases happen without ever seeing a pause, assume this variant never pauses.
            ok = False
            if not m.get("pause_seen"):
                unv = int(m.get("unverified") or 0) + 1
                m["unverified"] = unv
                if unv >= 3:
                    m["pause_seen"] = False
                    m["no_pause"] = True
            if m.get("no_pause"):
                ok = True
                done += int(m.get("unverified") or 0) - 1
                m["unverified"] = 0
        if ok:
            done += 1
        cxy = _last_list(last, "cube_xy")
        if cxy is not None and len(cxy) == 2:
            m["last_cube"] = [cxy[0], cxy[1], 0.04]
        else:
            fails += 1
        stage = "start"
    elif stage == "pressing":
        fails += 1

    act = None
    if done >= n:
        if btn is None:
            m["stage"] = "observing"
            act = {"tool": "act_observe", "args": {}}
        else:
            m["stage"] = "pressing"
            act = {"tool": "act_press", "args": {"x": btn[0] + XOFF, "y": btn[1] + YOFF}}
    else:
        near = m.get("last_cube")
        cube, cyaw = det["cube"], det["cube_yaw"]
        if near is not None:
            d2 = _detect(f, color, near=near)
            if d2["cube"] is not None:
                cube, cyaw = d2["cube"], d2["cube_yaw"]
        if cube is None and stage == "observing" and near is not None and tgt is not None:
            cube, cyaw = near, None
        if cube is None or tgt is None:
            m["stage"] = "observing"
            act = {"tool": "act_observe", "args": {}}
        else:
            m["last_cube"] = cube
            yaw = _choose_yaw(cyaw, cur_yaw)
            m["grasp_yaw"] = yaw
            on_target = (not moving) and float(np.linalg.norm(np.asarray(cube[:2]) - np.asarray(tgt[:2]))) < 0.03
            tz = REPEAT_Z if on_target else (MOVING_Z if moving else HOVER_Z)
            m["stage"] = "picking"
            act = {"tool": "act_pick_place", "args": {
                "cx": cube[0] + XOFF, "cy": cube[1] + YOFF, "yaw": yaw,
                "tx": tgt[0] + XOFF, "ty": tgt[1] + YOFF,
                "travel_z": tz, "samples": samples, "ref": ref}}
    m["placed"] = done
    m["fails"] = fails
    keys = ["stage", "placed", "fails", "n_required", "target", "button", "last_cube", "grasp_yaw", "tgt_obs", "moving",
            "pause_seen", "unverified", "no_pause", "tgt_ref"]
    return {"memory": {k: m.get(k) for k in keys}, "act": act}

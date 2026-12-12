"""Decision logic for PickXtimes (RoboMME-Plus): stage machine, target track memory and ambush planning."""


def _last_has(last, key, value):
    if not isinstance(last, str):
        if isinstance(last, dict):
            return last.get(key) == value
        return False
    s = last.replace(" ", "")
    if isinstance(value, bool):
        return ('"%s":%s' % (key, "true" if value else "false")) in s
    return ('"%s":"%s"' % (key, value)) in s


def _update_track(frames, track, clock):
    """Append target detections ([x, y, clock]) from the frames of the last action; skip near-duplicates."""
    tr = [list(p) for p in (track or [])]
    n = len(frames)
    recent = []
    for i in range(0, n, 2):
        f = frames[i]
        c = _target_reliable(f)
        if c is None:
            continue
        ck = clock + i + 1
        recent.append([c[0], c[1], ck])
        if tr and math.hypot(c[0] - tr[-1][0], c[1] - tr[-1][1]) < 0.003:
            continue
        tr.append([c[0], c[1], ck])
    if len(tr) > TRACK_MAX:
        tr = tr[-TRACK_MAX:]
    return tr, recent


def _track_speed(track):
    sp = []
    for a, b in zip(track[:-1], track[1:]):
        dc = b[2] - a[2]
        dd = math.hypot(b[0] - a[0], b[1] - a[1])
        if 0 < dc <= 6 and 0.002 < dd < 0.06:
            sp.append(dd / dc)
    if len(sp) < 3:
        return None
    return float(np.median(sp))


def _track_extent(track):
    if not track:
        return 0.0
    P = np.asarray(track, dtype=float)[:, :2]
    return float(np.max(np.ptp(P, axis=0)))


def _heading(track, j):
    a = track[max(0, j - 2)]
    b = track[min(len(track) - 1, j + 2)]
    d = np.array([b[0] - a[0], b[1] - a[1]])
    n = float(np.linalg.norm(d))
    return d / n if n > 1e-6 else None


def _seg_times(track, i0, i1, s):
    """Motion time (steps) between consecutive track entries i0..i1; gaps where the target was stopped
    (speed far below s) are converted to distance / s."""
    out = [0.0]
    for k in range(i0 + 1, i1 + 1):
        a, b = track[k - 1], track[k]
        dd = math.hypot(b[0] - a[0], b[1] - a[1])
        dc = b[2] - a[2]
        if dc <= 0 or dd / dc < 0.5 * s:
            dc = dd / s
        out.append(out[-1] + dc)
    return out


def _plan_ambush(track, p0, v0, tcp_xy, now):
    """Choose a point q of the observed target path where the cube waits for the target.
    Returns (q_xy, expected_wait_steps or None, how, seg) where seg lists [x, y, steps until q] of the path
    leading to q (used by act_place to time the release)."""
    s = _track_speed(track) or 0.004
    p0 = np.asarray(p0, dtype=float)
    tcp_xy = np.asarray(tcp_xy, dtype=float)
    h0 = None
    if v0 is not None and float(np.linalg.norm(v0)) > 0.0008:
        h0 = np.asarray(v0) / float(np.linalg.norm(v0))
    N = len(track)
    for j in range(N - 1, -1, -1):
        pj = track[j]
        if now - pj[2] < 30:
            continue
        if math.hypot(pj[0] - p0[0], pj[1] - p0[1]) > 0.025:
            continue
        hj = _heading(track, j)
        if h0 is not None and (hj is None or float(np.dot(hj, h0)) < 0.3):
            continue
        kmax = j
        while kmax + 1 < N and now - track[kmax + 1][2] >= 4:
            kmax += 1
        if kmax <= j:
            continue
        times = _seg_times(track, j, kmax, s)
        for k in range(j + 1, kmax + 1):
            q = np.asarray(track[k][:2], dtype=float)
            if float(np.linalg.norm(q - p0)) < 0.045:
                continue
            eta = times[k - j]
            need = float(np.linalg.norm(q - tcp_xy)) / VR + 14.0
            if eta >= 1.25 * need + 6:
                seg = [[track[i][0], track[i][1], eta - times[i - j]] for i in range(j, k + 1)]
                return [float(q[0]), float(q[1])], eta, "loop", seg
    # loop not closed yet: wait ~30 steps (of path) after the oldest observed point; the target comes back there
    if N >= 4:
        times = _seg_times(track, 0, N - 1, s)
        for k in range(1, N):
            if times[k] >= 30 and float(np.linalg.norm(np.asarray(track[k][:2]) - p0)) > 0.06:
                seg = [[track[i][0], track[i][1], times[k] - times[i]] for i in range(0, k + 1)]
                return [float(track[k][0]), float(track[k][1])], None, "oldest", seg
    v = np.asarray(v0 if v0 is not None else [0.0, 0.0], dtype=float)
    q = p0 + v * 25
    return [float(q[0]), float(q[1])], None, "extrapolate", []


def _recent_velocity(recent):
    if len(recent) < 3:
        return None
    R = np.asarray(recent[-6:], dtype=float)
    t = R[:, 2] - R[:, 2].mean()
    den = float(np.sum(t * t))
    if den < 1e-9:
        return None
    return np.array([float(np.sum(t * (R[:, 0] - R[:, 0].mean())) / den),
                     float(np.sum(t * (R[:, 1] - R[:, 1].mean())) / den)])


def _choose_yaw(cube_yaw, cur):
    if cube_yaw is None or abs(cube_yaw) < 0.12:
        return _wrap90(cur) if abs(_wrap90(cur)) < 0.12 else 0.0
    best = None
    for k in range(-4, 5):
        a = cube_yaw + k * math.pi / 2
        if -math.pi * 0.75 <= a <= math.pi * 0.75:
            if best is None or abs(_ang(a - cur)) < abs(_ang(best - cur)):
                best = a
    return best


def perceive_decide(obs, goal, memory, last):
    """Stage machine: pick the goal-colour cube -> place it on the (possibly moving) target, N times (N from
    the goal text), then press the button. Keeps a track of target positions to plan ambush placements."""
    m = dict(memory)
    color, n = _parse_goal(goal)
    frames = list(obs.frames)
    f = obs.current
    clock = int(m.get("clock") or 0)
    track, recent = _update_track(frames, m.get("track"), clock)
    clock = clock + len(frames)
    stage = m.get("stage") or "start"
    done = int(m.get("placed") or 0)
    fails = int(m.get("fails") or 0)
    presses = int(m.get("presses") or 0)
    mode = m.get("mode") or "unknown"
    if _track_extent(track) > 0.04:
        mode = "moving"
    elif mode == "unknown" and clock > 60 and len(recent) >= 5 and _track_extent(track) < 0.008:
        mode = "static"
    tgt_now = _target_reliable(f)          # whole disc visible; partial views (arm occlusion) are biased
    tgt = tgt_now
    if mode != "moving" and track:
        T = np.asarray(track, dtype=float)
        tgt = [float(np.median(T[:, 0])), float(np.median(T[:, 1]))]   # static: robust over all views
    if tgt is None and track:
        tgt = [float(track[-1][0]), float(track[-1][1])]
    if tgt is None:
        tgt = m.get("target")
    if tgt is None:
        tgt, _ = _detect_target(f)
    btn = m.get("button") or _detect_button(f)   # first estimate, made from a high viewpoint
    cur_yaw = float(f.tcp[5])
    fw = float(np.sum(np.asarray(f.fingers, dtype=float)))
    act = None

    if stage == "picking":
        if fw > 0.01:
            stage = "carry"
        else:
            fails += 1
            stage = "start"
    elif stage == "placing":
        if _last_has(last, "released", False) and fw > 0.01:
            stage = "carry"
        elif _last_has(last, "placed", "yes"):
            done += 1
            stage = "start"
        elif _last_has(last, "placed", "no"):
            fails += 1
            stage = "start"
        else:
            # unknown: judge from the current view; without contrary evidence trust the planned release
            cube, _ = _detect_cube(f, color)
            if cube is not None and tgt_now is not None and math.hypot(cube[0] - tgt_now[0], cube[1] - tgt_now[1]) > 0.045:
                fails += 1
            else:
                done += 1
            stage = "start"
    elif stage == "pressing":
        presses += 1

    if stage == "carry":
        yaw = float(m.get("grasp_yaw") if m.get("grasp_yaw") is not None else cur_yaw)
        v0 = _recent_velocity(recent)
        if mode == "moving" and tgt is not None:
            p0 = recent[-1][:2] if recent else tgt
            q, eta, how, seg = _plan_ambush(track, p0, v0, [f.tcp[0] - XOFF, f.tcp[1] - YOFF], clock)
            print("PLAN p0=%s v0=%s q=%s eta=%s how=%s track=%d" % ([round(v, 3) for v in p0],
                  None if v0 is None else [round(float(v), 4) for v in v0], [round(v, 3) for v in q],
                  None if eta is None else round(eta, 1), how, len(track)))
            seg = [[round(float(a), 4), round(float(b), 4), round(float(c), 1)] for a, b, c in seg[-80:]]
            m["stage"] = "placing"
            act = {"tool": "act_place", "args": {"x": q[0] + XOFF, "y": q[1] + YOFF, "yaw": yaw,
                                                 "color": color, "moving": True, "seg": seg}}
        elif tgt is not None:
            m["stage"] = "placing"
            act = {"tool": "act_place", "args": {"x": tgt[0] + XOFF, "y": tgt[1] + YOFF, "yaw": yaw,
                                                 "color": color, "moving": False}}
        else:
            m["stage"] = "picking"   # still holding: next decision re-enters carry
            act = {"tool": "act_observe", "args": {"grip": -1.0}}

    if act is None and stage == "pressing":
        if btn is not None and presses < 4:
            m["stage"] = "pressing"
            act = {"tool": "act_press", "args": {"x": btn[0] + XOFF, "y": btn[1] + YOFF}}
        else:
            m["stage"] = "start"
            act = {"tool": "act_observe", "args": {}}
    if act is None:
        if done >= n:
            if btn is None:
                m["stage"] = "start"
                act = {"tool": "act_observe", "args": {}}
            else:
                m["stage"] = "pressing"
                act = {"tool": "act_press", "args": {"x": btn[0] + XOFF, "y": btn[1] + YOFF}}
        else:
            near = m.get("cube")
            cube, cyaw = _detect_cube(f, color, near=near)
            if cube is None and near is not None:
                cube, cyaw = _detect_cube(f, color)
            if cube is None:
                m["stage"] = "start"
                act = {"tool": "act_observe", "args": {}}
            else:
                m["cube"] = cube
                yaw = _choose_yaw(cyaw, cur_yaw)
                m["grasp_yaw"] = yaw
                m["stage"] = "picking"
                act = {"tool": "act_pick", "args": {"x": cube[0] + XOFF, "y": cube[1] + YOFF, "yaw": yaw}}
    print("DECIDE clock=%d stage_in=%s placed=%d fails=%d mode=%s tgt=%s tcpz=%.3f fw=%.3f -> %s %s | last=%s" % (
        clock, stage, done, fails, mode, None if tgt is None else [round(v, 3) for v in tgt], float(f.tcp[2]), fw,
        act["tool"], {k: (round(v, 3) if isinstance(v, float) else v) for k, v in act["args"].items() if k != "seg"},
        str(last)[:300]))
    m["placed"] = done
    m["fails"] = fails
    m["presses"] = presses
    m["n_required"] = n
    m["color"] = color
    m["target"] = tgt
    m["button"] = btn
    m["clock"] = clock
    m["track"] = track
    m["mode"] = mode
    return {"memory": {k: m.get(k) for k in MEM_KEYS}, "act": act}

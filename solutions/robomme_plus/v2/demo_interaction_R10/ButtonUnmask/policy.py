"""ButtonUnmask (RoboMME-Plus) policy.

Scene facts learned from demos 0-2: coloured cubes are revealed in timed waves
(about every 44 frames) and each wave is then covered by white containers; a tall
grey pillar may block / later slide in front of the front camera. The wrist camera
at the start pose (TCP z~0.52) sees the whole table top-down, so the policy first
holds that pose and records every coloured cube it sees (both cameras), waits until
no new cube has appeared for a while, then presses the button and lifts the
containers covering the goal-coloured cubes in goal order (putting back all but
the final one).
"""

COLORS = ("red", "green", "blue", "yellow", "orange", "purple")
BIN_TOP_LO = 0.064
BIN_TOP_HI = 0.085
BIN_RADIUS = 0.027
GRASP_Z = 0.062
HOVER_Z = 0.20
PRESS_HOVER_Z = 0.15
PRESS_Z = 0.007
FRONT_DX = -0.004          # front-camera cube centroids sit ~4 mm +x of wrist ones
MERGE_R = 0.035
DEFAULT_BUTTON = [-0.17, 0.0]
EARLY_PRESS = True         # press right after wave 1 has been seen from high (R006: accepted)


def _cloud(depth, K, E):
    """Back-project an aligned optical-axis depth image (mm) to world XYZ (H,W,3)."""
    H, W = depth.shape
    v, u = np.mgrid[0:H, 0:W]
    z = depth.astype(float) / 1000.0
    x = (u + 0.5 - K[0][2]) / K[0][0] * z
    y = (v + 0.5 - K[1][2]) / K[1][1] * z
    pc = np.stack([x, y, z], -1)
    E = np.asarray(E, dtype=float)
    pw = (pc - E[:, 3]) @ E[:, :3]
    return pw, z > 0


def _classify(rgb):
    """Per-pixel colour label: 0 none, 1.. index+1 into COLORS (hue ratio rules, shading tolerant)."""
    a = rgb.astype(float)
    R, G, B = a[..., 0], a[..., 1], a[..., 2]
    M = np.maximum(np.maximum(R, G), B) + 1e-6
    r, g, b = R / M, G / M, B / M
    ok = M >= 90
    lab = np.zeros(R.shape, dtype=int)
    lab[ok & (r > 0.999) & (g < 0.35) & (b < 0.35)] = 1
    lab[ok & (g > 0.999) & (r < 0.35) & (b < 0.35)] = 2
    lab[ok & (b > 0.999) & (r < 0.35) & (g < 0.35)] = 3
    lab[ok & (r > 0.8) & (g > 0.8) & (b < 0.3)] = 4
    lab[ok & (r > 0.999) & (g >= 0.45) & (g <= 0.8) & (b < 0.22)] = 5
    lab[ok & (b > 0.999) & (r > 0.6) & (g < 0.55)] = 6
    return lab


def _greedy_clusters(xy, r, min_n):
    """Simple mean-shift style clustering of 2-D points; returns list of index arrays."""
    out = []
    idx = np.arange(len(xy))
    while len(idx) >= min_n:
        c = xy[idx[0]]
        for _ in range(4):
            d = np.linalg.norm(xy[idx] - c, axis=1)
            sel = idx[d < r]
            if len(sel) == 0:
                break
            c = xy[sel].mean(0)
        d = np.linalg.norm(xy[idx] - c, axis=1)
        sel = idx[d < r]
        if len(sel) == 0:
            sel = idx[:1]
        if len(sel) >= min_n:
            out.append(sel)
        idx = np.setdiff1d(idx, sel)
    return out


def _cam_cubes(rgb, depth, K, E, cam):
    """Coloured cube detections [colour, x, y, npix, cam] from one camera image."""
    P, ok = _cloud(depth, K, E)
    lab = _classify(rgb)
    m = ok & (lab > 0) & (P[..., 2] > 0.008) & (P[..., 2] < 0.06) \
        & (P[..., 0] > -0.35) & (P[..., 0] < 0.3) & (np.abs(P[..., 1]) < 0.5)
    out = []
    if int(m.sum()) < 3:
        return out
    pts = P[m]
    labs = lab[m]
    for k in range(1, len(COLORS) + 1):
        q = pts[labs == k]
        if len(q) < 3:
            continue
        for sel in _greedy_clusters(q[:, :2], 0.03, 3):
            s = q[sel]
            top = s[s[:, 2] > s[:, 2].max() - 0.006]
            if len(top) < 2:
                top = s
            x, y = float(top[:, 0].mean()), float(top[:, 1].mean())
            if cam == "front":
                x += FRONT_DX
            out.append([COLORS[k - 1], x, y, int(len(sel)), cam])
    return out


def _frame_cubes(fr):
    out = []
    if hasattr(fr, "wrist_rgb") and hasattr(fr, "wrist_depth"):
        out += _cam_cubes(fr.wrist_rgb, fr.wrist_depth, fr.wrist_K, fr.wrist_extrinsic, "wrist")
    if hasattr(fr, "front_rgb") and hasattr(fr, "front_depth"):
        out += _cam_cubes(fr.front_rgb, fr.front_depth, fr.front_K, fr.front_extrinsic, "front")
    return out


def _merge_sightings(cubes, dets):
    """cubes: list of [colour, x, y, weight]. Wrist detections weigh more than front ones."""
    cubes = [list(c) for c in (cubes or [])]
    for col, x, y, n, cam in dets:
        w = 1.0 if cam == "wrist" else 0.3
        if n < 6:
            w *= 0.3
        best = None
        for i, c in enumerate(cubes):
            if c[0] != col:
                continue
            d = math.hypot(c[1] - x, c[2] - y)
            if d < MERGE_R and (best is None or d < best[0]):
                best = (d, i)
        if best is None:
            cubes.append([col, x, y, w])
        else:
            c = cubes[best[1]]
            tw = c[3] + w
            c[1] = (c[1] * c[3] + x * w) / tw
            c[2] = (c[2] * c[3] + y * w) / tw
            c[3] = min(tw, 200.0)
    return cubes


def _detect_button(fr):
    """Button cap centre (top z~0.033) from the wrist view (preferred) or front view."""
    for cam in ("wrist", "front"):
        if not hasattr(fr, cam + "_depth"):
            continue
        P, ok = _cloud(getattr(fr, cam + "_depth"), getattr(fr, cam + "_K"),
                       getattr(fr, cam + "_extrinsic"))
        m = ok & (P[..., 2] > 0.005) & (P[..., 2] < 0.045) & (P[..., 0] > -0.33) \
            & (P[..., 0] < -0.05) & (np.abs(P[..., 1]) < 0.25)
        q = P[m]
        if len(q) < 30:
            continue
        cap = q[(q[:, 2] > 0.026) & (q[:, 2] < 0.04)]
        if len(cap) < 15:
            continue
        cl = _greedy_clusters(cap[:, :2], 0.03, 10)
        if not cl:
            continue
        cl = sorted(cl, key=lambda s: -len(s))
        c = cap[cl[0]][:, :2].mean(0)
        return [float(c[0]), float(c[1])]
    return None


def _rect_angle(xy):
    """Yaw (rad, in [-pi/4, pi/4)) of the minimum-area square fitting the points."""
    c = xy.mean(0)
    best = None
    for deg in range(0, 90):
        a = math.radians(deg)
        ca, sa = math.cos(a), math.sin(a)
        p0 = (xy[:, 0] - c[0]) * ca + (xy[:, 1] - c[1]) * sa
        p1 = -(xy[:, 0] - c[0]) * sa + (xy[:, 1] - c[1]) * ca
        e0 = np.percentile(p0, 97) - np.percentile(p0, 3)
        e1 = np.percentile(p1, 97) - np.percentile(p1, 3)
        area = e0 * e1
        if best is None or area < best[0]:
            best = (area, a)
    a = best[1]
    if a >= math.pi / 4:
        a -= math.pi / 2
    return a


def _bin_from_cloud(P, ok, guess, min_pts):
    """Mean-shift on container-top points around guess; returns (xy, yaw, npts) or None."""
    m = ok & (P[..., 2] > BIN_TOP_LO) & (P[..., 2] < BIN_TOP_HI)
    pts = P[m][:, :2]
    if len(pts) < min_pts:
        return None
    c = np.array(guess, dtype=float)
    for radius in (0.035, 0.03, BIN_RADIUS, BIN_RADIUS, BIN_RADIUS):
        sel = pts[np.linalg.norm(pts - c, axis=1) < radius]
        if len(sel) < min_pts:
            return None
        c = sel.mean(0)
    sel = pts[np.linalg.norm(pts - c, axis=1) < BIN_RADIUS]
    return [float(c[0]), float(c[1])], _rect_angle(sel), int(len(sel))


def _bin_wrist(frame, guess):
    P, ok = _cloud(frame.wrist_depth, frame.wrist_K, frame.wrist_extrinsic)
    return _bin_from_cloud(P, ok, guess, 120)


def _bin_front(frame, guess):
    P, ok = _cloud(frame.front_depth, frame.front_K, frame.front_extrinsic)
    return _bin_from_cloud(P, ok, guess, 25)


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _move(robot, target, grip, step=0.012, rstep=0.08, settle=25, tol=0.004):
    """Interpolate the TCP to target [x,y,z,yaw] (roll=pi, pitch=0), then settle."""
    f = robot.now()
    cur = np.array(f.tcp[:3], dtype=float)
    yaw0 = float(f.tcp[5])
    tgt = np.array(target[:3], dtype=float)
    dyaw = _wrap(float(target[3]) - yaw0)
    n = int(max(1, math.ceil(max(np.linalg.norm(tgt - cur) / step, abs(dyaw) / rstep))))
    for i in range(1, n + 1):
        s = i / n
        p = cur + (tgt - cur) * s
        robot.step(p[0], p[1], p[2], math.pi, 0.0, yaw0 + dyaw * s, grip)
    for _ in range(settle):
        f = robot.now()
        err = np.linalg.norm(np.array(f.tcp[:3]) - tgt)
        if err < tol and abs(_wrap(float(f.tcp[5]) - float(target[3]))) < 0.03:
            break
        robot.step(tgt[0], tgt[1], tgt[2], math.pi, 0.0, float(target[3]), grip)
    return robot.now()


def _hold(robot, grip, n):
    f = robot.now()
    t = f.tcp
    for _ in range(n):
        robot.step(t[0], t[1], t[2], math.pi, 0.0, t[5], grip)
    return robot.now()


def _parse_goal(goal):
    """Ordered pick list [[colour, all_flag], ...] from the instruction text."""
    g = (goal or "").lower().replace(";", ",")
    k = g.find("button")
    if k >= 0:
        g = g[k + 6:]
    for sep in (" followed by ", " and finally ", " finally ", " and then ", " then ", " after that "):
        g = g.replace(sep, ",")
    items = []
    for seg in g.split(","):
        best = None
        for c in COLORS:
            j = seg.find(c)
            if j >= 0 and (best is None or j < best[0]):
                best = (j, c)
        if best is None:
            continue
        allf = (" all " in (" " + seg + " ")) or (best[1] + " cubes" in seg) or ("every" in seg)
        items.append([best[1], bool(allf)])
    return items


def _visible_count(fr):
    """Number of coloured above-table pixels in the wrist+front views (cheap activity signal)."""
    n = 0
    for cam in ("wrist", "front"):
        if not hasattr(fr, cam + "_depth"):
            continue
        P, ok = _cloud(getattr(fr, cam + "_depth"), getattr(fr, cam + "_K"),
                       getattr(fr, cam + "_extrinsic"))
        lab = _classify(getattr(fr, cam + "_rgb"))
        m = ok & (lab > 0) & (P[..., 2] > 0.008) & (P[..., 2] < 0.06) \
            & (P[..., 0] > -0.35) & (P[..., 0] < 0.3) & (np.abs(P[..., 1]) < 0.5)
        n += int(m.sum())
    return n


def act_watch(robot, quiet=40, max_steps=280, prior_quiet=0, prior_seen=False):
    """Hold the current (high) pose with open gripper while the cube waves are revealed
    and covered. Returns once cubes have been seen and no coloured cube has been visible for
    `quiet` consecutive steps (or after max_steps). Frames are analysed by perceive_decide."""
    seen = bool(prior_seen)
    q = int(prior_quiet)
    f = robot.now()
    t = [float(v) for v in f.tcp]
    steps = 0
    for _ in range(int(max_steps)):
        robot.step(t[0], t[1], t[2], math.pi, 0.0, t[5], 1.0)
        steps += 1
        if steps % 2 == 0 or steps < 4:
            n = _visible_count(robot.now())
            if n >= 6:
                seen = True
                q = 0
            else:
                q += 2 if steps >= 4 else 1
        if seen and q >= quiet:
            break
        if (not seen) and steps >= 150:
            break
    return {"watched_steps": steps, "seen": seen, "quiet": q}


def _fstep(f, default):
    v = getattr(f, "step", None)
    try:
        return int(v)
    except (TypeError, ValueError):
        return int(default)


def act_watch_press(robot, bx, by, obs_z=0.36, wait_z=0.33, deadline_step=60, early=False):
    """Timed opening: move above the button (bx,by) at obs_z (wrist still sees the whole table),
    watch reveal wave 1 appear and get covered, wait for wave 2 to appear (or until env step
    `deadline_step`), then dive down and press the button (it must be pressed before the
    wave-2 cover at ~step 88 or the episode fails), and rise back to obs_z (gripper open)."""
    f = robot.now()
    s0 = _fstep(f, 0)
    count = 0
    _move(robot, [bx, by, obs_z, 0.0], 1.0, step=0.014, settle=3, tol=0.01)
    count = len(robot.frames())
    seen1, cover1, seen2 = False, False, False
    zero_run, s2 = 0, 0
    t_seen1 = t_cover1 = t_seen2 = -1
    for fr in robot.frames():
        n = _visible_count(fr)
        if n >= 6 and not seen1:
            seen1, t_seen1 = True, _fstep(fr, s0)
    reason = "deadline"
    hold_z = obs_z
    for _ in range(200):
        f = robot.now()
        st = _fstep(f, s0 + count)
        n = _visible_count(f)
        if not seen1:
            if n >= 6:
                seen1, t_seen1 = True, st
        elif early:
            s2 += 1
            if s2 >= 3:
                reason = "early"
                break
        elif not cover1:
            zero_run = zero_run + 1 if n < 6 else 0
            if zero_run >= 3:
                cover1, t_cover1 = True, st
                hold_z = wait_z
        elif not seen2:
            if n >= 6:
                s2 += 1
                if s2 >= 2:
                    seen2, t_seen2 = True, st
                    reason = "wave2"
                    break
        if st >= (min(deadline_step, 40) if early else deadline_step):
            break
        cz = float(robot.now().tcp[2])
        tz = hold_z if abs(cz - hold_z) < 0.01 else cz + max(-0.01, min(0.01, hold_z - cz))
        robot.step(bx, by, tz, math.pi, 0.0, 0.0, 1.0)
        count += 1
    press_start = _fstep(robot.now(), s0 + count)
    # dive: fast in free space, slower near the button, gripper closed
    z = float(robot.now().tcp[2])
    while z > 0.065:
        z = max(0.065, z - 0.022)
        robot.step(bx, by, z, math.pi, 0.0, 0.0, -1.0)
    last_z = float(robot.now().tcp[2])
    stall = 0
    for _ in range(40):
        z = max(PRESS_Z, z - 0.008)
        f = robot.step(bx, by, z, math.pi, 0.0, 0.0, -1.0)
        tz = float(f.tcp[2])
        if tz < 0.035 and abs(tz - last_z) < 0.0012:
            stall += 1
        else:
            stall = 0
        last_z = tz
        if stall >= 2 or tz < 0.022:
            break
    _hold(robot, -1.0, 3)
    bottom = float(robot.now().tcp[2])
    bottom_step = _fstep(robot.now(), 0)
    z = float(robot.now().tcp[2])
    while z < obs_z - 1e-6:
        z = min(obs_z, z + 0.02)
        robot.step(bx, by, z, math.pi, 0.0, 0.0, -1.0 if z < 0.1 else 1.0)
    _hold(robot, 1.0, 3)
    return {"pressed": True, "bottom_z": round(bottom, 4), "bottom_step": bottom_step,
            "press_start": press_start, "reason": reason, "t_seen1": t_seen1,
            "t_cover1": t_cover1, "t_seen2": t_seen2}


def act_press_button(robot, x, y):
    """Close the gripper above the button cap centre (x,y), push down until blocked, rise again."""
    yaw = 0.0
    px, py = float(x), float(y)
    f = robot.now()
    if f.tcp[2] > PRESS_HOVER_Z + 0.05:
        _move(robot, [px, py, PRESS_HOVER_Z, yaw], 1.0, step=0.014, settle=15)
    else:
        _move(robot, [px, py, PRESS_HOVER_Z, yaw], 1.0, settle=15)
    _hold(robot, -1.0, 6)
    last_z = float(robot.now().tcp[2])
    stall = 0
    z = last_z
    for _ in range(80):
        z = max(PRESS_Z, z - 0.007)
        f = robot.step(px, py, z, math.pi, 0.0, yaw, -1.0)
        tz = float(f.tcp[2])
        if tz < 0.035 and abs(tz - last_z) < 0.0012:
            stall += 1
        else:
            stall = 0
        last_z = tz
        if stall >= 3 or (z <= PRESS_Z and tz < 0.026):
            break
    _hold(robot, -1.0, 4)
    bottom = float(robot.now().tcp[2])
    _move(robot, [px, py, PRESS_HOVER_Z, yaw], -1.0, step=0.012, settle=5)
    return {"pressed": True, "bottom_z": round(bottom, 4)}


def act_pick_container(robot, x, y, put_back=False):
    """Lift the container covering world point (x,y) (the memorised cube position).
    Hovers at z=0.2, refines container centre/yaw with the wrist depth view, descends,
    grasps and lifts. put_back=True lowers it again and releases (non-final targets)."""
    guess = [float(x), float(y)]
    xy, yaw, src = list(guess), 0.0, "cube"
    est = _bin_front(robot.now(), guess)
    if est is not None and np.linalg.norm(np.array(est[0]) - np.array(guess)) < 0.025:
        xy, yaw, src = [est[0][0] - 0.003, est[0][1]], est[1], "front"
    f = robot.now()
    tz = HOVER_Z
    if f.tcp[2] < HOVER_Z - 0.03:
        _move(robot, [f.tcp[0], f.tcp[1], HOVER_Z, f.tcp[5]], 1.0, settle=3)
    _move(robot, [xy[0], xy[1], tz, yaw], 1.0, step=0.014, settle=20)
    for _ in range(2):
        w = _bin_wrist(robot.now(), xy)
        if w is None or np.linalg.norm(np.array(w[0]) - np.array(guess)) > 0.03:
            break
        moved = math.hypot(w[0][0] - xy[0], w[0][1] - xy[1])
        xy, yaw, src = w[0], w[1], "wrist"
        _move(robot, [xy[0], xy[1], tz, yaw], 1.0, settle=10)
        if moved < 0.002:
            break
    gx, gy = xy[0], xy[1]
    _move(robot, [gx, gy, GRASP_Z + 0.04, yaw], 1.0, step=0.012, settle=3)
    _move(robot, [gx, gy, GRASP_Z, yaw], 1.0, step=0.006, settle=15)
    f = _hold(robot, -1.0, 10)
    width = float(np.sum(f.fingers))
    held = width > 0.01
    _move(robot, [gx, gy, HOVER_Z, yaw], -1.0, step=0.01, settle=5)
    f = robot.now()
    width2 = float(np.sum(f.fingers))
    held = held and width2 > 0.01
    if put_back and held:
        _move(robot, [gx, gy, GRASP_Z + 0.008, yaw], -1.0, step=0.01, settle=8)
        _hold(robot, 1.0, 8)
        _move(robot, [gx, gy, HOVER_Z, yaw], 1.0, step=0.012, settle=3)
    elif not held:
        _hold(robot, 1.0, 6)
    return {"held": bool(held), "finger_width": round(width2, 4),
            "xy": [round(xy[0], 4), round(xy[1], 4)], "yaw": round(yaw, 3), "source": src}


def act_observe(robot):
    """Hold the current pose with an open gripper for a few steps."""
    _hold(robot, 1.0, 5)
    return {"observed": True}


def _targets_to_points(items, cubes):
    """Expand goal items into an ordered list of [colour, x, y] points to pick."""
    pts = []
    wmax = max([c[3] for c in cubes] + [1.0])
    thr = max(1.5, 0.15 * wmax)
    for col, allf in items:
        cand = [c for c in cubes if c[0] == col and c[3] >= thr]
        if not cand:
            cand = [c for c in cubes if c[0] == col]
        if not cand:
            pts.append([col, None, None])
            continue
        cand = sorted(cand, key=lambda c: -c[3])
        if allf:
            for c in cand:
                pts.append([col, round(c[1], 4), round(c[2], 4)])
        else:
            c = cand[0]
            pts.append([col, round(c[1], 4), round(c[2], 4)])
    return pts


def _order_all_groups(pts, start):
    """Within consecutive same-colour 'all' groups, visit nearest-first."""
    out = []
    i = 0
    cur = list(start)
    while i < len(pts):
        j = i
        while j < len(pts) and pts[j][0] == pts[i][0] and pts[j][1] is not None:
            j += 1
        grp = pts[i:j] if j > i else [pts[i]]
        if j == i:
            j = i + 1
        rem = list(grp)
        while rem:
            if rem[0][1] is None:
                out.append(rem.pop(0))
                continue
            k = int(np.argmin([math.hypot(p[1] - cur[0], p[2] - cur[1]) for p in rem]))
            p = rem.pop(k)
            out.append(p)
            cur = [p[1], p[2]]
        i = j
    return out


def _unexplained_bins(fr, cubes):
    """Container-top centres (wrist+front depth) not explained by any memorised cube sighting."""
    pts = []
    for cam in ("wrist", "front"):
        if not hasattr(fr, cam + "_depth"):
            continue
        P, ok = _cloud(getattr(fr, cam + "_depth"), getattr(fr, cam + "_K"),
                       getattr(fr, cam + "_extrinsic"))
        m = ok & (P[..., 2] > BIN_TOP_LO) & (P[..., 2] < BIN_TOP_HI) & (P[..., 0] > -0.3) \
            & (P[..., 0] < 0.17) & (np.abs(P[..., 1]) < 0.45)
        q = P[m][:, :2]
        if len(q) > 3000:
            q = q[::int(len(q) // 3000 + 1)]
        pts.append(q)
    if not pts:
        return []
    q = np.concatenate(pts, 0)
    out = []
    for sel in _greedy_clusters(q, BIN_RADIUS, 25):
        c = q[sel].mean(0)
        if all(math.hypot(c[0] - k[1], c[1] - k[2]) > 0.03 for k in cubes):
            out.append([float(c[0]), float(c[1])])
    return out


def _num_after(text, key):
    """Number following '"key": ' in a tool-result string, or None."""
    if not isinstance(text, str):
        return None
    k = text.find('"' + key + '": ')
    if k < 0:
        return None
    j = k + len(key) + 4
    e = j
    while e < len(text) and (text[e].isdigit() or text[e] in "-.e"):
        e += 1
    try:
        return float(text[j:e])
    except ValueError:
        return None


def perceive_decide(obs, goal, memory, last):
    """Stages: watch (accumulate cube sightings at the high start pose until the waves are
    over) -> press the button -> pick each goal container in order (put back all but the
    last), retrying a missed grasp up to twice."""
    names = ("stage", "items", "cubes", "button", "plan", "next_index", "retries",
             "quiet", "seen", "watch_steps", "notes")
    mem = dict(memory)
    for k in names:
        mem.setdefault(k, None)
    if mem["items"] is None:
        mem["items"] = _parse_goal(goal)
    first = mem["stage"] is None
    if mem["stage"] is None:
        mem["stage"] = "watch"
        mem["cubes"] = []
        mem["quiet"] = 0
        mem["seen"] = False
        mem["watch_steps"] = 0
        mem["next_index"] = 0
        mem["retries"] = 0
    frames = list(obs.frames)
    print("[decide] stage=%s step=%s last=%s" % (mem["stage"], getattr(frames[-1], "step", "?"),
                                                str(last)[:400]))
    if mem["button"] is None:
        for fr in frames[:3] + [frames[-1]]:
            b = _detect_button(fr)
            if b is not None:
                mem["button"] = b
                break
    if first:
        b = mem["button"] or DEFAULT_BUTTON
        for fr in frames:
            mem["cubes"] = _merge_sightings(mem["cubes"], _frame_cubes(fr))
        return {"memory": mem, "act": {"tool": "act_watch_press",
                                       "args": {"bx": float(b[0]), "by": float(b[1]),
                                                "early": EARLY_PRESS}}}
    if mem["stage"] == "watch":
        cubes = mem["cubes"] or []
        sel = frames[::2] if len(frames) > 4 else frames
        q = int(mem["quiet"] or 0)
        for fr in sel:
            d = _frame_cubes(fr)
            cubes = _merge_sightings(cubes, d)
            if sum(x[3] for x in d) >= 6:
                q = 0
                mem["seen"] = True
            else:
                q += 2 if len(frames) > 4 else 1
        mem["cubes"] = cubes
        mem["quiet"] = q
        if _num_after(last, "bottom_z") is not None:
            mem["notes"] = "press: " + str(last)[:300]
        ws = _num_after(last, "watched_steps")
        if ws is not None:
            mem["watch_steps"] = int(mem["watch_steps"] or 0) + int(ws)
        aq = _num_after(last, "quiet") if ws is not None else None
        done = (mem["seen"] and (q >= 40 or (aq is not None and aq >= 40))) or \
            int(mem["watch_steps"] or 0) >= 420
        if ws is not None and not mem["seen"] and int(mem["watch_steps"] or 0) >= 150:
            done = True
        if not done:
            return {"memory": mem, "act": {"tool": "act_watch", "args": {
                "quiet": 40, "max_steps": 280, "prior_quiet": int(q), "prior_seen": bool(mem["seen"])}}}
        mem["stage"] = "plan"
    if mem["stage"] == "plan":
        mem["stage"] = "pick"
        pts = _targets_to_points(mem["items"] or [], mem["cubes"] or [])
        b = mem["button"] or DEFAULT_BUTTON
        if any(p[1] is None for p in pts):
            spare = _unexplained_bins(frames[-1], mem["cubes"] or [])
            for p in pts:
                if p[1] is None and spare:
                    k = int(np.argmin([math.hypot(c[0] - b[0], c[1] - b[1]) for c in spare]))
                    c = spare.pop(k)
                    p[1], p[2] = round(c[0], 4), round(c[1], 4)
                    p[0] = p[0] + "?"
        mem["plan"] = _order_all_groups(pts, b)
        mem["next_index"] = 0
        mem["retries"] = 0
        mem["notes"] = (mem["notes"] or "")[:300] + " | cubes seen: " + ", ".join(
            c[0] + "@(%.3f,%.3f)w%.1f" % (c[1], c[2], c[3]) for c in (mem["cubes"] or []))
        last = None
        print("[plan] " + str(mem["plan"]) + " " + str(mem["notes"])[:600])
    plan = mem["plan"] or []
    i = int(mem["next_index"] or 0)
    lt = str(last) if last is not None else ""
    if "held" in lt and "finger_width" in lt:
        if ('"held": true' in lt) or ("'held': True" in lt):
            i += 1
            mem["retries"] = 0
        else:
            mem["retries"] = int(mem["retries"] or 0) + 1
            if mem["retries"] > 2:
                i += 1
                mem["retries"] = 0
        mem["next_index"] = i
    if i >= len(plan):
        mem["notes"] = (mem["notes"] or "")[:400] + " | all targets attempted"
        return {"memory": mem, "act": {"tool": "act_observe", "args": {}}}
    col, px, py = plan[i]
    if px is None:
        known = [c for c in (mem["cubes"] or [])]
        if known:
            px, py = known[0][1], known[0][2]
        else:
            px, py = 0.0, 0.0
    put_back = i < len(plan) - 1
    return {"memory": mem, "act": {"tool": "act_pick_container",
                                   "args": {"x": float(px), "y": float(py), "put_back": bool(put_back)}}}

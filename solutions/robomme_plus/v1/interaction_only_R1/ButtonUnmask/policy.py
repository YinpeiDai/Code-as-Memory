"""ButtonUnmask (RoboMME-Plus) policy.

Observed in training (R001): cubes are revealed and then covered by containers in
several timed waves DURING execution (not only in the reset video), e.g. wave 1 at
step ~12 covered at ~44, wave 2 at ~56 covered at ~88, with distractor colours.
Strategy: hold still at the start pose (arm out of the front view) until the scene
is quiet, memorising every coloured cube seen in every frame; press the button;
observe again from the start pose; then lift the goal containers in order."""

COLORS = ("red", "orange", "yellow", "green", "cyan", "blue", "purple", "pink",
          "white", "grey", "gray", "black", "brown")
HUE_CLASSES = (("red", -15, 15), ("orange", 15, 50), ("yellow", 50, 75), ("green", 75, 165),
               ("cyan", 165, 200), ("blue", 200, 260), ("purple", 260, 300), ("pink", 300, 345))
BIN_TOP_LO = 0.066          # container top surface is at z~0.073 m
BIN_TOP_HI = 0.09
BIN_RADIUS = 0.028
GRASP_DX = -0.0085
PRESS_DX = -0.0125
GRASP_Z = 0.063
HOVER_Z = 0.20
PRESS_HOVER_Z = 0.15
PRESS_Z = 0.010
DEFAULT_BUTTON = [-0.185, -0.019]
CUBE_Z_LO = 0.012
CUBE_Z_HI = 0.05
MERGE_DIST = 0.03


def _cloud(depth, K, E):
    """Back-project an aligned optical-axis depth image to world XYZ (H,W,3) and validity mask."""
    H, W = depth.shape
    v, u = np.mgrid[0:H, 0:W]
    z = depth.astype(float) / 1000.0
    x = (u + 0.5 - K[0][2]) / K[0][0] * z
    y = (v + 0.5 - K[1][2]) / K[1][1] * z
    pc = np.stack([x, y, z], -1)
    E = np.asarray(E, dtype=float)
    pw = (pc - E[:, 3]) @ E[:, :3]
    return pw, z > 0


def _hue_sat(rgb):
    c = rgb.astype(float) / 255.0
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    mx = c.max(-1)
    mn = c.min(-1)
    d = mx - mn
    dd = np.where(d > 1e-6, d, 1.0)
    h = np.where(mx == r, ((g - b) / dd) % 6.0, np.where(mx == g, (b - r) / dd + 2.0, (r - g) / dd + 4.0)) * 60.0
    h = np.where(h > 345, h - 360, h)
    s = np.where(mx > 1e-6, d / np.where(mx > 1e-6, mx, 1.0), 0.0)
    return h, s, mx


def _clusters(q, rad=0.03, min_pts=6):
    """Greedy mean-shift clusters of Nx3 points in xy; returns list of (centre_xy, member_points)."""
    out = []
    rem = q
    while len(rem) >= min_pts:
        c = rem[0, :2]
        for _ in range(6):
            s = np.linalg.norm(rem[:, :2] - c, axis=1) < rad
            c = rem[s, :2].mean(0)
        s = np.linalg.norm(rem[:, :2] - c, axis=1) < rad
        if int(s.sum()) >= min_pts:
            out.append((c, rem[s]))
        else:
            s[0] = True
        rem = rem[~s]
    return out


def _detect_cubes(frame, want_white=False, button=None):
    """List of [colour, x, y, npts] for uncovered coloured cubes in the front view."""
    P, ok = _cloud(frame.front_depth, frame.front_K, frame.front_extrinsic)
    zz = P[..., 2]
    base = ok & (zz > CUBE_Z_LO) & (zz < CUBE_Z_HI) & (P[..., 0] > -0.45) & (P[..., 0] < 0.35) \
        & (np.abs(P[..., 1]) < 0.4)
    h, s, v = _hue_sat(frame.front_rgb)
    out = []
    satm = base & (s > 0.45) & (v > 0.25)
    for name, lo, hi in HUE_CLASSES:
        m = satm & (h >= lo) & (h < hi)
        if int(m.sum()) < 6:
            continue
        for c, pts in _clusters(P[m]):
            top = pts[pts[:, 2] > pts[:, 2].max() - 0.008]
            cc = top[:, :2].mean(0) if len(top) >= 4 else c
            out.append([name, float(cc[0]), float(cc[1]), int(len(pts))])
    if want_white:
        tall = P[ok & (zz > 0.05) & (zz < 0.12)]
        m = base & (s < 0.12) & (v > 0.55) & (zz > 0.02)
        if int(m.sum()) >= 6:
            for c, pts in _clusters(P[m]):
                if button is not None and np.linalg.norm(c - np.array(button[:2])) < 0.06:
                    continue
                if len(tall) and np.min(np.linalg.norm(tall[:, :2] - c, axis=1)) < 0.04:
                    continue
                if pts[:, 2].max() > 0.045:
                    continue
                out.append(["white", float(c[0]), float(c[1]), int(len(pts))])
    return out


def _detect_button(frame):
    """World XY of the white button base (flat top at z~0.016-0.03) near the robot side."""
    P, ok = _cloud(frame.front_depth, frame.front_K, frame.front_extrinsic)
    rgb = frame.front_rgb
    m = (rgb.min(2) > 150) & ok & (P[..., 2] > 0.004) & (P[..., 2] < 0.036) \
        & (P[..., 0] > -0.40) & (P[..., 0] < -0.06) & (np.abs(P[..., 1]) < 0.15)
    if int(m.sum()) < 15:
        return None
    q = P[m]
    c = np.median(q[:, :2], 0)
    near = q[np.linalg.norm(q[:, :2] - c, axis=1) < 0.05]
    if len(near) < 10:
        near = q
    return [float(near[:, 0].mean()), float(near[:, 1].mean())]


def _rect_angle(xy):
    """Yaw (rad, in [-pi/4, pi/4)) of the minimum-area square fitting the points."""
    c = xy.mean(0)
    best = None
    for deg in range(0, 90, 2):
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
    sel = pts[np.linalg.norm(pts - c, axis=1) < 0.04]
    if len(sel) < min_pts:
        return None
    for radius in (0.035, 0.03, BIN_RADIUS, BIN_RADIUS):
        sel = pts[np.linalg.norm(pts - c, axis=1) < radius]
        if len(sel) < min_pts:
            return None
        c = sel.mean(0)
    sel = pts[np.linalg.norm(pts - c, axis=1) < BIN_RADIUS + 0.002]
    return [float(c[0]), float(c[1])], _rect_angle(sel), int(len(sel))


def _all_bins(frame):
    P, ok = _cloud(frame.front_depth, frame.front_K, frame.front_extrinsic)
    m = ok & (P[..., 2] > BIN_TOP_LO) & (P[..., 2] < BIN_TOP_HI) & (P[..., 0] > -0.4)
    return [[float(c[0]), float(c[1]), int(len(p))] for c, p in _clusters(P[m], 0.028, 20)]


def _bin_front(frame, guess):
    P, ok = _cloud(frame.front_depth, frame.front_K, frame.front_extrinsic)
    return _bin_from_cloud(P, ok, guess, 25)


def _bin_wrist(frame, guess):
    P, ok = _cloud(frame.wrist_depth, frame.wrist_K, frame.wrist_extrinsic)
    return _bin_from_cloud(P, ok, guess, 150)


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _move(robot, target, grip, step=0.012, rstep=0.06, settle=40, tol=0.004):
    """Interpolate the TCP to target [x,y,z,yaw] with roll=pi, pitch=0, then settle."""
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
    """Colours of the cubes whose containers must be picked, in goal order."""
    g = (goal or "").lower().replace("gray", "grey")
    found = []
    pos = 0
    while True:
        k = g.find("hiding the", pos)
        if k < 0:
            break
        rest = g[k + 10:]
        best = None
        for c in COLORS:
            j = rest.find(c)
            if j >= 0 and (best is None or j < best[0]):
                best = (j, c)
        if best is not None:
            found.append(best[1])
        pos = k + 10
    if not found:
        idx = sorted((g.find(c), c) for c in COLORS if g.find(c) >= 0)
        found = [c for _, c in idx]
    return ["white" if c in ("grey", "gray") else c for c in found]


def _changed(a, b):
    d = np.abs(a.astype(int) - b.astype(int)).max(-1)
    return int((d > 30).sum())


def act_observe_scene(robot, x, y, z, min_steps=60, quiet=50, max_steps=420):
    """Move to the start pose (x,y,z) with open gripper, then hold still while watching the
    front camera; return once the image has not changed for `quiet` steps (and at least
    min_steps have elapsed) or after max_steps. Reports the steps at which the scene changed."""
    _move(robot, [x, y, z, 0.0], 1.0, step=0.02, settle=20)
    prev = robot.now().front_rgb
    events = []
    last_change = 0
    n = 0
    t = robot.now().tcp
    while n < max_steps:
        f = robot.step(x, y, z, math.pi, 0.0, 0.0, 1.0)
        n += 1
        ch = _changed(f.front_rgb, prev)
        prev = f.front_rgb
        if ch > 20:
            last_change = n
            if not events or n - events[-1][0] > 3:
                events.append([n, int(f.step), ch])
        if n >= min_steps and n - last_change >= quiet:
            break
    return {"held_steps": n, "events": events[:20], "last_change": last_change}


def act_press_button(robot, x, y):
    """Close the gripper above the button base centre (x,y), push down until blocked, rise again."""
    yaw = 0.0
    px, py = x + PRESS_DX, y
    _move(robot, [px, py, PRESS_HOVER_Z, yaw], 1.0)
    _hold(robot, -1.0, 8)
    last_z = robot.now().tcp[2]
    stall = 0
    z = float(last_z)
    for _ in range(80):
        z = max(PRESS_Z, z - 0.008)
        f = robot.step(px, py, z, math.pi, 0.0, yaw, -1.0)
        tz = float(f.tcp[2])
        if tz < 0.035 and abs(tz - last_z) < 0.0015:
            stall += 1
        else:
            stall = 0
        last_z = tz
        if stall >= 3 or (z <= PRESS_Z and tz < 0.03):
            break
    _hold(robot, -1.0, 6)
    bottom = float(robot.now().tcp[2])
    _move(robot, [px, py, PRESS_HOVER_Z, yaw], -1.0)
    _hold(robot, 1.0, 8)
    return {"pressed": True, "bottom_z": bottom}


def act_pick_container(robot, x, y, put_back=False):
    """Lift the container covering world point (x,y). Measures the container top in the
    front view, hovers, refines centre/yaw with the wrist view, descends, grasps and lifts.
    put_back=True lowers it again and releases (used before a further pick)."""
    guess = [float(x), float(y)]
    est = _bin_front(robot.now(), guess)
    src = "front"
    if est is None:
        est = (guess, 0.0, 0)
        src = "cube_only"
    xy, yaw, npts = est
    _move(robot, [xy[0] + GRASP_DX, xy[1], HOVER_Z, yaw], 1.0)
    if npts < 60:
        for _ in range(2):
            w = _bin_wrist(robot.now(), xy)
            if w is None or np.linalg.norm(np.array(w[0]) - np.array(guess)) > 0.04:
                break
            xy, yaw = w[0], w[1]
            src = "wrist"
            _move(robot, [xy[0] + GRASP_DX, xy[1], HOVER_Z, yaw], 1.0, settle=15)
    gx, gy = xy[0] + GRASP_DX, xy[1]
    _move(robot, [gx, gy, GRASP_Z + 0.03, yaw], 1.0, step=0.01)
    _move(robot, [gx, gy, GRASP_Z, yaw], 1.0, step=0.005, settle=20)
    f = _hold(robot, -1.0, 12)
    width = float(np.sum(f.fingers))
    held = width > 0.01
    _move(robot, [gx, gy, HOVER_Z, yaw], -1.0, step=0.01, settle=10)
    f = robot.now()
    width2 = float(np.sum(f.fingers))
    held = held and width2 > 0.01
    if put_back and held:
        _move(robot, [gx, gy, GRASP_Z + 0.007, yaw], -1.0, step=0.01, settle=10)
        _hold(robot, 1.0, 10)
        _move(robot, [gx, gy, PRESS_HOVER_Z, yaw], 1.0, step=0.01, settle=5)
    elif not held:
        _hold(robot, 1.0, 8)
    return {"held": bool(held), "finger_width": width2, "xy": xy,
            "yaw": yaw, "source": src}


def act_observe(robot):
    """Hold the current pose with an open gripper for a few steps."""
    _hold(robot, 1.0, 5)
    return {"observed": True}


def _update_cubes(cubes, frames, want_white, button, stride=2):
    """Accumulate [colour, x, y, n_frames, last_step] entries over the given frames."""
    cubes = [list(c) for c in (cubes or [])]
    idx = sorted(set(range(0, len(frames), stride)) | {len(frames) - 1})
    for i in idx:
        fr = frames[i]
        for name, x, y, npts in _detect_cubes(fr, want_white, button):
            if npts < 8:
                continue
            hit = None
            for c in cubes:
                if c[0] == name and math.hypot(c[1] - x, c[2] - y) < MERGE_DIST:
                    hit = c
                    break
            if hit is None:
                cubes.append([name, x, y, 1, int(fr.step)])
            else:
                w = min(hit[3], 20)
                hit[1] = (hit[1] * w + x) / (w + 1)
                hit[2] = (hit[2] * w + y) / (w + 1)
                hit[3] = hit[3] + 1
                hit[4] = int(fr.step)
    return cubes


def _target_xy(mem, colour, bins):
    """Location of the container to lift for `colour`."""
    cands = [c for c in (mem["cubes"] or []) if c[0] == colour]
    if cands:
        best = max(cands, key=lambda c: c[3])
        return [best[1], best[2]], "memory"
    # fallback: a container not matched to any remembered cube
    known = [(c[1], c[2]) for c in (mem["cubes"] or [])]
    free = [b for b in bins if all(math.hypot(b[0] - k[0], b[1] - k[1]) > 0.035 for k in known)]
    done = mem["picked"] or []
    free = [b for b in free if all(math.hypot(b[0] - p[0], b[1] - p[1]) > 0.035 for p in done)]
    if free:
        return [free[0][0], free[0][1]], "unmatched_bin"
    if bins:
        return [bins[0][0], bins[0][1]], "any_bin"
    return [0.0, 0.0], "none"


FIELDS = ("stage", "targets", "cubes", "button", "home", "next_index", "retries", "picked", "notes")


def perceive_decide(obs, goal, memory, last):
    """State machine: observe1 (hold until scene quiet, memorise cubes) -> press button ->
    observe2 (return to start pose, hold until quiet) -> pick each goal container in order
    (putting back all but the last), retrying a missed grasp up to 2 times."""
    mem = dict(memory)
    for k in FIELDS:
        mem.setdefault(k, None)
    if mem["targets"] is None:
        mem["targets"] = _parse_goal(goal)
    want_white = "white" in (mem["targets"] or [])
    if mem["home"] is None:
        t = obs.frames[0].tcp
        mem["home"] = [float(t[0]), float(t[1]), float(t[2])]
    if mem["button"] is None:
        b = _detect_button(obs.frames[0])
        if b is not None:
            mem["button"] = b
    mem["cubes"] = _update_cubes(mem["cubes"], obs.frames, want_white, mem["button"])
    hx, hy, hz = mem["home"]
    stage = mem["stage"]
    if stage is None:
        mem["stage"] = "observe1"
        mem["next_index"] = 0
        mem["retries"] = 0
        mem["picked"] = []
        return {"memory": mem, "act": {"tool": "act_observe_scene",
                                       "args": {"x": hx, "y": hy, "z": hz}}}
    if stage == "observe1":
        mem["stage"] = "press"
        bx, by = mem["button"] if mem["button"] is not None else DEFAULT_BUTTON
        return {"memory": mem, "act": {"tool": "act_press_button", "args": {"x": bx, "y": by}}}
    if stage == "press":
        mem["stage"] = "observe2"
        return {"memory": mem, "act": {"tool": "act_observe_scene",
                                       "args": {"x": hx, "y": hy, "z": hz, "min_steps": 30,
                                                "quiet": 40}}}
    targets = mem["targets"] or []
    i = int(mem["next_index"] or 0)
    lt = str(last) if last is not None else ""
    if stage == "pick" and "held" in lt:
        if ('"held": true' in lt) or ("'held': True" in lt):
            i += 1
            mem["retries"] = 0
        else:
            mem["retries"] = int(mem["retries"] or 0) + 1
            if mem["retries"] > 2:
                i += 1
                mem["retries"] = 0
        mem["next_index"] = i
    mem["stage"] = "pick"
    if i >= len(targets):
        mem["notes"] = "all targets attempted"
        return {"memory": mem, "act": {"tool": "act_observe", "args": {}}}
    c = targets[i]
    bins = _all_bins(obs.current)
    pos, src = _target_xy(mem, c, bins)
    mem["notes"] = "target " + c + " from " + src
    if src != "memory":
        pass
    picked = list(mem["picked"] or [])
    if int(mem["retries"] or 0) == 0:
        picked.append([float(pos[0]), float(pos[1])])
    mem["picked"] = picked
    put_back = i < len(targets) - 1
    return {"memory": mem, "act": {"tool": "act_pick_container",
                                   "args": {"x": float(pos[0]), "y": float(pos[1]), "put_back": put_back}}}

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
PRESS_DX = -0.006           # press slightly -x of the top-down base centre (R001/R003 presses at -4/-10 mm worked)
BUTTON_HALF = 0.04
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


def _detect_cubes(frame, want_white=False, button=None, cam="front"):
    """List of [colour, x, y, npts] for uncovered coloured cubes seen by camera `cam`."""
    if cam == "wrist":
        P, ok = _cloud(frame.wrist_depth, frame.wrist_K, frame.wrist_extrinsic)
        rgb = frame.wrist_rgb
    else:
        P, ok = _cloud(frame.front_depth, frame.front_K, frame.front_extrinsic)
        rgb = frame.front_rgb
    zz = P[..., 2]
    base = ok & (zz > CUBE_Z_LO) & (zz < CUBE_Z_HI) & (P[..., 0] > -0.45) & (P[..., 0] < 0.35) \
        & (np.abs(P[..., 1]) < 0.4) & _not_button(P, button)
    h, s, v = _hue_sat(rgb)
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


def _not_button(P, button):
    """Mask excluding the button base square (coloured in some variants) around `button`."""
    if button is None:
        return np.ones(P.shape[:2], dtype=bool)
    return (np.abs(P[..., 0] - button[0]) > BUTTON_HALF) | (np.abs(P[..., 1] - button[1]) > BUTTON_HALF)


def _cube_pixels(frame, button=None):
    """Saturated pixels at cube height (button excluded) in the front view plus, when the
    wrist camera is high, the wrist view: a cheap scene-event signal."""
    total = 0
    cams = ["front"] + (["wrist"] if float(frame.tcp[2]) > 0.2 else [])
    for cam in cams:
        if cam == "front":
            P, ok = _cloud(frame.front_depth, frame.front_K, frame.front_extrinsic)
            rgb = frame.front_rgb
        else:
            P, ok = _cloud(frame.wrist_depth, frame.wrist_K, frame.wrist_extrinsic)
            rgb = frame.wrist_rgb
        zz = P[..., 2]
        h, s, v = _hue_sat(rgb)
        m = ok & (zz > CUBE_Z_LO) & (zz < CUBE_Z_HI) & (s > 0.45) & (v > 0.25) & _not_button(P, button)
        total += int(m.sum())
    return total


def _detect_button(frame):
    """World XY centre of the button base from a frame before any cube is shown: points at
    z 4-45 mm (any colour) away from tall objects; wrist (top-down) view, front fallback."""
    for cam in ("wrist", "front"):
        if cam == "wrist":
            P, ok = _cloud(frame.wrist_depth, frame.wrist_K, frame.wrist_extrinsic)
        else:
            P, ok = _cloud(frame.front_depth, frame.front_K, frame.front_extrinsic)
        reg = ok & (P[..., 0] > -0.4) & (P[..., 0] < 0.4) & (np.abs(P[..., 1]) < 0.4)
        q = P[reg & (P[..., 2] > 0.004) & (P[..., 2] < 0.045)]
        tall = P[reg & (P[..., 2] > 0.06)][:, :2]
        if len(q) < 30:
            continue
        if len(tall):
            tall = tall[::4]
            keep = np.ones(len(q), dtype=bool)
            for j in range(0, len(tall), 200):
                d = np.linalg.norm(q[:, None, :2] - tall[None, j:j + 200], axis=2)
                keep &= d.min(1) > 0.04
            q = q[keep]
        if len(q) < 30:
            continue
        c = np.median(q[:, :2], 0)
        q = q[np.linalg.norm(q[:, :2] - c, axis=1) < 0.07]
        if len(q) < 30:
            continue
        lo = np.percentile(q[:, :2], 5, axis=0)
        hi = np.percentile(q[:, :2], 95, axis=0)
        cc = (lo + hi) / 2.0
        return [float(cc[0]), float(cc[1])]
    return None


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
    """Pick targets in goal order: a colour name ("blue") for 'the container hiding the blue
    cube', or "all:<colour>" for 'all containers hiding <colour> cubes'."""
    g = (goal or "").lower().replace("gray", "grey")
    parts = g.split("hiding")
    found = []
    for k in range(1, len(parts)):
        rest = parts[k]
        before = parts[k - 1][-40:]
        best = None
        for c in COLORS:
            j = rest.find(c)
            if j >= 0 and (best is None or j < best[0]):
                best = (j, c)
        if best is None:
            continue
        c = "white" if best[1] in ("grey", "gray") else best[1]
        tail = before.split(",")[-1]
        multi = ("all " in tail) or ("every" in tail) or ("each" in tail) \
            or ((c + " cubes") in rest[:best[0] + 12])
        found.append(("all:" + c) if multi else c)
    if not found:
        idx = sorted((g.find(c), c) for c in COLORS if g.find(c) >= 0)
        found = [c for _, c in idx]
    return found


def _changed(a, b):
    d = np.abs(a.astype(int) - b.astype(int)).max(-1)
    return int((d > 30).sum())


def act_observe_scene(robot, x, y, z, min_steps=60, quiet=50, max_steps=420):
    """Move to the start pose (x,y,z) with open gripper, then hold still while watching the
    front and wrist cameras; return once neither image has changed for `quiet` steps (and at least
    min_steps have elapsed) or after max_steps. Reports the steps at which the scene changed."""
    _move(robot, [x, y, z, 0.0], 1.0, step=0.02, settle=20)
    prev = robot.now().front_rgb
    prevw = robot.now().wrist_rgb
    events = []
    last_change = 0
    n = 0
    while n < max_steps:
        f = robot.step(x, y, z, math.pi, 0.0, 0.0, 1.0)
        n += 1
        ch = max(_changed(f.front_rgb, prev), _changed(f.wrist_rgb, prevw))
        prev = f.front_rgb
        prevw = f.wrist_rgb
        if ch > 20:
            last_change = n
            if not events or n - events[-1][0] > 3:
                events.append([n, int(f.step), ch])
        if n >= min_steps and n - last_change >= quiet:
            break
    return {"held_steps": n, "events": events[:20], "last_change": last_change}


def act_press_button(robot, x, y, hover_z=0.30, leave_step=26, press_after_step=57,
                     latest_step=60):
    """Press the button whose base centre is (x,y) at a scene-timed moment.
    Holds at the start pose (both cameras see the whole table) until step leave_step, moves to
    a high hover above the button (wrist camera still sees the workspace), waits until the
    containers have covered the first cube wave and a new wave has appeared (and step >=
    press_after_step), or at the latest step latest_step, then pushes down quickly with a
    closed gripper until blocked and rises back. The button must be pressed before the last
    wave is covered (~step 88). Reports the press, cover and reveal steps."""
    yaw = 0.0
    button = [x, y]
    px, py = x + PRESS_DX, y
    f = robot.now()
    hx, hy, hz = float(f.tcp[0]), float(f.tcp[1]), float(f.tcp[2])
    n = 0
    while n < 80 and int(robot.now().step) < leave_step:
        robot.step(hx, hy, hz, math.pi, 0.0, 0.0, 1.0)
        n += 1
    _move(robot, [px, py, hover_z, yaw], 1.0, step=0.018, settle=6)
    phase = "wait_cover"
    cover_step = None
    reveal_step = None
    for _ in range(200):
        f = robot.step(px, py, hover_z, math.pi, 0.0, yaw, -1.0)
        st = int(f.step)
        if st >= latest_step:
            break
        cp = _cube_pixels(f, button)
        if phase == "wait_cover" and cp < 15:
            phase = "wait_reveal"
            cover_step = st
        elif phase == "wait_reveal" and cp > 40:
            phase = "revealed"
            reveal_step = st
        if phase == "revealed" and st >= press_after_step and st >= reveal_step + 1:
            break
    last_z = float(robot.now().tcp[2])
    z = last_z
    stall = 0
    for _ in range(60):
        z = max(PRESS_Z, z - 0.025)
        f = robot.step(px, py, z, math.pi, 0.0, yaw, -1.0)
        tz = float(f.tcp[2])
        if tz < 0.035 and abs(tz - last_z) < 0.0015:
            stall += 1
        else:
            stall = 0
        last_z = tz
        if stall >= 2 or (z <= PRESS_Z and tz < 0.03):
            break
    press_step = int(robot.now().step)
    _hold(robot, -1.0, 4)
    bottom = float(robot.now().tcp[2])
    _move(robot, [px, py, 0.25, yaw], -1.0, step=0.018, settle=4)
    return {"pressed": True, "bottom_z": bottom, "press_step": press_step,
            "cover_step": cover_step, "reveal_step": reveal_step}


def _finger_clear_yaw(P, ok, c, a):
    """Choose yaw a or a+pi/2 (representative in [-pi/2, pi/2]) whose open-finger spots
    (+-0.047 m along the closing axis) have fewer obstacle points (z 0.02-0.09) nearby."""
    m = ok & (P[..., 2] > 0.02) & (P[..., 2] < 0.09)
    q = P[m][:, :2]
    q = q[np.linalg.norm(q - np.array(c), axis=1) < 0.09]
    best = None
    for cand in (a, a + math.pi / 2):
        yy = _wrap(cand)
        if yy > math.pi / 2:
            yy -= math.pi
        if yy < -math.pi / 2:
            yy += math.pi
        d = np.array([-math.sin(yy), math.cos(yy)])
        cnt = 0
        for sgn in (-1.0, 1.0):
            spot = np.array(c) + sgn * 0.047 * d
            if len(q):
                cnt += int((np.linalg.norm(q - spot, axis=1) < 0.014).sum())
        key = (cnt, abs(yy))
        if best is None or key < best[0]:
            best = (key, yy, cnt)
    return best[1], best[2]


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
    if math.hypot(xy[0] - guess[0], xy[1] - guess[1]) > 0.02:
        xy, yaw, npts, src = guess, yaw, 0, "cube_xy"
    P, ok = _cloud(robot.now().front_depth, robot.now().front_K, robot.now().front_extrinsic)
    yaw, blockers = _finger_clear_yaw(P, ok, xy, yaw)
    _move(robot, [xy[0] + GRASP_DX, xy[1], HOVER_Z, yaw], 1.0, step=0.018)
    if npts < 60:
        for _ in range(2):
            w = _bin_wrist(robot.now(), xy)
            if w is None or np.linalg.norm(np.array(w[0]) - np.array(guess)) > 0.04:
                break
            xy = w[0]
            fw = robot.now()
            Pw, okw = _cloud(fw.wrist_depth, fw.wrist_K, fw.wrist_extrinsic)
            yaw, blockers = _finger_clear_yaw(Pw, okw, xy, w[1])
            src = "wrist"
            _move(robot, [xy[0] + GRASP_DX, xy[1], HOVER_Z, yaw], 1.0, settle=15)
    gx, gy = xy[0] + GRASP_DX, xy[1]
    _move(robot, [gx, gy, GRASP_Z + 0.03, yaw], 1.0, step=0.015)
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
        _move(robot, [gx, gy, PRESS_HOVER_Z, yaw], 1.0, step=0.015, settle=5)
    elif not held:
        _hold(robot, 1.0, 8)
    return {"held": bool(held), "finger_width": width2, "xy": xy,
            "yaw": yaw, "source": src, "blockers": blockers}


def act_observe(robot):
    """Hold the current pose with an open gripper for a few steps."""
    _hold(robot, 1.0, 5)
    return {"observed": True}


def _update_cubes(cubes, frames, want_white, button, stride=2):
    """Accumulate [colour, x, y, n_detections, last_step] entries over the given frames,
    using the front view and (when the wrist camera is high, tcp z > 0.15) the wrist view."""
    cubes = [list(c) for c in (cubes or [])]
    idx = sorted(set(range(0, len(frames), stride)) | {len(frames) - 1})
    for i in idx:
        fr = frames[i]
        dets = [d + [8] for d in _detect_cubes(fr, want_white, button, "front")]
        if float(fr.tcp[2]) > 0.15:
            dets += [d + [25] for d in _detect_cubes(fr, want_white, button, "wrist")]
        for name, x, y, npts, need in dets:
            if npts < need:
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


def _cube_entries(mem, colour):
    """Remembered cubes of `colour`, merged, most-seen first."""
    cands = [c for c in (mem["cubes"] or []) if c[0] == colour and c[3] >= 2]
    if not cands:
        cands = [c for c in (mem["cubes"] or []) if c[0] == colour]
    return sorted(cands, key=lambda c: -c[3])


def _was_picked(mem, x, y):
    return any(math.hypot(x - p[0], y - p[1]) < 0.035 for p in (mem["picked"] or []))


def _fallback_xy(mem, bins):
    """A container not matched to any remembered cube or earlier pick."""
    known = [(c[1], c[2]) for c in (mem["cubes"] or [])]
    free = [b for b in bins if all(math.hypot(b[0] - k[0], b[1] - k[1]) > 0.035 for k in known)
            and not _was_picked(mem, b[0], b[1])]
    if free:
        return [free[0][0], free[0][1]], "unmatched_bin"
    return None, "none"


def _plan(mem, bins):
    """Remaining (target_index, colour, xy, source) pick list in goal order."""
    out = []
    targets = mem["targets"] or []
    for i, t in enumerate(targets):
        if i < int(mem["next_index"] or 0):
            continue
        colour = t[4:] if t.startswith("all:") else t
        ents = _cube_entries(mem, colour)
        if t.startswith("all:"):
            for c in ents:
                if not _was_picked(mem, c[1], c[2]):
                    out.append((i, colour, [c[1], c[2]], "memory"))
        else:
            if ents:
                c = ents[0]
                if not _was_picked(mem, c[1], c[2]):
                    out.append((i, colour, [c[1], c[2]], "memory"))
            else:
                xy, src = _fallback_xy(mem, bins)
                if xy is not None:
                    out.append((i, colour, xy, src))
    return out


FIELDS = ("stage", "targets", "cubes", "button", "home", "next_index", "retries", "picked", "notes")


def perceive_decide(obs, goal, memory, last):
    """State machine: press (watch both cube waves from the start pose / high hover, press
    the button at the scene-timed moment) -> observe (return to start pose, hold until the
    front view is quiet) -> pick each goal container in goal order (putting back all but the
    last), retrying a missed grasp up to 2 times. Cubes are memorised from every frame."""
    mem = dict(memory)
    for k in FIELDS:
        mem.setdefault(k, None)
    if mem["targets"] is None:
        mem["targets"] = _parse_goal(goal)
    want_white = "white" in [t.replace("all:", "") for t in (mem["targets"] or [])]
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
        mem["stage"] = "press"
        mem["next_index"] = 0
        mem["retries"] = 0
        mem["picked"] = []
        bx, by = mem["button"] if mem["button"] is not None else DEFAULT_BUTTON
        return {"memory": mem, "act": {"tool": "act_press_button", "args": {"x": bx, "y": by}}}
    if stage == "press":
        mem["stage"] = "observe"
        return {"memory": mem, "act": {"tool": "act_observe_scene",
                                       "args": {"x": hx, "y": hy, "z": hz, "min_steps": 20,
                                                "quiet": 40}}}
    lt = str(last) if last is not None else ""
    picked = [list(p) for p in (mem["picked"] or [])]
    if stage == "pick" and "held" in lt:
        held = ('"held": true' in lt) or ("'held': True" in lt)
        cur = mem.get("notes") or ""
        if held:
            # record the attempted target as done
            k = cur.find("@")
            if k >= 0:
                xy = [float(v) for v in cur[k + 1:].split(",")[:2]]
                picked.append(xy)
            j = cur.find("#")
            if j >= 0:
                ti = int(cur[j + 1:].split(" ")[0])
                tl = mem["targets"] or []
                if ti < len(tl) and not tl[ti].startswith("all:"):
                    mem["next_index"] = max(int(mem["next_index"] or 0), ti + 1)
            mem["retries"] = 0
        else:
            mem["retries"] = int(mem["retries"] or 0) + 1
    mem["picked"] = picked
    mem["stage"] = "pick"
    bins = _all_bins(obs.current)
    plan = _plan(mem, bins)
    # advance next_index past fully handled targets
    if plan:
        mem["next_index"] = plan[0][0]
    else:
        mem["next_index"] = len(mem["targets"] or [])
        mem["notes"] = "all targets attempted"
        return {"memory": mem, "act": {"tool": "act_observe", "args": {}}}
    i, colour, pos, src = plan[0]
    put_back = len(plan) > 1
    mem["notes"] = "#" + str(i) + " target " + colour + " src " + src + " @" + str(round(pos[0], 4)) + "," + \
        str(round(pos[1], 4))
    return {"memory": mem, "act": {"tool": "act_pick_container",
                                   "args": {"x": float(pos[0]), "y": float(pos[1]),
                                            "put_back": put_back}}}

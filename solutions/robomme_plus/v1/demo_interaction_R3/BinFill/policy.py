"""BinFill (RoboMME-Plus) policy.

Parse the goal's colour counts, then repeatedly: survey the scene top-down with the wrist
camera, estimate the conveyor velocity (zero on a static table), pick the most convenient
cube of a still-needed colour, intercept it while tracking its predicted motion, verify the
grasp by finger width and held-cube colour, refine the bin centre from directly above, drop
the cube, and return to the survey pose. Finally locate the button cap from above and press it.
"""

COLORS = ("red", "green", "blue")
NUMBERS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
           "a": 1, "an": 1, "single": 1, "1": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6}
SURVEY = (-0.06, 0.0, 0.42)
ROLL = math.pi
FAST = 0.025          # free-space carrot speed (m/step); expert peaks at ~0.03
CARRY = 0.022
DESCEND = 0.012
HOVER_DZ = 0.09       # hover height above cube top face
BIN_RELEASE_Z = 0.18  # expert releases at 0.17-0.20
BIN_VIEW_Z = 0.22
BUTTON_OFFSET_X = -0.006
LEAD = 2              # controller lag (steps) seen in expert command vs measured TCP
Y_MAX_MOVING = 0.24   # latest grasp |y| along the motion; cubes leave the conveyor at y ~ +0.32
BELT_HALF_Y = 0.30
REACH_X = (-0.32, 0.13)
REACH_Y = 0.33


# ----------------------------------------------------------------------------- parsing
def _parse_goal(goal):
    text = str(goal).lower()
    for ch in ",.;:":
        text = text.replace(ch, " ")
    words = text.split()
    want = []
    for i, w in enumerate(words):
        base = w[:-1] if w.endswith("s") else w
        if base == "cube" and i >= 2 and words[i - 1] in COLORS and words[i - 2] in NUMBERS:
            want.extend([words[i - 1]] * NUMBERS[words[i - 2]])
    return want


def _last_text(last):
    if last is None:
        return ""
    return str(last)


def _find_list(text, key):
    k = text.find('"%s"' % key)
    if k < 0:
        return None
    i = text.find("[", k)
    j = text.find("]", i)
    if i < 0 or j < 0 or i - k > len(key) + 6:
        return None
    vals = []
    for s in text[i + 1:j].split(","):
        s = s.strip()
        if not s or s == "null":
            return None
        ok = all(c in "0123456789.-+e" for c in s)
        if not ok:
            return None
        vals.append(float(s))
    return vals


def _find_str(text, key):
    k = text.find('"%s": "' % key)
    if k < 0:
        return None
    i = k + len(key) + 5
    j = text.find('"', i)
    return text[i:j] if j > i else None


# ----------------------------------------------------------------------------- perception
def _hue_sat(rgb):
    im = rgb.astype(float)
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    mx = im.max(2)
    mn = im.min(2)
    d = mx - mn + 1e-6
    h = np.where(mx == r, np.mod((g - b) / d, 6.0), np.where(mx == g, (b - r) / d + 2.0, (r - g) / d + 4.0)) * 60.0
    sat = (mx - mn) / (mx + 1e-6)
    return h, sat, mx, mn


def _color_masks(rgb):
    h, sat, mx, mn = _hue_sat(rgb)
    ok = (sat > 0.45) & (mx > 30)
    return {"red": ok & ((h < 12) | (h > 345)),
            "green": ok & (h > 95) & (h < 145),
            "blue": ok & (h > 222) & (h < 258)}


def _any_color_mask(rgb):
    h, sat, mx, mn = _hue_sat(rgb)
    return (sat > 0.45) & (mx > 30)


def _world_points(K, E, depth):
    """HxWx3 world points from optical-axis depth (mm); invalid depth gives NaN."""
    K = np.asarray(K, float)
    E = np.asarray(E, float)
    H, W = depth.shape
    d = depth.astype(float) / 1000.0
    v, u = np.mgrid[0:H, 0:W].astype(float)
    x = (u + 0.5 - K[0, 2]) / K[0, 0] * d
    y = (v + 0.5 - K[1, 2]) / K[1, 1] * d
    pc = np.stack([x, y, d], -1) - E[:, 3]
    P = pc @ E[:, :3]
    P[d <= 0] = np.nan
    return P


def _label(mask):
    """4-connected component labels of a boolean mask (0 = background)."""
    H, W = mask.shape
    lab = np.where(mask, np.arange(1, H * W + 1).reshape(H, W), 0)
    for _ in range(600):
        m = lab.copy()
        m[1:, :] = np.maximum(m[1:, :], lab[:-1, :])
        m[:-1, :] = np.maximum(m[:-1, :], lab[1:, :])
        m[:, 1:] = np.maximum(m[:, 1:], lab[:, :-1])
        m[:, :-1] = np.maximum(m[:, :-1], lab[:, 1:])
        m = np.where(mask, m, 0)
        if np.array_equal(m, lab):
            break
        lab = m
    return lab


def _components(mask, minpix):
    if not mask.any():
        return []
    vs, us = np.nonzero(mask)
    v0, v1, u0, u1 = vs.min(), vs.max() + 1, us.min(), us.max() + 1
    sub = mask[v0:v1, u0:u1]
    lab = _label(sub)
    ids, counts = np.unique(lab[lab > 0], return_counts=True)
    out = []
    for i, c in zip(ids, counts):
        if c >= minpix:
            full = np.zeros(mask.shape, bool)
            full[v0:v1, u0:u1] = lab == i
            out.append(full)
    return out


def _rect_angle(xy):
    """Edge angle (rad, in [-pi/4, pi/4)) of a square from its top-face points."""
    c = xy.mean(0)
    best = None
    for deg in range(-45, 45, 2):
        a = math.radians(deg)
        ca, sa = math.cos(a), math.sin(a)
        p = (xy - c) @ np.array([[ca, -sa], [sa, ca]])
        area = float(np.ptp(p[:, 0]) * np.ptp(p[:, 1]))
        if best is None or area < best[0]:
            best = (area, a)
    a0 = best[1]
    for deg in (-1.0, 1.0):
        a = a0 + math.radians(deg)
        ca, sa = math.cos(a), math.sin(a)
        p = (xy - c) @ np.array([[ca, -sa], [sa, ca]])
        area = float(np.ptp(p[:, 0]) * np.ptp(p[:, 1]))
        if area < best[0]:
            best = (area, a)
    a = best[1]
    if a >= math.pi / 4:
        a -= math.pi / 2
    return a


def _extent(xy):
    a = _rect_angle(xy)
    ca, sa = math.cos(a), math.sin(a)
    p = (xy - xy.mean(0)) @ np.array([[ca, -sa], [sa, ca]])
    return max(float(np.ptp(p[:, 0])), float(np.ptp(p[:, 1])))


def _erode(mask):
    m = mask.copy()
    m[1:, :] &= mask[:-1, :]
    m[:-1, :] &= mask[1:, :]
    m[:, 1:] &= mask[:, :-1]
    m[:, :-1] &= mask[:, 1:]
    m[0, :] = False
    m[-1, :] = False
    m[:, 0] = False
    m[:, -1] = False
    return m


def _split(comp, P):
    """Separate touching same-colour top faces by erosion when the blob is wider than one cube."""
    pts = P[comp][:, :2]
    if len(pts) < 20 or _extent(pts) < 0.055:
        return [comp]
    m = comp
    for _ in range(12):
        m = _erode(m)
        parts = _components(m, 8)
        if len(parts) >= 2:
            return parts
        if not parts:
            break
    return [comp]


def _detect_cubes(frame, cam, colors, minpix=12):
    """Cube top faces of the given colours seen by camera `cam` ('wrist' or 'front').
    Each: colour, xy (top-face centre), z (top), n pixels, angle (edge angle), pts."""
    rgb = getattr(frame, cam + "_rgb")
    P = _world_points(getattr(frame, cam + "_K"), getattr(frame, cam + "_extrinsic"), getattr(frame, cam + "_depth"))
    zf = np.nan_to_num(P[..., 2], nan=9.0)
    band = (zf > 0.022) & (zf < 0.085)
    masks = _color_masks(rgb)
    out = []
    for c in colors:
        comps = _components(masks[c] & band, minpix)
        for comp in comps:
            z = P[comp][:, 2]
            ztop = float(np.percentile(z, 90))
            top = comp & (zf > ztop - 0.008)
            if int(top.sum()) < 6:
                top = comp
            for part in _split(top, P):
                pts = P[part]
                if len(pts) < 5:
                    continue
                xy = pts[:, :2]
                out.append({"color": c, "xy": [float(np.mean(xy[:, 0])), float(np.mean(xy[:, 1]))],
                            "z": float(np.median(pts[:, 2])), "n": int(len(pts)),
                            "angle": float(_rect_angle(xy)) if len(xy) >= 8 else 0.0, "pts": xy})
    return out


def _colored_points(frame, cam):
    """xy of every saturated (cube-coloured) pixel above the table, any hue."""
    P = _world_points(getattr(frame, cam + "_K"), getattr(frame, cam + "_extrinsic"), getattr(frame, cam + "_depth"))
    zf = np.nan_to_num(P[..., 2], nan=9.0)
    m = _any_color_mask(getattr(frame, cam + "_rgb")) & (zf > 0.022) & (zf < 0.085)
    pts = P[m][:, :2]
    if len(pts) > 3000:
        pts = pts[::3]
    return pts


def _detect_bin(frame, cam):
    """Bin centre [x, y] from its black interior (floor ~1-2.5 cm above the table)."""
    P = _world_points(getattr(frame, cam + "_K"), getattr(frame, cam + "_extrinsic"), getattr(frame, cam + "_depth"))
    im = getattr(frame, cam + "_rgb").astype(float)
    mx = im.max(2)
    zf = np.nan_to_num(P[..., 2], nan=9.0)
    xs = np.nan_to_num(P[..., 0], nan=9.0)
    ys = np.nan_to_num(P[..., 1], nan=9.0)
    dark = (mx < 22) & (zf > 0.004) & (zf < 0.045) & (xs > -0.55) & (xs < 0.3) & (np.abs(ys) < 0.5)
    comps = _components(dark, 25)
    if not comps:
        return None, 0
    big = max(comps, key=lambda m: int(m.sum()))
    pts = P[big]
    return [float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1]))], int(big.sum())


def _detect_button(frame, cam, near=None, radius=0.08):
    """Button cap centre [x, y]: unsaturated grey disc with top ~3.3 cm above the table."""
    P = _world_points(getattr(frame, cam + "_K"), getattr(frame, cam + "_extrinsic"), getattr(frame, cam + "_depth"))
    im = getattr(frame, cam + "_rgb").astype(float)
    mx, mn = im.max(2), im.min(2)
    zf = np.nan_to_num(P[..., 2], nan=9.0)
    xs = np.nan_to_num(P[..., 0], nan=9.0)
    ys = np.nan_to_num(P[..., 1], nan=9.0)
    cap = (mx - mn < 14) & (mx > 40) & (zf > 0.026) & (zf < 0.045) & (xs > -0.5) & (xs < 0.3) & (np.abs(ys) < 0.5)
    if near is not None:
        cap = cap & (np.hypot(xs - near[0], ys - near[1]) < radius)
    comps = _components(cap, 4)
    if not comps:
        return None, 0
    big = max(comps, key=lambda m: int(m.sum()))
    pts = P[big]
    return [float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1]))], int(big.sum())


def _held_color(frame):
    """Colour of the cube held between the fingers (pixels within 9.5 cm of the wrist camera)."""
    d = frame.wrist_depth.astype(float)
    near = (d > 0) & (d < 95)
    masks = _color_masks(frame.wrist_rgb)
    counts = {c: int((masks[c] & near).sum()) for c in COLORS}
    anyc = int((_any_color_mask(frame.wrist_rgb) & near).sum())
    best = max(COLORS, key=lambda c: counts[c])
    if counts[best] >= 300 and counts[best] >= 0.6 * anyc:
        return best, counts[best], anyc
    if anyc >= 300:
        return "other", counts[best], anyc
    return None, counts[best], anyc


# ----------------------------------------------------------------------------- decision
def perceive_decide(obs, goal, memory, last):
    """Parse the goal once, locate bin/button coarsely once, then pick-place one needed cube
    per decision (counting only verified releases) and finally press the button."""
    f = obs.current
    mem = dict(memory)
    if mem.get("remaining") is None:
        mem["remaining"] = _parse_goal(goal)
        mem["placed"] = []
        mem["failures"] = 0
        mem["presses"] = 0
        mem["status"] = "start"
    text = _last_text(last)
    remaining = list(mem["remaining"])
    placed = list(mem.get("placed") or [])
    pc = _find_str(text, "placed_color")
    if pc in COLORS and pc in remaining:
        remaining.remove(pc)
        placed.append(pc)
    elif "grasp_failed" in text or "wrong_cube" in text or "tool failed" in text or "error" in text[:40]:
        mem["failures"] = int(mem.get("failures") or 0) + 1
    if "pressed" in text:
        mem["presses"] = int(mem.get("presses") or 0) + 1
    b = _find_list(text, "bin_xy")
    if b is not None and len(b) == 2:
        mem["bin"] = b
    k = _find_list(text, "button_xy")
    if k is not None and len(k) == 2:
        mem["button"] = k
    v = _find_list(text, "vel")
    if v is not None and len(v) == 2:
        mem["vel"] = v
    mem["remaining"] = remaining
    mem["placed"] = placed

    if mem.get("bin") is None:
        bw, nw = _detect_bin(f, "wrist")
        bf, nf = _detect_bin(f, "front")
        mem["bin"] = bw if (bw is not None and nw >= 60) else (bf if bf is not None else bw)
    if mem.get("button") is None:
        kw, nw = _detect_button(f, "wrist")
        kf, nf = _detect_button(f, "front")
        mem["button"] = kf if kf is not None else kw

    def out(tool, args, status):
        mem["status"] = status
        return {"memory": {"remaining": mem["remaining"], "placed": mem["placed"], "bin": mem.get("bin"),
                           "button": mem.get("button"), "vel": mem.get("vel"),
                           "failures": int(mem.get("failures") or 0), "presses": int(mem.get("presses") or 0),
                           "status": status},
                "act": {"tool": tool, "args": args}}

    if mem.get("bin") is None or mem.get("button") is None:
        return out("act_survey", {"wait": 5}, "looking for bin/button")
    if not remaining:
        return out("act_press_button", {"button_xy": mem["button"], "attempt": int(mem.get("presses") or 0)},
                   "pressing button")
    colors = sorted(set(remaining))
    return out("act_pick_place", {"colors": colors, "bin_xy": mem["bin"], "button_xy": mem["button"],
                                  "vel": mem.get("vel")},
               "picking one of %s" % ",".join(colors))


# ----------------------------------------------------------------------------- control
def _wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def _new_state(robot):
    f = robot.now()
    return {"k": 0, "cmd": [float(f.tcp[0]), float(f.tcp[1]), float(f.tcp[2])], "yaw": float(f.tcp[5]), "grip": 1.0}


def _send(robot, st, grip=None):
    if grip is not None:
        st["grip"] = float(grip)
    c = st["cmd"]
    robot.step(float(c[0]), float(c[1]), float(c[2]), ROLL, 0.0, float(st["yaw"]), st["grip"])
    st["k"] = st["k"] + 1
    return robot.now()


def _track(robot, st, target, yaw=None, speed=FAST, tol=0.004, max_steps=80, min_steps=0, lead=LEAD, grip=None):
    """Carrot-follow a (possibly moving) target: target(k) -> [x, y, z] at step k.
    Returns the last frame."""
    if grip is not None:
        st["grip"] = float(grip)
    f = robot.now()
    for i in range(max_steps):
        des = np.array(target(st["k"] + lead), float)
        cmd = np.array(st["cmd"], float)
        delta = des - cmd
        n = float(np.linalg.norm(delta))
        if n > speed:
            delta = delta * (speed / n)
        st["cmd"] = [float(v) for v in (cmd + delta)]
        if yaw is not None:
            dy = _wrap(yaw - st["yaw"])
            st["yaw"] = st["yaw"] + max(-0.07, min(0.07, dy))
        f = _send(robot, st)
        now_des = np.array(target(st["k"]), float)
        err = float(np.linalg.norm(np.array(f.tcp[:3], float) - now_des))
        yaw_ok = yaw is None or abs(_wrap(yaw - float(f.tcp[5]))) < 0.05
        if i + 1 >= min_steps and n <= speed and err < tol and yaw_ok:
            break
    return f


def _static(p):
    q = [float(p[0]), float(p[1]), float(p[2])]
    return lambda k: q


def _hold(robot, st, n, grip=None):
    f = robot.now()
    for _ in range(n):
        f = _send(robot, st, grip)
    return f


def _cam_offset(frame, yaw):
    """World xy offset of the wrist camera from the TCP if the TCP had this yaw."""
    E = np.asarray(frame.wrist_extrinsic, float)
    cam = -E[:, :3].T @ E[:, 3]
    d = cam[:2] - np.asarray(frame.tcp[:2], float)
    a = yaw - float(frame.tcp[5])
    ca, sa = math.cos(a), math.sin(a)
    return [ca * d[0] - sa * d[1], sa * d[0] + ca * d[1]]


def _estimate_velocity(d0, d1, dt):
    """Median displacement per step of same-colour cubes matched between two detections."""
    if dt <= 0:
        return None
    disp = []
    for a in d1:
        best = None
        for b in d0:
            if b["color"] != a["color"]:
                continue
            dd = math.hypot(a["xy"][0] - b["xy"][0], a["xy"][1] - b["xy"][1])
            if dd < 0.006 * dt + 0.006 and (best is None or dd < best[0]):
                best = (dd, b)
        if best is not None:
            disp.append([a["xy"][0] - best[1]["xy"][0], a["xy"][1] - best[1]["xy"][1]])
    if len(disp) == 0:
        return None
    d = np.median(np.array(disp), 0) / float(dt)
    return [float(d[0]), float(d[1])]


def _choose_yaw(angle, rel, cur_yaw):
    """Grasp yaw (cube edge angle mod 90 deg) whose finger sweep has the most clearance;
    `rel` holds obstacle xy relative to the cube centre."""
    best = None
    for k in (-2, -1, 0, 1, 2):
        yaw = angle + k * math.pi / 2
        if abs(yaw) > math.radians(100):
            continue
        d = np.array([math.sin(yaw), -math.cos(yaw)])
        nrm = np.array([math.cos(yaw), math.sin(yaw)])
        conflicts = 0
        if len(rel):
            far = np.hypot(rel[:, 0], rel[:, 1]) > 0.03
            along = np.abs(rel @ d)
            perp = np.abs(rel @ nrm)
            conflicts = int(np.sum(far & (along < 0.07) & (perp < 0.022)))
        cost = conflicts * 1.0 + 0.3 * abs(_wrap(yaw - cur_yaw))
        if best is None or cost < best[0]:
            best = (cost, yaw, conflicts)
    return best[1], best[2]


def _wrist_cubes_timed(robot, st, colors):
    f = robot.now()
    return _detect_cubes(f, "wrist", colors), st["k"], f


def _discard_point(bin_xy, button_xy):
    cands = [[0.17, -0.25, 0.15], [0.17, 0.25, 0.15], [0.17, 0.0, 0.15]]
    def score(p):
        s = 1.0
        for o in (bin_xy, button_xy):
            if o is not None:
                s = min(s, math.hypot(p[0] - o[0], p[1] - o[1]))
        return s
    return max(cands, key=score)


def act_survey(robot, wait=5):
    """Move to the high survey pose with the gripper open and wait `wait` steps."""
    st = _new_state(robot)
    _track(robot, st, _static(SURVEY), yaw=0.0, speed=FAST, tol=0.01, max_steps=60, grip=1.0)
    _hold(robot, st, int(max(1, min(60, wait))))
    return {"surveyed": True}


def act_pick_place(robot, colors, bin_xy, button_xy=None, vel=None):
    """Survey from above, pick one cube of a colour in `colors` (intercepting conveyor motion),
    verify it, drop it into the bin at `bin_xy` (refined from above) and return to survey pose.
    Returns placed_color on a verified release, else grasp_failed / wrong_cube with a reason."""
    st = _new_state(robot)
    f = robot.now()
    if f.tcp[2] < 0.30:
        _track(robot, st, _static([f.tcp[0], f.tcp[1], 0.32]), speed=FAST, tol=0.02, max_steps=20, grip=1.0)
    f = _track(robot, st, _static(SURVEY), yaw=0.0, speed=FAST, tol=0.012, max_steps=60, grip=1.0)
    f = _hold(robot, st, 2)
    v = list(vel) if vel is not None else None
    # ---- survey, wait for a feasible target
    tgt = None
    waited = 0
    note = ""
    for rnd in range(40):
        d0, k0, f0 = _wrist_cubes_timed(robot, st, colors)
        if rnd == 0 or v is None:
            # re-measure the conveyor velocity every call (4-step baseline); keep the refined
            # prior from memory when the new measurement agrees with it
            _hold(robot, st, 4)
            d1, k1, f1 = _wrist_cubes_timed(robot, st, colors)
            vm = _estimate_velocity(d0, d1, k1 - k0)
            if vm is not None and (v is None or math.hypot(vm[0] - v[0], vm[1] - v[1]) > 0.0008):
                v = vm
            if vm is not None:
                d0, k0, f0 = d1, k1, f1
        vv = v if v is not None else [0.0, 0.0]
        moving = math.hypot(vv[0], vv[1]) > 0.0005
        tcp = np.array(f0.tcp[:3], float)
        best = None
        for c in d0:
            if c["n"] < 12:
                continue
            xy = np.array(c["xy"])
            hover0 = np.array([xy[0], xy[1], c["z"] + HOVER_DZ])
            n_est = float(np.linalg.norm(hover0 - tcp)) / FAST + 30.0
            pred = xy + np.array(vv) * n_est
            if bin_xy is not None and math.hypot(xy[0] - bin_xy[0], xy[1] - bin_xy[1]) < 0.08:
                continue
            if not (REACH_X[0] < pred[0] < REACH_X[1]) or abs(pred[1]) > REACH_Y:
                continue
            if moving:
                # the cube must stay on the conveyor ~6 cm beyond the predicted grasp point
                sp = math.hypot(vv[0], vv[1])
                ahead = pred + np.array(vv) / sp * (BELT_HALF_Y - Y_MAX_MOVING)
                if abs(ahead[1]) > BELT_HALF_Y or not (REACH_X[0] < ahead[0] < REACH_X[1]):
                    continue
            score = float(np.linalg.norm(pred - tcp[:2])) + (0.0 if c["n"] >= 25 else 0.2)
            if best is None or score < best[0]:
                best = (score, c, n_est)
        if best is not None:
            tgt = best[1]
            break
        note = "no feasible target among %d detections" % len(d0)
        _hold(robot, st, 8)
        waited += 8
    if tgt is None:
        return {"grasp_failed": True, "reason": "no target: " + note, "vel": v, "waited": waited}
    vv = v if v is not None else [0.0, 0.0]
    color = tgt["color"]
    c0 = np.array(tgt["xy"], float)
    top = tgt["z"]
    yaw0 = _choose_yaw(tgt["angle"], np.zeros((0, 2)), 0.0)[0]

    def pos(k):
        return c0 + np.array(vv) * (k - k0)

    # ---- approach hover (camera-agnostic: TCP above predicted cube)
    hz = top + HOVER_DZ
    f = _track(robot, st, lambda k: [pos(k)[0], pos(k)[1], hz], yaw=yaw0, speed=FAST, tol=0.008, max_steps=70)
    # ---- refine with wrist camera at hover (two looks)
    seen = None
    for look in range(2):
        nfol = 1 if look == 0 else 2
        f = _track(robot, st, lambda k: [pos(k)[0], pos(k)[1], hz], yaw=yaw0, speed=FAST, tol=0.0,
                   max_steps=nfol, min_steps=nfol)
        dets = _detect_cubes(f, "wrist", [color], minpix=20)
        pk = pos(st["k"])
        cand = [d for d in dets if math.hypot(d["xy"][0] - pk[0], d["xy"][1] - pk[1]) < 0.05]
        if not cand:
            continue
        c = min(cand, key=lambda d: math.hypot(d["xy"][0] - pk[0], d["xy"][1] - pk[1]))
        kc = st["k"]
        if seen is None and kc - k0 >= 6:
            nv = (np.array(c["xy"]) - c0) / float(kc - k0)
            if math.hypot(nv[0] - vv[0], nv[1] - vv[1]) < 0.0015:
                vv = [float(nv[0]), float(nv[1])]
        seen = (c, kc)
        c0 = np.array(c["xy"], float)
        k0 = kc
        top = c["z"]
    if seen is None:
        return {"grasp_failed": True, "reason": "cube lost at hover", "color": color, "vel": vv}
    c = seen[0]
    # obstacles relative to the cube: other cubes ride along with it; bin/button walls are
    # static, so compare them with the predicted grasp-time centre (~20 steps ahead)
    rel = [_colored_points(f, "wrist").reshape(-1, 2) - c0]
    cg = c0 + np.array(vv) * 20.0
    for o, half in ((bin_xy, 0.06), (button_xy, 0.04)):
        if o is not None:
            s = np.linspace(-half, half, 12)
            ring = [[o[0] + a, o[1] + b] for a in s for b in (-half, half)] + \
                   [[o[0] + b, o[1] + a] for a in s for b in (-half, half)]
            rel.append(np.array(ring) - cg)
    yaw, conflicts = _choose_yaw(c["angle"], np.concatenate(rel, 0), float(f.tcp[5]))
    gz = max(0.012, min(0.06, top - 0.02))
    # rotate (if needed) while tracking at hover
    f = _track(robot, st, lambda k: [pos(k)[0], pos(k)[1], hz], yaw=yaw, speed=FAST, tol=0.006, max_steps=25)
    # descend while tracking
    f = _track(robot, st, lambda k: [pos(k)[0], pos(k)[1], gz + 0.03], yaw=yaw, speed=FAST, tol=0.008, max_steps=20)
    f = _track(robot, st, lambda k: [pos(k)[0], pos(k)[1], gz], yaw=yaw, speed=DESCEND, tol=0.004, max_steps=12, min_steps=2)
    # close while tracking
    st["grip"] = -1.0
    f = _track(robot, st, lambda k: [pos(k)[0], pos(k)[1], gz], yaw=yaw, speed=DESCEND, tol=0.0, max_steps=6, min_steps=6, lead=1)
    # lift straight up
    p = list(st["cmd"])
    f = _track(robot, st, _static([p[0], p[1], 0.16]), speed=0.02, tol=0.01, max_steps=20)
    width = float(np.mean(f.fingers))
    held, ncol, nany = _held_color(f)
    if width < 0.006:
        _hold(robot, st, 3, 1.0)
        return {"grasp_failed": True, "reason": "empty gripper", "color": color, "finger": width,
                "vel": vv, "conflicts": conflicts}
    if held is not None and held != color:
        dp = _discard_point(bin_xy, button_xy)
        _track(robot, st, _static(dp), speed=CARRY, tol=0.01, max_steps=40)
        _hold(robot, st, 6, 1.0)
        return {"wrong_cube": True, "reason": "held colour %s, wanted %s" % (held, color), "vel": vv}
    # ---- carry to bin, refine centre from directly above
    bxy = list(bin_xy)
    fb = f
    for look in range(2):
        off = _cam_offset(robot.now(), yaw)
        view = [bxy[0] - off[0], bxy[1] - off[1], BIN_VIEW_Z]
        fb = _track(robot, st, _static(view), yaw=yaw, speed=CARRY, tol=0.01, max_steps=50)
        fb = _hold(robot, st, 1)
        nb, npx = _detect_bin(fb, "wrist")
        if nb is None or math.hypot(nb[0] - bxy[0], nb[1] - bxy[1]) > 0.12:
            break
        moved = math.hypot(nb[0] - bxy[0], nb[1] - bxy[1])
        bxy = nb
        if moved < 0.015:
            break
    f = _track(robot, st, _static([bxy[0], bxy[1], BIN_RELEASE_Z]), yaw=yaw, speed=0.015, tol=0.006, max_steps=30)
    width = float(np.mean(f.fingers))
    if width < 0.006:
        _hold(robot, st, 3, 1.0)
        return {"grasp_failed": True, "reason": "cube dropped in transit", "color": color, "vel": vv,
                "bin_xy": bxy}
    _hold(robot, st, 7, 1.0)
    # back up to survey pose for the next decision
    _track(robot, st, _static([bxy[0], bxy[1], 0.30]), speed=FAST, tol=0.02, max_steps=10)
    _track(robot, st, _static(SURVEY), yaw=0.0, speed=FAST, tol=0.012, max_steps=50)
    return {"placed_color": color, "bin_xy": [float(bxy[0]), float(bxy[1])], "vel": vv,
            "yaw": float(yaw), "conflicts": conflicts, "finger": width, "steps": st["k"]}


def act_press_button(robot, button_xy, attempt=0):
    """Look at the button cap from directly above, then press it with the closed gripper."""
    st = _new_state(robot)
    f = robot.now()
    if f.tcp[2] < 0.2:
        _track(robot, st, _static([f.tcp[0], f.tcp[1], 0.25]), speed=FAST, tol=0.02, max_steps=15)
    bxy = list(button_xy)
    for look in range(2):
        off = _cam_offset(robot.now(), 0.0)
        view = [bxy[0] - off[0], bxy[1] - off[1], 0.24]
        f = _track(robot, st, _static(view), yaw=0.0, speed=FAST, tol=0.008, max_steps=60, grip=-1.0)
        f = _hold(robot, st, 1)
        nb, npx = _detect_button(f, "wrist", near=bxy, radius=0.07)
        if nb is None:
            break
        moved = math.hypot(nb[0] - bxy[0], nb[1] - bxy[1])
        bxy = nb
        if moved < 0.01:
            break
    jitter = [[0.0, 0.0], [-0.008, 0.0], [0.008, 0.0], [0.0, 0.008], [0.0, -0.008]][int(attempt) % 5]
    px, py = bxy[0] + BUTTON_OFFSET_X + jitter[0], bxy[1] + jitter[1]
    _track(robot, st, _static([px, py, 0.12]), yaw=0.0, speed=FAST, tol=0.006, max_steps=40, grip=-1.0)
    _hold(robot, st, 3)
    _track(robot, st, _static([px, py, 0.06]), yaw=0.0, speed=0.012, tol=0.005, max_steps=12)
    f = _track(robot, st, _static([px, py, 0.025]), yaw=0.0, speed=0.005, tol=0.003, max_steps=16)
    f = _hold(robot, st, 8)
    low = float(f.tcp[2])
    _track(robot, st, _static([px, py, 0.15]), yaw=0.0, speed=0.015, tol=0.01, max_steps=15)
    return {"pressed": True, "button_xy": [float(bxy[0]), float(bxy[1])], "lowest_z": low}

import math

# PickXtimes -- pick the named cube, place it on the target N times, then press the button.
# Everything task-dependent (colour, count, object poses, sizes) comes from the instruction
# and from perception at runtime.

LOG = []
STEPS = [0]
DONE = [False]


def log(*parts):
    msg = " ".join(str(p) for p in parts)
    print(msg)
    if len(LOG) < 400:
        LOG.append(msg[:400])


def q(values, fraction):
    ordered = sorted(values)
    if len(ordered) == 0:
        return 0.0
    idx = int(round((len(ordered) - 1) * fraction))
    return ordered[max(0, min(len(ordered) - 1, idx))]


# ---------------------------------------------------------------- quaternions (wxyz)
def qmul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def qnorm(a):
    n = math.sqrt(sum(v * v for v in a))
    if n < 1e-9:
        return (1.0, 0.0, 0.0, 0.0)
    return tuple(v / n for v in a)


def qz(deg):
    h = math.radians(deg) / 2.0
    return (math.cos(h), 0.0, 0.0, math.sin(h))


def tool_x_axis(qt):
    w, x, y, z = qt
    return (1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y))


def tool_z_axis(qt):
    w, x, y, z = qt
    return (2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y))


def wrap90(deg):
    # wrap to [-45, 45)
    d = deg
    while d >= 45.0:
        d -= 90.0
    while d < -45.0:
        d += 90.0
    return d


# ---------------------------------------------------------------- result helpers
def is_terminal(res):
    flag = False
    try:
        if bool(res.terminated):
            flag = True
    except Exception:
        pass
    try:
        if bool(res.truncated):
            flag = True
    except Exception:
        pass
    return flag


def note(res, label):
    n = 0
    ok = False
    status = ""
    try:
        n = int(res.steps_executed)
    except Exception:
        n = 0
    try:
        ok = bool(res.ok)
    except Exception:
        ok = False
    try:
        status = str(res.status)
    except Exception:
        status = ""
    err = ""
    if not ok:
        try:
            err = str(res.error)[:200]
        except Exception:
            err = ""
    STEPS[0] += n
    term = is_terminal(res)
    if term:
        DONE[0] = True
    log("[motion]", label, "ok=", ok, "steps=", n, "total=", STEPS[0], "status=", status,
        "terminal=", term, err)
    return ok, n


def ee_pos():
    try:
        p = get_robot_state().end_effector_poses["primary"].position
        return (float(p[0]), float(p[1]), float(p[2]))
    except Exception:
        return None


def gripper_value():
    st = get_robot_state()
    raw = None
    try:
        raw = st.gripper_positions["primary"]
    except Exception:
        raw = None
    if raw is None:
        try:
            raw = st.grippers["primary"]
        except Exception:
            raw = None
    if raw is None:
        try:
            raw = st.gripper_position
        except Exception:
            raw = None
    if raw is None:
        return None
    try:
        return float(raw)
    except Exception:
        pass
    try:
        return float(raw.position)
    except Exception:
        pass
    try:
        return float(raw[0])
    except Exception:
        return None


JOINT_TOL = 0.5  # rad; the joint-space check is meaningless here (native controller resolves redundancy itself)


def goto(pos, quat, label, tol=0.015, max_steps=150, refine=True):
    # tol is an end-effector POSITION tolerance (m) checked by this program, not the joint tolerance
    if DONE[0]:
        return False
    target = Pose((float(pos[0]), float(pos[1]), float(pos[2])), quat, BASE)
    res = None
    try:
        res = move_to_pose(target, tolerance=JOINT_TOL, max_steps=max_steps)
    except Exception as exc:
        log("[motion]", label, "EXC", str(exc)[:300])
        return False
    ok, n = note(res, label)
    if (not ok) and n == 0 and not DONE[0]:
        # most often "planned trajectory exceeds max_steps": retry with a larger cap
        try:
            res = move_to_pose(target, tolerance=JOINT_TOL, max_steps=max_steps * 3)
            ok, n = note(res, label + "/retry")
        except Exception as exc:
            log("[motion]", label, "retry EXC", str(exc)[:300])
    err = None
    tries = 0
    while True:
        cur = ee_pos()
        if cur is None:
            break
        err = math.sqrt(sum((cur[i] - pos[i]) ** 2 for i in range(3)))
        if (not refine) or err <= tol or tries >= 2 or DONE[0]:
            break
        tries += 1
        try:
            res = move_to_pose(target, tolerance=JOINT_TOL, max_steps=40)
            ok, n = note(res, label + "/refine%d" % tries)
        except Exception as exc:
            log("[motion]", label, "refine EXC", str(exc)[:300])
            break
    log("   ee now", ee_pos(), "wanted", (round(pos[0], 4), round(pos[1], 4), round(pos[2], 4)),
        "err", None if err is None else round(err, 4))
    return err is not None and err <= max(tol, 0.02)


def grip_open(label):
    if DONE[0]:
        return False
    try:
        res = open_gripper()
        ok, n = note(res, label)
        return ok
    except Exception as exc:
        log("[gripper]", label, "EXC", str(exc)[:300])
        return False


def grip_close(label):
    if DONE[0]:
        return False
    try:
        res = close_gripper()
        ok, n = note(res, label)
        return ok
    except Exception as exc:
        log("[gripper]", label, "EXC", str(exc)[:300])
        return False


def hold(ticks, gripper, label):
    # advance time while holding the measured joints
    if DONE[0]:
        return
    try:
        st = get_robot_state()
        try:
            cmd = ArmCommand("joint_position", st.joint_positions["primary"], gripper_position=gripper,
                             embodiment=st.embodiment)
        except Exception:
            cmd = ArmCommand("joint_position", st.joint_positions["primary"], gripper_position=gripper)
        for tick in range(ticks):
            res = step(RobotAction(arms={"primary": cmd}))
            STEPS[0] += 1
            if is_terminal(res):
                DONE[0] = True
                log("[hold]", label, "terminal at tick", tick)
                return
    except Exception as exc:
        log("[hold]", label, "EXC", str(exc)[:300])


# ---------------------------------------------------------------- language parsing
COLOR_RGB = {
    "red": (1.0, 0.0, 0.0), "green": (0.0, 1.0, 0.0), "blue": (0.0, 0.0, 1.0),
    "yellow": (1.0, 1.0, 0.0), "purple": (0.5, 0.0, 0.5), "orange": (1.0, 0.5, 0.0),
    "pink": (1.0, 0.4, 0.7), "cyan": (0.0, 1.0, 1.0), "magenta": (1.0, 0.0, 1.0),
    "white": (1.0, 1.0, 1.0), "black": (0.1, 0.1, 0.1), "brown": (0.6, 0.3, 0.1),
    "gray": (0.5, 0.5, 0.5), "grey": (0.5, 0.5, 0.5), "violet": (0.5, 0.0, 1.0),
}
NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
}
MULTIPLIER_WORDS = {"once": 1, "twice": 2, "thrice": 3}


def tokenize(text):
    out = ""
    for ch in text.lower():
        if ch.isalnum():
            out += ch
        else:
            out += " "
    return out.split()


def as_number(tok):
    if tok in NUMBER_WORDS:
        return NUMBER_WORDS[tok]
    if tok.isdigit():
        return int(tok)
    return None


def parse_language(text):
    toks = tokenize(text)
    color = None
    for i, t in enumerate(toks):
        if t in COLOR_RGB:
            nxt = toks[i + 1:i + 3]
            if "cube" in nxt or "block" in nxt or "cubes" in nxt:
                color = t
                break
    if color is None:
        for t in toks:
            if t in COLOR_RGB:
                color = t
                break
    count = None
    for i, t in enumerate(toks):
        if t in MULTIPLIER_WORDS:
            count = MULTIPLIER_WORDS[t]
            break
        if t in ("time", "times") and i > 0:
            prev = toks[i - 1]
            extra = 0
            if prev in ("more", "additional", "extra") and i > 1:
                prev = toks[i - 2]
                extra = 1
            n = as_number(prev)
            if n is not None:
                count = n + extra
                break
    if count is None:
        for t in toks:
            n = as_number(t)
            if n is not None and 0 < n <= 20:
                count = n
                break
    if count is None:
        count = 1
    return color, count, toks


# ---------------------------------------------------------------- perception
def cloud_points(cloud, limit=2500):
    pts = []
    cols = []
    try:
        raw = cloud.points
    except Exception:
        return pts, cols
    n = len(raw)
    stride = 1
    if n > limit:
        stride = int(n / limit) + 1
    craw = None
    try:
        craw = cloud.colors
        if craw is not None and len(craw) != n:
            craw = None
    except Exception:
        craw = None
    i = 0
    while i < n:
        p = raw[i]
        pts.append((float(p[0]), float(p[1]), float(p[2])))
        if craw is not None:
            c = craw[i]
            cols.append((float(c[0]), float(c[1]), float(c[2])))
        i += stride
    return pts, cols


def rect_fit(xy):
    # brute-force minimum-area bounding rectangle (robust quantiles); returns yaw deg in [0,90)
    best = None
    for k in range(45):
        ang = k * 2.0
        c = math.cos(math.radians(ang))
        s = math.sin(math.radians(ang))
        us = [x * c + y * s for (x, y) in xy]
        vs = [-x * s + y * c for (x, y) in xy]
        u0 = q(us, 0.03)
        u1 = q(us, 0.97)
        v0 = q(vs, 0.03)
        v1 = q(vs, 0.97)
        area = (u1 - u0) * (v1 - v0)
        if best is None or area < best[0]:
            um = 0.5 * (u0 + u1)
            vm = 0.5 * (v0 + v1)
            cx = um * c - vm * s
            cy = um * s + vm * c
            best = (area, ang, cx, cy, u1 - u0, v1 - v0)
    return {"yaw": best[1], "cx": best[2], "cy": best[3], "du": best[4], "dv": best[5]}


def features(pts, cols):
    if len(pts) < 8:
        return None
    zs = [p[2] for p in pts]
    z_lo = q(zs, 0.05)
    z_hi = q(zs, 0.95)
    top = [(p[0], p[1]) for p in pts if p[2] > z_hi - 0.008]
    if len(top) < 8:
        top = [(p[0], p[1]) for p in pts if p[2] > 0.5 * (z_lo + z_hi)]
    if len(top) < 4:
        top = [(p[0], p[1]) for p in pts]
    rt = rect_fit(top)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    bx = 0.5 * (q(xs, 0.02) + q(xs, 0.98))
    by = 0.5 * (q(ys, 0.02) + q(ys, 0.98))
    ext = max(q(xs, 0.98) - q(xs, 0.02), q(ys, 0.98) - q(ys, 0.02))
    mean_rgb = None
    if len(cols) > 0:
        r = sum(c[0] for c in cols) / len(cols)
        g = sum(c[1] for c in cols) / len(cols)
        b = sum(c[2] for c in cols) / len(cols)
        scale = 1.0
        if max(r, g, b) > 1.5:
            scale = 255.0
        mean_rgb = (r / scale, g / scale, b / scale)
    return {
        "n": len(pts), "z_lo": z_lo, "z_hi": z_hi, "z_rng": z_hi - z_lo,
        "top_cx": rt["cx"], "top_cy": rt["cy"], "yaw": rt["yaw"],
        "top_du": rt["du"], "top_dv": rt["dv"],
        "bx": bx, "by": by, "ext": ext, "rgb": mean_rgb,
    }


def color_match(rgb, name):
    if rgb is None or name is None or name not in COLOR_RGB:
        return 0.5
    ref = COLOR_RGB[name]
    s1 = sum(rgb) + 1e-6
    s2 = sum(ref) + 1e-6
    d = sum(abs(rgb[i] / s1 - ref[i] / s2) for i in range(3))
    return max(0.0, 1.0 - d / 2.0)


def seg_candidates(camera, prompt, top_k=5):
    out = []
    try:
        found = segment_text(camera, prompt)
    except Exception as exc:
        log("[seg]", camera, prompt, "EXC", str(exc)[:200])
        return out
    try:
        if not found.ok:
            log("[seg]", camera, prompt, "not ok")
            return out
        segs = list(found.segmentations)
    except Exception as exc:
        log("[seg]", camera, prompt, "bad set", str(exc)[:200])
        return out
    for rank, cand in enumerate(segs[:top_k]):
        score = 0.0
        try:
            score = float(cand.score)
        except Exception:
            try:
                score = float(found.scores[rank])
            except Exception:
                score = 0.0
        cloud = None
        try:
            cloud = mask_to_point_cloud(cand, camera, target_frame=BASE)
        except Exception:
            try:
                cloud = mask_to_point_cloud(cand.mask, camera, target_frame=BASE)
            except Exception as exc:
                log("[seg]", camera, prompt, rank, "cloud EXC", str(exc)[:200])
                cloud = None
        if cloud is None:
            continue
        pts, cols = cloud_points(cloud)
        f = features(pts, cols)
        if f is None:
            continue
        f["score"] = score
        f["prompt"] = prompt
        f["rank"] = rank
        f["camera"] = camera
        out.append(f)
        log("[seg]", camera, "'" + prompt + "'", rank, "score=%.3f n=%d c=(%.3f,%.3f) z=[%.3f,%.3f] ext=%.3f top=%.3fx%.3f yaw=%.0f rgb=%s" % (
            score, f["n"], f["bx"], f["by"], f["z_lo"], f["z_hi"], f["ext"], f["top_du"], f["top_dv"], f["yaw"],
            str(None if f["rgb"] is None else tuple(round(v, 2) for v in f["rgb"]))))
    return out


def dist_xy(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


def cube_like(f, table_z):
    h = f["z_hi"] - table_z if table_z is not None else f["z_rng"]
    side = max(f["top_du"], f["top_dv"])
    return 0.012 < h < 0.09 and side < 0.10 and f["ext"] < 0.14


def find_cube(camera, color, table_z, near=None, near_tol=0.05, exclude=None):
    prompts = []
    if color is not None:
        prompts.append(color + " cube")
        prompts.append(color + " block")
    prompts.append("cube")
    best = None
    for prompt in prompts:
        cands = seg_candidates(camera, prompt)
        for f in cands:
            if not cube_like(f, table_z):
                continue
            if near is not None and dist_xy((f["top_cx"], f["top_cy"]), near) > near_tol:
                continue
            if exclude is not None:
                skip = False
                for ex in exclude:
                    if dist_xy((f["bx"], f["by"]), ex) < 0.025 and f["z_rng"] < 0.012:
                        skip = True
                if skip:
                    continue
            cm = color_match(f["rgb"], color)
            total = f["score"] + 1.5 * cm + (0.2 if prompt != "cube" else 0.0)
            f["total"] = total
            f["cm"] = cm
            if best is None or total > best["total"]:
                best = f
        if best is not None and best["score"] > 0.5 and best["cm"] > 0.6:
            break
    if best is not None:
        log("[cube]", camera, "chosen prompt=", best["prompt"], "rank=", best["rank"], "total=%.2f cm=%.2f" % (best["total"], best["cm"]))
    return best


def estimate_table_z(camera):
    zs = []
    for prompt in ("table", "table surface"):
        try:
            found = segment_text(camera, prompt)
            if not found.ok or len(found.segmentations) == 0:
                continue
            cloud = mask_to_point_cloud(found.segmentations[0], camera, target_frame=BASE)
            pts, cols = cloud_points(cloud, limit=4000)
            if len(pts) > 50:
                zs = [p[2] for p in pts]
                break
        except Exception as exc:
            log("[table]", prompt, "EXC", str(exc)[:200])
    if len(zs) == 0:
        return None
    return q(zs, 0.5)


def find_target(camera, table_z, cube):
    prompts = ("red and white target", "target", "bullseye target on the table",
               "round flat disk", "red circle")
    best = None
    for prompt in prompts:
        for f in seg_candidates(camera, prompt):
            flat = f["z_rng"] < 0.015
            if table_z is not None:
                flat = flat and (f["z_hi"] - table_z) < 0.02
            if not flat:
                continue
            if f["ext"] < 0.02 or f["ext"] > 0.30:
                continue
            if cube is not None and dist_xy((f["bx"], f["by"]), (cube["top_cx"], cube["top_cy"])) < 0.015 and f["ext"] < 0.06:
                continue
            total = f["score"]
            if best is None or total > best["score"]:
                best = f
        if best is not None and best["score"] > 0.5:
            break
    return best


def find_button(camera, table_z, cube, target):
    prompts = ("button", "push button", "round button", "red button")
    best = None
    for prompt in prompts:
        for f in seg_candidates(camera, prompt):
            if f["ext"] > 0.25:
                continue
            if cube is not None and dist_xy((f["bx"], f["by"]), (cube["top_cx"], cube["top_cy"])) < 0.03:
                continue
            if target is not None and dist_xy((f["bx"], f["by"]), (target["bx"], target["by"])) < 0.03 and f["z_rng"] < 0.015:
                continue
            if best is None or f["score"] > best["score"]:
                best = f
        if best is not None and best["score"] > 0.5:
            break
    return best


# ---------------------------------------------------------------- setup
report = {}
state0 = get_robot_state()
BASE = state0.base_frame
language = ""
try:
    language = str(get_task_context().language)
except Exception as exc:
    log("language EXC", str(exc)[:200])
log("LANGUAGE:", language)
report["language"] = language

try:
    log("controller:", str(cam_robomme.get_controller_metadata())[:1500])
except Exception as exc:
    log("controller meta EXC", str(exc)[:200])
try:
    log("task meta:", str(cam_robomme.get_task_metadata())[:1500])
except Exception as exc:
    log("task meta EXC", str(exc)[:200])
try:
    video = cam_robomme.get_conditioning_video()
    try:
        log("conditioning video len:", len(video))
    except Exception:
        pass
    log("conditioning video:", str(video)[:600])
except Exception as exc:
    log("conditioning video EXC", str(exc)[:200])

FRONT = "front"
WRIST = "wrist"
try:
    obs = get_observation()
    names = list(obs.cameras.keys())
    log("cameras:", names)
    if FRONT not in names and len(names) > 0:
        FRONT = names[0]
    if WRIST not in names:
        for nm in names:
            if "wrist" in nm or "hand" in nm:
                WRIST = nm
except Exception as exc:
    log("observation EXC", str(exc)[:200])

color, count, toks = parse_language(language)
log("parsed color=", color, "count=", count)
report["color"] = color
report["count"] = count

home_pose = state0.end_effector_poses["primary"]
home_q = tuple(float(v) for v in home_pose.quaternion_wxyz)
home_p = (float(home_pose.position[0]), float(home_pose.position[1]), float(home_pose.position[2]))
log("home ee", home_p, home_q, "frame", BASE)
zax = tool_z_axis(home_q)
if zax[2] < -0.9:
    DOWN = qnorm(home_q)
else:
    DOWN = qnorm(qmul(qz(math.degrees(math.atan2(tool_x_axis(home_q)[1], tool_x_axis(home_q)[0]))), (0.0, 1.0, 0.0, 0.0)))
    log("home not pointing down; using constructed downward quaternion", DOWN)
xa = tool_x_axis(DOWN)
ALPHA0 = math.degrees(math.atan2(xa[1], xa[0]))
g_open = gripper_value()
log("gripper reading at start", g_open)


def grasp_quat(cube_yaw):
    theta = wrap90(cube_yaw - ALPHA0)
    return qnorm(qmul(qz(theta), DOWN))


# ---------------------------------------------------------------- perceive scene (arm at home)
table_z = estimate_table_z(FRONT)
log("table_z", table_z)
cube = find_cube(FRONT, color, table_z)
if cube is None and table_z is not None:
    cube = find_cube(FRONT, color, None)
target = find_target(FRONT, table_z, cube)
button = find_button(FRONT, table_z, cube, target)
if table_z is None:
    lows = [f["z_lo"] for f in (cube, target) if f is not None]
    if len(lows) > 0:
        table_z = min(lows)
log("cube", None if cube is None else (round(cube["top_cx"], 4), round(cube["top_cy"], 4), round(cube["z_hi"], 4), cube["yaw"]))
log("target", None if target is None else (round(target["bx"], 4), round(target["by"], 4), round(target["z_hi"], 4), round(target["ext"], 4)))
log("button", None if button is None else (round(button["bx"], 4), round(button["by"], 4), round(button["z_hi"], 4), round(button["ext"], 4)))
report["cube0"] = None if cube is None else [cube["top_cx"], cube["top_cy"], cube["z_hi"], cube["yaw"]]
report["target"] = None if target is None else [target["bx"], target["by"], target["z_hi"]]
report["button"] = None if button is None else [button["bx"], button["by"], button["z_hi"]]
report["table_z"] = table_z

if table_z is None:
    table_z = 0.0 if cube is None else cube["z_lo"]

obstacle_top = table_z + 0.05
for f in (cube, target, button):
    if f is not None:
        obstacle_top = max(obstacle_top, f["z_hi"])


def grasp_offset(f):
    h = f["z_hi"] - table_z
    if h < 0.015 or h > 0.09:
        h = max(0.02, min(0.08, f["z_rng"]))
    off = h - min(0.5 * h, 0.025)
    return max(0.012, off), h


def held_check(label):
    g = gripper_value()
    log("[grasp-check]", label, "gripper", g, "open ref", g_open)
    return g


def verify_lift(xy, label):
    # vision check after a lift: 'held', 'dropped' (with the on-table feature) or 'unknown'

    lifted = None
    on_table = None
    prompts = []
    if color is not None:
        prompts.append(color + " cube")
    prompts.append("cube")
    for prompt in prompts:
        for f in seg_candidates(FRONT, prompt):
            if max(f["top_du"], f["top_dv"]) > 0.09:
                continue
            if dist_xy((f["top_cx"], f["top_cy"]), xy) > 0.06:
                continue
            cm = color_match(f["rgb"], color)
            if cm < 0.45:
                continue
            if f["z_lo"] > table_z + 0.05:
                if lifted is None or f["score"] > lifted["score"]:
                    lifted = f
            elif cube_like(f, table_z) and f["z_hi"] < table_z + 0.07:
                if on_table is None or f["score"] > on_table["score"]:
                    on_table = f
        if lifted is not None or on_table is not None:
            break
    verdict = "unknown"
    if lifted is not None:
        verdict = "held"
    elif on_table is not None:
        verdict = "dropped"
    log("[verify-lift]", label, verdict)
    return verdict, on_table


def pick_from_scene(cube_f, attempt):
    # approach a cube seen on the table, refine with the wrist camera, grasp

    off, h = grasp_offset(cube_f)
    cx, cy, yaw = cube_f["top_cx"], cube_f["top_cy"], cube_f["yaw"]
    top_z = cube_f["z_hi"]
    hover_z = max(top_z + 0.10, obstacle_top + 0.06)
    quat = grasp_quat(yaw)
    grip_open("open/pick%d" % attempt)
    goto((cx, cy, hover_z), quat, "pregrasp%d" % attempt, tol=0.02, max_steps=200)
    # wrist refinement
    try:
        wf = find_cube(WRIST, color, table_z, near=(cx, cy), near_tol=0.04)
        if wf is not None and abs(wf["z_hi"] - top_z) < 0.025:
            log("[refine] wrist cube", round(wf["top_cx"], 4), round(wf["top_cy"], 4), round(wf["z_hi"], 4), wf["yaw"],
                "vs front", round(cx, 4), round(cy, 4), round(top_z, 4), yaw)
            cx, cy = wf["top_cx"], wf["top_cy"]
            if max(wf["top_du"], wf["top_dv"]) < 0.08 and min(wf["top_du"], wf["top_dv"]) > 0.01:
                yaw = wf["yaw"]
            quat = grasp_quat(yaw)
        else:
            log("[refine] wrist refinement rejected/unavailable")
    except Exception as exc:
        log("[refine] EXC", str(exc)[:200])
    grasp_z = table_z + off
    goto((cx, cy, grasp_z + 0.04), quat, "pre-descend%d" % attempt, tol=0.015, max_steps=120)
    goto((cx, cy, grasp_z), quat, "descend%d" % attempt, tol=0.01, max_steps=120)
    grip_close("close%d" % attempt)
    held_check("pick%d" % attempt)
    return (cx, cy, grasp_z), quat, off


def relocalize_cube():
    try:
        r = go_home()
        note(r, "home-for-relocalize")
    except Exception as exc:
        log("home EXC", str(exc)[:200])
    f = find_cube(FRONT, color, table_z)
    return f


cycles_done = 0
transit_z = None
release_xy = None
release_z = None
place_quat = None
offset = None
try:
    if cube is None:
        raise ValueError("target cube not found")
    if target is None:
        raise ValueError("target disk not found")
    tgt_xy = (target["bx"], target["by"])
    tgt_top = target["z_hi"]
    cur_cube = cube
    for cycle in range(count):
        if DONE[0]:
            break
        log("=== cycle", cycle + 1, "of", count, "steps so far", STEPS[0])
        if cycle == 0 or release_xy is None:
            attempt = 0
            gpos = None
            gquat = DOWN
            while attempt < 3 and not DONE[0]:
                gpos, gquat, off = pick_from_scene(cur_cube, attempt)
                offset = off
                transit_z = max(gpos[2] + 0.12, obstacle_top + 0.05 + offset)
                goto((gpos[0], gpos[1], transit_z), gquat, "lift%d-%d" % (cycle, attempt), tol=0.02, max_steps=150)
                verdict, on_table = verify_lift((gpos[0], gpos[1]), "pick%d" % attempt)
                if verdict != "dropped":
                    break
                attempt += 1
                grip_open("open/miss")
                if on_table is not None:
                    cur_cube = on_table
                else:
                    nf = relocalize_cube()
                    if nf is not None:
                        cur_cube = nf
            place_quat = gquat
            release_xy = tgt_xy
            release_z = tgt_top + offset + 0.008
            goto((release_xy[0], release_xy[1], transit_z), place_quat, "transit%d" % cycle, tol=0.02, max_steps=250)
            goto((release_xy[0], release_xy[1], release_z + 0.04), place_quat, "lower%d" % cycle, tol=0.015, max_steps=150)
            goto((release_xy[0], release_xy[1], release_z), place_quat, "place%d" % cycle, tol=0.01, max_steps=100)
            grip_open("release%d" % cycle)
            hold(3, 1.0, "settle%d" % cycle)
        else:
            # cube rests on the target between the open fingers: regrasp in place
            regrasp_z = tgt_top + offset
            goto((release_xy[0], release_xy[1], regrasp_z), place_quat, "regrasp-descend%d" % cycle, tol=0.01, max_steps=60)
            grip_close("close%d" % cycle)
            held_check("regrasp%d" % cycle)
            lift_z = max(release_z + 0.12, table_z + 0.14)
            goto((release_xy[0], release_xy[1], lift_z), place_quat, "lift%d" % cycle, tol=0.02, max_steps=150)
            verdict, on_table = verify_lift(release_xy, "regrasp%d" % cycle)
            if verdict == "dropped":
                grip_open("open/regrasp-miss")
                nf = on_table
                if nf is None:
                    nf = relocalize_cube()
                if nf is not None and not DONE[0]:
                    gpos, gquat, off = pick_from_scene(nf, 9)
                    place_quat = gquat
                    goto((gpos[0], gpos[1], lift_z), place_quat, "lift%d-recover" % cycle, tol=0.02, max_steps=150)
                    goto((release_xy[0], release_xy[1], lift_z), place_quat, "transit%d-recover" % cycle, tol=0.02, max_steps=250)
            goto((release_xy[0], release_xy[1], release_z + 0.03), place_quat, "lower%d" % cycle, tol=0.015, max_steps=150)
            goto((release_xy[0], release_xy[1], release_z), place_quat, "place%d" % cycle, tol=0.01, max_steps=80)
            grip_open("release%d" % cycle)
            hold(3, 1.0, "settle%d" % cycle)
        if not DONE[0]:
            cycles_done = cycle + 1
except Exception as exc:
    log("PICK/PLACE PHASE EXC", str(exc)[:300])
report["cycles_done"] = cycles_done
log("pick/place cycles done", cycles_done, "steps", STEPS[0])

# ---------------------------------------------------------------- press the button
pressed = False
try:
    if not DONE[0] and release_xy is not None:
        goto((release_xy[0], release_xy[1], release_z + 0.10), place_quat, "retreat-final", tol=0.02, max_steps=150)
    if button is None and not DONE[0]:
        try:
            note(go_home(), "home-for-button")
        except Exception as exc:
            log("home EXC", str(exc)[:200])
        button = find_button(FRONT, table_z, None, target)
    if button is None:
        raise ValueError("button not found")
    grip_close("fist")
    b_top = button["z_hi"]
    bx, by = 0.5 * (button["top_cx"] + button["bx"]), 0.5 * (button["top_cy"] + button["by"])
    if max(button["top_du"], button["top_dv"]) > 0.12:
        bx, by = button["bx"], button["by"]
    log("button press target", round(bx, 4), round(by, 4), round(b_top, 4))
    hover = max(b_top + 0.10, obstacle_top + 0.06)
    cur = ee_pos()
    if cur is not None:
        hover = max(hover, cur[2])
    bq = DOWN
    goto((bx, by, hover), bq, "button-hover", tol=0.02, max_steps=250)
    try:
        wb = None
        for prompt in ("button", "round button", "push button"):
            for f in seg_candidates(WRIST, prompt):
                if f["ext"] > 0.12 or dist_xy((f["bx"], f["by"]), (bx, by)) > 0.03:
                    continue
                if abs(f["z_hi"] - b_top) > 0.02:
                    continue
                if wb is None or f["score"] > wb["score"]:
                    wb = f
            if wb is not None:
                break
        if wb is not None:
            nbx = 0.5 * (wb["top_cx"] + wb["bx"])
            nby = 0.5 * (wb["top_cy"] + wb["by"])
            log("[refine] wrist button", round(nbx, 4), round(nby, 4), round(wb["z_hi"], 4), "vs front", round(bx, 4), round(by, 4), round(b_top, 4))
            bx, by = nbx, nby
        else:
            log("[refine] wrist button unavailable")
    except Exception as exc:
        log("[refine] button EXC", str(exc)[:200])
    goto((bx, by, b_top + 0.025), bq, "button-approach", tol=0.015, max_steps=120)
    depth = 0.0
    while depth <= 0.035 and not DONE[0]:
        goto((bx, by, b_top - depth), bq, "press-%.3f" % depth, tol=0.01, max_steps=30, refine=False)
        depth += 0.0075
    goto((bx, by, b_top - 0.035), bq, "press-hold", tol=0.01, max_steps=15, refine=False)
    goto((bx, by, b_top + 0.05), bq, "button-release", tol=0.02, max_steps=80)
    if not DONE[0]:
        # second, deeper press in case the first did not register
        depth = 0.02
        while depth <= 0.05 and not DONE[0]:
            goto((bx, by, b_top - depth), bq, "press2-%.3f" % depth, tol=0.01, max_steps=30, refine=False)
            depth += 0.01
        goto((bx, by, b_top + 0.05), bq, "button-release2", tol=0.02, max_steps=80)
    pressed = True
except Exception as exc:
    log("BUTTON PHASE EXC", str(exc)[:300])

report["pressed"] = pressed
report["terminated"] = DONE[0]
report["steps"] = STEPS[0]
report["log_tail"] = LOG[-60:]
log("final steps", STEPS[0], "terminated", DONE[0])
result = report

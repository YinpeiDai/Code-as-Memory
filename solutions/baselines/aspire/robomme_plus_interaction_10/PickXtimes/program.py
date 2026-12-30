import math

# PickXtimes: pick the named cube, place it on the target, repeat N times in total,
# then press the button.  Every pose / dimension below is derived from perception at
# runtime; only generic relative offsets, tolerances and step caps are constants.

REPORT = {"log": [], "steps": 0}
STATE = {"steps": 0, "terminated": False}
STEP_BUDGET = 1450
SURVEY_TICKS = 240
REACH_R = 0.66
INTERCEPT_PRE = 0.45


def log(*parts):
    msg = " ".join(str(p) for p in parts)
    print(msg)
    if len(REPORT["log"]) < 400:
        REPORT["log"].append(msg)


# --------------------------------------------------------------------------- language
NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "single": 1,
}
ADVERB_COUNTS = {"once": 1, "twice": 2, "thrice": 3}
COLOR_PROTOS = {
    "red": (1.0, 0.0, 0.0), "green": (0.0, 1.0, 0.0), "blue": (0.0, 0.0, 1.0),
    "yellow": (1.0, 1.0, 0.0), "purple": (0.7, 0.0, 1.0), "orange": (1.0, 0.5, 0.0),
    "pink": (1.0, 0.45, 0.7), "cyan": (0.0, 1.0, 1.0), "white": (1.0, 1.0, 1.0),
    "brown": (1.0, 0.55, 0.25), "gray": (1.0, 1.0, 1.0), "grey": (1.0, 1.0, 1.0),
    "black": (0.0, 0.0, 0.0),
}


def tokens_of(text):
    t = str(text).lower()
    for ch in ",.;:!?()\"'":
        t = t.replace(ch, " ")
    t = t.replace("-", " ")
    return t.split()


def number_of(word):
    if word in NUMBER_WORDS:
        return NUMBER_WORDS[word]
    w = word
    if len(w) > 1 and (w.endswith("x")):
        w = w[:-1]
    digits = ""
    for ch in w:
        if ch in "0123456789":
            digits = digits + ch
        else:
            break
    if digits != "" and len(digits) == len(w):
        return int(digits)
    return None


def parse_count(text):
    toks = tokens_of(text)
    for i, w in enumerate(toks):
        if w in ADVERB_COUNTS:
            return ADVERB_COUNTS[w], "adverb:" + w
        if w.startswith("time") and i > 0:
            n = number_of(toks[i - 1])
            extra = 0
            if n is None and i > 1 and toks[i - 1] in ("more", "additional", "extra", "further"):
                n = number_of(toks[i - 2])
                extra = 1
            if n is not None:
                return n + extra, "times:" + " ".join(toks[max(0, i - 2):i + 1])
    for i, w in enumerate(toks):
        if len(w) > 1 and w.endswith("x") and number_of(w) is not None:
            return number_of(w), "nx"
    for i, w in enumerate(toks):
        if w in ("x", "times") and i + 1 < len(toks):
            n = number_of(toks[i + 1])
            if n is not None:
                return n, "x-prefix"
    return 1, "default"


def parse_color(text):
    toks = tokens_of(text)
    for i, w in enumerate(toks):
        if w in ("cube", "cubes", "block", "blocks", "box"):
            for j in range(i - 1, max(-1, i - 4), -1):
                if toks[j] in COLOR_PROTOS:
                    return toks[j]
    for banned in (("target", "button", "and"), ("target", "button")):
        for i, w in enumerate(toks):
            if w in COLOR_PROTOS:
                nxt = toks[i + 1] if i + 1 < len(toks) else ""
                if nxt not in banned:
                    return w
    return None


# --------------------------------------------------------------------------- utilities
def quantile(values, fraction):
    ordered = sorted(values)
    if len(ordered) == 0:
        return None
    idx = int((len(ordered) - 1) * fraction)
    return ordered[idx]


def to_float(v):
    try:
        return float(v)
    except Exception:
        pass
    try:
        return to_float(v["primary"])
    except Exception:
        pass
    try:
        vals = [float(x) for x in v]
        if len(vals) > 0:
            return sum(vals) / len(vals)
    except Exception:
        pass
    return None


def result_steps(res):
    try:
        n = int(res.steps_executed)
    except Exception:
        n = 0
    STATE["steps"] = STATE["steps"] + n
    REPORT["steps"] = STATE["steps"]
    try:
        if bool(res.terminated) or bool(res.truncated):
            if not STATE["terminated"]:
                log("environment reports terminal flag after", STATE["steps"], "steps")
            STATE["terminated"] = True
    except Exception:
        pass
    return n


def res_ok(res):
    try:
        return bool(res.ok)
    except Exception:
        return False


def res_status(res):
    out = ""
    try:
        out = str(res.status)
    except Exception:
        pass
    try:
        out = out + " " + str(res.error)[:200]
    except Exception:
        pass
    return out


def ee_pose():
    st = get_robot_state()
    try:
        return st.end_effector_poses["primary"]
    except Exception:
        return st.end_effector_poses[0]


def ee_position():
    try:
        p = ee_pose().position
        return (float(p[0]), float(p[1]), float(p[2]))
    except Exception:
        return None


def gripper_reading():
    try:
        st = get_robot_state()
    except Exception:
        return None
    for k in range(6):
        try:
            if k == 0:
                v = st.gripper_positions["primary"]
            elif k == 1:
                v = st.gripper_positions
            elif k == 2:
                v = st.grippers["primary"]
            elif k == 3:
                v = st.grippers
            elif k == 4:
                v = st.gripper_widths
            else:
                v = st.gripper_state
        except Exception:
            continue
        f = to_float(v)
        if f is not None:
            return f
    return None


# --------------------------------------------------------------------------- quaternions
def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )


def qnorm(q):
    n = math.sqrt(sum(c * c for c in q))
    if n < 1e-9:
        return (1.0, 0.0, 0.0, 0.0)
    return tuple(c / n for c in q)


def yaw_of_quat(q):
    w, x, y, z = q
    # x-axis of the tool expressed in base frame, projected on the table plane
    xx = 1.0 - 2.0 * (y * y + z * z)
    xy = 2.0 * (x * y + w * z)
    return math.atan2(xy, xx)


def wrap90(angle):
    # map to [-pi/4, pi/4)
    q = math.pi / 2.0
    a = (angle + q / 2.0) % q
    return a - q / 2.0


# --------------------------------------------------------------------------- motion
GRIP = {"cmd": 1.0}
SETTLE_MAX = 22


def make_action(q, g):
    qq = [float(v) for v in q]
    try:
        cmd = ArmCommand("joint_position", qq, gripper_position=float(g), embodiment=EMBODIMENT)
    except Exception:
        cmd = ArmCommand("joint_position", qq, gripper_position=float(g))
    return RobotAction(arms={"primary": cmd})


def step_once(q):
    if STATE["terminated"]:
        return False
    try:
        res = step(make_action(q, GRIP["cmd"]))
    except Exception as e:
        log("step exception", str(e)[:200])
        STATE["terminated"] = True
        return False
    STATE["steps"] = STATE["steps"] + 1
    REPORT["steps"] = STATE["steps"]
    try:
        if bool(res.terminated) or bool(res.truncated):
            log("environment reports terminal flag after", STATE["steps"], "steps")
            STATE["terminated"] = True
            return False
    except Exception:
        pass
    return True


def move_pose(pos, quat, tol, max_steps, label, contact=False):
    """Plan with the default IK+interpolation, then step each waypoint once and hold the
    final waypoint only until the measured TCP position converges (Cartesian) or stalls.
    The native controller tracks a TCP target, so the measured joints never meet the
    harness's joint tolerance; waiting on it wastes ~120 steps per move."""
    if STATE["terminated"]:
        return False
    target = Pose((float(pos[0]), float(pos[1]), float(pos[2])), tuple(quat), BASE)
    try:
        plan = plan_motion(target)
    except Exception as e:
        log("plan", label, "exception", str(e)[:200])
        return False
    if not res_ok(plan):
        log("plan", label, "failed:", res_status(plan)[:200])
        return False
    try:
        qs = plan.trajectory.joint_positions
        n = len(qs)
    except Exception as e:
        log("plan", label, "no trajectory", str(e)[:120])
        return False
    start = STATE["steps"]
    for i in range(n):
        if not step_once(qs[i]):
            return False
        if HOOK["fn"] is not None and i % HOOK["every"] == 0:
            HOOK["fn"]()
    final_q = qs[n - 1]
    prev = ee_position()
    still = 0
    ok = False
    for k in range(SETTLE_MAX):
        here = ee_position()
        if here is not None:
            d = math.sqrt(sum((here[j] - pos[j]) ** 2 for j in range(3)))
            if d < tol:
                ok = True
                break
            if prev is not None and k > 0:
                mv = math.sqrt(sum((here[j] - prev[j]) ** 2 for j in range(3)))
                if mv < 0.0008:
                    still = still + 1
                else:
                    still = 0
                if still >= 3:
                    break
            prev = here
        if not step_once(final_q):
            return False
    here = ee_position()
    d = None
    if here is not None:
        d = math.sqrt(sum((here[j] - pos[j]) ** 2 for j in range(3)))
        if d < max(tol, 0.006):
            ok = True
    log("move", label, "waypoints", n, "steps", STATE["steps"] - start, "err", None if d is None else round(d, 4), "ok", ok)
    return ok or contact


def do_gripper(close):
    if STATE["terminated"]:
        return
    try:
        if close:
            res = close_gripper()
            GRIP["cmd"] = 0.0
        else:
            res = open_gripper()
            GRIP["cmd"] = 1.0
        result_steps(res)
    except Exception as e:
        log("gripper exception", str(e)[:200])


# --------------------------------------------------------------------------- perception
def cloud_points(cand, camera):
    pc = None
    for attempt in range(4):
        try:
            if attempt == 0:
                pc = mask_to_point_cloud(cand, camera, target_frame=BASE)
            elif attempt == 1:
                pc = mask_to_point_cloud(cand.mask, camera, target_frame=BASE)
            elif attempt == 2:
                pc = mask_to_point_cloud(cand, camera, frame=BASE)
            else:
                pc = mask_to_point_cloud(cand.mask, camera, frame=BASE)
            break
        except Exception:
            pc = None
    if pc is None:
        return None, None
    try:
        raw = pc.points
        n = len(raw)
    except Exception:
        return None, None
    raw_colors = None
    for k in range(3):
        try:
            if k == 0:
                raw_colors = pc.colors
            elif k == 1:
                raw_colors = pc.rgb
            else:
                raw_colors = pc.point_colors
            if raw_colors is not None and len(raw_colors) == n:
                break
            raw_colors = None
        except Exception:
            raw_colors = None
    stride = max(1, n // 2500)
    pts = []
    cols = []
    for i in range(0, n, stride):
        p = raw[i]
        x = float(p[0])
        y = float(p[1])
        z = float(p[2])
        if not (x == x and y == y and z == z):
            continue
        if abs(x) > 5.0 or abs(y) > 5.0 or abs(z) > 5.0:
            continue
        pts.append((x, y, z))
        if raw_colors is not None:
            try:
                c = raw_colors[i]
                cols.append((float(c[0]), float(c[1]), float(c[2])))
            except Exception:
                pass
    if len(cols) != len(pts):
        cols = None
    return pts, cols


def candidates(camera, prompt, limit):
    try:
        seg = segment_text(camera, prompt)
    except Exception as e:
        log("segment_text", camera, prompt, "exception", str(e)[:160])
        return []
    try:
        if not bool(seg.ok):
            return []
    except Exception:
        pass
    found = []
    try:
        found = list(seg.segmentations)
    except Exception:
        try:
            found = list(seg.masks)
        except Exception:
            found = []
    return found[:limit]


def cand_score(c):
    try:
        return float(c.score)
    except Exception:
        return 0.0


def describe(pts, cols):
    """Robust stats of an object cloud: trimmed around the xy median."""
    if pts is None or len(pts) < 8:
        return None
    mx = quantile([p[0] for p in pts], 0.5)
    my = quantile([p[1] for p in pts], 0.5)
    keep = []
    keep_cols = []
    for i, p in enumerate(pts):
        if abs(p[0] - mx) < 0.08 and abs(p[1] - my) < 0.08:
            keep.append(p)
            if cols is not None:
                keep_cols.append(cols[i])
    if len(keep) < 8:
        return None
    xs = [p[0] for p in keep]
    ys = [p[1] for p in keep]
    zs = [p[2] for p in keep]
    ztop = quantile(zs, 0.92)
    top = [p for p in keep if p[2] > ztop - 0.008]
    if len(top) < 3:
        top = keep
    cx = sum(p[0] for p in top) / len(top)
    cy = sum(p[1] for p in top) / len(top)
    info = {
        "n": len(keep),
        "cx": cx, "cy": cy,
        "mx": sum(xs) / len(xs), "my": sum(ys) / len(ys),
        "ztop": ztop, "zlow": quantile(zs, 0.03), "zmed": quantile(zs, 0.5),
        "sx": quantile(xs, 0.95) - quantile(xs, 0.05),
        "sy": quantile(ys, 0.95) - quantile(ys, 0.05),
        "top": top,
        "rgb": None,
    }
    if cols is not None and len(keep_cols) > 0:
        r = sum(c[0] for c in keep_cols) / len(keep_cols)
        g = sum(c[1] for c in keep_cols) / len(keep_cols)
        b = sum(c[2] for c in keep_cols) / len(keep_cols)
        if max(r, g, b) > 1.5:
            r, g, b = r / 255.0, g / 255.0, b / 255.0
        info["rgb"] = (r, g, b)
    return info


def color_distance(rgb, name):
    if rgb is None or name not in COLOR_PROTOS:
        return None
    m = max(rgb)
    if name == "black":
        return m
    if m < 0.12:
        return 2.0
    v = (rgb[0] / m, rgb[1] / m, rgb[2] / m)
    p = COLOR_PROTOS[name]
    return math.sqrt(sum((v[k] - p[k]) ** 2 for k in range(3)))


def nearest_color(rgb):
    best = None
    for name in ("red", "green", "blue", "yellow", "purple", "orange", "pink", "cyan", "white", "black"):
        d = color_distance(rgb, name)
        if d is None:
            continue
        if best is None or d < best[0]:
            best = (d, name)
    return None if best is None else best[1]


def saturation(rgb):
    if rgb is None:
        return None
    m = max(rgb)
    if m < 1e-6:
        return 0.0
    return (m - min(rgb)) / m


def find_cube(cameras, color, table_z, max_height, near=None, near_radius=None):
    prompts = []
    if color is not None:
        prompts.append(color + " cube")
        prompts.append(color + " block")
    prompts.append("cube")
    best = None
    for cam in cameras:
        for prompt in prompts:
            cands = candidates(cam, prompt, 5)
            for idx, c in enumerate(cands):
                pts, cols = cloud_points(c, cam)
                info = describe(pts, cols)
                if info is None:
                    continue
                if info["sx"] > 0.10 or info["sy"] > 0.10:
                    continue
                if table_z is not None:
                    height = info["ztop"] - table_z
                    if height < 0.012 or height > max_height:
                        continue
                if near is not None and near_radius is not None:
                    d = math.sqrt((info["cx"] - near[0]) ** 2 + (info["cy"] - near[1]) ** 2)
                    if d > near_radius:
                        continue
                cdist = color_distance(info["rgb"], color) if color is not None else None
                ncol = nearest_color(info["rgb"])
                matched = 1
                if cdist is not None and color is not None:
                    if ncol == color:
                        matched = 2
                    elif cdist > 0.7:
                        matched = 0
                score = cand_score(c)
                key = (matched, -(cdist if cdist is not None else 0.5), score)
                info["cam"] = cam
                info["prompt"] = prompt
                info["score"] = score
                info["color_seen"] = ncol
                if best is None or key > best[0]:
                    best = (key, idx, info)
            if best is not None and best[0][0] >= 2:
                break
        if best is not None and best[0][0] >= 1:
            break
    if best is None or best[0][0] == 0:
        return None
    return best[2]


def find_flat(cameras, prompts, table_z, kind, exclude=None):
    best = None
    for cam in cameras:
        for prompt in prompts:
            cands = candidates(cam, prompt, 5)
            for idx, c in enumerate(cands):
                pts, cols = cloud_points(c, cam)
                info = describe(pts, cols)
                if info is None:
                    continue
                height = None if table_z is None else info["ztop"] - table_z
                sat = saturation(info["rgb"])
                if kind == "target":
                    if info["sx"] < 0.02 or info["sy"] < 0.02 or info["sx"] > 0.2 or info["sy"] > 0.2:
                        continue
                    if height is not None and height > 0.03:
                        continue
                else:
                    if info["sx"] > 0.14 or info["sy"] > 0.14 or info["sx"] < 0.01 or info["sy"] < 0.01:
                        continue
                    if height is not None and (height < 0.012 or height > 0.09):
                        continue
                    if sat is not None and sat > 0.6:
                        continue
                    clash = False
                    if exclude is not None:
                        for ex in exclude:
                            if math.sqrt((info["cx"] - ex[0]) ** 2 + (info["cy"] - ex[1]) ** 2) < ex[2]:
                                clash = True
                    if clash:
                        continue
                score = cand_score(c)
                info["cam"] = cam
                info["prompt"] = prompt
                info["score"] = score
                if best is None or score > best[0]:
                    best = (score, info)
            if best is not None and best[0] > 0.3:
                return best[1]
        if best is not None:
            return best[1]
    return None if best is None else best[1]


def estimate_table_z(cameras):
    for cam in cameras:
        for prompt in ("table", "wooden table", "table surface"):
            cands = candidates(cam, prompt, 2)
            for c in cands:
                pts, cols = cloud_points(c, cam)
                if pts is None or len(pts) < 200:
                    continue
                z = quantile([p[2] for p in pts], 0.5)
                log("table from", cam, prompt, "n", len(pts), "z", round(z, 4))
                return z
    return None


def min_area_yaw(top):
    if top is None or len(top) < 6:
        return None
    best = None
    for step_i in range(45):
        a = math.radians(2.0 * step_i)
        ca = math.cos(a)
        sa = math.sin(a)
        us = [p[0] * ca + p[1] * sa for p in top]
        vs = [-p[0] * sa + p[1] * ca for p in top]
        area = (quantile(us, 0.95) - quantile(us, 0.05)) * (quantile(vs, 0.95) - quantile(vs, 0.05))
        if best is None or area < best[0]:
            best = (area, a)
    return wrap90(best[1])


def combine_yaws(yaws):
    sx = 0.0
    sy = 0.0
    for y in yaws:
        sx = sx + math.cos(4.0 * y)
        sy = sy + math.sin(4.0 * y)
    if abs(sx) + abs(sy) < 1e-6:
        return 0.0
    return wrap90(math.atan2(sy, sx) / 4.0)


# =========================================================================== main
ctx = get_task_context()
language = ""
try:
    language = str(ctx.language)
except Exception:
    language = ""
log("language:", language)
REPORT["language"] = language
try:
    log("task metadata:", str(cam_robomme.get_task_metadata())[:600])
except Exception as e:
    log("task metadata unavailable", str(e)[:100])
try:
    log("controller metadata:", str(cam_robomme.get_controller_metadata())[:800])
except Exception as e:
    log("controller metadata unavailable", str(e)[:100])
try:
    log("task metadata FULL:", str(cam_robomme.get_task_metadata())[:3000])
except Exception as e:
    log("tm full fail", str(e)[:100])
try:
    log("controller metadata FULL:", str(cam_robomme.get_controller_metadata())[:3000])
except Exception as e:
    log("cm full fail", str(e)[:100])
try:
    video = cam_robomme.get_conditioning_video()
    log("conditioning video type/str", str(video)[:1500])
    try:
        log("conditioning video length", len(video))
        f0 = video[0]
        log("frame0", str(f0)[:800])
    except Exception as e:
        log("video index fail", str(e)[:200])
    for attr in ("frames", "length", "fps", "cameras", "metadata", "camera_names"):
        try:
            if attr == "frames":
                log("video.frames len", len(video.frames), str(video.frames[0])[:600])
            elif attr == "length":
                log("video.length", video.length)
            elif attr == "fps":
                log("video.fps", video.fps)
            elif attr == "cameras":
                log("video.cameras", str(video.cameras)[:300])
            elif attr == "metadata":
                log("video.metadata", str(video.metadata)[:600])
            else:
                log("video.camera_names", str(video.camera_names)[:300])
        except Exception as e:
            log("video attr", attr, "fail", str(e)[:120])
except Exception as e:
    log("conditioning video unavailable", str(e)[:100])
try:
    log("ctx", str(ctx)[:1500])
except Exception:
    pass

COUNT, count_src = parse_count(language)
if COUNT < 1:
    COUNT = 1
if COUNT > 10:
    COUNT = 10
COLOR = parse_color(language)
log("parsed count", COUNT, "via", count_src, "color", COLOR)
REPORT["count"] = COUNT
REPORT["color"] = COLOR

state0 = get_robot_state()
BASE = state0.base_frame
try:
    EMBODIMENT = state0.embodiment
except Exception:
    EMBODIMENT = "cam_robomme"
home_pose = ee_pose()
HOME_Q = qnorm(tuple(float(v) for v in home_pose.quaternion_wxyz))
HOME_P = ee_position()
HOME_YAW = yaw_of_quat(HOME_Q)
log("base frame", BASE, "home", HOME_P, "home quat", HOME_Q)

CAMERAS = ["front", "wrist"]
try:
    obs = get_observation()
    names = list(obs.cameras.keys())
    log("cameras", names)
    ordered = [c for c in ("front", "wrist") if c in names]
    for c in names:
        if c not in ordered:
            ordered.append(c)
    if len(ordered) > 0:
        CAMERAS = ordered
except Exception as e:
    log("camera listing failed", str(e)[:100])
FRONT = [CAMERAS[0]]

do_gripper(False)
OPEN_READING = gripper_reading()
log("open gripper reading", OPEN_READING)

# ----------------------------------------------------------------- scene perception
TABLE_Z = estimate_table_z(FRONT)
target = find_flat(CAMERAS, ("purple target", "target", "bullseye target", "purple and white target", "round target"), TABLE_Z, "target")
if target is None and TABLE_Z is not None:
    target = find_flat(CAMERAS, ("purple target", "target", "bullseye"), None, "target")
if target is not None:
    log("target", target["cam"], target["prompt"], "center", round(target["mx"], 4), round(target["my"], 4), "ztop", round(target["ztop"], 4), "size", round(target["sx"], 3), round(target["sy"], 3), "rgb", target["rgb"])
if TABLE_Z is None:
    if target is not None:
        TABLE_Z = target["zlow"]
log("table z", TABLE_Z)

cube = find_cube(CAMERAS, COLOR, TABLE_Z, 0.12)
if cube is None and COLOR is not None:
    cube = find_cube(CAMERAS, None, TABLE_Z, 0.12)
if cube is None:
    cube = find_cube(CAMERAS, COLOR, None, 0.12)
if cube is not None:
    log("cube", cube["cam"], cube["prompt"], "center", round(cube["cx"], 4), round(cube["cy"], 4), "ztop", round(cube["ztop"], 4), "rgb", cube["rgb"], "seen", cube["color_seen"], "score", round(cube["score"], 3))
    if TABLE_Z is None:
        TABLE_Z = cube["zlow"]

EXCLUDE = []
if target is not None:
    EXCLUDE.append((target["mx"], target["my"], max(0.03, 0.5 * max(target["sx"], target["sy"]))))
if cube is not None:
    EXCLUDE.append((cube["cx"], cube["cy"], 0.025))
button = find_flat(CAMERAS, ("button", "white button", "push button", "round button", "gray button"), TABLE_Z, "button", EXCLUDE)
if button is not None:
    log("button", button["cam"], button["prompt"], "center", round(button["cx"], 4), round(button["cy"], 4), "ztop", round(button["ztop"], 4), "size", round(button["sx"], 3), round(button["sy"], 3), "rgb", button["rgb"])

if TABLE_Z is None and button is not None:
    TABLE_Z = button["zlow"]
if TABLE_Z is None:
    TABLE_Z = 0.0
    log("WARNING: table height unobserved, using base-frame zero")

# cube height (from perception) and yaw
CUBE_H = None
if cube is not None:
    h = cube["ztop"] - TABLE_Z
    if h > 0.015 and h < 0.12:
        CUBE_H = h
    else:
        CUBE_H = max(0.02, cube["ztop"] - cube["zlow"])
        log("cube height from own vertical extent", round(CUBE_H, 4))
if CUBE_H is None:
    CUBE_H = 0.03
    log("WARNING: no cube observed; nominal grasp depth only")
yaws = []
if cube is not None:
    y0 = min_area_yaw(cube["top"])
    if y0 is not None:
        yaws.append(y0)
    # second camera view for the yaw estimate
    if len(CAMERAS) > 1:
        other = [c for c in CAMERAS if c != cube["cam"]]
        alt = find_cube(other, COLOR, TABLE_Z, 0.12, near=(cube["cx"], cube["cy"]), near_radius=0.03)
        if alt is not None:
            y1 = min_area_yaw(alt["top"])
            if y1 is not None:
                yaws.append(y1)
            log("cube alt view", alt["cam"], round(alt["cx"], 4), round(alt["cy"], 4), "ztop", round(alt["ztop"], 4))
            h_alt = alt["ztop"] - TABLE_Z
            if h_alt > CUBE_H and h_alt < 0.12:
                # a partially seen top face under-reads the height; keep the larger view
                CUBE_H = h_alt
CUBE_YAW = combine_yaws(yaws) if len(yaws) > 0 else 0.0
log("cube height", round(CUBE_H, 4), "yaw estimates (deg)", [round(math.degrees(y), 1) for y in yaws], "->", round(math.degrees(CUBE_YAW), 1))

HOVER_Z = TABLE_Z + 0.15
MIN_HOVER_Z = TABLE_Z + 0.08


# --------------------------------------------------------------------------- tracking
# Target motion model.  Observed (v02-v05): the target either stays still or travels a closed
# loop at a steady rate and appears to pause while the cube rests on it.  We fit
#   p(tau) = c + a*cos(w*tau) + b*sin(w*tau)      (per axis, common w)
# to clean (unoccluded) detections, with tau = t - offset; the offset absorbs pauses and is
# re-estimated from fresh detections.  Every constant here is a generic tolerance.
TRACKS = {"target": [], "cube": []}
HOOK = {"fn": None, "every": 2}
LOGOBS = {"n": 0}
TFULL = {"min": None, "max": None}
MODEL = {"ok": False, "static": False, "w": 0.0, "T": 0.0, "cx": 0.0, "cy": 0.0,
         "ax": 0.0, "bx": 0.0, "ay": 0.0, "by": 0.0, "offset": 0.0, "rms": None}
PAUSE = {"xy": None, "t": None}
SERVO = {"fails": 0}


def now_t():
    try:
        return float(get_robot_state().timestamp_s)
    except Exception:
        return STATE["steps"] * 0.05


def solve3(m, v):
    def det(a):
        return (a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
                - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
                + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]))
    d = det(m)
    if abs(d) < 1e-14:
        return None
    out = []
    for k in range(3):
        mk = [[(v[i] if j == k else m[i][j]) for j in range(3)] for i in range(3)]
        out.append(det(mk) / d)
    return out


def linfit(ts, vs):
    n = len(ts)
    mt = sum(ts) / n
    mv = sum(vs) / n
    stt = sum((t - mt) ** 2 for t in ts)
    if stt < 1e-9:
        return mv, 0.0, mt
    slope = sum((ts[i] - mt) * (vs[i] - mv) for i in range(n)) / stt
    return mv, slope, mt


def model_xy(tau):
    if MODEL["static"]:
        return (MODEL["cx"], MODEL["cy"], 0.0, 0.0)
    w = MODEL["w"]
    c = math.cos(w * tau)
    s = math.sin(w * tau)
    x = MODEL["cx"] + MODEL["ax"] * c + MODEL["bx"] * s
    y = MODEL["cy"] + MODEL["ay"] * c + MODEL["by"] * s
    vx = w * (-MODEL["ax"] * s + MODEL["bx"] * c)
    vy = w * (-MODEL["ay"] * s + MODEL["by"] * c)
    return (x, y, vx, vy)


def sin_fit(samples, w):
    sc = 0.0
    ss = 0.0
    scc = 0.0
    sss = 0.0
    scs = 0.0
    n = len(samples)
    rx = [0.0, 0.0, 0.0]
    ry = [0.0, 0.0, 0.0]
    for h in samples:
        c = math.cos(w * h[3])
        s = math.sin(w * h[3])
        sc = sc + c
        ss = ss + s
        scc = scc + c * c
        sss = sss + s * s
        scs = scs + c * s
        rx[0] = rx[0] + h[1]
        rx[1] = rx[1] + h[1] * c
        rx[2] = rx[2] + h[1] * s
        ry[0] = ry[0] + h[2]
        ry[1] = ry[1] + h[2] * c
        ry[2] = ry[2] + h[2] * s
    m = [[n, sc, ss], [sc, scc, scs], [ss, scs, sss]]
    px = solve3(m, rx)
    py = solve3(m, ry)
    if px is None or py is None:
        return None
    err = 0.0
    for h in samples:
        c = math.cos(w * h[3])
        s = math.sin(w * h[3])
        ex = h[1] - (px[0] + px[1] * c + px[2] * s)
        ey = h[2] - (py[0] + py[1] * c + py[2] * s)
        err = err + ex * ex + ey * ey
    return (math.sqrt(err / n), px, py)


def fit_model(log_it=True):
    samples = TRACKS["target"]
    if len(samples) < 12:
        return False
    span = samples[len(samples) - 1][3] - samples[0][3]
    best = None
    T = 1.2
    while T < 40.0:
        f = sin_fit(samples, 2 * math.pi / T)
        if f is not None and (best is None or f[0] < best[0]):
            best = (f[0], T, f[1], f[2])
        T = T * 1.025
    if best is None:
        return False
    T0 = best[1]
    for k in range(-12, 13):
        T = T0 * (1.0 + 0.002 * k)
        f = sin_fit(samples, 2 * math.pi / T)
        if f is not None and f[0] < best[0]:
            best = (f[0], T, f[1], f[2])
    rms, T, px, py = best
    amp = math.sqrt(px[1] ** 2 + px[2] ** 2 + py[1] ** 2 + py[2] ** 2)
    good = rms < 0.005 and span >= 0.6 * T and amp < 0.5
    if log_it:
        log("model fit: T", round(T, 3), "rms", round(rms, 4), "span", round(span, 2), "amp", round(amp, 3), "n", len(samples), "accept", good)
    if good:
        MODEL["ok"] = True
        MODEL["static"] = False
        MODEL["w"] = 2 * math.pi / T
        MODEL["T"] = T
        MODEL["cx"] = px[0]
        MODEL["ax"] = px[1]
        MODEL["bx"] = px[2]
        MODEL["cy"] = py[0]
        MODEL["ay"] = py[1]
        MODEL["by"] = py[2]
        MODEL["rms"] = rms
    return good


def check_static():
    samples = TRACKS["target"]
    if len(samples) < 8:
        return False
    span = samples[len(samples) - 1][0] - samples[0][0]
    if span < 1.0:
        return False
    xs = [h[1] for h in samples]
    ys = [h[2] for h in samples]
    if max(xs) - min(xs) < 0.006 and max(ys) - min(ys) < 0.006:
        MODEL["ok"] = True
        MODEL["static"] = True
        MODEL["cx"] = sum(xs) / len(xs)
        MODEL["cy"] = sum(ys) / len(ys)
        log("target static at", round(MODEL["cx"], 4), round(MODEL["cy"], 4), "over", round(span, 2), "s")
        return True
    return False


def phase_of(xy):
    """Model time (mod T) whose loop point is nearest to xy; returns (tau, distance)."""
    T = MODEL["T"]
    best = None
    for k in range(360):
        tau = T * k / 360.0
        p = model_xy(tau)
        d = math.sqrt((p[0] - xy[0]) ** 2 + (p[1] - xy[1]) ** 2)
        if best is None or d < best[1]:
            best = (tau, d)
    tau0 = best[0]
    for k in range(-10, 11):
        tau = tau0 + T * k / 3600.0
        p = model_xy(tau)
        d = math.sqrt((p[0] - xy[0]) ** 2 + (p[1] - xy[1]) ** 2)
        if d < best[1]:
            best = (tau, d)
    return best


def resync(recent):
    """Re-estimate the model time offset from recent clean detections (pause recovery)."""
    if not MODEL["ok"] or MODEL["static"] or len(recent) == 0:
        return None
    T = MODEL["T"]
    best = None
    for k in range(-180, 181):
        off = MODEL["offset"] + T * k / 360.0
        e = 0.0
        for h in recent:
            p = model_xy(h[0] - off)
            e = e + (p[0] - h[1]) ** 2 + (p[1] - h[2]) ** 2
        if best is None or e < best[0]:
            best = (e, off)
    off0 = best[1]
    for k in range(-10, 11):
        off = off0 + T * k / 3600.0
        e = 0.0
        for h in recent:
            p = model_xy(h[0] - off)
            e = e + (p[0] - h[1]) ** 2 + (p[1] - h[2]) ** 2
        if e < best[0]:
            best = (e, off)
    err = math.sqrt(best[0] / len(recent))
    if err < 0.012:
        MODEL["offset"] = best[1]
    return err


def local_predict(t):
    hist = TRACKS["target"]
    if len(hist) == 0:
        return None
    last = hist[len(hist) - 1]
    age = t - last[0]
    recent = [h for h in hist if last[0] - h[0] <= 1.0]
    span = recent[len(recent) - 1][0] - recent[0][0]
    if len(recent) < 3 or span < 0.2:
        return (last[1], last[2], 0.0, 0.0, age)
    ts = [h[0] for h in recent]
    mx, vx, mt = linfit(ts, [h[1] for h in recent])
    my, vy, mt = linfit(ts, [h[2] for h in recent])
    horizon = t - last[0]
    if horizon > 0.5:
        horizon = 0.5
    tq = last[0] + horizon
    return (mx + vx * (tq - mt), my + vy * (tq - mt), vx, vy, age)


def target_pred(t):
    if MODEL["ok"]:
        p = model_xy(t - MODEL["offset"])
        return (p[0], p[1], p[2], p[3], 0.0)
    return local_predict(t)


def observe_target(cams=None, strict=True):
    """Detect the target.  Only near-complete masks (vs. the first unoccluded view) enter the
    track: a partially occluded mask biases the centre toward its visible side."""
    if cams is None:
        cams = CAMERAS
    t = now_t()
    for cam in cams:
        cands = candidates(cam, "purple target", 3)
        best = None
        for c in cands:
            if cand_score(c) < 0.3:
                continue
            pts, cols = cloud_points(c, cam)
            info = describe(pts, cols)
            if info is None or info["n"] < 10:
                continue
            if info["ztop"] - TABLE_Z > 0.03:
                continue
            if info["sx"] > 0.2 or info["sy"] > 0.2 or info["sx"] < 0.015 or info["sy"] < 0.015:
                continue
            rgb = info["rgb"]
            if rgb is not None and not (rgb[2] > rgb[1] + 0.05):
                continue
            key = cand_score(c)
            if best is None or key > best[0]:
                best = (key, info)
        if best is None:
            continue
        info = best[1]
        complete = True
        if TFULL["min"] is not None:
            if min(info["sx"], info["sy"]) < 0.82 * TFULL["min"] or max(info["sx"], info["sy"]) > 1.3 * TFULL["max"]:
                complete = False
        info["complete"] = complete
        info["cam"] = cam
        if not complete:
            if strict:
                continue
            return info
        tau = t - MODEL["offset"]
        TRACKS["target"].append((t, info["mx"], info["my"], tau))
        if len(TRACKS["target"]) > 400:
            TRACKS["target"].pop(0)
        LOGOBS["n"] = LOGOBS["n"] + 1
        if LOGOBS["n"] % 10 == 1:
            log("target obs t", round(t, 2), cam, round(info["mx"], 4), round(info["my"], 4), "size", round(info["sx"], 3), round(info["sy"], 3))
        return info
    return None


def correct_model():
    """Compare the newest clean detection with the model; re-sync the offset if they disagree."""
    if not MODEL["ok"] or MODEL["static"]:
        return
    hist = TRACKS["target"]
    if len(hist) == 0:
        return
    last = hist[len(hist) - 1]
    p = model_xy(last[0] - MODEL["offset"])
    e = math.sqrt((p[0] - last[1]) ** 2 + (p[1] - last[2]) ** 2)
    if e > 0.012:
        recent = [h for h in hist if last[0] - h[0] <= 0.6]
        old = MODEL["offset"]
        err = resync(recent)
        log("model correction: err", round(e, 4), "-> resync err", None if err is None else round(err, 4), "offset", round(old, 3), "->", round(MODEL["offset"], 3), "n", len(recent))


def observe_cube(cams=None):
    if cams is None:
        cams = CAMERAS
    t = now_t()
    for cam in cams:
        info = find_cube([cam], COLOR, TABLE_Z, 0.12)
        if info is not None:
            TRACKS["cube"].append((t, info["cx"], info["cy"]))
            if len(TRACKS["cube"]) > 40:
                TRACKS["cube"].pop(0)
            return info
    return None


def cube_pred(t):
    hist = TRACKS["cube"]
    if len(hist) == 0:
        return None
    last = hist[len(hist) - 1]
    recent = [h for h in hist if last[0] - h[0] <= 0.6]
    xs = [h[1] for h in recent[-3:]]
    ys = [h[2] for h in recent[-3:]]
    return (sum(xs) / len(xs), sum(ys) / len(ys), 0.0, 0.0, t - last[0])


def target_hook():
    if observe_target(FRONT) is not None:
        correct_model()


def servo_to(pos, q):
    target = Pose((float(pos[0]), float(pos[1]), float(pos[2])), tuple(q), BASE)
    ok = True
    plan = None
    try:
        plan = plan_motion(target)
        ok = res_ok(plan)
    except Exception as e:
        log("servo plan exception", str(e)[:150])
        ok = False
    if not ok:
        SERVO["fails"] = SERVO["fails"] + 1
        if SERVO["fails"] % 10 == 1:
            log("servo plan failed at", [round(v, 3) for v in pos], res_status(plan)[:120])
        return None
    qs = plan.trajectory.joint_positions
    n = len(qs)
    if n == 0:
        return hold_tick()
    idx = n - 1
    if idx > 1:
        idx = 1
    return step_once(qs[idx])


def hold_tick():
    try:
        q = get_robot_state().joint_positions["primary"]
    except Exception:
        return False
    return step_once(q)


def chase(kind, q, z_final, z_floor, align_tol, lead, max_ticks, grip_to, z_rise, label, track_after=0):
    """Closed-loop Cartesian servo onto the tracked object.  Commands the object's position
    predicted `lead` s ahead (controller lag), judges alignment against its current predicted
    position, descends only while aligned, sets the gripper to `grip_to` when aligned at z_final,
    keeps tracking for `track_after` ticks (moving target until the cube lands), then freezes
    xy and rises to z_rise."""
    here = ee_position()
    if here is None:
        return False
    cmd = [here[0], here[1], here[2]]
    grip_ticks = 0
    start = STATE["steps"]
    misses = 0
    tick = 0
    freeze = None
    lifted_t = None
    for tick in range(max_ticks):
        if STATE["terminated"]:
            return False
        t = now_t()
        if kind == "target":
            if grip_ticks == 0 and (not MODEL["ok"] or tick % 2 == 0):
                o = observe_target()
                if o is None:
                    misses = misses + 1
                else:
                    correct_model()
            pnow = target_pred(t)
            plead = target_pred(t + lead)
        else:
            if grip_ticks == 0 and tick % 3 == 0:
                if observe_cube() is None:
                    misses = misses + 1
            pnow = cube_pred(t)
            plead = pnow
        if pnow is None or plead is None:
            log("chase", label, "no prediction")
            return False
        fresh = MODEL["ok"] or kind != "target" or pnow[4] <= 0.5
        here = ee_position()
        if math.sqrt(sum((cmd[j] - here[j]) ** 2 for j in range(3))) > 0.05:
            cmd = [here[0], here[1], here[2]]
        if grip_ticks > track_after and freeze is None:
            freeze = (here[0], here[1])
        goal_xy = (plead[0], plead[1]) if freeze is None else freeze
        exy = math.sqrt((here[0] - pnow[0]) ** 2 + (here[1] - pnow[1]) ** 2)
        if grip_ticks > track_after + 4:
            zg = z_rise
        elif grip_ticks > 0 or (exy < align_tol * 2.5 and fresh):
            zg = z_final
        else:
            zg = max(min(cmd[2], z_floor + 0.05), z_floor)
        dx = goal_xy[0] - cmd[0]
        dy = goal_xy[1] - cmd[1]
        dxy = math.sqrt(dx * dx + dy * dy)
        if dxy > 0.03:
            dx = dx * 0.03 / dxy
            dy = dy * 0.03 / dxy
        dz = zg - cmd[2]
        if dz > 0.025:
            dz = 0.025
        if dz < -0.02:
            dz = -0.02
        cmd = [cmd[0] + dx, cmd[1] + dy, cmd[2] + dz]
        if grip_ticks == 0 and here[2] < z_final + 0.006 and exy < align_tol and fresh:
            GRIP["cmd"] = grip_to
            grip_ticks = 1
            log("chase", label, "grip->", grip_to, "at", [round(v, 4) for v in here], "target now", round(pnow[0], 4), round(pnow[1], 4), "v", round(pnow[2], 3), round(pnow[3], 3), "tick", tick, "t", round(t, 2))
        elif grip_ticks > 0:
            grip_ticks = grip_ticks + 1
            if lifted_t is None and grip_ticks > track_after + 4 and here[2] > z_final + 0.012:
                lifted_t = t
            if grip_ticks > track_after + 4 and here[2] > z_rise - 0.02:
                break
        r = servo_to(cmd, q)
        if r is None:
            cmd = [here[0], here[1], here[2]]
            r = hold_tick()
        if not r:
            return False
    log("chase", label, "ticks", tick + 1, "steps", STATE["steps"] - start, "gripped", grip_ticks > 0, "misses", misses, "ee", [round(v, 4) for v in ee_position()])
    if grip_ticks > 0:
        CHASE["freeze"] = freeze
        CHASE["lifted_t"] = lifted_t if lifted_t is not None else now_t()
    return grip_ticks > 0


CHASE = {"freeze": None, "lifted_t": None}


def gripper_says_held():
    g = gripper_reading()
    if g is None or OPEN_READING is None or OPEN_READING <= 1e-6:
        return None, g
    frac = g / OPEN_READING
    if frac > 0.15 and frac < 0.9:
        return True, g
    if frac < 0.08:
        return False, g
    return None, g


def grasp_quat(yaw):
    rel = yaw - HOME_YAW
    rel = wrap90(rel)
    qz = (math.cos(rel / 2.0), 0.0, 0.0, math.sin(rel / 2.0))
    return qnorm(qmul(qz, HOME_Q))


def pick(yaw, hover_z):
    q = grasp_quat(yaw)
    c = observe_cube()
    if c is None:
        log("pick: cube not observed")
        return False
    grasp_z = c["ztop"] - CUBE_H / 2.0
    if grasp_z < TABLE_Z + 0.016:
        grasp_z = TABLE_Z + 0.016
    if grasp_z > c["ztop"] - 0.008:
        grasp_z = c["ztop"] - 0.008
    log("pick cube at", round(c["cx"], 4), round(c["cy"], 4), "ztop", round(c["ztop"], 4), "grasp z", round(grasp_z, 4))
    if GRIP["cmd"] < 0.5:
        do_gripper(False)
    here = ee_position()
    if here is not None and (math.sqrt((here[0] - c["cx"]) ** 2 + (here[1] - c["cy"]) ** 2) > 0.04 or here[2] > hover_z + 0.05):
        HOOK["fn"] = target_hook
        move_pose((c["cx"], c["cy"], hover_z), q, 0.015, 300, "pre-grasp")
        HOOK["fn"] = None
    ok = chase("cube", q, grasp_z, grasp_z + 0.03, 0.006, 0.0, 45, 0.0, hover_z, "grasp")
    if not ok:
        log("grasp chase did not close")
        return False
    # the target was paused under the cube (if it was on it): re-anchor the model phase at lift-off
    if PAUSE["xy"] is not None and MODEL["ok"] and not MODEL["static"]:
        tau, d = phase_of(PAUSE["xy"])
        if d < 0.02:
            old = MODEL["offset"]
            MODEL["offset"] = CHASE["lifted_t"] - tau
            log("phase re-anchored at lift-off: dist", round(d, 4), "offset", round(old, 3), "->", round(MODEL["offset"], 3))
        PAUSE["xy"] = None
    held, g = gripper_says_held()
    log("after lift gripper reading", g, "held?", held)
    if held is False:
        return False
    return True


def phase_delay(tau_star, t):
    T = MODEL["T"]
    d = (tau_star - (t - MODEL["offset"])) % T
    return d


def intercept(q, hover_z):
    """Moving target: choose a reachable point of the fitted loop where the target is slow
    (weighed against the wait to get there), hover above it, and return when the target is
    about to arrive."""
    T = MODEL["T"]
    t = now_t()
    here = ee_position()
    best = None
    for k in range(120):
        tau = T * k / 120.0
        p = model_xy(tau)
        sp = math.sqrt(p[2] ** 2 + p[3] ** 2)
        r = math.sqrt(p[0] ** 2 + p[1] ** 2)
        travel = math.sqrt((here[0] - p[0]) ** 2 + (here[1] - p[1]) ** 2) / 0.4 + 0.7
        d = phase_delay(tau, t)
        while d < travel:
            d = d + T
        cost = d + 15.0 * sp
        if r > REACH_R:
            cost = cost + 100.0 + r
        if best is None or cost < best[0]:
            best = (cost, tau, p, d, sp)
    cost, tau_star, p, d, sp = best
    log("intercept: point", round(p[0], 4), round(p[1], 4), "speed", round(sp, 3), "arrives in", round(d, 2), "s")
    HOOK["fn"] = target_hook
    move_pose((p[0], p[1], hover_z), q, 0.02, 300, "intercept")
    HOOK["fn"] = None
    waited = 0
    max_wait = int(T / 0.05) + 20
    for tick in range(max_wait):
        if STATE["terminated"]:
            return False
        t = now_t()
        d = phase_delay(tau_star, t)
        if d <= INTERCEPT_PRE or d > T - 0.3:
            break
        if tick % 2 == 0 and observe_target() is not None:
            correct_model()
        if not hold_tick():
            return False
        waited = waited + 1
    log("intercept: waited", waited, "ticks; target now", [round(v, 4) for v in target_pred(now_t())[0:2]])
    return True


def place(yaw, hover_z, ttop):
    q = grasp_quat(yaw)
    release_z = ttop + CUBE_H / 2.0 + 0.007
    moving = MODEL["ok"] and not MODEL["static"]
    ok = False
    for attempt in range(3):
        if STATE["terminated"]:
            break
        if moving:
            intercept(q, hover_z)
            ok = chase("target", q, release_z, release_z + 0.03, 0.010, 0.1, 40, 1.0, hover_z, "place", 3)
        else:
            ok = chase("target", q, release_z, release_z + 0.03, 0.008, 0.0, 60, 1.0, hover_z, "place", 0)
        if ok:
            break
        held, g = gripper_says_held()
        log("place attempt", attempt, "did not release; holding?", held)
        if held is False:
            return False
    if not ok and not STATE["terminated"]:
        log("forced release; the outcome check decides whether it counts")
        do_gripper(False)
        here = ee_position()
        move_pose((here[0], here[1], hover_z), q, 0.015, 200, "retreat")
    return ok


def remaining_steps():
    return STEP_BUDGET - STATE["steps"]


# ----------------------------------------------------------------- target motion survey
placed = 0
attempts = 0
if target is None:
    log("ERROR: target not found; cannot place")
if cube is None:
    log("ERROR: cube not found")
TTOP = TABLE_Z + 0.008
TRADIUS = 0.03
if target is not None:
    TTOP = target["ztop"]
    TFULL["min"] = min(target["sx"], target["sy"])
    TFULL["max"] = max(target["sx"], target["sy"])
    TRADIUS = max(0.025, 0.5 * min(target["sx"], target["sy"]))
    survey_start = STATE["steps"]
    for tick in range(SURVEY_TICKS):
        if STATE["terminated"]:
            break
        observe_target(FRONT)
        if check_static():
            break
        if tick >= 60 and tick % 10 == 0 and fit_model(tick % 40 == 0):
            break
        if not hold_tick():
            break
    if not MODEL["ok"]:
        fit_model(True)
    log("survey done: steps", STATE["steps"] - survey_start, "model ok", MODEL["ok"], "static", MODEL["static"], "T", round(MODEL["T"], 3), "obs", len(TRACKS["target"]))

hover_z = max(TTOP + CUBE_H + 0.08, TABLE_Z + 0.15)
max_attempts = COUNT + 5
for attempt_i in range(max_attempts):
    if placed >= COUNT or target is None or STATE["terminated"]:
        break
    if remaining_steps() < 60:
        log("step budget nearly exhausted; stopping cycles")
        break
    start_steps = STATE["steps"]
    attempts = attempts + 1
    ok_pick = pick(CUBE_YAW, hover_z)
    if not ok_pick:
        log("grasp failed on attempt", attempts)
        do_gripper(False)
        here = ee_position()
        if here is not None and here[2] < hover_z - 0.03:
            move_pose((here[0], here[1], hover_z), grasp_quat(CUBE_YAW), 0.015, 200, "clear")
        c = observe_cube()
        if c is not None and c.get("top") is not None:
            ny = min_area_yaw(c["top"])
            if ny is not None:
                CUBE_YAW = ny
        continue
    ok_place = place(CUBE_YAW, hover_z, TTOP)
    tinfo = observe_target(None, False)
    cinfo = observe_cube()
    dist = None
    if MODEL["ok"] and MODEL["static"] and cinfo is not None:
        # a static target's unoccluded centre is better than a view half-hidden by the cube
        dist = math.sqrt((cinfo["cx"] - MODEL["cx"]) ** 2 + (cinfo["cy"] - MODEL["cy"]) ** 2)
    elif tinfo is not None and cinfo is not None:
        dist = math.sqrt((cinfo["cx"] - tinfo["mx"]) ** 2 + (cinfo["cy"] - tinfo["my"]) ** 2)
    log("after place: release ok", ok_place, "cube-target dist", None if dist is None else round(dist, 4), "target cam", None if tinfo is None else tinfo["cam"], "radius", round(TRADIUS, 4))
    # count by observed outcome; fall back to the release flag when the view is blocked
    on_target = ok_place
    if dist is not None:
        on_target = dist <= TRADIUS + 0.01
    if on_target and cinfo is not None:
        PAUSE["xy"] = (cinfo["cx"], cinfo["cy"])
    elif on_target and CHASE["freeze"] is not None:
        PAUSE["xy"] = CHASE["freeze"]
    if not on_target:
        log("cube not on target; redo this cycle")
        continue
    placed = placed + 1
    log("placed", placed, "of", COUNT, "steps so far", STATE["steps"], "cycle cost", STATE["steps"] - start_steps)


REPORT["placed"] = placed
REPORT["attempts"] = attempts

# ----------------------------------------------------------------- press the button
pressed = False
if True:
    if button is None:
        # re-observe the scene from a clear view
        if HOME_P is not None:
            move_pose(HOME_P, HOME_Q, 0.02, 300, "observe")
        button = find_flat(CAMERAS, ("button", "white button", "push button", "round button", "gray button"), TABLE_Z, "button", EXCLUDE[:1])
    if button is None:
        log("ERROR: button not found")
    else:
        bx = button["cx"]
        by = button["cy"]
        btop = button["ztop"]
        do_gripper(True)
        q = grasp_quat(HOME_YAW)
        bh = max(HOVER_Z if remaining_steps() > 250 else TABLE_Z + 0.10, btop + 0.06)
        move_pose((bx, by, bh), q, 0.015, 300, "above button")
        move_pose((bx, by, btop + 0.02), q, 0.01, 200, "touch button")
        press_z = max(TABLE_Z + 0.006, btop - 0.028)
        move_pose((bx, by, press_z), q, 0.003, 60, "press", contact=True)
        log("press reached", ee_position())
        pressed = True
        move_pose((bx, by, btop + 0.10), q, 0.02, 200, "release button")

REPORT["pressed"] = pressed
REPORT["final_steps"] = STATE["steps"]
log("done: placed", placed, "pressed", pressed, "steps", STATE["steps"])
result = REPORT

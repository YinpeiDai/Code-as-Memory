import math

# PickXtimes: pick the named cube, place it on the target, repeat N times in total,
# then press the button.  Every pose / dimension below is derived from perception at
# runtime; only generic relative offsets, tolerances and step caps are constants.

REPORT = {"log": [], "steps": 0}
STATE = {"steps": 0, "terminated": False}
STEP_BUDGET = 1300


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
def move_pose(pos, quat, tol, max_steps, label):
    target = Pose((float(pos[0]), float(pos[1]), float(pos[2])), tuple(quat), BASE)
    cap = max_steps
    for attempt in range(3):
        try:
            res = move_to_pose(target, tolerance=tol, max_steps=cap)
        except Exception as e:
            log("move", label, "exception", str(e)[:200])
            return False
        n = result_steps(res)
        ok = res_ok(res)
        if ok:
            return True
        status = res_status(res)
        if n == 0 and ("exceed" in status or "max_steps" in status):
            cap = cap * 2
            log("move", label, "plan longer than cap, retry with", cap)
            continue
        here = ee_position()
        log("move", label, "not ok:", status[:160], "steps", n, "ee", here)
        if here is not None:
            dxy = math.sqrt((here[0] - pos[0]) ** 2 + (here[1] - pos[1]) ** 2)
            if dxy < 0.02 and abs(here[2] - pos[2]) < 0.02:
                return True
        if n == 0 and attempt == 0:
            continue
        return False
    return False


def do_gripper(close):
    try:
        if close:
            res = close_gripper()
        else:
            res = open_gripper()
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
    video = cam_robomme.get_conditioning_video()
    try:
        log("conditioning video length", len(video))
    except Exception:
        log("conditioning video", str(video)[:200])
except Exception as e:
    log("conditioning video unavailable", str(e)[:100])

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
CUBE_YAW = combine_yaws(yaws) if len(yaws) > 0 else 0.0
log("cube height", round(CUBE_H, 4), "yaw estimates (deg)", [round(math.degrees(y), 1) for y in yaws], "->", round(math.degrees(CUBE_YAW), 1))

HOVER_Z = TABLE_Z + 0.15
MIN_HOVER_Z = TABLE_Z + 0.08


def grasp_quat(yaw):
    # rotate the home (pointing-down) orientation about the base z axis
    rel = yaw - HOME_YAW
    rel = wrap90(rel)
    qz = (math.cos(rel / 2.0), 0.0, 0.0, math.sin(rel / 2.0))
    return qnorm(qmul(qz, HOME_Q))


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


def pick(cx, cy, ztop, yaw, hover_z):
    q = grasp_quat(yaw)
    grasp_z = ztop - CUBE_H / 2.0
    if grasp_z < TABLE_Z + 0.012:
        grasp_z = TABLE_Z + 0.012
    if grasp_z > ztop - 0.008:
        grasp_z = ztop - 0.008
    log("pick at", round(cx, 4), round(cy, 4), "grasp z", round(grasp_z, 4), "yaw deg", round(math.degrees(yaw), 1), "hover", round(hover_z, 3))
    do_gripper(False)
    here = ee_position()
    far = True
    if here is not None:
        far = math.sqrt((here[0] - cx) ** 2 + (here[1] - cy) ** 2) > 0.01 or here[2] < hover_z - 0.03
    if far:
        move_pose((cx, cy, hover_z), q, 0.015, 300, "pre-grasp")
    move_pose((cx, cy, grasp_z), q, 0.01, 150, "grasp")
    do_gripper(True)
    move_pose((cx, cy, hover_z), q, 0.015, 200, "lift")
    held, g = gripper_says_held()
    log("after lift gripper reading", g, "held?", held)
    # perception check: is the cube still lying where we tried to grasp it?
    seen = find_cube(FRONT, COLOR, TABLE_Z, 0.30, near=(cx, cy), near_radius=0.05)
    on_table = False
    if seen is not None:
        lifted = seen["ztop"] - TABLE_Z
        log("after lift cube seen at", round(seen["cx"], 4), round(seen["cy"], 4), "ztop above table", round(lifted, 4))
        if lifted < CUBE_H + 0.03:
            on_table = True
    if held is True:
        return True, seen
    if on_table:
        return False, seen
    if held is False and seen is None and len(CAMERAS) > 1:
        # gripper reads empty and the front view shows nothing: look from the wrist
        look = find_cube(CAMERAS[1:], COLOR, TABLE_Z, 0.30, near=(cx, cy), near_radius=0.05)
        if look is not None:
            lifted = look["ztop"] - TABLE_Z
            log("wrist view cube at", round(look["cx"], 4), round(look["cy"], 4), "ztop above table", round(lifted, 4))
            if lifted < CUBE_H + 0.03:
                return False, look
    # uncertain: assume held; the placement check catches a phantom cycle
    return True, seen


def place(tx, ty, ttop, yaw, hover_z):
    q = grasp_quat(yaw)
    release_z = ttop + CUBE_H / 2.0 + 0.012
    log("place at", round(tx, 4), round(ty, 4), "release z", round(release_z, 4))
    here = ee_position()
    if here is None or math.sqrt((here[0] - tx) ** 2 + (here[1] - ty) ** 2) > 0.01:
        move_pose((tx, ty, hover_z), q, 0.015, 300, "transport")
    move_pose((tx, ty, release_z), q, 0.01, 150, "lower")
    do_gripper(False)
    move_pose((tx, ty, hover_z), q, 0.015, 200, "retreat")


def remaining_steps():
    return STEP_BUDGET - STATE["steps"]


# ----------------------------------------------------------------- pick/place cycles
placed = 0
attempts = 0
cycle_costs = []
last_release = None
cur = cube
if target is None:
    log("ERROR: target not found; cannot place")
if cube is None:
    log("ERROR: cube not found")

TX = None
TY = None
TTOP = None
if target is not None:
    TX = target["mx"]
    TY = target["my"]
    TTOP = target["ztop"]

hover_z = HOVER_Z
max_attempts = COUNT + 4
for attempt_i in range(max_attempts):
    if placed >= COUNT or target is None:
        break
    # budget: reserve steps for the button press
    left = remaining_steps()
    need_per = (sum(cycle_costs) / len(cycle_costs)) if len(cycle_costs) > 0 else 0
    if need_per > 0:
        todo = COUNT - placed
        if need_per * todo + 160 > left and hover_z > MIN_HOVER_Z:
            hover_z = max(MIN_HOVER_Z, TABLE_Z + 0.10)
            log("budget tight: left", left, "per cycle", need_per, "-> hover", round(hover_z, 3))
    start_steps = STATE["steps"]
    attempts = attempts + 1
    # locate the cube for this cycle
    if cur is None:
        cur = find_cube(FRONT, COLOR, TABLE_Z, 0.12)
        if cur is None and len(CAMERAS) > 1:
            cur = find_cube(CAMERAS, COLOR, TABLE_Z, 0.12)
    if cur is None and last_release is not None:
        cur = {"cx": last_release[0], "cy": last_release[1], "ztop": TTOP + CUBE_H, "top": None}
        log("cube not re-localized; using last release point")
    if cur is None:
        log("cube lost; stopping cycles")
        break
    ok_pick, seen = pick(cur["cx"], cur["cy"], cur["ztop"], CUBE_YAW, hover_z)
    if not ok_pick:
        log("grasp failed on attempt", attempts)
        do_gripper(False)
        cur = seen
        if cur is not None and cur.get("top") is not None:
            ny = min_area_yaw(cur["top"])
            if ny is not None:
                CUBE_YAW = ny
        continue
    place(TX, TY, TTOP, CUBE_YAW, hover_z)
    last_release = (TX, TY)
    # verify placement
    after = find_cube(FRONT, COLOR, TABLE_Z, 0.12)
    if after is not None:
        d = math.sqrt((after["cx"] - TX) ** 2 + (after["cy"] - TY) ** 2)
        tradius = max(0.03, 0.5 * max(target["sx"], target["sy"]))
        log("after place cube at", round(after["cx"], 4), round(after["cy"], 4), "dist to target", round(d, 4), "radius", round(tradius, 4))
        if d > tradius + 0.02:
            log("cube not on target; redo this cycle")
            cur = after
            continue
        cur = after
    else:
        cur = None
    placed = placed + 1
    cycle_costs.append(STATE["steps"] - start_steps)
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
        move_pose((bx, by, press_z), q, 0.005, 60, "press")
        log("press reached", ee_position())
        pressed = True
        move_pose((bx, by, btop + 0.10), q, 0.02, 200, "release button")

REPORT["pressed"] = pressed
REPORT["final_steps"] = STATE["steps"]
log("done: placed", placed, "pressed", pressed, "steps", STATE["steps"])
result = REPORT

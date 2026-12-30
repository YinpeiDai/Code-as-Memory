import math

# PickXtimes (RoboMME-Plus): pick the named cube, place it on the (possibly moving) target,
# repeat N times in total, then press the button.  Every pose / dimension below is derived from perception at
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



# =========================================================================== v01 additions
# The RoboMME-Plus variant moves the target along a closed periodic path while the cube is
# not resting on it, and freezes it when a released cube lands on it.  The target is a
# visual marker (no collision).  Strategy: observe the target over time, fit a periodic
# (elliptic) path model, carry the cube to a point the target will reach later, wait just
# above the table, and open the gripper so the cube lands as the target arrives.

L_REL = 2.0          # steps between the open command and the cube leaving the fingers
LIFT_DZ = 0.10       # lift above the grasp height (pick must clearly lift the cube)
RELEASE_DZ = 0.015   # cube bottom clearance above the table when released
MISS_OK = 0.013      # accepted predicted miss distance at release
CLK = {"ts0": None, "n0": 0, "unit": None, "use_ts": False, "recs": []}
HOLD = {"combo": None, "broken": False, "mtj_broken": False, "modes": ["joint_position"]}
SPEED = {"recs": []}
TRACK = {"prompt": None, "sx0": None, "sy0": None, "R": None, "rgb": None, "cam": "front"}
SAMPLES = []
MODEL = {"ok": False, "static": False, "w": None, "cx": None, "cy": None, "rms": None, "period": None, "fit_n": 0}
SEG = {"idx": 0, "off": 0.0, "fixed": True, "s_start": 0.0, "win": 4.0, "prior_off": 0.0}


def read_ts():
    try:
        st = get_robot_state()
    except Exception:
        return None
    for k in range(4):
        try:
            if k == 0:
                v = st.timestamp
            elif k == 1:
                v = st.timestamp_s
            elif k == 2:
                v = st.time_s
            else:
                v = st.sim_time
            f = float(v)
            if f == f:
                return f
        except Exception:
            continue
    return None


def clock_init():
    CLK["ts0"] = read_ts()
    CLK["n0"] = STATE["steps"]
    log("clock: initial timestamp", CLK["ts0"])


def clock_check():
    if CLK["ts0"] is None:
        return
    n = STATE["steps"] - CLK["n0"]
    if n < 8:
        return
    ts = read_ts()
    if ts is None:
        return
    unit = (ts - CLK["ts0"]) / float(n)
    CLK["recs"].append((n, unit))
    recs = CLK["recs"]
    if len(recs) >= 2:
        u1 = recs[-1][1]
        u0 = recs[-2][1]
        if abs(u1 - 0.05) < 0.0015 and abs(u0 - 0.05) < 0.0015:
            if not CLK["use_ts"]:
                log("clock: timestamp tracks steps, unit", round(u1, 5))
            CLK["use_ts"] = True
            CLK["unit"] = u1
        elif CLK["use_ts"]:
            log("clock: timestamp/step ratio drifted", round(u0, 5), round(u1, 5), "-> counted steps")
            CLK["use_ts"] = False


def clock():
    if CLK["use_ts"] and CLK["unit"] is not None and CLK["ts0"] is not None:
        ts = read_ts()
        if ts is not None:
            return (ts - CLK["ts0"]) / CLK["unit"] + CLK["n0"]
    return float(STATE["steps"])


def move_rec(pos, quat, tol, max_steps, label):
    a = ee_position()
    n0 = STATE["steps"]
    ok = move_pose(pos, quat, tol, max_steps, label)
    n = STATE["steps"] - n0
    b = ee_position()
    if a is not None and b is not None and n > 0:
        d = math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)
        SPEED["recs"].append((d, n))
    clock_check()
    return ok


def t_move(d):
    rates = []
    for rec in SPEED["recs"]:
        if rec[0] >= 0.02:
            rates.append((rec[1] - 3.0) / rec[0])
    if len(rates) > 0:
        b = quantile(rates, 0.75)
        if b < 30.0:
            b = 30.0
    else:
        b = 110.0
    return (3.0 + b * d) * 1.2 + 2.0


def do_gripper_rec(close):
    do_gripper(close)
    clock_check()


# --------------------------------------------------------------------------- holding still
def joints_now():
    try:
        st = get_robot_state()
    except Exception:
        return None, None
    q = None
    for k in range(2):
        try:
            if k == 0:
                q = st.joint_positions["primary"]
            else:
                q = st.joint_positions
            q = [float(v) for v in q]
            if len(q) >= 6:
                return q, st
        except Exception:
            q = None
    return None, st


def make_action(variant, mode, q, grip, emb):
    if variant == 0:
        return RobotAction(arms={"primary": ArmCommand(mode, q, gripper_position=grip, embodiment=emb)})
    if variant == 1:
        return RobotAction(arms={"primary": ArmCommand(mode, q, gripper_position=grip)})
    if variant == 2:
        return RobotAction(arms={"primary": ArmCommand(mode, q, gripper_position=grip)}, embodiment=emb)
    return RobotAction({"primary": ArmCommand(mode, q, gripper_position=grip)})


def step_result_ok(r):
    try:
        e = r.error
    except Exception:
        e = None
    if e is not None and str(e) not in ("", "None"):
        return False, str(e)[:160]
    try:
        if not bool(r.ok):
            return False, "ok=False"
    except Exception:
        pass
    return True, ""


def hold_once(grip):
    q, st = joints_now()
    if q is None:
        return False
    emb = None
    try:
        emb = st.embodiment
    except Exception:
        emb = None
    combos = []
    if HOLD["combo"] is not None:
        combos.append(HOLD["combo"])
    else:
        for mode in HOLD["modes"]:
            for variant in (0, 1, 2, 3):
                combos.append((variant, mode))
    before = ee_position()
    for combo in combos:
        try:
            act = make_action(combo[0], combo[1], q, grip, emb)
        except Exception as e:
            continue
        try:
            r = step(act)
        except Exception as e:
            log("hold step", combo, "exception", str(e)[:120])
            continue
        ok, msg = step_result_ok(r)
        if not ok:
            log("hold step", combo, "rejected", msg)
            continue
        STATE["steps"] = STATE["steps"] + 1
        REPORT["steps"] = STATE["steps"]
        try:
            if bool(r.terminated) or bool(r.truncated):
                STATE["terminated"] = True
        except Exception:
            pass
        if HOLD["combo"] is None:
            after = ee_position()
            moved = 0.0
            if before is not None and after is not None:
                moved = math.sqrt(sum((before[i] - after[i]) ** 2 for i in range(3)))
            log("hold step works with", combo, "ee moved", round(moved, 4))
            if moved > 0.01:
                log("hold step moved the arm; disabling")
                HOLD["broken"] = True
                return True
            HOLD["combo"] = combo
        return True
    if HOLD["combo"] is None:
        HOLD["broken"] = True
        log("hold step unavailable; falling back to joint servo holds")
    return False


def hold_ticks(k, grip):
    k = int(k)
    if k <= 0:
        return 0
    done = 0
    if not HOLD["broken"]:
        for i in range(k):
            if STATE["terminated"]:
                break
            if not hold_once(grip):
                break
            done = done + 1
            if HOLD["broken"]:
                break
    if done < k and not HOLD["mtj_broken"]:
        q, st = joints_now()
        if q is not None:
            try:
                res = move_to_joints(q, tolerance=0.00001, max_steps=k - done)
                n = result_steps(res)
                done = done + n
                if n == 0:
                    HOLD["mtj_broken"] = True
                    log("joint-servo hold executed no steps; disabling")
            except Exception as e:
                HOLD["mtj_broken"] = True
                log("joint-servo hold exception", str(e)[:120])
    if done < k and HOLD["broken"] and HOLD["mtj_broken"]:
        # last resort: burn time with tiny vertical moves around the current pose
        here = ee_position()
        try:
            qh = qnorm(tuple(float(v) for v in ee_pose().quaternion_wxyz))
        except Exception:
            qh = None
        if here is not None and qh is not None:
            for wig in range(6):
                if done >= k or STATE["terminated"]:
                    break
                n0 = STATE["steps"]
                dz = 0.006 if wig % 2 == 0 else 0.0
                move_pose((here[0], here[1], here[2] + dz), qh, 0.002, 40, "wiggle-hold")
                n = STATE["steps"] - n0
                if n <= 0:
                    break
                done = done + n
            if wig % 2 == 1 or done < k:
                move_pose((here[0], here[1], here[2]), qh, 0.003, 40, "wiggle-back")
    clock_check()
    return done


# --------------------------------------------------------------------------- target tracking
def circle_center(pts, R, guess, prior):
    if R is None or len(pts) < 6:
        return guess
    stride = max(1, len(pts) // 160)
    sub = [pts[i] for i in range(0, len(pts), stride)]
    lim = (R + 0.004) ** 2
    tie = prior if prior is not None else guess
    best = None
    for rnd in range(2):
        if rnd == 0:
            base = guess
            stepv = 0.004
            span = 12
        else:
            base = (best[2], best[3])
            stepv = 0.001
            span = 4
        for i in range(-span, span + 1):
            cx = base[0] + i * stepv
            for j in range(-span, span + 1):
                cy = base[1] + j * stepv
                out = 0
                for p in sub:
                    if (p[0] - cx) ** 2 + (p[1] - cy) ** 2 > lim:
                        out = out + 1
                t = (cx - tie[0]) ** 2 + (cy - tie[1]) ** 2
                key = (out, t)
                if best is None or key < (best[0], best[1]):
                    best = (out, t, cx, cy)
    return (best[2], best[3])


def target_prompts():
    out = []
    if TRACK["prompt"] is not None:
        out.append(TRACK["prompt"])
    for p in ("purple target", "target", "bullseye target", "round target"):
        if p not in out:
            out.append(p)
    return out


def observe_target(prior=None, tag="", gate=0.15):
    s = clock()
    best = None
    cams = ["front"]
    if len(CAMERAS) > 1:
        cams.append(CAMERAS[1])
    for cam in cams:
        for prompt in target_prompts():
            cands = candidates(cam, prompt, 5)
            for c in cands:
                pts, cols = cloud_points(c, cam)
                if pts is None:
                    continue
                flat = [p for p in pts if p[2] < TABLE_Z + 0.03 and p[2] > TABLE_Z - 0.02]
                info = describe(flat, None)
                if info is None:
                    continue
                if TRACK["sx0"] is not None:
                    big = 1.6 * max(TRACK["sx0"], TRACK["sy0"])
                    if info["sx"] > big or info["sy"] > big:
                        continue
                    small = 0.2 * min(TRACK["sx0"], TRACK["sy0"])
                    if info["sx"] < small and info["sy"] < small:
                        continue
                elif info["sx"] > 0.2 or info["sy"] > 0.2:
                    continue
                clean = False
                if TRACK["sx0"] is not None:
                    clean = info["sx"] >= 0.82 * TRACK["sx0"] and info["sy"] >= 0.82 * TRACK["sy0"] and info["sx"] <= 1.25 * TRACK["sx0"] and info["sy"] <= 1.25 * TRACK["sy0"]
                    if TRACK.get("n0") is not None and cam == "front" and info["n"] < 0.6 * TRACK["n0"]:
                        clean = False
                if clean:
                    cen = (info["mx"], info["my"])
                else:
                    cen = circle_center(flat, TRACK["R"], (info["mx"], info["my"]), prior)
                dist = 0.0
                if prior is not None:
                    dist = math.sqrt((cen[0] - prior[0]) ** 2 + (cen[1] - prior[1]) ** 2)
                    if dist > gate:
                        continue
                key = (cand_score(c) - 3.0 * dist, 1 if clean else 0)
                if best is None or key > best[0]:
                    best = (key, {"s": s, "x": cen[0], "y": cen[1], "clean": clean, "n": info["n"],
                                  "sx": info["sx"], "sy": info["sy"], "cam": cam, "prompt": prompt,
                                  "seg": -1 if tag.startswith("post-release") else SEG["idx"], "tag": tag})
            if best is not None:
                break
        if best is not None:
            break
    if best is None:
        TRACK["misses"] = TRACK.get("misses", 0) + 1
        log("target obs", tag, "s", round(s, 1), "NOT FOUND", "(misses", TRACK["misses"], ")")
        return None
    TRACK["misses"] = 0
    smp = best[1]
    if TRACK["sx0"] is not None and TRACK.get("nref", 0) < 4 and smp["cam"] == "front":
        TRACK["nref"] = TRACK.get("nref", 0) + 1
        if smp["sx"] > TRACK["sx0"] or smp["sy"] > TRACK["sy0"]:
            TRACK["sx0"] = max(TRACK["sx0"], min(smp["sx"], 1.3 * TRACK["sx0"]))
            TRACK["sy0"] = max(TRACK["sy0"], min(smp["sy"], 1.3 * TRACK["sy0"]))
            TRACK["R"] = 0.25 * (TRACK["sx0"] + TRACK["sy0"]) / 0.806
            log("target reference extents grown to", round(TRACK["sx0"], 3), round(TRACK["sy0"], 3))
        smp["clean"] = smp["sx"] >= 0.82 * TRACK["sx0"] and smp["sy"] >= 0.82 * TRACK["sy0"]
        if smp["clean"]:
            TRACK["n0"] = max(TRACK.get("n0") or 0, smp["n"])
    SAMPLES.append(smp)
    perr = ""
    if MODEL["ok"]:
        pp = model_pos(s - SEG["off"])
        perr = round(math.sqrt((pp[0] - smp["x"]) ** 2 + (pp[1] - smp["y"]) ** 2), 4)
        smp["perr"] = perr
    log("target obs", tag, "s", round(s, 1), "xy", round(smp["x"], 4), round(smp["y"], 4), "clean", smp["clean"], "n", smp["n"], "ext", round(smp["sx"], 3), round(smp["sy"], 3), smp["cam"], "pred err", perr)
    return smp


# --------------------------------------------------------------------------- path model
def solve3(M, v):
    a = [[M[i][0], M[i][1], M[i][2], v[i]] for i in range(3)]
    for i in range(3):
        a[i][i] = a[i][i] + 1e-9
    for col in range(3):
        piv = col
        for r in range(col + 1, 3):
            if abs(a[r][col]) > abs(a[piv][col]):
                piv = r
        if abs(a[piv][col]) < 1e-12:
            return None
        if piv != col:
            tmp = a[col]
            a[col] = a[piv]
            a[piv] = tmp
        for r in range(3):
            if r != col:
                f = a[r][col] / a[col][col]
                for c in range(col, 4):
                    a[r][c] = a[r][c] - f * a[col][c]
    return (a[0][3] / a[0][0], a[1][3] / a[1][1], a[2][3] / a[2][2])


def fit_with_w(smps, w):
    M = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    vx = [0.0, 0.0, 0.0]
    vy = [0.0, 0.0, 0.0]
    for sm in smps:
        b = (1.0, math.cos(w * sm[0]), math.sin(w * sm[0]))
        for i in range(3):
            for j in range(3):
                M[i][j] = M[i][j] + b[i] * b[j]
            vx[i] = vx[i] + b[i] * sm[1]
            vy[i] = vy[i] + b[i] * sm[2]
    cx = solve3(M, vx)
    cy = solve3(M, vy)
    if cx is None or cy is None:
        return None
    err = 0.0
    for sm in smps:
        c = math.cos(w * sm[0])
        s = math.sin(w * sm[0])
        ex = cx[0] + cx[1] * c + cx[2] * s - sm[1]
        ey = cy[0] + cy[1] * c + cy[2] * s - sm[2]
        err = err + ex * ex + ey * ey
    return (math.sqrt(err / len(smps)), cx, cy)


def model_pos(tau):
    if MODEL["static"]:
        return (MODEL["cx"][0], MODEL["cy"][0])
    w = MODEL["w"]
    c = math.cos(w * tau)
    s = math.sin(w * tau)
    return (MODEL["cx"][0] + MODEL["cx"][1] * c + MODEL["cx"][2] * s,
            MODEL["cy"][0] + MODEL["cy"][1] * c + MODEL["cy"][2] * s)


def model_speed(tau):
    if MODEL["static"]:
        return 0.0
    w = MODEL["w"]
    c = math.cos(w * tau)
    s = math.sin(w * tau)
    dx = w * (-MODEL["cx"][1] * s + MODEL["cx"][2] * c)
    dy = w * (-MODEL["cy"][1] * s + MODEL["cy"][2] * c)
    return math.sqrt(dx * dx + dy * dy)


def fit_model(tag):
    allsm = [(sm["s"], sm["x"], sm["y"]) for sm in SAMPLES if sm["seg"] == SEG["idx"] and SEG["fixed"] and sm["clean"]]
    for drop in range(0, 40):
        if len(allsm) - drop < 6 and drop > 0:
            break
        ok = fit_model_on(allsm[drop:], tag + ("" if drop == 0 else " drop" + str(drop)))
        if ok:
            return True
        if MODEL["static"]:
            return False
    return False


def fit_model_on(smps, tag):
    if len(smps) < 3:
        log("model fit", tag, "too few clean samples", len(smps))
        return False
    mx = sum(sm[1] for sm in smps) / len(smps)
    my = sum(sm[2] for sm in smps) / len(smps)
    spread = max(math.sqrt((sm[1] - mx) ** 2 + (sm[2] - my) ** 2) for sm in smps)
    span = max(sm[0] for sm in smps) - min(sm[0] for sm in smps)
    if spread < 0.008 and span >= 40:
        MODEL["ok"] = True
        MODEL["static"] = True
        MODEL["cx"] = (mx, 0.0, 0.0)
        MODEL["cy"] = (my, 0.0, 0.0)
        MODEL["rms"] = spread
        MODEL["period"] = 1e9
        MODEL["w"] = 0.0
        MODEL["fit_n"] = len(smps)
        log("model fit", tag, "STATIC target at", round(mx, 4), round(my, 4), "spread", round(spread, 4), "n", len(smps), "span", span)
        return True
    if spread < 0.008:
        log("model fit", tag, "target looks still so far; span", span)
        return False
    if len(smps) < 6 or span < 25:
        log("model fit", tag, "moving target, not enough samples yet", len(smps), "span", span)
        return False
    best = None
    table = []
    for i in range(190):
        period = 30.0 * (1.025 ** i)
        if period > 3000:
            break
        r = fit_with_w(smps, 2.0 * math.pi / period)
        if r is None:
            continue
        table.append((period, r))
        if best is None or r[0] < best[0]:
            best = (r[0], period, r[1], r[2])
    if best is None:
        return False
    p0 = best[1]
    for j in range(-12, 13):
        period = p0 * (1.0 + 0.002 * j)
        r = fit_with_w(smps, 2.0 * math.pi / period)
        if r is not None and r[0] < best[0]:
            best = (r[0], period, r[1], r[2])
    MODEL["ok"] = best[0] < 0.012
    MODEL["static"] = False
    MODEL["w"] = 2.0 * math.pi / best[1]
    MODEL["period"] = best[1]
    MODEL["cx"] = best[2]
    MODEL["cy"] = best[3]
    MODEL["rms"] = best[0]
    MODEL["fit_n"] = len(smps)
    ax = math.sqrt(best[2][1] ** 2 + best[2][2] ** 2)
    ay = math.sqrt(best[3][1] ** 2 + best[3][2] ** 2)
    log("model fit", tag, "period", round(best[1], 1), "rms", round(best[0], 4), "center", round(best[2][0], 4), round(best[3][0], 4), "amp", round(ax, 3), round(ay, 3), "n", len(smps), "span", span, "ok", MODEL["ok"])
    return MODEL["ok"]


def nearest_tau(x, y, lo, hi):
    best = None
    n = int((hi - lo) / 0.5) + 1
    if n > 4000:
        n = 4000
    for i in range(n):
        t = lo + 0.5 * i
        p = model_pos(t)
        d = (p[0] - x) ** 2 + (p[1] - y) ** 2
        if best is None or d < best[0]:
            best = (d, t)
    return best[1], math.sqrt(best[0])


def wmedian(pairs):
    if len(pairs) == 0:
        return None
    ordered = sorted(pairs)
    total = sum(p[1] for p in ordered)
    acc = 0.0
    for p in ordered:
        acc = acc + p[1]
        if acc >= total / 2.0:
            return p[0]
    return ordered[-1][0]


def seg_offsets(off_center, win, seg_idx):
    pairs = []
    used = 0
    for sm in SAMPLES:
        if sm["seg"] != seg_idx:
            continue
        tp = sm["s"] - off_center
        t, d = nearest_tau(sm["x"], sm["y"], tp - win, tp + win)
        lim = 0.012 if sm["clean"] else 0.018
        if d <= lim:
            pairs.append((sm["s"] - t, 3.0 if sm["clean"] else 1.0))
            used = used + 1
    return pairs


SEG_OFFS = {0: 0.0}


def update_offset(tag):
    if SEG["fixed"] and MODEL["ok"] and not MODEL["static"]:
        n_clean = len([sm for sm in SAMPLES if sm["seg"] == SEG["idx"] and sm["clean"]])
        if n_clean > MODEL["fit_n"]:
            keep = (MODEL["w"], MODEL["cx"], MODEL["cy"], MODEL["rms"], MODEL["period"], MODEL["fit_n"])
            if not fit_model("refresh " + tag):
                MODEL["ok"] = True
                MODEL["static"] = False
                MODEL["w"] = keep[0]
                MODEL["cx"] = keep[1]
                MODEL["cy"] = keep[2]
                MODEL["rms"] = keep[3]
                MODEL["period"] = keep[4]
                MODEL["fit_n"] = n_clean
        return SEG["off"]
    if SEG["fixed"] or not MODEL["ok"] or MODEL["static"]:
        return SEG["off"]
    pairs = seg_offsets(SEG["prior_off"], SEG["win"], SEG["idx"])
    if len(pairs) > 0:
        off = wmedian(pairs)
        if abs(off - SEG["off"]) > 0.25:
            log("phase update", tag, "offset", round(SEG["off"], 2), "->", round(off, 2), "from", len(pairs), "samples")
        SEG["off"] = off
        if sum(p[1] for p in pairs) >= 4.0:
            SEG_OFFS[SEG["idx"]] = off
    return SEG["off"]


def refit_all(tag):
    """Refit the path on samples from every segment whose phase offset is known."""
    if not MODEL["ok"] or MODEL["static"]:
        return False
    smps = []
    for sm in SAMPLES:
        if sm["clean"] and sm["seg"] in SEG_OFFS:
            smps.append((sm["s"] - SEG_OFFS[sm["seg"]], sm["x"], sm["y"]))
    if len(smps) < MODEL["fit_n"] + 3:
        return False
    best = None
    for j in range(-60, 61):
        period = MODEL["period"] * (1.0 + 0.005 * j)
        r = fit_with_w(smps, 2.0 * math.pi / period)
        if r is not None and (best is None or r[0] < best[0]):
            best = (r[0], period, r[1], r[2])
    if best is None or best[0] > 0.010:
        log("joint refit", tag, "rejected", None if best is None else round(best[0], 4))
        return False
    old_rms = MODEL["rms"]
    MODEL["w"] = 2.0 * math.pi / best[1]
    MODEL["period"] = best[1]
    MODEL["cx"] = best[2]
    MODEL["cy"] = best[3]
    MODEL["rms"] = best[0]
    MODEL["fit_n"] = len(smps)
    log("joint refit", tag, "period", round(best[1], 1), "rms", round(best[0], 4), "(was", round(old_rms, 4), ") n", len(smps), "segments", len(SEG_OFFS))
    # re-anchor the current segment's offset under the new path
    if SEG["idx"] != 0:
        pairs = seg_offsets(SEG["off"], 6.0, SEG["idx"])
        if len(pairs) > 0:
            SEG["off"] = wmedian(pairs)
            SEG["prior_off"] = SEG["off"]
            SEG["win"] = 6.0
    return True


def model_healthy():
    if not MODEL["ok"] or MODEL["static"]:
        return True
    if TRACK.get("misses", 0) >= 3:
        log("model health: target missed", TRACK["misses"], "times in a row")
        return False
    recent = [sm for sm in SAMPLES if sm["seg"] == SEG["idx"] and sm["clean"] and sm.get("perr") is not None]
    recent = recent[-3:]
    bad = [sm for sm in recent if sm["perr"] > 0.03]
    if len(bad) >= 2:
        log("model health: clean samples disagree with the path model", [sm["perr"] for sm in recent])
        return False
    return True


def rebuild_model(tag, grip):
    """Re-learn the path from fresh samples of the current motion segment."""
    log("REBUILD path model", tag)
    MODEL["ok"] = False
    MODEL["static"] = False
    # samples of the current segment share one continuous motion; re-express them on the
    # clock time base and drop clean samples that are inconsistent with each other later
    SEG["off"] = 0.0
    SEG["prior_off"] = 0.0
    SEG["fixed"] = True
    SEG["win"] = 4.0
    for key in list(SEG_OFFS.keys()):
        SEG_OFFS.pop(key)
    SEG_OFFS[SEG["idx"]] = 0.0
    TRACK["misses"] = 0
    for k in range(16):
        if STATE["terminated"]:
            break
        last = [sm for sm in SAMPLES if sm["seg"] == SEG["idx"]]
        pr = None
        gate = 0.6
        if len(last) > 0:
            pr = (last[-1]["x"], last[-1]["y"])
            gate = min(0.6, 0.06 + 0.012 * (clock() - last[-1]["s"]))
        observe_target(pr, "rebuild", gate)
        if fit_model("rebuild " + str(k)):
            return True
        if hold_ticks(4, grip) <= 0:
            break
    return False


def tau_now():
    return clock() - SEG["off"]


def arrival(ax, ay, tn):
    # time (steps from now) until the target next passes close to (ax, ay), and that distance:
    # the first local minimum of the distance that is within 4 mm of the best approach
    lo = tn - 4.0
    hi = tn + min(MODEL["period"], 600.0) + 4.0
    n = int((hi - lo) / 0.5) + 1
    if n > 3000:
        n = 3000
    ds = []
    for i in range(n):
        p = model_pos(lo + 0.5 * i)
        ds.append(math.sqrt((p[0] - ax) ** 2 + (p[1] - ay) ** 2))
    dbest = min(ds)
    for i in range(n):
        if ds[i] <= dbest + 0.004:
            j = i
            for k in range(i, n - 1):
                if ds[k + 1] < ds[k]:
                    j = k + 1
                else:
                    break
            return lo + 0.5 * j - tn, ds[j]
    return 0.0, dbest


def sample_target(tag):
    pr = None
    gate = 0.15
    if MODEL["ok"]:
        pr = model_pos(tau_now())
    elif len(SAMPLES) > 0:
        pr = (SAMPLES[-1]["x"], SAMPLES[-1]["y"])
        gate = min(0.5, 0.06 + 0.012 * (clock() - SAMPLES[-1]["s"]))
    return observe_target(pr, tag, gate)


# --------------------------------------------------------------------------- pick helpers
def gripper_frac():
    g = gripper_reading()
    if g is None or OPEN_READING is None or OPEN_READING <= 1e-6:
        return None
    return g / OPEN_READING


def lift_cube(q, xy, tag):
    a = clock()
    n0 = STATE["steps"]
    move_rec((xy[0], xy[1], LIFT_Z), q, 0.015, 250, "lift " + tag)
    n = STATE["steps"] - n0
    return a, n


def resume_estimate(s_lift_start, n_lift):
    frac = 0.045 / LIFT_DZ
    if frac > 1.0:
        frac = 1.0
    return s_lift_start + frac * n_lift


def cube_seen_on_table(xy, radius):
    seen = find_cube(FRONT, COLOR, TABLE_Z, 0.30, near=xy, near_radius=radius)
    if seen is None:
        return None, None
    return seen, seen["ztop"] - TABLE_Z


# --------------------------------------------------------------------------- intercept
def release_now(tag):
    here0 = ee_position()
    if here0 is not None and here0[2] > RELEASE_Z + 0.02:
        log("release requested at height", round(here0[2], 3), "; lowering first")
        move_rec((here0[0], here0[1], RELEASE_Z), Q_GRASP, 0.008, 200, "lower-before-release")
    s = clock()
    tn = s - SEG["off"]
    here = ee_position()
    pred = model_pos(tn + L_REL) if MODEL["ok"] else None
    miss = None
    if pred is not None and here is not None:
        miss = math.sqrt((pred[0] - here[0]) ** 2 + (pred[1] - here[1]) ** 2)
    log("RELEASE", tag, "s", round(s, 1), "tau", round(tn, 1), "ee", here, "pred target", pred, "pred miss", miss)
    do_gripper_rec(False)
    return {"s": s, "tau_stop": tn + L_REL, "off": SEG["off"], "xy": (here[0], here[1]) if here is not None else None, "miss": miss, "seg": SEG["idx"]}


def static_place(q, tag):
    c = (MODEL["cx"][0], MODEL["cy"][0])
    ob = observe_target(c, "static-check", 0.15)
    if ob is not None and MODEL["ok"] and MODEL["static"]:
        d = math.sqrt((ob["x"] - c[0]) ** 2 + (ob["y"] - c[1]) ** 2)
        confirm = False
        if d > (0.012 if ob["clean"] else 0.022):
            hold_ticks(4, 0.0)
            ob2 = observe_target(c, "static-confirm", 0.15)
            if ob2 is not None:
                d2 = math.sqrt((ob2["x"] - c[0]) ** 2 + (ob2["y"] - c[1]) ** 2)
                dd = math.sqrt((ob2["x"] - ob["x"]) ** 2 + (ob2["y"] - ob["y"]) ** 2)
                confirm = d2 > (0.012 if ob2["clean"] else 0.022) and (dd > 0.003 or (ob["clean"] and ob2["clean"]))
                log("static confirm: offset", round(d2, 4), "change between looks", round(dd, 4), "confirmed", confirm)
        if confirm:
            log("static target appears to have moved by", round(d, 4), "; refitting")
            MODEL["static"] = False
            MODEL["ok"] = False
            if fit_model("static-recheck") and not MODEL["static"]:
                return moving_place(q, tag)
            if not MODEL["ok"]:
                MODEL["ok"] = True
                MODEL["static"] = True
                MODEL["cx"] = (ob["x"], 0.0, 0.0)
                MODEL["cy"] = (ob["y"], 0.0, 0.0)
            c = (MODEL["cx"][0], MODEL["cy"][0])
        elif ob["clean"]:
            c = (0.5 * (c[0] + ob["x"]), 0.5 * (c[1] + ob["y"]))
    here = ee_position()
    if here is not None and math.sqrt((here[0] - c[0]) ** 2 + (here[1] - c[1]) ** 2) > 0.008:
        if here[2] < TRANSIT_Z - 0.02:
            move_rec((here[0], here[1], TRANSIT_Z), q, 0.015, 200, "rise " + tag)
        move_rec((c[0], c[1], TRANSIT_Z), q, 0.012, 300, "transport " + tag)
    move_rec((c[0], c[1], RELEASE_Z), q, 0.006, 200, "lower " + tag)
    return release_now(tag)


def moving_place(q, tag):
    for attempt in range(7):
        if STATE["terminated"]:
            return None
        if not model_healthy():
            if not rebuild_model(tag, 0.0):
                log("path model could not be rebuilt; releasing over the last sighting")
                return None
            if MODEL["static"]:
                return static_place(q, tag + " rebuilt-static")
        update_offset("plan")
        s = clock()
        tn = s - SEG["off"]
        here = ee_position()
        if here is None:
            return None
        low = here[2] < RELEASE_Z + 0.025
        found = None
        maxd = int(min(MODEL["period"], 500.0)) + 40
        for dstep in range(2, maxd):
            Q = model_pos(tn + dstep)
            dl = math.sqrt((Q[0] - here[0]) ** 2 + (Q[1] - here[1]) ** 2)
            if low and dl <= 0.06:
                need = t_move(dl)
                mode = "hop"
            elif low:
                need = t_move(TRANSIT_Z - here[2]) + t_move(dl) + t_move(TRANSIT_Z - RELEASE_Z)
                mode = "rise"
            else:
                need = t_move(dl) + t_move(here[2] - RELEASE_Z)
                mode = "transit"
            need = need + L_REL + 6.0
            if dstep >= need:
                found = (dstep, Q, dl, mode)
                break
        if found is None:
            log("intercept", tag, "no feasible point; releasing over predicted target")
            return release_now(tag + " fallback")
        dstep, Q, dl, mode = found
        log("intercept", tag, "attempt", attempt, "mode", mode, "lead", dstep, "Q", round(Q[0], 4), round(Q[1], 4), "lateral", round(dl, 3), "speed", round(model_speed(tn), 4))
        if mode == "hop":
            move_rec((Q[0], Q[1], RELEASE_Z), q, 0.006, 150, "hop " + tag)
        else:
            if mode == "rise":
                move_rec((here[0], here[1], TRANSIT_Z), q, 0.015, 200, "rise " + tag)
            if dl > 0.006:
                move_rec((Q[0], Q[1], TRANSIT_Z), q, 0.012, 300, "transit " + tag)
            here2 = ee_position()
            pr = model_pos(tau_now())
            observe_target(prior=pr, tag="above")
            update_offset("above")
            if not model_healthy():
                continue
            tn2 = tau_now()
            if here2 is None:
                here2 = (Q[0], Q[1], TRANSIT_Z)
            dt, dmin = arrival(here2[0], here2[1], tn2)
            need = 0.8 * t_move(here2[2] - RELEASE_Z) + L_REL
            log("above intercept: arrival in", round(dt, 1), "closest", round(dmin, 4), "descent needs", round(need, 1))
            if dmin > 0.02 or dt < need:
                continue
            move_rec((here2[0], here2[1], RELEASE_Z), q, 0.006, 200, "descend " + tag)
        # wait just above the table for the target to arrive
        replan = False
        for wi in range(40):
            if STATE["terminated"]:
                return None
            here3 = ee_position()
            tn3 = tau_now()
            dt, dmin = arrival(here3[0], here3[1], tn3)
            prd = model_pos(tn3 + L_REL)
            miss = math.sqrt((prd[0] - here3[0]) ** 2 + (prd[1] - here3[1]) ** 2)
            if miss <= 0.006 or (dt <= L_REL + 0.5 and miss <= MISS_OK):
                return release_now(tag)
            if dmin > 0.02:
                log("wait: path does not pass close enough", round(dmin, 4), "replan")
                replan = True
                break
            if dt < L_REL - 0.5:
                log("wait: target already passed (dt", round(dt, 1), "miss", round(miss, 4), ") replan")
                replan = True
                break
            k = int(dt - L_REL)
            if k > 5:
                k = 5
            if k < 1:
                k = 1
            log("wait: dt", round(dt, 1), "closest", round(dmin, 4), "miss@release", round(miss, 4), "hold", k)
            got = hold_ticks(k, 0.0)
            if got <= 0:
                log("wait: cannot hold still; releasing now (dt", round(dt, 1), ")")
                return release_now(tag + " nohold")
            observe_target(prior=model_pos(tau_now()), tag="wait")
            update_offset("wait")
            if not model_healthy():
                replan = True
                break
        if not replan:
            log("wait loop exhausted; replan")
    log("intercept", tag, "gave up; releasing here")
    return release_now(tag + " giveup")


def verify_release(rel, q):
    # returns True / False / None (unknown) and leaves the gripper open at grasp height
    s_a = clock()
    if MODEL["ok"] and MODEL["static"]:
        c = (MODEL["cx"][0], MODEL["cy"][0])
        if rel["xy"] is None:
            return None
        d = math.sqrt((rel["xy"][0] - c[0]) ** 2 + (rel["xy"][1] - c[1]) ** 2)
        log("verify static: release offset from target", round(d, 4))
        seen = find_cube(FRONT, COLOR, TABLE_Z, 0.12, near=rel["xy"], near_radius=0.08)
        if seen is not None:
            dc = math.sqrt((seen["cx"] - c[0]) ** 2 + (seen["cy"] - c[1]) ** 2)
            log("verify static: cube seen at", round(seen["cx"], 4), round(seen["cy"], 4), "offset from target", round(dc, 4))
            if dc > 0.035:
                rel["xy"] = (seen["cx"], seen["cy"])
                return False
            if dc < 0.025:
                return True
        return d < 0.025
    if not MODEL["ok"]:
        return None
    p_stop = model_pos(rel["tau_stop"])
    obs_a = observe_target(prior=p_stop, tag="post-release")
    return {"obs_a": obs_a, "p_stop": p_stop}


def verify_second(rel, first):
    if first is None or first is True or first is False:
        return first
    obs_a = first["obs_a"]
    p_stop = first["p_stop"]
    obs_b = observe_target(prior=p_stop, tag="post-release-2")
    if obs_a is None and obs_b is None:
        log("verify: target not visible; trusting prediction (miss", rel["miss"], ")")
        if rel["miss"] is not None and rel["miss"] > 0.03:
            return False
        return None
    if obs_a is not None and obs_b is not None and MODEL["ok"]:
        # displacement along the direction the target would travel if it had not stopped
        ta = obs_a["s"] - rel["off"]
        pa = model_pos(ta)
        pb = model_pos(ta + 1.0)
        tx = pb[0] - pa[0]
        ty = pb[1] - pa[1]
        tn = math.sqrt(tx * tx + ty * ty)
        v = tn
        expd = v * (obs_b["s"] - obs_a["s"])
        dx = obs_b["x"] - obs_a["x"]
        dy = obs_b["y"] - obs_a["y"]
        dpar = (dx * tx + dy * ty) / tn if tn > 1e-9 else 0.0
        disp = math.sqrt(dx * dx + dy * dy)
        log("verify: displacement", round(disp, 4), "along path", round(dpar, 4), "expected if moving", round(expd, 4))
        if expd >= 0.015:
            if dpar < 0.3 * expd and disp < 0.6 * expd:
                return True
            if dpar > 0.65 * expd:
                return False
    score_stop = 0.0
    score_move = 0.0
    nobs = 0
    for ob in (obs_a, obs_b):
        if ob is None:
            continue
        pm = model_pos(ob["s"] - rel["off"])
        score_stop = score_stop + math.sqrt((ob["x"] - p_stop[0]) ** 2 + (ob["y"] - p_stop[1]) ** 2)
        score_move = score_move + math.sqrt((ob["x"] - pm[0]) ** 2 + (ob["y"] - pm[1]) ** 2)
        nobs = nobs + 1
    log("verify: stop-score", round(score_stop, 4), "move-score", round(score_move, 4), "obs", nobs)
    if score_move + 0.02 * nobs < score_stop:
        return False
    if score_stop + 0.01 * nobs < score_move:
        return True
    return None


def start_segment(rel, verdict, s_lift_start, n_lift):
    # called after lifting the cube again; sets the phase hypothesis for the new motion segment
    s_res = resume_estimate(s_lift_start, n_lift)
    if not MODEL["ok"] or MODEL["static"]:
        return
    if verdict is False:
        # the target never stopped: same phase as before
        SEG["off"] = rel["off"]
        SEG["prior_off"] = rel["off"]
        SEG["win"] = 4.0
        SEG["fixed"] = False
        log("segment continues (target did not stop); offset", round(SEG["off"], 2))
        return
    SEG["idx"] = SEG["idx"] + 1
    SEG["off"] = s_res - rel["tau_stop"]
    SEG["prior_off"] = SEG["off"]
    SEG["win"] = 0.6 * n_lift + 5.0
    SEG["fixed"] = False
    SEG["s_start"] = s_lift_start
    SEG["alt_off"] = rel["off"]
    log("segment", SEG["idx"], "resume est", round(s_res, 1), "prior offset", round(SEG["off"], 2), "window", round(SEG["win"], 1))


def retro_check(rel):
    # after the first observations of a new segment: did the previous release really stop it?
    if not MODEL["ok"] or MODEL["static"] or SEG["idx"] == rel["seg"]:
        return None
    stop_hits = 0
    move_hits = 0
    for sm in SAMPLES:
        if sm["seg"] != SEG["idx"]:
            continue
        tp = sm["s"] - SEG["prior_off"]
        t1, d1 = nearest_tau(sm["x"], sm["y"], tp - SEG["win"], tp + SEG["win"])
        tp2 = sm["s"] - rel["off"]
        t2, d2 = nearest_tau(sm["x"], sm["y"], tp2 - 3.0, tp2 + 3.0)
        lim = 0.012 if sm["clean"] else 0.018
        if d1 <= lim and d2 > 0.03:
            stop_hits = stop_hits + 1
        if d2 <= lim and d1 > 0.03:
            move_hits = move_hits + 1
    log("retro check: stop-consistent", stop_hits, "continuous-consistent", move_hits)
    if move_hits >= 2 and stop_hits == 0:
        return False
    if stop_hits >= 1 and move_hits == 0:
        return True
    return None


# =========================================================================== main
clock_init()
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
META_TEXT = ""
try:
    META_TEXT = str(cam_robomme.get_controller_metadata())
    log("controller metadata:", META_TEXT[:1200])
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

# joint-position action mode names advertised by the controller metadata
mt = META_TEXT
for ch in "{}[](),:'\"=":
    mt = mt.replace(ch, " ")
for tok in mt.split():
    tl = tok.lower()
    if "joint" in tl and "pos" in tl and "delta" not in tl and "vel" not in tl and len(tok) < 40:
        if tok not in HOLD["modes"]:
            HOLD["modes"].append(tok)
HOLD["modes"] = HOLD["modes"][:4]
STEP_LIMIT = 1500
toks = mt.split()
for i, tok in enumerate(toks):
    tl = tok.lower()
    if ("max" in tl and "step" in tl) or tl in ("horizon", "step_limit", "max_episode_steps"):
        if i + 1 < len(toks):
            try:
                v = int(float(toks[i + 1]))
                if v >= 200 and v < STEP_LIMIT:
                    STEP_LIMIT = v
            except Exception:
                pass
log("step limit assumed", STEP_LIMIT)
log("hold modes to try", HOLD["modes"])

COUNT, count_src = parse_count(language)
if COUNT < 1:
    COUNT = 1
if COUNT > 12:
    COUNT = 12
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

# ----------------------------------------------------------------- scene perception
TABLE_Z = estimate_table_z(FRONT)
target = find_flat(CAMERAS, ("purple target", "target", "bullseye target", "purple and white target", "round target"), TABLE_Z, "target")
if target is None and TABLE_Z is not None:
    target = find_flat(CAMERAS, ("purple target", "target", "bullseye"), None, "target")
S_TARGET0 = clock()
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
BUTTON_PROMPTS = ("button", "white button", "push button", "round button", "gray button")
button = find_flat(CAMERAS, BUTTON_PROMPTS, TABLE_Z, "button", EXCLUDE)
if button is not None:
    log("button", button["cam"], button["prompt"], "center", round(button["cx"], 4), round(button["cy"], 4), "ztop", round(button["ztop"], 4), "size", round(button["sx"], 3), round(button["sy"], 3), "rgb", button["rgb"])

if TABLE_Z is None and button is not None:
    TABLE_Z = button["zlow"]
if TABLE_Z is None:
    TABLE_Z = 0.0
    log("WARNING: table height unobserved, using base-frame zero")

# target tracking reference (clean view with the arm at home)
if target is not None and target["cam"] == "front":
    TRACK["prompt"] = target["prompt"]
    TRACK["sx0"] = target["sx"]
    TRACK["sy0"] = target["sy"]
    TRACK["R"] = 0.25 * (target["sx"] + target["sy"]) / 0.806
    TRACK["rgb"] = target["rgb"]
    SAMPLES.append({"s": S_TARGET0, "x": target["mx"], "y": target["my"], "clean": True, "n": target["n"],
                    "sx": target["sx"], "sy": target["sy"], "cam": "front", "prompt": target["prompt"], "seg": 0, "tag": "init"})
    TRACK["n0"] = target["n"]
    log("target reference radius", round(TRACK["R"], 4), "points", target["n"])
else:
    log("target reference from front camera unavailable; tracking with the first front sighting")
    first = observe_target(None, "init-front")
    if first is not None:
        TRACK["prompt"] = first["prompt"]
        TRACK["sx0"] = first["sx"]
        TRACK["sy0"] = first["sy"]
        TRACK["R"] = 0.25 * (first["sx"] + first["sy"]) / 0.806
        first["clean"] = True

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


def grasp_quat(yaw):
    rel = yaw - HOME_YAW
    rel = wrap90(rel)
    qz = (math.cos(rel / 2.0), 0.0, 0.0, math.sin(rel / 2.0))
    return qnorm(qmul(qz, HOME_Q))


GRASP_Z = TABLE_Z + CUBE_H / 2.0
if GRASP_Z < TABLE_Z + 0.012:
    GRASP_Z = TABLE_Z + 0.012
if cube is not None and GRASP_Z > cube["ztop"] - 0.008:
    GRASP_Z = cube["ztop"] - 0.008
LIFT_Z = GRASP_Z + LIFT_DZ
TRANSIT_Z = LIFT_Z
RELEASE_Z = GRASP_Z + RELEASE_DZ
HOVER_Z = max(LIFT_Z, TABLE_Z + 0.12)
Q_GRASP = grasp_quat(CUBE_YAW)
log("heights: grasp", round(GRASP_Z, 4), "lift", round(LIFT_Z, 4), "release", round(RELEASE_Z, 4), "hover", round(HOVER_Z, 4))

do_gripper_rec(False)
OPEN_READING = gripper_reading()
log("open gripper reading", OPEN_READING)

# a few short still holds to sample the target's motion with an unoccluded view
for i in range(3):
    got = hold_ticks(5, 1.0)
    sample_target("initial")
    if got <= 0:
        break
fit_model("initial")


def pick_at(cx, cy, q, observe, tag):
    """Open, approach from above, grasp at GRASP_Z, lift to LIFT_Z.  Returns
    (held, s_lift_start, n_lift)."""
    do_gripper_rec(False)
    here = ee_position()
    far = True
    if here is not None:
        far = math.sqrt((here[0] - cx) ** 2 + (here[1] - cy) ** 2) > 0.01 or here[2] < GRASP_Z + 0.03
    if far:
        if here is not None and here[2] < HOVER_Z - 0.03:
            move_rec((here[0], here[1], HOVER_Z), q, 0.015, 200, "clear " + tag)
        here = ee_position()
        if observe and here is not None:
            mid = (0.5 * (here[0] + cx), 0.5 * (here[1] + cy), 0.5 * (here[2] + HOVER_Z))
            move_rec(mid, q, 0.02, 300, "approach-mid " + tag)
            sample_target("approach-mid")
        move_rec((cx, cy, HOVER_Z), q, 0.015, 300, "pre-grasp " + tag)
        if observe:
            sample_target("pre-grasp")
    move_rec((cx, cy, GRASP_Z), q, 0.008, 200, "grasp " + tag)
    if observe:
        sample_target("grasp")
    do_gripper_rec(True)
    frac = gripper_frac()
    log("gripper after close", frac)
    if frac is not None and frac < 0.08:
        return False, None, 0
    s0, n = lift_cube(q, (cx, cy), tag)
    if observe:
        sample_target("lift")
    frac = gripper_frac()
    log("gripper after lift", frac)
    if frac is not None and frac < 0.08:
        return False, s0, n
    if frac is None:
        seen, lifted = cube_seen_on_table((cx, cy), 0.05)
        if seen is not None and lifted is not None and lifted < CUBE_H + 0.03:
            log("cube still on the table after lift")
            return False, s0, n
    return True, s0, n


def recover_pick(near_xy, tag):
    """Find the cube again (near near_xy if given) and pick it."""
    for k in range(3):
        if STATE["terminated"]:
            return False, None, 0
        here = ee_position()
        if here is not None and here[2] < HOVER_Z - 0.03:
            do_gripper_rec(False)
            move_rec((here[0], here[1], HOVER_Z), Q_GRASP, 0.015, 200, "recover-clear")
        c = None
        if near_xy is not None:
            c = find_cube(CAMERAS, COLOR, TABLE_Z, 0.12, near=near_xy, near_radius=0.10)
        if c is None:
            c = find_cube(CAMERAS, COLOR, TABLE_Z, 0.12)
        if c is None:
            log("recover: cube not found")
            return False, None, 0
        log("recover: cube at", round(c["cx"], 4), round(c["cy"], 4), "ztop", round(c["ztop"], 4))
        held, s0, n = pick_at(c["cx"], c["cy"], Q_GRASP, MODEL["ok"] is False, tag + " recover" + str(k))
        if held:
            return True, s0, n
        near_xy = (c["cx"], c["cy"])
    return False, None, 0


# ----------------------------------------------------------------- first pick
held = False
s_lift = None
n_lift = 0
if cube is not None:
    held, s_lift, n_lift = pick_at(cube["cx"], cube["cy"], Q_GRASP, True, "first")
    if not held:
        log("first grasp failed; recovering")
        held, s_lift, n_lift = recover_pick((cube["cx"], cube["cy"]), "first")
else:
    held, s_lift, n_lift = recover_pick(None, "first")

if not fit_model("after first lift"):
    for k in range(10):
        if MODEL["ok"] or STATE["terminated"]:
            break
        got = hold_ticks(4, 0.0)
        sample_target("extra")
        fit_model("extra " + str(k))
        if got <= 0:
            break

# ----------------------------------------------------------------- pick/place cycles
placed = 0
attempts = 0
cycle_costs = []
LAST_END = [STATE["steps"]]
releases = []
final_rel = None
try:
    for cyc in range(COUNT + 5):
        if placed >= COUNT or STATE["terminated"]:
            break
        if not held:
            log("not holding the cube; recovering")
            near = releases[-1]["xy"] if len(releases) > 0 else None
            held, s_lift, n_lift = recover_pick(near, "cycle" + str(cyc))
            if not held:
                log("cube lost; stopping cycles")
                break
        attempts = attempts + 1
        start_steps = STATE["steps"]
        rel = None
        if MODEL["ok"] and MODEL["static"]:
            rel = static_place(Q_GRASP, "c" + str(cyc))
        elif MODEL["ok"]:
            rel = moving_place(Q_GRASP, "c" + str(cyc))
        else:
            for k in range(12):
                if MODEL["ok"] or STATE["terminated"]:
                    break
                got = hold_ticks(4, 0.0)
                sample_target("model-wait")
                fit_model("model-wait " + str(k))
                if got <= 0:
                    break
        if rel is None and MODEL["ok"] and MODEL["static"]:
            rel = static_place(Q_GRASP, "c" + str(cyc))
        elif rel is None and MODEL["ok"]:
            rel = moving_place(Q_GRASP, "c" + str(cyc))
        elif rel is None:
            ob = sample_target("fallback")
            if ob is None:
                log("no target model and no sighting; releasing at the last sighting")
                ob = SAMPLES[-1] if len(SAMPLES) > 0 else None
            if ob is None:
                break
            MODEL["static"] = True
            MODEL["cx"] = (ob["x"], 0.0, 0.0)
            MODEL["cy"] = (ob["y"], 0.0, 0.0)
            MODEL["period"] = 1e9
            MODEL["w"] = 0.0
            rel = static_place(Q_GRASP, "c" + str(cyc) + " fallback")
            MODEL["static"] = False
        if rel is None:
            break
        releases.append(rel)
        held = False
        first = verify_release(rel, Q_GRASP)
        # second look a few ticks later (the arm stays where it released)
        if first is not None and first is not True and first is not False:
            nwait = 4
            if MODEL["ok"] and not MODEL["static"]:
                v = model_speed(rel["tau_stop"])
                if v > 1e-4:
                    nwait = int(0.022 / v) + 1
                if nwait < 4:
                    nwait = 4
                if nwait > 20:
                    nwait = 20
            got = hold_ticks(nwait, 1.0)
            if got <= 0:
                here = ee_position()
                if here is not None:
                    move_rec((here[0], here[1], here[2] + 0.02), Q_GRASP, 0.008, 60, "post-release rise")
        verdict = verify_second(rel, first)
        counted = verdict is not False
        if counted:
            placed = placed + 1
        rel["verdict"] = verdict
        rel["counted"] = counted
        cycle_costs.append(STATE["steps"] - LAST_END[0])
        LAST_END[0] = STATE["steps"]
        log("release", len(releases), "verdict", verdict, "placed", placed, "of", COUNT, "steps", STATE["steps"])
        if placed >= COUNT:
            final_rel = rel
            break
        # budget: if the remaining cycles look tight, lift less (still clear of other cubes)
        if len(cycle_costs) > 0:
            per = sum(cycle_costs) / len(cycle_costs)
            left = STEP_LIMIT - STATE["steps"]
            todo = COUNT - placed
            if per * todo + 110 > left and LIFT_Z > GRASP_Z + 0.075:
                LIFT_Z = GRASP_Z + 0.07
                TRANSIT_Z = LIFT_Z
                LIFT_DZ = 0.07
                log("budget tight (left", left, "per cycle", round(per, 1), "todo", todo, "): lift lowered to", round(LIFT_Z, 3))
        # re-grasp the cube right below the open gripper
        gx = rel["xy"][0] if rel["xy"] is not None else None
        gy = rel["xy"][1] if rel["xy"] is not None else None
        if gx is None:
            continue
        move_rec((gx, gy, GRASP_Z), Q_GRASP, 0.008, 120, "regrasp descend")
        do_gripper_rec(True)
        frac = gripper_frac()
        log("regrasp gripper", frac)
        if frac is not None and frac < 0.08:
            log("regrasp missed")
            held, s_lift, n_lift = recover_pick((gx, gy), "regrasp")
            if not held:
                break
        else:
            s_lift, n_lift = lift_cube(Q_GRASP, (gx, gy), "cycle" + str(cyc))
            held = True
            frac = gripper_frac()
            if frac is not None and frac < 0.08:
                log("cube dropped during lift")
                held, s_lift, n_lift = recover_pick((gx, gy), "relift")
                if not held:
                    break
        if MODEL["ok"] and not MODEL["static"]:
            start_segment(rel, verdict, s_lift, n_lift)
            sample_target("after-lift")
            retro = retro_check(rel)
            if retro is False and rel["counted"]:
                log("retro: previous release did not stop the target; uncounting it")
                placed = placed - 1
                rel["counted"] = False
                SEG["off"] = rel["off"]
                SEG["prior_off"] = rel["off"]
                SEG["win"] = 4.0
            update_offset("after-lift")
            refit_all("cycle" + str(cyc))
except Exception as e:
    log("ERROR in pick/place cycles:", str(e)[:300])
    REPORT["cycle_error"] = str(e)[:300]

REPORT["placed"] = placed
REPORT["attempts"] = attempts
REPORT["releases"] = len(releases)
REPORT["cycle_costs"] = cycle_costs
REPORT["model"] = {"ok": MODEL["ok"], "static": MODEL["static"], "period": MODEL["period"], "rms": MODEL["rms"]}
REPORT["hold_combo"] = str(HOLD["combo"])
REPORT["clock_ts"] = CLK["use_ts"]

# ----------------------------------------------------------------- press the button
pressed = False
here = ee_position()
if here is not None and here[2] < TRANSIT_Z - 0.01:
    move_rec((here[0], here[1], TRANSIT_Z), Q_GRASP, 0.015, 150, "leave cube")
if button is None:
    if HOME_P is not None:
        move_rec(HOME_P, HOME_Q, 0.02, 300, "observe")
    button = find_flat(CAMERAS, BUTTON_PROMPTS, TABLE_Z, "button", EXCLUDE[:1])
if button is None:
    log("ERROR: button not found")
else:
    bx = button["cx"]
    by = button["cy"]
    btop = button["ztop"]
    do_gripper_rec(True)
    q = grasp_quat(HOME_YAW)
    bh = max(TRANSIT_Z, btop + 0.06)
    move_rec((bx, by, bh), q, 0.015, 300, "above button")
    move_rec((bx, by, btop + 0.02), q, 0.01, 200, "touch button")
    press_z = max(TABLE_Z + 0.006, btop - 0.028)
    move_rec((bx, by, press_z), q, 0.005, 60, "press")
    log("press reached", ee_position())
    pressed = True
    move_rec((bx, by, btop + 0.10), q, 0.02, 200, "release button")

REPORT["pressed"] = pressed
REPORT["final_steps"] = STATE["steps"]
log("done: placed", placed, "pressed", pressed, "steps", STATE["steps"], "clock", round(clock(), 1))
result = REPORT

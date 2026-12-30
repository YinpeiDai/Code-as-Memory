import math

# PickXtimes (RoboMME-Plus): pick the named cube and place it on the target N times, then
# press the button.  Plus-variation handled here: the target may MOVE along a closed path
# and pause while the cube rests on it.  Strategy: per-step joint servo (IK + step) for
# exact timing, a fitted target-motion model (harmonic ellipse / static / linear fallback)
# for interception, release while tracking, verify that the target paused, and regrasp
# immediately for the next cycle.
# Every pose / dimension is derived from perception at runtime; constants below are only
# generic relative offsets, speeds, tolerances and step caps.

REPORT = {"log": [], "steps": 0}
STATE = {"steps": 0, "terminated": False}
STEP_LIMIT = 1480


def log(*parts):
    msg = " ".join(str(p) for p in parts)
    print(msg)
    if len(REPORT["log"]) < 600:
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
    for i, w in enumerate(toks):
        if w in COLOR_PROTOS:
            nxt = toks[i + 1] if i + 1 < len(toks) else ""
            if nxt not in ("target", "button"):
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


def r3(v):
    try:
        return [round(float(c), 4) for c in v]
    except Exception:
        return v


def dist2(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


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


def joints_of(st):
    for k in range(5):
        try:
            if k == 0:
                v = st.joint_positions["primary"]
            elif k == 1:
                v = st.joint_positions
            elif k == 2:
                v = st.joints["primary"]
            elif k == 3:
                v = st.arm_joint_positions["primary"]
            else:
                v = st.joint_positions[0]
            out = [float(x) for x in v]
            if len(out) >= 7:
                return out[:7]
        except Exception:
            pass
    return None


def gripper_reading():
    try:
        st = get_robot_state()
    except Exception:
        return None
    for k in range(5):
        try:
            if k == 0:
                v = st.gripper_positions["primary"]
            elif k == 1:
                v = st.gripper_positions
            elif k == 2:
                v = st.grippers["primary"]
            elif k == 3:
                v = st.grippers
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
    xx = 1.0 - 2.0 * (y * y + z * z)
    xy = 2.0 * (x * y + w * z)
    return math.atan2(xy, xx)


def wrap90(angle):
    q = math.pi / 2.0
    a = (angle + q / 2.0) % q
    return a - q / 2.0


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
        "pts": keep,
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


def find_button(cameras, prompts, table_z, exclude):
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
                if info["sx"] > 0.14 or info["sy"] > 0.14 or info["sx"] < 0.01 or info["sy"] < 0.01:
                    continue
                if height is not None and (height < 0.012 or height > 0.10):
                    continue
                if sat is not None and sat > 0.6:
                    continue
                clash = False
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
        for prompt in ("table", "table surface", "floor"):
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


# --------------------------------------------------------------------------- stepping
ACT = {"fmt": None, "mode": "joint_position", "q": None, "pos": None, "grip": 1.0,
       "ik_fail": 0, "trace": [], "ratios": [], "limited": 0}


def make_action(q, grip, fmt, mode):
    qq = [float(v) for v in q]
    g = float(grip)
    if fmt == 0:
        return RobotAction(arms={"primary": ArmCommand(mode, qq, gripper_position=g, embodiment=EMB)})
    if fmt == 1:
        return RobotAction(arms={"primary": ArmCommand(mode, qq, gripper_position=g)})
    if fmt == 2:
        return RobotAction(arms={"primary": ArmCommand(mode, qq, gripper_position=g)}, embodiment=EMB)
    return RobotAction({"primary": ArmCommand(mode, qq, g)})


def note_result(res):
    STATE["steps"] = STATE["steps"] + 1
    REPORT["steps"] = STATE["steps"]
    try:
        if bool(res.terminated) or bool(res.truncated):
            if not STATE["terminated"]:
                log("environment terminal flag after", STATE["steps"], "steps")
            STATE["terminated"] = True
    except Exception:
        pass


def raw_step(q, grip):
    if STATE["terminated"] or STATE["steps"] >= STEP_LIMIT:
        STATE["terminated"] = True
        return False
    try:
        act = make_action(q, grip, ACT["fmt"], ACT["mode"])
        res = step(act)
    except Exception as e:
        log("step exception", str(e)[:200])
        return False
    note_result(res)
    ok = True
    try:
        ok = bool(res.ok)
    except Exception:
        ok = True
    return ok


def discover_step_format():
    st = get_robot_state()
    q = joints_of(st)
    modes = ["joint_position", "absolute_joint_position", "joint_positions", "joint"]
    for mode in modes:
        for fmt in range(4):
            try:
                act = make_action(q, 1.0, fmt, mode)
                res = step(act)
            except Exception as e:
                log("step fmt", fmt, mode, "exception", str(e)[:160])
                continue
            note_result(res)
            ok = True
            err = ""
            try:
                ok = bool(res.ok)
            except Exception:
                ok = True
            try:
                err = str(res.error)[:160]
            except Exception:
                err = ""
            log("step fmt", fmt, mode, "ok", ok, err)
            if ok:
                ACT["fmt"] = fmt
                ACT["mode"] = mode
                return True
    return False


def ik_joints(res):
    for k in range(5):
        try:
            if k == 0:
                v = res.joint_positions
            elif k == 1:
                v = res.joint_positions["primary"]
            elif k == 2:
                v = res.solution
            elif k == 3:
                v = res.joints
            else:
                v = res.q
            out = [float(x) for x in v]
            if len(out) >= 7:
                return out[:7]
        except Exception:
            pass
    return None


def ik_solve(pos, quat, seed):
    target = Pose((float(pos[0]), float(pos[1]), float(pos[2])), tuple(quat), BASE)
    try:
        if seed is not None:
            res = solve_ik(target, seed_joints=list(seed))
        else:
            res = solve_ik(target)
    except Exception as e:
        log("ik exception", str(e)[:160])
        return None
    try:
        if not bool(res.ok):
            return None
    except Exception:
        pass
    return ik_joints(res)


def jump_of(q, ref):
    if q is None or ref is None:
        return 99.0
    return max(abs(q[i] - ref[i]) for i in range(7))


def servo_pose(pos, quat, grip):
    # Seed from the nominal posture so the redundant (null-space) joints do not drift into
    # folded configurations; fall back to the previous solution for continuity; never let
    # one step command a large joint jump (rate-limit towards the solution instead).
    prev = ACT["q"]
    q = ik_solve(pos, quat, NOMINAL_Q)
    jump = jump_of(q, prev)
    if jump > 0.2 and prev is not None:
        q2 = ik_solve(pos, quat, prev)
        jump2 = jump_of(q2, prev)
        if jump2 < jump:
            q = q2
            jump = jump2
    limited = False
    if q is not None and prev is not None and jump > 0.2:
        cap = 0.12
        q = [prev[i] + max(-cap, min(cap, q[i] - prev[i])) for i in range(7)]
        limited = True
        ACT["limited"] = ACT["limited"] + 1
        if ACT["limited"] < 40:
            log("ik jump", round(jump, 3), "at", r3(pos), "rate-limited")
    if q is None:
        ACT["ik_fail"] = ACT["ik_fail"] + 1
        q = prev
    else:
        ACT["q"] = q
        ACT["pos"] = (float(pos[0]), float(pos[1]), float(pos[2]))
    ACT["grip"] = grip
    e0 = ee_position()
    ok = raw_step(q, grip)
    if e0 is not None and not limited:
        e1 = ee_position()
        den = sum((pos[i] - e0[i]) ** 2 for i in range(3))
        if e1 is not None and den > 1.6e-5:
            num = sum((e1[i] - e0[i]) * (pos[i] - e0[i]) for i in range(3))
            ACT["ratios"].append(num / den)
            if len(ACT["ratios"]) > 200:
                ACT["ratios"] = ACT["ratios"][-200:]
    return ok


def lag_steps():
    # first-order tracking: each step closes a fraction a of the joint error, so a
    # steadily moving command is followed (1 - a) / a steps late.
    r = ACT["ratios"]
    if len(r) < 10:
        return 1.5
    a = quantile(r, 0.5)
    if a is None or a < 0.15:
        return 3.0
    return max(0.5, min(3.0, (1.0 - a) / a))


def hold(n, grip):
    for i in range(n):
        if STATE["terminated"]:
            return
        raw_step(ACT["q"], grip)
        ACT["grip"] = grip


def gripper_settle(grip, n_min, n_max):
    last = None
    for i in range(n_max):
        if STATE["terminated"]:
            return
        raw_step(ACT["q"], grip)
        g = gripper_reading()
        if i + 1 >= n_min and last is not None and g is not None and abs(g - last) < 0.002:
            break
        last = g
    ACT["grip"] = grip


def move_lin(goal, quat, grip, vxy, vz, max_steps, observe_every=0, settle_tol=0.01, settle_max=6):
    cur = ACT["pos"]
    if cur is None:
        cur = ee_position()
    cx, cy, cz = cur
    dxy0 = math.sqrt((goal[0] - cx) ** 2 + (goal[1] - cy) ** 2)
    dz0 = abs(goal[2] - cz)
    need = int(max(dxy0 / max(vxy, 1e-3), dz0 / max(vz, 1e-3)) * 1.3) + 12
    for i in range(max(max_steps, need)):
        if STATE["terminated"]:
            return False
        dx = goal[0] - cx
        dy = goal[1] - cy
        dz = goal[2] - cz
        dxy = math.sqrt(dx * dx + dy * dy)
        if dxy < 1e-4 and abs(dz) < 1e-4:
            break
        ramp = min(1.0, 0.3 + 0.25 * i)
        sxy = min(vxy * ramp, max(0.003, 0.6 * dxy))
        sz = min(vz * ramp, max(0.003, 0.6 * abs(dz)))
        s = 1.0
        if dxy > 1e-9:
            s = min(s, sxy / dxy)
        if abs(dz) > 1e-9:
            s = min(s, sz / abs(dz))
        cx = cx + dx * s
        cy = cy + dy * s
        cz = cz + dz * s
        servo_pose((cx, cy, cz), quat, grip)
        if observe_every > 0 and i % observe_every == 0:
            observe_target_record()
    for k in range(settle_max):
        here = ee_position()
        if here is None:
            break
        if math.sqrt((here[0] - goal[0]) ** 2 + (here[1] - goal[1]) ** 2 + (here[2] - goal[2]) ** 2) < settle_tol:
            break
        servo_pose(goal, quat, grip)
    return True


# --------------------------------------------------------------------------- target model
TGT = {"prompt": None, "dref": None, "obs": [], "seg": 0, "offset": {}, "moving": True,
       "tau_base": 0.0, "step_base": 0, "model": None, "n_obs_calls": 0, "local": None, "n_local": 0}


def tau_at(step_index):
    if TGT["moving"]:
        return TGT["tau_base"] + (step_index - TGT["step_base"])
    return TGT["tau_base"]


def set_moving(flag):
    now = STATE["steps"]
    TGT["tau_base"] = tau_at(now)
    TGT["step_base"] = now
    if flag and not TGT["moving"]:
        TGT["seg"] = TGT["seg"] + 1
    TGT["moving"] = flag


def set_paused_at(step_index):
    TGT["tau_base"] = tau_at(step_index)
    TGT["step_base"] = STATE["steps"]
    TGT["moving"] = False


def target_from_candidate(c, cam):
    pts, cols = cloud_points(c, cam)
    if pts is None:
        return None
    low = [p for p in pts if p[2] < TABLE_Z + 0.022]
    if len(low) < 10:
        return None
    mx = quantile([p[0] for p in low], 0.5)
    my = quantile([p[1] for p in low], 0.5)
    low = [p for p in low if abs(p[0] - mx) < 0.1 and abs(p[1] - my) < 0.1]
    if len(low) < 10:
        return None
    xs = [p[0] for p in low]
    ys = [p[1] for p in low]
    x0 = quantile(xs, 0.03)
    x1 = quantile(xs, 0.97)
    y0 = quantile(ys, 0.03)
    y1 = quantile(ys, 0.97)
    sx = x1 - x0
    sy = y1 - y0
    if sx > 0.16 or sy > 0.16:
        return None
    if sx < 0.012 and sy < 0.012:
        return None
    stride = max(1, len(low) // 300)
    pts2 = [(low[k][0], low[k][1]) for k in range(0, len(low), stride)]
    return {"x": 0.5 * (x0 + x1), "y": 0.5 * (y0 + y1), "sx": sx, "sy": sy, "n": len(low),
            "score": cand_score(c), "pts2": pts2}


def observe_target():
    TGT["n_obs_calls"] = TGT["n_obs_calls"] + 1
    prompts = [TGT["prompt"]] if TGT["prompt"] is not None else ["purple target", "target", "bullseye target", "round target"]
    pred = predict_xy(STATE["steps"])
    for prompt in prompts:
        cands = candidates("front", prompt, 4)
        best = None
        for c in cands:
            info = target_from_candidate(c, "front")
            if info is None:
                continue
            key = info["score"]
            if pred is not None:
                key = key - 4.0 * dist2((info["x"], info["y"]), pred)
            if best is None or key > best[0]:
                best = (key, info)
        if best is not None:
            if TGT["prompt"] is None:
                TGT["prompt"] = prompt
                log("target prompt", prompt)
            return best[1]
    return None


def observe_target_record():
    if STATE["terminated"]:
        return None
    info = observe_target()
    if info is None:
        return None
    if TGT["dref"] is None:
        TGT["dref"] = 0.5 * (info["sx"] + info["sy"])
    clean = min(info["sx"], info["sy"]) >= 0.8 * TGT["dref"]
    info["clean"] = clean
    info["step"] = STATE["steps"]
    if clean:
        TGT["obs"].append([tau_at(STATE["steps"]), info["x"], info["y"], TGT["seg"], STATE["steps"]])
        refit()
    return info


def solve3(m, v):
    a, b, c = m[0]
    d, e, f = m[1]
    g, h, i = m[2]
    det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    if abs(det) < 1e-12:
        return None
    inv = [
        [(e * i - f * h) / det, (c * h - b * i) / det, (b * f - c * e) / det],
        [(f * g - d * i) / det, (a * i - c * g) / det, (c * d - a * f) / det],
        [(d * h - e * g) / det, (b * g - a * h) / det, (a * e - b * d) / det],
    ]
    return [inv[r][0] * v[0] + inv[r][1] * v[1] + inv[r][2] * v[2] for r in range(3)]


def eff_tau(o):
    return o[0] + TGT["offset"].get(o[3], 0.0)


def fit_harmonic(obs, omega):
    m = [[0.0] * 3 for k in range(3)]
    vx = [0.0, 0.0, 0.0]
    vy = [0.0, 0.0, 0.0]
    for o in obs:
        t = eff_tau(o)
        f = (1.0, math.cos(omega * t), math.sin(omega * t))
        for r in range(3):
            for c in range(3):
                m[r][c] = m[r][c] + f[r] * f[c]
            vx[r] = vx[r] + f[r] * o[1]
            vy[r] = vy[r] + f[r] * o[2]
    px = solve3(m, vx)
    py = solve3(m, vy)
    if px is None or py is None:
        return None
    err = 0.0
    for o in obs:
        t = eff_tau(o)
        cs = math.cos(omega * t)
        sn = math.sin(omega * t)
        ex = px[0] + px[1] * cs + px[2] * sn - o[1]
        ey = py[0] + py[1] * cs + py[2] * sn - o[2]
        err = err + ex * ex + ey * ey
    rms = math.sqrt(err / len(obs))
    amp = math.sqrt(px[1] ** 2 + px[2] ** 2 + py[1] ** 2 + py[2] ** 2)
    return {"kind": "harm", "omega": omega, "px": px, "py": py, "rms": rms, "amp": amp}


def fit_static(obs):
    mx = sum(o[1] for o in obs) / len(obs)
    my = sum(o[2] for o in obs) / len(obs)
    err = sum((o[1] - mx) ** 2 + (o[2] - my) ** 2 for o in obs)
    return {"kind": "static", "x": mx, "y": my, "rms": math.sqrt(err / len(obs))}


def best_fit(obs):
    st = fit_static(obs)
    if len(obs) < 5 or st["rms"] < 0.006:
        return st
    taus = [eff_tau(o) for o in obs]
    span = max(taus) - min(taus)
    if span < 8:
        return st
    best = None
    period = 30.0
    while period < 800.0:
        f = fit_harmonic(obs, 2.0 * math.pi / period)
        if f is not None and f["amp"] < 0.6 and (best is None or f["rms"] < best["rms"]):
            best = f
        period = period * 1.04
    if best is None:
        return st
    center = 2.0 * math.pi / best["omega"]
    p = center * 0.95
    while p < center * 1.05:
        f = fit_harmonic(obs, 2.0 * math.pi / p)
        if f is not None and f["amp"] < 0.6 and f["rms"] < best["rms"]:
            best = f
        p = p * 1.004
    if st["rms"] < 1.5 * best["rms"]:
        return st
    return best


def eval_model(model, tau):
    if model["kind"] == "static":
        return (model["x"], model["y"])
    w = model["omega"]
    cs = math.cos(w * tau)
    sn = math.sin(w * tau)
    px = model["px"]
    py = model["py"]
    return (px[0] + px[1] * cs + px[2] * sn, py[0] + py[1] * cs + py[2] * sn)


def refit():
    obs = TGT["obs"]
    if len(obs) == 0:
        TGT["model"] = None
        return
    seg = TGT["seg"]
    cur = [o for o in obs if o[3] == seg]
    old = [o for o in obs if o[3] != seg]
    if len(old) >= 5 and len(cur) >= 1:
        base = best_fit(old)
        if base["kind"] == "harm":
            best = None
            for k in range(-60, 61):
                off = float(k)
                err = 0.0
                for o in cur:
                    p = eval_model(base, o[0] + off)
                    err = err + (p[0] - o[1]) ** 2 + (p[1] - o[2]) ** 2
                if best is None or err < best[0]:
                    best = (err, off)
            TGT["offset"][seg] = best[1]
    TGT["model"] = best_fit(obs)
    fit_local()


def fit_local():
    # Fallback for motion the global (static / harmonic) model does not explain: a linear
    # fit over the most recent clean observations of the current motion segment, used only
    # while the global model's recent residual is clearly worse.
    TGT["local"] = None
    model = TGT["model"]
    if model is None or not TGT["moving"]:
        return
    now = STATE["steps"]
    rec = [o for o in TGT["obs"] if o[3] == TGT["seg"] and o[4] >= now - 16]
    if len(rec) < 4:
        return
    t0 = rec[0][4]
    ts = [float(o[4] - t0) for o in rec]
    span = ts[-1] - ts[0]
    if span < 5:
        return
    g_res = 0.0
    for o in rec:
        p = eval_model(model, eff_tau(o))
        g_res = g_res + dist2(p, (o[1], o[2]))
    g_res = g_res / len(rec)
    if g_res < 0.010:
        return
    n = float(len(rec))
    mt = sum(ts) / n
    mx = sum(o[1] for o in rec) / n
    my = sum(o[2] for o in rec) / n
    stt = sum((t - mt) ** 2 for t in ts)
    if stt < 1e-9:
        return
    bx = sum((ts[k] - mt) * (rec[k][1] - mx) for k in range(len(rec))) / stt
    by = sum((ts[k] - mt) * (rec[k][2] - my) for k in range(len(rec))) / stt
    l_res = 0.0
    for k in range(len(rec)):
        px = mx + bx * (ts[k] - mt)
        py = my + by * (ts[k] - mt)
        l_res = l_res + dist2((px, py), (rec[k][1], rec[k][2]))
    l_res = l_res / len(rec)
    if l_res < 0.6 * g_res:
        TGT["local"] = {"t0": t0 + mt, "x": mx, "y": my, "bx": bx, "by": by}
        if TGT["n_local"] < 20:
            log("local linear predictor in use: global res", round(g_res, 4), "local res", round(l_res, 4))
        TGT["n_local"] = TGT["n_local"] + 1


def predict_xy(step_index):
    model = TGT["model"]
    obs = TGT["obs"]
    if model is None:
        if len(obs) == 0:
            return None
        return (obs[-1][1], obs[-1][2])
    loc = TGT.get("local")
    if loc is not None and TGT["moving"]:
        dt = min(25.0, max(-25.0, step_index - loc["t0"]))
        return (loc["x"] + loc["bx"] * dt, loc["y"] + loc["by"] * dt)
    tau = tau_at(step_index) + TGT["offset"].get(TGT["seg"], 0.0)
    return eval_model(model, tau)


def model_str():
    m = TGT["model"]
    if m is None:
        return "none"
    if m["kind"] == "static":
        return "static (%.3f, %.3f) rms %.4f" % (m["x"], m["y"], m["rms"])
    return "harm period %.1f rms %.4f c (%.3f, %.3f) ax (%.3f %.3f) ay (%.3f %.3f) n %d" % (
        2 * math.pi / m["omega"], m["rms"], m["px"][0], m["py"][0], m["px"][1], m["px"][2],
        m["py"][1], m["py"][2], len(TGT["obs"]))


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
    log("task metadata:", str(cam_robomme.get_task_metadata())[:800])
except Exception as e:
    log("task metadata unavailable", str(e)[:100])
try:
    log("controller metadata:", str(cam_robomme.get_controller_metadata())[:1500])
except Exception as e:
    log("controller metadata unavailable", str(e)[:100])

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
EMB = None
try:
    EMB = state0.embodiment
except Exception:
    EMB = None
log("state0:", str(state0)[:700])
home_pose = ee_pose()
HOME_Q = qnorm(tuple(float(v) for v in home_pose.quaternion_wxyz))
HOME_P = ee_position()
HOME_YAW = yaw_of_quat(HOME_Q)
log("base frame", BASE, "embodiment", EMB, "home", r3(HOME_P), "home quat", r3(HOME_Q))
ACT["q"] = joints_of(state0)
NOMINAL_Q = ACT["q"]
ACT["pos"] = HOME_P
log("home joints", r3(ACT["q"]) if ACT["q"] is not None else None)

SERVO_OK = False
if ACT["q"] is not None:
    SERVO_OK = discover_step_format()
log("servo available", SERVO_OK, "fmt", ACT["fmt"], "mode", ACT["mode"])
OPEN_READING = gripper_reading()
log("open gripper reading", OPEN_READING)

# ----------------------------------------------------------------- scene perception
TABLE_Z = estimate_table_z(["front"])
if TABLE_Z is None:
    TABLE_Z = 0.0
    log("WARNING: table not segmented; base-frame zero")
first_t = observe_target_record()
if first_t is not None:
    log("target first", round(first_t["x"], 4), round(first_t["y"], 4), "size", round(first_t["sx"], 3), round(first_t["sy"], 3), "n", first_t["n"])
else:
    log("ERROR: target not observed at start")

cube = find_cube(["front", "wrist"], COLOR, TABLE_Z, 0.12)
if cube is None and COLOR is not None:
    cube = find_cube(["front", "wrist"], None, TABLE_Z, 0.12)
CUBE_H = 0.04
if cube is not None:
    h = cube["ztop"] - TABLE_Z
    if h > 0.015 and h < 0.10:
        CUBE_H = h
    log("cube", cube["cam"], cube["prompt"], "at", round(cube["cx"], 4), round(cube["cy"], 4), "ztop", round(cube["ztop"], 4), "h", round(CUBE_H, 4), "seen", cube["color_seen"])
else:
    log("ERROR: cube not found")

EXCLUDE = []
if first_t is not None:
    EXCLUDE.append((first_t["x"], first_t["y"], 0.05))
if cube is not None:
    EXCLUDE.append((cube["cx"], cube["cy"], 0.03))
button = find_button(["front"], ("button", "white button", "push button", "round button"), TABLE_Z, EXCLUDE)
BUTTON_TOP = TABLE_Z + 0.05
if button is not None:
    BUTTON_TOP = button["ztop"]
    log("button at", round(button["cx"], 4), round(button["cy"], 4), "ztop", round(button["ztop"], 4), "size", round(button["sx"], 3), round(button["sy"], 3))
else:
    log("WARNING: button not found at start")

CUBE_YAW = 0.0
if cube is not None:
    y0 = min_area_yaw(cube["top"])
    if y0 is not None:
        CUBE_YAW = y0


def grasp_quat(yaw):
    rel = wrap90(yaw - HOME_YAW)
    qz = (math.cos(rel / 2.0), 0.0, 0.0, math.sin(rel / 2.0))
    return qnorm(qmul(qz, HOME_Q))


Q = grasp_quat(CUBE_YAW)
GRASP_DZ = CUBE_H / 2.0
GRASP_Z = TABLE_Z + max(0.012, CUBE_H / 2.0)
OBST_TOP = max(TABLE_Z + CUBE_H, BUTTON_TOP)
# the benchmark registers a pick only once the cube is lifted well clear (~7 cm in the demos)
# and a place only once the gripper has retreated well above the released cube, so both the
# lift and the retreat go to LIFT_Z.
LIFT_Z = GRASP_Z + max(0.13, OBST_TOP - TABLE_Z + 0.04)
CHASE_Z = LIFT_Z
RELEASE_Z = GRASP_Z + 0.02
HIGH_Z = max(CHASE_Z + 0.03, TABLE_Z + 0.12)
log("cube yaw deg", round(math.degrees(CUBE_YAW), 1), "grasp z", round(GRASP_Z, 4), "lift/chase z", round(CHASE_Z, 4), "release z", round(RELEASE_Z, 4), "high z", round(HIGH_Z, 4))

VXY = 0.014
VZ = 0.014


def grip_frac():
    g = gripper_reading()
    if g is None or OPEN_READING is None or OPEN_READING <= 1e-6:
        return None
    return g / OPEN_READING


def pick_at(x, y, from_high):
    if from_high:
        move_lin((x, y, HIGH_Z), Q, 1.0, VXY, VZ, 90, observe_every=3)
    else:
        move_lin((x, y, ACT["pos"][2]), Q, 1.0, VXY, VZ, 20)
    move_lin((x, y, GRASP_Z), Q, 1.0, VXY, 0.01, 30, settle_tol=0.006)
    gripper_settle(0.0, 4, 12)
    frac = grip_frac()
    log("grasp closed at", r3((x, y, GRASP_Z)), "grip frac", None if frac is None else round(frac, 3), "step", STATE["steps"])
    if frac is not None and frac < 0.08:
        return False
    return True


def lift_to_chase():
    set_moving(True)
    pos = ACT["pos"]
    move_lin((pos[0], pos[1], CHASE_Z), Q, 0.0, VXY, VZ, 20, observe_every=2, settle_max=0)


def chase_and_release(max_iter):
    phase = "chase"
    locked = 0
    rel_k = 0
    cx, cy, cz = ACT["pos"]
    grip = 0.0
    lag_log = []
    LAG = lag_steps()
    log("chase start step", STATE["steps"], "lag steps", round(LAG, 2))
    for i in range(max_iter):
        if STATE["terminated"]:
            return None
        now = STATE["steps"]
        if phase != "release" and i % 2 == 0:
            observe_target_record()
        aim = None
        for k in range(1, 80):
            p = predict_xy(now + k + LAG)
            if p is None:
                break
            if dist2(p, (cx, cy)) <= 0.8 * VXY * k:
                aim = p
                break
        if aim is None:
            aim = predict_xy(now + 1 + LAG)
        if aim is None:
            hold(1, grip)
            continue
        lead = predict_xy(now + 1 + LAG)
        d = dist2(aim, (cx, cy))
        s = 1.0
        if d > VXY:
            s = VXY / d
        nx = cx + (aim[0] - cx) * s
        ny = cy + (aim[1] - cy) * s
        err_lead = dist2(lead, (nx, ny))
        if err_lead < 0.004:
            locked = locked + 1
        else:
            locked = 0
        if phase == "chase":
            nz = cz + max(-VZ, min(VZ, CHASE_Z - cz))
            if locked >= 3:
                phase = "descend"
                log("locked on target at step", now, "aim", r3(aim), "model", model_str())
        elif phase == "descend":
            if err_lead > 0.012:
                nz = cz
            else:
                nz = max(RELEASE_Z, cz - 0.01)
            if nz <= RELEASE_Z + 1e-4:
                phase = "settle"
                wait_k = 0
        else:
            nz = RELEASE_Z
        if phase == "settle":
            # the arm lags its command: open only once the measured height is there
            here0 = ee_position()
            wait_k = wait_k + 1
            if (here0 is not None and here0[2] < RELEASE_Z + 0.006) or wait_k > 6:
                phase = "release"
                rel_k = 0
        if phase == "release":
            if rel_k == 0:
                REL["step"] = now
                here1 = ee_position()
                REL["xy"] = (here1[0], here1[1]) if here1 is not None else (nx, ny)
                REL["z"] = here1[2] if here1 is not None else nz
            grip = 1.0
            rel_k = rel_k + 1
        cx, cy, cz = nx, ny, nz
        servo_pose((cx, cy, cz), Q, grip)
        here = ee_position()
        if here is not None and len(lag_log) < 400:
            lag_log.append((now, round(cx, 4), round(cy, 4), round(here[0], 4), round(here[1], 4)))
        if phase == "release" and rel_k >= 4:
            # keep the target clock running through the release; it pauses once the cube lands
            set_paused_at(REL["step"] + 2)
            REPORT["lag_samples"] = REPORT.get("lag_samples", []) + lag_log[-12:]
            log("released at step", REL["step"], "measured", r3(REL["xy"]), "z", round(REL["z"], 4), "pred target", r3(predict_xy(REL["step"] + 1)))
            return REL["xy"]
    log("chase timed out; model", model_str())
    return None


REL = {"step": None, "xy": None, "z": None}


def disc_consistency(pts, center, search_r):
    """Best fraction of visible target points lying inside a target-sized disc whose
    centre is within search_r of `center` (occlusion-robust: hidden parts do not matter)."""
    if pts is None or len(pts) == 0 or center is None or TGT["dref"] is None:
        return None
    rad = 0.5 * TGT["dref"] / 0.94 + 0.006
    best = 0.0
    n = int(search_r / 0.004)
    for i in range(-n, n + 1):
        for j in range(-n, n + 1):
            dx = i * 0.004
            dy = j * 0.004
            if dx * dx + dy * dy > search_r * search_r + 1e-9:
                continue
            c = (center[0] + dx, center[1] + dy)
            inside = 0
            for p in pts:
                if (p[0] - c[0]) ** 2 + (p[1] - c[1]) ** 2 <= rad * rad:
                    inside = inside + 1
            f = inside / float(len(pts))
            if f > best:
                best = f
    return best


def target_paused_check(release_xy):
    """Return True if the target seems to have stopped at the release point."""
    o = observe_target_record()
    if o is None:
        hold(2, 1.0)
        o = observe_target_record()
    if o is None:
        return None, None
    model = TGT["model"]
    d_rel = dist2((o["x"], o["y"]), release_xy)
    f_rel = disc_consistency(o.get("pts2"), release_xy, 0.012)
    if model is None or model["kind"] == "static":
        log("pause check (static model): d_release", round(d_rel, 4), "f_release", f_rel)
        if f_rel is not None:
            return f_rel >= 0.85 or d_rel < 0.02, o
        return d_rel < 0.045, o
    # where would it be if it had kept moving?
    TGT["moving"] = True
    moving_pred = predict_xy(STATE["steps"])
    TGT["moving"] = False
    d_mov = dist2((o["x"], o["y"]), moving_pred) if moving_pred is not None else 1.0
    f_mov = disc_consistency(o.get("pts2"), moving_pred, 0.012)
    log("pause check: obs", round(o["x"], 4), round(o["y"], 4), "d_release", round(d_rel, 4), "d_if_moving", round(d_mov, 4), "f_release", f_rel, "f_moving", f_mov)
    if f_rel is not None and f_mov is not None:
        if f_rel >= 0.9 and f_mov < 0.9:
            return True, o
        if f_mov >= 0.9 and f_rel < 0.9:
            return False, o
        if f_rel >= 0.9 and f_mov >= 0.9:
            return True, o
    return (d_rel < 0.045 and d_rel < d_mov), o


# ----------------------------------------------------------------- main loop
placed = 0
attempts = 0
holding = False
cur_xy = None
if cube is not None:
    cur_xy = (cube["cx"], cube["cy"])

if SERVO_OK and cube is not None:
    ok = pick_at(cur_xy[0], cur_xy[1], True)
    holding = ok
    log("first pick ok", ok, "model", model_str())
    max_attempts = COUNT + 5
    while placed < COUNT and attempts < max_attempts and not STATE["terminated"]:
        if STATE["steps"] > STEP_LIMIT - 160:
            log("step budget nearly spent; go to button")
            break
        attempts = attempts + 1
        if not holding:
            c2 = find_cube(["front", "wrist"], COLOR, TABLE_Z, 0.12)
            if c2 is None:
                log("cube lost")
                break
            cur_xy = (c2["cx"], c2["cy"])
            move_lin((ACT["pos"][0], ACT["pos"][1], LIFT_Z), Q, 1.0, VXY, VZ, 20, settle_max=0)
            holding = pick_at(cur_xy[0], cur_xy[1], True)
            if not holding:
                continue
        lift_to_chase()
        start = STATE["steps"]
        rel = chase_and_release(160)
        if rel is None:
            log("no release; abort cycles")
            break
        holding = False
        # retreat straight up so the benchmark registers the placement
        move_lin((ACT["pos"][0], ACT["pos"][1], LIFT_Z), Q, 1.0, VXY, VZ, 20, settle_max=0)
        paused, o = target_paused_check(rel)
        cube_now = find_cube(["front"], COLOR, TABLE_Z, 0.12, near=rel, near_radius=0.06)
        cxy = rel
        if cube_now is not None:
            cxy = (cube_now["cx"], cube_now["cy"])
        log("cycle", attempts, "release at", r3(rel), "cube seen", r3(cxy), "paused", paused, "steps", STATE["steps"], "cycle cost", STATE["steps"] - start)
        if paused is None:
            paused = True
        if paused:
            placed = placed + 1
            log("placed", placed, "of", COUNT)
            if placed >= COUNT:
                break
        else:
            # the target kept moving: restart its clock now so later observations stay consistent
            set_moving(True)
        if cube_now is None:
            c3 = find_cube(["front", "wrist"], COLOR, TABLE_Z, 0.12)
            if c3 is not None:
                cxy = (c3["cx"], c3["cy"])
                log("cube found elsewhere at", r3(cxy))
        # regrasp the cube where it now rests
        holding = pick_at(cxy[0], cxy[1], False)
        if not holding:
            log("regrasp failed")

REPORT["placed"] = placed
REPORT["attempts"] = attempts
log("cycles done: placed", placed, "steps", STATE["steps"], "model", model_str(), "ik fails", ACT["ik_fail"])

# ----------------------------------------------------------------- press the button
if not STATE["terminated"]:
    hold(3, 1.0)
    move_lin((ACT["pos"][0], ACT["pos"][1], CHASE_Z), Q, 1.0, VXY, VZ, 20, settle_max=0)
    if button is None:
        button = find_button(["front"], ("button", "white button", "push button", "round button"), TABLE_Z, [])
    if button is not None:
        bx = button["cx"]
        by = button["cy"]
        btop = button["ztop"]
        gripper_settle(0.0, 4, 10)
        move_lin((bx, by, max(CHASE_Z, btop + 0.05)), Q, 0.0, VXY, VZ, 80)
        move_lin((bx, by, btop + 0.015), Q, 0.0, VXY, 0.008, 30, settle_max=2)
        for press_try in range(2):
            z = btop + 0.015
            for i in range(25):
                if STATE["terminated"]:
                    break
                z = max(btop - 0.03, z - 0.004)
                servo_pose((bx, by, z), Q, 0.0)
            log("press reached", r3(ee_position()), "terminated", STATE["terminated"])
            if STATE["terminated"]:
                break
            move_lin((bx, by, btop + 0.05), Q, 0.0, VXY, VZ, 20, settle_max=0)
            b2 = find_button(["front"], ("button", "white button", "push button", "round button"), TABLE_Z, [])
            if b2 is not None and dist2((b2["cx"], b2["cy"]), (bx, by)) < 0.05:
                bx = b2["cx"]
                by = b2["cy"]
                btop = b2["ztop"]
            move_lin((bx, by, btop + 0.015), Q, 0.0, VXY, 0.008, 30, settle_max=2)
    else:
        log("ERROR: button not found")

REPORT["final_steps"] = STATE["steps"]
log("done: placed", placed, "steps", STATE["steps"], "terminated", STATE["terminated"])
result = REPORT

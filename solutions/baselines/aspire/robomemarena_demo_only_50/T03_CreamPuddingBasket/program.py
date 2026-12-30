# T03_CreamPuddingBasket -- v00_initial
# Goal (from get_task_context().language): pick cream into a basket, then chocolate into the SAME basket.
# Every object choice, grasp pose and placement pose is derived at runtime from perception.
# Developed from demonstrations only (zero simulator attempts): every API access is defensive.

import math

report = {"version": "v00_initial", "log": []}
budget = {"steps": 0}
STEP_SOFT_LIMIT = 1900


def log(*items):
    text = " ".join(str(item) for item in items)
    print(text)
    try:
        if len(report["log"]) < 400:
            report["log"].append(text)
    except Exception:
        pass


def quantile(values, fraction):
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 0:
        return None
    index = int((len(ordered) - 1) * fraction)
    return ordered[index]


def wrap_deg(angle):
    while angle > 180.0:
        angle -= 360.0
    while angle <= -180.0:
        angle += 360.0
    return angle


def wrap90(angle):
    # line orientation: map to (-90, 90]
    while angle > 90.0:
        angle -= 180.0
    while angle <= -90.0:
        angle += 180.0
    return angle


# ---------------------------------------------------------------- task / state
language = ""
try:
    language = str(get_task_context().language)
except Exception as error:
    log("task context failed", error)
report["task"] = language
log("TASK:", language)

lower_language = language.lower()
first_name = "cream"
second_name = "chocolate"
try:
    # derive the order from the instruction when both names are present
    if "chocolate" in lower_language and "cream" in lower_language:
        if lower_language.find("chocolate") < lower_language.find("cream"):
            first_name = "chocolate"
            second_name = "cream"
except Exception:
    pass

try:
    meta = cam_robomemarena.get_controller_metadata()
    log("controller metadata:", meta)
except Exception as error:
    log("controller metadata failed", error)

state0 = get_robot_state()
base_frame = state0.base_frame
home_joints = None
try:
    home_joints = list(state0.joint_positions["primary"])
except Exception as error:
    log("joint read failed", error)


def eef_pose():
    try:
        return get_robot_state().end_effector_poses["primary"]
    except Exception:
        return None


start_pose = eef_pose()
start_pos = (0.0, 0.0, 0.0)
start_yaw = 0.0
try:
    start_pos = tuple(float(v) for v in start_pose.position)
    qw, qx, qy, qz = (float(v) for v in start_pose.quaternion_wxyz)
    r00 = 1.0 - 2.0 * (qy * qy + qz * qz)
    r10 = 2.0 * (qx * qy + qw * qz)
    start_yaw = math.degrees(math.atan2(r10, r00))
except Exception as error:
    log("start pose read failed", error)
log("start eef", start_pos, "yaw", start_yaw, "frame", base_frame)
report["start_eef"] = start_pos
report["start_yaw"] = start_yaw


def gripper_reading():
    state = get_robot_state()
    raw = None
    try:
        raw = state.gripper_positions["primary"]
    except Exception:
        raw = None
    if raw is None:
        try:
            raw = state.grippers["primary"]
        except Exception:
            raw = None
    if raw is None:
        return None
    try:
        return abs(float(raw))
    except Exception:
        pass
    try:
        return float(sum(abs(float(v)) for v in raw))
    except Exception:
        pass
    try:
        return abs(float(raw.position))
    except Exception:
        return None


def down_quat(yaw_deg):
    # R = Rz(yaw) * Rx(180)  ->  wxyz = (0, cos(yaw/2), sin(yaw/2), 0)
    half = math.radians(yaw_deg) / 2.0
    return (0.0, math.cos(half), math.sin(half), 0.0)


def position_error(target):
    pose = eef_pose()
    if pose is None:
        return None
    try:
        p = pose.position
        return math.sqrt(sum((float(p[i]) - float(target[i])) ** 2 for i in range(3)))
    except Exception:
        return None


def goto(target, yaw_deg, label, max_steps=300, tol=0.01, attempts=2, accept=0.02):
    pose = Pose(
        (float(target[0]), float(target[1]), float(target[2])),
        down_quat(yaw_deg),
        base_frame,
    )
    reached = False
    steps_budget = max_steps
    for attempt in range(attempts):
        ok = False
        steps = -1
        status = ""
        try:
            outcome = move_to_pose(pose, tolerance=tol, max_steps=steps_budget)
            ok = bool(outcome.ok)
            try:
                steps = int(outcome.steps_executed)
                budget["steps"] += max(steps, 0)
            except Exception:
                steps = -1
            try:
                status = str(outcome.status)
            except Exception:
                status = ""
            if not ok:
                try:
                    status = status + " " + str(outcome.error)
                except Exception:
                    pass
        except Exception as error:
            status = "exception " + str(error)
        err = position_error(target)
        log("goto", label, "attempt", attempt, "total", budget["steps"], "ok", ok, "steps", steps, "err", err, status[:200])
        if ok or (err is not None and err < accept):
            reached = True
            break
        if steps == 0:
            steps_budget = steps_budget * 2
    return reached


def hold_close():
    try:
        out = close_gripper()
        log("close_gripper ok", out.ok, "steps", out.steps_executed)
        budget["steps"] += max(int(out.steps_executed), 0)
    except Exception as error:
        log("close_gripper failed", error)


def hold_open():
    try:
        out = open_gripper()
        log("open_gripper ok", out.ok, "steps", out.steps_executed)
        budget["steps"] += max(int(out.steps_executed), 0)
    except Exception as error:
        log("open_gripper failed", error)


# ---------------------------------------------------------------- perception helpers
def cloud_points(mask, camera):
    try:
        cloud = mask_to_point_cloud(mask, camera, target_frame=base_frame)
    except Exception as error:
        log("mask_to_point_cloud failed", camera, error)
        return None, None
    points = None
    colors = None
    try:
        points = [(float(p[0]), float(p[1]), float(p[2])) for p in cloud.points]
    except Exception as error:
        log("cloud points read failed", error)
        return None, None
    try:
        raw_colors = cloud.colors
        if raw_colors is not None:
            colors = [(float(c[0]), float(c[1]), float(c[2])) for c in raw_colors]
            if len(colors) != len(points):
                colors = None
    except Exception:
        colors = None
    return points, colors


def describe(points, colors):
    """Robust summary of an object point cloud (base frame)."""
    if points is None or len(points) < 12:
        return None
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    zs = [p[2] for p in points]
    top = quantile(zs, 0.92)
    info = {
        "n": len(points),
        "x_lo": quantile(xs, 0.05), "x_hi": quantile(xs, 0.95),
        "y_lo": quantile(ys, 0.05), "y_hi": quantile(ys, 0.95),
        "z_lo": quantile(zs, 0.05), "z_med": quantile(zs, 0.5), "top": top,
    }
    # top-face points for center and orientation
    band = [p for p in points if p[2] >= top - 0.008]
    if len(band) < 8:
        band = points
    bx = [p[0] for p in band]
    by = [p[1] for p in band]
    cx = 0.5 * (quantile(bx, 0.05) + quantile(bx, 0.95))
    cy = 0.5 * (quantile(by, 0.05) + quantile(by, 0.95))
    info["cx"] = cx
    info["cy"] = cy
    mx = sum(bx) / len(bx)
    my = sum(by) / len(by)
    sxx = sum((v - mx) ** 2 for v in bx) / len(bx)
    syy = sum((v - my) ** 2 for v in by) / len(by)
    sxy = sum((bx[i] - mx) * (by[i] - my) for i in range(len(bx))) / len(bx)
    theta = 0.5 * math.degrees(math.atan2(2.0 * sxy, sxx - syy))
    tr = sxx + syy
    det = sxx * syy - sxy * sxy
    disc = math.sqrt(max(tr * tr / 4.0 - det, 0.0))
    l1 = tr / 2.0 + disc
    l2 = max(tr / 2.0 - disc, 1e-12)
    info["theta"] = theta
    info["elong"] = math.sqrt(max(l1, 0.0) / l2)
    info["span"] = max(info["x_hi"] - info["x_lo"], info["y_hi"] - info["y_lo"])
    info["blueness"] = None
    if colors is not None and len(colors) == len(points):
        r = sum(c[0] for c in colors) / len(colors)
        g = sum(c[1] for c in colors) / len(colors)
        b = sum(c[2] for c in colors) / len(colors)
        info["rgb"] = (round(r, 3), round(g, 3), round(b, 3))
        info["blueness"] = (b - r) / (r + g + b + 1e-6)
    return info


def short(info):
    if info is None:
        return None
    keys = ("n", "cx", "cy", "top", "z_lo", "span", "theta", "elong", "blueness")
    out = {}
    for key in keys:
        value = info.get(key)
        try:
            out[key] = round(float(value), 4)
        except Exception:
            out[key] = value
    return out


def candidates(camera, prompts, max_per_prompt=5):
    found_all = []
    for prompt in prompts:
        try:
            seg = segment_text(camera, prompt)
        except Exception as error:
            log("segment_text failed", camera, prompt, error)
            continue
        ok = False
        try:
            ok = bool(seg.ok)
        except Exception:
            ok = False
        if not ok:
            log("segment_text not ok", camera, prompt)
            continue
        items = []
        try:
            items = list(seg.segmentations)
        except Exception:
            items = []
        scores = None
        try:
            scores = list(seg.scores)
        except Exception:
            scores = None
        for index, item in enumerate(items[:max_per_prompt]):
            score = None
            try:
                score = float(item.score)
            except Exception:
                try:
                    score = float(scores[index])
                except Exception:
                    score = 0.5
            points, colors = cloud_points(item, camera)
            info = describe(points, colors)
            log("cand", camera, prompt, index, "score", round(score, 3), short(info))
            if info is not None:
                info["score"] = score
                info["prompt"] = prompt
                info["camera"] = camera
                found_all.append(info)
    return found_all


def localize_fallback(camera, prompts):
    out = []
    for prompt in prompts:
        try:
            found = localize_object(prompt, camera_name=camera, target_frame=base_frame)
            if not found.ok:
                continue
            points = [(float(p[0]), float(p[1]), float(p[2])) for p in found.point_cloud.points]
            info = describe(points, None)
            log("localize", camera, prompt, short(info))
            if info is not None:
                info["score"] = 0.3
                info["prompt"] = prompt
                info["camera"] = camera
                out.append(info)
        except Exception as error:
            log("localize_object failed", camera, prompt, error)
    return out


OBJECT_PROMPTS = {
    "cream": ("blue cream box", "cream", "small blue box", "blue package"),
    "chocolate": ("chocolate bar", "chocolate", "brown candy bar", "small dark brown box"),
}
# expected colour sign: cream package is blue, chocolate is brown/red
OBJECT_BLUE_SIGN = {"cream": 1.0, "chocolate": -1.0}


scene = {"table_z": None, "basket": None, "objects": {}}


def object_score(info, name, near=None, avoid=None):
    if info["span"] > 0.16 or info["span"] < 0.012:
        return None
    table_z = scene["table_z"]
    if table_z is not None:
        if info["top"] > table_z + 0.09 or info["top"] < table_z + 0.002:
            return None
    basket = scene["basket"]
    if basket is not None:
        if math.hypot(info["cx"] - basket["cx"], info["cy"] - basket["cy"]) < basket["radius"]:
            return None
    if avoid is not None:
        if math.hypot(info["cx"] - avoid[0], info["cy"] - avoid[1]) < 0.035:
            return None
    score = info["score"]
    blue = info.get("blueness")
    sign = OBJECT_BLUE_SIGN.get(name, 0.0)
    if blue is not None and sign != 0.0:
        if blue * sign > 0.02:
            score += 0.3
        elif blue * sign < -0.02:
            score -= 0.6
    if near is not None:
        dist = math.hypot(info["cx"] - near[0], info["cy"] - near[1])
        if dist > 0.08:
            return None
        score -= 4.0 * dist
    return score


def pick_object(name, cameras, near=None, avoid=None):
    best = None
    best_score = None
    for camera in cameras:
        cands = candidates(camera, OBJECT_PROMPTS[name])
        for info in cands:
            s = object_score(info, name, near, avoid)
            if s is None:
                continue
            if best_score is None or s > best_score:
                best_score = s
                best = info
        if best is not None:
            break
    if best is None:
        for camera in cameras:
            for info in localize_fallback(camera, OBJECT_PROMPTS[name]):
                s = object_score(info, name, near, avoid)
                if s is None:
                    continue
                if best_score is None or s > best_score:
                    best_score = s
                    best = info
            if best is not None:
                break
    log("PICKED", name, "score", best_score, short(best))
    return best


def estimate_table(camera):
    for prompt in ("table", "wooden table top"):
        try:
            seg = segment_text(camera, prompt)
            if not seg.ok:
                continue
            item = list(seg.segmentations)[0]
            points, colors = cloud_points(item, camera)
            if points is None or len(points) < 50:
                continue
            stride = max(1, len(points) // 4000)
            zs = [points[i][2] for i in range(0, len(points), stride)]
            z = quantile(zs, 0.5)
            log("table", camera, prompt, "n", len(points), "z_med", z)
            return z
        except Exception as error:
            log("table estimate failed", camera, prompt, error)
    return None


def basket_from_points(points, label):
    if points is None or len(points) < 30:
        return None
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    zs = [p[2] for p in points]
    x_lo = quantile(xs, 0.03)
    x_hi = quantile(xs, 0.97)
    y_lo = quantile(ys, 0.03)
    y_hi = quantile(ys, 0.97)
    info = {
        "cx": 0.5 * (x_lo + x_hi), "cy": 0.5 * (y_lo + y_hi),
        "dx": x_hi - x_lo, "dy": y_hi - y_lo,
        "rim": quantile(zs, 0.95), "z_lo": quantile(zs, 0.05), "n": len(points), "label": label,
        "score": 0.5,
    }
    info["radius"] = max(0.05, 0.5 * min(info["dx"], info["dy"]))
    return info


def split_basket(points):
    """If a mask covers two adjacent baskets, split along its long axis and keep both halves."""
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    dx = quantile(xs, 0.97) - quantile(xs, 0.03)
    dy = quantile(ys, 0.97) - quantile(ys, 0.03)
    axis = 0 if dx >= dy else 1
    values = xs if axis == 0 else ys
    mid = 0.5 * (quantile(values, 0.03) + quantile(values, 0.97))
    first = [p for p in points if p[axis] < mid]
    second = [p for p in points if p[axis] >= mid]
    return [first, second]


def find_basket(cameras):
    options = []
    for camera in cameras:
        for prompt in ("basket", "wicker basket", "white basket", "storage basket"):
            try:
                seg = segment_text(camera, prompt)
                if not seg.ok:
                    log("basket seg not ok", camera, prompt)
                    continue
                items = list(seg.segmentations)[:5]
            except Exception as error:
                log("basket seg failed", camera, prompt, error)
                continue
            for index, item in enumerate(items):
                points, colors = cloud_points(item, camera)
                if points is None or len(points) < 30:
                    continue
                info = basket_from_points(points, prompt)
                if info is None:
                    continue
                item_score = 0.5
                try:
                    item_score = float(item.score)
                except Exception:
                    item_score = 0.5
                info["score"] = item_score
                table_z = scene["table_z"]
                if table_z is not None:
                    # a basket stands on the table: its lowest visible points are near the table top
                    # and its rim is a modest height above it (rejects chairs and background)
                    if info["z_lo"] < table_z - 0.03 or info["rim"] > table_z + 0.35:
                        log("basket cand rejected (height)", round(info["z_lo"], 3), round(info["rim"], 3))
                        continue
                log("basket cand", camera, prompt, index, "c", round(info["cx"], 3), round(info["cy"], 3),
                    "d", round(info["dx"], 3), round(info["dy"], 3), "rim", round(info["rim"], 3), "n", info["n"])
                if max(info["dx"], info["dy"]) > 0.26 and max(info["dx"], info["dy"]) > 1.5 * min(info["dx"], info["dy"]):
                    if max(info["dx"], info["dy"]) > 0.45 or min(info["dx"], info["dy"]) > 0.25:
                        continue
                    if table_z is not None and info["rim"] < table_z + 0.04:
                        continue
                    for part in split_basket(points):
                        sub = basket_from_points(part, prompt + "/split")
                        if sub is not None and 0.05 < max(sub["dx"], sub["dy"]) < 0.26:
                            sub["score"] = item_score
                            log("basket split", round(sub["cx"], 3), round(sub["cy"], 3), "d",
                                round(sub["dx"], 3), round(sub["dy"], 3), "rim", round(sub["rim"], 3))
                            options.append(sub)
                    continue
                if max(info["dx"], info["dy"]) < 0.05 or max(info["dx"], info["dy"]) > 0.30:
                    continue
                if table_z is not None and info["rim"] < table_z + 0.04:
                    continue
                options.append(info)
            if len(options) > 0:
                break
        if len(options) > 0:
            break
    if len(options) == 0:
        return None
    # the demonstrations always use the basket nearer the robot: choose the option closest to the base
    top_score = max(info["score"] for info in options)
    best = None
    best_dist = None
    for info in options:
        if info["score"] < 0.5 * top_score:
            continue
        dist = math.hypot(info["cx"], info["cy"])
        if best_dist is None or dist < best_dist:
            best_dist = dist
            best = info
    log("BASKET", "c", round(best["cx"], 3), round(best["cy"], 3), "rim", round(best["rim"], 3),
        "d", round(best["dx"], 3), round(best["dy"], 3))
    return best


# ---------------------------------------------------------------- scene survey (arm at home)
hold_open()
gripper_open_value = gripper_reading()
log("gripper open reading", gripper_open_value)

coarse = {}
try:
    coarse[first_name] = pick_object(first_name, ("wrist", "agentview"))
except Exception as error:
    log("first object detection failed", error)
    coarse[first_name] = None
try:
    avoid = None
    if coarse.get(first_name) is not None:
        avoid = (coarse[first_name]["cx"], coarse[first_name]["cy"])
    coarse[second_name] = pick_object(second_name, ("wrist", "agentview"), avoid=avoid)
except Exception as error:
    log("second object detection failed", error)
    coarse[second_name] = None

# table height, accepted only when consistent with the detected object tops
table_guess = None
try:
    table_guess = estimate_table("agentview")
    if table_guess is None:
        table_guess = estimate_table("wrist")
except Exception as error:
    log("table failed", error)
tops = [coarse[k]["top"] for k in coarse if coarse[k] is not None]
if table_guess is not None and len(tops) > 0:
    if table_guess > min(tops) - 0.004 or table_guess < min(tops) - 0.07:
        log("table estimate inconsistent, discarded", table_guess, tops)
        table_guess = None
if table_guess is None and len(tops) > 0:
    log("table unknown; grasp height falls back to object top")
scene["table_z"] = table_guess

try:
    scene["basket"] = find_basket(("agentview", "wrist"))
except Exception as error:
    log("basket failed", error)

report["table_z"] = scene["table_z"]
report["basket"] = None if scene["basket"] is None else {
    "cx": scene["basket"]["cx"], "cy": scene["basket"]["cy"], "rim": scene["basket"]["rim"]}
report["coarse"] = {k: short(coarse[k]) for k in coarse}

if scene["basket"] is None:
    # fallback: no basket found -> this is fatal for placement; try once more from wrist
    log("no basket found; program cannot place")


obs_z = start_pos[2]


def grasp_yaw(info):
    if info is None:
        return start_yaw
    if info.get("elong") is None or info["elong"] < 1.3:
        return start_yaw
    # fingers close along the end-effector y axis: put the end-effector x axis along the object's
    # long axis, choosing the equivalent (mod 180) closest to the start yaw to limit wrist rotation
    theta = info["theta"]
    best = theta
    for option in (theta - 180.0, theta, theta + 180.0):
        if abs(wrap_deg(option - start_yaw)) < abs(wrap_deg(best - start_yaw)):
            best = option
    return wrap_deg(best)


def grasp_height(info):
    top = info["top"]
    table_z = scene["table_z"]
    if table_z is not None:
        z = max(table_z + 0.005, top - 0.02)
        z = min(z, top - 0.005)
    else:
        z = top - 0.012
    return z


def transport_object(name, coarse_info, avoid=None):
    """Refine above the object, grasp, verify, carry to the remembered basket and drop."""
    basket = scene["basket"]
    target = coarse_info
    held = False
    for attempt in range(2):
        # --- refine from a hover pose directly above the current estimate
        here = eef_pose()
        far = True
        try:
            far = math.hypot(float(here.position[0]) - target["cx"], float(here.position[1]) - target["cy"]) > 0.08
        except Exception:
            far = True
        if target is not None and (far or attempt > 0) and budget["steps"] < STEP_SOFT_LIMIT:
            hover = (target["cx"], target["cy"], obs_z)
            goto(hover, start_yaw, name + " observe", max_steps=300)
            refined = pick_object(name, ("wrist",), near=(target["cx"], target["cy"]), avoid=avoid)
            if refined is not None:
                target = refined
        if target is None:
            target = pick_object(name, ("wrist", "agentview"), avoid=avoid)
        if target is None:
            log("object not found", name)
            return False
        yaw = grasp_yaw(target)
        gz = grasp_height(target)
        gx = target["cx"]
        gy = target["cy"]
        log("GRASP", name, "attempt", attempt, "xyz", round(gx, 4), round(gy, 4), round(gz, 4), "yaw", round(yaw, 1))
        report[name + "_grasp_" + str(attempt)] = (gx, gy, gz, yaw)
        hold_open()
        goto((gx, gy, gz + 0.10), yaw, name + " pregrasp", max_steps=300)
        goto((gx, gy, gz), yaw, name + " grasp", max_steps=200, tol=0.006, accept=0.012)
        hold_close()
        lift_z = gz + 0.12
        if basket is not None:
            lift_z = max(lift_z, basket["rim"] + 0.17)
        goto((gx, gy, lift_z), yaw, name + " lift2", max_steps=300)
        reading = gripper_reading()
        ratio = None
        if reading is not None and gripper_open_value is not None and gripper_open_value > 1e-6 and reading > 1e-9:
            ratio = reading / gripper_open_value
        log("grasp check", name, "reading", reading, "open", gripper_open_value, "ratio", ratio)
        report[name + "_grip_ratio_" + str(attempt)] = ratio
        if ratio is not None and ratio < 0.10:
            log("grasp appears empty; retrying", name)
            hold_open()
            target = None if attempt > 0 else target
            # re-observe around the original estimate
            continue
        held = True
        break
    if not held:
        # last resort: carry anyway (harmless if empty)
        log("proceeding without verified grasp", name)
    if basket is None:
        log("no basket; cannot place", name)
        return False
    cur = eef_pose()
    try:
        cx, cy = float(cur.position[0]), float(cur.position[1])
        cz = float(cur.position[2])
    except Exception:
        cx, cy, cz = basket["cx"], basket["cy"], basket["rim"] + 0.17
    transit_z = max(cz, basket["rim"] + 0.17)
    goto((basket["cx"], basket["cy"], transit_z), yaw, name + " above-basket", max_steps=300)
    goto((basket["cx"], basket["cy"], basket["rim"] + 0.085), yaw, name + " release-pose", max_steps=250)
    hold_open()
    goto((basket["cx"], basket["cy"], transit_z), yaw, name + " retreat", max_steps=250)
    return held


placed = {}
try:
    placed[first_name] = transport_object(first_name, coarse.get(first_name))
except Exception as error:
    log("first transport failed", error)
    placed[first_name] = False

try:
    avoid = None
    if coarse.get(first_name) is not None:
        avoid = (coarse[first_name]["cx"], coarse[first_name]["cy"])
    second_coarse = coarse.get(second_name)
    if second_coarse is None:
        second_coarse = pick_object(second_name, ("wrist", "agentview"))
    placed[second_name] = transport_object(second_name, second_coarse, avoid=None)
except Exception as error:
    log("second transport failed", error)
    placed[second_name] = False

# let the dropped object settle
try:
    go_home()
except Exception as error:
    log("final go_home failed", error)

report["placed"] = placed
report["steps_used"] = budget["steps"]
result = report

import math

# T01_CookiesTomatoBasket -- pick cookies into the basket, then tomato sauce into the same basket.
# Every pose, height and object choice below is derived at runtime from perception; constants are
# generic relative offsets, tolerances, quantiles and step caps only.

LOG = []
STATE = {"steps": 0, "terminal": False, "budget": 2400}
REPORT = {}


def log(*parts):
    text = " ".join(str(part) for part in parts)
    print(text)
    LOG.append(text)


def quantile(values, fraction):
    ordered = sorted(values)
    if not ordered:
        return None
    index = int((len(ordered) - 1) * fraction)
    return ordered[index]


def median(values):
    return quantile(values, 0.5)


# ---------------------------------------------------------------- orientation helpers
def quat_to_matrix(q):
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-9:
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    w, x, y, z = w / n, x / n, y / n, z / n
    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]


def top_down_quat(yaw):
    # R = Rz(yaw) @ Rx(180deg): approach axis points straight down, fingers close along
    # (sin yaw, -cos yaw, 0) in the base frame.
    return (0.0, math.cos(yaw / 2.0), math.sin(yaw / 2.0), 0.0)


def wrap_half_turn(angle):
    # wrap into (-pi/2, pi/2]: a parallel gripper is symmetric under 180 deg yaw
    while angle > math.pi / 2:
        angle -= math.pi
    while angle <= -math.pi / 2:
        angle += math.pi
    return angle


# ---------------------------------------------------------------- execution helpers
def exec_info(result):
    info = {"ok": False, "steps": 0, "status": "", "error": ""}
    try:
        info["ok"] = bool(result.ok)
    except Exception:
        pass
    try:
        info["steps"] = int(result.steps_executed)
    except Exception:
        pass
    try:
        info["status"] = str(result.status)
    except Exception:
        pass
    try:
        if result.error is not None:
            info["error"] = str(result.error)[:300]
    except Exception:
        pass
    for flag in ("terminated", "truncated", "done"):
        try:
            if flag == "terminated" and bool(result.terminated):
                STATE["terminal"] = True
            if flag == "truncated" and bool(result.truncated):
                STATE["terminal"] = True
            if flag == "done" and bool(result.done):
                STATE["terminal"] = True
        except Exception:
            pass
    STATE["steps"] += info["steps"]
    return info


def budget_left():
    return STATE["budget"] - STATE["steps"]


def eef_position():
    state = get_robot_state()
    position = state.end_effector_poses["primary"].position
    return (float(position[0]), float(position[1]), float(position[2]))


def goto(position, yaw, tolerance=0.015, max_steps=250, label="", free=False):
    if STATE["terminal"]:
        return {"ok": False, "steps": 0, "status": "terminal", "error": "terminal"}
    if budget_left() < 40:
        log("[goto]", label, "skipped: step budget exhausted", STATE["steps"])
        return {"ok": False, "steps": 0, "status": "budget", "error": "budget"}
    pose = Pose((float(position[0]), float(position[1]), float(position[2])), top_down_quat(yaw), BASE_FRAME)
    cap = min(max_steps, max(40, budget_left()))
    try:
        info = exec_info(move_to_pose(pose, tolerance=tolerance, max_steps=cap))
    except Exception as error:
        info = {"ok": False, "steps": 0, "status": "exception", "error": str(error)[:300]}
    if not info["ok"] and info["steps"] == 0 and not STATE["terminal"]:
        if "max_steps" in info["error"] and budget_left() > 2 * cap:
            try:
                info = exec_info(move_to_pose(pose, tolerance=tolerance, max_steps=2 * cap))
            except Exception as error:
                info = {"ok": False, "steps": 0, "status": "exception", "error": str(error)[:300]}
        elif free:
            try:
                strategy = MotionStrategy(pose_planner="curobo-integrated")
                info = exec_info(move_to_pose(pose, tolerance=tolerance, max_steps=cap, strategy=strategy))
                info["status"] = "curobo:" + info["status"]
            except Exception as error:
                info = {"ok": False, "steps": 0, "status": "exception", "error": str(error)[:300]}
    try:
        reached = eef_position()
        err = math.sqrt(sum((reached[i] - position[i]) ** 2 for i in range(3)))
    except Exception:
        reached = None
        err = -1.0
    log("[goto]", label, "target", [round(v, 3) for v in position], "ok", info["ok"], "steps", info["steps"],
        "total", STATE["steps"], "err", round(err, 4), info["status"], info["error"][:160])
    info["err"] = err
    return info


def path_to(position, yaw, segment=0.10, tolerance=0.015, max_steps=250, label="", free=False):
    """Cartesian-staged motion: split long moves so joint interpolation stays near the straight line."""
    try:
        start = eef_position()
    except Exception:
        start = position
    distance = math.sqrt(sum((position[i] - start[i]) ** 2 for i in range(3)))
    count = max(1, int(math.ceil(distance / segment)))
    info = None
    for index in range(1, count + 1):
        fraction = float(index) / count
        waypoint = tuple(start[i] + (position[i] - start[i]) * fraction for i in range(3))
        last = index == count
        info = goto(waypoint, yaw, tolerance=tolerance if last else max(tolerance, 0.02),
                    max_steps=max_steps if last else min(max_steps, 150),
                    label="%s[%d/%d]" % (label, index, count), free=free)
        if STATE["terminal"]:
            break
    return info


def do_gripper(close):
    if STATE["terminal"]:
        return {"ok": False, "steps": 0}
    try:
        info = exec_info(close_gripper() if close else open_gripper())
    except Exception as error:
        info = {"ok": False, "steps": 0, "status": "exception", "error": str(error)[:300]}
    log("[gripper]", "close" if close else "open", info, "total", STATE["steps"])
    return info


def gripper_reading():
    try:
        state = get_robot_state()
    except Exception:
        return None
    try:
        return state.gripper_positions["primary"]
    except Exception:
        pass
    try:
        return state.grippers["primary"]
    except Exception:
        return None


# ---------------------------------------------------------------- perception helpers
def cloud_points(mask, camera):
    try:
        cloud = mask_to_point_cloud(mask, camera, target_frame=BASE_FRAME)
    except Exception as error:
        try:
            cloud = mask_to_point_cloud(mask.mask, camera, target_frame=BASE_FRAME)
        except Exception:
            log("[cloud] failed", camera, str(error)[:120])
            return []
    points = []
    try:
        raw = cloud.points
    except Exception:
        return []
    for point in raw:
        x, y, z = float(point[0]), float(point[1]), float(point[2])
        if x != x or y != y or z != z:
            continue
        if abs(x) > 5.0 or abs(y) > 5.0 or abs(z) > 5.0:
            continue
        points.append((x, y, z))
    return points


def cloud_stats(points):
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    zs = [p[2] for p in points]
    top = quantile(zs, 0.9)
    surface = [p for p in points if p[2] >= top - 0.008]
    if len(surface) < 5:
        surface = points
    stats = {
        "n": len(points),
        "top": top,
        "zlow": quantile(zs, 0.03),
        "cx": median([p[0] for p in surface]),
        "cy": median([p[1] for p in surface]),
        "bx": 0.5 * (quantile(xs, 0.05) + quantile(xs, 0.95)),
        "by": 0.5 * (quantile(ys, 0.05) + quantile(ys, 0.95)),
        "ex": quantile(xs, 0.95) - quantile(xs, 0.05),
        "ey": quantile(ys, 0.95) - quantile(ys, 0.05),
        "rim": quantile(zs, 0.95),
        "surface": surface,
        "points": points,
    }
    return stats


def segmentations_of(found):
    try:
        return list(found.segmentations)
    except Exception:
        pass
    try:
        return list(found.masks)
    except Exception:
        return []


def score_of(found, segmentation, index):
    try:
        return float(segmentation.score)
    except Exception:
        pass
    try:
        return float(found.scores[index])
    except Exception:
        return 0.0


def candidates(camera, prompt, limit=5, min_points=15):
    out = []
    try:
        found = segment_text(camera, prompt)
    except Exception as error:
        log("[segment]", camera, prompt, "exception", str(error)[:120])
        return out
    try:
        if not found.ok:
            log("[segment]", camera, prompt, "not ok")
            return out
    except Exception:
        return out
    segs = segmentations_of(found)
    for index in range(min(limit, len(segs))):
        segmentation = segs[index]
        score = score_of(found, segmentation, index)
        points = cloud_points(segmentation, camera)
        if len(points) < min_points:
            continue
        stats = cloud_stats(points)
        stats["score"] = score
        stats["prompt"] = prompt
        stats["camera"] = camera
        stats["rank"] = index
        out.append(stats)
    log("[segment]", camera, prompt, "candidates",
        [(round(c["score"], 2), c["n"], round(c["cx"], 3), round(c["cy"], 3), round(c["top"], 3),
          round(c["ex"], 3), round(c["ey"], 3)) for c in out])
    return out


def describe(c):
    if c is None:
        return None
    return {"cam": c["camera"], "prompt": c["prompt"], "score": round(c["score"], 3), "n": c["n"],
            "cx": round(c["cx"], 4), "cy": round(c["cy"], 4), "top": round(c["top"], 4),
            "ex": round(c["ex"], 3), "ey": round(c["ey"], 3)}


def best_object(cameras, prompts, accept, min_score=0.15):
    weak = None
    for camera in cameras:
        for prompt in prompts:
            best = None
            for c in candidates(camera, prompt):
                if not accept(c):
                    continue
                if best is None or c["score"] > best["score"]:
                    best = c
            if best is not None and best["score"] >= min_score:
                return best
            if best is not None and (weak is None or best["score"] > weak["score"]):
                weak = best
    return weak


def split_two(points):
    """2-means in xy, used only when one mask covers several baskets."""
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    if (max(xs) - min(xs)) >= (max(ys) - min(ys)):
        a = [p for p in points if p[0] <= median(xs)]
        b = [p for p in points if p[0] > median(xs)]
    else:
        a = [p for p in points if p[1] <= median(ys)]
        b = [p for p in points if p[1] > median(ys)]
    for iteration in range(10):
        if not a or not b:
            break
        ca = (sum(p[0] for p in a) / len(a), sum(p[1] for p in a) / len(a))
        cb = (sum(p[0] for p in b) / len(b), sum(p[1] for p in b) / len(b))
        na = []
        nb = []
        for p in points:
            if math.hypot(p[0] - ca[0], p[1] - ca[1]) <= math.hypot(p[0] - cb[0], p[1] - cb[1]):
                na.append(p)
            else:
                nb.append(p)
        a, b = na, nb
    return [part for part in (a, b) if len(part) >= 30]


def find_baskets(camera, prompts):
    found = []
    merged = []
    for prompt in prompts:
        for c in candidates(camera, prompt, limit=5, min_points=30):
            if c["ex"] > 0.35 or c["ey"] > 0.35:
                merged.append(c)
                continue  # merged mask of several objects
            duplicate = False
            for other in found:
                if math.hypot(other["bx"] - c["bx"], other["by"] - c["by"]) < 0.07:
                    duplicate = True
                    if c["score"] > other["score"]:
                        found[found.index(other)] = c
                    break
            if not duplicate:
                found.append(c)
        if len(found) >= 2:
            break
    if len(found) < 2 and merged:
        biggest = merged[0]
        for c in merged:
            if c["n"] > biggest["n"]:
                biggest = c
        pts = biggest["points"]
        if pts:
            for part in split_two(pts):
                stats = cloud_stats(part)
                stats["score"] = biggest["score"]
                stats["prompt"] = biggest["prompt"] + ":split"
                stats["camera"] = camera
                stats["rank"] = biggest["rank"]
                duplicate = False
                for other in found:
                    if math.hypot(other["bx"] - stats["bx"], other["by"] - stats["by"]) < 0.07:
                        duplicate = True
                if not duplicate and stats["ex"] <= 0.35 and stats["ey"] <= 0.35:
                    found.append(stats)
            log("[baskets] split merged mask into", len(found), "candidates")
    return found


def table_height(x, y, top, cameras):
    for camera in cameras:
        for prompt in ("table", "wooden table top"):
            try:
                found = segment_text(camera, prompt)
                segs = segmentations_of(found) if found.ok else []
            except Exception:
                segs = []
            for segmentation in segs[:2]:
                points = cloud_points(segmentation, camera)
                zs = [p[2] for p in points
                      if math.hypot(p[0] - x, p[1] - y) < 0.15 and p[2] < top - 0.004]
                if len(zs) >= 30:
                    value = median(zs)
                    log("[table]", camera, prompt, "z", round(value, 4), "n", len(zs))
                    return value
    return None


# ---------------------------------------------------------------- task setup
BASE_FRAME = get_robot_state().base_frame
language = ""
try:
    language = str(get_task_context().language)
except Exception:
    pass
log("[task]", language)
REPORT["language"] = language
try:
    log("[controller]", str(cam_robomemarena.get_controller_metadata())[:800])
except Exception as error:
    log("[controller] unavailable", str(error)[:120])

AGENT = "agentview"
WRIST = "wrist"
try:
    names = list(get_observation().cameras.keys())
    log("[cameras]", names)
    for name in names:
        lowered = str(name).lower()
        if "agent" in lowered:
            AGENT = name
    for name in names:
        lowered = str(name).lower()
        if "wrist" in lowered or "hand" in lowered or "eye" in lowered:
            WRIST = name
except Exception as error:
    log("[cameras] unavailable", str(error)[:120])

home_state = get_robot_state()
home_pose = home_state.end_effector_poses["primary"]
home_matrix = quat_to_matrix(home_pose.quaternion_wxyz)
HOME_YAW = math.atan2(home_matrix[1][0], home_matrix[0][0])
HOME_POS = (float(home_pose.position[0]), float(home_pose.position[1]), float(home_pose.position[2]))
log("[home]", [round(v, 3) for v in HOME_POS], "yaw_deg", round(math.degrees(HOME_YAW), 1),
    "approach_z", round(home_matrix[2][2], 3), "gripper", gripper_reading())

OBJECT_PROMPTS = {
    "cookies": ("cookies box", "box of cookies", "cookie box", "cookies"),
    "tomato sauce": ("tomato sauce can", "can of tomato sauce", "tomato sauce", "red can"),
}
BASKET_PROMPTS = ("basket", "wicker basket", "woven basket", "white basket")

# order of picks follows the instruction
order = []
lowered_language = language.lower()
for key in OBJECT_PROMPTS:
    position = lowered_language.find(key.split(" ")[0])
    order.append((position if position >= 0 else 1000 + len(order), key))
order = [key for position, key in sorted(order)]
log("[order]", order)


def pick_and_place(key, coarse, basket, avoid):
    prompts = OBJECT_PROMPTS[key]
    rim = basket["rim"]
    target = (basket["bx"], basket["by"])
    status = {"object": key, "attempts": []}
    estimate = coarse
    for attempt in range(3):
        if STATE["terminal"] or budget_left() < 150:
            break
        record = {"attempt": attempt}
        status["attempts"].append(record)
        # ---- hover above the object and re-observe with the wrist camera
        hover_z = estimate["top"] + 0.20
        path_to((estimate["cx"], estimate["cy"], max(hover_z, rim + 0.12)), HOME_YAW, segment=0.15,
                tolerance=0.02, label=key + ":hover", free=True)

        def accept_near(c):
            if math.hypot(c["cx"] - estimate["cx"], c["cy"] - estimate["cy"]) > 0.08:
                return False
            if math.hypot(c["cx"] - target[0], c["cy"] - target[1]) < 0.09:
                return False
            return c["ex"] < 0.25 and c["ey"] < 0.25

        refined = best_object([WRIST], prompts, accept_near)
        if refined is None:
            refined = best_object([AGENT], prompts, accept_near)
        if refined is not None:
            estimate = refined
        record["estimate"] = describe(estimate)
        log("[%s] estimate" % key, describe(estimate))

        table = table_height(estimate["cx"], estimate["cy"], estimate["top"], [WRIST, AGENT])
        if table is None or table > estimate["top"] - 0.003 or table < estimate["top"] - 0.25:
            table = min(estimate["zlow"], estimate["top"] - 0.01)
            log("[table] fallback", round(table, 4))
        record["table_z"] = round(table, 4)

        # ---- yaw: fingers close across the short horizontal side when the top face is elongated
        yaw = HOME_YAW
        surface = estimate["surface"]
        if len(surface) >= 20:
            mx = sum(p[0] for p in surface) / len(surface)
            my = sum(p[1] for p in surface) / len(surface)
            sxx = sum((p[0] - mx) ** 2 for p in surface) / len(surface)
            syy = sum((p[1] - my) ** 2 for p in surface) / len(surface)
            sxy = sum((p[0] - mx) * (p[1] - my) for p in surface) / len(surface)
            spread = math.sqrt(((sxx - syy) / 2.0) ** 2 + sxy * sxy)
            major = (sxx + syy) / 2.0 + spread
            minor = (sxx + syy) / 2.0 - spread
            theta = 0.5 * math.atan2(2.0 * sxy, sxx - syy)  # long-axis direction
            delta = wrap_half_turn(theta - HOME_YAW)
            ratio = major / max(minor, 1e-9)
            record["pca"] = {"theta_deg": round(math.degrees(theta), 1), "ratio": round(ratio, 2),
                             "delta_deg": round(math.degrees(delta), 1)}
            if ratio > 1.4 and abs(delta) > math.radians(20):
                yaw = HOME_YAW + delta
        record["yaw_deg"] = round(math.degrees(yaw), 1)

        grasp_z = max(table + 0.006, estimate["top"] - 0.02)
        hold_offset = grasp_z - table  # height of the TCP above the object's resting base
        record["grasp"] = [round(estimate["cx"], 4), round(estimate["cy"], 4), round(grasp_z, 4)]
        log("[%s] grasp" % key, record)

        # ---- approach and grasp
        do_gripper(False)
        pre = (estimate["cx"], estimate["cy"], grasp_z + 0.10)
        path_to(pre, yaw, segment=0.15, tolerance=0.012, label=key + ":pregrasp")
        path_to((estimate["cx"], estimate["cy"], grasp_z), yaw, segment=0.12, tolerance=0.008,
                max_steps=150, label=key + ":descend")
        do_gripper(True)
        record["gripper_after_close"] = str(gripper_reading())
        path_to(pre, yaw, segment=0.12, tolerance=0.015, label=key + ":lift")
        if STATE["terminal"]:
            break

        # ---- verify: if the wrist still sees the object resting where it was, the grasp missed
        def accept_left(c):
            return (math.hypot(c["cx"] - estimate["cx"], c["cy"] - estimate["cy"]) < 0.05
                    and c["top"] < estimate["top"] + 0.03)

        left_behind = best_object([WRIST], prompts[:2], accept_left)
        record["left_behind"] = describe(left_behind)
        if left_behind is not None and left_behind["score"] >= 0.3:
            log("[%s] grasp missed, retrying" % key, describe(left_behind))
            estimate = left_behind
            do_gripper(False)
            continue

        # ---- transport to the basket and release above it
        transit_z = rim + 0.20 + hold_offset
        release_z = rim + 0.035 + hold_offset
        path_to((estimate["cx"], estimate["cy"], transit_z), yaw, segment=0.15, tolerance=0.02,
                label=key + ":raise")
        path_to((target[0], target[1], transit_z), yaw, segment=0.16, tolerance=0.015,
                label=key + ":transit")
        path_to((target[0], target[1], release_z), yaw, segment=0.10, tolerance=0.012,
                label=key + ":lower")
        do_gripper(False)
        path_to((target[0], target[1], rim + 0.20), yaw, segment=0.15, tolerance=0.02,
                label=key + ":retreat")
        status["placed"] = True
        return status
    status["placed"] = False
    return status


try:
    baskets = find_baskets(AGENT, BASKET_PROMPTS)
    REPORT["baskets"] = [describe(b) for b in baskets]
    log("[baskets]", REPORT["baskets"])
    if not baskets:
        raise ValueError("no basket found")
    # the expert uses the basket nearest the robot; select it by distance to the base origin
    basket = None
    for b in baskets:
        if basket is None or math.hypot(b["bx"], b["by"]) < math.hypot(basket["bx"], basket["by"]):
            basket = b
    REPORT["basket"] = describe(basket)
    log("[basket] selected", REPORT["basket"], "rim", round(basket["rim"], 4))

    def accept_on_table(c):
        for b in baskets:
            if math.hypot(c["cx"] - b["bx"], c["cy"] - b["by"]) < 0.10:
                return False
        return c["ex"] < 0.25 and c["ey"] < 0.25

    coarse = {}
    for key in order:
        def accept_coarse(c):
            if not accept_on_table(c):
                return False
            for other in coarse:
                if math.hypot(c["cx"] - coarse[other]["cx"], c["cy"] - coarse[other]["cy"]) < 0.04:
                    return False
            return True

        found = best_object([WRIST, AGENT], OBJECT_PROMPTS[key], accept_coarse)
        if found is None:
            raise ValueError("could not localize " + key)
        coarse[key] = found
        log("[coarse]", key, describe(found))
    REPORT["coarse"] = dict((key, describe(coarse[key])) for key in coarse)

    REPORT["picks"] = []
    for key in order:
        outcome = pick_and_place(key, coarse[key], basket, coarse)
        REPORT["picks"].append(outcome)
        log("[pick]", key, outcome.get("placed"))
        if STATE["terminal"]:
            break
except Exception as error:
    REPORT["error"] = str(error)[:400]
    log("[error]", str(error)[:400])

REPORT["steps"] = STATE["steps"]
REPORT["terminal_seen"] = STATE["terminal"]
result = REPORT

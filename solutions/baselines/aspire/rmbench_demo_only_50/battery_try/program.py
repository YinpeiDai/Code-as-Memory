# battery_try v02: place both batteries in the two-slot holder, then flip batteries one at a
# time (Gray-code order: primary, secondary, primary, ...) until the dashboard needle rotates.
# Needle state is read from head-camera pixels against a baseline captured before any battery
# is placed. All object positions come from runtime perception; only generic relative offsets
# (gripper-frame-to-fingertip offset, approach/lift clearances) are constants.
import math

report = {"version": "v02_clean_fallback"}
LOG = []


def log(*items):
    text = " ".join(str(item) for item in items)
    print(text)
    LOG.append(text)


# ---------------------------------------------------------------- generic constants
GRASP_ABOVE_TOP = 0.131     # ee frame height above the battery's top surface when grasping
APPROACH_DZ = 0.07          # pre-grasp clearance above the grasp height
TRANSPORT_DZ = 0.095        # transport clearance above the grasp height
FLIP_DZ = 0.075             # lift above the slot before rotating the wrist
PLACE_DZ = 0.005            # release slightly above the table-grasp height (holder floor)
SLOT_FRACTION = 0.25        # slot centre offset from holder centre, as fraction of holder width
MIN_POINTS = 15

# Top-down gripper orientations (wxyz): tool axis pointing down, jaws closing along world y.
# DOWN_A and DOWN_B differ by a 180 deg yaw about the vertical axis.
DOWN_A = (0.70710678, 0.0, 0.70710678, 0.0)
DOWN_B = (0.0, -0.70710678, 0.0, 0.70710678)
ARM_DEFAULT_Q = {"primary": DOWN_A, "secondary": DOWN_B}

state0 = get_robot_state()
BASE = state0.base_frame
try:
    report["task"] = get_task_context().language
except Exception:
    report["task"] = None
log("task:", report["task"], "frame:", BASE)
try:
    log("controller:", cam_rmbench.get_controller_metadata())
except Exception as error:
    log("controller metadata unavailable:", error)

TOTAL_STEPS = [0]


def count(res, label):
    steps = 0
    try:
        steps = int(res.steps_executed)
    except Exception:
        steps = 0
    TOTAL_STEPS[0] += steps
    ok = None
    try:
        ok = bool(res.ok)
    except Exception:
        ok = None
    status = ""
    try:
        status = str(res.status)
    except Exception:
        status = ""
    log("  [%s] ok=%s status=%s steps=%d total=%d" % (label, ok, status, steps, TOTAL_STEPS[0]))
    return ok


# ---------------------------------------------------------------- small math helpers
def quantile(values, fraction):
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return None
    return ordered[int((len(ordered) - 1) * fraction)]


def qmul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


YAW_180 = (0.0, 0.0, 0.0, 1.0)


def flipped(q):
    return qmul(YAW_180, q)


# ---------------------------------------------------------------- robot state helpers
def joints_of(arm):
    return [float(value) for value in get_robot_state().joint_positions[arm]]


def ee_position(arm):
    pose = get_robot_state().end_effector_poses[arm]
    return [float(value) for value in pose.position]


def ee_quat(arm):
    pose = get_robot_state().end_effector_poses[arm]
    return [float(value) for value in pose.quaternion_wxyz]


def gripper_of(arm):
    state = get_robot_state()
    value = None
    try:
        value = state.gripper_positions[arm]
    except Exception:
        value = None
    if value is None:
        try:
            value = state.grippers[arm]
        except Exception:
            value = None
    if value is None:
        return None
    try:
        return float(value)
    except Exception:
        pass
    try:
        return float(value[0])
    except Exception:
        return None


def ik_vector(res, arm):
    vector = None
    try:
        vector = res.joint_positions
    except Exception:
        vector = None
    if vector is None:
        try:
            vector = res.joints
        except Exception:
            vector = None
    if vector is None:
        try:
            vector = res.solution
        except Exception:
            vector = None
    if vector is None:
        return None
    try:
        return [float(value) for value in vector]
    except Exception:
        pass
    try:
        return [float(value) for value in vector[arm]]
    except Exception:
        return None


def servo(arm, target, label, tol=0.02, attempts=2):
    ok = False
    for attempt in range(attempts):
        res = move_to_joints(target, tolerance=tol, max_steps=100, arm=arm)
        ok = count(res, "%s/servo%d" % (label, attempt))
        current = joints_of(arm)
        err = max(abs(current[index] - target[index]) for index in range(min(len(current), len(target))))
        if ok or err < 2.0 * tol:
            return True
    return ok


def make_pose(position, q):
    return Pose(tuple(float(value) for value in position), tuple(float(value) for value in q), BASE)


def goto(arm, position, q, label, tol_m=0.012):
    """IK seeded at the current joints, unwrap the wrist roll, servo; fall back to move_to_pose."""
    pose = make_pose(position, q)
    seed = joints_of(arm)
    target = None
    try:
        res = solve_ik(pose, seed_joints=seed, arm=arm)
        if res.ok:
            target = ik_vector(res, arm)
        else:
            try:
                log("  IK failed for", label, res.error)
            except Exception:
                log("  IK failed for", label)
    except Exception as error:
        log("  IK exception for", label, error)
        target = None
    moved = False
    if target is not None and len(target) == len(seed):
        if len(target) >= 6:
            index = 5
            while target[index] - seed[index] > math.pi:
                target[index] -= 2.0 * math.pi
            while target[index] - seed[index] < -math.pi:
                target[index] += 2.0 * math.pi
        moved = servo(arm, target, label)
    reached = ee_position(arm)
    err = math.sqrt(sum((reached[k] - position[k]) ** 2 for k in range(3)))
    if err > tol_m:
        log("  %s: position error %.4f after servo, correcting with move_to_pose" % (label, err))
        try:
            res = move_to_pose(pose, tolerance=0.01, max_steps=150, arm=arm)
            count(res, label + "/pose")
        except Exception as error:
            log("  move_to_pose exception", error)
        reached = ee_position(arm)
        err = math.sqrt(sum((reached[k] - position[k]) ** 2 for k in range(3)))
    log("  %s -> target %s reached %s err %.4f" % (label, [round(v, 3) for v in position],
                                                   [round(v, 3) for v in reached], err))
    return err < 0.03


def rotate_wrist_half_turn(arm, label):
    current = joints_of(arm)
    target = list(current)
    index = 5 if len(current) >= 6 else len(current) - 1
    plus = current[index] + math.pi
    minus = current[index] - math.pi
    target[index] = plus if abs(plus) < abs(minus) else minus
    return servo(arm, target, label)


def home(arm, label):
    for attempt in range(3):
        res = go_home(arm=arm)
        if count(res, "%s/home%d" % (label, attempt)):
            return True
    return False


# ---------------------------------------------------------------- image access (head camera)
def head_rows():
    obs = get_observation(["head"])
    cams = None
    try:
        cams = obs.cameras
    except Exception:
        cams = None
    if cams is None:
        try:
            cams = obs.images
        except Exception:
            cams = None
    cam = cams["head"]
    img = None
    try:
        img = cam.rgb
    except Exception:
        img = None
    if img is None:
        try:
            img = cam.image
        except Exception:
            img = None
    if img is None:
        try:
            img = cam.color
        except Exception:
            img = None
    if img is None:
        try:
            img = cam["rgb"]
        except Exception:
            img = None
    if img is None:
        return None
    rows = None
    try:
        rows = img.tolist()
    except Exception:
        rows = None
    if rows is None:
        rows = [list(row) for row in img]
    if CHANNEL["swap"] is None:
        CHANNEL["swap"] = detect_bgr(rows)
        log("head image", len(rows), "x", len(rows[0]), "bgr swap:", CHANNEL["swap"])
    if CHANNEL["swap"]:
        rows = [[(px[2], px[1], px[0]) for px in row] for row in rows]
    return rows


CHANNEL = {"swap": None}


def detect_bgr(rows):
    """Blue batteries dominate the strongly-coloured pixels; if 'red' dominates, channels are BGR."""
    scale = pixel_scale(rows)
    blue = 0
    red = 0
    for v in range(0, len(rows), 2):
        row = rows[v]
        for u in range(0, len(row), 2):
            px = row[u]
            r = float(px[0]) * scale
            b = float(px[2]) * scale
            if b - r > 60.0:
                blue += 1
            elif r - b > 60.0:
                red += 1
    log("channel check: blue-ish", blue, "red-ish", red)
    return red > 3 * blue and red > 40


def pixel_scale(rows):
    peak = 0.0
    step_v = max(1, len(rows) // 20)
    step_u = max(1, len(rows[0]) // 20)
    for v in range(0, len(rows), step_v):
        for u in range(0, len(rows[0]), step_u):
            peak = max(peak, float(rows[v][u][0]), float(rows[v][u][1]), float(rows[v][u][2]))
    return 255.0 if peak <= 1.5 else 1.0


def red_pixels(rows, box=None):
    scale = pixel_scale(rows)
    height = len(rows)
    width = len(rows[0])
    u0, v0, u1, v1 = 0, 0, width - 1, height - 1
    if box is not None:
        u0, v0, u1, v1 = box
    found = []
    for v in range(max(0, v0), min(height - 1, v1) + 1):
        row = rows[v]
        for u in range(max(0, u0), min(width - 1, u1) + 1):
            px = row[u]
            r = float(px[0]) * scale
            g = float(px[1]) * scale
            b = float(px[2]) * scale
            if r - g > 40.0 and r - b > 40.0 and r > 120.0:
                found.append((u, v))
    return found


def blue_pixels(rows):
    scale = pixel_scale(rows)
    found = []
    for v in range(len(rows)):
        row = rows[v]
        for u in range(len(row)):
            px = row[u]
            r = float(px[0]) * scale
            b = float(px[2]) * scale
            if b > 140.0 and b - r > 60.0:
                found.append((u, v))
    return found


def needle_stats(pixels):
    if len(pixels) == 0:
        return None
    us = [p[0] for p in pixels]
    vs = [p[1] for p in pixels]
    return {
        "n": len(pixels),
        "dx": max(us) - min(us),
        "dy": max(vs) - min(vs),
        "cu": sum(us) / float(len(us)),
        "cv": sum(vs) / float(len(vs)),
    }


NEEDLE = {"box": None, "base": None, "width": 320, "mode": None, "prompt": None}
NEEDLE_PROMPTS = ("red needle", "red pointer", "needle", "red line")


def needle_box_stats(prompts, near=None):
    """SAM fallback when raw pixels are unavailable: use the small box of the needle."""
    for prompt in prompts:
        try:
            found = segment_text("head", prompt)
        except Exception as error:
            log("needle segment_text error", prompt, error)
            continue
        best = None
        for candidate in seg_list(found)[:5]:
            try:
                box = [float(value) for value in candidate.box_xyxy]
            except Exception:
                continue
            w = box[2] - box[0]
            h = box[3] - box[1]
            cu = 0.5 * (box[0] + box[2])
            cv = 0.5 * (box[1] + box[3])
            if w <= 0 or h <= 0 or w > 40 or h > 40:
                continue
            if near is not None and (abs(cu - near[0]) > 25 or abs(cv - near[1]) > 25):
                continue
            score = cand_score(candidate)
            if best is None or score > best[0]:
                best = (score, {"n": 99, "dx": w, "dy": h, "cu": cu, "cv": cv})
        if best is not None:
            return prompt, best[1]
    return None, None


def needle_baseline():
    rows = None
    try:
        rows = head_rows()
    except Exception as error:
        log("head image unavailable:", error)
        rows = None
    if rows is not None:
        NEEDLE["width"] = len(rows[0])
        pixels = red_pixels(rows)
        stats = needle_stats(pixels)
        log("needle baseline (all red px):", stats)
        if stats is not None and stats["n"] >= 4:
            mu = quantile([p[0] for p in pixels], 0.5)
            mv = quantile([p[1] for p in pixels], 0.5)
            reach = max(8, len(rows[0]) // 20)
            near = [p for p in pixels if abs(p[0] - mu) <= reach and abs(p[1] - mv) <= reach]
            stats = needle_stats(near)
            margin = max(14, len(rows[0]) // 16)
            NEEDLE["box"] = (int(mu) - margin, int(mv) - margin, int(mu) + margin, int(mv) + margin)
            NEEDLE["base"] = stats
            NEEDLE["mode"] = "pixels"
            log("needle roi:", NEEDLE["box"], "base:", stats)
            return True
    prompt, stats = needle_box_stats(NEEDLE_PROMPTS)
    log("needle baseline (sam box):", prompt, stats)
    if stats is not None:
        NEEDLE["base"] = stats
        NEEDLE["mode"] = "box"
        NEEDLE["prompt"] = prompt
        return True
    return False


def needle_state():
    try:
        return needle_state_inner()
    except Exception as error:
        log("needle check failed:", error)
        return "unknown"


def needle_state_inner():
    """Return 'rotated', 'rest', or 'unknown'."""
    base = NEEDLE["base"]
    if base is None:
        return "unknown"
    stats = None
    if NEEDLE["mode"] == "pixels":
        try:
            rows = head_rows()
        except Exception as error:
            log("head image unavailable:", error)
            return "unknown"
        if rows is None:
            return "unknown"
        stats = needle_stats(red_pixels(rows, NEEDLE["box"]))
        if stats is None or stats["n"] < max(4, base["n"] // 3):
            log("needle not visible:", stats)
            return "unknown"
    else:
        prompts = (NEEDLE["prompt"],) + tuple(p for p in NEEDLE_PROMPTS if p != NEEDLE["prompt"])
        prompt, stats = needle_box_stats(prompts, near=(base["cu"], base["cv"]))
        if stats is None:
            return "unknown"
    scale = NEEDLE["width"] / 320.0
    shape_change = (stats["dx"] - stats["dy"]) - (base["dx"] - base["dy"])
    shift = math.sqrt((stats["cu"] - base["cu"]) ** 2 + (stats["cv"] - base["cv"]) ** 2)
    log("needle now:", stats, "base:", base, "shape_change %.1f shift %.1f" % (shape_change, shift))
    if shape_change >= 6.0 * scale or shift >= 5.0 * scale:
        return "rotated"
    return "rest"


# ---------------------------------------------------------------- perception
def seg_list(found):
    items = None
    try:
        items = found.segmentations
    except Exception:
        items = None
    if items is None:
        try:
            items = found.masks
        except Exception:
            items = None
    if items is None:
        return []
    return list(items)


def cand_score(candidate):
    try:
        return float(candidate.score)
    except Exception:
        return 0.0


def cloud_of(candidate, camera="head"):
    cloud = None
    try:
        cloud = mask_to_point_cloud(candidate, camera, target_frame=BASE)
    except Exception:
        cloud = None
    if cloud is None:
        try:
            cloud = mask_to_point_cloud(candidate.mask, camera, target_frame=BASE)
        except Exception:
            cloud = None
    if cloud is None:
        return []
    try:
        return [(float(p[0]), float(p[1]), float(p[2])) for p in cloud.points]
    except Exception:
        return []


def text_clouds(prompts, camera="head", limit=4):
    out = []
    for prompt in prompts:
        try:
            found = segment_text(camera, prompt)
        except Exception as error:
            log("segment_text error", prompt, error)
            continue
        try:
            if not found.ok:
                continue
        except Exception:
            pass
        items = seg_list(found)
        for candidate in items[:limit]:
            points = cloud_of(candidate, camera)
            if len(points) >= MIN_POINTS:
                out.append({"prompt": prompt, "score": cand_score(candidate), "points": points})
        if out:
            return out
    return out


def point_cloud_at(u, v, camera="head"):
    try:
        found = segment_points(camera, [[float(u), float(v)]])
    except Exception as error:
        log("segment_points error", error)
        return []
    items = seg_list(found)
    if not items:
        return []
    return cloud_of(items[0], camera)


def summarize(points):
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    zs = [p[2] for p in points]
    x0, x1 = quantile(xs, 0.04), quantile(xs, 0.96)
    y0, y1 = quantile(ys, 0.04), quantile(ys, 0.96)
    return {
        "cx": 0.5 * (x0 + x1), "cy": 0.5 * (y0 + y1),
        "wx": x1 - x0, "wy": y1 - y0,
        "top": quantile(zs, 0.97), "bottom": quantile(zs, 0.03), "n": len(points),
    }


def split_from_tall(points):
    """If a mask also covers a taller object behind the holder (the dial box), keep only the
    low points in front of it."""
    zs = [p[2] for p in points]
    floor = quantile(zs, 0.03)
    tall = [p for p in points if p[2] > floor + 0.03]
    if len(tall) < 20:
        return points
    front = quantile([p[1] for p in tall], 0.05)
    kept = [p for p in points if p[2] <= floor + 0.03 and p[1] < front - 0.005]
    return kept if len(kept) >= MIN_POINTS else points


def holder_ok(s):
    flat = (s["top"] - s["bottom"]) < 0.035
    sized = 0.04 < s["wx"] < 0.3 and 0.03 < s["wy"] < 0.3
    return flat and sized


def find_holder(rows, batteries):
    prompts = ("battery holder", "battery slot", "black tray", "dark gray tray", "battery box")
    best = None
    for prompt in prompts:
        for entry in text_clouds((prompt,), limit=5):
            points = split_from_tall(entry["points"])
            s = summarize(points)
            good = holder_ok(s)
            if good and len(batteries) == 2:
                # the holder must not be one of the batteries
                for battery in batteries:
                    if abs(battery["cx"] - s["cx"]) < 0.03 and abs(battery["cy"] - s["cy"]) < 0.03:
                        good = False
            log("holder cand", prompt, round(entry["score"], 3), {k: round(v, 4) for k, v in s.items()}, good)
            if good:
                if best is None or entry["score"] > best[0]:
                    best = (entry["score"], s)
        if best is not None:
            return best[1]
    # fallback: point-prompt a dark pixel lying between the two battery clusters, below the dial
    if rows is not None and BLUE_U["left"] is not None and BLUE_U["right"] is not None:
        scale = pixel_scale(rows)
        v_min = 0
        if NEEDLE["base"] is not None:
            v_min = int(NEEDLE["base"]["cv"]) + 4
        lo = BLUE_U["left"] + 0.25 * (BLUE_U["right"] - BLUE_U["left"])
        hi = BLUE_U["right"] - 0.25 * (BLUE_U["right"] - BLUE_U["left"])
        dark = []
        for v in range(v_min, len(rows)):
            row = rows[v]
            for u in range(int(lo), int(hi) + 1):
                px = row[u]
                if float(px[0]) * scale < 90 and float(px[1]) * scale < 90 and float(px[2]) * scale < 90:
                    dark.append((u, v))
        log("holder dark-pixel fallback candidates:", len(dark))
        if len(dark) >= 10:
            cu = quantile([p[0] for p in dark], 0.5)
            cv = quantile([p[1] for p in dark], 0.5)
            points = split_from_tall(point_cloud_at(cu, cv))
            if len(points) >= MIN_POINTS:
                s = summarize(points)
                log("holder point-prompt cand", round(cu, 1), round(cv, 1), {k: round(v, 4) for k, v in s.items()})
                if holder_ok(s):
                    return s
    return None


BLUE_U = {"left": None, "right": None}


def split_by_x_gap(points, min_gap=0.05):
    """Split a cloud that covers several separated objects at its largest gap along x."""
    if len(points) < 2 * MIN_POINTS:
        return [points]
    ordered = sorted(p[0] for p in points)
    gap = 0.0
    cut = None
    for index in range(1, len(ordered)):
        if ordered[index] - ordered[index - 1] > gap:
            gap = ordered[index] - ordered[index - 1]
            cut = 0.5 * (ordered[index] + ordered[index - 1])
    if cut is None or gap < min_gap:
        return [points]
    left = [p for p in points if p[0] < cut]
    right = [p for p in points if p[0] >= cut]
    out = []
    for part in (left, right):
        if len(part) >= MIN_POINTS:
            out.extend(split_by_x_gap(part, min_gap))
    return out


def find_table_batteries(rows):
    """Return [left, right] battery summaries (sorted by x)."""
    found = []
    if rows is not None:
        pixels = blue_pixels(rows)
        if len(pixels) >= 20:
            us = sorted(p[0] for p in pixels)
            gap_at = None
            gap = 0
            for index in range(1, len(us)):
                if us[index] - us[index - 1] > gap:
                    gap = us[index] - us[index - 1]
                    gap_at = 0.5 * (us[index] + us[index - 1])
            if gap_at is not None and gap > 5:
                for side in (0, 1):
                    group = [p for p in pixels if (p[0] < gap_at) == (side == 0)]
                    if len(group) < 10:
                        continue
                    cu = sum(p[0] for p in group) / float(len(group))
                    cv = sum(p[1] for p in group) / float(len(group))
                    BLUE_U["left" if side == 0 else "right"] = cu
                    points = point_cloud_at(cu, cv)
                    log("battery pixel prompt", round(cu, 1), round(cv, 1), "points", len(points))
                    if len(points) >= MIN_POINTS:
                        s = summarize(points)
                        if s["wx"] < 0.12 and s["wy"] < 0.12:
                            found.append(s)
    if len(found) < 2:
        found = []
        entries = text_clouds(("blue battery", "blue cylinder", "battery"), limit=6)
        groups = []
        for entry in entries:
            groups.extend(split_by_x_gap(entry["points"]))
        for group in groups:
            s = summarize(group)
            log("battery text cand", {k: round(v, 4) for k, v in s.items()})
            if s["wx"] < 0.12 and s["wy"] < 0.12:
                duplicate = False
                for other in found:
                    if abs(other["cx"] - s["cx"]) < 0.03 and abs(other["cy"] - s["cy"]) < 0.03:
                        duplicate = True
                if not duplicate:
                    found.append(s)
    ordered = []
    for item in found:
        position = 0
        while position < len(ordered) and ordered[position]["cx"] <= item["cx"]:
            position += 1
        ordered.insert(position, item)
    found = ordered
    if len(found) > 2:
        found = [found[0], found[-1]]
    return found


def find_slot_batteries(holder, slots):
    """Re-observe batteries sitting in the holder; return dict arm -> summary or None."""
    out = {"primary": None, "secondary": None}
    if holder is None:
        return out
    points = []
    try:
        rows = head_rows()
    except Exception:
        rows = None
    if rows is not None:
        pixels = blue_pixels(rows)
        if len(pixels) >= 20:
            us = sorted(p[0] for p in pixels)
            mid = quantile(us, 0.5)
            for side in (0, 1):
                group = [p for p in pixels if (p[0] < mid) == (side == 0)]
                if len(group) >= 10:
                    cu = sum(p[0] for p in group) / float(len(group))
                    cv = sum(p[1] for p in group) / float(len(group))
                    points.extend(point_cloud_at(cu, cv))
    if len(points) < 2 * MIN_POINTS:
        for entry in text_clouds(("blue battery", "blue cylinder"), limit=4):
            points.extend(entry["points"])
    half = 0.5 * holder["wx"] + 0.015
    inside = [p for p in points if abs(p[0] - holder["cx"]) < half and abs(p[1] - holder["cy"]) < 0.5 * holder["wy"] + 0.02]
    for arm, sign in (("primary", -1.0), ("secondary", 1.0)):
        side = [p for p in inside if (p[0] - holder["cx"]) * sign > 0.0]
        if len(side) >= MIN_POINTS:
            s = summarize(side)
            # accept only if near the expected slot
            sx, sy = slots[arm]
            if abs(s["cx"] - sx) < 0.015 and abs(s["cy"] - sy) < 0.02:
                out[arm] = s
            log("slot battery", arm, {k: round(v, 4) for k, v in s.items()}, "accepted", out[arm] is not None)
    return out


# ---------------------------------------------------------------- manipulation primitives
def pick_and_place_initial(arm, battery, slot_xy):
    q = ARM_DEFAULT_Q[arm]
    gx, gy = battery["cx"], battery["cy"]
    gz = battery["top"] + GRASP_ABOVE_TOP
    count(open_gripper(arm=arm), arm + "/open")
    goto(arm, (gx, gy, gz + APPROACH_DZ), q, arm + "/pregrasp")
    goto(arm, (gx, gy, gz), q, arm + "/grasp", tol_m=0.008)
    count(close_gripper(arm=arm), arm + "/close")
    width = gripper_of(arm)
    log("  gripper after close:", width)
    goto(arm, (gx, gy, gz + TRANSPORT_DZ), q, arm + "/lift")
    sx, sy = slot_xy
    goto(arm, (sx, sy, gz + TRANSPORT_DZ), q, arm + "/above_slot")
    place_z = gz + PLACE_DZ
    goto(arm, (sx, sy, place_z), q, arm + "/place", tol_m=0.008)
    count(open_gripper(arm=arm), arm + "/release")
    goto(arm, (sx, sy, place_z + APPROACH_DZ), q, arm + "/retreat")
    home(arm, arm)
    return gz


def flip_in_slot(arm, slot_xy, battery, table_grasp_z):
    q = ARM_DEFAULT_Q[arm]
    sx, sy = slot_xy
    gz = table_grasp_z + PLACE_DZ + 0.002
    if battery is not None:
        sx, sy = battery["cx"], battery["cy"]
        perceived = battery["top"] + GRASP_ABOVE_TOP
        if abs(perceived - gz) < 0.02:
            gz = perceived
    log("flip", arm, "at", round(sx, 4), round(sy, 4), round(gz, 4))
    count(open_gripper(arm=arm), arm + "/open")
    goto(arm, (sx, sy, gz + FLIP_DZ), q, arm + "/above")
    goto(arm, (sx, sy, gz), q, arm + "/regrasp", tol_m=0.008)
    count(close_gripper(arm=arm), arm + "/close")
    log("  gripper after close:", gripper_of(arm))
    goto(arm, (sx, sy, gz + FLIP_DZ), q, arm + "/lift")
    rotate_wrist_half_turn(arm, arm + "/flip")
    q2 = flipped(q)
    log("  quat after flip", [round(v, 3) for v in ee_quat(arm)], "expected", [round(v, 3) for v in q2])
    place_z = table_grasp_z + PLACE_DZ
    goto(arm, (sx, sy, place_z), q2, arm + "/replace", tol_m=0.008)
    count(open_gripper(arm=arm), arm + "/release")
    goto(arm, (sx, sy, place_z + APPROACH_DZ), q2, arm + "/retreat")
    home(arm, arm)


# ---------------------------------------------------------------- main
try:
    report["needle_baseline"] = needle_baseline()
except Exception as error:
    log("needle baseline failed:", error)
    report["needle_baseline"] = False
try:
    home_pose = get_robot_state().end_effector_poses
    for arm_name in ("primary", "secondary"):
        log("home ee", arm_name, [round(float(v), 3) for v in home_pose[arm_name].position],
            [round(float(v), 3) for v in home_pose[arm_name].quaternion_wxyz])
except Exception as error:
    log("ee pose read failed:", error)
rows0 = None
try:
    rows0 = head_rows()
except Exception as error:
    log("no head rows:", error)

batteries = find_table_batteries(rows0)
holder = find_holder(rows0, batteries)
log("holder:", holder)
log("batteries:", batteries)
if len(batteries) < 2:
    raise ValueError("could not localize both batteries")
if holder is None:
    # fallback: holder assumed between the batteries, at their mean depth
    holder = {"cx": 0.5 * (batteries[0]["cx"] + batteries[1]["cx"]),
              "cy": 0.5 * (batteries[0]["cy"] + batteries[1]["cy"]),
              # two slots side by side, sized relative to the perceived batteries
              "wx": 2.6 * 0.5 * (batteries[0]["wx"] + batteries[1]["wx"]),
              "wy": 1.6 * 0.5 * (batteries[0]["wy"] + batteries[1]["wy"]),
              "top": batteries[0]["bottom"] + 0.015,
              "bottom": batteries[0]["bottom"], "n": 0}
    report["holder_fallback"] = True

offset = SLOT_FRACTION * holder["wx"]
slots = {
    "primary": (holder["cx"] - offset, holder["cy"]),
    "secondary": (holder["cx"] + offset, holder["cy"]),
}
log("slots:", slots)
report["slots"] = slots

grasp_z = {}
grasp_z["primary"] = pick_and_place_initial("primary", batteries[0], slots["primary"])
grasp_z["secondary"] = pick_and_place_initial("secondary", batteries[1], slots["secondary"])

history = []
status = needle_state()
if status == "unknown":
    home("primary", "recheck")
    home("secondary", "recheck")
    status = needle_state()
history.append(("initial", status))
log("needle after initial placement:", status)

order = ["primary", "secondary", "primary", "secondary", "primary", "secondary"]
blind_limit = 3
flips = 0
while status != "rotated" and flips < len(order):
    if status == "unknown" and flips >= blind_limit:
        break
    arm = order[flips]
    try:
        in_slot = find_slot_batteries(holder, slots)
    except Exception as error:
        log("slot re-observation failed:", error)
        in_slot = {"primary": None, "secondary": None}
    flip_in_slot(arm, slots[arm], in_slot[arm], grasp_z[arm])
    flips += 1
    status = needle_state()
    if status == "unknown":
        home("primary", "recheck")
        home("secondary", "recheck")
        status = needle_state()
    history.append((arm, status))
    log("needle after flip", flips, "(", arm, "):", status)

report["history"] = history
report["flips"] = flips
report["final_needle"] = status
report["steps_counted"] = TOTAL_STEPS[0]
report["log_tail"] = LOG[-40:]
result = report

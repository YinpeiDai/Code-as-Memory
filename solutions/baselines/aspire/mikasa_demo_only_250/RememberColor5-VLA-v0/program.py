import math

# RememberColor5: observe the cue cube's colour at reset, wait (stepping) until the
# five candidate cubes appear, localize the cube of the same colour through public
# perception, then touch its top face with partly closed fingers.
#
# Every scene quantity (cue colour, target pixel, cube centre and height) is
# derived at runtime from the front RGB image and SAM/depth projection.

CAM = "front"
GRIP = 0.3              # normalized gripper: narrower than a cube so fingertips land on top
MAX_TOTAL_STEPS = 25    # native episode budget
MAX_WAIT_STEPS = 12
PRESS_BELOW_TOP = 0.03  # command this far below the observed top face (contact is the goal)
LANDED_HOLD = 2

report = {"task": None, "stage": "start", "notes": []}
steps_used = [0]
terminated = [False]


def note(text):
    print(text)
    try:
        report["notes"].append(str(text)[:300])
    except Exception:
        pass


def clamp(value, low, high):
    if value < low:
        return low
    if value > high:
        return high
    return value


def quantile(values, fraction):
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 0:
        return 0.0
    return ordered[int((len(ordered) - 1) * fraction)]


def median(values):
    return quantile(values, 0.5)


# ---------------------------------------------------------------- task context
try:
    ctx = get_task_context()
    report["task"] = str(ctx.language)
    note("language: " + str(ctx.language))
except Exception:
    note("task context unavailable")

try:
    note("controller: " + str(cam_mikasa.get_controller_metadata())[:1500])
except Exception:
    note("controller metadata unavailable")

state0 = get_robot_state()
base_frame = None
try:
    base_frame = state0.base_frame
except Exception:
    base_frame = None
embodiment = None
try:
    embodiment = state0.embodiment
except Exception:
    embodiment = None


def ee_pose_now():
    st = get_robot_state()
    return st.end_effector_poses["primary"]


def joints_now():
    st = get_robot_state()
    return [float(v) for v in st.joint_positions["primary"]]


ee0 = state0.end_effector_poses["primary"]
ee_frame = base_frame
try:
    if ee0.frame is not None:
        ee_frame = ee0.frame
except Exception:
    pass
if base_frame is None:
    base_frame = ee_frame
hold_quat = [float(v) for v in ee0.quaternion_wxyz]
note("base_frame=" + str(base_frame) + " ee_frame=" + str(ee_frame) +
     " ee0=" + str([round(float(v), 4) for v in ee0.position]))


# ---------------------------------------------------------------- image access
def to_rows(arr):
    try:
        return arr.tolist()
    except Exception:
        return arr


def plausible_image(rows):
    try:
        if len(rows) < 32 or len(rows[0]) < 32 or len(rows[0][0]) < 3:
            return False
        return True
    except Exception:
        return False


def camera_entry(obs, name):
    holders = []
    try:
        holders.append(obs.cameras)
    except Exception:
        pass
    try:
        holders.append(obs.images)
    except Exception:
        pass
    for holder in holders:
        try:
            return holder[name]
        except Exception:
            pass
        try:
            for key in holder:
                if name in str(key):
                    return holder[key]
        except Exception:
            pass
    return None


def rgb_from_entry(entry):
    candidates = []
    try:
        candidates.append(entry.rgb)
    except Exception:
        pass
    try:
        candidates.append(entry.image)
    except Exception:
        pass
    try:
        candidates.append(entry.color)
    except Exception:
        pass
    try:
        candidates.append(entry["rgb"])
    except Exception:
        pass
    candidates.append(entry)
    for cand in candidates:
        if cand is None:
            continue
        rows = to_rows(cand)
        if plausible_image(rows):
            return rows
    return None


def front_rows():
    obs = None
    try:
        obs = get_observation([CAM])
    except Exception:
        try:
            obs = get_observation()
        except Exception:
            return None
    entry = camera_entry(obs, CAM)
    rows = None
    if entry is not None:
        rows = rgb_from_entry(entry)
    if rows is None:
        try:
            rows = to_rows(obs.rgb[CAM])
            if not plausible_image(rows):
                rows = None
        except Exception:
            rows = None
    if rows is None:
        return None
    # scale floats in [0, 1] up to 0..255
    try:
        h = len(rows)
        w = len(rows[0])
        peak = 0.0
        for y in range(0, h, 16):
            for x in range(0, w, 16):
                px = rows[y][x]
                peak = max(peak, float(px[0]), float(px[1]), float(px[2]))
        if peak <= 1.0:
            scaled = []
            for row in rows:
                scaled.append([[float(px[0]) * 255.0, float(px[1]) * 255.0, float(px[2]) * 255.0] for px in row])
            rows = scaled
    except Exception:
        pass
    return rows


# ---------------------------------------------------------------- colour classes
PROTOS = (("red", (1.0, 0.0, 0.0)), ("green", (0.0, 1.0, 0.0)), ("blue", (0.0, 0.0, 1.0)),
          ("yellow", (1.0, 1.0, 0.0)), ("magenta", (1.0, 0.0, 1.0)), ("cyan", (0.0, 1.0, 1.0)))


def classify_pixel(r, g, b):
    mx = max(r, g, b)
    if mx < 70:
        return -1
    mn = min(r, g, b)
    if mn > 0.45 * mx:
        return -1
    nr = r / mx
    ng = g / mx
    nb = b / mx
    best = -1
    bestd = 0.09
    for idx in range(len(PROTOS)):
        p = PROTOS[idx][1]
        d = (nr - p[0]) ** 2 + (ng - p[1]) ** 2 + (nb - p[2]) ** 2
        if d < bestd:
            bestd = d
            best = idx
    return best


def color_pixels(rows):
    out = []
    for y in range(len(rows)):
        row = rows[y]
        for x in range(len(row)):
            px = row[x]
            c = classify_pixel(float(px[0]), float(px[1]), float(px[2]))
            if c >= 0:
                out.append((x, y, c))
    return out


def class_counts(pixels):
    counts = [0] * len(PROTOS)
    for p in pixels:
        counts[p[2]] += 1
    return counts


# ---------------------------------------------------------------- stepping
def make_action(joints, grip):
    cmd = None
    try:
        cmd = ArmCommand("joint_position", list(joints), gripper_position=grip, embodiment=embodiment)
    except Exception:
        cmd = ArmCommand("joint_position", list(joints), gripper_position=grip)
    try:
        return RobotAction(arms={"primary": cmd}, embodiment=embodiment)
    except Exception:
        return RobotAction(arms={"primary": cmd})


def result_terminal(res):
    flag = False
    for attempt in range(4):
        try:
            if attempt == 0 and bool(res.terminated):
                flag = True
            if attempt == 1 and bool(res.truncated):
                flag = True
            if attempt == 2 and bool(res.done):
                flag = True
        except Exception:
            pass
    return flag


last_step_ok = [True]


def do_step(joints, grip):
    if terminated[0] or steps_used[0] >= MAX_TOTAL_STEPS:
        return False
    res = step(make_action(joints, grip))
    steps_used[0] += 1
    last_step_ok[0] = True
    try:
        if res.ok is False:
            last_step_ok[0] = False
            note("step not ok: " + str(res.error)[:200])
    except Exception:
        pass
    if result_terminal(res):
        terminated[0] = True
        note("episode terminal after step " + str(steps_used[0]))
    return True


# ---------------------------------------------------------------- SAM fallbacks
def seg_list(found):
    try:
        return list(found.segmentations)
    except Exception:
        pass
    try:
        return list(found.masks)
    except Exception:
        return []


def seg_box(cand, found=None, index=0):
    try:
        b = cand.box_xyxy
        if b is not None:
            return [float(v) for v in b]
    except Exception:
        pass
    try:
        return [float(v) for v in found.boxes[index]]
    except Exception:
        return None


def seg_score(cand, found=None, index=0):
    try:
        return float(cand.score)
    except Exception:
        pass
    try:
        return float(found.scores[index])
    except Exception:
        return 0.0


def cloud_points(cand):
    for attempt in range(2):
        try:
            mask = cand
            if attempt == 1:
                mask = cand.mask
            pc = mask_to_point_cloud(mask, CAM, target_frame=ee_frame)
            pts = [[float(p[0]), float(p[1]), float(p[2])] for p in pc.points]
            if len(pts) > 0:
                return pts
        except Exception:
            pass
    return []


def cube_from_points(pts):
    """Top-face centre and top height of a small block from its projected cloud."""
    if len(pts) < 6:
        return None
    zs = [p[2] for p in pts]
    ztop = quantile(zs, 0.92)
    zlow = quantile(zs, 0.05)
    top = [p for p in pts if p[2] >= ztop - 0.008]
    if len(top) < 3:
        top = pts
    cx = median([p[0] for p in top])
    cy = median([p[1] for p in top])
    spread = max(quantile([p[0] for p in top], 0.9) - quantile([p[0] for p in top], 0.1),
                 quantile([p[1] for p in top], 0.9) - quantile([p[1] for p in top], 0.1))
    return {"x": cx, "y": cy, "top": ztop, "height": ztop - zlow, "spread": spread, "n": len(pts)}


def plausible_cube(cube):
    if cube is None:
        return False
    if cube["spread"] > 0.07:
        return False
    if cube["height"] > 0.12:
        return False
    return True


def box_contains(box, px, py, margin):
    if box is None:
        return False
    return box[0] - margin <= px <= box[2] + margin and box[1] - margin <= py <= box[3] + margin


def box_area(box):
    if box is None:
        return 1e9
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def best_candidate(found, px, py):
    cands = seg_list(found)
    best = None
    best_key = None
    for i in range(min(len(cands), 10)):
        cand = cands[i]
        box = seg_box(cand, found, i)
        if px is not None and not box_contains(box, px, py, 3.0):
            continue
        area = box_area(box)
        if area > 60.0 * 60.0:
            continue
        key = -seg_score(cand, found, i) if px is None else area
        if best_key is None or key < best_key:
            best_key = key
            best = cand
    return best


def localize_cube(px, py, color_name):
    attempts = []
    if px is not None:
        attempts.append(("points_xy", [[float(px), float(py)]]))
        attempts.append(("points_yx", [[float(py), float(px)]]))
    attempts.append(("text", color_name + " cube"))
    attempts.append(("text", color_name + " block"))
    for kind, arg in attempts:
        try:
            if kind == "points_xy" or kind == "points_yx":
                found = segment_points(CAM, arg)
            else:
                found = segment_text(CAM, arg)
            cand = best_candidate(found, px, py)
            if cand is None:
                note("localize " + kind + " " + str(arg) + ": no matching candidate")
                continue
            cube = cube_from_points(cloud_points(cand))
            note("localize " + kind + " " + str(arg) + " -> " + str(cube))
            if plausible_cube(cube):
                return cube
        except Exception:
            note("localize " + kind + " raised")
    try:
        found = localize_object(color_name + " cube", camera_name=CAM, target_frame=ee_frame)
        if found.ok:
            pts = [[float(p[0]), float(p[1]), float(p[2])] for p in found.point_cloud.points]
            cube = cube_from_points(pts)
            note("localize_object -> " + str(cube))
            if plausible_cube(cube):
                return cube
    except Exception:
        note("localize_object raised")
    return None


def text_color_scores():
    scores = []
    for idx in range(5):
        name = PROTOS[idx][0]
        s = 0.0
        try:
            found = segment_text(CAM, name + " cube")
            cands = seg_list(found)
            for i in range(min(len(cands), 5)):
                s = max(s, seg_score(cands[i], found, i))
        except Exception:
            pass
        scores.append(s)
    return scores


# ---------------------------------------------------------------- 1. observe the cue
rows = front_rows()
cue_class = -1
cue_count = 0
pixel_mode = rows is not None
if pixel_mode:
    cue_pixels = color_pixels(rows)
    counts = class_counts(cue_pixels)
    cue_count = len(cue_pixels)
    best = 0
    for idx in range(len(counts)):
        if counts[idx] > counts[best]:
            best = idx
    if counts[best] >= 8:
        cue_class = best
    note("cue pixel counts " + str(counts))
else:
    note("front RGB not readable; using text-prompt colour scores")
if cue_class < 0:
    tscores = text_color_scores()
    note("cue text scores " + str([round(v, 3) for v in tscores]))
    best = 0
    for idx in range(len(tscores)):
        if tscores[idx] > tscores[best]:
            best = idx
    cue_class = best
    pixel_mode = pixel_mode and cue_count > 0
cue_name = PROTOS[cue_class][0]
report["cue_color"] = cue_name
report["stage"] = "cue_observed"
note("cue colour: " + cue_name)


# ---------------------------------------------------------------- 2. wait for the cubes
def cubes_visible():
    if pixel_mode:
        r = front_rows()
        if r is None:
            return False, None
        pix = color_pixels(r)
        counts = class_counts(pix)
        reference = max(cue_count, 20)
        present = 0
        for c in counts:
            if c >= 0.25 * reference:
                present += 1
        visible = present >= 3 and len(pix) > 2.0 * reference
        return visible, pix
    try:
        found = segment_text(CAM, "cube")
        cands = seg_list(found)
        n = 0
        for i in range(min(len(cands), 10)):
            if seg_score(cands[i], found, i) > 0.3:
                n += 1
        return n >= 3, None
    except Exception:
        return False, None


hold_joints = joints_now()
visible, scene_pixels = cubes_visible()
wait_steps = 0
while not visible and wait_steps < MAX_WAIT_STEPS and not terminated[0]:
    do_step(hold_joints, GRIP)
    wait_steps += 1
    visible, scene_pixels = cubes_visible()
report["wait_steps"] = wait_steps
report["cubes_visible"] = visible
note("cubes visible=" + str(visible) + " after " + str(wait_steps) + " wait steps")


# ---------------------------------------------------------------- 3. find the matching cube
target_px = None
target_py = None
if scene_pixels is not None:
    mine = [p for p in scene_pixels if p[2] == cue_class]
    if len(mine) >= 3:
        mx = median([p[0] for p in mine])
        my = median([p[1] for p in mine])
        close = [p for p in mine if abs(p[0] - mx) <= 12 and abs(p[1] - my) <= 12]
        if len(close) >= 3:
            mine = close
        target_px = sum(p[0] for p in mine) / float(len(mine))
        target_py = sum(p[1] for p in mine) / float(len(mine))
        note("target pixel (" + str(round(target_px, 1)) + ", " + str(round(target_py, 1)) +
             ") from " + str(len(mine)) + " px")

cube = localize_cube(target_px, target_py, cue_name)
report["target_cube"] = cube
if cube is None:
    report["stage"] = "localization_failed"
    note("could not localize the " + cue_name + " cube")


# ---------------------------------------------------------------- 4. touch it
def ik_joints(position, seed):
    pose = Pose(tuple(position), tuple(hold_quat), ee_frame)
    ik = None
    try:
        ik = solve_ik(pose, seed_joints=seed)
    except Exception:
        ik = None
    if ik is None or not ik.ok:
        try:
            ik = solve_ik(pose)
        except Exception:
            ik = None
    if ik is None or not ik.ok:
        return None
    try:
        return [float(v) for v in ik.joint_positions]
    except Exception:
        pass
    try:
        return [float(v) for v in ik.joint_positions["primary"]]
    except Exception:
        return None


def servo_touch(cube):
    gain = 2.3
    limit = 0.15
    small_ratio = None
    step_failures = 0
    landed = 0
    previous = None
    previous_cmd = None
    motion_steps = 0
    while not terminated[0] and steps_used[0] < MAX_TOTAL_STEPS:
        cur = [float(v) for v in ee_pose_now().position]
        if previous is not None and previous_cmd is not None:
            if not last_step_ok[0]:
                limit = max(0.04, 0.6 * limit)
                note("step rejected; limit -> " + str(round(limit, 3)))
            ratios = []
            big = []
            for axis in range(3):
                c = previous_cmd[axis]
                if 0.006 < abs(c) < 0.08:
                    ratios.append((cur[axis] - previous[axis]) / c)
                if abs(c) >= 0.95 * limit:
                    big.append((cur[axis] - previous[axis]) / c)
            if len(ratios) > 0:
                r = median(ratios)
                if r > 0.05:
                    small_ratio = r
                    gain = 0.5 * gain + 0.5 * clamp(0.95 / r, 1.0, 3.5)
            # a full-limit command that still moves the arm in proportion means the
            # native action never saturated: allow larger commands (faster transit)
            if len(big) > 0 and last_step_ok[0]:
                rb = median(big)
                if small_ratio is not None and rb > 0.8 * small_ratio and limit < 0.3:
                    limit = min(0.3, 1.5 * limit)
                    note("commands not saturating (ratio " + str(round(rb, 3)) + "); limit -> " + str(round(limit, 3)))
        xy_err = math.hypot(cube["x"] - cur[0], cube["y"] - cur[1])
        z_goal = cube["top"] - PRESS_BELOW_TOP + clamp((xy_err - 0.012) * 3.0, 0.0, 0.09)
        goal = [cube["x"], cube["y"], z_goal]
        if previous is not None and xy_err < 0.02 and cur[2] < cube["top"] + 0.03 and \
                abs(cur[2] - previous[2]) < 0.004:
            landed += 1
        if landed >= LANDED_HOLD:
            note("landed on target top for " + str(landed) + " steps")
            return True
        cmd = []
        for axis in range(3):
            cmd.append(clamp(gain * (goal[axis] - cur[axis]), -limit, limit))
        carrot = [cur[axis] + cmd[axis] for axis in range(3)]
        joints = ik_joints(carrot, joints_now())
        if joints is None:
            half = [cur[axis] + 0.5 * cmd[axis] for axis in range(3)]
            joints = ik_joints(half, joints_now())
            cmd = [0.5 * c for c in cmd]
        if joints is None:
            note("IK failed toward " + str([round(v, 3) for v in carrot]))
            return False
        motion_steps += 1
        print("servo " + str(motion_steps) + " cur=" + str([round(v, 3) for v in cur]) +
              " goal=" + str([round(v, 3) for v in goal]) + " gain=" + str(round(gain, 2)))
        previous = cur
        previous_cmd = cmd
        stepped = False
        try:
            stepped = do_step(joints, GRIP)
        except Exception:
            note("step raised at limit " + str(round(limit, 3)))
            last_step_ok[0] = False
            step_failures += 1
            if step_failures >= 3:
                return False
            limit = max(0.04, 0.6 * limit)
            previous = None
            continue
        if not stepped:
            break
    return True


if cube is not None:
    report["stage"] = "touching"
    servo_ok = False
    try:
        servo_ok = servo_touch(cube)
    except Exception:
        note("servo loop raised; falling back to move_to_pose")
        servo_ok = False
    if not servo_ok and not terminated[0]:
        try:
            above = Pose((cube["x"], cube["y"], cube["top"] + 0.03), tuple(hold_quat), ee_frame)
            move_to_pose(above, tolerance=0.02, max_steps=8)
            press = Pose((cube["x"], cube["y"], cube["top"] - PRESS_BELOW_TOP), tuple(hold_quat), ee_frame)
            move_to_pose(press, tolerance=0.02, max_steps=6)
        except Exception:
            note("move_to_pose fallback raised")
    try:
        final = [round(float(v), 4) for v in ee_pose_now().position]
        report["final_ee"] = final
        note("final ee " + str(final))
    except Exception:
        pass
    report["stage"] = "done"

report["steps_used"] = steps_used[0]
report["terminated"] = terminated[0]
result = report

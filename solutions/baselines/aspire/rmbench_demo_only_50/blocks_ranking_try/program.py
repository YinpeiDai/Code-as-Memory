# blocks_ranking_try (RMBench) -- v01_hardened
#
# Strategy (from the demonstrations): the target order of the three cubes is hidden.
# Press the button on the initial arrangement, then walk every other permutation with a
# fixed schedule of slot swaps (each swap = 3 pick-places through a temporary spot in front
# of the row) and press the button after each one. The episode ends on success.
#
# All object positions/heights come from runtime perception (SAM3 masks on the head camera
# projected through depth). Constants below are generic relative offsets (tool-to-surface
# clearances, transit heights, temporary-spot offset) and tolerances only.

import math

CAM = "head"
CUBE_ARM = "secondary"      # right arm handles the cubes
BUTTON_ARM = "primary"      # left arm presses the button

# generic relative offsets (metres)
GRASP_ABOVE_TOP = 0.118     # tool frame above a cube's top face when grasping
RELEASE_ABOVE_GRASP = 0.015
PRE_ABOVE_GRASP = 0.045
TRANSIT_ABOVE_GRASP = 0.10
TEMP_OFFSET_Y = -0.10       # temporary spot: in front of the row (toward the robot)
PRESS_HOVER_ABOVE_TOP = 0.184
PRESS_ABOVE_TOP = 0.140
PRESS_ABOVE_TOP_FALLBACK = 0.146

FINE_TOL = 0.006
COARSE_TOL = 0.012
DRIVE_MAX_STEPS = 60
STALL_STEPS = 3

SWAPS = ((1, 2), (0, 2), (0, 1), (1, 2), (0, 2))   # visits all 5 other permutations
TERMINAL = "EPISODE_TERMINAL"

report = {"events": [], "presses": 0, "swaps_done": 0, "steps": 0}
RUN = {"done": False, "use_step": True, "bad_step_drives": 0, "embodiment": None,
       "grip": {}, "closed_ref": None, "frame": "world", "button": None}


def log(msg):
    print(msg)
    if len(report["events"]) < 400:
        report["events"].append(msg)


def stop_now(where):
    RUN["done"] = True
    log("terminal flag after " + where)
    raise ValueError(TERMINAL)


def reraise_if_done():
    if RUN["done"]:
        raise ValueError(TERMINAL)


# ------------------------------------------------------------------ math helpers
def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2)


def down_quat(yaw_deg):
    # The tool x-axis is the approach axis on this station: pitch 90 deg points it down,
    # then a yaw about world z selects the finger closing direction.
    h = math.radians(yaw_deg) / 2.0
    p = math.radians(90.0) / 2.0
    return qmul((math.cos(h), 0.0, 0.0, math.sin(h)), (math.cos(p), 0.0, math.sin(p), 0.0))


def quantile(values, fraction):
    ordered = sorted(values)
    if not ordered:
        return 0.0
    return ordered[int((len(ordered) - 1) * fraction)]


def dist3(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def dist2(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


def key_x(o):
    return o["x"]


def key_neg_score(o):
    return -o["score"]


def r3(v):
    return round(float(v), 3)


# ------------------------------------------------------------------ result helpers
def is_terminal(res):
    flag = False
    try:
        if res.terminated:
            flag = True
    except Exception:
        pass
    try:
        if res.truncated:
            flag = True
    except Exception:
        pass
    return flag


def check_terminal(res, where):
    if res is not None and is_terminal(res):
        stop_now(where)


def count_steps(res):
    try:
        report["steps"] += int(res.steps_executed)
    except Exception:
        pass


# ------------------------------------------------------------------ robot state helpers
def ee_pos(arm):
    p = get_robot_state().end_effector_poses[arm].position
    return (float(p[0]), float(p[1]), float(p[2]))


def arm_joints(arm):
    try:
        return [float(v) for v in get_robot_state().joint_positions[arm]]
    except Exception:
        return None


def gripper_reading(arm):
    st = get_robot_state()
    val = None
    try:
        val = st.gripper_positions[arm]
    except Exception:
        val = None
    if val is None:
        try:
            val = st.grippers[arm]
        except Exception:
            val = None
    if val is None:
        return None
    try:
        return float(val)
    except Exception:
        pass
    try:
        return float(val[0])
    except Exception:
        return None


# ------------------------------------------------------------------ motion
def make_pose(xyz, quat):
    return Pose((float(xyz[0]), float(xyz[1]), float(xyz[2])),
                (float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])), RUN["frame"])


def solve(arm, xyz, quat):
    pose = make_pose(xyz, quat)
    seed = arm_joints(arm)
    ik = None
    if seed is not None:
        try:
            ik = solve_ik(pose, seed_joints=seed, arm=arm)
        except Exception:
            ik = None
    ok = False
    try:
        ok = bool(ik.ok)
    except Exception:
        ok = False
    if not ok:
        try:
            ik = solve_ik(pose, arm=arm)
            ok = bool(ik.ok)
        except Exception as exc:
            log("solve_ik raised " + str(exc)[:160])
            return None
    if not ok:
        return None
    return [float(v) for v in ik.joint_positions]


def make_cmd(joints, grip):
    if RUN["embodiment"] is not None:
        try:
            return ArmCommand("joint_position", joints, gripper_position=grip,
                              embodiment=RUN["embodiment"])
        except TypeError:
            pass
    return ArmCommand("joint_position", joints, gripper_position=grip)


def step_toward(arm, joints, xyz, tol, max_steps, label):
    """Stream one joint target with step(); stop on convergence or stall. Returns error."""
    grip = RUN["grip"].get(arm, 1.0)
    err = dist3(ee_pos(arm), xyz)
    start_err = err
    best = err
    stall = 0
    used = 0
    rejected = 0
    while used < max_steps:
        res = step(RobotAction(arms={arm: make_cmd(joints, grip)}))
        used += 1
        report["steps"] += 1
        check_terminal(res, "step " + label)
        try:
            if not res.ok:
                rejected += 1
                if rejected <= 1:
                    log("step not ok " + label + ": " + str(res.error)[:200])
        except Exception:
            pass
        err = dist3(ee_pos(arm), xyz)
        if err < tol:
            break
        if err < best - 0.001:
            best = err
            stall = 0
        else:
            stall += 1
            if stall >= STALL_STEPS:
                break
    if rejected > 0 and start_err - err < 0.002 and start_err > 0.02:
        RUN["bad_step_drives"] += 1
        if RUN["bad_step_drives"] >= 2:
            log("step() actions keep failing; switching to move_to_joints")
            RUN["use_step"] = False
    if err > 0.03:
        log("drive " + label + " ended err=" + str(round(err, 4)) + " after " + str(used))
    return err


def drive(arm, xyz, quat, tol=FINE_TOL, max_steps=DRIVE_MAX_STEPS, label=""):
    """Move one arm's tool frame to xyz/quat. Returns final position error (m) or None."""
    reraise_if_done()
    joints = solve(arm, xyz, quat)
    if joints is None:
        log("IK failed " + label + " " + str([r3(v) for v in xyz]))
        return None
    err = dist3(ee_pos(arm), xyz)
    if err < tol:
        return err
    if RUN["use_step"]:
        try:
            return step_toward(arm, joints, xyz, tol, max_steps, label)
        except Exception as exc:
            reraise_if_done()
            log("step path failed (" + str(exc)[:200] + "); switching to move_to_joints")
            RUN["use_step"] = False
    # servo in short chunks so a target the native side never matches cannot burn the budget
    best = err
    used = 0
    while used < max_steps:
        res = move_to_joints(joints, tolerance=0.02, max_steps=10, arm=arm)
        chunk = 10
        try:
            chunk = int(res.steps_executed)
        except Exception:
            chunk = 10
        used += max(chunk, 1)
        report["steps"] += chunk
        check_terminal(res, "move_to_joints " + label)
        err = dist3(ee_pos(arm), xyz)
        if err < tol or err > best - 0.001:
            break
        best = err
    return err


def drive_robust(arm, xyz, quat, label="", tol=FINE_TOL, max_steps=DRIVE_MAX_STEPS):
    err = drive(arm, xyz, quat, tol=tol, max_steps=max_steps, label=label)
    if err is not None and err < 0.03:
        return err
    # fallback: the harness pose pipeline (interpolated, verified waypoints)
    try:
        res = move_to_pose(make_pose(xyz, quat), tolerance=0.01, max_steps=80, arm=arm)
        count_steps(res)
        check_terminal(res, "move_to_pose " + label)
        err2 = dist3(ee_pos(arm), xyz)
        log("move_to_pose fallback " + label + " err=" + str(round(err2, 4)))
        if err is None or err2 < err:
            return err2
    except Exception as exc:
        reraise_if_done()
        log("move_to_pose fallback raised " + str(exc)[:160])
    return err


def gripper(arm, close):
    reraise_if_done()
    if close:
        res = close_gripper(arm=arm)
        RUN["grip"][arm] = 0.0
    else:
        res = open_gripper(arm=arm)
        RUN["grip"][arm] = 1.0
    count_steps(res)
    if close:
        check_terminal(res, "close gripper " + arm)
    else:
        check_terminal(res, "open gripper " + arm)
    return res


# ------------------------------------------------------------------ perception
def candidates_of(found):
    out = []
    try:
        segs = list(found.segmentations)
    except Exception:
        segs = []
    scores = None
    try:
        scores = list(found.scores)
    except Exception:
        scores = None
    idx = 0
    for cand in segs:
        sc = None
        try:
            sc = float(cand.score)
        except Exception:
            sc = None
        if sc is None and scores is not None and idx < len(scores):
            try:
                sc = float(scores[idx])
            except Exception:
                sc = None
        if sc is None:
            sc = 0.5
        out.append((cand, sc))
        idx += 1
    if not out:
        # masks-only result shape
        try:
            masks = list(found.masks)
        except Exception:
            masks = []
        idx = 0
        for m in masks:
            sc = 0.5
            if scores is not None and idx < len(scores):
                try:
                    sc = float(scores[idx])
                except Exception:
                    sc = 0.5
            out.append((m, sc))
            idx += 1
    return out


def cloud_of(cand):
    pc = None
    try:
        pc = mask_to_point_cloud(cand, CAM, target_frame=RUN["frame"])
    except Exception:
        pc = None
    if pc is None:
        try:
            pc = mask_to_point_cloud(cand.mask, CAM, target_frame=RUN["frame"])
        except Exception:
            return None
    try:
        return [(float(p[0]), float(p[1]), float(p[2])) for p in pc.points]
    except Exception:
        return None


def summarize(points):
    if points is None or len(points) < 15:
        return None
    zs = [p[2] for p in points]
    ztop = quantile(zs, 0.95)
    top = [p for p in points if p[2] > ztop - 0.007]
    if len(top) < 5:
        top = points
    cx = quantile([p[0] for p in top], 0.5)
    cy = quantile([p[1] for p in top], 0.5)
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    ex = quantile(xs, 0.95) - quantile(xs, 0.05)
    ey = quantile(ys, 0.95) - quantile(ys, 0.05)
    return {"x": cx, "y": cy, "top": ztop, "ex": ex, "ey": ey, "n": len(points)}


def detect(prompt):
    """All plausible object instances for a prompt: list of summaries with score."""
    cache = RUN.get("cache")
    if cache is not None and prompt in cache:
        return [dict(o) for o in cache[prompt]]
    out = detect_uncached(prompt)
    if cache is not None:
        cache[prompt] = [dict(o) for o in out]
    return out


def detect_uncached(prompt):
    out = []
    found = None
    try:
        found = segment_text(CAM, prompt)
    except Exception as exc:
        log("segment_text raised for " + prompt + ": " + str(exc)[:120])
        found = None
    if found is not None:
        ok = True
        try:
            ok = bool(found.ok)
        except Exception:
            ok = True
        if ok:
            for pair in candidates_of(found)[:10]:
                summ = summarize(cloud_of(pair[0]))
                if summ is None:
                    continue
                summ["score"] = pair[1]
                summ["prompt"] = prompt
                out.append(summ)
    if not out:
        try:
            loc = localize_object(prompt, camera_name=CAM, target_frame=RUN["frame"])
            if loc.ok:
                summ = summarize([(float(p[0]), float(p[1]), float(p[2]))
                                  for p in loc.point_cloud.points])
                if summ is not None:
                    summ["score"] = 0.3
                    summ["prompt"] = prompt + "(loc)"
                    out.append(summ)
        except Exception as exc:
            log("localize_object raised for " + prompt + ": " + str(exc)[:120])
    return out


def describe(o):
    return ("(" + str(r3(o["x"])) + "," + str(r3(o["y"])) + ") top=" + str(r3(o["top"])) +
            " ext=" + str(r3(o["ex"])) + "x" + str(r3(o["ey"])) + " n=" + str(o["n"]) +
            " s=" + str(round(o["score"], 2)) + " " + o["prompt"])


BUTTON_PROMPTS = ("button", "red button", "round button")
CUBE_PROMPTS = ("cube", "block", "small cube", "colored cube")
COLOR_PROMPTS = ("red cube", "green cube", "blue cube", "yellow cube", "purple cube",
                 "pink cube", "orange cube", "cyan cube", "white cube", "brown cube")


def merge_object(objs, o, field):
    for q in objs:
        if dist2((q["x"], q["y"]), (o["x"], o["y"])) < 0.03:
            if o["score"] > q[field]:
                q[field] = o["score"]
            if o["score"] > q["score"]:
                for k in ("x", "y", "top", "ex", "ey", "n", "score", "prompt"):
                    q[k] = o[k]
            return
    q = dict(o)
    q["bs"] = 0.0
    q["cs"] = 0.0
    q[field] = o["score"]
    objs.append(q)


def scene_objects():
    """Button and cubes from one perception pass. An object is the button when its
    'button' score exceeds its 'cube' score by the largest margin."""
    objs = []
    for prompt in BUTTON_PROMPTS:
        for o in detect(prompt):
            if o["ex"] <= 0.15 and o["ey"] <= 0.15:
                merge_object(objs, o, "bs")
        if [q for q in objs if q["bs"] >= 0.3]:
            break
    for group in (CUBE_PROMPTS, COLOR_PROMPTS):
        for prompt in group:
            for o in detect(prompt):
                if o["ex"] <= 0.09 and o["ey"] <= 0.09 and o["score"] >= 0.1:
                    merge_object(objs, o, "cs")
        button = None
        for q in objs:
            if q["bs"] > 0.0 and (button is None or
                                  q["bs"] - q["cs"] > button["bs"] - button["cs"]):
                button = q
        cubes = [q for q in objs if q is not button and q["cs"] >= 0.25
                 and q["ex"] <= 0.09 and q["ey"] <= 0.09]
        if len(cubes) >= 3:
            break
    cubes = [q for q in objs if q is not button and q["cs"] >= 0.1
             and q["ex"] <= 0.09 and q["ey"] <= 0.09]
    if button is not None:
        cubes = [q for q in cubes if dist2((q["x"], q["y"]), (button["x"], button["y"])) >= 0.045]
    for q in objs:
        log("object " + describe(q) + " button_score=" + str(round(q["bs"], 2)) +
            " cube_score=" + str(round(q["cs"], 2)))
    if len(cubes) > 3:
        med_top = quantile([q["top"] for q in cubes], 0.5)
        same_level = [q for q in cubes if abs(q["top"] - med_top) < 0.02]
        if len(same_level) >= 3:
            cubes = same_level
        cubes = sorted(cubes, key=key_neg_cube_score)[:3]
    return button, sorted(cubes, key=key_x)


def key_neg_cube_score(o):
    return -o["cs"]


def add_unique(pool, o, sep=0.025):
    for q in pool:
        if dist2((q["x"], q["y"]), (o["x"], o["y"])) < sep:
            if o["score"] > q["score"]:
                q.update(o)
            return
    pool.append(o)


def find_cubes(button, want=3, prompt_groups=None):
    pool = []
    if prompt_groups is None:
        prompt_groups = (("cube", "block", "small cube", "colored cube"),
                         ("red cube", "green cube", "blue cube", "yellow cube", "purple cube",
                          "pink cube", "orange cube", "cyan cube", "white cube", "brown cube"))
    for group in prompt_groups:
        for prompt in group:
            for o in detect(prompt):
                if o["ex"] > 0.09 or o["ey"] > 0.09:
                    continue
                if button is not None and dist2((o["x"], o["y"]), (button["x"], button["y"])) < 0.045:
                    continue
                if o["score"] < 0.1:
                    continue
                add_unique(pool, o)
        good = [o for o in pool if o["score"] >= 0.25]
        if len(good) >= want:
            break
    if len(pool) > want:
        med_top = quantile([o["top"] for o in pool], 0.5)
        same_level = [o for o in pool if abs(o["top"] - med_top) < 0.02]
        if len(same_level) >= want:
            pool = same_level
        pool = sorted(pool, key=key_neg_score)[:want]
    return sorted(pool, key=key_x)


def cube_left_behind(src, table_top):
    """After a lift: is there still a cube resting at src? Returns its (x, y) or None."""
    cubes = find_cubes(RUN["button"], want=6, prompt_groups=(("cube", "block"),))
    best = None
    for o in cubes:
        d = dist2((o["x"], o["y"]), src)
        if d < 0.03 and abs(o["top"] - table_top) < 0.015:
            if best is None or d < best[0]:
                best = (d, (o["x"], o["y"]))
    if best is None:
        return None
    return best[1]


# ------------------------------------------------------------------ task skills
def gripper_says_empty(arm):
    val = gripper_reading(arm)
    ref = RUN["closed_ref"]
    if val is None or ref is None:
        return False
    empty = val <= ref + 0.03
    log("gripper reading " + str(r3(val)) + " closed_ref " + str(r3(ref)) +
        (" -> empty?" if empty else " -> holding"))
    return empty


def pick_place(src, dst, geo, label):
    """Move the cube at src (x, y) to dst (x, y) with the cube arm."""
    arm = CUBE_ARM
    q = down_quat(geo["yaw"])
    gz = geo["grasp_z"]
    hi = gz + TRANSIT_ABOVE_GRASP
    pre = gz + PRE_ABOVE_GRASP
    rel = gz + RELEASE_ABOVE_GRASP
    if RUN["grip"].get(arm, 1.0) < 0.5:
        gripper(arm, False)
    drive_robust(arm, (src[0], src[1], hi), q, label=label + " above-src", tol=COARSE_TOL)
    drive_robust(arm, (src[0], src[1], pre), q, label=label + " pre-grasp")
    drive_robust(arm, (src[0], src[1], gz), q, label=label + " grasp", tol=0.005)
    gripper(arm, True)
    suspect = gripper_says_empty(arm)
    drive_robust(arm, (src[0], src[1], hi), q, label=label + " lift", tol=COARSE_TOL)
    if suspect:
        left = cube_left_behind(src, geo["top"])
        if left is not None:
            log(label + ": cube still on table at " + str((r3(left[0]), r3(left[1]))) +
                ", regrasping")
            gripper(arm, False)
            drive_robust(arm, (left[0], left[1], pre), q, label=label + " retry-pre")
            drive_robust(arm, (left[0], left[1], gz), q, label=label + " retry-grasp", tol=0.005)
            gripper(arm, True)
            drive_robust(arm, (left[0], left[1], hi), q, label=label + " retry-lift",
                         tol=COARSE_TOL)
    drive_robust(arm, (dst[0], dst[1], hi), q, label=label + " above-dst", tol=COARSE_TOL)
    drive_robust(arm, (dst[0], dst[1], pre), q, label=label + " pre-place")
    drive_robust(arm, (dst[0], dst[1], rel), q, label=label + " release")
    gripper(arm, False)
    drive_robust(arm, (dst[0], dst[1], hi), q, label=label + " retreat", tol=COARSE_TOL)


def press_button(button):
    arm = BUTTON_ARM
    q = down_quat(0.0)
    bx = button["x"]
    by = button["y"]
    top = button["top"]
    hover = (bx, by, top + PRESS_HOVER_ABOVE_TOP)
    drive_robust(arm, hover, q, label="press hover", tol=0.008)
    if RUN["grip"].get(arm, 1.0) > 0.5:
        gripper(arm, True)
        if RUN["closed_ref"] is None:
            RUN["closed_ref"] = gripper_reading(arm)
            log("closed gripper reference " + str(RUN["closed_ref"]))
    z_before = ee_pos(arm)[2]
    target = (bx, by, top + PRESS_ABOVE_TOP)
    drive(arm, target, q, tol=0.004, max_steps=30, label="press down")
    z_low = ee_pos(arm)[2]
    if z_before - z_low < 0.02:
        log("press did not descend (z=" + str(round(z_low, 4)) + "); fallback depth")
        target = (bx, by, top + PRESS_ABOVE_TOP_FALLBACK)
        drive_robust(arm, target, q, label="press down fb", tol=0.004, max_steps=30)
        z_low = ee_pos(arm)[2]
    # hold briefly at the bottom
    if RUN["use_step"]:
        hold = solve(arm, target, q)
        if hold is not None:
            try:
                for k in range(2):
                    res = step(RobotAction(arms={arm: make_cmd(hold, RUN["grip"].get(arm, 0.0))}))
                    report["steps"] += 1
                    check_terminal(res, "press hold")
            except Exception as exc:
                reraise_if_done()
                log("press hold failed " + str(exc)[:120])
    report["presses"] += 1
    log("press " + str(report["presses"]) + " reached z=" + str(round(z_low, 4)) +
        " (button top " + str(round(top, 4)) + "), steps so far " + str(report["steps"]))
    drive_robust(arm, hover, q, label="press up", tol=0.008)


def choose_yaw(slots, geo):
    for yaw in (90.0, -90.0, 0.0, 180.0):
        q = down_quat(yaw)
        okall = True
        for s in slots:
            for xy in (s, (s[0], s[1] + TEMP_OFFSET_Y)):
                for z in (geo["grasp_z"], geo["grasp_z"] + TRANSIT_ABOVE_GRASP):
                    if okall and solve(CUBE_ARM, (xy[0], xy[1], z), q) is None:
                        okall = False
        if okall:
            return yaw
    return 90.0


def main():
    state = get_robot_state()
    try:
        RUN["frame"] = str(state.base_frame)
    except Exception:
        RUN["frame"] = "world"
    try:
        RUN["embodiment"] = state.embodiment
    except Exception:
        RUN["embodiment"] = None
    try:
        report["task"] = str(get_task_context().language)
    except Exception:
        report["task"] = None
    log("task: " + str(report["task"]) + " frame=" + RUN["frame"])
    try:
        meta = cam_rmbench.get_controller_metadata()
        log("controller: " + str(meta)[:800])
    except Exception as exc:
        log("controller metadata unavailable: " + str(exc)[:120])
    for arm in (CUBE_ARM, BUTTON_ARM):
        g = gripper_reading(arm)
        RUN["grip"][arm] = 1.0 if (g is None or g > 0.5) else 0.0
        log("arm " + arm + " ee " + str([r3(v) for v in ee_pos(arm)]) + " gripper " + str(g))

    RUN["cache"] = {}
    button, cubes = scene_objects()
    RUN["cache"] = None
    if button is None:
        raise ValueError("button not found")
    RUN["button"] = button
    log("button " + describe(button))
    for o in cubes:
        log("cube " + describe(o))
    if len(cubes) < 2:
        raise ValueError("fewer than two cubes found")
    report["cubes"] = [(r3(o["x"]), r3(o["y"]), r3(o["top"])) for o in cubes]

    slots = [(o["x"], o["y"]) for o in cubes]
    top = quantile([o["top"] for o in cubes], 0.5)
    geo = {"top": top, "grasp_z": top + GRASP_ABOVE_TOP, "yaw": 90.0}
    geo["yaw"] = choose_yaw(slots, geo)
    log("cube arm yaw " + str(geo["yaw"]) + " grasp_z " + str(r3(geo["grasp_z"])))

    # press on the initial arrangement
    press_button(button)

    swaps = SWAPS
    if len(slots) < 3:
        swaps = ((0, 1),)
    for pair in swaps:
        i = pair[0]
        j = pair[1]
        temp = (slots[i][0], slots[i][1] + TEMP_OFFSET_Y)
        label = "swap" + str(i) + str(j)
        pick_place(slots[i], temp, geo, label + "a")
        pick_place(slots[j], slots[i], geo, label + "b")
        pick_place(temp, slots[j], geo, label + "c")
        report["swaps_done"] += 1
        log(label + " done, steps so far " + str(report["steps"]))
        press_button(button)
    log("all permutations tried")


try:
    main()
    report["status"] = "completed"
except Exception as exc:
    if RUN["done"] or str(exc) == TERMINAL:
        report["status"] = "episode_terminal"
    else:
        report["status"] = "error"
        report["error"] = str(exc)[:300]
        print("program error: " + str(exc)[:300])

result = report

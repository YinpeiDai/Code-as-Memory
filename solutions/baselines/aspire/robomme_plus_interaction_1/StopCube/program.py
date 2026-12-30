import math

# StopCube v01: observe the moving cube, count its visits to the target, and press the
# button so the cube stops on the target at the instructed visit. Heavily instrumented:
# this is the only development episode.

CAM = "front"
LATENCY_TICKS = 2.5        # press registers ~2 ticks after the command from HOVER_GAP; centre the trigger window
HOVER_GAP = 0.025          # metres above the button top while waiting
PRESS_DEPTH = 0.02         # metres below the button top for the press target
TICK_BUDGET = 1500
TICK_MARGIN = 60

report = {}
ticks_used = [0]


def qtl(values, fraction):
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 0:
        return 0.0
    return ordered[int((len(ordered) - 1) * fraction)]


def short(obj, n=300):
    try:
        text = str(obj)
    except Exception:
        text = "<unprintable>"
    return text[:n]


# ------------------------------------------------------------------ diagnostics
ctx = get_task_context()
language = str(ctx.language)
print("LANGUAGE", language)
report["language"] = language
try:
    print("TASK_META", short(cam_robomme.get_task_metadata(), 2000))
except Exception as exc:
    print("TASK_META_ERR", short(exc))
try:
    ctrl_meta = cam_robomme.get_controller_metadata()
    print("CTRL_META", short(ctrl_meta, 3000))
except Exception as exc:
    print("CTRL_META_ERR", short(exc))

state0 = get_robot_state()
base_frame = state0.base_frame
ee0 = state0.end_effector_poses["primary"]
joints0 = [float(v) for v in state0.joint_positions["primary"]]
print("BASE_FRAME", base_frame)
print("EE0", short(ee0, 400))
print("JOINTS0", [round(v, 4) for v in joints0])
try:
    print("GRIPPER0", short(state0.gripper_positions, 200))
except Exception as exc:
    print("GRIPPER0_ERR", short(exc))
try:
    print("EMBODIMENT", state0.embodiment)
except Exception as exc:
    print("EMBODIMENT_ERR", short(exc))

obs0 = get_observation()
try:
    print("CAMERAS", short(list(obs0.cameras.keys()), 300))
except Exception as exc:
    print("CAMERAS_ERR", short(exc))


# ------------------------------------------------------------------ number parsing
ORDINALS = {"first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3,
            "fourth": 4, "4th": 4, "fifth": 5, "5th": 5, "sixth": 6, "6th": 6,
            "seventh": 7, "7th": 7, "eighth": 8, "8th": 8, "ninth": 9, "9th": 9,
            "tenth": 10, "10th": 10}
CARDINALS = {"once": 1, "twice": 2, "thrice": 3, "one": 1, "two": 2, "three": 3,
             "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
clean = language.lower()
for ch in ",.;:!?()\"'":
    clean = clean.replace(ch, " ")
words = clean.split()
k_target = None
for word in words:
    if word in ORDINALS:
        k_target = ORDINALS[word]
        break
if k_target is None:
    for idx, word in enumerate(words):
        value = None
        if word in CARDINALS:
            value = CARDINALS[word]
        elif word.isdigit():
            value = int(word)
        if value is not None and (word in ("once", "twice", "thrice") or
                                  (idx + 1 < len(words) and words[idx + 1].startswith("time"))):
            k_target = value
            break
if k_target is None:
    k_target = 1
print("K_TARGET", k_target)
report["k_target"] = k_target


# ------------------------------------------------------------------ perception helpers
def seg_candidates(camera, prompt, limit=6):
    try:
        found = segment_text(camera, prompt)
    except Exception as exc:
        print("SEG_ERR", camera, prompt, short(exc))
        return []
    try:
        if not found.ok:
            return []
        cands = list(found.segmentations)[:limit]
    except Exception as exc:
        print("SEG_LIST_ERR", short(exc))
        return []
    out = []
    for cand in cands:
        score = 0.0
        box = None
        try:
            score = float(cand.score)
        except Exception:
            score = 0.0
        try:
            box = [float(v) for v in cand.box_xyxy]
        except Exception:
            box = None
        out.append({"score": score, "box": box, "cand": cand, "prompt": prompt})
    return out


def cloud_stats(cand, camera):
    try:
        cloud = mask_to_point_cloud(cand, camera, target_frame=base_frame)
        pts = cloud.points
        try:
            pts = pts.tolist()
        except Exception:
            pts = list(pts)
    except Exception as exc:
        print("CLOUD_ERR", short(exc))
        return None
    if len(pts) < 5:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    zs = [p[2] for p in pts]
    return {
        "c": (qtl(xs, 0.5), qtl(ys, 0.5), qtl(zs, 0.5)),
        "xlo": qtl(xs, 0.05), "xhi": qtl(xs, 0.95),
        "ylo": qtl(ys, 0.05), "yhi": qtl(ys, 0.95),
        "zlo": qtl(zs, 0.05), "zhi": qtl(zs, 0.95),
        "n": len(pts),
    }


def describe(prompts, camera):
    allc = []
    for prompt in prompts:
        for item in seg_candidates(camera, prompt):
            stats = cloud_stats(item["cand"], camera)
            item["stats"] = stats
            if stats is not None:
                c = stats["c"]
                print("CAND", camera, "|", prompt, "| s=%.3f" % item["score"], "box", item["box"],
                      "c=(%.3f,%.3f,%.3f)" % c, "z=[%.3f,%.3f]" % (stats["zlo"], stats["zhi"]),
                      "dx=%.3f dy=%.3f n=%d" % (stats["xhi"] - stats["xlo"], stats["yhi"] - stats["ylo"], stats["n"]))
                allc.append(item)
            else:
                print("CAND", camera, "|", prompt, "| s=%.3f" % item["score"], "box", item["box"], "no-cloud")
    return allc


def dist_xy(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


button_c = describe(["button", "red button", "push button", "round button"], CAM)
cube_c = describe(["cube", "small cube", "block"], CAM)
target_c = describe(["target", "target region", "circular target", "bullseye", "goal marker"], CAM)


def best(items, reject=None, min_score=0.05):
    chosen = None
    for item in items:
        if item["score"] < min_score:
            continue
        bad = False
        if reject is not None:
            for other in reject:
                if other is not None and dist_xy(item["stats"]["c"], other) < 0.03:
                    bad = True
        if bad:
            continue
        if chosen is None or item["score"] > chosen["score"]:
            chosen = item
    return chosen


def flat(item):
    return item["stats"]["zhi"] - item["stats"]["zlo"] < 0.008


def extent(item):
    return max(item["stats"]["xhi"] - item["stats"]["xlo"], item["stats"]["yhi"] - item["stats"]["ylo"])


# target first: the highest-scoring flat candidate of the target prompts
target = None
for item in target_c:
    if item["score"] < 0.05 or not flat(item) or extent(item) > 0.15:
        continue
    if target is None or item["score"] > target["score"]:
        target = item
if target is None:
    target = best(target_c)
if target is None:
    raise ValueError("target not found")
target_center = target["stats"]["c"]
print("TARGET", target["prompt"], target["score"], target_center)

# button: not the target, not oversized (robot base); prefer score, then height
button = None
for item in button_c:
    if item["score"] < 0.15 or extent(item) > 0.08 or flat(item):
        continue
    if dist_xy(item["stats"]["c"], target_center) < 0.03:
        continue
    if button is None:
        button = item
        continue
    taller = item["stats"]["zhi"] > button["stats"]["zhi"] + 0.005
    if item["score"] > button["score"] + 0.15 or (taller and item["score"] > button["score"] - 0.15):
        button = item
if button is None:
    button = best(button_c, reject=[target_center])
if button is None:
    raise ValueError("button not found")
button_center = button["stats"]["c"]
button_top = button["stats"]["zhi"]
print("BUTTON", button["prompt"], button["score"], button_center, "top", button_top)

# cube: a non-flat compact candidate away from the button
cube = None
for item in cube_c:
    if item["score"] < 0.05 or flat(item) or extent(item) > 0.08:
        continue
    if dist_xy(item["stats"]["c"], button_center) < 0.03:
        continue
    if cube is None or item["score"] > cube["score"]:
        cube = item
if cube is None:
    cube = best(cube_c, reject=[button_center])
if cube is None:
    raise ValueError("cube not found")
cube_prompt = cube["prompt"]
cube_center0 = cube["stats"]["c"]
cube_size = extent(cube)
cube_size = min(0.06, max(0.02, cube_size))
print("CUBE", cube_prompt, cube["score"], cube_center0, "size", cube_size)
report["button"] = [round(v, 4) for v in button_center]
report["target"] = [round(v, 4) for v in target_center]
report["cube0"] = [round(v, 4) for v in cube_center0]

R_NEAR = 0.75 * cube_size
R_FAR = 1.5 * cube_size
R_HIT = 0.3 * cube_size
print("RADII near %.3f far %.3f hit %.3f" % (R_NEAR, R_FAR, R_HIT))


# ------------------------------------------------------------------ conditioning video
def box_center(box):
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def frame_image(fr):
    for attempt in range(6):
        try:
            if attempt == 0:
                img = fr[CAM]["rgb"]
            elif attempt == 1:
                img = fr[CAM]
            elif attempt == 2:
                img = fr.cameras[CAM].rgb
            elif attempt == 3:
                img = fr["rgb"][CAM]
            elif attempt == 4:
                img = fr.rgb
            else:
                img = fr
            shp = img.shape
            if len(shp) == 3 and shp[2] in (3, 4):
                return img
        except Exception:
            pass
    return None


video_visits = None
try:
    video = cam_robomme.get_conditioning_video()
    print("VIDEO", short(video, 800))
    seq = None
    for attempt in range(5):
        try:
            if attempt == 0:
                cand_seq = video[CAM]
            elif attempt == 1:
                cand_seq = video.frames
            elif attempt == 2:
                cand_seq = video["frames"]
            elif attempt == 3:
                cand_seq = video.front
            else:
                cand_seq = video
            if len(cand_seq) > 0 and frame_image(cand_seq[0]) is not None:
                seq = cand_seq
                print("VIDEO_ACCESS", attempt, "len", len(seq))
                break
        except Exception as exc:
            print("VIDEO_ACCESS_ERR", attempt, short(exc, 150))
    if seq is not None:
        print("VIDEO_FRAME0", short(seq[0], 300))
        imgs = []
        for fr in seq:
            img = frame_image(fr)
            if img is not None:
                imgs.append(img)
        print("VIDEO_IMGS", len(imgs), "shape", short(imgs[-1].shape))
        last = imgs[-1].tolist()
        height = len(last)
        width = len(last[0])
        cb = cube["box"]
        tb = target["box"]
        # cube colour: median of the central half of the cube box in the last frame
        rs, gs, bs = [], [], []
        x1 = int(cb[0] + 0.25 * (cb[2] - cb[0]))
        x2 = int(cb[2] - 0.25 * (cb[2] - cb[0])) + 1
        y1 = int(cb[1] + 0.25 * (cb[3] - cb[1]))
        y2 = int(cb[3] - 0.25 * (cb[3] - cb[1])) + 1
        for yy in range(max(0, y1), min(height, y2)):
            for xx in range(max(0, x1), min(width, x2)):
                px = last[yy][xx]
                rs.append(px[0]); gs.append(px[1]); bs.append(px[2])
        ccol = (qtl(rs, 0.5), qtl(gs, 0.5), qtl(bs, 0.5))
        print("CUBE_COLOR", ccol)
        stride = 2 if len(imgs) <= 300 else 3
        tol = 40.0
        match_sets = []
        counts = {}
        for img in imgs:
            rows = img.tolist()
            ms = []
            for yy in range(0, height, stride):
                row = rows[yy]
                for xx in range(0, width, stride):
                    px = row[xx]
                    if abs(px[0] - ccol[0]) < tol and abs(px[1] - ccol[1]) < tol and abs(px[2] - ccol[2]) < tol:
                        key = yy * width + xx
                        ms.append(key)
                        counts[key] = counts.get(key, 0) + 1
            match_sets.append(ms)
        nfr = len(imgs)
        static_cut = max(3, int(0.9 * nfr))
        tcx, tcy = box_center(tb)
        cbw = max(4.0, max(cb[2] - cb[0], cb[3] - cb[1]))
        near_px = 0.75 * cbw
        far_px = 1.5 * cbw
        near = False
        visits = 0
        found_frames = 0
        track = []
        for fi in range(nfr):
            sx = 0.0
            sy = 0.0
            n = 0
            for key in match_sets[fi]:
                if counts[key] >= static_cut and nfr > 5:
                    continue
                sx += key % width
                sy += key // width
                n += 1
            if n >= 3:
                found_frames += 1
                cx = sx / n
                cy = sy / n
                dpx = math.sqrt((cx - tcx) ** 2 + (cy - tcy) ** 2)
                track.append((fi, round(cx, 1), round(cy, 1), n, round(dpx, 1)))
                if not near and dpx < near_px:
                    near = True
                elif near and dpx > far_px:
                    near = False
                    visits += 1
            else:
                track.append((fi, None, None, n, None))
        for entry in track:
            print("VTRACK", entry)
        print("VIDEO_SUMMARY frames", nfr, "found", found_frames, "visits", visits, "near_at_end", near,
              "target_px", (round(tcx, 1), round(tcy, 1)), "near_px", near_px)
        if nfr > 5 and found_frames >= 0.8 * nfr:
            video_visits = visits
except Exception as exc:
    print("VIDEO_ERR", short(exc, 500))
print("VIDEO_VISITS", video_visits)
report["video_visits"] = video_visits


# ------------------------------------------------------------------ stepping
def build_action(joints, grip, variant):
    jl = [float(v) for v in joints]
    if variant == 0:
        cmd = ArmCommand("joint_position", jl, gripper_position=grip, embodiment=state0.embodiment)
        return RobotAction(arms={"primary": cmd})
    if variant == 1:
        cmd = ArmCommand("joint_position", jl, gripper_position=grip)
        return RobotAction(arms={"primary": cmd})
    cmd = ArmCommand("joint_position", jl, gripper_position=grip)
    return RobotAction(arms={"primary": cmd}, embodiment=state0.embodiment)


step_variant = [None]
terminated = [False]


def tick(joints, grip=0.0):
    if terminated[0]:
        return False
    if ticks_used[0] >= TICK_BUDGET - 5:
        return False
    variants = [step_variant[0]] if step_variant[0] is not None else [0, 1, 2]
    for variant in variants:
        try:
            action = build_action(joints, grip, variant)
        except Exception as exc:
            print("ACTION_BUILD_ERR", variant, short(exc))
            continue
        try:
            res = step(action)
        except Exception as exc:
            print("STEP_ERR", variant, short(exc))
            continue
        if step_variant[0] is None:
            print("STEP_FIRST", variant, short(res, 600))
        ok = True
        try:
            ok = bool(res.ok)
        except Exception:
            ok = True
        if not ok:
            print("STEP_NOT_OK", variant, short(res, 400))
            continue
        step_variant[0] = variant
        ticks_used[0] += 1
        try:
            if bool(res.terminated) or bool(res.truncated):
                print("STEP_TERMINAL at tick", ticks_used[0], short(res, 300))
                terminated[0] = True
        except Exception:
            pass
        return True
    # fallback: one servo step
    try:
        res = move_to_joints([float(v) for v in joints], tolerance=0.5, max_steps=1)
        ticks_used[0] += max(1, int(res.steps_executed))
        return True
    except Exception as exc:
        print("FALLBACK_TICK_ERR", short(exc))
        return False


# ------------------------------------------------------------------ cube tracking
prev_box = [cube["box"]]
history = []   # (tick, x, y, z, d)


def observe_cube():
    cands = seg_candidates(CAM, cube_prompt, limit=5)
    chosen = None
    best_dist = None
    for item in cands:
        if item["box"] is None or item["score"] < 0.1:
            continue
        if prev_box[0] is not None:
            pc = box_center(prev_box[0])
            bc = box_center(item["box"])
            dd = math.sqrt((pc[0] - bc[0]) ** 2 + (pc[1] - bc[1]) ** 2)
        else:
            dd = -item["score"]
        if best_dist is None or dd < best_dist:
            best_dist = dd
            chosen = item
    if chosen is None:
        return None
    stats = cloud_stats(chosen["cand"], CAM)
    if stats is None:
        return None
    if dist_xy(stats["c"], button_center) < 0.02:
        return None
    prev_box[0] = chosen["box"]
    return stats["c"]


visit_state = {"near": False, "count": 0, "min_d": 9.0}


def update_visits(d):
    if not visit_state["near"] and d < R_NEAR:
        visit_state["near"] = True
        visit_state["min_d"] = d
    elif visit_state["near"]:
        visit_state["min_d"] = min(visit_state["min_d"], d)
        if d > R_FAR:
            visit_state["near"] = False
            visit_state["count"] += 1
            print("VISIT_DONE", visit_state["count"], "tick", ticks_used[0], "min_d %.4f" % visit_state["min_d"])


def need_fresh():
    if len(history) == 0 or visit_state["near"]:
        return True
    if visit_state["count"] >= k_remaining_box[0] - 1:
        return True
    if history[-1][4] < 2.0 * R_FAR:
        return True
    return ticks_used[0] - history[-1][0] >= 2


k_remaining_box = [k_target]


def track_tick(joints):
    ok = tick(joints, 0.0)
    if not need_fresh():
        return ok
    c = observe_cube()
    if c is not None:
        d = dist_xy(c, target_center)
        history.append((ticks_used[0], c[0], c[1], c[2], d))
        update_visits(d)
        print("T %d %.4f %.4f %.4f d=%.4f n=%d near=%d" % (ticks_used[0], c[0], c[1], c[2], d,
                                                           visit_state["count"], 1 if visit_state["near"] else 0))
    else:
        print("T %d none" % ticks_used[0])
    return ok


# ------------------------------------------------------------------ arm targets
quat = ee0.quaternion_wxyz
quat = [float(v) for v in quat]
high_pose = Pose((button_center[0], button_center[1], button_top + 0.10), quat, base_frame)
hover_pose = Pose((button_center[0], button_center[1], button_top + HOVER_GAP), quat, base_frame)
press_pose = Pose((button_center[0], button_center[1], button_top - PRESS_DEPTH), quat, base_frame)


def ik(pose, seed):
    res = solve_ik(pose, seed_joints=seed)
    if not res.ok:
        print("IK_FAIL", short(pose, 200), short(res, 400))
        return None
    return [float(v) for v in res.joint_positions]


high_j = ik(high_pose, joints0)
hover_j = ik(hover_pose, high_j if high_j is not None else joints0)
press_j = ik(press_pose, hover_j if hover_j is not None else joints0)
if hover_j is None or press_j is None:
    raise ValueError("IK failed for hover/press")
if high_j is None:
    high_j = hover_j
print("HIGH_J", [round(v, 3) for v in high_j])
print("HOVER_J", [round(v, 3) for v in hover_j])
print("PRESS_J", [round(v, 3) for v in press_j])


def interp_move(start, goal, max_delta=0.03, min_ticks=8):
    span = max(abs(goal[i] - start[i]) for i in range(len(goal)))
    n = max(min_ticks, int(span / max_delta) + 1)
    for s in range(1, n + 1):
        a = float(s) / n
        q = [start[i] + a * (goal[i] - start[i]) for i in range(len(goal))]
        if not track_tick(q):
            return False
    return True


if video_visits is not None:
    k_remaining_box[0] = max(1, k_target - video_visits)

# close fingers for a compact pressing tip (blocking, few ticks)
for settle in range(4):
    track_tick(joints0)   # fingers close (gripper 0.0) while the cube stays tracked

cur_j = [float(v) for v in get_robot_state().joint_positions["primary"]]
interp_move(cur_j, high_j)
interp_move(high_j, hover_j)
for settle in range(5):
    track_tick(hover_j)
ee_h = get_robot_state().end_effector_poses["primary"]
print("EE_AT_HOVER", short(ee_h.position, 200), "wanted", hover_pose.position)

k_remaining = k_target
if video_visits is not None:
    k_remaining = max(1, k_target - video_visits)
k_remaining_box[0] = k_remaining
print("K_REMAINING (live visits needed)", k_remaining, "video_visits", video_visits)
report["k_remaining"] = k_remaining

# ------------------------------------------------------------------ wait and press
pressed_at = None
press_reason = None
while ticks_used[0] < TICK_BUDGET - TICK_MARGIN and not terminated[0]:
    track_tick(hover_j)
    if len(history) < 3:
        continue
    t1, x1, y1, z1, d1 = history[-1]
    if t1 != ticks_used[0]:
        continue   # no fresh observation this tick
    if visit_state["count"] != k_remaining - 1:
        continue
    # velocity from the last few fresh samples
    j = len(history) - 1
    while j > 0 and t1 - history[j - 1][0] < 3:
        j -= 1
    t0, x0, y0, z0, d0 = history[j - 1] if j > 0 else history[0]
    dt = float(t1 - t0)
    if dt <= 0:
        continue
    vx = (x1 - x0) / dt
    vy = (y1 - y0) / dt
    v2 = vx * vx + vy * vy
    rx = x1 - target_center[0]
    ry = y1 - target_center[1]
    if v2 > 1e-8:
        tstar = -(rx * vx + ry * vy) / v2
        cx = rx + vx * tstar
        cy = ry + vy * tstar
        miss = math.sqrt(cx * cx + cy * cy)
    else:
        tstar = 0.0
        miss = d1
    if (0.0 <= tstar <= LATENCY_TICKS and miss < R_NEAR) or d1 < R_HIT:
        pressed_at = ticks_used[0]
        press_reason = "tstar=%.2f miss=%.4f d=%.4f v=(%.4f,%.4f)" % (tstar, miss, d1, vx, vy)
        print("PRESS at tick", pressed_at, press_reason)
        break

report["pressed_at"] = pressed_at
report["press_reason"] = press_reason
if pressed_at is None and not terminated[0]:
    print("NO_TRIGGER; pressing anyway at tick", ticks_used[0])

if not terminated[0]:
    for hold in range(15):
        track_tick(press_j)
    ee_p = get_robot_state().end_effector_poses["primary"]
    print("EE_AT_PRESS", short(ee_p.position, 200), "wanted", press_pose.position)
    for hold in range(8):
        track_tick(hover_j)
    for hold in range(25):
        track_tick(hover_j)

if len(history) > 0:
    last = history[-1]
    report["final_cube"] = [round(last[1], 4), round(last[2], 4), round(last[3], 4)]
    report["final_d"] = round(last[4], 4)
report["visits_live"] = visit_state["count"]
report["ticks_used"] = ticks_used[0]
report["terminated"] = terminated[0]
print("REPORT", report)
result = report

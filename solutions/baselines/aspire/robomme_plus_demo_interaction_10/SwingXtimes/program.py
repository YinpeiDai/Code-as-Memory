import math

# SwingXtimes: pick the named cube, swing it right-target -> left-target N times,
# put it down on the left target, then press the button.
# Every pose is derived at runtime from perception; only generic relative offsets are constants.

report = {"version": "v02_direct_stepping", "events": []}
STEP_BUDGET = 1300
steps_used = [0]


def log(*args):
    text = " ".join(str(a) for a in args)
    print(text)
    if len(report["events"]) < 200:
        report["events"].append(text)


def quantile(values, fraction):
    ordered = sorted(values)
    if not ordered:
        return None
    index = int(round((len(ordered) - 1) * fraction))
    return ordered[max(0, min(len(ordered) - 1, index))]


def median(values):
    return quantile(values, 0.5)


def neg_score_key(item):
    return -item["score"]


def y_key(item):
    return item["y"]


def is_colorful(info):
    rgb = info["rgb"]
    if rgb is None:
        return None
    hi = max(rgb)
    lo = min(rgb)
    if hi <= 0:
        return False
    return (hi - lo) > 0.35 * hi


def qmul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def qz(angle):
    return (math.cos(angle / 2.0), 0.0, 0.0, math.sin(angle / 2.0))


def quat_yaw(q):
    w, x, y, z = q
    c0x = 1.0 - 2.0 * (y * y + z * z)
    c0y = 2.0 * (x * y + w * z)
    return math.atan2(c0y, c0x)


def wrap45(angle_deg):
    a = angle_deg % 90.0
    if a > 45.0:
        a -= 90.0
    return a


# ---------------------------------------------------------------- context
ctx = get_task_context()
language = str(ctx.language)
lang = language.lower()
log("language:", language)
try:
    log("controller:", str(cam_robomme.get_controller_metadata())[:1500])
except Exception as exc:
    log("controller metadata failed:", exc)
try:
    log("task meta:", str(cam_robomme.get_task_metadata())[:800])
except Exception as exc:
    log("task metadata failed:", exc)

color = None
words = lang.replace(",", " ").replace(".", " ").split()
for i, word in enumerate(words):
    if word in ("cube", "block") and i > 0:
        color = words[i - 1]
        break
if color is None:
    for cand in ("red", "green", "blue", "yellow", "purple", "orange"):
        if cand in words:
            color = cand
            break
if color is None:
    color = "red"

NUMBER_WORDS = {"once": 1, "one": 1, "twice": 2, "two": 2, "thrice": 3, "three": 3, "four": 4,
                "five": 5, "six": 6, "seven": 7, "eight": 8}
cycles = 1
if "repeat" in lang:
    for i, word in enumerate(words):
        if word in ("times", "time") and i > 0:
            prev = words[i - 1]
            if prev in NUMBER_WORDS:
                cycles = NUMBER_WORDS[prev]
            else:
                try:
                    cycles = int(prev)
                except Exception:
                    pass
        elif word in ("once", "twice", "thrice"):
            cycles = NUMBER_WORDS[word]
cycles = max(1, min(8, cycles))
# which side the swing starts on: the first side named in the instruction
first_side = "right"
li = lang.find("left")
ri = lang.find("right")
if li >= 0 and (ri < 0 or li < ri):
    first_side = "left"
report["color"] = color
report["cycles"] = cycles
report["first_side"] = first_side
log("color", color, "cycles", cycles, "first side", first_side)
try:
    video = cam_robomme.get_conditioning_video()
    try:
        log("conditioning video frames:", len(video))
    except Exception:
        log("conditioning video:", str(video)[:300])
except Exception as exc:
    log("conditioning video failed:", exc)

# ---------------------------------------------------------------- robot / cameras
state0 = get_robot_state()
base = state0.base_frame
home_pose = state0.end_effector_poses["primary"]
home_q = tuple(float(v) for v in home_pose.quaternion_wxyz)
home_pos = tuple(float(v) for v in home_pose.position)
home_yaw = quat_yaw(home_q)
log("base frame", base, "home pos", [round(v, 4) for v in home_pos], "home q",
    [round(v, 4) for v in home_q], "home yaw deg", round(math.degrees(home_yaw), 1))

camera_names = []
try:
    obs0 = get_observation()
    camera_names = [str(k) for k in obs0.cameras.keys()]
except Exception as exc:
    log("observation camera listing failed:", exc)
log("cameras:", camera_names)


def pick_camera(keyword, default):
    for name in camera_names:
        if keyword in name.lower():
            return name
    return default


WRIST = pick_camera("wrist", "wrist")
FRONT = pick_camera("front", "front")
CAMERAS = [WRIST, FRONT]
# objects the arm can act on lie within this horizontal radius of the home TCP; drops robot-base masks
WORKSPACE_RADIUS = 0.42


def gripper_value():
    try:
        st = get_robot_state()
    except Exception:
        return None
    for attempt in range(3):
        try:
            if attempt == 0:
                val = st.gripper_positions["primary"]
            elif attempt == 1:
                val = st.grippers["primary"]
            else:
                val = st.gripper_position["primary"]
        except Exception:
            continue
        try:
            return float(val)
        except Exception:
            try:
                return float(val[0])
            except Exception:
                continue
    return None


# ---------------------------------------------------------------- perception
def candidates(camera, prompt, max_count=6, workspace=True):
    out = []
    try:
        seg = segment_text(camera, prompt)
    except Exception as exc:
        log("segment_text error", camera, prompt, exc)
        return out
    try:
        if not seg.ok:
            log("segment_text not ok", camera, prompt)
            return out
    except Exception:
        pass
    items = None
    try:
        items = list(seg.segmentations)
    except Exception:
        try:
            items = list(seg.masks)
        except Exception:
            items = []
    scores = None
    try:
        scores = list(seg.scores)
    except Exception:
        scores = None
    for index, item in enumerate(items[:max_count]):
        score = None
        try:
            score = float(item.score)
        except Exception:
            try:
                score = float(scores[index])
            except Exception:
                score = 0.5
        try:
            cloud = mask_to_point_cloud(item, camera, target_frame=base)
        except Exception as exc:
            log("mask_to_point_cloud error", camera, prompt, exc)
            continue
        pts = []
        try:
            for p in cloud.points:
                x = float(p[0])
                y = float(p[1])
                z = float(p[2])
                if x == x and y == y and z == z:
                    pts.append((x, y, z))
        except Exception as exc:
            log("point read error", exc)
            continue
        cols = None
        for color_attempt in range(2):
            if cols is not None:
                break
            try:
                if color_attempt == 0:
                    raw = cloud.colors
                else:
                    raw = cloud.rgb
                if raw is not None and len(raw) == len(pts):
                    cols = [(float(c[0]), float(c[1]), float(c[2])) for c in raw]
            except Exception:
                cols = None
        if len(pts) < 8:
            continue
        info = describe(pts, cols)
        if info is None:
            continue
        if workspace and math.hypot(info["x"] - home_pos[0], info["y"] - home_pos[1]) > WORKSPACE_RADIUS:
            continue
        info["score"] = score
        info["prompt"] = prompt
        info["camera"] = camera
        out.append(info)
    return out


def describe(pts, cols):
    mx = median([p[0] for p in pts])
    my = median([p[1] for p in pts])
    mz = median([p[2] for p in pts])
    kept = []
    kept_cols = []
    for i, p in enumerate(pts):
        if abs(p[0] - mx) < 0.08 and abs(p[1] - my) < 0.08 and abs(p[2] - mz) < 0.08:
            kept.append(p)
            if cols is not None:
                kept_cols.append(cols[i])
    if len(kept) < 8:
        return None
    xs = [p[0] for p in kept]
    ys = [p[1] for p in kept]
    zs = [p[2] for p in kept]
    info = {
        "n": len(kept),
        "x": median(xs),
        "y": median(ys),
        "z05": quantile(zs, 0.05),
        "z10": quantile(zs, 0.10),
        "z50": quantile(zs, 0.5),
        "z90": quantile(zs, 0.90),
        "z95": quantile(zs, 0.95),
        "ext": max(quantile(xs, 0.95) - quantile(xs, 0.05), quantile(ys, 0.95) - quantile(ys, 0.05)),
        "pts": kept,
        "rgb": None,
    }
    if kept_cols:
        info["rgb"] = (sum(c[0] for c in kept_cols) / len(kept_cols),
                       sum(c[1] for c in kept_cols) / len(kept_cols),
                       sum(c[2] for c in kept_cols) / len(kept_cols))
    return info


def short(info):
    return {"cam": info["camera"], "prompt": info["prompt"], "score": round(info["score"], 3), "n": info["n"],
            "xy": (round(info["x"], 3), round(info["y"], 3)), "z10": round(info["z10"], 4),
            "z90": round(info["z90"], 4), "ext": round(info["ext"], 3),
            "rgb": None if info["rgb"] is None else tuple(round(v, 2) for v in info["rgb"])}


def color_matches(info, name):
    rgb = info["rgb"]
    if rgb is None:
        return None
    r, g, b = rgb
    if name == "red":
        return r > 1.4 * g and r > 1.4 * b
    if name == "green":
        return g > 1.25 * r and g > 1.25 * b
    if name == "blue":
        return b > 1.4 * r and b > 1.25 * g
    return None


# --- table height
table_z = None
for cam in (FRONT, WRIST):
    if table_z is not None:
        break
    for prompt in ("wooden table", "table"):
        found = candidates(cam, prompt, max_count=1, workspace=False)
        if found:
            table_z = found[0]["z50"]
            log("table from", cam, prompt, round(table_z, 4), "n", found[0]["n"])
            break

# --- pool all scene candidates
cube_cands = []
for cam in CAMERAS:
    for prompt in (color + " cube", color + " block"):
        cube_cands += candidates(cam, prompt, max_count=3)
target_cands = []
for cam in CAMERAS:
    for prompt in ("white round target", "round target disc", "white disc"):
        target_cands += candidates(cam, prompt, max_count=5)
button_cands = []
for cam in CAMERAS:
    for prompt in ("button", "white square button with gray cap"):
        button_cands += candidates(cam, prompt, max_count=4)

for info in cube_cands:
    log("cube cand", short(info))
for info in target_cands:
    log("target cand", short(info))
for info in button_cands:
    log("button cand", short(info))

object_lows = [info["z05"] for info in target_cands + button_cands + cube_cands]
if table_z is not None and object_lows:
    lowest = min(object_lows)
    if table_z > lowest + 0.01 or table_z < lowest - 0.05:
        log("table estimate", round(table_z, 4), "inconsistent with lowest object point", round(lowest, 4))
        table_z = None
if table_z is None:
    lows = object_lows
    if lows:
        table_z = min(lows)
        log("table from lowest candidate point", round(table_z, 4))
    else:
        table_z = home_pos[2] - 0.5
        log("table fallback from home height", round(table_z, 4))
report["table_z"] = round(table_z, 4)

# --- cube selection
best_cube = None
best_key = None
for info in cube_cands:
    top = info["z90"] - table_z
    if top < 0.015 or top > 0.09:
        continue
    if info["ext"] > 0.09:
        continue
    match = color_matches(info, color)
    # coloured scene lighting can shift apparent colour: a mismatch is a penalty, not a veto
    key = info["score"] + (0.5 if match else 0.0) - (0.6 if match is False else 0.0) + \
        (0.1 if info["camera"] == WRIST else 0.0)
    if best_key is None or key > best_key:
        best_key = key
        best_cube = info
if best_cube is None:
    log("cube not found with primary prompts; trying fallbacks")
    for prompt in (color + " box", color + " object", "small cube", "cube"):
        for cam in CAMERAS:
            for info in candidates(cam, prompt, max_count=5):
                log("cube cand", short(info))
                top = info["z90"] - table_z
                if top < 0.015 or top > 0.09 or info["ext"] > 0.09:
                    continue
                if color_matches(info, color) is False:
                    continue
                if best_cube is None or info["score"] > best_cube["score"]:
                    best_cube = info
        if best_cube is not None:
            break
if best_cube is None:
    for prompt in (color + " cube", "cube"):
        for cam in CAMERAS:
            try:
                loc = localize_object(prompt, camera_name=cam, target_frame=base)
                if loc.ok and len(loc.point_cloud.points) >= 8:
                    pts = [(float(p[0]), float(p[1]), float(p[2])) for p in loc.point_cloud.points]
                    info = describe(pts, None)
                    if info is not None:
                        info["score"] = 0.0
                        info["prompt"] = prompt
                        info["camera"] = cam
                        best_cube = info
                        break
            except Exception as exc:
                log("localize cube error", exc)
        if best_cube is not None:
            break
if best_cube is None:
    raise ValueError("cube not found")
log("cube chosen", short(best_cube))


def cube_yaw_deg(info):
    pts = info["pts"]
    top = quantile([p[2] for p in pts], 0.95)
    tops = [p for p in pts if p[2] > top - 0.008]
    if len(tops) < 8:
        tops = pts
    best = None
    for deg in range(0, 90, 2):
        a = math.radians(deg)
        c = math.cos(a)
        s = math.sin(a)
        us = [p[0] * c + p[1] * s for p in tops]
        vs = [-p[0] * s + p[1] * c for p in tops]
        area = (quantile(us, 0.97) - quantile(us, 0.03)) * (quantile(vs, 0.97) - quantile(vs, 0.03))
        if best is None or area < best[0]:
            best = (area, deg)
    return best[1]


def cube_center(info):
    pts = info["pts"]
    top = quantile([p[2] for p in pts], 0.95)
    tops = [p for p in pts if p[2] > top - 0.008]
    if len(tops) < 8:
        tops = pts
    xs = [p[0] for p in tops]
    ys = [p[1] for p in tops]
    return ((quantile(xs, 0.03) + quantile(xs, 0.97)) / 2.0, (quantile(ys, 0.03) + quantile(ys, 0.97)) / 2.0, top)


# --- button selection: consensus over cameras and prompts
button = None
bclusters = []
for info in button_cands:
    top = info["z95"] - table_z
    if top < 0.018 or top > 0.07:
        continue
    if info["ext"] > 0.12 or info["ext"] < 0.02:
        continue
    if math.hypot(info["x"] - best_cube["x"], info["y"] - best_cube["y"]) < 0.03:
        continue
    if color_matches(info, color):
        continue
    if is_colorful(info):
        continue
    key = info["score"] + (0.3 if 0.05 <= info["ext"] <= 0.1 else 0.0)
    placed = False
    for cl in bclusters:
        if math.hypot(info["x"] - cl["x"], info["y"] - cl["y"]) < 0.04:
            cl["members"].append(info)
            cl["score"] += key
            placed = True
            break
    if not placed:
        bclusters.append({"x": info["x"], "y": info["y"], "score": key, "members": [info]})
bclusters = sorted(bclusters, key=neg_score_key)
for cl in bclusters:
    log("button cluster", round(cl["x"], 3), round(cl["y"], 3), "score", round(cl["score"], 3),
        "members", len(cl["members"]))
if bclusters:
    best_members = bclusters[0]["members"]
    pooled = []
    for m in best_members:
        pooled += m["pts"]
    button = describe(pooled, None)
    if button is not None:
        button["score"] = bclusters[0]["score"]
        button["prompt"] = "cluster"
        button["camera"] = "pooled"
        log("button chosen", short(button))

# --- targets
def choose_targets(cands):
    flat = []
    for info in cands:
        top = info["z90"] - table_z
        if top > 0.0125 or top < -0.01:
            continue
        if info["ext"] < 0.03 or info["ext"] > 0.13:
            continue
        if math.hypot(info["x"] - best_cube["x"], info["y"] - best_cube["y"]) < 0.035:
            continue
        if button is not None and math.hypot(info["x"] - button["x"], info["y"] - button["y"]) < 0.045:
            continue
        if is_colorful(info):
            # visited targets flash red and scene lighting can tint them: penalise, do not veto
            info["score"] = info["score"] - 0.3
        flat.append(info)
    clusters = []
    for info in flat:
        placed = False
        for cl in clusters:
            if math.hypot(info["x"] - cl["x"], info["y"] - cl["y"]) < 0.035:
                cl["members"].append(info)
                cl["score"] += info["score"]
                cl["x"] = sum(m["x"] for m in cl["members"]) / len(cl["members"])
                cl["y"] = sum(m["y"] for m in cl["members"]) / len(cl["members"])
                placed = True
                break
        if not placed:
            clusters.append({"x": info["x"], "y": info["y"], "score": info["score"], "members": [info]})
    clusters = sorted(clusters, key=neg_score_key)
    for cl in clusters:
        log("target cluster", round(cl["x"], 3), round(cl["y"], 3), "score", round(cl["score"], 3),
            "members", len(cl["members"]))
    picked = []
    for cl in clusters:
        if all(math.hypot(cl["x"] - o["x"], cl["y"] - o["y"]) > 0.1 for o in picked):
            picked.append(cl)
        if len(picked) == 2:
            break
    return picked


chosen = choose_targets(target_cands)
if len(chosen) < 2:
    log("fewer than two targets from primary prompts; trying fallback prompts")
    for prompt in ("target", "white circle", "bullseye", "round white pad", "white plate"):
        for cam in CAMERAS:
            extra = candidates(cam, prompt, max_count=5)
            for info in extra:
                log("target cand", short(info))
            target_cands += extra
        chosen = choose_targets(target_cands)
        if len(chosen) >= 2:
            break
if len(chosen) < 2:
    raise ValueError("fewer than two targets found")
right_t, left_t = sorted(chosen, key=y_key)  # robot's left is +y in the base frame
target_top = max(quantile([m["z90"] for m in right_t["members"] + left_t["members"]], 0.5), table_z)
log("right target", round(right_t["x"], 3), round(right_t["y"], 3), "left target", round(left_t["x"], 3),
    round(left_t["y"], 3), "target top", round(target_top, 4))

if button is None:
    # fall back: highest non-cube, non-target white object
    best_key = None
    for info in button_cands + target_cands:
        top = info["z95"] - table_z
        if top < 0.018 or top > 0.07 or info["ext"] > 0.12:
            continue
        if is_colorful(info):
            continue
        if any(math.hypot(info["x"] - t["x"], info["y"] - t["y"]) < 0.04 for t in (right_t, left_t)):
            continue
        if math.hypot(info["x"] - best_cube["x"], info["y"] - best_cube["y"]) < 0.03:
            continue
        if best_key is None or top > best_key:
            best_key = top
            button = info
    if button is not None:
        log("button fallback", short(button))

report["right_target"] = (round(right_t["x"], 3), round(right_t["y"], 3))
report["left_target"] = (round(left_t["x"], 3), round(left_t["y"], 3))

# ---------------------------------------------------------------- motion helpers
def ee_xyz():
    try:
        p = get_robot_state().end_effector_poses["primary"].position
        return (float(p[0]), float(p[1]), float(p[2]))
    except Exception:
        return None


EMB = state0.embodiment
grip_cmd = [1.0]
ended = [False]


def arm_cmd(q):
    try:
        return ArmCommand("joint_position", q, gripper_position=grip_cmd[0], embodiment=EMB)
    except Exception:
        return ArmCommand("joint_position", q, gripper_position=grip_cmd[0])


def tick(q):
    """One control tick toward joint target q; False once the episode is over."""
    if ended[0] or steps_used[0] >= STEP_BUDGET - 5:
        return False
    try:
        r = step(RobotAction(arms={"primary": arm_cmd(q)}))
    except Exception as exc:
        log("step error", exc)
        ended[0] = True
        return False
    steps_used[0] += 1
    try:
        if bool(r.terminated) or bool(r.truncated):
            log("episode ended at step", steps_used[0])
            ended[0] = True
            return False
    except Exception:
        pass
    return True


def go(pos, quat, label, tol=0.008, settle=3, extra=8):
    """Plan a joint path with the IK provider and stream it tick by tick.

    move_to_pose waits on a *joint-space* convergence check that this TCP-commanded adapter never
    satisfies (null-space drift), burning ~120 ticks per move; streaming the waypoints and checking the
    TCP position instead costs only the path length plus a short settle."""
    target = Pose((float(pos[0]), float(pos[1]), float(pos[2])), quat, base)
    if ended[0]:
        return False
    start = steps_used[0]
    plan = None
    try:
        plan = plan_motion(target)
    except Exception as exc:
        log("plan error", label, exc)
    wps = None
    if plan is not None:
        try:
            if plan.ok:
                wps = [[float(v) for v in row] for row in plan.trajectory.joint_positions]
        except Exception as exc:
            log("plan read error", label, exc)
    if not wps:
        err = ""
        try:
            err = str(plan.error)[:200]
        except Exception:
            pass
        log("plan failed", label, err, "- falling back to move_to_pose")
        try:
            res = move_to_pose(target, tolerance=0.05, max_steps=max(20, min(150, STEP_BUDGET - steps_used[0] - 10)))
            steps_used[0] += int(res.steps_executed)
        except Exception as exc:
            log("move_to_pose error", label, exc)
        ee = ee_xyz()
        log("move", label, "fallback ee", None if ee is None else [round(v, 3) for v in ee], "total", steps_used[0])
        return ee is not None and math.sqrt(sum((ee[i] - pos[i]) ** 2 for i in range(3))) < 3 * tol
    for q in wps:
        if not tick(q):
            break
    for k in range(settle):
        if not tick(wps[-1]):
            break
    ee = ee_xyz()
    err = 1.0 if ee is None else math.sqrt(sum((ee[i] - pos[i]) ** 2 for i in range(3)))
    k = 0
    while err > tol and k < extra and not ended[0]:
        tick(wps[-1])
        k += 1
        ee = ee_xyz()
        err = 1.0 if ee is None else math.sqrt(sum((ee[i] - pos[i]) ** 2 for i in range(3)))
    log("move", label, "wps", len(wps), "steps", steps_used[0] - start, "total", steps_used[0], "err",
        round(err, 4), "ee", None if ee is None else [round(v, 3) for v in ee])
    return err <= tol


def grip(action, label):
    try:
        if action == "close":
            res = close_gripper()
            grip_cmd[0] = 0.0
        else:
            res = open_gripper()
            grip_cmd[0] = 1.0
        n = int(res.steps_executed)
        steps_used[0] += n
        log("gripper", label, action, "ok", bool(res.ok), "steps", n, "total", steps_used[0], "value",
            gripper_value())
    except Exception as exc:
        log("gripper error", label, exc)


# ---------------------------------------------------------------- pick
LIFT = 0.15
SWING = 0.10
RELEASE = 0.05

cx, cy, ctop = cube_center(best_cube)
yaw_deg = cube_yaw_deg(best_cube)
delta = wrap45(yaw_deg - math.degrees(home_yaw))
grasp_q = qmul(qz(math.radians(delta)), home_q)
log("cube centre", round(cx, 4), round(cy, 4), "top", round(ctop, 4), "yaw", yaw_deg, "delta", delta)

held = False
attempt = 0
while attempt < 2 and not held:
    attempt += 1
    grasp_z = table_z + 0.5 * (ctop - table_z)
    grip("open", "pre-grasp")
    go((cx, cy, table_z + LIFT), grasp_q, "above cube", tol=0.015)
    go((cx, cy, grasp_z), grasp_q, "grasp descent", tol=0.01)
    grip("close", "grasp")
    go((cx, cy, table_z + LIFT), grasp_q, "lift", tol=0.015)
    gv = gripper_value()
    held = True
    if gv is not None and gv > 0.004:
        log("gripper reading suggests held", gv)
    else:
        # verify visually: is the cube still sitting at its original height?
        still_on_table = False
        lifted = False
        for cam in (FRONT, WRIST):
            for info in candidates(cam, color + " cube", max_count=4):
                if color_matches(info, color) is False:
                    continue
                if info["z90"] > ctop + 0.05:
                    lifted = True
                elif abs(info["z90"] - ctop) < 0.015 and info["ext"] < 0.09:
                    still_on_table = True
                    retry = info
        log("verify grasp: gripper", gv, "lifted", lifted, "still on table", still_on_table)
        if still_on_table and not lifted:
            held = False
            cx, cy, ctop = cube_center(retry)
            yaw_deg = cube_yaw_deg(retry)
            delta = wrap45(yaw_deg - math.degrees(home_yaw))
            grasp_q = qmul(qz(math.radians(delta)), home_q)
            log("regrasp at", round(cx, 4), round(cy, 4), "top", round(ctop, 4), "delta", delta)
report["grasp_attempts"] = attempt
report["held"] = held

# ---------------------------------------------------------------- swing (closed loop)
# Targets in this variant slide away (a few cm, along a table axis) when the held cube gets close,
# so every visit is: perceive -> move over -> wait a few ticks -> perceive again -> chase if it moved.
SWING_Z = table_z + 0.075
DETOUR_CLEAR = 0.075
known = {"left": (left_t["x"], left_t["y"]), "right": (right_t["x"], right_t["y"])}
OTHER = {"left": "right", "right": "left"}
visit_log = []


def seg_dist(px, py, ax, ay, bx, by):
    dx = bx - ax
    dy = by - ay
    L = dx * dx + dy * dy
    if L < 1e-9:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / L))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def hold(ticks):
    used = 0
    try:
        q = [float(v) for v in get_robot_state().joint_positions["primary"]]
    except Exception as exc:
        log("hold state error", exc)
        return 0
    for k in range(ticks):
        if not tick(q):
            break
        used += 1
    return used


def route(goal_xy, z, avoid, label):
    """Move to goal at height z; detour if the straight path would pass near any xy in avoid."""
    cur = ee_xyz()
    if cur is not None:
        for ax, ay in avoid:
            if math.hypot(cur[0] - ax, cur[1] - ay) < DETOUR_CLEAR:
                continue  # leaving this point, not passing it
            if seg_dist(ax, ay, cur[0], cur[1], goal_xy[0], goal_xy[1]) < DETOUR_CLEAR and \
                    math.hypot(goal_xy[0] - ax, goal_xy[1] - ay) > DETOUR_CLEAR:
                mx = (cur[0] + goal_xy[0]) / 2.0
                my = (cur[1] + goal_xy[1]) / 2.0
                ox = mx - ax
                oy = my - ay
                norm = math.hypot(ox, oy)
                if norm < 1e-6:
                    ox, oy, norm = 1.0, 0.0, 1.0
                wx = ax + ox / norm * (DETOUR_CLEAR + 0.04)
                wy = ay + oy / norm * (DETOUR_CLEAR + 0.04)
                go((wx, wy, z + 0.03), grasp_q, label + " detour", tol=0.03)
                break
    return go((goal_xy[0], goal_xy[1], z), grasp_q, label, tol=0.008)


def locate(side, ref):
    """Fresh estimate of the given side's target near ref, or None."""
    oref = known[OTHER[side]]
    found = []
    for cam in (FRONT, WRIST):
        for prompt in ("white round target", "round target disc"):
            for info in candidates(cam, prompt, max_count=5):
                low = [p for p in info["pts"] if p[2] < table_z + 0.015]
                if len(low) < 8:
                    continue
                d = describe(low, None)
                if d is None:
                    continue
                if d["ext"] < 0.015 or d["ext"] > 0.13:
                    continue
                x = d["x"]
                y = d["y"]
                if button is not None and math.hypot(x - button["x"], y - button["y"]) < 0.045:
                    continue
                dref = math.hypot(x - ref[0], y - ref[1])
                doth = math.hypot(x - oref[0], y - oref[1])
                if dref > 0.16 or doth < dref:
                    continue
                found.append({"x": x, "y": y, "score": info["score"], "cam": cam, "rgb": info["rgb"]})
    clusters = []
    for f in found:
        placed = False
        for cl in clusters:
            if math.hypot(f["x"] - cl["x"], f["y"] - cl["y"]) < 0.03:
                cl["m"].append(f)
                cl["x"] = sum(m["x"] for m in cl["m"]) / len(cl["m"])
                cl["y"] = sum(m["y"] for m in cl["m"]) / len(cl["m"])
                placed = True
                break
        if not placed:
            clusters.append({"x": f["x"], "y": f["y"], "m": [f]})
    best = None
    for cl in clusters:
        key = sum(m["score"] for m in cl["m"]) - 2.0 * math.hypot(cl["x"] - ref[0], cl["y"] - ref[1])
        cl["key"] = key
        if best is None or key > best["key"]:
            best = cl
    desc = [(round(cl["x"], 3), round(cl["y"], 3), len(cl["m"]), round(cl["key"], 2),
             [None if m["rgb"] is None else tuple(round(v, 2) for v in m["rgb"]) for m in cl["m"]][:2])
            for cl in clusters]
    log("locate", side, "ref", (round(ref[0], 3), round(ref[1], 3)), "clusters", desc)
    if best is None:
        return None
    red = False
    for m in best["m"]:
        if m["rgb"] is not None and m["rgb"][0] > 1.45 * max(m["rgb"][1], m["rgb"][2], 1.0):
            red = True
    return (best["x"], best["y"], red)


def visit(side, label):
    """A visit is done when the target under the cube shows its red 'reached' state, or when it
    stays put under the cube after one fine correction. A target that slid away is chased."""
    ref = known[side]
    got = locate(side, ref)
    tgt = ref if got is None else (got[0], got[1])
    corrected = False
    for it in range(8):
        if steps_used[0] > STEP_BUDGET - 40 or ended[0]:
            log("visit", label, "out of step budget")
            break
        route(tgt, SWING_Z, [known[OTHER[side]]], "%s it%d" % (label, it))
        hold(5)
        ee = ee_xyz()
        got = locate(side, tgt)
        if got is None:
            log("visit", label, "target hidden under the cube; accepting")
            known[side] = tgt
            visit_log.append((label, it, "hidden"))
            return True
        new = (got[0], got[1])
        d = math.hypot(new[0] - ee[0], new[1] - ee[1])
        moved = math.hypot(new[0] - tgt[0], new[1] - tgt[1])
        log("visit", label, "it", it, "ee", (round(ee[0], 3), round(ee[1], 3)), "target",
            (round(new[0], 3), round(new[1], 3)), "offset", round(d, 3), "moved", round(moved, 3), "red", got[2])
        if d < 0.035 and got[2]:
            known[side] = new
            visit_log.append((label, it, round(d, 3), "red"))
            return True
        if d < 0.03:
            if corrected:
                known[side] = new
                visit_log.append((label, it, round(d, 3), "still"))
                return True
            corrected = True
        tgt = new
    known[side] = tgt
    visit_log.append((label, "fail"))
    return False


order = [first_side, OTHER[first_side]]
for cycle in range(cycles):
    for side in order:
        visit(side, "%s %d" % (side, cycle + 1))
report["visits"] = visit_log

# ---------------------------------------------------------------- put down on free table
cur_ee = ee_xyz() or (cx, cy, table_z + LIFT)
go((cur_ee[0], cur_ee[1], table_z + LIFT), grasp_q, "lift before put-down", tol=0.02)
drop = None
for dx, dy in ((0.0, 0.0), (0.08, 0.0), (-0.08, 0.0), (0.0, 0.08), (0.0, -0.08)):
    px = cx + dx
    py = cy + dy
    if all(math.hypot(px - t[0], py - t[1]) > 0.08 for t in known.values()) and \
            (button is None or math.hypot(px - button["x"], py - button["y"]) > 0.09):
        drop = (px, py)
        break
if drop is None:
    drop = (cx, cy)
log("drop point", (round(drop[0], 3), round(drop[1], 3)))
route(drop, table_z + LIFT, list(known.values()), "to drop point")
go((drop[0], drop[1], table_z + RELEASE), grasp_q, "lower to table", tol=0.01)
grip("open", "release")
go((drop[0], drop[1], table_z + LIFT), grasp_q, "retreat", tol=0.02)

# ---------------------------------------------------------------- press button
if button is None:
    # re-look now that the scene is less cluttered
    for cam in CAMERAS:
        for prompt in ("button", "gray button", "push button", "white square base", "white box"):
            for info in candidates(cam, prompt):
                top = info["z95"] - table_z
                if 0.018 < top < 0.07 and info["ext"] < 0.12 and not is_colorful(info):
                    if all(math.hypot(info["x"] - t["x"], info["y"] - t["y"]) > 0.04 for t in (right_t, left_t)):
                        button = info
                        break
            if button is not None:
                break
        if button is not None:
            break
if button is None:
    for cam in (FRONT, WRIST):
        try:
            loc = localize_object("button", camera_name=cam, target_frame=base)
            if loc.ok and len(loc.point_cloud.points) >= 8:
                pts = [(float(p[0]), float(p[1]), float(p[2])) for p in loc.point_cloud.points]
                info = describe(pts, None)
                if info is not None:
                    info["score"] = 0.0
                    info["prompt"] = "localize button"
                    info["camera"] = cam
                    button = info
                    log("button from localize_object", short(button))
                    break
        except Exception as exc:
            log("localize button error", exc)
if button is None:
    raise ValueError("button not found")

btop = button["z95"]
cap_pts = [p for p in button["pts"] if p[2] > table_z + 0.6 * (btop - table_z)]
if len(cap_pts) >= 5:
    bx = median([p[0] for p in cap_pts])
    by = median([p[1] for p in cap_pts])
else:
    bx = button["x"]
    by = button["y"]
log("button centre", round(bx, 4), round(by, 4), "top", round(btop, 4), "cap pts", len(cap_pts))
report["button"] = (round(bx, 3), round(by, 3))

grip("close", "for button")
go((bx, by, table_z + LIFT), home_q, "above button", tol=0.015)
go((bx, by, btop + 0.03), home_q, "pre-press", tol=0.01)
go((bx, by, btop - 0.025), home_q, "press button", tol=0.01, settle=8, extra=0)
go((bx, by, table_z + LIFT), home_q, "release button", tol=0.03)

report["steps_used"] = steps_used[0]
log("done, steps used", steps_used[0])
result = report

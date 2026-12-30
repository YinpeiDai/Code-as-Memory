import math

report = {"log": []}
result = report


def log(*parts):
    text = " ".join(str(p) for p in parts)
    report["log"].append(text)
    print(text)


ctx = get_task_context()
report["language"] = ctx.language

state0 = get_robot_state()
base = state0.base_frame
WRIST = "wrist"
AGENT = "agentview"


def quantile(values, fraction):
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return 0.0
    return ordered[int((len(ordered) - 1) * fraction)]


def r3(v):
    return [round(float(x), 3) for x in v]


def cloud_points(cloud):
    return [(float(p[0]), float(p[1]), float(p[2])) for p in cloud.points]


def cloud_colors(cloud):
    try:
        cols = cloud.colors
        if cols is None:
            return None
        return [(float(c[0]), float(c[1]), float(c[2])) for c in cols]
    except Exception:
        return None


def project(cand, camera):
    try:
        return mask_to_point_cloud(cand, camera, target_frame=base)
    except Exception as exc:
        try:
            return mask_to_point_cloud(cand.mask, camera, target_frame=base)
        except Exception as exc2:
            log("project failed", exc, exc2)
            return None


def candidates(camera, prompt, limit=6, zband=None):
    out = []
    seg = segment_text(camera, prompt)
    if not seg.ok:
        log("SEG FAIL", camera, prompt, seg.error)
        return out
    for cand in seg.segmentations[:limit]:
        cloud = project(cand, camera)
        if cloud is None:
            continue
        pts = cloud_points(cloud)
        cols = cloud_colors(cloud)
        if zband is not None:
            keep = [i for i in range(len(pts)) if zband[0] < pts[i][2] < zband[1]]
            pts = [pts[i] for i in keep]
            if cols is not None and len(cols) >= len(keep):
                cols = [cols[i] for i in keep]
        if len(pts) < 15:
            continue
        info = {
            "prompt": prompt,
            "score": float(cand.score),
            "n": len(pts),
            "cx": quantile([p[0] for p in pts], 0.5),
            "cy": quantile([p[1] for p in pts], 0.5),
            "ztop": quantile([p[2] for p in pts], 0.95),
            "zlow": quantile([p[2] for p in pts], 0.05),
            "pts": pts,
        }
        if cols:
            info["rgb"] = [sum(c[i] for c in cols) / len(cols) for i in range(3)]
        out.append(info)
        log("CAND", camera, prompt, round(info["score"], 3), info["n"], round(info["cx"], 3), round(info["cy"], 3),
            round(info["zlow"], 3), round(info["ztop"], 3), r3(info.get("rgb", [0, 0, 0])))
    return out


def principal_axis(pts, floor_z):
    zt = quantile([p[2] for p in pts], 0.97)
    face = [p for p in pts if p[2] >= floor_z]
    if len(face) < 30:
        face = [p for p in pts if p[2] >= zt - 0.012]
    if len(face) < 8:
        face = pts
    n = len(face)
    mx = sum(p[0] for p in face) / n
    my = sum(p[1] for p in face) / n
    sxx = sum((p[0] - mx) ** 2 for p in face) / n
    syy = sum((p[1] - my) ** 2 for p in face) / n
    sxy = sum((p[0] - mx) * (p[1] - my) for p in face) / n
    ang = 0.5 * math.atan2(2.0 * sxy, sxx - syy)
    ca, sa = math.cos(ang), math.sin(ang)
    us = [(p[0] - mx) * ca + (p[1] - my) * sa for p in face]
    vs = [-(p[0] - mx) * sa + (p[1] - my) * ca for p in face]
    long_len = quantile(us, 0.97) - quantile(us, 0.03)
    short_len = quantile(vs, 0.97) - quantile(vs, 0.03)
    cu = 0.5 * (quantile(us, 0.97) + quantile(us, 0.03))
    cv = 0.5 * (quantile(vs, 0.97) + quantile(vs, 0.03))
    cx = mx + cu * ca - cv * sa
    cy = my + cu * sa + cv * ca
    near = [p[2] for p in face if math.hypot(p[0] - cx, p[1] - cy) < 0.02]
    zc = quantile(near, 0.9) if len(near) >= 10 else zt
    return {"ang": ang, "long": long_len, "short": short_len, "cx": cx, "cy": cy, "ztop": zt, "zc": zc, "face_n": n}


def down_pose(x, y, z, yaw):
    # top-down tool: R = Rz(yaw) @ Rx(180) -> wxyz = (0, cos(yaw/2), sin(yaw/2), 0); fingers close along R[:,1]
    return Pose((x, y, z), (0.0, math.cos(yaw / 2.0), math.sin(yaw / 2.0), 0.0), base)


def norm_yaw(a):
    while a > math.pi / 2:
        a -= math.pi
    while a < -math.pi / 2:
        a += math.pi
    return a


def ee_pos():
    return get_robot_state().end_effector_poses["primary"].position


def move(pose, label, tol=0.01, steps=300, retries=1):
    res = None
    for attempt in range(retries + 1):
        res = move_to_pose(pose, tolerance=tol, max_steps=steps)
        ee = ee_pos()
        err = math.sqrt(sum((float(ee[i]) - float(pose.position[i])) ** 2 for i in range(3)))
        code = None
        try:
            code = res.error.code if res.error is not None else None
        except Exception:
            code = None
        log("MOVE", label, attempt, res.ok, res.status, res.steps_executed, "target", r3(pose.position), "ee", r3(ee),
            "err", round(err, 4), code)
        if res.terminated or res.truncated:
            report["terminated"] = True
            return res
        if res.ok:
            return res
        if res.status != "timeout":
            return res
        if err < 0.01:
            return res
    return res


def wrist_offset():
    obs = get_observation()
    cam = obs.cameras[WRIST].camera_pose.position
    ee = ee_pos()
    return (float(cam[0]) - float(ee[0]), float(cam[1]) - float(ee[1]), float(cam[2]) - float(ee[2]))


def is_choc(info):
    rgb = info.get("rgb")
    if rgb is None:
        return None
    return rgb[0] > rgb[2]


# ---------------- Scene from agentview ----------------
plates = candidates(AGENT, "plate")
boxes = []
for prompt in ("chocolate pudding box", "cream cheese box", "box"):
    for c in candidates(AGENT, prompt):
        if c["n"] > 250:
            continue
        if c["zlow"] < -0.2:
            continue
        boxes.append(c)
good_plates = [p for p in plates if p["score"] >= 0.3]
if good_plates:
    table_guess = quantile([quantile([pt[2] for pt in p["pts"]], 0.5) for p in good_plates], 0.5)
else:
    table_guess = quantile([c["zlow"] for c in boxes], 0.5)
tall = [c for c in boxes if c["ztop"] > table_guess + 0.02 and c["score"] > 0.05]
if not tall:
    tall = boxes
if not tall:
    raise ValueError("objects not found in agentview")
choc_like = [c for c in tall if is_choc(c)]
cream_like = [c for c in tall if is_choc(c) is False]
picks = []
if choc_like:
    picks.append(max(choc_like, key=lambda c: c["score"]))
if cream_like:
    picks.append(max(cream_like, key=lambda c: c["score"]))
if not picks:
    picks = [max(tall, key=lambda c: c["score"])]
obj_cx = sum(c["cx"] for c in picks) / len(picks)
obj_cy = sum(c["cy"] for c in picks) / len(picks)
choc0 = picks[0]
cream0 = picks[-1]
log("AGENT OBJ", round(obj_cx, 3), round(obj_cy, 3), len(tall), len(choc_like), len(cream_like))

plate_list = []
for p in sorted(plates, key=lambda c: -c["score"]):
    if p["score"] < 0.3:
        continue
    dup = False
    for q in plate_list:
        if math.hypot(p["cx"] - q["cx"], p["cy"] - q["cy"]) < 0.05:
            dup = True
    if not dup:
        plate_list.append(p)
for p in plate_list:
    p["dobj"] = math.hypot(p["cx"] - obj_cx, p["cy"] - obj_cy)
    p["zmed"] = quantile([pt[2] for pt in p["pts"]], 0.5)
plate_list.sort(key=lambda p: p["dobj"])
log("PLATES", [(round(p["cx"], 3), round(p["cy"], 3), round(p["zmed"], 3), round(p["dobj"], 3), round(p["score"], 2))
               for p in plate_list])
if len(plate_list) < 1 or plate_list[-1]["dobj"] < 0.08:
    raise ValueError("target plate not found")
target_plate = plate_list[-1]
plate_z = target_plate["zmed"]
log("TARGET PLATE", round(target_plate["cx"], 3), round(target_plate["cy"], 3), "plate_z", round(plate_z, 3))
report["target_plate"] = [target_plate["cx"], target_plate["cy"], plate_z]
tp_pts = target_plate["pts"]
plate_r = 0.25 * ((quantile([p[0] for p in tp_pts], 0.97) - quantile([p[0] for p in tp_pts], 0.03)) +
                  (quantile([p[1] for p in tp_pts], 0.97) - quantile([p[1] for p in tp_pts], 0.03)))
plate_r = min(max(plate_r, 0.04), 0.08)
ON_R = 0.75 * plate_r
log("PLATE RADIUS", round(plate_r, 3), "on_r", round(ON_R, 3))
src_plate = plate_list[0] if len(plate_list) > 1 else None
table_z = min(p["zlow"] for p in plate_list)
table_z = min(max(table_z, plate_z - 0.012), plate_z)
log("TABLE Z", round(table_z, 3))
ZBAND = (plate_z - 0.03, plate_z + 0.15)

open_gripper()

# ---------------- High wrist look at plate1 ----------------
move(down_pose(obj_cx, obj_cy, plate_z + 0.20, 0.0), "hover_high", tol=0.015)
off = wrist_offset()
log("WRIST OFFSET", r3(off))
hover_x = obj_cx - off[0]
hover_y = obj_cy - off[1]
move(down_pose(hover_x, hover_y, plate_z + 0.20, 0.0), "hover_center", tol=0.015)

PROMPTS = {
    "chocolate": ["chocolate pudding box", "brown box", "chocolate box"],
    "cream": ["cream cheese box", "blue box", "white and blue box"],
}
WANT_CHOC = {"chocolate": True, "cream": False}


SEEN = []


def wrist_locate(name, near_x, near_y, radius):
    best = None
    while SEEN:
        SEEN.pop()
    for prompt in PROMPTS[name]:
        for c in candidates(WRIST, prompt, zband=ZBAND):
            SEEN.append(c)
            colour = is_choc(c)
            if colour is not None and colour != WANT_CHOC[name]:
                continue
            if math.hypot(c["cx"] - near_x, c["cy"] - near_y) > radius:
                continue
            if c["n"] < 30:
                continue
            if best is None or c["score"] > best["score"]:
                best = c
        if best is not None:
            return best
    return None


def finger_offset(chosen, geo, grasp_z):
    # shift the grasp along the closing axis so neither open finger lands on a neighbour
    ca, sa = math.cos(geo["ang"]), math.sin(geo["ang"])
    obstacles = []
    for c in SEEN:
        if c is chosen:
            continue
        if math.hypot(c["cx"] - chosen["cx"], c["cy"] - chosen["cy"]) < 0.03:
            continue
        if c["n"] > 3000:
            continue
        for p in c["pts"]:
            if p[2] < max(grasp_z - 0.012, plate_z + 0.012):
                continue
            dx, dy = p[0] - geo["cx"], p[1] - geo["cy"]
            t = dx * ca + dy * sa
            sc = -dx * sa + dy * ca
            if abs(t) < 0.03 and abs(sc) < 0.08:
                obstacles.append((t, sc))
    half_room = max(0.0, 0.5 * (0.08 - geo["short"]) - 0.006)
    best = None
    for k in range(-4, 5):
        d = 0.004 * k
        if abs(d) > half_room + 1e-9:
            continue
        hits = 0
        for t, sc in obstacles:
            if abs(t) < 0.016 and (abs(sc - (d + 0.045)) < 0.01 or abs(sc - (d - 0.045)) < 0.01):
                hits += 1
        key = (hits, abs(d))
        if best is None or key < best[0]:
            best = (key, d)
    if best is None:
        return 0.0, 0, len(obstacles)
    return best[1], best[0][0], len(obstacles)


coarse = {}
for name in ("chocolate", "cream"):
    f0 = wrist_locate(name, obj_cx, obj_cy, 0.15)
    if f0 is None:
        f0 = choc0 if name == "chocolate" else cream0
        log("coarse fallback agentview", name)
    coarse[name] = (f0["cx"], f0["cy"])
    log("COARSE", name, r3(coarse[name]))



def terminated():
    return bool(report.get("terminated"))


def inspect(name, x, y, z, radius, label):
    off = wrist_offset()
    move(down_pose(x - off[0], y - off[1], z, 0.0), label + "_" + name, tol=0.012)
    if terminated():
        return None
    return wrist_locate(name, x, y, radius)


def find(name, guesses):
    for g in guesses:
        f = inspect(name, g[0], g[1], g[2], g[3], g[4])
        if f is not None or terminated():
            return f
        log("not found at", g[4], r3(g[:2]))
    return None


def plate_dist(x, y):
    return math.hypot(x - target_plate["cx"], y - target_plate["cy"])


def try_pick(name, found, attempt):
    geo = principal_axis(found["pts"], plate_z + 0.012)
    yaw = norm_yaw(geo["ang"])
    log("OBJ", name, attempt, "n", found["n"], "ztop", round(geo["ztop"], 3), "zc", round(geo["zc"], 3), "axis_deg",
        round(math.degrees(geo["ang"]), 1), "long", round(geo["long"], 3), "short", round(geo["short"], 3),
        "center", round(geo["cx"], 3), round(geo["cy"], 3))
    report[name + "_" + str(attempt)] = {"ztop": geo["ztop"], "yaw_deg": math.degrees(yaw), "long": geo["long"],
                                         "short": geo["short"], "center": [geo["cx"], geo["cy"]]}
    fx, fy, ztop = geo["cx"], geo["cy"], geo["ztop"]
    top_c = min(geo["zc"], ztop)
    grasp_z = max(top_c - 0.025, table_z + 0.5 * (top_c - table_z), table_z + 0.009)
    grasp_z = max(grasp_z - 0.006 * attempt, table_z + 0.009)
    log("GRASP Z", name, round(grasp_z, 3), "top", round(top_c, 3), "table", round(table_z, 3))
    d, hits, nobs = finger_offset(found, geo, grasp_z)
    fx = fx - d * math.sin(geo["ang"])
    fy = fy + d * math.cos(geo["ang"])
    log("FINGER OFFSET", name, round(d, 3), "hits", hits, "obstacle_pts", nobs)
    pre = move(down_pose(fx, fy, ztop + 0.10, yaw), "pregrasp_" + name, tol=0.01)
    if not pre.ok and pre.status != "timeout" and not terminated():
        alt = yaw - math.pi if yaw > 0 else yaw + math.pi
        pre2 = move(down_pose(fx, fy, ztop + 0.10, alt), "pregrasp_alt_" + name, tol=0.01)
        if pre2.ok or pre2.status == "timeout":
            yaw = alt
    move(down_pose(fx, fy, grasp_z, yaw), "grasp_" + name, tol=0.008)
    cg = close_gripper()
    gp = float(get_robot_state().gripper_positions["primary"])
    log("CLOSE", name, cg.ok, cg.status, cg.steps_executed, "gripper", round(gp, 3))
    lift_z = ztop + 0.10
    move(down_pose(fx, fy, lift_z, yaw), "lift_" + name, tol=0.015)
    gp2 = float(get_robot_state().gripper_positions["primary"])
    log("AFTER LIFT gripper", round(gp2, 3))
    return {"held": gp2 > 0.12, "grasp_z": grasp_z, "lift_z": lift_z, "x": fx, "y": fy}


placed = []
place_xy = {"chocolate": (target_plate["cx"], target_plate["cy"] - 0.022),
            "cream": (target_plate["cx"], target_plate["cy"] + 0.022)}
HIGH = plate_z + 0.20
LOW = plate_z + 0.15
for name in ("chocolate", "cream"):
    if terminated():
        break
    guess = coarse[name]
    done = False
    for attempt in range(4):
        if terminated():
            break
        guesses = [(guess[0], guess[1], LOW, 0.08, "inspect"), (guess[0], guess[1], HIGH, 0.18, "search")]
        if src_plate is not None:
            guesses.append((src_plate["cx"], src_plate["cy"], HIGH, 0.2, "search_src"))
        guesses.append((target_plate["cx"], target_plate["cy"], HIGH, 0.2, "search_dst"))
        found = find(name, guesses)
        if found is None:
            log("object lost", name)
            break
        if plate_dist(found["cx"], found["cy"]) < ON_R:
            log("ALREADY ON TARGET", name, r3([found["cx"], found["cy"]]))
            done = True
            break
        pk = try_pick(name, found, attempt)
        if terminated():
            break
        if not pk["held"]:
            log("GRASP MISSED", name)
            open_gripper()
            guess = (found["cx"], found["cy"])
            continue
        tx, ty = place_xy[name]
        move(down_pose(tx, ty, pk["lift_z"], 0.0), "transit_" + name, tol=0.015)
        if terminated():
            done = True
            break
        gp3 = float(get_robot_state().gripper_positions["primary"])
        log("AFTER TRANSIT gripper", round(gp3, 3))
        if gp3 < 0.12:
            log("DROPPED IN TRANSIT", name)
            open_gripper()
            guess = (0.5 * (pk["x"] + tx), 0.5 * (pk["y"] + ty))
            continue
        release_z = plate_z + (pk["grasp_z"] - plate_z) + 0.02
        move(down_pose(tx, ty, release_z, 0.0), "lower_" + name, tol=0.01)
        if terminated():
            done = True
            break
        og = open_gripper()
        log("OPEN", og.ok, og.status, og.steps_executed)
        move(down_pose(tx, ty, pk["lift_z"], 0.0), "retreat_" + name, tol=0.02, retries=0)
        if terminated():
            done = True
            break
        chk = inspect(name, target_plate["cx"], target_plate["cy"], LOW, 0.12, "verify")
        if terminated():
            done = True
            break
        if chk is not None and plate_dist(chk["cx"], chk["cy"]) < ON_R:
            log("VERIFIED ON PLATE", name, r3([chk["cx"], chk["cy"]]), "dist", round(plate_dist(chk["cx"], chk["cy"]), 3))
            done = True
            if name == "chocolate":
                vx = target_plate["cx"] - chk["cx"]
                vy = target_plate["cy"] - chk["cy"]
                nv = math.hypot(vx, vy)
                if nv > 0.008:
                    place_xy["cream"] = (target_plate["cx"] + 0.022 * vx / nv, target_plate["cy"] + 0.022 * vy / nv)
                    log("CREAM SPOT", r3(place_xy["cream"]))
            break
        if chk is not None:
            log("NOT ON PLATE", name, r3([chk["cx"], chk["cy"]]))
            guess = (chk["cx"], chk["cy"])
        else:
            log("VERIFY: not seen near target", name)
            guess = (tx, ty)
    if done:
        placed.append(name)
    else:
        log("giving up on", name)

if not terminated():
    st = get_robot_state()
    for tick in range(10):
        try:
            sr = step(RobotAction(arms={"primary": ArmCommand("joint_position", st.joint_positions["primary"],
                                                              gripper_position=1.0)}))
            if sr.terminated or sr.truncated:
                break
        except Exception as exc:
            log("settle step failed", exc)
            break

report["placed"] = placed
result = report

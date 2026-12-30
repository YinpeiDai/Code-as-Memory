import math

report = {"stages": []}


LOG = []


def log(*args):
    line = " ".join(str(a) for a in args)
    LOG.append(line[:400])
    print(line)


def quantile(values, fraction):
    ordered = sorted(float(v) for v in values)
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


def qnorm(q):
    n = math.sqrt(sum(c * c for c in q))
    return tuple(c / n for c in q)


def local_rot(q, axis, angle_rad):
    h = angle_rad / 2.0
    s = math.sin(h)
    r = (math.cos(h), axis[0] * s, axis[1] * s, axis[2] * s)
    return qnorm(qmul(q, r))


def qangle(a, b):
    d = abs(sum(x * y for x, y in zip(a, b)))
    d = min(1.0, d)
    return 2.0 * math.acos(d)


state0 = get_robot_state()
base_frame = state0.base_frame
embodiment = state0.embodiment
ctx = get_task_context()
report["language"] = ctx.language
log("LANGUAGE:", ctx.language)
home_pose = state0.end_effector_poses["primary"]
down_q = tuple(float(c) for c in home_pose.quaternion_wxyz)
log("HOME EE", [round(float(v), 3) for v in home_pose.position], down_q)

ticks_used = [0]
episode_done = [False]


def make_action(joints, gripper):
    cmd = ArmCommand("joint_position", list(joints), gripper_position=gripper, embodiment=embodiment)
    try:
        return RobotAction(arms={"primary": cmd}, embodiment=embodiment)
    except Exception:
        return RobotAction(arms={"primary": cmd})


def ee_now():
    ee = get_robot_state().end_effector_poses["primary"]
    return tuple(float(v) for v in ee.position), tuple(float(v) for v in ee.quaternion_wxyz)


def servo(name, pos, quat, gripper, pos_tol=0.006, ang_tol=0.05, max_ticks=150, min_ticks=0, settle=False, still_tol=0.0008):
    """Command one IK solution of the target tool pose every tick until the measured tool
    pose is within tolerance (the native controller tracks tool pose, not joints)."""
    if episode_done[0]:
        return False
    pos = tuple(float(v) for v in pos)
    quat = qnorm(tuple(float(v) for v in quat))
    seed = list(get_robot_state().joint_positions["primary"])
    ik = solve_ik(Pose(pos, quat, base_frame), seed_joints=seed)
    if not ik.ok:
        ik = solve_ik(Pose(pos, quat, base_frame))
    if not ik.ok:
        log("SERVO", name, "IK failed", ik.error)
        report["stages"].append((name, "ik_fail"))
        return False
    target = list(ik.joint_positions)
    n = 0
    perr = 1.0
    aerr = 1.0
    last_p = None
    moved = 1.0
    for tick in range(max_ticks):
        r = step(make_action(target, gripper))
        n += 1
        if not r.ok:
            log("SERVO", name, "step error", r.error)
        if r.terminated or r.truncated:
            log("SERVO", name, "episode terminated at tick", tick, "terminated", r.terminated, "truncated", r.truncated)
            episode_done[0] = True
            break
        p, q = ee_now()
        perr = math.sqrt(sum((a - b) ** 2 for a, b in zip(p, pos)))
        aerr = qangle(q, quat)
        if last_p is not None:
            moved = math.sqrt(sum((a - b) ** 2 for a, b in zip(p, last_p)))
        last_p = p
        if n >= min_ticks and perr < pos_tol and aerr < ang_tol and ((not settle) or moved < still_tol):
            break
    ticks_used[0] += n
    log("SERVO", name, "ticks", n, "perr", round(perr, 4), "aerr_deg", round(math.degrees(aerr), 2),
        "moved", round(moved, 4), "target", [round(v, 3) for v in pos], "total_ticks", ticks_used[0])
    report["stages"].append((name, n, round(perr, 4)))
    return perr < pos_tol * 2 and aerr < ang_tol * 2


def hold(name, ticks, gripper):
    if episode_done[0]:
        return
    joints = list(get_robot_state().joint_positions["primary"])
    for tick in range(ticks):
        r = step(make_action(joints, gripper))
        ticks_used[0] += 1
        if r.terminated or r.truncated:
            log("HOLD", name, "episode terminated at tick", tick)
            episode_done[0] = True
            return


def gripper_act(name, close):
    if episode_done[0]:
        return
    res = close_gripper() if close else open_gripper()
    try:
        ticks_used[0] += int(res.steps_executed)
        if res.terminated or res.truncated:
            episode_done[0] = True
    except Exception:
        pass
    log("GRIPPER", name, res.ok, res.status, res.steps_executed, get_robot_state().gripper_positions)


# ---------------- Perception helpers ----------------
def cloud_points(cand, camera="agentview"):
    pc = mask_to_point_cloud(cand, camera, target_frame=base_frame)
    return pc, [(float(p[0]), float(p[1]), float(p[2])) for p in pc.points]


def top_center(pts, band=0.012):
    ztop = quantile([p[2] for p in pts], 0.95)
    top = [p for p in pts if p[2] >= ztop - band]
    if len(top) < 5:
        top = pts
    return (quantile([p[0] for p in top], 0.5), quantile([p[1] for p in top], 0.5), ztop)


def solve3(m, v):
    # Cramer's rule for 3x3
    def det(a):
        return (a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
                - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
                + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]))
    d = det(m)
    if abs(d) < 1e-12:
        return None
    out = []
    for col in range(3):
        mm = [list(row) for row in m]
        for row in range(3):
            mm[row][col] = v[row]
        out.append(det(mm) / d)
    return out


def circle_center(pts, iters=5, margin=0.01):
    """Algebraic (Kasa) circle fit in xy with outlier trimming: drops the handle."""
    sel = [(p[0], p[1]) for p in pts]
    cx = quantile([s[0] for s in sel], 0.5)
    cy = quantile([s[1] for s in sel], 0.5)
    radius = None
    for it in range(iters):
        if len(sel) < 10:
            break
        sxx = sxy = syy = sx = sy = 0.0
        bx = by = b1 = 0.0
        n = float(len(sel))
        for (x, y) in sel:
            r2 = x * x + y * y
            sxx += 4 * x * x
            sxy += 4 * x * y
            syy += 4 * y * y
            sx += 2 * x
            sy += 2 * y
            bx += 2 * x * r2
            by += 2 * y * r2
            b1 += r2
        m = [[sxx, sxy, sx], [sxy, syy, sy], [sx, sy, n]]
        sol = solve3(m, [bx, by, b1])
        if sol is None:
            break
        cx, cy = sol[0], sol[1]
        r2 = sol[2] + cx * cx + cy * cy
        if r2 <= 0:
            break
        radius = math.sqrt(r2)
        sel = [s for s in sel if math.sqrt((s[0] - cx) ** 2 + (s[1] - cy) ** 2) < radius + margin]
    return cx, cy, radius


def collect(prompts, camera="agentview", per_prompt=5):
    cands = []
    for prompt in prompts:
        found = segment_text(camera, prompt)
        if not found.ok:
            log("SEG", prompt, "failed", found.error)
            continue
        for cand in found.segmentations[:per_prompt]:
            pc, pts = cloud_points(cand, camera)
            if len(pts) < 12:
                continue
            zs = [p[2] for p in pts]
            z05 = quantile(zs, 0.05)
            z95 = quantile(zs, 0.95)
            tc = top_center(pts)
            entry = {"prompt": prompt, "score": float(cand.score), "cand": cand, "pc": pc, "pts": pts,
                     "n": len(pts), "z05": z05, "z95": z95, "height": z95 - z05, "top": tc}
            log("CAND", prompt, "score", round(entry["score"], 4), "n", len(pts), "top",
                [round(v, 3) for v in tc], "height", round(entry["height"], 3),
                "box", [round(float(v)) for v in cand.box_xyxy] if cand.box_xyxy is not None else None)
            cands.append(entry)
    return cands


# Pan first: it is large and reliably segmented.
pan_cands = collect(("frying pan", "frypan", "black frying pan"))
pan_cands = [c for c in pan_cands if c["n"] >= 40]
if not pan_cands:
    raise ValueError("pan not found")
pan = max(pan_cands, key=lambda c: c["score"])
pcx, pcy, prad = circle_center(pan["pts"])
if prad is None or prad > 0.2 or prad < 0.03:
    pcx, pcy = quantile([p[0] for p in pan["pts"]], 0.5), quantile([p[1] for p in pan["pts"]], 0.5)
    prad = 0.08
table_z = pan["z05"]
pan_top_z = quantile([p[2] for p in pan["pts"]], 0.9)
log("PAN center", round(pcx, 3), round(pcy, 3), "radius", prad, "table_z", round(table_z, 3), "pan_top", round(pan_top_z, 3))
report["pan"] = (pcx, pcy, prad, table_z)

small_raw = collect(("butter", "butter box", "tomato sauce bottle", "sauce bottle", "bottle"))


def plausible(c):
    tx, ty, tz = c["top"]
    if math.sqrt((tx - pcx) ** 2 + (ty - pcy) ** 2) < prad + 0.03:
        return False
    if tz > table_z + 0.25 or tz < table_z + 0.005:
        return False
    if c["height"] > 0.2:
        return False
    return True


# Drainer: large container, found first so its pixels can be excluded from small-object candidates.
drainer = None
dr = collect(("bowl drainer", "dish rack", "metal basket"), per_prompt=3)
dr = [c for c in dr if c["n"] >= 150 and math.sqrt((c["top"][0] - pcx) ** 2 + (c["top"][1] - pcy) ** 2) > prad + 0.02
      and c["top"][2] < table_z + 0.3]
if dr:
    drainer = max(dr, key=lambda c: c["score"])
    dcx, dcy, drad = circle_center(drainer["pts"], margin=0.02)
    if drad is None or drad > 0.25:
        dcx = quantile([p[0] for p in drainer["pts"]], 0.5)
        dcy = quantile([p[1] for p in drainer["pts"]], 0.5)
        drad = 0.08
    log("DRAINER center", round(dcx, 3), round(dcy, 3), "radius", round(drad, 3), "top", round(drainer["z95"], 3))


def in_drainer(xy, margin=0.02):
    if drainer is None:
        return False
    return math.sqrt((xy[0] - dcx) ** 2 + (xy[1] - dcy) ** 2) < drad + margin


def group_candidates(cands):
    groups = []
    for c in cands:
        placed = False
        for g in groups:
            gx, gy = g["xy"]
            if math.sqrt((c["top"][0] - gx) ** 2 + (c["top"][1] - gy) ** 2) < 0.03:
                g["members"].append(c)
                placed = True
                break
        if not placed:
            groups.append({"xy": (c["top"][0], c["top"][1]), "members": [c]})
    for g in groups:
        ms = g["members"]
        g["height"] = quantile([m["z95"] for m in ms], 0.5) - table_z
        g["butter_score"] = sum(m["score"] for m in ms if "butter" in m["prompt"])
        g["bottle_score"] = sum(m["score"] for m in ms if "bottle" in m["prompt"])
        g["max_n"] = max(m["n"] for m in ms)
        log("GROUP xy", [round(v, 3) for v in g["xy"]], "height_above_table", round(g["height"], 3),
            "butter_score", round(g["butter_score"], 4), "bottle_score", round(g["bottle_score"], 4),
            "members", len(ms), "max_n", g["max_n"], "in_drainer", in_drainer(g["xy"]))
    return groups


small = [c for c in small_raw if plausible(c) and not in_drainer(c["top"])]
groups = group_candidates(small)

# The two best-supported small objects are the butter and the bottle; of the two, the butter is the
# shorter one (relative comparison of observed heights, no absolute size assumed).
groups = [g for g in groups if g["height"] > 0.003]
if not groups:
    raise ValueError("no small objects found")
ranked = sorted(groups, key=lambda g: -(g["butter_score"] + g["bottle_score"]))
if len(ranked) >= 2:
    first, second = ranked[0], ranked[1]
    shorter, taller = (first, second) if first["height"] < second["height"] else (second, first)
    if taller["height"] > 1.5 * shorter["height"]:
        butter_g, bottle_g = shorter, taller
    else:
        log("WARN heights not separable; using prompt scores")
        butter_g = max(ranked[:2], key=lambda g: g["butter_score"] - g["bottle_score"])
        bottle_g = second if butter_g is first else first
else:
    log("WARN only one small object group")
    butter_g = bottle_g = ranked[0]
report["butter_height"] = butter_g["height"]
report["bottle_height"] = bottle_g["height"]


def object_top(g, band):
    pts = []
    for m in g["members"]:
        pts.extend(m["pts"])
    return top_center(pts, band=band)


butter_top = object_top(butter_g, 0.012)
butter_height = max(0.01, butter_top[2] - table_z)
bottle_top = object_top(bottle_g, 0.01)
log("BUTTER", [round(v, 3) for v in butter_top], "BOTTLE", [round(v, 3) for v in bottle_top])
report["butter_top"] = butter_top
report["bottle_top"] = bottle_top

release_z = pan_top_z + 0.07
transit_z = max(butter_top[2] + 0.18, release_z + 0.08, bottle_top[2] + 0.12)
EMPTY_GRIP = 0.12   # normalized jaw reading below which the jaw closed on nothing


def grip_reading():
    try:
        return float(get_robot_state().gripper_positions["primary"])
    except Exception:
        return -1.0


def pick(name, top, depth, lift_z):
    """Top-down pick at `depth` below the observed top; returns True if the jaw holds something."""
    x, y, z = top
    gripper_act(name + "_open", False)
    servo(name + "_pre_high", (x, y, transit_z), down_q, 1.0, pos_tol=0.01, max_ticks=200)
    servo(name + "_pre", (x, y, z + 0.06), down_q, 1.0, pos_tol=0.006, max_ticks=100)
    servo(name + "_grasp", (x, y, z - depth), down_q, 1.0, pos_tol=0.004, max_ticks=100, settle=True)
    gripper_act(name + "_close", True)
    servo(name + "_lift", (x, y, lift_z), down_q, 0.0, pos_tol=0.01, max_ticks=150)
    g = grip_reading()
    held = g > EMPTY_GRIP
    log("PICK", name, "grip", round(g, 3), "held", held)
    return held


def place_butter_in_pan():
    servo("pan_above", (pcx, pcy, transit_z), down_q, 0.0, pos_tol=0.008, max_ticks=200)
    servo("pan_release", (pcx, pcy, release_z), down_q, 0.0, pos_tol=0.005, max_ticks=120, settle=True)
    gripper_act("release_butter", False)
    hold("settle_butter", 15, 1.0)
    servo("pan_retreat", (pcx, pcy, transit_z), down_q, 1.0, pos_tol=0.01, max_ticks=100)


def find_butter_outside_pan():
    """Returns a butter top outside the pan if the butter is visibly not in the pan, else None."""
    cands = collect(("butter", "butter box"), per_prompt=5)
    inside = False
    outside = []
    for c in cands:
        if c["top"][2] > table_z + 2.0 * butter_height + 0.015 or c["top"][2] < table_z + 0.003:
            continue
        if in_drainer(c["top"]):
            continue
        d_pan = math.sqrt((c["top"][0] - pcx) ** 2 + (c["top"][1] - pcy) ** 2)
        d_bottle = math.sqrt((c["top"][0] - bottle_top[0]) ** 2 + (c["top"][1] - bottle_top[1]) ** 2)
        if d_pan < prad + 0.03:
            inside = True
        elif d_pan > prad + 0.04 and d_bottle > 0.04:
            outside.append(c)
    log("BUTTER CHECK inside", inside, "outside candidates", len(outside))
    if inside or not outside:
        return None
    best = max(outside, key=lambda c: c["score"])
    return best["top"]


# ---------------- Butter -> pan ----------------
for attempt in range(2):
    if episode_done[0]:
        break
    held = pick("butter%d" % attempt, butter_top, 0.012, transit_z)
    if held:
        break
    log("butter grasp missed; re-localizing")
    servo("butter_clear", (butter_top[0], butter_top[1], transit_z), down_q, 1.0, pos_tol=0.01, max_ticks=60)
    again = find_butter_outside_pan()
    if again is not None:
        butter_top = again
place_butter_in_pan()

# Move away (over the bottle) so the pan is unoccluded, then verify the butter stayed in the pan.
ox, oy, oz = bottle_top
servo("bottle_pre_high", (ox, oy, transit_z), down_q, 1.0, pos_tol=0.01, max_ticks=200)
if not episode_done[0]:
    stray = find_butter_outside_pan()
    if stray is not None:
        log("BUTTER outside pan at", [round(v, 3) for v in stray], "-> retry")
        if pick("butter_retry", stray, 0.012, transit_z):
            place_butter_in_pan()
        servo("bottle_pre_high2", (ox, oy, transit_z), down_q, 1.0, pos_tol=0.01, max_ticks=200)

# ---------------- Bottle ----------------
pour_z = table_z + 0.33
held = False
for attempt in range(2):
    if episode_done[0]:
        break
    held = pick("bottle%d" % attempt, bottle_top, 0.03, pour_z)
    if held:
        break
    log("bottle grasp missed; re-localizing")
    cands = collect(("tomato sauce bottle", "bottle"), per_prompt=5)
    cands = [c for c in cands if plausible(c) and not in_drainer(c["top"]) and c["height"] > 0.6 * bottle_g["height"]]
    if cands:
        bottle_top = max(cands, key=lambda c: c["score"])["top"]

servo("pour_above", (pcx, pcy, pour_z), down_q, 0.0, pos_tol=0.008, max_ticks=200, settle=True)

tilt_q = local_rot(down_q, (0.0, 1.0, 0.0), math.radians(50.0))
for pour_index in range(2):
    servo("pour_tilt_%d" % pour_index, (pcx, pcy, pour_z), tilt_q, 0.0, pos_tol=0.01, ang_tol=0.06, max_ticks=120)
    hold("pour_hold_%d" % pour_index, 50, 0.0)
    servo("pour_untilt_%d" % pour_index, (pcx, pcy, pour_z), down_q, 0.0, pos_tol=0.01, ang_tol=0.06, max_ticks=120)
    hold("pour_rest_%d" % pour_index, 10, 0.0)

# ---------------- Bottle -> drainer (only reached if the episode did not already end) ----------------
if drainer is not None and not episode_done[0]:
    dz = drainer["z95"]
    servo("drainer_above", (dcx, dcy, dz + 0.15), down_q, 0.0, pos_tol=0.01, max_ticks=200)
    servo("drainer_lower", (dcx, dcy, dz + 0.07), down_q, 0.0, pos_tol=0.01, max_ticks=100, settle=True)
    gripper_act("release_bottle", False)
    hold("settle_bottle", 10, 1.0)

report["ticks_used"] = ticks_used[0]
report["episode_done"] = episode_done[0]
report["log"] = LOG
result = report

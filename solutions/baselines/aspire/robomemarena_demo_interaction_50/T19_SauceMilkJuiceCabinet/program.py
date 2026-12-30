# v10: provenance clean-up — no assumed object height anywhere: an implausible measured top falls
# back to the perceived coarse top or triggers a re-detection instead of a fixed height guess.
# v09: re-centre the wrist over an off-centre detection and re-detect (partial masks at the image
# edge gave a wrong grasp point); latest wrist sighting of each object reused for retries; 3 attempts.
# v08: IK recovery (re-seed from home joints, then go_home) after the OSC drove joint 4 to its limit;
# placement spots biased toward the robot and lower transit to reduce reach.
# v07: yaw candidates back to face-aligned {0, 90, principal axes}; clearance (finger-footprint hits)
# decides, width only vetoes > 3.7 cm half-width (v06's relative-width rule forced colliding yaws);
# wrist points capped below cabinet top + 0.2 m (gripper points polluted an object's top).
# v06: grasp yaw width measured only near the object centre at grasp height (mask bleed made
# 90 deg look too wide), round objects may take any yaw, stalled descent retries next-best yaw.
# v05: never skip an object: wrist-camera survey above the source cabinet when agentview misses it;
# the wrist joint assignment is trusted over the agentview coarse estimate.
# v04: v03 without `del` (rejected by the sandbox).
# v03: joint (permutation) name->object assignment maximising total score (SAM3 barely separates
# the two cartons), 2 prompts per object, initial scan reused as coarse position (fewer ~10 s SAM calls),
# slightly deeper grasp to limit carton slip.
# v02: (a) own step loop over plan_motion waypoints with an EE-position convergence check
# (move_to_pose's inner execute_trajectory ignores tolerance/max_steps and idles ~120 steps),
# (b) physical-object clustering by point-footprint overlap (duplicate masks of one object were
# being counted as neighbours / competing objects), (c) yaw restricted to face-aligned grasps,
# (d) missed-grasp detection from the gripper width with a retry.
import math

TRANSIT_ABOVE_TOP = 0.22
PRE_GRASP_ABOVE = 0.07
GRASP_BELOW_TOP = 0.038
RELEASE_CLEARANCE = 0.025
GRID = 0.01

report = {"log": []}


def log(*parts):
    text = " ".join(str(p) for p in parts)
    print(text)
    report["log"].append(text)


def quantile(values, fraction):
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return None
    return ordered[int((len(ordered) - 1) * fraction)]


def rnd(seq, nd=3):
    return [round(float(v), nd) for v in seq]


def down_quat(yaw):
    return (0.0, math.cos(yaw / 2.0), math.sin(yaw / 2.0), 0.0)


rs0 = get_robot_state()
base_frame = rs0.base_frame
embodiment = rs0.embodiment
language = get_task_context().language
report["task"] = language
log("language:", language)
state = {"terminal": False, "yaw": 0.0, "grip": 1.0, "steps": 0}
home_joints = [float(v) for v in rs0.joint_positions["primary"]]


def is_terminal(res):
    try:
        return bool(res.terminated) or bool(res.truncated)
    except Exception:
        return False


def ee_pos():
    return get_robot_state().end_effector_poses["primary"].position


def make_action(joints, grip):
    try:
        cmd = ArmCommand("joint_position", [float(v) for v in joints], gripper_position=grip, embodiment=embodiment)
    except Exception:
        cmd = ArmCommand("joint_position", [float(v) for v in joints], gripper_position=grip)
    try:
        return RobotAction(arms={"primary": cmd}, embodiment=embodiment)
    except Exception:
        return RobotAction(arms={"primary": cmd})


def step_to(joints):
    res = step(make_action(joints, state["grip"]))
    state["steps"] += 1
    if is_terminal(res):
        state["terminal"] = True
    return res


def goto(pos, label="", yaw=None, extra=25, pos_tol=0.006):
    if state["terminal"]:
        return False
    if yaw is None:
        yaw = state["yaw"]
    target = Pose((float(pos[0]), float(pos[1]), float(pos[2])), down_quat(yaw), base_frame)
    plan = plan_motion(target)
    if not plan.ok:
        log("plan failed", label, plan.error)
        plan = None
        try:
            ik = solve_ik(target, seed_joints=home_joints)
            if ik.ok:
                plan = plan_motion([float(v) for v in ik.joint_positions])
                log("replanned from home-seeded IK", label, plan.ok)
        except Exception as exc:
            log("home-seeded IK error", exc)
        if plan is None or not plan.ok:
            hres = go_home()
            if is_terminal(hres):
                state["terminal"] = True
                return False
            log("went home", hres.ok, hres.steps_executed)
            plan = plan_motion(target)
        if not plan.ok:
            log("plan failed again", label, plan.error)
            res = move_to_pose(target, tolerance=0.04, max_steps=120)
            if is_terminal(res):
                state["terminal"] = True
            return False
    wps = [list(w) for w in plan.trajectory.joint_positions]
    n0 = state["steps"]
    for wp in wps:
        step_to(wp)
        if state["terminal"]:
            log("terminal during", label)
            return True
    err = 1.0
    for k in range(extra):
        ee = ee_pos()
        err = math.sqrt(sum((ee[i] - pos[i]) ** 2 for i in range(3)))
        if err < pos_tol:
            break
        step_to(wps[-1])
        if state["terminal"]:
            log("terminal during", label)
            return True
    ee = ee_pos()
    err = math.sqrt(sum((ee[i] - pos[i]) ** 2 for i in range(3)))
    log("move", label, "wps", len(wps), "steps", state["steps"] - n0, "target", rnd(pos), "ee", rnd(ee), "err", round(err, 4))
    return err < 0.015


# ---------------- perception helpers ----------------
def grid_keys(pts):
    return set((int(math.floor(p[0] / GRID)), int(math.floor(p[1] / GRID))) for p in pts)


def cand_info(cand, camera, min_z):
    max_z = None if min_z is None else min_z + 0.19
    try:
        cloud = mask_to_point_cloud(cand, camera, target_frame=base_frame)
    except Exception as exc:
        log("cloud fail", exc)
        return None
    pts = [p for p in cloud.points if min_z is None or min_z < p[2] < max_z]
    if len(pts) < 15:
        return None
    med = (quantile([p[0] for p in pts], 0.5), quantile([p[1] for p in pts], 0.5), quantile([p[2] for p in pts], 0.5))
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    ext = max(quantile(xs, 0.95) - quantile(xs, 0.05), quantile(ys, 0.95) - quantile(ys, 0.05))
    return {"pts": pts, "med": med, "top": quantile([p[2] for p in pts], 0.97), "keys": grid_keys(pts), "ext": ext}


def candidates(camera, prompt, limit=5, min_z=None):
    seg = segment_text(camera, prompt)
    out = []
    if not seg.ok:
        return out
    for cand in seg.segmentations[:limit]:
        try:
            score = float(cand.score)
        except Exception:
            score = 0.0
        info = cand_info(cand, camera, min_z)
        if info is None:
            continue
        info["score"] = score
        info["prompt"] = prompt
        out.append(info)
    return out


def top_surface(pts, band=0.012):
    top = quantile([p[2] for p in pts], 0.97)
    surf = [p for p in pts if p[2] > top - band]
    xs = [p[0] for p in surf]
    ys = [p[1] for p in surf]
    return {"top": top, "cx": quantile(xs, 0.5), "cy": quantile(ys, 0.5),
            "x_lo": quantile(xs, 0.05), "x_hi": quantile(xs, 0.95),
            "y_lo": quantile(ys, 0.05), "y_hi": quantile(ys, 0.95), "n": len(surf)}


# ---------------- cabinets ----------------
cabs = []
for prompt in ["cabinet", "dark wooden cabinet"]:
    if len(cabs) >= 2 and prompt != "cabinet":
        break
    for c in candidates("agentview", prompt, limit=6):
        c["surf"] = top_surface(c["pts"])
        s = c["surf"]
        if s["n"] < 40:
            continue
        dup = False
        for o in cabs:
            if math.hypot(o["surf"]["cx"] - s["cx"], o["surf"]["cy"] - s["cy"]) < 0.08:
                dup = True
                if c["score"] > o["score"]:
                    o.update(c)
        if not dup:
            cabs.append(c)
cabs = sorted(cabs, key=lambda c: -c["score"])
pair = None
for i in range(len(cabs)):
    for j in range(i + 1, len(cabs)):
        if abs(cabs[i]["surf"]["top"] - cabs[j]["surf"]["top"]) < 0.05:
            pair = (cabs[i], cabs[j])
            break
    if pair:
        break
if pair is None:
    raise ValueError("two cabinets not found")
for c in pair:
    log("cabinet", {k: round(v, 3) for k, v in c["surf"].items()}, "score", round(c["score"], 3))


def on_cabinet(med, cab, margin=0.03):
    s = cab["surf"]
    return (s["x_lo"] - margin <= med[0] <= s["x_hi"] + margin and s["y_lo"] - margin <= med[1] <= s["y_hi"] + margin
            and s["top"] + 0.005 < med[2] < s["top"] + 0.2)


# ---------------- objects ----------------
PROMPTS = {
    "tomato sauce": ["tomato sauce jar", "tomato sauce"],
    "milk": ["milk carton", "milk"],
    "orange juice": ["orange juice carton", "orange juice"],
}
low = language.lower()
order = sorted([(low.find(n), n) for n in PROMPTS if low.find(n) >= 0])
order = [n for i, n in order]
log("order", order)


def gather(camera, cabinets, names):
    """Cluster candidate masks into physical objects by footprint overlap."""
    min_z = min(c["surf"]["top"] for c in cabinets) + 0.008
    phys = []
    for name in names:
        for prompt in PROMPTS[name]:
            for c in candidates(camera, prompt, min_z=min_z):
                if not any(on_cabinet(c["med"], cab) for cab in cabinets):
                    continue
                if c["ext"] > 0.10:
                    continue  # mask spans several objects
                match = None
                best_ov = 0.0
                for p in phys:
                    inter = len(c["keys"] & p["keys"])
                    ov = inter / float(max(len(c["keys"]), len(p["keys"]), 1))
                    if ov > best_ov:
                        best_ov = ov
                        match = p
                if match is None or best_ov < 0.45:
                    match = {"med": c["med"], "info": c, "keys": c["keys"], "scores": {}}
                    phys.append(match)
                elif c["score"] > match["info"]["score"]:
                    match["info"] = c
                    match["med"] = c["med"]
                match["scores"][name] = max(match["scores"].get(name, 0.0), c["score"])
    for p in phys:
        log("  phys", camera, rnd(p["med"]), "n", len(p["info"]["pts"]), "ext", round(p["info"]["ext"], 3),
            {k: round(v, 3) for k, v in p["scores"].items()})
    return phys


def assign(phys, names):
    """Choose the name->object mapping (objects distinct) with the largest total score."""
    best = [None, -1.0]

    def rec(i, used, cur, total):
        if i == len(names):
            if total > best[1]:
                best[0] = dict(cur)
                best[1] = total
            return
        name = names[i]
        rec(i + 1, used, cur, total)  # leave unassigned
        for idx, p in enumerate(phys):
            if idx in used or name not in p["scores"]:
                continue
            nxt = dict(cur)
            nxt[name] = (p, p["scores"][name])
            rec(i + 1, used | set([idx]), nxt, total + p["scores"][name])

    rec(0, set(), {}, 0.0)
    out = best[0] or {}
    for name in out:
        log("  assign", name, rnd(out[name][0]["med"]), round(out[name][1], 3))
    return out


phys = gather("agentview", pair, order)
counts = [0, 0]
for p in phys:
    for k in range(2):
        if on_cabinet(p["med"], pair[k]):
            counts[k] += 1
src_i = 0 if counts[0] >= counts[1] else 1
source, target = pair[src_i], pair[1 - src_i]
src_top = source["surf"]["top"]
tgt = target["surf"]
log("source", rnd((source["surf"]["cx"], source["surf"]["cy"], src_top)), "target", rnd((tgt["cx"], tgt["cy"], tgt["top"])))
first = assign(phys, order)
prev = {n: first[n][0]["med"] for n in first}
prev_top = {n: first[n][0]["info"]["top"] for n in first}

dx = max(0.08, tgt["x_hi"] - tgt["x_lo"])
dy = max(0.08, tgt["y_hi"] - tgt["y_lo"])
# spots biased toward the robot: measured from the near edge (x_lo) and the y edge closest to the
# robot's centre line, as fractions of the observed top extents
sgn = 1.0 if tgt["cy"] >= 0 else -1.0
inner_y = tgt["y_lo"] if sgn > 0 else tgt["y_hi"]
spots = [
    (tgt["x_lo"] + 0.28 * dx, inner_y + sgn * 0.25 * dy),
    (tgt["x_lo"] + 0.28 * dx, inner_y + sgn * 0.75 * dy),
    (tgt["x_lo"] + 0.70 * dx, inner_y + sgn * 0.30 * dy),
]
log("spots", [rnd(sp) for sp in spots])
transit_z = max(src_top, tgt["top"]) + TRANSIT_ABOVE_TOP


# ---------------- grasp yaw ----------------
def principal_yaw(pts, center):
    sxx = syy = sxy = 0.0
    for p in pts:
        ax = p[0] - center[0]
        ay = p[1] - center[1]
        sxx += ax * ax
        syy += ay * ay
        sxy += ax * ay
    return 0.5 * math.atan2(2.0 * sxy, sxx - syy)


def footprint_hits(yaw, center, half_w, neighbor_pts, grasp_z):
    ux, uy = -math.sin(yaw), math.cos(yaw)
    vx, vy = -uy, ux
    hits = 0
    for p in neighbor_pts:
        if p[2] < grasp_z - 0.01:
            continue
        a = (p[0] - center[0]) * ux + (p[1] - center[1]) * uy
        b = (p[0] - center[0]) * vx + (p[1] - center[1]) * vy
        if abs(b) < 0.013 and half_w + 0.002 < abs(a) < 0.065:
            hits += 1
    return hits


def half_width(yaw, center, pts):
    ux, uy = -math.sin(yaw), math.cos(yaw)
    along = [(p[0] - center[0]) * ux + (p[1] - center[1]) * uy for p in pts]
    return max(abs(quantile(along, 0.03)), abs(quantile(along, 0.97)))


def choose_yaw(obj_pts, neighbor_pts, center, grasp_z):
    """Return yaw candidates ranked best-first: [(key, yaw), ...]."""
    near = [p for p in obj_pts if math.hypot(p[0] - center[0], p[1] - center[1]) < 0.045]
    side = [p for p in near if grasp_z - 0.03 < p[2] < grasp_z + 0.015]
    if len(side) < 30:
        side = near if len(near) >= 10 else obj_pts
    yaws = [0.0, math.pi / 2]
    if len(side) > 30:
        th = principal_yaw(side, center)
        for cand in (th, th + math.pi / 2):
            while cand > math.pi / 2 + 0.01:
                cand -= math.pi
            while cand < -math.pi / 2 + 0.01:
                cand += math.pi
            if min(abs(cand - y) for y in yaws) > math.radians(8):
                yaws.append(cand)
    rows = []
    for yaw in yaws:
        hw = half_width(yaw, center, side)
        rows.append((yaw, hw))
    min_hw = min(hw for yaw, hw in rows)
    ranked = []
    for yaw, hw in rows:
        hits = footprint_hits(yaw, center, hw, neighbor_pts, grasp_z)
        ok_width = hw <= 0.037
        key = hits + (1000 if not ok_width else 0) + abs(yaw) * 2.0
        log("   yaw", round(math.degrees(yaw)), "half_w", round(hw, 3), "hits", hits, "key", round(key, 1))
        ranked.append((key, yaw))
    ranked.sort()
    return ranked


def gripper_width():
    try:
        return float(get_robot_state().gripper_positions["primary"])
    except Exception:
        return -1.0


seen = {}
seen_top = {}


def remember(wassign):
    for n in wassign:
        seen[n] = wassign[n][0]["med"]
        seen_top[n] = wassign[n][0]["info"]["top"]


# ---------------- main loop ----------------
open_gripper()
state["grip"] = 1.0
done = []
for index, name in enumerate(order):
    if state["terminal"]:
        break
    held = False
    for attempt in range(3):
        if state["terminal"]:
            break
        remaining = [n for n in order if n not in done]
        coarse = None
        if name in seen:
            coarse = seen[name]
            coarse_top = seen_top.get(name, src_top + 0.06)
            log("using latest wrist sighting for", name)
        elif attempt == 0 and name in prev:
            coarse = prev[name]
            coarse_top = prev_top.get(name, src_top + 0.06)
        else:
            now = assign(gather("agentview", [source], remaining), remaining)
            if name in now:
                coarse = now[name][0]["med"]
                coarse_top = now[name][0]["info"]["top"]
        if coarse is None:
            log("no agentview estimate for", name, "-> survey from source centre")
            coarse = (source["surf"]["cx"], source["surf"]["cy"], src_top + 0.05)
            coarse_top = None
        log("coarse", name, rnd(coarse), "attempt", attempt)
        state["yaw"] = 0.0
        goto((coarse[0], coarse[1], transit_z), label=name + ":above")
        view_z = max(coarse_top if coarse_top is not None else src_top, src_top + 0.06) + 0.14
        goto((coarse[0], coarse[1], view_z), label=name + ":wristview", extra=15)
        wphys = gather("wrist", [source], remaining)
        wassign = assign(wphys, remaining)
        remember(wassign)
        fine = wassign[name][0] if name in wassign else None
        if fine is not None:
            m = fine["med"]
            off = math.hypot(m[0] - coarse[0], m[1] - coarse[1])
            if off > 0.03:
                log("re-centre wrist over", name, "offset", round(off, 3))
                goto((m[0], m[1], view_z), label=name + ":recentre", extra=15)
                wphys = gather("wrist", [source], remaining)
                wassign = assign(wphys, remaining)
                remember(wassign)
                fine = wassign[name][0] if name in wassign else fine
        if fine is None:
            log("wrist miss", name, "-> wrist survey above source centre")
            sx0, sy0 = source["surf"]["cx"], source["surf"]["cy"]
            goto((sx0, sy0, src_top + 0.30), label=name + ":survey", extra=15)
            wphys = gather("wrist", [source], remaining)
            wassign = assign(wphys, remaining)
            if name in wassign:
                m = wassign[name][0]["med"]
                goto((m[0], m[1], view_z), label=name + ":wristview2", extra=15)
                wphys = gather("wrist", [source], remaining)
                wassign = assign(wphys, remaining)
                remember(wassign)
                fine = wassign[name][0] if name in wassign else None
        if fine is None:
            log("wrist miss again", name, "-> agentview regather")
            again = assign(gather("agentview", [source], remaining), remaining)
            if name in again:
                coarse = again[name][0]["med"]
                coarse_top = again[name][0]["info"]["top"]
        if fine is not None:
            obj_pts = fine["info"]["pts"]
            surf = top_surface(obj_pts)
            log("wrist surf", {k: round(v, 3) for k, v in surf.items()})
            gx, gy, obj_top = surf["cx"], surf["cy"], surf["top"]
        else:
            obj_pts = []
            gx, gy, obj_top = coarse[0], coarse[1], coarse_top
        if obj_top is not None and (obj_top < src_top + 0.03 or obj_top > src_top + 0.2):
            log("implausible obj top", obj_top)
            if coarse_top is not None and src_top + 0.03 <= coarse_top <= src_top + 0.2:
                obj_top = coarse_top
            else:
                obj_top = None
        if obj_top is None:
            log("no perceived object top for", name, "-> retry detection")
            seen.pop(name, None)
            continue
        grasp_z = max(obj_top - GRASP_BELOW_TOP, src_top + 0.02)
        neighbor = []
        for p in wphys:
            if fine is not None and p is fine:
                continue
            if fine is not None and len(p["keys"] & fine["keys"]) > 0.3 * len(p["keys"]):
                continue
            for q in p["info"]["pts"]:
                if math.hypot(q[0] - gx, q[1] - gy) < 0.11:
                    neighbor.append(q)
        ranked = [(0.0, 0.0)]
        if obj_pts:
            ranked = choose_yaw(obj_pts, neighbor, (gx, gy), grasp_z)
        state["yaw"] = ranked[0][1]
        log("grasp", name, "xy", rnd((gx, gy)), "top", round(obj_top, 3), "grasp_z", round(grasp_z, 3),
            "yaw_deg", round(math.degrees(state["yaw"])), "nbr", len(neighbor))
        goto((gx, gy, obj_top + PRE_GRASP_ABOVE), label=name + ":pregrasp", extra=20)
        goto((gx, gy, grasp_z), label=name + ":grasp", extra=12, pos_tol=0.004)
        if ee_pos()[2] > grasp_z + 0.012 and len(ranked) > 1 and ranked[1][0] < 1000:
            log("descent stalled at", round(ee_pos()[2], 3), "-> retry with yaw", round(math.degrees(ranked[1][1])))
            goto((gx, gy, obj_top + PRE_GRASP_ABOVE), label=name + ":backoff", extra=15)
            state["yaw"] = ranked[1][1]
            goto((gx, gy, obj_top + PRE_GRASP_ABOVE), label=name + ":pregrasp2", extra=15)
            goto((gx, gy, grasp_z), label=name + ":grasp2", extra=12, pos_tol=0.004)
        cres = close_gripper()
        state["grip"] = 0.0
        if is_terminal(cres):
            state["terminal"] = True
            break
        goto((gx, gy, grasp_z + 0.06), label=name + ":lift1", extra=8)
        width = gripper_width()
        log("close", cres.ok, cres.steps_executed, "gripper", round(width, 3))
        if width > 0.15:
            held = True
            break
        log("missed grasp", name)
        open_gripper()
        state["grip"] = 1.0
        goto((gx, gy, transit_z), label=name + ":retry-up")
    if not held or state["terminal"]:
        continue
    hold_depth = grasp_z - src_top
    goto((gx, gy, transit_z), label=name + ":lift")
    sx, sy = spots[index % 3]
    goto((sx, sy, transit_z), label=name + ":transit")
    release_z = tgt["top"] + hold_depth + RELEASE_CLEARANCE
    goto((sx, sy, release_z + 0.06), label=name + ":preplace", extra=15)
    goto((sx, sy, release_z), label=name + ":place", extra=12)
    if state["terminal"]:
        break
    ores = open_gripper()
    state["grip"] = 1.0
    log("open", ores.ok, ores.steps_executed)
    if is_terminal(ores):
        state["terminal"] = True
        break
    done.append(name)
    goto((sx, sy, transit_z), label=name + ":retreat", yaw=0.0)
    state["yaw"] = 0.0

report["placed"] = done
report["terminal"] = state["terminal"]
report["own_steps"] = state["steps"]
result = report

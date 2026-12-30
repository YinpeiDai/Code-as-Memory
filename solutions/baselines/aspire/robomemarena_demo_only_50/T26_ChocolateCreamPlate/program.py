# T26_ChocolateCreamPlate -- v02_budget_guard (v01 + step accounting, wrist-candidate height filter)
# Pick the chocolate box, then the cream box, from the plate that holds them (plate1)
# and drop each onto the empty plate (plate2). Everything task-dependent is perceived:
#   * agentview SAM3 masks -> coarse object / plate locations (robot base frame)
#   * wrist camera from a hover pose -> box top height, centre and long-axis yaw
# Generic relative offsets (hover/approach heights, grasp depth below the box top,
# release height above the plate, 45 deg finger-to-box-axis angle) come from the
# demonstrations' relative geometry, never from absolute coordinates.
import math

report = {"version": "v02_budget_guard", "events": []}
budget = {"used": 0}


def count(res):
    try:
        budget["used"] += int(res.steps_executed)
    except Exception:
        pass
    return res


def log(msg):
    print(msg)
    report["events"].append(str(msg))


# ---------------------------------------------------------------- small helpers
def quantile(values, fraction):
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 0:
        return 0.0
    idx = int((len(ordered) - 1) * fraction)
    return ordered[idx]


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
    n = math.sqrt(sum(float(v) * float(v) for v in q))
    return tuple(float(v) / n for v in q)


def qyaw(angle):
    return (math.cos(angle / 2.0), 0.0, 0.0, math.sin(angle / 2.0))


def finger_axis_angle(q):
    # The parallel jaw closes along the end-effector y axis (verified in the demos:
    # the wrist camera's image x axis, along which the fingers sit, equals eef y).
    w, x, y, z = q
    ry0 = 2.0 * (x * y - w * z)
    ry1 = 1.0 - 2.0 * (x * x + z * z)
    return math.atan2(ry1, ry0)


def wrap_half(angle):
    # parallel gripper: angle and angle+pi are equivalent; map into [-pi/2, pi/2)
    while angle >= math.pi / 2.0:
        angle -= math.pi
    while angle < -math.pi / 2.0:
        angle += math.pi
    return angle


def pts_list(cloud):
    out = []
    try:
        for p in cloud.points:
            out.append((float(p[0]), float(p[1]), float(p[2])))
    except Exception as exc:
        log("points read failed: %s" % exc)
    return out


def colors_list(cloud, n):
    try:
        cols = cloud.colors
        if cols is None:
            return None
        out = []
        for c in cols:
            out.append((float(c[0]), float(c[1]), float(c[2])))
        if len(out) != n:
            return None
        return out
    except Exception:
        return None


def seg_score(seg):
    try:
        return float(seg.score)
    except Exception:
        return 0.0


def segments(camera, prompt):
    try:
        found = segment_text(camera, prompt)
    except Exception as exc:
        log("segment_text(%s,%s) raised %s" % (camera, prompt, exc))
        return []
    try:
        if not found.ok:
            log("segment_text(%s,%s) not ok" % (camera, prompt))
            return []
        return list(found.segmentations)
    except Exception as exc:
        log("segmentations read failed: %s" % exc)
        return []


def describe(camera, seg, base_frame, prompt):
    try:
        cloud = mask_to_point_cloud(seg, camera, target_frame=base_frame)
    except Exception as exc:
        log("mask_to_point_cloud failed: %s" % exc)
        return None
    pts = pts_list(cloud)
    if len(pts) < 8:
        return None
    cols = colors_list(cloud, len(pts))
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    zs = [p[2] for p in pts]
    info = {
        "prompt": prompt,
        "score": seg_score(seg),
        "n": len(pts),
        "x": quantile(xs, 0.5),
        "y": quantile(ys, 0.5),
        "z_med": quantile(zs, 0.5),
        "z_top": quantile(zs, 0.95),
        "z_low": quantile(zs, 0.05),
        "span_x": quantile(xs, 0.95) - quantile(xs, 0.05),
        "span_y": quantile(ys, 0.95) - quantile(ys, 0.05),
        "pts": pts,
        "blue": None,
    }
    if cols is not None:
        scale = 1.0
        if max(max(c) for c in cols) > 1.5:
            scale = 1.0 / 255.0
        info["blue"] = sum(c[2] - c[0] for c in cols) / float(len(cols)) * scale
        info["bright"] = sum(c[0] + c[1] + c[2] for c in cols) / float(len(cols)) * scale
    return info


def candidates(camera, prompts, base_frame, limit=5):
    out = []
    for prompt in prompts:
        segs = segments(camera, prompt)
        for seg in segs[:limit]:
            info = describe(camera, seg, base_frame, prompt)
            if info is not None:
                out.append(info)
    return out


def dist_xy(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


def short(info):
    if info is None:
        return None
    return {
        "prompt": info["prompt"],
        "score": round(info["score"], 3),
        "n": info["n"],
        "xyz": [round(info["x"], 4), round(info["y"], 4), round(info["z_top"], 4)],
        "span": [round(info["span_x"], 3), round(info["span_y"], 3)],
        "blue": None if info["blue"] is None else round(info["blue"], 3),
    }


# ---------------------------------------------------------------- motion helpers
def go(position, quat, base_frame, tol=0.01, steps=250, label=""):
    target = Pose(tuple(float(v) for v in position), qnorm(quat), base_frame)
    flipped = qnorm(qmul(qyaw(math.pi), quat))
    last = None
    for attempt, q in enumerate((quat, flipped)):
        target = Pose(tuple(float(v) for v in position), qnorm(q), base_frame)
        try:
            res = count(move_to_pose(target, tolerance=tol, max_steps=steps))
        except Exception as exc:
            log("move %s raised %s" % (label, exc))
            continue
        try:
            moved = int(res.steps_executed)
        except Exception:
            moved = -1
        if (not res.ok) and moved == 0:
            # e.g. "planned trajectory exceeds max_steps": retry with a larger cap
            try:
                why = str(res.error)
            except Exception:
                why = "?"
            log("move %s try%d refused without moving (%s); larger cap" % (label, attempt, why))
            try:
                res = count(move_to_pose(target, tolerance=tol, max_steps=steps * 3))
            except Exception as exc:
                log("move %s raised %s" % (label, exc))
                continue
        last = res
        status = "?"
        try:
            status = str(res.status)
        except Exception:
            pass
        try:
            nsteps = int(res.steps_executed)
        except Exception:
            nsteps = -1
        log("move %s try%d ok=%s status=%s steps=%d" % (label, attempt, res.ok, status, nsteps))
        if res.ok:
            return True, q
        if nsteps > 0:
            # moved but did not converge tightly: accept if close enough
            pos = get_robot_state().end_effector_poses["primary"].position
            err = math.sqrt(sum((float(pos[i]) - float(position[i])) ** 2 for i in range(3)))
            log("  residual %.4f" % err)
            if err < 0.02:
                return True, q
            # re-issue once with the same orientation (servo accumulates)
            try:
                res2 = count(move_to_pose(target, tolerance=tol, max_steps=steps))
                pos = get_robot_state().end_effector_poses["primary"].position
                err = math.sqrt(sum((float(pos[i]) - float(position[i])) ** 2 for i in range(3)))
                log("  reissue ok=%s residual %.4f" % (res2.ok, err))
                if res2.ok or err < 0.02:
                    return True, q
            except Exception as exc:
                log("  reissue raised %s" % exc)
    return False, quat


def go_path(position, quat, base_frame, label="", segments_n=2, tol=0.015, steps=250):
    # Break a long free-space transit into Cartesian waypoints so joint interpolation
    # stays close to the straight line.
    start = get_robot_state().end_effector_poses["primary"].position
    ok = True
    q = quat
    for k in range(1, segments_n + 1):
        f = float(k) / float(segments_n)
        wp = [float(start[i]) + f * (float(position[i]) - float(start[i])) for i in range(3)]
        ok, q = go(wp, q, base_frame, tol=tol, steps=steps, label="%s[%d]" % (label, k))
    return ok, q


def eef_pos():
    p = get_robot_state().end_effector_poses["primary"].position
    return (float(p[0]), float(p[1]), float(p[2]))


def gripper_reading():
    try:
        st = get_robot_state()
        return st.gripper_positions
    except Exception:
        pass
    try:
        return get_robot_state().grippers
    except Exception:
        return None


# ---------------------------------------------------------------- task setup
ctx = get_task_context()
language = str(ctx.language)
report["task"] = language
log("task: " + language)
try:
    log("controller: %s" % (cam_robomemarena.get_controller_metadata(),))
except Exception as exc:
    log("controller metadata failed: %s" % exc)

state0 = get_robot_state()
base_frame = state0.base_frame
home_pose = state0.end_effector_poses["primary"]
home_q = qnorm(home_pose.quaternion_wxyz)
home_p = (float(home_pose.position[0]), float(home_pose.position[1]), float(home_pose.position[2]))
log("base frame %s home %s q %s" % (base_frame, home_p, home_q))

camera_names = []
try:
    camera_names = [str(k) for k in get_observation().cameras.keys()]
except Exception as exc:
    log("camera listing failed: %s" % exc)
log("cameras: %s" % camera_names)
AGENT = "agentview"
WRIST = "wrist"
for nm in camera_names:
    if "agent" in nm:
        AGENT = nm
for nm in camera_names:
    if "wrist" in nm or "hand" in nm:
        WRIST = nm

CHOC_PROMPTS = ("chocolate pudding box", "brown chocolate box", "chocolate")
CREAM_PROMPTS = ("cream box", "blue cream box", "blue box")
PLATE_PROMPTS = ("white plate", "plate")

# ---------------------------------------------------------------- coarse scene (agentview)
plates = candidates(AGENT, PLATE_PROMPTS, base_frame)
choc_c = candidates(AGENT, CHOC_PROMPTS, base_frame)
cream_c = candidates(AGENT, CREAM_PROMPTS, base_frame)
log("plates: %s" % [short(c) for c in plates])
log("choc cands: %s" % [short(c) for c in choc_c])
log("cream cands: %s" % [short(c) for c in cream_c])

# table/plate surface height: lowest median among plate-like candidates
surface_z = None
for p in plates:
    if p["span_x"] < 0.35 and p["span_y"] < 0.35:
        if surface_z is None or p["z_med"] < surface_z:
            surface_z = p["z_med"]
if surface_z is None:
    allz = [c["z_low"] for c in choc_c + cream_c]
    surface_z = min(allz) if allz else None
log("surface z %s" % surface_z)


def small_object(c):
    if c["span_x"] > 0.16 or c["span_y"] > 0.16:
        return False
    if surface_z is not None and c["z_top"] - surface_z < 0.012:
        return False
    return True


def pick_best(cands, prefer_blue, avoid=None):
    best = None
    best_key = None
    for c in cands:
        if not small_object(c):
            continue
        if avoid is not None and dist_xy((c["x"], c["y"]), avoid) < 0.03:
            continue
        key = c["score"]
        if c["blue"] is not None:
            # colour sanity: cream box is blue-printed, chocolate box is brown
            key = key + (1.0 if prefer_blue else -1.0) * c["blue"] * 3.0
        if best_key is None or key > best_key:
            best_key = key
            best = c
    return best


choc = pick_best(choc_c, False)
cream = pick_best(cream_c, True, avoid=None if choc is None else (choc["x"], choc["y"]))
if choc is not None and cream is not None and dist_xy((choc["x"], choc["y"]), (cream["x"], cream["y"])) < 0.03:
    cream = None
if choc is None:
    # try chocolate among cream-prompt candidates too, avoiding the cream
    choc = pick_best(choc_c + cream_c, False, avoid=None if cream is None else (cream["x"], cream["y"]))
if cream is None:
    cream = pick_best(cream_c + choc_c, True, avoid=None if choc is None else (choc["x"], choc["y"]))
report["choc_coarse"] = short(choc)
report["cream_coarse"] = short(cream)
log("choc coarse %s" % short(choc))
log("cream coarse %s" % short(cream))

objects_xy = []
for c in (choc, cream):
    if c is not None:
        objects_xy.append((c["x"], c["y"]))

# plate2 = the plate candidate farthest from the objects (plate1 holds them)
plate2 = None
plate1 = None
best_d = None
near_d = None
for p in plates:
    if p["span_x"] > 0.25 or p["span_y"] > 0.25:
        continue
    if not objects_xy:
        continue
    d = min(dist_xy((p["x"], p["y"]), o) for o in objects_xy)
    if best_d is None or d > best_d:
        best_d = d
        plate2 = p
    if near_d is None or d < near_d:
        near_d = d
        plate1 = p
if (plate2 is None or best_d is None or best_d < 0.08) and objects_xy:
    log("farthest plate only %s from objects; trying more prompts" % best_d)
    more = candidates(AGENT, ("empty plate", "round white dish", "dish", "red striped plate"), base_frame)
    log("more plates: %s" % [short(c) for c in more])
    for p in more:
        if p["span_x"] > 0.25 or p["span_y"] > 0.25:
            continue
        d = min(dist_xy((p["x"], p["y"]), o) for o in objects_xy)
        if best_d is None or d > best_d:
            best_d = d
            plate2 = p
report["plate2_coarse"] = short(plate2)
log("plate2 %s (dist %s)" % (short(plate2), best_d))

if surface_z is None and plate2 is not None:
    surface_z = plate2["z_med"]

# ---------------------------------------------------------------- wrist refinement
def wrist_refine(coarse, prompts, prefer_blue, other_xy):
    """Hover above the coarse location and re-measure the box with the wrist camera.
    Returns dict(x, y, top, yaw) or None."""
    hover = (coarse[0], coarse[1], coarse[2] + 0.22)
    ok, q = go(hover, home_q, base_frame, tol=0.015, steps=400, label="hover")
    cands = candidates(WRIST, prompts, base_frame)
    log("wrist cands: %s" % [short(c) for c in cands])
    best = None
    best_key = None
    for c in cands:
        if c["span_x"] > 0.2 or c["span_y"] > 0.2:
            continue
        if c["z_med"] > coarse[2] + 0.05:
            continue  # gripper fingers / arm in view, not the box
        d = dist_xy((c["x"], c["y"]), (coarse[0], coarse[1]))
        if d > 0.06:
            continue
        if other_xy is not None and dist_xy((c["x"], c["y"]), other_xy) < d - 0.01:
            continue
        key = c["score"] - 4.0 * d
        if c["blue"] is not None:
            key = key + (1.0 if prefer_blue else -1.0) * c["blue"] * 3.0
        if best_key is None or key > best_key:
            best_key = key
            best = c
    if best is None:
        return None
    pts = best["pts"]
    # keep points near the coarse centre and in the top band of the box
    near = [p for p in pts if dist_xy(p, (best["x"], best["y"])) < 0.07]
    if len(near) < 15:
        near = pts
    top = quantile([p[2] for p in near], 0.95)
    band = [p for p in near if p[2] > top - 0.012]
    if len(band) < 10:
        band = near
    mx = sum(p[0] for p in band) / len(band)
    my = sum(p[1] for p in band) / len(band)
    sxx = sum((p[0] - mx) ** 2 for p in band) / len(band)
    syy = sum((p[1] - my) ** 2 for p in band) / len(band)
    sxy = sum((p[0] - mx) * (p[1] - my) for p in band) / len(band)
    yaw = 0.5 * math.atan2(2.0 * sxy, sxx - syy)
    tr = sxx + syy
    det = sxx * syy - sxy * sxy
    disc = math.sqrt(max(tr * tr / 4.0 - det, 0.0))
    l1 = tr / 2.0 + disc
    l2 = max(tr / 2.0 - disc, 1e-12)
    elong = math.sqrt(l1 / l2)
    # centre as mid-range along principal axes (robust to one-sided coverage)
    ux, uy = math.cos(yaw), math.sin(yaw)
    a = [(p[0] - mx) * ux + (p[1] - my) * uy for p in band]
    b = [-(p[0] - mx) * uy + (p[1] - my) * ux for p in band]
    a_lo, a_hi = quantile(a, 0.03), quantile(a, 0.97)
    b_lo, b_hi = quantile(b, 0.03), quantile(b, 0.97)
    ca = 0.5 * (a_lo + a_hi)
    cb = 0.5 * (b_lo + b_hi)
    cx = mx + ca * ux - cb * uy
    cy = my + ca * uy + cb * ux
    out = {
        "x": cx, "y": cy, "top": top, "yaw": yaw, "elong": elong,  # noqa
        "len": a_hi - a_lo, "wid": b_hi - b_lo, "n": len(band),
    }
    log("wrist refine: %s" % {k: round(v, 4) for k, v in out.items()})
    return out


def plan_grasp(name, coarse, other_xy, prompts, prefer_blue):
    fine = wrist_refine(coarse, prompts, prefer_blue, other_xy)
    if fine is None:
        log("%s: wrist refine failed, using coarse agentview estimate" % name)
        yaw = None
        if other_xy is not None:
            # boxes lie side by side: long axes perpendicular to the line joining them
            yaw = math.atan2(other_xy[1] - coarse[1], other_xy[0] - coarse[0]) + math.pi / 2.0
        fine = {"x": coarse[0], "y": coarse[1], "top": coarse[2], "yaw": yaw, "elong": 0.0}
    elif fine["elong"] < 1.25 and other_xy is not None:
        log("%s: weak elongation %.2f, yaw from neighbour line" % (name, fine["elong"]))
        fine["yaw"] = math.atan2(other_xy[1] - fine["y"], other_xy[0] - fine["x"]) + math.pi / 2.0
    # finger axis at 45 deg to the box long axis (as in every demonstration): clears the
    # neighbouring box and lets the jaw square the box up while closing.
    if fine["yaw"] is None:
        q_grasp = home_q
    else:
        want = fine["yaw"] + math.pi / 4.0
        delta = wrap_half(want - finger_axis_angle(home_q))
        q_grasp = qnorm(qmul(qyaw(delta), home_q))
        log("%s: box yaw %.1f deg, finger axis %.1f deg, delta %.1f deg" % (
            name, math.degrees(fine["yaw"]), math.degrees(want), math.degrees(delta)))
    grasp_z = fine["top"] - 0.02
    if surface_z is not None:
        grasp_z = max(grasp_z, surface_z + 0.008)
    return fine, q_grasp, grasp_z


def still_on_table(name, prompts, prefer_blue, fine):
    """True only when the agentview sees the box where it was, at its original height."""
    cands = candidates(AGENT, prompts, base_frame)
    best = None
    best_d = None
    for c in cands:
        if c["span_x"] > 0.16 or c["span_y"] > 0.16:
            continue
        if c["blue"] is not None and ((c["blue"] > 0.05) != prefer_blue):
            continue
        d = dist_xy((c["x"], c["y"]), (fine["x"], fine["y"]))
        if best_d is None or d < best_d:
            best_d = d
            best = c
    log("%s verify: nearest %s d=%s" % (name, short(best), best_d))
    if best is None:
        return False
    return best_d < 0.03 and best["z_top"] < fine["top"] + 0.015


def grasp_and_place(name, coarse_info, prompts, prefer_blue, other_info, place_xy, place_z):
    coarse = (coarse_info["x"], coarse_info["y"], coarse_info["z_top"])
    other_xy = None if other_info is None else (other_info["x"], other_info["y"])
    for attempt in range(2):
        fine, q_grasp, grasp_z = plan_grasp(name, coarse, other_xy, prompts, prefer_blue)
        gx, gy, top = fine["x"], fine["y"], fine["top"]
        report[name + "_grasp_%d" % attempt] = [round(gx, 4), round(gy, 4), round(grasp_z, 4)]
        count(open_gripper())
        ok, q_grasp = go((gx, gy, top + 0.10), q_grasp, base_frame, tol=0.01, steps=250, label=name + " pregrasp")
        ok, q_grasp = go((gx, gy, grasp_z), q_grasp, base_frame, tol=0.008, steps=250, label=name + " grasp")
        cg = count(close_gripper())
        try:
            log("%s close ok=%s status=%s diag=%s" % (name, cg.ok, cg.status, cg.diagnostics))
        except Exception:
            log("%s close ok=%s" % (name, cg.ok))
        log("%s gripper after close: %s" % (name, gripper_reading()))
        lift_z = top + 0.21
        ok, q_grasp = go((gx, gy, lift_z), q_grasp, base_frame, tol=0.015, steps=250, label=name + " lift")
        log("%s gripper after lift: %s" % (name, gripper_reading()))
        if attempt == 0 and budget["used"] < 1400 and still_on_table(name, prompts, prefer_blue, fine):
            log("%s: box still on plate1 after lift -> regrasp" % name)
            report[name + "_regrasp"] = True
            count(open_gripper())
            coarse = (fine["x"], fine["y"], fine["top"])
            continue
        break

    # transit above plate2, descend, release
    transit_z = max(lift_z, place_z + 0.18)
    ok, q_grasp = go_path((place_xy[0], place_xy[1], transit_z), q_grasp, base_frame,
                          label=name + " transit", segments_n=2, steps=400)
    ok, q_grasp = go((place_xy[0], place_xy[1], place_z), q_grasp, base_frame, tol=0.01, steps=250,
                     label=name + " lower")
    og = count(open_gripper())
    log("%s release ok=%s steps used so far %d" % (name, og.ok, budget["used"]))
    ok, q_grasp = go((place_xy[0], place_xy[1], place_z + 0.15), q_grasp, base_frame, tol=0.02, steps=200,
                     label=name + " retreat")
    return True


if choc is None and cream is None:
    raise ValueError("neither box was localized")

# placement target: plate2 centre, release 9 cm above its surface (demonstrated drop)
if plate2 is not None:
    place_xy = (plate2["x"], plate2["y"])
    plate_surface = plate2["z_med"]
else:
    # no plate found: mirror the objects' plate across... not derivable -> fail loudly
    raise ValueError("target plate not localized")
place_z = plate_surface + 0.09
report["place"] = [round(place_xy[0], 4), round(place_xy[1], 4), round(place_z, 4)]

if choc is not None:
    grasp_and_place("chocolate", choc, CHOC_PROMPTS, False, cream, place_xy, place_z)

if cream is not None:
    # re-localize the cream (the first grasp may have nudged it)
    again = candidates(AGENT, CREAM_PROMPTS, base_frame)
    fresh = pick_best(again, True)
    if fresh is not None and dist_xy((fresh["x"], fresh["y"]), (cream["x"], cream["y"])) < 0.08:
        cream = fresh
    grasp_and_place("cream", cream, CREAM_PROMPTS, True, None, place_xy, place_z)

report["final_eef"] = eef_pos()
report["steps_used"] = budget["used"]
result = report

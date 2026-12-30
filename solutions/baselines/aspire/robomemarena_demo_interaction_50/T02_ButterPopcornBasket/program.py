import math

# T02_ButterPopcornBasket v04 (from v03): grasp yaw chosen so the Panda hand footprint clears basket
# footprints (objects next to a basket); held-object width threshold raised to reject edge grasps.
# v03 (from v02): termination tracking + recovery stage that re-localizes
# objects left outside the basket and re-picks them (only runs if the episode has not ended).
# v02 (from v01): butter/popcorn assignment by mask color (red vs blue),
# basket center from agentview rim points.
# v01 notes:
# - Cartesian-converging servo (solve_ik + step) instead of move_to_pose, whose joint-space
#   convergence check times out on null-space drift the OSC controller cannot correct.
# - Joint butter/popcorn assignment from wrist + agentview segmentation scores (+ color).
# - Wrist-camera refinement from the hover pose; grasp verification by gripper width + retry.

LOG = []


def log(*items):
    LOG.append(" ".join(str(v) for v in items))


state0 = get_robot_state()
BASE = state0.base_frame
EMB = state0.embodiment
report = {"task": get_task_context().language}
try:
    report["ctrl"] = str(cam_robomemarena.get_controller_metadata())[:1500]
except Exception as exc:
    report["ctrl"] = "err %s" % exc
ee0 = state0.end_effector_poses["primary"]
log("EE0", [round(float(v), 4) for v in ee0.position], [round(float(v), 4) for v in ee0.quaternion_wxyz])


def quantile(values, fraction):
    ordered = sorted(float(v) for v in values)
    return ordered[int((len(ordered) - 1) * fraction)]


def summarize(points):
    xs = [float(p[0]) for p in points]
    ys = [float(p[1]) for p in points]
    zs = [float(p[2]) for p in points]
    return {
        "n": len(xs),
        "cx": quantile(xs, 0.5), "cy": quantile(ys, 0.5),
        "x05": quantile(xs, 0.05), "x95": quantile(xs, 0.95),
        "y05": quantile(ys, 0.05), "y95": quantile(ys, 0.95),
        "z05": quantile(zs, 0.05), "z50": quantile(zs, 0.5), "z95": quantile(zs, 0.95),
    }


def mean_color(cloud):
    try:
        cols = cloud.colors
        if cols is None or len(cols) == 0:
            return None
        r = sum(float(c[0]) for c in cols) / len(cols)
        g = sum(float(c[1]) for c in cols) / len(cols)
        b = sum(float(c[2]) for c in cols) / len(cols)
        return (r, g, b)
    except Exception:
        return None


def minor_axis_xy(points):
    xs = [float(p[0]) for p in points]
    ys = [float(p[1]) for p in points]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    sxx = sum((x - mx) * (x - mx) for x in xs) / len(xs)
    syy = sum((y - my) * (y - my) for y in ys) / len(ys)
    sxy = sum((xs[i] - mx) * (ys[i] - my) for i in range(len(xs))) / len(xs)
    angle_major = 0.5 * math.atan2(2.0 * sxy, sxx - syy)
    tr = sxx + syy
    det = sxx * syy - sxy * sxy
    disc = math.sqrt(max(tr * tr / 4.0 - det, 0.0))
    l1 = tr / 2.0 + disc
    l2 = tr / 2.0 - disc
    ratio = l2 / l1 if l1 > 1e-12 else 1.0
    return (-math.sin(angle_major), math.cos(angle_major)), ratio


def candidates(camera, prompt, keep=6):
    found = segment_text(camera, prompt)
    out = []
    if not found.ok:
        log("segfail", camera, prompt)
        return out
    for cand in found.segmentations[:keep]:
        try:
            cloud = mask_to_point_cloud(cand, camera, target_frame=BASE)
        except Exception as exc:
            log("cloud err", camera, prompt, exc)
            continue
        pts = cloud.points
        if len(pts) < 8:
            continue
        s = summarize(pts)
        s["score"] = float(cand.score)
        s["cam"] = camera
        s["prompt"] = prompt
        s["color"] = mean_color(cloud)
        s["points"] = pts
        out.append(s)
    log("CANDS", camera, prompt, [(round(c["score"], 3), c["n"], round(c["cx"], 3), round(c["cy"], 3), round(c["z95"], 3),
                                   round(c["x95"] - c["x05"], 3), round(c["y95"] - c["y05"], 3),
                                   None if c["color"] is None else [round(v, 2) for v in c["color"]]) for c in out])
    return out


def is_small(c, max_extent=0.12):
    return (c["x95"] - c["x05"]) < max_extent and (c["y95"] - c["y05"]) < max_extent


def inside_xy(c, box, margin=0.0):
    return (box["x05"] - margin <= c["cx"] <= box["x95"] + margin) and (box["y05"] - margin <= c["cy"] <= box["y95"] + margin)


# ---------------- perception at home ----------------
CAMS = ("wrist", "agentview")
basket_cands = []
for cam in ("agentview", "wrist"):
    basket_cands = basket_cands + [c for c in candidates(cam, "basket") if 0.05 < (c["x95"] - c["x05"]) < 0.3 and 0.05 < (c["y95"] - c["y05"]) < 0.3]
if not basket_cands:
    raise ValueError("no basket found")
# cluster basket candidates by XY center, keep the strongest per cluster
clusters = []
for c in sorted(basket_cands, key=lambda c: -c["score"]):
    placed = False
    for cl in clusters:
        if abs(cl[0]["cx"] - c["cx"]) < 0.06 and abs(cl[0]["cy"] - c["cy"]) < 0.06:
            cl.append(c)
            placed = True
            break
    if not placed:
        clusters.append([c])
baskets = []
for cl in clusters:
    agent = [c for c in cl if c["cam"] == "agentview"]
    best = max(agent or cl, key=lambda c: c["n"])
    baskets.append({"cx": best["cx"], "cy": best["cy"], "x05": best["x05"], "x95": best["x95"], "y05": best["y05"],
                    "y95": best["y95"], "z95": max(c["z95"] for c in cl), "score": max(c["score"] for c in cl), "votes": len(cl)})
log("BASKETS", [(round(b["cx"], 3), round(b["cy"], 3), round(b["z95"], 3), round(b["score"], 3), b["votes"]) for b in baskets])
top_score = max(b["score"] for b in baskets)
plausible = [b for b in baskets if b["score"] >= 0.4 * top_score]
plausible.sort(key=lambda b: b["cx"] * b["cx"] + b["cy"] * b["cy"])
basket = plausible[0]
rim_z = basket["z95"]
log("BASKET chosen", round(basket["cx"], 3), round(basket["cy"], 3), "rim", round(rim_z, 3))


def object_candidates(prompts):
    out = []
    for cam in CAMS:
        for prompt in prompts:
            for c in candidates(cam, prompt):
                if not is_small(c):
                    continue
                if any(inside_xy(c, b, 0.01) for b in baskets):
                    continue
                if c["z95"] > rim_z:
                    continue
                out.append(c)
    return out


def cluster_objects(cands):
    groups = []
    for c in cands:
        placed = False
        for g in groups:
            if abs(g["cx"] - c["cx"]) < 0.035 and abs(g["cy"] - c["cy"]) < 0.035:
                g["members"].append(c)
                placed = True
                break
        if not placed:
            groups.append({"cx": c["cx"], "cy": c["cy"], "members": [c]})
    return groups


BUTTER_PROMPTS = ("butter box", "red butter box")
POPCORN_PROMPTS = ("popcorn box", "blue popcorn box")


def group_score(g, prompts):
    best = {}
    for m in g["members"]:
        if m["prompt"] in prompts:
            key = m["cam"]
            best[key] = max(best.get(key, 0.0), m["score"])
    return sum(best.values())


def assign_objects():
    bc = object_candidates(BUTTER_PROMPTS)
    pc = object_candidates(POPCORN_PROMPTS)
    groups = cluster_objects(bc + pc)
    for g in groups:
        g["sb"] = group_score(g, BUTTER_PROMPTS)
        g["sp"] = group_score(g, POPCORN_PROMPTS)
        reds = [m["color"][0] - m["color"][2] for m in g["members"] if m["color"] is not None]
        g["redness"] = sum(reds) / len(reds) if reds else 0.0
    log("GROUPS", [(round(g["cx"], 3), round(g["cy"], 3), len(g["members"]), round(g["sb"], 3), round(g["sp"], 3), round(g["redness"], 3)) for g in groups])
    return groups


def group_key_butter(g):
    # butter packaging is red, popcorn packaging is blue: redness dominates, SAM score breaks ties
    return g["redness"] / 40.0 + (g["sb"] - g["sp"])


def pick_assignment(groups, need_butter, need_popcorn):
    best = None
    if need_butter and need_popcorn:
        for gb in groups:
            for gp in groups:
                if gb is gp:
                    continue
                s = group_key_butter(gb) - group_key_butter(gp) + 0.25 * (len(gb["members"]) + len(gp["members"])) / 8.0
                if best is None or s > best[0]:
                    best = (s, gb, gp)
        if best is None:
            return None, None
        return best[1], best[2]
    if need_popcorn:
        ranked = sorted(groups, key=lambda g: group_key_butter(g) - 0.1 * len(g["members"]))
        return None, (ranked[0] if ranked else None)
    ranked = sorted(groups, key=lambda g: -group_key_butter(g) - 0.1 * len(g["members"]))
    return (ranked[0] if ranked else None), None


groups = assign_objects()
butter_g, popcorn_g = pick_assignment(groups, True, True)
if butter_g is None or popcorn_g is None:
    raise ValueError("object assignment failed (%d groups)" % len(groups))
log("ASSIGN butter", round(butter_g["cx"], 3), round(butter_g["cy"], 3), "popcorn", round(popcorn_g["cx"], 3), round(popcorn_g["cy"], 3))

# table height estimate from object clouds (lowest points of the small objects)
table_z = min(min(m["z05"] for m in butter_g["members"]), min(m["z05"] for m in popcorn_g["members"]))
log("table_z", round(table_z, 4), "rim_z", round(rim_z, 4))

# ---------------- motion helpers ----------------


def down_quat(yaw):
    return (0.0, math.cos(yaw / 2.0), math.sin(yaw / 2.0), 0.0)


def wrap_yaw(yaw):
    while yaw > math.pi / 2:
        yaw -= math.pi
    while yaw < -math.pi / 2:
        yaw += math.pi
    return yaw


def grasp_yaw(points):
    minor, ratio = minor_axis_xy(points)
    yaw = wrap_yaw(math.atan2(minor[0], -minor[1]))
    log("yaw", round(yaw, 3), "ratio", round(ratio, 3))
    if ratio > 0.75:
        return 0.0
    return yaw


HAND_HALF_LEN = 0.11   # Panda hand half-extent along the finger closing axis (robot geometry)
HAND_HALF_WID = 0.04   # half-extent across it


def hand_hits(gx, gy, yaw):
    # closing axis (EE y) under Rz(yaw)Rx(pi) is (sin yaw, -cos yaw)
    ax = (math.sin(yaw), -math.cos(yaw))
    bx = (math.cos(yaw), math.sin(yaw))
    hits = 0
    for i in range(-4, 5):
        for j in (-1, 0, 1):
            px = gx + ax[0] * HAND_HALF_LEN * i / 4.0 + bx[0] * HAND_HALF_WID * j
            py = gy + ax[1] * HAND_HALF_LEN * i / 4.0 + bx[1] * HAND_HALF_WID * j
            for b in baskets:
                if b["x05"] - 0.015 <= px <= b["x95"] + 0.015 and b["y05"] - 0.015 <= py <= b["y95"] + 0.015:
                    hits += 1
                    break
    return hits


def choose_yaw(gx, gy, yaw):
    options = [yaw, wrap_yaw(yaw + math.pi / 2.0)]
    scored = [(hand_hits(gx, gy, y), k, y) for k, y in enumerate(options)]
    scored.sort()
    log("yaw options", [(h, round(y, 3)) for h, k, y in scored])
    return scored[0][2]


GRIP = {"value": 1.0}
TICKS = {"n": 0}
DONE = {"v": False}
TESTED = {"v": False}
TEST_DROP = False


def ee_pos():
    return [float(v) for v in get_robot_state().end_effector_poses["primary"].position]


def command(joints, ticks, target_pos=None, tol=0.005):
    last = None
    err = None
    for tick in range(ticks):
        try:
            cmd = ArmCommand("joint_position", joints, gripper_position=GRIP["value"], embodiment=EMB)
        except Exception:
            cmd = ArmCommand("joint_position", joints, gripper_position=GRIP["value"])
        sr = step(RobotAction(arms={"primary": cmd}))
        TICKS["n"] += 1
        try:
            pos = [float(v) for v in sr.observation.robot_state.end_effector_poses["primary"].position]
        except Exception:
            pos = ee_pos()
        if sr.terminated or sr.truncated:
            DONE["v"] = True
            return -1.0
        if target_pos is not None:
            err = math.sqrt(sum((pos[i] - target_pos[i]) ** 2 for i in range(3)))
            moved = 1.0 if last is None else math.sqrt(sum((pos[i] - last[i]) ** 2 for i in range(3)))
            if err < tol and moved < 0.002:
                return err
        last = pos
    return err


def servo(pos, quat, tol=0.005, max_ticks=100, chunk=None, label=""):
    start = ee_pos()
    dist = math.sqrt(sum((pos[i] - start[i]) ** 2 for i in range(3)))
    n = 1
    if chunk is not None and dist > chunk:
        n = int(math.ceil(dist / chunk))
    seed = get_robot_state().joint_positions["primary"]
    err = None
    for k in range(1, n + 1):
        f = k / float(n)
        wp = [start[i] + (pos[i] - start[i]) * f for i in range(3)]
        ik = solve_ik(Pose(tuple(wp), quat, BASE), seed_joints=seed)
        if not ik.ok:
            log("IK FAIL", label, [round(v, 3) for v in wp], ik.error)
            return None
        seed = ik.joint_positions
        if k < n:
            err = command(seed, 12, wp, 0.012)
        else:
            err = command(seed, max_ticks, wp, tol)
        if err is not None and err < 0:
            log("TERMINATED during", label)
            return err
    end = ee_pos()
    log("SERVO", label, "target", [round(v, 3) for v in pos], "ee", [round(v, 3) for v in end], "err", None if err is None else round(err, 4), "ticks", TICKS["n"])
    return err


def gripper_width():
    return float(get_robot_state().gripper_positions["primary"])


def mark_done(r):
    try:
        if r.terminated or r.truncated:
            DONE["v"] = True
    except Exception:
        pass


def do_open():
    GRIP["value"] = 1.0
    r = open_gripper()
    TICKS["n"] += int(r.steps_executed)
    mark_done(r)


def do_close():
    GRIP["value"] = 0.0
    r = close_gripper()
    TICKS["n"] += int(r.steps_executed)
    mark_done(r)
    return r


def refine_from_wrist(prompts, prior, other_prior, want_red):
    # re-segment the object with the wrist camera from the hover pose
    best = None
    for prompt in prompts:
        for c in candidates("wrist", prompt):
            if not is_small(c, 0.12):
                continue
            if any(inside_xy(c, b, 0.0) for b in baskets):
                continue
            d = math.sqrt((c["cx"] - prior[0]) ** 2 + (c["cy"] - prior[1]) ** 2)
            if d > 0.05:
                continue
            if other_prior is not None:
                d2 = math.sqrt((c["cx"] - other_prior[0]) ** 2 + (c["cy"] - other_prior[1]) ** 2)
                if d2 < d:
                    continue
            key = c["score"] - 2.0 * d
            if c["color"] is not None:
                redness = c["color"][0] - c["color"][2]
                key += (redness if want_red else -redness) / 200.0
            if best is None or key > best[0]:
                best = (key, c)
    return None if best is None else best[1]


def pick(prompts, prior, other_prior, name):
    hover_z = rim_z + 0.20
    q0 = down_quat(0.0)
    do_open()
    servo((prior[0], prior[1], hover_z), q0, tol=0.01, label=name + " hover")
    ref = refine_from_wrist(prompts, prior, other_prior, name == "butter")
    if ref is None:
        log("refine failed; using prior", name)
        gx, gy, top = prior[0], prior[1], prior[2]
        yaw = 0.0
    else:
        gx, gy, top = ref["cx"], ref["cy"], ref["z95"]
        yaw = grasp_yaw(ref["points"])
        log("REFINED", name, round(gx, 4), round(gy, 4), "top", round(top, 4), "n", ref["n"], "score", round(ref["score"], 3),
            "ext", round(ref["x95"] - ref["x05"], 3), round(ref["y95"] - ref["y05"], 3))
    yaw = choose_yaw(gx, gy, yaw)
    q = down_quat(yaw)
    grasp_z = max(top - 0.015, table_z + 0.004)
    servo((gx, gy, top + 0.06), q, tol=0.008, label=name + " pre")
    servo((gx, gy, grasp_z), q, tol=0.006, chunk=0.02, max_ticks=40, label=name + " grasp")
    r = do_close()
    w = gripper_width()
    log("CLOSE", name, r.ok, "width", round(w, 3))
    servo((gx, gy, hover_z), q, tol=0.012, label=name + " lift")
    w2 = gripper_width()
    log("AFTER LIFT width", name, round(w2, 3))
    return q, (gx, gy, top), w2


def place(q, name, test_drop_at=None):
    hover_z = rim_z + 0.20
    bx, by = basket["cx"], basket["cy"]
    if test_drop_at is not None:
        servo((test_drop_at[0], test_drop_at[1], hover_z), q, tol=0.012, label=name + " TESTDROP transit")
        servo((test_drop_at[0], test_drop_at[1], table_z + 0.05), q, tol=0.01, label=name + " TESTDROP lower")
        do_open()
        command(get_robot_state().joint_positions["primary"], 8)
        servo((test_drop_at[0], test_drop_at[1], hover_z), q, tol=0.015, label=name + " TESTDROP retreat")
        return
    servo((bx, by, hover_z), q, tol=0.012, label=name + " transit")
    servo((bx, by, rim_z + 0.09), q, tol=0.01, label=name + " lower")
    do_open()
    command(get_robot_state().joint_positions["primary"], 8)
    servo((bx, by, hover_z), q, tol=0.015, label=name + " retreat")


HELD_MIN = 0.3


def pick_and_place(prompts, prior, other_prior, name, need):
    for attempt in range(3):
        if DONE["v"]:
            return True
        q, where, width = pick(prompts, prior, other_prior, name)
        if DONE["v"]:
            return True
        if width > HELD_MIN:
            if TEST_DROP and name == "butter" and not TESTED["v"]:
                TESTED["v"] = True
                place(q, name, (where[0], 0.5 * (where[1] + basket["y05"])))
            else:
                place(q, name)
            return True
        log("GRASP MISSED", name, "attempt", attempt, "width", round(width, 3))
        # re-localize from home-ish view for the retry
        do_open()
        groups2 = assign_objects()
        if need == "butter":
            g, other = pick_assignment(groups2, True, False)
        else:
            other, g = pick_assignment(groups2, False, True)
        if g is None:
            log("relocalize failed", name)
            continue
        prior = (g["cx"], g["cy"], max(m["z95"] for m in g["members"]))
    return False


butter_prior = (butter_g["cx"], butter_g["cy"], max(m["z95"] for m in butter_g["members"]))
popcorn_prior = (popcorn_g["cx"], popcorn_g["cy"], max(m["z95"] for m in popcorn_g["members"]))
ok_b = pick_and_place(BUTTER_PROMPTS, butter_prior, popcorn_prior, "butter", "butter")
ok_p = pick_and_place(POPCORN_PROMPTS, popcorn_prior, None, "popcorn", "popcorn")



def recover():
    q0 = down_quat(0.0)
    home_view = [float(v) for v in ee0.position]
    for round_i in range(3):
        if DONE["v"] or TICKS["n"] > 1900:
            return
        log("RECOVERY round", round_i, "ticks", TICKS["n"])
        servo((home_view[0], home_view[1], max(home_view[2], rim_z + 0.10)), q0, tol=0.01, label="recover view")
        groups3 = assign_objects()
        if not groups3:
            log("RECOVERY nothing found outside baskets")
            return
        if len(groups3) >= 2:
            gb, gp = pick_assignment(groups3, True, True)
            target = gb
            want = "butter"
            other = (gp["cx"], gp["cy"])
        else:
            target = groups3[0]
            want = "butter" if target["redness"] > 30.0 else "popcorn"
            other = None
        prior = (target["cx"], target["cy"], max(m["z95"] for m in target["members"]))
        prompts = BUTTER_PROMPTS if want == "butter" else POPCORN_PROMPTS
        log("RECOVERY target", want, round(prior[0], 3), round(prior[1], 3))
        pick_and_place(prompts, prior, other, want, want)


if not DONE["v"]:
    try:
        recover()
    except Exception as exc:
        log("RECOVERY error", exc)

report["done_observed"] = DONE["v"]
report["butter_placed"] = ok_b
report["popcorn_placed"] = ok_p
report["ticks"] = TICKS["n"]
report["log"] = LOG
result = report

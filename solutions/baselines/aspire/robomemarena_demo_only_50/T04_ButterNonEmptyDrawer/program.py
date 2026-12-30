import math

# T04_ButterNonEmptyDrawer
# Open+close top, middle, bottom drawer (in that order), look into each open drawer,
# then re-open the drawer that contains an object and drop the butter into it.
# Every pose is derived at runtime from perception (SAM masks + depth projection).

CAM = "agentview"
REPORT = {"events": [], "steps": 0}
STEP_LIMIT = 2500


def note(*parts):
    text = " ".join(str(p) for p in parts)
    print(text)
    REPORT["events"].append(text)


# ---------------------------------------------------------------- small math

def quantile(values, fraction):
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 0:
        return 0.0
    idx = int(round((len(ordered) - 1) * fraction))
    idx = max(0, min(len(ordered) - 1, idx))
    return ordered[idx]


def neg_score(item):
    return -item["score"]


def neg_height(item):
    return -item["med"][2]


def first_item(row):
    return row[0]


def third_item(row):
    return row[2]


def vadd(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def vscale(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def hdot(a, b):
    return a[0] * b[0] + a[1] * b[1]


def r3(v):
    return [round(float(x), 3) for x in v]


def quat_horizontal(approach_xy):
    # gripper pointing horizontally along approach_xy, fingers closing vertically
    alpha = math.atan2(approach_xy[1], approach_xy[0])
    half = (alpha - math.pi / 2.0) / 2.0
    cb = math.cos(half)
    sb = math.sin(half)
    c45 = math.cos(math.pi / 4.0)
    s45 = math.sin(math.pi / 4.0)
    return (cb * c45, -cb * s45, -sb * s45, sb * c45)


def quat_down(yaw):
    # gripper pointing down; yaw=0 -> fingers close along base y
    return (0.0, math.cos(yaw / 2.0), math.sin(yaw / 2.0), 0.0)


def wrap_half_turn(angle):
    # fingers are symmetric: map yaw into (-pi/2, pi/2]
    while angle > math.pi / 2.0:
        angle -= math.pi
    while angle <= -math.pi / 2.0:
        angle += math.pi
    return angle


# ---------------------------------------------------------------- API access

def base_frame():
    try:
        return get_robot_state().base_frame
    except Exception:
        return "robot_base"


def ee_position():
    try:
        pose = get_robot_state().end_effector_poses["primary"]
        p = pose.position
        return (float(p[0]), float(p[1]), float(p[2]))
    except Exception as exc:
        note("ee_position failed", exc)
        return None


def current_joints():
    try:
        return [float(v) for v in get_robot_state().joint_positions["primary"]]
    except Exception:
        return None


def seg_candidates(result):
    """Return list of (candidate, score, box) from a SegmentationSet."""
    out = []
    try:
        if not result.ok:
            return out
    except Exception:
        pass
    segs = None
    try:
        segs = list(result.segmentations)
    except Exception:
        segs = None
    if segs is not None:
        for index, cand in enumerate(segs):
            score = None
            try:
                score = float(cand.score)
            except Exception:
                try:
                    score = float(result.scores[index])
                except Exception:
                    score = 0.0
            box = None
            try:
                box = [float(v) for v in cand.box_xyxy]
            except Exception:
                try:
                    box = [float(v) for v in result.boxes[index]]
                except Exception:
                    box = None
            out.append((cand, score, box))
        return out
    try:
        masks = list(result.masks)
        for index, mask in enumerate(masks):
            try:
                score = float(result.scores[index])
            except Exception:
                score = 0.0
            try:
                box = [float(v) for v in result.boxes[index]]
            except Exception:
                box = None
            out.append((mask, score, box))
    except Exception as exc:
        note("seg_candidates: no masks", exc)
    return out


def cand_points(cand):
    frame = base_frame()
    cloud = None
    try:
        cloud = mask_to_point_cloud(cand, CAM, target_frame=frame)
    except Exception as exc:
        try:
            cloud = mask_to_point_cloud(cand.mask, CAM, target_frame=frame)
        except Exception as exc2:
            note("mask_to_point_cloud failed", exc, exc2)
            return []
    try:
        pts = cloud.points
        return [(float(p[0]), float(p[1]), float(p[2])) for p in pts]
    except Exception as exc:
        note("point cloud read failed", exc)
        return []


def describe(pts):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    zs = [p[2] for p in pts]
    med = (quantile(xs, 0.5), quantile(ys, 0.5), quantile(zs, 0.5))
    lo = (quantile(xs, 0.1), quantile(ys, 0.1), quantile(zs, 0.1))
    hi = (quantile(xs, 0.9), quantile(ys, 0.9), quantile(zs, 0.9))
    lo5 = (quantile(xs, 0.05), quantile(ys, 0.05), quantile(zs, 0.05))
    hi5 = (quantile(xs, 0.95), quantile(ys, 0.95), quantile(zs, 0.95))
    return {"med": med, "lo": lo, "hi": hi, "lo5": lo5, "hi5": hi5, "n": len(pts)}


def detect(prompt, max_cands=6, min_score=0.05, min_points=8):
    found = []
    try:
        result = segment_text(CAM, prompt)
    except Exception as exc:
        note("segment_text failed", prompt, exc)
        return found
    cands = seg_candidates(result)
    for cand, score, box in cands[:max_cands]:
        if score < min_score:
            continue
        pts = cand_points(cand)
        if len(pts) < min_points:
            continue
        info = describe(pts)
        info["score"] = score
        info["box"] = box
        info["prompt"] = prompt
        info["pts"] = pts
        found.append(info)
    note("detect", str(prompt), [(round(f["score"], 2), r3(f["med"]), f["n"]) for f in found])
    return found


# ---------------------------------------------------------------- motion

def add_steps(res):
    try:
        n = int(res.steps_executed)
    except Exception:
        n = 0
    REPORT["steps"] += n
    return n


def res_text(res):
    parts = []
    try:
        parts.append("ok=" + str(bool(res.ok)))
    except Exception:
        pass
    try:
        parts.append("status=" + str(res.status))
    except Exception:
        pass
    try:
        if res.error is not None:
            parts.append("error=" + str(res.error)[:200])
    except Exception:
        pass
    return " ".join(parts)


def terminated(res):
    try:
        if bool(res.terminated) or bool(res.truncated):
            return True
    except Exception:
        pass
    return False


def move(position, quat, label, tol=0.01, max_steps=150, strategy=None):
    pose = Pose(tuple(float(v) for v in position), tuple(float(v) for v in quat), base_frame())
    budget = max_steps
    for attempt in range(3):
        if REPORT["steps"] + 5 > STEP_LIMIT:
            note("move", label, "skipped: step budget exhausted")
            return False
        try:
            if strategy is None:
                res = move_to_pose(pose, tolerance=tol, max_steps=budget)
            else:
                res = move_to_pose(pose, tolerance=tol, max_steps=budget, strategy=strategy)
        except Exception as exc:
            note("move", label, "exception", exc)
            return False
        n = add_steps(res)
        text = res_text(res)
        ok = False
        try:
            ok = bool(res.ok)
        except Exception:
            ok = False
        here = ee_position()
        err = None
        if here is not None:
            err = math.sqrt(sum((here[i] - position[i]) ** 2 for i in range(3)))
        note("move", label, "target", r3(position), "steps", n, "total", REPORT["steps"], text,
             "pos_err", None if err is None else round(err, 4))
        if terminated(res):
            REPORT["terminated"] = True
        if ok:
            return True
        if n == 0 and "max_steps" in text and budget < 600:
            budget = budget * 2
            continue
        if err is not None and err < max(2.5 * tol, 0.02):
            return True
        if n == 0 and attempt == 0 and strategy is None:
            # planning-level refusal: one retry through a staged midpoint is done by callers
            return False
        return False
    return False


def gripper(open_it, label):
    if REPORT["steps"] + 5 > STEP_LIMIT:
        return None
    try:
        res = open_gripper() if open_it else close_gripper()
        n = add_steps(res)
        note("gripper", "open" if open_it else "close", label, "steps", n, "total", REPORT["steps"], res_text(res))
        return res
    except Exception as exc:
        note("gripper exception", label, exc)
        return None


def hold(ticks, grip):
    try:
        state = get_robot_state()
        joints = state.joint_positions["primary"]
        emb = state.embodiment
    except Exception as exc:
        note("hold: state read failed", exc)
        return
    for tick in range(ticks):
        if REPORT["steps"] + 2 > STEP_LIMIT:
            return
        try:
            try:
                cmd = ArmCommand("joint_position", joints, gripper_position=grip, embodiment=emb)
            except Exception:
                cmd = ArmCommand("joint_position", joints, gripper_position=grip)
            res = step(RobotAction(arms={"primary": cmd}))
            REPORT["steps"] += 1
        except Exception as exc:
            note("hold: step failed", exc)
            return


# ---------------------------------------------------------------- perception: scene

def find_handles():
    pool = []
    for prompt in ("drawer handle", "handle", "cabinet handle", "metal handle"):
        for info in detect(prompt, max_cands=8, min_score=0.1):
            pool.append(info)
        if len(cluster_handles(pool)) >= 3:
            break
    return cluster_handles(pool)


def cluster_handles(pool):
    if len(pool) == 0:
        return []
    best = []
    best_key = None
    for anchor in pool:
        members = []
        for info in pool:
            dx = info["med"][0] - anchor["med"][0]
            dy = info["med"][1] - anchor["med"][1]
            if math.sqrt(dx * dx + dy * dy) < 0.06:
                members.append(info)
        # merge duplicates of the same handle (similar height)
        members = sorted(members, key=neg_score)
        uniq = []
        for m in members:
            dup = False
            for u in uniq:
                if abs(u["med"][2] - m["med"][2]) < 0.03:
                    dup = True
            if not dup:
                uniq.append(m)
        uniq = uniq[:3]
        key = (len(uniq), sum(m["score"] for m in uniq))
        if best_key is None or key > best_key:
            best_key = key
            best = uniq
    return sorted(best, key=neg_height)


def find_cabinet(exclude_near):
    for prompt in ("cabinet", "wooden cabinet", "drawer cabinet", "dresser", "chest of drawers"):
        found = detect(prompt, max_cands=5, min_score=0.2, min_points=100)
        good = []
        for info in found:
            # the cabinet must contain the handles horizontally (bounding box around them)
            ok = True
            for h in exclude_near:
                if not (info["lo5"][0] - 0.05 <= h[0] <= info["hi5"][0] + 0.05 and
                        info["lo5"][1] - 0.05 <= h[1] <= info["hi5"][1] + 0.05):
                    ok = False
            if ok:
                good.append(info)
        if len(good) > 0:
            return sorted(good, key=neg_score)[0]
    return None


def pull_direction(handles, cabinet):
    hx = sum(h["med"][0] for h in handles) / len(handles)
    hy = sum(h["med"][1] for h in handles) / len(handles)
    if cabinet is not None:
        cx = 0.5 * (cabinet["lo5"][0] + cabinet["hi5"][0])
        cy = 0.5 * (cabinet["lo5"][1] + cabinet["hi5"][1])
        dx = hx - cx
        dy = hy - cy
        note("cabinet box center", r3((cx, cy)), "handles center", r3((hx, hy)), "d", r3((dx, dy)))
        if abs(dx) > 1e-6 or abs(dy) > 1e-6:
            # furniture faces are axis aligned with the room: snap to the dominant axis
            if abs(dx) >= abs(dy):
                return (1.0 if dx > 0 else -1.0, 0.0)
            return (0.0, 1.0 if dy > 0 else -1.0)
    # fallback: the face carrying the handles is the one seen by the camera most squarely;
    # pull towards the robot's side of the cabinet along the dominant handle offset from the robot
    note("pull_direction fallback")
    if abs(hy) >= abs(hx):
        return (0.0, -1.0 if hy > 0 else 1.0)
    return (-1.0 if hx > 0 else 1.0, 0.0)


def butter_score_objects():
    prompts = ("butter", "butter package", "small red box", "box of butter", "stick of butter")
    objects = []
    for prompt in prompts:
        found = detect(prompt, max_cands=6, min_score=0.02, min_points=10)
        if len(found) == 0:
            continue
        top = max(f["score"] for f in found)
        for f in found:
            rel = f["score"] / top if top > 0 else 0.0
            matched = None
            for o in objects:
                dx = o["med"][0] - f["med"][0]
                dy = o["med"][1] - f["med"][1]
                dz = o["med"][2] - f["med"][2]
                if math.sqrt(dx * dx + dy * dy + dz * dz) < 0.03:
                    matched = o
            if matched is None:
                f2 = dict(f)
                f2["rels"] = [rel]
                f2["prompts"] = [prompt]
                objects.append(f2)
            else:
                if prompt not in matched["prompts"]:
                    matched["rels"].append(rel)
                    matched["prompts"].append(prompt)
                if f["n"] > matched["n"]:
                    keep_rels = matched["rels"]
                    keep_prompts = matched["prompts"]
                    for k in ("med", "lo", "hi", "lo5", "hi5", "n", "pts", "box", "score"):
                        matched[k] = f[k]
                    matched["rels"] = keep_rels
                    matched["prompts"] = keep_prompts
    return objects, len(prompts)


def find_butter(cabinet):
    objects, nprompts = butter_score_objects()
    rows = []
    for o in objects:
        # objects that sit on/inside the cabinet are not the loose butter on the table
        if cabinet is not None:
            if (cabinet["lo5"][0] - 0.02 <= o["med"][0] <= cabinet["hi5"][0] + 0.02 and
                    cabinet["lo5"][1] - 0.02 <= o["med"][1] <= cabinet["hi5"][1] + 0.02):
                continue
        sx = o["hi"][0] - o["lo"][0]
        sy = o["hi"][1] - o["lo"][1]
        sz = o["hi"][2] - o["lo"][2]
        rel = sum(o["rels"]) / float(nprompts)
        size = sx + sy + sz
        rows.append((o, rel, size))
        note("butter cand", r3(o["med"]), "rel", round(rel, 2), "size", round(size, 3),
             "spans", r3((sx, sy, sz)), "n", o["n"], o["prompts"])
    if len(rows) == 0:
        return None
    best_rel = max(r[1] for r in rows)
    plausible = [r for r in rows if r[1] >= 0.45 * best_rel]
    # butter is the small package; SAM ranks the bigger carton similarly, so pick the
    # smallest plausible package by observed 3-D extent
    plausible = sorted(plausible, key=third_item)
    return plausible[0][0]


def principal_yaw(pts):
    mx = sum(p[0] for p in pts) / len(pts)
    my = sum(p[1] for p in pts) / len(pts)
    sxx = 0.0
    syy = 0.0
    sxy = 0.0
    for p in pts:
        dx = p[0] - mx
        dy = p[1] - my
        sxx += dx * dx
        syy += dy * dy
        sxy += dx * dy
    return 0.5 * math.atan2(2.0 * sxy, sxx - syy), sxx, syy


# ---------------------------------------------------------------- perception: drawer content

def drawer_evidence(closed_grasp, pull_u, pull_dist):
    lat = (-pull_u[1], pull_u[0])
    best = 0.0
    hits = []
    prompts = ("object in the drawer", "object inside the drawer", "blue box", "toy", "item")
    for prompt in prompts:
        for f in detect(prompt, max_cands=6, min_score=0.1, min_points=6):
            rel = (f["med"][0] - closed_grasp[0], f["med"][1] - closed_grasp[1])
            s = hdot(rel, pull_u)
            l = hdot(rel, lat)
            dz = f["med"][2] - closed_grasp[2]
            # extent of the candidate across the drawer: rejects the drawer itself
            ls = [hdot((p[0] - closed_grasp[0], p[1] - closed_grasp[1]), lat) for p in f["pts"]]
            ss = [hdot((p[0] - closed_grasp[0], p[1] - closed_grasp[1]), pull_u) for p in f["pts"]]
            lspan = quantile(ls, 0.9) - quantile(ls, 0.1)
            sspan = quantile(ss, 0.9) - quantile(ss, 0.1)
            inside = (-0.02 <= s <= pull_dist - 0.03) and (abs(l) <= 0.12) and (-0.10 <= dz <= 0.05)
            small = lspan < 0.12 and sspan < 0.10
            note("  drawer cand", str(prompt), round(f["score"], 2), "s", round(s, 3), "l", round(l, 3),
                 "dz", round(dz, 3), "spans", round(lspan, 3), round(sspan, 3), "inside", inside, "small", small)
            if inside and small:
                hits.append(f["score"])
                if f["score"] > best:
                    best = f["score"]
        if best >= 0.5:
            break
    return best, hits


# ---------------------------------------------------------------- drawer routine

def grasp_handle(info, label):
    g = info["grasp"]
    pre = info["pre"]
    q = info["quat"]
    if not move(pre, q, label + " pre-grasp", tol=0.015, max_steps=200):
        mid = vadd(pre, vscale((info["u"][0], info["u"][1], 0.0), 0.05))
        mid = (mid[0], mid[1], mid[2] + 0.05)
        move(mid, q, label + " pre-grasp staged", tol=0.03, max_steps=200)
        move(pre, q, label + " pre-grasp retry", tol=0.02, max_steps=200)
    move(g, q, label + " grasp approach", tol=0.012, max_steps=100)
    gripper(False, label)


def pull_open(info, label, dist):
    g = info["grasp"]
    q = info["quat"]
    u3 = (info["u"][0], info["u"][1], 0.0)
    full = vadd(g, vscale(u3, dist))
    move(full, q, label + " pull", tol=0.015, max_steps=120)
    here = ee_position()
    if here is None:
        return dist
    opened = hdot((here[0] - g[0], here[1] - g[1]), info["u"])
    note(label, "opened by", round(opened, 3))
    return opened


def push_close(info, label):
    g = info["grasp"]
    q = info["quat"]
    u3 = (info["u"][0], info["u"][1], 0.0)
    deep = vadd(g, vscale(u3, -0.008))
    move(deep, q, label + " push closed", tol=0.02, max_steps=100)
    here = ee_position()
    if here is not None:
        note(label, "closed residual", round(hdot((here[0] - g[0], here[1] - g[1]), info["u"]), 3))


def release_and_back(info, label, from_pos, back=0.08):
    gripper(True, label)
    u3 = (info["u"][0], info["u"][1], 0.0)
    here = ee_position()
    if here is None:
        here = from_pos
    move(vadd(here, vscale(u3, back)), info["quat"], label + " retreat", tol=0.02, max_steps=100)


# ---------------------------------------------------------------- main

def main():
    ctx = get_task_context()
    language = ""
    try:
        language = str(ctx.language)
    except Exception:
        pass
    REPORT["task"] = language
    note("task:", language)
    try:
        note("controller:", str(cam_robomemarena.get_controller_metadata())[:600])
    except Exception as exc:
        note("controller metadata unavailable", exc)
    home_pos = ee_position()
    note("home ee", None if home_pos is None else r3(home_pos), "frame", base_frame())

    # ---- scene perception from the untouched view
    handles = find_handles()
    note("handles", [(r3(h["med"]), round(h["score"], 2)) for h in handles])
    if len(handles) == 0:
        raise ValueError("no drawer handles detected")
    cabinet = find_cabinet([h["med"] for h in handles])
    if cabinet is not None:
        note("cabinet lo5", r3(cabinet["lo5"]), "hi5", r3(cabinet["hi5"]))
    u = pull_direction(handles, cabinet)
    approach = (-u[0], -u[1])
    quat_h = quat_horizontal(approach)
    note("pull direction", r3(u), "quat_h", r3(quat_h))
    butter = find_butter(cabinet)
    if butter is not None:
        note("butter", r3(butter["med"]), "lo", r3(butter["lo"]), "hi", r3(butter["hi"]))
    REPORT["butter"] = None if butter is None else r3(butter["med"])

    names = ("top", "middle", "bottom")
    drawers = []
    for index, h in enumerate(handles):
        med = h["med"]
        grasp = (med[0] + approach[0] * 0.005, med[1] + approach[1] * 0.005, med[2])
        pre = (grasp[0] + u[0] * 0.08, grasp[1] + u[1] * 0.08, grasp[2])
        name = names[index] if index < 3 else "extra%d" % index
        drawers.append({"name": name, "grasp": grasp, "pre": pre, "quat": quat_h, "u": u,
                        "evidence": 0.0, "opened": 0.0})
    note("drawers", [(d["name"], r3(d["grasp"])) for d in drawers])
    REPORT["drawers"] = [(d["name"], r3(d["grasp"])) for d in drawers]

    gripper(True, "initial open")
    pull_dist = 0.17

    # ---- check each drawer in order: open, look, close
    for d in drawers:
        label = d["name"]
        grasp_handle(d, label)
        opened = pull_open(d, label, pull_dist)
        d["opened"] = opened
        evidence, hits = drawer_evidence(d["grasp"], u, max(opened, 0.08))
        d["evidence"] = evidence
        note(label, "content evidence", round(evidence, 3), "hits", [round(v, 2) for v in hits])
        push_close(d, label)
        release_and_back(d, label, d["grasp"])

    REPORT["evidence"] = [(d["name"], round(d["evidence"], 3), round(d["opened"], 3)) for d in drawers]
    target = drawers[0]
    for d in drawers:
        if d["evidence"] > target["evidence"]:
            target = d
    note("target drawer", target["name"], "evidence", round(target["evidence"], 3))
    REPORT["target"] = target["name"]

    # ---- re-open the target drawer and leave it open
    grasp_handle(target, target["name"] + " reopen")
    opened = pull_open(target, target["name"] + " reopen", pull_dist)
    if opened < 0.05:
        opened = pull_dist
    open_pos = ee_position()
    release_and_back(target, target["name"] + " reopen", target["grasp"], back=0.06)

    # clearance height: above the open drawer walls and the loose objects on the table
    lift_z = target["grasp"][2] + 0.10
    here = ee_position()
    if here is not None:
        move((here[0], here[1], lift_z), quat_h, "lift clear of drawer", tol=0.02, max_steps=150)

    if butter is None:
        # one more look now that the arm is out of the scene centre
        butter = find_butter(cabinet)
        if butter is None:
            raise ValueError("butter not found")

    # ---- pick the butter top-down
    yaw, sxx, syy = principal_yaw(butter["pts"])
    yaw = wrap_half_turn(yaw)
    note("butter principal yaw deg", round(yaw * 180 / math.pi, 1), "var", round(sxx, 5), round(syy, 5))
    top_z = butter["hi"][2]
    low_z = butter["lo5"][2]
    grasp_z = max(top_z - 0.008, low_z + 0.004)
    bx = butter["med"][0]
    by = butter["med"][1]
    qd = quat_down(yaw)
    high_z = max(top_z + 0.15, lift_z)
    gripper(True, "pre butter")
    if not move((bx, by, high_z), qd, "over butter high", tol=0.02, max_steps=200):
        move((bx, by, top_z + 0.10), qd, "over butter low", tol=0.02, max_steps=200)
    move((bx, by, grasp_z + 0.04), qd, "butter approach", tol=0.01, max_steps=100)
    move((bx, by, grasp_z), qd, "butter grasp", tol=0.008, max_steps=60)
    gripper(False, "butter")
    move((bx, by, grasp_z + 0.10), qd, "butter lift", tol=0.015, max_steps=100)

    # ---- transport over the open drawer
    u3 = (u[0], u[1], 0.0)
    depth_s = 0.45 * opened
    drop_xy = vadd(target["grasp"], vscale(u3, depth_s))
    release_z = target["grasp"][2] + 0.07
    # preferred: fingers parallel to the cabinet face so the hand stays clear of the face
    drop_yaw = wrap_half_turn(math.atan2(u[1], u[0]))
    groups = [[quat_down(drop_yaw), quat_down(drop_yaw + math.pi)], [qd]]
    pref_z = max(target["grasp"][2] + 0.12, top_z + 0.15)
    z_opts = [pref_z, pref_z - 0.03, pref_z - 0.06, release_z + 0.03]
    lat = (-u[1], u[0])
    # shifting the drop point across the drawer towards the robot shortens the reach
    toward = -1.0 if hdot(lat, drop_xy) > 0 else 1.0
    lat_opts = [0.0, 0.025, 0.05]
    cur = current_joints()
    plan = None
    for group in groups:
        for lat_off in lat_opts:
            pt = (drop_xy[0] + lat[0] * toward * lat_off, drop_xy[1] + lat[1] * toward * lat_off)
            for z in z_opts:
                if z < release_z + 0.02:
                    continue
                costs = []
                for qo in group:
                    try:
                        ik_a = solve_ik(Pose((pt[0], pt[1], z), qo, base_frame()))
                        ik_b = solve_ik(Pose((pt[0], pt[1], release_z), qo, base_frame()))
                        if bool(ik_a.ok) and bool(ik_b.ok):
                            cost = 0.0
                            if cur is not None:
                                cost = sum(abs(float(a1) - b1) for a1, b1 in zip(ik_a.joint_positions, cur))
                            costs.append((cost, qo))
                    except Exception as exc:
                        note("drop ik probe failed", exc)
                note("drop probe lat", lat_off, "z", round(z, 3), "feasible", [round(c[0], 2) for c in costs])
                if len(costs) > 0:
                    costs = sorted(costs, key=first_item)
                    plan = (z, costs[0][1], pt)
                    break
            if plan is not None:
                break
        if plan is not None:
            break
    if plan is None:
        pt = (drop_xy[0] + lat[0] * toward * 0.04, drop_xy[1] + lat[1] * toward * 0.04)
        plan = (release_z + 0.05, groups[0][0], pt)
        note("drop probe: nothing feasible, using default")
    drop_xy = (plan[2][0], plan[2][1], drop_xy[2])
    carry_z = plan[0]
    chosen = plan[1]
    note("drop plan", r3(drop_xy), "carry_z", round(carry_z, 3), "release_z", round(release_z, 3), "quat", r3(chosen))
    here = ee_position()
    if here is not None:
        move((here[0], here[1], carry_z), qd, "butter raise to carry height", tol=0.02, max_steps=150)
        mid = (0.5 * (here[0] + drop_xy[0]), 0.5 * (here[1] + drop_xy[1]), carry_z)
        move(mid, chosen, "carry midpoint", tol=0.03, max_steps=150)
    move((drop_xy[0], drop_xy[1], carry_z), chosen, "over drawer", tol=0.015, max_steps=200)
    move((drop_xy[0], drop_xy[1], release_z), chosen, "release height", tol=0.012, max_steps=100)
    gripper(True, "drop butter")
    hold(10, 1.0)
    move((drop_xy[0], drop_xy[1], carry_z), chosen, "retreat up", tol=0.03, max_steps=100)
    hold(5, 1.0)
    REPORT["done"] = True


try:
    main()
except Exception as exc:
    note("program aborted:", exc)
    REPORT["error"] = str(exc)

result = REPORT

# T18_ChocolateButterCabinet -- move the two small boxes (chocolate, butter) from the top of
# cabinet1 onto the top of cabinet2.  Every position is derived at runtime from perception:
#   1. agentview: segment the two cabinets, estimate each top height / footprint from depth;
#      decide which one carries the objects (= cabinet1).
#   2. hover above cabinet1, segment the objects in the wrist camera, project to 3-D, keep points
#      above the cabinet top, split merged masks, pick one object.
#   3. top-down grasp low on the object, lift, carry to a slot on cabinet2, lower, release.
#   4. repeat until no object is left on cabinet1 (bounded attempts / step budget).
import math

report = {"events": [], "placed": 0, "attempts": 0}
STEP_BUDGET = 2350
steps_used = [0]
stop_flag = [False]


def note(msg):
    print(msg)
    if len(report["events"]) < 120:
        report["events"].append(str(msg)[:300])


# ----------------------------------------------------------------- small numeric helpers
def quantile(values, fraction):
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 0:
        return 0.0
    idx = int((len(ordered) - 1) * fraction)
    return ordered[idx]


def dist2(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


def fmt(v):
    try:
        return "(" + ", ".join("%.3f" % float(x) for x in v) + ")"
    except Exception:
        return str(v)


# ----------------------------------------------------------------- robot state helpers
def robot_state():
    return get_robot_state()


def eef_pose():
    st = robot_state()
    pose = st.end_effector_poses["primary"]
    pos = tuple(float(x) for x in pose.position)
    quat = tuple(float(x) for x in pose.quaternion_wxyz)
    return pos, quat


def gripper_reading():
    st = robot_state()
    raw = None
    try:
        raw = st.gripper_positions["primary"]
    except Exception:
        raw = None
    if raw is None:
        try:
            raw = st.grippers["primary"]
        except Exception:
            raw = None
    if raw is None:
        return None
    try:
        return abs(float(raw))
    except Exception:
        pass
    try:
        return abs(float(raw.position))
    except Exception:
        pass
    try:
        return sum(abs(float(t)) for t in raw)
    except Exception:
        return None


def account(res, label):
    n = 0
    try:
        n = int(res.steps_executed)
    except Exception:
        n = 0
    steps_used[0] = steps_used[0] + n
    term = False
    for probe in (0, 1, 2):
        try:
            if probe == 0:
                term = term or bool(res.terminated)
            elif probe == 1:
                term = term or bool(res.truncated)
            else:
                term = term or bool(res.done)
        except Exception:
            pass
    ok = False
    try:
        ok = bool(res.ok)
    except Exception:
        ok = False
    status = ""
    try:
        status = str(res.status)
    except Exception:
        status = ""
    err = ""
    if not ok:
        try:
            err = str(res.error)[:160]
        except Exception:
            err = ""
    note("%s ok=%s status=%s steps=%d total=%d term=%s %s" % (label, ok, status, n, steps_used[0], term, err))
    if term:
        stop_flag[0] = True
    return ok, n


# ----------------------------------------------------------------- motion helpers
base_frame = robot_state().base_frame
HOME_POS, Q_DOWN = eef_pose()
note("base_frame=%s home_eef=%s quat=%s" % (base_frame, fmt(HOME_POS), fmt(Q_DOWN)))
CURO = MotionStrategy(trajectory_planner="curobo")


def move_once(pos, quat, tol, max_steps, strategy, label):
    pose = Pose(tuple(float(x) for x in pos), tuple(quat), base_frame)
    try:
        if strategy is None:
            res = move_to_pose(pose, tolerance=tol, max_steps=max_steps)
        else:
            res = move_to_pose(pose, tolerance=tol, max_steps=max_steps, strategy=strategy)
    except Exception as exc:
        note("%s exception %s" % (label, str(exc)[:200]))
        return False, 0
    return account(res, label)


def goto(pos, quat=None, tol=0.012, max_steps=300, label="move"):
    if stop_flag[0] or steps_used[0] > STEP_BUDGET:
        stop_flag[0] = True
        return False
    if quat is None:
        quat = Q_DOWN
    ok, n = move_once(pos, quat, tol, max_steps, None, label)
    if ok:
        return True
    if n == 0:
        # planning/IK problem: try the collision-aware planner, then a longer step cap
        ok, n = move_once(pos, quat, tol, max_steps, CURO, label + "/curobo")
        if ok:
            return True
        if n == 0:
            ok, n = move_once(pos, quat, tol * 1.5, max_steps * 2, None, label + "/long")
            if ok:
                return True
    # partial convergence: re-issue once (servo calls accumulate)
    ok, n = move_once(pos, quat, tol * 1.5, max_steps, None, label + "/retry")
    if ok:
        return True
    cur, cq = eef_pose()
    err = math.sqrt(sum((cur[i] - pos[i]) ** 2 for i in range(3)))
    note("%s final pos err %.3f at %s" % (label, err, fmt(cur)))
    return err < 0.03


def goto_linear(target, quat=None, seg=0.10, tol=0.012, label="lin"):
    cur, cq = eef_pose()
    d = math.sqrt(sum((target[i] - cur[i]) ** 2 for i in range(3)))
    n = max(1, int(math.ceil(d / seg)))
    ok = True
    for k in range(1, n + 1):
        f = float(k) / n
        p = tuple(cur[i] + (target[i] - cur[i]) * f for i in range(3))
        t = tol if k == n else max(tol, 0.02)
        ok = goto(p, quat, tol=t, label="%s[%d/%d]" % (label, k, n))
        if stop_flag[0]:
            return False
    return ok


def settle(ticks, grip):
    try:
        st = robot_state()
        joints = list(st.joint_positions["primary"])
    except Exception:
        return
    for tick in range(ticks):
        if stop_flag[0]:
            return
        try:
            try:
                cmd = ArmCommand("joint_position", joints, gripper_position=grip, embodiment=st.embodiment)
            except Exception:
                cmd = ArmCommand("joint_position", joints, gripper_position=grip)
            res = step(RobotAction(arms={"primary": cmd}))
            steps_used[0] = steps_used[0] + 1
            try:
                if bool(res.terminated) or bool(res.truncated):
                    stop_flag[0] = True
            except Exception:
                pass
        except Exception as exc:
            note("settle failed %s" % str(exc)[:120])
            return


def do_open(label):
    try:
        res = open_gripper()
        account(res, label)
    except Exception as exc:
        note("%s exception %s" % (label, str(exc)[:160]))


def do_close(label):
    try:
        res = close_gripper()
        account(res, label)
    except Exception as exc:
        note("%s exception %s" % (label, str(exc)[:160]))


# ----------------------------------------------------------------- perception helpers
def seg_candidates(camera, prompt, limit):
    out = []
    try:
        seg = segment_text(camera, prompt)
    except Exception as exc:
        note("segment_text(%s,%s) exception %s" % (camera, prompt, str(exc)[:120]))
        return out
    try:
        if not seg.ok:
            return out
    except Exception:
        pass
    items = None
    try:
        items = list(seg.segmentations)
    except Exception:
        items = None
    if items is not None:
        for c in items[:limit]:
            sc = 0.0
            try:
                sc = float(c.score)
            except Exception:
                sc = 0.0
            out.append((sc, c))
        return out
    try:
        masks = list(seg.masks)
        scores = list(seg.scores)
        for i in range(min(limit, len(masks))):
            out.append((float(scores[i]), masks[i]))
    except Exception:
        pass
    return out


def cloud_points(cand, camera):
    pc = None
    try:
        pc = mask_to_point_cloud(cand, camera, target_frame=base_frame)
    except Exception:
        pc = None
    if pc is None:
        try:
            pc = mask_to_point_cloud(cand.mask, camera, target_frame=base_frame)
        except Exception as exc:
            note("mask_to_point_cloud failed %s" % str(exc)[:120])
            return []
    pts = []
    try:
        for p in pc.points:
            pts.append((float(p[0]), float(p[1]), float(p[2])))
    except Exception:
        return []
    return pts


def mode_top(pts):
    """Height of the dominant horizontal surface among the upper half of the points."""
    zs = [p[2] for p in pts]
    zmed = quantile(zs, 0.5)
    bins = {}
    for z in zs:
        if z < zmed - 0.002:
            continue
        b = int(math.floor(z / 0.005))
        bins[b] = bins.get(b, 0) + 1
    best = None
    best_n = -1
    for b in bins:
        if bins[b] > best_n:
            best_n = bins[b]
            best = b
    if best is None:
        return zmed
    sel = [z for z in zs if abs(z - (best + 0.5) * 0.005) <= 0.006]
    return quantile(sel, 0.5)


def split_wide(pts, max_extent):
    """Split a cloud that spans two separated things along the wider horizontal axis."""
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    ex = quantile(xs, 0.98) - quantile(xs, 0.02)
    ey = quantile(ys, 0.98) - quantile(ys, 0.02)
    if max(ex, ey) <= max_extent:
        return [pts]
    axis = 0 if ex >= ey else 1
    vals = sorted(p[axis] for p in pts)
    lo = int(len(vals) * 0.15)
    hi = int(len(vals) * 0.85)
    best_gap = 0.0
    cut = vals[len(vals) // 2]
    for i in range(lo, hi - 1):
        g = vals[i + 1] - vals[i]
        if g > best_gap:
            best_gap = g
            cut = 0.5 * (vals[i] + vals[i + 1])
    if best_gap < 0.03:
        return [pts]
    a = [p for p in pts if p[axis] < cut]
    b = [p for p in pts if p[axis] >= cut]
    return [a, b]


def cabinet_info(pts, score, prompt):
    if len(pts) < 40:
        return None
    top = mode_top(pts)
    tp = [p for p in pts if abs(p[2] - top) <= 0.010]
    if len(tp) < 15:
        return None
    x0 = quantile([p[0] for p in tp], 0.02)
    x1 = quantile([p[0] for p in tp], 0.98)
    y0 = quantile([p[1] for p in tp], 0.02)
    y1 = quantile([p[1] for p in tp], 0.98)
    dx = x1 - x0
    dy = y1 - y0
    info = {"top": top, "x0": x0, "x1": x1, "y0": y0, "y1": y1,
            "center": (0.5 * (x0 + x1), 0.5 * (y0 + y1)), "score": score, "prompt": prompt,
            "n": len(pts), "ntop": len(tp)}
    if dx < 0.06 or dy < 0.06 or dx > 0.42 or dy > 0.42:
        note("cab reject dims %.3f x %.3f top %.3f c %s (%s)" % (dx, dy, top, fmt(info["center"]), prompt))
        return None
    if dist2(info["center"], HOME_POS) > 0.85:
        note("cab reject far c %s (%s)" % (fmt(info["center"]), prompt))
        return None
    return info


def find_cabinets():
    found = []
    for prompt in ("cabinet", "black cabinet", "dark wooden cabinet", "wooden cabinet", "nightstand",
                   "black box", "dark cube"):
        for sc, cand in seg_candidates("agentview", prompt, 6):
            pts = cloud_points(cand, "agentview")
            if len(pts) < 40:
                continue
            for part in split_wide(pts, 0.42):
                info = cabinet_info(part, sc, prompt)
                if info is None:
                    continue
                dup = False
                for other in found:
                    if dist2(other["center"], info["center"]) < 0.10:
                        dup = True
                        if info["score"] > other["score"] and info["prompt"] == other["prompt"]:
                            pass
                if not dup:
                    found.append(info)
                    note("cabinet cand %s top %.3f x[%.3f,%.3f] y[%.3f,%.3f] score %.2f (%s)" % (
                        fmt(info["center"]), info["top"], info["x0"], info["x1"], info["y0"], info["y1"], sc, prompt))
        if len(found) >= 2:
            break
    best = None
    best_val = -1e9
    for i in range(len(found)):
        for j in range(i + 1, len(found)):
            a = found[i]
            b = found[j]
            d = dist2(a["center"], b["center"])
            dz = abs(a["top"] - b["top"])
            if d < 0.18 or d > 1.1 or dz > 0.08:
                continue
            val = a["score"] + b["score"] - 5.0 * dz
            if val > best_val:
                best_val = val
                best = (a, b)
    return best, found


def inside(cab, p, margin):
    return (cab["x0"] - margin <= p[0] <= cab["x1"] + margin) and (cab["y0"] - margin <= p[1] <= cab["y1"] + margin)


OBJ_PROMPTS = ("chocolate pudding box", "butter box", "small box", "box")


def describe_blob(pts):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    zs = [p[2] for p in pts]
    x0 = quantile(xs, 0.03)
    x1 = quantile(xs, 0.97)
    y0 = quantile(ys, 0.03)
    y1 = quantile(ys, 0.97)
    top = quantile(zs, 0.9)
    # centre from the top face only: side faces seen in perspective bias the full-cloud centre
    tp = [p for p in pts if p[2] >= top - 0.010]
    if len(tp) >= 10:
        cx = 0.5 * (quantile([p[0] for p in tp], 0.05) + quantile([p[0] for p in tp], 0.95))
        cy = 0.5 * (quantile([p[1] for p in tp], 0.05) + quantile([p[1] for p in tp], 0.95))
    else:
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
    return {"center": (cx, cy), "x0": x0, "x1": x1, "y0": y0, "y1": y1,
            "top": top, "n": len(pts), "pts": pts}


def two_means(pts):
    c0 = pts[0]
    for p in pts:
        if p[2] > c0[2]:
            c0 = p
    c1 = c0
    best = -1.0
    for p in pts:
        d = (p[0] - c0[0]) ** 2 + (p[1] - c0[1]) ** 2
        if d > best:
            best = d
            c1 = p
    cs = [(c0[0], c0[1], 3.0 * c0[2]), (c1[0], c1[1], 3.0 * c1[2])]
    groups = [pts, []]
    for it in range(8):
        groups = [[], []]
        for p in pts:
            q = (p[0], p[1], 3.0 * p[2])
            d0 = (q[0] - cs[0][0]) ** 2 + (q[1] - cs[0][1]) ** 2 + (q[2] - cs[0][2]) ** 2
            d1 = (q[0] - cs[1][0]) ** 2 + (q[1] - cs[1][1]) ** 2 + (q[2] - cs[1][2]) ** 2
            if d0 <= d1:
                groups[0].append(p)
            else:
                groups[1].append(p)
        new_cs = []
        for k in range(2):
            gk = groups[k]
            if len(gk) == 0:
                new_cs.append(cs[k])
            else:
                n = float(len(gk))
                new_cs.append((sum(p[0] for p in gk) / n, sum(p[1] for p in gk) / n, 3.0 * sum(p[2] for p in gk) / n))
        cs = new_cs
    return [g for g in groups if len(g) > 0]


def objects_on(cab, camera, min_pts):
    blobs = []
    for prompt in OBJ_PROMPTS:
        for sc, cand in seg_candidates(camera, prompt, 5):
            pts = cloud_points(cand, camera)
            sel = [p for p in pts if p[2] > cab["top"] + 0.007 and p[2] < cab["top"] + 0.13 and inside(cab, p, 0.03)]
            if len(sel) < min_pts:
                continue
            parts = [sel]
            b = describe_blob(sel)
            bex = b["x1"] - b["x0"]
            bey = b["y1"] - b["y0"]
            if max(bex, bey) > 0.10 or min(bex, bey) > 0.062:
                # probably one mask over both boxes: 2-means on (x, y, 3z)
                parts = two_means(sel)
                sc = sc - 0.05
            for part in parts:
                if len(part) < min_pts:
                    continue
                d = describe_blob(part)
                ex = d["x1"] - d["x0"]
                ey = d["y1"] - d["y0"]
                if min(ex, ey) < 0.012 or max(ex, ey) > 0.13:
                    note("object blob rejected ext %.3fx%.3f c=%s (%s)" % (ex, ey, fmt(d["center"]), prompt))
                    continue
                d["score"] = sc
                d["prompt"] = prompt
                merged = False
                for other in blobs:
                    if dist2(other["center"], d["center"]) < 0.025:
                        merged = True
                        if "chocolate" in prompt:
                            other["choc"] = max(other.get("choc", 0.0), sc)
                        if "butter" in prompt:
                            other["butter"] = max(other.get("butter", 0.0), sc)
                        break
                if not merged:
                    if "chocolate" in prompt:
                        d["choc"] = sc
                    if "butter" in prompt:
                        d["butter"] = sc
                    blobs.append(d)
    # drop union masks: a blob whose bounds contain the centres of two other blobs
    kept = []
    for b in blobs:
        inner = 0
        for o in blobs:
            if o is b:
                continue
            oc = o["center"]
            if b["x0"] + 0.005 <= oc[0] <= b["x1"] - 0.005 and b["y0"] + 0.005 <= oc[1] <= b["y1"] - 0.005:
                if o["n"] < b["n"]:
                    inner = inner + 1
        if inner >= 2:
            note("dropping union blob at %s" % fmt(b["center"]))
            continue
        kept.append(b)
    blobs = kept
    for b in blobs:
        note("object blob on %s cam=%s c=%s top=%.3f ext=%.3fx%.3f n=%d score=%.2f (%s) choc=%.2f butter=%.2f" % (
            fmt(cab["center"]), camera, fmt(b["center"]), b["top"], b["x1"] - b["x0"], b["y1"] - b["y0"],
            b["n"], b["score"], b["prompt"], b.get("choc", 0.0), b.get("butter", 0.0)))
    return blobs


def closing_axis_angle(q):
    w, x, y, z = q
    cx = 2.0 * (x * y - w * z)
    cy = 1.0 - 2.0 * (x * x + z * z)
    return math.atan2(cy, cx)


FINGER_ANGLE = closing_axis_angle(Q_DOWN)
FU = (math.cos(FINGER_ANGLE), math.sin(FINGER_ANGLE))   # finger travel direction
FV = (-FU[1], FU[0])
note("finger axis angle %.1f deg" % (FINGER_ANGLE * 180.0 / math.pi))


def finger_obstruction(target, others, c=None):
    """Highest point of the other objects that lies where a finger would descend."""
    if c is None:
        c = target["center"]
    hu = 0.5 * max(abs((target["x1"] - target["x0"]) * FU[0]) + abs((target["y1"] - target["y0"]) * FU[1]), 0.04)
    highest = None
    for o in others:
        for p in o["pts"]:
            du = (p[0] - c[0]) * FU[0] + (p[1] - c[1]) * FU[1]
            dv = (p[0] - c[0]) * FV[0] + (p[1] - c[1]) * FV[1]
            if abs(dv) < 0.018 and hu - 0.005 < abs(du) < 0.065:
                if highest is None or p[2] > highest:
                    highest = p[2]
    return highest


def plan_grasp(target, others, cab_top):
    """Pick a grasp centre (possibly slid along the object's long side) and height that keep the
    fingers off neighbouring objects.  Returns (cost, centre, grasp_z, obstruction)."""
    c = target["center"]
    obj_h = max(0.01, target["top"] - cab_top)
    base_z = cab_top + min(max(0.013, 0.35 * obj_h), 0.03)
    ext_v = abs((target["x1"] - target["x0"]) * FV[0]) + abs((target["y1"] - target["y0"]) * FV[1])
    max_shift = max(0.0, 0.5 * ext_v - 0.015)
    best = None
    for shift in (0.0, 0.01, -0.01, 0.02, -0.02, 0.028, -0.028):
        if abs(shift) > max_shift + 1e-9:
            continue
        cc = (c[0] + shift * FV[0], c[1] + shift * FV[1])
        obst = finger_obstruction(target, others, cc)
        if obst is None:
            cand = (abs(shift), cc, base_z, None)
        elif obst + 0.010 <= target["top"] - 0.010:
            cand = (0.05 + abs(shift), cc, max(base_z, obst + 0.010), obst)
        else:
            cand = (1.0 + 10.0 * (obst - target["top"]) + abs(shift), cc, max(base_z, target["top"] - 0.012), obst)
        if best is None or cand[0] < best[0]:
            best = cand
    if best is None:
        best = (0.0, c, base_z, None)
    return best


def choose_target(blobs, cab_top):
    best = None
    best_val = -1e9
    for b in blobs:
        others = [o for o in blobs if o is not b]
        plan = plan_grasp(b, others, cab_top)
        val = b["score"] + 0.3 * b.get("choc", 0.0) + 0.002 * min(b["n"], 300) - plan[0]
        if val > best_val:
            best_val = val
            best = (b, plan)
    return best


# ----------------------------------------------------------------- main task logic
def run_task():
    task = get_task_context().language
    report["task"] = task
    note("task: %s" % task)
    try:
        note("controller: %s" % str(cam_robomemarena.get_controller_metadata())[:400])
    except Exception as exc:
        note("controller metadata unavailable %s" % str(exc)[:80])

    do_open("open0")
    pair, all_cabs = find_cabinets()
    if pair is None:
        note("could not find two cabinets; candidates=%d" % len(all_cabs))
        report["status"] = "no_cabinets"
        return
    cab_a, cab_b = pair

    # which cabinet carries the objects?  vote with agentview object detections
    votes = [0.0, 0.0]
    for prompt in ("chocolate box", "butter", "small box"):
        for sc, cand in seg_candidates("agentview", prompt, 5):
            pts = cloud_points(cand, "agentview")
            if len(pts) < 3:
                continue
            cx = sum(p[0] for p in pts) / len(pts)
            cy = sum(p[1] for p in pts) / len(pts)
            cz = quantile([p[2] for p in pts], 0.5)
            for k in range(2):
                cab = pair[k]
                if cz > cab["top"] + 0.004 and inside(cab, (cx, cy, cz), 0.02):
                    votes[k] = votes[k] + max(sc, 0.05)
    note("cabinet votes %s" % fmt(votes))
    if votes[1] > votes[0]:
        order = [cab_b, cab_a]
    elif votes[0] > votes[1]:
        order = [cab_a, cab_b]
    else:
        # no evidence: tie-break toward the smaller base-y one (checked by the wrist view below)
        order = [cab_a, cab_b] if cab_a["center"][1] <= cab_b["center"][1] else [cab_b, cab_a]
    cab1, cab2 = order[0], order[1]

    top_ref = max(cab1["top"], cab2["top"])
    transit_z = top_ref + 0.20
    hover_z = top_ref + 0.20

    # leave the home pose straight up (home eef is at cabinet-top height between the cabinets)
    goto_linear((HOME_POS[0], HOME_POS[1], transit_z), seg=0.10, tol=0.015, label="lift_home")

    cams = {"wrist": "wrist"}

    def perceive(cab):
        """Objects on top of `cab`: wrist camera first, then the alternate wrist name, then agentview."""
        names = [cams["wrist"]]
        for alt in ("wrist", "robot0_eye_in_hand"):
            if alt not in names:
                names.append(alt)
        for name in names:
            found = objects_on(cab, name, 25)
            if len(found) > 0:
                cams["wrist"] = name
                return found
        return objects_on(cab, "agentview", 4)

    blobs = []
    swapped = False
    for check in range(2):
        goto_linear((cab1["center"][0], cab1["center"][1], hover_z), seg=0.15, tol=0.015, label="hover_cab1")
        blobs = perceive(cab1)
        if len(blobs) > 0 or swapped:
            break
        note("no objects seen on presumed cabinet1; checking the other cabinet")
        cab1, cab2 = cab2, cab1
        swapped = True
    if len(blobs) == 0 and swapped:
        cab1, cab2 = cab2, cab1
    report["cab1"] = fmt(cab1["center"])
    report["cab2"] = fmt(cab2["center"])
    note("cab1 %s top %.3f | cab2 %s top %.3f | objects %d" % (
        fmt(cab1["center"]), cab1["top"], fmt(cab2["center"]), cab2["top"], len(blobs)))

    # slots on cabinet2 along the cabinet1 -> cabinet2 direction (far slot first)
    dx = cab2["center"][0] - cab1["center"][0]
    dy = cab2["center"][1] - cab1["center"][1]
    dn = math.sqrt(dx * dx + dy * dy)
    if dn < 1e-6:
        dn = 1.0
    ux, uy = dx / dn, dy / dn
    half_w = 0.5 * (abs((cab2["x1"] - cab2["x0"]) * ux) + abs((cab2["y1"] - cab2["y0"]) * uy))
    half_w = min(half_w, 0.5 * min(cab2["x1"] - cab2["x0"], cab2["y1"] - cab2["y0"]) + 0.03)

    placed = 0
    attempts = 0
    while attempts < 4 and not stop_flag[0] and steps_used[0] < STEP_BUDGET - 300:
        if len(blobs) == 0:
            break
        target, plan = choose_target(blobs, cab1["top"])
        attempts = attempts + 1
        report["attempts"] = attempts
        c = plan[1]
        grasp_z = plan[2]
        if plan[3] is not None:
            note("finger obstruction at %.3f (cost %.3f) -> grasp at %s z %.3f" % (plan[3], plan[0], fmt(c), grasp_z))
        note("attempt %d target %s top %.3f grasp_z %.3f (%s)" % (attempts, fmt(c), target["top"], grasp_z, target["prompt"]))

        pre_z = max(target["top"] + 0.08, cab1["top"] + 0.10)
        do_open("open_pre")
        goto_linear((c[0], c[1], pre_z), seg=0.15, tol=0.012, label="pregrasp")
        goto_linear((c[0], c[1], grasp_z + 0.03), seg=0.10, tol=0.01, label="descend")
        goto((c[0], c[1], grasp_z), tol=0.008, label="grasp")
        g_open = gripper_reading()
        do_close("close")
        settle(3, 0.0)
        g_closed = gripper_reading()
        goto((c[0], c[1], grasp_z + 0.06), tol=0.015, label="lift_small")
        goto_linear((c[0], c[1], transit_z), seg=0.15, tol=0.015, label="lift")
        g_lift = gripper_reading()
        held = True
        if g_open is not None and g_lift is not None and g_open > 1e-6:
            ratio = g_lift / g_open
            note("gripper open %.4f closed %s lifted %.4f ratio %.3f" % (g_open, str(g_closed), g_lift, ratio))
            if ratio < 0.10 and g_lift != 0.0:
                held = False
        if stop_flag[0]:
            break
        if not held:
            note("grasp appears empty; re-perceiving")
            do_open("open_retry")
            goto_linear((cab1["center"][0], cab1["center"][1], hover_z), seg=0.15, tol=0.015, label="rehover")
            blobs = perceive(cab1)
            continue

        slot_sign = 1.0 if placed % 2 == 0 else -1.0
        ext_u = abs((target["x1"] - target["x0"]) * ux) + abs((target["y1"] - target["y0"]) * uy)
        off = half_w - 0.5 * ext_u - 0.012
        off = max(min(off, 0.07), 0.5 * ext_u + 0.008)
        sx = cab2["center"][0] + slot_sign * off * ux
        sy = cab2["center"][1] + slot_sign * off * uy
        place_z = cab2["top"] + (grasp_z - cab1["top"]) + 0.010
        note("place slot %s off %.3f half_w %.3f place_z %.3f" % (fmt((sx, sy)), off, half_w, place_z))
        goto_linear((sx, sy, transit_z), seg=0.28, tol=0.015, label="transport")
        goto_linear((sx, sy, place_z + 0.03), seg=0.12, tol=0.012, label="lower")
        goto((sx, sy, place_z), tol=0.01, label="place")
        do_open("release")
        settle(8, 1.0)
        placed = placed + 1
        report["placed"] = placed
        goto_linear((sx, sy, transit_z), seg=0.15, tol=0.015, label="retreat")
        if stop_flag[0]:
            break
        if steps_used[0] > STEP_BUDGET - 650:
            note("not enough step budget left for another attempt; stopping")
            break
        goto_linear((cab1["center"][0], cab1["center"][1], hover_z), seg=0.28, tol=0.015, label="rehover")
        blobs = perceive(cab1)
        note("objects remaining on cabinet1: %d" % len(blobs))

    if not stop_flag[0]:
        cur, cq = eef_pose()
        goto((cur[0], cur[1], max(cur[2], transit_z)), label="final_up")
        settle(10, 1.0)
    report["status"] = "done"


try:
    run_task()
except Exception as exc:
    note("program exception: %s" % str(exc)[:300])
    report["status"] = "exception"

report["steps_used"] = steps_used[0]
result = report

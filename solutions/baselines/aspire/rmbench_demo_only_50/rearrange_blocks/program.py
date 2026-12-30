# rearrange_blocks v01 (v00 + mask splitting, budget-aware retries): perceive two blue mats, two red blocks and a red button once
# with a clean head view; move the block between the mats onto the empty mat with the
# block arm, press the button with the other arm, then move the block that started on
# a mat to the midpoint between the mats.  Every target is derived from perception;
# only generic relative offsets (EE-to-object-top heights, hover margins) are constants.
import math

CAM = "head"
LOGS = []
BOOK = {"steps": 0, "templates": {}, "events": []}

# ---- generic relative offsets (EE frame relative to perceived surfaces) ----
GRASP_ABOVE_TOP = 0.1205     # EE height above a block's perceived top face at grasp
PREGRASP_UP = 0.09           # hover above the grasp height before descending
LIFT_UP = 0.10               # lift above the grasp height before transit
RELEASE_UP = 0.031           # release height above the grasp height
RETREAT_UP = 0.07            # rise after release
PRESS_HOVER_ABOVE_TOP = 0.185
PRESS_ABOVE_TOP = 0.144
STEP_LIMIT = 700
SOFT_LIMIT = 610
PICK_COST = 170      # pessimistic control-step cost of one pick-place incl. homing
PRESS_COST = 110     # pessimistic control-step cost of the press incl. homing
RETRY_DEEPER = 0.008 # a retried grasp descends slightly deeper


def log(msg):
    text = str(msg)
    print(text)
    LOGS.append(text)


def quantile(values, fraction):
    ordered = sorted(values)
    if len(ordered) == 0:
        return 0.0
    index = int(round((len(ordered) - 1) * fraction))
    return ordered[index]


def dist2(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


def sort_pairs(pairs):
    """Stable ascending sort of [key, value] pairs by key, without lambdas."""
    out = []
    for pair in pairs:
        i = 0
        while i < len(out) and out[i][0] <= pair[0]:
            i += 1
        out.insert(i, pair)
    return out


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )


def qaxis(axis, degrees):
    half = math.radians(degrees) / 2.0
    s = math.sin(half)
    return (math.cos(half), axis[0] * s, axis[1] * s, axis[2] * s)


def qnorm(q):
    n = math.sqrt(sum(v * v for v in q))
    return tuple(v / n for v in q)


# ---------------------------------------------------------------- robot state
def ee_pose(arm):
    pose = get_robot_state().end_effector_poses[arm]
    return [float(v) for v in pose.position], tuple(float(v) for v in pose.quaternion_wxyz), pose.frame


def arm_joints(arm):
    return [float(v) for v in get_robot_state().joint_positions[arm]]


def add_steps(res, label):
    n = 0
    try:
        n = int(res.steps_executed)
    except Exception:
        n = 0
    BOOK["steps"] = BOOK["steps"] + n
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
    BOOK["events"].append([label, n, ok, status])
    log("  [%s] ok=%s steps=%d total=%d status=%s" % (label, ok, n, BOOK["steps"], status))
    return ok


# ---------------------------------------------------------------- motion
def path_length(path):
    total = 0.0
    for k in range(len(path) - 1):
        total += max(abs(a - b) for a, b in zip(path[k], path[k + 1]))
    return total


def resample(path, n):
    m = len(path)
    out = []
    for i in range(1, n + 1):
        s = (m - 1) * i / float(n)
        k = int(math.floor(s))
        if k >= m - 1:
            out.append([float(v) for v in path[m - 1]])
            continue
        f = s - k
        out.append([float(a) + (float(b) - float(a)) * f for a, b in zip(path[k], path[k + 1])])
    return out


def build_traj(template, arm, points, start, grip):
    try:
        emb = get_robot_state().embodiment
        names = template.joint_names
    except Exception as exc:
        log("  trajectory template unusable: %s" % exc)
        return None
    dt = 0.05
    try:
        dt = float(template.dt_s)
    except Exception:
        dt = 0.05
    planner = "interpolation"
    try:
        planner = template.planner
    except Exception:
        planner = "interpolation"
    variants = []
    if grip is not None:
        variants.append([float(grip)] * len(points))
    variants.append(None)
    for gp in variants:
        try:
            return Trajectory(points, dt, names, planner, False, start, arm=arm,
                              gripper_positions=gp, embodiment=emb)
        except Exception as exc:
            log("  Trajectory build failed (grip=%s): %s" % (gp is not None, exc))
    return None


def run_joint_path(arm, path, rate, nmin, nmax, grip, template, label):
    length = path_length(path)
    n = int(math.ceil(length / rate)) if rate > 0 else nmin
    n = max(nmin, min(nmax, n))
    pts = resample(path, n)
    start = [float(v) for v in path[0]]
    traj = None
    if template is not None:
        traj = build_traj(template, arm, pts, start, grip)
    if traj is not None:
        try:
            res = execute_trajectory(traj)
            ok = add_steps(res, label + ":traj%d" % n)
            moved = 0
            try:
                moved = int(res.steps_executed)
            except Exception:
                moved = 0
            if moved > 0:
                return True
        except Exception as exc:
            log("  execute_trajectory raised: %s" % exc)
    # fallback: direct servo to the final joints
    try:
        res = move_to_joints(pts[-1], tolerance=0.01, max_steps=n + 15, arm=arm)
        return add_steps(res, label + ":servo")
    except Exception as exc:
        log("  move_to_joints raised: %s" % exc)
    return False


def converge(arm, target_pos, final_joints, label, tol=0.012):
    pos, quat, frame = ee_pose(arm)
    err = math.sqrt(sum((a - b) ** 2 for a, b in zip(pos, target_pos)))
    if err <= tol or final_joints is None:
        return err
    try:
        res = move_to_joints(final_joints, tolerance=0.01, max_steps=12, arm=arm)
        add_steps(res, label + ":converge")
    except Exception as exc:
        log("  converge raised: %s" % exc)
    pos, quat, frame = ee_pose(arm)
    err = math.sqrt(sum((a - b) ** 2 for a, b in zip(pos, target_pos)))
    return err


def plan_pose(arm, position, quats, frame):
    """Return (plan, quat) for the first orientation candidate that plans."""
    for q in quats:
        pose = Pose(tuple(float(v) for v in position), tuple(q), frame)
        try:
            plan = plan_motion(pose, arm=arm, strategy=MotionStrategy())
        except Exception as exc:
            log("  plan_motion raised: %s" % exc)
            continue
        ok = False
        try:
            ok = bool(plan.ok)
        except Exception:
            ok = False
        if ok:
            return plan, q
        err = ""
        try:
            err = str(plan.error)
        except Exception:
            err = ""
        log("  plan failed for %s q=%s: %s" % (str([round(v, 3) for v in position]), str([round(v, 3) for v in q]), err[:300]))
    return None, None


def move_pose(arm, position, quats, frame, rate, nmin, nmax, grip, label):
    plan, q = plan_pose(arm, position, quats, frame)
    if plan is None:
        # last resort: the composed high-level call
        for qq in quats:
            try:
                res = move_to_pose(Pose(tuple(position), tuple(qq), frame), tolerance=0.015,
                                   max_steps=max(nmax, 60), arm=arm)
                if add_steps(res, label + ":move_to_pose"):
                    return True, qq
            except Exception as exc:
                log("  move_to_pose raised: %s" % exc)
        log("  MOVE FAILED " + label)
        return False, None
    traj = plan.trajectory
    path = [[float(v) for v in row] for row in traj.joint_positions]
    if len(path) < 2:
        path = [arm_joints(arm)] + path
    BOOK["templates"][arm] = traj
    run_joint_path(arm, path, rate, nmin, nmax, grip, traj, label)
    err = converge(arm, position, path[-1], label)
    log("  %s reached err=%.4f" % (label, err))
    return True, q


def move_home(arm, home_joints, grip, label):
    current = arm_joints(arm)
    template = None
    try:
        template = BOOK["templates"][arm]
    except Exception:
        template = None
    path = [current, list(home_joints)]
    return run_joint_path(arm, path, 0.07, 8, 35, grip, template, label)


# ---------------------------------------------------------------- perception
def seg_items(prompt):
    items = []
    try:
        found = segment_text(CAM, prompt)
    except Exception as exc:
        log("  segment_text(%s) raised: %s" % (prompt, exc))
        return items
    ok = False
    try:
        ok = bool(found.ok)
    except Exception:
        ok = False
    if not ok:
        log("  segment_text(%s) not ok" % prompt)
        return items
    cands = []
    try:
        cands = list(found.segmentations)
    except Exception:
        cands = []
    scores = []
    try:
        scores = [float(v) for v in found.scores]
    except Exception:
        scores = []
    masks = []
    if len(cands) == 0:
        try:
            masks = list(found.masks)
        except Exception:
            masks = []
        cands = masks
    for i in range(min(len(cands), 8)):
        c = cands[i]
        score = 0.0
        try:
            score = float(c.score)
        except Exception:
            if i < len(scores):
                score = scores[i]
        cloud = None
        try:
            cloud = mask_to_point_cloud(c, CAM, target_frame=FRAME)
        except Exception:
            cloud = None
        if cloud is None:
            try:
                cloud = mask_to_point_cloud(c.mask, CAM, target_frame=FRAME)
            except Exception:
                cloud = None
        if cloud is None:
            continue
        pts = []
        try:
            for p in cloud.points:
                pts.append((float(p[0]), float(p[1]), float(p[2])))
        except Exception:
            pts = []
        if len(pts) < 12:
            continue
        for part in split_clusters(pts):
            summary = summarize(part)
            if summary is None:
                continue
            summary["score"] = score
            summary["prompt"] = prompt
            items.append(summary)
    return items


def split_axis(pts, axis, gap):
    vals = sorted([[p[axis], k] for k, p in enumerate(pts)])
    groups = []
    current = []
    last = None
    for v, k in vals:
        if last is not None and v - last > gap:
            groups.append(current)
            current = []
        current.append(pts[k])
        last = v
    if len(current) > 0:
        groups.append(current)
    return groups


def split_clusters(pts):
    """Split a mask's cloud into parts separated by empty gaps (>2.5 cm) along x, then y.
    A mask covering two separate objects becomes two parts; a single object stays whole."""
    out = []
    for gx in split_axis(pts, 0, 0.025):
        for gy in split_axis(gx, 1, 0.025):
            if len(gy) >= 12:
                out.append(gy)
    if len(out) == 0:
        return [pts]
    return out


def summarize(pts):
    mx = quantile([p[0] for p in pts], 0.5)
    my = quantile([p[1] for p in pts], 0.5)
    mz = quantile([p[2] for p in pts], 0.5)
    near = [p for p in pts if math.sqrt((p[0] - mx) ** 2 + (p[1] - my) ** 2 + (p[2] - mz) ** 2) < 0.12]
    if len(near) < 12:
        return None
    zs = [p[2] for p in near]
    top = quantile(zs, 0.95)
    zlow = quantile(zs, 0.05)
    tp = [p for p in near if p[2] >= top - 0.006]
    if len(tp) < 4:
        tp = near
    txs = [p[0] for p in tp]
    tys = [p[1] for p in tp]
    xs = [p[0] for p in near]
    ys = [p[1] for p in near]
    return {
        "n": len(near),
        "top": top,
        "zlow": zlow,
        "zmed": quantile(zs, 0.5),
        "tx": (quantile(txs, 0.05) + quantile(txs, 0.95)) / 2.0,
        "ty": (quantile(tys, 0.05) + quantile(tys, 0.95)) / 2.0,
        "mx": quantile(xs, 0.5),
        "my": quantile(ys, 0.5),
        "bx": (quantile(xs, 0.02) + quantile(xs, 0.98)) / 2.0,
        "by": (quantile(ys, 0.02) + quantile(ys, 0.98)) / 2.0,
        "wx": quantile(xs, 0.95) - quantile(xs, 0.05),
        "wy": quantile(ys, 0.95) - quantile(ys, 0.05),
    }


def dedupe(items, keyx, keyy, radius):
    groups = []
    for it in items:
        placed = False
        for g in groups:
            if dist2((it[keyx], it[keyy]), (g["rep"][keyx], g["rep"][keyy])) < radius:
                g["members"].append(it)
                if it["n"] > g["rep"]["n"]:
                    g["rep"] = it
                placed = True
                break
        if not placed:
            groups.append({"rep": it, "members": [it]})
    out = []
    for g in groups:
        rep = dict(g["rep"])
        best = {}
        for m in g["members"]:
            p = m["prompt"]
            if p not in best or m["score"] > best[p]:
                best[p] = m["score"]
        rep["prompt_scores"] = best
        rep["support"] = len(g["members"])
        out.append(rep)
    return out


def perceive_reds():
    items = []
    for prompt in ("red cube", "red block", "red button", "red object"):
        items = items + seg_items(prompt)
    good = [it for it in items if it["wx"] < 0.10 and it["wy"] < 0.10]
    reds = dedupe(good, "tx", "ty", 0.025)
    for r in reds:
        log("  red: xy=(%.3f,%.3f) top=%.3f n=%d w=(%.3f,%.3f) scores=%s" % (
            r["tx"], r["ty"], r["top"], r["n"], r["wx"], r["wy"],
            str(dict((k, round(v, 2)) for k, v in r["prompt_scores"].items()))))
    return reds


def perceive_mats():
    items = []
    for prompt in ("blue mat", "blue square", "blue square pad"):
        items = items + seg_items(prompt)
    good = [it for it in items if it["wx"] < 0.16 and it["wy"] < 0.16 and it["wx"] > 0.03]
    mats = dedupe(good, "bx", "by", 0.04)
    for m in mats:
        log("  mat: xy=(%.3f,%.3f) z=%.3f n=%d w=(%.3f,%.3f) support=%d" % (
            m["bx"], m["by"], m["zmed"], m["n"], m["wx"], m["wy"], m["support"]))
    ranked = []
    for m in mats:
        best = max(m["prompt_scores"].values())
        ranked.append([m["support"] + best, m])
    ranked = sort_pairs([[-pair[0], pair[1]] for pair in ranked])
    return [pair[1] for pair in ranked]


def red_xy(r):
    return (r["tx"], r["ty"])


def mat_xy(m):
    return (m["bx"], m["by"])


def button_score(r):
    try:
        return r["prompt_scores"]["red button"]
    except Exception:
        return 0.0


# ---------------------------------------------------------------- main
report = {}
try:
    ctx = get_task_context()
    report["language"] = str(ctx.language)
    log("language: " + report["language"])
    try:
        log("controller: " + str(cam_rmbench.get_controller_metadata())[:1500])
    except Exception as exc:
        log("controller metadata unavailable: %s" % exc)
    state0 = get_robot_state()
    arms = ["primary", "secondary"]
    homes = {}
    home_q = {}
    for a in arms:
        homes[a] = ee_pose(a)
        home_q[a] = arm_joints(a)
    FRAME = homes["primary"][2]
    if FRAME is None:
        FRAME = state0.base_frame
    log("frame=%s base_frame=%s" % (FRAME, str(state0.base_frame)))
    for a in arms:
        log("home %s pos=%s quat=%s joints=%s" % (a, str([round(v, 3) for v in homes[a][0]]),
                                                 str([round(v, 3) for v in homes[a][1]]),
                                                 str([round(v, 3) for v in home_q[a]])))

    # ---- perceive scene with both arms at home ----
    reds = perceive_reds()
    mats = perceive_mats()
    mats2 = mats[:2]
    blocks = []
    button = None
    mid = None
    if len(mats2) == 2:
        mid = ((mats2[0]["bx"] + mats2[1]["bx"]) / 2.0, (mats2[0]["by"] + mats2[1]["by"]) / 2.0)
        scored = []
        for r in reds:
            d = min(dist2(red_xy(r), mat_xy(mats2[0])), dist2(red_xy(r), mat_xy(mats2[1])), dist2(red_xy(r), mid))
            scored.append([d, r])
        scored = sort_pairs(scored)
        blocks = [pair[1] for pair in scored if pair[0] < 0.06][:2]
        rest = [pair[1] for pair in scored if not any(pair[1] is b for b in blocks)]
    else:
        rest = list(reds)
    if len(rest) > 0:
        ranked = [pair[1] for pair in sort_pairs([[-button_score(r), r] for r in rest])]
        if button_score(ranked[0]) > 0.0:
            button = ranked[0]
        elif len(blocks) == 2:
            far = []
            for r in rest:
                far.append([-min(dist2(red_xy(r), red_xy(blocks[0])), dist2(red_xy(r), red_xy(blocks[1]))), r])
            button = sort_pairs(far)[0][1]
        else:
            button = ranked[0]
    if len(blocks) < 2:
        # no mats: blocks are the reds other than the button
        others = [r for r in reds if button is None or not (r is button)]
        if button is None and len(others) >= 3:
            # the button is the red object farthest from the other two
            far = []
            for r in others:
                ds = sorted(dist2(red_xy(r), red_xy(o)) for o in others if not (o is r))
                far.append([-ds[0], r])
            button = sort_pairs(far)[0][1]
            others = [r for r in others if not (r is button)]
        blocks = others[:2]
    if len(blocks) < 2:
        raise ValueError("could not find two blocks (found %d reds, %d mats)" % (len(reds), len(mats)))

    # ---- decide block A (between the mats), block B (on a mat), empty mat ----
    if mid is not None:
        if dist2(red_xy(blocks[0]), mid) <= dist2(red_xy(blocks[1]), mid):
            blockA, blockB = blocks[0], blocks[1]
        else:
            blockA, blockB = blocks[1], blocks[0]
        if dist2(red_xy(blockB), mat_xy(mats2[0])) <= dist2(red_xy(blockB), mat_xy(mats2[1])):
            occupied, empty = mats2[0], mats2[1]
        else:
            occupied, empty = mats2[1], mats2[0]
        target_A = mat_xy(empty)
        target_B = mid
    elif len(mats) == 1:
        m = mats[0]
        d0 = dist2(red_xy(blocks[0]), mat_xy(m))
        d1 = dist2(red_xy(blocks[1]), mat_xy(m))
        if min(d0, d1) < 0.035:
            # the found mat is the occupied one
            blockB = blocks[0] if d0 < d1 else blocks[1]
            blockA = blocks[1] if d0 < d1 else blocks[0]
            target_A = (2 * blockA["tx"] - blockB["tx"], 2 * blockA["ty"] - blockB["ty"])
        else:
            blockA = blocks[0] if d0 < d1 else blocks[1]
            blockB = blocks[1] if d0 < d1 else blocks[0]
            target_A = mat_xy(m)
        target_B = (blockA["tx"], blockA["ty"])
    else:
        blockA, blockB = blocks[0], blocks[1]
        target_A = (2 * blockA["tx"] - blockB["tx"], 2 * blockA["ty"] - blockB["ty"])
        target_B = (blockA["tx"], blockA["ty"])
    A0 = red_xy(blockA)
    B0 = red_xy(blockB)
    report["blockA"] = [round(v, 4) for v in A0]
    report["blockB"] = [round(v, 4) for v in B0]
    report["target_A"] = [round(v, 4) for v in target_A]
    report["target_B"] = [round(v, 4) for v in target_B]
    if button is not None:
        report["button"] = [round(button["mx"], 4), round(button["my"], 4), round(button["top"], 4)]
    log("A=%s B=%s targetA=%s targetB=%s button=%s" % (report["blockA"], report["blockB"], report["target_A"],
                                                      report["target_B"], str(report.get("button"))))

    # ---- arm roles: the arm whose home is nearer the blocks moves the blocks ----
    bx_mean = (A0[0] + B0[0]) / 2.0
    if abs(homes["secondary"][0][0] - bx_mean) <= abs(homes["primary"][0][0] - bx_mean):
        BARM, PARM = "secondary", "primary"
    else:
        BARM, PARM = "primary", "secondary"
    log("block arm=%s press arm=%s" % (BARM, PARM))

    def down_quats(arm):
        hq = homes[arm][1]
        g1 = qnorm(qmul(hq, qaxis((0.0, 1.0, 0.0), 90.0)))
        g2 = qnorm(qmul(g1, qaxis((1.0, 0.0, 0.0), 90.0)))
        g3 = qnorm(qmul(g1, qaxis((1.0, 0.0, 0.0), -90.0)))
        return g1, g2, g3

    gq1, gq2, gq3 = down_quats(BARM)
    grasp_quats = [gq1, gq2, gq3]
    pq1, pq2, pq3 = down_quats(PARM)
    press_quats = [pq2, pq1, pq3]

    def pick_place(src_xy, src_top, dst_xy, label, go_home_after, deeper=0.0):
        grasp_z = src_top + GRASP_ABOVE_TOP - deeper
        pre = (src_xy[0], src_xy[1], grasp_z + PREGRASP_UP)
        ok, q = move_pose(BARM, pre, grasp_quats, FRAME, 0.06, 10, 40, 1.0, label + ":pregrasp")
        if not ok:
            return False
        qs = [q] + [qq for qq in grasp_quats if not (qq is q)]
        move_pose(BARM, (src_xy[0], src_xy[1], grasp_z), qs, FRAME, 0.025, 8, 20, 1.0, label + ":descend")
        try:
            add_steps(close_gripper(arm=BARM), label + ":close")
        except Exception as exc:
            log("close_gripper raised: %s" % exc)
        lift_z = grasp_z + LIFT_UP
        move_pose(BARM, (src_xy[0], src_xy[1], lift_z), qs, FRAME, 0.03, 8, 20, 0.0, label + ":lift")
        move_pose(BARM, (dst_xy[0], dst_xy[1], lift_z), qs, FRAME, 0.04, 8, 30, 0.0, label + ":transit")
        release_z = grasp_z + RELEASE_UP
        move_pose(BARM, (dst_xy[0], dst_xy[1], release_z), qs, FRAME, 0.025, 8, 20, 0.0, label + ":lower")
        try:
            add_steps(open_gripper(arm=BARM), label + ":open")
        except Exception as exc:
            log("open_gripper raised: %s" % exc)
        move_pose(BARM, (dst_xy[0], dst_xy[1], release_z + RETREAT_UP), qs, FRAME, 0.03, 8, 20, 1.0, label + ":retreat")
        if go_home_after and BOOK["steps"] < SOFT_LIMIT:
            move_home(BARM, home_q[BARM], 1.0, label + ":home")
        return True

    def find_block_near(reds_now, xy, exclude_xy, radius):
        best = None
        bestd = radius
        for r in reds_now:
            if button is not None and dist2(red_xy(r), (button["tx"], button["ty"])) < 0.04:
                continue
            if exclude_xy is not None and dist2(red_xy(r), exclude_xy) < 0.03:
                continue
            d = dist2(red_xy(r), xy)
            if d < bestd:
                bestd = d
                best = r
        return best

    # ---- stage 1: block A -> empty mat ----
    pick_place(A0, blockA["top"], target_A, "A", True)
    reds1 = perceive_reds()
    a_now = find_block_near(reds1, target_A, None, 0.035)
    report["A_on_target"] = a_now is not None
    if a_now is None:
        stray = find_block_near(reds1, A0, B0, 0.15)
        if stray is not None and BOOK["steps"] + PICK_COST + PRESS_COST + PICK_COST < STEP_LIMIT:
            log("retry A from %s" % str([round(v, 3) for v in red_xy(stray)]))
            pick_place(red_xy(stray), stray["top"], target_A, "A2", True, RETRY_DEEPER)
            reds1 = perceive_reds()

    # ---- stage 2: press the button ----
    if button is not None:
        top = button["top"]
        bxy = (button["mx"], button["my"])
        try:
            add_steps(close_gripper(arm=PARM), "P:close")
        except Exception as exc:
            log("close_gripper raised: %s" % exc)
        ok, q = move_pose(PARM, (bxy[0], bxy[1], top + PRESS_HOVER_ABOVE_TOP), press_quats, FRAME, 0.06, 10, 40, 0.0, "P:hover")
        if ok:
            qs = [q] + [qq for qq in press_quats if not (qq is q)]
            move_pose(PARM, (bxy[0], bxy[1], top + PRESS_ABOVE_TOP), qs, FRAME, 0.02, 8, 16, 0.0, "P:press")
            move_pose(PARM, (bxy[0], bxy[1], top + PRESS_HOVER_ABOVE_TOP), qs, FRAME, 0.03, 8, 16, 0.0, "P:up")
        move_home(PARM, home_q[PARM], 0.0, "P:home")
        report["pressed"] = ok
    else:
        report["pressed"] = False
        log("no button found")

    # ---- stage 3: block B -> between the mats ----
    reds2 = perceive_reds()
    b_now = find_block_near(reds2, B0, target_A, 0.05)
    src = B0
    src_top = blockB["top"]
    if b_now is not None:
        src = red_xy(b_now)
        src_top = b_now["top"]
    log("B source now %s top %.3f" % (str([round(v, 3) for v in src]), src_top))
    pick_place(src, src_top, target_B, "B", True)
    reds3 = perceive_reds()
    b_done = find_block_near(reds3, target_B, None, 0.035)
    report["B_on_target"] = b_done is not None
    if b_done is None and BOOK["steps"] + PICK_COST - 30 < STEP_LIMIT:
        stray = find_block_near(reds3, src, target_A, 0.15)
        if stray is not None:
            log("retry B from %s" % str([round(v, 3) for v in red_xy(stray)]))
            pick_place(red_xy(stray), stray["top"], target_B, "B2", False, RETRY_DEEPER)
    report["steps"] = BOOK["steps"]
    report["status"] = "done"
except Exception as exc:
    report["status"] = "error"
    report["error"] = str(exc)
    log("ERROR: %s" % exc)

report["steps"] = BOOK["steps"]
report["events"] = BOOK["events"]
report["log_tail"] = LOGS[-40:]
result = report

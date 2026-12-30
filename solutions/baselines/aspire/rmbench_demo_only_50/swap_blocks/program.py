import math

# swap_blocks (RMBench): three trays, two blocks in two trays; swap the blocks one move
# at a time (never two blocks in one tray), then press the button.
# Strategy (from the 50 demonstrations): a 3-move cycle using the empty tray as buffer,
# cycle L->R (right arm), M->L (left arm), R->M (right arm), starting with the move whose
# destination is the empty tray; then the left arm presses the button with a closed gripper.
# Every position / yaw / height is derived at runtime from head-camera perception; only
# generic gripper-relative offsets are constants.

CAM = "head"
# generic tool offsets (end-effector frame relative to perceived object top surface)
GRASP_DEPTH = 0.1255      # ee origin above the grasp point (block top) along tool axis
RELEASE_LIFT = 0.0205     # release with block bottom this far above the tray floor
PREGRASP_UP = 0.07
TRANSIT_UP = 0.09
RETREAT_UP = 0.06
PRESS_PRE_UP = 0.184      # ee above button top before pressing (closed gripper)
PRESS_DOWN = 0.140        # ee above button top at full press
TOP_BAND = 0.006
MAX_TOTAL_STEPS = 1000

ARM_LEFT = "primary"
ARM_RIGHT = "secondary"
YAW_LO = {ARM_RIGHT: -15.0, ARM_LEFT: -75.0}

report = {"events": [], "errors": []}
STATE = {"steps": 0, "calls": 0, "terminated": False, "essential_left": 26}
LONG_EXTRA_UP = 0.03


def log(msg):
    print(msg)
    report["events"].append(str(msg))


# ----------------------------------------------------------------- small math helpers
def quantile(values, fraction):
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 0:
        return None
    return ordered[int((len(ordered) - 1) * fraction)]


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )


def qaxis(axis, angle_rad):
    n = math.sqrt(axis[0] ** 2 + axis[1] ** 2 + axis[2] ** 2)
    if n < 1e-9:
        return (1.0, 0.0, 0.0, 0.0)
    s = math.sin(angle_rad / 2.0) / n
    return (math.cos(angle_rad / 2.0), axis[0] * s, axis[1] * s, axis[2] * s)


def qnorm(q):
    n = math.sqrt(sum(v * v for v in q))
    return (q[0] / n, q[1] / n, q[2] / n, q[3] / n)


def qrot(q, v):
    p = (0.0, v[0], v[1], v[2])
    qc = (q[0], -q[1], -q[2], -q[3])
    r = qmul(qmul(q, p), qc)
    return (r[1], r[2], r[3])


def wrap90(theta, lo):
    t = float(theta)
    while t < lo:
        t += 90.0
    while t >= lo + 90.0:
        t -= 90.0
    return t


def square_yaw_deg(pts2):
    n = len(pts2)
    if n < 8:
        return None
    lo = int(0.03 * (n - 1))
    hi = int(0.97 * (n - 1))
    best_area = None
    best_k = 0
    for k in range(90):
        a = math.radians(k)
        c = math.cos(a)
        s = math.sin(a)
        us = sorted(p[0] * c + p[1] * s for p in pts2)
        vs = sorted(-p[0] * s + p[1] * c for p in pts2)
        area = (us[hi] - us[lo]) * (vs[hi] - vs[lo])
        if best_area is None or area < best_area:
            best_area = area
            best_k = k
    return float(best_k)


# ----------------------------------------------------------------- robot state helpers
def robot_state():
    return get_robot_state()


def frame_name():
    try:
        f = robot_state().base_frame
        if f:
            return str(f)
    except Exception:
        pass
    return "world"


def ee_pose(arm):
    return robot_state().end_effector_poses[arm]


def note_exec(label, res):
    steps = 0
    ok = False
    status = ""
    try:
        ok = bool(res.ok)
    except Exception:
        ok = False
    try:
        steps = int(res.steps_executed)
    except Exception:
        steps = 0
    try:
        status = str(res.status)
    except Exception:
        status = ""
    err = ""
    if not ok:
        try:
            err = str(res.error)[:300]
        except Exception:
            err = ""
    term = False
    try:
        term = bool(res.terminated) or bool(res.truncated)
    except Exception:
        term = False
    STATE["steps"] = STATE["steps"] + steps
    STATE["calls"] = STATE["calls"] + 1
    if term:
        STATE["terminated"] = True
    log(label + " ok=" + str(ok) + " steps=" + str(steps) + " total=" + str(STATE["steps"])
        + " status=" + status + (" err=" + err if err else "") + (" TERMINATED" if term else ""))
    return ok, steps


def essential_done():
    STATE["essential_left"] = max(0, STATE["essential_left"] - 1)


def affordable(extra_calls):
    # optional motions only if the measured average cost leaves room for every essential call
    calls = STATE["calls"]
    avg = 35.0 if calls == 0 else max(10.0, float(STATE["steps"]) / float(calls))
    need = STATE["steps"] + avg * (STATE["essential_left"] + extra_calls)
    return need <= MAX_TOTAL_STEPS - 20


# ----------------------------------------------------------------- perception helpers
def seg_candidates(prompt):
    out = []
    try:
        seg = segment_text(CAM, prompt)
    except Exception as e:
        log("segment_text exception " + prompt + ": " + str(e)[:200])
        return out
    try:
        if not seg.ok:
            log("segment_text not ok for " + prompt)
            return out
    except Exception:
        pass
    cands = None
    try:
        cands = list(seg.segmentations)
    except Exception:
        cands = None
    if cands is None:
        try:
            cands = list(seg.masks)
        except Exception:
            cands = []
    scores = None
    try:
        scores = list(seg.scores)
    except Exception:
        scores = None
    for i, c in enumerate(cands[:8]):
        sc = None
        try:
            sc = float(c.score)
        except Exception:
            sc = None
        if sc is None and scores is not None and i < len(scores):
            try:
                sc = float(scores[i])
            except Exception:
                sc = None
        if sc is None:
            sc = 1.0 / (1.0 + i)
        out.append((sc, c))
    return out


def cloud_points(cand):
    try:
        pc = mask_to_point_cloud(cand, CAM, target_frame=frame_name())
        pts = []
        for p in pc.points:
            x = float(p[0])
            y = float(p[1])
            z = float(p[2])
            if x == x and y == y and z == z:
                pts.append((x, y, z))
        return pts
    except Exception as e:
        log("mask_to_point_cloud exception: " + str(e)[:200])
        return []


def find_trays():
    trays = []
    for prompt in ("tray", "wooden tray", "rectangular tray", "tray on the table"):
        cands = seg_candidates(prompt)
        for sc, c in cands:
            if sc < 0.3:
                continue
            pts = cloud_points(c)
            if len(pts) < 150:
                continue
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            zs = [p[2] for p in pts]
            x0 = quantile(xs, 0.03)
            x1 = quantile(xs, 0.97)
            y0 = quantile(ys, 0.03)
            y1 = quantile(ys, 0.97)
            if x1 - x0 > 0.25 or y1 - y0 > 0.30 or x1 - x0 < 0.04 or y1 - y0 < 0.04:
                continue
            t = {"cx": 0.5 * (x0 + x1), "cy": 0.5 * (y0 + y1), "x0": x0, "x1": x1,
                 "y0": y0, "y1": y1, "floor": quantile(zs, 0.5), "score": sc}
            dup = False
            for other in trays:
                if abs(other["cx"] - t["cx"]) < 0.05 and abs(other["cy"] - t["cy"]) < 0.05:
                    dup = True
            if not dup:
                trays.append(t)
        if len(trays) >= 3:
            break
    # keep the three best-scoring, then order left->right by x
    if len(trays) > 3:
        keyed = sorted((-trays[i]["score"], i) for i in range(len(trays)))
        trays = [trays[k[1]] for k in keyed[:3]]
    keyed = sorted((trays[i]["cx"], i) for i in range(len(trays)))
    return [trays[k[1]] for k in keyed]


def in_tray(t, x, y, margin):
    return (t["x0"] - margin) <= x <= (t["x1"] + margin) and (t["y0"] - margin) <= y <= (t["y1"] + margin)


def tray_index(trays, x, y):
    for i in range(len(trays)):
        if in_tray(trays[i], x, y, 0.01):
            return i
    return -1


def block_from_points(pts):
    if len(pts) < 15:
        return None
    zs = [p[2] for p in pts]
    ztop = quantile(zs, 0.95)
    top = [p for p in pts if p[2] >= ztop - TOP_BAND]
    if len(top) < 8:
        return None
    cx = quantile([p[0] for p in top], 0.5)
    cy = quantile([p[1] for p in top], 0.5)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    ext = max(quantile(xs, 0.97) - quantile(xs, 0.03), quantile(ys, 0.97) - quantile(ys, 0.03))
    yaw = square_yaw_deg([(p[0], p[1]) for p in top])
    return {"x": cx, "y": cy, "top": ztop, "yaw": yaw, "ext": ext, "npts": len(top)}


def find_blocks(trays, prompts):
    blocks = []
    for prompt in prompts:
        for sc, c in seg_candidates(prompt):
            if sc < 0.25:
                continue
            b = block_from_points(cloud_points(c))
            if b is None:
                continue
            if b["ext"] > 0.09:
                continue
            ti = tray_index(trays, b["x"], b["y"])
            if ti < 0:
                continue
            if b["top"] < trays[ti]["floor"] + 0.012 or b["top"] > trays[ti]["floor"] + 0.08:
                continue
            b["tray"] = ti
            b["score"] = sc
            dup = False
            for other in blocks:
                if abs(other["x"] - b["x"]) < 0.03 and abs(other["y"] - b["y"]) < 0.03:
                    dup = True
            if not dup:
                blocks.append(b)
        if len(blocks) >= 2:
            break
    return blocks


def find_button(trays):
    best = None
    for prompt in ("red button", "button", "round red button", "red cylinder button"):
        for sc, c in seg_candidates(prompt):
            if sc < 0.2:
                continue
            pts = cloud_points(c)
            if len(pts) < 15:
                continue
            zs = [p[2] for p in pts]
            ztop = quantile(zs, 0.95)
            top = [p for p in pts if p[2] >= ztop - TOP_BAND]
            bx = quantile([p[0] for p in top], 0.5)
            by = quantile([p[1] for p in top], 0.5)
            if tray_index(trays, bx, by) >= 0:
                continue
            if best is None or sc > best["score"]:
                best = {"x": bx, "y": by, "top": ztop, "score": sc}
        if best is not None:
            return best
    return None


# ----------------------------------------------------------------- pose construction
HOME_Q = {}
HOME_POS = {}
QX_DOWN = qaxis((1.0, 0.0, 0.0), math.radians(-90.0))


def tool_quat(arm, theta_deg, tilt_deg, tilt_dir):
    # top-down tool orientation expressed relative to the arm's measured home orientation
    q = qmul(qaxis((0.0, 0.0, 1.0), math.radians(theta_deg)), qmul(QX_DOWN, HOME_Q[arm]))
    if tilt_deg != 0.0:
        axis = (tilt_dir[1], -tilt_dir[0], 0.0)
        q = qmul(qaxis(axis, math.radians(tilt_deg)), q)
    return qnorm(q)


def approach_vec(tilt_deg, tilt_dir):
    t = math.radians(tilt_deg)
    return (math.sin(t) * tilt_dir[0], math.sin(t) * tilt_dir[1], -math.cos(t))


def ee_for_point(point, depth, tilt_deg, tilt_dir):
    a = approach_vec(tilt_deg, tilt_dir)
    return (point[0] - depth * a[0], point[1] - depth * a[1], point[2] - depth * a[2])


def make_pose(pos, quat):
    return Pose((float(pos[0]), float(pos[1]), float(pos[2])), (float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])), frame_name())


def ik_ok(arm, pose):
    try:
        r = solve_ik(pose, arm=arm)
        return bool(r.ok)
    except Exception as e:
        log("solve_ik exception: " + str(e)[:200])
        return False


def tilt_options(arm, point):
    hx = HOME_POS[arm][0]
    hy = HOME_POS[arm][1]
    dx = point[0] - hx
    dy = point[1] - hy
    n = math.sqrt(dx * dx + dy * dy)
    away = (1.0, 0.0) if n < 1e-6 else (dx / n, dy / n)
    fwd = (0.0, 1.0)
    return [(0.0, away), (8.0, fwd), (8.0, away), (15.0, fwd), (15.0, away), (25.0, away), (25.0, fwd)]


def choose_orientation(arm, point, depths, theta_pref):
    """Pick (theta, tilt, dir) whose poses at every depth in `depths` solve IK."""
    thetas = [theta_pref, theta_pref - 90.0, theta_pref + 90.0]
    for tilt, tdir in tilt_options(arm, point):
        for th in thetas:
            q = tool_quat(arm, th, tilt, tdir)
            good = True
            for d in depths:
                if not ik_ok(arm, make_pose(ee_for_point(point, d, tilt, tdir), q)):
                    good = False
                    break
            if good:
                return (th, tilt, tdir, True)
    log("no IK-feasible orientation found for " + arm + " at " + str([round(v, 3) for v in point]))
    return (theta_pref, 0.0, (0.0, 1.0), False)


def move_tool(arm, label, point, depth, orient, tol, max_steps):
    if STATE["terminated"]:
        return False
    th, tilt, tdir = orient[0], orient[1], orient[2]
    q = tool_quat(arm, th, tilt, tdir)
    pos = ee_for_point(point, depth, tilt, tdir)
    if STATE["steps"] >= MAX_TOTAL_STEPS - 5:
        log("step budget exhausted before " + label)
        STATE["terminated"] = True
        return False
    budget = min(max_steps, MAX_TOTAL_STEPS - STATE["steps"])
    try:
        res = move_to_pose(make_pose(pos, q), tolerance=tol, max_steps=budget, arm=arm)
    except Exception as e:
        log(label + " move_to_pose exception: " + str(e)[:300])
        return False
    ok, steps = note_exec(label + " " + arm + " -> " + str([round(v, 3) for v in pos]), res)
    if not ok and steps == 0:
        # plan rejected without motion: retry once with a looser budget / tolerance
        try:
            res = move_to_pose(make_pose(pos, q), tolerance=tol * 2.0,
                               max_steps=min(2 * max_steps, MAX_TOTAL_STEPS - STATE["steps"]), arm=arm)
            ok, steps = note_exec(label + " retry", res)
        except Exception as e:
            log(label + " retry exception: " + str(e)[:300])
    return ok


def gripper(arm, close):
    if STATE["terminated"]:
        return False
    try:
        res = close_gripper(arm=arm) if close else open_gripper(arm=arm)
    except Exception as e:
        log("gripper exception: " + str(e)[:200])
        return False
    ok, steps = note_exec(("close" if close else "open") + "_gripper " + arm, res)
    return ok


def send_home(arm):
    if STATE["terminated"]:
        return False
    try:
        res = go_home(arm=arm)
        ok, steps = note_exec("go_home " + arm, res)
        if ok or steps > 0:
            return ok
    except Exception as e:
        log("go_home exception: " + str(e)[:200])
    try:
        res = move_to_pose(make_pose(HOME_POS[arm], HOME_Q[arm]), tolerance=0.03, max_steps=200, arm=arm)
        ok, steps = note_exec("home(pose) " + arm, res)
        return ok
    except Exception as e:
        log("home pose exception: " + str(e)[:200])
    return False


# ----------------------------------------------------------------- one block move
def do_move(arm, block, trays, src, dst, go_home_after):
    floor_src = trays[src]["floor"]
    floor_dst = trays[dst]["floor"]
    top = block["top"]
    pick_pt = (block["x"], block["y"], top)
    theta_pref = wrap90(block["yaw"] if block["yaw"] is not None else 0.0, YAW_LO[arm])
    pick_or = choose_orientation(arm, pick_pt, (GRASP_DEPTH, GRASP_DEPTH + PREGRASP_UP), theta_pref)
    log("move " + str(src) + "->" + str(dst) + " arm=" + arm + " block=" + str([round(block["x"], 3), round(block["y"], 3), round(top, 3)])
        + " yaw=" + str(block["yaw"]) + " pick_orient=" + str([pick_or[0], pick_or[1]]))
    place_top = top - floor_src + floor_dst + RELEASE_LIFT
    place_pt = (trays[dst]["cx"], trays[dst]["cy"], place_top)
    place_or = choose_orientation(arm, place_pt, (GRASP_DEPTH, GRASP_DEPTH + TRANSIT_UP + LONG_EXTRA_UP - RELEASE_LIFT), pick_or[0])

    dx = place_pt[0] - pick_pt[0]
    dy = place_pt[1] - pick_pt[1]
    lift_up = TRANSIT_UP
    if math.sqrt(dx * dx + dy * dy) > 0.2:
        lift_up = TRANSIT_UP + LONG_EXTRA_UP   # long move passes over the occupied middle tray
    attempts = 0
    while attempts < 2:
        attempts += 1
        if attempts > 1:
            gripper(arm, False)
        move_tool(arm, "pregrasp", pick_pt, GRASP_DEPTH + PREGRASP_UP, pick_or, 0.03, 200)
        move_tool(arm, "grasp", pick_pt, GRASP_DEPTH, pick_or, 0.02, 120)
        gripper(arm, True)
        move_tool(arm, "lift", pick_pt, GRASP_DEPTH + lift_up, pick_or, 0.04, 150)
        if attempts == 1:
            essential_done()
            essential_done()
            essential_done()
            essential_done()
        if STATE["terminated"]:
            return None
        # verify: is a block still sitting in the source tray near the pick point?
        still = None
        try:
            for b in find_blocks(trays, ("red cube", "red block")):
                if b["tray"] == src and abs(b["top"] - top) < 0.012 and abs(b["x"] - block["x"]) < 0.04 and abs(b["y"] - block["y"]) < 0.04:
                    still = b
        except Exception as e:
            log("verify exception: " + str(e)[:200])
        if still is None:
            log("grasp verified (no block left at source)")
            break
        log("grasp missed; block still at source " + str([round(still["x"], 3), round(still["y"], 3)]))
        if attempts >= 2 or not affordable(5):
            break
        block = still
        top = block["top"]
        pick_pt = (block["x"], block["y"], top)
        theta_pref = wrap90(block["yaw"] if block["yaw"] is not None else 0.0, YAW_LO[arm])
        pick_or = choose_orientation(arm, pick_pt, (GRASP_DEPTH, GRASP_DEPTH + PREGRASP_UP), theta_pref)

    move_tool(arm, "above-place", place_pt, GRASP_DEPTH + lift_up - RELEASE_LIFT, place_or, 0.04, 200)
    move_tool(arm, "release-pose", place_pt, GRASP_DEPTH, place_or, 0.02, 120)
    gripper(arm, False)
    essential_done()
    essential_done()
    essential_done()
    if affordable(1):
        move_tool(arm, "retreat", place_pt, GRASP_DEPTH + RETREAT_UP, place_or, 0.05, 100)
    else:
        log("skipping retreat (step budget)")
    if go_home_after:
        send_home(arm)
        essential_done()
    return {"x": place_pt[0], "y": place_pt[1], "top": top - floor_src + floor_dst, "yaw": place_or[0], "tray": dst}


# ----------------------------------------------------------------- main
def main():
    ctx = get_task_context()
    report["language"] = str(ctx.language)
    log("language: " + str(ctx.language))
    try:
        log("controller metadata: " + str(cam_rmbench.get_controller_metadata())[:1500])
    except Exception as e:
        log("controller metadata unavailable: " + str(e)[:200])
    st = robot_state()
    for arm in (ARM_LEFT, ARM_RIGHT):
        p = st.end_effector_poses[arm]
        HOME_Q[arm] = qnorm(tuple(float(v) for v in p.quaternion_wxyz))
        HOME_POS[arm] = tuple(float(v) for v in p.position)
        log("home " + arm + " pos=" + str([round(v, 3) for v in HOME_POS[arm]]) + " q=" + str([round(v, 3) for v in HOME_Q[arm]]))
    log("frame=" + frame_name())

    trays = find_trays()
    log("trays: " + str([[round(t["cx"], 3), round(t["cy"], 3), round(t["floor"], 3)] for t in trays]))
    if len(trays) != 3:
        raise ValueError("expected 3 trays, found " + str(len(trays)))
    blocks = find_blocks(trays, ("red cube", "red block", "cube", "block"))
    log("blocks: " + str([[round(b["x"], 3), round(b["y"], 3), round(b["top"], 3), b["yaw"], b["tray"]] for b in blocks]))
    button = find_button(trays)
    log("button: " + str(button))
    occupied = {}
    for b in blocks:
        if b["tray"] not in occupied:
            occupied[b["tray"]] = b
        elif b["score"] > occupied[b["tray"]]["score"]:
            occupied[b["tray"]] = b
    if len(occupied) != 2:
        raise ValueError("expected blocks in exactly 2 trays, got " + str(sorted(occupied.keys())))
    empty = [i for i in range(3) if i not in occupied][0]
    report["empty_tray"] = empty

    # cycle of moves (src, dst, arm): L->R right arm, M->L left arm, R->M right arm
    cycle = {2: (0, ARM_RIGHT), 0: (1, ARM_LEFT), 1: (2, ARM_RIGHT)}  # dst: (src, arm)
    plan = []
    dst = empty
    for k in range(3):
        src, arm = cycle[dst]
        plan.append((src, dst, arm))
        dst = src
    log("plan: " + str(plan))
    homes = 0
    for k in range(3):
        nxt = plan[k + 1][2] if k < 2 else ARM_LEFT
        if nxt != plan[k][2]:
            homes += 1
    STATE["essential_left"] = 7 * 3 + homes + 3

    positions = dict(occupied)  # tray index -> block info
    for k in range(3):
        src, dst, arm = plan[k]
        next_arm = plan[k + 1][2] if k < 2 else ARM_LEFT
        block = positions.get(src)
        if k == 2:
            # the block to pick was placed by this program: re-perceive it
            seen = None
            try:
                for b in find_blocks(trays, ("red cube", "red block", "cube")):
                    if b["tray"] == src:
                        seen = b
            except Exception as e:
                log("re-perception exception: " + str(e)[:200])
            if seen is not None:
                log("re-perceived block in tray " + str(src))
                block = seen
            else:
                log("re-perception failed; using placed pose")
        if block is None:
            raise ValueError("no block info for tray " + str(src))
        go_home_after = (next_arm != arm)
        placed = do_move(arm, block, trays, src, dst, go_home_after)
        if placed is not None:
            positions[dst] = placed
        if src in positions:
            positions.pop(src)
        if STATE["terminated"]:
            break

    # press the button with the left arm, gripper closed
    if button is None:
        button = find_button(trays)
    if button is None:
        raise ValueError("button not found")
    bpt = (button["x"], button["y"], button["top"])
    pref = wrap90(-90.0, -135.0)
    press_or = choose_orientation(ARM_LEFT, bpt, (PRESS_PRE_UP, PRESS_DOWN), pref)
    log("press orientation " + str([press_or[0], press_or[1]]))
    move_tool(ARM_LEFT, "pre-press", bpt, PRESS_PRE_UP, press_or, 0.03, 200)
    gripper(ARM_LEFT, True)
    move_tool(ARM_LEFT, "press", bpt, PRESS_DOWN, press_or, 0.01, 60)
    log("press done; total steps " + str(STATE["steps"]))
    report["button"] = [round(button["x"], 3), round(button["y"], 3), round(button["top"], 3)]


try:
    main()
except Exception as e:
    report["errors"].append(str(e)[:500])
    print("ERROR: " + str(e)[:500])

report["total_steps"] = STATE["steps"]
result = report

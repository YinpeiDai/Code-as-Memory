# v01_servo_swing_button
# Pick the named cube, alternate it over the two targets (2N+1 visits => exactly N right->left
# transitions whichever side convention the task uses), put it down where it was picked, then press
# the button.  All motion goes through a step()-level joint servo with an end-effector distance
# settle check: move_to_pose's executor waits for 0.01 rad joint convergence, which a loaded arm
# never reaches (v00 lost ~120 ticks per motion and was truncated by the native deadline).
import math

report = {"stage": "start", "log": []}
FLAGS = {"ended": False}


def log(*parts):
    text = " ".join(str(p) for p in parts)
    print(text)
    if len(report["log"]) < 400:
        report["log"].append(text)


# ---------------------------------------------------------------- math helpers
def q_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw)


def q_rot(q, v):
    w, x, y, z = q
    p = (0.0, v[0], v[1], v[2])
    r = q_mul(q_mul(q, p), (w, -x, -y, -z))
    return (r[1], r[2], r[3])


def q_norm(q):
    n = math.sqrt(sum(c * c for c in q))
    return tuple(c / n for c in q)


def quantile(values, fraction):
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return 0.0
    return ordered[int((len(ordered) - 1) * fraction)]


def wrap90(deg):
    while deg > 45.0:
        deg -= 90.0
    while deg <= -45.0:
        deg += 90.0
    return deg


def dist3(a, b):
    return math.sqrt(sum((float(a[i]) - float(b[i])) ** 2 for i in range(3)))


# ---------------------------------------------------------------- language
NUMBERS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
           "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "once": 1, "twice": 2, "thrice": 3}
COLORS = ("red", "green", "blue", "yellow", "purple", "orange", "pink", "white", "black", "brown",
          "gray", "grey", "cyan", "magenta")


def tokens_of(text):
    clean = ""
    for ch in text.lower():
        if ch.isalnum():
            clean += ch
        else:
            clean += " "
    return clean.split()


def as_number(tok):
    if tok in NUMBERS:
        return NUMBERS[tok]
    if tok.isdigit():
        return int(tok)
    return None


def parse_count(toks):
    for i, tok in enumerate(toks):
        if tok in ("times", "time", "rounds", "round", "cycles", "cycle", "swings"):
            if i > 0 and as_number(toks[i - 1]) is not None:
                return as_number(toks[i - 1])
    for tok in toks:
        if tok in ("once", "twice", "thrice"):
            return NUMBERS[tok]
    for tok in toks:
        if tok.isdigit():
            return int(tok)
    return None


# ---------------------------------------------------------------- perception helpers
def seg_candidates(cam, prompt, limit=8):
    out = []
    try:
        found = segment_text(cam, prompt)
    except Exception as exc:
        log("[seg] exception", prompt, exc)
        return out
    cands = []
    try:
        if found.ok:
            cands = list(found.segmentations)
    except Exception:
        cands = []
    log("[seg]", cam, "'" + prompt + "'", "n=", len(cands))
    for cand in cands[:limit]:
        score = 0.0
        box = None
        try:
            score = float(cand.score)
        except Exception:
            score = 0.0
        try:
            box = [round(float(b), 1) for b in cand.box_xyxy]
        except Exception:
            box = None
        out.append({"cand": cand, "score": score, "box": box, "prompt": prompt})
    return out


def cloud_of(cand, cam, base):
    try:
        pc = mask_to_point_cloud(cand, cam, target_frame=base)
        pts = [(float(p[0]), float(p[1]), float(p[2])) for p in pc.points]
    except Exception as exc:
        log("[cloud] exception", exc)
        return [], None
    rgb = None
    try:
        cols = pc.colors
        if cols is not None and len(cols) > 0:
            sr = 0.0
            sg = 0.0
            sb = 0.0
            for c in cols:
                sr += float(c[0])
                sg += float(c[1])
                sb += float(c[2])
            n = float(len(cols))
            rgb = [sr / n, sg / n, sb / n]
            if max(rgb) > 1.5:
                rgb = [v / 255.0 for v in rgb]
    except Exception:
        rgb = None
    return pts, rgb


def colour_match(rgb, colour):
    if rgb is None or colour is None:
        return None
    r, g, b = rgb
    if colour == "red":
        return r - max(g, b)
    if colour == "green":
        return g - max(r, b)
    if colour == "blue":
        return b - max(r, g)
    if colour == "yellow":
        return min(r, g) - b
    if colour == "purple" or colour == "magenta":
        return min(r, b) - g
    if colour == "cyan":
        return min(g, b) - r
    if colour == "orange":
        return r - b - 0.3 * abs(g - 0.5 * r)
    return None


def stats_of(pts):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    zs = [p[2] for p in pts]
    return {
        "n": len(pts),
        "cx": quantile(xs, 0.5), "cy": quantile(ys, 0.5),
        "x_lo": quantile(xs, 0.05), "x_hi": quantile(xs, 0.95),
        "y_lo": quantile(ys, 0.05), "y_hi": quantile(ys, 0.95),
        "z_lo": quantile(zs, 0.03), "z_hi": quantile(zs, 0.97),
    }


def fmt(st):
    return ("n=%d c=(%.3f,%.3f) x=[%.3f,%.3f] y=[%.3f,%.3f] z=[%.3f,%.3f]" %
            (st["n"], st["cx"], st["cy"], st["x_lo"], st["x_hi"], st["y_lo"], st["y_hi"], st["z_lo"], st["z_hi"]))


def span_of(st):
    return max(st["x_hi"] - st["x_lo"], st["y_hi"] - st["y_lo"])


def yaw_from_points(pts):
    if len(pts) < 8:
        return 0.0
    best = None
    best_angle = 0.0
    angle = 0.0
    while angle < 90.0:
        a = math.radians(angle)
        c = math.cos(a)
        s = math.sin(a)
        us = [p[0] * c + p[1] * s for p in pts]
        vs = [-p[0] * s + p[1] * c for p in pts]
        area = (quantile(us, 0.97) - quantile(us, 0.03)) * (quantile(vs, 0.97) - quantile(vs, 0.03))
        if best is None or area < best:
            best = area
            best_angle = angle
        angle += 2.0
    return best_angle


def neg_key(t):
    return -t["key"]


def box_cx(t):
    if t.get("box") is None:
        return None
    return 0.5 * (t["box"][0] + t["box"][2])


# ---------------------------------------------------------------- robot helpers
def robot_state():
    return get_robot_state()


def ee_pos():
    return [float(v) for v in robot_state().end_effector_poses["primary"].position]


def joints_now():
    return [float(j) for j in robot_state().joint_positions["primary"]]


def gripper_value():
    try:
        return float(robot_state().gripper_positions["primary"])
    except Exception:
        return None


def sim_step_index():
    try:
        return int(round(float(robot_state().timestamp_s) / 0.05))
    except Exception:
        return -1


EMB = {"name": None}


def tick(q, grip):
    if FLAGS["ended"]:
        return False
    try:
        cmd = ArmCommand("joint_position", [float(v) for v in q], gripper_position=float(grip),
                         embodiment=EMB["name"])
        res = step(RobotAction(arms={"primary": cmd}))
    except Exception as exc:
        log("[tick] exception", exc)
        FLAGS["ended"] = True
        return False
    ended = False
    try:
        ended = bool(res.terminated) or bool(res.truncated)
    except Exception:
        ended = False
    try:
        if not bool(res.ok):
            log("[tick] step not ok", res.error)
            ended = True
    except Exception:
        pass
    if ended:
        log("[tick] episode ended at step", sim_step_index())
        FLAGS["ended"] = True
        return False
    return True


def solve(xyz, quat, base, seed):
    pose = Pose((float(xyz[0]), float(xyz[1]), float(xyz[2])), quat, base)
    try:
        ik = solve_ik(pose, seed_joints=seed)
        if ik.ok:
            return [float(v) for v in ik.joint_positions]
        log("[ik] failed", xyz, ik.error)
    except Exception as exc:
        log("[ik] exception", xyz, exc)
    try:
        ik = solve_ik(pose)
        if ik.ok:
            return [float(v) for v in ik.joint_positions]
        log("[ik] unseeded failed", xyz, ik.error)
    except Exception as exc:
        log("[ik] unseeded exception", xyz, exc)
    return None


def servo(xyz, quat, base, grip, label, tol=0.006, max_settle=10, dwell=0, max_joint_step=0.05,
          max_cart_step=0.025):
    """Interpolate in joint space to the IK goal one control tick at a time, then settle on EE distance."""
    if FLAGS["ended"]:
        return False
    start_step = sim_step_index()
    q0 = joints_now()
    goal = solve(xyz, quat, base, q0)
    if goal is None:
        log("[servo]", label, "no IK")
        return False
    p0 = ee_pos()
    dq = max(abs(goal[i] - q0[i]) for i in range(7))
    n = max(2, int(math.ceil(dq / max_joint_step)), int(math.ceil(dist3(p0, xyz) / max_cart_step)))
    for k in range(1, n + 1):
        a = float(k) / float(n)
        q = [q0[i] + (goal[i] - q0[i]) * a for i in range(7)]
        if not tick(q, grip):
            return False
    settle = 0
    err = dist3(ee_pos(), xyz)
    while err > tol and settle < max_settle:
        if not tick(goal, grip):
            return False
        settle += 1
        err = dist3(ee_pos(), xyz)
    for d in range(dwell):
        if not tick(goal, grip):
            return False
    end = ee_pos()
    log("[servo] %s n=%d settle=%d err=%.4f ee=(%.3f,%.3f,%.3f) steps=%d..%d grip=%s" %
        (label, n, settle, err, end[0], end[1], end[2], start_step, sim_step_index(), str(gripper_value())))
    return err <= max(tol * 2.5, 0.015)


def gripper_call(fn, label):
    if FLAGS["ended"]:
        return
    try:
        res = fn()
        n = -1
        try:
            n = int(res.steps_executed)
        except Exception:
            n = -1
        log("[gripper]", label, "ok=", res.ok, "steps=", n, "value=", gripper_value())
        try:
            if bool(res.terminated) or bool(res.truncated):
                FLAGS["ended"] = True
        except Exception:
            pass
    except Exception as exc:
        log("[gripper] exception", label, exc)


# ================================================================ main
try:
    ctx = get_task_context()
    language = str(ctx.language)
    log("[ctx] language:", language)
    report["language"] = language
    try:
        meta = cam_robomme.get_task_metadata()
        log("[meta] max_steps", meta["max_steps"], "video frames", meta["conditioning_video_frames"])
    except Exception as exc:
        log("[meta] exception", exc)

    state = robot_state()
    base = state.base_frame
    EMB["name"] = state.embodiment
    home_pose = state.end_effector_poses["primary"]
    log("[state] base", base, "emb", EMB["name"], "ee", [round(float(v), 3) for v in home_pose.position],
        "gripper", gripper_value(), "step", sim_step_index())

    cam = "front"
    try:
        cams = list(get_observation().cameras.keys())
        if cams and cam not in cams:
            for name in cams:
                if "wrist" not in str(name) and "hand" not in str(name):
                    cam = str(name)
                    break
    except Exception:
        pass

    toks = tokens_of(language)
    count = parse_count(toks)
    if count is None or count < 1:
        count = 1
        log("[lang] count not found, defaulting to 1")
    color = None
    for i, tok in enumerate(toks):
        if tok in COLORS and i + 1 < len(toks) and toks[i + 1] in ("cube", "block", "box"):
            color = tok
            break
    mentions_button = "button" in toks
    first_side = None
    for tok in toks:
        if tok in ("left", "right"):
            first_side = tok
            break
    log("[lang] count=", count, "colour=", color, "button=", mentions_button, "first side=", first_side)
    report["count"] = count

    # ------------------------------------------------ orientation
    home_q = q_norm(tuple(float(v) for v in home_pose.quaternion_wxyz))
    down_q = home_q
    if q_rot(home_q, (0.0, 0.0, 1.0))[2] > -0.9:
        down_q = (0.0, 1.0, 0.0, 0.0)
        log("[orient] home not top-down; using (0,1,0,0)")

    # ------------------------------------------------ cube
    cube_prompts = []
    if color:
        cube_prompts.append(color + " cube")
    cube_prompts += ["cube", "small block"]
    cube_cands = []
    for prompt in cube_prompts:
        for c in seg_candidates(cam, prompt):
            pts, rgb = cloud_of(c["cand"], cam, base)
            if len(pts) < 15:
                continue
            st = stats_of(pts)
            height = st["z_hi"] - st["z_lo"]
            span = span_of(st)
            cm = colour_match(rgb, color)
            log("   cube cand", round(c["score"], 3), c["box"], fmt(st), "h=%.3f span=%.3f" % (height, span),
                "rgb=", [round(v, 2) for v in rgb] if rgb else None, "match=", None if cm is None else round(cm, 3))
            if height < 0.012 or span > 0.12 or height > 0.12:
                continue
            key = c["score"]
            if cm is not None:
                key = c["score"] + (1.0 if cm > 0.12 else 0.0)
            cube_cands.append({"key": key, "pts": pts, "st": st, "box": c["box"]})
        if cube_cands and max(t["key"] for t in cube_cands) >= 1.0:
            break
        if cube_cands and color is None:
            break
    if not cube_cands:
        raise ValueError("cube not found")
    cube_cands = sorted(cube_cands, key=neg_key)
    cube_st = cube_cands[0]["st"]
    cube_pts = cube_cands[0]["pts"]
    log("[cube] chosen key=%.3f" % cube_cands[0]["key"], cube_cands[0]["box"], fmt(cube_st))

    # ------------------------------------------------ targets
    targets = []
    for prompt in ("target", "round target", "bullseye target", "circular disc"):
        for c in seg_candidates(cam, prompt):
            if c["score"] < 0.08:
                continue
            pts, rgb = cloud_of(c["cand"], cam, base)
            if len(pts) < 15:
                continue
            st = stats_of(pts)
            if st["z_hi"] - st["z_lo"] > 0.035:
                low = [p for p in pts if p[2] <= st["z_lo"] + 0.012]
                if len(low) >= 15:
                    st = stats_of(low)
            height = st["z_hi"] - st["z_lo"]
            span = span_of(st)
            log("   target cand", "'" + prompt + "'", round(c["score"], 3), c["box"], fmt(st),
                "h=%.3f span=%.3f" % (height, span))
            if height > 0.012 or span < 0.025 or span > 0.35:
                continue
            if math.hypot(st["cx"] - cube_st["cx"], st["cy"] - cube_st["cy"]) < 0.03 and span < 0.06:
                continue
            dup = None
            for t in targets:
                if math.hypot(t["cx"] - st["cx"], t["cy"] - st["cy"]) < 0.04:
                    dup = t
            if dup is not None:
                if c["score"] > dup["key"]:
                    dup.update(st)
                    dup["key"] = c["score"]
                    dup["box"] = c["box"]
                continue
            st["key"] = c["score"]
            st["box"] = c["box"]
            targets.append(st)
        if len(targets) >= 2:
            break
    targets = sorted(targets, key=neg_key)
    log("[targets] found", len(targets), [(round(t["cx"], 3), round(t["cy"], 3), round(t["key"], 2)) for t in targets])
    if len(targets) < 2:
        log("[targets] fewer than two; using lateral swing around the cube")
        targets = [
            {"cx": cube_st["cx"], "cy": cube_st["cy"] - 0.15, "z_hi": cube_st["z_lo"], "z_lo": cube_st["z_lo"], "box": None},
            {"cx": cube_st["cx"], "cy": cube_st["cy"] + 0.15, "z_hi": cube_st["z_lo"], "z_lo": cube_st["z_lo"], "box": None},
        ]
    targets = targets[:2]

    # "right" = right side of the front image (larger box x); fall back to the y axis seen from the camera
    bx0 = box_cx(targets[0])
    bx1 = box_cx(targets[1])
    if bx0 is not None and bx1 is not None and abs(bx0 - bx1) > 3.0:
        right_t = targets[0] if bx0 > bx1 else targets[1]
    else:
        right_t = targets[0] if targets[0]["cy"] > targets[1]["cy"] else targets[1]
    left_t = targets[1] if right_t is targets[0] else targets[0]
    first_t = right_t if first_side != "left" else left_t
    second_t = left_t if first_t is right_t else right_t
    # 2N+1 alternating visits: N first->second and N second->first transitions.
    sequence = []
    for k in range(2 * count + 1):
        sequence.append(first_t if k % 2 == 0 else second_t)
    log("[targets] first", (round(first_t["cx"], 3), round(first_t["cy"], 3)), "second",
        (round(second_t["cx"], 3), round(second_t["cy"], 3)), "visits", len(sequence))

    # ------------------------------------------------ button (localize now, while the view is clean)
    button = None
    if mentions_button:
        bcands = []
        for prompt in ("button", "push button", "white button", "gray button"):
            for c in seg_candidates(cam, prompt):
                pts, rgb = cloud_of(c["cand"], cam, base)
                if len(pts) < 10:
                    continue
                st = stats_of(pts)
                span = span_of(st)
                near_target = False
                for t in targets:
                    if math.hypot(t["cx"] - st["cx"], t["cy"] - st["cy"]) < 0.04:
                        near_target = True
                near_cube = math.hypot(cube_st["cx"] - st["cx"], cube_st["cy"] - st["cy"]) < 0.03
                log("   button cand", "'" + prompt + "'", round(c["score"], 3), c["box"], fmt(st),
                    "span=%.3f" % span, "near_target=", near_target, "near_cube=", near_cube)
                if near_target or near_cube or span > 0.12 or st["z_hi"] > 0.12 or st["z_hi"] < 0.008:
                    continue
                top = [p for p in pts if p[2] >= st["z_hi"] - 0.008]
                tst = stats_of(top) if len(top) >= 5 else st
                bcands.append({"key": c["score"], "x": tst["cx"], "y": tst["cy"], "z_top": st["z_hi"], "st": st})
            if bcands:
                break
        if bcands:
            bcands = sorted(bcands, key=neg_key)
            button = bcands[0]
            log("[button] chosen key=%.3f xy=(%.3f,%.3f) top=%.3f" % (button["key"], button["x"], button["y"],
                                                                      button["z_top"]))
        else:
            log("[button] not found")

    # ------------------------------------------------ grasp geometry
    top_z = cube_st["z_hi"]
    bottom_z = cube_st["z_lo"]
    table_z = min(bottom_z, min(t["z_lo"] for t in targets))
    cube_h = max(0.015, top_z - table_z)
    top_pts = [p for p in cube_pts if p[2] > top_z - 0.008]
    if len(top_pts) < 10:
        top_pts = cube_pts
    tst = stats_of(top_pts)
    cube_x = 0.5 * (tst["x_lo"] + tst["x_hi"])
    cube_y = 0.5 * (tst["y_lo"] + tst["y_hi"])
    cube_yaw = yaw_from_points(top_pts)
    finger_axis = q_rot(down_q, (0.0, 1.0, 0.0))
    finger_yaw = math.degrees(math.atan2(finger_axis[1], finger_axis[0]))
    delta = wrap90(cube_yaw - finger_yaw)
    half = math.radians(delta) / 2.0
    grasp_q = q_norm(q_mul((math.cos(half), 0.0, 0.0, math.sin(half)), down_q))
    grasp_z = max(table_z + 0.012, top_z - min(0.02, cube_h * 0.5))
    log("[grasp] top=%.3f bottom=%.3f table=%.3f h=%.3f xy=(%.3f,%.3f) yaw=%.1f delta=%.1f grasp_z=%.3f"
        % (top_z, bottom_z, table_z, cube_h, cube_x, cube_y, cube_yaw, delta, grasp_z))

    # ------------------------------------------------ pick
    report["stage"] = "grasp"
    hold_offset = grasp_z - table_z          # EE height above the cube's bottom face while held
    clearance = 0.04                          # cube bottom above the target top while hovering (v00: registers)
    transit_z = max(t["z_hi"] for t in targets) + clearance + hold_offset
    gripper_call(open_gripper, "open")
    grasped = False
    attempt = 0
    while attempt < 2 and not grasped and not FLAGS["ended"]:
        attempt += 1
        servo((cube_x, cube_y, top_z + 0.08), grasp_q, base, 1.0, "pregrasp%d" % attempt, tol=0.008)
        servo((cube_x, cube_y, grasp_z), grasp_q, base, 1.0, "descend%d" % attempt, tol=0.005,
              max_cart_step=0.012)
        gripper_call(close_gripper, "close%d" % attempt)
        g = gripper_value()
        servo((cube_x, cube_y, max(transit_z, grasp_z + 0.05)), grasp_q, base, 0.0, "lift%d" % attempt, tol=0.01,
              max_cart_step=0.015)
        g2 = gripper_value()
        log("[grasp] gripper after close", g, "after lift", g2)
        if g2 is None or g2 > 0.08:
            grasped = True
        else:
            log("[grasp] gripper closed on nothing; re-localizing")
            gripper_call(open_gripper, "reopen")
            best = None
            for c in seg_candidates(cam, cube_prompts[0]):
                pts, rgb = cloud_of(c["cand"], cam, base)
                if len(pts) < 10:
                    continue
                st = stats_of(pts)
                if st["z_hi"] - st["z_lo"] < 0.012 or span_of(st) > 0.12:
                    continue
                cm = colour_match(rgb, color)
                key = c["score"] + (1.0 if (cm is not None and cm > 0.12) else 0.0)
                if best is None or key > best[0]:
                    best = (key, st, pts)
            if best is not None:
                cube_st = best[1]
                top_z = cube_st["z_hi"]
                tp = [p for p in best[2] if p[2] > top_z - 0.008]
                if len(tp) < 10:
                    tp = best[2]
                tst = stats_of(tp)
                cube_x = 0.5 * (tst["x_lo"] + tst["x_hi"])
                cube_y = 0.5 * (tst["y_lo"] + tst["y_hi"])
                grasp_z = max(table_z + 0.012, top_z - min(0.02, cube_h * 0.5))
    report["grasped"] = grasped

    # ------------------------------------------------ swings
    report["stage"] = "swing"
    visits = []
    for k, t in enumerate(sequence):
        if FLAGS["ended"]:
            break
        hz = t["z_hi"] + clearance + hold_offset
        ok = servo((t["cx"], t["cy"], hz), grasp_q, base, 0.0, "visit%02d_%s" % (k + 1, "R" if t is right_t else "L"),
                   tol=0.008, dwell=3)
        visits.append(ok)
    report["visits"] = visits

    # ------------------------------------------------ put down where the cube was picked
    report["stage"] = "place"
    px, py = cube_x, cube_y
    servo((px, py, table_z + hold_offset + 0.05), grasp_q, base, 0.0, "above_place", tol=0.01)
    servo((px, py, table_z + hold_offset + 0.004), grasp_q, base, 0.0, "lower_place", tol=0.006,
          max_cart_step=0.012, max_settle=6)
    gripper_call(open_gripper, "release")
    servo((px, py, table_z + hold_offset + 0.07), grasp_q, base, 1.0, "retreat", tol=0.015, max_settle=4)

    # ------------------------------------------------ button
    if mentions_button and button is not None and not FLAGS["ended"]:
        report["stage"] = "button"
        gripper_call(close_gripper, "close_for_button")
        bx, by, bt = button["x"], button["y"], button["z_top"]
        servo((bx, by, bt + 0.06), grasp_q, base, 0.0, "button_above", tol=0.008)
        servo((bx, by, bt - 0.02), grasp_q, base, 0.0, "button_press", tol=0.004, max_cart_step=0.01,
              max_settle=6, dwell=4)
        pressed_z = ee_pos()[2]
        log("[button] lowest ee z %.3f vs top %.3f" % (pressed_z, bt))
        servo((bx, by, bt + 0.05), grasp_q, base, 0.0, "button_up", tol=0.015, max_settle=3)
        if not FLAGS["ended"] and pressed_z > bt - 0.006:
            servo((bx, by, bt - 0.035), grasp_q, base, 0.0, "button_press2", tol=0.004, max_cart_step=0.01,
                  max_settle=6, dwell=4)
            log("[button] second press ee z %.3f" % ee_pos()[2])
            servo((bx, by, bt + 0.05), grasp_q, base, 0.0, "button_up2", tol=0.015, max_settle=3)
    if not FLAGS["ended"]:
        q = joints_now()
        for i in range(3):
            if not tick(q, 0.0 if mentions_button else 1.0):
                break
    report["stage"] = "done"
except Exception as exc:
    log("[error]", exc)
    report["error"] = str(exc)

report["final_step"] = sim_step_index()
report["ended"] = FLAGS["ended"]
result = report

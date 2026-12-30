import math
# v06 (v05 + basket centre = mid-range of its upper-half cloud, not the median biased to the visible front wall):
# v05 (v04 + refinement z window bounded above, min extents, specific prompts only):
# v04: Cartesian EE servo (IK from a fixed home seed + step loop checked on EE position) replaces
# move_to_pose, whose joint-space convergence check fails under the OSC nullspace drift.
# Wrist refinement prefers the largest plausible above-table mask. Grasp verified by finger width; one retry.
report = {"log": []}


def log(*items):
    report["log"].append(" ".join(str(i) for i in items))


def quantile(values, fraction):
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return None
    return ordered[int((len(ordered) - 1) * fraction)]


def summarize(points):
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    zs = [p[2] for p in points]
    return {
        "n": len(points),
        "x": quantile(xs, 0.5), "y": quantile(ys, 0.5),
        "z_lo": quantile(zs, 0.03), "z_hi": quantile(zs, 0.97), "z_mid": quantile(zs, 0.5),
        "x_mid": 0.5 * (quantile(xs, 0.05) + quantile(xs, 0.95)),
        "y_mid": 0.5 * (quantile(ys, 0.05) + quantile(ys, 0.95)),
        "x_ext": quantile(xs, 0.95) - quantile(xs, 0.05),
        "y_ext": quantile(ys, 0.95) - quantile(ys, 0.05),
    }


def rnd(v):
    try:
        return round(v, 3)
    except Exception:
        return v


def brief(s):
    return {k: rnd(v) for k, v in s.items()}


ctx = get_task_context()
report["language"] = ctx.language
state0 = get_robot_state()
base_frame = state0.base_frame
embodiment = state0.embodiment
home_pose = state0.end_effector_poses["primary"]
home_joints = [float(v) for v in state0.joint_positions["primary"]]
down_q = tuple(float(v) for v in home_pose.quaternion_wxyz)


def candidates(camera, prompts, max_n=6, min_z=None, max_z=None):
    out = []
    for prompt in prompts:
        seg = segment_text(camera, prompt)
        if not seg.ok:
            log("seg fail", camera, prompt)
            continue
        for cand in seg.segmentations[:max_n]:
            try:
                pc = mask_to_point_cloud(cand, camera, target_frame=base_frame)
            except Exception as exc:
                log("pc err", exc)
                continue
            pts = pc.points
            if min_z is not None:
                pts = [p for p in pts if p[2] > min_z]
            if max_z is not None:
                pts = [p for p in pts if p[2] < max_z]
            if len(pts) < 15:
                continue
            s = summarize(pts)
            s["score"] = float(cand.score)
            s["prompt"] = prompt
            s["camera"] = camera
            s["box"] = [int(v) for v in cand.box_xyxy]
            out.append(s)
    return out


def pose(x, y, z):
    return Pose((x, y, z), down_q, base_frame)


def ee_pos():
    p = get_robot_state().end_effector_poses["primary"].position
    return [float(p[0]), float(p[1]), float(p[2])]


def command(q, grip):
    try:
        arm = ArmCommand("joint_position", q, gripper_position=grip, embodiment=embodiment)
    except Exception:
        arm = ArmCommand("joint_position", q, gripper_position=grip)
    return step(RobotAction(arms={"primary": arm}))


def servo(x, y, z, grip, label, tol=0.008, max_steps=160):
    target = pose(x, y, z)
    ik = solve_ik(target, seed_joints=home_joints)
    if not ik.ok:
        ik = solve_ik(target)
    if not ik.ok:
        log(label, "IK FAILED", rnd(x), rnd(y), rnd(z))
        return False
    q = [float(v) for v in ik.joint_positions]
    best = None
    stall = 0
    n = 0
    err = 1.0
    for n in range(max_steps):
        sr = command(q, grip)
        try:
            if sr.terminated or sr.truncated:
                log(label, "episode ended")
                return True
        except Exception:
            pass
        p = ee_pos()
        err = math.sqrt((p[0] - x) ** 2 + (p[1] - y) ** 2 + (p[2] - z) ** 2)
        if err < tol:
            break
        if best is None or err < best - 0.001:
            best = err
            stall = 0
        else:
            stall += 1
            if stall > 20:
                break
    p = ee_pos()
    log(label, "steps", n + 1, "err", rnd(err), "ee", [rnd(v) for v in p])
    return err < 3 * tol


def gripper_width():
    return float(get_robot_state().gripper_positions["primary"])


def main():
    # ---- Table height ----
    table_c = candidates("agentview", ["table"], max_n=2)
    table_z = None
    if table_c:
        table_z = max(table_c, key=lambda c: c["n"])["z_mid"]
    report["table_z"] = table_z

    floor_guess = table_z if table_z is not None else 0.0

    def object_height(c):
        ref = table_z if table_z is not None else c["z_lo"]
        return c["z_hi"] - ref

    # ---- Baskets ----
    bask_c = candidates("agentview", ["basket", "wicker basket"])
    bask_ok = [c for c in bask_c if c["score"] > 0.3 and c["x_ext"] > 0.06 and object_height(c) > 0.06]
    if not bask_ok:
        raise ValueError("basket not found")
    baskets = []
    for c in sorted(bask_ok, key=lambda c: -c["score"]):
        if not any(math.hypot(b["x"] - c["x"], b["y"] - c["y"]) < 0.08 for b in baskets):
            baskets.append(c)
    # Both objects go into one basket: the one nearest the robot base (most reachable).
    basket = min(baskets, key=lambda b: math.hypot(b["x"], b["y"]))
    # A container's visible cloud is dominated by its camera-facing outer wall, so the median is biased.
    # Use the mid-range of the upper half (walls/rim on every side) as the opening centre.
    upper = candidates("agentview", [basket["prompt"]], min_z=floor_guess + 0.5 * (basket["z_hi"] - floor_guess))
    upper = [c for c in upper if math.hypot(c["x"] - basket["x"], c["y"] - basket["y"]) < 0.06 and c["x_ext"] < 0.25 and c["y_ext"] < 0.25]
    if upper:
        u = max(upper, key=lambda c: c["score"])
        basket["x"], basket["y"] = u["x_mid"], u["y_mid"]
        report["basket_upper"] = brief(u)
    else:
        basket["x"], basket["y"] = basket["x_mid"], basket["y_mid"]
    report["baskets"] = [brief(b) for b in baskets]
    report["basket"] = brief(basket)

    def near_basket(c):
        return any(math.hypot(c["x"] - b["x"], c["y"] - b["y"]) < 0.1 for b in baskets)

    # ---- Tomato sauce (tall can) ----
    def find_tomato():
        tc = candidates("agentview", ["tomato sauce can", "tomato sauce"])
        ok = [c for c in tc if c["x_ext"] < 0.15 and c["y_ext"] < 0.15 and object_height(c) > 0.04 and not near_basket(c)]
        if not ok:
            return None
        return max(ok, key=lambda c: c["score"])

    tomato = find_tomato()
    if tomato is None:
        raise ValueError("tomato sauce not found")
    report["tomato"] = brief(tomato)

    # ---- Cookies (flat box; wrist camera at home sees it large) ----
    def find_cookies():
        cc = candidates("wrist", ["cookies box", "cookies"]) + candidates("agentview", ["cookies box", "cookies"])
        ok = []
        for c in cc:
            if math.hypot(c["x"] - tomato["x"], c["y"] - tomato["y"]) < 0.04:
                continue
            if near_basket(c) or c["x_ext"] > 0.15 or c["y_ext"] > 0.15 or object_height(c) > 0.05:
                continue
            ok.append(c)
        if not ok:
            return None
        return max(ok, key=lambda c: c["score"] + (0.2 if c["camera"] == "wrist" else 0.0) + 0.0002 * c["n"])

    biscuit = find_cookies()
    if biscuit is None:
        raise ValueError("cookie box not found")
    report["box_item"] = brief(biscuit)

    floor_z = table_z if table_z is not None else min(biscuit["z_lo"], tomato["z_lo"])
    transit_z = basket["z_hi"] + 0.13

    def refine_xy(gx, gy, top, prompts, name):
        # Wrist looks straight down from above the object: an above-table cloud is unbiased in XY.
        min_z = floor_z + 0.6 * (top - floor_z)
        cands = candidates("wrist", prompts, min_z=min_z, max_z=top + 0.02)
        ok = []
        for s in cands:
            d = math.hypot(s["x"] - gx, s["y"] - gy)
            if d > 0.06 or s["x_ext"] > 0.13 or s["y_ext"] > 0.13 or s["x_ext"] < 0.015 or s["y_ext"] < 0.015:
                continue
            ok.append(s)
        if not ok:
            log(name, "refine: none")
            return gx, gy
        s = max(ok, key=lambda s: s["n"] * (0.5 + s["score"]))
        log(name, "refine", s["prompt"], rnd(s["score"]), "n", s["n"], "dxy", rnd(s["x"] - gx), rnd(s["y"] - gy), "ext", rnd(s["x_ext"]), rnd(s["y_ext"]))
        return s["x"], s["y"]

    def attempt(obj, name, prompts):
        gx, gy = obj["x"], obj["y"]
        top = obj["z_hi"]
        grasp_z = max(floor_z + 0.006, top - 0.03)
        open_gripper()
        servo(gx, gy, transit_z, 1.0, name + " above")
        servo(gx, gy, top + 0.15, 1.0, name + " observe")
        gx, gy = refine_xy(gx, gy, top, prompts, name)
        servo(gx, gy, top + 0.06, 1.0, name + " pregrasp")
        servo(gx, gy, grasp_z, 1.0, name + " grasp", tol=0.006)
        close_gripper()
        w_closed = gripper_width()
        servo(gx, gy, transit_z, 0.0, name + " lift")
        w_lift = gripper_width()
        log(name, "width closed", rnd(w_closed), "after lift", rnd(w_lift))
        return w_lift > 0.12, grasp_z

    def pick_and_place(obj, name, prompts, relocate):
        held = False
        grasp_z = None
        for tries in range(3):
            held, grasp_z = attempt(obj, name, prompts)
            if held:
                break
            log(name, "grasp failed, retry")
            open_gripper()
            servo(home_pose.position[0], home_pose.position[1], home_pose.position[2], 1.0, name + " clear view")
            fresh = relocate()
            if fresh is not None:
                obj = fresh
        if not held:
            return False
        servo(basket["x"], basket["y"], transit_z, 0.0, name + " over basket")
        release_z = basket["z_hi"] + 0.05 + (grasp_z - floor_z)
        servo(basket["x"], basket["y"], release_z, 0.0, name + " release height")
        open_gripper()
        servo(basket["x"], basket["y"], transit_z, 1.0, name + " retreat")
        return True

    report["first_done"] = pick_and_place(biscuit, "box", ["cookies box", "cookies"], find_cookies)
    servo(home_pose.position[0], home_pose.position[1], home_pose.position[2], 1.0, "home view")
    fresh = find_tomato()
    if fresh is not None:
        tomato = fresh
        report["tomato_relocalized"] = brief(tomato)
    report["second_done"] = pick_and_place(tomato, "tomato", ["tomato sauce can", "can"], find_tomato)


try:
    main()
except Exception as exc:
    report["error"] = str(exc)
result = report

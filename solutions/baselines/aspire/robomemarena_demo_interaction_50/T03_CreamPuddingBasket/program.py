import math

# v03 (= v02 + missed-grasp detection and re-grasp): cream -> basket, chocolate -> same basket. Top-down grasps, refined from the wrist camera.

report = {}
LOG = []
report["log"] = LOG


def log(*parts):
    line = " ".join(str(p) for p in parts)
    LOG.append(line[:400])
    print(line)

state0 = get_robot_state()
base = state0.base_frame
ctx = get_task_context()
report["language"] = ctx.language
log("LANG", ctx.language)
try:
    meta = cam_robomemarena.get_controller_metadata()
    log("CTRL_META", meta)
except Exception as exc:
    log("ctrl meta err", exc)
try:
    log("TASK_META", cam_robomemarena.get_task_metadata())
except Exception as exc:
    log("task meta err", exc)
log("BASE", base, "EE", state0.end_effector_poses["primary"])
log("JOINTS", state0.joint_positions["primary"], "GRIP", state0.gripper_positions)

obs = get_observation()
cams = list(obs.cameras.keys())
log("CAMERAS", cams)
AGENT = "agentview"
WRIST = "wrist"
for name in cams:
    if "wrist" in name or "hand" in name:
        WRIST = name
    if "agent" in name:
        AGENT = name


def quantile(values, fraction):
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return 0.0
    return ordered[int((len(ordered) - 1) * fraction)]


def cloud_of(candidate, camera):
    try:
        pc = mask_to_point_cloud(candidate, camera, target_frame=base)
    except Exception:
        pc = mask_to_point_cloud(candidate.mask, camera, target_frame=base)
    return pc


def summarize(points):
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    zs = [p[2] for p in points]
    return {
        "n": len(points),
        "x": (quantile(xs, 0.05), quantile(xs, 0.5), quantile(xs, 0.95)),
        "y": (quantile(ys, 0.05), quantile(ys, 0.5), quantile(ys, 0.95)),
        "z": (quantile(zs, 0.05), quantile(zs, 0.5), quantile(zs, 0.95)),
    }


def mean_color(pc):
    try:
        cols = pc.colors
        if cols is None or len(cols) == 0:
            return None
        r = sum(float(c[0]) for c in cols) / len(cols)
        g = sum(float(c[1]) for c in cols) / len(cols)
        b = sum(float(c[2]) for c in cols) / len(cols)
        return (r, g, b)
    except Exception:
        return None


def candidates(camera, prompts, label):
    out = []
    for prompt in prompts:
        seg = segment_text(camera, prompt)
        if not seg.ok:
            log("SEG", label, camera, prompt, "not ok", seg.error)
            continue
        for idx, cand in enumerate(seg.segmentations[:6]):
            try:
                pc = cloud_of(cand, camera)
                pts = [tuple(float(v) for v in p) for p in pc.points]
            except Exception as exc:
                log("SEG", label, prompt, idx, "cloud err", exc)
                continue
            if len(pts) < 3:
                log("SEG", label, prompt, idx, "few pts", len(pts))
                continue
            s = summarize(pts)
            col = mean_color(pc)
            log("SEG", label, camera, str(prompt), idx, "score", round(float(cand.score), 3),
                  "box", cand.box_xyxy, "sum", s, "col", col)
            out.append({"prompt": prompt, "idx": idx, "score": float(cand.score), "pts": pts,
                        "sum": s, "col": col, "box": cand.box_xyxy})
        if out:
            break
    return out


def plausible_small(c):
    s = c["sum"]
    dz = s["z"][2] - s["z"][0]
    dx = s["x"][2] - s["x"][0]
    dy = s["y"][2] - s["y"][0]
    r = math.sqrt(s["x"][1] ** 2 + s["y"][1] ** 2)
    return dz < 0.08 and dx < 0.2 and dy < 0.2 and r < 0.95


def blueness(c):
    col = c["col"]
    if col is None:
        return 0.0
    return col[2] - 0.5 * (col[0] + col[1])


def redness(c):
    col = c["col"]
    if col is None:
        return 0.0
    return col[0] - col[2]


def pick_best(cands, color_fn):
    good = [c for c in cands if plausible_small(c)]
    if not good:
        good = cands
    if not good:
        return None
    best = None
    best_key = None
    for c in good:
        key = c["score"] + (0.002 * color_fn(c) if c["col"] is not None else 0.0)
        if best_key is None or key > best_key:
            best_key = key
            best = c
    return best


def topdown_quat(yaw):
    # R = Rz(yaw) * Rx(180)
    return (0.0, math.cos(yaw / 2.0), math.sin(yaw / 2.0), 0.0)


def pose(x, y, z, yaw):
    return Pose((x, y, z), topdown_quat(yaw), base)


def move(p, label, tol=0.01, steps=250):
    res = move_to_pose(p, tolerance=tol, max_steps=steps)
    ee = get_robot_state().end_effector_poses["primary"].position
    log("MOVE", label, "ok", res.ok, "status", res.status, "steps", res.steps_executed,
          "target", [round(v, 3) for v in p.position], "ee", [round(float(v), 3) for v in ee])
    return res


def principal_yaw(pts):
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    sxx = sum((p[0] - mx) ** 2 for p in pts) / n
    syy = sum((p[1] - my) ** 2 for p in pts) / n
    sxy = sum((p[0] - mx) * (p[1] - my) for p in pts) / n
    theta = 0.5 * math.atan2(2.0 * sxy, sxx - syy)
    # long axis angle theta; gripper at yaw psi closes along (-sin psi, cos psi)
    # -> align psi with the long axis so fingers close across the short side
    while theta > math.pi / 2:
        theta -= math.pi
    while theta < -math.pi / 2:
        theta += math.pi
    ratio = (sxx + syy) and math.sqrt(max(sxx, syy) / max(1e-9, min(sxx, syy)))
    return theta, (mx, my), ratio


def top_surface(pts):
    zs = sorted(p[2] for p in pts)
    ztop = zs[int(0.9 * (len(zs) - 1))]
    sel = [p for p in pts if p[2] > ztop - 0.012]
    if len(sel) < 5:
        sel = pts
    return sel, ztop


# ---------------- scene survey ----------------
basket_cands = candidates(AGENT, ("basket", "wicker basket", "white basket"), "basket")
cream_cands = candidates(AGENT, ("blue cream cheese box", "blue box", "cream cheese"), "cream")
choc_cands = candidates(AGENT, ("chocolate pudding box", "red box", "brown box"), "choc")

# table height from the lowest of small objects is unknown; estimate from basket bottoms
baskets = []
for c in basket_cands:
    s = c["sum"]
    baskets.append(c)


def basket_target():
    # choose the basket candidate closest to the robot base among plausible sizes
    best = None
    best_r = None
    for c in basket_cands:
        s = c["sum"]
        dx = s["x"][2] - s["x"][0]
        dy = s["y"][2] - s["y"][0]
        if dx > 0.35 or dy > 0.35:
            continue
        r = math.sqrt(s["x"][1] ** 2 + s["y"][1] ** 2)
        if best_r is None or r < best_r:
            best_r = r
            best = c
    if best is None and basket_cands:
        best = basket_cands[0]
    return best


bk = basket_target()
if bk is None:
    raise ValueError("no basket found")
bx = 0.5 * (bk["sum"]["x"][0] + bk["sum"]["x"][2])
by = 0.5 * (bk["sum"]["y"][0] + bk["sum"]["y"][2])
brim = bk["sum"]["z"][2]
log("BASKET chosen", bk["prompt"], bk["idx"], "center", bx, by, "rim", brim)
report["basket"] = (bx, by, brim)

ee0 = get_robot_state().end_effector_poses["primary"]
log("EE0", ee0.position, ee0.quaternion_wxyz)


def held_width():
    try:
        return float(get_robot_state().gripper_positions["primary"])
    except Exception:
        return 1.0


def elapsed_s():
    try:
        return float(get_robot_state().timestamp_s)
    except Exception:
        return 0.0


EMPTY_GRIP = 0.12   # normalized width below this after closing = jaws met, nothing held
RETRY_BUDGET_S = 85.0  # do not start a re-grasp after this much episode time (2500 steps = 125 s)


def refine_from_wrist(name, color_fn, wrist_prompts, ox, oy, oz):
    yaw = 0.0
    wc = candidates(WRIST, wrist_prompts, name + "-wrist")
    wbest = pick_best(wc, color_fn)
    if wbest is not None:
        sel, ztop = top_surface(wbest["pts"])
        theta, (mx, my), ratio = principal_yaw(sel)
        log("WRIST", name, "center", mx, my, "ztop", ztop, "theta_deg", math.degrees(theta), "ratio", ratio)
        if abs(mx - ox) < 0.08 and abs(my - oy) < 0.08:
            ox, oy, oz = mx, my, ztop
            if ratio > 1.2:
                yaw = theta
    return ox, oy, oz, yaw


def grasp_once(name, color_fn, wrist_prompts, ox, oy, oz):
    open_gripper()
    move(pose(ox, oy, oz + 0.20, 0.0), name + " hover", tol=0.015, steps=300)
    ox, oy, oz, yaw = refine_from_wrist(name, color_fn, wrist_prompts, ox, oy, oz)
    move(pose(ox, oy, oz + 0.08, yaw), name + " pre", tol=0.01, steps=200)
    grasp_z = oz - 0.012
    move(pose(ox, oy, grasp_z, yaw), name + " grasp", tol=0.008, steps=150)
    cg = close_gripper()
    log("CLOSE", name, cg.ok, cg.status, cg.steps_executed, get_robot_state().gripper_positions)
    move(pose(ox, oy, oz + 0.10, yaw), name + " lift1", tol=0.015, steps=150)
    width = held_width()
    log("HOLD", name, "width after lift1", width)
    return width > EMPTY_GRIP, ox, oy, oz, yaw


def pick_and_place(name, cands, color_fn, wrist_prompts):
    obj = pick_best(cands, color_fn)
    if obj is None:
        log("PICK", name, "not found")
        return False
    s = obj["sum"]
    ox, oy, oz = s["x"][1], s["y"][1], s["z"][2]
    log("PICK", name, "agent est", ox, oy, oz)
    attempt = 0
    while True:
        attempt += 1
        held, ox, oy, oz, yaw = grasp_once(name, color_fn, wrist_prompts, ox, oy, oz)
        if held:
            break
        log("MISS", name, "attempt", attempt, "t", elapsed_s())
        if attempt >= 3 or elapsed_s() > RETRY_BUDGET_S:
            break
        # re-localize from the wide camera: the object may have been nudged
        open_gripper()
        move(pose(ox, oy, oz + 0.20, 0.0), name + " miss-retreat", tol=0.02, steps=150)
        again = pick_best(candidates(AGENT, wrist_prompts, name + "-again"), color_fn)
        if again is not None:
            s = again["sum"]
            if abs(s["x"][1] - ox) < 0.15 and abs(s["y"][1] - oy) < 0.15:
                ox, oy, oz = s["x"][1], s["y"][1], s["z"][2]
    lift_z = max(oz + 0.30, brim + 0.25)
    move(pose(ox, oy, lift_z, yaw), name + " lift2", tol=0.02, steps=200)
    log("FINGERS after lift", get_robot_state().gripper_positions)
    move(pose(bx, by, lift_z, yaw), name + " over basket", tol=0.02, steps=300)
    move(pose(bx, by, brim + 0.12, yaw), name + " release pose", tol=0.015, steps=200)
    op = open_gripper()
    log("OPEN", name, op.ok, op.steps_executed)
    move(pose(bx, by, brim + 0.25, 0.0), name + " retreat", tol=0.02, steps=150)
    return True


report["cream"] = pick_and_place("cream", cream_cands, blueness,
                                 ("blue cream cheese box", "blue box", "cream cheese"))
report["choc"] = pick_and_place("choc", choc_cands, redness,
                                ("chocolate pudding box", "red box", "brown box"))

# final check of where things are
for label, prompts in (("cream_final", ("blue cream cheese box", "blue box")),
                       ("choc_final", ("chocolate pudding box", "red box"))):
    candidates(AGENT, prompts, label)

result = report

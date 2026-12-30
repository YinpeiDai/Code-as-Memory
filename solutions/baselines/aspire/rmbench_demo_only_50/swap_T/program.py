import math

# swap_T: swap the poses (position + yaw) of two identical T-blocks.
# Strategy (from the demonstrations): each block is grasped on its stem with the jaw
# perpendicular to the T symmetry axis; a block is placed with the SAME block-relative grasp
# at the other block's original pose, so the held block lands on the other's pose.
# Order: right arm picks the right block and parks it aside; left arm moves the left block
# onto the right block's original pose and goes home; right arm places its block onto the
# left block's original pose.

CAMERA = "head"
GRASP_ALONG = -0.01          # grasp point offset from top-surface centroid along T axis (toward stem)
GRASP_ABOVE_TABLE = 0.158    # EE height above the table surface at grasp
PREGRASP_DZ = 0.07
LIFT_DZ = 0.10
TRANSIT_DZ = 0.11
RELEASE_DZ = 0.015
TOP_BAND = 0.006

report = {"log": [], "moves": []}


def log(msg):
    text = str(msg)
    print(text)
    report["log"].append(text)


def quantile(values, fraction):
    ordered = sorted(values)
    if not ordered:
        return 0.0
    idx = int((len(ordered) - 1) * fraction)
    return ordered[idx]


def wrap(angle):
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


def quat_down(psi):
    # EE x-axis points down, jaw y-axis horizontal at yaw psi, z = x cross y.
    c = math.cos(psi)
    s = math.sin(psi)
    m = [[0.0, c, s], [0.0, s, -c], [-1.0, 0.0, 0.0]]
    tr = m[0][0] + m[1][1] + m[2][2]
    if tr > 0:
        S = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * S
        x = (m[2][1] - m[1][2]) / S
        y = (m[0][2] - m[2][0]) / S
        z = (m[1][0] - m[0][1]) / S
    elif m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        S = math.sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2.0
        w = (m[2][1] - m[1][2]) / S
        x = 0.25 * S
        y = (m[0][1] + m[1][0]) / S
        z = (m[0][2] + m[2][0]) / S
    elif m[1][1] > m[2][2]:
        S = math.sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2.0
        w = (m[0][2] - m[2][0]) / S
        x = (m[0][1] + m[1][0]) / S
        y = 0.25 * S
        z = (m[1][2] + m[2][1]) / S
    else:
        S = math.sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2.0
        w = (m[1][0] - m[0][1]) / S
        x = (m[0][2] + m[2][0]) / S
        y = (m[1][2] + m[2][1]) / S
        z = 0.25 * S
    if w < 0:
        w, x, y, z = -w, -x, -y, -z
    return (w, x, y, z)


def yaw_of_y_axis(q):
    # yaw of the EE y-axis for quaternion wxyz
    w, x, y, z = (float(v) for v in q)
    yx = 2.0 * (x * y - w * z)
    yy = 1.0 - 2.0 * (x * x + z * z)
    return math.atan2(yy, yx)


def analyze(points):
    pts = []
    for p in points:
        pts.append((float(p[0]), float(p[1]), float(p[2])))
    if len(pts) < 40:
        return None
    zs = [p[2] for p in pts]
    ztop = quantile(zs, 0.97)
    zlow = quantile(zs, 0.01)
    top = [p for p in pts if p[2] > ztop - TOP_BAND and p[2] < ztop + 0.01]
    if len(top) < 30:
        return None
    mx = quantile([p[0] for p in top], 0.5)
    my = quantile([p[1] for p in top], 0.5)
    top = [p for p in top if (p[0] - mx) ** 2 + (p[1] - my) ** 2 < 0.09 ** 2]
    if len(top) < 30:
        return None
    n = float(len(top))
    cx = sum(p[0] for p in top) / n
    cy = sum(p[1] for p in top) / n
    sxx = sum((p[0] - cx) ** 2 for p in top) / n
    syy = sum((p[1] - cy) ** 2 for p in top) / n
    sxy = sum((p[0] - cx) * (p[1] - cy) for p in top) / n
    theta = 0.5 * math.atan2(2.0 * sxy, sxx - syy)
    disc = math.sqrt(max(0.0, ((sxx - syy) / 2.0) ** 2 + sxy * sxy))
    l1 = (sxx + syy) / 2.0 + disc
    l2 = (sxx + syy) / 2.0 - disc
    ax = (math.cos(theta), math.sin(theta))
    pe = (-ax[1], ax[0])
    p1 = [(p[0] - cx) * ax[0] + (p[1] - cy) * ax[1] for p in top]
    p0 = [(p[0] - cx) * pe[0] + (p[1] - cy) * pe[1] for p in top]
    ext1 = quantile(p1, 0.98) - quantile(p1, 0.02)
    ext0 = quantile(p0, 0.98) - quantile(p0, 0.02)
    if ext1 > 0.25 or ext1 < 0.02:
        return None
    hw = quantile([abs(v) for v in p0], 0.95)
    wide = [p1[i] for i in range(len(p1)) if abs(p0[i]) > 0.6 * hw]
    method = "wide"
    flip = False
    if len(wide) >= 5:
        flip = (sum(wide) / len(wide)) < 0.0
    else:
        method = "skew"
        flip = (sum(v ** 3 for v in p1) / len(p1)) > 0.0
    if flip:
        theta = wrap(theta + math.pi)
    return {
        "cx": cx, "cy": cy, "theta": theta, "ztop": ztop, "zlow": zlow,
        "ntop": len(top), "npts": len(pts), "ext_major": ext1, "ext_minor": ext0,
        "eig_ratio": (l1 / l2) if l2 > 1e-12 else 0.0, "dir_method": method,
    }


def summary(est):
    return "c=(%.4f,%.4f) th=%.1fdeg ztop=%.4f zlow=%.4f ntop=%d ext=%.3fx%.3f evr=%.2f %s" % (
        est["cx"], est["cy"], math.degrees(est["theta"]), est["ztop"], est["zlow"],
        est["ntop"], est["ext_major"], est["ext_minor"], est["eig_ratio"], est["dir_method"])


def localize_block(prompts):
    for query in prompts:
        try:
            loc = localize_object(query, camera_name=CAMERA, target_frame=FRAME)
        except Exception as exc:
            log("localize %s raised %s" % (query, exc))
            continue
        try:
            ok = bool(loc.ok)
        except Exception:
            ok = False
        if not ok:
            log("localize %s not ok" % query)
            continue
        try:
            est = analyze(loc.point_cloud.points)
        except Exception as exc:
            log("analyze %s raised %s" % (query, exc))
            est = None
        if est is None:
            log("localize %s: implausible cloud" % query)
            continue
        est["prompt"] = query
        est["prompts"] = tuple(prompts)
        log("localized %s: %s" % (query, summary(est)))
        return est
    return None


def segment_candidates(prompt, limit=6):
    out = []
    try:
        seg = segment_text(CAMERA, prompt)
    except Exception as exc:
        log("segment_text %s raised %s" % (prompt, exc))
        return out
    try:
        if not seg.ok:
            return out
        cands = list(seg.segmentations)[:limit]
    except Exception as exc:
        log("segment_text %s unreadable %s" % (prompt, exc))
        return out
    for cand in cands:
        cloud = None
        try:
            cloud = mask_to_point_cloud(cand, CAMERA, target_frame=FRAME)
        except Exception:
            try:
                cloud = mask_to_point_cloud(cand.mask, CAMERA, target_frame=FRAME)
            except Exception as exc:
                log("mask_to_point_cloud failed %s" % exc)
                cloud = None
        if cloud is None:
            continue
        try:
            est = analyze(cloud.points)
        except Exception:
            est = None
        if est is not None:
            est["prompt"] = prompt
            est["prompts"] = (prompt,)
            out.append(est)
    return out


def sort_by(items, field, descending=False):
    out = list(items)
    for i in range(1, len(out)):
        j = i
        while j > 0 and ((out[j - 1][field] < out[j][field]) if descending else (out[j - 1][field] > out[j][field])):
            out[j - 1], out[j] = out[j], out[j - 1]
            j -= 1
    return out


def dist_xy(a, b):
    return math.sqrt((a["cx"] - b["cx"]) ** 2 + (a["cy"] - b["cy"]) ** 2)


def steps_of(res):
    try:
        return int(res.steps_executed)
    except Exception:
        return None


def ok_of(res):
    try:
        return bool(res.ok)
    except Exception:
        return False


def record(name, res):
    entry = {"name": name, "ok": ok_of(res), "steps": steps_of(res)}
    try:
        entry["status"] = str(res.status)
    except Exception:
        pass
    try:
        if res.error is not None:
            entry["error"] = str(res.error)[:300]
    except Exception:
        pass
    report["moves"].append(entry)
    log("move %s -> ok=%s steps=%s status=%s" % (name, entry["ok"], entry["steps"], entry.get("status")))
    return res


def pose_at(x, y, z, psi):
    return Pose((x, y, z), quat_down(psi), FRAME)


def ik_ok(pose, arm):
    seed = None
    try:
        seed = [float(v) for v in get_robot_state().joint_positions[arm]]
    except Exception:
        seed = None
    if seed is not None:
        try:
            if bool(solve_ik(pose, seed_joints=seed, arm=arm).ok):
                return True
        except Exception as exc:
            log("solve_ik(seed) raised %s" % exc)
    try:
        return bool(solve_ik(pose, arm=arm).ok)
    except Exception as exc:
        log("solve_ik raised %s" % exc)
        return False


def used_steps():
    total = 0
    for entry in report["moves"]:
        if entry.get("steps") is not None:
            total += entry["steps"]
    return total


def return_home(arm, label):
    """Bounded return to the joint configuration captured at program start."""
    target = home_joints.get(arm)
    res = None
    if target is not None:
        try:
            res = record(label, move_to_joints(target, tolerance=0.03, max_steps=100, arm=arm))
        except Exception as exc:
            log("move_to_joints %s raised %s" % (label, exc))
            res = None
    if res is None or (not ok_of(res) and (steps_of(res) or 0) == 0):
        try:
            res = record(label + "_go_home", go_home(arm=arm))
        except Exception as exc:
            log("go_home %s raised %s" % (label, exc))
    return res


def move(name, x, y, z, psi, arm, tol=0.01, max_steps=200, retries=0):
    pose = pose_at(x, y, z, psi)
    res = None
    for attempt in range(retries + 1):
        try:
            res = move_to_pose(pose, tolerance=tol, max_steps=max_steps, arm=arm)
        except Exception as exc:
            log("move %s raised %s" % (name, exc))
            res = None
        if res is None:
            continue
        record(name if attempt == 0 else name + "_retry", res)
        if ok_of(res):
            return res
        st = steps_of(res)
        if st == 0 and attempt == 0:
            # planning failure; a retry would fail identically
            return res
        max_steps = 50
    return res


def ee_position(arm):
    try:
        p = get_robot_state().end_effector_poses[arm].position
        return (float(p[0]), float(p[1]), float(p[2]))
    except Exception:
        return None


def gripper(name, arm, close):
    try:
        if close:
            res = close_gripper(arm=arm)
        else:
            res = open_gripper(arm=arm)
        record(name, res)
        return res
    except Exception as exc:
        log("gripper %s raised %s" % (name, exc))
        return None


def choose_k(theta_src, theta_tgt, pref):
    best = 0
    best_cost = None
    for k in (0, 1):
        a = wrap(theta_src + math.pi / 2 + k * math.pi - pref)
        b = wrap(theta_tgt + math.pi / 2 + k * math.pi - pref)
        cost = max(abs(a), abs(b))
        if best_cost is None or cost < best_cost:
            best_cost = cost
            best = k
    return best


def pick(block, arm, theta_tgt, pref, grasp_z, label):
    """Grasp `block` with `arm`; returns dict with jaw k, along offset, psi; or None."""
    k0 = choose_k(block["theta"], theta_tgt, pref)
    gx = block["cx"] + GRASP_ALONG * math.cos(block["theta"])
    gy = block["cy"] + GRASP_ALONG * math.sin(block["theta"])
    chosen = None
    for k in (k0, 1 - k0):
        psi = wrap(block["theta"] + math.pi / 2 + k * math.pi)
        if ik_ok(pose_at(gx, gy, grasp_z + PREGRASP_DZ, psi), arm) and ik_ok(pose_at(gx, gy, grasp_z, psi), arm):
            chosen = k
            break
        log("%s: IK failed for jaw k=%d" % (label, k))
    if chosen is None:
        chosen = k0
        log("%s: no IK-verified jaw yaw, trying k=%d anyway" % (label, k0))
    psi = wrap(block["theta"] + math.pi / 2 + chosen * math.pi)
    move(label + "_pregrasp", gx, gy, grasp_z + PREGRASP_DZ, psi, arm, tol=0.015, max_steps=200)
    move(label + "_descend", gx, gy, grasp_z, psi, arm, tol=0.01, max_steps=100, retries=1)
    gripper(label + "_close", arm, True)
    along = GRASP_ALONG
    ee = ee_position(arm)
    if ee is not None:
        meas = (ee[0] - block["cx"]) * math.cos(block["theta"]) + (ee[1] - block["cy"]) * math.sin(block["theta"])
        log("%s: EE after close (%.4f,%.4f,%.4f) along=%.4f" % (label, ee[0], ee[1], ee[2], meas))
        if abs(meas - GRASP_ALONG) < 0.015:
            along = meas
    move(label + "_lift", gx, gy, grasp_z + LIFT_DZ, psi, arm, tol=0.02, max_steps=100)
    return {"k": chosen, "along": along, "psi": psi, "gx": gx, "gy": gy}


def lifted_check(prompts, block, label):
    """Return True if the block appears lifted (or not visible), False if still on the table."""
    est = localize_block(prompts)
    if est is None:
        log("%s: block not re-localized after lift (assume held)" % label)
        return True
    moved = dist_xy(est, block)
    rise = est["ztop"] - block["ztop"]
    log("%s: re-localized rise=%.4f moved=%.4f" % (label, rise, moved))
    if rise < 0.02 and moved < 0.06:
        return False
    return True


def place(arm, grip, theta_src, target, grasp_z, label, final=False):
    dth = wrap(target["theta"] - theta_src)
    psi = wrap(grip["psi"] + dth)
    px = target["cx"] + grip["along"] * math.cos(target["theta"])
    py = target["cy"] + grip["along"] * math.sin(target["theta"])
    log("%s: place at (%.4f,%.4f) psi=%.1fdeg" % (label, px, py, math.degrees(psi)))
    move(label + "_transit", px, py, grasp_z + TRANSIT_DZ, psi, arm, tol=0.015, max_steps=200)
    move(label + "_lower", px, py, grasp_z + RELEASE_DZ, psi, arm, tol=0.01, max_steps=100, retries=1)
    gripper(label + "_release", arm, False)
    if final and used_steps() > 540:
        log("%s: skipping retract, budget %d" % (label, used_steps()))
        return
    move(label + "_retract", px, py, grasp_z + PREGRASP_DZ, psi, arm, tol=0.02, max_steps=100)


# ------------------------------------------------------------------ main
ctx = get_task_context()
report["language"] = str(ctx.language)
log("task: %s" % ctx.language)
try:
    report["controller"] = str(cam_rmbench.get_controller_metadata())[:1500]
except Exception as exc:
    report["controller"] = "unavailable: %s" % exc
try:
    report["task_meta"] = str(cam_rmbench.get_task_metadata())[:800]
except Exception as exc:
    report["task_meta"] = "unavailable: %s" % exc

state0 = get_robot_state()
FRAME = "world"
try:
    if state0.base_frame:
        FRAME = str(state0.base_frame)
except Exception:
    pass
log("frame %s" % FRAME)

home = {}
pref = {}
home_joints = {}
for arm_name in ("primary", "secondary"):
    try:
        eep = state0.end_effector_poses[arm_name]
        home[arm_name] = (float(eep.position[0]), float(eep.position[1]), float(eep.position[2]))
        pref[arm_name] = yaw_of_y_axis(eep.quaternion_wxyz)
    except Exception as exc:
        log("no EE pose for %s: %s" % (arm_name, exc))
        home[arm_name] = None
        pref[arm_name] = math.pi
    try:
        home_joints[arm_name] = [float(v) for v in state0.joint_positions[arm_name]]
    except Exception as exc:
        log("no joints for %s: %s" % (arm_name, exc))
        home_joints[arm_name] = None
    log("%s home=%s jaw-pref=%.1fdeg" % (arm_name, home[arm_name], math.degrees(pref[arm_name])))

# --- perception: both blocks from the untouched scene
red = localize_block(("red block", "red T-shaped block", "red object"))
blue = localize_block(("blue block", "blue T-shaped block", "blue object"))
blocks = []
if red is not None and blue is not None and dist_xy(red, blue) > 0.06:
    blocks = [red, blue]
else:
    log("colour prompts failed or coincide; trying generic candidates")
    cands = []
    for prompt in ("T-shaped block", "block", "red block", "blue block"):
        cands.extend(segment_candidates(prompt))
        picked = []
        for c in sort_by(cands, "ntop", descending=True):
            if all(dist_xy(c, o) > 0.06 for o in picked):
                picked.append(c)
        if len(picked) >= 2:
            blocks = picked[:2]
            break
if len(blocks) < 2:
    report["error"] = "could not localize two blocks"
    raise ValueError("could not localize two T-blocks")

blocks = sort_by(blocks, "cx")
left_blk = blocks[0]
right_blk = blocks[1]
report["left_block"] = summary(left_blk) + " " + left_blk["prompt"]
report["right_block"] = summary(right_blk) + " " + right_blk["prompt"]

lows = [left_blk["zlow"], right_blk["zlow"]]
table_z = min(lows)
tops_min = min(left_blk["ztop"], right_blk["ztop"])
table_ok = tops_min - 0.10 < table_z < tops_min - 0.015
if not table_ok:
    log("table estimate %.4f implausible vs top %.4f; using top-relative grasp" % (table_z, tops_min))
grasp_z = {}
for key, blk in (("left", left_blk), ("right", right_blk)):
    if table_ok:
        gz = table_z + GRASP_ABOVE_TABLE
    else:
        gz = blk["ztop"] + 0.118
    gz = max(gz, blk["ztop"] + 0.10)
    gz = min(gz, blk["ztop"] + 0.13)
    grasp_z[key] = gz
log("table_z=%.4f grasp_z left=%.4f right=%.4f" % (table_z, grasp_z["left"], grasp_z["right"]))
report["table_z"] = table_z

# --- 1. right arm picks the right block
grip_r = pick(right_blk, "secondary", left_blk["theta"], pref["secondary"], grasp_z["right"], "R")
if not lifted_check(right_blk["prompts"], right_blk, "R"):
    log("R: grasp appears to have failed; re-localizing and retrying once")
    gripper("R_reopen", "secondary", False)
    again = localize_block(right_blk["prompts"])
    if again is not None and dist_xy(again, right_blk) < 0.1:
        right_src = again
    else:
        right_src = right_blk
    grip_r = pick(right_src, "secondary", left_blk["theta"], pref["secondary"], grasp_z["right"], "R2")
    right_theta_src = right_src["theta"]
else:
    right_theta_src = right_blk["theta"]

# --- park the right block aside so its original spot is free
parked = False
cur = ee_position("secondary")
if home["secondary"] is not None and cur is not None:
    hx, hy = home["secondary"][0], home["secondary"][1]
    park_list = []
    for dz in (0.03, 0.0):
        for frac in (0.75, 0.6, 0.9, 0.5):
            park_list.append((frac, grasp_z["right"] + LIFT_DZ + dz))
    for frac, park_z in park_list:
        if parked:
            break
        px = right_blk["cx"] + frac * (hx - right_blk["cx"])
        py = right_blk["cy"] + frac * (hy - right_blk["cy"])
        if math.sqrt((px - right_blk["cx"]) ** 2 + (py - right_blk["cy"]) ** 2) < 0.13:
            continue
        if ik_ok(pose_at(px, py, park_z, grip_r["psi"]), "secondary"):
            res = move("R_park", px, py, park_z, grip_r["psi"], "secondary", tol=0.02, max_steps=200)
            if res is not None and (ok_of(res) or (steps_of(res) or 0) > 0):
                parked = True
if not parked:
    log("R: no park pose; going home with the block")
    return_home("secondary", "R_home_park")

# --- 2. left arm moves the left block onto the right block's original pose
grip_l = pick(left_blk, "primary", right_blk["theta"], pref["primary"], grasp_z["left"], "L")
left_theta_src = left_blk["theta"]
if not lifted_check(left_blk["prompts"], left_blk, "L"):
    log("L: grasp appears to have failed; re-localizing and retrying once")
    gripper("L_reopen", "primary", False)
    again = localize_block(left_blk["prompts"])
    left_src = again if (again is not None and dist_xy(again, left_blk) < 0.1) else left_blk
    grip_l = pick(left_src, "primary", right_blk["theta"], pref["primary"], grasp_z["left"], "L2")
    left_theta_src = left_src["theta"]

place("primary", grip_l, left_theta_src, right_blk, grasp_z["left"], "Lplace")
return_home("primary", "L_home")

# --- 3. right arm places its block onto the left block's original pose
place("secondary", grip_r, right_theta_src, left_blk, grasp_z["right"], "Rplace", final=True)

total = used_steps()
report["total_steps_counted"] = total
log("done; counted steps %d" % total)
result = report

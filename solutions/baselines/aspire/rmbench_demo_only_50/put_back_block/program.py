import math

# put_back_block: remember the block's mat, move the block to the centre of the
# four mats (right arm), press the button (left arm), then put the block back.
# Every object position is perceived at runtime from the head camera.

CAM = "head"
BLOCK_ARM = "secondary"
BUTTON_ARM = "primary"

# Generic relative offsets (end-effector frame origin above the perceived top face).
GRASP_DZ = 0.12
APPROACH_DZ = 0.18
LIFT_DZ = 0.17
PLACE_DZ = 0.125
PRESS_APPROACH_DZ = 0.17
PRESS_DZ = 0.135
PRESS_RETREAT_DZ = 0.17
STEP_BUDGET = 500

report = {"steps": 0, "log": [], "move_steps": [], "grip_steps": []}
state0 = get_robot_state()
base_frame = state0.base_frame
try:
    report["task"] = get_task_context().language
except Exception as exc:
    report["task"] = "unavailable: " + str(exc)
print("task:", report["task"])
try:
    print("controller:", cam_rmbench.get_controller_metadata())
except Exception as exc:
    print("controller metadata unavailable", exc)


def note(items):
    text = " ".join(str(item) for item in items)
    print(text)
    report["log"].append(text)


# ---------------------------------------------------------------- math helpers
def quantile(values, fraction):
    ordered = sorted(values)
    if not ordered:
        return None
    return ordered[int((len(ordered) - 1) * fraction)]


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
    n = math.sqrt(sum(c * c for c in q))
    return tuple(c / n for c in q)


def axis_quat(axis, deg):
    half = math.radians(deg) / 2.0
    s = math.sin(half)
    return (math.cos(half), axis[0] * s, axis[1] * s, axis[2] * s)


def x_axis_of(q):
    w, x, y, z = q
    return (1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y))


def down_orientations(arm):
    """Top-down orientations derived from the arm's current (home) orientation:
    pitch the tool x-axis down, then offer world-yaw variants."""
    home_q = tuple(float(c) for c in get_robot_state().end_effector_poses[arm].quaternion_wxyz)
    base = None
    for pitch in (90.0, -90.0):
        cand = qnorm(qmul(home_q, axis_quat((0.0, 1.0, 0.0), pitch)))
        if x_axis_of(cand)[2] < -0.9:
            base = cand
            break
    if base is None:
        base = qnorm(qmul(home_q, axis_quat((0.0, 1.0, 0.0), 90.0)))
    out = []
    for yaw in (0.0, -90.0, 90.0, 180.0):
        out.append(qnorm(qmul(axis_quat((0.0, 0.0, 1.0), yaw), base)))
    return out


# ---------------------------------------------------------------- perception
def cloud_xyz(candidate):
    try:
        pc = mask_to_point_cloud(candidate, CAM, base_frame)
    except Exception as exc:
        note(["mask_to_point_cloud failed", exc])
        return []
    pts = []
    try:
        for p in pc.points:
            x = float(p[0])
            y = float(p[1])
            z = float(p[2])
            if x == x and y == y and z == z:
                pts.append((x, y, z))
    except Exception as exc:
        note(["point read failed", exc])
    return pts


def top_face(pts, band):
    """Centre (x, y) and height of the highest face of a compact object."""
    zs = [p[2] for p in pts]
    ztop = quantile(zs, 0.95)
    top = [p for p in pts if p[2] >= ztop - band]
    if len(top) < 5:
        top = pts
    return (
        quantile([p[0] for p in top], 0.5),
        quantile([p[1] for p in top], 0.5),
        ztop,
    )


def candidates_for(prompts):
    found = []
    for prompt in prompts:
        try:
            seg = segment_text(CAM, prompt)
        except Exception as exc:
            note(["segment_text error", prompt, exc])
            continue
        if not seg.ok:
            note(["segment_text not ok", prompt])
            continue
        count = 0
        for cand in seg.segmentations[:8]:
            try:
                score = float(cand.score)
            except Exception:
                score = 0.0
            pts = cloud_xyz(cand)
            count += 1
            if len(pts) < 15:
                continue
            found.append({"prompt": prompt, "score": score, "pts": pts})
        note(["prompt", prompt, "candidates", count])
    return found


def extent_xy(pts):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return (quantile(xs, 0.95) - quantile(xs, 0.05), quantile(ys, 0.95) - quantile(ys, 0.05))


def dist2(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


# --- mats -> centre of the cross
mat_cands = candidates_for(("blue mat", "blue square mat", "blue rectangle"))
mat_centres = []
all_mat_pts = []
table_zs = []
for cand in mat_cands:
    pts = cand["pts"]
    zmed = quantile([p[2] for p in pts], 0.5)
    flat = [p for p in pts if abs(p[2] - zmed) < 0.012]
    if len(flat) < 15:
        continue
    all_mat_pts.extend(flat)
    table_zs.append(zmed)
    ex, ey = extent_xy(flat)
    if ex > 0.15 or ey > 0.15:
        continue  # merged mask; only used for the bounding-box fallback
    c = (quantile([p[0] for p in flat], 0.5), quantile([p[1] for p in flat], 0.5))
    merged = False
    for known in mat_centres:
        if dist2(known["c"], c) < 0.03:
            merged = True
            break
    if not merged:
        mat_centres.append({"c": c, "score": cand["score"], "n": len(flat)})
note(["distinct mats", [(round(m["c"][0], 3), round(m["c"][1], 3)) for m in mat_centres]])

def mat_size(m):
    return -m["n"]


centre = None
if len(mat_centres) >= 4:
    chosen = sorted(mat_centres, key=mat_size)[:4]
    centre = (sum(m["c"][0] for m in chosen) / 4.0, sum(m["c"][1] for m in chosen) / 4.0)
    report["centre_source"] = "four_mats"
if centre is None and len(mat_centres) == 3:
    # in a cross of four mats, the farthest pair of any three is an opposite pair
    far = None
    for i in range(3):
        for j in range(i + 1, 3):
            d = dist2(mat_centres[i]["c"], mat_centres[j]["c"])
            if far is None or d > far[0]:
                far = (d, mat_centres[i]["c"], mat_centres[j]["c"])
    centre = ((far[1][0] + far[2][0]) / 2.0, (far[1][1] + far[2][1]) / 2.0)
    report["centre_source"] = "opposite_pair"
if centre is None and len(all_mat_pts) >= 30:
    xs = [p[0] for p in all_mat_pts]
    ys = [p[1] for p in all_mat_pts]
    centre = ((quantile(xs, 0.01) + quantile(xs, 0.99)) / 2.0, (quantile(ys, 0.01) + quantile(ys, 0.99)) / 2.0)
    report["centre_source"] = "mat_bbox"
if centre is None:
    raise ValueError("could not perceive the mats / centre")
table_z = quantile(table_zs, 0.5) if table_zs else None
note(["centre", round(centre[0], 4), round(centre[1], 4), report.get("centre_source"), "table_z", table_z])

# --- block (closest compact red object to the centre)
block_cands = candidates_for(("red cube", "red block", "small red cube"))
block = None
for cand in block_cands:
    ex, ey = extent_xy(cand["pts"])
    if ex > 0.09 or ey > 0.09:
        continue
    t = top_face(cand["pts"], 0.007)
    d = dist2(t, centre)
    if d > 0.25:
        continue
    key = d - 0.02 * cand["score"]
    if block is None or key < block["key"]:
        block = {"top": t, "key": key, "prompt": cand["prompt"], "score": cand["score"]}
if block is None:
    raise ValueError("block not found")
orig = block["top"]
note(["block original top", [round(v, 4) for v in orig], block["prompt"], round(block["score"], 3)])

# Refine the centre with mats the block does not occlude: drop the block's own mat
# and take the midpoint of the farthest (opposite) pair among the rest.
if len(mat_centres) >= 4:
    others = [m for m in mat_centres if dist2(m["c"], orig) > 0.06]
    if len(others) == len(mat_centres) - 1:
        far = None
        for i in range(len(others)):
            for j in range(i + 1, len(others)):
                d = dist2(others[i]["c"], others[j]["c"])
                if far is None or d > far[0]:
                    far = (d, others[i]["c"], others[j]["c"])
        refined = ((far[1][0] + far[2][0]) / 2.0, (far[1][1] + far[2][1]) / 2.0)
        if dist2(refined, centre) < 0.03:
            note(["centre refined from", [round(v, 4) for v in centre], "to", [round(v, 4) for v in refined]])
            centre = refined
            report["centre_source"] = "unoccluded_opposite_pair"
report["block_original"] = [round(v, 4) for v in orig]
report["centre"] = [round(centre[0], 4), round(centre[1], 4)]

# --- button (compact red object, away from the block and the mats)
button_cands = candidates_for(("red button", "round red button", "button"))
button = None
for cand in button_cands:
    ex, ey = extent_xy(cand["pts"])
    if ex > 0.12 or ey > 0.12:
        continue
    t = top_face(cand["pts"], 0.006)
    if dist2(t, orig) < 0.08 or dist2(t, centre) < 0.08:
        continue
    key = -cand["score"]
    if button is None or key < button["key"]:
        button = {"top": t, "key": key, "prompt": cand["prompt"]}
if button is None:
    raise ValueError("button not found")
btn = button["top"]
note(["button top", [round(v, 4) for v in btn], button["prompt"]])
report["button"] = [round(v, 4) for v in btn]

# ---------------------------------------------------------------- motion helpers
def steps_of(res):
    try:
        return int(res.steps_executed)
    except Exception:
        return 0


def remaining():
    return STEP_BUDGET - report["steps"]


def is_terminal(res):
    for probe in ("terminated", "truncated"):
        try:
            if probe == "terminated" and bool(res.terminated):
                return True
            if probe == "truncated" and bool(res.truncated):
                return True
        except Exception:
            pass
    return False


def ee_error(arm, pos):
    try:
        cur = get_robot_state().end_effector_poses[arm].position
        return round(math.sqrt(sum((float(cur[i]) - pos[i]) ** 2 for i in range(3))), 4)
    except Exception:
        return None


def move(arm, pos, quats, label, tolerance=0.02, max_steps=150):
    """move_to_pose with a fallback over orientation candidates and plan length."""
    last = None
    if report.get("terminal"):
        note([label, "skipped: episode already terminal"])
        return quats[0], None
    for q in quats:
        for cap in (max_steps, 300):
            pose = Pose(tuple(pos), tuple(q), base_frame)
            try:
                res = move_to_pose(pose, tolerance=tolerance, max_steps=cap, arm=arm)
            except Exception as exc:
                note([label, "move_to_pose raised", exc])
                res = None
            if res is None:
                continue
            n = steps_of(res)
            report["steps"] += n
            if n > 0:
                report["move_steps"].append(n)
            try:
                err = str(res.error)
            except Exception:
                err = ""
            note([label, "ok", res.ok, "steps", n, "total", report["steps"], "ee_err", ee_error(arm, pos), err[:160] if not res.ok else ""])
            last = res
            if is_terminal(res):
                report["terminal"] = label
                return q, res
            if res.ok or n > 0:
                return q, res
            if "max_steps" not in err:
                break
    if last is None:
        note([label, "motion failed without a result"])
    return quats[0], last


def gripper(arm, close, label):
    if report.get("terminal"):
        note([label, "skipped: episode already terminal"])
        return None
    try:
        res = close_gripper(arm=arm) if close else open_gripper(arm=arm)
    except Exception as exc:
        note([label, "gripper raised", exc])
        return None
    n = steps_of(res)
    report["steps"] += n
    if n > 0:
        report["grip_steps"].append(n)
    note([label, "ok", res.ok, "steps", n, "total", report["steps"]])
    if is_terminal(res):
        report["terminal"] = label
    return res


def gripper_value(arm):
    st = get_robot_state()
    try:
        return float(st.gripper_positions[arm])
    except Exception:
        pass
    try:
        return float(st.grippers[arm])
    except Exception:
        return None


def mean_cost(values, default):
    if not values:
        return default
    return sum(values) / float(len(values))


def phase3_need():
    return 2 * mean_cost(report["move_steps"], 40) + 2 * mean_cost(report["grip_steps"], 15) + 10


def ik_ok(arm, pos, q):
    try:
        return bool(solve_ik(Pose(tuple(pos), tuple(q), base_frame), arm=arm).ok)
    except Exception:
        return False


def order_by_ik(arm, positions, quats):
    good = [q for q in quats if all(ik_ok(arm, p, q) for p in positions)]
    rest = [q for q in quats if q not in good]
    return good + rest


# Close the button arm's gripper in the same tick budget as the block work.
try:
    res = set_grippers({BUTTON_ARM: 0.0, BLOCK_ARM: 1.0})
    report["steps"] += steps_of(res)
    note(["set_grippers early close", res.ok, steps_of(res)])
except Exception as exc:
    note(["set_grippers unavailable", exc])

# ---------------------------------------------------------------- phase 1: block -> centre
top_z = orig[2]
grasp_pos = (orig[0], orig[1], top_z + GRASP_DZ)
pre_pos = (orig[0], orig[1], top_z + APPROACH_DZ)
lift_pos = (orig[0], orig[1], top_z + LIFT_DZ)
centre_place = (centre[0], centre[1], top_z + PLACE_DZ)
centre_lift = (centre[0], centre[1], top_z + LIFT_DZ)
back_place = (orig[0], orig[1], top_z + PLACE_DZ + 0.005)

r_quats = order_by_ik(BLOCK_ARM, (grasp_pos, centre_place), down_orientations(BLOCK_ARM))
note(["block arm orientation", [round(c, 3) for c in r_quats[0]]])

rq, res = move(BLOCK_ARM, pre_pos, r_quats, "pre_grasp", tolerance=0.02)
rq, res = move(BLOCK_ARM, grasp_pos, [rq], "grasp_descend", tolerance=0.012)
gripper(BLOCK_ARM, True, "grasp_close")
move(BLOCK_ARM, lift_pos, [rq], "lift")
gv = gripper_value(BLOCK_ARM)
note(["gripper after lift", gv])

# One retry if the jaw closed on nothing and the block is still where it was.
if gv is not None and gv < 0.02 and remaining() > 220:
    retry = None
    for cand in candidates_for(("red cube", "red block")):
        t = top_face(cand["pts"], 0.007)
        if dist2(t, orig) < 0.05 and t[2] < top_z + 0.02:
            retry = t
            break
    if retry is not None:
        note(["grasp missed, retrying at", [round(v, 4) for v in retry]])
        gripper(BLOCK_ARM, False, "retry_open")
        orig = retry
        grasp_pos = (orig[0], orig[1], top_z + GRASP_DZ)
        back_place = (orig[0], orig[1], top_z + PLACE_DZ + 0.005)
        move(BLOCK_ARM, grasp_pos, [rq], "retry_descend", tolerance=0.012)
        gripper(BLOCK_ARM, True, "retry_close")
        move(BLOCK_ARM, lift_pos, [rq], "retry_lift")

move(BLOCK_ARM, centre_place, [rq], "to_centre", tolerance=0.015)
gripper(BLOCK_ARM, False, "release_centre")

# ---------------------------------------------------------------- phase 2: press the button
press_pre = (btn[0], btn[1], btn[2] + PRESS_APPROACH_DZ)
press_down = (btn[0], btn[1], btn[2] + PRESS_DZ)
press_up = (btn[0], btn[1], btn[2] + PRESS_RETREAT_DZ)
l_all = down_orientations(BUTTON_ARM)
l_pref = [l_all[1], l_all[0], l_all[2], l_all[3]]
l_quats = order_by_ik(BUTTON_ARM, (press_pre, press_down), l_pref)
gv_left = gripper_value(BUTTON_ARM)
note(["button arm gripper before press", gv_left])
if gv_left is None or gv_left > 0.05:
    gripper(BUTTON_ARM, True, "button_arm_close")
lq, res = move(BUTTON_ARM, press_pre, l_quats, "press_pre", tolerance=0.02)
move(BUTTON_ARM, press_down, [lq], "press_down", tolerance=0.02, max_steps=80)
if remaining() > phase3_need() + mean_cost(report["move_steps"], 40):
    move(BUTTON_ARM, press_up, [lq], "press_up", tolerance=0.025, max_steps=80)
else:
    note(["press_up skipped to keep budget for the return", remaining()])

# ---------------------------------------------------------------- phase 3: block back
gripper(BLOCK_ARM, True, "regrasp_close")
move(BLOCK_ARM, centre_lift, [rq], "centre_lift")
move(BLOCK_ARM, back_place, [rq], "to_original", tolerance=0.015)
gripper(BLOCK_ARM, False, "release_original")
if remaining() > 0.6 * mean_cost(report["move_steps"], 40):
    move(BLOCK_ARM, (back_place[0], back_place[1], back_place[2] + 0.05), [rq], "retreat", tolerance=0.03, max_steps=60)

report["done"] = True
result = report

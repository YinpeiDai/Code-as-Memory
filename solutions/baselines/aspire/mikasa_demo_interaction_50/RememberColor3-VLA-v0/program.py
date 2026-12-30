# v03 (v02 + faster approach: blended hover, deeper goal; accept >=2 cubes incl. cue colour): cue colour from point-cloud colours of low-threshold "cube" masks; hold until
# three distinct coloured cubes are visible; reach the matching cube with per-step IK
# (hover above until xy aligned, then descend to straddle it with the gripper open).
# Diagnostics go into `result` (print output is not recorded).

import math

LOG = []
result = {"log": LOG}


def log(*parts):
    LOG.append(" ".join(str(p) for p in parts))


state0 = get_robot_state()
BASE = state0.base_frame
EMB = state0.embodiment
ctx = get_task_context()
log("lang", ctx.language)

try:
    cam = get_observation().cameras["front"]
    try:
        log("rgb attr shape", len(cam.rgb), len(cam.rgb[0]))
    except Exception as exc:
        log("no rgb attr", exc)
except Exception as exc:
    log("cam err", exc)


def classify(rgb):
    r, g, b = rgb
    if r > g + 50 and r > b + 50:
        return "red"
    if g > r + 50 and g > b + 50:
        return "green"
    if b > r + 50 and b > g + 50:
        return "blue"
    return "unknown"


def cloud_item(cand):
    cloud = mask_to_point_cloud(cand, "front", target_frame=BASE)
    pts = cloud.points
    n = len(pts)
    if n < 5:
        return None
    mean_c = [0.0, 0.0, 0.0]
    try:
        cols = cloud.colors
        for c in cols:
            mean_c[0] += float(c[0]); mean_c[1] += float(c[1]); mean_c[2] += float(c[2])
        mean_c = [v / len(cols) for v in mean_c]
        if max(mean_c) <= 1.0:
            mean_c = [v * 255.0 for v in mean_c]
    except Exception as exc:
        log("colors err", exc)
    xs = sorted(float(p[0]) for p in pts)
    ys = sorted(float(p[1]) for p in pts)
    zs = sorted(float(p[2]) for p in pts)
    return {
        "color": classify(mean_c),
        "rgb": [round(v) for v in mean_c],
        "x": xs[n // 2], "y": ys[n // 2],
        "ztop": zs[int(0.9 * (n - 1))],
        "xext": xs[int(0.95 * (n - 1))] - xs[int(0.05 * (n - 1))],
        "yext": ys[int(0.95 * (n - 1))] - ys[int(0.05 * (n - 1))],
        "n": n,
    }


def cubes_now(min_score=0.08):
    found = segment_text("front", "cube")
    best = {}
    if not found.ok:
        return best
    for cand in found.segmentations[:8]:
        score = float(cand.score)
        if score < min_score:
            continue
        item = cloud_item(cand)
        if item is None or item["color"] == "unknown":
            continue
        if item["xext"] > 0.08 or item["yext"] > 0.08:
            continue
        item["score"] = round(score, 3)
        prev = best.get(item["color"])
        if prev is None or prev["score"] < item["score"]:
            best[item["color"]] = item
    return best


cue = cubes_now()
log("cue", cue)
cue_color = None
best_score = -1.0
for color in cue:
    if cue[color]["score"] > best_score:
        best_score = cue[color]["score"]
        cue_color = color


def hold(grip=1.0):
    st = get_robot_state()
    return step(RobotAction(arms={"primary": ArmCommand(
        "joint_position", list(st.joint_positions["primary"]), gripper_position=grip,
        embodiment=EMB)}))


# If the cue was missed at reset, keep looking while the single cube is still shown.
scene = None
ticks = 0
for ticks in range(1, 18):
    hold()
    seen = cubes_now()
    log("wait", ticks, sorted((c, seen[c]["score"]) for c in seen))
    if len(seen) >= 3 or (len(seen) >= 2 and cue_color in seen):
        scene = seen
        break
    if cue_color is None and len(seen) == 1:
        cue_color = list(seen.keys())[0]

target = None
if scene is not None and cue_color in scene:
    target = scene[cue_color]
log("cue_color", cue_color, "target", target)

ee_quat = list(state0.end_effector_poses["primary"].quaternion_wxyz)
trace = []
if target is not None:
    final_z = target["ztop"] - 0.032
    hover_z = target["ztop"] + 0.03
    for k in range(20):
        st = get_robot_state()
        p = st.end_effector_poses["primary"].position
        dxy = math.sqrt((p[0] - target["x"]) ** 2 + (p[1] - target["y"]) ** 2)
        blend = min(1.0, max(0.0, (dxy - 0.01) / 0.03))
        gz = final_z + (hover_z - final_z) * blend
        goal = Pose([target["x"], target["y"], gz], ee_quat, BASE)
        ik = solve_ik(goal, seed_joints=list(st.joint_positions["primary"]))
        if not ik.ok:
            log("ik fail", k, ik.error)
            break
        try:
            qsol = list(ik.joint_positions)
        except Exception:
            try:
                qsol = list(ik.solution)
            except Exception:
                qsol = list(ik.joints)
        res = step(RobotAction(arms={"primary": ArmCommand(
            "joint_position", qsol, gripper_position=1.0,
            embodiment=EMB)}))
        trace.append([round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3), round(dxy, 3), round(gz, 3)])
        term = False
        try:
            term = bool(res.terminated) or bool(res.truncated)
        except Exception as exc:
            log("term attr", exc)
        if term:
            log("terminal at", k)
            break

st = get_robot_state()
pf = st.end_effector_poses["primary"].position
result = {
    "cue_color": cue_color,
    "target": target,
    "wait_ticks": ticks,
    "reach_trace": trace,
    "final_ee": [round(float(v), 3) for v in pf],
    "log": LOG,
}

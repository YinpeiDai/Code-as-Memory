# T16_PourMilkMugTwice -- v00_initial
# Pick the milk carton top-down, pour it over the mug twice (tilt / hold / upright / tilt / hold).
# All object positions come from runtime perception; only generic relative offsets
# (grasp depth below carton top, pour hover offset relative to mug rim, tilt angle, hold
# durations) were tuned from the demonstrations.
import math

report = {"version": "v00_initial", "log": []}


def log(msg):
    print(msg)
    report["log"].append(str(msg))


# ---------------------------------------------------------------- helpers
def quantile(values, fraction):
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return None
    idx = int((len(ordered) - 1) * fraction)
    return ordered[idx]


def qmul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def qaxis(axis, angle_rad):
    n = math.sqrt(sum(c * c for c in axis))
    s = math.sin(angle_rad / 2.0)
    return (math.cos(angle_rad / 2.0), axis[0] / n * s, axis[1] / n * s, axis[2] / n * s)


def qnorm(q):
    n = math.sqrt(sum(c * c for c in q))
    return tuple(c / n for c in q)


def cloud_stats(points):
    pts = [(float(p[0]), float(p[1]), float(p[2])) for p in points]
    if len(pts) < 15:
        return None
    zs = [p[2] for p in pts]
    top = quantile(zs, 0.97)
    low = quantile(zs, 0.03)
    band = [p for p in pts if p[2] >= top - 0.012]
    if len(band) < 3:
        band = sorted(pts, key=lambda p: -p[2])[: max(3, len(pts) // 10)]
    bx = [p[0] for p in band]
    by = [p[1] for p in band]
    return {
        "n": len(pts),
        "top": top,
        "low": low,
        "band_n": len(band),
        "band_med": (quantile(bx, 0.5), quantile(by, 0.5)),
        "band_mid": ((min(bx) + max(bx)) / 2.0, (min(by) + max(by)) / 2.0),
        "band_ext": (max(bx) - min(bx), max(by) - min(by)),
        "med": (quantile([p[0] for p in pts], 0.5), quantile([p[1] for p in pts], 0.5), quantile(zs, 0.5)),
        "ext": (
            quantile([p[0] for p in pts], 0.95) - quantile([p[0] for p in pts], 0.05),
            quantile([p[1] for p in pts], 0.95) - quantile([p[1] for p in pts], 0.05),
        ),
    }


def candidates(camera, prompts, base_frame, max_per_prompt=4):
    """Return list of (prompt, rank, score, stats) for every plausible segmentation."""
    out = []
    for prompt in prompts:
        try:
            seg = segment_text(camera, prompt)
        except Exception as exc:
            log("segment_text error %s %s: %s" % (camera, prompt, exc))
            continue
        if not seg.ok:
            continue
        cands = list(seg.segmentations)[:max_per_prompt]
        for rank, cand in enumerate(cands):
            score = 0.0
            try:
                score = float(cand.score)
            except Exception:
                try:
                    score = float(seg.scores[rank])
                except Exception:
                    score = 0.0
            try:
                pc = mask_to_point_cloud(cand, camera, target_frame=base_frame)
                st = cloud_stats(pc.points)
            except Exception as exc:
                log("mask_to_point_cloud error: %s" % exc)
                st = None
            if st is not None:
                out.append((prompt, rank, score, st))
    return out


def plausible_object(st, min_h=0.04, max_h=0.30, max_ext=0.18):
    h = st["top"] - st["low"]
    return (min_h <= h <= max_h) and st["ext"][0] <= max_ext and st["ext"][1] <= max_ext


def dist2(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


def pick_best(cands, avoid=None, avoid_r=0.05):
    best = None
    for prompt, rank, score, st in cands:
        if not plausible_object(st):
            continue
        if avoid is not None and dist2(st["band_mid"], avoid) < avoid_r:
            continue
        key = score - 0.05 * rank
        if best is None or key > best[0]:
            best = (key, prompt, rank, score, st)
    return best


def move(pos, quat, frame, tol=0.015, steps=300, label="", retries=1):
    target = Pose(tuple(float(c) for c in pos), tuple(float(c) for c in quat), frame)
    res = None
    for attempt in range(retries + 1):
        try:
            res = move_to_pose(target, tolerance=tol, max_steps=steps)
        except Exception as exc:
            log("move %s exception: %s" % (label, exc))
            res = None
            continue
        ok = bool(res.ok)
        try:
            n = int(res.steps_executed)
        except Exception:
            n = -1
        try:
            status = str(res.status)
        except Exception:
            status = "?"
        log("move %s ok=%s status=%s steps=%s" % (label, ok, status, n))
        if ok:
            return res
        if is_terminal(res):
            return res
    return res


def is_terminal(res):
    if res is None:
        return False
    for name in ("terminated", "truncated", "done"):
        try:
            if name == "terminated" and bool(res.terminated):
                return True
            if name == "truncated" and bool(res.truncated):
                return True
            if name == "done" and bool(res.done):
                return True
        except Exception:
            pass
    return False


def hold(n_steps, label=""):
    """Advance time with the arm held where it is (gripper command stays latched)."""
    state = get_robot_state()
    joints = [float(j) for j in state.joint_positions["primary"]]
    executed = 0
    res = None
    try:
        res = move_to_joints(joints, tolerance=1e-6, max_steps=int(n_steps))
        try:
            executed = int(res.steps_executed)
        except Exception:
            executed = 0
    except Exception as exc:
        log("hold move_to_joints exception: %s" % exc)
    if executed < n_steps // 2 and not is_terminal(res):
        # fallback: explicit one-tick holds
        remaining = n_steps - executed
        emb = None
        try:
            emb = state.embodiment
        except Exception:
            emb = None
        for tick in range(remaining):
            try:
                try:
                    action = RobotAction(arms={"primary": ArmCommand("joint_position", joints, gripper_position=0.0)})
                    sres = step(action)
                except TypeError:
                    action = RobotAction(arms={"primary": ArmCommand("joint_position", joints, gripper_position=0.0, embodiment=emb)})
                    sres = step(action)
                executed += 1
                if is_terminal(sres):
                    res = sres
                    break
                try:
                    if not bool(sres.ok):
                        log("hold step not ok: %s" % str(sres.error)[:200])
                        break
                except Exception:
                    pass
            except Exception as exc:
                log("hold step exception: %s" % exc)
                break
    log("hold %s requested=%d executed=%d terminal=%s" % (label, n_steps, executed, is_terminal(res)))
    return res


# ---------------------------------------------------------------- setup
ctx = get_task_context()
report["task"] = ctx.language
log("task: %s" % ctx.language)
try:
    meta = cam_robomemarena.get_controller_metadata()
    log("controller meta keys: %s" % str(list(meta.keys()))[:400])
except Exception as exc:
    log("controller meta error: %s" % exc)

state0 = get_robot_state()
base_frame = state0.base_frame
q_cur = tuple(float(c) for c in state0.end_effector_poses["primary"].quaternion_wxyz)
p_cur = tuple(float(c) for c in state0.end_effector_poses["primary"].position)
log("base_frame=%s eef pos=%s quat=%s" % (base_frame, p_cur, q_cur))

# Canonical top-down orientation (gripper z pointing down, fingers closing along y).
Q_DOWN = (0.0, 1.0, 0.0, 0.0)
align = abs(sum(a * b for a, b in zip(q_cur, Q_DOWN)))
if align < 0.9:
    log("initial eef not near canonical down (align=%.3f); using measured orientation" % align)
    Q_DOWN = q_cur
report["down_align"] = align

wrist_cam = None
try:
    obs = get_observation()
    cam_names = list(obs.cameras.keys())
except Exception:
    cam_names = []
log("cameras: %s" % cam_names)
for name in cam_names:
    if name != "agentview" and ("wrist" in name or "hand" in name):
        wrist_cam = name
if wrist_cam is None:
    wrist_cam = "wrist"

# ---------------------------------------------------------------- perception (clean view)
MILK_PROMPTS = ("milk carton", "milk", "red milk box")
MUG_PROMPTS = ("mug", "red mug", "coffee mug", "cup")

milk_c = candidates("agentview", MILK_PROMPTS[:2], base_frame)
milk_best = pick_best(milk_c)
mug_c = candidates("agentview", MUG_PROMPTS[:2], base_frame)
mug_best = pick_best(mug_c, avoid=milk_best[4]["band_mid"] if milk_best else None)
if milk_best is None:
    milk_best = pick_best(candidates("agentview", MILK_PROMPTS[2:], base_frame),
                          avoid=mug_best[4]["band_mid"] if mug_best else None)
if mug_best is None:
    mug_best = pick_best(candidates("agentview", MUG_PROMPTS[2:], base_frame),
                         avoid=milk_best[4]["band_mid"] if milk_best else None)
if milk_best is None or mug_best is None:
    raise ValueError("perception failed: milk=%s mug=%s" % (milk_best is not None, mug_best is not None))

milk = milk_best[4]
mug = mug_best[4]
log("milk via '%s' rank %d score %.3f: top=%.3f low=%.3f band_med=%s band_mid=%s n=%d" % (
    milk_best[1], milk_best[2], milk_best[3], milk["top"], milk["low"], milk["band_med"], milk["band_mid"], milk["n"]))
log("mug via '%s' rank %d score %.3f: top=%.3f low=%.3f band_mid=%s band_ext=%s n=%d" % (
    mug_best[1], mug_best[2], mug_best[3], mug["top"], mug["low"], mug["band_mid"], mug["band_ext"], mug["n"]))
if dist2(milk["band_mid"], mug["band_mid"]) < 0.05:
    raise ValueError("milk and mug resolved to the same object")

# Relative offsets (generic, tuned from demonstrations)
GRASP_BELOW_TOP = 0.040      # grasp point below carton top
PREGRASP_ABOVE = 0.10        # pre-grasp height above carton top
POUR_DX = 0.0475             # tcp offset from mug rim centre (toward camera / away from robot)
POUR_DY = -0.005
POUR_ABOVE_MUG = 0.255       # tcp height above mug top while pouring
TILT_DEG = 65.0              # demo tilts ~60.5 deg from vertical; add a small margin
HOLD_FIRST = 60
HOLD_SECOND = 120

milk_xy = milk["band_med"]
milk_top = milk["top"]
mug_xy = mug["band_mid"]
mug_top = mug["top"]
report["milk_xy_agentview"] = milk_xy
report["mug_xy"] = mug_xy

# ---------------------------------------------------------------- approach + refine with wrist camera
open_gripper()
pre = (milk_xy[0], milk_xy[1], milk_top + PREGRASP_ABOVE)
move(pre, Q_DOWN, base_frame, tol=0.015, steps=300, label="pregrasp")

refined = None
try:
    wc = candidates(wrist_cam, MILK_PROMPTS[:2], base_frame, max_per_prompt=3)
    wb = None
    for prompt, rank, score, st in wc:
        if dist2(st["band_mid"], milk_xy) > 0.035:
            continue
        if abs(st["top"] - milk_top) > 0.03:
            continue
        key = score - 0.05 * rank
        if wb is None or key > wb[0]:
            wb = (key, st)
    if wb is not None:
        refined = wb[1]
        log("wrist refine: band_mid=%s band_med=%s top=%.3f band_n=%d" % (
            refined["band_mid"], refined["band_med"], refined["top"], refined["band_n"]))
except Exception as exc:
    log("wrist refine error: %s" % exc)

if refined is not None:
    gx = 0.5 * (refined["band_mid"][0] + refined["band_med"][0])
    gy = 0.5 * (refined["band_mid"][1] + refined["band_med"][1])
    gtop = 0.5 * (refined["top"] + milk_top)
else:
    gx, gy = milk_xy
    gtop = milk_top
grasp_z = max(gtop - GRASP_BELOW_TOP, milk["low"] + 0.02)
report["grasp"] = (gx, gy, grasp_z)

move((gx, gy, gtop + PREGRASP_ABOVE), Q_DOWN, base_frame, tol=0.01, steps=200, label="pregrasp_refined")
move((gx, gy, gtop + 0.03), Q_DOWN, base_frame, tol=0.01, steps=200, label="descend_mid")
move((gx, gy, grasp_z), Q_DOWN, base_frame, tol=0.008, steps=200, label="grasp")
try:
    cg = close_gripper()
    log("close_gripper ok=%s" % cg.ok)
except Exception as exc:
    log("close_gripper exception: %s" % exc)

pour_z = mug_top + POUR_ABOVE_MUG
move((gx, gy, grasp_z + 0.12), Q_DOWN, base_frame, tol=0.02, steps=250, label="lift1")
move((gx, gy, pour_z), Q_DOWN, base_frame, tol=0.02, steps=250, label="lift2")

# Grasp check: is the carton still on the table?
grasp_ok = None
try:
    chk = candidates("agentview", MILK_PROMPTS[:1], base_frame, max_per_prompt=3)
    on_table = False
    lifted = False
    for prompt, rank, score, st in chk:
        if dist2(st["band_mid"], (gx, gy)) < 0.06:
            if abs(st["top"] - gtop) < 0.02 and st["low"] < milk["low"] + 0.03:
                on_table = True
            if st["top"] > gtop + 0.10:
                lifted = True
    grasp_ok = lifted or not on_table
    log("grasp check: lifted=%s on_table=%s" % (lifted, on_table))
except Exception as exc:
    log("grasp check error: %s" % exc)

if grasp_ok is False:
    log("regrasp attempt")
    open_gripper()
    move((gx, gy, gtop + PREGRASP_ABOVE), Q_DOWN, base_frame, tol=0.015, steps=250, label="re_pregrasp")
    rc = pick_best(candidates("agentview", MILK_PROMPTS[:2], base_frame), avoid=mug_xy)
    if rc is not None:
        gx, gy = rc[4]["band_med"]
        gtop = rc[4]["top"]
        grasp_z = max(gtop - GRASP_BELOW_TOP, rc[4]["low"] + 0.02)
    move((gx, gy, gtop + PREGRASP_ABOVE), Q_DOWN, base_frame, tol=0.01, steps=200, label="re_pregrasp2")
    move((gx, gy, grasp_z), Q_DOWN, base_frame, tol=0.008, steps=200, label="re_grasp")
    close_gripper()
    move((gx, gy, grasp_z + 0.12), Q_DOWN, base_frame, tol=0.02, steps=250, label="re_lift1")
    move((gx, gy, pour_z), Q_DOWN, base_frame, tol=0.02, steps=250, label="re_lift2")

# ---------------------------------------------------------------- transport to the pour pose
pour_pos = (mug_xy[0] + POUR_DX, mug_xy[1] + POUR_DY, pour_z)
report["pour_pos"] = pour_pos
mid = (0.5 * (gx + pour_pos[0]), 0.5 * (gy + pour_pos[1]), pour_z)
move(mid, Q_DOWN, base_frame, tol=0.02, steps=250, label="transit_mid")
move(pour_pos, Q_DOWN, base_frame, tol=0.012, steps=250, label="above_mug")

# Tilt: rotate about the base -y axis (gripper approach axis swings away from the robot).
TILT_AXIS = (0.0, -1.0, 0.0)


def tilt_quat(deg):
    return qnorm(qmul(qaxis(TILT_AXIS, math.radians(deg)), Q_DOWN))


def pour_once(label, hold_steps):
    res = None
    for frac in (0.35, 0.7, 1.0):
        res = move(pour_pos, tilt_quat(TILT_DEG * frac), base_frame,
                   tol=0.02 if frac < 1.0 else 0.012, steps=200, label="%s_tilt%.0f" % (label, TILT_DEG * frac),
                   retries=0 if frac < 1.0 else 1)
        if is_terminal(res):
            return res
    try:
        q_now = get_robot_state().end_effector_poses["primary"].quaternion_wxyz
        log("%s eef quat at tilt: %s" % (label, [round(float(c), 3) for c in q_now]))
    except Exception:
        pass
    return hold(hold_steps, label)


def upright(label):
    res = None
    for frac in (0.5, 0.0):
        res = move(pour_pos, tilt_quat(TILT_DEG * frac), base_frame, tol=0.02 if frac > 0 else 0.012,
                   steps=200, label="%s_untilt%.0f" % (label, TILT_DEG * frac), retries=0 if frac > 0 else 1)
        if is_terminal(res):
            return res
    return res


r1 = pour_once("pour1", HOLD_FIRST)
report["pour1_terminal"] = is_terminal(r1)
if not is_terminal(r1):
    r_up = upright("pour1")
    if not is_terminal(r_up):
        hold(15, "between")
        r2 = pour_once("pour2", HOLD_SECOND)
        report["pour2_terminal"] = is_terminal(r2)

# The demonstrations end successfully at the second pour, with the carton still tilted in
# hand, so the program stops here rather than altering the scored state.
report["done"] = True
result = report

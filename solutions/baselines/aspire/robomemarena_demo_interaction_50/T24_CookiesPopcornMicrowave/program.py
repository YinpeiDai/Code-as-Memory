# v04: v03 + less step waste (arc tol/cap, shallow capped cookie insert) + retry on missed handle/box grasp.
# Open microwave door (side-facing), cookies -> microwave, popcorn -> microwave.
import math

report = {"phase": "start", "log": []}


def say(*parts):
    report["log"].append(" ".join(str(p) for p in parts))

ctx = get_task_context()
report["language"] = ctx.language
say("LANG", ctx.language)
try:
    say("CTRL_META", cam_robomemarena.get_controller_metadata())
except Exception as exc:
    say("CTRL_META_ERR", exc)
try:
    say("TASK_META", cam_robomemarena.get_task_metadata())
except Exception as exc:
    say("TASK_META_ERR", exc)

state0 = get_robot_state()
base = state0.base_frame
say("BASE", base, "EMB", state0.embodiment)
say("EE0", state0.end_effector_poses["primary"])
say("J0", state0.joint_positions["primary"])
obs0 = get_observation()
try:
    for name in obs0.cameras:
        say("CAM", name, obs0.cameras[name])
except Exception as exc:
    say("CAM_ERR", exc)


def q(values, frac):
    s = sorted(float(v) for v in values)
    if not s:
        return None
    return s[int((len(s) - 1) * frac)]


def stats(pts):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    zs = [p[2] for p in pts]
    return {
        "n": len(pts),
        "lo": (q(xs, 0.05), q(ys, 0.05), q(zs, 0.05)),
        "med": (q(xs, 0.5), q(ys, 0.5), q(zs, 0.5)),
        "hi": (q(xs, 0.95), q(ys, 0.95), q(zs, 0.95)),
    }


def mat_to_quat(m):
    tr = m[0][0] + m[1][1] + m[2][2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        w = 0.25 * s
        x = (m[2][1] - m[1][2]) / s
        y = (m[0][2] - m[2][0]) / s
        z = (m[1][0] - m[0][1]) / s
    elif m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        s = math.sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2
        w = (m[2][1] - m[1][2]) / s
        x = 0.25 * s
        y = (m[0][1] + m[1][0]) / s
        z = (m[0][2] + m[2][0]) / s
    elif m[1][1] > m[2][2]:
        s = math.sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2
        w = (m[0][2] - m[2][0]) / s
        x = (m[0][1] + m[1][0]) / s
        y = 0.25 * s
        z = (m[1][2] + m[2][1]) / s
    else:
        s = math.sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2
        w = (m[1][0] - m[0][1]) / s
        x = (m[0][2] + m[2][0]) / s
        y = (m[1][2] + m[2][1]) / s
        z = 0.25 * s
    n = math.sqrt(w * w + x * x + y * y + z * z)
    return (w / n, x / n, y / n, z / n)


def cols_to_quat(cx, cy, cz):
    m = [[cx[0], cy[0], cz[0]], [cx[1], cy[1], cz[1]], [cx[2], cy[2], cz[2]]]
    return mat_to_quat(m)


def seg_candidates(camera, prompt, max_c=5):
    out = []
    try:
        found = segment_text(camera, prompt)
    except Exception as exc:
        say("SEG_EXC", camera, prompt, exc)
        return out
    if not found.ok:
        say("SEG_FAIL", camera, prompt, found.error)
        return out
    for cand in found.segmentations[:max_c]:
        try:
            pc = mask_to_point_cloud(cand, camera, target_frame=base)
            pts = [(float(p[0]), float(p[1]), float(p[2])) for p in pc.points]
        except Exception as exc:
            say("PC_ERR", exc)
            pts = []
        st = stats(pts) if pts else None
        say("SEG", camera, prompt, "score", cand.score, "box", cand.box_xyxy, "stats", st)
        out.append((float(cand.score), pts, st, cand))
    return out


def best_cloud(camera, prompts, accept=None, min_pts=15):
    for prompt in prompts:
        cands = seg_candidates(camera, prompt)
        cands = [c for c in cands if len(c[1]) >= min_pts and (accept is None or accept(c[2]))]
        if cands:
            cands.sort(key=lambda c: -c[0])
            return cands[0][1], cands[0][2], prompt
    return None, None, None


JTOL = 0.08
TOP_DOWN = (0.0, 1.0, 0.0, 0.0)  # gripper z down, fingers along y
INTERP = MotionStrategy()
PLANNED = MotionStrategy(trajectory_planner="curobo")


def quat_angle(a, b):
    d = abs(a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3])
    d = min(1.0, d)
    return 2.0 * math.acos(d)


STEP_COUNT = [0]


def goto(pos, quat, tol=0.006, steps=150, strategy=None, label="", ang_tol=0.06, chunk=12):
    pos = tuple(float(v) for v in pos)
    target = Pose(pos, quat, base)
    st = get_robot_state()
    ik = solve_ik(target, seed_joints=st.joint_positions["primary"])
    if not ik.ok:
        say("IK_FAIL", label, pos, ik.error)
        res = move_to_pose(target, tolerance=0.05, max_steps=steps)
        say("FALLBACK_MOVE", label, res.ok)
        return res.ok
    used = 0
    ok = False
    perr = None
    aerr = None
    while used < steps:
        res = move_to_joints(ik.joint_positions, tolerance=0.03, max_steps=chunk)
        try:
            n = int(res.steps_executed)
        except Exception:
            n = chunk
        used += max(n, 1)
        ee = get_robot_state().end_effector_poses["primary"]
        p = ee.position
        perr = math.sqrt(sum((float(p[i]) - pos[i]) ** 2 for i in range(3)))
        aerr = quat_angle([float(v) for v in ee.quaternion_wxyz], quat)
        if perr < tol and aerr < ang_tol:
            ok = True
            break
        if res.ok and n == 0:
            break
    STEP_COUNT[0] += used
    say("MOVE", label, "ok", ok, "used", used, "total", STEP_COUNT[0], "target", [round(v, 3) for v in pos],
        "perr", round(perr, 4), "aerr", round(aerr, 3))
    return ok


def hold(ticks, grip):
    st = get_robot_state()
    try:
        for tick in range(ticks):
            step(RobotAction(arms={"primary": ArmCommand("joint_position", st.joint_positions["primary"],
                                                         gripper_position=grip)}))
    except Exception as exc:
        say("HOLD_ERR", exc)


def main():
    # ---------------- Perception (agentview, arm at home) ----------------
    report["phase"] = "perceive"
    mw_pts, mw_st, mw_prompt = best_cloud("agentview", ["microwave", "black microwave oven"], min_pts=200)
    say("MICROWAVE", mw_prompt, mw_st)
    if mw_pts is None:
        raise ValueError("microwave not found")
    handle_pts, handle_st, handle_prompt = best_cloud(
        "agentview", ["microwave door handle", "handle", "door handle"], min_pts=5)
    say("HANDLE", handle_prompt, handle_st)
    table_pts, table_st, table_prompt = best_cloud("agentview", ["table", "wooden table"], min_pts=200)
    say("TABLE", table_st)
    ck_pts, ck_st, ckp = best_cloud("agentview", ["cookies box", "cookies", "red box"], min_pts=5)
    pc_pts, pc_st, pcp = best_cloud("agentview", ["popcorn box", "popcorn", "blue box"], min_pts=5)
    say("COOKIES_AV", ckp, ck_st)
    say("POPCORN_AV", pcp, pc_st)

    table_z = table_st["med"][2]
    mw_lo = mw_st["lo"]
    mw_hi = mw_st["hi"]
    mw_cx = 0.5 * (mw_lo[0] + mw_hi[0])
    # Opening normal: from microwave toward the boxes, snapped to +/- y.
    ref_y = ck_st["med"][1] if ck_st else table_st["med"][1]
    open_sign = -1.0 if ref_y < mw_st["med"][1] else 1.0
    front_y = mw_lo[1] if open_sign < 0 else mw_hi[1]
    say("GEOM table_z", table_z, "mw_cx", mw_cx, "front_y", front_y, "open_sign", open_sign)

    # Insertion orientation: approach along -open_sign*y, fingers horizontal (along x).
    app = (0.0, -open_sign, 0.0)
    gx = (0.0, 0.0, -1.0)
    gy = (app[1] * gx[2] - app[2] * gx[1], app[2] * gx[0] - app[0] * gx[2], app[0] * gx[1] - app[1] * gx[0])
    SIDE = cols_to_quat(gx, gy, app)
    say("SIDE_QUAT", SIDE)

    # ---------------- Door ----------------
    report["phase"] = "door"
    if handle_st is not None:
        hx, hy, hz = handle_st["med"]
    else:
        hx = mw_lo[0] + 0.6 * (mw_hi[0] - mw_lo[0])
        hy = front_y
        hz = mw_lo[2] + 0.6 * (mw_hi[2] - mw_lo[2])
    grasp_y = hy - open_sign * 0.012
    # Hinge on the microwave edge farther from the handle.
    if abs(hx - mw_lo[0]) > abs(hx - mw_hi[0]):
        hinge_x = mw_lo[0]
    else:
        hinge_x = mw_hi[0]
    hinge_y = front_y - open_sign * 0.0
    say("DOOR handle", (hx, hy, hz), "hinge", (hinge_x, hinge_y))

    def gripper_now():
        return float(get_robot_state().gripper_positions["primary"])

    handle_ok = False
    for attempt in range(2):
        gy_try = grasp_y - open_sign * 0.01 * attempt
        open_gripper()
        goto((hx, gy_try + open_sign * 0.15, hz), SIDE, tol=0.02, steps=300, label="pre_handle")
        goto((hx, gy_try + open_sign * 0.06, hz), SIDE, tol=0.015, steps=200, label="near_handle")
        goto((hx, gy_try, hz), SIDE, tol=0.01, steps=150, label="at_handle")
        close_gripper()
        g = gripper_now()
        say("CLOSE_HANDLE", attempt, g)
        if g > 0.08:
            handle_ok = True
            grasp_y = gy_try
            break
    report["handle_ok"] = handle_ok

    ux = 1.0 if hx > hinge_x else -1.0
    r = abs(hx - hinge_x) * 0.95
    oy = grasp_y - hinge_y
    for k in range(1, 13):
        th = math.radians(10.0 * k)
        px = hinge_x + ux * r * math.cos(th)
        py = hinge_y + oy + open_sign * r * math.sin(th)
        goto((px, py, hz), SIDE, tol=0.03, steps=40, label="arc%d" % k)
    open_gripper()
    ee = get_robot_state().end_effector_poses["primary"].position
    goto((ee[0], ee[1] + open_sign * 0.06, ee[2] + 0.05), SIDE, tol=0.02, steps=100, label="door_retreat")

    # ---------------- Pick-and-insert helper ----------------
    def refine_box(prompts, guess):
        goto((guess[0], guess[1], table_z + 0.25), TOP_DOWN, tol=0.02, steps=300, label="observe")
        pts, st, prm = best_cloud("wrist", prompts, min_pts=20,
                                  accept=lambda s: abs(s["med"][0] - guess[0]) < 0.12 and abs(s["med"][1] - guess[1]) < 0.12)
        say("WRIST_BOX", prm, st)
        return st


    def pick_and_insert(name, prompts, av_st, insert_x, insert_depth, insert_steps):
        guess = av_st["med"] if av_st else None
        if guess is None:
            raise ValueError("no guess for " + name)
        st = refine_box(prompts, guess) or av_st
        bx, by = st["med"][0], st["med"][1]
        top = st["hi"][2]
        gz = max(top - 0.008, table_z + 0.007)
        say("PICK", name, (bx, by, top, gz))
        for attempt in range(2):
            open_gripper()
            goto((bx, by, gz + 0.12), TOP_DOWN, tol=0.015, steps=200, label=name + "_pre")
            goto((bx, by, gz), TOP_DOWN, tol=0.008, steps=150, label=name + "_grasp")
            close_gripper()
            g = gripper_now()
            say("CLOSE", name, attempt, g)
            goto((bx, by, table_z + 0.13), TOP_DOWN, tol=0.02, steps=150, label=name + "_lift")
            g = gripper_now()
            say("HELD", name, attempt, g)
            if g > 0.08:
                break
            st2 = refine_box(prompts, (bx, by, gz))
            if st2 is not None:
                bx, by = st2["med"][0], st2["med"][1]
        report[name + "_grip"] = g
        ins_z = mw_lo[2] + 0.6 * (mw_hi[2] - mw_lo[2])
        stage_y = front_y + open_sign * 0.28
        goto((insert_x, stage_y, ins_z), TOP_DOWN, tol=0.02, steps=250, label=name + "_stage")
        goto((insert_x, stage_y, ins_z), SIDE, tol=0.02, steps=250, label=name + "_rotate")
        goto((insert_x, front_y + open_sign * 0.10, ins_z), SIDE, tol=0.015, steps=200, label=name + "_enter")
        goto((insert_x, front_y - open_sign * insert_depth, ins_z), SIDE, tol=0.01, steps=insert_steps, label=name + "_insert")
        open_gripper()
        hold(10, 1.0)
        goto((insert_x, stage_y, ins_z), SIDE, tol=0.02, steps=200, label=name + "_back")


    report["phase"] = "cookies"
    pick_and_insert("cookies", ["cookies box", "cookies"], ck_st, mw_cx + 0.01, 0.04, 80)
    report["phase"] = "popcorn"
    pick_and_insert("popcorn", ["popcorn box", "popcorn"], pc_st, mw_cx - 0.04, 0.03, 150)
    report["phase"] = "done"


try:
    main()
except Exception as exc:
    say("EXC", exc)
    report["error"] = str(exc)
result = report

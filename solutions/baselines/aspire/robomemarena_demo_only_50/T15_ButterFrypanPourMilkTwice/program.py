import math

# T15 ButterFrypanPourMilkTwice
# Plan (from the demonstrations): top-down grasp of the flat butter, drop it into the
# frypan, grasp the upright milk carton low with the gripper pitched about its finger
# axis, carry it over the pan and pour twice by rotating the gripper to vertical and back.
# Every object position comes from runtime segmentation + depth projection; only generic
# relative offsets / angles / heights are constants.

CFG = {
    # butter
    "butter_grasp_below_top": 0.009,
    "min_above_table": 0.003,
    "butter_pre_above_table": 0.15,
    "butter_lift_above_table": 0.25,
    "butter_release_above_table": 0.10,
    # milk
    "milk_grasp_dx": -0.011,
    "milk_grasp_dy": -0.001,
    "milk_grasp_above_table": 0.014,
    "milk_grasp_below_top": 0.118,
    "milk_descend_dx": 0.02,
    "milk_tilt_deg": -49.5,
    "milk_pre_above_table": 0.30,
    "milk_lift_above_table": 0.30,
    # pour
    "pour_dx": 0.005,
    "pour_dy": -0.01,
    "pour_above_table": 0.28,
    "pour_tilt_deg": 6.0,
    "pour_hold_ticks": 60,
    "upright_hold_ticks": 20,
    "final_hold_ticks": 90,
}

report = {"stage": "start", "log": []}
state = {"terminal": False, "emb": None, "hold_mode": None, "used": 0}
EPISODE_TICKS = 2500


def log(msg):
    text = str(msg)
    print(text)
    if len(report["log"]) < 400:
        report["log"].append(text)


def quantile(values, fraction):
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 0:
        return 0.0
    idx = int((len(ordered) - 1) * fraction)
    return ordered[idx]


def rnd(v):
    return [round(float(x), 4) for x in v]


# ---------------------------------------------------------------- rotations
def mat_mul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def quat_to_mat(q):
    w, x, y, z = (float(v) for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]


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
    if w < 0:
        w, x, y, z = -w, -x, -y, -z
    return (w, x, y, z)


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]


FLIP = [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]


def transpose(m):
    return [[m[j][i] for j in range(3)] for i in range(3)]


def det3(m):
    return (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))


def nearest_signed_perm(m):
    out = [[0.0, 0.0, 0.0] for i in range(3)]
    used = set()
    for i in range(3):
        best_j = None
        for j in range(3):
            if j in used:
                continue
            if best_j is None or abs(m[i][j]) > abs(m[i][best_j]):
                best_j = j
        used.add(best_j)
        out[i][best_j] = 1.0 if m[i][best_j] >= 0 else -1.0
    return out


# CONV maps the canonical fingertip-down frame (x forward, y across the fingers,
# z out of the fingertips) onto the convention the public Pose uses; it is measured
# from the home orientation at runtime (identity when the conventions agree).
CONV = {"C": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]}


def gripper_quat(yaw, tilt_deg=0.0):
    """Fingertip-down orientation with yaw about base z, then pitch about the gripper's
    own finger (y) axis by tilt_deg."""
    m = mat_mul(mat_mul(rot_z(yaw), FLIP), rot_y(math.radians(tilt_deg)))
    m = mat_mul(m, CONV["C"])
    return mat_to_quat(m)


# ---------------------------------------------------------------- execution helpers
def check_terminal(res):
    flag = False
    for name in ("terminated", "truncated", "done"):
        try:
            if name == "terminated":
                v = res.terminated
            elif name == "truncated":
                v = res.truncated
            else:
                v = res.done
            if v:
                flag = True
        except Exception:
            pass
    if flag:
        state["terminal"] = True
        log("episode reported terminal")
    return flag


def count_steps(res):
    try:
        n = int(res.steps_executed)
        state["used"] += max(0, n)
        return n
    except Exception:
        return None


def describe(res):
    out = {}
    try:
        out["ok"] = bool(res.ok)
    except Exception:
        pass
    try:
        out["status"] = str(res.status)
    except Exception:
        pass
    try:
        out["steps"] = int(res.steps_executed)
    except Exception:
        pass
    try:
        out["err"] = str(res.error)[:160]
    except Exception:
        pass
    return out


def move(pos, quat, label, tol=0.015, max_steps=200):
    if state["terminal"]:
        return None
    base = state["base"]
    target = (float(pos[0]), float(pos[1]), float(pos[2]))
    pose = Pose(target, quat, base)
    res = None
    try:
        res = move_to_pose(pose, tolerance=tol, max_steps=max_steps)
        count_steps(res)
        d = describe(res)
        log("move " + label + " -> " + str(rnd(target)) + " " + str(d) + " used=" + str(state["used"]))
        check_terminal(res)
        if (not d.get("ok", False)) and d.get("steps", 1) == 0 and not state["terminal"]:
            # nothing moved (IK / plan refusal): try once with planned transit
            res2 = move_to_pose(pose, tolerance=tol, max_steps=max_steps,
                                strategy=MotionStrategy(trajectory_planner="curobo"))
            count_steps(res2)
            log("  retry curobo " + label + " " + str(describe(res2)))
            check_terminal(res2)
            res = res2
        elif (not d.get("ok", False)) and not state["terminal"]:
            err = position_error(target)
            if err is not None and err > max(2.0 * tol, 0.02):
                res3 = move_to_pose(pose, tolerance=tol, max_steps=max_steps)
                count_steps(res3)
                log("  reissue " + label + " (err " + str(round(err, 4)) + ") " + str(describe(res3)))
                check_terminal(res3)
                res = res3
    except Exception as exc:
        log("move " + label + " exception " + str(exc)[:200])
    return res


def position_error(target):
    try:
        cur = [float(v) for v in ee_pose().position]
        return math.sqrt(sum((target[i] - cur[i]) ** 2 for i in range(3)))
    except Exception:
        return None


def move_precise(pos, quat, label, tol=0.005, max_steps=200, floor_z=None, attempts=3):
    """Re-issue a move until the measured end-effector position is within tol, aiming
    past the residual by half of it (never below floor_z)."""
    target = [float(pos[0]), float(pos[1]), float(pos[2])]
    cmd = list(target)
    res = None
    for k in range(attempts):
        if state["terminal"]:
            break
        res = move(cmd, quat, label + ("" if k == 0 else "-r" + str(k)), tol=tol, max_steps=max_steps)
        try:
            cur = [float(v) for v in ee_pose().position]
        except Exception:
            break
        err = [target[i] - cur[i] for i in range(3)]
        dist = math.sqrt(sum(e * e for e in err))
        log("  " + label + " measured " + str(rnd(cur)) + " err " + str(round(dist, 4)))
        if dist <= tol * 1.5:
            break
        cmd = [target[i] + max(-0.01, min(0.01, 0.5 * err[i])) for i in range(3)]
        if floor_z is not None and cmd[2] < floor_z:
            cmd[2] = floor_z
    return res


def ee_pose():
    st = get_robot_state()
    return st.end_effector_poses["primary"]


def make_action(joints, grip):
    emb = state["emb"]
    variants = []
    if state["hold_mode"] is not None:
        variants = [state["hold_mode"]]
    else:
        variants = [0, 1, 2, 3]
    for mode in variants:
        try:
            if mode == 0:
                act = RobotAction({"primary": ArmCommand("joint_position", joints, gripper_position=grip)})
            elif mode == 1:
                act = RobotAction(arms={"primary": ArmCommand("joint_position", joints, gripper_position=grip)})
            elif mode == 2:
                act = RobotAction({"primary": ArmCommand("joint_position", joints, gripper_position=grip, embodiment=emb)})
            else:
                act = RobotAction({"primary": ArmCommand("joint_position", joints, gripper_position=grip)}, embodiment=emb)
            return act, mode
        except Exception as exc:
            log("action variant " + str(mode) + " failed: " + str(exc)[:120])
    return None, None


def grip_cmd(kind, label):
    if state["terminal"]:
        return None
    try:
        r = close_gripper() if kind == "close" else open_gripper()
        count_steps(r)
        check_terminal(r)
        log(kind + " " + label + " " + str(describe(r)) + " used=" + str(state["used"]))
        return r
    except Exception as exc:
        log(kind + " " + label + " exception " + str(exc)[:160])
        return None


def hold(ticks, grip, label):
    """Advance time while holding the current joints and gripper command."""
    if state["terminal"] or ticks <= 0:
        return 0
    done = 0
    try:
        joints = [float(v) for v in get_robot_state().joint_positions["primary"]]
    except Exception as exc:
        log("hold: cannot read joints " + str(exc)[:120])
        joints = None
    if joints is not None:
        tries = [state["hold_mode"]] if state["hold_mode"] is not None else [0, 1, 2, 3]
        for mode in tries:
            if done > 0 or state["terminal"]:
                break
            state["hold_mode"] = mode
            act, used = make_action(joints, grip)
            if act is None:
                state["hold_mode"] = None
                continue
            failed = False
            for tick in range(ticks):
                try:
                    res = step(act)
                except Exception as exc:
                    log("hold step exception mode " + str(mode) + ": " + str(exc)[:160])
                    failed = True
                    break
                bad = False
                try:
                    if res.error is not None and str(res.error) not in ("", "None"):
                        bad = True
                        log("hold step error mode " + str(mode) + ": " + str(res.error)[:160])
                except Exception:
                    pass
                if bad:
                    failed = True
                    break
                done += 1
                state["used"] += 1
                if check_terminal(res):
                    break
            if failed and done == 0:
                state["hold_mode"] = None
                continue
    if done == 0 and not state["terminal"]:
        # fallback: dither the end effector by a few millimetres to spend ticks
        try:
            p = ee_pose()
            pos = [float(v) for v in p.position]
            quat = p.quaternion_wxyz
            spent = 0
            k = 0
            while spent < ticks and k < 12 and not state["terminal"]:
                dz = 0.004 if k % 2 == 0 else 0.0
                res = move((pos[0], pos[1], pos[2] + dz), quat, label + "-dither", tol=0.002, max_steps=40)
                try:
                    spent += max(1, int(res.steps_executed))
                except Exception:
                    spent += 10
                k += 1
            done = spent
        except Exception as exc:
            log("dither fallback failed " + str(exc)[:160])
    log("hold " + label + " ticks=" + str(done))
    return done


def gripper_width():
    try:
        st = get_robot_state()
        g = st.gripper_positions["primary"]
        try:
            return float(g)
        except Exception:
            return float(sum(abs(float(v)) for v in g))
    except Exception:
        return None


# ---------------------------------------------------------------- perception
def cloud_stats(points):
    pts = []
    for p in points:
        try:
            x, y, z = float(p[0]), float(p[1]), float(p[2])
        except Exception:
            continue
        if x == x and y == y and z == z:
            pts.append((x, y, z))
    if len(pts) < 15:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    zs = [p[2] for p in pts]
    s = {
        "n": len(pts),
        "x0": quantile(xs, 0.02), "x1": quantile(xs, 0.98),
        "y0": quantile(ys, 0.02), "y1": quantile(ys, 0.98),
        "z05": quantile(zs, 0.05), "z50": quantile(zs, 0.5),
        "z90": quantile(zs, 0.90), "z98": quantile(zs, 0.98),
        "pts": pts,
    }
    s["cx"] = 0.5 * (s["x0"] + s["x1"])
    s["cy"] = 0.5 * (s["y0"] + s["y1"])
    s["ex"] = s["x1"] - s["x0"]
    s["ey"] = s["y1"] - s["y0"]
    return s


def short(s):
    return {"n": s["n"], "c": rnd((s["cx"], s["cy"])), "ext": rnd((s["ex"], s["ey"])),
            "z": rnd((s["z05"], s["z50"], s["z98"]))}


def drop_self(points):
    """Remove points on the robot's own fingers (always visible to the wrist camera)."""
    try:
        tcp = [float(v) for v in ee_pose().position]
    except Exception:
        return points
    out = []
    for p in points:
        try:
            x, y, z = float(p[0]), float(p[1]), float(p[2])
        except Exception:
            continue
        if z > tcp[2] - 0.03 and math.hypot(x - tcp[0], y - tcp[1]) < 0.08:
            continue
        out.append((x, y, z))
    return out


def segment_candidates(cam, prompt, max_keep=4):
    out = []
    try:
        found = segment_text(cam, prompt)
    except Exception as exc:
        log("segment_text " + cam + " '" + prompt + "' exception " + str(exc)[:120])
        return out
    try:
        if not found.ok:
            log("segment_text " + cam + " '" + prompt + "' not ok")
            return out
        segs = list(found.segmentations)
    except Exception as exc:
        log("segment_text result unreadable " + str(exc)[:120])
        return out
    for rank, cand in enumerate(segs[:max_keep]):
        try:
            score = float(cand.score)
        except Exception:
            score = 0.5
        if score < 0.08:
            continue
        pc = None
        try:
            pc = mask_to_point_cloud(cand, cam, target_frame=state["base"])
        except Exception as exc:
            try:
                pc = mask_to_point_cloud(cand.mask, cam, target_frame=state["base"])
            except Exception as exc2:
                log("mask_to_point_cloud failed " + str(exc2)[:120])
                pc = None
        if pc is None:
            continue
        try:
            st = cloud_stats(drop_self(pc.points))
        except Exception as exc:
            log("cloud read failed " + str(exc)[:120])
            st = None
        if st is None:
            continue
        st["score"] = score
        st["prompt"] = prompt
        st["cam"] = cam
        st["rank"] = rank
        out.append(st)
    if len(out) == 0 and len(segs) > 0:
        try:
            loc = localize_object(prompt, camera_name=cam, target_frame=state["base"])
            if loc.ok:
                st = cloud_stats(drop_self(loc.point_cloud.points))
                if st is not None:
                    st["score"] = 0.3
                    st["prompt"] = prompt
                    st["cam"] = cam
                    st["rank"] = 0
                    out.append(st)
                    log("used localize_object fallback for '" + prompt + "'")
        except Exception as exc:
            log("localize_object fallback failed " + str(exc)[:120])
    return out


def pick_cameras():
    names = []
    try:
        obs = get_observation()
        for k in obs.cameras:
            names.append(str(k))
    except Exception as exc:
        log("observation camera list failed " + str(exc)[:120])
    if len(names) == 0:
        names = ["wrist", "agentview"]
    wrist = [n for n in names if ("wrist" in n) or ("hand" in n) or ("eye" in n)]
    other = [n for n in names if n not in wrist]
    return wrist + other


def estimate_table(cams, cands):
    vals = []
    for cam in cams[:2]:
        for prompt in ("table", "wooden table"):
            cs = segment_candidates(cam, prompt, max_keep=1)
            for c in cs:
                if c["n"] > 200:
                    vals.append(c["z50"])
            if len(vals) > 0:
                break
        if len(vals) > 0:
            break
    low = None
    if len(cands) > 0:
        lows = sorted(c["z05"] for c in cands)
        low = lows[len(lows) // 4]
    if len(vals) > 0:
        tz = sorted(vals)[len(vals) // 2]
        if low is None or abs(tz - low) < 0.03:
            return tz
        log("table seg z " + str(round(tz, 4)) + " inconsistent with object bottoms " + str(round(low, 4)))
    if low is not None:
        return low - 0.003
    return None


def pan_center(s):
    pts = s["pts"]
    x0, x1, y0, y1 = s["x0"], s["x1"], s["y0"], s["y1"]
    ex, ey = x1 - x0, y1 - y0
    if abs(ex - ey) < 0.03:
        return s["cx"], s["cy"]
    if ey > ex:
        d = ex
        lo = [p[0] for p in pts if p[1] < y0 + 0.02]
        hi = [p[0] for p in pts if p[1] > y1 - 0.02]
        slo = quantile(lo, 0.95) - quantile(lo, 0.05) if len(lo) > 3 else 0.0
        shi = quantile(hi, 0.95) - quantile(hi, 0.05) if len(hi) > 3 else 0.0
        cy = y0 + d / 2 if shi < slo else y1 - d / 2
        return s["cx"], cy
    d = ey
    lo = [p[1] for p in pts if p[0] < x0 + 0.02]
    hi = [p[1] for p in pts if p[0] > x1 - 0.02]
    slo = quantile(lo, 0.95) - quantile(lo, 0.05) if len(lo) > 3 else 0.0
    shi = quantile(hi, 0.95) - quantile(hi, 0.05) if len(hi) > 3 else 0.0
    cx = x0 + d / 2 if shi < slo else x1 - d / 2
    return cx, s["cy"]


def principal_yaw(s):
    pts = s["pts"]
    mx = sum(p[0] for p in pts) / len(pts)
    my = sum(p[1] for p in pts) / len(pts)
    sxx = sum((p[0] - mx) ** 2 for p in pts) / len(pts)
    syy = sum((p[1] - my) ** 2 for p in pts) / len(pts)
    sxy = sum((p[0] - mx) * (p[1] - my) for p in pts) / len(pts)
    ang = 0.5 * math.atan2(2 * sxy, sxx - syy)
    tr = sxx + syy
    det = sxx * syy - sxy * sxy
    disc = math.sqrt(max(0.0, tr * tr / 4 - det))
    l1 = tr / 2 + disc
    l2 = max(1e-12, tr / 2 - disc)
    return ang, math.sqrt(l1 / l2)


PROMPTS = {
    "butter": ["butter", "butter box", "stick of butter"],
    "milk": ["milk carton", "milk", "carton"],
    "pan": ["frying pan", "pan", "skillet"],
}


def classify(c, table_z, kind):
    if table_z is None:
        return False
    h = c["z98"] - table_z
    ext = max(c["ex"], c["ey"])
    if kind == "butter":
        return 0.004 <= h <= 0.04 and 0.02 <= ext <= 0.14
    if kind == "milk":
        return 0.07 <= h <= 0.22 and 0.025 <= ext <= 0.14
    if kind == "pan":
        return 0.012 <= h <= 0.12 and 0.12 <= ext <= 0.45
    return False


def perceive():
    cams = pick_cameras()
    log("cameras " + str(cams))
    all_c = []
    for cam in cams[:2]:
        for kind in ("butter", "milk", "pan"):
            for prompt in PROMPTS[kind]:
                cs = segment_candidates(cam, prompt)
                for c in cs:
                    c["kind_prompt"] = kind
                all_c = all_c + cs
                if len([c for c in cs if c["rank"] == 0]) > 0 and prompt != PROMPTS[kind][0]:
                    break
        if len(all_c) >= 6:
            break
    table_z = estimate_table(cams, all_c)
    log("table z " + str(table_z))
    if table_z is not None:
        banded = []
        for c in all_c:
            keep = [p for p in c["pts"] if table_z - 0.02 < p[2] < table_z + 0.25]
            nc = cloud_stats(keep) if len(keep) >= 15 else None
            if nc is None:
                banded.append(c)
                continue
            for key in ("score", "prompt", "cam", "rank", "kind_prompt"):
                nc[key] = c[key]
            banded.append(nc)
        all_c = banded
    for c in all_c:
        log("cand " + c["cam"] + " '" + c["prompt"] + "' s=" + str(round(c["score"], 3)) + " " + str(short(c)))
    chosen = {}
    for kind in ("butter", "milk", "pan"):
        best = None
        best_key = None
        for c in all_c:
            if not classify(c, table_z, kind):
                continue
            key = (1 if c["kind_prompt"] == kind else 0, 1 if c["cam"] == cams[0] else 0, c["score"])
            if best_key is None or key > best_key:
                best, best_key = c, key
        if best is None:
            # fallback: top prompt candidate for that kind, any geometry
            for c in all_c:
                if c["kind_prompt"] != kind:
                    continue
                key = (1 if c["cam"] == cams[0] else 0, c["score"])
                if best_key is None or key > best_key:
                    best, best_key = c, key
            if best is not None:
                log("WARN " + kind + " chosen without geometry match")
        chosen[kind] = best
        if best is not None:
            log("chosen " + kind + " " + best["cam"] + " '" + best["prompt"] + "' " + str(short(best)))
        else:
            log("WARN no candidate for " + kind)
    if table_z is None:
        lows = [chosen[k]["z05"] for k in chosen if chosen[k] is not None]
        if len(lows) > 0:
            table_z = min(lows)
    return chosen, table_z


def relocalize(kind, table_z, near_xy):
    cams = pick_cameras()
    best = None
    best_d = None
    for cam in cams[:2]:
        for prompt in PROMPTS[kind]:
            for c in segment_candidates(cam, prompt):
                keep = [p for p in c["pts"] if table_z - 0.02 < p[2] < table_z + 0.25]
                if len(keep) >= 15:
                    nc = cloud_stats(keep)
                    nc["score"] = c["score"]
                    c = nc
                if not classify(c, table_z, kind):
                    continue
                d = math.hypot(c["cx"] - near_xy[0], c["cy"] - near_xy[1])
                if d < 0.12 and (best_d is None or d < best_d):
                    best, best_d = c, d
        if best is not None:
            break
    return best


# ---------------------------------------------------------------- task
def main():
    st = get_robot_state()
    state["base"] = st.base_frame
    try:
        state["emb"] = st.embodiment
    except Exception:
        state["emb"] = None
    try:
        report["task"] = get_task_context().language
    except Exception:
        report["task"] = None
    log("task: " + str(report["task"]))
    try:
        log("controller: " + str(cam_robomemarena.get_controller_metadata())[:600])
    except Exception as exc:
        log("controller metadata unavailable " + str(exc)[:100])
    home = st.end_effector_poses["primary"]
    hm_api = quat_to_mat(home.quaternion_wxyz)
    # home is close to fingertip-down; recover the constant convention offset
    conv = nearest_signed_perm(mat_mul(transpose(FLIP), hm_api))
    if abs(det3(conv) - 1.0) < 1e-6:
        CONV["C"] = conv
    else:
        log("WARN convention offset not a rotation; using identity")
    log("convention offset " + str(CONV["C"]))
    hm = mat_mul(hm_api, transpose(CONV["C"]))
    yaw0 = math.atan2(hm[1][0], hm[0][0])
    log("home pos " + str(rnd(home.position)) + " yaw0 " + str(round(math.degrees(yaw0), 2)) + " z-axis " + str(rnd((hm[0][2], hm[1][2], hm[2][2]))))
    g_open = gripper_width()
    log("gripper reading at start " + str(g_open))

    report["stage"] = "perceive"
    chosen, table_z = perceive()
    report["table_z"] = table_z
    butter, milk, pan = chosen["butter"], chosen["milk"], chosen["pan"]
    if table_z is None:
        log("FATAL no table estimate")
        return
    down = gripper_quat(yaw0)

    # ------------------------------------------------ butter pick
    if butter is not None and pan is not None:
        report["stage"] = "butter"
        bx, by = butter["cx"], butter["cy"]
        byaw = yaw0
        ang, ratio = principal_yaw(butter)
        if ratio > 1.4:
            cand = ang
            while cand - yaw0 > math.pi / 2:
                cand -= math.pi
            while cand - yaw0 < -math.pi / 2:
                cand += math.pi
            byaw = cand
        log("butter yaw " + str(round(math.degrees(byaw), 1)) + " elong " + str(round(ratio, 2)))
        bq = gripper_quat(byaw)
        gz = max(butter["z90"] - CFG["butter_grasp_below_top"], table_z + CFG["min_above_table"])
        grip_cmd("open", "butter-pre")
        move((bx, by, table_z + CFG["butter_pre_above_table"]), bq, "butter-pre", tol=0.01)
        move((bx, by, table_z + 0.05), bq, "butter-mid", tol=0.008)
        move_precise((bx, by, gz), bq, "butter-grasp", tol=0.004, max_steps=150, floor_z=table_z, attempts=2)
        grip_cmd("close", "butter")
        gw = gripper_width()
        log("gripper after butter close " + str(gw))
        if g_open is not None and gw is not None and abs(g_open) > 1e-6 and gw / g_open < 0.12:
            log("butter grasp looks empty; retrying once")
            grip_cmd("open", "butter-retry")
            move((bx, by, table_z + 0.08), bq, "butter-retry-up", tol=0.01)
            again = relocalize("butter", table_z, (bx, by))
            if again is not None:
                bx, by = again["cx"], again["cy"]
                gz = max(again["z90"] - CFG["butter_grasp_below_top"], table_z + CFG["min_above_table"])
                log("butter relocalized " + str(short(again)))
            move((bx, by, table_z + 0.05), bq, "butter-retry-mid", tol=0.008)
            move_precise((bx, by, gz), bq, "butter-retry-grasp", tol=0.004, max_steps=150, floor_z=table_z, attempts=2)
            grip_cmd("close", "butter-retry")
            log("width " + str(gripper_width()))
        move((bx, by, table_z + 0.10), bq, "butter-lift1", tol=0.01)
        move((bx, by, table_z + CFG["butter_lift_above_table"]), bq, "butter-lift2", tol=0.015)
        px, py = pan_center(pan)
        log("pan center " + str(rnd((px, py))))
        report["pan_center"] = rnd((px, py))
        mx = 0.5 * (bx + px)
        my = 0.5 * (by + py)
        move((mx, my, table_z + CFG["butter_lift_above_table"]), bq, "butter-transit", tol=0.02)
        move((px, py, table_z + CFG["butter_lift_above_table"]), down, "butter-over-pan", tol=0.015)
        move((px, py, table_z + CFG["butter_release_above_table"]), down, "butter-release", tol=0.01)
        grip_cmd("open", "butter-release")
        hold(10, 1.0, "butter-settle")
        move((px, py, table_z + CFG["milk_pre_above_table"]), down, "post-butter-lift", tol=0.02)
    else:
        log("skipping butter: butter or pan missing")

    # ------------------------------------------------ milk pick
    if milk is None or pan is None:
        log("FATAL milk or pan missing")
        return
    report["stage"] = "milk"
    tilt = CFG["milk_tilt_deg"]
    mq = gripper_quat(yaw0, tilt)
    mgx = milk["cx"] + CFG["milk_grasp_dx"]
    mgy = milk["cy"] + CFG["milk_grasp_dy"]
    mgz = table_z + CFG["milk_grasp_above_table"]
    milk_h = milk["z98"] - table_z
    if milk_h < 0.08 or milk_h > 0.22:
        alt = milk["z98"] - CFG["milk_grasp_below_top"]
        log("WARN milk height " + str(round(milk_h, 3)) + " implausible; grasp z from carton top " + str(round(alt, 4)))
        mgz = max(alt, table_z + CFG["milk_grasp_above_table"])
    log("milk grasp target " + str(rnd((mgx, mgy, mgz))) + " milk top above table " + str(round(milk["z98"] - table_z, 3)))
    dx = CFG["milk_descend_dx"]
    grip_cmd("open", "milk-pre")
    move((mgx + dx, mgy, table_z + CFG["milk_pre_above_table"]), mq, "milk-pre", tol=0.015)
    move((mgx + dx, mgy, table_z + 0.12), mq, "milk-desc2", tol=0.01)
    move((mgx + dx, mgy, table_z + 0.06), mq, "milk-desc3", tol=0.008)
    move((mgx + dx, mgy, mgz), mq, "milk-desc4", tol=0.006, max_steps=200)
    move_precise((mgx, mgy, mgz), mq, "milk-grasp", tol=0.005, max_steps=150, floor_z=table_z + 0.006)
    grip_cmd("close", "milk")
    gw = gripper_width()
    log("gripper after milk close " + str(gw))
    if g_open is not None and gw is not None and abs(g_open) > 1e-6 and gw / g_open < 0.12:
        log("milk grasp looks empty; retrying once")
        grip_cmd("open", "milk-retry")
        move((mgx + dx, mgy, table_z + 0.15), mq, "milk-retry-up", tol=0.01)
        again = relocalize("milk", table_z, (milk["cx"], milk["cy"]))
        if again is not None:
            mgx = again["cx"] + CFG["milk_grasp_dx"]
            mgy = again["cy"] + CFG["milk_grasp_dy"]
            log("milk relocalized " + str(short(again)))
        move((mgx + dx, mgy, table_z + 0.06), mq, "milk-retry-desc", tol=0.008)
        move((mgx + dx, mgy, mgz), mq, "milk-retry-desc2", tol=0.006, max_steps=200)
        move((mgx, mgy, mgz), mq, "milk-retry-grasp", tol=0.005, max_steps=150)
        grip_cmd("close", "milk-retry")
        log("width " + str(gripper_width()))
    move((mgx, mgy, mgz + 0.06), mq, "milk-lift1", tol=0.01)
    move((mgx, mgy, table_z + CFG["milk_lift_above_table"]), mq, "milk-lift3", tol=0.015)

    # ------------------------------------------------ pour twice
    report["stage"] = "pour"
    px, py = pan_center(pan)
    tx, ty = px + CFG["pour_dx"], py + CFG["pour_dy"]
    tz = table_z + CFG["pour_above_table"]
    mx = 0.5 * (mgx + tx)
    my = 0.5 * (mgy + ty)
    move((mx, my, table_z + CFG["milk_lift_above_table"]), mq, "milk-transit", tol=0.02)
    move((tx, ty, tz), mq, "milk-over-pan", tol=0.012)
    pq = gripper_quat(yaw0, CFG["pour_tilt_deg"])
    for k in range(2):
        if state["terminal"]:
            break
        move((tx, ty, tz), pq, "pour-" + str(k + 1), tol=0.012, max_steps=200)
        ticks = CFG["pour_hold_ticks"] if k == 0 else CFG["final_hold_ticks"]
        left = EPISODE_TICKS - state["used"]
        if k == 0 and left < 400:
            ticks = max(35, min(ticks, left - 250))
        log("pour " + str(k + 1) + " hold " + str(ticks) + " (ticks left ~" + str(left) + ")")
        hold(ticks, 0.0, "pour-" + str(k + 1))
        if k == 0:
            move((tx, ty, tz), mq, "unpour-1", tol=0.012, max_steps=200)
            hold(CFG["upright_hold_ticks"] if EPISODE_TICKS - state["used"] > 300 else 8, 0.0, "upright-1")
    report["stage"] = "done"


try:
    main()
except Exception as exc:
    report["error"] = str(exc)[:300]
    print("program exception: " + str(exc))

report["terminal_seen"] = state["terminal"]
result = report

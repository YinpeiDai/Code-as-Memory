import math

# T13: open the middle drawer, put the cookies in it, then put the butter in the same drawer.
# Every object choice and pose is derived at runtime from perception. Numeric constants are
# generic relative offsets (approach / pull / drop offsets relative to the perceived handle or
# object), tolerances and step limits.

report = {"stage": "start", "log": []}


def note(msg):
    print(msg)
    try:
        report["log"].append(str(msg)[:600])
    except Exception:
        pass


# ------------------------------------------------------------------ generic helpers
def quantile(values, fraction):
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 0:
        return 0.0
    return ordered[int((len(ordered) - 1) * fraction)]


def as_xyz_list(points):
    out = []
    for p in points:
        try:
            out.append((float(p[0]), float(p[1]), float(p[2])))
        except Exception:
            pass
    return out


def dist2(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


def dist3(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def r3(v):
    return [round(float(x), 3) for x in v]


def sort_by(items, keys, descending=False):
    pairs = sorted([(float(keys[i]), i) for i in range(len(items))])
    if descending:
        pairs = list(reversed(pairs))
    return [items[pr[1]] for pr in pairs]


def box_iou(a, b):
    if a is None or b is None:
        return 0.0
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    if union <= 0:
        return 0.0
    return inter / union


ctx = get_task_context()
LANG = str(ctx.language)
report["language"] = LANG
note("task language: " + LANG)

state0 = get_robot_state()
BASE = state0.base_frame
HOME_Q = [float(v) for v in state0.joint_positions["primary"]][:7]
HOME_POSE = state0.end_effector_poses["primary"]
EMB = None
try:
    EMB = state0.embodiment
except Exception:
    EMB = None
note("base frame " + str(BASE) + " home eef " + str(r3(HOME_POSE.position)) + " quat "
     + str(r3(HOME_POSE.quaternion_wxyz)))

try:
    meta = cam_robomemarena.get_controller_metadata()
    note("controller metadata: " + str(meta)[:500])
except Exception as exc:
    note("controller metadata unavailable: " + str(exc))

AGENT = "agentview"
WRIST = "wrist"
try:
    obs0 = get_observation()
    cam_names = [str(k) for k in obs0.cameras.keys()]
    note("cameras: " + str(cam_names))
    for name in cam_names:
        if "agent" in name:
            AGENT = name
    for name in cam_names:
        if ("wrist" in name) or ("hand" in name) or ("eye" in name):
            WRIST = name
            break
except Exception as exc:
    note("camera listing failed: " + str(exc))
note("using cameras " + AGENT + " / " + WRIST)


# ------------------------------------------------------------------ perception helpers
def seg_list(camera, prompt):
    """[(score, box, candidate)] sorted by score; empty on failure."""
    try:
        found = segment_text(camera, prompt)
    except Exception as exc:
        note("segment_text error " + camera + " '" + prompt + "': " + str(exc))
        return []
    try:
        if not found.ok:
            return []
    except Exception:
        pass
    segs = []
    try:
        segs = list(found.segmentations)
    except Exception:
        segs = []
    if len(segs) == 0:
        try:
            segs = list(found.masks)
        except Exception:
            segs = []
    scores_alt = None
    try:
        scores_alt = list(found.scores)
    except Exception:
        scores_alt = None
    boxes_alt = None
    try:
        boxes_alt = list(found.boxes)
    except Exception:
        boxes_alt = None
    cands = []
    for i, cand in enumerate(segs):
        score = None
        try:
            score = float(cand.score)
        except Exception:
            score = None
        if score is None and scores_alt is not None and i < len(scores_alt):
            try:
                score = float(scores_alt[i])
            except Exception:
                score = None
        if score is None:
            score = 0.0
        box = None
        try:
            box = [float(v) for v in cand.box_xyxy]
        except Exception:
            box = None
        if box is None:
            try:
                box = [float(v) for v in cand.box]
            except Exception:
                box = None
        if box is None and boxes_alt is not None and i < len(boxes_alt):
            try:
                box = [float(v) for v in boxes_alt[i]]
            except Exception:
                box = None
        cands.append((score, box, cand))
    return sort_by(cands, [c[0] for c in cands], True)


def cand_cloud(cand, camera):
    try:
        pc = mask_to_point_cloud(cand, camera, target_frame=BASE)
        return as_xyz_list(pc.points)
    except Exception as exc:
        try:
            pc = mask_to_point_cloud(cand.mask, camera, target_frame=BASE)
            return as_xyz_list(pc.points)
        except Exception as exc2:
            note("mask_to_point_cloud failed: " + str(exc)[:200] + " / " + str(exc2)[:200])
            return []


def cloud_median(pts):
    return (quantile([p[0] for p in pts], 0.5), quantile([p[1] for p in pts], 0.5),
            quantile([p[2] for p in pts], 0.5))


def top_face(pts):
    """Top surface of a box seen from above: (center x, center y, top z), face points."""
    ztop = quantile([p[2] for p in pts], 0.85)
    face = [p for p in pts if p[2] > ztop - 0.012]
    if len(face) < 5:
        face = pts
    cx = 0.5 * (quantile([p[0] for p in face], 0.05) + quantile([p[0] for p in face], 0.95))
    cy = 0.5 * (quantile([p[1] for p in face], 0.05) + quantile([p[1] for p in face], 0.95))
    return (cx, cy, ztop), face


def face_yaw(face):
    """Long-axis angle of the top face in base XY, folded into (-pi/2, pi/2]; and axis ratio."""
    n = len(face)
    if n < 8:
        return 0.0, 1.0
    mx = sum(p[0] for p in face) / n
    my = sum(p[1] for p in face) / n
    sxx = sum((p[0] - mx) ** 2 for p in face) / n
    syy = sum((p[1] - my) ** 2 for p in face) / n
    sxy = sum((p[0] - mx) * (p[1] - my) for p in face) / n
    ang = 0.5 * math.atan2(2.0 * sxy, sxx - syy)
    tr = sxx + syy
    det = sxx * syy - sxy * sxy
    disc = math.sqrt(max(tr * tr / 4.0 - det, 0.0))
    l1 = tr / 2.0 + disc
    l2 = max(tr / 2.0 - disc, 1e-9)
    while ang > math.pi / 2:
        ang -= math.pi
    while ang <= -math.pi / 2:
        ang += math.pi
    return ang, math.sqrt(l1 / l2)


# ------------------------------------------------------------------ motion helpers
def quat_topdown(yaw):
    # gripper pointing down (pi about base x), then yaw about base z
    return (0.0, math.cos(yaw / 2.0), math.sin(yaw / 2.0), 0.0)


# gripper pointing along +y of the base (toward the cabinet face), fingers closing vertically
Q_SIDE = (math.sqrt(0.5), -math.sqrt(0.5), 0.0, 0.0)


def current_q():
    return [float(v) for v in get_robot_state().joint_positions["primary"]][:7]


def current_pos():
    p = get_robot_state().end_effector_poses["primary"].position
    return (float(p[0]), float(p[1]), float(p[2]))


def gripper_reading():
    st = get_robot_state()
    for attempt in range(3):
        try:
            if attempt == 0:
                g = st.gripper_positions["primary"]
            elif attempt == 1:
                g = st.grippers["primary"]
            else:
                g = st.gripper_positions
        except Exception:
            continue
        try:
            return abs(float(g))
        except Exception:
            pass
        try:
            vals = [abs(float(v)) for v in g]
            if len(vals) > 0:
                return sum(vals) / len(vals)
        except Exception:
            pass
    return None


def ik_joints(ik):
    try:
        return [float(v) for v in ik.joint_positions][:7]
    except Exception:
        pass
    try:
        return [float(v) for v in ik.joints][:7]
    except Exception:
        pass
    return None


def ik_error(ik):
    try:
        d = ik.diagnostics
    except Exception:
        return None
    for key in ("position_error_m", "position_error"):
        try:
            return float(d[key])
        except Exception:
            pass
    return None


def solve(pos, quat, seeds):
    target = Pose((float(pos[0]), float(pos[1]), float(pos[2])), quat, BASE)
    cur = current_q()
    best = None
    best_cost = None
    for seed in seeds:
        try:
            ik = solve_ik(target, seed_joints=seed)
        except Exception as exc:
            note("solve_ik raised: " + str(exc)[:200])
            continue
        try:
            okv = bool(ik.ok)
        except Exception:
            okv = False
        if not okv:
            continue
        q = ik_joints(ik)
        if q is None or len(q) < 7:
            continue
        err = ik_error(ik)
        if err is None:
            err = 0.0
        motion = max(abs(q[i] - cur[i]) for i in range(7))
        cost = err * 100.0 + 0.01 * motion
        if best is None or cost < best_cost:
            best = q
            best_cost = cost
        if err < 0.002:
            break
    return best


def current_quat():
    qv = get_robot_state().end_effector_poses["primary"].quaternion_wxyz
    return (float(qv[0]), float(qv[1]), float(qv[2]), float(qv[3]))


def quat_angle(qa, qb):
    dot = abs(qa[0] * qb[0] + qa[1] * qb[1] + qa[2] * qb[2] + qa[3] * qb[3])
    na = math.sqrt(sum(v * v for v in qa))
    nb = math.sqrt(sum(v * v for v in qb))
    if na <= 0 or nb <= 0:
        return 0.0
    dot = min(1.0, dot / (na * nb))
    return 2.0 * math.acos(dot)


LIN_SPEED = 0.010      # conservative end-effector travel per control tick (m)
ANG_SPEED = 0.05       # conservative rotation per control tick (rad)
STEPS = {"used": 0}


def reach(pos, quat, label, accept=0.012, ang_accept=0.10, tol=0.01, max_total=220):
    """Servo to pos/quat with move_to_joints in chunks sized from the remaining error.

    Stops as soon as the measured end effector is within accept (m) and ang_accept (rad),
    when progress stalls, or when max_total ticks are spent."""
    q = solve(pos, quat, (HOME_Q, current_q()))
    if q is None:
        note(label + ": IK failed -> move_to_pose")
        try:
            move_to_pose(Pose((float(pos[0]), float(pos[1]), float(pos[2])), quat, BASE),
                         tolerance=tol, max_steps=max_total)
        except Exception as exc:
            note(label + ": move_to_pose raised " + str(exc)[:200])
        err = dist3(current_pos(), pos)
        note(label + ": err " + str(round(err, 4)))
        return err
    if not FRAME["ok"]:
        # reported end-effector frame does not match the IK frame: trust the servo alone
        d = dist3(current_pos(), pos)
        n = int(min(max_total, 30 + d / LIN_SPEED))
        try:
            move_to_joints(q, tolerance=tol, max_steps=n)
        except Exception as exc:
            note(label + ": move_to_joints raised " + str(exc)[:200])
        note(label + ": servo-only move, " + str(n) + " max steps")
        return 0.0
    used = 0
    err = dist3(current_pos(), pos)
    ang = quat_angle(current_quat(), quat)
    if not FRAME["ori"]:
        ang = 0.0
    best = err + 0.05 * ang
    reseeded = False
    stalls = 0
    for it in range(8):
        if err < accept and ang < ang_accept:
            break
        need = int(max(err / LIN_SPEED, ang / ANG_SPEED)) + 6
        chunk = min(max(need, 8), max_total - used)
        if chunk <= 0:
            break
        try:
            res = move_to_joints(q, tolerance=tol, max_steps=chunk)
        except Exception as exc:
            note(label + ": move_to_joints raised " + str(exc)[:200])
            break
        done = chunk
        try:
            done = int(res.steps_executed)
        except Exception:
            done = chunk
        used += max(done, 1)
        err = dist3(current_pos(), pos)
        ang = quat_angle(current_quat(), quat)
        if not FRAME["ori"]:
            ang = 0.0
        metric = err + 0.05 * ang
        if best - metric < 0.001:
            stalls += 1
            if err > 2.0 * accept and not reseeded:
                # converged somewhere else: the IK branch may be wrong, re-solve from the current joints once
                reseeded = True
                q2 = solve(pos, quat, (current_q(),))
                if q2 is not None:
                    q = q2
                    continue
            if stalls >= 2:
                break
        best = min(best, metric)
    STEPS["used"] += used
    note(label + ": target " + str(r3(pos)) + " err " + str(round(err, 4)) + " ang " + str(round(ang, 3))
         + " steps " + str(used) + " total " + str(STEPS["used"]))
    return err


FRAME = {"ok": True, "ori": True}


def frame_self_check():
    """IK of the reported home pose must give back the home joints if the reported
    end-effector frame is the one the IK solves for."""
    try:
        hp = HOME_POSE.position
        hq = HOME_POSE.quaternion_wxyz
        target = Pose((float(hp[0]), float(hp[1]), float(hp[2])), (float(hq[0]), float(hq[1]), float(hq[2]), float(hq[3])), BASE)
        ik = solve_ik(target, seed_joints=HOME_Q)
        q = ik_joints(ik)
        if q is None or not bool(ik.ok):
            note("frame self-check: IK unavailable, keeping Cartesian checks")
            return
        dq = max(abs(q[i] - HOME_Q[i]) for i in range(7))
        note("frame self-check: max joint deviation " + str(round(dq, 4)))
        if dq > 0.15:
            # retry from a different seed before concluding
            ik2 = solve_ik(target)
            q2 = ik_joints(ik2)
            if q2 is not None:
                dq = min(dq, max(abs(q2[i] - HOME_Q[i]) for i in range(7)))
        if dq > 0.15:
            FRAME["ok"] = False
            FRAME["ori"] = False
            note("frame self-check FAILED: using servo-only moves")
    except Exception as exc:
        note("frame self-check error: " + str(exc)[:200])


def grip_open():
    try:
        open_gripper()
    except Exception as exc:
        note("open_gripper raised: " + str(exc)[:200])


def grip_close():
    try:
        close_gripper()
    except Exception as exc:
        note("close_gripper raised: " + str(exc)[:200])


def settle(ticks, gripper):
    try:
        st = get_robot_state()
        qn = [float(v) for v in st.joint_positions["primary"]][:7]
    except Exception as exc:
        note("settle state failed: " + str(exc)[:200])
        return
    for t in range(ticks):
        try:
            try:
                cmd = ArmCommand("joint_position", qn, gripper_position=gripper)
            except Exception:
                cmd = ArmCommand("joint_position", qn, gripper_position=gripper, embodiment=EMB)
            step(RobotAction(arms={"primary": cmd}))
        except Exception as exc:
            note("settle step failed: " + str(exc)[:200])
            return


frame_self_check()
report["frame_ok"] = FRAME["ok"]

# ------------------------------------------------------------------ 1. scene perception
def find_handles():
    found = []
    for prompt in ("drawer handle", "handle", "cabinet handle"):
        cands = seg_list(AGENT, prompt)
        if not cands:
            continue
        top = cands[0][0]
        for score, box, cand in cands[:8]:
            if score < max(0.3, 0.5 * top):
                continue
            pts = cand_cloud(cand, AGENT)
            if len(pts) < 5:
                continue
            c = cloud_median(pts)
            dup = False
            for h in found:
                if dist3(h[1], c) < 0.025:
                    dup = True
            if not dup:
                found.append((score, c, len(pts)))
        if len(found) >= 3:
            break
    return found


handles = find_handles()
note("handle candidates: " + str([(round(h[0], 3), r3(h[1]), h[2]) for h in handles]))
if len(handles) == 0:
    raise ValueError("no drawer handle found")
ref = sort_by(handles, [h[0] for h in handles], True)[0]
stack = [h for h in handles if dist2(h[1], ref[1]) < 0.08]
stack = sort_by(stack, [h[1][2] for h in stack])
note("handle stack z: " + str([round(h[1][2], 3) for h in stack]))
if len(stack) >= 3:
    HANDLE = stack[(len(stack) - 1) // 2][1]
    if len(stack) == 3:
        HANDLE = stack[1][1]
elif len(stack) == 2 and stack[1][1][2] - stack[0][1][2] > 0.11:
    # top and bottom found with a double gap: the middle handle lies between them
    a = stack[0][1]
    b = stack[1][1]
    HANDLE = (0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.5 * (a[2] + b[2]))
    note("two handles with a double gap; middle interpolated")
else:
    HANDLE = stack[0][1]
    note("fewer than three handles in the stack; using the lowest found")
report["middle_handle"] = r3(HANDLE)
note("middle handle " + str(report["middle_handle"]))


def face_normal():
    """Horizontal normal of the cabinet face next to the middle handle (pointing into the
    cabinet), from the agentview cloud of the cabinet; None if it cannot be estimated."""
    for prompt in ("cabinet", "drawer"):
        for score, box, cand in seg_list(AGENT, prompt)[:3]:
            if score < 0.25:
                continue
            pts = cand_cloud(cand, AGENT)
            sel = [p for p in pts if abs(p[0] - HANDLE[0]) < 0.12 and abs(p[2] - HANDLE[2]) < 0.06
                   and 0.008 < dist2(p, HANDLE) < 0.12]
            if len(sel) < 30:
                continue
            theta = 0.0
            mx = 0.0
            my = 0.0
            for rnd in range(2):
                n = len(sel)
                mx = sum(p[0] for p in sel) / n
                my = sum(p[1] for p in sel) / n
                sxx = sum((p[0] - mx) ** 2 for p in sel) / n
                syy = sum((p[1] - my) ** 2 for p in sel) / n
                sxy = sum((p[0] - mx) * (p[1] - my) for p in sel) / n
                theta = 0.5 * math.atan2(2.0 * sxy, sxx - syy)   # face line direction in XY
                if rnd == 0:
                    # refit on the points close to the first line (drops handle mounts / edges)
                    dev = [abs(-(p[0] - mx) * math.sin(theta) + (p[1] - my) * math.cos(theta)) for p in sel]
                    lim = 2.0 * quantile(dev, 0.5) + 0.003
                    kept = [sel[i] for i in range(len(sel)) if dev[i] < lim]
                    if len(kept) >= 20:
                        sel = kept
            nx = -math.sin(theta)
            ny = math.cos(theta)
            # orient the normal from the handle toward the face
            if (mx - HANDLE[0]) * nx + (my - HANDLE[1]) * ny < 0:
                nx = -nx
                ny = -ny
            note("cabinet face normal from '" + prompt + "': " + str(r3((nx, ny))) + " from " + str(n) + " points")
            return (nx, ny)
    return None


FACE_N = (0.0, 1.0)
try:
    est_n = face_normal()
    if est_n is not None:
        phi_est = math.atan2(-est_n[0], est_n[1])
        if abs(phi_est) <= math.radians(25):
            FACE_N = est_n
        else:
            note("face normal implausible (" + str(round(math.degrees(phi_est), 1)) + " deg); using base +y")
    else:
        note("face normal unavailable; using base +y")
except Exception as exc:
    note("face normal failed: " + str(exc)[:200])
PHI = math.atan2(-FACE_N[0], FACE_N[1])
report["face_yaw_deg"] = round(math.degrees(PHI), 2)


def side_quat(phi):
    # gripper approach axis along the face normal, fingers closing vertically
    c = math.sqrt(0.5)
    cp = math.cos(phi / 2.0)
    sp = math.sin(phi / 2.0)
    return (cp * c, -cp * c, -sp * c, sp * c)


Q_FACE = side_quat(PHI)


def face_offset(origin, along_normal, along_face, up):
    """origin + along_normal * n + along_face * t + up * z, with t the face direction."""
    tx = FACE_N[1]
    ty = -FACE_N[0]
    return (origin[0] + along_normal * FACE_N[0] + along_face * tx,
            origin[1] + along_normal * FACE_N[1] + along_face * ty,
            origin[2] + up)


def table_candidates():
    out = []
    for prompt in ("small box", "package", "box"):
        for score, box, cand in seg_list(AGENT, prompt)[:8]:
            if score < 0.2 or box is None:
                continue
            pts = cand_cloud(cand, AGENT)
            if len(pts) < 5:
                continue
            c = cloud_median(pts)
            if c[2] > HANDLE[2] - 0.08:
                continue
            # skip the cabinet itself: anything less than 12 cm out from the handle along the face normal
            if (c[0] - HANDLE[0]) * FACE_N[0] + (c[1] - HANDLE[1]) * FACE_N[1] > -0.12:
                continue
            sx = quantile([p[0] for p in pts], 0.95) - quantile([p[0] for p in pts], 0.05)
            sy = quantile([p[1] for p in pts], 0.95) - quantile([p[1] for p in pts], 0.05)
            if max(sx, sy) > 0.2:
                continue
            dup = False
            for o in out:
                if box_iou(o["box"], box) > 0.5 or dist2(o["center"], c) < 0.03:
                    dup = True
            if not dup:
                out.append({"box": box, "center": c, "top": quantile([p[2] for p in pts], 0.9),
                            "score": score, "n": len(pts)})
        if len(out) >= 4:
            break
    return out


TABLE = table_candidates()
note("table candidates: " + str([(r3(o["center"]), round(o["score"], 2), [int(v) for v in o["box"]])
                                 for o in TABLE]))


def score_candidates(prompts):
    vals = [0.0 for o in TABLE]
    for prompt in prompts:
        res = seg_list(AGENT, prompt)
        for i, o in enumerate(TABLE):
            best = 0.0
            for score, box, cand in res[:10]:
                if box_iou(box, o["box"]) > 0.5 and score > best:
                    best = score
            vals[i] += best
    return vals


COOKIE_IDX = None
BUTTER_IDX = None
if len(TABLE) > 0:
    s_cookie = score_candidates(("box of cookies",))
    s_milk = score_candidates(("milk carton",))
    s_butter = score_candidates(("box of butter", "orange box"))
    note("scores cookie " + str([round(v, 3) for v in s_cookie]) + " milk " + str([round(v, 3) for v in s_milk])
         + " butter " + str([round(v, 3) for v in s_butter]))
    rest = list(range(len(TABLE)))
    # set aside the distractor carton first: its prompt separates it with a wide margin
    if len(rest) >= 3:
        by_milk = sort_by(rest, [s_milk[i] for i in rest], True)
        if s_milk[by_milk[0]] > 0.1 and s_milk[by_milk[0]] >= 1.4 * s_milk[by_milk[1]]:
            note("distractor carton idx " + str(by_milk[0]))
            rest = [i for i in rest if i != by_milk[0]]
    COOKIE_IDX = sort_by(rest, [s_cookie[i] for i in rest], True)[0]
    rest = [i for i in rest if i != COOKIE_IDX]
    if len(rest) > 0:
        BUTTER_IDX = sort_by(rest, [s_butter[i] for i in rest], True)[0]
note("cookie idx " + str(COOKIE_IDX) + " butter idx " + str(BUTTER_IDX))


def hint_for(idx, fallback_prompt):
    if idx is not None:
        o = TABLE[idx]
        return (o["center"][0], o["center"][1], o["top"])
    for score, box, cand in seg_list(AGENT, fallback_prompt)[:3]:
        pts = cand_cloud(cand, AGENT)
        if len(pts) >= 5:
            c = cloud_median(pts)
            return (c[0], c[1], quantile([p[2] for p in pts], 0.9))
    return None


COOKIE_HINT = hint_for(COOKIE_IDX, "box of cookies")
BUTTER_HINT = hint_for(BUTTER_IDX, "box of butter")
report["cookie_hint"] = None if COOKIE_HINT is None else r3(COOKIE_HINT)
report["butter_hint"] = None if BUTTER_HINT is None else r3(BUTTER_HINT)
note("cookie hint " + str(report["cookie_hint"]) + " butter hint " + str(report["butter_hint"]))
if COOKIE_HINT is None or BUTTER_HINT is None:
    raise ValueError("could not localize cookies / butter")

# ------------------------------------------------------------------ 2. open the middle drawer
report["stage"] = "open_drawer"
PULL = 0.24
APPROACH = 0.08
GRASP_Y_OFFSET = 0.004


GRIP = {"open": None, "thin": None}


def grasp_and_pull(hpos, distance, tag):
    g = face_offset(hpos, GRASP_Y_OFFSET, 0.0, 0.0)
    grip_open()
    if GRIP["open"] is None:
        GRIP["open"] = gripper_reading()
    pre = face_offset(g, -APPROACH, 0.0, 0.0)
    reach(pre, Q_FACE, tag + " pregrasp", accept=0.01, ang_accept=0.06)
    reach(g, Q_FACE, tag + " approach", accept=0.006, ang_accept=0.06, max_total=80)
    grip_close()
    if GRIP["thin"] is None:
        GRIP["thin"] = gripper_reading()
    note("gripper readings open/handle: " + str(GRIP["open"]) + " / " + str(GRIP["thin"]))
    reach(face_offset(g, -distance, 0.0, 0.0), Q_FACE, tag + " pull", accept=0.015, max_total=120)
    grip_open()
    back = current_pos()
    reach(face_offset(back, -0.09, 0.0, 0.0), Q_FACE, tag + " retreat", accept=0.02, max_total=60)


grasp_and_pull(HANDLE, PULL, "drawer")

try:
    handles2 = find_handles()
    level = [h for h in handles2
             if abs((h[1][0] - HANDLE[0]) * FACE_N[1] - (h[1][1] - HANDLE[1]) * FACE_N[0]) < 0.08
             and abs(h[1][2] - HANDLE[2]) < 0.03]
    note("middle-height handles after pull: " + str([r3(h[1]) for h in level]))
    if level:
        outward = [-(h[1][0] - HANDLE[0]) * FACE_N[0] - (h[1][1] - HANDLE[1]) * FACE_N[1] for h in level]
        moved = sort_by(level, outward, True)[0]
        opened = -(moved[1][0] - HANDLE[0]) * FACE_N[0] - (moved[1][1] - HANDLE[1]) * FACE_N[1]
        report["drawer_open_m"] = round(opened, 3)
        note("drawer opening (perceived) " + str(round(opened, 3)))
        if opened < 0.15:
            note("drawer not open enough: regrasping")
            grasp_and_pull(moved[1], PULL - opened, "repull")
except Exception as exc:
    note("drawer verification failed: " + str(exc)[:200])

back = current_pos()
reach((back[0], back[1], back[2] + 0.12), Q_FACE, "rise", accept=0.02)

# ------------------------------------------------------------------ 3. pick and drop
DROP_UP = 0.125        # release height above the handle grasp height
HOVER_UP = 0.19        # wrist-camera hover above the object top
HOVER_DX = -0.04       # hover offset so the object sits mid-image in the wrist camera
GRASP_DEPTH = 0.012    # grasp point below the object top
YAW_DEADBAND_DEG = 8.0
# release points relative to the perceived (closed) middle handle: (along the face, along the
# face normal); a negative normal offset is out of the cabinet, over the pulled-out drawer
COOKIE_DROP = (-0.03, -0.065)
BUTTER_DROP = (-0.03, -0.15)


def wrist_refine(prompts, hint):
    for prompt in prompts:
        cands = seg_list(WRIST, prompt)
        note("wrist '" + prompt + "': " + str([(round(c[0], 3), None if c[1] is None else [int(v) for v in c[1]])
                                               for c in cands[:5]]))
        best = None
        best_d = None
        for score, box, cand in cands[:6]:
            if score < 0.05:
                continue
            pts = cand_cloud(cand, WRIST)
            if len(pts) < 8:
                continue
            center, face = top_face(pts)
            d = dist2(center, hint)
            if d > 0.06 or center[2] > HANDLE[2] - 0.08:
                continue
            if best is None or d < best_d:
                best = (score, center, face)
                best_d = d
        if best is not None:
            return best
    return None


def grasp_failed(g):
    """True only when the measured jaw reading clearly says the fingers closed on nothing."""
    go = GRIP["open"]
    gt = GRIP["thin"]
    if g is None or go is None or gt is None:
        return False
    if go - gt < 1e-4:
        return False
    if g == 0.0 and gt == 0.0:
        # exact zeros look like a latched command value rather than a measured jaw width
        return False
    return g < gt + 0.15 * (go - gt)


def attempt_grasp(name, prompts, hint):
    # the wrist camera looks down from slightly ahead of the fingertips and the fingers hide the
    # near edge of its image, so hover a little behind the object
    hover = (hint[0] + HOVER_DX, hint[1], hint[2] + HOVER_UP)
    reach(hover, quat_topdown(0.0), name + " hover", accept=0.012)
    refined = wrist_refine(prompts, hint)
    center = hint
    face = []
    if refined is not None:
        center = refined[1]
        face = refined[2]
        note(name + " refined " + str(r3(center)) + " score " + str(round(refined[0], 3)))
    else:
        note(name + ": wrist refinement failed, using agentview hint")
    yaw, aspect = face_yaw(face) if len(face) > 0 else (0.0, 1.0)
    # dead-band: only follow a clearly rotated box (a small spurious yaw costs finger clearance)
    if aspect < 1.15 or abs(yaw) < math.radians(YAW_DEADBAND_DEG) or abs(yaw) > math.radians(45):
        yaw = 0.0
    note(name + " yaw " + str(round(math.degrees(yaw), 1)) + " aspect " + str(round(aspect, 2)))
    q = quat_topdown(yaw)
    grasp_z = center[2] - GRASP_DEPTH
    pre = (center[0], center[1], center[2] + 0.10)
    reach(pre, q, name + " pregrasp", accept=0.006, ang_accept=0.05)
    reach((center[0], center[1], grasp_z), q, name + " descend", accept=0.005, ang_accept=0.05, max_total=80)
    grip_close()
    lift = (center[0], center[1], center[2] + 0.18)
    reach(lift, q, name + " lift", accept=0.02, max_total=80)
    g = gripper_reading()
    note(name + " gripper reading after lift: " + str(g))
    return center, grasp_failed(g)


def pick_and_drop(name, prompts, hint, drop_off):
    report["stage"] = "pick_" + name
    center, failed = attempt_grasp(name, prompts, hint)
    if failed:
        note(name + ": grasp looks empty, retrying once")
        report[name + "_retry"] = True
        grip_open()
        center, failed = attempt_grasp(name, prompts, (center[0], center[1], center[2]))
    # drop_off = (along the face, along the outward normal) relative to the closed handle
    drop = face_offset(HANDLE, drop_off[1], drop_off[0], DROP_UP)
    above = (drop[0], drop[1], drop[2] + 0.06)
    reach(above, quat_topdown(0.0), name + " transit", accept=0.02)
    reach(drop, quat_topdown(0.0), name + " lower", accept=0.012, max_total=60)
    grip_open()
    settle(8, 1.0)
    reach(face_offset(drop, -0.02, 0.0, 0.07), quat_topdown(0.0), name + " clear", accept=0.025, max_total=60)
    # leave the drawer region horizontally, past the pulled-out drawer front, before descending
    exit_pt = face_offset(HANDLE, -(PULL + 0.10), drop_off[0], DROP_UP + 0.07)
    reach(exit_pt, quat_topdown(0.0), name + " exit", accept=0.03, max_total=80)
    return center


pick_and_drop("cookies", ("box of cookies", "box"), COOKIE_HINT, COOKIE_DROP)
report["stage"] = "cookies_done"
try:
    pick_and_drop("butter", ("box of butter", "box"), BUTTER_HINT, BUTTER_DROP)
    settle(15, 1.0)
except Exception as exc:
    # the episode may already have terminated on success after the release
    note("after-butter exception: " + str(exc)[:300])
report["stage"] = "done"
note("program finished")

result = report

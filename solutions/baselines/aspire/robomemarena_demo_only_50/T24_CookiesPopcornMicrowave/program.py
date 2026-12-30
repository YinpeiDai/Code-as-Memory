# T24_CookiesPopcornMicrowave -- v00_initial
# Strategy (from the 50 demonstrations, expressed relative to PERCEIVED geometry):
#   1. perceive microwave (side face x, door plane y, top z) + cookies/popcorn boxes
#   2. grasp the door handle with a horizontal (+y pointing) gripper, pull the door open
#      along an arc expressed relative to the grasped handle
#   3. top-down pick cookies, rotate to horizontal, insert into the microwave, release
#   4. top-down pick popcorn, rotate, insert into the microwave (where the cookies are)
# All task-dependent positions come from runtime perception; constants below are
# relative offsets (metres) w.r.t. perceived microwave features, or generic tolerances.
import math

report = {"version": "v00_initial", "phase": "start", "notes": []}
STEPS = [0]


OVER = "EPISODE_OVER"


def note(msg):
    print(msg)
    report["notes"].append(str(msg)[:300])


# ---------------------------------------------------------------- small math helpers
def quantile(values, frac):
    ordered = sorted(values)
    if len(ordered) == 0:
        return 0.0
    idx = int((len(ordered) - 1) * frac)
    return ordered[idx]


def vnorm(v):
    return math.sqrt(sum(c * c for c in v))


def mat_mul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def mat_t(a):
    return [[a[j][i] for j in range(3)] for i in range(3)]


def quat_to_mat(q):
    w, x, y, z = (float(c) for c in q)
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
    n = math.sqrt(w * w + x * x + y * y + z * z)
    return [w / n, x / n, y / n, z / n]


def axis_angle_to_mat(aa):
    ang = vnorm(aa)
    if ang < 1e-9:
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    x, y, z = aa[0] / ang, aa[1] / ang, aa[2] / ang
    c = math.cos(ang)
    s = math.sin(ang)
    t = 1 - c
    return [
        [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
        [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
        [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
    ]


def quat_angle(q0, q1):
    d = abs(sum(float(a) * float(b) for a, b in zip(q0, q1)))
    d = min(1.0, d)
    return 2.0 * math.acos(d)


def slerp(q0, q1, t):
    a = [float(c) for c in q0]
    b = [float(c) for c in q1]
    d = sum(x * y for x, y in zip(a, b))
    if d < 0:
        b = [-c for c in b]
        d = -d
    if d > 0.9995:
        r = [x + t * (y - x) for x, y in zip(a, b)]
    else:
        th = math.acos(d)
        s0 = math.sin((1 - t) * th) / math.sin(th)
        s1 = math.sin(t * th) / math.sin(th)
        r = [s0 * x + s1 * y for x, y in zip(a, b)]
    n = vnorm(r)
    return [c / n for c in r]


# ---------------------------------------------------------------- robot helpers
STATE0 = get_robot_state()
BASE = STATE0.base_frame


def current_pose():
    st = get_robot_state()
    p = st.end_effector_poses["primary"]
    return [float(c) for c in p.position], [float(c) for c in p.quaternion_wxyz]


def result_steps(res):
    try:
        return int(res.steps_executed)
    except Exception:
        return 0


def check_terminal(res):
    flag = False
    try:
        flag = bool(res.terminated)
    except Exception:
        flag = False
    try:
        flag = flag or bool(res.truncated)
    except Exception:
        pass
    if flag:
        raise ValueError(OVER + " environment terminated")


def describe(res):
    try:
        s = str(res.status)
    except Exception:
        s = "?"
    try:
        e = str(res.error)
    except Exception:
        e = ""
    return s + " " + e[:200]


def safe_move_to_pose(pose, tol, max_steps):
    try:
        return move_to_pose(pose, tolerance=tol, max_steps=max_steps)
    except Exception as exc:
        msg = str(exc)
        note("move_to_pose raised: " + msg[:200])
        low = msg.lower()
        if "terminat" in low or "truncat" in low or "episode" in low or "done" in low:
            raise ValueError(OVER + " " + msg[:100])
        return None


def raw_move(pos, quat, tol, max_steps):
    pose = Pose(tuple(float(c) for c in pos), tuple(float(c) for c in quat), BASE)
    res = safe_move_to_pose(pose, tol, max_steps)
    if res is None:
        return None
    n = result_steps(res)
    STEPS[0] += n
    check_terminal(res)
    if (not res.ok) and n == 0:
        # most likely the plan was longer than max_steps, or IK failed: retry larger cap
        note("move retry (" + describe(res) + ")")
        res = safe_move_to_pose(pose, tol, max_steps * 3)
        if res is None:
            return None
        n = result_steps(res)
        STEPS[0] += n
        check_terminal(res)
        if (not res.ok) and n == 0:
            note("move failed twice to " + str([round(c, 3) for c in pos]) + " " + describe(res))
    return res


def lin_move(target, quat, tol=0.012, step_len=0.08, step_ang=0.55, max_steps=80):
    """Approximately Cartesian move: subdivide into short segments with slerped orientation."""
    p0, q0 = current_pose()
    dist = vnorm([target[i] - p0[i] for i in range(3)])
    ang = quat_angle(q0, quat)
    n = max(1, int(math.ceil(dist / step_len)), int(math.ceil(ang / step_ang)))
    res = None
    for i in range(1, n + 1):
        t = float(i) / n
        pi = [p0[k] + t * (target[k] - p0[k]) for k in range(3)]
        qi = slerp(q0, quat, t)
        last = i == n
        res = raw_move(pi, qi, tol if last else max(tol, 0.03), max_steps * 2 if last else max_steps)
    return res


def gripper_open():
    res = open_gripper()
    STEPS[0] += result_steps(res)
    check_terminal(res)
    return res


def gripper_close():
    res = close_gripper()
    STEPS[0] += result_steps(res)
    check_terminal(res)
    return res


# ---------------------------------------------------------------- orientations
# Robot home orientation of the demonstrations (robosuite axis-angle) and the two working
# orientations used by the expert: top-down, and horizontal pointing +y (fingers along x).
R_HOME_DEMO = axis_angle_to_mat([3.14, 0.001, -0.089])
R_DOWN_DEMO = [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]
R_SIDE_DEMO = [[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]]
P0, Q0 = current_pose()
R_INIT = quat_to_mat(Q0)
Q_DOWN = mat_to_quat(mat_mul(mat_mul(R_DOWN_DEMO, mat_t(R_HOME_DEMO)), R_INIT))
Q_SIDE = mat_to_quat(mat_mul(mat_mul(R_SIDE_DEMO, mat_t(R_HOME_DEMO)), R_INIT))
report["init_eef"] = [round(c, 4) for c in P0] + [round(c, 4) for c in Q0]
report["q_down"] = [round(c, 4) for c in Q_DOWN]
report["q_side"] = [round(c, 4) for c in Q_SIDE]
note("init eef " + str(report["init_eef"]) + " heading(deg) " +
     str(round(math.degrees(math.atan2(R_INIT[1][0], R_INIT[0][0])), 1)) +
     " q_down " + str(report["q_down"]) + " q_side " + str(report["q_side"]))


# ---------------------------------------------------------------- perception helpers
def camera_names():
    names = []
    try:
        obs = get_observation()
        for k in obs.cameras:
            names.append(str(k))
    except Exception as exc:
        note("camera listing failed " + str(exc)[:100])
    agent = "agentview"
    wrist = "wrist"
    for k in names:
        if "agent" in k and len(k) < 40:
            agent = k
    for k in names:
        if ("wrist" in k or "hand" in k) and len(k) < 40:
            wrist = k
    return agent, wrist, names


AGENT, WRIST, CAMS = camera_names()
report["cameras"] = CAMS
try:
    report["controller"] = str(cam_robomemarena.get_controller_metadata())[:1500]
except Exception as exc:
    report["controller"] = "unavailable " + str(exc)[:100]
print("controller", report["controller"])


def cloud_points(pc):
    pts = []
    try:
        for p in pc.points:
            pts.append((float(p[0]), float(p[1]), float(p[2])))
    except Exception:
        pass
    return pts


def cloud_colors(pc, n):
    cols = None
    try:
        cols = pc.colors
    except Exception:
        cols = None
    if cols is None:
        return None
    out = []
    try:
        for c in cols:
            out.append((float(c[0]), float(c[1]), float(c[2])))
    except Exception:
        return None
    if len(out) != n or n == 0:
        return None
    mx = max(max(c) for c in out)
    if mx <= 1.5:
        out = [(c[0] * 255.0, c[1] * 255.0, c[2] * 255.0) for c in out]
    return out


def candidate_cloud(cand, cam):
    pc = None
    try:
        pc = mask_to_point_cloud(cand, cam, target_frame=BASE)
    except Exception:
        pc = None
    if pc is None or len(cloud_points(pc)) == 0:
        try:
            pc = mask_to_point_cloud(cand.mask, cam, target_frame=BASE)
        except Exception:
            pc = None
    return pc


def summarize(pts, cols):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    zs = [p[2] for p in pts]
    info = {
        "n": len(pts),
        "cx": 0.5 * (quantile(xs, 0.05) + quantile(xs, 0.95)),
        "cy": 0.5 * (quantile(ys, 0.05) + quantile(ys, 0.95)),
        "top": quantile(zs, 0.9),
        "zmed": quantile(zs, 0.5),
        "ex": quantile(xs, 0.95) - quantile(xs, 0.05),
        "ey": quantile(ys, 0.95) - quantile(ys, 0.05),
        "ez": quantile(zs, 0.95) - quantile(zs, 0.05),
        "blue": None,
    }
    if cols is not None:
        info["blue"] = sum(c[2] - c[0] for c in cols) / len(cols)
    return info


def segment_candidates(cam, prompts, max_cands=6):
    out = []
    for prompt in prompts:
        try:
            seg = segment_text(cam, prompt)
        except Exception as exc:
            note("segment_text error " + prompt + " " + str(exc)[:100])
            continue
        if not seg.ok:
            continue
        cands = []
        try:
            cands = list(seg.segmentations)[:max_cands]
        except Exception:
            cands = []
        for cand in cands:
            try:
                score = float(cand.score)
            except Exception:
                score = 0.0
            pc = candidate_cloud(cand, cam)
            if pc is None:
                continue
            pts = cloud_points(pc)
            if len(pts) < 6:
                continue
            info = summarize(pts, cloud_colors(pc, len(pts)))
            info["prompt"] = prompt
            info["score"] = score
            info["pts"] = pts
            out.append(info)
    return out


def brief(info):
    return {k: (round(info[k], 3) if info[k] is not None and k not in ("prompt",) else info[k])
            for k in ("prompt", "score", "n", "cx", "cy", "top", "ex", "ey", "ez", "blue")}


# ---------------------------------------------------------------- microwave features
def microwave_features(pts):
    ys = [p[1] for p in pts]
    xs = [p[0] for p in pts]
    yd = quantile(ys, 0.08)           # door (front) plane, robust to the protruding handle
    xm = quantile(xs, 0.9)            # side face nearest the camera
    keep = [p for p in pts if p[0] > xm - 0.6 and p[0] < xm + 0.03 and p[1] < yd + 0.45]
    if len(keep) < 50:
        keep = pts
    zt = quantile([p[2] for p in keep], 0.95)   # top surface
    body = [p for p in keep if p[2] > zt - 0.18]
    if len(body) > 50:
        yd = quantile([p[1] for p in body], 0.08)
        xm = quantile([p[0] for p in body], 0.9)
    return [xm, yd, zt]


def locate_microwave():
    best = None
    for prompt in ("microwave", "black microwave oven", "microwave oven"):
        cands = segment_candidates(AGENT, [prompt], max_cands=4)
        for c in cands:
            ok = c["n"] >= 150 and 0.06 < c["ez"] < 0.45 and c["ex"] < 0.8 and c["ey"] < 0.8
            note("microwave cand " + str(brief(c)) + " plausible=" + str(ok))
            if ok and (best is None or c["score"] > best["score"]):
                best = c
        if best is not None:
            break
    if best is None:
        for prompt in ("microwave", "microwave oven"):
            try:
                lr = localize_object(prompt, camera_name=AGENT, target_frame=BASE)
            except Exception:
                continue
            if lr.ok:
                pts = cloud_points(lr.point_cloud)
                if len(pts) >= 50:
                    best = summarize(pts, None)
                    best["pts"] = pts
                    best["score"] = 0.0
                    best["prompt"] = prompt
                    break
    if best is None:
        raise ValueError("microwave not found")
    return microwave_features(best["pts"]), best


# ---------------------------------------------------------------- boxes
COOKIE_PROMPTS = ("cookies box", "box of cookies", "cookie box", "red box")
POPCORN_PROMPTS = ("popcorn box", "box of popcorn", "blue box")


def plausible_box(c, mw):
    return (c["ex"] < 0.16 and c["ey"] < 0.16 and c["ez"] < 0.08 and
            c["top"] < mw[2] - 0.12 and c["cy"] < mw[1] - 0.06)


def merge_objects(cands):
    objs = []
    for c in cands:
        hit = None
        for o in objs:
            if math.hypot(o["cx"] - c["cx"], o["cy"] - c["cy"]) < 0.025:
                hit = o
                break
        if hit is None:
            o = dict(c)
            o["cookie_score"] = 0.0
            o["popcorn_score"] = 0.0
            objs.append(o)
            hit = o
        if c["prompt"] in COOKIE_PROMPTS:
            hit["cookie_score"] = max(hit["cookie_score"], c["score"])
        else:
            hit["popcorn_score"] = max(hit["popcorn_score"], c["score"])
        if c["n"] > hit["n"]:
            for k in ("n", "cx", "cy", "top", "zmed", "ex", "ey", "ez", "blue", "pts"):
                hit[k] = c[k]
    return objs


def color_bonus(o, want_blue):
    if o["blue"] is None:
        return 0.0
    if want_blue:
        return 0.4 if o["blue"] > 5 else (-0.4 if o["blue"] < -25 else 0.0)
    return 0.4 if o["blue"] < -15 else (-0.4 if o["blue"] > 10 else 0.0)


def locate_boxes(cam, mw):
    cands = segment_candidates(cam, COOKIE_PROMPTS + POPCORN_PROMPTS, max_cands=5)
    cands = [c for c in cands if plausible_box(c, mw)]
    objs = merge_objects(cands)
    for o in objs:
        note("box obj " + cam + " " + str(brief(o)) + " cs=" + str(round(o["cookie_score"], 3)) +
             " ps=" + str(round(o["popcorn_score"], 3)))
    best = None
    best_val = -99.0
    for i in range(len(objs)):
        for j in range(len(objs)):
            if i == j:
                continue
            val = (objs[i]["cookie_score"] + color_bonus(objs[i], False) +
                   objs[j]["popcorn_score"] + color_bonus(objs[j], True))
            if val > best_val:
                best_val = val
                best = (objs[i], objs[j])
    if best is None and len(objs) == 1:
        o = objs[0]
        if o["cookie_score"] + color_bonus(o, False) >= o["popcorn_score"] + color_bonus(o, True):
            return o, None
        return None, o
    if best is None:
        return None, None
    return best[0], best[1]


def refine_box(coarse, want_blue, mw):
    prompts = POPCORN_PROMPTS if want_blue else COOKIE_PROMPTS
    cands = segment_candidates(WRIST, prompts + ("box",), max_cands=5)
    best = None
    best_val = -99.0
    for c in cands:
        d = math.hypot(c["cx"] - coarse["cx"], c["cy"] - coarse["cy"])
        if d > 0.05 or not plausible_box(c, mw):
            continue
        val = c["score"] + color_bonus(c, want_blue) - 5.0 * d
        if val > best_val:
            best_val = val
            best = c
    if best is None:
        note("wrist refine: none, keep coarse")
        return coarse
    note("wrist refine: " + str(brief(best)) + " shift " +
         str(round(best["cx"] - coarse["cx"], 3)) + "," + str(round(best["cy"] - coarse["cy"], 3)))
    return best


def box_still_on_table(orig, mw):
    cands = segment_candidates(AGENT, COOKIE_PROMPTS[:2] + POPCORN_PROMPTS[:2], max_cands=5)
    for c in cands:
        if (math.hypot(c["cx"] - orig["cx"], c["cy"] - orig["cy"]) < 0.03 and
                abs(c["top"] - orig["top"]) < 0.012 and plausible_box(c, mw)):
            return True
    return False


# ---------------------------------------------------------------- task offsets
# Relative to perceived microwave features [side-face x, door-plane y, top z] (world axes
# of the demonstrations == robot base axes).
HANDLE_OFF = (-0.123, -0.025, -0.063)
PRE_HANDLE_OFF = (-0.126, -0.195, -0.064)
# door pull path relative to the grasped handle point
PULL_PATH = ((-0.022, -0.074, 0.0), (-0.069, -0.129, 0.0), (-0.116, -0.165, 0.0),
             (-0.163, -0.190, 0.0), (-0.217, -0.198, 0.0), (-0.277, -0.195, 0.0),
             (-0.338, -0.188, 0.001))   # demo's last point (-0.372) sits at the joint-4 limit
COOKIE_INSERT = ((-0.101, -0.404, -0.077), (-0.168, -0.184, -0.055), (-0.174, -0.016, -0.052),
                 (-0.172, 0.009, -0.054), (-0.152, 0.030, -0.067))
COOKIE_RETREAT = ((-0.153, 0.010, -0.066), (-0.126, -0.118, -0.072), (-0.124, -0.129, 0.067))
POPCORN_STAGE = (-0.202, -0.442, -0.088)
POPCORN_INSERT = ((-0.185, -0.325, -0.062), (-0.183, -0.189, -0.058), (-0.183, -0.089, -0.056),
                  (-0.183, -0.040, -0.056), (-0.183, -0.010, -0.056))
SEARCH_VIEW_OFF = (0.0, -0.58, 0.03)
GRASP_BELOW_TOP = 0.006
ABOVE_VIEW = 0.23
PRE_GRASP = 0.10
LIFT = 0.12


def rel(mw, off):
    return [mw[0] + off[0], mw[1] + off[1], mw[2] + off[2]]


# ---------------------------------------------------------------- phases
def open_door(mw):
    handle = rel(mw, HANDLE_OFF)
    pre = rel(mw, PRE_HANDLE_OFF)
    gripper_open()
    lin_move(pre, Q_SIDE, tol=0.012, step_len=0.1, step_ang=0.55)
    mid = [handle[0], handle[1] - 0.07, handle[2]]
    lin_move(mid, Q_SIDE, tol=0.01, step_len=0.1)
    lin_move(handle, Q_SIDE, tol=0.008, step_len=0.08)
    p, q = current_pose()
    note("at handle: target " + str([round(c, 3) for c in handle]) + " actual " +
         str([round(c, 3) for c in p]))
    gripper_close()
    for off in PULL_PATH:
        wp = [handle[0] + off[0], handle[1] + off[1], handle[2] + off[2]]
        raw_move(wp, Q_SIDE, 0.02, 60)
    p, q = current_pose()
    note("after pull: " + str([round(c, 3) for c in p]) + " steps " + str(STEPS[0]))
    gripper_open()
    # back the fingers off the handle bar along the approach axis, then up
    lin_move([p[0], p[1] - 0.07, p[2]], Q_SIDE, tol=0.02, step_len=0.08)
    lin_move([p[0] + 0.05, p[1] - 0.12, p[2] + 0.05], Q_SIDE, tol=0.025, step_len=0.1)


def door_seems_closed(mw):
    try:
        cands = segment_candidates(AGENT, ["microwave"], max_cands=3)
    except Exception:
        return False
    best = None
    for c in cands:
        if c["n"] >= 150 and (best is None or c["score"] > best["score"]):
            best = c
    if best is None:
        return False
    feats = microwave_features(best["pts"])
    yq = quantile([p[1] for p in best["pts"]], 0.08)
    note("door check: features " + str([round(c, 3) for c in feats]) + " y08 " + str(round(yq, 3)) +
         " vs closed " + str(round(mw[1], 3)))
    return abs(yq - mw[1]) < 0.012


def pick_box(coarse, want_blue, mw, name):
    above = [coarse["cx"], coarse["cy"], coarse["top"] + ABOVE_VIEW]
    lin_move(above, Q_DOWN, tol=0.015, step_len=0.12, step_ang=0.6)
    target = refine_box(coarse, want_blue, mw)
    gx = target["cx"] - 0.004
    gy = target["cy"]
    gz = target["top"] - GRASP_BELOW_TOP
    report[name + "_grasp"] = [round(gx, 3), round(gy, 3), round(gz, 3)]
    gripper_open()
    lin_move([gx, gy, gz + PRE_GRASP], Q_DOWN, tol=0.01, step_len=0.15)
    lin_move([gx, gy, gz], Q_DOWN, tol=0.006, step_len=0.05)
    gripper_close()
    lin_move([gx, gy, gz + LIFT], Q_DOWN, tol=0.015, step_len=0.06)
    return target, [gx, gy, gz]


def run_task():
    report["task"] = get_task_context().language
    note("task: " + str(report["task"]))
    mw, mwinfo = locate_microwave()
    report["microwave"] = [round(c, 3) for c in mw]
    note("microwave features " + str(report["microwave"]) + " from " + str(brief(mwinfo)))

    cookie, popcorn = locate_boxes(AGENT, mw)
    if cookie is None or popcorn is None:
        note("box localisation incomplete; retry with wrist camera")
        c2, p2 = locate_boxes(WRIST, mw)
        cookie = cookie if cookie is not None else c2
        popcorn = popcorn if popcorn is not None else p2

    # ---- door
    report["phase"] = "door"
    open_door(mw)
    report["steps_after_door"] = STEPS[0]
    report["door_closed_check"] = door_seems_closed(mw)   # diagnostic only

    if cookie is None or popcorn is None:
        # search view over the table in front of the microwave, then wrist segmentation
        note("boxes missing: searching from a table view pose")
        lin_move(rel(mw, SEARCH_VIEW_OFF), Q_DOWN, tol=0.02, step_len=0.08, step_ang=0.45)
        c3, p3 = locate_boxes(WRIST, mw)
        cookie = cookie if cookie is not None else c3
        popcorn = popcorn if popcorn is not None else p3
        if cookie is None or popcorn is None:
            c4, p4 = locate_boxes(AGENT, mw)
            cookie = cookie if cookie is not None else c4
            popcorn = popcorn if popcorn is not None else p4
    if cookie is None or popcorn is None:
        raise ValueError("could not localise both boxes")
    report["cookie_coarse"] = brief(cookie)
    report["popcorn_coarse"] = brief(popcorn)

    # ---- cookies
    report["phase"] = "cookies_pick"
    lin_move([cookie["cx"], cookie["cy"], cookie["top"] + ABOVE_VIEW], Q_DOWN, tol=0.015,
             step_len=0.12, step_ang=0.6)
    wc, wp = locate_boxes(WRIST, mw)
    if wc is not None and wp is not None:
        dc = math.hypot(wc["cx"] - cookie["cx"], wc["cy"] - cookie["cy"])
        dp = math.hypot(wp["cx"] - popcorn["cx"], wp["cy"] - popcorn["cy"])
        dcs = math.hypot(wc["cx"] - popcorn["cx"], wc["cy"] - popcorn["cy"])
        dps = math.hypot(wp["cx"] - cookie["cx"], wp["cy"] - cookie["cy"])
        note("wrist pair: cookie shift " + str(round(dc, 3)) + " popcorn shift " + str(round(dp, 3)) +
             " swapped shifts " + str(round(dcs, 3)) + "," + str(round(dps, 3)))
        if (dc < 0.05 and dp < 0.05) or (dcs < 0.05 and dps < 0.05):
            # the closer wrist view confirms (or corrects a swapped) assignment
            cookie = wc
            popcorn = wp
            report["cookie_wrist"] = brief(cookie)
            report["popcorn_wrist"] = brief(popcorn)
    target, grasp = pick_box(cookie, False, mw, "cookie")
    if STEPS[0] < 1100 and box_still_on_table(target, mw):
        note("cookies still on table: regrasp")
        gripper_open()
        target, grasp = pick_box(target, False, mw, "cookie_retry")
    report["phase"] = "cookies_insert"
    p, q = current_pose()
    lin_move([p[0], p[1], p[2]], Q_SIDE, tol=0.02, step_ang=0.55)   # rotate in place
    for i, off in enumerate(COOKIE_INSERT):
        last = i == len(COOKIE_INSERT) - 1
        lin_move(rel(mw, off), Q_SIDE, tol=0.01 if last else 0.02, step_len=0.09)
    gripper_open()
    report["steps_after_cookies"] = STEPS[0]
    for off in COOKIE_RETREAT:
        lin_move(rel(mw, off), Q_SIDE, tol=0.02, step_len=0.1)

    # ---- popcorn
    report["phase"] = "popcorn_pick"
    target, grasp = pick_box(popcorn, True, mw, "popcorn")
    if STEPS[0] < 1800 and box_still_on_table(target, mw):
        note("popcorn still on table: regrasp")
        gripper_open()
        target, grasp = pick_box(target, True, mw, "popcorn_retry")
    report["phase"] = "popcorn_insert"
    lin_move(rel(mw, POPCORN_STAGE), Q_DOWN, tol=0.02, step_len=0.1)
    p, q = current_pose()
    lin_move([p[0], p[1], p[2]], Q_SIDE, tol=0.02, step_ang=0.55)
    for i, off in enumerate(POPCORN_INSERT):
        last = i == len(POPCORN_INSERT) - 1
        lin_move(rel(mw, off), Q_SIDE, tol=0.01 if last else 0.02, step_len=0.08)
    report["phase"] = "done_holding_popcorn"


try:
    run_task()
    report["finished"] = True
except Exception as exc:
    if OVER in str(exc):
        report["finished"] = True
        report["ended"] = str(exc)
    else:
        report["finished"] = False
        report["error"] = str(exc)[:400]
        print("ERROR", exc)

report["steps_total"] = STEPS[0]
result = report

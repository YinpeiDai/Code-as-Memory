import math

# ButtonUnmaskSwap (RoboMME-Plus): many identical white containers drop onto coloured cubes and
# then wander over the table (sometimes forever, sometimes at double speed, sometimes behind a
# sliding occluder board in front of the front camera).  Remember which container covers each
# target cube, track all containers through the motion, press both buttons, then lift the
# containers hiding the requested cubes in the requested order.
#
# Strategy: keep the arm at its home pose (the wrist camera then sees the whole table top-down,
# unoccluded) while the containers move; press the buttons once they are still (or at a tick
# cap); pick each target.  If the containers never stop, pick with a closed-loop servo that
# follows the tracked target.

LOGS = []


def log(*parts):
    text = " ".join(str(p) for p in parts)
    print(text)
    if len(LOGS) < 900:
        LOGS.append(text)


report = {"stage": "start"}
S = {
    "tick": 0, "mode": None, "variant": None, "terminal": False, "grip": 1.0,
    "last_obs": -1000, "track_on": False, "obs_every": 2, "emb": None,
    "arm_mode": "joint_position", "dither": 1.0, "obs_count": 0,
}

# ----------------------------------------------------------------------------- utils


def quantile(values, fraction):
    ordered = sorted(values)
    if not ordered:
        return 0.0
    idx = int((len(ordered) - 1) * fraction)
    return ordered[idx]


def dist2(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )


def qrot(q, v):
    p = (0.0, v[0], v[1], v[2])
    qc = (q[0], -q[1], -q[2], -q[3])
    r = qmul(qmul(q, p), qc)
    return (r[1], r[2], r[3])


def qyaw(theta):
    return (math.cos(theta / 2.0), 0.0, 0.0, math.sin(theta / 2.0))


def is_terminal(res):
    flag = False
    for name in ("terminated", "truncated", "done"):
        try:
            if name == "terminated":
                v = res.terminated
            elif name == "truncated":
                v = res.truncated
            else:
                v = res.done
            if v is True or v == 1:
                flag = True
        except Exception:
            pass
    return flag


def steps_of(res, default):
    try:
        n = int(res.steps_executed)
        return n
    except Exception:
        return default


def note_result(res, default_steps):
    S["tick"] += steps_of(res, default_steps)
    if is_terminal(res):
        S["terminal"] = True
        log("TERMINAL flag seen at tick", S["tick"])


# ----------------------------------------------------------------------------- state

state0 = get_robot_state()
BASE = state0.base_frame
try:
    S["emb"] = state0.embodiment
except Exception:
    S["emb"] = None
Q_DOWN = tuple(float(v) for v in state0.end_effector_poses["primary"].quaternion_wxyz)
P_START = tuple(float(v) for v in state0.end_effector_poses["primary"].position)
HOME_Q = [float(v) for v in state0.joint_positions["primary"]]
FINGER_AXIS = qrot(Q_DOWN, (0.0, 1.0, 0.0))
ALPHA0 = math.atan2(FINGER_AXIS[1], FINGER_AXIS[0])
log("base", BASE, "emb", S["emb"], "q_down", Q_DOWN, "p_start", P_START)

language = ""
try:
    language = str(get_task_context().language)
except Exception as exc:
    log("no task context", exc)
report["language"] = language
log("language:", language)

COLOR_WORDS = ["red", "green", "blue", "yellow", "orange", "purple", "black", "white",
               "pink", "brown", "gray", "grey", "cyan", "violet", "magenta"]


def parse_targets(text):
    words = text.lower().replace(",", " ").replace(".", " ").split()
    found = []
    for i in range(len(words) - 2):
        if words[i] == "hiding" and words[i + 1] == "the":
            found.append(words[i + 2])
    if not found:
        # fallback: colour words in order of appearance after "pick"
        start = 0
        for i in range(len(words)):
            if words[i] == "pick":
                start = i
                break
        for w in words[start:]:
            if w in COLOR_WORDS:
                found.append(w)
    return found


TARGETS = parse_targets(language)
report["targets"] = TARGETS
log("targets", TARGETS)

try:
    meta = cam_robomme.get_controller_metadata()
    mtext = str(meta)
    log("controller meta:", mtext[:1500])
    if "joint_position" not in mtext:
        for cand in ("joint_positions", "absolute_joint_position", "joint_pos"):
            if cand in mtext:
                S["arm_mode"] = cand
                break
except Exception as exc:
    log("controller meta failed", exc)

try:
    tmeta = cam_robomme.get_task_metadata()
    log("task meta:", str(tmeta)[:800])
except Exception as exc:
    log("task meta failed", exc)

try:
    VIDEO = cam_robomme.get_conditioning_video()
    try:
        log("video len", len(VIDEO))
    except Exception:
        log("video type str", str(VIDEO)[:300])
except Exception as exc:
    log("conditioning video failed", exc)

# ----------------------------------------------------------------------------- low level motion


def cur_joints():
    st = get_robot_state()
    return [float(v) for v in st.joint_positions["primary"]]


def make_action(target, grip, variant):
    mode = S["arm_mode"]
    emb = S["emb"]
    if variant == 0:
        cmd = ArmCommand(mode, list(target), gripper_position=grip, embodiment=emb)
        return RobotAction(arms={"primary": cmd}, embodiment=emb)
    if variant == 1:
        cmd = ArmCommand(mode, list(target), gripper_position=grip, embodiment=emb)
        return RobotAction(arms={"primary": cmd})
    if variant == 2:
        cmd = ArmCommand(mode, list(target), gripper_position=grip)
        return RobotAction(arms={"primary": cmd}, embodiment=emb)
    if variant == 3:
        cmd = ArmCommand(mode, list(target), gripper_position=grip)
        return RobotAction(arms={"primary": cmd})
    cmd = ArmCommand(mode, list(target), grip)
    return RobotAction({"primary": cmd})


def step_ok(res):
    try:
        err = res.error
        if err is not None and str(err) not in ("", "None"):
            return False
    except Exception:
        pass
    try:
        if res.ok is False:
            return False
    except Exception:
        pass
    return True


def tick_once(target, grip):
    if S["terminal"]:
        return False
    S["last_target"] = list(target)
    if S["mode"] != "mtj":
        variants = [S["variant"]] if S["variant"] is not None else [0, 1, 2, 3, 4]
        for variant in variants:
            try:
                res = step(make_action(target, grip, variant))
            except Exception as exc:
                if S["variant"] is None:
                    log("step variant", variant, "raised", str(exc)[:200])
                    continue
                log("step raised", str(exc)[:200])
                S["raises"] = S.get("raises", 0) + 1
                if "terminat" in str(exc).lower() or "done" in str(exc).lower() or S["raises"] >= 3:
                    S["terminal"] = True
                return False
            if step_ok(res):
                S["raises"] = 0
                if S["variant"] is None:
                    log("step variant", variant, "accepted")
                S["variant"] = variant
                S["mode"] = "step"
                note_result(res, 1)
                return True
            if S["variant"] is None:
                try:
                    log("step variant", variant, "error", str(res.error)[:200])
                except Exception:
                    log("step variant", variant, "not ok")
                continue
            note_result(res, 1)
            return True
        if S["variant"] is None:
            log("all step variants failed; using move_to_joints servo")
            S["mode"] = "mtj"
    try:
        res = move_to_joints(list(target), tolerance=0.0005, max_steps=1)
        note_result(res, 1)
    except Exception as exc:
        log("move_to_joints raised", str(exc)[:200])
        return False
    return True


def maybe_observe():
    if S["track_on"] and S["tick"] - S["last_obs"] >= S["obs_every"]:
        S["last_obs"] = S["tick"]
        track_sample()


def run_joint_path(waypoints, grip, max_dq=0.035):
    """Interpolate through joint waypoints, one control tick at a time."""
    cur = cur_joints()
    for goal in waypoints:
        delta = max(abs(goal[i] - cur[i]) for i in range(len(goal)))
        n = max(1, int(math.ceil(delta / max_dq)))
        for k in range(1, n + 1):
            if S["terminal"]:
                return False
            target = [cur[i] + (goal[i] - cur[i]) * k / n for i in range(len(goal))]
            tick_once(target, grip)
            maybe_observe()
        cur = list(goal)
    return True


def settle(goal, grip, ticks=12, tol=0.012):
    for k in range(ticks):
        if S["terminal"]:
            return
        q = cur_joints()
        if max(abs(q[i] - goal[i]) for i in range(len(goal))) < tol:
            return
        tick_once(goal, grip)
        maybe_observe()


def hold(ticks, grip):
    goal = S.get("last_target") or cur_joints()
    for k in range(ticks):
        if S["terminal"]:
            return
        target = list(goal)
        if S["mode"] == "mtj":
            S["dither"] = -S["dither"]
            target[6] = target[6] + 0.003 * S["dither"]
        before = S["tick"]
        tick_once(target, grip)
        if S["tick"] == before:
            S["tick"] += 1
        maybe_observe()


def ik(pos, quat, seed):
    try:
        res = solve_ik(Pose(tuple(pos), tuple(quat), BASE), seed_joints=seed)
    except Exception as exc:
        log("solve_ik raised", str(exc)[:200])
        return None
    try:
        if not res.ok:
            return None
        return [float(v) for v in res.joint_positions]
    except Exception:
        return None


def ee_pos():
    st = get_robot_state()
    return tuple(float(v) for v in st.end_effector_poses["primary"].position)


def move_cart(target, quat, grip, lin_step=0.02, speed=0.010, settle_ticks=10):
    """Straight-line Cartesian move: IK every lin_step metres, <= speed metres per tick."""
    if S["terminal"]:
        return False
    start = ee_pos()
    length = math.sqrt(sum((target[i] - start[i]) ** 2 for i in range(3)))
    nseg = max(1, int(math.ceil(length / lin_step)))
    seed = cur_joints()
    waypoints = []
    for s in range(1, nseg + 1):
        f = s / float(nseg)
        p = [start[i] + (target[i] - start[i]) * f for i in range(3)]
        sol = ik(p, quat, seed)
        if sol is None:
            continue
        waypoints.append(sol)
        seed = sol
    if not waypoints:
        log("move_cart: IK failed everywhere for", target)
        return False
    last_ok = ik(target, quat, seed)
    if last_ok is None:
        log("move_cart: final IK failed for", target, "using last waypoint")
    per_seg_ticks = max(1, int(math.ceil((length / nseg) / speed)))
    cur = cur_joints()
    for goal in waypoints:
        delta = max(abs(goal[i] - cur[i]) for i in range(len(goal)))
        n = max(per_seg_ticks, int(math.ceil(delta / 0.035)))
        for k in range(1, n + 1):
            if S["terminal"]:
                return False
            tick_once([cur[i] + (goal[i] - cur[i]) * k / n for i in range(len(goal))], grip)
            maybe_observe()
        cur = list(goal)
    settle(waypoints[-1], grip, ticks=settle_ticks)
    return last_ok is not None


def go_home_joints(grip, max_dq=0.045):
    run_joint_path([HOME_Q], grip, max_dq=max_dq)
    settle(HOME_Q, grip, ticks=6)


def do_close():
    try:
        res = close_gripper()
        note_result(res, 10)
    except Exception as exc:
        log("close_gripper raised", str(exc)[:200])
    S["grip"] = 0.0


def do_open():
    try:
        res = open_gripper()
        note_result(res, 10)
    except Exception as exc:
        log("open_gripper raised", str(exc)[:200])
    S["grip"] = 1.0


# ----------------------------------------------------------------------------- perception


def seg_list(found):
    try:
        if not found.ok:
            return []
    except Exception:
        pass
    try:
        return list(found.segmentations)
    except Exception:
        pass
    try:
        return list(found.masks)
    except Exception:
        return []


def cand_score(cand):
    try:
        return float(cand.score)
    except Exception:
        return 0.0


def cloud_of(cand, cam, max_pts=1200):
    try:
        pc = mask_to_point_cloud(cand, cam, target_frame=BASE)
    except Exception as exc:
        log("mask_to_point_cloud raised", str(exc)[:160])
        return None, None
    try:
        pts = pc.points
        n = len(pts)
    except Exception:
        return None, None
    stride = max(1, n // max_pts)
    out = []
    for i in range(0, n, stride):
        p = pts[i]
        out.append((float(p[0]), float(p[1]), float(p[2])))
    cols = None
    try:
        cc = pc.colors
        if cc is not None and len(cc) == n:
            cols = []
            for i in range(0, n, stride):
                c = cc[i]
                cols.append((float(c[0]), float(c[1]), float(c[2])))
    except Exception:
        cols = None
    return out, cols


def segment(cam, prompt):
    try:
        return seg_list(segment_text(cam, prompt))
    except Exception as exc:
        log("segment_text raised", prompt, str(exc)[:160])
        return []


SCENE = {"table_z": None, "buttons": [], "cubes": {}, "ctop": None, "ctops": []}


def estimate_table_z():
    for cam in ("front", "wrist"):
        for prompt in ("table", "wooden table", "table surface"):
            cands = segment(cam, prompt)
            for cand in cands[:2]:
                pts, cols = cloud_of(cand, cam)
                if pts and len(pts) > 200:
                    z = quantile([p[2] for p in pts], 0.5)
                    log("table z from", cam, prompt, round(z, 4), "n", len(pts))
                    return z
    return None


def mean_rgb(cols):
    r = sum(c[0] for c in cols) / len(cols)
    g = sum(c[1] for c in cols) / len(cols)
    b = sum(c[2] for c in cols) / len(cols)
    scale = 255.0 if max(r, g, b) > 1.5 else 1.0
    return r / scale, g / scale, b / scale


def color_matches(cols, color):
    """True / False when the mean colour of the points clearly is / is not `color`; None if unknown."""
    if not cols:
        return None
    r, g, b = mean_rgb(cols)
    mx = max(r, g, b)
    mn = min(r, g, b)
    eps = 1e-6
    if color == "red":
        return r > 1.8 * max(g, b) and r > 0.25
    if color == "green":
        return g > 1.6 * max(r, b) and g > 0.2
    if color == "blue":
        return b > 1.6 * max(r, g) and b > 0.2
    if color == "yellow":
        return min(r, g) > 2.0 * b + eps and min(r, g) > 0.7 * max(r, g) and r > 0.3
    if color == "orange":
        return r > 0.35 and b < 0.45 * r and 0.3 * r < g < 0.8 * r
    if color in ("purple", "violet", "magenta"):
        return min(r, b) > 1.4 * g + eps and r > 0.2 and b > 0.2
    if color == "black":
        return mx < 0.25
    if color == "white":
        return mn > 0.6 and mx - mn < 0.15
    if color in ("gray", "grey"):
        return 0.25 < mn and mx < 0.75 and mx - mn < 0.1
    return None


def detect_cubes(cam, colors):
    found = {}
    for color in colors:
        best = None
        for prompt in (color + " cube", color + " block", color + " square"):
            cands = segment(cam, prompt)
            for cand in cands[:6]:
                pts, cols = cloud_of(cand, cam)
                if not pts or len(pts) < 4:
                    continue
                zs = [p[2] for p in pts]
                ztop = quantile(zs, 0.95)
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                cx = quantile(xs, 0.5)
                cy = quantile(ys, 0.5)
                spread = max(dist2((p[0], p[1]), (cx, cy)) for p in pts)
                if spread > 0.05:
                    continue
                if SCENE["table_z"] is not None:
                    rel = ztop - SCENE["table_z"]
                    if rel < 0.012 or rel > 0.065:
                        continue
                near_button = False
                for b in SCENE["buttons"]:
                    if dist2(b["xy"], (cx, cy)) < 0.035:
                        near_button = True
                if near_button:
                    continue
                cm = color_matches(cols, color)
                if cm is False:
                    continue
                score = cand_score(cand) + (0.5 if cm else 0.0)
                if best is None or score > best["score"]:
                    best = {"xy": (cx, cy), "ztop": ztop, "zlow": quantile(zs, 0.05),
                            "score": score, "n": len(pts), "colour_ok": cm, "cam": cam}
            if best is not None and best["score"] > 0.3:
                break
        if best is not None:
            found[color] = best
    names = sorted(found.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a = names[i]
            b = names[j]
            if a in found and b in found and dist2(found[a]["xy"], found[b]["xy"]) < 0.02:
                if found[a]["score"] >= found[b]["score"]:
                    found.pop(b)
                else:
                    found.pop(a)
    return found


def detect_buttons(cam):
    best = []
    for prompt in ("button", "white button", "push button", "gray button", "round button"):
        cands = segment(cam, prompt)
        got = []
        for cand in cands[:6]:
            pts, cols = cloud_of(cand, cam)
            if not pts or len(pts) < 8:
                continue
            zs = [p[2] for p in pts]
            ztop = quantile(zs, 0.97)
            cx = quantile([p[0] for p in pts], 0.5)
            cy = quantile([p[1] for p in pts], 0.5)
            spread = quantile([dist2((p[0], p[1]), (cx, cy)) for p in pts], 0.9)
            if spread > 0.06:
                continue
            if SCENE["table_z"] is not None:
                rel = ztop - SCENE["table_z"]
                if rel < 0.008 or rel > 0.06:
                    continue
            capz = ztop
            cap = [p for p in pts if p[2] > capz - 0.006]
            if len(cap) >= 3:
                cx = sum(p[0] for p in cap) / len(cap)
                cy = sum(p[1] for p in cap) / len(cap)
            dup = False
            for g in got:
                if dist2(g["xy"], (cx, cy)) < 0.04:
                    dup = True
            if not dup:
                got.append({"xy": (cx, cy), "top": capz, "score": cand_score(cand)})
        if len(got) >= 2:
            got = sorted(got, key=lambda g: -g["score"])[:2]
            return got
        if len(got) > len(best):
            best = got
    return best


def rect_angle(xy_points):
    """Edge direction (radians, in [0, pi/2)) of the min-area bounding rectangle."""
    if len(xy_points) < 5:
        return None
    cx = sum(p[0] for p in xy_points) / len(xy_points)
    cy = sum(p[1] for p in xy_points) / len(xy_points)
    pts = [(p[0] - cx, p[1] - cy) for p in xy_points]
    best = None
    for deg in range(0, 90, 3):
        t = math.radians(deg)
        c = math.cos(t)
        s = math.sin(t)
        us = [p[0] * c + p[1] * s for p in pts]
        vs = [-p[0] * s + p[1] * c for p in pts]
        area = (max(us) - min(us)) * (max(vs) - min(vs))
        if best is None or area < best[0]:
            best = (area, deg)
    center = best[1]
    for deg10 in range(center * 10 - 25, center * 10 + 26, 5):
        t = math.radians(deg10 / 10.0)
        c = math.cos(t)
        s = math.sin(t)
        us = [p[0] * c + p[1] * s for p in pts]
        vs = [-p[0] * s + p[1] * c for p in pts]
        area = (max(us) - min(us)) * (max(vs) - min(vs))
        if area < best[0]:
            best = (area, deg10 / 10.0)
    ang = math.radians(best[1])
    while ang < 0:
        ang += math.pi / 2
    while ang >= math.pi / 2:
        ang -= math.pi / 2
    return ang


CONT = {"prompt": None, "prompts": ["white box", "white container", "box", "container", "white cube"],
        "maxc": 18}


def container_dets_from(cands, cam, want_angle=False):
    dets = []
    tz = SCENE["table_z"]
    ctop = SCENE["ctop"]
    for cand in cands[:CONT["maxc"]]:
        pts, cols = cloud_of(cand, cam, max_pts=900)
        if not pts or len(pts) < 12:
            continue
        zs = [p[2] for p in pts]
        ztop = quantile(zs, 0.95)
        if tz is not None:
            rel = ztop - tz
            if rel < 0.05 or rel > 0.10:
                continue
        if ctop is not None and abs(ztop - ctop) > 0.015:
            continue
        top = [(p[0], p[1]) for p in pts if p[2] > ztop - 0.008]
        if len(top) < 6:
            continue
        cx = sum(p[0] for p in top) / len(top)
        cy = sum(p[1] for p in top) / len(top)
        spread = quantile([dist2(p, (cx, cy)) for p in top], 0.9)
        if spread > 0.045:
            continue
        near_button = False
        for b in SCENE["buttons"]:
            if dist2(b["xy"], (cx, cy)) < 0.05:
                near_button = True
        if near_button:
            continue
        dup = False
        for d in dets:
            if dist2(d["xy"], (cx, cy)) < 0.03:
                dup = True
        if dup:
            continue
        det = {"xy": (cx, cy), "top": ztop, "n": len(top), "score": cand_score(cand), "cam": cam}
        if want_angle:
            det["angle"] = rect_angle(top)
        dets.append(det)
    return dets


def choose_container_prompt():
    best = None
    for prompt in CONT["prompts"]:
        total = 0
        for cam in ("wrist", "front"):
            dets = container_dets_from(segment(cam, prompt), cam, False)
            total += len(dets)
        log("container prompt", prompt, "->", total)
        if best is None or total > best[1]:
            best = (prompt, total)
    if best is not None and best[1] >= 2:
        CONT["prompt"] = best[0]
        log("container prompt chosen:", best[0])
        return True
    return False


def detect_cam(cam, want_angle=False):
    prompt = CONT["prompt"] or CONT["prompts"][0]
    return container_dets_from(segment(cam, prompt), cam, want_angle)


def detect_all(want_angle=False, cams=("wrist", "front")):
    per = []
    raw = []
    wrist_w = 1.0
    tz = SCENE["table_z"]
    if tz is not None:
        wrist_w = 3.0 if ee_pos()[2] - tz > 0.35 else 0.7
    for cam in cams:
        d = detect_cam(cam, want_angle)
        raw.extend(d)
        w = wrist_w if cam == "wrist" else 1.0
        per.append([(x["xy"][0], x["xy"][1], w * float(min(x["n"], 60))) for x in d])
    return per, raw


# >>> TRACKER (pure python; shared verbatim with the offline replay in debug/scripts/replay.py)
# Multi-target tracker for N identical containers wandering on the table.  Each update takes the
# merged container detections (x, y) of one observation tick and solves a gated optimal
# assignment (Hungarian) between tracks and detections; unmatched tracks coast on their velocity.

TRK = {"tracks": [], "vmax": 0.009, "lo": None, "hi": None, "updates": 0, "last_tick": None,
       "still_since": None, "sig_rate": 0.0045, "pair_cost": 6.0, "max_speed_hist": []}


def hungarian(cost):
    """Min-cost perfect assignment on a square matrix.  Returns col index for each row."""
    n = len(cost)
    INF = float("inf")
    u = [0.0] * (n + 1)
    v = [0.0] * (n + 1)
    p = [0] * (n + 1)
    way = [0] * (n + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [INF] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = INF
            j1 = 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    ans = [0] * n
    for j in range(1, n + 1):
        if p[j] > 0:
            ans[p[j] - 1] = j - 1
    return ans


def trk_extend_bounds(xy):
    if TRK["lo"] is None:
        TRK["lo"] = [xy[0], xy[1]]
        TRK["hi"] = [xy[0], xy[1]]
        return
    for k in range(2):
        TRK["lo"][k] = min(TRK["lo"][k], xy[k])
        TRK["hi"][k] = max(TRK["hi"][k], xy[k])


def trk_init(dets, tick):
    TRK["tracks"] = []
    for i in range(len(dets)):
        d = dets[i]
        TRK["tracks"].append({"id": i, "pos": (d[0], d[1]), "vel": (0.0, 0.0), "seen": tick,
                              "hits": 1, "held": False, "lost_max": 0})
        trk_extend_bounds(d)
    TRK["last_tick"] = tick


def trk_predict(t, tick, horizon=20):
    if t["held"]:
        return t["pos"]
    dt = tick - t["seen"]
    k = min(dt, horizon)
    x = t["pos"][0] + t["vel"][0] * k
    y = t["pos"][1] + t["vel"][1] * k
    if TRK["lo"] is not None:
        m = 0.02
        x = min(max(x, TRK["lo"][0] - m), TRK["hi"][0] + m)
        y = min(max(y, TRK["lo"][1] - m), TRK["hi"][1] + m)
    return (x, y)


def trk_sigma(t, tick):
    dt = max(1, tick - t["seen"])
    return 0.008 + TRK["sig_rate"] * min(dt, 45)


def trk_update(dets, tick):
    """dets: list of (x, y).  Returns number of matched tracks."""
    TRK["updates"] += 1
    act = [t for t in TRK["tracks"] if not t["held"]]
    nt = len(act)
    nd = len(dets)
    if nt == 0:
        return 0
    BIG = 1e6
    n = nt + nd
    cost = [[BIG] * n for _ in range(n)]
    preds = [trk_predict(t, tick) for t in act]
    sigs = [trk_sigma(t, tick) for t in act]
    half = TRK["pair_cost"] / 2.0
    for i in range(nt):
        px, py = preds[i]
        sg = sigs[i]
        for j in range(nd):
            d = math.hypot(dets[j][0] - px, dets[j][1] - py)
            if d < min(3.0 * sg, 0.30):
                cost[i][j] = 0.5 * (d / sg) ** 2 + math.log(sg / 0.008)
        cost[i][nd + i] = half
    for j in range(nd):
        cost[nt + j][j] = half
        for k in range(nt):
            cost[nt + j][nd + k] = 0.0
    assign = hungarian(cost)
    matched = 0
    speeds = []
    for i in range(nt):
        j = assign[i]
        t = act[i]
        if j < nd and cost[i][j] < BIG:
            d = dets[j]
            dt = max(1, tick - t["seen"])
            vx = (d[0] - t["pos"][0]) / dt
            vy = (d[1] - t["pos"][1]) / dt
            if dt <= 6:
                vx = 0.5 * t["vel"][0] + 0.5 * vx
                vy = 0.5 * t["vel"][1] + 0.5 * vy
            else:
                vx *= 0.5
                vy *= 0.5
            sp = math.hypot(vx, vy)
            if sp > TRK["vmax"]:
                vx *= TRK["vmax"] / sp
                vy *= TRK["vmax"] / sp
            t["lost_max"] = max(t["lost_max"], tick - t["seen"])
            t["vel"] = (vx, vy)
            t["pos"] = (d[0], d[1])
            t["seen"] = tick
            t["hits"] += 1
            trk_extend_bounds(d)
            matched += 1
            if dt <= 6:
                speeds.append(math.hypot(vx, vy))
    # stillness bookkeeping: all recently seen tracks slow
    if speeds:
        ms = max(speeds)
        TRK["max_speed_hist"].append((tick, ms, len(speeds)))
        if len(TRK["max_speed_hist"]) > 400:
            TRK["max_speed_hist"] = TRK["max_speed_hist"][-400:]
        if ms < 0.0012 and len(speeds) >= max(2, nt // 2):
            if TRK["still_since"] is None:
                TRK["still_since"] = tick
        else:
            TRK["still_since"] = None
    TRK["last_tick"] = tick
    return matched


def merge_dets(lists, radius=0.03):
    """Merge detections of several cameras: [(x, y, weight), ...] -> [(x, y)]."""
    out = []
    for lst in lists:
        for d in lst:
            best = None
            for o in out:
                dd = math.hypot(o[0] - d[0], o[1] - d[1])
                if dd < radius and (best is None or dd < best[0]):
                    best = (dd, o)
            if best is None:
                out.append([d[0], d[1], d[2]])
            else:
                o = best[1]
                w = o[2] + d[2]
                o[0] = (o[0] * o[2] + d[0] * d[2]) / w
                o[1] = (o[1] * o[2] + d[1] * d[2]) / w
                o[2] = w
    return [(o[0], o[1]) for o in out]
# <<< TRACKER


# ----------------------------------------------------------------------------- tracking glue


def track_sample():
    if not TRK["tracks"]:
        return
    cams = ("wrist", "front")
    tz = SCENE["table_z"]
    if tz is not None and ee_pos()[2] - tz > 0.35 and S["obs_count"] % 2 == 1:
        cams = ("wrist",)
    per, raw = detect_all(False, cams=cams)
    for d in raw:
        if len(SCENE["ctops"]) < 600:
            SCENE["ctops"].append(d["top"])
    dets = merge_dets(per)
    if any(t["held"] for t in TRK["tracks"]):
        # the container in the gripper passes through the detection band while lifted or lowered
        e = ee_pos()
        dets = [d for d in dets if dist2(d, e) > 0.045]
    matched = trk_update(dets, S["tick"])
    S["obs_count"] += 1
    if S["obs_count"] % 15 == 1:
        log("obs tick", S["tick"], "dets", len(dets), "per cam", [len(p) for p in per], "matched", matched,
            "of", len([t for t in TRK["tracks"] if not t["held"]]), "still_since", TRK["still_since"])


def is_still(min_ticks):
    s = TRK["still_since"]
    return s is not None and S["tick"] - s >= min_ticks


def measured_top():
    if SCENE["ctop"] is not None:
        return SCENE["ctop"]
    if SCENE["ctops"]:
        return quantile(SCENE["ctops"], 0.5)
    return SCENE["table_z"] + 0.073 if SCENE["table_z"] is not None else ee_pos()[2] - 0.4


def grasp_quat(angle):
    if angle is None:
        return Q_DOWN
    theta = angle - ALPHA0
    theta = theta - (math.pi / 2) * math.floor((theta + math.pi / 4) / (math.pi / 2))
    return qmul(qyaw(theta), Q_DOWN)


def fresh_container_near(xy, radius=0.05, cams=("wrist", "front")):
    per, raw = detect_all(True, cams=cams)
    best = None
    for d in raw:
        dd = dist2(d["xy"], xy)
        if dd < radius:
            # prefer the wrist (top-down) view for the angle at equal distance
            key = dd - (0.01 if d["cam"] == "wrist" else 0.0)
            if best is None or key < best[0]:
                best = (key, d)
    return best[1] if best else None


PALETTE = ["red", "green", "blue", "yellow", "orange", "purple", "black", "white"]


def revealed_check(color, xy):
    """After a lift: is the requested cube visible where the container stood?"""
    own = 0.0
    other = []
    tz = SCENE["table_z"]
    for cam in ("front", "wrist"):
        for prompt in (color + " cube", "cube"):
            for cand in segment(cam, prompt)[:6]:
                pts, cols = cloud_of(cand, cam, max_pts=400)
                if not pts:
                    continue
                cx = quantile([p[0] for p in pts], 0.5)
                cy = quantile([p[1] for p in pts], 0.5)
                if dist2((cx, cy), xy) > 0.045:
                    continue
                ztop = quantile([p[2] for p in pts], 0.95)
                if tz is not None and (ztop - tz > 0.06 or ztop - tz < 0.008):
                    continue
                cm = color_matches(cols, color)
                if cm:
                    own = max(own, cand_score(cand) + 0.3)
                elif cm is False and cand_score(cand) >= 0.4:
                    for c in PALETTE:
                        if c != color and color_matches(cols, c):
                            other.append((c, round(cand_score(cand), 3)))
                            break
        if own > 0.3:
            break
    verdict = "own" if own > 0.3 else ("other" if other else "unknown")
    log("revealed check", color, "at", (round(xy[0], 3), round(xy[1], 3)), "own", round(own, 3), "other", other[:4],
        "->", verdict)
    return verdict


# ----------------------------------------------------------------------------- static pick (v00 path)


def approach_and_lift(xy, top, angle):
    quat = grasp_quat(angle)
    above = (xy[0], xy[1], top + 0.08)
    grasp_z = top - 0.012
    lift_z = (SCENE["table_z"] + 0.20) if SCENE["table_z"] is not None else top + 0.125
    if S["grip"] < 0.5:
        do_open()
    move_cart(above, quat, 1.0, speed=0.012)
    move_cart((xy[0], xy[1], grasp_z), quat, 1.0, lin_step=0.01, speed=0.006, settle_ticks=15)
    do_close()
    move_cart((xy[0], xy[1], lift_z), quat, 0.0, speed=0.008)
    hold(6, 0.0)
    return quat, grasp_z


def put_back(xy, top, quat):
    move_cart((xy[0], xy[1], top - 0.006), quat, 0.0, lin_step=0.01, speed=0.006)
    do_open()
    move_cart((xy[0], xy[1], top + 0.08), quat, 1.0, speed=0.010)


def static_pick(ti):
    tr = TRK["tracks"][ti]
    xy = tr["pos"]
    top_guess = measured_top()
    info = {"mode": "static", "track": ti, "slot": (round(xy[0], 4), round(xy[1], 4))}
    det = fresh_container_near(xy)
    if det is not None:
        xy = det["xy"]
        top = det["top"]
        angle = det.get("angle")
    else:
        top = top_guess
        angle = None
        log("pick: no fresh detection near", xy, "using tracked position")
    info["xy"] = xy
    info["top"] = top
    info["angle"] = angle
    attempts = 0
    quat = Q_DOWN
    while attempts < 2 and not S["terminal"]:
        attempts += 1
        quat, grasp_z = approach_and_lift(xy, top, angle)
        if S["terminal"]:
            break
        still = fresh_container_near(xy, radius=0.035)
        info["lift_verified_" + str(attempts)] = still is None
        if still is None:
            break
        log("container still on table after lift attempt", attempts, "at", still["xy"])
        do_open()
        move_cart((xy[0], xy[1], top + 0.10), quat, 1.0, speed=0.010)
        xy = still["xy"]
        top = still["top"]
        angle = still.get("angle", angle)
        info["xy"] = xy
    info["quat"] = quat
    info["lifted"] = bool(info.get("lift_verified_1") or info.get("lift_verified_2"))
    tr["held"] = True
    return info


def static_put_back(ti, info):
    put_back(info["xy"], info["top"], info["quat"])
    tr = TRK["tracks"][ti]
    tr["held"] = False
    tr["pos"] = (info["xy"][0], info["xy"][1])
    tr["vel"] = (0.0, 0.0)
    tr["seen"] = S["tick"]


# ----------------------------------------------------------------------------- dynamic pick (servo)

OBS_RISE = 0.40


def servo(goal_fn, quat, grip, max_lin=0.015, max_ticks=150, done_fn=None, max_dq=0.08):
    c = list(ee_pos())
    last_q = cur_joints()
    for k in range(max_ticks):
        if S["terminal"]:
            return False
        g = goal_fn()
        d = [g[i] - c[i] for i in range(3)]
        L = math.sqrt(d[0] ** 2 + d[1] ** 2 + d[2] ** 2)
        if L > max_lin:
            c = [c[i] + d[i] * max_lin / L for i in range(3)]
        else:
            c = [g[0], g[1], g[2]]
        sol = ik(c, quat, last_q)
        if sol is None:
            S["servo_ik_fail"] = S.get("servo_ik_fail", 0) + 1
            hold(1, grip)
            continue
        dq = max(abs(sol[i] - last_q[i]) for i in range(len(sol)))
        if dq > max_dq:
            f = max_dq / dq
            sol = [last_q[i] + (sol[i] - last_q[i]) * f for i in range(len(sol))]
        tick_once(sol, grip)
        last_q = sol
        maybe_observe()
        if done_fn is not None:
            p = ee_pos()
            if done_fn(p, g, c):
                return True
    return False


def dyn_pick(ti):
    T = TRK["tracks"][ti]
    top = measured_top()
    tz = SCENE["table_z"] if SCENE["table_z"] is not None else top - 0.073
    hover_z = top + 0.10
    grasp_z = top - 0.012
    lift_z = tz + 0.20
    info = {"mode": "dynamic", "track": ti}
    S["obs_every"] = 2
    if S["grip"] < 0.5:
        do_open()
    quat = Q_DOWN

    def goal_hover():
        p = trk_predict(T, S["tick"] + 3)
        return (p[0], p[1], hover_z)

    def near_hover(p, g, c):
        return dist2(p, g) < 0.012 and abs(p[2] - g[2]) < 0.015

    ok = servo(goal_hover, quat, 1.0, max_lin=0.015, max_ticks=110, done_fn=near_hover)
    info["hover_ok"] = ok
    pred = trk_predict(T, S["tick"])
    det = fresh_container_near(pred, radius=0.045, cams=("wrist",))
    if det is not None and det.get("angle") is not None:
        quat = grasp_quat(det["angle"])
        info["angle"] = round(det["angle"], 3)
    servo(goal_hover, quat, 1.0, max_lin=0.015, max_ticks=14, done_fn=near_hover)
    zc = [ee_pos()[2]]

    def goal_desc():
        zc[0] = max(grasp_z, zc[0] - 0.007)
        p = trk_predict(T, S["tick"] + 2)
        return (p[0], p[1], zc[0])

    def at_bottom(p, g, c):
        return zc[0] <= grasp_z + 1e-6 and abs(p[2] - grasp_z) < 0.006 and dist2(p, g) < 0.008

    ok = servo(goal_desc, quat, 1.0, max_lin=0.012, max_ticks=70, done_fn=at_bottom)
    info["descend_ok"] = ok
    p = ee_pos()
    info["grasp_xy"] = (round(p[0], 4), round(p[1], 4))
    info["track_pred_at_grasp"] = [round(v, 4) for v in trk_predict(T, S["tick"])]
    # close while still following the target for a few ticks, then confirm the close
    def goal_hold():
        q = trk_predict(T, S["tick"] + 1)
        return (q[0], q[1], grasp_z)

    servo(goal_hold, quat, 0.0, max_lin=0.006, max_ticks=6, done_fn=None)
    do_close()
    T["held"] = True
    p = ee_pos()
    x0, y0 = p[0], p[1]

    def goal_lift():
        return (x0, y0, lift_z)

    def at_lift(p, g, c):
        return abs(p[2] - lift_z) < 0.015

    servo(goal_lift, quat, 0.0, max_lin=0.010, max_ticks=40, done_fn=at_lift)
    hold(4, 0.0)
    info["xy"] = (x0, y0)
    info["top"] = top
    info["quat"] = quat
    still = fresh_container_near((x0, y0), radius=0.045)
    info["lifted"] = still is None
    if still is not None:
        info["left_on_table_at"] = (round(still["xy"][0], 4), round(still["xy"][1], 4))
    return info


def dyn_pick_retry(ti):
    info = dyn_pick(ti)
    if S["terminal"] or info.get("lifted"):
        return info
    log("dynamic grasp seems to have missed; container still near", info.get("left_on_table_at"))
    do_open()
    T = TRK["tracks"][ti]
    T["held"] = False
    if info.get("left_on_table_at") is not None:
        T["pos"] = info["left_on_table_at"]
        T["vel"] = (0.0, 0.0)
        T["seen"] = S["tick"]
    info2 = dyn_pick(ti)
    info2["first_attempt"] = {k: info[k] for k in info if k != "quat"}
    return info2


def dyn_put_back(ti, info):
    x0, y0 = info["xy"]
    top = info["top"]
    quat = info["quat"]
    # wait until no other container is about to pass under the held one
    for k in range(20):
        if S["terminal"]:
            return
        clear = True
        for t in TRK["tracks"]:
            if t["held"]:
                continue
            if dist2(trk_predict(t, S["tick"] + 15), (x0, y0)) < 0.075 or dist2(trk_predict(t, S["tick"]), (x0, y0)) < 0.075:
                clear = False
        if clear:
            break
        hold(2, 0.0)

    def goal_down():
        return (x0, y0, top - 0.006)

    def at_down(p, g, c):
        return abs(p[2] - g[2]) < 0.006

    servo(goal_down, quat, 0.0, max_lin=0.008, max_ticks=50, done_fn=at_down)
    do_open()
    T = TRK["tracks"][ti]
    T["held"] = False
    p = ee_pos()
    T["pos"] = (p[0], p[1])
    T["vel"] = (0.0, 0.0)
    T["seen"] = S["tick"]

    def goal_up():
        return (x0, y0, top + 0.10)

    def at_up(p, g, c):
        return abs(p[2] - g[2]) < 0.015

    servo(goal_up, quat, 1.0, max_lin=0.012, max_ticks=30, done_fn=at_up)
    # rise to an observation height so the wrist camera sees the whole table again
    tz = SCENE["table_z"] if SCENE["table_z"] is not None else top - 0.073
    obs_z = tz + OBS_RISE

    def goal_obs():
        return (x0 * 0.5, y0 * 0.5, obs_z)

    servo(goal_obs, Q_DOWN, 1.0, max_lin=0.016, max_ticks=40, done_fn=at_up)
    hold(4, 1.0)


# ----------------------------------------------------------------------------- program

try:
    # ---- tick 0: memorise the scene before the containers drop
    SCENE["table_z"] = estimate_table_z()
    SCENE["buttons"] = detect_buttons("front")
    if len(SCENE["buttons"]) < 2:
        log("front camera found", len(SCENE["buttons"]), "buttons; trying wrist")
        wb = detect_buttons("wrist")
        if len(wb) > len(SCENE["buttons"]):
            SCENE["buttons"] = wb
    report["buttons"] = [[round(b["xy"][0], 3), round(b["xy"][1], 3), round(b["top"], 3)] for b in SCENE["buttons"]]
    log("buttons", report["buttons"], "table_z", SCENE["table_z"])

    want = []
    for c in TARGETS:
        if c not in want:
            want.append(c)
    SCENE["cubes"] = detect_cubes("wrist", want)
    missing = [c for c in want if c not in SCENE["cubes"]]
    if missing:
        more = detect_cubes("front", missing)
        for k in more:
            SCENE["cubes"][k] = more[k]
    if SCENE["cubes"]:
        cube_low = quantile([c["zlow"] for c in SCENE["cubes"].values()], 0.5)
        if SCENE["table_z"] is None or abs(cube_low - SCENE["table_z"]) > 0.03:
            log("table z from cubes", cube_low, "segmentation gave", SCENE["table_z"])
            SCENE["table_z"] = cube_low
    for k in SCENE["cubes"]:
        c = SCENE["cubes"][k]
        log("cube", k, "xy", (round(c["xy"][0], 3), round(c["xy"][1], 3)), "ztop", round(c["ztop"], 3),
            "score", round(c["score"], 3), "colour_ok", c["colour_ok"], "cam", c["cam"])
    report["cubes"] = {k: [round(SCENE["cubes"][k]["xy"][0], 3), round(SCENE["cubes"][k]["xy"][1], 3)] for k in SCENE["cubes"]}
    report["table_z"] = SCENE["table_z"]

    # ---- wait at home for the containers to appear
    report["stage"] = "await_containers"
    first = None
    guard = 0
    while not S["terminal"] and S["tick"] < 45 and guard < 60:
        guard += 1
        hold(1, 1.0)
        hit = False
        for prompt in CONT["prompts"]:
            dets = container_dets_from(segment("wrist", prompt), "wrist", False)
            if len(dets) < 2 and S["tick"] % 3 == 0:
                dets = container_dets_from(segment("front", prompt), "front", False)
            if len(dets) >= 2:
                hit = True
                break
        if hit:
            first = S["tick"]
            break
    log("containers first seen at tick", first)
    choose_container_prompt()
    per, raw = detect_all(False)
    init = merge_dets(per)
    init_tick = S["tick"]
    init_raw = raw
    for k in range(3):
        if S["terminal"]:
            break
        hold(1, 1.0)
        per2, raw2 = detect_all(False)
        m2 = merge_dets(per2)
        if len(m2) > len(init):
            init = m2
            init_tick = S["tick"]
            init_raw = raw2
    tops = [d["top"] for d in init_raw]
    if tops:
        SCENE["ctop"] = quantile(tops, 0.5)
    trk_init(init, init_tick)
    log("tracker init tick", init_tick, "n", len(init), "ctop", SCENE["ctop"],
        "pos", [(round(d[0], 3), round(d[1], 3)) for d in init])
    report["n_containers"] = len(init)
    report["init_tick"] = init_tick

    mapping = {}
    for color in SCENE["cubes"]:
        cxy = SCENE["cubes"][color]["xy"]
        if not TRK["tracks"]:
            break
        bi = min(range(len(TRK["tracks"])), key=lambda i: dist2(TRK["tracks"][i]["pos"], cxy))
        dd = dist2(TRK["tracks"][bi]["pos"], cxy)
        log("cube", color, "-> track", bi, "d", round(dd, 3))
        if dd < 0.06:
            if bi in mapping.values():
                other = [c for c in mapping if mapping[c] == bi][0]
                if dist2(TRK["tracks"][bi]["pos"], SCENE["cubes"][other]["xy"]) > dd:
                    mapping.pop(other)
                    mapping[color] = bi
            else:
                mapping[color] = bi
    report["mapping"] = dict(mapping)

    # ---- observe the motion from home until the containers are still (or a cap)
    report["stage"] = "observe"
    S["track_on"] = True
    S["obs_every"] = 2
    S["last_obs"] = S["tick"]
    CAP = 300
    guard = 0
    while not S["terminal"] and guard < 400:
        guard += 1
        if S["tick"] >= 40 and is_still(10):
            break
        if S["tick"] >= CAP:
            break
        hold(2, 1.0)
    still_before = is_still(10)
    report["still_before_press"] = still_before
    report["tick_before_press"] = S["tick"]
    log("observation done at tick", S["tick"], "still", still_before)

    # ---- press both buttons (tracking continues)
    report["stage"] = "buttons"
    do_close()
    buttons = sorted(SCENE["buttons"], key=lambda b: -b["xy"][1])
    tz = SCENE["table_z"]
    if tz is None:
        tz = min(b["top"] for b in SCENE["buttons"]) if SCENE["buttons"] else ee_pos()[2] - 0.5
    for bi in range(len(buttons)):
        if S["terminal"]:
            break
        b = buttons[bi]
        hover = (b["xy"][0], b["xy"][1], tz + 0.11)
        move_cart(hover, Q_DOWN, 0.0, speed=0.016, settle_ticks=4)
        move_cart((b["xy"][0], b["xy"][1], b["top"] + 0.01), Q_DOWN, 0.0, lin_step=0.02, speed=0.010, settle_ticks=3)
        move_cart((b["xy"][0], b["xy"][1], b["top"] - 0.03), Q_DOWN, 0.0, lin_step=0.01, speed=0.005, settle_ticks=6)
        hold(4, 0.0)
        move_cart(hover, Q_DOWN, 0.0, speed=0.014, settle_ticks=3)
        log("pressed button", bi, "tick", S["tick"])
    report["buttons_done_tick"] = S["tick"]

    # ---- back home, re-observe
    report["stage"] = "reobserve"
    go_home_joints(0.0)
    back = S["tick"]
    cap2 = back + (50 if still_before else 36)
    guard = 0
    while not S["terminal"] and guard < 200:
        guard += 1
        if is_still(8):
            break
        if S["tick"] >= cap2:
            break
        hold(2, 0.0)
    mode = "static" if is_still(8) else "dynamic"
    report["pick_mode"] = mode
    log("pick mode", mode, "tick", S["tick"])
    if mode == "static":
        S["track_on"] = False

    # ---- pick the containers
    report["stage"] = "picking"
    picks = []
    used = set()
    for ti_idx in range(len(TARGETS)):
        if S["terminal"]:
            break
        color = TARGETS[ti_idx]
        last = ti_idx == len(TARGETS) - 1
        if color in mapping and mapping[color] not in used:
            tid = mapping[color]
        else:
            known = set(mapping.values())
            options = [i for i in range(len(TRK["tracks"])) if i not in used and i not in known]
            if not options:
                options = [i for i in range(len(TRK["tracks"])) if i not in used]
            if not options:
                log("no container left for", color)
                break
            tid = options[0]
            log("colour", color, "not mapped; guessing track", tid)
        tries = 0
        while tries < 2 and not S["terminal"]:
            tries += 1
            used.add(tid)
            if mode == "static":
                info = static_pick(tid)
            else:
                info = dyn_pick_retry(tid)
            info["color"] = color
            info["try"] = tries
            picks.append(info)
            log("pick", {k: info[k] for k in info if k != "quat"})
            if S["terminal"]:
                break
            verdict = revealed_check(color, info["xy"]) if info.get("lifted") else "unknown"
            info["verdict"] = verdict
            if S["terminal"]:
                break
            if verdict == "other" and tries < 2:
                # wrong container: put it back and try the most plausible alternative
                if mode == "static":
                    static_put_back(tid, info)
                else:
                    dyn_put_back(tid, info)
                known = set(mapping.values())
                cands = [i for i in range(len(TRK["tracks"])) if i not in used and i not in known]
                if not cands:
                    cands = [i for i in range(len(TRK["tracks"])) if i not in used]
                if not cands:
                    break
                ref = info["xy"]
                cands = sorted(cands, key=lambda i: dist2(trk_predict(TRK["tracks"][i], S["tick"]), ref)
                               - 0.001 * TRK["tracks"][i]["lost_max"])
                tid = cands[0]
                log("retrying", color, "with track", tid)
                continue
            if not last:
                if mode == "static":
                    static_put_back(tid, info)
                else:
                    dyn_put_back(tid, info)
            break
    report["picks"] = [{k: (v if k != "quat" else None) for k, v in p.items()} for p in picks]

    if not S["terminal"] and TARGETS and picks:
        hold(20, 0.0)
    report["stage"] = "done"
except Exception as exc:
    report["error"] = str(exc)[:500]
    log("program exception:", str(exc)[:500])

report["ticks"] = S["tick"]
report["terminal"] = S["terminal"]
report["step_mode"] = S["mode"]
report["step_variant"] = S["variant"]
report["tracker"] = {"n": len(TRK["tracks"]), "updates": TRK["updates"],
                     "lost_max": [t["lost_max"] for t in TRK["tracks"]]}
report["log_tail"] = LOGS[-120:]
result = report

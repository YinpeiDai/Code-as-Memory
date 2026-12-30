import math

# T11 CookiesTopButterMiddle - v00_initial
# Goal (read at runtime): put cookies into the top drawer, then butter into the middle drawer.
# Sequence: open top drawer -> cookies in -> close top drawer -> open middle drawer -> butter in.
# Every object / handle position and every approach direction comes from perception at runtime;
# constants are only generic relative offsets (stand-offs, pull length, release clearances).

LOG = []


def log(*parts):
    text = " ".join([str(p) for p in parts])
    print(text)
    LOG.append(text)


def r3(v):
    return [round(float(x), 3) for x in v]


report = {"version": "v00_initial"}

# ---------------------------------------------------------------- setup
ctx = get_task_context()
try:
    report["task"] = str(ctx.language)
except Exception:
    report["task"] = "unknown"
log("task:", report["task"])

state0 = get_robot_state()
BASE = state0.base_frame
log("base frame:", BASE)
try:
    home_pose = state0.end_effector_poses["primary"]
    log("home eef:", r3(home_pose.position), r3(home_pose.quaternion_wxyz))
except Exception as exc:
    log("home eef read failed", exc)
try:
    log("grippers:", str(state0.gripper_positions))
except Exception:
    pass
try:
    meta = cam_robomemarena.get_controller_metadata()
    log("controller metadata:", str(meta)[:1200])
except Exception as exc:
    log("controller metadata failed", exc)

# Generic relative offsets (tuned on demonstrations; no world coordinates).
HANDLE_GRASP_IN = 0.005      # grasp slightly deeper (along the approach) than the handle-cloud median
HANDLE_GRASP_DZ = -0.004
PREGRASP_BACKOFF = 0.10      # stand-off in front of a handle
PULL_DIST = 0.23             # drawer pull length
PULL_SEGMENTS = 2
RETREAT = 0.07
COOKIE_DROP_IN = 0.14        # drop point, measured from the opened handle into the drawer
BUTTER_DROP_IN = 0.13
COOKIE_RELEASE_DZ = 0.06     # release height above the (closed) top handle
BUTTER_RELEASE_DZ = 0.09     # release height above the (closed) middle handle
TRANSIT_DZ = 0.16            # transit height above the top handle
GRASP_BELOW_TOP = 0.012      # grasp depth below the observed object top
GRASP_ABOVE_TABLE = 0.003
PRE_GRASP_DZ = 0.12
LIFT_DZ = 0.20
SNAP_DEG = 12.0              # snap estimated yaws to a base axis when this close to it

STEPS = {"total": 0}
TERMINATED = {"flag": False}
CUROBO = MotionStrategy(trajectory_planner="curobo")
RS = math.sqrt(0.5)


# ---------------------------------------------------------------- orientation helpers
def q_mul(a, b):
    return (a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
            a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
            a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
            a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0])


def q_yaw(psi):
    return (math.cos(psi / 2.0), 0.0, 0.0, math.sin(psi / 2.0))


def q_down(psi):
    """Top-down grasp; fingers close along the horizontal direction (sin psi, -cos psi)."""
    return q_mul(q_yaw(psi), (0.0, 1.0, 0.0, 0.0))


def q_forward(approach):
    """Horizontal grasp with tool z along `approach` (unit xy) and fingers closing vertically."""
    phi = math.atan2(-approach[0], approach[1])
    return q_mul(q_yaw(phi), (RS, -RS, 0.0, 0.0))


def snap_angle(a, period):
    """Snap an angle (radians) to the nearest multiple of `period` when within SNAP_DEG."""
    k = round(a / period)
    if abs(a - k * period) < math.radians(SNAP_DEG):
        return k * period
    return a


def principal_angle(points_xy):
    if len(points_xy) < 3:
        return 0.0
    mx = sum([p[0] for p in points_xy]) / len(points_xy)
    my = sum([p[1] for p in points_xy]) / len(points_xy)
    sxx = sum([(p[0] - mx) ** 2 for p in points_xy])
    syy = sum([(p[1] - my) ** 2 for p in points_xy])
    sxy = sum([(p[0] - mx) * (p[1] - my) for p in points_xy])
    return 0.5 * math.atan2(2.0 * sxy, sxx - syy)


# ---------------------------------------------------------------- motion helpers
def count(res, label):
    n = 0
    try:
        n = int(res.steps_executed)
    except Exception:
        n = 0
    STEPS["total"] += n
    ok = False
    try:
        ok = bool(res.ok)
    except Exception:
        ok = False
    status = ""
    try:
        status = str(res.status)
    except Exception:
        status = ""
    err = ""
    if not ok:
        try:
            err = str(res.error)[:300]
        except Exception:
            err = ""
    term = False
    try:
        term = bool(res.terminated)
    except Exception:
        term = False
    try:
        term = term or bool(res.truncated)
    except Exception:
        pass
    if term:
        TERMINATED["flag"] = True
    log("[%s] ok=%s status=%s steps=%d total=%d term=%s %s" % (label, ok, status, n, STEPS["total"], term, err))
    return ok, n


def eef_pos():
    st = get_robot_state()
    p = st.end_effector_poses["primary"].position
    return (float(p[0]), float(p[1]), float(p[2]))


def go(pos, quat, label, tol=0.012, steps=300):
    if TERMINATED["flag"]:
        log("skip", label, "(terminated)")
        return False
    target = Pose((float(pos[0]), float(pos[1]), float(pos[2])), quat, BASE)
    attempts = ((None, steps), (None, steps * 2), (CUROBO, steps * 2))
    for strategy, cap in attempts:
        try:
            if strategy is None:
                res = move_to_pose(target, tolerance=tol, max_steps=cap)
            else:
                res = move_to_pose(target, tolerance=tol, max_steps=cap, strategy=strategy)
        except Exception as exc:
            log("[%s] move_to_pose raised %s" % (label, exc))
            continue
        ok, n = count(res, label)
        if ok:
            return True
        if n > 0:
            # It moved but did not converge (contact or blocked); do not repeat blindly.
            try:
                log("   target", r3(pos), "reached", r3(eef_pos()))
            except Exception:
                pass
            return False
        if TERMINATED["flag"]:
            return False
    return False


def go_path(start, end, quat, segments, label, tol=0.012, steps=300):
    ok = True
    for k in range(1, segments + 1):
        f = float(k) / float(segments)
        p = (start[0] + (end[0] - start[0]) * f,
             start[1] + (end[1] - start[1]) * f,
             start[2] + (end[2] - start[2]) * f)
        ok = go(p, quat, "%s_%d" % (label, k), tol=tol, steps=steps) and ok
    return ok


def grip_close(label):
    if TERMINATED["flag"]:
        return False
    try:
        return count(close_gripper(), label)[0]
    except Exception as exc:
        log("close raised", exc)
        return False


def grip_open(label):
    if TERMINATED["flag"]:
        return False
    try:
        return count(open_gripper(), label)[0]
    except Exception as exc:
        log("open raised", exc)
        return False


def budget_allows(limit):
    return (not TERMINATED["flag"]) and STEPS["total"] < limit


def add(p, v, d):
    return (p[0] + v[0] * d, p[1] + v[1] * d, p[2] + v[2] * d)


# ---------------------------------------------------------------- perception helpers
def quantile(values, fraction):
    ordered = sorted(values)
    if not ordered:
        return 0.0
    idx = int((len(ordered) - 1) * fraction)
    return float(ordered[idx])


def seg_candidates(camera, prompt):
    try:
        found = segment_text(camera, prompt)
    except Exception as exc:
        log("segment_text raised", camera, prompt, exc)
        return []
    try:
        if not found.ok:
            log("segment_text not ok", camera, prompt)
            return []
    except Exception:
        pass
    out = []
    try:
        segs = list(found.segmentations)
    except Exception:
        segs = []
    for i, cand in enumerate(segs):
        score = 0.0
        try:
            score = float(cand.score)
        except Exception:
            try:
                score = float(found.scores[i])
            except Exception:
                score = 0.0
        box = None
        try:
            box = [float(v) for v in cand.box_xyxy]
        except Exception:
            try:
                box = [float(v) for v in found.boxes[i]]
            except Exception:
                box = None
        out.append({"cand": cand, "score": score, "box": box})
    return out


def best_first(items, field):
    """Sort a list of dicts by a numeric field, descending (no lambdas needed)."""
    out = []
    for it in items:
        k = 0
        while k < len(out) and out[k][field] >= it[field]:
            k += 1
        out.insert(k, it)
    return out


def cloud_of(cand, camera):
    pc = None
    try:
        pc = mask_to_point_cloud(cand, camera, target_frame=BASE)
    except Exception as exc:
        try:
            pc = mask_to_point_cloud(cand.mask, camera, target_frame=BASE)
        except Exception as exc2:
            log("mask_to_point_cloud failed", exc, exc2)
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
        log("cloud read failed", exc)
    return pts


def summarize(pts):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    zs = [p[2] for p in pts]
    return {
        "med": (quantile(xs, 0.5), quantile(ys, 0.5), quantile(zs, 0.5)),
        "zlo": quantile(zs, 0.05),
        "zhi": quantile(zs, 0.9),
        "n": len(pts),
    }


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


def dist_xy(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


def dist3(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def object_grasp(pts):
    """Top-surface centre, grasp height and gripper yaw for a small flat box."""
    s = summarize(pts)
    table_z = s["zlo"]
    top_z = s["zhi"]
    thresh = table_z + 0.5 * (top_z - table_z)
    upper = [p for p in pts if p[2] >= thresh]
    if len(upper) < 8:
        upper = pts
    cx = quantile([p[0] for p in upper], 0.5)
    cy = quantile([p[1] for p in upper], 0.5)
    gz = max(top_z - GRASP_BELOW_TOP, table_z + GRASP_ABOVE_TABLE)
    # Fingers close across the minor axis: gripper yaw equals the major-axis angle (mod pi).
    major = snap_angle(principal_angle([(p[0], p[1]) for p in upper]), math.pi / 2.0)
    while major > math.pi / 2.0 + 1e-6:
        major -= math.pi
    while major < -math.pi / 2.0 + 1e-6:
        major += math.pi
    return {"pos": (cx, cy, gz), "table": table_z, "top": top_z, "yaw": major}


def find_handles(camera):
    cands = seg_candidates(camera, "drawer handle")
    strong = [c for c in cands if c["score"] >= 0.5]
    if len(strong) < 2:
        cands = cands + seg_candidates(camera, "handle")
    handles = []
    for c in cands:
        if c["score"] < 0.45:
            continue
        pts = cloud_of(c["cand"], camera)
        if len(pts) < 8:
            continue
        s = summarize(pts)
        dup = False
        for h in handles:
            if dist3(s["med"], h["med"]) < 0.025:
                dup = True
        if dup:
            continue
        local = [(p[0] - s["med"][0], p[1] - s["med"][1]) for p in pts if abs(p[2] - s["med"][2]) < 0.015]
        handles.append({"med": s["med"], "score": c["score"], "n": s["n"], "z": s["med"][2], "local": local})
    return handles


# ---------------------------------------------------------------- camera names
CAMS = []
try:
    obs = get_observation()
    try:
        CAMS = [str(k) for k in obs.cameras.keys()]
    except Exception:
        CAMS = []
except Exception as exc:
    log("get_observation failed", exc)
log("cameras:", CAMS)
AGENT = "agentview"
if CAMS and AGENT not in CAMS:
    for name in CAMS:
        if "agent" in name:
            AGENT = name
WRIST = None
for name in CAMS:
    if "wrist" in name or "hand" in name:
        WRIST = name
if WRIST is None:
    WRIST = "wrist"
log("agent camera", AGENT, "wrist camera", WRIST)

# ---------------------------------------------------------------- perceive scene at home
handles = find_handles(AGENT)
log("handles:", [(r3(h["med"]), round(h["score"], 2)) for h in handles])
stack = []
if handles:
    best = best_first(handles, "score")[0]
    stack = [h for h in handles if dist_xy(h["med"], best["med"]) < 0.05]
stack = best_first(stack, "z")
if len(stack) < 2:
    raise ValueError("could not find two stacked drawer handles: %s" % str([r3(h["med"]) for h in handles]))
TOP_H = stack[0]["med"]
MID_H = stack[1]["med"]

# Cabinet front direction: handle bars run along the front; the front normal is perpendicular
# to them and faces the robot (the side the drawers can be pulled towards).
pooled = []
for h in stack:
    pooled = pooled + h["local"]
bar = snap_angle(principal_angle(pooled), math.pi / 2.0)
normal = (-math.sin(bar), math.cos(bar), 0.0)
if normal[0] * (-TOP_H[0]) + normal[1] * (-TOP_H[1]) < 0:
    normal = (-normal[0], -normal[1], 0.0)
APPROACH = (-normal[0], -normal[1], 0.0)     # into the cabinet
OUT = normal                                 # pull direction
Q_FWD = q_forward(APPROACH)
log("handle bar angle deg", round(math.degrees(bar), 1), "approach", r3(APPROACH), "q_fwd", r3(Q_FWD))
report["top_handle"] = r3(TOP_H)
report["mid_handle"] = r3(MID_H)
report["approach"] = r3(APPROACH)
log("top handle", report["top_handle"], "middle handle", report["mid_handle"])
TRANSIT_Z = TOP_H[2] + TRANSIT_DZ


def locate_cookies():
    for prompt in ("box of cookies", "cookies", "biscuits"):
        cands = seg_candidates(AGENT, prompt)
        for c in best_first(cands, "score")[:3]:
            pts = cloud_of(c["cand"], AGENT)
            if len(pts) < 15:
                continue
            g = object_grasp(pts)
            if dist_xy(g["pos"], TOP_H) < 0.12:
                continue
            log("cookies prompt", prompt, "score", round(c["score"], 3), "box", c["box"], "n", len(pts),
                "grasp", r3(g["pos"]), "table", round(g["table"], 3), "top", round(g["top"], 3),
                "yaw deg", round(math.degrees(g["yaw"]), 1))
            return g
    return None


def locate_butter(avoid, cams):
    """Butter: the wrist camera at home sees the box clearly; combine several prompts."""
    prompts = ("blue and orange box", "butter", "box of butter", "stick of butter")
    for cam in cams:
        merged = []
        for prompt in prompts:
            cands = seg_candidates(cam, prompt)
            if not cands:
                continue
            top_score = max([c["score"] for c in cands] + [1e-6])
            for c in cands:
                b = c["box"]
                if cam == WRIST and b is not None and (b[0] <= 1 or b[1] <= 1 or b[2] >= 254 or b[3] >= 254):
                    continue  # truncated at the image border
                hit = None
                for m in merged:
                    if box_iou(m["box"], b) > 0.5:
                        hit = m
                if hit is None:
                    merged.append({"box": b, "cand": c["cand"], "s": c["score"] / top_score})
                else:
                    hit["s"] += c["score"] / top_score
        merged = best_first(merged, "s")
        log("butter candidates", cam, [(round(m["s"], 2), m["box"]) for m in merged[:5]])
        for m in merged:
            pts = cloud_of(m["cand"], cam)
            if len(pts) < 10:
                continue
            g = object_grasp(pts)
            if avoid is not None and dist_xy(g["pos"], avoid) < 0.05:
                continue
            if g["top"] - g["table"] > 0.08:
                continue  # tall object, not a flat butter box
            if dist_xy(g["pos"], TOP_H) < 0.12:
                continue  # part of the cabinet
            log("butter chosen from", cam, "score", round(m["s"], 2), "grasp", r3(g["pos"]),
                "table", round(g["table"], 3), "top", round(g["top"], 3), "yaw deg", round(math.degrees(g["yaw"]), 1))
            return g
    return None


COOKIE = locate_cookies()
if COOKIE is None:
    raise ValueError("cookies not localized")
report["cookie_grasp"] = r3(COOKIE["pos"])
BUTTER = locate_butter(COOKIE["pos"], (WRIST, AGENT))
if BUTTER is None:
    raise ValueError("butter not localized")
report["butter_grasp"] = r3(BUTTER["pos"])


def small_box_near(point, radius):
    """A small object still resting near `point` (agentview)?  None if nothing is visible."""
    best = None
    for c in seg_candidates(AGENT, "small box"):
        pts = cloud_of(c["cand"], AGENT)
        if len(pts) < 8:
            continue
        g = object_grasp(pts)
        if g["top"] > point[2] + 0.04:
            continue  # lifted (held) object, not one resting on the table
        d = dist_xy(g["pos"], point)
        if d < radius and (best is None or d < best[0]):
            best = (d, g)
    return best


# ---------------------------------------------------------------- drawer routines
def handle_grasp_point(h):
    return (h[0] + APPROACH[0] * HANDLE_GRASP_IN, h[1] + APPROACH[1] * HANDLE_GRASP_IN, h[2] + HANDLE_GRASP_DZ)


def pulled_out(h, ref):
    """Distance a point h has moved out (along OUT) from the reference ref."""
    return (h[0] - ref[0]) * OUT[0] + (h[1] - ref[1]) * OUT[1]


def handle_on_track(handle, max_out):
    """Observed handle on the same drawer track as `handle`, most-pulled-out first."""
    best = None
    best_out = None
    for h in find_handles(AGENT):
        m = h["med"]
        if abs(m[2] - handle[2]) > 0.025:
            continue
        lateral = (m[0] - handle[0]) * APPROACH[1] - (m[1] - handle[1]) * APPROACH[0]
        if abs(lateral) > 0.04:
            continue
        o = pulled_out(m, handle)
        if o < -0.03 or o > max_out:
            continue
        if best is None or o > best_out:
            best = m
            best_out = o
    return best


def open_drawer(handle, label, retry_limit):
    closed = handle_grasp_point(handle)
    cur = closed
    opened = add(closed, OUT, PULL_DIST)
    for attempt in range(2):
        tag = "%s%d" % (label, attempt)
        remaining = PULL_DIST - pulled_out(cur, closed)
        grip_open(tag + "_open0")
        go(add(cur, OUT, PREGRASP_BACKOFF), Q_FWD, tag + "_pregrasp", tol=0.012)
        go(cur, Q_FWD, tag + "_grasp", tol=0.008, steps=150)
        grip_close(tag + "_close")
        go_path(cur, add(cur, OUT, remaining), Q_FWD, PULL_SEGMENTS, tag + "_pull", tol=0.012, steps=150)
        after = eef_pos()
        log(tag, "pulled eef", r3(after), "out", round(pulled_out(after, closed), 3))
        grip_open(tag + "_release")
        go(add(after, OUT, RETREAT), Q_FWD, tag + "_retreat", tol=0.02, steps=150)
        by_motion = add(closed, OUT, pulled_out(after, closed))
        opened = by_motion
        if TERMINATED["flag"]:
            return opened
        # Verify from the agentview camera where the handle is now.
        seen = handle_on_track(handle, PULL_DIST + 0.06)
        log(tag, "verify open: handle seen at", r3(seen) if seen is not None else None)
        if seen is None:
            return opened  # handle not visible: trust the motion
        seen_out = pulled_out(seen, handle)
        if seen_out > PULL_DIST - 0.05:
            return handle_grasp_point(seen)
        if attempt == 1 or not budget_allows(retry_limit):
            # Out of retries: a handle that visibly moved is believed; a handle still seen at the
            # closed position may be a false detection, so fall back to the motion estimate.
            if seen_out > 0.05:
                return handle_grasp_point(seen)
            return by_motion
        log(tag, "drawer only opened by", round(seen_out, 3), "- pulling again")
        cur = handle_grasp_point(seen)
    return opened


def close_drawer(open_grasp, handle, label, retry_limit):
    closed = handle_grasp_point(handle)
    cur = open_grasp
    for attempt in range(2):
        tag = "%s%d" % (label, attempt)
        grip_open(tag + "_open0")
        pre = add(cur, OUT, PREGRASP_BACKOFF)
        if attempt == 0:
            # coming from above the drawer: drop down in front of it first
            go((pre[0], pre[1], pre[2] + 0.10), Q_FWD, tag + "_stage", tol=0.02)
        go(pre, Q_FWD, tag + "_pregrasp", tol=0.012)
        go(cur, Q_FWD, tag + "_grasp", tol=0.01, steps=150)
        grip_close(tag + "_close")
        go_path(cur, add(closed, APPROACH, 0.005), Q_FWD, 2, tag + "_push", tol=0.015, steps=150)
        p = eef_pos()
        log(tag, "pushed eef", r3(p), "out", round(pulled_out(p, closed), 3))
        grip_open(tag + "_release")
        go(add(p, OUT, PREGRASP_BACKOFF), Q_FWD, tag + "_retreat", tol=0.02, steps=150)
        if TERMINATED["flag"]:
            return
        seen = handle_on_track(handle, PULL_DIST + 0.06)
        log(tag, "verify closed: handle seen at", r3(seen) if seen is not None else None)
        if seen is None or pulled_out(seen, handle) < 0.03:
            return
        if not budget_allows(retry_limit):
            return
        cur = handle_grasp_point(seen)
        log(tag, "drawer still open, pushing again from", r3(cur))


def pick(obj, label, relocate, retry_limit):
    for attempt in range(2):
        tag = "%s%d" % (label, attempt)
        gx, gy, gz = obj["pos"]
        q = q_down(obj["yaw"])
        grip_open(tag + "_open0")
        go((gx, gy, gz + PRE_GRASP_DZ), q, tag + "_pre", tol=0.012)
        go((gx, gy, gz), q, tag + "_grasp", tol=0.01, steps=120)
        grip_close(tag + "_close")
        go((gx, gy, gz + LIFT_DZ), q, tag + "_lift", tol=0.02)
        if TERMINATED["flag"] or attempt == 1 or not budget_allows(retry_limit):
            return q
        left = small_box_near((gx, gy, gz), 0.04)
        log(tag, "object still on table?", r3(left[1]["pos"]) if left is not None else None)
        if left is None:
            return q
        # Grasp missed: re-localize and try once more.
        newobj = relocate()
        if newobj is None:
            newobj = left[1]
        obj = newobj
        log(tag, "retrying grasp at", r3(obj["pos"]))
    return q_down(obj["yaw"])


def place(drop, release_z, q, label):
    go((drop[0], drop[1], TRANSIT_Z), q, label + "_above", tol=0.02, steps=400)
    go((drop[0], drop[1], release_z), q, label + "_release_pose", tol=0.015)
    grip_open(label + "_open")
    go((drop[0], drop[1], TRANSIT_Z), q, label + "_up", tol=0.02)


def relocate_cookies():
    return locate_cookies()


def relocate_butter():
    return locate_butter(None, (WRIST, AGENT))


# ---------------------------------------------------------------- execute
try:
    # 1. open the top drawer
    top_open = open_drawer(TOP_H, "top", 700)
    report["top_open"] = r3(top_open)

    # 2. cookies into the top drawer
    qc = pick(COOKIE, "cookies", relocate_cookies, 1000)
    place(add(top_open, APPROACH, COOKIE_DROP_IN), TOP_H[2] + COOKIE_RELEASE_DZ, qc, "cookies")

    # 3. close the top drawer (the middle drawer is only reachable from above once it is shut)
    close_drawer(top_open, TOP_H, "topclose", 1400)

    # 4. open the middle drawer
    mid_open = open_drawer(MID_H, "mid", 1700)
    report["mid_open"] = r3(mid_open)

    # 5. butter into the middle drawer
    qb = pick(BUTTER, "butter", relocate_butter, 2050)
    place(add(mid_open, APPROACH, BUTTER_DROP_IN), MID_H[2] + BUTTER_RELEASE_DZ, qb, "butter")
    report["completed"] = True
except Exception as exc:
    log("execution exception:", exc)
    report["exception"] = str(exc)[:500]

report["steps_total"] = STEPS["total"]
report["log_tail"] = LOG[-60:]
result = report

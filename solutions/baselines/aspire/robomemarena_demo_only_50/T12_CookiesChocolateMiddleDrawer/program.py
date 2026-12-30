# T12 CookiesChocolateMiddleDrawer -- v05_fewer_segments
# Open the middle drawer by its handle, put the cookies box into it, then the chocolate box.
# Every pose is derived at runtime from perception (agentview + wrist RGB-D) and the measured
# robot state; only generic relative offsets/tolerances are constants.

import math

report = {"stages": [], "warnings": []}


def log(*args):
    print(*args)


def warn(msg):
    log("WARN", msg)
    report["warnings"].append(str(msg))


# ---------------------------------------------------------------- vector / quaternion helpers
def vadd(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def vsub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def vscale(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def vdot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def vcross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def vnorm(a):
    return math.sqrt(vdot(a, a))


def vunit(a):
    n = vnorm(a)
    if n < 1e-9:
        return (0.0, 0.0, 0.0)
    return (a[0] / n, a[1] / n, a[2] / n)


def hdist(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )


def qnormalize(q):
    n = math.sqrt(sum(c * c for c in q))
    return (q[0] / n, q[1] / n, q[2] / n, q[3] / n)


def qconj(q):
    return (q[0], -q[1], -q[2], -q[3])


def qrot(q, v):
    p = (0.0, v[0], v[1], v[2])
    r = qmul(qmul(q, p), qconj(q))
    return (r[1], r[2], r[3])


def qaxis(axis, angle):
    u = vunit(axis)
    s = math.sin(angle / 2.0)
    return qnormalize((math.cos(angle / 2.0), u[0] * s, u[1] * s, u[2] * s))


DOWN = (0.0, 0.0, -1.0)


def level_top_down(q_home):
    """Rotate the measured home orientation minimally so its approach axis points straight down."""
    z = qrot(q_home, (0.0, 0.0, 1.0))
    c = max(-1.0, min(1.0, vdot(z, DOWN)))
    axis = vcross(z, DOWN)
    if vnorm(axis) < 1e-6:
        return qnormalize(q_home)
    return qnormalize(qmul(qaxis(axis, math.acos(c)), q_home))


def yaw_align_fingers(q, direction):
    """Yaw q about world z so the finger closing axis (eef y) is parallel to `direction` (horizontal)."""
    f = qrot(q, (0.0, 1.0, 0.0))
    fh = vunit((f[0], f[1], 0.0))
    t = vunit((direction[0], direction[1], 0.0))
    if vnorm(fh) < 0.5 or vnorm(t) < 0.5:
        return q
    phi = math.atan2(fh[0] * t[1] - fh[1] * t[0], fh[0] * t[0] + fh[1] * t[1])
    while phi > math.pi / 2.0:
        phi -= math.pi
    while phi < -math.pi / 2.0:
        phi += math.pi
    return qnormalize(qmul(qaxis((0.0, 0.0, 1.0), phi), q))


def horizontal_approach(q_td, approach_dir):
    """From a top-down orientation, build one whose approach axis is `approach_dir` (horizontal)
    and whose fingers close vertically (for a horizontal bar handle)."""
    a = vunit((approach_dir[0], approach_dir[1], 0.0))
    q1 = yaw_align_fingers(q_td, a)
    k = vcross(DOWN, a)
    return qnormalize(qmul(qaxis(k, math.pi / 2.0), q1))


# ---------------------------------------------------------------- statistics helpers
def quant(values, frac):
    vals = sorted(values)
    if not vals:
        return 0.0
    i = int(round((len(vals) - 1) * frac))
    return vals[max(0, min(len(vals) - 1, i))]


def cloud_points(pc):
    pts = []
    try:
        raw = pc.points
    except Exception:
        return pts
    try:
        for p in raw:
            x = float(p[0])
            y = float(p[1])
            z = float(p[2])
            if x == x and y == y and z == z:
                pts.append((x, y, z))
    except Exception as exc:
        warn("cloud iteration failed: " + str(exc))
    return pts


def cloud_stats(pts):
    if len(pts) == 0:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    zs = [p[2] for p in pts]
    return {
        "n": len(pts),
        "med": (quant(xs, 0.5), quant(ys, 0.5), quant(zs, 0.5)),
        "p05": (quant(xs, 0.05), quant(ys, 0.05), quant(zs, 0.05)),
        "p95": (quant(xs, 0.95), quant(ys, 0.95), quant(zs, 0.95)),
        "p90z": quant(zs, 0.9),
    }


def pca2(pts):
    """Return (major_axis_angle, std_ratio) of the horizontal footprint."""
    n = len(pts)
    if n < 5:
        return 0.0, 1.0
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    sxx = sum((p[0] - mx) ** 2 for p in pts) / n
    syy = sum((p[1] - my) ** 2 for p in pts) / n
    sxy = sum((p[0] - mx) * (p[1] - my) for p in pts) / n
    theta = 0.5 * math.atan2(2.0 * sxy, sxx - syy)
    mid = (sxx + syy) / 2.0
    rad = math.sqrt(((sxx - syy) / 2.0) ** 2 + sxy * sxy)
    l1 = mid + rad
    l2 = max(mid - rad, 1e-12)
    return theta, math.sqrt(l1 / l2)


def r3(v):
    return [round(float(c), 3) for c in v]


# ---------------------------------------------------------------- robot / perception wrappers
state0 = get_robot_state()
BASE = state0.base_frame
HOME_POSE = state0.end_effector_poses["primary"]
HOME_POS = (float(HOME_POSE.position[0]), float(HOME_POSE.position[1]), float(HOME_POSE.position[2]))
Q_HOME = qnormalize(tuple(float(c) for c in HOME_POSE.quaternion_wxyz))
Q_TD = level_top_down(Q_HOME)
report["task"] = get_task_context().language
log("task:", report["task"])
log("base frame:", BASE, "home eef:", r3(HOME_POS), "q_home:", [round(c, 3) for c in Q_HOME])

try:
    log("controller metadata:", cam_robomemarena.get_controller_metadata())
except Exception as exc:
    warn("controller metadata unavailable: " + str(exc))

AGENT = "agentview"
WRIST = "wrist"
try:
    obs0 = get_observation()
    cam_names = [str(k) for k in obs0.cameras.keys()]
    log("cameras:", cam_names)
    for name in cam_names:
        if "agent" in name:
            AGENT = name
    for name in cam_names:
        if "wrist" in name or "hand" in name:
            WRIST = name
except Exception as exc:
    warn("camera listing failed: " + str(exc))
log("using cameras", AGENT, WRIST)


def current_pos():
    p = get_robot_state().end_effector_poses["primary"].position
    return (float(p[0]), float(p[1]), float(p[2]))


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
        if res.error is not None:
            out["error"] = str(res.error)[:300]
    except Exception:
        pass
    return out


def safe_gripper(opened):
    try:
        res = open_gripper() if opened else close_gripper()
        log("gripper", "open" if opened else "close", describe(res))
    except Exception as exc:
        warn("gripper call raised " + str(exc))


RETRY = {"count": 0}


def move_once(target, tol, steps, strategy):
    if strategy is None:
        return move_to_pose(target, tolerance=tol, max_steps=steps)
    return move_to_pose(target, tolerance=tol, max_steps=steps, strategy=strategy)


def move(pos, q, tol=0.015, steps=200, label="", strategy=None, retry=True):
    """move_to_pose with one re-issue (servo droop) and a cuRobo fallback when the arm stays far away.
    Contact moves (retry=False) are issued once: a stall there is expected, not an error."""
    target = Pose((float(pos[0]), float(pos[1]), float(pos[2])), tuple(q), BASE)
    attempts = [strategy, strategy] if retry else [strategy]
    if retry and RETRY["count"] < 12:
        attempts.append(MotionStrategy(pose_planner="curobo-integrated"))
    ok = False
    for n, strat in enumerate(attempts):
        try:
            res = move_once(target, tol, steps, strat)
            d = describe(res)
        except Exception as exc:
            d = {"ok": False, "error": "raised " + str(exc)[:300]}
        now = current_pos()
        err = vnorm(vsub(now, pos))
        log("move", label, "try", n, r3(pos), d, "now", r3(now), "err", round(err, 4))
        ok = bool(d.get("ok", False))
        if ok or err < max(2.5 * tol, 0.02):
            return ok or err < max(2.5 * tol, 0.02)
        if n >= 1:
            RETRY["count"] += 1
    warn("move " + label + " did not reach target")
    return ok


def line_move(goal, q, seg=0.08, tol=0.02, steps=150, label="", final_tol=None, retry=True):
    """Cartesian straight line in short joint-interpolated segments."""
    start = current_pos()
    dist = vnorm(vsub(goal, start))
    n = max(1, int(math.ceil(dist / seg)))
    ok = True
    for i in range(1, n + 1):
        f = float(i) / n
        wp = vadd(start, vscale(vsub(goal, start), f))
        t = tol
        if i == n and final_tol is not None:
            t = final_tol
        ok = move(wp, q, tol=t, steps=steps, label=label + "[" + str(i) + "/" + str(n) + "]", retry=retry)
    return ok


def seg_score(found, cand, index):
    try:
        return float(cand.score)
    except Exception:
        pass
    try:
        return float(found.scores[index])
    except Exception:
        pass
    if index == 0:
        warn("segmentation score unreadable; assuming neutral 0.5")
    return 0.5


def segment_clouds(camera, prompt, limit=8, min_points=10):
    """All candidates for a prompt as dicts with score and cloud statistics."""
    out = []
    try:
        found = segment_text(camera, prompt)
    except Exception as exc:
        warn("segment_text raised for " + prompt + ": " + str(exc))
        return out
    try:
        if not found.ok:
            log("segment", camera, prompt, "not ok")
            return out
        cands = list(found.segmentations)
    except Exception as exc:
        warn("segmentation set unreadable: " + str(exc))
        return out
    for i, cand in enumerate(cands[:limit]):
        score = seg_score(found, cand, i)
        try:
            pc = mask_to_point_cloud(cand, camera, target_frame=BASE)
        except Exception as exc:
            warn("mask_to_point_cloud failed: " + str(exc))
            continue
        pts = cloud_points(pc)
        if len(pts) < min_points:
            continue
        st = cloud_stats(pts)
        out.append({"score": score, "pts": pts, "stats": st, "prompt": prompt})
    log("segment", camera, prompt, [(round(c["score"], 3), r3(c["stats"]["med"]), c["stats"]["n"]) for c in out])
    return out


# ---------------------------------------------------------------- scene survey (agentview)
table_z = None
tables = segment_clouds(AGENT, "table", limit=3, min_points=200)
best_table = None
for c in tables:
    if best_table is None or c["stats"]["n"] > best_table["stats"]["n"]:
        best_table = c
if best_table is not None:
    table_z = best_table["stats"]["med"][2]
log("table z:", table_z)

handles = segment_clouds(AGENT, "drawer handle", limit=8, min_points=8)
if len(handles) == 0:
    handles = segment_clouds(AGENT, "handle", limit=8, min_points=8)
# de-duplicate by 3D centre
uniq = []
for c in sorted([(-h["score"], i) for i, h in enumerate(handles)]):
    h = handles[c[1]]
    if h["score"] < 0.3:
        continue
    dup = False
    for u in uniq:
        if vnorm(vsub(u["stats"]["med"], h["stats"]["med"])) < 0.03:
            dup = True
    if not dup:
        uniq.append(h)
if len(uniq) == 0:
    raise ValueError("no drawer handle found")

# group: the handles of one cabinet share a horizontal location; keep the group around the best one
anchor = uniq[0]["stats"]["med"]
group = [u for u in uniq if hdist(u["stats"]["med"], anchor) < 0.12]
group_sorted = [g for zz, k, g in sorted([(g["stats"]["med"][2], k, g) for k, g in enumerate(group)])]
log("handle group z:", [round(g["stats"]["med"][2], 3) for g in group_sorted])
if len(group_sorted) >= 3:
    middle = group_sorted[len(group_sorted) // 2]
elif len(group_sorted) == 2:
    warn("only two handles found; taking the higher-scored")
    middle = group_sorted[0] if group_sorted[0]["score"] >= group_sorted[1]["score"] else group_sorted[1]
else:
    warn("only one handle found")
    middle = group_sorted[0]
handle = middle["stats"]["med"]

# pull direction: perpendicular (horizontally) to the bar axis, pointing toward the robot's workspace
all_handle_pts = []
for g in group_sorted:
    med = g["stats"]["med"]
    for p in g["pts"]:
        if vnorm(vsub(p, med)) < 0.08:
            all_handle_pts.append(p)
theta, ratio = pca2(all_handle_pts)
bar_axis = (math.cos(theta), math.sin(theta), 0.0)
perp = (-bar_axis[1], bar_axis[0], 0.0)
to_home = vunit((HOME_POS[0] - handle[0], HOME_POS[1] - handle[1], 0.0))
if ratio < 1.5:
    warn("handle bar axis ambiguous (ratio " + str(round(ratio, 2)) + "); using direction to home")
    perp = to_home
if vdot(perp, to_home) < 0:
    perp = vscale(perp, -1.0)
# snap to a base axis when close (scenes are usually axis aligned)
ax_candidates = [(1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, -1.0, 0.0)]
for axc in ax_candidates:
    if vdot(axc, perp) > math.cos(math.radians(12.0)):
        perp = axc
PULL = vunit(perp)           # direction the drawer opens (toward robot side)
APPROACH = vscale(PULL, -1.0)  # gripper pointing into the cabinet
log("middle handle:", r3(handle), "bar ratio", round(ratio, 2), "pull dir", r3(PULL))
report["handle"] = r3(handle)
report["pull_dir"] = r3(PULL)

if table_z is None:
    table_z = handle[2] - 0.18
    warn("table z fallback")

# object candidates: flat boxes on the table away from the cabinet
raw_cands = []
for prompt in ("box", "small box", "package"):
    raw_cands.extend(segment_clouds(AGENT, prompt, limit=8, min_points=12))
flat = []
for c in raw_cands:
    st = c["stats"]
    med = st["med"]
    top = st["p95"][2] - table_z
    fx = st["p95"][0] - st["p05"][0]
    fy = st["p95"][1] - st["p05"][1]
    if top > 0.05 or top < 0.003:
        continue
    if abs(med[2] - table_z) > 0.035:
        continue
    if fx > 0.15 or fy > 0.15:
        continue
    if hdist(med, handle) < 0.2:
        continue
    dup = None
    for f in flat:
        if hdist(f["center"], med) < 0.035:
            dup = f
    if dup is not None:
        if st["n"] > dup["n"]:
            dup["center"] = med
            dup["n"] = st["n"]
        continue
    flat.append({"center": med, "n": st["n"], "top": st["p95"][2], "prior_cookie": 0.0, "prior_choc": 0.0,
                 "wrist_cookie": -1.0, "wrist_choc": -1.0, "visited": False})
log("flat candidates:", [r3(f["center"]) for f in flat])
if len(flat) == 0:
    warn("no flat candidates from agentview")


def attach_prior(prompt, key):
    for c in segment_clouds(AGENT, prompt, limit=8, min_points=8):
        for f in flat:
            if hdist(f["center"], c["stats"]["med"]) < 0.035:
                f[key] = max(f[key], c["score"])


attach_prior("cookies", "prior_cookie")
attach_prior("cookies box", "prior_cookie")
attach_prior("chocolate", "prior_choc")
attach_prior("chocolate pudding box", "prior_choc")
log("priors:", [(r3(f["center"]), round(f["prior_cookie"], 3), round(f["prior_choc"], 3)) for f in flat])


# ---------------------------------------------------------------- drawer opening
OPEN_DIST = 0.24
handle_q = horizontal_approach(Q_TD, APPROACH)
log("handle orientation", [round(c, 3) for c in handle_q], "approach axis", r3(qrot(handle_q, (0.0, 0.0, 1.0))),
    "finger axis", r3(qrot(handle_q, (0.0, 1.0, 0.0))))


def refine_handle_with_wrist(estimate):
    found = segment_clouds(WRIST, "drawer handle", limit=6, min_points=8)
    best = None
    for c in found:
        d = vnorm(vsub(c["stats"]["med"], estimate))
        if d < 0.03 and c["score"] > 0.3:
            if best is None or d < best[0]:
                best = (d, c)
    if best is None:
        log("wrist handle refinement: none within 3 cm")
        return estimate
    log("wrist handle refinement", r3(best[1]["stats"]["med"]), "dist", round(best[0], 3))
    return best[1]["stats"]["med"]


def open_drawer(hpos, attempt):
    stage = {"stage": "open_drawer", "attempt": attempt, "handle": r3(hpos)}
    safe_gripper(True)
    # staging point: in front of the handle, slightly higher, so the turn happens in free space
    stage_pt = vadd(vadd(hpos, vscale(PULL, 0.16)), (0.0, 0.0, 0.04))
    move(stage_pt, handle_q, tol=0.03, steps=250, label="handle-stage")
    pre = vadd(hpos, vscale(PULL, 0.07))
    move(pre, handle_q, tol=0.015, steps=200, label="handle-pre")
    hpos2 = refine_handle_with_wrist(hpos)
    pre2 = vadd(hpos2, vscale(PULL, 0.07))
    if vnorm(vsub(pre2, pre)) > 0.004:
        move(pre2, handle_q, tol=0.015, steps=120, label="handle-pre-refined")
    grasp = vadd(hpos2, vscale(APPROACH, 0.005))
    line_move(grasp, handle_q, seg=0.08, tol=0.012, steps=120, label="handle-in", final_tol=0.008, retry=False)
    safe_gripper(False)
    start_eef = current_pos()
    pull_goal = vadd(grasp, vscale(PULL, OPEN_DIST))
    line_move(pull_goal, handle_q, seg=0.08, tol=0.02, steps=80, label="pull", retry=False)
    end_eef = current_pos()
    moved = vdot(vsub(end_eef, start_eef), PULL)
    stage["eef_pull"] = round(moved, 3)
    safe_gripper(True)
    back = vadd(current_pos(), vscale(PULL, 0.07))
    move(back, handle_q, tol=0.03, steps=150, label="release-back")
    up = vadd(back, (0.0, 0.0, 0.12))
    move(up, handle_q, tol=0.03, steps=150, label="release-up")
    report["stages"].append(stage)
    return hpos2, moved


def find_opened_handle(original):
    """Re-observe handles; return (moved_handle_or_None, still_closed_bool)."""
    found = segment_clouds(AGENT, "drawer handle", limit=8, min_points=8)
    expected = vadd(original, vscale(PULL, OPEN_DIST))
    best = None
    closed = False
    for c in found:
        if c["score"] < 0.3:
            continue
        med = c["stats"]["med"]
        if abs(med[2] - original[2]) > 0.035:
            continue
        if vnorm(vsub(med, original)) < 0.03:
            closed = True
        travel = vdot(vsub(med, original), PULL)
        lateral = vnorm(vsub(vsub(med, original), vscale(PULL, travel)))
        if travel > 0.08 and lateral < 0.05:
            if best is None or abs(travel - OPEN_DIST) < abs(vdot(vsub(best, original), PULL) - OPEN_DIST):
                best = med
    return best, closed


handle_used, pulled = open_drawer(handle, 1)
opened, still_closed = find_opened_handle(handle_used)
log("after open: eef pull", round(pulled, 3), "opened handle", None if opened is None else r3(opened), "closed seen", still_closed)
if opened is None and (still_closed or pulled < 0.12):
    warn("drawer apparently not opened; retrying once")
    handle_used, pulled = open_drawer(handle_used, 2)
    opened, still_closed = find_opened_handle(handle_used)
    log("after retry: eef pull", round(pulled, 3), "opened", None if opened is None else r3(opened))
# The drawer stops at its own travel limit even when the eef keeps moving (fingers slide on the
# bar), so the observed handle is authoritative; the eef travel is only a fallback.
if opened is not None and vdot(vsub(opened, handle_used), PULL) > 0.08:
    travel = min(OPEN_DIST, vdot(vsub(opened, handle_used), PULL))
    travel_src = "observed"
else:
    travel = max(0.10, 0.67 * min(OPEN_DIST, pulled))
    travel_src = "eef-fallback"
open_handle = vadd(handle_used, vscale(PULL, travel))
report["open_handle"] = r3(open_handle)
report["drawer_travel"] = [round(travel, 3), travel_src]
# drop point over the exposed part of the drawer: behind the opened front, centred on the handle
DROP_BASE = vadd(open_handle, vscale(APPROACH, 0.03 + 0.4 * travel))
TRANSIT_Z = max(handle[2] + 0.26, table_z + 0.42)
HOVER_Z = table_z + 0.25
log("drop base", r3(DROP_BASE), "transit z", round(TRANSIT_Z, 3), "hover z", round(HOVER_Z, 3))

# reorient to top-down in free space, above the release point
here = current_pos()
move((here[0], here[1], max(here[2], TRANSIT_Z - 0.08)), Q_TD, tol=0.03, steps=250, label="reorient")


# ---------------------------------------------------------------- object identification with the wrist camera
def go_to(xy, z, q, label, travel_z):
    """Rise to travel_z if the hop is long, travel horizontally, then descend to z."""
    here = current_pos()
    if hdist(here, xy) > 0.06:
        if here[2] < travel_z - 0.03:
            move((here[0], here[1], travel_z), q, tol=0.03, steps=200, label=label + "-rise")
        here = current_pos()
        line_move((xy[0], xy[1], max(travel_z, here[2] - 0.05)), q, seg=0.35, tol=0.03, steps=250, label=label + "-travel")
    move((xy[0], xy[1], z), q, tol=0.015, steps=200, label=label + "-descend")


SCORE_PROMPTS = (("cookie", "wrist_cookie"), ("cookies", "wrist_cookie"), ("chocolate", "wrist_choc"))
THRESH = {"wrist_cookie": 0.5, "wrist_choc": 0.4}


def score_current_view():
    """Score every flat candidate by the masks of each identification prompt in the wrist view."""
    for prompt, key in SCORE_PROMPTS:
        for c in segment_clouds(WRIST, prompt, limit=8, min_points=8):
            med = c["stats"]["med"]
            if abs(med[2] - table_z) > 0.05:
                continue
            for f in flat:
                if hdist(f["center"], med) < 0.05:
                    f[key] = max(f[key], c["score"])
    log("wrist scores", [(r3(g["center"]), round(g["wrist_cookie"], 3), round(g["wrist_choc"], 3)) for g in flat])


MARGIN = {"wrist_cookie": 0.15, "wrist_choc": 0.1}
HIGH = {"wrist_cookie": 0.55, "wrist_choc": 0.6}


def ranked(key, prior_key, exclude):
    out = []
    for k, f in enumerate(flat):
        if k in exclude:
            continue
        out.append(((f[key], f[prior_key]), k))
    return sorted(out, reverse=True)


def confident(key, prior_key, exclude):
    """Best candidate if it clears the threshold and beats the runner-up by the margin."""
    r = ranked(key, prior_key, exclude)
    if len(r) == 0 or r[0][0][0] < THRESH[key]:
        return None
    if len(r) > 1 and r[0][0][0] - max(r[1][0][0], 0.0) < MARGIN[key]:
        return None
    unseen = [x for x in r[1:] if x[0][0] < 0.0]
    if len(unseen) > 0 and r[0][0][0] < HIGH[key]:
        return None
    return r[0][1]


def identify(key, prior_key, exclude, travel_z):
    order = sorted([(-f[prior_key], k) for k, f in enumerate(flat) if k not in exclude])
    for neg, k in order:
        c = confident(key, prior_key, exclude)
        if c is not None:
            return c
        if flat[k]["visited"]:
            continue
        go_to(flat[k]["center"], HOVER_Z, Q_TD, "hover" + str(k), travel_z)
        travel_z = HOVER_Z
        flat[k]["visited"] = True
        score_current_view()
    r = ranked(key, prior_key, exclude)
    if len(r) == 0:
        return None
    if r[0][0][0] < THRESH[key]:
        warn(key + " below threshold; best " + str(round(r[0][0][0], 3)))
    return r[0][1]


def relocalize_in_wrist(center):
    """Precise box centre, top and footprint from the wrist view above the object."""
    best = None
    for prompt in ("box", "package"):
        for c in segment_clouds(WRIST, prompt, limit=8, min_points=15):
            med = c["stats"]["med"]
            if hdist(med, center) > 0.06:
                continue
            if c["stats"]["p95"][2] - table_z > 0.06:
                continue
            if c["stats"]["p95"][0] - c["stats"]["p05"][0] > 0.15 or c["stats"]["p95"][1] - c["stats"]["p05"][1] > 0.15:
                continue
            d = hdist(med, center)
            if best is None or d < best[0]:
                best = (d, c)
        if best is not None:
            break
    if best is None:
        return None
    pts = [p for p in best[1]["pts"] if p[2] > table_z + 0.004 and hdist(p, best[1]["stats"]["med"]) < 0.07]
    if len(pts) < 10:
        pts = best[1]["pts"]
    st = cloud_stats(pts)
    theta, ratio = pca2(pts)
    return {"center": st["med"], "top": st["p90z"], "theta": theta, "ratio": ratio, "n": st["n"]}


def still_on_table(center, prompts):
    """After lifting: is a table-level box still visible where we grasped?  (A held box occludes it.)"""
    for prompt in prompts:
        for c in segment_clouds(WRIST, prompt, limit=8, min_points=15):
            med = c["stats"]["med"]
            if hdist(med, center) < 0.04 and med[2] < table_z + 0.035 and c["score"] > 0.3:
                return True
    return False


def pick_and_drop(k, drop_raise, name, travel_z, verify_prompts):
    stage = {"stage": "pick_" + name, "candidate": r3(flat[k]["center"]), "attempts": []}
    f = flat[k]
    center = f["center"]
    q = Q_TD
    held = False
    for attempt in range(2):
        go_to(center, HOVER_Z, Q_TD, name + "-hover" + str(attempt), travel_z)
        travel_z = HOVER_Z
        loc = relocalize_in_wrist(center)
        if loc is None:
            warn(name + ": wrist relocalization failed; using previous centre")
            loc = {"center": center, "top": f["top"], "theta": 0.0, "ratio": 1.0, "n": 0}
        center = loc["center"]
        top = loc["top"]
        q = Q_TD
        if loc["ratio"] >= 1.25:
            minor = (-math.sin(loc["theta"]), math.cos(loc["theta"]), 0.0)
            q = yaw_align_fingers(Q_TD, minor)
        grasp_z = max(table_z + 0.004, top - 0.016)
        info = {"center": r3(center), "top": round(top, 3), "ratio": round(loc["ratio"], 2), "grasp_z": round(grasp_z, 3)}
        safe_gripper(True)
        move((center[0], center[1], top + 0.10), q, tol=0.015, steps=200, label=name + "-pregrasp")
        line_move((center[0], center[1], grasp_z), q, seg=0.11, tol=0.012, steps=120, label=name + "-descend",
                  final_tol=0.008, retry=False)
        safe_gripper(False)
        move((center[0], center[1], top + 0.15), q, tol=0.03, steps=200, label=name + "-lift")
        try:
            log(name, "gripper state after lift:", get_robot_state().gripper_positions)
        except Exception:
            pass
        missed = still_on_table(center, verify_prompts)
        info["missed"] = missed
        stage["attempts"].append(info)
        log(name, "grasp attempt", attempt, info)
        if not missed:
            held = True
            break
        warn(name + ": object still on the table after lift; re-grasping")
        safe_gripper(True)
    stage["held"] = held
    move((center[0], center[1], TRANSIT_Z), q, tol=0.03, steps=200, label=name + "-lift-high")
    drop = (DROP_BASE[0], DROP_BASE[1], DROP_BASE[2] + drop_raise)
    line_move((drop[0], drop[1], TRANSIT_Z), q, seg=0.35, tol=0.03, steps=250, label=name + "-transit")
    move(drop, q, tol=0.02, steps=200, label=name + "-lower")
    safe_gripper(True)
    here = current_pos()
    move((here[0], here[1], TRANSIT_Z), Q_TD, tol=0.03, steps=200, label=name + "-retreat")
    report["stages"].append(stage)


# ---- cookies
cookie_k = identify("wrist_cookie", "prior_cookie", [], TRANSIT_Z)
log("cookies candidate:", cookie_k, None if cookie_k is None else r3(flat[cookie_k]["center"]))
report["cookie_scores"] = [(r3(f["center"]), round(f["wrist_cookie"], 3)) for f in flat]
if cookie_k is not None:
    pick_and_drop(cookie_k, 0.11, "cookies", HOVER_Z, ("box", "cookie"))
else:
    warn("cookies not identified")

# ---- chocolate (scores gathered during the cookie survey are reused)
exclude = [] if cookie_k is None else [cookie_k]
choc_k = identify("wrist_choc", "prior_choc", exclude, TRANSIT_Z)
log("chocolate candidate:", choc_k, None if choc_k is None else r3(flat[choc_k]["center"]))
report["choc_scores"] = [(r3(f["center"]), round(f["wrist_choc"], 3)) for f in flat]
if choc_k is not None:
    pick_and_drop(choc_k, 0.13, "chocolate", TRANSIT_Z, ("box", "chocolate"))
else:
    warn("chocolate not identified")

result = report

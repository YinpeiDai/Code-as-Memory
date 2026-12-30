import math
# v05: v04 + grasp-miss detection from gripper closure with re-observe/re-grasp retries;
# second-object choice by prompt support instead of lowest chocolate margin.
# v04: v03 + finger-zone clearance check against neighbouring objects (raise grasp height over a
# flat neighbour under a finger) and placement height matched to the grasp height.
# v03: v02 + cabinet candidates restricted to reachable workspace at a common top height;
# chocolate/butter identity from cross-prompt score margin (+ height tie-break).
# v02 notes: cabinets from agentview; objects from the wrist camera (top-down view above cabinet1);
# grasp near the object base (flat-lying butter is only ~2 cm tall); yaw from footprint PCA;
# retry unconverged moves; diagnostics recorded in result (print is not persisted).

LOG = []


def log(*args):
    LOG.append(" ".join(str(a) for a in args))


report = {"log": LOG}


def q(values, frac):
    s = sorted(float(v) for v in values)
    if len(s) == 0:
        return 0.0
    return s[int((len(s) - 1) * frac)]


def rpy_to_quat(roll, pitch, yaw):
    r = math.radians(roll) / 2.0
    p = math.radians(pitch) / 2.0
    y = math.radians(yaw) / 2.0
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    yy = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return (w, x, yy, z)


ctx = get_task_context()
report["language"] = ctx.language
state = get_robot_state()
base_frame = state.base_frame


def cand_score(cand):
    try:
        return float(cand.score)
    except Exception:
        return 0.0


def summarize(pts):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    zs = [p[2] for p in pts]
    return {
        "x": (q(xs, 0.05), q(xs, 0.5), q(xs, 0.95)),
        "y": (q(ys, 0.05), q(ys, 0.5), q(ys, 0.95)),
        "z": (q(zs, 0.05), q(zs, 0.5), q(zs, 0.95)),
    }


def rnd(t):
    return [round(v, 3) for v in t]


def candidates(camera, prompt, max_n=6):
    seg = segment_text(camera, prompt)
    out = []
    if not seg.ok:
        log("SEG FAIL", camera, prompt)
        return out
    n = 0
    for cand in seg.segmentations:
        if n >= max_n:
            break
        n += 1
        try:
            pc = mask_to_point_cloud(cand, camera, target_frame=base_frame)
            pts = [(float(p[0]), float(p[1]), float(p[2])) for p in pc.points]
        except Exception as exc:
            log("pc err", exc)
            continue
        if len(pts) < 15:
            continue
        info = summarize(pts)
        info["score"] = cand_score(cand)
        info["n"] = len(pts)
        info["pts"] = pts
        log("CAND", camera, prompt, "s=%.3f n=%d x=%s y=%s z=%s" % (
            info["score"], info["n"], rnd(info["x"]), rnd(info["y"]), rnd(info["z"])))
        out.append(info)
    return out


# ---------------- cabinets (agentview) ----------------
def cabinet_list(cands):
    good = []
    for c in cands:
        if c["z"][2] - c["z"][0] < 0.08:
            continue
        if not (0.15 < c["x"][1] < 0.95 and abs(c["y"][1]) < 0.75):
            continue
        good.append(c)
    if len(good) == 0:
        return []
    zmax = max(c["z"][2] for c in good)
    out = []
    for c in sorted(good, key=cand_key_score, reverse=True):
        if c["z"][2] < zmax - 0.05:
            continue
        dup = False
        for o in out:
            if abs(o["y"][1] - c["y"][1]) < 0.08:
                dup = True
        if not dup:
            out.append(c)
    return out


def cand_key_score(c):
    return c["score"]


cabs = candidates("agentview", "cabinet")
cab_list = cabinet_list(cabs)
if len(cab_list) < 2:
    cabs = cabs + candidates("agentview", "black wooden cabinet")
    cab_list = cabinet_list(cabs)
if len(cab_list) < 2:
    cabs = cabs + candidates("agentview", "nightstand")
    cab_list = cabinet_list(cabs)
if len(cab_list) < 2:
    raise ValueError("did not find two cabinets")


def top_surface(cab):
    zs = [p[2] for p in cab["pts"]]
    ztop = q(zs, 0.97)
    top_pts = [p for p in cab["pts"] if p[2] > ztop - 0.015]
    xs = [p[0] for p in top_pts]
    ys = [p[1] for p in top_pts]
    return {"z": ztop, "x": (q(xs, 0.03), q(xs, 0.97)), "y": (q(ys, 0.03), q(ys, 0.97))}


tops = [top_surface(c) for c in cab_list]
for t in tops:
    log("TOP", rnd(t["x"]), rnd(t["y"]), round(t["z"], 3))


def objects_on_top(top, cloud_pts):
    out = []
    for p in cloud_pts:
        if top["x"][0] - 0.02 < p[0] < top["x"][1] + 0.02 and top["y"][0] - 0.02 < p[1] < top["y"][1] + 0.02:
            if top["z"] + 0.006 < p[2] < top["z"] + 0.15:
                out.append(p)
    return out


# Which cabinet holds the objects? Use agentview whole-image depth via a broad segmentation:
# count candidate points of the object prompts above each top.
obj_votes = [0 for t in tops]
probe = candidates("agentview", "small box") + candidates("agentview", "chocolate pudding box") + candidates("agentview", "butter box")
for c in probe:
    for i in range(len(tops)):
        obj_votes[i] += len(objects_on_top(tops[i], c["pts"]))
log("VOTES", obj_votes)
i1 = 0
for i in range(len(tops)):
    if obj_votes[i] > obj_votes[i1]:
        i1 = i
if obj_votes[i1] == 0:
    # fall back: cabinet1 is the one with smaller y (left in agentview), as described by "cabinet1"
    for i in range(len(tops)):
        if tops[i]["y"][0] < tops[i1]["y"][0]:
            i1 = i
top1 = tops[i1]
i2 = None
for i in range(len(tops)):
    if i == i1:
        continue
    if i2 is None or abs(tops[i]["y"][0] - top1["y"][0]) > abs(tops[i2]["y"][0] - top1["y"][0]):
        i2 = i
top2 = tops[i2]
report["top1"] = {"x": top1["x"], "y": top1["y"], "z": top1["z"]}
report["top2"] = {"x": top2["x"], "y": top2["y"], "z": top2["z"]}

SAFE_DZ = 0.20
GRASP_DZ = 0.010
PLACE_DZ = 0.018
OBS_DZ = 0.17
safe_z = max(top1["z"], top2["z"]) + SAFE_DZ


def go(pos, label, yaw=0.0, tol=0.012, steps=300, tries=3):
    res = None
    for k in range(tries):
        res = move_to_pose(Pose(pos, rpy_to_quat(180.0, 0.0, yaw), base_frame), tolerance=tol, max_steps=steps)
        if res.ok:
            break
    st = get_robot_state()
    log("MOVE", label, "ok=", res.ok, "ee=", rnd(st.end_effector_poses["primary"].position),
        "grip=%.3f" % st.gripper_positions["primary"])
    return res


def grip():
    return float(get_robot_state().gripper_positions["primary"])


def footprint(pts, surface_z):
    above = [p for p in pts if p[2] > surface_z + 0.004]
    if len(above) < 10:
        above = pts
    xs = [p[0] for p in above]
    ys = [p[1] for p in above]
    zs = [p[2] for p in above]
    cx = (q(xs, 0.05) + q(xs, 0.95)) / 2.0
    cy = (q(ys, 0.05) + q(ys, 0.95)) / 2.0
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    sxx = sum((x - mx) ** 2 for x in xs) / len(xs)
    syy = sum((y - my) ** 2 for y in ys) / len(ys)
    sxy = sum((xs[k] - mx) * (ys[k] - my) for k in range(len(xs))) / len(xs)
    theta = 0.5 * math.atan2(2.0 * sxy, sxx - syy)
    tr = sxx + syy
    det = sxx * syy - sxy * sxy
    disc = math.sqrt(max(tr * tr / 4.0 - det, 0.0))
    l1 = tr / 2.0 + disc
    l2 = max(tr / 2.0 - disc, 1e-9)
    elong = math.sqrt(l1 / l2)
    yaw = 0.0
    if elong > 1.3:
        yaw = math.degrees(theta)
        while yaw > 90.0:
            yaw -= 180.0
        while yaw < -90.0:
            yaw += 180.0
    return {"x": cx, "y": cy, "ztop": q(zs, 0.95), "n": len(above), "yaw": yaw, "elong": elong}


def filter_on(top, cands):
    out = []
    for c in cands:
        on = objects_on_top(top, c["pts"])
        if len(on) >= 0.6 * len(c["pts"]) and len(on) >= 15:
            c2 = dict(c)
            c2["pts"] = on
            out.append(c2)
    return out


def best(cands, avoid=None):
    b = None
    for c in cands:
        if avoid is not None and abs(c["x"][1] - avoid["x"]) < 0.025 and abs(c["y"][1] - avoid["y"]) < 0.025:
            continue
        if b is None or c["score"] > b["score"]:
            b = c
    return b


def dedupe(cands):
    out = []
    for c in sorted(cands, key=cand_key_score, reverse=True):
        dup = False
        for o in out:
            if abs(o["x"][1] - c["x"][1]) < 0.02 and abs(o["y"][1] - c["y"][1]) < 0.02:
                dup = True
        if not dup:
            out.append(c)
    return out


def match_score(cands, obj):
    b = 0.0
    for c in cands:
        if abs(c["x"][1] - obj["x"][1]) < 0.02 and abs(c["y"][1] - obj["y"][1]) < 0.02:
            if c["score"] > b:
                b = c["score"]
    return b


CHOC_PROMPTS = ("chocolate pudding box", "chocolate")
BUTT_PROMPTS = ("butter box", "butter")


def observe_objects(label):
    cx1 = (top1["x"][0] + top1["x"][1]) / 2.0
    cy1 = (top1["y"][0] + top1["y"][1]) / 2.0
    go((cx1, cy1, top1["z"] + OBS_DZ), label + " observe")
    per_prompt = {}
    pool = []
    for pr in CHOC_PROMPTS + BUTT_PROMPTS:
        cs = filter_on(top1, candidates("wrist", pr))
        per_prompt[pr] = cs
        pool = pool + cs
    objs = [o for o in dedupe(pool) if o["score"] > 0.05]
    scored = []
    for o in objs:
        cs = sum(match_score(per_prompt[pr], o) for pr in CHOC_PROMPTS)
        bs = sum(match_score(per_prompt[pr], o) for pr in BUTT_PROMPTS)
        h = o["z"][2] - top1["z"]
        o["choc_metric"] = cs - bs
        o["height"] = h
        o["cs"] = cs
        o["bs"] = bs
        log(label, "OBJ x=%.3f y=%.3f h=%.3f cs=%.3f bs=%.3f" % (o["x"][1], o["y"][1], h, cs, bs))
        scored.append(o)
    return scored


def assign(objs, want_choc):
    # returns (chosen, method)
    if len(objs) == 0:
        return None, "none"
    if len(objs) == 1:
        return objs[0], "single"
    ranked = sorted(objs, key=choc_key, reverse=want_choc)
    margin = abs(ranked[0]["choc_metric"] - ranked[1]["choc_metric"])
    if margin >= 0.1:
        return ranked[0], "score margin %.3f" % margin
    # tie-break: among the two best-supported objects, the chocolate box is the taller one
    top_two = sorted(objs, key=support_key, reverse=True)[:2]
    tall = sorted(top_two, key=height_key, reverse=want_choc)
    return tall[0], "height tie-break (margin %.3f)" % margin


def choc_key(o):
    return o["choc_metric"]


def support_key(o):
    return o["cs"] + o["bs"]


def height_key(o):
    return o["height"]


def grasp_height(fp, own, neighbours):
    own_top = own["z"][2]
    # Fingers open to roughly +/-0.04 m along the closing axis; check the zone each finger descends through.
    yaw = math.radians(fp["yaw"])
    ux, uy = -math.sin(yaw), math.cos(yaw)
    vx, vy = math.cos(yaw), math.sin(yaw)
    base_z = top1["z"] + GRASP_DZ
    hit_z = None
    for o in neighbours:
        for p in o["pts"]:
            if own["x"][0] - 0.005 < p[0] < own["x"][2] + 0.005 and own["y"][0] - 0.005 < p[1] < own["y"][2] + 0.005:
                continue
            dx = p[0] - fp["x"]
            dy = p[1] - fp["y"]
            du = abs(dx * ux + dy * uy)
            dv = abs(dx * vx + dy * vy)
            if 0.028 < du < 0.065 and dv < 0.02:
                if hit_z is None or p[2] > hit_z:
                    hit_z = p[2]
    if hit_z is None:
        return base_z, None
    z = max(base_z, hit_z + 0.012)
    z = min(z, own_top - 0.012)
    return max(z, base_z), hit_z


MISS_GRIP = 0.15


def steps_left():
    try:
        return int(get_task_context().metadata["episode_steps_remaining"])
    except Exception:
        return 2500


def grasp_object(fp, label, grasp_z):
    yaw = fp["yaw"]
    open_gripper()
    cur = get_robot_state().end_effector_poses["primary"].position
    if cur[2] < safe_z - 0.03:
        go((cur[0], cur[1], safe_z), label + " rise", yaw=yaw)
    go((fp["x"], fp["y"], safe_z), label + " above", yaw=yaw)
    go((fp["x"], fp["y"], top1["z"] + 0.08), label + " pre", yaw=yaw)
    go((fp["x"], fp["y"], grasp_z), label + " grasp", yaw=yaw, tol=0.008)
    close_gripper()
    g_closed = grip()
    go((fp["x"], fp["y"], safe_z), label + " lift", yaw=yaw)
    g_lift = grip()
    log(label, "grip closed=%.3f lifted=%.3f" % (g_closed, g_lift))
    return {"closed": g_closed, "lifted": g_lift, "held": g_lift > MISS_GRIP}


def place_object(fp, spot, label, grasp_z):
    yaw = fp["yaw"]
    go((spot[0], spot[1], safe_z), label + " over target", yaw=yaw)
    place_z = top2["z"] + (grasp_z - top1["z"]) + (PLACE_DZ - GRASP_DZ)
    go((spot[0], spot[1], place_z + 0.06), label + " pre place", yaw=yaw)
    go((spot[0], spot[1], place_z), label + " place", yaw=yaw, tol=0.008)
    open_gripper()
    go((spot[0], spot[1], safe_z), label + " retreat", yaw=yaw)


def choose_second(objs):
    if len(objs) == 0:
        return None, "none"
    ranked = sorted(objs, key=support_key, reverse=True)
    if len(ranked) == 1:
        return ranked[0], "single"
    if support_key(ranked[1]) >= 0.5 * support_key(ranked[0]):
        pair = sorted(ranked[:2], key=choc_key)
        return pair[0], "two strong, lower choc margin"
    return ranked[0], "top support"


def transfer(label, first, spot):
    attempts = []
    for k in range(3):
        if k > 0 and steps_left() < 500:
            log(label, "not enough steps for retry")
            break
        objs = observe_objects(label + " obs%d" % k)
        if first:
            obj, how = assign(objs, True)
        else:
            obj, how = choose_second(objs)
        log(label, "choice", how)
        if obj is None:
            attempts.append({"found": False})
            continue
        fp = footprint(obj["pts"], top1["z"])
        others = [o for o in objs if o is not obj]
        gz, hz = grasp_height(fp, obj, others)
        log(label, "FP", fp, "grasp z=%.3f neighbour_hit=%s" % (gz, hz))
        g = grasp_object(fp, label, gz)
        g["how"] = how
        g["fp"] = fp
        g["grasp_z"] = gz
        attempts.append(g)
        if g["held"]:
            place_object(fp, spot, label, gz)
            return attempts
        open_gripper()
    return attempts


top2_cx = (top2["x"][0] + top2["x"][1]) / 2.0
top2_cy = (top2["y"][0] + top2["y"][1]) / 2.0
top2_wy = top2["y"][1] - top2["y"][0]
# Put the first object on the far side (away from cabinet1) so the second transit does not sweep it.
sign = 1.0 if top2_cy > top1["y"][0] else -1.0
spots = [
    (top2_cx, top2_cy + sign * 0.22 * top2_wy),
    (top2_cx, top2_cy - sign * 0.22 * top2_wy),
]
report["spots"] = spots

try:
    open_gripper()
    cur = get_robot_state().end_effector_poses["primary"].position
    go((cur[0], cur[1], safe_z), "initial rise")
    report["choc"] = transfer("CHOC", True, spots[0])
    report["butt"] = transfer("BUTT", False, spots[1])

except Exception as exc:
    report["error"] = str(exc)
    log("ERROR", exc)

result = report

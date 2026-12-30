import math

# T17 ButterChocolateMiddleDrawer
# Open the middle drawer of the cabinet (grasp its handle horizontally and pull),
# then pick the butter and the chocolate (top-down) and drop each into the open drawer.
# Every task-dependent pose is derived at runtime from SAM3 masks projected to 3D.

LOG = []
STEPS = [0]
report = {}


def log(*parts):
    text = " ".join(str(p) for p in parts)
    print(text)
    LOG.append(text)


# ----------------------------------------------------------------- small math helpers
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
    n = math.sqrt(vdot(a, a))
    if n < 1e-9:
        return (0.0, 0.0, 0.0)
    return (a[0] / n, a[1] / n, a[2] / n)


def quantile(values, fraction):
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 0:
        return 0.0
    idx = int(round((len(ordered) - 1) * fraction))
    idx = max(0, min(len(ordered) - 1, idx))
    return ordered[idx]


def mat_to_quat(xa, ya, za):
    m00, m10, m20 = xa
    m01, m11, m21 = ya
    m02, m12, m22 = za
    tr = m00 + m11 + m22
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (m21 - m12) / s
        y = (m02 - m20) / s
        z = (m10 - m01) / s
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(1.0 + m00 - m11 - m22) * 2.0
        w = (m21 - m12) / s
        x = 0.25 * s
        y = (m01 + m10) / s
        z = (m02 + m20) / s
    elif m11 > m22:
        s = math.sqrt(1.0 + m11 - m00 - m22) * 2.0
        w = (m02 - m20) / s
        x = (m01 + m10) / s
        y = 0.25 * s
        z = (m12 + m21) / s
    else:
        s = math.sqrt(1.0 + m22 - m00 - m11) * 2.0
        w = (m10 - m01) / s
        x = (m02 + m20) / s
        y = (m12 + m21) / s
        z = 0.25 * s
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if w < 0.0:
        n = -n
    return (w / n, x / n, y / n, z / n)


def quat_x_axis(q):
    w, x, y, z = (float(v) for v in q)
    return (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y))


UP = (0.0, 0.0, 1.0)


def topdown_quat(xdir):
    xa = vnorm((xdir[0], xdir[1], 0.0))
    za = (0.0, 0.0, -1.0)
    ya = vcross(za, xa)
    return mat_to_quat(xa, ya, za)


def horizontal_quat(approach):
    # gripper z-axis = horizontal approach direction, fingers close vertically
    za = vnorm((approach[0], approach[1], 0.0))
    xa = vnorm(vcross(za, UP))
    ya = vcross(za, xa)
    return mat_to_quat(xa, ya, za)


def flipped_quat(q):
    # same approach axis, rotated 180 degrees about it (fingers keep their closing line)
    w, x, y, z = (float(v) for v in q)
    xa = (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y))
    ya = (2.0 * (x * y - w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + w * x))
    za = (2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y))
    return mat_to_quat(vscale(xa, -1.0), vscale(ya, -1.0), za)


# ----------------------------------------------------------------- robot helpers
state0 = get_robot_state()
base_frame = state0.base_frame
home_pose = state0.end_effector_poses["primary"]
home_pos = tuple(float(v) for v in home_pose.position)
home_x = quat_x_axis(home_pose.quaternion_wxyz)
home_xdir = vnorm((home_x[0], home_x[1], 0.0))
if vdot(home_xdir, home_xdir) < 0.5:
    home_xdir = (1.0, 0.0, 0.0)
log("base_frame", base_frame, "home_pos", [round(v, 3) for v in home_pos], "home_xdir", [round(v, 3) for v in home_xdir])


def steps_of(res):
    try:
        return int(res.steps_executed)
    except Exception:
        return 0


def res_ok(res):
    try:
        return bool(res.ok)
    except Exception:
        return False


def res_status(res):
    try:
        return str(res.status)
    except Exception:
        return "?"


def ee_pos():
    try:
        return tuple(float(v) for v in get_robot_state().end_effector_poses["primary"].position)
    except Exception:
        return (0.0, 0.0, 0.0)


def goto(pos, quat, tol=0.015, max_steps=200, label="", retries=1):
    target = Pose((float(pos[0]), float(pos[1]), float(pos[2])), tuple(float(v) for v in quat), base_frame)
    limit = max_steps
    for attempt in range(retries + 1):
        res = None
        try:
            res = move_to_pose(target, tolerance=tol, max_steps=limit)
        except Exception as exc:
            log("move exception", label, str(exc)[:200])
        n = steps_of(res)
        STEPS[0] += n
        if res_ok(res):
            return True
        err = ""
        try:
            err = str(res.error)[:200]
        except Exception:
            err = ""
        log("move not ok", label, "attempt", attempt, "status", res_status(res), "steps", n, "ee", [round(v, 3) for v in ee_pos()], err)
        if n == 0:
            limit = limit * 2
        if STEPS[0] > 2350:
            break
    return False


def gripper_open():
    try:
        res = open_gripper()
        STEPS[0] += steps_of(res)
    except Exception as exc:
        log("open_gripper exception", str(exc)[:200])


def gripper_close():
    try:
        res = close_gripper()
        STEPS[0] += steps_of(res)
        log("close_gripper", res_status(res), steps_of(res))
    except Exception as exc:
        log("close_gripper exception", str(exc)[:200])


def hold(ticks, grip):
    try:
        st = get_robot_state()
        joints = st.joint_positions["primary"]
        for tick in range(ticks):
            cmd = None
            try:
                cmd = ArmCommand("joint_position", joints, gripper_position=grip, embodiment=st.embodiment)
            except Exception:
                cmd = ArmCommand("joint_position", joints, gripper_position=grip)
            step(RobotAction(arms={"primary": cmd}))
            STEPS[0] += 1
    except Exception as exc:
        log("hold exception", str(exc)[:200])


# ----------------------------------------------------------------- perception helpers
def cloud_of(cand, camera):
    pc = None
    try:
        pc = mask_to_point_cloud(cand, camera, target_frame=base_frame)
    except Exception:
        pc = None
    if pc is None:
        try:
            pc = mask_to_point_cloud(cand.mask, camera, target_frame=base_frame)
        except Exception:
            pc = None
    pts = []
    cols = []
    if pc is None:
        return pts, cols
    try:
        for p in pc.points:
            pts.append((float(p[0]), float(p[1]), float(p[2])))
    except Exception:
        pts = []
    raw = None
    try:
        raw = pc.colors
    except Exception:
        raw = None
    if raw is None:
        try:
            raw = pc.rgb
        except Exception:
            raw = None
    if raw is not None:
        try:
            for c in raw:
                cols.append((float(c[0]), float(c[1]), float(c[2])))
        except Exception:
            cols = []
    if len(cols) != len(pts):
        cols = []
    return pts, cols


def seg_candidates(prompt, camera="agentview", min_score=0.0, max_n=8):
    out = []
    seg = None
    try:
        seg = segment_text(camera, prompt)
    except Exception as exc:
        log("segment_text exception", prompt, str(exc)[:200])
        return out
    try:
        if not bool(seg.ok):
            log("segment_text not ok", prompt)
            return out
    except Exception:
        pass
    cands = []
    try:
        cands = list(seg.segmentations)
    except Exception:
        cands = []
    if len(cands) == 0:
        try:
            cands = list(seg.masks)
        except Exception:
            cands = []
    scores = []
    try:
        scores = [float(s) for s in seg.scores]
    except Exception:
        scores = []
    for idx, cand in enumerate(cands[:max_n]):
        score = None
        try:
            score = float(cand.score)
        except Exception:
            score = None
        if score is None:
            score = scores[idx] if idx < len(scores) else 1.0
        if score < min_score:
            continue
        box = None
        try:
            box = [float(v) for v in cand.box_xyxy]
        except Exception:
            box = None
        pts, cols = cloud_of(cand, camera)
        if len(pts) < 4:
            continue
        out.append({"prompt": prompt, "score": score, "box": box, "pts": pts, "cols": cols})
    return out


def median_point(pts):
    return (quantile([p[0] for p in pts], 0.5), quantile([p[1] for p in pts], 0.5), quantile([p[2] for p in pts], 0.5))


def bbox_of(pts, lo=0.03, hi=0.97):
    return (
        (quantile([p[0] for p in pts], lo), quantile([p[1] for p in pts], lo), quantile([p[2] for p in pts], lo)),
        (quantile([p[0] for p in pts], hi), quantile([p[1] for p in pts], hi), quantile([p[2] for p in pts], hi)),
    )


# ----------------------------------------------------------------- 1. scene perception (arm at home)
task_language = ""
try:
    task_language = str(get_task_context().language)
except Exception:
    task_language = ""
log("task:", task_language)
report["task"] = task_language
try:
    log("controller", str(cam_robomemarena.get_controller_metadata())[:600])
except Exception as exc:
    log("controller metadata unavailable", str(exc)[:100])


def detect_handles():
    found = []
    for prompt in ("drawer handle", "handle", "metal drawer handle"):
        for c in seg_candidates(prompt, min_score=0.3):
            if len(c["pts"]) < 6:
                continue
            med = median_point(c["pts"])
            dup = False
            for h in found:
                if math.sqrt(vdot(vsub(h["pos"], med), vsub(h["pos"], med))) < 0.025:
                    dup = True
            if not dup:
                found.append({"pos": med, "score": c["score"], "box": c["box"]})
        if len(found) >= 3:
            break
    return found


def detect_cabinet(near):
    best = None
    for prompt in ("cabinet", "drawer cabinet", "wooden cabinet"):
        for c in seg_candidates(prompt, min_score=0.2, max_n=5):
            if len(c["pts"]) < 50:
                continue
            lo, hi = bbox_of(c["pts"])
            if near is not None:
                if near[0] < lo[0] - 0.12 or near[0] > hi[0] + 0.12 or near[1] < lo[1] - 0.12 or near[1] > hi[1] + 0.12:
                    continue
                if near[2] < lo[2] - 0.05 or near[2] > hi[2] + 0.05:
                    continue
            if hi[0] - lo[0] > 1.2 or hi[1] - lo[1] > 1.2:
                continue
            if best is None or len(c["pts"]) > best["n"]:
                best = {"lo": lo, "hi": hi, "n": len(c["pts"]), "score": c["score"]}
        if best is not None:
            return best
    return best


handles = detect_handles()
log("handles", [([round(v, 3) for v in h["pos"]], round(h["score"], 2)) for h in handles])
if len(handles) == 0:
    raise ValueError("no drawer handle detected")

hand_centroid = (
    sum(h["pos"][0] for h in handles) / len(handles),
    sum(h["pos"][1] for h in handles) / len(handles),
    sum(h["pos"][2] for h in handles) / len(handles),
)
cabinet = detect_cabinet(hand_centroid)
if cabinet is not None:
    log("cabinet lo", [round(v, 3) for v in cabinet["lo"]], "hi", [round(v, 3) for v in cabinet["hi"]])

# Keep the handles forming one vertical column (same drawer front), then choose the middle one by height.
column = []
for h in handles:
    group = [g for g in handles if math.hypot(g["pos"][0] - h["pos"][0], g["pos"][1] - h["pos"][1]) < 0.06]
    if len(group) > len(column):
        column = group
column_sorted = [triple[2] for triple in sorted([(g["pos"][2], idx, g) for idx, g in enumerate(column)])]
if len(column_sorted) >= 3:
    middle = column_sorted[(len(column_sorted) - 1) // 2]
else:
    # fewer than three handles visible: fall back to the one closest to the cabinet's upper-middle height
    middle = column_sorted[0]
    if cabinet is not None and len(column_sorted) >= 1:
        z_lo = cabinet["lo"][2]
        z_hi = cabinet["hi"][2]
        best_d = None
        for g in column_sorted:
            frac = (g["pos"][2] - z_lo) / max(0.05, z_hi - z_lo)
            d = abs(frac - 0.6)
            if best_d is None or d < best_d:
                best_d = d
                middle = g
h0 = middle["pos"]
log("middle handle", [round(v, 3) for v in h0], "column size", len(column_sorted))
report["handle"] = [round(v, 4) for v in h0]

# Pull direction: outward normal of the cabinet face the handle sits on.
pull = None
if cabinet is not None:
    lo = cabinet["lo"]
    hi = cabinet["hi"]
    faces = [
        (abs(h0[0] - lo[0]), (-1.0, 0.0, 0.0)),
        (abs(h0[0] - hi[0]), (1.0, 0.0, 0.0)),
        (abs(h0[1] - lo[1]), (0.0, -1.0, 0.0)),
        (abs(h0[1] - hi[1]), (0.0, 1.0, 0.0)),
    ]
    faces_sorted = sorted([(f[0], idx) for idx, f in enumerate(faces)])
    pull = faces[faces_sorted[0][1]][1]
    # sanity: the outward normal should not point away from the robot base
    to_robot = vnorm((home_pos[0] - h0[0], home_pos[1] - h0[1], 0.0))
    if vdot(pull, to_robot) < -0.3:
        log("face normal points away from robot; using robot direction")
        pull = None
if pull is None:
    d = vnorm((home_pos[0] - h0[0], home_pos[1] - h0[1], 0.0))
    if abs(d[0]) > abs(d[1]):
        pull = (1.0 if d[0] > 0 else -1.0, 0.0, 0.0)
    else:
        pull = (0.0, 1.0 if d[1] > 0 else -1.0, 0.0)
inward = vscale(pull, -1.0)
handle_quat = horizontal_quat(inward)
log("pull dir", pull, "handle quat", [round(v, 3) for v in handle_quat])
report["pull_dir"] = list(pull)


def describe(c):
    pts = c["pts"]
    zs = [p[2] for p in pts]
    top = quantile(zs, 0.95)
    low = quantile(zs, 0.05)
    tops = [p for p in pts if p[2] >= top - 0.006]
    if len(tops) < 3:
        tops = pts
    cx = quantile([p[0] for p in tops], 0.5)
    cy = quantile([p[1] for p in tops], 0.5)
    mx = sum(p[0] for p in tops) / len(tops)
    my = sum(p[1] for p in tops) / len(tops)
    sxx = sum((p[0] - mx) ** 2 for p in tops) / len(tops)
    syy = sum((p[1] - my) ** 2 for p in tops) / len(tops)
    sxy = sum((p[0] - mx) * (p[1] - my) for p in tops) / len(tops)
    half = (sxx - syy) / 2.0
    root = math.sqrt(half * half + sxy * sxy)
    l1 = (sxx + syy) / 2.0 + root
    l2 = max(1e-9, (sxx + syy) / 2.0 - root)
    ang = 0.5 * math.atan2(2.0 * sxy, sxx - syy)
    lo, hi = bbox_of(pts, 0.05, 0.95)
    d = {
        "center": (cx, cy),
        "top": top,
        "low": low,
        "elong": math.sqrt(l1 / l2),
        "major": (math.cos(ang), math.sin(ang), 0.0),
        "area": math.sqrt(l1 * l2),
        "ext": (hi[0] - lo[0], hi[1] - lo[1]),
        "n": len(pts),
        "score": c["score"],
        "prompt": c["prompt"],
    }
    if len(c["cols"]) == len(pts) and len(pts) > 0:
        r = sum(col[0] for col in c["cols"]) / len(pts)
        g = sum(col[1] for col in c["cols"]) / len(pts)
        b = sum(col[2] for col in c["cols"]) / len(pts)
        d["bright"] = (r + g + b) / 3.0
        d["rg"] = r / max(1e-6, g)
        d["red"] = (r - b) / max(1e-6, r + g + b)
    return d


OBJECT_PROMPTS = ("small box", "box", "red butter package", "chocolate pudding box", "food package")
REFRESH_PROMPTS = ("small box", "box")


def detect_objects(prompts=OBJECT_PROMPTS):
    raw = []
    for prompt in prompts:
        for c in seg_candidates(prompt, min_score=0.03, max_n=8):
            if len(c["pts"]) < 8:
                continue
            raw.append(describe(c))
    if len(raw) == 0:
        return [], None
    table_z = quantile([d["low"] for d in raw], 0.5)
    objs = []
    for d in raw:
        height = d["top"] - table_z
        d["height"] = height
        if height < 0.004 or height > 0.25:
            continue
        if d["ext"][0] > 0.22 or d["ext"][1] > 0.22:
            continue
        if d["low"] > table_z + 0.03:
            continue
        if cabinet is not None:
            lo = cabinet["lo"]
            hi = cabinet["hi"]
            if lo[0] - 0.03 < d["center"][0] < hi[0] + 0.03 and lo[1] - 0.03 < d["center"][1] < hi[1] + 0.03:
                continue
        dup = None
        for o in objs:
            if math.hypot(o["center"][0] - d["center"][0], o["center"][1] - d["center"][1]) < 0.03:
                dup = o
        if dup is not None:
            dup["hits"] = dup["hits"] + 1
            continue
        d["hits"] = 1
        objs.append(d)
    return objs, table_z


def summarize(o):
    return {
        "c": [round(o["center"][0], 3), round(o["center"][1], 3)],
        "h": round(o["height"], 3),
        "top": round(o["top"], 3),
        "elong": round(o["elong"], 2),
        "area": round(o["area"] * 1000.0, 3),
        "bright": round(o.get("bright", -1.0), 1),
        "rg": round(o.get("rg", -1.0), 3),
        "hits": o["hits"],
    }


def classify(objs):
    flat = [o for o in objs if o["height"] < 0.05]
    if len(flat) < 2:
        flat = sorted([(o["height"], idx, o) for idx, o in enumerate(objs)])
        flat = [t[2] for t in flat][:4]
    if len(flat) == 0:
        return None, None
    # drop slivers (bottle necks, edges): a box footprint is not tiny relative to the largest flat box
    biggest = max(o["area"] for o in flat)
    sized = [o for o in flat if o["area"] >= 0.25 * biggest]
    if len(sized) >= 2:
        flat = sized
    has_color = all(("bright" in o) for o in flat)
    if has_color:
        choc = [t[2] for t in sorted([(o["bright"], idx, o) for idx, o in enumerate(flat)])][0]
    else:
        choc = [t[2] for t in sorted([(-o["height"], idx, o) for idx, o in enumerate(flat)])][0]
    choc_idx = -1
    for idx, o in enumerate(flat):
        if o["center"] == choc["center"] and o["top"] == choc["top"]:
            choc_idx = idx
    rest = [o for idx, o in enumerate(flat) if idx != choc_idx]
    if len(rest) == 0:
        return None, choc
    # butter: most orange-red and smallest footprint among the remaining flat boxes
    size_rank = {}
    for rank, t in enumerate(sorted([(o["area"], idx) for idx, o in enumerate(rest)])):
        size_rank[t[1]] = rank
    red_rank = {}
    if has_color:
        for rank, t in enumerate(sorted([(-o["rg"], idx) for idx, o in enumerate(rest)])):
            red_rank[t[1]] = rank
    best = None
    best_key = None
    for idx, o in enumerate(rest):
        key = (red_rank.get(idx, 0) + size_rank[idx], red_rank.get(idx, 0), size_rank[idx])
        if best_key is None or key < best_key:
            best_key = key
            best = o
    return best, choc


objects, table_z = detect_objects()
log("table_z", table_z)
for o in objects:
    log("object", summarize(o))
butter, choc = classify(objects)
if butter is None or choc is None:
    raise ValueError("could not identify butter and chocolate")
log("butter", summarize(butter))
log("chocolate", summarize(choc))
report["butter"] = summarize(butter)
report["chocolate"] = summarize(choc)
report["table_z"] = round(table_z, 4)

tallest_top = max([o["top"] for o in objects] + [table_z])
transit_z = max(table_z + 0.26, h0[2] + 0.15, min(tallest_top + 0.12, table_z + 0.40))
log("transit_z", round(transit_z, 3))


# ----------------------------------------------------------------- 2. open the middle drawer
def open_drawer(handle_pos, pull_len):
    gripper_open()
    stage = vadd(handle_pos, vscale(pull, 0.18))
    stage = (stage[0], stage[1], stage[2] + 0.02)
    hq = handle_quat
    if not goto(stage, hq, tol=0.02, max_steps=300, label="handle stage"):
        here = ee_pos()
        if math.sqrt(vdot(vsub(here, stage), vsub(here, stage))) > 0.05:
            alt = flipped_quat(handle_quat)
            log("handle stage failed; trying flipped wrist", [round(v, 3) for v in alt])
            if goto(stage, alt, tol=0.02, max_steps=300, label="handle stage flipped"):
                hq = alt
    pre = vadd(handle_pos, vscale(pull, 0.08))
    goto(pre, hq, tol=0.012, max_steps=150, label="handle pre")
    grasp = vadd(handle_pos, vscale(pull, -0.004))
    goto(grasp, hq, tol=0.008, max_steps=120, label="handle grasp", retries=0)
    gripper_close()
    start = ee_pos()
    segments = 4
    for k in range(1, segments + 1):
        tgt = vadd(grasp, vscale(pull, pull_len * k / segments))
        goto(tgt, hq, tol=0.015, max_steps=70, label="pull " + str(k), retries=0)
    end = ee_pos()
    moved = vdot(vsub(end, start), pull)
    log("pulled", round(moved, 3))
    gripper_open()
    back = vadd(end, vscale(pull, 0.06))
    goto(back, hq, tol=0.02, max_steps=100, label="handle retreat")
    up = (back[0], back[1], transit_z)
    goto(up, hq, tol=0.03, max_steps=150, label="handle lift")
    return moved


PULL_LEN = 0.24
pulled = open_drawer(h0, PULL_LEN)
report["pulled"] = round(pulled, 4)

# Verify the drawer actually moved: look for the middle handle on its own line (same height, same
# lateral position) displaced outward along the pull direction. The gripper can slip off the handle
# when the drawer reaches its travel limit, so the end-effector travel alone overstates the opening.
lateral = vnorm(vcross(UP, pull))
if vdot(lateral, vsub(home_pos, h0)) < 0:
    lateral = vscale(lateral, -1.0)


def find_moved_handle(found):
    best = None
    old_seen = False
    for h in found:
        rel = vsub(h["pos"], h0)
        along = vdot(rel, pull)
        side = abs(vdot(rel, lateral))
        dz = abs(rel[2])
        if h["score"] < 0.5 or dz > 0.03 or side > 0.04:
            continue
        if abs(along) < 0.03:
            old_seen = True
        elif 0.04 <= along <= 0.35:
            if best is None or h["score"] > best["score"]:
                best = h
    return best, old_seen


observed_open = None
drawer_open = True
try:
    after = detect_handles()
    log("handles after pull", [([round(v, 3) for v in h["pos"]], round(h["score"], 2)) for h in after])
    moved_handle, old_seen = find_moved_handle(after)
    if moved_handle is not None:
        observed_open = vdot(vsub(moved_handle["pos"], h0), pull)
        log("drawer front observed at", [round(v, 3) for v in moved_handle["pos"]], "opening", round(observed_open, 3))
    elif old_seen:
        drawer_open = False
        log("middle handle still at original place: drawer did not open")
except Exception as exc:
    log("verify exception", str(exc)[:200])

if not drawer_open and STEPS[0] < 1100:
    report["pull_retry"] = True
    pulled = open_drawer(h0, PULL_LEN)
    try:
        after = detect_handles()
        moved_handle, old_seen = find_moved_handle(after)
        if moved_handle is not None:
            observed_open = vdot(vsub(moved_handle["pos"], h0), pull)
            log("drawer front observed at", [round(v, 3) for v in moved_handle["pos"]], "opening", round(observed_open, 3))
    except Exception as exc:
        log("verify exception", str(exc)[:200])

if observed_open is not None:
    opened = observed_open
else:
    # unobserved: assume the drawer stopped short of the commanded pull (conservative drop points)
    opened = 0.65 * max(0.0, pulled)
log("drawer opened by", round(opened, 3), "steps so far", STEPS[0])
report["opened"] = round(opened, 4)
report["opening_observed"] = observed_open is not None

drop_butter = vadd(h0, vscale(pull, 0.58 * opened))
drop_butter = (drop_butter[0], drop_butter[1], h0[2] + 0.12)
drop_choc = vadd(vadd(h0, vscale(pull, 0.2 * opened)), vscale(lateral, 0.02))
drop_choc = (drop_choc[0], drop_choc[1], h0[2] + 0.13)
log("drop butter", [round(v, 3) for v in drop_butter], "drop choc", [round(v, 3) for v in drop_choc])


# ----------------------------------------------------------------- 3. pick and drop helpers
def grasp_quat(o):
    xdir = home_xdir
    if o["elong"] > 1.3:
        major = o["major"]
        if vdot(major, home_xdir) < 0:
            major = vscale(major, -1.0)
        xdir = major
    return topdown_quat(xdir)


def refresh(target):
    # re-observe and return the object closest to the previous estimate (objects may have been nudged)
    try:
        objs, tz = detect_objects(REFRESH_PROMPTS)
    except Exception:
        return target
    best = None
    best_d = None
    for o in objs:
        d = math.hypot(o["center"][0] - target["center"][0], o["center"][1] - target["center"][1])
        if d < 0.05 and (best_d is None or d < best_d):
            if ("bright" in o) and ("bright" in target) and abs(o["bright"] - target["bright"]) > 25:
                continue
            best = o
            best_d = d
    if best is None:
        return target
    return best


def still_on_table(target):
    try:
        objs, tz = detect_objects(REFRESH_PROMPTS)
    except Exception:
        return False
    for o in objs:
        d = math.hypot(o["center"][0] - target["center"][0], o["center"][1] - target["center"][1])
        if d < 0.03 and abs(o["height"] - target["height"]) < 0.015:
            if ("bright" in o) and ("bright" in target) and abs(o["bright"] - target["bright"]) > 20:
                continue
            return True
    return False


def pick_and_drop(o, drop, name):
    q = grasp_quat(o)
    cx, cy = o["center"]
    gz = max(table_z + 0.004, o["top"] - 0.012)
    log(name, "grasp at", round(cx, 3), round(cy, 3), round(gz, 3))
    gripper_open()
    if not goto((cx, cy, transit_z), q, tol=0.02, max_steps=300, label=name + " above"):
        here = ee_pos()
        if math.hypot(here[0] - cx, here[1] - cy) > 0.05:
            alt = flipped_quat(q)
            if goto((cx, cy, transit_z), alt, tol=0.02, max_steps=300, label=name + " above flipped"):
                q = alt
    goto((cx, cy, gz + 0.10), q, tol=0.012, max_steps=200, label=name + " pre")
    goto((cx, cy, gz), q, tol=0.008, max_steps=80, label=name + " grasp", retries=0)
    gripper_close()
    goto((cx, cy, gz + 0.10), q, tol=0.02, max_steps=150, label=name + " lift")
    goto((cx, cy, transit_z), q, tol=0.02, max_steps=200, label=name + " lift high")
    goto((drop[0], drop[1], transit_z), q, tol=0.02, max_steps=300, label=name + " to drawer")
    goto(drop, q, tol=0.015, max_steps=120, label=name + " drop pose", retries=0)
    gripper_open()
    hold(8, 1.0)
    goto((drop[0], drop[1], transit_z), q, tol=0.03, max_steps=120, label=name + " retreat")


# ----------------------------------------------------------------- 4. butter, then chocolate
butter = refresh(butter)
pick_and_drop(butter, drop_butter, "butter")
if still_on_table(butter) and STEPS[0] < 1500:
    log("butter still on table: retrying")
    report["butter_retry"] = True
    butter = refresh(butter)
    pick_and_drop(butter, drop_butter, "butter")
log("steps after butter", STEPS[0])

choc = refresh(choc)
pick_and_drop(choc, drop_choc, "chocolate")
if still_on_table(choc) and STEPS[0] < 2050:
    log("chocolate still on table: retrying")
    report["choc_retry"] = True
    choc = refresh(choc)
    pick_and_drop(choc, drop_choc, "chocolate")
hold(10, 1.0)
log("total steps (counted)", STEPS[0])

report["steps"] = STEPS[0]
report["log_tail"] = LOG[-40:]
result = report

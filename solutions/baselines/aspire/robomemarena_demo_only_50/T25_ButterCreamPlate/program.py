import math

# T25_ButterCreamPlate -- move butter, then cream, from the plate they sit on (plate1)
# to the other plate (plate2).  Everything task-dependent (object positions, heights,
# orientation, plate identity and size) is derived at runtime from agentview RGB-D.

CAM = "agentview"
REPORT = {"events": []}
STEPS = [0]
STEP_LIMIT = 2350


def log(*parts):
    text = " ".join(str(p) for p in parts)
    print(text)
    if len(REPORT["events"]) < 200:
        REPORT["events"].append(text)


def quant(values, frac):
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 0:
        return 0.0
    idx = int(round((len(ordered) - 1) * frac))
    return ordered[max(0, min(len(ordered) - 1, idx))]


def add_steps(res):
    try:
        STEPS[0] += int(res.steps_executed)
    except Exception:
        pass


def res_ok(res):
    try:
        return bool(res.ok)
    except Exception:
        return False


def res_info(res):
    parts = []
    try:
        parts.append("ok=" + str(res.ok))
    except Exception:
        pass
    try:
        parts.append("status=" + str(res.status))
    except Exception:
        pass
    try:
        parts.append("steps=" + str(res.steps_executed))
    except Exception:
        pass
    try:
        if res.error is not None:
            parts.append("err=" + str(res.error)[:300])
    except Exception:
        pass
    return " ".join(parts)


# ---------------------------------------------------------------- context
ctx = get_task_context()
language = str(ctx.language)
log("language:", language)
REPORT["task"] = language
try:
    log("controller:", str(cam_robomemarena.get_controller_metadata())[:1500])
except Exception as e:
    log("controller metadata unavailable", str(e)[:200])
try:
    log("task meta:", str(cam_robomemarena.get_task_metadata())[:800])
except Exception as e:
    log("task metadata unavailable", str(e)[:200])

state0 = get_robot_state()
BASE = state0.base_frame
log("base frame:", BASE)
try:
    obs0 = get_observation()
    log("cameras:", str(list(obs0.cameras.keys())))
except Exception as e:
    log("observation camera list failed", str(e)[:200])

home_pose = state0.end_effector_poses["primary"]
log("home ee:", str(home_pose.position), str(home_pose.quaternion_wxyz))


def gripper_reading():
    st = get_robot_state()
    try:
        return float(st.gripper_positions["primary"])
    except Exception:
        pass
    try:
        return float(st.grippers["primary"])
    except Exception:
        pass
    try:
        val = st.gripper_positions["primary"]
        return float(val[0])
    except Exception:
        pass
    return None


log("gripper reading at start:", gripper_reading())

# order of the two objects from the instruction (default: butter then cream)
low = language.lower()
ib = low.find("butter")
ic = low.find("cream")
ORDER = ["butter", "cream"]
if ib >= 0 and ic >= 0 and ic < ib:
    ORDER = ["cream", "butter"]
log("order:", ORDER)


# ---------------------------------------------------------------- orientation
def mul_q(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )


def q_axis_z(q):
    # third column of the rotation matrix of quaternion wxyz
    w, x, y, z = q
    return (2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y))


def q_axis_x(q):
    w, x, y, z = q
    return (1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y))


HOME_Q = tuple(float(v) for v in home_pose.quaternion_wxyz)
home_z = q_axis_z(HOME_Q)
home_x = q_axis_x(HOME_Q)
HOME_YAW = math.degrees(math.atan2(home_x[1], home_x[0]))
TOPDOWN_OK = home_z[2] < -0.9
log("home approach axis:", [round(v, 3) for v in home_z], "home yaw:", round(HOME_YAW, 1), "topdown_ok:", TOPDOWN_OK)


def norm_yaw(deg):
    # gripper is symmetric under 180 deg; keep yaw in (-90, 90]
    while deg > 90.0:
        deg -= 180.0
    while deg <= -90.0:
        deg += 180.0
    return deg


def down_quat(yaw_deg):
    # top-down gripper: R = Rz(yaw) * Rx(180); finger closing axis = (sin yaw, -cos yaw)
    h = math.radians(yaw_deg) / 2.0
    if TOPDOWN_OK:
        return (0.0, math.cos(h), math.sin(h), 0.0)
    # fallback: rotate the measured home orientation about base z
    dh = math.radians(yaw_deg - HOME_YAW) / 2.0
    return mul_q((math.cos(dh), 0.0, 0.0, math.sin(dh)), HOME_Q)


def make_pose(x, y, z, yaw_deg):
    return Pose((float(x), float(y), float(z)), down_quat(yaw_deg), BASE)


def goto(x, y, z, yaw_deg, tol=0.015, max_steps=400, label="", retries=2):
    if STEPS[0] > STEP_LIMIT:
        log("step limit reached, skipping", label)
        return False
    target = make_pose(x, y, z, yaw_deg)
    ok = False
    for attempt in range(retries):
        try:
            res = move_to_pose(target, tolerance=tol, max_steps=max_steps)
        except Exception as e:
            log("move_to_pose raised", label, str(e)[:300])
            res = None
        if res is not None:
            add_steps(res)
            log("move", label, "attempt", attempt, res_info(res), "total_steps", STEPS[0])
            if res_ok(res):
                ok = True
                break
            executed = 0
            try:
                executed = int(res.steps_executed)
            except Exception:
                executed = 0
            if executed == 0:
                # planning failed without motion: try the equivalent yaw + 180
                alt = yaw_deg + 180.0 if yaw_deg <= 0 else yaw_deg - 180.0
                target = make_pose(x, y, z, alt)
        if STEPS[0] > STEP_LIMIT:
            break
    if not ok:
        # last resort: report where we ended up
        try:
            p = get_robot_state().end_effector_poses["primary"].position
            log("move", label, "did not converge; ee at", [round(float(v), 3) for v in p])
        except Exception:
            pass
    return ok


def ee_position():
    p = get_robot_state().end_effector_poses["primary"].position
    return (float(p[0]), float(p[1]), float(p[2]))


# ---------------------------------------------------------------- perception
def candidates_of(segset):
    out = []
    segs = None
    try:
        segs = list(segset.segmentations)
    except Exception:
        segs = None
    if segs is None:
        try:
            segs = list(segset.masks)
        except Exception:
            segs = []
    for i, c in enumerate(segs):
        sc = None
        try:
            sc = float(c.score)
        except Exception:
            try:
                sc = float(segset.scores[i])
            except Exception:
                sc = 0.0
        bx = None
        try:
            bx = [float(v) for v in c.box_xyxy]
        except Exception:
            try:
                bx = [float(v) for v in segset.boxes[i]]
            except Exception:
                bx = None
        out.append((c, sc, bx))
    return out


def cloud_of(cand):
    pc = None
    try:
        pc = mask_to_point_cloud(cand, CAM, target_frame=BASE)
    except Exception as e:
        try:
            pc = mask_to_point_cloud(cand.mask, CAM, target_frame=BASE)
        except Exception as e2:
            log("mask_to_point_cloud failed", str(e)[:150], str(e2)[:150])
            return None, None
    pts = []
    try:
        for p in pc.points:
            pts.append((float(p[0]), float(p[1]), float(p[2])))
    except Exception as e:
        log("point read failed", str(e)[:150])
        return None, None
    cols = None
    try:
        raw = pc.colors
        if raw is not None:
            cols = []
            for c in raw:
                cols.append((float(c[0]), float(c[1]), float(c[2])))
            if len(cols) != len(pts):
                cols = None
    except Exception:
        cols = None
    return pts, cols


def segment(prompt):
    try:
        s = segment_text(CAM, prompt)
    except Exception as e:
        log("segment_text raised", prompt, str(e)[:200])
        return []
    try:
        if not s.ok:
            log("segment_text not ok", prompt)
            return []
    except Exception:
        pass
    return candidates_of(s)


def xy_stats(pts):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    zs = [p[2] for p in pts]
    return {
        "cx": 0.5 * (quant(xs, 0.05) + quant(xs, 0.95)),
        "cy": 0.5 * (quant(ys, 0.05) + quant(ys, 0.95)),
        "mx": quant(xs, 0.5),
        "my": quant(ys, 0.5),
        "ex": quant(xs, 0.95) - quant(xs, 0.05),
        "ey": quant(ys, 0.95) - quant(ys, 0.05),
        "z20": quant(zs, 0.2),
        "z50": quant(zs, 0.5),
        "z90": quant(zs, 0.9),
        "n": len(pts),
    }


def box_iou(a, b):
    if a is None or b is None:
        return 0.0
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    return inter / ua


def find_plates():
    plates = []
    for prompt in ("plate", "white plate", "round plate"):
        for c, sc, bx in segment(prompt):
            if sc < 0.25:
                continue
            pts, cols = cloud_of(c)
            if pts is None or len(pts) < 15:
                continue
            st = xy_stats(pts)
            if st["ex"] < 0.03 or st["ey"] < 0.03 or st["ex"] > 0.30 or st["ey"] > 0.30:
                continue
            dup = False
            for pl in plates:
                if math.hypot(pl["cx"] - st["cx"], pl["cy"] - st["cy"]) < 0.04:
                    dup = True
                    if sc > pl["score"]:
                        pl.update(st)
                        pl["score"] = sc
                        pl["pts"] = pts
            if not dup:
                st["score"] = sc
                st["pts"] = pts
                st["prompt"] = prompt
                plates.append(st)
        if len(plates) >= 2:
            break
    for pl in plates:
        log("plate cand", pl["prompt"], "score", round(pl["score"], 2), "c", round(pl["cx"], 3), round(pl["cy"], 3),
            "ext", round(pl["ex"], 3), round(pl["ey"], 3), "z20", round(pl["z20"], 3), "n", pl["n"])
    return plates


RED_PROMPTS = ("red box",)
BLUE_PROMPTS = ("blue box",)
BOX_PROMPTS = ("box", "package", "red box", "blue box")


def redness(cols):
    if cols is None or len(cols) == 0:
        return None
    vals = []
    for c in cols:
        tot = c[0] + c[1] + c[2] + 1e-6
        vals.append((c[0] - c[2]) / tot)
    return quant(vals, 0.5)


def find_boxes(surface_z, plates):
    clusters = []
    for prompt in BOX_PROMPTS:
        cands = segment(prompt)
        for c, sc, bx in cands[:6]:
            if sc < 0.02:
                continue
            pts, cols = cloud_of(c)
            if pts is None:
                continue
            keep = []
            keep_cols = []
            for i, p in enumerate(pts):
                if p[2] > surface_z + 0.004 and p[2] < surface_z + 0.15:
                    keep.append(p)
                    if cols is not None:
                        keep_cols.append(cols[i])
            if len(keep) < 4:
                continue
            st = xy_stats(keep)
            if st["ex"] > 0.085 or st["ey"] > 0.085:
                continue
            height = st["z90"] - surface_z
            if height < 0.007 or height > 0.12:
                continue
            if len(plates) > 0:
                dmin = min(math.hypot(pl["cx"] - st["mx"], pl["cy"] - st["my"]) for pl in plates)
                if dmin > 0.18:
                    continue
            rd = redness(keep_cols if cols is not None else None)
            entry = {"prompt": prompt, "score": sc, "box": bx, "pts": keep, "red": rd, "st": st}
            placed = False
            for cl in clusters:
                same = box_iou(cl["rep"]["box"], bx) > 0.45
                if not same:
                    same = math.hypot(cl["rep"]["st"]["mx"] - st["mx"], cl["rep"]["st"]["my"] - st["my"]) < 0.015
                if same:
                    placed = True
                    cl["scores"][prompt] = max(sc, cl["scores"].get(prompt, 0.0))
                    if prompt in ("box", "package") and (cl["rep"]["prompt"] not in ("box", "package") or sc > cl["rep"]["score"]):
                        cl["rep"] = entry
                    break
            if not placed:
                clusters.append({"rep": entry, "scores": {prompt: sc}})
    # 1) drop masks that are the union of two separate boxes
    kept = []
    for cl in clusters:
        st = cl["rep"]["st"]
        inner = []
        for other in clusters:
            if other is cl:
                continue
            ob = other["rep"]["st"]
            if ob["n"] < 25 or ob["n"] > 0.8 * st["n"]:
                continue
            if abs(ob["mx"] - st["mx"]) < 0.5 * st["ex"] + 0.005 and abs(ob["my"] - st["my"]) < 0.5 * st["ey"] + 0.005:
                inner.append(ob)
        union = False
        for i in range(len(inner)):
            for j in range(i + 1, len(inner)):
                if math.hypot(inner[i]["mx"] - inner[j]["mx"], inner[i]["my"] - inner[j]["my"]) > 0.03:
                    union = True
        if union:
            log("drop merged cluster at", round(st["mx"], 3), round(st["my"], 3))
            continue
        kept.append(cl)
    # 2) absorb fragments into the larger cluster whose footprint contains them
    bysize = []
    pool = list(kept)
    while len(pool) > 0:
        best = pool[0]
        for cl in pool:
            if cl["rep"]["st"]["n"] > best["rep"]["st"]["n"]:
                best = cl
        bysize.append(best)
        pool = [cl for cl in pool if cl is not best]
    final = []
    for cl in bysize:
        st = cl["rep"]["st"]
        host = None
        for acc in final:
            hs = acc["rep"]["st"]
            if abs(st["mx"] - hs["mx"]) < 0.5 * hs["ex"] + 0.004 and abs(st["my"] - hs["my"]) < 0.5 * hs["ey"] + 0.004:
                host = acc
                break
        if host is not None:
            for k in cl["scores"]:
                host["scores"][k] = max(host["scores"].get(k, 0.0), cl["scores"][k])
            continue
        final.append(cl)
    for cl in final:
        tot = 0.0
        for k in cl["scores"]:
            tot += cl["scores"][k]
        cl["total"] = tot
        cl["sred"] = max([cl["scores"].get(k, 0.0) for k in RED_PROMPTS])
        cl["sblue"] = max([cl["scores"].get(k, 0.0) for k in BLUE_PROMPTS])
    for cl in final:
        st = cl["rep"]["st"]
        log("box cluster c", round(st["mx"], 3), round(st["my"], 3), "ext", round(st["ex"], 3), round(st["ey"], 3),
            "top", round(st["z90"], 3), "n", st["n"], "red", cl["rep"]["red"], "total", round(cl["total"], 2),
            "sred", round(cl["sred"], 2), "sblue", round(cl["sblue"], 2), "rep", cl["rep"]["prompt"])
    return final


def classify(clusters):
    # returns dict name -> cluster for butter (red) and cream (blue)
    if len(clusters) == 0:
        return {}
    # keep the strongest four clusters by total score
    ordered = []
    pool = list(clusters)
    while len(pool) > 0 and len(ordered) < 4:
        best = pool[0]
        for cl in pool:
            if cl["total"] > best["total"]:
                best = cl
        ordered.append(best)
        pool = [cl for cl in pool if cl is not best]
    have_color = all(cl["rep"]["red"] is not None for cl in ordered)
    out = {}
    if len(ordered) == 1:
        cl = ordered[0]
        if have_color:
            out["butter" if cl["rep"]["red"] > 0.05 else "cream"] = cl
        else:
            out["butter" if cl["sred"] >= cl["sblue"] else "cream"] = cl
        return out
    # choose the pair: the two strongest clusters
    a = ordered[0]
    b = ordered[1]
    if have_color:
        ka = a["rep"]["red"]
        kb = b["rep"]["red"]
        log("color redness", round(ka, 3), round(kb, 3))
    else:
        ka = a["sred"] - a["sblue"]
        kb = b["sred"] - b["sblue"]
        log("score redness", round(ka, 3), round(kb, 3))
    if ka >= kb:
        out["butter"] = a
        out["cream"] = b
    else:
        out["butter"] = b
        out["cream"] = a
    return out


# ---------------------------------------------------------------- geometry
def box_geometry(pts, surface_z):
    top = quant([p[2] for p in pts], 0.9)
    hi = [p for p in pts if p[2] > surface_z + max(0.004, min(0.012, 0.45 * (top - surface_z)))]
    if len(hi) < 5:
        hi = pts
    toppts = [p for p in hi if p[2] > top - min(0.012, 0.5 * (top - surface_z))]
    if len(toppts) < 6:
        toppts = hi
    best_pca = None
    for subset in (toppts, hi):
        mx = sum(p[0] for p in subset) / len(subset)
        my = sum(p[1] for p in subset) / len(subset)
        sxx = sum((p[0] - mx) ** 2 for p in subset) / len(subset)
        syy = sum((p[1] - my) ** 2 for p in subset) / len(subset)
        sxy = sum((p[0] - mx) * (p[1] - my) for p in subset) / len(subset)
        th = 0.5 * math.degrees(math.atan2(2 * sxy, sxx - syy))
        tr = 0.5 * (sxx + syy)
        disc = math.sqrt(max(0.0, (0.5 * (sxx - syy)) ** 2 + sxy * sxy))
        l1 = tr + disc
        l2 = max(1e-9, tr - disc)
        rt = math.sqrt(l1 / l2)
        if best_pca is None or rt > best_pca[1]:
            best_pca = (th, rt)
    theta = best_pca[0]
    ratio = best_pca[1]
    mx = sum(p[0] for p in hi) / len(hi)
    my = sum(p[1] for p in hi) / len(hi)
    # centre: midrange along principal axes of all high points
    ux = math.cos(math.radians(theta))
    uy = math.sin(math.radians(theta))
    a_vals = [(p[0] - mx) * ux + (p[1] - my) * uy for p in hi]
    b_vals = [-(p[0] - mx) * uy + (p[1] - my) * ux for p in hi]
    a_mid = 0.5 * (quant(a_vals, 0.05) + quant(a_vals, 0.95))
    b_mid = 0.5 * (quant(b_vals, 0.05) + quant(b_vals, 0.95))
    cx = mx + a_mid * ux - b_mid * uy
    cy = my + a_mid * uy + b_mid * ux
    long_ext = quant(a_vals, 0.95) - quant(a_vals, 0.05)
    short_ext = quant(b_vals, 0.95) - quant(b_vals, 0.05)
    if ratio < 1.4:
        theta = 0.0
    return {"cx": cx, "cy": cy, "top": top, "theta": norm_yaw(theta), "ratio": ratio,
            "long": long_ext, "short": short_ext, "n": len(hi)}


def finger_conflicts(geo, yaw_deg, others, surface_z):
    cx = geo["cx"]
    cy = geo["cy"]
    fx = math.sin(math.radians(yaw_deg))
    fy = -math.cos(math.radians(yaw_deg))
    ux = math.cos(math.radians(geo["theta"]))
    uy = math.sin(math.radians(geo["theta"]))
    half_long = 0.5 * geo["long"] + 0.006
    half_short = 0.5 * geo["short"] + 0.006
    count = 0
    for p in others:
        if p[2] < surface_z + 0.004:
            continue
        # ignore fragments of the target itself (points inside its own footprint)
        du = (p[0] - cx) * ux + (p[1] - cy) * uy
        dv = -(p[0] - cx) * uy + (p[1] - cy) * ux
        if abs(du) < half_long and abs(dv) < half_short:
            continue
        a = (p[0] - cx) * fx + (p[1] - cy) * fy
        b = -(p[0] - cx) * fy + (p[1] - cy) * fx
        # open fingers: inner faces ~0.04 from centre, ~0.012 thick, ~0.02 wide (+ margin)
        if abs(a) < 0.058 and abs(b) < 0.018:
            count += 1
    return count


def choose_yaw(geo, others, surface_z):
    base = geo["theta"]
    # aligned grasp first; if a neighbour blocks the open fingers rotate, at most 45 deg
    # (a diagonal squeeze, which the demonstrations use throughout)
    options = [base, base - 15.0, base + 15.0, base - 30.0, base + 30.0, base - 45.0, base + 45.0]
    best = None
    best_c = None
    for opt in options:
        y = norm_yaw(opt)
        c = finger_conflicts(geo, y, others, surface_z)
        if c == 0:
            return y, 0
        if best_c is None or c < best_c:
            best = y
            best_c = c
    return best, best_c


# ---------------------------------------------------------------- perceive scene
def perceive():
    plates = find_plates()
    if len(plates) > 0:
        surface = min(pl["z20"] for pl in plates)
    else:
        surface = None
    boxes = []
    if surface is None:
        log("no plate found; cannot determine table surface")
    else:
        boxes = find_boxes(surface, plates)
    named = classify(boxes)
    return plates, surface, boxes, named


open_gripper()
plates, surface_z, boxes, named = perceive()
if len(named) < 2:
    log("retrying perception, found", list(named.keys()))
    plates2, surface2, boxes2, named2 = perceive()
    if len(named2) > len(named):
        plates, surface_z, boxes, named = plates2, surface2, boxes2, named2
if len(plates) == 0:
    raise ValueError("no plate detected")
if len(named) == 0:
    raise ValueError("no box detected")

# plate identity: plate1 holds the objects, plate2 is the one far from them
obj_cx = sum(named[k]["rep"]["st"]["mx"] for k in named) / len(named)
obj_cy = sum(named[k]["rep"]["st"]["my"] for k in named) / len(named)
plate2 = None
best_d = -1.0
for pl in plates:
    d = min(math.hypot(pl["cx"] - named[k]["rep"]["st"]["mx"], pl["cy"] - named[k]["rep"]["st"]["my"]) for k in named)
    if d > best_d:
        best_d = d
        plate2 = pl
log("plate2 at", round(plate2["cx"], 3), round(plate2["cy"], 3), "dist to objects", round(best_d, 3))
if best_d < 0.06:
    log("warning: plate2 close to objects; only one plate visible?")
P2X = plate2["cx"]
P2Y = plate2["cy"]
P2Z = plate2["z20"]
plate_d = max(plate2["ey"], 0.6 * plate2["ex"])
OFFSET = max(0.02, min(0.026, 0.22 * plate_d))
log("plate2 size est", round(plate2["ex"], 3), round(plate2["ey"], 3), "offset", round(OFFSET, 3), "surface", round(surface_z, 3))
REPORT["plate2"] = [round(P2X, 3), round(P2Y, 3), round(P2Z, 3)]

SLOT = {ORDER[0]: -1.0, ORDER[1]: 1.0}
placed = {}


def still_on_table(geo):
    try:
        clusters = find_boxes(surface_z, plates)
    except Exception as e:
        log("verification perception failed", str(e)[:200])
        return False
    for cl in clusters:
        st = cl["rep"]["st"]
        if st["n"] < 12:
            continue
        if st["z90"] < surface_z + 0.5 * (geo["top"] - surface_z):
            continue
        if math.hypot(st["mx"] - geo["cx"], st["my"] - geo["cy"]) < 0.03 and st["z90"] < geo["top"] + 0.02:
            return True
    return False


def pick_and_place(name, cl, other_pts, slot_sign, release_extra, verify=True):
    geo = box_geometry(cl["rep"]["pts"], surface_z)
    yaw, conflicts = choose_yaw(geo, other_pts, surface_z)
    gz = max(geo["top"] - 0.018, surface_z + 0.005)
    log(name, "geo c", round(geo["cx"], 3), round(geo["cy"], 3), "top", round(geo["top"], 3), "theta", round(geo["theta"], 1),
        "ratio", round(geo["ratio"], 2), "long", round(geo["long"], 3), "short", round(geo["short"], 3),
        "yaw", round(yaw, 1), "conflicts", conflicts, "gz", round(gz, 3))
    REPORT[name + "_grasp"] = [round(geo["cx"], 3), round(geo["cy"], 3), round(gz, 3), round(yaw, 1)]
    open_gripper()
    goto(geo["cx"], geo["cy"], gz + 0.12, yaw, tol=0.02, label=name + " pregrasp")
    goto(geo["cx"], geo["cy"], gz + 0.04, yaw, tol=0.015, label=name + " approach")
    # final descent may legitimately stop short on contact: one attempt, unless planning failed
    if not goto(geo["cx"], geo["cy"], gz, yaw, tol=0.012, max_steps=200, label=name + " grasp", retries=1):
        try:
            p_now = ee_position()
            if abs(p_now[2] - gz) > 0.02:
                goto(geo["cx"], geo["cy"], gz, yaw, tol=0.012, max_steps=200, label=name + " grasp retry", retries=1)
        except Exception:
            pass
    try:
        cres = close_gripper()
        add_steps(cres)
        log(name, "close", res_info(cres))
    except Exception as e:
        log(name, "close raised", str(e)[:200])
    g_after_close = gripper_reading()
    lift_z = gz + 0.15
    goto(geo["cx"], geo["cy"], lift_z, yaw, tol=0.02, label=name + " lift")
    g_after_lift = gripper_reading()
    log(name, "gripper after close", g_after_close, "after lift", g_after_lift)
    held = True
    if verify and (g_after_lift is None or g_after_lift < 0.004):
        # the reading may be the command rather than the jaw; check the table instead
        still = still_on_table(geo)
        log(name, "still on table after lift:", still)
        if still:
            held = False
    if not held:
        return False, geo
    # placement: rotate so the box long axis lies along base x, place side by side along y
    place_yaw = norm_yaw(yaw - geo["theta"])
    tx = P2X
    ty = P2Y + slot_sign * OFFSET
    rz = gz + max(0.0, P2Z - surface_z) + 0.03 + release_extra
    goto(tx, ty, lift_z, place_yaw, tol=0.02, label=name + " transport")
    goto(tx, ty, rz, place_yaw, tol=0.015, label=name + " lower")
    try:
        ores = open_gripper()
        add_steps(ores)
        log(name, "open", res_info(ores))
    except Exception as e:
        log(name, "open raised", str(e)[:200])
    goto(tx, ty, rz + 0.12, place_yaw, tol=0.02, label=name + " retreat")
    placed[name] = (tx, ty)
    return True, geo


OTHERS = {}


def other_points(name):
    if name in OTHERS:
        return OTHERS[name]
    pts = []
    for k in named:
        if k != name:
            pts = pts + list(named[k]["rep"]["pts"])
    return pts


for idx, name in enumerate(ORDER):
    if STEPS[0] > STEP_LIMIT:
        log("out of steps before", name)
        break
    if idx > 0:
        # re-observe from home: the first pick may have nudged this object
        try:
            hres = go_home()
            add_steps(hres)
            log("go_home", res_info(hres))
        except Exception as e:
            log("go_home raised", str(e)[:200])
        old = named.get(name)
        pl_new, s_new, boxes_new, named_new = perceive()
        cand = None
        if old is not None:
            ox = old["rep"]["st"]["mx"]
            oy = old["rep"]["st"]["my"]
            bestd = None
            for cl in boxes_new:
                st = cl["rep"]["st"]
                if math.hypot(st["mx"] - P2X, st["my"] - P2Y) < 0.06:
                    continue  # already on plate2
                d = math.hypot(st["mx"] - ox, st["my"] - oy)
                if d < 0.08 and (bestd is None or d < bestd):
                    bestd = d
                    cand = cl
        elif name in named_new:
            cand = named_new[name]
        if cand is not None:
            named[name] = cand
            log(name, "re-localized")
            near = []
            for cl in boxes_new:
                if cl is cand:
                    continue
                st = cl["rep"]["st"]
                if math.hypot(st["mx"] - P2X, st["my"] - P2Y) < 0.06:
                    continue
                if math.hypot(st["mx"] - cand["rep"]["st"]["mx"], st["my"] - cand["rep"]["st"]["my"]) < 0.02:
                    continue
                near = near + list(cl["rep"]["pts"])
            OTHERS[name] = near
        else:
            log(name, "re-localization failed; using initial estimate")
    if name not in named:
        log("object not detected:", name)
        continue
    attempt_ok = False
    for attempt in range(2):
        if STEPS[0] > STEP_LIMIT:
            break
        ok, geo = pick_and_place(name, named[name], other_points(name), SLOT[name], 0.0 if idx == 0 else 0.015, verify=(attempt == 0))
        if ok:
            attempt_ok = True
            break
        log(name, "grasp appears empty; retrying")
        open_gripper()
        pl_r, s_r, boxes_r, named_r = perceive()
        cand = None
        bestd = None
        for cl in boxes_r:
            st = cl["rep"]["st"]
            if math.hypot(st["mx"] - P2X, st["my"] - P2Y) < 0.06:
                continue
            d = math.hypot(st["mx"] - geo["cx"], st["my"] - geo["cy"])
            if d < 0.10 and (bestd is None or d < bestd):
                bestd = d
                cand = cl
        if cand is not None:
            named[name] = cand
    REPORT[name + "_placed"] = attempt_ok

REPORT["steps"] = STEPS[0]
REPORT["placed"] = placed
log("done; steps", STEPS[0])
result = REPORT

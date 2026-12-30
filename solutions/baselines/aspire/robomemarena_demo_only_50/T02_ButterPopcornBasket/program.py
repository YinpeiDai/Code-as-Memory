import math

# T02_ButterPopcornBasket — pick butter into a basket, then popcorn into the same basket.
# Every pose below is derived at runtime from agentview RGB-D perception; the only constants
# are generic relative offsets, tolerances and quantiles.

CAM = "agentview"
BUTTER_PROMPTS = ("butter box", "butter")
BUTTER_FALLBACK = ("red box", "orange box")
POPCORN_PROMPTS = ("popcorn box", "popcorn")
POPCORN_FALLBACK = ("blue box", "blue and white box")
GENERIC_PROMPTS = ("small box", "box", "package")
BASKET_PROMPTS = ("basket", "wicker basket", "white basket", "storage basket", "bin")

PRE_GRASP_ABOVE_TOP = 0.10      # pre-grasp height above the object's observed top
GRASP_ABOVE_TABLE = 0.003       # fingertip centre just above the table (flat boxes)
GRASP_BELOW_TOP_FALLBACK = 0.011
TRANSIT_ABOVE_RIM = 0.16
RELEASE_ABOVE_RIM = 0.09
SEGMENT_LEN = 0.15

LOG = []
REPORT = {}
STEPS = {"total": 0}


def log(*parts):
    msg = " ".join(str(p) for p in parts)
    print(msg)
    LOG.append(msg)


def quantile(values, fraction):
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 0:
        return 0.0
    idx = int(round((len(ordered) - 1) * fraction))
    return ordered[max(0, min(len(ordered) - 1, idx))]


def r3(values):
    return [round(float(v), 4) for v in values]


def pts_list(cloud):
    try:
        raw = cloud.points
    except Exception:
        return []
    out = []
    try:
        for p in raw:
            x = float(p[0])
            y = float(p[1])
            z = float(p[2])
            if x == x and y == y and z == z:
                out.append((x, y, z))
    except Exception:
        return []
    return out


def stats(pts):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    zs = [p[2] for p in pts]
    s = {
        "n": len(pts),
        "med": (quantile(xs, 0.5), quantile(ys, 0.5), quantile(zs, 0.5)),
        "mid": ((quantile(xs, 0.05) + quantile(xs, 0.95)) / 2.0,
                (quantile(ys, 0.05) + quantile(ys, 0.95)) / 2.0),
        "ext": (quantile(xs, 0.95) - quantile(xs, 0.05),
                quantile(ys, 0.95) - quantile(ys, 0.05),
                quantile(zs, 0.95) - quantile(zs, 0.05)),
        "top": quantile(zs, 0.9),
        "z95": quantile(zs, 0.95),
        "z05": quantile(zs, 0.05),
    }
    return s


def dist2(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


def dist3(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


# ---------------------------------------------------------------- quaternions (wxyz)
def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2)


def qrot(q, v):
    p = (0.0, v[0], v[1], v[2])
    qc = (q[0], -q[1], -q[2], -q[3])
    r = qmul(qmul(q, p), qc)
    return (r[1], r[2], r[3])


def qnorm(q):
    n = math.sqrt(sum(c * c for c in q))
    if n < 1e-9:
        return q
    return tuple(c / n for c in q)


def wrap_half_turn(angle):
    # wrap to [-pi/2, pi/2] (a parallel gripper is symmetric under pi)
    while angle > math.pi / 2:
        angle -= math.pi
    while angle < -math.pi / 2:
        angle += math.pi
    return angle


# ---------------------------------------------------------------- robot state / motion
def eef_pose():
    state = get_robot_state()
    pose = state.end_effector_poses["primary"]
    pos = [float(v) for v in pose.position]
    quat = [float(v) for v in pose.quaternion_wxyz]
    return pos, quat


def add_steps(res):
    try:
        n = int(res.steps_executed)
        STEPS["total"] += n
        return n
    except Exception:
        return -1


def goto(pos, quat, tol=0.01, max_steps=300, label="", accept_err=0.012, retries=1):
    err = 99.0
    use_planner = False
    for attempt in range(retries + 1):
        ok = False
        status = "?"
        nsteps = -1
        try:
            target = Pose(tuple(float(v) for v in pos), tuple(float(v) for v in quat), BASE)
            if use_planner:
                res = move_to_pose(target, tolerance=tol, max_steps=max(max_steps, 400),
                                   strategy=MotionStrategy(pose_planner="curobo-integrated"))
            else:
                res = move_to_pose(target, tolerance=tol, max_steps=max_steps)
            nsteps = add_steps(res)
            try:
                ok = bool(res.ok)
            except Exception:
                ok = False
            try:
                status = str(res.status)
            except Exception:
                status = "?"
            if not ok:
                try:
                    status = status + " err=" + str(res.error)
                except Exception:
                    pass
        except Exception as exc:
            status = "exception " + str(exc)
        try:
            cur, cq = eef_pose()
            err = dist3(cur, pos)
        except Exception:
            cur = None
            err = 99.0
        log("goto", label, "planner" if use_planner else "interp", "target", r3(pos), "ok", ok, "steps", nsteps, "err", round(err, 4), "status", status[:200])
        if err <= accept_err:
            break
        # a refusal that never moved the arm: retry once with integrated collision-aware planning
        use_planner = (nsteps == 0) or status.startswith("exception")
    return err


def goto_path(pos, quat, tol=0.01, label="", seg_len=SEGMENT_LEN, final_steps=300):
    try:
        cur, cq = eef_pose()
    except Exception:
        return goto(pos, quat, tol=tol, max_steps=final_steps, label=label)
    d = dist3(cur, pos)
    n = max(1, int(math.ceil(d / seg_len)))
    for k in range(1, n):
        f = float(k) / n
        mid = [cur[i] + (pos[i] - cur[i]) * f for i in range(3)]
        goto(mid, quat, tol=0.03, max_steps=250, label=label + "_via" + str(k), accept_err=0.04, retries=0)
    return goto(pos, quat, tol=tol, max_steps=final_steps, label=label)


# ---------------------------------------------------------------- perception
def red_minus_blue(cloud):
    # normalised (R - B) / (R + G + B) of the cloud colours, None when unavailable
    try:
        cols = cloud.colors
        n = 0
        sr = 0.0
        sg = 0.0
        sb = 0.0
        for col in cols:
            sr += float(col[0])
            sg += float(col[1])
            sb += float(col[2])
            n += 1
        if n == 0:
            return None
        tot = sr + sg + sb
        if tot <= 0:
            return None
        return (sr - sb) / tot
    except Exception:
        return None


def cand_score(found, idx, cand):
    try:
        return float(cand.score)
    except Exception:
        pass
    try:
        return float(found.scores[idx])
    except Exception:
        return 0.5


def seg_candidates(prompt, camera=CAM, max_cands=6):
    out = []
    try:
        found = segment_text(camera, prompt)
    except Exception as exc:
        log("segment_text exception", prompt, str(exc)[:120])
        return out
    try:
        ok = bool(found.ok)
    except Exception:
        ok = False
    if not ok:
        log("segment_text not ok", prompt)
        return out
    segs = []
    try:
        segs = list(found.segmentations)
    except Exception:
        try:
            segs = list(found.masks)
        except Exception:
            segs = []
    for idx, cand in enumerate(segs[:max_cands]):
        sc = cand_score(found, idx, cand)
        try:
            cloud = mask_to_point_cloud(cand, camera, target_frame=BASE)
        except Exception as exc:
            log("mask_to_point_cloud exception", prompt, idx, str(exc)[:120])
            continue
        pts = pts_list(cloud)
        if len(pts) < 3:
            continue
        out.append({"prompt": prompt, "score": sc, "pts": pts, "stats": stats(pts), "rb": red_minus_blue(cloud)})
    if len(out) == 0:
        # fall back to the composed top-1 helper
        try:
            loc = localize_object(prompt, camera_name=camera, target_frame=BASE)
            if bool(loc.ok):
                pts = pts_list(loc.point_cloud)
                if len(pts) >= 3:
                    out.append({"prompt": prompt, "score": 0.4, "pts": pts, "stats": stats(pts)})
        except Exception as exc:
            log("localize_object exception", prompt, str(exc)[:120])
    for c in out:
        s = c["stats"]
        log("  cand", prompt, "score", round(c["score"], 3), "n", s["n"], "med", r3(s["med"]), "ext", r3(s["ext"]), "top", round(s["top"], 4))
    return out


def small_object_ok(c):
    s = c["stats"]
    return s["ext"][2] < 0.06 and max(s["ext"][0], s["ext"][1]) < 0.15


def object_candidates(prompts, fallback):
    cands = []
    for p in prompts:
        for c in seg_candidates(p):
            if small_object_ok(c):
                cands.append(c)
    if len(cands) == 0:
        for p in fallback:
            for c in seg_candidates(p):
                if small_object_ok(c):
                    c["score"] = c["score"] * 0.6
                    cands.append(c)
    return cands


def best_score(cands):
    best = None
    for c in cands:
        if best is None or c["score"] > best["score"]:
            best = c
    return best


def choose_pair(bcands, pcands):
    best = None
    best_val = -1.0
    for b in bcands:
        for p in pcands:
            if dist2(b["stats"]["med"], p["stats"]["med"]) < 0.03:
                continue
            v = b["score"] + p["score"]
            if v > best_val:
                best_val = v
                best = (b, p)
    if best is not None:
        return best
    b = best_score(bcands)
    p = best_score(pcands)
    return (b, p)


def split_cloud(pts, depth=0):
    if len(pts) < 40 or depth > 2:
        return [pts]
    s = stats(pts)
    axis = 0 if s["ext"][0] >= s["ext"][1] else 1
    if s["ext"][axis] < 0.25:
        return [pts]
    vals = sorted(p[axis] for p in pts)
    lo = int(len(vals) * 0.15)
    hi = int(len(vals) * 0.85)
    best_gap = 0.0
    cut = None
    for i in range(lo, hi):
        g = vals[i + 1] - vals[i]
        if g > best_gap:
            best_gap = g
            cut = (vals[i] + vals[i + 1]) / 2.0
    if cut is None or best_gap < 0.012:
        return [pts]
    a = [p for p in pts if p[axis] <= cut]
    b = [p for p in pts if p[axis] > cut]
    log("  split basket cloud axis", axis, "gap", round(best_gap, 4), "at", round(cut, 4), len(a), len(b))
    return split_cloud(a, depth + 1) + split_cloud(b, depth + 1)


def clean_basket_points(pts, ref_z):
    # drop mask bleed onto background / floor: keep a band above the table and near the median
    kept = pts
    if ref_z is not None:
        kept = [p for p in kept if ref_z - 0.03 < p[2] < ref_z + 0.40]
    if len(kept) < 10:
        return kept
    mx = quantile([p[0] for p in kept], 0.5)
    my = quantile([p[1] for p in kept], 0.5)
    kept = [p for p in kept if abs(p[0] - mx) < 0.30 and abs(p[1] - my) < 0.30]
    # the basket surface is continuous from the table to the rim; cut at the first vertical gap
    zs = sorted(p[2] for p in kept)
    start = len(zs) // 2
    for i in range(start, len(zs) - 1):
        if zs[i + 1] - zs[i] > 0.02:
            limit = zs[i] + 0.001
            kept = [p for p in kept if p[2] <= limit]
            log("  basket z-gap cut at", round(limit, 4))
            break
    return kept


def find_basket(ref_z, avoid_xy):
    cands = []
    for p in BASKET_PROMPTS:
        raw = seg_candidates(p)
        for c in raw:
            for part in split_cloud(clean_basket_points(c["pts"], ref_z)):
                if len(part) < 30:
                    continue
                s = stats(part)
                span = max(s["ext"][0], s["ext"][1])
                rim = s["z95"]
                okk = 0.06 <= span <= 0.35
                if ref_z is not None:
                    okk = okk and (0.04 <= rim - ref_z <= 0.35)
                for a in avoid_xy:
                    if dist2((s["mid"][0], s["mid"][1]), a) < 0.05:
                        okk = False
                log("  basket part", p, "score", round(c["score"], 3), "n", s["n"], "mid", r3(s["mid"]), "span", round(span, 3), "rim", round(rim, 4), "valid", okk)
                if okk:
                    cands.append({"score": c["score"], "stats": s, "prompt": p})
        if len(cands) >= 2:
            break
    if len(cands) == 0:
        return None, []
    strong = [c for c in cands if c["score"] >= 0.25]
    pool = strong if len(strong) > 0 else cands
    # dedupe
    uniq = []
    ordered = []
    rest = list(pool)
    while len(rest) > 0:
        top_c = best_score(rest)
        ordered.append(top_c)
        rest = [c for c in rest if c is not top_c]
    for c in ordered:
        dup = False
        for u in uniq:
            if dist2(u["stats"]["mid"], c["stats"]["mid"]) < 0.06:
                dup = True
        if not dup:
            uniq.append(c)
    # the demonstrations always use the basket nearer the robot base
    nearest = None
    nearest_d = None
    for c in uniq:
        d = math.sqrt(c["stats"]["mid"][0] ** 2 + c["stats"]["mid"][1] ** 2)
        log("  basket option mid", r3(c["stats"]["mid"]), "dist_to_base", round(d, 3), "score", round(c["score"], 3))
        if nearest_d is None or d < nearest_d:
            nearest_d = d
            nearest = c
    return nearest, uniq


def table_height_near(xy, top):
    try:
        loc = localize_object("table", camera_name=CAM, target_frame=BASE)
        if not bool(loc.ok):
            return None
        cloud = loc.point_cloud
    except Exception as exc:
        log("table localize exception", str(exc)[:120])
        return None
    pts = []
    try:
        cropped = crop_point_cloud(cloud, (xy[0] - 0.12, xy[1] - 0.12, top - 0.08), (xy[0] + 0.12, xy[1] + 0.12, top + 0.02))
        pts = pts_list(cropped)
    except Exception:
        pts = []
    if len(pts) < 10:
        pts = [p for p in pts_list(cloud) if abs(p[0] - xy[0]) < 0.12 and abs(p[1] - xy[1]) < 0.12]
    ring = [p for p in pts if 0.045 < dist2(p, xy) < 0.12 and top - 0.08 < p[2] < top + 0.02]
    if len(ring) < 10:
        return None
    return quantile([p[2] for p in ring], 0.5)


def object_yaw_delta(pts, top, home_quat):
    face = [p for p in pts if p[2] > top - 0.006]
    if len(face) < 10:
        return 0.0, 0.0
    mx = sum(p[0] for p in face) / len(face)
    my = sum(p[1] for p in face) / len(face)
    cxx = sum((p[0] - mx) ** 2 for p in face) / len(face)
    cyy = sum((p[1] - my) ** 2 for p in face) / len(face)
    cxy = sum((p[0] - mx) * (p[1] - my) for p in face) / len(face)
    theta = 0.5 * math.atan2(2 * cxy, cxx - cyy)
    tr = cxx + cyy
    det = cxx * cyy - cxy * cxy
    disc = math.sqrt(max(0.0, tr * tr / 4 - det))
    l1 = tr / 2 + disc
    l2 = max(1e-12, tr / 2 - disc)
    aspect = math.sqrt(l1 / l2)
    close_axis = qrot(home_quat, (0.0, 1.0, 0.0))
    close_ang = math.atan2(close_axis[1], close_axis[0])
    delta = wrap_half_turn(theta + math.pi / 2 - close_ang)
    log("  yaw: long axis", round(math.degrees(theta), 1), "aspect", round(aspect, 2), "close axis", round(math.degrees(close_ang), 1), "delta", round(math.degrees(delta), 1))
    if aspect < 1.3 or abs(delta) < math.radians(12):
        return 0.0, aspect
    return delta, aspect


def relocate(prompts, fallback, prior_xy, radius):
    cands = object_candidates(prompts, fallback)
    best = None
    for c in cands:
        d = dist2(c["stats"]["med"], prior_xy)
        if d <= radius and (best is None or c["score"] > best["score"]):
            best = c
    return best


# ---------------------------------------------------------------- pick & place
def pick(name, obj, prompts, fallback, home_quat, transit_z):
    for attempt in range(2):
        s = obj["stats"]
        x, y = s["med"][0], s["med"][1]
        top = s["top"]
        table_z = table_height_near((x, y), top)
        if table_z is not None and 0.004 < top - table_z < 0.06:
            grasp_z = min(table_z + GRASP_ABOVE_TABLE, top - 0.005)
        else:
            grasp_z = top - GRASP_BELOW_TOP_FALLBACK
        delta, aspect = object_yaw_delta(obj["pts"], top, home_quat)
        quat = qnorm(qmul((math.cos(delta / 2), 0.0, 0.0, math.sin(delta / 2)), home_quat))
        log(name, "attempt", attempt, "xy", r3((x, y)), "top", round(top, 4), "table", table_z, "grasp_z", round(grasp_z, 4), "yaw_delta_deg", round(math.degrees(delta), 1))
        REPORT[name + "_grasp_" + str(attempt)] = {"xy": r3((x, y)), "top": round(top, 4), "grasp_z": round(grasp_z, 4), "table_z": table_z}
        pre_z = max(top + PRE_GRASP_ABOVE_TOP, grasp_z + 0.08)
        open_gripper()
        cur, cq = eef_pose()
        if cur[2] < pre_z - 0.02:
            goto((cur[0], cur[1], pre_z + 0.04), quat, tol=0.03, label=name + "_raise", accept_err=0.04, retries=0)
        goto_path((x, y, pre_z), quat, tol=0.01, label=name + "_pregrasp")
        goto((x, y, grasp_z), quat, tol=0.008, max_steps=250, label=name + "_grasp", accept_err=0.008)
        try:
            cres = close_gripper()
            add_steps(cres)
            log(name, "close_gripper ok", bool(cres.ok))
        except Exception as exc:
            log(name, "close_gripper exception", str(exc)[:120])
        goto((x, y, grasp_z + 0.06), quat, tol=0.02, label=name + "_lift1", accept_err=0.02, retries=0)
        goto_path((x, y, transit_z), quat, tol=0.02, label=name + "_lift2")
        # verify: is the object still lying where it was?
        left = relocate(prompts, fallback, (x, y), 0.03)
        failed = False
        if left is not None:
            ls = left["stats"]
            if ls["n"] >= 5 and left["score"] >= 0.3 and ls["top"] < top + 0.01:
                failed = True
        log(name, "grasp verification failed" if failed else "grasp verification passed")
        REPORT[name + "_verified_" + str(attempt)] = not failed
        if not failed:
            return quat
        if attempt == 0:
            open_gripper()
            obj = left
    return quat


def place(name, basket, quat, transit_z):
    bs = basket["stats"]
    bx, by = bs["mid"][0], bs["mid"][1]
    rim = bs["z95"]
    release_z = rim + RELEASE_ABOVE_RIM
    goto_path((bx, by, transit_z), quat, tol=0.015, label=name + "_over_basket")
    goto((bx, by, release_z), quat, tol=0.015, label=name + "_lower", accept_err=0.02)
    try:
        ores = open_gripper()
        add_steps(ores)
    except Exception as exc:
        log(name, "open_gripper exception", str(exc)[:120])
    goto((bx, by, transit_z), quat, tol=0.03, label=name + "_retreat", accept_err=0.04, retries=0)


def main():
    ctx = get_task_context()
    lang = str(ctx.language)
    REPORT["language"] = lang
    log("task:", lang)
    try:
        log("controller:", str(cam_robomemarena.get_controller_metadata())[:600])
    except Exception as exc:
        log("controller metadata unavailable", str(exc)[:80])

    home_pos, home_quat = eef_pose()
    home_quat = qnorm(tuple(home_quat))
    log("home eef", r3(home_pos), "quat", r3(home_quat))
    try:
        open_gripper()
    except Exception:
        pass

    bcands = object_candidates(BUTTER_PROMPTS, BUTTER_FALLBACK)
    pcands = object_candidates(POPCORN_PROMPTS, POPCORN_FALLBACK)
    if len(bcands) == 0 or len(pcands) == 0:
        # last resort: generic box prompts, identity from colour (butter red/orange, popcorn blue)
        generic = object_candidates(GENERIC_PROMPTS, ())
        log("generic candidates", len(generic))
        for c in generic:
            rb = c["rb"]
            bonus = 0.0
            if rb is not None and rb > 0.05:
                bonus = 0.15
            if rb is not None and rb < -0.05:
                bonus = -0.15
            if len([b for b in bcands if b["prompt"] not in GENERIC_PROMPTS]) == 0:
                bcands.append({"prompt": c["prompt"], "score": 0.4 * c["score"] + bonus, "pts": c["pts"], "stats": c["stats"], "rb": rb})
            if len([q for q in pcands if q["prompt"] not in GENERIC_PROMPTS]) == 0:
                pcands.append({"prompt": c["prompt"], "score": 0.4 * c["score"] - bonus, "pts": c["pts"], "stats": c["stats"], "rb": rb})
    butter, popcorn = choose_pair(bcands, pcands)
    if butter is None:
        raise ValueError("butter not found")
    log("butter at", r3(butter["stats"]["med"]), "score", round(butter["score"], 3))
    if popcorn is not None:
        log("popcorn at", r3(popcorn["stats"]["med"]), "score", round(popcorn["score"], 3))
    tops = [butter["stats"]["top"]]
    avoid = [(butter["stats"]["med"][0], butter["stats"]["med"][1])]
    if popcorn is not None:
        tops.append(popcorn["stats"]["top"])
        avoid.append((popcorn["stats"]["med"][0], popcorn["stats"]["med"][1]))
    ref_z = min(tops) - 0.012

    basket, all_baskets = find_basket(ref_z, avoid)
    if basket is None:
        basket, all_baskets = find_basket(None, avoid)
    if basket is None:
        raise ValueError("basket not found")
    log("chosen basket mid", r3(basket["stats"]["mid"]), "rim", round(basket["stats"]["z95"], 4), "of", len(all_baskets))
    REPORT["basket"] = {"mid": r3(basket["stats"]["mid"]), "rim": round(basket["stats"]["z95"], 4), "count": len(all_baskets)}
    transit_z = basket["stats"]["z95"] + TRANSIT_ABOVE_RIM

    quat = pick("butter", butter, BUTTER_PROMPTS, BUTTER_FALLBACK, home_quat, transit_z)
    place("butter", basket, quat, transit_z)
    log("steps so far", STEPS["total"])

    # re-observe popcorn (it may have been nudged)
    if popcorn is not None:
        again = relocate(POPCORN_PROMPTS, POPCORN_FALLBACK, (popcorn["stats"]["med"][0], popcorn["stats"]["med"][1]), 0.08)
        if again is not None:
            popcorn = again
    else:
        cands = [c for c in object_candidates(POPCORN_PROMPTS, POPCORN_FALLBACK)
                 if dist2(c["stats"]["med"], basket["stats"]["mid"]) > 0.12]
        popcorn = best_score(cands)
    if popcorn is None:
        raise ValueError("popcorn not found")
    log("popcorn at", r3(popcorn["stats"]["med"]))
    quat2 = pick("popcorn", popcorn, POPCORN_PROMPTS, POPCORN_FALLBACK, home_quat, transit_z)
    place("popcorn", basket, quat2, transit_z)
    log("steps total", STEPS["total"])
    REPORT["done"] = True


BASE = get_robot_state().base_frame
try:
    main()
except Exception as exc:
    REPORT["error"] = str(exc)[:300]
    log("ERROR", str(exc)[:300])
REPORT["steps"] = STEPS["total"]
REPORT["log_tail"] = LOG[-40:]
result = REPORT

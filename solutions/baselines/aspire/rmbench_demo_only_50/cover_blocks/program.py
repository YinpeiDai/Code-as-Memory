# cover_blocks v02 (shorter lifts) -- written from the 50 demonstrations alone (zero simulator attempts).
#
# Strategy (mirrors the expert's structure, every pose derived at runtime):
#   1. Perceive the three coloured cubes and the three lids in the head camera.
#   2. Cover the cubes left->right (head-camera viewpoint), each with the nearest
#      unused lid, using the arm whose home is closest in x.  Remember which colour
#      sits under which lid (memory: once covered the colour is no longer visible).
#   3. Uncover in the colour order named by the instruction, returning every lid to
#      the spot it originally came from.
# Grasp: top-down on the lid handle.  Tool orientation = home orientation pitched 90 deg
# down about the tool y axis; grasp height = observed handle top + GRASP_DZ (gripper
# frame-to-fingertip offset, a generic relative offset).
import math

GRASP_DZ = 0.13      # EE frame above the handle top when the fingers enclose the handle
HOVER_DZ = 0.08      # pre-grasp / retreat height above the grasp height
CARRY_DZ = 0.075     # transport height above the grasp height (lid bottom ~3 cm over cube tops)
RELEASE_DZ = 0.008   # release slightly above grasp height (lid rests on the table)
CAMERA = "head"
STEP_LIMIT = 1500    # native episode cap (control profile); used only to skip optional homing

LOG = []
STEPS = [0]
TERMINAL = [False]


def log(*args):
    text = " ".join(str(a) for a in args)
    print(text)
    if len(LOG) < 400:
        LOG.append(text)


def quantile(values, fraction):
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return 0.0
    return ordered[int((len(ordered) - 1) * fraction)]


def median(values):
    return quantile(values, 0.5)


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )


def qnorm(q):
    n = math.sqrt(sum(float(v) * float(v) for v in q))
    return tuple(float(v) / n for v in q)


def account(res, label):
    ok = False
    n = 0
    status = ""
    try:
        ok = bool(res.ok)
    except Exception:
        ok = False
    try:
        n = int(res.steps_executed)
    except Exception:
        n = 0
    try:
        status = str(res.status)
    except Exception:
        status = ""
    term = False
    try:
        term = bool(res.terminated)
    except Exception:
        term = False
    trunc = False
    try:
        trunc = bool(res.truncated)
    except Exception:
        trunc = False
    try:
        if bool(res.done):
            term = True
    except Exception:
        pass
    err = ""
    if not ok:
        try:
            err = str(res.error)[:300]
        except Exception:
            err = ""
    STEPS[0] += n
    log("[" + label + "] ok=" + str(ok) + " steps=" + str(n) + " total=" + str(STEPS[0])
        + " status=" + status + " term=" + str(term) + " trunc=" + str(trunc) + " " + err)
    if term or trunc:
        TERMINAL[0] = True
    return ok


def ee_pos(arm):
    st = get_robot_state()
    p = st.end_effector_poses[arm].position
    return (float(p[0]), float(p[1]), float(p[2]))


def joints_of(arm):
    st = get_robot_state()
    return [float(v) for v in st.joint_positions[arm]]


def dist3(a, b):
    return math.sqrt(sum((float(a[i]) - float(b[i])) ** 2 for i in range(3)))


def dist2(a, b):
    return math.sqrt((float(a[0]) - float(b[0])) ** 2 + (float(a[1]) - float(b[1])) ** 2)


def ik_joints(ik):
    try:
        return [float(v) for v in ik.joint_positions]
    except Exception:
        pass
    try:
        return [float(v) for v in ik.solution]
    except Exception:
        return None


# ---------------------------------------------------------------- setup
ctx = get_task_context()
LANG = str(ctx.language)
STATE0 = get_robot_state()
BASE = STATE0.base_frame
log("language:", LANG)
log("base_frame:", BASE)
try:
    log("controller:", str(cam_rmbench.get_controller_metadata())[:2500])
except Exception as exc:
    log("controller metadata unavailable", exc)
try:
    log("task meta:", str(cam_rmbench.get_task_metadata())[:1500])
except Exception as exc:
    log("task metadata unavailable", exc)

ARMS = ("primary", "secondary")
HOME_J = {}
HOME_P = {}
DOWN_Q = {}
PITCH_DOWN = (math.cos(math.pi / 4.0), 0.0, math.sin(math.pi / 4.0), 0.0)
for arm_name in ARMS:
    HOME_J[arm_name] = [float(v) for v in STATE0.joint_positions[arm_name]]
    pose0 = STATE0.end_effector_poses[arm_name]
    HOME_P[arm_name] = tuple(float(v) for v in pose0.position)
    DOWN_Q[arm_name] = qnorm(qmul(tuple(float(v) for v in pose0.quaternion_wxyz), PITCH_DOWN))
    log("arm", arm_name, "home_p", [round(v, 3) for v in HOME_P[arm_name]],
        "home_j", [round(v, 3) for v in HOME_J[arm_name]],
        "down_q", [round(v, 3) for v in DOWN_Q[arm_name]])

AWAY = {"primary": False, "secondary": False}


# ---------------------------------------------------------------- motion
def goto(arm, xyz, label, tol=0.015):
    if TERMINAL[0]:
        return False
    pose = Pose((float(xyz[0]), float(xyz[1]), float(xyz[2])), DOWN_Q[arm], BASE)
    AWAY[arm] = True
    ok = False
    try:
        res = move_to_pose(pose, tolerance=tol, max_steps=300, arm=arm)
        ok = account(res, label)
    except Exception as exc:
        log("[" + label + "] move_to_pose exception", exc)
    err = dist3(ee_pos(arm), xyz)
    if ok or err < 0.015 or TERMINAL[0]:
        if not ok:
            log("[" + label + "] accepted with err", round(err, 4))
        return True
    log("[" + label + "] pose err", round(err, 4), "-> IK fallback")
    for seed in (joints_of(arm), None):
        try:
            if seed is None:
                ik = solve_ik(pose, arm=arm)
            else:
                ik = solve_ik(pose, seed_joints=seed, arm=arm)
        except Exception as exc:
            log("[" + label + "] solve_ik exception", exc)
            continue
        if not ik.ok:
            try:
                log("[" + label + "] ik failed", str(ik.error)[:200])
            except Exception:
                log("[" + label + "] ik failed")
            continue
        target = ik_joints(ik)
        if target is None:
            continue
        try:
            res2 = move_to_joints(target, tolerance=0.01, max_steps=200, arm=arm)
            account(res2, label + "/ik")
        except Exception as exc:
            log("[" + label + "] move_to_joints exception", exc)
        break
    err = dist3(ee_pos(arm), xyz)
    log("[" + label + "] final err", round(err, 4))
    return err < 0.03


def go_arm_home(arm):
    if TERMINAL[0]:
        return
    ok = False
    try:
        res = move_to_joints(HOME_J[arm], tolerance=0.02, max_steps=200, arm=arm)
        ok = account(res, "home-" + arm)
    except Exception as exc:
        log("home move_to_joints exception", exc)
    if not ok and not TERMINAL[0]:
        if dist3(ee_pos(arm), HOME_P[arm]) > 0.03:
            try:
                account(go_home(arm=arm), "go_home-" + arm)
            except Exception as exc:
                log("go_home exception", exc)
    AWAY[arm] = False


def grip(arm, close, label):
    if TERMINAL[0]:
        return False
    try:
        if close:
            res = close_gripper(arm=arm)
        else:
            res = open_gripper(arm=arm)
        return account(res, label)
    except Exception as exc:
        log("[" + label + "] gripper exception", exc)
        return False


def choose_arm(x):
    dp = abs(float(x) - HOME_P["primary"][0])
    ds = abs(float(x) - HOME_P["secondary"][0])
    if dp <= ds + 0.03:
        return "primary"
    return "secondary"


def claim_arm(x):
    arm = choose_arm(x)
    other = "secondary" if arm == "primary" else "primary"
    if AWAY[other]:
        if STEPS[0] < STEP_LIMIT - 250:
            go_arm_home(other)
        else:
            log("budget low (" + str(STEPS[0]) + "), skipping homing of", other)
    return arm


# ---------------------------------------------------------------- perception
def cloud_points(pc):
    pts = []
    try:
        for p in pc.points:
            pts.append((float(p[0]), float(p[1]), float(p[2])))
    except Exception as exc:
        log("cloud read failed", exc)
    return pts


def cloud_colors(pc):
    try:
        cols = pc.colors
        if cols is None:
            return None
        out = []
        for c in cols:
            out.append((float(c[0]), float(c[1]), float(c[2])))
        return out
    except Exception:
        return None


def seg_candidates(prompt, limit=6):
    out = []
    try:
        ss = segment_text(CAMERA, prompt)
    except Exception as exc:
        log("segment_text exception", prompt, exc)
        return out
    try:
        if not ss.ok:
            log("segment_text not ok", prompt)
            return out
    except Exception:
        pass
    cands = []
    try:
        cands = list(ss.segmentations)
    except Exception:
        try:
            cands = list(ss.masks)
        except Exception:
            cands = []
    k = 0
    for cand in cands:
        if k >= limit:
            break
        k += 1
        score = 0.0
        try:
            score = float(cand.score)
        except Exception:
            score = 0.0
        box = None
        try:
            box = [float(v) for v in cand.box_xyxy]
        except Exception:
            box = None
        pc = None
        try:
            pc = mask_to_point_cloud(cand, CAMERA, target_frame=BASE)
        except Exception:
            try:
                pc = mask_to_point_cloud(cand.mask, CAMERA, target_frame=BASE)
            except Exception as exc:
                log("mask_to_point_cloud failed", prompt, exc)
        if pc is None:
            continue
        pts = cloud_points(pc)
        out.append({"score": score, "box": box, "pts": pts, "cols": cloud_colors(pc), "prompt": prompt})
    return out


def top_center(pts, q=0.97):
    ztop = quantile([p[2] for p in pts], q)
    top = [p for p in pts if p[2] >= ztop - 0.008]
    if len(top) < 3:
        top = pts
    return (median([p[0] for p in top]), median([p[1] for p in top]), ztop)


def color_ok(cols, color):
    if not cols:
        return True
    r = median([c[0] for c in cols])
    g = median([c[1] for c in cols])
    b = median([c[2] for c in cols])
    if color == "red":
        return r > g and r > b
    if color == "green":
        return g > r and g > b
    if color == "blue":
        return b > r and b > g
    return True


def find_block(color):
    best = None
    fallback = None
    for prompt in (color + " cube", color + " block", "small " + color + " box"):
        for cand in seg_candidates(prompt, limit=4):
            pts = cand["pts"]
            if len(pts) < 10:
                continue
            c = top_center(pts)
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            ext = max(quantile(xs, 0.95) - quantile(xs, 0.05), quantile(ys, 0.95) - quantile(ys, 0.05))
            u = None
            if cand["box"] is not None:
                u = 0.5 * (cand["box"][0] + cand["box"][2])
            entry = {"x": c[0], "y": c[1], "ztop": c[2], "zlow": quantile([p[2] for p in pts], 0.03),
                     "u": u, "score": cand["score"], "ext": ext, "n": len(pts), "prompt": prompt}
            if fallback is None or entry["score"] > fallback["score"]:
                fallback = entry
            if not color_ok(cand["cols"], color):
                log("block cand rejected by colour", prompt, round(entry["x"], 3))
                continue
            if best is None or entry["score"] > best["score"]:
                best = entry
        if best is not None:
            break
    if best is None:
        best = fallback
    if best is None:
        log("block", color, "not found")
        return None
    shown = {}
    for k in best:
        v = best[k]
        if k in ("x", "y", "ztop", "zlow", "ext", "score", "u") and v is not None:
            v = round(v, 4)
        shown[k] = v
    log("block", color, shown)
    return best


def clusters(pts, zfloor, cell=0.01):
    grid = {}
    for p in pts:
        if p[2] < zfloor:
            continue
        key = (int(math.floor(p[0] / cell)), int(math.floor(p[1] / cell)))
        if key in grid:
            grid[key].append(p)
        else:
            grid[key] = [p]
    keys = [k for k in grid if len(grid[k]) >= 2]
    good = set(keys)
    seen = set()
    comps = []
    for key in keys:
        if key in seen:
            continue
        stack = [key]
        seen.add(key)
        comp = []
        while stack:
            kk = stack.pop()
            comp.extend(grid[kk])
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    nk = (kk[0] + dx, kk[1] + dy)
                    if nk in good and nk not in seen:
                        seen.add(nk)
                        stack.append(nk)
        comps.append(comp)
    return comps


LID_PROMPTS = ["brown box", "cardboard box", "box", "lid", "brown lid with handle"]
GOOD_LID_PROMPT = [None]


def lid_clusters_from(pts, table_z, min_top):
    found = []
    for comp in clusters(pts, table_z + 0.015):
        if len(comp) < 40:
            continue
        xs = [p[0] for p in comp]
        ys = [p[1] for p in comp]
        ext = max(quantile(xs, 0.97) - quantile(xs, 0.03), quantile(ys, 0.97) - quantile(ys, 0.03))
        c = top_center(comp, 0.99)
        if c[2] < min_top:
            continue
        found.append({"x": c[0], "y": c[1], "ztop": c[2], "ext": ext, "n": len(comp)})
    return found


def detect_lids(table_z, min_top, min_ext, want=3):
    lids = []
    prompts = list(LID_PROMPTS)
    if GOOD_LID_PROMPT[0] is not None:
        prompts = [GOOD_LID_PROMPT[0]] + [p for p in prompts if p != GOOD_LID_PROMPT[0]]
    for prompt in prompts:
        pts = []
        for cand in seg_candidates(prompt, limit=6):
            pts.extend(cand["pts"])
        if not pts:
            continue
        for lid in lid_clusters_from(pts, table_z, min_top):
            if lid["ext"] < min_ext:
                continue
            dup = False
            for other in lids:
                if dist2((lid["x"], lid["y"]), (other["x"], other["y"])) < 0.05:
                    dup = True
                    if lid["n"] > other["n"]:
                        other.update(lid)
            if not dup:
                lids.append(lid)
                if GOOD_LID_PROMPT[0] is None:
                    GOOD_LID_PROMPT[0] = prompt
        if len(lids) >= want:
            break
    lids = sorted(lids, key=lid_size, reverse=True)
    return lids


def lid_size(lid):
    return lid["n"]


def lid_near(xy, table_z, min_top, radius=0.05):
    lids = detect_lids(table_z, min_top, 0.0, want=3)
    best = None
    for lid in lids:
        d = dist2(xy, (lid["x"], lid["y"]))
        if d < radius and (best is None or d < best[0]):
            best = (d, lid)
    if best is None:
        return None
    return best[1]


# ---------------------------------------------------------------- task logic
def parse_orders(lang):
    low = lang.lower()
    colors = ["red", "green", "blue"]
    cut = low.find("uncover")
    tail = low[cut:] if cut >= 0 else low
    pos = {}
    for c in colors:
        i = tail.find(c)
        pos[c] = i if i >= 0 else 1000 + colors.index(c)
    def order_key(c):
        return pos[c]
    uncover = sorted(colors, key=order_key)
    head = low[:cut] if cut >= 0 else low
    reverse_cover = "right to left" in head
    return uncover, reverse_cover


def transfer(arm, src, dst_xy, label, table_z, min_top):
    """Move a lid whose handle top is at src=(x,y,ztop) so its handle lands over dst_xy.
    Returns the observed (EE - handle) offset and the grasp height used."""
    sx, sy, sz = src
    zg = sz + GRASP_DZ
    goto(arm, (sx, sy, zg + HOVER_DZ), label + ":hover")
    goto(arm, (sx, sy, zg), label + ":descend", tol=0.01)
    grip(arm, True, label + ":close")
    ee = ee_pos(arm)
    goto(arm, (ee[0], ee[1], zg + CARRY_DZ), label + ":lift")
    # verify the lid left the table; one retry if it is still sitting at the source
    if not TERMINAL[0]:
        still = lid_near((sx, sy), table_z, min_top, radius=0.04)
        if still is not None and abs(still["ztop"] - sz) < 0.02:
            log(label, "lid still on table after lift -> retry", still)
            grip(arm, False, label + ":reopen")
            sx, sy, sz = still["x"], still["y"], still["ztop"]
            zg = sz + GRASP_DZ
            goto(arm, (sx, sy, zg + HOVER_DZ), label + ":hover2")
            goto(arm, (sx, sy, zg), label + ":descend2", tol=0.01)
            grip(arm, True, label + ":close2")
            ee = ee_pos(arm)
            goto(arm, (ee[0], ee[1], zg + CARRY_DZ), label + ":lift2")
        elif still is not None:
            log(label, "lid near source but raised", round(still["ztop"], 4))
    offx = ee[0] - sx
    offy = ee[1] - sy
    tx = float(dst_xy[0]) + offx
    ty = float(dst_xy[1]) + offy
    goto(arm, (tx, ty, zg + CARRY_DZ), label + ":carry")
    goto(arm, (tx, ty, zg + RELEASE_DZ), label + ":lower", tol=0.01)
    grip(arm, False, label + ":release")
    goto(arm, (tx, ty, zg + HOVER_DZ), label + ":retreat")
    return (offx, offy, zg)


report = {"task": LANG}
try:
    uncover_order, reverse_cover = parse_orders(LANG)
    log("uncover order", uncover_order, "reverse cover", reverse_cover)

    blocks = {}
    for color in ("red", "green", "blue"):
        b = find_block(color)
        if b is None:
            raise ValueError("could not localize the " + color + " block")
        blocks[color] = b

    table_z = min(blocks[c]["zlow"] for c in blocks)
    block_top = max(blocks[c]["ztop"] for c in blocks)
    block_ext = max(blocks[c]["ext"] for c in blocks)
    log("table_z", round(table_z, 4), "block_top", round(block_top, 4), "block_ext", round(block_ext, 4))

    lids = detect_lids(table_z, block_top + 0.02, block_ext * 1.5, want=3)
    log("lids", [{k: round(v, 4) for k, v in lid.items()} for lid in lids])
    if len(lids) < 3:
        lids2 = detect_lids(table_z, table_z + 0.05, 0.0, want=3)
        log("lids (relaxed)", [{k: round(v, 4) for k, v in lid.items()} for lid in lids2])
        if len(lids2) > len(lids):
            lids = lids2
    if len(lids) < 3:
        raise ValueError("found only " + str(len(lids)) + " lids")
    lids = lids[:3]

    # left -> right in the head view: image column when available, else world x
    def view_key(color):
        b = blocks[color]
        return b["u"] if b["u"] is not None else b["x"]
    all_u = all(blocks[c]["u"] is not None for c in blocks)
    if not all_u:
        def view_key(color):
            return blocks[color]["x"]
    cover_order = sorted(["red", "green", "blue"], key=view_key, reverse=reverse_cover)
    log("cover order", cover_order)

    # nearest free lid for each block, in cover order
    free = [0, 1, 2]
    plan = []
    for color in cover_order:
        b = blocks[color]
        best = None
        for li in free:
            d = dist2((b["x"], b["y"]), (lids[li]["x"], lids[li]["y"]))
            if best is None or d < best[0]:
                best = (d, li)
        free.remove(best[1])
        plan.append((color, best[1]))
    log("cover plan", plan)

    covered = {}
    for color, li in plan:
        if TERMINAL[0]:
            break
        lid = lids[li]
        b = blocks[color]
        arm = claim_arm(0.5 * (lid["x"] + b["x"]))
        info = transfer(arm, (lid["x"], lid["y"], lid["ztop"]), (b["x"], b["y"]),
                        "cover-" + color, table_z, block_top + 0.02)
        covered[color] = {"lid": li, "home_xy": (lid["x"], lid["y"]), "ztop": lid["ztop"],
                          "at": (b["x"], b["y"])}
        log("covered", color, "with lid", li, "steps so far", STEPS[0])
    report["covered"] = [c for c in covered]

    for color in uncover_order:
        if TERMINAL[0]:
            break
        if color not in covered:
            log("skip uncover, not covered:", color)
            continue
        entry = covered[color]
        src = (entry["at"][0], entry["at"][1], entry["ztop"])
        seen = lid_near(entry["at"], table_z, block_top + 0.02, radius=0.04)
        if seen is not None and abs(seen["ztop"] - entry["ztop"]) < 0.02:
            src = (seen["x"], seen["y"], seen["ztop"])
            log("uncover", color, "re-perceived lid", [round(v, 4) for v in src])
        else:
            log("uncover", color, "using remembered lid position", [round(v, 4) for v in src], "seen", seen)
        arm = claim_arm(src[0])
        transfer(arm, src, entry["home_xy"], "uncover-" + color, table_z, block_top + 0.02)
        log("uncovered", color, "steps so far", STEPS[0])

    report["status"] = "completed"
except Exception as exc:
    log("program error:", exc)
    report["status"] = "error: " + str(exc)

report["steps"] = STEPS[0]
report["terminal"] = TERMINAL[0]
report["log_tail"] = LOG[-60:]
result = report

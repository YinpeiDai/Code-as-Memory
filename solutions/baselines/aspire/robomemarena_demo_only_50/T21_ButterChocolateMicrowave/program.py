import math

# T21 ButterChocolateMicrowave
# Strategy (from the 50 demonstrations, all expressed relative to perceived anchors):
#   1. perceive microwave, table, first object (butter) and second object (chocolate)
#   2. open the microwave door: horizontal gripper (approach +y), grasp the handle,
#      pull it along the demonstrated arc (offsets relative to the handle anchor)
#   3. top-down pick of the first object, rotate gripper horizontal, insert into microwave, release
#   4. top-down pick of the second object, rotate horizontal, insert into the same place (hold)
# Every world position is derived at runtime from perception; constants are relative offsets.

report = {"log": []}


def log(*parts):
    text = " ".join(str(p) for p in parts)
    print(text)
    report["log"].append(text)


TERMINAL_TAG = "EPISODE-TERMINAL:"


def is_terminal_exc(exc):
    return str(exc).startswith(TERMINAL_TAG)


# ----------------------------------------------------------------- math helpers
def quantile(values, fraction):
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return 0.0
    idx = int((len(ordered) - 1) * fraction)
    return ordered[idx]


def matmul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def transpose(a):
    return [[a[j][i] for j in range(3)] for i in range(3)]


def quat_to_mat(q):
    w, x, y, z = (float(v) for v in q)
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
    if w < 0:
        n = -n
    return (w / n, x / n, y / n, z / n)


def rot_angle(m):
    c = (m[0][0] + m[1][1] + m[2][2] - 1.0) / 2.0
    c = max(-1.0, min(1.0, c))
    return math.acos(c)


def rotz(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]


def dist(a, b):
    return math.sqrt(sum((float(a[i]) - float(b[i])) ** 2 for i in range(3)))


def add(p, d):
    return [float(p[0]) + d[0], float(p[1]) + d[1], float(p[2]) + d[2]]


# End-effector orientations in the robot base frame (robosuite eef convention):
#   top-down: tool z points down, fingers close along base y
#   horizontal: tool z points along +y (into the microwave opening), fingers close along x
R_TOPDOWN = [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]
R_HORIZ = [[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]]

# ----------------------------------------------------------------- robot helpers
state0 = get_robot_state()
BASE = state0.base_frame
pose0 = state0.end_effector_poses["primary"]
R_home_api = quat_to_mat(pose0.quaternion_wxyz)
# Convention bridge: if the public EE frame differs from the robosuite eef frame by a
# constant tool rotation, recover it from the (top-down) home orientation.
C_TOOL = matmul(transpose(R_TOPDOWN), R_home_api)
if rot_angle(C_TOOL) < 0.35:
    C_TOOL = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    log("tool convention: identity")
else:
    log("tool convention: corrected, angle", round(rot_angle(C_TOOL), 3))


def orient(r_world):
    return mat_to_quat(matmul(r_world, C_TOOL))


Q_TOP = orient(R_TOPDOWN)
Q_HOR = orient(R_HORIZ)


def ee_position():
    s = get_robot_state()
    return [float(v) for v in s.end_effector_poses["primary"].position]


def is_terminal(res):
    flag = False
    try:
        if res.terminated:
            flag = True
    except Exception:
        pass
    try:
        if res.truncated:
            flag = True
    except Exception:
        pass
    return flag


def res_steps(res):
    try:
        return int(res.steps_executed)
    except Exception:
        return -1


def res_status(res):
    try:
        return str(res.status)
    except Exception:
        return "?"


def res_diag(res):
    text = res_status(res)
    try:
        text += " " + str(res.error)
    except Exception:
        pass
    return text


TOTAL = {"steps": 0}


def account(res, label):
    n = res_steps(res)
    if n > 0:
        TOTAL["steps"] += n
    if is_terminal(res):
        log("TERMINAL after", label)
        raise Exception(TERMINAL_TAG + label)


def goto(pos, quat, label, tol=0.01, max_steps=200, retry=True):
    pose = Pose((float(pos[0]), float(pos[1]), float(pos[2])), tuple(quat), BASE)
    res = move_to_pose(pose, tolerance=tol, max_steps=max_steps)
    account(res, label)
    ok = bool(res.ok)
    steps = res_steps(res)
    if not ok and steps == 0 and "max_steps" in res_diag(res):
        log(label, "plan longer than max_steps; retrying with a larger cap")
        res = move_to_pose(pose, tolerance=tol, max_steps=max_steps * 3)
        account(res, label + "/long")
        ok = bool(res.ok)
        steps = res_steps(res)
    if not ok and steps == 0:
        log(label, "plan failed:", res_status(res), "-> curobo-integrated")
        try:
            res = move_to_pose(pose, tolerance=tol, max_steps=max_steps,
                               strategy=MotionStrategy(pose_planner="curobo-integrated"))
            account(res, label + "/curobo")
            ok = bool(res.ok)
            steps = res_steps(res)
        except Exception as exc:
            if is_terminal_exc(exc):
                raise
            log(label, "curobo exception", str(exc)[:200])
    err = dist(ee_position(), pos)
    if retry and err > max(0.025, 2.5 * tol) and steps > 0:
        res = move_to_pose(pose, tolerance=tol, max_steps=max_steps)
        account(res, label + "/again")
        ok = bool(res.ok)
        err = dist(ee_position(), pos)
    log("goto", label, "ok", ok, res_diag(res)[:160], "steps", res_steps(res), "err %.3f" % err,
        "total", TOTAL["steps"])
    return ok, err


def grip_reading():
    s = get_robot_state()
    value = None
    try:
        value = s.gripper_positions["primary"]
    except Exception:
        value = None
    if value is None:
        try:
            value = s.grippers["primary"]
        except Exception:
            value = None
    if value is None:
        try:
            value = s.gripper_states["primary"]
        except Exception:
            value = None
    if value is None:
        return None
    try:
        return abs(float(value))
    except Exception:
        pass
    try:
        return sum(abs(float(v)) for v in value)
    except Exception:
        return None


def do_open(label):
    res = open_gripper()
    account(res, label)
    log("open", label, res_status(res), "steps", res_steps(res), "grip", grip_reading())


def do_close(label):
    res = close_gripper()
    account(res, label)
    g = grip_reading()
    log("close", label, res_status(res), "steps", res_steps(res), "grip", g)
    return g


OPEN_REF = {"value": None}


def holding(g):
    """True/False when the gripper reading is informative, None otherwise."""
    ref = OPEN_REF["value"]
    if g is None or ref is None or ref <= 1e-6:
        return None
    if ref == 1.0 and (g == 0.0 or g == 1.0):
        return None
    return (g / ref) > 0.12


# ----------------------------------------------------------------- perception helpers
def seg_candidates(prompt, camera="agentview"):
    try:
        found = segment_text(camera, prompt)
    except Exception as exc:
        log("segment_text exception", prompt, str(exc)[:120])
        return []
    try:
        if not found.ok:
            return []
    except Exception:
        pass
    cands = []
    try:
        segs = list(found.segmentations)
    except Exception:
        segs = []
    scores = None
    try:
        scores = list(found.scores)
    except Exception:
        scores = None
    for i, cand in enumerate(segs[:6]):
        score = None
        try:
            score = float(cand.score)
        except Exception:
            score = None
        if score is None and scores is not None and i < len(scores):
            try:
                score = float(scores[i])
            except Exception:
                score = None
        if score is None:
            score = 1.0 - 0.1 * i
        cands.append((score, cand))
    return cands


def cloud_of(cand, camera="agentview"):
    pc = None
    try:
        pc = mask_to_point_cloud(cand, camera, target_frame=BASE)
    except Exception:
        pc = None
    if pc is None:
        try:
            pc = mask_to_point_cloud(cand.mask, camera, target_frame=BASE)
        except Exception as exc:
            log("mask_to_point_cloud failed", str(exc)[:120])
            return [], None
    try:
        pts = [(float(p[0]), float(p[1]), float(p[2])) for p in pc.points]
    except Exception:
        pts = []
    cols = None
    try:
        cols = [(float(c[0]), float(c[1]), float(c[2])) for c in pc.colors]
        if len(cols) != len(pts):
            cols = None
    except Exception:
        cols = None
    return pts, cols


def table_height():
    zs = []
    for prompt in ("table", "wooden table", "table top"):
        for score, cand in seg_candidates(prompt)[:2]:
            pts, cols = cloud_of(cand)
            if len(pts) > 200:
                zs.append(quantile([p[2] for p in pts], 0.5))
                break
        if zs:
            break
    if zs:
        return zs[0]
    return None


def describe_object(pts, cols, table_z):
    if table_z is not None:
        sel = [i for i, p in enumerate(pts) if table_z + 0.003 < p[2] < table_z + 0.10]
    else:
        sel = list(range(len(pts)))
    if len(sel) < 12:
        return None
    P = [pts[i] for i in sel]
    mx = quantile([p[0] for p in P], 0.5)
    my = quantile([p[1] for p in P], 0.5)
    # drop flying pixels far from the median
    keep = [i for i in range(len(P)) if abs(P[i][0] - mx) < 0.08 and abs(P[i][1] - my) < 0.08]
    if len(keep) < 12:
        return None
    P = [P[i] for i in keep]
    top = quantile([p[2] for p in P], 0.97)
    T = [p for p in P if p[2] > top - 0.005]
    if len(T) < 5:
        T = P
    x05, x95 = quantile([p[0] for p in T], 0.05), quantile([p[0] for p in T], 0.95)
    y05, y95 = quantile([p[1] for p in T], 0.05), quantile([p[1] for p in T], 0.95)
    ext_x = quantile([p[0] for p in P], 0.98) - quantile([p[0] for p in P], 0.02)
    ext_y = quantile([p[1] for p in P], 0.98) - quantile([p[1] for p in P], 0.02)
    # principal axis of the top face (yaw of the long side)
    cx = sum(p[0] for p in T) / len(T)
    cy = sum(p[1] for p in T) / len(T)
    sxx = sum((p[0] - cx) ** 2 for p in T) / len(T)
    syy = sum((p[1] - cy) ** 2 for p in T) / len(T)
    sxy = sum((p[0] - cx) * (p[1] - cy) for p in T) / len(T)
    yaw = 0.5 * math.atan2(2 * sxy, sxx - syy)
    tr = sxx + syy
    det = sxx * syy - sxy * sxy
    disc = math.sqrt(max(0.0, tr * tr / 4 - det))
    l1, l2 = tr / 2 + disc, max(1e-9, tr / 2 - disc)
    bright = None
    if cols is not None:
        C = [cols[sel[i]] for i in keep]
        bright = sum(c[0] + c[1] + c[2] for c in C) / len(C)
    return {
        "center": [(x05 + x95) / 2.0, (y05 + y95) / 2.0, top],
        "top": top,
        "low": quantile([p[2] for p in P], 0.02),
        "n": len(P),
        "ext": (ext_x, ext_y),
        "yaw": yaw,
        "elong": math.sqrt(l1 / l2),
        "bright": bright,
    }


def find_small_objects(prompts, table_z):
    out = []
    for prompt in prompts:
        for score, cand in seg_candidates(prompt):
            pts, cols = cloud_of(cand)
            d = describe_object(pts, cols, table_z)
            if d is None:
                continue
            if d["ext"][0] > 0.18 or d["ext"][1] > 0.18:
                continue
            if table_z is not None and d["top"] - table_z > 0.09:
                continue
            d["score"] = score
            d["prompt"] = prompt
            out.append(d)
    return out


def best_of(cands):
    best = None
    for c in cands:
        if best is None or c["score"] > best["score"]:
            best = c
    return best


def same_object(a, b):
    return a is not None and b is not None and dist(
        (a["center"][0], a["center"][1], 0.0), (b["center"][0], b["center"][1], 0.0)) < 0.03


def locate_microwave(table_z):
    for prompt in ("microwave", "black microwave oven", "microwave oven", "black box"):
        cands = seg_candidates(prompt)
        best = None
        for score, cand in cands:
            pts, cols = cloud_of(cand)
            if table_z is not None:
                pts = [p for p in pts if p[2] > table_z + 0.015]
            if len(pts) < 150:
                continue
            mx = quantile([p[0] for p in pts], 0.5)
            my = quantile([p[1] for p in pts], 0.5)
            pts = [p for p in pts if abs(p[0] - mx) < 0.3 and abs(p[1] - my) < 0.3]
            if len(pts) < 150:
                continue
            zt = quantile([p[2] for p in pts], 0.98)
            if table_z is not None and zt - table_z < 0.08:
                continue
            entry = {
                "x98": quantile([p[0] for p in pts], 0.98),
                "x02": quantile([p[0] for p in pts], 0.02),
                "y05": quantile([p[1] for p in pts], 0.05),
                "y95": quantile([p[1] for p in pts], 0.95),
                "z98": zt,
                "n": len(pts),
                "score": score,
                "prompt": prompt,
            }
            if best is None or entry["score"] > best["score"]:
                best = entry
        if best is not None:
            return best
    return None


def parse_objects(language):
    text = language.strip()
    low = text.lower()
    first, second = "butter", "chocolate"
    try:
        a = low.find("put ")
        b = low.find(" into", a + 4)
        if a >= 0 and b > a:
            first = text[a + 4:b].strip()
        c = low.find("then put ")
        d = low.find(" into", c + 9)
        if c >= 0 and d > c:
            second = text[c + 9:d].strip()
    except Exception:
        pass
    for art in ("the ", "a ", "an "):
        if first.lower().startswith(art):
            first = first[len(art):]
        if second.lower().startswith(art):
            second = second[len(art):]
    return first, second


def prompts_for(name):
    base = name.lower()
    out = [base]
    if "butter" in base:
        out += ["butter box", "butter package", "small red box"]
    elif "chocolate" in base:
        out += ["chocolate bar", "brown chocolate bar", "chocolate package"]
    else:
        out += [base + " box", base + " package"]
    return out


def topdown_quat(yaw):
    return orient(matmul(rotz(yaw), R_TOPDOWN))


def grasp_yaw(obj):
    # fingers close along base y for yaw 0: keep the long side of the object along tool x
    if obj is None or obj["elong"] < 1.4:
        return 0.0
    yaw = obj["yaw"]
    while yaw > math.pi / 2:
        yaw -= math.pi
    while yaw < -math.pi / 2:
        yaw += math.pi
    if abs(yaw) < math.radians(10):
        return 0.0
    return max(-math.radians(60), min(math.radians(60), yaw))


def outside_footprint(obj, mw):
    if mw is None or obj is None:
        return True
    x, y = obj["center"][0], obj["center"][1]
    inside = (mw["x02"] - 0.02 < x < mw["x98"] + 0.02) and (mw["y05"] - 0.03 < y < mw["y95"] + 0.02)
    return not inside


def cluster_objects(cands):
    clusters = []
    for c in cands:
        placed = False
        for cl in clusters:
            if same_object(cl["rep"], c):
                cl["members"].append(c)
                if c["n"] > cl["rep"]["n"]:
                    cl["rep"] = c
                placed = True
                break
        if not placed:
            clusters.append({"rep": c, "members": [c]})
    return clusters


def assign_objects(first, second, table_z, mw):
    c1 = [c for c in find_small_objects(prompts_for(first), table_z) if outside_footprint(c, mw)]
    c2 = [c for c in find_small_objects(prompts_for(second), table_z) if outside_footprint(c, mw)]
    for c in c1:
        c["set"] = 1
    for c in c2:
        c["set"] = 2
    clusters = cluster_objects(c1 + c2)
    for cl in clusters:
        cl["s1"] = max([m["score"] for m in cl["members"] if m["set"] == 1] + [0.0])
        cl["s2"] = max([m["score"] for m in cl["members"] if m["set"] == 2] + [0.0])
        brights = [m["bright"] for m in cl["members"] if m["bright"] is not None]
        cl["bright"] = (sum(brights) / len(brights)) if brights else None
    log("object clusters", [([round(v, 3) for v in cl["rep"]["center"]], round(cl["s1"], 2),
                             round(cl["s2"], 2), cl["bright"]) for cl in clusters])
    known = "butter" in first.lower() and "chocolate" in second.lower()
    best = None
    for i in range(len(clusters)):
        for j in range(len(clusters)):
            if i == j:
                continue
            total = clusters[i]["s1"] + clusters[j]["s2"]
            if known and clusters[i]["bright"] is not None and clusters[j]["bright"] is not None:
                if clusters[i]["bright"] > 1.2 * clusters[j]["bright"]:
                    total += 0.1
                elif clusters[j]["bright"] > 1.2 * clusters[i]["bright"]:
                    total -= 0.1
            if best is None or total > best[0]:
                best = (total, i, j)
    if best is not None and (clusters[best[1]]["s1"] > 0 or clusters[best[2]]["s2"] > 0):
        return clusters[best[1]]["rep"], clusters[best[2]]["rep"]
    obj1 = None
    obj2 = None
    for cl in clusters:
        if cl["s1"] > 0 and (obj1 is None or cl["s1"] > obj1[0]):
            obj1 = (cl["s1"], cl["rep"])
    for cl in clusters:
        if cl["s2"] > 0 and (obj2 is None or cl["s2"] > obj2[0]) and (obj1 is None or cl["rep"] is not obj1[1]):
            obj2 = (cl["s2"], cl["rep"])
    return (obj1[1] if obj1 else None), (obj2[1] if obj2 else None)


# ----------------------------------------------------------------- task phases
def perceive_object(name, table_z, other=None):
    cands = find_small_objects(prompts_for(name), table_z)
    obj = best_of(cands)
    if obj is not None and other is not None and same_object(obj, other):
        alt = [c for c in cands if not same_object(c, other)]
        obj = best_of(alt) if alt else obj
    return obj, cands


def pick_topdown(obj, table_z, label):
    cx, cy, top = obj["center"]
    tz = table_z if table_z is not None else obj["low"] - 0.001
    height = max(0.004, top - tz)
    grasp_z = min(tz + max(0.007, 0.45 * height), top - 0.005)
    q = topdown_quat(grasp_yaw(obj))
    above = [cx, cy, tz + 0.13]
    log(label, "object center", [round(v, 3) for v in obj["center"]], "height %.3f" % height,
        "grasp_z %.3f" % grasp_z)
    goto(above, q, label + "/above", tol=0.015)
    goto([cx, cy, grasp_z], q, label + "/grasp", tol=0.008)
    g = do_close(label)
    goto([cx, cy, tz + 0.13], q, label + "/lift", tol=0.015)
    return holding(g)


def main():
    ctx = get_task_context()
    language = str(ctx.language)
    log("language:", language)
    first, second = parse_objects(language)
    log("objects:", first, "|", second)
    try:
        log("controller:", str(cam_robomemarena.get_controller_metadata())[:600])
    except Exception as exc:
        log("controller metadata unavailable", str(exc)[:100])
    log("home ee", [round(v, 3) for v in ee_position()])

    table_z = table_height()
    log("table z", table_z)
    mw = locate_microwave(table_z)
    if mw is None:
        raise ValueError("microwave not found")
    log("microwave", {k: (round(v, 3) if k not in ("prompt",) else v) for k, v in mw.items()})

    obj1, obj2 = assign_objects(first, second, table_z, mw)
    if table_z is not None and obj1 is None:
        log("first object not found above table z; retrying without table filter")
        table_z = None
        obj1, obj2 = assign_objects(first, second, table_z, mw)
    if table_z is None:
        lows = [o["low"] for o in (obj1, obj2) if o is not None]
        if lows:
            table_z = min(lows) - 0.001
            log("table z from object clouds", round(table_z, 3))
    if obj1 is None:
        raise ValueError("first object not found")

    # Handle anchor: centred on the handle bar, at the demonstrated grasp height
    G = [mw["x98"] - 0.098, mw["y05"] - 0.033, mw["z98"] - 0.062]
    log("handle anchor G", [round(v, 3) for v in G])
    report["G"] = G

    OPEN_REF["value"] = None
    do_open("start")
    OPEN_REF["value"] = grip_reading()

    # ---------------- open the door
    goto(add(G, (0.0, -0.13, 0.02)), Q_HOR, "door/stage", tol=0.02, max_steps=250)
    goto(add(G, (0.0, -0.06, 0.0)), Q_HOR, "door/pre", tol=0.01)
    goto(add(G, (0.0, 0.006, 0.0)), Q_HOR, "door/grasp", tol=0.008)
    g = do_close("handle")
    hold = holding(g)
    if hold is False:
        log("handle missed, retrying deeper")
        do_open("handle-retry")
        goto(add(G, (0.0, -0.05, 0.0)), Q_HOR, "door/back", tol=0.015)
        goto(add(G, (0.0, 0.014, 0.0)), Q_HOR, "door/grasp2", tol=0.008)
        g = do_close("handle2")
    pull = [
        (-0.040, -0.065, 0.0),
        (-0.087, -0.119, 0.001),
        (-0.132, -0.156, 0.001),
        (-0.177, -0.182, 0.001),
        (-0.223, -0.199, 0.001),
        (-0.277, -0.201, 0.001),
        (-0.328, -0.194, 0.0),
        (-0.363, -0.187, 0.001),
    ]
    for i, off in enumerate(pull):
        goto(add(G, off), Q_HOR, "door/pull%d" % i, tol=0.02, max_steps=150, retry=False)
        log("   grip", grip_reading())
    do_open("door-release")
    goto(add(G, (-0.272, -0.308, 0.057)), Q_HOR, "door/retreat", tol=0.02, max_steps=200)

    # ---------------- first object (butter) into the microwave
    c1x, c1y = obj1["center"][0], obj1["center"][1]
    goto([c1x - 0.08, c1y + 0.04, table_z + 0.24], Q_TOP, "hub1", tol=0.02, max_steps=250)
    held = pick_topdown(obj1, table_z, "pick1")
    if held is False:
        log("first grasp missed: re-localizing")
        do_open("pick1-retry")
        obj1b, cc = perceive_object(first, table_z, other=obj2)
        if obj1b is not None and outside_footprint(obj1b, mw):
            obj1 = obj1b
        held = pick_topdown(obj1, table_z, "pick1b")
    goto(add(G, (-0.054, -0.308, -0.027)), Q_TOP, "place1/stage", tol=0.02, max_steps=250)
    goto(add(G, (-0.054, -0.308, -0.027)), Q_HOR, "place1/rotate", tol=0.02, max_steps=250)
    goto(add(G, (-0.061, -0.202, -0.009)), Q_HOR, "place1/approach", tol=0.015)
    goto(add(G, (-0.078, 0.005, 0.018)), Q_HOR, "place1/enter", tol=0.012)
    goto(add(G, (-0.075, 0.043, 0.018)), Q_HOR, "place1/inside", tol=0.012)
    goto(add(G, (-0.058, 0.066, -0.001)), Q_HOR, "place1/release", tol=0.01)
    do_open("place1")
    goto(add(G, (-0.058, -0.020, -0.001)), Q_HOR, "place1/out", tol=0.015, retry=False)
    goto(add(G, (-0.029, -0.084, -0.010)), Q_HOR, "place1/out2", tol=0.015, retry=False)
    goto(add(G, (-0.027, -0.094, 0.096)), Q_HOR, "place1/up", tol=0.02)

    # ---------------- second object (chocolate) to the same place
    cands2 = [c for c in find_small_objects(prompts_for(second), table_z) if outside_footprint(c, mw)]
    obj2b = None
    for c in cands2:
        if obj2 is not None and dist(c["center"], obj2["center"]) > 0.08:
            continue
        if obj2b is None or c["score"] > obj2b["score"]:
            obj2b = c
    if obj2b is None and obj2 is None:
        log("second object not found by name; trying generic prompts")
        generic = find_small_objects(["small box", "box on the table", "food package", "candy bar"], table_z)
        for c in generic:
            if not outside_footprint(c, mw):
                continue
            if dist(c["center"], obj1["center"]) < 0.03:
                continue
            if obj2b is None or c["score"] > obj2b["score"]:
                obj2b = c
    if obj2b is not None:
        obj2 = obj2b
    if obj2 is None:
        raise ValueError("second object not found")
    log("second object", [round(v, 3) for v in obj2["center"]])
    c2x, c2y = obj2["center"][0], obj2["center"][1]
    goto([c2x - 0.03, c2y + 0.08, table_z + 0.26], Q_TOP, "hub2", tol=0.02, max_steps=250)
    held = pick_topdown(obj2, table_z, "pick2")
    if held is False:
        log("second grasp missed: re-localizing")
        do_open("pick2-retry")
        obj2b, cc = perceive_object(second, table_z)
        if obj2b is not None and outside_footprint(obj2b, mw) and dist(obj2b["center"], obj2["center"]) < 0.1:
            obj2 = obj2b
        held = pick_topdown(obj2, table_z, "pick2b")
    goto(add(G, (-0.105, -0.407, -0.026)), Q_TOP, "place2/stage", tol=0.02, max_steps=250)
    goto(add(G, (-0.105, -0.407, -0.026)), Q_HOR, "place2/rotate", tol=0.02, max_steps=250)
    goto(add(G, (-0.095, -0.250, 0.005)), Q_HOR, "place2/approach", tol=0.015)
    goto(add(G, (-0.086, -0.120, 0.014)), Q_HOR, "place2/enter", tol=0.012)
    goto(add(G, (-0.085, -0.055, 0.017)), Q_HOR, "place2/inside", tol=0.01)
    goto(add(G, (-0.085, -0.025, 0.017)), Q_HOR, "place2/final", tol=0.01)
    report["final_ee"] = ee_position()
    log("done; total steps", TOTAL["steps"])


try:
    main()
    report["status"] = "completed"
except Exception as exc:
    if is_terminal_exc(exc):
        report["status"] = "terminated:" + str(exc)
        log("episode terminated", str(exc))
    else:
        report["status"] = "error:" + str(exc)[:300]
        log("ERROR", str(exc)[:300])

result = report

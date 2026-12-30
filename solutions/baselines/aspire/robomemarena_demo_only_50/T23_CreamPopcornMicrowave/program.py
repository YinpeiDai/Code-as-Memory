import math

# T23 CreamPopcornMicrowave -- open the microwave door by its handle, put the first
# named object into the microwave, then put the second named object next to it.
# Every scene quantity (microwave box, handle, hinge, table height, box poses) is
# derived at runtime from agentview / wrist RGB-D perception.

STATE = {"steps": 0, "done": False, "log": []}
REPORT = {}


def note(*parts):
    text = " ".join(str(p) for p in parts)
    print(text)
    STATE["log"].append(text)


# ----------------------------------------------------------------------------
# small math helpers (pure python)
# ----------------------------------------------------------------------------
def quantile(values, frac):
    ordered = sorted(values)
    if len(ordered) == 0:
        return None
    idx = int(round((len(ordered) - 1) * frac))
    idx = max(0, min(len(ordered) - 1, idx))
    return ordered[idx]


def mmul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def mtrans(a):
    return [[a[j][i] for j in range(3)] for i in range(3)]


def quat_to_mat(q):
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-9:
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    w, x, y, z = w / n, x / n, y / n, z / n
    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]


def mat_to_quat(r):
    tr = r[0][0] + r[1][1] + r[2][2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        w = 0.25 * s
        x = (r[2][1] - r[1][2]) / s
        y = (r[0][2] - r[2][0]) / s
        z = (r[1][0] - r[0][1]) / s
    elif r[0][0] > r[1][1] and r[0][0] > r[2][2]:
        s = math.sqrt(1.0 + r[0][0] - r[1][1] - r[2][2]) * 2
        w = (r[2][1] - r[1][2]) / s
        x = 0.25 * s
        y = (r[0][1] + r[1][0]) / s
        z = (r[0][2] + r[2][0]) / s
    elif r[1][1] > r[2][2]:
        s = math.sqrt(1.0 + r[1][1] - r[0][0] - r[2][2]) * 2
        w = (r[0][2] - r[2][0]) / s
        x = (r[0][1] + r[1][0]) / s
        y = 0.25 * s
        z = (r[1][2] + r[2][1]) / s
    else:
        s = math.sqrt(1.0 + r[2][2] - r[0][0] - r[1][1]) * 2
        w = (r[1][0] - r[0][1]) / s
        x = (r[0][2] + r[2][0]) / s
        y = (r[1][2] + r[2][1]) / s
        z = 0.25 * s
    n = math.sqrt(w * w + x * x + y * y + z * z)
    q = [w / n, x / n, y / n, z / n]
    if q[0] < 0:
        q = [-v for v in q]
    return q


def rot_angle_deg(a, b):
    m = mmul(mtrans(a), b)
    c = (m[0][0] + m[1][1] + m[2][2] - 1.0) / 2.0
    c = max(-1.0, min(1.0, c))
    return math.degrees(math.acos(c))


def slerp_mat(a, b, t):
    qa = mat_to_quat(a)
    qb = mat_to_quat(b)
    d = sum(qa[i] * qb[i] for i in range(4))
    if d < 0:
        qb = [-v for v in qb]
        d = -d
    if d > 0.9995:
        q = [qa[i] + t * (qb[i] - qa[i]) for i in range(4)]
    else:
        th = math.acos(d)
        s0 = math.sin((1 - t) * th) / math.sin(th)
        s1 = math.sin(t * th) / math.sin(th)
        q = [s0 * qa[i] + s1 * qb[i] for i in range(4)]
    return quat_to_mat(q)


def rotz(a):
    c, s = math.cos(a), math.sin(a)
    return [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]


# Canonical gripper orientations in the (world-aligned) robot base frame.
# Top-down: approach axis (eef z) points down, fingers close along the frame y axis.
R_DOWN = [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]
# Horizontal: approach axis along +y (into the microwave front), fingers along x,
# eef x pointing down.  Columns: x=(0,0,-1) y=(-1,0,0) z=(0,1,0).
R_HORZ = [[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]]

# ----------------------------------------------------------------------------
# robot state helpers
# ----------------------------------------------------------------------------
INIT_STATE = get_robot_state()
BASE = INIT_STATE.base_frame
try:
    EMB = INIT_STATE.embodiment
except Exception:
    EMB = None


def eef_pose():
    st = get_robot_state()
    p = st.end_effector_poses["primary"]
    pos = [float(v) for v in p.position]
    quat = [float(v) for v in p.quaternion_wxyz]
    return pos, quat


def gripper_value():
    st = get_robot_state()
    for attempt in range(4):
        try:
            if attempt == 0:
                v = st.gripper_positions["primary"]
            elif attempt == 1:
                v = st.grippers["primary"]
            elif attempt == 2:
                v = st.gripper_position
            else:
                v = st.grippers
            try:
                return float(v)
            except Exception:
                try:
                    return float(v[0])
                except Exception:
                    try:
                        return float(v.position)
                    except Exception:
                        pass
        except Exception:
            pass
    return None


HOME_POS, HOME_QUAT = eef_pose()
HOME_R = quat_to_mat(HOME_QUAT)
CORR = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
home_dev = rot_angle_deg(R_DOWN, HOME_R)
if home_dev > 20.0:
    # The public end-effector frame differs from the canonical tool frame by a
    # constant rotation; recover it from the (top-down) home orientation.
    CORR = mmul(mtrans(R_DOWN), HOME_R)
note("home pos", [round(v, 3) for v in HOME_POS], "quat", [round(v, 3) for v in HOME_QUAT],
     "dev_from_down_deg", round(home_dev, 1), "base", BASE)


def check_terminal(res):
    for name in ("terminated", "truncated", "done"):
        try:
            if name == "terminated":
                v = res.terminated
            elif name == "truncated":
                v = res.truncated
            else:
                v = res.done
            if bool(v):
                STATE["done"] = True
        except Exception:
            pass


def result_info(res):
    ok = False
    steps = 0
    status = ""
    try:
        ok = bool(res.ok)
    except Exception:
        pass
    try:
        steps = int(res.steps_executed)
    except Exception:
        pass
    try:
        status = str(res.status)
    except Exception:
        pass
    if not ok:
        try:
            status = status + " | " + str(res.error)[:300]
        except Exception:
            pass
    return ok, steps, status


def go(pos, rot, tol=0.015, max_steps=150, label="move"):
    if STATE["done"]:
        raise Exception("episode terminated")
    q = mat_to_quat(mmul(rot, CORR))
    pose = Pose((float(pos[0]), float(pos[1]), float(pos[2])), (q[0], q[1], q[2], q[3]), BASE)
    ok = False
    attempts = [(max_steps, None), (int(max_steps * 3), None),
                (int(max_steps * 3), "curobo-integrated")]
    for ms, planner in attempts:
        try:
            if planner is None:
                res = move_to_pose(pose, tolerance=tol, max_steps=ms)
            else:
                res = move_to_pose(pose, tolerance=tol, max_steps=ms,
                                   strategy=MotionStrategy(pose_planner=planner))
        except Exception as ex:
            note(label, "move_to_pose exception", str(ex)[:200])
            continue
        ok, steps, status = result_info(res)
        STATE["steps"] += steps
        check_terminal(res)
        if STATE["done"]:
            note(label, "terminal flag raised after", steps, "steps")
            raise Exception("episode terminated")
        if ok or steps > 0:
            break
        note(label, "no motion; retrying", status)
    try:
        cur, cq = eef_pose()
        err = math.sqrt(sum((cur[i] - pos[i]) ** 2 for i in range(3)))
    except Exception:
        cur, err = pos, -1.0
    note(label, "ok", ok, "steps", STATE["steps"], "target", [round(v, 3) for v in pos],
         "reached", [round(v, 3) for v in cur], "err", round(err, 4))
    return ok


def grip(close):
    if STATE["done"]:
        raise Exception("episode terminated")
    try:
        res = close_gripper() if close else open_gripper()
        ok, steps, status = result_info(res)
        STATE["steps"] += steps
        check_terminal(res)
        note("gripper", "close" if close else "open", ok, steps, status[:120], "value", gripper_value())
    except Exception as ex:
        note("gripper exception", str(ex)[:200])
    if STATE["done"]:
        raise Exception("episode terminated")


def hold(ticks, gripper_pos):
    # Hold the measured joints for a few ticks (lets released objects settle).
    try:
        st = get_robot_state()
        joints = st.joint_positions["primary"]
        cmd = None
        if EMB is not None:
            try:
                cmd = ArmCommand("joint_position", joints, gripper_position=gripper_pos, embodiment=EMB)
            except Exception:
                cmd = None
        if cmd is None:
            cmd = ArmCommand("joint_position", joints, gripper_position=gripper_pos)
        for tick in range(ticks):
            sr = step(RobotAction(arms={"primary": cmd}))
            STATE["steps"] += 1
            check_terminal(sr)
            if STATE["done"]:
                break
    except Exception as ex:
        note("hold exception", str(ex)[:200])


# ----------------------------------------------------------------------------
# perception helpers
# ----------------------------------------------------------------------------
CAMS = ["agentview", "wrist"]
try:
    meta = cam_robomemarena.get_controller_metadata()
    note("controller metadata", str(meta)[:1500])
    try:
        names = [str(c) for c in meta["cameras"]]
        if len(names) > 0:
            wr = [c for c in names if c.find("wrist") >= 0 or c.find("hand") >= 0]
            ag = [c for c in names if c.find("agent") >= 0]
            if len(ag) > 0:
                CAMS[0] = ag[0]
            if len(wr) > 0:
                CAMS[1] = wr[0]
    except Exception:
        pass
except Exception as ex:
    note("controller metadata unavailable", str(ex)[:200])
AGENT = CAMS[0]
WRIST = CAMS[1]
note("cameras", AGENT, WRIST)


def get_cands(cam, prompt, maxn=4):
    out = []
    try:
        s = segment_text(cam, prompt)
    except Exception as ex:
        note("segment_text exception", cam, prompt, str(ex)[:200])
        return out
    try:
        if not bool(s.ok):
            return out
    except Exception:
        pass
    cl = None
    try:
        cl = list(s.segmentations)
    except Exception:
        cl = None
    if cl is None:
        try:
            cl = list(s.masks)
        except Exception:
            cl = []
    scores = None
    try:
        scores = list(s.scores)
    except Exception:
        scores = None
    for i in range(min(maxn, len(cl))):
        c = cl[i]
        sc = None
        try:
            sc = float(c.score)
        except Exception:
            sc = None
        if sc is None and scores is not None and i < len(scores):
            try:
                sc = float(scores[i])
            except Exception:
                sc = None
        if sc is None:
            sc = 0.5
        out.append((sc, c))
    return out


def cloud_from(c, cam):
    tries = [c]
    try:
        tries.append(c.mask)
    except Exception:
        pass
    for m in tries:
        try:
            pc = mask_to_point_cloud(m, cam, target_frame=BASE)
        except Exception as ex:
            note("mask_to_point_cloud exception", str(ex)[:160])
            continue
        try:
            raw = pc.points
        except Exception:
            continue
        pts = []
        cols = None
        try:
            rawc = pc.colors
            if rawc is not None and len(rawc) == len(raw):
                cols = []
        except Exception:
            rawc = None
            cols = None
        try:
            for i in range(len(raw)):
                p = raw[i]
                x, y, z = float(p[0]), float(p[1]), float(p[2])
                if x != x or y != y or z != z:
                    continue
                if abs(x) > 20 or abs(y) > 20 or abs(z) > 20:
                    continue
                pts.append((x, y, z))
                if cols is not None:
                    try:
                        cc = rawc[i]
                        cols.append((float(cc[0]), float(cc[1]), float(cc[2])))
                    except Exception:
                        cols = None
        except Exception as ex:
            note("point conversion failed", str(ex)[:160])
            continue
        if cols is not None and len(cols) != len(pts):
            cols = None
        return pts, cols
    return [], None


def yellowness(cols):
    if cols is None or len(cols) == 0:
        return None
    r = sum(c[0] for c in cols) / len(cols)
    g = sum(c[1] for c in cols) / len(cols)
    b = sum(c[2] for c in cols) / len(cols)
    tot = r + g + b
    if tot <= 1e-9:
        return None
    return ((r + g) / 2.0 - b) / tot


def box_stats(pts, cols, table_z):
    idx = [i for i in range(len(pts)) if table_z - 0.01 <= pts[i][2] <= table_z + 0.07]
    if len(idx) < 5:
        return None
    mx = quantile([pts[i][0] for i in idx], 0.5)
    my = quantile([pts[i][1] for i in idx], 0.5)
    idx = [i for i in idx if (pts[i][0] - mx) ** 2 + (pts[i][1] - my) ** 2 < 0.07 ** 2]
    if len(idx) < 5:
        return None
    zs = [pts[i][2] for i in idx]
    top = quantile(zs, 0.9)
    tidx = [i for i in idx if pts[i][2] >= top - 0.005]
    if len(tidx) < 4:
        tidx = idx
    cx = quantile([pts[i][0] for i in tidx], 0.5)
    cy = quantile([pts[i][1] for i in tidx], 0.5)
    # principal axis of the top face
    sxx = sum((pts[i][0] - cx) ** 2 for i in tidx) / len(tidx)
    syy = sum((pts[i][1] - cy) ** 2 for i in tidx) / len(tidx)
    sxy = sum((pts[i][0] - cx) * (pts[i][1] - cy) for i in tidx) / len(tidx)
    tr = sxx + syy
    det = sxx * syy - sxy * sxy
    disc = math.sqrt(max(0.0, tr * tr / 4.0 - det))
    l1 = tr / 2.0 + disc
    l2 = max(1e-12, tr / 2.0 - disc)
    yaw = 0.5 * math.atan2(2 * sxy, sxx - syy)
    elong = math.sqrt(l1 / l2)
    yel = None
    if cols is not None:
        yel = yellowness([cols[i] for i in idx])
    st = {"x": cx, "y": cy, "top": top, "yaw": yaw, "elong": elong, "major": math.sqrt(l1),
          "n": len(idx), "yel": yel}
    height = top - table_z
    if height < 0.003 or height > 0.06:
        return None
    if math.sqrt(l1) > 0.05:
        return None
    return st


def collect_objects(cam, groups, table_z, objs, maxn=3):
    # groups: list of prompt lists; objs: list of dicts with per-group scores
    for gi in range(len(groups)):
        for prompt in groups[gi]:
            for sc, c in get_cands(cam, prompt, maxn):
                pts, cols = cloud_from(c, cam)
                st = box_stats(pts, cols, table_z)
                if st is None:
                    continue
                best = None
                bestd = 0.035
                for o in objs:
                    d = math.sqrt((o["x"] - st["x"]) ** 2 + (o["y"] - st["y"]) ** 2)
                    if d < bestd:
                        bestd = d
                        best = o
                if best is None:
                    st["s"] = [0.0 for g in groups]
                    st["s"][gi] = sc
                    st["bestsc"] = sc
                    st["cam"] = cam
                    objs.append(st)
                else:
                    if sc > best["s"][gi]:
                        best["s"][gi] = sc
                    if sc > best["bestsc"]:
                        for key in ("x", "y", "top", "yaw", "elong", "major", "n"):
                            best[key] = st[key]
                        best["bestsc"] = sc
                    if best["yel"] is None:
                        best["yel"] = st["yel"]
    return objs


def assign_pair(objs, names):
    # pick (first, second) objects maximising prompt scores + colour evidence
    best = None
    bestv = -1e9
    colour_sign = 0.0
    if names[1].find("popcorn") >= 0 or names[0].find("cream") >= 0:
        colour_sign = 1.0  # second object (popcorn) is the yellow one
    if names[0].find("popcorn") >= 0:
        colour_sign = -1.0
    for a in objs:
        for b in objs:
            if a is b:
                continue
            d = math.sqrt((a["x"] - b["x"]) ** 2 + (a["y"] - b["y"]) ** 2)
            if d < 0.045:
                continue
            v = a["s"][0] + b["s"][1]
            if colour_sign != 0.0 and a["yel"] is not None and b["yel"] is not None:
                v += 2.0 * colour_sign * (b["yel"] - a["yel"])
            if v > bestv:
                bestv = v
                best = (a, b)
    return best, bestv


def fmt_obj(o):
    if o is None:
        return "None"
    yel = o["yel"]
    return ("(%.3f, %.3f) top %.3f yaw %.1f el %.2f n %d s %s yel %s" %
            (o["x"], o["y"], o["top"], math.degrees(o["yaw"]), o["elong"], o["n"],
             str([round(v, 2) for v in o["s"]]), "None" if yel is None else str(round(yel, 3))))


# ----------------------------------------------------------------------------
# task language
# ----------------------------------------------------------------------------
def parse_language(text):
    t = " " + text.lower().replace(".", " ").replace(",", " ") + " "
    parts = t.split(" put ")
    first, second, container = "cream", "popcorn", "microwave"
    try:
        if len(parts) >= 3:
            p1 = parts[1]
            p2 = parts[2]
            for sep in (" into ", " in ", " inside "):
                if p1.find(sep) > 0:
                    rest = p1[p1.find(sep) + len(sep):]
                    first = p1[:p1.find(sep)].strip()
                    rest = rest.replace("the ", "").strip()
                    container = rest.split(" ")[0]
                    break
            for sep in (" into ", " in ", " inside ", " to "):
                if p2.find(sep) > 0:
                    second = p2[:p2.find(sep)].strip()
                    break
    except Exception:
        pass
    for art in ("the ", "a ", "an "):
        if first.startswith(art):
            first = first[len(art):]
        if second.startswith(art):
            second = second[len(art):]
    return first, second, container


ctx = get_task_context()
LANG = str(ctx.language)
FIRST, SECOND, CONTAINER = parse_language(LANG)
note("language:", LANG, "| first:", FIRST, "| second:", SECOND, "| container:", CONTAINER)
REPORT["language"] = LANG
REPORT["first"] = FIRST
REPORT["second"] = SECOND


def prompts_for(name):
    return [name + " box", name, "box of " + name]


GROUPS = [prompts_for(FIRST), prompts_for(SECOND), ["box", "small box"]]


# ----------------------------------------------------------------------------
# scene perception (arm at home, clear agentview)
# ----------------------------------------------------------------------------
def perceive_microwave():
    prompts = [CONTAINER, "microwave", "microwave oven", "black microwave oven"]
    seen = []
    for prompt in prompts:
        if prompt in seen:
            continue
        seen.append(prompt)
        for sc, c in get_cands(AGENT, prompt, 2):
            pts, cols = cloud_from(c, AGENT)
            if len(pts) >= 200:
                note("microwave mask via", prompt, "score", round(sc, 3), "points", len(pts))
                return pts
    return []


def perceive_table(mw_pts):
    for prompt in ["table", "wooden table", "table top"]:
        for sc, c in get_cands(AGENT, prompt, 2):
            pts, cols = cloud_from(c, AGENT)
            if len(pts) < 200:
                continue
            tz = quantile([p[2] for p in pts], 0.5)
            STATE["table_xy"] = (quantile([p[0] for p in pts], 0.5), quantile([p[1] for p in pts], 0.5))
            if len(mw_pts) > 0:
                mlow = quantile([p[2] for p in mw_pts], 0.02)
                if abs(tz - mlow) > 0.06:
                    note("table candidate rejected", round(tz, 3), "mw low", round(mlow, 3))
                    continue
            note("table z", round(tz, 4), "via", prompt, "points", len(pts))
            return tz
    if len(mw_pts) > 0:
        tz = quantile([p[2] for p in mw_pts], 0.02)
        note("table z fallback from microwave bottom", round(tz, 4))
        return tz
    return None


def microwave_geometry(pts, table_z):
    p = [q for q in pts if q[2] > table_z + 0.008]
    if len(p) < 100:
        return None
    mx = quantile([q[0] for q in p], 0.5)
    my = quantile([q[1] for q in p], 0.5)
    p = [q for q in p if (q[0] - mx) ** 2 + (q[1] - my) ** 2 < 0.4 ** 2]
    zt = quantile([q[2] for q in p], 0.97)
    top = [q for q in p if q[2] > zt - 0.012]
    g = {}
    g["zt"] = zt
    g["x_lo"] = quantile([q[0] for q in top], 0.02)
    g["x_hi"] = quantile([q[0] for q in top], 0.98)
    g["front"] = quantile([q[1] for q in top], 0.03)
    g["back"] = quantile([q[1] for q in top], 0.97)
    hp = [q for q in p if q[1] < g["front"] - 0.012 and table_z + 0.03 < q[2] < zt - 0.005
          and g["x_lo"] - 0.02 < q[0] < g["x_hi"] + 0.02]
    hp = densest_x_cluster(hp, 0.04)
    g["handle_n"] = len(hp)
    if len(hp) >= 5:
        g["hx"] = quantile([q[0] for q in hp], 0.5)
        g["hy"] = quantile([q[1] for q in hp], 0.05)
        g["hz"] = quantile([q[2] for q in hp], 0.5)
    return g


def densest_x_cluster(pts, width):
    # keep the points inside the most populated x-window (the handle bar), dropping
    # other small protrusions on the front face
    if len(pts) < 3:
        return pts
    order = sorted(pts)
    best = (0, 0, 0)
    j = 0
    for i in range(len(order)):
        while order[i][0] - order[j][0] > width:
            j += 1
        if i - j + 1 > best[0]:
            best = (i - j + 1, j, i)
    return order[best[1]:best[2] + 1]


def perceive_handle_points(g, table_z):
    for prompt in ["microwave door handle", "handle", "door handle"]:
        for sc, c in get_cands(AGENT, prompt, 3):
            pts, cols = cloud_from(c, AGENT)
            hp = [q for q in pts if q[1] < g["front"] + 0.005 and q[1] > g["front"] - 0.08
                  and table_z + 0.03 < q[2] < g["zt"] and g["x_lo"] - 0.02 < q[0] < g["x_hi"] + 0.02]
            hp = densest_x_cluster(hp, 0.04)
            if len(hp) >= 4:
                note("handle via", prompt, "points", len(hp))
                return hp
    return []


SCENE_OK = True
try:
    mw_pts = perceive_microwave()
    TABLE_Z = perceive_table(mw_pts)
    if TABLE_Z is None:
        raise ValueError("could not estimate table height")
    MW = microwave_geometry(mw_pts, TABLE_Z) if len(mw_pts) > 0 else None
    if MW is None:
        raise ValueError("microwave not localized")
    if "hx" not in MW:
        hp = perceive_handle_points(MW, TABLE_Z)
        if len(hp) >= 4:
            MW["hx"] = quantile([q[0] for q in hp], 0.5)
            MW["hy"] = quantile([q[1] for q in hp], 0.05)
            MW["hz"] = quantile([q[2] for q in hp], 0.5)
        else:
            raise ValueError("microwave handle not observed")
    note("microwave", str(dict((k, round(v, 3) if k != "handle_n" else v) for k, v in MW.items())))
    REPORT["microwave"] = dict((k, round(v, 3) if k != "handle_n" else v) for k, v in MW.items())

    # derived microwave targets
    ZT = MW["zt"]
    FRONT = MW["front"]
    X_LO = MW["x_lo"]
    HINGE = (X_LO, FRONT)
    bar_x = MW["hx"] - 0.006
    handle_tcp = [bar_x, min(MW["hy"] + 0.012, FRONT - 0.02),
                  max(TABLE_Z + 0.4 * (ZT - TABLE_Z), min(MW["hz"] + 0.015, ZT - 0.05))]
    Z_INS = ZT - 0.068
    X_INS1 = bar_x - 0.036
    X_INS2 = max(X_INS1 - 0.085, X_LO + 0.11)
    Y_INS = FRONT + 0.03
    note("handle tcp", [round(v, 3) for v in handle_tcp], "insert z", round(Z_INS, 3),
         "x1", round(X_INS1, 3), "x2", round(X_INS2, 3), "y", round(Y_INS, 3))

    # boxes from agentview
    OBJS = collect_objects(AGENT, GROUPS, TABLE_Z, [])
    for o in OBJS:
        note("agentview object", fmt_obj(o))
    PAIR, PAIRV = assign_pair(OBJS, [FIRST, SECOND])
    if PAIR is not None:
        note("agentview pair value", round(PAIRV, 3), "first", fmt_obj(PAIR[0]), "second", fmt_obj(PAIR[1]))
except Exception as ex:
    SCENE_OK = False
    REPORT["status"] = "perception failed: " + str(ex)[:300]
    note("perception failed:", str(ex)[:300])


# ----------------------------------------------------------------------------
# phase 1: open the microwave door
# ----------------------------------------------------------------------------
def open_door():
    grip(False)
    hx, hy, hz = handle_tcp
    go([hx - 0.04, hy - 0.17, hz + 0.03], R_HORZ, tol=0.03, max_steps=200, label="door stage")
    go([hx, hy - 0.09, hz], R_HORZ, tol=0.015, max_steps=150, label="door pre-grasp")
    go([hx, hy, hz], R_HORZ, tol=0.01, max_steps=120, label="door grasp")
    grip(True)
    start = [hx, hy, hz]
    try:
        meas, sq = eef_pose()
        dev = math.sqrt(sum((meas[i] - start[i]) ** 2 for i in range(3)))
        note("measured eef after handle close", [round(v, 3) for v in meas], "dev", round(dev, 3))
        if dev < 0.05:
            start = meas
    except Exception:
        pass
    dx = start[0] - HINGE[0]
    dy = start[1] - HINGE[1]
    r0 = math.sqrt(dx * dx + dy * dy)
    th0 = math.atan2(dy, dx)
    note("arc start", [round(v, 3) for v in start], "r0", round(r0, 3), "th0_deg", round(math.degrees(th0), 1))
    if r0 < 0.08 or r0 > 0.5:
        r0 = max(0.08, min(0.5, r0))
    sweep = math.radians(100.0)
    nwp = 10
    last = start
    for k in range(1, nwp + 1):
        f = k / float(nwp)
        th = th0 - sweep * f
        r = r0 * (1.0 - 0.07 * math.sin(math.pi * f))
        p = [HINGE[0] + r * math.cos(th), HINGE[1] + r * math.sin(th), start[2]]
        go(p, R_HORZ, tol=0.025, max_steps=45, label="door arc %d" % k)
        last = p
    grip(False)
    cur = last
    go([cur[0], cur[1] - 0.08, cur[2]], R_HORZ, tol=0.03, max_steps=100, label="door release back")
    go([cur[0], cur[1] - 0.10, cur[2] + 0.08], R_HORZ, tol=0.03, max_steps=100, label="door release up")


# ----------------------------------------------------------------------------
# phase 2: refine object poses from the wrist camera
# ----------------------------------------------------------------------------
def wrist_refine():
    global_pair = PAIR
    if global_pair is not None:
        mx = (global_pair[0]["x"] + global_pair[1]["x"]) / 2.0
        my = (global_pair[0]["y"] + global_pair[1]["y"]) / 2.0
    elif len(OBJS) > 0:
        mx = sum(o["x"] for o in OBJS) / len(OBJS)
        my = sum(o["y"] for o in OBJS) / len(OBJS)
    else:
        mx = None
    hover_h = 0.25
    if mx is None:
        if "table_xy" not in STATE:
            return None
        mx, my = STATE["table_xy"]
        hover_h = 0.40
        note("no agentview objects; wide wrist hover over table centre")
    # wrist camera sits ~5 cm ahead (+x) of the tool point when pointing down
    go([mx - 0.05, my, TABLE_Z + hover_h], R_DOWN, tol=0.02, max_steps=200, label="wrist hover")
    wobjs = collect_objects(WRIST, GROUPS, TABLE_Z, [])
    for o in wobjs:
        note("wrist object", fmt_obj(o))
    wpair, wv = assign_pair(wobjs, [FIRST, SECOND])
    if wpair is not None:
        note("wrist pair value", round(wv, 3), "first", fmt_obj(wpair[0]), "second", fmt_obj(wpair[1]))
    return wpair, wv


def match_near(objs, ref, radius):
    best = None
    bestd = radius
    for o in objs:
        d = math.sqrt((o["x"] - ref["x"]) ** 2 + (o["y"] - ref["y"]) ** 2)
        if d < bestd:
            bestd = d
            best = o
    return best


# ----------------------------------------------------------------------------
# phase 3: pick a box top-down, turn horizontal, push into the microwave
# ----------------------------------------------------------------------------
def grasp_rot(o):
    yaw = 0.0
    if o is not None and o["elong"] > 1.3:
        yaw = o["yaw"]
        while yaw > math.pi / 2:
            yaw -= math.pi
        while yaw <= -math.pi / 2:
            yaw += math.pi
    return mmul(rotz(yaw), R_DOWN), yaw


def pick(o, gi, label):
    rot, yaw = grasp_rot(o)
    pre_h = 0.12
    go([o["x"], o["y"], TABLE_Z + pre_h], rot, tol=0.015, max_steps=200, label=label + " pre-grasp")
    # refine with the wrist camera (box is ~5 cm off the optical axis)
    wobjs = collect_objects(WRIST, [GROUPS[gi], ["box"]], TABLE_Z, [], 3)
    m = match_near(wobjs, o, 0.04)
    if m is not None:
        note(label, "wrist refine", fmt_obj(m), "shift", round(m["x"] - o["x"], 3), round(m["y"] - o["y"], 3))
        o2 = dict(o)
        for key in ("x", "y", "top", "yaw", "elong"):
            o2[key] = m[key]
        o = o2
        rot, yaw = grasp_rot(o)
        go([o["x"], o["y"], TABLE_Z + pre_h], rot, tol=0.015, max_steps=100, label=label + " pre-grasp refined")
    zg = max(TABLE_Z + 0.005, min(TABLE_Z + 0.011, (TABLE_Z + o["top"]) / 2.0))
    note(label, "grasp z", round(zg, 4), "yaw_deg", round(math.degrees(yaw), 1))
    go([o["x"], o["y"], zg + 0.04], rot, tol=0.012, max_steps=120, label=label + " descend")
    go([o["x"], o["y"], zg], rot, tol=0.008, max_steps=120, label=label + " grasp")
    grip(True)
    gv = gripper_value()
    go([o["x"], o["y"], TABLE_Z + 0.13], rot, tol=0.02, max_steps=150, label=label + " lift")
    # grasp check: is a box still lying at the grasp spot? (a held box is above the table window)
    left_behind = False
    try:
        lobjs = collect_objects(WRIST, [GROUPS[gi], ["box"]], TABLE_Z, [], 3)
        lm = match_near(lobjs, o, 0.025)
        if lm is not None:
            left_behind = True
            note(label, "box still on table after lift:", fmt_obj(lm))
    except Exception as ex:
        note(label, "grasp check failed", str(ex)[:120])
    note(label, "gripper after close", gv, "after lift", gripper_value(), "left_behind", left_behind)
    return rot, o, left_behind


def insert(rot_grasp, x_ins, label, lift_xy):
    cur = [lift_xy[0], lift_xy[1], TABLE_Z + 0.13]
    lift_z = cur[2]
    go([cur[0], cur[1], lift_z], slerp_mat(rot_grasp, R_HORZ, 0.5), tol=0.03, max_steps=150, label=label + " rotate a")
    go([cur[0], cur[1], lift_z], R_HORZ, tol=0.03, max_steps=150, label=label + " rotate b")
    go([x_ins, FRONT - 0.16, Z_INS], R_HORZ, tol=0.02, max_steps=200, label=label + " stage")
    go([x_ins, FRONT - 0.07, Z_INS], R_HORZ, tol=0.012, max_steps=120, label=label + " pre-insert")
    go([x_ins, Y_INS, Z_INS], R_HORZ, tol=0.01, max_steps=120, label=label + " insert")
    go([x_ins, Y_INS, Z_INS - 0.035], R_HORZ, tol=0.01, max_steps=80, label=label + " lower")
    grip(False)
    hold(5, 1.0)
    go([x_ins, FRONT - 0.10, Z_INS - 0.03], R_HORZ, tol=0.02, max_steps=120, label=label + " retreat")
    go([x_ins, FRONT - 0.18, Z_INS + 0.05], R_HORZ, tol=0.03, max_steps=120, label=label + " retreat up")


def place_object(o, gi, x_ins, label):
    rot, o_used, missed = pick(o, gi, label)
    if missed:
        note(label, "grasp looks empty; retrying once")
        grip(False)
        rot, o_used, missed = pick(o_used, gi, label + " retry")
    insert(rot, x_ins, label, (o_used["x"], o_used["y"]))


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
try:
    if not SCENE_OK:
        raise ValueError("scene perception failed")
    open_door()
    wr = wrist_refine()
    first_obj = None
    second_obj = None
    if PAIR is not None:
        first_obj, second_obj = PAIR[0], PAIR[1]
    if wr is not None and wr[0] is not None:
        wpair = wr[0]
        if PAIR is None:
            first_obj, second_obj = wpair[0], wpair[1]
        else:
            # prefer the higher-resolution wrist estimate; keep identities consistent
            m1 = match_near([wpair[0], wpair[1]], PAIR[0], 0.05)
            if m1 is wpair[1]:
                note("wrist and agentview disagree on identity; trusting wrist view")
            first_obj, second_obj = wpair[0], wpair[1]
    if first_obj is None or second_obj is None:
        raise ValueError("could not find both objects")
    REPORT["first_obj"] = fmt_obj(first_obj)
    REPORT["second_obj"] = fmt_obj(second_obj)
    place_object(first_obj, 0, X_INS1, FIRST)
    # re-observe the second object (the first pick may have nudged it)
    place_object(second_obj, 1, X_INS2, SECOND)
    REPORT["status"] = "completed"
except Exception as ex:
    if SCENE_OK:
        REPORT["status"] = "stopped: " + str(ex)[:300]
    note("stopped:", str(ex)[:300])

REPORT["steps"] = STATE["steps"]
result = REPORT

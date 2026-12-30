import math

# ButtonUnmaskSwap: remember cube colours under containers, track container swaps
# while pressing both buttons, then lift the container(s) hiding the requested cubes.

LOGS = []


def log(*parts):
    text = " ".join(str(p) for p in parts)
    print(text)
    if len(LOGS) < 600:
        LOGS.append(text)


report = {"stage": "start"}
S = {
    "tick": 0, "mode": None, "variant": None, "terminal": False, "grip": 1.0,
    "last_obs": -1000, "track_on": False, "obs_every": 2, "emb": None,
    "arm_mode": "joint_position", "track_from": 34, "dither": 1.0,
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


def permutations(items, k):
    if k == 0:
        return [[]]
    out = []
    for i in range(len(items)):
        rest = items[:i] + items[i + 1:]
        for tail in permutations(rest, k - 1):
            out.append([items[i]] + tail)
    return out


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


def parse_targets(text):
    words = text.lower().replace(",", " ").replace(".", " ").split()
    found = []
    for i in range(len(words) - 2):
        if words[i] == "hiding" and words[i + 1] == "the":
            found.append(words[i + 2])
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

VIDEO = None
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
    if S["track_on"] and S["tick"] >= S["track_from"] and S["tick"] - S["last_obs"] >= S["obs_every"]:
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


def cloud_of(cand, cam):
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
    stride = max(1, n // 1500)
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


SCENE = {"table_z": None, "buttons": [], "cubes": {}, "tops": []}


def estimate_table_z():
    for prompt in ("table", "wooden table", "table surface"):
        cands = segment("front", prompt)
        for cand in cands[:2]:
            pts, cols = cloud_of(cand, "front")
            if pts and len(pts) > 200:
                z = quantile([p[2] for p in pts], 0.5)
                log("table z from", prompt, round(z, 4), "n", len(pts))
                return z
    return None


def color_matches(cols, color):
    if not cols:
        return None
    r = sum(c[0] for c in cols) / len(cols)
    g = sum(c[1] for c in cols) / len(cols)
    b = sum(c[2] for c in cols) / len(cols)
    chans = {"red": (r, g, b), "green": (g, r, b), "blue": (b, r, g)}
    if color not in chans:
        return None
    main, o1, o2 = chans[color]
    return main > 1.8 * max(o1, o2)


def detect_cubes(cam, colors):
    found = {}
    for color in colors:
        best = None
        for prompt in (color + " cube", color + " block", color + " square"):
            cands = segment(cam, prompt)
            for cand in cands[:4]:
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
                cm = color_matches(cols, color)
                if cm is False:
                    continue
                score = cand_score(cand) + (0.5 if cm else 0.0)
                if best is None or score > best["score"]:
                    best = {"xy": (cx, cy), "ztop": ztop, "zlow": quantile(zs, 0.05),
                            "score": score, "n": len(pts), "colour_ok": cm}
            if best is not None and best["score"] > 0.3:
                break
        if best is not None:
            found[color] = best
    # resolve two colours landing on the same object: keep higher score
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
            near_cube = False
            for c in SCENE["cubes"].values():
                if dist2(c["xy"], (cx, cy)) < 0.045:
                    near_cube = True
            if near_cube:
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


CONT = {"prompt": None, "prompts": ["white box", "white container", "box", "white cube", "container"]}


def container_dets_from(cands, cam, want_angle=False):
    dets = []
    tz = SCENE["table_z"]
    for cand in cands[:8]:
        pts, cols = cloud_of(cand, cam)
        if not pts or len(pts) < 12:
            continue
        zs = [p[2] for p in pts]
        ztop = quantile(zs, 0.95)
        if tz is not None:
            rel = ztop - tz
            if rel < 0.05 or rel > 0.10:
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
            if dist2(b["xy"], (cx, cy)) < 0.06:
                near_button = True
        if near_button:
            continue
        dup = False
        for d in dets:
            if dist2(d["xy"], (cx, cy)) < 0.03:
                dup = True
        if dup:
            continue
        det = {"xy": (cx, cy), "top": ztop, "n": len(pts), "score": cand_score(cand)}
        if want_angle:
            det["angle"] = rect_angle(top)
        dets.append(det)
    return dets


def detect_containers(want_angle=False, min_count=0):
    if CONT["prompt"] is None:
        best = None
        for prompt in CONT["prompts"]:
            dets = container_dets_from(segment("front", prompt), "front", want_angle)
            log("container prompt", prompt, "->", len(dets))
            if best is None or len(dets) > len(best[1]):
                best = (prompt, dets)
        if best is not None and len(best[1]) >= 2:
            CONT["prompt"] = best[0]
            log("container prompt chosen:", best[0])
        return best[1] if best is not None else []
    dets = container_dets_from(segment("front", CONT["prompt"]), "front", want_angle)
    if len(dets) < min_count:
        for prompt in CONT["prompts"]:
            if prompt == CONT["prompt"]:
                continue
            more = container_dets_from(segment("front", prompt), "front", want_angle)
            for m in more:
                if all(dist2(m["xy"], d["xy"]) >= 0.03 for d in dets):
                    dets.append(m)
            break
    return dets


# ----------------------------------------------------------------------------- tracker

TR = {"tracks": [], "started": False, "last_motion": None, "slots": None, "samples": 0,
      "first_tick": None, "counts": []}


def tracker_update(dets, tick, gate=0.06, anchor_thr=0.02):
    TR["samples"] += 1
    tracks = TR["tracks"]
    if not TR["started"]:
        for d in dets:
            near = [t for t in tracks if dist2(t["pos"], d) < 0.05]
            if near:
                t = near[0]
                n = t["n"]
                t["pos"] = ((t["pos"][0] * n + d[0]) / (n + 1), (t["pos"][1] * n + d[1]) / (n + 1))
                t["n"] = min(n + 1, 8)
                t["seen"] += 1
                t["anchor"] = t["pos"]
            elif len(tracks) < 6:
                tracks.append({"pos": (d[0], d[1]), "vel": (0.0, 0.0), "miss": 0, "n": 1,
                               "seen": 1, "anchor": (d[0], d[1])})
        if TR["samples"] >= 4:
            for d in dets:
                if not tracks:
                    break
                t = min(tracks, key=lambda tt: dist2(tt["anchor"], d))
                dd = dist2(t["anchor"], d)
                if anchor_thr < dd < 0.05 and t["seen"] >= 3:
                    TR["started"] = True
        if not TR["started"]:
            return
        kept = [t for t in tracks if t["seen"] >= 2]
        if kept:
            TR["tracks"] = kept
            tracks = kept
        TR["slots"] = [t["anchor"] for t in tracks]
        TR["last_motion"] = tick
        log("swap motion started at tick", tick, "slots", [(round(s[0], 3), round(s[1], 3)) for s in TR["slots"]])
    pairs = []
    for ti in range(len(tracks)):
        t = tracks[ti]
        px = t["pos"][0] + t["vel"][0]
        py = t["pos"][1] + t["vel"][1]
        for di in range(len(dets)):
            d = dets[di]
            dd = math.hypot(d[0] - px, d[1] - py)
            if dd < gate:
                pairs.append((dd, ti, di))
    pairs = sorted(pairs)
    used_t = set()
    used_d = set()
    for pair in pairs:
        ti = pair[1]
        di = pair[2]
        if ti in used_t or di in used_d:
            continue
        used_t.add(ti)
        used_d.add(di)
        t = tracks[ti]
        d = dets[di]
        k = t["miss"] + 1
        t["vel"] = (0.7 * (d[0] - t["pos"][0]) / k, 0.7 * (d[1] - t["pos"][1]) / k)
        t["pos"] = (d[0], d[1])
        t["miss"] = 0
        t["mm"] = 0
        if dist2(t["pos"], t["anchor"]) > anchor_thr:
            t["anchor"] = t["pos"]
            TR["last_motion"] = tick
    for ti in range(len(tracks)):
        if ti not in used_t:
            t = tracks[ti]
            t["miss"] += 1
            slots = TR["slots"] or []
            if slots and min(dist2(t["pos"], sl) for sl in slots) > 0.03:
                t["mm"] = t.get("mm", 0) + 1
                TR["max_moving_miss"] = max(TR.get("max_moving_miss", 0), t["mm"])
            t["pos"] = (t["pos"][0] + t["vel"][0], t["pos"][1] + t["vel"][1])
            t["vel"] = (t["vel"][0] * 0.7, t["vel"][1] * 0.7)


def tracker_finalize():
    tracks = TR["tracks"]
    slots = TR["slots"] if TR["slots"] else [t["anchor"] for t in tracks]
    TR["slots"] = slots
    n = len(tracks)
    if n == 0:
        return
    best = None
    for perm in permutations(list(range(len(slots))), n):
        c = sum(dist2(tracks[i]["pos"], slots[perm[i]]) for i in range(n))
        if best is None or c < best[0]:
            best = (c, perm)
    for i in range(n):
        tracks[i]["final"] = slots[best[1][i]]
    TR["final_cost"] = best[0] / n
    gap = None
    for i in range(n):
        for j in range(i + 1, n):
            d = dist2(tracks[i]["pos"], tracks[j]["pos"])
            if gap is None or d < gap:
                gap = d
    TR["min_gap"] = gap
    log("tracker final cost per track", round(best[0] / n, 4), "min gap", gap)


# Swap events: a swap exchanges the containers of two slots along a half circle about
# their midpoint.  Detect each event from slot vacancy + off-slot detections on that circle,
# and compose the transpositions.  Independent of per-detection identity tracking.
EV = {"state": "idle", "pair": None, "events": [], "content": None, "clean": True,
      "start": None, "quiet": 0, "fit": None}


def pair_fit(slots, a, b, pts):
    mx = (slots[a][0] + slots[b][0]) / 2.0
    my = (slots[a][1] + slots[b][1]) / 2.0
    r = dist2(slots[a], slots[b]) / 2.0
    if not pts:
        return None
    return sum(abs(dist2(d, (mx, my)) - r) for d in pts) / len(pts)


def events_update(dets, tick, occ_r=0.02, off_r=0.03):
    slots = TR["slots"]
    if not slots:
        return
    n = len(slots)
    if EV["content"] is None:
        EV["content"] = list(range(n))
    occ = [any(dist2(d, slots[i]) < occ_r for d in dets) for i in range(n)]
    off = [d for d in dets if min(dist2(d, sl) for sl in slots) > off_r]
    vac = [i for i in range(n) if not occ[i]]
    if EV["state"] == "swap":
        EV["nsamp"] += 1
        for i in vac:
            EV["vac_counts"][i] += 1
        for d in off:
            EV["offs"].append(d)
        provisional_pair()
        a = EV["pair"][0]
        b = EV["pair"][1]
        on_circle = [d for d in off if pair_fit(slots, a, b, [d]) < 0.03]
        if occ[a] and occ[b] and not on_circle:
            commit_event(tick, False)
        else:
            if on_circle:
                EV["quiet"] = 0
            else:
                EV["quiet"] += 1
            if EV["quiet"] >= 4 and tick - EV["start"] >= 30:
                commit_event(tick, True)
        if EV["state"] == "swap":
            return
    if off:
        EV["idle_off"] = EV.get("idle_off", 0) + 1
        if EV["idle_off"] == 3:
            EV["missed"] = EV.get("missed", 0) + 1
            log("event model: off-slot detections while idle at tick", tick)
    else:
        EV["idle_off"] = 0
    if len(vac) >= 2 and off:
        best = best_pair(slots, vac, off)
        if best is not None and best[0] < 0.03:
            EV["state"] = "swap"
            EV["idle_off"] = 0
            EV["pair"] = best[1]
            EV["start"] = tick
            EV["quiet"] = 0
            EV["fit"] = best[0]
            EV["nsamp"] = 1
            EV["vac_counts"] = [1 if i in vac else 0 for i in range(n)]
            EV["offs"] = list(off)
            log("swap event start tick", tick, "provisional slots", best[1], "fit", round(best[0], 4))


def provisional_pair():
    slots = TR["slots"]
    n = len(slots)
    need = 0.6 * EV["nsamp"]
    cands = [i for i in range(n) if EV["vac_counts"][i] >= need]
    if len(cands) < 2:
        cands = sorted(range(n), key=lambda i: -EV["vac_counts"][i])[:3]
    best = best_pair(slots, cands, EV["offs"])
    if best is not None:
        EV["pair"] = best[1]
        EV["fit"] = best[0]


def best_pair(slots, vac, off):
    best = None
    for i in range(len(vac)):
        for j in range(i + 1, len(vac)):
            c = pair_fit(slots, vac[i], vac[j], off)
            if c is not None and (best is None or c < best[0]):
                best = (c, (vac[i], vac[j]))
    return best


def commit_event(tick, forced):
    a = EV["pair"][0]
    b = EV["pair"][1]
    content = EV["content"]
    content[a], content[b] = content[b], content[a]
    EV["events"].append({"pair": [a, b], "start": EV["start"], "end": tick, "forced": forced,
                         "fit": round(EV["fit"], 4) if EV["fit"] is not None else None})
    if forced:
        EV["clean"] = False
    log("swap event committed", a, b, "ticks", EV["start"], tick, "forced", forced)
    EV["state"] = "idle"
    EV["pair"] = None


def track_sample():
    n_expected = max(len(TR["tracks"]), len(SCENE["cubes"]))
    dets = detect_containers(False, min_count=n_expected)
    TR["counts"].append(len(dets))
    for d in dets:
        if len(SCENE["tops"]) < 400:
            SCENE["tops"].append(d["top"])
    if TR["first_tick"] is None and dets:
        TR["first_tick"] = S["tick"]
    xy = [d["xy"] for d in dets]
    was_started = TR["started"]
    tracker_update(xy, S["tick"])
    if was_started:
        events_update(xy, S["tick"])
    if EV["state"] == "swap":
        TR["last_motion"] = S["tick"]


# ----------------------------------------------------------------------------- program


def measured_top():
    if SCENE["tops"]:
        return quantile(SCENE["tops"], 0.5)
    return SCENE["table_z"] + 0.07 if SCENE["table_z"] is not None else ee_pos()[2] - 0.1


def colour_to_track():
    mapping = {}
    slots = TR["slots"] if TR["slots"] else [t["anchor"] for t in TR["tracks"]]
    for color in SCENE["cubes"]:
        cxy = SCENE["cubes"][color]["xy"]
        if not slots:
            break
        bi = min(range(len(slots)), key=lambda i: dist2(slots[i], cxy))
        mapping[color] = bi
        log("cube", color, "at", (round(cxy[0], 3), round(cxy[1], 3)), "-> track", bi,
            "slot", (round(slots[bi][0], 3), round(slots[bi][1], 3)), "d", round(dist2(slots[bi], cxy), 3))
    return mapping


def grasp_quat(angle):
    if angle is None:
        return Q_DOWN
    theta = angle - ALPHA0
    theta = theta - (math.pi / 2) * math.floor((theta + math.pi / 4) / (math.pi / 2))
    return qmul(qyaw(theta), Q_DOWN)


def fresh_container_near(xy, radius=0.05):
    dets = detect_containers(True, min_count=1)
    best = None
    for d in dets:
        dd = dist2(d["xy"], xy)
        if dd < radius and (best is None or dd < best[0]):
            best = (dd, d)
    return best[1] if best else None


def cube_visible_near(color, xy):
    """Return (best score of a correctly coloured cube near xy, any-other-colour score)."""
    best = 0.0
    for prompt in (color + " cube", color + " block"):
        cands = segment("front", prompt)
        for cand in cands[:4]:
            pts, cols = cloud_of(cand, "front")
            if not pts:
                continue
            cx = quantile([p[0] for p in pts], 0.5)
            cy = quantile([p[1] for p in pts], 0.5)
            if dist2((cx, cy), xy) < 0.05 and color_matches(cols, color) is not False:
                ztop = quantile([p[2] for p in pts], 0.95)
                if SCENE["table_z"] is None or ztop - SCENE["table_z"] < 0.065:
                    best = max(best, cand_score(cand))
        if best > 0.3:
            break
    return best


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


def pick_container(xy, top_guess, place_back):
    """Grasp the container near xy and lift it; retry once if it stayed on the table."""
    info = {"slot": (round(xy[0], 4), round(xy[1], 4))}
    det = fresh_container_near(xy)
    if det is not None:
        xy = det["xy"]
        top = det["top"]
        angle = det.get("angle")
    else:
        top = top_guess
        angle = None
        log("pick: no fresh detection near", xy, "using tracked slot")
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
    info["terminal_after_lift"] = S["terminal"]
    if S["terminal"]:
        return info
    if place_back:
        put_back(xy, top, quat)
    return info


try:
    # ---- tick 0: memorise the scene before the containers drop
    SCENE["table_z"] = estimate_table_z()
    colors = ["red", "green", "blue"]
    for c in TARGETS:
        if c not in colors:
            colors.append(c)
    SCENE["cubes"] = detect_cubes("front", colors)
    if len(SCENE["cubes"]) < len(set(TARGETS)):
        more = detect_cubes("wrist", [c for c in colors if c not in SCENE["cubes"]])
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
            "score", round(c["score"], 3), "colour_ok", c["colour_ok"])
    report["cubes"] = {k: [round(SCENE["cubes"][k]["xy"][0], 3), round(SCENE["cubes"][k]["xy"][1], 3)] for k in SCENE["cubes"]}

    SCENE["buttons"] = detect_buttons("front")
    if len(SCENE["buttons"]) < 2:
        log("front camera found", len(SCENE["buttons"]), "buttons; trying wrist")
        wb = detect_buttons("wrist")
        if len(wb) > len(SCENE["buttons"]):
            SCENE["buttons"] = wb
    report["buttons"] = [[round(b["xy"][0], 3), round(b["xy"][1], 3), round(b["top"], 3)] for b in SCENE["buttons"]]
    log("buttons", report["buttons"], "table_z", SCENE["table_z"])
    report["table_z"] = SCENE["table_z"]

    # ---- buttons, with container tracking interleaved every few ticks
    report["stage"] = "buttons"
    S["track_on"] = True
    S["obs_every"] = 2
    do_close()
    buttons = sorted(SCENE["buttons"], key=lambda b: -b["xy"][1])
    tz = SCENE["table_z"]
    if tz is None:
        # conservative: hover heights measured from the button tops instead of the table
        tz = min(b["top"] for b in SCENE["buttons"]) if SCENE["buttons"] else ee_pos()[2] - 0.3
    gates = [(0, 62), (118, 150)]  # (tick to move over button, tick to start pressing)
    for bi in range(len(buttons)):
        b = buttons[bi]
        start_gate = gates[min(bi, 1)][0]
        press_gate = gates[min(bi, 1)][1]
        hover = (b["xy"][0], b["xy"][1], tz + 0.15)
        guard = 0
        while S["tick"] < start_gate and not S["terminal"] and guard < 200:
            hold(2, 0.0)
            guard += 1
        move_cart(hover, Q_DOWN, 0.0, speed=0.010)
        guard = 0
        while S["tick"] < press_gate and not S["terminal"] and guard < 200:
            hold(2, 0.0)
            guard += 1
        move_cart((b["xy"][0], b["xy"][1], b["top"] + 0.01), Q_DOWN, 0.0, lin_step=0.02, speed=0.008, settle_ticks=4)
        move_cart((b["xy"][0], b["xy"][1], b["top"] - 0.03), Q_DOWN, 0.0, lin_step=0.01, speed=0.004, settle_ticks=8)
        hold(6, 0.0)
        move_cart(hover, Q_DOWN, 0.0, speed=0.008)
        log("pressed button", bi, "tick", S["tick"])

    # ---- wait until the swaps are over
    report["stage"] = "waiting"
    guard = 0
    while not S["terminal"] and guard < 250:
        guard += 1
        t = S["tick"]
        if TR["started"] and t >= 225 and TR["last_motion"] is not None and t - TR["last_motion"] >= 40:
            break
        if not TR["started"] and t >= 265:
            log("no swap motion observed by tick", t)
            break
        if t >= 340:
            log("waiting cap reached at tick", t)
            break
        hold(2, 0.0)
    S["track_on"] = False
    do_open()
    tracker_finalize()
    report["tracker"] = {
        "n_tracks": len(TR["tracks"]), "started": TR["started"], "last_motion": TR["last_motion"],
        "samples": TR["samples"], "first_tick": TR["first_tick"],
        "counts_hist": {str(k): TR["counts"].count(k) for k in set(TR["counts"])},
    }
    log("tracker", report["tracker"])
    for i in range(len(TR["tracks"])):
        t = TR["tracks"][i]
        log("track", i, "pos", (round(t["pos"][0], 3), round(t["pos"][1], 3)), "final",
            (round(t["final"][0], 3), round(t["final"][1], 3)) if "final" in t else None, "seen", t["seen"])

    if EV["state"] == "swap":
        commit_event(S["tick"], True)
    mapping = colour_to_track()
    # where did each original slot's container end up according to the event model?
    ev_final = {}
    if EV["content"] is not None and TR["slots"]:
        for k in range(len(EV["content"])):
            ev_final[EV["content"][k]] = k
    tr_final = {}
    for i in range(len(TR["tracks"])):
        t = TR["tracks"][i]
        if "final" in t:
            tr_final[i] = min(range(len(TR["slots"])), key=lambda k: dist2(TR["slots"][k], t["final"]))
    agree = all(ev_final.get(i) == tr_final.get(i) for i in mapping.values())
    events_ok = EV["clean"] and len(EV["events"]) > 0 and EV.get("missed", 0) == 0
    tracker_bad = (TR.get("final_cost", 0.0) > 0.03 or (TR.get("min_gap") is not None and TR["min_gap"] < 0.04)
                   or TR.get("max_moving_miss", 0) >= 3)
    report["tracker_bad"] = tracker_bad
    report["tracker_max_moving_miss"] = TR.get("max_moving_miss", 0)
    report["events_missed"] = EV.get("missed", 0)
    use_events = (not agree) and events_ok and tracker_bad
    report["events"] = EV["events"]
    report["track_vs_events_agree"] = agree
    report["final_from"] = "events" if use_events else "tracker"
    log("events", EV["events"], "agree", agree, "using", report["final_from"])
    if use_events:
        for i in range(len(TR["tracks"])):
            if i in ev_final:
                TR["tracks"][i]["final"] = TR["slots"][ev_final[i]]
    report["mapping"] = mapping

    # ---- pick the containers
    report["stage"] = "picking"
    picks = []
    used = set()
    for ti in range(len(TARGETS)):
        if S["terminal"]:
            break
        color = TARGETS[ti]
        last = ti == len(TARGETS) - 1
        if color in mapping and mapping[color] not in used:
            tr = TR["tracks"][mapping[color]]
            xy = tr.get("final", tr["pos"])
            used.add(mapping[color])
        else:
            # unknown colour: choose an unused track that holds no other known colour
            known = set(mapping.values())
            options = [i for i in range(len(TR["tracks"])) if i not in used and i not in known]
            if not options:
                options = [i for i in range(len(TR["tracks"])) if i not in used]
            if not options:
                log("no container left for", color)
                break
            used.add(options[0])
            tr = TR["tracks"][options[0]]
            xy = tr.get("final", tr["pos"])
            log("colour", color, "not mapped; guessing track", options[0])
        top_guess = (measured_top())
        info = pick_container(xy, top_guess, place_back=not last)
        info["color"] = color
        picks.append(info)
        log("pick", info)
    report["picks"] = picks

    # ---- if the episode did not end after the last lift, look under the lifted container
    if not S["terminal"] and TARGETS and picks:
        hold(10, 0.0)
    if not S["terminal"] and TARGETS and picks:
        report["stage"] = "recovery"
        last_color = TARGETS[-1]
        q = picks[-1]
        lifted = q.get("lift_verified_1") or q.get("lift_verified_2")
        own = cube_visible_near(last_color, q["xy"])
        other = 0.0
        for c in ("red", "green", "blue"):
            if c != last_color:
                other = max(other, cube_visible_near(c, q["xy"]))
        log("episode still running after final lift; lifted", lifted, "target cube score", own, "other colour", other)
        report["final_check"] = {"lifted": lifted, "own": own, "other": other}
        wrong = lifted and own < 0.2 and other > 0.4
        if wrong:
            put_back(q["xy"], q["top"], q["quat"])
            others = [i for i in range(len(TR["tracks"])) if i not in used]
            known_other = [mapping[c] for c in mapping if c not in TARGETS]
            others = [i for i in others if i not in known_other] + [i for i in others if i in known_other]
            for i in others[:2]:
                if S["terminal"]:
                    break
                tr = TR["tracks"][i]
                xy = tr.get("final", tr["pos"])
                info = pick_container(xy, measured_top(), place_back=False)
                log("recovery pick", info)
                if S["terminal"]:
                    break
                hold(8, 0.0)
                if S["terminal"]:
                    break
                own = cube_visible_near(last_color, info["xy"])
                if own >= 0.2:
                    break
                put_back(info["xy"], info["top"], info["quat"])
    report["stage"] = "done"
except Exception as exc:
    report["error"] = str(exc)[:500]
    log("program exception:", str(exc)[:500])

report["ticks"] = S["tick"]
report["terminal"] = S["terminal"]
report["step_mode"] = S["mode"]
report["step_variant"] = S["variant"]
report["log_tail"] = LOGS[-80:]
result = report

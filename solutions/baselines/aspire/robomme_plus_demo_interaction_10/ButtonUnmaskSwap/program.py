import math

# ButtonUnmaskSwap (RoboMME-Plus): many identical containers drop onto coloured cubes and
# shuffle around the table.  Remember where the requested cubes are at tick 0, track EVERY
# container per tick from fused front+wrist point clouds (height band + whiteness), press both
# buttons, wait for the shuffle to stop (or chase if it never stops), then lift the containers
# hiding the requested cubes in order (putting all but the last back down).

LOGS = []


def log(*parts):
    text = " ".join(str(p) for p in parts)
    print(text)
    if len(LOGS) < 900:
        LOGS.append(text)


report = {"stage": "start"}
S = {"tick": 0, "mode": None, "variant": None, "terminal": False, "grip": 1.0,
     "arm_mode": "joint_position", "emb": None, "track_on": False, "phase": "init",
     "held": None}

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


def is_terminal(res):
    flag = False
    try:
        if res.terminated is True or res.terminated == 1:
            flag = True
    except Exception:
        pass
    try:
        if res.truncated is True or res.truncated == 1:
            flag = True
    except Exception:
        pass
    return flag


def steps_of(res, default):
    try:
        return int(res.steps_executed)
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
try:
    log("robot state:", str(state0)[:1200])
except Exception:
    pass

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
    log("controller meta:", mtext[:2000])
    if "joint_position" not in mtext:
        for cand in ("joint_positions", "absolute_joint_position", "joint_pos"):
            if cand in mtext:
                S["arm_mode"] = cand
                break
except Exception as exc:
    log("controller meta failed", exc)

try:
    tmeta = cam_robomme.get_task_metadata()
    log("task meta:", str(tmeta)[:1500])
except Exception as exc:
    log("task meta failed", exc)

try:
    VIDEO = cam_robomme.get_conditioning_video()
    try:
        log("video len", len(VIDEO))
        log("video[0]", str(VIDEO[0])[:600])
        log("video[-1]", str(VIDEO[len(VIDEO) - 1])[:300])
    except Exception:
        log("video str", str(VIDEO)[:600])
except Exception as exc:
    log("conditioning video failed", exc)

# ----------------------------------------------------------------------------- probe the observation

IMG = {"front": (256, 256), "wrist": (256, 256)}
try:
    obs0 = get_observation()
    log("obs str:", str(obs0)[:1500])
    try:
        cams = obs0.cameras
        for name in cams:
            cobj = cams[name]
            log("camera", name, ":", str(cobj)[:800])
            try:
                shp = cobj.rgb.shape
                IMG[name] = (int(shp[0]), int(shp[1]))
                log("camera", name, "rgb shape", shp)
            except Exception as exc:
                log("camera rgb shape failed", name, exc)
    except Exception as exc:
        log("obs cameras failed", exc)
except Exception as exc:
    log("get_observation failed", exc)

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
    S["last_grip"] = grip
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


def refresh_state():
    st = get_robot_state()
    S["ee"] = tuple(float(v) for v in st.end_effector_poses["primary"].position)
    S["q"] = [float(v) for v in st.joint_positions["primary"]]
    S["state_tick"] = S["tick"]


def tick(target, grip):
    before = S["tick"]
    tick_once(target, grip)
    if S["tick"] == before:
        S["tick"] += 1
    refresh_state()
    if S["track_on"]:
        perceive()


def settle(goal, grip, ticks=12, tol=0.012):
    for k in range(ticks):
        if S["terminal"]:
            return
        q = cur_joints()
        if max(abs(q[i] - goal[i]) for i in range(len(goal))) < tol:
            return
        tick(goal, grip)


def hold(ticks, grip):
    if M["q"] is not None:
        hold_sp(ticks, grip)
        return
    goal = S.get("last_target") or cur_joints()
    for k in range(ticks):
        if S["terminal"]:
            return
        tick(list(goal), grip)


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
    if S.get("state_tick") == S["tick"] and S.get("ee") is not None:
        return S["ee"]
    refresh_state()
    return S["ee"]


# setpoint-based Cartesian motion: the commanded setpoint advances at <= vmax per tick toward
# a (possibly moving) goal; IK is seeded with the previous commanded joints; completion is judged
# on the measured TCP.  The controller lags its command, so never re-anchor on the measured pose.
M = {"sp": None, "yaw": 0.0, "q": None}


def quat_of(theta):
    return qmul(qyaw(theta), Q_DOWN)


def sp_reset():
    M["sp"] = ee_pos()
    M["q"] = cur_joints()


def goto(goal, grip, vmax=0.008, tol=0.006, max_ticks=150, yaw=None, wyaw=0.06, track=None,
         lead=1.0, name="", vxy=None):
    if M["sp"] is None or M["q"] is None:
        sp_reset()
    fails = 0
    for i in range(max_ticks):
        if S["terminal"]:
            return False
        if track is not None:
            t = TRK[track]
            g = (t["p"][0] + lead * t["v"][0], t["p"][1] + lead * t["v"][1], goal[2])
        else:
            g = goal
        sp = M["sp"]
        d = [g[0] - sp[0], g[1] - sp[1], g[2] - sp[2]]
        dn = math.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
        if vxy is not None:
            # separate horizontal / vertical speed limits (follow a moving target while descending)
            dh = math.hypot(d[0], d[1])
            fh = 1.0 if dh <= vxy else vxy / dh
            dz = d[2]
            if dz > vmax:
                dz = vmax
            if dz < -vmax:
                dz = -vmax
            nsp = (sp[0] + d[0] * fh, sp[1] + d[1] * fh, sp[2] + dz)
            if dh <= vxy and abs(d[2]) <= vmax:
                dn = 0.0
        elif dn > vmax:
            nsp = (sp[0] + d[0] * vmax / dn, sp[1] + d[1] * vmax / dn, sp[2] + d[2] * vmax / dn)
        else:
            nsp = (g[0], g[1], g[2])
        nyaw = M["yaw"]
        if yaw is not None:
            dy = yaw - M["yaw"]
            if dy > wyaw:
                dy = wyaw
            if dy < -wyaw:
                dy = -wyaw
            nyaw = M["yaw"] + dy
        sol = ik(nsp, quat_of(nyaw), M["q"])
        if sol is None:
            fails += 1
            if fails <= 3:
                log("goto", name, "IK failed at", [round(v, 3) for v in nsp])
            if fails >= 8:
                return False
            tick(M["q"], grip)
            continue
        M["sp"] = nsp
        M["yaw"] = nyaw
        M["q"] = sol
        tick(sol, grip)
        m = ee_pos()
        err = math.sqrt((m[0] - g[0]) ** 2 + (m[1] - g[1]) ** 2 + (m[2] - g[2]) ** 2)
        yaw_done = yaw is None or abs(yaw - M["yaw"]) < 1e-6
        if dn <= vmax and yaw_done and err < tol:
            return True
    if name != "follow":
        log("goto", name, "not converged after", max_ticks, "ticks")
    return False


def hold_sp(ticks, grip, track=None):
    """Hold (or follow a track in xy at the current setpoint height) for some ticks."""
    if M["sp"] is None:
        sp_reset()
    for i in range(ticks):
        if S["terminal"]:
            return
        if track is not None:
            goto((0, 0, M["sp"][2]), grip, vmax=0.004, tol=-1.0, max_ticks=1, track=track, name="follow")
        else:
            tick(M["q"], grip)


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
    per_seg_ticks = max(1, int(math.ceil((length / nseg) / speed)))
    cur = cur_joints()
    for goal in waypoints:
        delta = max(abs(goal[i] - cur[i]) for i in range(len(goal)))
        n = max(per_seg_ticks, int(math.ceil(delta / 0.035)))
        for k in range(1, n + 1):
            if S["terminal"]:
                return False
            tick([cur[i] + (goal[i] - cur[i]) * k / n for i in range(len(goal))], grip)
        cur = list(goal)
    settle(waypoints[-1], grip, ticks=settle_ticks)
    return True


def set_grip_ticks(grip, ticks):
    goal = S.get("last_target") or cur_joints()
    for k in range(ticks):
        if S["terminal"]:
            return
        tick(list(goal), grip)
    S["grip"] = grip


# ----------------------------------------------------------------------------- perception: clouds

PC = {"mask_kind": None, "fail": 0, "cscale": None}


def full_mask(cam, kind):
    h, w = IMG.get(cam, (256, 256))
    if kind == 0:
        return [[True] * w for r in range(h)]
    if kind == 1:
        return [[1] * w for r in range(h)]
    return [[255] * w for r in range(h)]


MASKS = {}


def scene_cloud(cam):
    """Whole-image point cloud of one camera in BASE frame (or None)."""
    kinds = [PC["mask_kind"]] if PC["mask_kind"] is not None else [0, 1, 2]
    for kind in kinds:
        key = cam + str(kind)
        if key not in MASKS:
            MASKS[key] = full_mask(cam, kind)
        try:
            pc = mask_to_point_cloud(MASKS[key], cam, target_frame=BASE)
            n = len(pc.points)
            if n > 0:
                if PC["mask_kind"] is None:
                    log("full-image mask kind", kind, "works on", cam, "points", n, "pc:", str(pc)[:300])
                PC["mask_kind"] = kind
                return pc
        except Exception as exc:
            if PC["fail"] < 6:
                log("mask_to_point_cloud kind", kind, cam, "raised", str(exc)[:300])
            PC["fail"] += 1
    return None


def crop(pc, lo, hi):
    try:
        out = crop_point_cloud(pc, list(lo), list(hi))
        return out
    except Exception as exc:
        if PC["fail"] < 10:
            log("crop_point_cloud raised", str(exc)[:200])
        PC["fail"] += 1
        return None


def pts_cols(pc, cap):
    """Return (points, colours scaled to 0..255) subsampled to <= cap."""
    if pc is None:
        return [], []
    try:
        pts = pc.points
        n = len(pts)
    except Exception:
        return [], []
    if n == 0:
        return [], []
    stride = max(1, int(math.ceil(n / float(cap))))
    P = []
    C = []
    cols = None
    try:
        cols = pc.colors
        if cols is None or len(cols) != n:
            cols = None
    except Exception:
        cols = None
    if cols is not None and PC["cscale"] is None:
        mx = 0.0
        for i in range(0, n, max(1, n // 50)):
            c = cols[i]
            mx = max(mx, float(c[0]), float(c[1]), float(c[2]))
        PC["cscale"] = 255.0 if mx <= 1.0 else 1.0
        log("colour scale", PC["cscale"], "max sample", mx)
    sc = PC["cscale"] or 1.0
    for i in range(0, n, stride):
        p = pts[i]
        P.append((float(p[0]), float(p[1]), float(p[2])))
        if cols is not None:
            c = cols[i]
            C.append((float(c[0]) * sc, float(c[1]) * sc, float(c[2]) * sc))
    if cols is None:
        C = None
    return P, C


def is_white(c):
    mn = min(c[0], c[1], c[2])
    mx = max(c[0], c[1], c[2])
    return mn > 140 and mx - mn < 40


def colour_class(c):
    r, g, b = c[0], c[1], c[2]
    if r > 70 and r > 2.0 * g and r > 2.0 * b:
        return "red"
    if g > 70 and g > 1.6 * r and g > 1.6 * b:
        return "green"
    if b > 70 and b > 1.6 * r and b > 1.6 * g:
        return "blue"
    return None


SC = {"table_z": None, "band": None, "cubes": {}, "buttons": [], "static": set(), "ctop": None}
BIG = 5.0


def white_points(cam, zlo, zhi, cap=1500):
    pc = scene_cloud(cam)
    if pc is None:
        return []
    cp = crop(pc, (-BIG, -BIG, zlo), (BIG, BIG, zhi))
    if cp is None:
        P, C = pts_cols(pc, 20000)
        sel = []
        for i in range(len(P)):
            if zlo <= P[i][2] <= zhi and (C is None or is_white(C[i])):
                sel.append(P[i])
        return sel[:cap]
    P, C = pts_cols(cp, cap)
    out = []
    for i in range(len(P)):
        if C is None or is_white(C[i]):
            out.append(P[i])
    return out


def cell(p):
    return (int(math.floor(p[0] / 0.01)), int(math.floor(p[1] / 0.01)))


# ----------------------------------------------------------------------------- tick-0 scene memory


def scene_init():
    pc = scene_cloud("front")
    if pc is None:
        log("NO scene cloud; perception path broken")
        return False
    P, C = pts_cols(pc, 6000)
    SC["table_z"] = quantile([p[2] for p in P], 0.5)
    log("table z", round(SC["table_z"], 4), "n", len(P))
    tz = SC["table_z"]
    found = {}
    for cam in ("front", "wrist"):
        pcc = scene_cloud(cam)
        if pcc is None:
            continue
        cp = crop(pcc, (-BIG, -BIG, tz + 0.004), (BIG, BIG, tz + 0.06))
        if cp is None:
            continue
        Q, D = pts_cols(cp, 8000)
        if D is None:
            continue
        for i in range(len(Q)):
            cl = colour_class(D[i])
            if cl is None:
                continue
            found.setdefault(cl, {}).setdefault(cam, []).append(Q[i])
    for cl in found:
        best = None
        for cam in found[cl]:
            pts = found[cl][cam]
            if len(pts) < 6:
                continue
            mx = quantile([p[0] for p in pts], 0.5)
            my = quantile([p[1] for p in pts], 0.5)
            near = [p for p in pts if dist2(p, (mx, my)) < 0.03]
            if len(near) < 5:
                continue
            cx = sum(p[0] for p in near) / len(near)
            cy = sum(p[1] for p in near) / len(near)
            if best is None or len(near) > best["n"]:
                best = {"xy": (cx, cy), "n": len(near), "cam": cam, "ztop": quantile([p[2] for p in near], 0.95)}
        if best is not None:
            SC["cubes"][cl] = best
            log("cube", cl, "xy", (round(best["xy"][0], 3), round(best["xy"][1], 3)), "n", best["n"], "cam", best["cam"])
    # static white clutter in the container band at tick 0 (robot pedestal etc.)
    for cam in ("front", "wrist"):
        for p in white_points(cam, tz + 0.045, tz + 0.15, cap=3000):
            SC["static"].add(cell(p))
    log("static cells", len(SC["static"]))
    # tall static obstacles (e.g. an occluder pillar): anything well above the table objects at
    # tick 0, away from the robot base, while the arm is parked high
    obst = []
    for cam in ("front", "wrist"):
        pcc = scene_cloud(cam)
        if pcc is None:
            continue
        cp = crop(pcc, (-BIG, -BIG, tz + 0.12), (BIG, BIG, tz + 0.45))
        if cp is None:
            continue
        Q, D = pts_cols(cp, 4000)
        tcp = ee_pos()
        for q in Q:
            if math.hypot(q[0], q[1]) < 0.20:
                continue
            if dist2(q, tcp) < 0.15 and q[2] > tcp[2] - 0.25:
                continue
            obst.append(q)
    SC["obst"] = obst
    SC["obst_top"] = quantile([q[2] for q in obst], 0.98) if len(obst) >= 30 else None
    if SC["obst_top"] is not None:
        log("tall obstacle points", len(obst), "top", round(SC["obst_top"], 3),
            "x", round(min(q[0] for q in obst), 3), round(max(q[0] for q in obst), 3),
            "y", round(min(q[1] for q in obst), 3), round(max(q[1] for q in obst), 3))
    return True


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
        return None
    P, C = pts_cols(pc, 1500)
    return P


def segment(cam, prompt):
    try:
        return seg_list(segment_text(cam, prompt))
    except Exception as exc:
        log("segment_text raised", prompt, str(exc)[:160])
        return []


def detect_buttons(cam):
    best = []
    tz = SC["table_z"]
    for prompt in ("button", "white button", "push button", "round button"):
        cands = segment(cam, prompt)
        got = []
        for cand in cands[:6]:
            pts = cloud_of(cand, cam)
            if not pts or len(pts) < 8:
                continue
            zs = [p[2] for p in pts]
            ztop = quantile(zs, 0.97)
            cx = quantile([p[0] for p in pts], 0.5)
            cy = quantile([p[1] for p in pts], 0.5)
            spread = quantile([dist2((p[0], p[1]), (cx, cy)) for p in pts], 0.9)
            if spread > 0.06:
                continue
            if tz is not None:
                rel = ztop - tz
                if rel < 0.008 or rel > 0.06:
                    continue
            near_cube = False
            for c in SC["cubes"].values():
                if dist2(c["xy"], (cx, cy)) < 0.04:
                    near_cube = True
            if near_cube:
                continue
            cap = [p for p in pts if p[2] > ztop - 0.006]
            if len(cap) >= 3:
                cx = sum(p[0] for p in cap) / len(cap)
                cy = sum(p[1] for p in cap) / len(cap)
            dup = False
            for gg in got:
                if dist2(gg["xy"], (cx, cy)) < 0.04:
                    dup = True
            if not dup:
                got.append({"xy": (cx, cy), "top": ztop, "score": cand_score(cand), "n": len(pts)})
        if len(got) >= 2:
            got = sorted(got, key=lambda gg: -gg["score"])[:2]
            return got
        if len(got) > len(best):
            best = got
    return best


# ----------------------------------------------------------------------------- tracker

TRK = []
MAP = {}
TS = {"init": False, "R": 0.035, "minp": 6, "still": 0, "maxspeed_hist": [], "spawned": 0,
      "last_log": -100, "frames": 0}


def frame_points():
    """Fused container-top points (x, y) from both cameras for this tick."""
    band = SC["band"]
    tz = SC["table_z"]
    if band is None:
        zlo = tz + 0.045
        zhi = tz + 0.15
    else:
        zlo = band[0]
        zhi = band[1]
    tcp = ee_pos()
    excl = None
    if S["phase"] == "buttons" and tcp[2] < zhi + 0.14:
        excl = 0.10
    elif S["phase"] == "buttons" and tcp[2] < zhi + 0.25:
        excl = 0.07
    if S["held"] is not None and tcp[2] < zhi + 0.15:
        excl = 0.06
    out = []
    for cam in ("front", "wrist"):
        for p in white_points(cam, zlo, zhi, cap=1200):
            if cell(p) in SC["static"]:
                continue
            if math.hypot(p[0], p[1]) < 0.20:
                continue
            if excl is not None and dist2(p, tcp) < excl:
                continue
            out.append(p)
    return out


def clusters(points, min_n=20):
    occ = {}
    for i in range(len(points)):
        occ.setdefault(cell(points[i]), []).append(i)
    seen = set()
    out = []
    for k in occ:
        if k in seen:
            continue
        stack = [k]
        seen.add(k)
        mem = []
        while stack:
            c = stack.pop()
            mem = mem + occ[c]
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    nb = (c[0] + dx, c[1] + dy)
                    if nb in occ and nb not in seen:
                        seen.add(nb)
                        stack.append(nb)
        if len(mem) >= min_n:
            xs = [points[i][0] for i in mem]
            ys = [points[i][1] for i in mem]
            out.append({"xy": (sum(xs) / len(xs), sum(ys) / len(ys)), "n": len(mem),
                        "pts": [points[i] for i in mem]})
    return out


def split_big(cls):
    """Split clusters that are much larger than the median into 2 via 2-means."""
    if len(cls) < 3:
        return cls
    med = quantile([c["n"] for c in cls], 0.5)
    out = []
    for c in cls:
        if c["n"] < 1.7 * med:
            out.append(c)
            continue
        pts = c["pts"]
        far = max(pts, key=lambda p: dist2(p, c["xy"]))
        far2 = max(pts, key=lambda p: dist2(p, far))
        a = far
        b = far2
        for it in range(6):
            A = [p for p in pts if dist2(p, a) <= dist2(p, b)]
            B = [p for p in pts if dist2(p, a) > dist2(p, b)]
            if not A or not B:
                break
            a = (sum(p[0] for p in A) / len(A), sum(p[1] for p in A) / len(A))
            b = (sum(p[0] for p in B) / len(B), sum(p[1] for p in B) / len(B))
        log("split big cluster n", c["n"], "med", med)
        out.append({"xy": a, "n": c["n"] // 2, "pts": []})
        out.append({"xy": b, "n": c["n"] // 2, "pts": []})
    return out


def tracker_init(points):
    cls = split_big(clusters(points))
    for c in cls:
        TRK.append({"p": c["xy"], "v": (0.0, 0.0), "miss": 0, "held": False, "n": c["n"], "id": len(TRK)})
    # target containers that were not seen get a track at the cube position
    for col in SC["cubes"]:
        cxy = SC["cubes"][col]["xy"]
        if not TRK or min(dist2(t["p"], cxy) for t in TRK) > 0.03:
            TRK.append({"p": cxy, "v": (0.0, 0.0), "miss": 0, "held": False, "n": 0, "id": len(TRK)})
            log("added unseen track at cube", col)
    TS["init"] = True
    for col in TARGETS:
        if col in SC["cubes"] and TRK:
            cxy = SC["cubes"][col]["xy"]
            k = min(range(len(TRK)), key=lambda j: dist2(TRK[j]["p"], cxy))
            MAP[col] = k
            log("target", col, "-> track", k, "d", round(dist2(TRK[k]["p"], cxy), 4))
    TS["targets"] = set(MAP.values())
    log("tracker init tick", S["tick"], "tracks", len(TRK), [(round(t["p"][0], 3), round(t["p"][1], 3), t["n"]) for t in TRK])


def tracker_update(points):
    R2 = TS["R"] * TS["R"]
    act = [k for k in range(len(TRK)) if not TRK[k]["held"] and not TRK[k].get("dead")]
    pred = {}
    for k in act:
        t = TRK[k]
        pred[k] = (t["p"][0] + t["v"][0], t["p"][1] + t["v"][1])
    cnt = {}
    unassigned = []
    for it in range(2):
        sums = {}
        for k in act:
            sums[k] = [0.0, 0.0, 0]
        last = it == 1
        if last:
            unassigned = []
        for p in points:
            best = None
            bd = R2
            for k in act:
                q = pred[k]
                dx = p[0] - q[0]
                dy = p[1] - q[1]
                d = dx * dx + dy * dy
                if d < bd:
                    bd = d
                    best = k
            if best is not None:
                s = sums[best]
                s[0] += p[0]
                s[1] += p[1]
                s[2] += 1
            elif last:
                unassigned.append(p)
        for k in act:
            s = sums[k]
            cnt[k] = s[2]
            if s[2] >= TS["minp"]:
                pred[k] = (s[0] / s[2], s[1] / s[2])
    maxv = 0.0
    for k in act:
        t = TRK[k]
        if cnt[k] >= TS["minp"]:
            nv = (pred[k][0] - t["p"][0], pred[k][1] - t["p"][1])
            t["v"] = (0.5 * t["v"][0] + 0.5 * nv[0], 0.5 * t["v"][1] + 0.5 * nv[1])
            t["p"] = pred[k]
            t["miss"] = 0
            t["n"] = cnt[k]
        else:
            t["p"] = (t["p"][0] + t["v"][0], t["p"][1] + t["v"][1])
            t["v"] = (t["v"][0] * 0.8, t["v"][1] * 0.8)
            t["miss"] += 1
            t["n"] = cnt[k]
        sp = math.hypot(t["v"][0], t["v"][1])
        if sp > maxv:
            maxv = sp
    # merge duplicate non-target tracks sharing one container
    tg = TS.get("targets", set())
    for a in act:
        for b in act:
            if a < b and not TRK[a].get("dead") and not TRK[b].get("dead"):
                if dist2(TRK[a]["p"], TRK[b]["p"]) < 0.022:
                    if a in tg and b in tg:
                        continue
                    if a in tg:
                        drop = b
                    elif b in tg:
                        drop = a
                    else:
                        drop = a if TRK[a]["n"] < TRK[b]["n"] else b
                    if drop in tg:
                        continue
                    TRK[drop]["dead"] = True
                    log("merged duplicate track", drop, "into", b if drop == a else a, "tick", S["tick"])
    # spawn tracks for persistent unexplained clusters (containers hidden at init)
    if unassigned:
        for c in clusters(unassigned, min_n=40):
            if all(dist2(c["xy"], TRK[k]["p"]) > 0.05 for k in range(len(TRK)) if not TRK[k]["held"] and not TRK[k].get("dead")):
                # a lost track (no points for a while) most plausibly is this reappearing container
                lost = [k for k in act if not TRK[k].get("dead") and TRK[k]["miss"] >= 3]
                best = None
                for k in lost:
                    dd = dist2(c["xy"], TRK[k]["p"])
                    reach = min(0.05 + 0.006 * TRK[k]["miss"], 0.25)
                    if dd < reach and (best is None or dd < best[0]):
                        best = (dd, k)
                if best is not None:
                    k = best[1]
                    log("reacquired lost track", k, "miss", TRK[k]["miss"], "jump", round(best[0], 3), "tick", S["tick"])
                    TRK[k]["p"] = c["xy"]
                    TRK[k]["v"] = (0.0, 0.0)
                    TRK[k]["miss"] = 0
                    TRK[k]["n"] = c["n"]
                    continue
                TRK.append({"p": c["xy"], "v": (0.0, 0.0), "miss": 0, "held": False, "n": c["n"], "id": len(TRK)})
                TS["spawned"] += 1
                log("spawned track", len(TRK) - 1, "at", (round(c["xy"][0], 3), round(c["xy"][1], 3)), "n", c["n"], "tick", S["tick"])
    return maxv


def perceive():
    if SC["table_z"] is None or S.get("frozen"):
        return
    pts = frame_points()
    TS["frames"] += 1
    if not TS["init"]:
        if len(pts) > 150:
            if SC["band"] is None:
                zs = [p[2] for p in pts]
                top = quantile(zs, 0.9)
                SC["ctop"] = top
                SC["band"] = (top - 0.011, top + 0.008)
                log("container top", round(top, 4), "band", SC["band"], "tick", S["tick"])
                pts = frame_points()
            if len(pts) > 150:
                tracker_init(pts)
        return
    maxv = tracker_update(pts)
    TS["maxspeed_hist"].append(maxv)
    if maxv < 0.0006:
        TS["still"] += 1
    else:
        TS["still"] = 0
    if S["tick"] - TS["last_log"] >= 20:
        TS["last_log"] = S["tick"]
        log("t", S["tick"], "npts", len(pts), "maxv", round(maxv, 4), "tracks",
            [(t["id"], round(t["p"][0], 3), round(t["p"][1], 3), t["n"]) for t in TRK if not t.get("dead")])


# ----------------------------------------------------------------------------- picking


def rect_angle(xy_points):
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


def track_angle(k):
    pts = frame_points()
    t = TRK[k]
    mine = []
    for p in pts:
        best = min(range(len(TRK)), key=lambda j: dist2(p, TRK[j]["p"]) if not (TRK[j]["held"] or TRK[j].get("dead")) else 9.0)
        if best == k and dist2(p, t["p"]) < 0.035:
            mine.append(p)
    ang = rect_angle(mine)
    log("track", k, "angle pts", len(mine), "angle", None if ang is None else round(math.degrees(ang), 1))
    return ang


def grasp_theta(angle):
    if angle is None:
        return 0.0
    theta = angle - ALPHA0
    theta = theta - (math.pi / 2) * math.floor((theta + math.pi / 4) / (math.pi / 2))
    return theta


def cube_seen_near(color, xy, radius=0.045):
    tz = SC["table_z"]
    n = 0
    for cam in ("front", "wrist"):
        pc = scene_cloud(cam)
        if pc is None:
            continue
        cp = crop(pc, (xy[0] - radius, xy[1] - radius, tz + 0.004), (xy[0] + radius, xy[1] + radius, tz + 0.05))
        if cp is None:
            continue
        Q, D = pts_cols(cp, 3000)
        if D is None:
            continue
        for i in range(len(Q)):
            if colour_class(D[i]) == color:
                n += 1
    return n


def pick_track(k, last, color):
    t = TRK[k]
    top = SC["ctop"] if SC["ctop"] is not None else SC["table_z"] + 0.07
    hover_z = top + 0.09
    grasp_z = top - 0.012
    lift_z = top + 0.14
    info = {"track": k, "start_xy": (round(t["p"][0], 4), round(t["p"][1], 4)), "t0": S["tick"]}
    cur = ee_pos()
    if cur[2] < hover_z - 0.01:
        goto((cur[0], cur[1], hover_z), S["grip"], vmax=0.008, tol=0.01, max_ticks=40, name="rise")
    if S["grip"] < 0.5:
        hold_sp(8, 1.0)
        S["grip"] = 1.0
    # transit above tall obstacles (and high when containers keep moving, for a wide wrist view)
    tz = SC["table_z"]
    tr_z = hover_z
    if S.get("continuous"):
        tr_z = max(tr_z, tz + 0.28)
    if SC.get("obst_top") is not None:
        tr_z = max(tr_z, SC["obst_top"] + 0.10)
    cur = ee_pos()
    if cur[2] < tr_z - 0.01:
        goto((M["sp"][0], M["sp"][1], tr_z), 1.0, vmax=0.010, tol=0.02, max_ticks=60, yaw=0.0, name="rise-transit")
    for attempt in range(2):
        goto((0, 0, tr_z), 1.0, vmax=0.010, tol=0.01, max_ticks=160, yaw=0.0, track=k, lead=2.0, name="transit")
        cur = ee_pos()
        err = dist2(cur, TRK[k]["p"])
        if err < 0.03:
            break
        log("transit blocked? xy err", round(err, 3), "at", [round(v, 3) for v in cur], "-> going higher")
        info["transit_retry"] = True
        tr_z = tr_z + 0.12
        goto((M["sp"][0], M["sp"][1], tr_z), 1.0, vmax=0.010, tol=0.02, max_ticks=60, yaw=0.0, name="rise-retry")
    moving = S.get("continuous")
    if moving:
        # containers keep moving: do not linger low over the table (the arm occludes the front
        # camera); converge loosely, then descend with a fast horizontal follow
        goto((0, 0, hover_z), 1.0, vmax=0.010, tol=0.015, max_ticks=50, yaw=0.0, track=k, lead=3.0, name="to-hover")
    else:
        goto((0, 0, hover_z), 1.0, vmax=0.010, tol=0.006, max_ticks=80, yaw=0.0, track=k, lead=2.0, name="to-hover")
    ang = track_angle(k)
    theta = grasp_theta(ang)
    info["angle"] = ang
    info["theta"] = round(theta, 3)
    if moving:
        goto((0, 0, hover_z), 1.0, vmax=0.004, vxy=0.012, tol=0.012, max_ticks=30, yaw=theta, track=k, lead=3.0, name="align")
        ok = goto((0, 0, grasp_z), 1.0, vmax=0.005, vxy=0.012, tol=0.006, max_ticks=70, yaw=theta, track=k, lead=2.0, name="descend")
    else:
        goto((0, 0, hover_z), 1.0, vmax=0.006, tol=0.005, max_ticks=60, yaw=theta, track=k, lead=2.0, name="align")
        # descend while following the container
        ok = goto((0, 0, grasp_z), 1.0, vmax=0.004, tol=0.005, max_ticks=90, yaw=theta, track=k, lead=1.0, name="descend")
    info["descend_ok"] = ok
    cur = ee_pos()
    info["grasp_xyz"] = (round(cur[0], 4), round(cur[1], 4), round(cur[2], 4))
    info["track_at_grasp"] = (round(TRK[k]["p"][0], 4), round(TRK[k]["p"][1], 4))
    # close (keep following in xy while the jaw closes)
    hold_sp(3, 0.5, track=k)
    if moving:
        hold_sp(11, 0.0, track=k)
    else:
        hold_sp(11, 0.0)
    S["grip"] = 0.0
    S["held"] = k
    TRK[k]["held"] = True
    cur = ee_pos()
    goto((M["sp"][0], M["sp"][1], lift_z), 0.0, vmax=0.006, tol=0.01, max_ticks=60, name="lift")
    hold_sp(4, 0.0)
    info["lifted_tick"] = S["tick"]
    if S["terminal"]:
        return info
    seen = cube_seen_near(color, (info["grasp_xyz"][0], info["grasp_xyz"][1]))
    info["target_cube_pts"] = seen
    log("after lift: target", color, "cube points under grasp", seen)
    if last:
        return info
    # put it back where it was lifted
    goto((M["sp"][0], M["sp"][1], grasp_z + 0.004), 0.0, vmax=0.004, tol=0.006, max_ticks=60, name="lower")
    hold_sp(10, 1.0)
    S["grip"] = 1.0
    cur = ee_pos()
    TRK[k]["held"] = False
    TRK[k]["p"] = (cur[0], cur[1])
    TRK[k]["v"] = (0.0, 0.0)
    S["held"] = None
    clear_z = SC["table_z"] + 0.28 if S.get("continuous") else hover_z
    goto((M["sp"][0], M["sp"][1], clear_z), 1.0, vmax=0.010, tol=0.02, max_ticks=40, name="clear")
    return info


# ----------------------------------------------------------------------------- program

try:
    ok = scene_init()
    report["cubes"] = {k: [round(SC["cubes"][k]["xy"][0], 3), round(SC["cubes"][k]["xy"][1], 3)] for k in SC["cubes"]}
    report["table_z"] = SC["table_z"]
    SC["buttons"] = detect_buttons("front")
    if len(SC["buttons"]) < 2:
        wb = detect_buttons("wrist")
        if len(wb) > len(SC["buttons"]):
            SC["buttons"] = wb
    report["buttons"] = [[round(b["xy"][0], 3), round(b["xy"][1], 3), round(b["top"], 3)] for b in SC["buttons"]]
    log("buttons", report["buttons"])

    # ---- tracking runs inside every tick from now on; containers land at ~tick 10 while the
    # arm is still high on its way to the first button (there is a deadline on both presses)
    S["track_on"] = True
    mapping = MAP
    # ---- press both buttons (tracking continues every tick); hover high between presses so
    # the wrist camera keeps a wide view of the table
    S["phase"] = "buttons"
    report["stage"] = "buttons"
    tz = SC["table_z"]
    sp_reset()
    S["grip"] = 0.0
    high = tz + 0.22
    for b in SC["buttons"]:
        for q in SC.get("obst", []):
            if dist2(q, b["xy"]) < 0.15:
                high = max(high, SC["obst_top"] + 0.08)
    buttons = sorted(SC["buttons"], key=lambda b: -b["xy"][1])
    for bi in range(len(buttons)):
        b = buttons[bi]
        goto((b["xy"][0], b["xy"][1], high), 0.0, vmax=0.012, tol=0.015, max_ticks=150, yaw=0.0, name="btn-high")
        goto((b["xy"][0], b["xy"][1], b["top"] + 0.012), 0.0, vmax=0.012, tol=0.006, max_ticks=60, name="btn-above")
        goto((b["xy"][0], b["xy"][1], b["top"] - 0.02), 0.0, vmax=0.004, tol=0.004, max_ticks=12, name="btn-press")
        hold_sp(2, 0.0)
        log("pressed button", bi, "tick", S["tick"], "tcp", [round(v, 3) for v in ee_pos()])
        goto((b["xy"][0], b["xy"][1], high), 0.0, vmax=0.012, tol=0.03, max_ticks=50, name="btn-up")
    report["buttons_done_tick"] = S["tick"]
    guard = 0
    while not TS["init"] and not S["terminal"] and guard < 40:
        hold_sp(1, 0.0)
        guard += 1
    report["mapping"] = dict(MAP)
    report["init_tick"] = TS.get("init_tick")
    # back to the start pose: widest unoccluded wrist view of the table
    goto(P_START, 0.0, vmax=0.012, tol=0.02, max_ticks=60, yaw=0.0, name="observe")
    # ---- watch the shuffle from the start pose (widest wrist view) until it stops.
    report["stage"] = "watching"
    S["phase"] = "wait"
    TS["still"] = 0
    continuous = False
    while not S["terminal"]:
        if TS["still"] >= 15:
            break
        if S["tick"] >= min(320, report.get("buttons_done_tick", 170) + 150):
            continuous = True
            log("containers still moving at tick", S["tick"], "-> continuous mode")
            break
        hold_sp(1, 0.0)
    report["motion_stop_tick"] = S["tick"]
    report["continuous"] = continuous
    S["continuous"] = continuous
    if not continuous:
        # the shuffle is over: containers only move when we move them
        S["frozen"] = True
    for col in mapping:
        t = TRK[mapping[col]]
        log("after watch", col, "track", mapping[col], (round(t["p"][0], 3), round(t["p"][1], 3)), "miss", t["miss"])

    for col in mapping:
        t = TRK[mapping[col]]
        log("final", col, "track", mapping[col], (round(t["p"][0], 3), round(t["p"][1], 3)), "miss", t["miss"])
    report["final_tracks"] = [(t["id"], round(t["p"][0], 3), round(t["p"][1], 3), t["miss"]) for t in TRK]

    # ---- pick the containers in order
    S["phase"] = "pick"
    report["stage"] = "picking"
    picks = []
    for ti in range(len(TARGETS)):
        if S["terminal"]:
            break
        col = TARGETS[ti]
        if col not in mapping:
            log("no track for", col)
            continue
        info = pick_track(mapping[col], ti == len(TARGETS) - 1, col)
        info["color"] = col
        picks.append(info)
        log("pick", info)
    report["picks"] = picks
    if not S["terminal"]:
        hold(20, 0.0)
    report["stage"] = "done"
except Exception as exc:
    report["error"] = str(exc)[:500]
    log("program exception:", str(exc)[:500])

report["ticks"] = S["tick"]
report["terminal"] = S["terminal"]
report["step_mode"] = S["mode"]
report["step_variant"] = S["variant"]
report["n_tracks"] = len(TRK)
report["log_tail"] = LOGS[-120:]
result = report

# T07 Pour sauce over the frypan twice, then place the bottle into the bowl drainer.
# Strategy (from the demonstrations, all geometry derived at runtime by perception):
#   1. localize the sauce bottle (agentview coarse, wrist refine), top-down grasp at mid-height
#   2. lift, carry above the frypan centre (derived from the pan's point cloud)
#   3. tilt the bottle about the base y axis, hold, return upright, hold, tilt again, hold
#   4. if the episode has not terminated, carry the bottle above the drainer and release it
import math

report = {"stage": "start", "log": []}


def log(msg):
    print(msg)
    report["log"].append(str(msg))


# ---------------------------------------------------------------- math helpers
def quantile(values, fraction):
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return 0.0
    idx = int((len(ordered) - 1) * fraction)
    return ordered[max(0, min(len(ordered) - 1, idx))]


def q_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def q_norm(q):
    n = math.sqrt(sum(c * c for c in q))
    return tuple(c / n for c in q)


def q_axis_angle(axis, angle):
    n = math.sqrt(sum(c * c for c in axis))
    s = math.sin(angle / 2.0)
    return (math.cos(angle / 2.0), axis[0] / n * s, axis[1] / n * s, axis[2] / n * s)


def q_rotate(q, v):
    w, x, y, z = q
    p = (0.0, v[0], v[1], v[2])
    qc = (w, -x, -y, -z)
    r = q_mul(q_mul(q, p), qc)
    return (r[1], r[2], r[3])


def tilt_deg(q):
    zax = q_rotate(q, (0.0, 0.0, 1.0))
    c = max(-1.0, min(1.0, -zax[2]))
    return math.degrees(math.acos(c))


# ---------------------------------------------------------------- runtime helpers
TERMINATED = {"flag": False}


def check_done(res):
    if res is None:
        return False
    done = False
    try:
        if res.terminated:
            done = True
    except Exception:
        pass
    try:
        if res.truncated:
            done = True
    except Exception:
        pass
    try:
        if res.done:
            done = True
    except Exception:
        pass
    try:
        st = str(res.status).lower()
        if "terminat" in st or "episode_done" in st or st == "done" or "truncat" in st:
            done = True
    except Exception:
        pass
    if done:
        TERMINATED["flag"] = True
        log("episode reported termination")
    return done


def eef_pose():
    st = get_robot_state()
    return st.end_effector_poses["primary"]


def joints_now():
    st = get_robot_state()
    return list(st.joint_positions["primary"])


def move(pose, tol=0.015, steps=300, label=""):
    if TERMINATED["flag"]:
        return None
    try:
        res = move_to_pose(pose, tolerance=tol, max_steps=steps)
    except Exception as exc:
        log("move %s raised %s" % (label, exc))
        return None
    check_done(res)
    try:
        log("move %s ok=%s status=%s steps=%s" % (label, res.ok, res.status, res.steps_executed))
    except Exception:
        log("move %s ok=%s" % (label, res.ok))
    return res


def move_retry(pose, tol=0.015, steps=300, label="", tries=2):
    res = None
    for attempt in range(tries):
        res = move(pose, tol, steps * (attempt + 1), label + "#%d" % attempt)
        if res is None or TERMINATED["flag"]:
            return res
        if res.ok:
            return res
    return res


HOLD_MODE = {"mode": None}


def hold(ticks, gripper):
    """Advance time holding the current joints and the gripper command."""
    if TERMINATED["flag"]:
        return 0
    target = joints_now()
    emb = None
    try:
        emb = get_robot_state().embodiment
    except Exception:
        emb = None
    done_ticks = 0
    builders = []

    def b1():
        return RobotAction(arms={"primary": ArmCommand("joint_position", target, gripper_position=gripper, embodiment=emb)})

    def b2():
        return RobotAction(arms={"primary": ArmCommand("joint_position", target, gripper_position=gripper)})

    def b3():
        return RobotAction({"primary": ArmCommand("joint_position", target, gripper)})

    builders = [b1, b2, b3]
    order = builders
    if HOLD_MODE["mode"] is not None:
        order = [builders[HOLD_MODE["mode"]]]
    for tick in range(ticks):
        stepped = False
        for bi in range(len(order)):
            try:
                action = order[bi]()
                res = step(action)
            except Exception as exc:
                if tick == 0:
                    log("hold builder failed: %s" % exc)
                continue
            ok = True
            try:
                ok = bool(res.ok)
            except Exception:
                ok = True
            if not ok:
                if tick == 0:
                    try:
                        log("hold step not ok: %s" % res.error)
                    except Exception:
                        log("hold step not ok")
                continue
            if HOLD_MODE["mode"] is None:
                HOLD_MODE["mode"] = builders.index(order[bi])
                order = [order[bi]]
            stepped = True
            done_ticks += 1
            if check_done(res):
                return done_ticks
            break
        if not stepped:
            break
    if done_ticks < ticks and not TERMINATED["flag"]:
        # fallback: a servo to the current joints with an unreachable tolerance
        try:
            res = move_to_joints(target, tolerance=1e-6, max_steps=ticks - done_ticks)
            check_done(res)
            try:
                done_ticks += int(res.steps_executed)
            except Exception:
                pass
            log("hold fallback executed, total ticks %d" % done_ticks)
        except Exception as exc:
            log("hold fallback raised %s" % exc)
    if done_ticks < ticks and not TERMINATED["flag"]:
        # last resort: dither the pose by a few millimetres, keeping orientation
        try:
            cur = eef_pose()
            q = tuple(float(c) for c in cur.quaternion_wxyz)
            cp = tuple(float(c) for c in cur.position)
            sign = 1.0
            loops = 0
            while done_ticks < ticks and loops < 20 and not TERMINATED["flag"]:
                loops += 1
                tgt = Pose((cp[0], cp[1], cp[2] + 0.003 * sign), q, BASE)
                sign = -sign
                res = move_to_pose(tgt, tolerance=0.001, max_steps=max(5, min(40, ticks - done_ticks)))
                check_done(res)
                n = 0
                try:
                    n = int(res.steps_executed)
                except Exception:
                    n = 0
                if n <= 0:
                    n = 1
                done_ticks += n
            log("hold dither total ticks %d" % done_ticks)
        except Exception as exc:
            log("hold dither raised %s" % exc)
    return done_ticks


def candidates(camera, prompts):
    out = []
    for prompt in prompts:
        try:
            seg = segment_text(camera, prompt)
        except Exception as exc:
            log("segment %s/%s raised %s" % (camera, prompt, exc))
            continue
        if not seg.ok:
            continue
        cands = []
        try:
            cands = list(seg.segmentations)[:5]
        except Exception:
            cands = []
        for cand in cands:
            try:
                cloud = mask_to_point_cloud(cand, camera, target_frame=BASE)
                pts = [tuple(float(c) for c in p) for p in cloud.points]
            except Exception as exc:
                log("cloud failed %s" % exc)
                continue
            if len(pts) < 15:
                continue
            score = 0.0
            try:
                score = float(cand.score)
            except Exception:
                pass
            out.append({"prompt": prompt, "score": score, "pts": pts})
        if out:
            log("prompt '%s' on %s gave %d candidates" % (prompt, camera, len(out)))
            return out
    return out


def stats(pts):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    zs = [p[2] for p in pts]
    return {
        "x05": quantile(xs, 0.05), "x50": quantile(xs, 0.5), "x95": quantile(xs, 0.95),
        "y05": quantile(ys, 0.05), "y50": quantile(ys, 0.5), "y95": quantile(ys, 0.95),
        "z02": quantile(zs, 0.02), "z50": quantile(zs, 0.5), "z98": quantile(zs, 0.98),
        "n": len(pts),
    }


def fmt(v):
    return [round(float(c), 3) for c in v]


# ---------------------------------------------------------------- setup
BASE = get_robot_state().base_frame
try:
    report["task"] = get_task_context().language
except Exception:
    report["task"] = None
log("task: %s" % report["task"])
try:
    meta = cam_robomemarena.get_controller_metadata()
    log("controller: %s" % (meta,))
except Exception as exc:
    log("controller metadata failed %s" % exc)

cam_names = ["agentview", "wrist"]
try:
    obs = get_observation()
    keys = list(obs.cameras.keys())
    log("cameras: %s" % keys)
    wrist = [k for k in keys if "wrist" in k or "hand" in k]
    agent = [k for k in keys if "agent" in k]
    if agent:
        cam_names[0] = agent[0]
    if wrist:
        cam_names[1] = wrist[0]
except Exception as exc:
    log("observation camera listing failed %s" % exc)
AGENT, WRIST = cam_names

home = eef_pose()
DOWN_Q = q_norm(tuple(float(c) for c in home.quaternion_wxyz))
home_pos = tuple(float(c) for c in home.position)
log("home eef %s quat %s tilt %.1f" % (fmt(home_pos), fmt(DOWN_Q), tilt_deg(DOWN_Q)))
if tilt_deg(DOWN_Q) > 20.0:
    DOWN_Q = (0.0, 1.0, 0.0, 0.0)
    log("home orientation not top-down, using canonical top-down")


def P(x, y, z, q=None):
    return Pose((float(x), float(y), float(z)), q if q is not None else DOWN_Q, BASE)


# ---------------------------------------------------------------- perception (clean view)
BOTTLE_PROMPTS = ("tomato sauce bottle", "sauce bottle", "red bottle", "bottle", "can")
PAN_PROMPTS = ("frying pan", "frypan", "black pan", "pan")
DRAINER_PROMPTS = ("bowl drainer", "dish drainer", "dish rack", "metal basket", "silver box")


def describe(c):
    s = stats(c["pts"])
    s["h"] = s["z98"] - s["z02"]
    s["w"] = max(s["x95"] - s["x05"], s["y95"] - s["y05"])
    return s


def select(camera, prompts, accept, label):
    """Return (candidate, stats) with the best score that passes accept(); try prompts in order."""
    for prompt in prompts:
        group = candidates(camera, (prompt,))
        best = None
        for c in group:
            s = describe(c)
            okc = accept(s)
            log("%s cand '%s' score %.2f h %.3f w %.3f c %s z02 %.3f -> %s" % (
                label, prompt, c["score"], s["h"], s["w"], fmt((s["x50"], s["y50"], s["z50"])), s["z02"], okc))
            if okc and (best is None or c["score"] > best[0]["score"]):
                best = (c, s)
        if best is not None:
            return best
    return None


# table height: the lowest robust z among the first candidates of every object
lows = []
for prompts in (BOTTLE_PROMPTS[:1], PAN_PROMPTS[:1], DRAINER_PROMPTS[:1]):
    for c in candidates(AGENT, prompts):
        lows.append(describe(c)["z02"])
table_z = min(lows) if lows else None
log("table z estimate %s from %s" % (table_z, fmt(lows)))


def near_table(s, margin=0.04):
    return table_z is None or s["z02"] < table_z + margin


bottle = select(AGENT, BOTTLE_PROMPTS,
                lambda s: s["h"] > 0.02 and s["w"] < 0.15 and near_table(s), "bottle")
if bottle is None:
    bottle = select(AGENT, BOTTLE_PROMPTS, lambda s: s["w"] < 0.2, "bottle-loose")
if bottle is None:
    raise ValueError("sauce bottle not found")


def bottle_centre(c, s):
    tp = [p for p in c["pts"] if p[2] > s["z98"] - 0.012]
    if len(tp) >= 5:
        return quantile([p[0] for p in tp], 0.5), quantile([p[1] for p in tp], 0.5)
    return s["x50"], s["y50"]


bs = bottle[1]
b_top = bs["z98"]
b_bot = bs["z02"]
bx, by = bottle_centre(bottle[0], bs)
log("bottle agentview centre %s top %.3f bottom %.3f" % (fmt((bx, by)), b_top, b_bot))

pan = select(AGENT, PAN_PROMPTS,
             lambda s: s["w"] > 0.08 and s["h"] < 0.14 and near_table(s)
             and math.hypot(s["x50"] - bx, s["y50"] - by) > 0.04, "pan")
if pan is None:
    pan = select(AGENT, PAN_PROMPTS, lambda s: s["w"] > 0.05, "pan-loose")
if pan is None:
    raise ValueError("frypan not found")
ps = pan[1]
dx = ps["x95"] - ps["x05"]
dy = ps["y95"] - ps["y05"]
diam = min(dx, dy)


def axis_centre(lo, mid, hi, extent):
    if extent > 1.25 * diam:
        c_lo = lo + diam / 2.0
        c_hi = hi - diam / 2.0
        return c_lo if abs(c_lo - mid) < abs(c_hi - mid) else c_hi
    return (lo + hi) / 2.0


pan_x = axis_centre(ps["x05"], ps["x50"], ps["x95"], dx)
pan_y = axis_centre(ps["y05"], ps["y50"], ps["y95"], dy)
if math.hypot(pan_x - ps["x50"], pan_y - ps["y50"]) > diam / 2.0:
    pan_x, pan_y = ps["x50"], ps["y50"]
pan_top = ps["z98"]
log("pan centre %s diam %.3f top %.3f (median %s)" % (fmt((pan_x, pan_y)), diam, pan_top, fmt((ps["x50"], ps["y50"]))))

drain = select(AGENT, DRAINER_PROMPTS,
               lambda s: s["w"] > 0.06 and s["h"] > 0.04
               and math.hypot(s["x50"] - pan_x, s["y50"] - pan_y) > 0.06
               and math.hypot(s["x50"] - bx, s["y50"] - by) > 0.05, "drainer")
drain_xy = None
drain_top = None
if drain is not None:
    ds = drain[1]
    drain_top = ds["z98"]
    rim = [p for p in drain[0]["pts"] if p[2] > drain_top - 0.03]
    if len(rim) < 10:
        rim = drain[0]["pts"]
    rx05 = quantile([p[0] for p in rim], 0.05)
    rx95 = quantile([p[0] for p in rim], 0.95)
    ry05 = quantile([p[1] for p in rim], 0.05)
    ry95 = quantile([p[1] for p in rim], 0.95)
    cx = (rx05 + rx95) / 2.0
    cy = (ry05 + ry95) / 2.0
    # the drainer is split into two compartments along its long side; aim at the one
    # nearer the pan so the bottle does not land on the divider
    if ry95 - ry05 >= rx95 - rx05:
        o1 = (cx, cy - (ry95 - ry05) / 4.0)
        o2 = (cx, cy + (ry95 - ry05) / 4.0)
    else:
        o1 = (cx - (rx95 - rx05) / 4.0, cy)
        o2 = (cx + (rx95 - rx05) / 4.0, cy)
    drain_xy = o1 if math.hypot(o1[0] - pan_x, o1[1] - pan_y) <= math.hypot(o2[0] - pan_x, o2[1] - pan_y) else o2
    log("drainer centre %s slot %s top %.3f" % (fmt((cx, cy)), fmt(drain_xy), drain_top))
report["scene"] = {"bottle": fmt((bx, by, b_top, b_bot)), "pan": fmt((pan_x, pan_y, pan_top, diam)),
                   "drainer": fmt(drain_xy) if drain_xy else None, "table_z": table_z}


# ---------------------------------------------------------------- grasp
def refine_with_wrist(bx, by, b_top):
    try:
        wsel = select(WRIST, BOTTLE_PROMPTS,
                      lambda s: math.hypot(s["x50"] - bx, s["y50"] - by) < 0.05 and s["w"] < 0.15
                      and abs(s["z98"] - b_top) < 0.04, "wrist")
        if wsel is not None:
            nx, ny = bottle_centre(wsel[0], wsel[1])
            if math.hypot(nx - bx, ny - by) < 0.02:
                ax, ay = 0.5 * (nx + bx), 0.5 * (ny + by)
                log("wrist bottle centre %s, agentview %s, using mean %s" % (fmt((nx, ny)), fmt((bx, by)), fmt((ax, ay))))
                return ax, ay, b_top
            log("wrist centre %s disagrees with agentview %s; keeping agentview" % (fmt((nx, ny)), fmt((bx, by))))
    except Exception as exc:
        log("wrist refinement failed %s" % exc)
    return bx, by, b_top


def grasp_once(bx, by, b_top, b_bot):
    open_gripper()
    above_z = b_top + 0.15
    move_retry(P(bx, by, above_z), tol=0.01, steps=300, label="above_bottle")
    bx, by, b_top = refine_with_wrist(bx, by, b_top)
    height = max(0.03, b_top - b_bot)
    grasp_z = max(b_bot + 0.5 * height, b_top - 0.045)
    log("grasp at %s height %.3f" % (fmt((bx, by, grasp_z)), height))
    move_retry(P(bx, by, above_z), tol=0.01, steps=200, label="above_bottle_refined")
    move_retry(P(bx, by, grasp_z + 0.06), tol=0.01, steps=200, label="pregrasp")
    move_retry(P(bx, by, grasp_z), tol=0.008, steps=250, label="grasp")
    res = close_gripper()
    check_done(res)
    hold(5, 0.0)
    try:
        st = get_robot_state()
        log("gripper state after close: %s" % (st.gripper_positions,))
    except Exception:
        pass
    move_retry(P(bx, by, grasp_z + 0.10), tol=0.015, steps=200, label="lift1")
    move_retry(P(bx, by, grasp_z + 0.27), tol=0.015, steps=250, label="lift2")
    return bx, by, b_top, grasp_z


report["stage"] = "grasp"
bx, by, b_top, grasp_z = grasp_once(bx, by, b_top, b_bot)
lift_z = grasp_z + 0.27

# verify: is a bottle still standing on the table near where it was grasped?
for attempt in range(2):
    if TERMINATED["flag"]:
        break
    left = None
    try:
        left = select(AGENT, BOTTLE_PROMPTS[:2],
                      lambda s: s["h"] > 0.02 and s["w"] < 0.15 and near_table(s, 0.03)
                      and s["z98"] < b_top + 0.03
                      and math.hypot(s["x50"] - bx, s["y50"] - by) < 0.06, "left-on-table")
    except Exception as exc:
        log("post-lift check failed %s" % exc)
    report["grasp_check_%d" % attempt] = left is not None
    if left is None:
        log("no bottle left on the table: grasp assumed held")
        break
    log("bottle still on the table: regrasp")
    ls = left[1]
    nbx, nby = bottle_centre(left[0], ls)
    bx, by, b_top, grasp_z = grasp_once(nbx, nby, ls["z98"], ls["z02"])
    lift_z = grasp_z + 0.27

pour_z = lift_z
mid = ((bx + pan_x) / 2.0, (by + pan_y) / 2.0)
move_retry(P(mid[0], mid[1], pour_z), tol=0.015, steps=250, label="carry_mid")
move_retry(P(pan_x, pan_y, pour_z), tol=0.01, steps=250, label="above_pan")

# ---------------------------------------------------------------- pour twice
TILT_DEG = 55.0
TILT_FALLBACK_DEG = 45.0
upright_pose = eef_pose()
up_q = q_norm(tuple(float(c) for c in upright_pose.quaternion_wxyz))
tilt_q = q_norm(q_mul(q_axis_angle((0.0, 1.0, 0.0), -math.radians(TILT_DEG)), up_q))


def do_tilt(label):
    res = move_retry(P(pan_x, pan_y, pour_z, tilt_q), tol=0.015, steps=300, label=label)
    q_now = q_norm(tuple(float(c) for c in eef_pose().quaternion_wxyz))
    t = tilt_deg(q_now)
    log("%s achieved tilt %.1f deg" % (label, t))
    if not TERMINATED["flag"] and t < 40.0:
        # stage through an intermediate tilt and retry
        half = q_norm(q_mul(q_axis_angle((0.0, 1.0, 0.0), -math.radians(TILT_DEG / 2.0)), up_q))
        demo_q = q_norm(q_mul(q_axis_angle((0.0, 1.0, 0.0), -math.radians(TILT_FALLBACK_DEG)), up_q))
        move(P(pan_x, pan_y, pour_z, half), tol=0.02, steps=200, label=label + "_half")
        move(P(pan_x, pan_y, pour_z, demo_q), tol=0.02, steps=300, label=label + "_fallback")
        q_now = q_norm(tuple(float(c) for c in eef_pose().quaternion_wxyz))
        log("%s re-tilt %.1f deg" % (label, tilt_deg(q_now)))
    return tilt_deg(q_now)


report["stage"] = "pour1"
report["tilt1"] = do_tilt("tilt1")
hold(70, 0.0)
report["stage"] = "upright1"
move_retry(P(pan_x, pan_y, pour_z, up_q), tol=0.015, steps=300, label="upright1")
log("upright tilt %.1f" % tilt_deg(q_norm(tuple(float(c) for c in eef_pose().quaternion_wxyz))))
hold(40, 0.0)
report["stage"] = "pour2"
report["tilt2"] = do_tilt("tilt2")
hold(70, 0.0)

# ---------------------------------------------------------------- drainer
report["stage"] = "drainer"
if not TERMINATED["flag"]:
    move_retry(P(pan_x, pan_y, pour_z, up_q), tol=0.015, steps=300, label="upright2")
    hold(20, 0.0)
    if drain_xy is not None and not TERMINATED["flag"]:
        carry_z = max(pour_z, drain_top + (grasp_z - b_bot) + 0.10)
        move_retry(P(drain_xy[0], drain_xy[1], carry_z, up_q), tol=0.015, steps=300, label="above_drainer")
        release_z = drain_top + (grasp_z - b_bot) + 0.03
        move_retry(P(drain_xy[0], drain_xy[1], release_z, up_q), tol=0.015, steps=250, label="release_pose")
        if not TERMINATED["flag"]:
            open_gripper()
            hold(20, 1.0)
            move(P(drain_xy[0], drain_xy[1], carry_z, up_q), tol=0.02, steps=200, label="retreat")
            hold(10, 1.0)

report["terminated"] = TERMINATED["flag"]
report["stage"] = "done"
result = report

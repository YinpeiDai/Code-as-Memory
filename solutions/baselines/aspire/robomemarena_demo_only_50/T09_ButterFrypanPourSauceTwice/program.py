import math

# T09 ButterFrypanPourSauceTwice -- v05_guarded_stages (stage exceptions cannot abort the program)
# butter -> frypan, tilt the sauce bottle over the pan twice, then (if the episode is still
# running) drop the bottle into the bowl drainer. Every pose is derived from perception.

LOGS = []


def log(*parts):
    text = " ".join([str(p) for p in parts])
    print(text)
    if len(LOGS) < 500:
        LOGS.append(text[:400])


ST = {"steps": 0, "term": False}
STEP_BUDGET = 2450


# ---------------------------------------------------------------- small math helpers
def quant(vals, frac):
    s = sorted(vals)
    if len(s) == 0:
        return None
    return s[int((len(s) - 1) * frac)]


def median(vals):
    return quant(vals, 0.5)


def qmul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def qnorm(q):
    n = math.sqrt(sum([v * v for v in q]))
    if n < 1e-9:
        return (1.0, 0.0, 0.0, 0.0)
    return tuple([v / n for v in q])


def qaxis(axis, deg):
    half = math.radians(deg) / 2.0
    s = math.sin(half)
    return (math.cos(half), axis[0] * s, axis[1] * s, axis[2] * s)


def q2r(q):
    w, x, y, z = qnorm(q)
    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ]


def r2q(m):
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
    return qnorm((w, x, y, z))


def snap_down(q):
    """Make the approach axis (local z) exactly vertical-down, keeping the measured yaw."""
    m = q2r(q)
    if m[2][2] > -0.9:
        log("[orient] local z not pointing down (", m[2][2], ") -> using measured quaternion")
        return qnorm(q)
    xx, xy = m[0][0], m[1][0]
    n = math.sqrt(xx * xx + xy * xy)
    if n < 1e-6:
        return qnorm(q)
    x = (xx / n, xy / n, 0.0)
    z = (0.0, 0.0, -1.0)
    y = (z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0])
    mm = [[x[0], y[0], z[0]], [x[1], y[1], z[1]], [x[2], y[2], z[2]]]
    return r2q(mm)


def dist2(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


# ---------------------------------------------------------------- execution helpers
def account(res, label):
    n = 0
    try:
        n = int(res.steps_executed)
    except Exception:
        n = 0
    ST["steps"] = ST["steps"] + n
    term = False
    try:
        if res.terminated:
            term = True
    except Exception:
        pass
    try:
        if res.truncated:
            term = True
    except Exception:
        pass
    ok = False
    try:
        ok = bool(res.ok)
    except Exception:
        ok = False
    status = "?"
    try:
        status = str(res.status)
    except Exception:
        pass
    err = ""
    if not ok:
        try:
            err = str(res.error)[:240]
        except Exception:
            err = ""
    if term:
        ST["term"] = True
    log("[exec]", label, "ok=", ok, "status=", status, "steps=", n, "total=", ST["steps"],
        "term=", term, err)
    return ok, err


def note_exception(label, exc):
    text = str(exc)
    log("[exc]", label, text[:300])
    low = text.lower()
    if "episode" in low and ("terminat" in low or "done" in low or "ended" in low or "truncat" in low
                             or "finished" in low or "closed" in low):
        ST["term"] = True


def goto(pos, quat, label, tol=0.015, steps=250, tries=2):
    if ST["term"]:
        return False
    if ST["steps"] > STEP_BUDGET:
        log("[budget] skipping", label)
        return False
    try:
        cur = get_robot_state().end_effector_poses["primary"]
        cp = cur.position
        cq = tuple([float(v) for v in cur.quaternion_wxyz])
        dpos = math.sqrt(sum([(float(cp[i]) - float(pos[i])) ** 2 for i in range(3)]))
        dot = abs(sum([cq[i] * quat[i] for i in range(4)]))
        if dpos < 0.006 and dot > 0.9995:
            log("[goto] already at", label)
            return True
    except Exception as exc:
        log("[goto] state read failed", str(exc)[:120])
    pose = Pose((float(pos[0]), float(pos[1]), float(pos[2])), tuple(quat), BASE)
    strategies = [None, None, MotionStrategy(trajectory_planner="curobo")]
    max_steps = steps
    for attempt in range(tries + 1):
        if ST["term"]:
            return False
        strat = strategies[min(attempt, len(strategies) - 1)]
        if attempt == tries:
            strat = MotionStrategy(trajectory_planner="curobo")
        try:
            if strat is None:
                res = move_to_pose(pose, tolerance=tol, max_steps=max_steps)
            else:
                res = move_to_pose(pose, tolerance=tol, max_steps=max_steps, strategy=strat)
        except Exception as exc:
            note_exception(label, exc)
            continue
        ok, err = account(res, label + "#" + str(attempt))
        if ok:
            return True
        if "max_steps" in err and max_steps < 600:
            max_steps = max_steps * 2
    return False


def goto_path(start, end, quat, label, chunk=0.3, tol=0.02):
    d = math.sqrt(sum([(end[i] - start[i]) ** 2 for i in range(3)]))
    n = max(1, int(math.ceil(d / chunk)))
    ok = True
    for k in range(1, n + 1):
        f = float(k) / n
        p = [start[i] + (end[i] - start[i]) * f for i in range(3)]
        ok = goto(p, quat, label + "/" + str(k), tol=(tol if k < n else 0.012), steps=300)
    return ok


def gripper(close, label):
    if ST["term"]:
        return False
    try:
        res = close_gripper() if close else open_gripper()
    except Exception as exc:
        note_exception(label, exc)
        return False
    ok, err = account(res, label)
    return ok


def current_joints():
    st = get_robot_state()
    return [float(v) for v in st.joint_positions["primary"]]


def current_pos():
    st = get_robot_state()
    p = st.end_effector_poses["primary"].position
    return (float(p[0]), float(p[1]), float(p[2]))


def step_hold(n, grip, label):
    try:
        js = current_joints()
    except Exception as exc:
        note_exception(label + " joints", exc)
        return 0
    emb = None
    try:
        emb = get_robot_state().embodiment
    except Exception:
        emb = None
    done = 0
    for i in range(n):
        if ST["term"]:
            break
        act = None
        try:
            act = RobotAction(arms={"primary": ArmCommand("joint_position", js, gripper_position=grip,
                                                         embodiment=emb)})
        except Exception:
            act = None
        if act is None:
            try:
                act = RobotAction(arms={"primary": ArmCommand("joint_position", js, gripper_position=grip)})
            except Exception as exc:
                note_exception(label + " build", exc)
                return done
        try:
            r = step(act)
        except Exception as exc:
            note_exception(label + " step", exc)
            return done
        done += 1
        ST["steps"] = ST["steps"] + 1
        try:
            if r.terminated or r.truncated:
                ST["term"] = True
        except Exception:
            pass
    log("[hold-step]", label, done)
    return done


def hold(n, label, grip=0.0):
    """Keep the arm where it is for about n control ticks."""
    done = 0
    for it in range(10):
        if done >= n or ST["term"]:
            break
        try:
            js = current_joints()
            res = move_to_joints(js, tolerance=0.00001, max_steps=n - done)
        except Exception as exc:
            note_exception(label, exc)
            break
        ok, err = account(res, label)
        k = 0
        try:
            k = int(res.steps_executed)
        except Exception:
            k = 0
        if k <= 0:
            break
        done += k
    if done < n and not ST["term"]:
        done += step_hold(n - done, grip, label)
    return done


# ---------------------------------------------------------------- perception helpers
def pts_of(pc):
    out = []
    try:
        for p in pc.points:
            out.append((float(p[0]), float(p[1]), float(p[2])))
    except Exception as exc:
        log("[pts] error", str(exc)[:200])
    return out


def seg_list(camera, prompt):
    try:
        seg = segment_text(camera, prompt)
    except Exception as exc:
        log("[seg] exception", camera, prompt, str(exc)[:200])
        return []
    ok = True
    try:
        ok = bool(seg.ok)
    except Exception:
        ok = True
    if not ok:
        log("[seg] not ok", camera, prompt)
        return []
    items = []
    try:
        for c in seg.segmentations:
            items.append(c)
    except Exception:
        items = []
    out = []
    if len(items) > 0:
        for c in items:
            s = 0.0
            try:
                s = float(c.score)
            except Exception:
                s = 0.0
            out.append((c, s))
    else:
        try:
            masks = list(seg.masks)
            scs = []
            try:
                scs = [float(v) for v in seg.scores]
            except Exception:
                scs = [0.0 for m in masks]
            for i in range(len(masks)):
                out.append((masks[i], scs[i] if i < len(scs) else 0.0))
        except Exception as exc:
            log("[seg] no candidates readable", str(exc)[:200])
    return out


def cloud_of(mask, camera):
    try:
        pc = mask_to_point_cloud(mask, camera, target_frame=BASE)
        pts = pts_of(pc)
        if len(pts) > 0:
            return pts
    except Exception as exc:
        log("[cloud] direct failed", str(exc)[:160])
    try:
        pc = mask_to_point_cloud(mask.mask, camera, target_frame=BASE)
        return pts_of(pc)
    except Exception as exc:
        log("[cloud] .mask failed", str(exc)[:160])
    return []


def clean(pts, radius):
    if len(pts) == 0:
        return pts
    mx = median([p[0] for p in pts])
    my = median([p[1] for p in pts])
    r2 = radius * radius
    return [p for p in pts if (p[0] - mx) ** 2 + (p[1] - my) ** 2 <= r2]


def trimmed_center(pts, keep=0.6, iters=4):
    cx = median([p[0] for p in pts])
    cy = median([p[1] for p in pts])
    for it in range(iters):
        ds = [((p[0] - cx) ** 2 + (p[1] - cy) ** 2, p) for p in pts]
        thr = quant([d[0] for d in ds], keep)
        kept = [d[1] for d in ds if d[0] <= thr]
        if len(kept) < 5:
            break
        cx = sum([p[0] for p in kept]) / len(kept)
        cy = sum([p[1] for p in kept]) / len(kept)
    return cx, cy


def feats(pts, spec, table_z):
    zs = [p[2] for p in pts]
    top = quant(zs, 0.95)
    low = quant(zs, 0.08)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    ext = max(quant(xs, 0.95) - quant(xs, 0.05), quant(ys, 0.95) - quant(ys, 0.05))
    if spec["center"] == "top":
        band = [p for p in pts if p[2] >= top - spec["band"]]
        if len(band) < 3:
            band = pts
        cx = median([p[0] for p in band])
        cy = median([p[1] for p in band])
    else:
        cx, cy = trimmed_center(pts)
    h = None
    if table_z is not None:
        h = top - table_z
    return {"x": cx, "y": cy, "top": top, "low": low, "ext": ext, "h": h, "n": len(pts), "pts": pts}


def valid(f, spec, table_z):
    if f["n"] < spec["minpts"]:
        return False
    if f["ext"] < spec["ext"][0] or f["ext"] > spec["ext"][1]:
        return False
    if table_z is not None and f["h"] is not None:
        if f["h"] < spec["h"][0] or f["h"] > spec["h"][1]:
            return False
    return True


def describe(f):
    if f is None:
        return "None"
    return ("(x=" + str(round(f["x"], 3)) + " y=" + str(round(f["y"], 3)) + " top=" + str(round(f["top"], 3))
            + " h=" + str(None if f["h"] is None else round(f["h"], 3)) + " ext=" + str(round(f["ext"], 3))
            + " n=" + str(f["n"]) + ")")


def find(spec, camera, table_z, near=None, maxd=None, avoid=None, strict=True, maxc=5):
    """Return features of the best candidate for spec in camera."""
    fallback = None
    for prompt in spec["prompts"]:
        cands = seg_list(camera, prompt)
        best = None
        best_key = None
        for idx in range(min(maxc, len(cands))):
            m, s = cands[idx]
            pts = clean(cloud_of(m, camera), spec["radius"])
            if len(pts) < 5:
                continue
            f = feats(pts, spec, table_z)
            f["score"] = s
            f["prompt"] = prompt
            okv = valid(f, spec, table_z)
            log("[cand]", spec["name"], camera, prompt, idx, "score=", round(s, 3), describe(f), "valid=", okv)
            if near is not None and maxd is not None and dist2((f["x"], f["y"]), near) > maxd:
                continue
            if avoid is not None:
                bad = False
                for a in avoid:
                    if dist2((f["x"], f["y"]), a) < 0.035:
                        bad = True
                if bad:
                    continue
            if fallback is None:
                fallback = f
            if not okv:
                continue
            if near is not None:
                key = -dist2((f["x"], f["y"]), near) + 0.02 * s
            else:
                key = s
            if best is None or key > best_key:
                best = f
                best_key = key
        if best is not None:
            log("[find]", spec["name"], camera, "->", prompt, describe(best))
            return best
    if not strict and fallback is not None:
        log("[find] relaxed fallback", spec["name"], camera, describe(fallback))
        return fallback
    # last resort: localize_object top-1
    if not strict:
        for prompt in spec["prompts"][:2]:
            try:
                loc = localize_object(prompt, camera_name=camera, target_frame=BASE)
                if loc.ok:
                    pts = clean(pts_of(loc.point_cloud), spec["radius"])
                    if len(pts) >= 5:
                        f = feats(pts, spec, table_z)
                        f["score"] = 0.0
                        f["prompt"] = prompt
                        log("[find] localize_object fallback", spec["name"], describe(f))
                        return f
            except Exception as exc:
                log("[find] localize exception", str(exc)[:200])
    log("[find] FAILED", spec["name"], camera)
    return None


BUTTER = {"name": "butter", "prompts": ["butter", "butter box", "small orange box", "stick of butter"],
          "radius": 0.06, "band": 0.006, "center": "top", "h": (0.004, 0.035), "ext": (0.008, 0.12),
          "minpts": 6}
SAUCE = {"name": "sauce", "prompts": ["tomato sauce bottle", "tomato sauce", "sauce bottle", "can", "bottle"],
         "radius": 0.08, "band": 0.010, "center": "top", "h": (0.04, 0.15), "ext": (0.015, 0.16),
         "minpts": 8}
PAN = {"name": "pan", "prompts": ["frying pan", "frypan", "pan", "skillet"],
       "radius": 0.25, "band": 0.012, "center": "trim", "h": (0.012, 0.09), "ext": (0.09, 0.45),
       "minpts": 20}
DRAINER = {"name": "drainer", "prompts": ["bowl drainer", "dish drainer", "dish rack", "metal basket",
                                          "drying rack", "metal box"],
           "radius": 0.30, "band": 0.02, "center": "trim", "h": (0.07, 0.35), "ext": (0.07, 0.50),
           "minpts": 20}


def table_height():
    for prompt in ("table", "wooden table", "dining table"):
        cands = seg_list("agentview", prompt)
        best = None
        for idx in range(min(3, len(cands))):
            pts = cloud_of(cands[idx][0], "agentview")
            if best is None or len(pts) > len(best):
                best = pts
        if best is not None and len(best) > 200:
            z = median([p[2] for p in best])
            log("[table] prompt", prompt, "z=", round(z, 4), "n=", len(best))
            return z
    return None


def on_table_still(spec, est, table_z):
    """True if the object is still detected resting on the table near its old position."""
    try:
        for prompt in spec["prompts"][:2]:
            cands = seg_list("agentview", prompt)
            for idx in range(min(4, len(cands))):
                pts = clean(cloud_of(cands[idx][0], "agentview"), spec["radius"])
                if len(pts) < 5:
                    continue
                f = feats(pts, spec, table_z)
                if dist2((f["x"], f["y"]), (est["x"], est["y"])) < 0.05 and f["top"] < est["top"] + 0.03 \
                        and f["low"] < table_z + 0.03 and valid(f, spec, table_z):
                    log("[verify]", spec["name"], "still on table:", describe(f))
                    return True
    except Exception as exc:
        log("[verify] exception", str(exc)[:200])
    return False


def drainer_slot(d):
    """Most open xy inside the drainer footprint (far from its high walls / divider)."""
    pts = d["pts"]
    hi = [p for p in pts if p[2] >= d["top"] - 0.025]
    if len(hi) < 10:
        return d["x"], d["y"]
    stride = max(1, int(len(hi) / 300))
    hi = [hi[i] for i in range(0, len(hi), stride)]
    x0 = quant([p[0] for p in hi], 0.03)
    x1 = quant([p[0] for p in hi], 0.97)
    y0 = quant([p[1] for p in hi], 0.03)
    y1 = quant([p[1] for p in hi], 0.97)
    best = None
    bestc = -1.0
    nx = 20
    for i in range(nx + 1):
        for j in range(nx + 1):
            gx = x0 + 0.015 + (x1 - x0 - 0.03) * i / nx
            gy = y0 + 0.015 + (y1 - y0 - 0.03) * j / nx
            c = min([(p[0] - gx) ** 2 + (p[1] - gy) ** 2 for p in hi])
            if c > bestc:
                bestc = c
                best = (gx, gy)
    clear = math.sqrt(max(bestc, 0.0))
    log("[drainer] bbox", round(x0, 3), round(x1, 3), round(y0, 3), round(y1, 3), "slot", best, "clear", round(clear, 3))
    if best is None or clear < 0.02:
        return d["x"], d["y"]
    return best


# ---------------------------------------------------------------- pick routine
def pick(spec, est, table_z, wrist_cams, grasp_drop, min_clear, lift_h, retry_budget):
    """Top-down grasp with wrist refinement and post-lift verification. Returns (ok, est)."""
    for attempt in range(3):
        if ST["term"] or (attempt > 0 and ST["steps"] > retry_budget):
            return False, est
        gripper(False, spec["name"] + " open")
        hover = (est["x"], est["y"], table_z + 0.25)
        goto(hover, QD, spec["name"] + " hover")
        for cam in wrist_cams:
            r = find(spec, cam, table_z, near=(est["x"], est["y"]), maxd=0.06)
            if r is not None:
                est = r
                break
        pre_z = est["top"] + 0.06
        goto((est["x"], est["y"], pre_z), QD, spec["name"] + " pregrasp")
        for cam in wrist_cams:
            r = find(spec, cam, table_z, near=(est["x"], est["y"]), maxd=0.03)
            if r is not None:
                moved = dist2((r["x"], r["y"]), (est["x"], est["y"]))
                est = r
                if moved > 0.006:
                    goto((est["x"], est["y"], pre_z), QD, spec["name"] + " pregrasp-refined")
                break
        gz = max(est["top"] - grasp_drop, table_z + min_clear)
        log("[pick]", spec["name"], "attempt", attempt, "grasp at", round(est["x"], 4), round(est["y"], 4), round(gz, 4))
        goto((est["x"], est["y"], gz), QD, spec["name"] + " descend", tol=0.01, steps=150, tries=1)
        gripper(True, spec["name"] + " close")
        goto((est["x"], est["y"], table_z + lift_h), QD, spec["name"] + " lift")
        if ST["term"]:
            return True, est
        if not on_table_still(spec, est, table_z):
            return True, est
        log("[pick]", spec["name"], "grasp failed, retrying")
        gripper(False, spec["name"] + " reopen")
        again = find(spec, "agentview", table_z, near=(est["x"], est["y"]), maxd=0.10)
        if again is not None:
            est = again
    return False, est


# ================================================================ main
report = {}
BASE = "robot_base"
try:
    state0 = get_robot_state()
    BASE = state0.base_frame
except Exception as exc:
    log("[init] robot state error", exc)
    state0 = None

try:
    report["language"] = str(get_task_context().language)
except Exception as exc:
    report["language"] = "unknown"
log("[task]", report["language"])
try:
    log("[meta] controller", str(cam_robomemarena.get_controller_metadata())[:600])
except Exception as exc:
    log("[meta] controller error", str(exc)[:200])

ee0 = state0.end_effector_poses["primary"]
Q0 = tuple([float(v) for v in ee0.quaternion_wxyz])
QD = snap_down(Q0)
HOME = (float(ee0.position[0]), float(ee0.position[1]), float(ee0.position[2]))
log("[init] base", BASE, "home", HOME, "q0", Q0, "qdown", QD)

WRIST = []
try:
    obs = get_observation()
    for k in obs.cameras:
        name = str(k)
        if "wrist" in name or "hand" in name:
            WRIST.append(name)
except Exception as exc:
    log("[init] camera listing failed", str(exc)[:200])
if "wrist" not in WRIST:
    WRIST.append("wrist")
log("[init] wrist cams", WRIST)

# ---- perception at home
TABLE = table_height()
pan = find(PAN, "agentview", TABLE, strict=(TABLE is not None))
if pan is None and TABLE is not None:
    pan = find(PAN, "agentview", None, strict=False)
if TABLE is None and pan is not None:
    TABLE = quant([p[2] for p in pan["pts"]], 0.05)
    log("[table] from pan floor", TABLE)
elif TABLE is not None and pan is not None:
    pan_floor = quant([p[2] for p in pan["pts"]], 0.05)
    if abs(pan_floor - TABLE) > 0.03:
        log("[table] segmented table disagrees with pan floor", TABLE, pan_floor, "-> pan floor")
        TABLE = pan_floor
        pan = find(PAN, "agentview", TABLE, strict=False)

butter = find(BUTTER, "agentview", TABLE, strict=False)
if butter is None:
    for cam in WRIST:
        butter = find(BUTTER, cam, TABLE, strict=False)
        if butter is not None:
            break
avoid = []
if butter is not None:
    avoid.append((butter["x"], butter["y"]))
sauce = find(SAUCE, "agentview", TABLE, avoid=avoid, strict=False)
drainer = find(DRAINER, "agentview", TABLE, strict=False)

if TABLE is None:
    lows = [f["low"] for f in (butter, sauce) if f is not None]
    if len(lows) > 0:
        TABLE = min(lows)
        log("[table] fallback from object clouds", TABLE)
    else:
        log("[table] no table height perceivable -> manipulation skipped")
        pan = None
        TABLE = 0.0

report["table_z"] = TABLE
report["butter"] = describe(butter)
report["sauce"] = describe(sauce)
report["pan"] = describe(pan)
report["drainer"] = describe(drainer)
log("[scene]", report)

TRANSIT = TABLE + 0.25
POUR_Z = TABLE + 0.30
TILT_DEG = 55.0

def run_stages(butter, sauce, pan, drainer):
    # ---- stage 1: butter into the pan
    butter_ok = False
    if butter is not None and pan is not None:
        butter_ok, butter = pick(BUTTER, butter, TABLE, WRIST, 0.009, 0.004, 0.25, 800)
        report["butter_grasp"] = butter_ok
        start = current_pos()
        goto((start[0], start[1], TRANSIT), QD, "butter raise")
        goto_path((start[0], start[1], TRANSIT), (pan["x"], pan["y"], TRANSIT), QD, "butter transit")
        release_z = max(pan["top"] + 0.07, TABLE + 0.09)
        goto((pan["x"], pan["y"], release_z), QD, "butter lower", tol=0.012, steps=200)
        gripper(False, "butter release")
        hold(8, "butter settle", grip=1.0)
        goto((pan["x"], pan["y"], TRANSIT), QD, "butter retreat")
    else:
        log("[stage1] skipped: butter or pan missing")

    # ---- stage 2: sauce bottle, pour twice
    pours_done = 0
    if sauce is not None and pan is not None and not ST["term"]:
        # re-observe the bottle (it may have been bumped) from the current, out-of-the-way pose
        again = find(SAUCE, "agentview", TABLE, near=(sauce["x"], sauce["y"]), maxd=0.08)
        if again is not None:
            sauce = again
        start = current_pos()
        goto_path(start, (sauce["x"], sauce["y"], TRANSIT), QD, "to sauce")
        sauce_ok, sauce = pick(SAUCE, sauce, TABLE, WRIST, 0.035, 0.02, 0.30, 1400)
        report["sauce_grasp"] = sauce_ok
        grasp_z = max(sauce["top"] - 0.035, TABLE + 0.02)
        lever = max(0.0, sauce["top"] - grasp_z)
        start = current_pos()
        goto((start[0], start[1], POUR_Z), QD, "sauce raise")
        # target: the butter's landing spot = pan centre
        tx, ty = pan["x"], pan["y"]
        pour_pos = (tx + lever * math.sin(math.radians(TILT_DEG)), ty, POUR_Z)
        goto_path((start[0], start[1], POUR_Z), pour_pos, QD, "sauce transit")
        QT = qnorm(qmul(qaxis((0.0, 1.0, 0.0), -TILT_DEG), QD))
        QT2 = qnorm(qmul(qaxis((0.0, 1.0, 0.0), -46.0), QD))
        for k in (1, 2):
            if ST["term"]:
                break
            tilted = goto(pour_pos, QT, "pour" + str(k) + " tilt", tol=0.02)
            if not tilted and not ST["term"]:
                tilted = goto(pour_pos, QT2, "pour" + str(k) + " tilt46", tol=0.02)
            hold(45 if k == 1 else 70, "pour" + str(k) + " hold")
            pours_done = k
            if ST["term"]:
                break
            goto(pour_pos, QD, "pour" + str(k) + " upright", tol=0.02)
            hold(20, "pour" + str(k) + " upright hold")
        report["pours"] = pours_done

        # ---- stage 3: bottle into the bowl drainer (only if the episode is still running)
        if not ST["term"] and drainer is not None:
            sx, sy = drainer_slot(drainer)
            dz = max(drainer["top"] + 0.15, POUR_Z)
            start = current_pos()
            goto((start[0], start[1], dz), QD, "drainer raise")
            goto_path((start[0], start[1], dz), (sx, sy, dz), QD, "drainer transit")
            goto((sx, sy, drainer["top"] + 0.085), QD, "drainer lower", tol=0.012)
            gripper(False, "drainer release")
            hold(10, "drainer settle", grip=1.0)
            goto((sx, sy, dz), QD, "drainer retreat")
            report["drainer_placed"] = True
    else:
        log("[stage2] skipped: sauce or pan missing or terminated")


try:
    run_stages(butter, sauce, pan, drainer)
except Exception as exc:
    log("[main] stage exception", str(exc)[:300])
    report["stage_exception"] = str(exc)[:300]

report["steps"] = ST["steps"]
report["terminated"] = ST["term"]
report["log_tail"] = LOGS[-60:]
result = report

# v10: v08 + close-up confirmation of the chocolate: if the nominated item's two-prompt close-up
# score is weak, also look at the runner-up candidates and take the best-scoring one.
import math

LOG = []
report = {"log": LOG}


def fmt(v):
    if v is None or str(v) == v:
        return v
    try:
        return round(float(v), 4)
    except Exception:
        pass
    try:
        return [fmt(x) for x in v]
    except Exception:
        return str(v)


def log(*args):
    line = " ".join(str(a) for a in args)
    LOG.append(line)
    try:
        print(line)
    except Exception:
        pass


def vec(v):
    return tuple(float(x) for x in v)


def quantile(values, fraction):
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return None
    return ordered[int((len(ordered) - 1) * fraction)]


def q_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def q_axis(axis, ang):
    s = math.sin(ang / 2.0)
    return (math.cos(ang / 2.0), axis[0] * s, axis[1] * s, axis[2] * s)


Q_DOWN = (0.0, 1.0, 0.0, 0.0)
Q_HANDLE = q_axis((1.0, 0.0, 0.0), -math.pi / 2.0)


def q_topdown(yaw):
    return q_mul(q_axis((0.0, 0.0, 1.0), yaw), Q_DOWN)


base_frame = get_robot_state().base_frame
AGENT = "agentview"
WRIST = "wrist"


def candidates(camera, prompt, max_n=8):
    out = []
    try:
        seg = segment_text(camera, prompt)
    except Exception as exc:
        log("segment_text exc", camera, prompt, exc)
        return out
    if not seg.ok:
        log("segment_text not ok", camera, prompt)
        return out
    for cand in list(seg.segmentations)[:max_n]:
        try:
            score = float(cand.score)
        except Exception:
            score = -1.0
        try:
            box = vec(cand.box_xyxy)
        except Exception:
            box = None
        pts = []
        try:
            pc = mask_to_point_cloud(cand, camera, target_frame=base_frame)
            pts = [vec(p) for p in pc.points]
        except Exception as exc:
            log("mask_to_point_cloud exc", exc)
        info = {"score": score, "box": box, "pts": pts, "n": len(pts)}
        if pts:
            info["med"] = tuple(quantile([p[i] for p in pts], 0.5) for i in range(3))
            info["lo"] = tuple(quantile([p[i] for p in pts], 0.05) for i in range(3))
            info["hi"] = tuple(quantile([p[i] for p in pts], 0.95) for i in range(3))
        out.append(info)
    log("SEG", camera, prompt, [
        (fmt(c["score"]), fmt(c["box"]) if c["box"] else None, c["n"],
         fmt(c.get("med", ())), fmt(c.get("lo", ())), fmt(c.get("hi", ()))) for c in out])
    return out



STATE = {"grip": 1.0}
GRIP_EMPTY = 0.12   # normalised gripper width below which the jaw closed on nothing
EXTRA_ATTEMPTS = 0
FIRST_DZ = 0.0
CONFIRM_V = 1.2  # two-prompt close-up score above which the nominated chocolate is accepted


def q_angle(a, b):
    d = abs(sum(x * y for x, y in zip(a, b)))
    if d > 1.0:
        d = 1.0
    return 2.0 * math.acos(d)


def make_cmd(q, grip):
    try:
        emb = get_robot_state().embodiment
        return RobotAction(arms={"primary": ArmCommand("joint_position", q, gripper_position=grip, embodiment=emb)})
    except Exception:
        return RobotAction(arms={"primary": ArmCommand("joint_position", q, gripper_position=grip)})


def nlerp(a, b, t):
    d = sum(x * y for x, y in zip(a, b))
    if d < 0:
        b = tuple(-x for x in b)
    q = tuple((1 - t) * x + t * y for x, y in zip(a, b))
    n = math.sqrt(sum(x * x for x in q))
    return tuple(x / n for x in q)


def ee_pose():
    ee = get_robot_state().end_effector_poses["primary"]
    return vec(ee.position), vec(ee.quaternion_wxyz)


def j4():
    try:
        return float(get_robot_state().joint_positions["primary"][3])
    except Exception:
        return 0.0


def servo(pos, quat, tol=0.004, ang_tol=0.05, max_ticks=100, label="", seg_len=0.025, seg_ang=0.12):
    pos = vec(pos)
    quat = tuple(quat)
    p0, q0 = ee_pose()
    dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(p0, pos)))
    dang = q_angle(q0, quat)
    nseg = max(1, int(math.ceil(max(dist / seg_len, dang / seg_ang))))
    grip = STATE["grip"]
    ticks = 0
    err = 1.0
    ang = 1.0
    min_j4 = 0.0
    for i in range(1, nseg + 1):
        t = float(i) / nseg
        wp = tuple(a + (b - a) * t for a, b in zip(p0, pos))
        wq = nlerp(q0, quat, t)
        q = ik_any(Pose(wp, wq, base_frame))
        if q is None:
            log("SERVO", label, "IK failed at wp", i, "/", nseg, fmt(wp))
            STATE["ik_fail"] = True
            return False
        action = make_cmd(q, grip)
        last = i == nseg
        hist = []
        limit = max_ticks if last else 6
        for k in range(limit):
            try:
                r = step(action)
            except Exception as exc:
                log("SERVO", label, "step exc", exc)
                return False
            ticks += 1
            try:
                if r.terminated or r.truncated:
                    log("SERVO", label, "episode ended")
                    STATE["ended"] = True
                    return False
            except Exception:
                pass
            p, qq = ee_pose()
            e = math.sqrt(sum((a - b) ** 2 for a, b in zip(p, wp)))
            if not last:
                if e < 0.012:
                    break
                continue
            err = e
            ang = q_angle(qq, quat)
            hist.append(err)
            if err < tol and ang < ang_tol:
                break
            if len(hist) > 10 and hist[-10] - err < 0.0007 and ang < 3 * ang_tol:
                break
    jj = j4()
    log("SERVO", label, "ticks", ticks, "segs", nseg, "err", fmt(err), "ang", fmt(ang), "j4", fmt(jj), "target", fmt(pos))
    return err < 0.03


def move(pos, quat, free=False, tol=0.004, max_ticks=100, label="", recover=False):
    STATE["ik_fail"] = False
    ok = servo(pos, quat, tol=tol, max_ticks=max_ticks, label=label)
    if not ok and recover and not STATE.get("ended"):
        try:
            for attempt in range(1):
                h = go_home()
                log("RECOVER go_home", h.ok, h.steps_executed)
                if h.ok:
                    break
        except Exception as exc:
            log("go_home exc", exc)
        ok = servo(pos, quat, tol=tol, max_ticks=max_ticks, label=label + "_retry")
    if not ok and STATE.get("ik_fail") and not STATE.get("ended"):
        res = move_to_pose(Pose(vec(pos), tuple(quat), base_frame), tolerance=0.02, max_steps=60)
        log("MOVE fallback", label, res.ok, res.status, res.steps_executed, "ee", fmt(ee_pos()))
        return bool(res.ok)
    return ok


def do_open():
    r = open_gripper()
    STATE["grip"] = 1.0
    return r


def do_close():
    r = close_gripper()
    STATE["grip"] = 0.0
    return r


SEEDS0 = [float(v) for v in get_robot_state().joint_positions['primary']]
SEEDS = [SEEDS0]


def ik_any(target):
    cur = [float(v) for v in get_robot_state().joint_positions["primary"]]
    seeds = [cur, None] + list(reversed(SEEDS[-6:]))
    for seed in seeds:
        try:
            if seed is None:
                ik = solve_ik(target)
            else:
                ik = solve_ik(target, seed_joints=seed)
        except Exception as exc:
            log("IK exc", exc)
            continue
        if ik.ok:
            q = [float(v) for v in ik.joint_positions]
            SEEDS.append(q)
            return q
    return None


def reachable(pos, quat):
    try:
        return ik_any(Pose(vec(pos), tuple(quat), base_frame)) is not None
    except Exception:
        return False


def highest_reachable(x, y, quat, zs):
    for z in zs:
        if reachable((x, y, z), quat):
            return z
    return None


def ee_pos():
    return vec(get_robot_state().end_effector_poses["primary"].position)


def gripper_pos():
    try:
        return float(get_robot_state().gripper_positions["primary"])
    except Exception:
        return -1.0


def project_wrist(pt):
    try:
        obs = get_observation(camera_names=[WRIST])
        cam = obs.cameras[WRIST]
        cp = vec(cam.camera_pose.position)
        w, x, y, z = vec(cam.camera_pose.quaternion_wxyz)
        K = [[float(v) for v in row] for row in cam.intrinsics]
    except Exception as exc:
        log("project exc", exc)
        return None
    R = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    d = [pt[i] - cp[i] for i in range(3)]
    pc = [sum(R[r][c] * d[r] for r in range(3)) for c in range(3)]
    if pc[2] <= 0.01:
        return None
    u = K[0][0] * pc[0] / pc[2] + K[0][2]
    v = K[1][1] * pc[1] / pc[2] + K[1][2]
    return (u, v)



def dedupe_by_z(cs, sep=0.03):
    cs = sorted(cs, key=lambda c: c["med"][2])
    uniq = []
    for c in cs:
        if not uniq or abs(c["med"][2] - uniq[-1]["med"][2]) > sep:
            uniq.append(c)
        elif c["score"] > uniq[-1]["score"]:
            uniq[-1] = c
    return uniq


def top_xy_yaw(pts):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    zs = [p[2] for p in pts]
    top = quantile(zs, 0.9)
    # keep points near the top surface for the footprint
    sel = [p for p in pts if p[2] > top - 0.02]
    if len(sel) < 10:
        sel = pts
    xs = [p[0] for p in sel]
    ys = [p[1] for p in sel]
    gx = 0.5 * (quantile(xs, 0.05) + quantile(xs, 0.95))
    gy = 0.5 * (quantile(ys, 0.05) + quantile(ys, 0.95))
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    sxx = sum((x - mx) ** 2 for x in xs) / len(xs)
    syy = sum((y - my) ** 2 for y in ys) / len(ys)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / len(xs)
    theta = 0.5 * math.atan2(2 * sxy, sxx - syy)
    while theta > math.pi / 2:
        theta -= math.pi
    while theta <= -math.pi / 2:
        theta += math.pi
    if abs(sxx - syy) < 0.15 * (sxx + syy) and abs(sxy) < 0.1 * (sxx + syy):
        theta = 0.0
    # extent along the finger closing direction (perpendicular to theta)
    cy_ax = (-math.sin(theta), math.cos(theta))
    proj = [(p[0] - mx) * cy_ax[0] + (p[1] - my) * cy_ax[1] for p in sel]
    width = quantile(proj, 0.95) - quantile(proj, 0.05)
    return gx, gy, top, theta, width



def main():
    ctx = get_task_context()
    log("TASK", ctx.language)
    log("EE0", fmt(ee_pos()))

    # ---------- agentview: cabinet, handles, table ----------
    cab = [c for c in candidates(AGENT, "dark wooden cabinet with drawers") if c["n"] >= 50]
    if not cab:
        cab = [c for c in candidates(AGENT, "cabinet") if c["n"] >= 50]
    if not cab:
        raise ValueError("cabinet not found")
    cab = max(cab, key=lambda c: c["score"])
    cab_pts = cab["pts"]
    cab_front_y = quantile([p[1] for p in cab_pts], 0.03)
    cab_x = quantile([p[0] for p in cab_pts if p[1] < cab_front_y + 0.04], 0.5)
    cab_zlo = quantile([p[2] for p in cab_pts], 0.03)
    cab_zhi = quantile([p[2] for p in cab_pts], 0.97)
    log("CAB", fmt((cab_x, cab_front_y, cab_zlo, cab_zhi)))

    hs = [h for h in candidates(AGENT, "drawer handle") if h["n"] >= 8 and h["score"] >= 0.3]
    hs = [h for h in hs if abs(h["med"][1] - cab_front_y) < 0.08 and abs(h["med"][0] - cab_x) < 0.2]
    uniq = dedupe_by_z(hs)
    log("HANDLES_AV", [fmt(h["med"]) for h in uniq])
    if len(uniq) == 3:
        handle = uniq[1]
    elif len(uniq) > 3:
        handle = uniq[(len(uniq) - 1) // 2]
    elif uniq:
        mid = 0.5 * (cab_zlo + cab_zhi)
        handle = min(uniq, key=lambda h: abs(h["med"][2] - mid))
    else:
        raise ValueError("no handles")
    hpts = handle["pts"]
    hx = 0.5 * (quantile([p[0] for p in hpts], 0.05) + quantile([p[0] for p in hpts], 0.95))
    hy_front = quantile([p[1] for p in hpts], 0.05)
    hz = handle["med"][2]
    log("HANDLE", fmt((hx, hy_front, hz)))
    report["handle"] = fmt((hx, hy_front, hz))

    table_z = cab_zlo
    tb = [c for c in candidates(AGENT, "table") if c["n"] >= 100]
    if tb:
        t = max(tb, key=lambda c: c["score"])
        table_z = quantile([p[2] for p in t["pts"]], 0.5)
    log("TABLE_Z", fmt(table_z))

    items = []
    for c in candidates(AGENT, "small box"):
        if c["n"] >= 5 and c["med"][1] < cab_front_y - 0.12 and c["med"][2] < table_z + 0.2:
            items.append(c["med"])
    if items:
        ox = quantile([p[0] for p in items], 0.5)
        oy = quantile([p[1] for p in items], 0.5)
    else:
        ox, oy = hx - 0.2, cab_front_y - 0.6
    log("ITEMS", len(items), fmt((ox, oy)))

    # ---------- open the middle drawer ----------
    do_open()
    grasp_y = hy_front + 0.015
    move((hx, grasp_y - 0.15, hz), Q_HANDLE, max_ticks=150, label="handle_stage")
    move((hx, grasp_y - 0.06, hz), Q_HANDLE, label="handle_pre")
    move((hx, grasp_y, hz), Q_HANDLE, tol=0.003, label="handle_grasp")
    g = do_close()
    log("CLOSE handle", g.ok, g.status, "grip", fmt(gripper_pos()), "ee", fmt(ee_pos()))
    if gripper_pos() < GRIP_EMPTY:
        log("HANDLE MISSED; retry")
        do_open()
        move((hx, grasp_y - 0.06, hz), Q_HANDLE, label="handle_back")
        grasp_y = grasp_y + 0.01
        move((hx, grasp_y, hz), Q_HANDLE, tol=0.003, label="handle_grasp_retry")
        g = do_close()
        log("CLOSE handle retry", g.ok, g.status, "grip", fmt(gripper_pos()))
    PULL = 0.24
    n = 4
    for k in range(1, n + 1):
        move((hx, grasp_y - PULL * k / n, hz), Q_HANDLE, tol=0.004, max_ticks=60, label="pull%d" % k)
    ee_after = ee_pos()
    log("PULLED", fmt(ee_after), "grip", fmt(gripper_pos()))
    opened_y = ee_after[1]
    report["pulled"] = fmt(grasp_y - opened_y)
    do_open()
    move((ee_after[0], opened_y - 0.08, hz), Q_HANDLE, label="handle_retreat")
    move((ee_after[0], opened_y - 0.08, hz + 0.12), Q_HANDLE, label="handle_up")

    place = (hx, opened_y + 0.14)
    transit_z = None
    for dz in (0.22, 0.18, 0.15, 0.12):
        if reachable((place[0], place[1], hz + dz), Q_DOWN):
            transit_z = hz + dz
            break
    if transit_z is None:
        transit_z = hz + 0.12
    log("TRANSIT_Z", fmt(transit_z))

    # ---------- candidate items from agentview ----------
    cands_xy = []
    for prompt in ("small box", "box"):
        for c in candidates(AGENT, prompt):
            if c["n"] < 5 or c["med"][2] > table_z + 0.2 or c["med"][1] > cab_front_y - 0.12:
                continue
            if c["score"] < 0.1:
                continue
            xy = (c["med"][0], c["med"][1])
            if all(math.hypot(xy[0] - o[0], xy[1] - o[1]) > 0.04 for o in cands_xy):
                cands_xy.append(xy)
    log("CANDS", fmt(cands_xy))
    look_h = 0.25

    def clamp_reach(x, y, rmax=0.70):
        r = math.hypot(x, y)
        if r > rmax:
            return x * rmax / r, y * rmax / r
        return x, y

    # ---------- single wrist overview covering all candidates ----------
    if not cands_xy:
        raise ValueError("no candidate items")
    xs = [c[0] for c in cands_xy]
    ys = [c[1] for c in cands_xy]
    ovx = max(min(xs) + 0.10, max(xs) - 0.41)
    ovy = 0.5 * (min(ys) + max(ys))
    over_z = table_z + 0.50
    if not reachable((ovx, ovy, over_z), q_topdown(0.0)):
        over_z = table_z + 0.45
    V_LO, V_HI, U_LO, U_HI = 12.0, 165.0, 8.0, 247.0
    for attempt in range(2):
        move((ovx, ovy, over_z), q_topdown(0.0), max_ticks=150, label="overview%d" % attempt, recover=True)
        uv = [project_wrist((c[0], c[1], table_z + 0.02)) for c in cands_xy]
        log("PROJ", fmt(uv))
        uv_ok = [p for p in uv if p is not None]
        if len(uv_ok) < len(uv) or not uv_ok:
            break
        vs = [p[1] for p in uv_ok]
        us = [p[0] for p in uv_ok]
        if min(vs) >= V_LO and max(vs) <= V_HI and min(us) >= U_LO and max(us) <= U_HI:
            break
        # metres per pixel from the projected candidates themselves
        i_lo = xs.index(min(xs))
        i_hi = xs.index(max(xs))
        span_px = uv[i_lo][1] - uv[i_hi][1]
        mpp = (max(xs) - min(xs)) / span_px if span_px > 20 else 1.0 / 300.0
        dv = 0.5 * (min(vs) + max(vs)) - 0.5 * (V_LO + V_HI)
        ovx -= dv * mpp
        du = 0.5 * (min(us) + max(us)) - 0.5 * (U_LO + U_HI)
        j_lo = ys.index(min(ys))
        j_hi = ys.index(max(ys))
        span_u = uv[j_hi][0] - uv[j_lo][0]
        mppu = (max(ys) - min(ys)) / span_u if abs(span_u) > 20 else 1.0 / 300.0
        ovy += du * mppu
        log("OVERVIEW shift", fmt((ovx, ovy)), "dv", fmt(dv), "du", fmt(du))

    def table_items(prompt):
        return [c for c in candidates(WRIST, prompt) if c["n"] >= 20 and c["med"][2] < table_z + 0.2
                and c["med"][1] < cab_front_y - 0.12]

    cookie_prompts = ("box of cookies", "yellow cookies box")
    choc_prompts = ("chocolate pudding box", "brown chocolate pudding box")
    items = []  # each: {"med": xyz, "pts": [...], "sc": {prompt: normalised score}}
    for prompt in cookie_prompts + choc_prompts:
        cs = [c for c in table_items(prompt) if c["n"] >= 15]
        if not cs:
            continue
        mx = max(c["score"] for c in cs)
        if mx <= 0:
            continue
        for c in cs:
            hit = None
            for it in items:
                if math.hypot(it["med"][0] - c["med"][0], it["med"][1] - c["med"][1]) < 0.035:
                    hit = it
                    break
            if hit is None:
                hit = {"med": c["med"], "pts": c["pts"], "sc": {}, "raw": {}}
                items.append(hit)
            v = c["score"] / mx
            if v > hit["sc"].get(prompt, 0.0):
                hit["sc"][prompt] = v
                hit["raw"][prompt] = c["score"]
    for it in items:
        log("ITEM", fmt(it["med"]), {k: fmt(v) for k, v in it["raw"].items()})
    best_pair = None
    pairs = []
    for ia in range(len(items)):
        for ib in range(len(items)):
            if ia == ib:
                continue
            a_ = items[ia]
            b_ = items[ib]
            t = sum(a_["sc"].get(p, 0.0) for p in cookie_prompts) + sum(b_["sc"].get(p, 0.0) for p in choc_prompts)
            pairs.append((t, ia, ib))
    pairs = sorted(pairs, key=lambda e: -e[0])
    if not pairs:
        raise ValueError("overview identification failed")
    log("PAIRS", [(fmt(t), fmt(items[ia]["med"][:2]), fmt(items[ib]["med"][:2])) for t, ia, ib in pairs[:3]])
    report["pair_margin"] = fmt(pairs[0][0] - pairs[1][0]) if len(pairs) > 1 else None
    cookie_o = items[pairs[0][1]]
    choc_o = items[pairs[0][2]]
    cookie_o["score"] = pairs[0][0]
    choc_o["score"] = pairs[0][0]
    log("SELECT cookies", fmt(cookie_o["med"]), fmt(cookie_o["score"]), "choc", fmt(choc_o["med"]), fmt(choc_o["score"]))
    report["cookies_at"] = fmt(cookie_o["med"])
    report["choc_at"] = fmt(choc_o["med"])
    ck_best = {"xy": (cookie_o["med"][0], cookie_o["med"][1]), "cck": cookie_o, "cch": cookie_o}
    ch_best = {"xy": (choc_o["med"][0], choc_o["med"][1]), "cck": choc_o, "cch": choc_o}
    ch_alts = []
    for t, ia, ib in pairs:
        if items[ia] is cookie_o and items[ib] is not choc_o:
            it = items[ib]
            ch_alts.append({"xy": (it["med"][0], it["med"][1]), "cck": it, "cch": it})
    ch_alts = ch_alts[:2]

    def refine(prompts, near, radius=0.05):
        best_c = None
        for prompt in prompts:
            cs = [c for c in candidates(WRIST, prompt) if c["n"] >= 20 and c["med"][2] < table_z + 0.2]
            cs = [c for c in cs if math.hypot(c["med"][0] - near[0], c["med"][1] - near[1]) < radius]
            for c in cs:
                if best_c is None or c["score"] > best_c["score"]:
                    best_c = c
            if best_c is not None and best_c["score"] > 0.3:
                break
        return best_c

    def verify(name, prompts, near, allow_switch=True):
        items_v = []
        for prompt in prompts:
            for c in candidates(WRIST, prompt):
                if c["n"] < 20 or c["med"][2] > table_z + 0.2 or c["med"][1] > cab_front_y - 0.12:
                    continue
                hit = None
                for it in items_v:
                    if math.hypot(it["med"][0] - c["med"][0], it["med"][1] - c["med"][1]) < 0.035:
                        hit = it
                        break
                if hit is None:
                    hit = {"med": c["med"], "pts": c["pts"], "sc": {}, "best": 0.0}
                    items_v.append(hit)
                if c["score"] > hit["sc"].get(prompt, 0.0):
                    hit["sc"][prompt] = c["score"]
                if c["score"] > hit["best"]:
                    hit["best"] = c["score"]
                    hit["pts"] = c["pts"]
                    hit["med"] = c["med"]
        if not items_v:
            return None
        for it in items_v:
            it["v"] = sum(it["sc"].values())
        log("VERIFY", name, [(fmt(it["med"][:2]), fmt(it["v"])) for it in items_v])
        nearest = min(items_v, key=lambda it: math.hypot(it["med"][0] - near[0], it["med"][1] - near[1]))
        if math.hypot(nearest["med"][0] - near[0], nearest["med"][1] - near[1]) > 0.05:
            nearest = None
        top_it = max(items_v, key=lambda it: it["v"])
        if nearest is None:
            return None
        return nearest

    def pick_place(name, entry, prompts, release_dz, alts=()):
        if entry is None:
            raise ValueError(name + " not identified")
        # ---- choose the target among the nominated item and (if weak) its alternates ----
        options = [entry] + list(alts)
        best = None
        visited = -1
        for k in range(len(options)):
            e = options[k]
            ex, ey = e["xy"]
            lx, ly = clamp_reach(ex, ey)
            move((lx, ly, table_z + look_h), q_topdown(0.0), max_ticks=150, label=name + "_look%d" % k, recover=True)
            visited = k
            f = verify(name, prompts, (ex, ey))
            v = f["v"] if f else 0.0
            log("CONFIRM", name, k, fmt((ex, ey)), "v", fmt(v))
            if best is None or v > best[0]:
                best = (v, k, f)
            if not alts or v >= CONFIRM_V:
                break
        v, k, found0 = best
        entry = options[k]
        if k != 0:
            report["retargeted_" + name] = k
        cx, cy = entry["xy"]
        if found0 is not None:
            cx, cy = found0["med"][0], found0["med"][1]
        coarse = entry["cck"] if name == "cookies" else entry["cch"]
        lx, ly = clamp_reach(cx, cy)
        for attempt in range(2 + EXTRA_ATTEMPTS):
            if attempt == 0 and visited == k:
                found = found0
            else:
                move((lx, ly, table_z + look_h), q_topdown(0.0), max_ticks=150, label=name + "_look", recover=True)
                found = verify(name, prompts, (cx, cy))
            if found is None and coarse is None:
                raise ValueError(name + " lost")
            pts = found["pts"] if found else coarse["pts"]
            gx, gy, top, yaw, width = top_xy_yaw(pts)
            grasp_z = max(table_z + 0.006, top - 0.02) - 0.004 * attempt + FIRST_DZ * (1 if attempt == 0 else 0)
            grasp_z = max(grasp_z, table_z + 0.002)
            log("TARGET", name, "attempt", attempt, "refined", found is not None, fmt((gx, gy, top, yaw, width, grasp_z)))
            q = q_topdown(yaw)
            do_open()
            move((gx, gy, grasp_z + 0.10), q, label=name + "_pre")
            move((gx, gy, grasp_z), q, tol=0.003, label=name + "_grasp")
            c = do_close()
            log("CLOSE", name, c.ok, c.status, "grip", fmt(gripper_pos()))
            move((gx, gy, grasp_z + 0.12), q, label=name + "_lift")
            if gripper_pos() >= GRIP_EMPTY:
                break
            log("GRASP MISSED", name, "grip", fmt(gripper_pos()))
            do_open()
            cx, cy = gx, gy
        lz = highest_reachable(gx, gy, q, [transit_z, transit_z - 0.05, transit_z - 0.1, grasp_z + 0.2])
        if lz is not None and lz > grasp_z + 0.12:
            move((gx, gy, lz), q, max_ticks=120, label=name + "_lift2")
        log("HOLD", name, "grip", fmt(gripper_pos()))
        move((place[0], place[1], transit_z), q, max_ticks=150, label=name + "_transit")
        if not move((place[0], place[1], hz + release_dz), q, label=name + "_lower"):
            move((place[0], place[1], hz + release_dz + 0.04), q, label=name + "_lower2")
        do_open()
        move((place[0], place[1], transit_z), q, label=name + "_up")

    pick_place("cookies", ck_best, cookie_prompts, 0.12)
    if STATE.get("ended"):
        return
    pick_place("chocolate", ch_best, choc_prompts, 0.15, alts=ch_alts)

    try:
        for tick in range(10):
            st = get_robot_state()
            step(make_cmd([float(v) for v in st.joint_positions["primary"]], 1.0))
    except Exception as exc:
        log("settle exc", exc)


try:
    main()
    report["completed"] = True
except Exception as exc:
    report["completed"] = False
    report["error"] = str(exc)
    log("ERROR", exc)
result = report

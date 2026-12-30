import math
# v01: classify the demonstrated manner from the conditioning video's robot state,
# then execute it: hook-tool pull, pick-and-place, or gripper push.
report = {"version": "v09"}
PI = math.pi
BASE = get_robot_state().base_frame


def wrap(a):
    while a > PI:
        a -= 2 * PI
    while a <= -PI:
        a += 2 * PI
    return a


def quant(vals, q):
    s = sorted(float(v) for v in vals)
    if not s:
        return None
    return s[int((len(s) - 1) * q)]


def quat_to_rot(q):
    w, x, y, z = (float(v) for v in q)
    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]


def projector(cam):
    R = quat_to_rot(cam.camera_pose.quaternion_wxyz)
    t = [float(v) for v in cam.camera_pose.position]
    K = cam.intrinsics
    fx, fy, cx, cy = float(K[0][0]), float(K[1][1]), float(K[0][2]), float(K[1][2])
    rgb = cam.rgb
    H = len(rgb)
    W = len(rgb[0])

    def color_of(p):
        d = [p[0] - t[0], p[1] - t[1], p[2] - t[2]]
        xc = R[0][0] * d[0] + R[1][0] * d[1] + R[2][0] * d[2]
        yc = R[0][1] * d[0] + R[1][1] * d[1] + R[2][1] * d[2]
        zc = R[0][2] * d[0] + R[1][2] * d[1] + R[2][2] * d[2]
        if zc <= 1e-6:
            return None
        u = int(round(fx * xc / zc + cx))
        v = int(round(fy * yc / zc + cy))
        if u < 0 or v < 0 or u >= W or v >= H:
            return None
        c = rgb[v][u]
        return (int(c[0]), int(c[1]), int(c[2]))

    return color_of


def backproject_all(cam, pred, stride=1):
    """Return base-frame points of pixels whose color satisfies pred."""
    R = quat_to_rot(cam.camera_pose.quaternion_wxyz)
    t = [float(v) for v in cam.camera_pose.position]
    K = cam.intrinsics
    fx, fy, cx, cy = float(K[0][0]), float(K[1][1]), float(K[0][2]), float(K[1][2])
    rgb = cam.rgb
    dep = cam.depth_m
    out = []
    for v in range(0, len(rgb), stride):
        row = rgb[v]
        drow = dep[v]
        for u in range(0, len(row), stride):
            c = row[u]
            if not pred(int(c[0]), int(c[1]), int(c[2])):
                continue
            z = float(drow[u])
            if z <= 0:
                continue
            xc = (u - cx) * z / fx
            yc = (v - cy) * z / fy
            out.append((
                R[0][0] * xc + R[0][1] * yc + R[0][2] * z + t[0],
                R[1][0] * xc + R[1][1] * yc + R[1][2] * z + t[1],
                R[2][0] * xc + R[2][1] * yc + R[2][2] * z + t[2],
            ))
    return out


def is_red(r, g, b):
    return r > 120 and g < 70 and b < 70 and r > 2 * g


def is_yellow(r, g, b):
    return r > 130 and g > 110 and b < 90 and r > b + 60 and g > b + 50 and abs(r - g) < 70


def is_blue(r, g, b):
    return b > 120 and b > r + 40 and g > r + 20


def is_pink(r, g, b):
    return r > 140 and r > g + 25 and b > 0.78 * g and g > 90


def is_teal(r, g, b):
    return g > 60 and b > 60 and r < 0.75 * g and abs(g - b) < 25


def pose(p, yaw):
    h = 0.5 * wrap(yaw)
    return Pose([float(p[0]), float(p[1]), float(p[2])], [0.0, math.cos(h), math.sin(h), 0.0], BASE)


def tcp():
    return [float(v) for v in get_robot_state().end_effector_poses["primary"].position]


def grip():
    return float(get_robot_state().gripper_positions["primary"])


def move(p, yaw, tol=0.01, steps=150, label=""):
    # Short cap first: the TCP arrives with the last waypoint, while null-space joint drift makes the
    # joint-convergence wait run to the cap.  Retry with a long cap only when the plan itself was too long.
    target = pose(p, yaw)
    res = move_to_pose(target, tolerance=JOINT_TOL, max_steps=SHORT_CAP)
    try:
        n = res.steps_executed
    except Exception:
        n = -1
    if (not res.ok) and n == 0:
        msg = ""
        try:
            msg = str(res.error)
        except Exception:
            msg = ""
        if "ik" not in msg.lower() and "ended" not in msg.lower():
            res = move_to_pose(target, tolerance=JOINT_TOL, max_steps=max(steps, 300))
            try:
                n = res.steps_executed
            except Exception:
                n = -1
    now = tcp()
    print("MOVE", label, "ok", res.ok, "steps", n, "target", [round(v, 3) for v in p],
          "yaw", round(math.degrees(wrap(yaw)), 1), "now", [round(v, 3) for v in now])
    if not res.ok:
        try:
            print("  err", str(res.error)[:300])
        except Exception:
            pass
    return res


def move_line(p_from, p_to, yaw, seg=0.03, tol=0.01, label="line"):
    d = math.sqrt(sum((p_to[i] - p_from[i]) ** 2 for i in range(3)))
    n = max(1, int(math.ceil(d / seg)))
    for k in range(1, n + 1):
        f = k / n
        p = [p_from[i] + f * (p_to[i] - p_from[i]) for i in range(3)]
        move(p, yaw, tol=tol, steps=80, label=label + str(k))


# ------------------------------------------------------------------ video analysis
DUMP = False
FORCE_MANNER = None
JOINT_TOL = 0.05
SHORT_CAP = 70


def dump_thumb(fr, idx):
    rgb = fr.cameras["front"].rgb
    lines = []
    for v in range(0, len(rgb), 2):
        row = rgb[v]
        lines.append("".join(["%x%x%x" % (int(row[u][0]) >> 4, int(row[u][1]) >> 4, int(row[u][2]) >> 4) for u in range(0, len(row), 2)]))
    print("THUMB", idx, "".join(lines))


def frame_state(fr):
    try:
        return fr.robot_state
    except Exception:
        pass
    try:
        return fr.robot
    except Exception:
        pass
    return fr.state


def analyse_video():
    vid = cam_robomme.get_conditioning_video()
    n = len(vid)
    gs = []
    ps = []
    for i in range(n - 1):
        rs = frame_state(vid[i])
        gs.append(float(rs.gripper_positions["primary"]))
        ps.append([float(v) for v in rs.end_effector_poses["primary"].position])
    info = {"frames": n}
    close_idx = None
    for i in range(len(gs)):
        if gs[i] < 0.8:
            close_idx = i
            break
    info["close_idx"] = close_idx
    info["g_min"] = min(gs) if gs else None
    if close_idx is None:
        info["manner"] = "push_open"
        return info
    hold = gs[close_idx + 15: close_idx + 60] if close_idx + 60 < len(gs) else gs[close_idx:]
    g_hold = quant(hold, 0.5) if hold else gs[close_idx]
    info["g_hold"] = g_hold
    reopen = None
    for i in range(close_idx + 10, len(gs)):
        if gs[i] > 0.8:
            reopen = i
            break
    info["reopen_idx"] = reopen
    info["close_tcp"] = [round(v, 3) for v in ps[close_idx]]
    zs_after = [p[2] for p in ps[close_idx:]]
    info["max_z_after_close"] = max(zs_after)
    # cube position in the first video frame from red pixels
    cube_xy = None
    try:
        pts = backproject_all(vid[0].cameras["front"], is_red, stride=2)
        pts = [p for p in pts if p[2] > 0.005]
        if len(pts) >= 10:
            cube_xy = (quant([p[0] for p in pts], 0.5), quant([p[1] for p in pts], 0.5))
    except Exception as e:
        print("video cube err", str(e))
    info["video_cube_xy"] = cube_xy
    ball_d = None
    try:
        bp = backproject_all(vid[0].cameras["front"], is_yellow, stride=2)
        bp = [p for p in bp if p[2] > 0.005]
        if len(bp) >= 4:
            bx = quant([p[0] for p in bp], 0.5)
            by = quant([p[1] for p in bp], 0.5)
            ball_d = math.hypot(ps[close_idx][0] - bx, ps[close_idx][1] - by)
            info["video_ball_xy"] = (bx, by)
    except Exception as e:
        print("video ball err", str(e))
    info["close_to_ball_dist"] = ball_d
    dist = None
    if cube_xy is not None:
        dist = math.hypot(ps[close_idx][0] - cube_xy[0], ps[close_idx][1] - cube_xy[1])
    info["close_to_cube_dist"] = dist
    info["g_series"] = [round(gs[i], 2) for i in range(0, len(gs), 10)]
    info["z_series"] = [round(ps[i][2], 3) for i in range(0, len(ps), 10)]
    info["xy_series"] = [(round(ps[i][0], 3), round(ps[i][1], 3)) for i in range(0, len(ps), 20)]
    if DUMP:
        marks = set(range(0, n - 1, 20))
        marks.add(close_idx)
        if reopen is not None:
            marks.add(reopen)
        marks.add(n - 2)
        for i in sorted(marks):
            dump_thumb(vid[i], i)
    info["close_z"] = ps[close_idx][2]
    if g_hold < 0.08:
        info["manner"] = "push_closed"
    elif ball_d is not None and ball_d < 0.05 and (dist is None or ball_d < dist):
        info["manner"] = "ball_ramp"
    elif dist is not None and dist < 0.06:
        info["manner"] = "pick_place"
    elif ps[close_idx][2] > 0.07:
        info["manner"] = "pan"
    elif g_hold > 0.42:
        info["manner"] = "pick_place"
    elif g_hold > 0.316:
        info["manner"] = "hook"
    else:
        info["manner"] = "stick"
    if FORCE_MANNER is not None:
        info["manner"] = FORCE_MANNER
    return info


open_gripper()  # records a keyframe with depth of the untouched scene
vinfo = analyse_video()
print("VIDEO", vinfo)
report["video"] = vinfo
manner = vinfo["manner"]


# ------------------------------------------------------------------ scene perception
def locate(prompts, min_pts=15):
    best = None
    for q in prompts:
        loc = localize_object(q, camera_name="front", target_frame=BASE)
        if loc.ok and len(loc.point_cloud.points) >= min_pts:
            try:
                sc = float(loc.segmentation.score)
            except Exception:
                sc = 0.5
            print("LOC", q, "pts", len(loc.point_cloud.points), "score", round(sc, 3))
            if best is None or sc > best[0]:
                best = (sc, loc)
            if sc > 0.5:
                break
    return None if best is None else best[1]


obs0 = get_observation()
front = obs0.cameras["front"]
color_of = projector(front)

def red_cube_points(cam_obs, colfn):
    best = None
    for q in ("red cube", "cube", "small red block"):
        seg = segment_text("front", q)
        if not seg.ok:
            continue
        for cand in seg.segmentations[:5]:
            try:
                pc = mask_to_point_cloud(cand, "front", target_frame=BASE)
            except Exception:
                continue
            pts = [tuple(float(v) for v in p) for p in pc.points]
            pts = [p for p in pts if 0.004 < p[2] < 0.15]
            if len(pts) < 8:
                continue
            reds = []
            for p in pts:
                c = colfn(p)
                if c is not None and is_red(*c):
                    reds.append(p)
            frac = len(reds) / float(len(pts))
            if len(reds) >= 6 and frac > 0.3:
                key = (frac, float(cand.score))
                if best is None or key > best[0]:
                    best = (key, reds, q)
        if best is not None and best[0][0] > 0.6:
            break
    if best is not None:
        print("CUBELOC", best[2], "frac", round(best[0][0], 2), "score", round(best[0][1], 3), "n", len(best[1]))
        return best[1]
    pts = backproject_all(cam_obs, is_red)
    pts = [p for p in pts if 0.004 < p[2] < 0.15]
    print("CUBELOC colour fallback n", len(pts))
    if len(pts) < 5:
        return None
    mx = quant([p[0] for p in pts], 0.5)
    my = quant([p[1] for p in pts], 0.5)
    return [p for p in pts if (p[0] - mx) ** 2 + (p[1] - my) ** 2 < 0.04 ** 2]


cpts = red_cube_points(front, color_of)
if cpts is None:
    raise ValueError("cube not found")
cube_top = quant([p[2] for p in cpts], 0.9)
ctop = [p for p in cpts if p[2] > cube_top - 0.006]
C = [quant([p[0] for p in ctop], 0.5), quant([p[1] for p in ctop], 0.5)]
# the visible cloud is biased toward the camera side; shift by quarter of size along view
cube_size = max(0.02, min(0.06, cube_top))
half = cube_size / 2.0

tgt_loc = locate(("purple target", "purple and white target", "purple disk", "target"), min_pts=8)
if tgt_loc is None:
    raise ValueError("target not found")
tpts = [tuple(float(v) for v in p) for p in tgt_loc.point_cloud.points]
T = [quant([p[0] for p in tpts], 0.5), quant([p[1] for p in tpts], 0.5)]
T_z = quant([p[2] for p in tpts], 0.9)
print("CUBE", [round(v, 3) for v in C], "top", round(cube_top, 3), "TARGET", [round(v, 3) for v in T], round(T_z, 3))
report["cube"] = C
report["target"] = T

dx = T[0] - C[0]
dy = T[1] - C[1]
dist_ct = math.hypot(dx, dy)
u = (dx / dist_ct, dy / dist_ct)
u_ang = math.atan2(u[1], u[0])
HOME = tcp()


def cube_now():
    ob = get_observation().cameras["front"]
    pp = red_cube_points(ob, projector(ob))
    if pp is None or len(pp) < 5:
        return None
    tz = quant([p[2] for p in pp], 0.9)
    tp = [p for p in pp if p[2] > tz - 0.006]
    return [quant([p[0] for p in tp], 0.5), quant([p[1] for p in tp], 0.5)]


def geom_from_points(pts, pink, teal, origin=None):
    if origin is not None:
        Hx, Hy, Hz = origin
    elif len(teal) >= 3:
        tz = quant([p[2] for p in teal], 0.9)
        Hx = quant([p[0] for p in teal], 0.5)
        Hy = quant([p[1] for p in teal], 0.5)
        Hz = tz
    else:
        if len(pink) < 3:
            return None
        px = quant([p[0] for p in pink], 0.5)
        py = quant([p[1] for p in pink], 0.5)
        far = pts[0]
        for p in pts:
            if (p[0] - px) ** 2 + (p[1] - py) ** 2 > (far[0] - px) ** 2 + (far[1] - py) ** 2:
                far = p
        near = [p for p in pts if (p[0] - far[0]) ** 2 + (p[1] - far[1]) ** 2 < 0.03 ** 2]
        Hx = quant([p[0] for p in near], 0.5)
        Hy = quant([p[1] for p in near], 0.5)
        Hz = quant([p[2] for p in near], 0.9)
    best_ang = None
    for k in range(180):
        th = k * 2 * PI / 180
        ca, sa = math.cos(th), math.sin(th)
        cnt = 0
        for p in pts:
            a = (p[0] - Hx) * ca + (p[1] - Hy) * sa
            l = -(p[0] - Hx) * sa + (p[1] - Hy) * ca
            if 0.05 < a < 0.4 and abs(l) < 0.012:
                cnt += 1
        if best_ang is None or cnt > best_ang[0]:
            best_ang = (cnt, th)
    if best_ang[0] < 8:
        return None
    th = best_ang[1]

    def project(th, Hx, Hy):
        ca, sa = math.cos(th), math.sin(th)
        out = []
        for p in pts:
            a = (p[0] - Hx) * ca + (p[1] - Hy) * sa
            l = -(p[0] - Hx) * sa + (p[1] - Hy) * ca
            out.append((a, l, p))
        return out

    al = project(th, Hx, Hy)
    band = [a for a, l, p in al if abs(l) < 0.012 and a > 0.0]
    L_end = quant(band, 0.98)
    sh = [p for a, l, p in al if 0.05 < a < L_end - 0.05 and abs(l) < 0.015]
    if len(sh) >= 8:
        mx = sum(p[0] for p in sh) / len(sh)
        my = sum(p[1] for p in sh) / len(sh)
        sxx = sum((p[0] - mx) ** 2 for p in sh)
        syy = sum((p[1] - my) ** 2 for p in sh)
        sxy = sum((p[0] - mx) * (p[1] - my) for p in sh)
        ang = 0.5 * math.atan2(2 * sxy, sxx - syy)
        if math.cos(ang - th) < 0:
            ang += PI
        th = ang
        ca, sa = math.cos(th), math.sin(th)
        proj = (Hx - mx) * ca + (Hy - my) * sa
        Hx, Hy = mx + proj * ca, my + proj * sa
        al = project(th, Hx, Hy)
        band = [a for a, l, p in al if abs(l) < 0.012 and a > 0.0]
        L_end = quant(band, 0.98)
    tipz = [(a, l) for a, l, p in al if abs(l) < 0.03 and a > 0.0]
    L_tip = quant([a for a, l in tipz], 0.99)
    endp = [l for a, l in tipz if a > L_tip - 0.03]
    tip_lat = quant(endp, 0.5) if endp else 0.0
    base_g = {"H": [Hx, Hy, Hz], "axis_deg": math.degrees(th), "L_end": L_end, "L_tip": L_tip, "tip_lat": tip_lat,
              "n_pts": len(pts), "band_cnt": best_ang[0]}
    hook = [(a, l) for a, l, p in al if a > L_end - 0.08 and abs(l) > 0.025]
    side = 1.0 if sum(l for a, l in hook) > 0 else -1.0
    hook_s = [(a, l * side) for a, l in hook if l * side > 0.025]
    if len(hook_s) >= 5:
        hook_len = quant([l for a, l in hook_s], 0.95)
    else:
        hook_len = 0.0
    if len(hook_s) >= 5 and hook_len > 0.04:
        bar = [(a, l) for a, l in hook_s if l < 0.7 * hook_len]
        if len(bar) < 3:
            bar = hook_s
        base_g["kind"] = "hook"
        base_g["side"] = side
        base_g["hook_len"] = hook_len
        base_g["L_in"] = quant([a for a, l in bar], 0.1)
        base_g["L_out"] = quant([a for a, l in bar], 0.95)
        base_g["n_hook"] = len(hook_s)
    else:
        base_g["kind"] = "stick"
        base_g["side"] = 1.0
        base_g["hook_len"] = 0.0
        base_g["L_in"] = 0.0
        base_g["L_out"] = L_tip
        base_g["n_hook"] = len(hook_s)
    return base_g


def tool_geometry(kind):
    best = None
    prompts = ("hook tool", "hook") if kind == "hook" else ("stick with ball", "rod with pink ball", "stick", "hook tool")
    for prompt in prompts:
        seg = segment_text("front", prompt)
        if not seg.ok:
            continue
        for idx, cand in enumerate(seg.segmentations[:5]):
            try:
                pc = mask_to_point_cloud(cand, "front", target_frame=BASE)
            except Exception as e:
                continue
            pts = [tuple(float(v) for v in p) for p in pc.points]
            pts = [p for p in pts if 0.003 < p[2] < 0.12]
            if len(pts) < 30:
                continue
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            span = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
            if span > 0.45 or span < 0.15:
                continue
            cols = [color_of(p) for p in pts]
            pink = [p for p, c in zip(pts, cols) if c is not None and is_pink(*c)]
            teal = [p for p, c in zip(pts, cols) if c is not None and is_teal(*c)]
            tspread = 1.0
            if len(teal) >= 3:
                tx = [p[0] for p in teal]
                ty = [p[1] for p in teal]
                tspread = math.hypot(quant(tx, 0.95) - quant(tx, 0.05), quant(ty, 0.95) - quant(ty, 0.05))
            if tspread > 0.09 and len(teal) >= 3:
                continue
            if len(teal) < 3 or len(pink) < 3:
                continue
            g = geom_from_points(pts, pink, teal)
            if g is None:
                continue
            if g["kind"] == "hook":
                ok = 0.04 < g["hook_len"] < 0.16 and 0.18 < g["L_in"] < 0.40
            else:
                # pink end must sit at the far end of the shaft
                pk = [((p[0] - g["H"][0]) * math.cos(math.radians(g["axis_deg"])) + (p[1] - g["H"][1]) * math.sin(math.radians(g["axis_deg"]))) for p in pink]
                ok = 0.18 < g["L_tip"] < 0.42 and quant(pk, 0.5) > g["L_tip"] - 0.06
            print("TOOLCAND", prompt, idx, "score", round(float(cand.score), 3), "n", len(pts), "pink", len(pink),
                  "teal", len(teal), "span", round(span, 3), "kind", g["kind"], "ok", ok,
                  "hook_len %.3f L_in %.3f L_out %.3f L_tip %.3f" % (g["hook_len"], g["L_in"], g["L_out"], g["L_tip"]))
            if not ok or g["kind"] != kind:
                continue
            key = float(cand.score)
            if best is None or key > best[0]:
                best = (key, g)
        if best is not None:
            break
    if best is None:
        raise ValueError("no %s tool candidate" % kind)
    g = best[1]
    print("TOOLGEOM", g)
    return g


def contact_offsets(g, mode):
    """Cube-centre position (along shaft, lateral) relative to the tool origin at the start of the drag."""
    gap = 0.01
    if g["kind"] == "stick":
        return g["L_tip"] + half + gap, g["tip_lat"]
    lat_c = min(0.045, max(0.028, 0.5 * g["hook_len"]))
    if mode == "pull":
        return g["L_in"] - half - 0.015, lat_c * g["side"]
    return g["L_out"] + half + gap, lat_c * g["side"]


def plan_tool(g, mode):
    H = g["H"]
    alpha0 = math.radians(g["axis_deg"])
    gap = 0.01
    z_grasp = max(H[2] - 0.012, 0.008)
    z_hold = z_grasp + 0.008
    if mode == "pull":
        beta = wrap(u_ang + PI)   # handle->tip points away from target, hook inner face drags the cube
    else:
        beta = u_ang              # handle->tip points at target, tool end pushes the cube
    along_c, lat_v = contact_offsets(g, mode)
    a1 = (math.cos(beta), math.sin(beta))
    n1 = (-a1[1], a1[0])
    P0 = [C[0] - along_c * a1[0] - lat_v * n1[0], C[1] - along_c * a1[1] - lat_v * n1[1], z_hold]
    travel = dist_ct + gap - 0.01
    P1 = [P0[0] + travel * u[0], P0[1] + travel * u[1], z_hold]
    best = None
    for psi0 in (wrap(alpha0), wrap(alpha0 + PI)):
        psi1 = wrap(psi0 + beta - alpha0)
        ok0 = solve_ik(pose([H[0], H[1], z_grasp], psi0)).ok
        okm = solve_ik(pose([0.5 * (P0[0] + P1[0]), 0.5 * (P0[1] + P1[1]), z_hold], psi1)).ok
        ok1 = solve_ik(pose(P0, psi1)).ok
        ok2 = solve_ik(pose(P1, psi1)).ok
        score = int(ok0) + int(ok1) + int(ok2) + int(okm)
        print("YAWOPT", mode, round(math.degrees(psi0), 1), round(math.degrees(psi1), 1), ok0, ok1, okm, ok2)
        key = (score, -(abs(psi0) + abs(psi1)))
        if best is None or key > best[0]:
            best = (key, psi0, psi1)
    return {"mode": mode, "P0": P0, "P1": P1, "psi0": best[1], "psi1": best[2], "score": best[0][0],
            "z_grasp": z_grasp, "z_hold": z_hold, "along_c": along_c, "lat": lat_v}


def grasp_tool(g, plan):
    H = g["H"]
    psi0 = plan["psi0"]
    zg = plan["z_grasp"]
    z_high = zg + 0.23
    open_gripper()
    move([H[0], H[1], z_high], psi0, tol=0.02, steps=250, label="above_handle")
    move([H[0], H[1], zg + 0.05], psi0, tol=0.01, steps=120, label="pre_grasp")
    move([H[0], H[1], zg], psi0, tol=0.008, steps=100, label="grasp")
    close_gripper()
    print("GRIP after close", round(grip(), 3))
    move([H[0], H[1], z_high], psi0, tol=0.02, steps=150, label="lift_tool")
    gl = grip()
    print("GRIP after lift", round(gl, 3))
    return gl


def move_line_checked(p_from, p_to, yaw, seg=0.03, label="line"):
    d = math.sqrt(sum((p_to[i] - p_from[i]) ** 2 for i in range(3)))
    n = max(1, int(math.ceil(d / seg)))
    last = p_from
    for k in range(1, n + 1):
        f = k / n
        p = [p_from[i] + f * (p_to[i] - p_from[i]) for i in range(3)]
        r = move(p, yaw, tol=0.01, steps=80, label=label + str(k))
        try:
            n_exec = r.steps_executed
        except Exception:
            n_exec = 1
        if not r.ok and n_exec == 0:
            print("LINE stop: unreachable")
            return last
        last = p
    return last


def held_points(zc, tcp_xy):
    cam = get_observation().cameras["front"]
    R = quat_to_rot(cam.camera_pose.quaternion_wxyz)
    t = [float(v) for v in cam.camera_pose.position]
    K = cam.intrinsics
    fx, fy, cx, cy = float(K[0][0]), float(K[1][1]), float(K[0][2]), float(K[1][2])
    dep = cam.depth_m
    out = []
    for v in range(len(dep)):
        drow = dep[v]
        for uu in range(len(drow)):
            z = float(drow[uu])
            if z <= 0 or z > 2.0:
                continue
            xc = (uu - cx) * z / fx
            yc = (v - cy) * z / fy
            wz = R[2][0] * xc + R[2][1] * yc + R[2][2] * z + t[2]
            if wz < zc - 0.045 or wz > zc + 0.02 or wz < 0.004:
                continue
            wx = R[0][0] * xc + R[0][1] * yc + R[0][2] * z + t[0]
            wy = R[1][0] * xc + R[1][1] * yc + R[1][2] * z + t[1]
            d = math.hypot(wx - tcp_xy[0], wy - tcp_xy[1])
            if 0.04 < d < 0.42:
                out.append((wx, wy, wz))
    return out


def measure_held():
    tp = tcp()
    pts = held_points(tp[2], tp)
    print("HELD pts", len(pts))
    if len(pts) < 20:
        return None
    g = geom_from_points(pts, [], [], origin=(tp[0], tp[1], tp[2]))
    if g is None:
        return None
    g["d_vec"] = [tp[0] - g["H"][0], tp[1] - g["H"][1]]
    print("HELDGEOM", g)
    return g


def do_tool(kind):
    g = tool_geometry(kind)
    modes = ["pull", "push"] if kind == "hook" else ["push"]
    plans = [plan_tool(g, m) for m in modes]
    if len(plans) == 1:
        plans.append(plans[0])
    chosen = plans[0] if plans[0]["score"] >= plans[1]["score"] else plans[1]
    report["tool_plan"] = chosen
    print("TOOLPLAN", chosen)
    gl = grasp_tool(g, chosen)
    if gl < 0.05:
        print("TOOL grasp failed, retrying with fresh perception")
        open_gripper()
        move([g["H"][0], g["H"][1], 0.30], 0.0, tol=0.03, steps=200, label="clear_view")
        g = tool_geometry(kind)
        p2 = [plan_tool(g, m) for m in modes]
        if len(p2) == 1:
            p2.append(p2[0])
        chosen = p2[0] if p2[0]["score"] >= p2[1]["score"] else p2[1]
        gl = grasp_tool(g, chosen)
    report["tool_grip_after_lift"] = gl
    H = g["H"]
    psi0, psi1 = chosen["psi0"], chosen["psi1"]
    mode = chosen["mode"]
    beta = u_ang if mode == "push" else wrap(u_ang + PI)
    z_high = chosen["z_grasp"] + 0.23
    zh = chosen["z_hold"]
    # rotate in small increments to avoid the tool slipping in the grasp
    dpsi = wrap(psi1 - psi0)
    nrot = max(1, int(math.ceil(abs(dpsi) / math.radians(40))))
    for k in range(1, nrot + 1):
        move([H[0], H[1], z_high], wrap(psi0 + dpsi * k / nrot), steps=150, label="rotate%d" % k)
    yaw_now = psi1
    hg = measure_held()
    if hg is not None:
        err = wrap(beta - math.radians(hg["axis_deg"]))
        print("HELD axis err deg", round(math.degrees(err), 1))
        if abs(err) > math.radians(3) and abs(err) < math.radians(60):
            yaw_now = wrap(psi1 + err)
            move([H[0], H[1], z_high], yaw_now, steps=150, label="yaw_correct")
            hg2 = measure_held()
            if hg2 is not None:
                hg = hg2
                print("HELD axis err after correction", round(math.degrees(wrap(beta - math.radians(hg["axis_deg"]))), 1))
    held_ok = False
    if hg is not None and abs(wrap(beta - math.radians(hg["axis_deg"]))) > math.radians(25):
        print("HELD axis far from plan; ignoring in-hand measurement")
        hg = None
    if hg is not None and hg["kind"] == kind:
        if kind == "hook":
            held_ok = 0.03 < hg["hook_len"] < 0.16 and 0.15 < hg["L_in"] < 0.40
        else:
            held_ok = 0.15 < hg["L_tip"] < 0.42 and abs(hg["L_tip"] - g["L_tip"]) < 0.05
    if held_ok:
        geo = hg
        d_vec = hg["d_vec"]
    else:
        print("HELD measurement unusable; using pre-grasp geometry")
        geo = g
        d_vec = [0.0, 0.0]
    ath = math.radians(geo["axis_deg"])
    if geo is g:
        ath = beta  # pre-grasp geometry is expressed along the original axis; assume the planned rotation held
    a1 = (math.cos(ath), math.sin(ath))
    n1 = (-a1[1], a1[0])
    gap = 0.01
    along_c, lat_v = contact_offsets(geo, mode)
    O = [C[0] - along_c * a1[0] - lat_v * n1[0], C[1] - along_c * a1[1] - lat_v * n1[1]]
    P0 = [O[0] + d_vec[0], O[1] + d_vec[1], zh]
    travel = dist_ct + gap - 0.01
    P1 = [P0[0] + travel * u[0], P0[1] + travel * u[1], zh]
    report["drag_plan"] = {"P0": P0, "P1": P1, "yaw": yaw_now, "along_c": along_c, "lat": lat_v, "mode": mode, "kind": kind}
    print("DRAGPLAN", report["drag_plan"])
    move([P0[0], P0[1], z_high], yaw_now, steps=250, label="above_P0")
    move([P0[0], P0[1], zh + 0.05], yaw_now, steps=150, label="lower_P0")
    move(P0, yaw_now, steps=150, label="P0")
    cur = move_line_checked(P0, P1, yaw_now, label="drag")
    for it in range(3):
        cc = cube_now()
        if cc is None:
            break
        rem = (T[0] - cc[0]) * u[0] + (T[1] - cc[1]) * u[1]
        lat_err = -(T[0] - cc[0]) * u[1] + (T[1] - cc[1]) * u[0]
        print("DRAGCHECK", it, "cube", [round(v, 3) for v in cc], "remaining", round(rem, 3), "lat", round(lat_err, 3))
        if rem < 0.008 or rem > 0.2:
            break
        nxt = [cur[0] + rem * u[0], cur[1] + rem * u[1], cur[2]]
        cur2 = move_line_checked(cur, nxt, yaw_now, label="dragfix%d_" % it)
        if cur2 == cur:
            break
        cur = cur2
    move([cur[0], cur[1], zh + 0.06], yaw_now, steps=150, label="raise_after_drag")


def cube_yaw():
    top = [p for p in cpts if p[2] > cube_top - 0.006]
    best = None
    for k in range(45):
        th = k * (PI / 2) / 45
        ca, sa = math.cos(th), math.sin(th)
        a = [p[0] * ca + p[1] * sa for p in top]
        b = [-p[0] * sa + p[1] * ca for p in top]
        area = (max(a) - min(a)) * (max(b) - min(b))
        if best is None or area < best[0]:
            best = (area, th)
    return best[1]


def do_pick_place():
    yaw = cube_yaw()
    # pick the equivalent yaw closest to zero
    cands = [wrap(yaw + k * PI / 2) for k in range(4)]
    yaw = cands[0]
    for v in cands:
        if abs(v) < abs(yaw):
            yaw = v
    zg = max(cube_top - half - 0.003, 0.012)
    open_gripper()
    move([C[0], C[1], 0.15], yaw, tol=0.02, steps=200, label="above_cube")
    move([C[0], C[1], zg + 0.05], yaw, tol=0.01, steps=100, label="pre_grasp")
    move([C[0], C[1], zg], yaw, tol=0.008, steps=100, label="grasp")
    close_gripper()
    print("GRIP", round(grip(), 3))
    move([C[0], C[1], 0.15], yaw, tol=0.02, steps=150, label="lift")
    move([T[0], T[1], 0.15], yaw, tol=0.02, steps=200, label="above_target")
    move([T[0], T[1], T_z + half + 0.012], yaw, tol=0.01, steps=120, label="place")
    open_gripper()
    move([T[0], T[1], 0.15], yaw, tol=0.02, steps=120, label="retreat")


def do_push(closed):
    yaw = u_ang  # local x along push direction
    back = half + 0.035
    z = 0.02
    P0 = [C[0] - back * u[0], C[1] - back * u[1], z]
    P1 = [T[0] - (half + 0.012) * u[0], T[1] - (half + 0.012) * u[1], z]
    if closed:
        close_gripper()
    move([P0[0], P0[1], 0.15], yaw, tol=0.02, steps=200, label="above_push")
    move([P0[0], P0[1], z + 0.04], yaw, tol=0.01, steps=100, label="pre_push")
    move(P0, yaw, tol=0.008, steps=100, label="push_start")
    move_line(P0, P1, yaw, seg=0.03, tol=0.01, label="push")
    move([P1[0], P1[1], 0.12], yaw, tol=0.02, steps=100, label="retreat")


def do_ball_ramp():
    best = None
    for q in ("yellow ball", "ball"):
        seg = segment_text("front", q)
        if not seg.ok:
            continue
        for cand in seg.segmentations[:4]:
            pc = mask_to_point_cloud(cand, "front", target_frame=BASE)
            pts = [tuple(float(v) for v in p) for p in pc.points]
            pts = [p for p in pts if 0.004 < p[2] < 0.15]
            ys = []
            for p in pts:
                c = color_of(p)
                if c is not None and is_yellow(*c):
                    ys.append(p)
            if len(ys) >= 5 and (best is None or float(cand.score) > best[0]):
                best = (float(cand.score), ys)
        if best is not None:
            break
    if best is None:
        raise ValueError("ball not found")
    bpts = best[1]
    btop = quant([p[2] for p in bpts], 0.95)
    br = max(0.015, min(0.03, 0.5 * btop))
    B = [quant([p[0] for p in bpts], 0.5), quant([p[1] for p in bpts], 0.5)]
    rb = None
    for q in ("blue ramp", "blue box", "ramp"):
        seg = segment_text("front", q)
        if not seg.ok:
            continue
        for cand in seg.segmentations[:3]:
            pc = mask_to_point_cloud(cand, "front", target_frame=BASE)
            pts = [tuple(float(v) for v in p) for p in pc.points]
            pts = [p for p in pts if 0.005 < p[2] < 0.4]
            bl = []
            for p in pts:
                c = color_of(p)
                if c is not None and is_blue(*c):
                    bl.append(p)
            if len(bl) >= 50 and (rb is None or float(cand.score) > rb[0]):
                rb = (float(cand.score), bl)
        if rb is not None:
            break
    if rb is None:
        raise ValueError("ramp not found")
    rp = rb[1]
    zs = [p[2] for p in rp]
    ztop = quant(zs, 0.95)
    zlow = quant(zs, 0.2)
    top = [p for p in rp if p[2] > ztop - 0.01]
    low = [p for p in rp if p[2] < zlow]
    Tt = [sum(p[i] for p in top) / len(top) for i in range(3)]
    Ll = [sum(p[i] for p in low) / len(low) for i in range(3)]
    dd = math.hypot(Ll[0] - Tt[0], Ll[1] - Tt[1])
    down = ((Ll[0] - Tt[0]) / dd, (Ll[1] - Tt[1]) / dd)
    f = 0.25
    Rl = [Tt[0] + f * (Ll[0] - Tt[0]), Tt[1] + f * (Ll[1] - Tt[1])]
    zsurf = Tt[2] + f * (Ll[2] - Tt[2])
    # does the downhill line pass the cube on its way toward the target?
    lat_cube = -(C[0] - Tt[0]) * down[1] + (C[1] - Tt[1]) * down[0]
    print("BALLRAMP ball", [round(v, 3) for v in B], "r", round(br, 3), "ramp top", [round(v, 3) for v in Tt],
          "low", [round(v, 3) for v in Ll], "down", [round(v, 3) for v in down], "release", [round(v, 3) for v in Rl],
          "zsurf", round(zsurf, 3), "cube lateral off line", round(lat_cube, 3))
    report["ball_ramp"] = {"ball": B, "top": Tt, "low": Ll, "release": Rl, "lat_cube": lat_cube}
    yaw = math.atan2(down[1], down[0])
    zg = max(btop - br, 0.012)
    z_carry = max(0.18, ztop + 0.10)
    open_gripper()
    move([B[0], B[1], z_carry], yaw, steps=250, label="above_ball")
    move([B[0], B[1], zg + 0.05], yaw, steps=150, label="pre_ball")
    move([B[0], B[1], zg], yaw, steps=150, label="ball_grasp")
    close_gripper()
    print("GRIP ball", round(grip(), 3))
    move([B[0], B[1], z_carry], yaw, steps=150, label="ball_lift")
    print("GRIP ball after lift", round(grip(), 3))
    move([Rl[0], Rl[1], z_carry], yaw, steps=250, label="above_release")
    move([Rl[0], Rl[1], zsurf + br + 0.012], yaw, steps=150, label="release_pose")
    open_gripper()
    tp = tcp()
    move([tp[0], tp[1], tp[2] + 0.02], yaw, steps=150, label="clear_ball")
    move([tp[0] - 0.05 * down[0], tp[1] - 0.05 * down[1], z_carry + 0.05], yaw, steps=150, label="retreat")
    for k in range(4):
        move([tp[0] - 0.05 * down[0], tp[1] - 0.05 * down[1], z_carry + 0.05 + 0.01 * (k % 2)], yaw, steps=150, label="wait%d" % k)


print("MANNER", manner)
if manner == "hook" or manner == "stick":
    do_tool(manner)
elif manner == "ball_ramp":
    do_ball_ramp()
elif manner == "pick_place" or manner == "pan":
    do_pick_place()
elif manner == "push_closed":
    do_push(True)
else:
    do_push(False)

# final check
fc = cube_now()
if fc is not None:
    report["final_cube"] = fc
    report["final_err"] = math.hypot(fc[0] - T[0], fc[1] - T[1])
    print("FINAL cube", [round(v, 3) for v in fc], "err", round(report["final_err"], 3))
try:
    report["steps_used"] = get_task_context().metadata["episode_steps_used"]
except Exception:
    pass
result = report

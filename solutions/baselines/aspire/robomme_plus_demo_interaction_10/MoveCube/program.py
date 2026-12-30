# v01: classify the demonstrated method from the conditioning video (robot-state trajectory +
# cube start from frame 0), perceive tools by colour blobs + depth, then execute poke or hook.
import math

report = {}

# ----------------------------------------------------------------------------- perception core

def color_label(r, g, b):
    if r > 110 and g < 45 and b < 45:
        return 1  # red cube
    if g > 50 and abs(g - b) <= 12 and r < 0.62 * g:
        return 2  # teal handle
    if r > 140 and r > g and g > b and b > 0.5 * r and g > 0.62 * r and g < 0.8 * r:
        return 3  # pink tool head
    if r > 120 and g > 0.7 * r and b < 0.45 * r and g < 0.95 * r:
        return 4  # yellow ball
    if r > 150 and b > 0.9 * r and g < 0.62 * r:
        return 5  # purple target ring
    if r > 95 and b >= g and g >= r and 6 <= b - r and b - r <= 30:
        return 6  # grey shaft
    if 50 <= r <= 88 and g > r and b > g and 10 <= b - r and b - r <= 26 and g < 1.25 * r:
        return 7  # slate cue butt
    if r > 140 and g > 0.76 * r and g < 0.88 * r and b > 0.52 * r and b < 0.68 * r:
        return 8  # wooden cue shaft
    if 72 <= r <= 112 and b > g and g > r and 18 <= b - r and b - r <= 40 and g < 1.36 * r:
        return 9  # slate-blue cue stand
    if r > 55 and b > g and g > r + 20 and b - r >= 45 and b - g <= 45:
        return 10  # light-blue ramp
    return 0


def label_image(rgb):
    lab = []
    for row in rgb:
        lab.append([color_label(p[0], p[1], p[2]) for p in row])
    return lab


def blobs(lab, want, min_px):
    h = len(lab)
    w = len(lab[0])
    seen = set()
    out = []
    for v in range(h):
        row = lab[v]
        for u in range(w):
            if row[u] != want or (v * w + u) in seen:
                continue
            stack = [(v, u)]
            seen.add(v * w + u)
            pix = []
            while stack:
                cv, cu = stack.pop()
                pix.append((cv, cu))
                for nv, nu in ((cv + 1, cu), (cv - 1, cu), (cv, cu + 1), (cv, cu - 1)):
                    if 0 <= nv < h and 0 <= nu < w and lab[nv][nu] == want and (nv * w + nu) not in seen:
                        seen.add(nv * w + nu)
                        stack.append((nv, nu))
            if len(pix) >= min_px:
                out.append(pix)
    return out


def quat_to_R(q):
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]


def cam_model(camobs):
    K = camobs.intrinsics
    pose = camobs.camera_pose
    return {"fx": float(K[0][0]), "fy": float(K[1][1]), "cx": float(K[0][2]), "cy": float(K[1][2]),
            "R": quat_to_R(pose.quaternion_wxyz), "t": [float(v) for v in pose.position]}


def backproject(cam, u, v, d):
    xc = (u - cam["cx"]) / cam["fx"] * d
    yc = (v - cam["cy"]) / cam["fy"] * d
    R = cam["R"]
    t = cam["t"]
    return (R[0][0] * xc + R[0][1] * yc + R[0][2] * d + t[0],
            R[1][0] * xc + R[1][1] * yc + R[1][2] * d + t[1],
            R[2][0] * xc + R[2][1] * yc + R[2][2] * d + t[2])


def med(vals):
    s = sorted(vals)
    return s[len(s) // 2]


def pix_points(pix, depth, cam):
    pts = []
    for (v, u) in pix:
        d = depth[v][u]
        if d > 0.05 and d < 2.5:
            pts.append(backproject(cam, u + 0.5, v + 0.5, d))
    return pts


def pca_xy(pts):
    n = float(len(pts))
    cx = sum(p[0] for p in pts) / n
    cy = sum(p[1] for p in pts) / n
    sxx = sum((p[0] - cx) ** 2 for p in pts) / n
    syy = sum((p[1] - cy) ** 2 for p in pts) / n
    sxy = sum((p[0] - cx) * (p[1] - cy) for p in pts) / n
    ang = 0.5 * math.atan2(2 * sxy, sxx - syy)
    return cx, cy, ang


def top_center(pts, band):
    zmax = max(p[2] for p in pts)
    top = [p for p in pts if p[2] >= zmax - band]
    if len(top) < 3:
        top = pts
    return (sum(p[0] for p in top) / len(top), sum(p[1] for p in top) / len(top), zmax)


def blob_info(pts):
    cx, cy, ang = pca_xy(pts)
    ax = (math.cos(ang), math.sin(ang))
    proj = [(p[0] - cx) * ax[0] + (p[1] - cy) * ax[1] for p in pts]
    perp = [-(p[0] - cx) * ax[1] + (p[1] - cy) * ax[0] for p in pts]
    tcx, tcy, zmax = top_center(pts, 0.005)
    return {"n": len(pts), "pts": pts,
            "c": (med([p[0] for p in pts]), med([p[1] for p in pts]), med([p[2] for p in pts])),
            "top": (tcx, tcy, zmax), "axis": ax, "len": max(proj) - min(proj), "wid": max(perp) - min(perp),
            "zmax": zmax, "zmin": min(p[2] for p in pts)}


def read_cam(camobs):
    cam = cam_model(camobs)
    rgb = camobs.rgb.tolist()
    depth = camobs.depth_m.tolist()
    return cam, rgb, depth


def analyse_scene(rgb, depth, cam, max_handle_z):
    lab = label_image(rgb)
    scene = {"handles": [], "heads": [], "cube": None, "target": None, "ball": None, "shaft": []}
    for pix in blobs(lab, 2, 6):
        pts = pix_points(pix, depth, cam)
        if len(pts) >= 6 and max(p[2] for p in pts) < max_handle_z:
            scene["handles"].append(blob_info(pts))
    for pix in blobs(lab, 3, 10):
        pts = pix_points(pix, depth, cam)
        if len(pts) >= 10:
            scene["heads"].append(blob_info(pts))
    best = None
    for pix in blobs(lab, 1, 8):
        if best is None or len(pix) > len(best):
            best = pix
    if best is not None:
        pts = pix_points(best, depth, cam)
        if len(pts) >= 5:
            scene["cube"] = blob_info(pts)
    allp = []
    for pix in blobs(lab, 5, 2):
        allp.extend(pix_points(pix, depth, cam))
    if len(allp) >= 4:
        mx = med([p[0] for p in allp])
        my = med([p[1] for p in allp])
        near = [p for p in allp if math.hypot(p[0] - mx, p[1] - my) < 0.05]
        if len(near) >= 3:
            scene["target"] = (sum(p[0] for p in near) / len(near), sum(p[1] for p in near) / len(near),
                               max(p[2] for p in near))
    best = None
    for pix in blobs(lab, 4, 8):
        if best is None or len(pix) > len(best):
            best = pix
    if best is not None:
        pts = pix_points(best, depth, cam)
        if len(pts) >= 5:
            scene["ball"] = blob_info(pts)
    sh = []
    for pix in blobs(lab, 6, 1):
        for p in pix_points(pix, depth, cam):
            if p[2] < 0.07:
                sh.append(p)
    scene["shaft"] = sh
    ramp = []
    for pix in blobs(lab, 10, 150):
        for k in range(0, len(pix), 3):
            q = pix[k]
            d = depth[q[0]][q[1]]
            if d > 0.05 and d < 2.5:
                ramp.append(backproject(cam, q[1] + 0.5, q[0] + 0.5, d))
    scene["ramp"] = ramp
    return scene


def ramp_plane(rgb, depth, cam):
    """Least-squares plane z = a x + b y + c over lit ramp-top pixels (label 10, bright), 2 trims."""
    lab = label_image(rgb)
    pts = []
    for pix in blobs(lab, 10, 150):
        for k in range(0, len(pix), 2):
            v, u = pix[k]
            if rgb[v][u][0] < 85:
                continue
            d = depth[v][u]
            if 0.05 < d < 2.5:
                pts.append(backproject(cam, u + 0.5, v + 0.5, d))
    if len(pts) < 30:
        return None
    a = b = c = 0.0
    for it in range(2):
        n = float(len(pts))
        mx = sum(p[0] for p in pts) / n
        my = sum(p[1] for p in pts) / n
        mz = sum(p[2] for p in pts) / n
        sxx = sum((p[0] - mx) ** 2 for p in pts)
        syy = sum((p[1] - my) ** 2 for p in pts)
        sxy = sum((p[0] - mx) * (p[1] - my) for p in pts)
        sxz = sum((p[0] - mx) * (p[2] - mz) for p in pts)
        syz = sum((p[1] - my) * (p[2] - mz) for p in pts)
        det = sxx * syy - sxy * sxy
        if abs(det) < 1e-12:
            return None
        a = (sxz * syy - syz * sxy) / det
        b = (syz * sxx - sxz * sxy) / det
        c = mz - a * mx - b * my
        res = [abs(p[2] - (a * p[0] + b * p[1] + c)) for p in pts]
        srt = sorted(res)
        thr = max(0.004, 3 * srt[len(srt) // 2])
        pts = [p for p, r in zip(pts, res) if r < thr]
        if len(pts) < 30:
            return None
    g = math.hypot(a, b)
    if g < 0.05:
        return None
    return {"a": a, "b": b, "c": c, "tan": g, "grade": math.atan(g), "up": (a / g, b / g), "n": len(pts), "pts": pts}


def plane_z(R, x, y):
    return R["a"] * x + R["b"] * y + R["c"]


def pair_tools(scene):
    handles = scene["handles"]
    heads = [k for k in scene["heads"] if k["zmin"] < 0.08]
    cands = []
    for hi in range(len(handles)):
        hb = handles[hi]
        hx = hb["top"][0]
        hy = hb["top"][1]
        ax = hb["axis"]
        for ki in range(len(heads)):
            kd = heads[ki]
            vx = kd["c"][0] - hx
            vy = kd["c"][1] - hy
            dd = math.hypot(vx, vy)
            if dd < 0.06 or dd > 0.55:
                continue
            cosang = abs(vx * ax[0] + vy * ax[1]) / dd
            if cosang < 0.9:
                continue
            cands.append((cosang, hi, ki, dd))
    cands = sorted(cands, reverse=True)
    used_h = set()
    used_k = set()
    tools = []
    for cosang, hi, ki, dd in cands:
        if hi in used_h or ki in used_k:
            continue
        used_h.add(hi)
        used_k.add(ki)
        hb = handles[hi]
        kd = heads[ki]
        hx = hb["top"][0]
        hy = hb["top"][1]
        rough = math.atan2(kd["c"][1] - hy, kd["c"][0] - hx)
        u = (math.cos(rough), math.sin(rough))
        near = min((p[0] - hx) * u[0] + (p[1] - hy) * u[1] for p in kd["pts"])
        corridor = []
        for p in scene["shaft"]:
            s = (p[0] - hx) * u[0] + (p[1] - hy) * u[1]
            l = -(p[0] - hx) * u[1] + (p[1] - hy) * u[0]
            if 0.035 < s < near - 0.005 and abs(l) < 0.03:
                corridor.append(p)
        hax = math.atan2(hb["axis"][1], hb["axis"][0])
        if math.cos(hax - rough) < 0:
            hax = hax + math.pi
        heading = hax
        src = "handle"
        if len(corridor) >= 8 and dd > 0.17:
            cx, cy, ang = pca_xy(corridor)
            if math.cos(ang - rough) < 0:
                ang = ang + math.pi
            heading = ang
            src = "shaft"
        heading = math.atan2(math.sin(heading), math.cos(heading))
        if dd < 0.17:
            kind = "scoop"
        elif kd["len"] < 0.055:
            kind = "poke"
        else:
            kind = "hook"
        tools.append({"kind": kind, "handle": hb, "head": kd, "heading": heading, "src": src, "dist": dd,
                      "near": near, "cos": cosang, "n_corr": len(corridor)})
    return tools


# ----------------------------------------------------------------------------- classifier

def yaw_of_quat(q):
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return math.atan2(2 * (x * y + w * z), 1 - 2 * (y * y + z * z))


def obs_state(ob):
    try:
        return ob.robot_state
    except Exception:
        pass
    try:
        return ob.state
    except Exception:
        pass
    return None


def classifwysequence(seq, cube0):
    info = {}
    n = len(seq)
    closed = [s[4] < 0.85 for s in seq]
    c0 = None
    for i in range(n - 5):
        if closed[i] and closed[i + 1] and closed[i + 2] and closed[i + 3] and closed[i + 4]:
            c0 = i
            break
    if c0 is None:
        info["reason"] = "no grasp"
        return "unknown", info
    gz = seq[c0][2]
    info["grasp_z"] = round(gz, 3)
    info["grasp_xy"] = (round(seq[c0][0], 3), round(seq[c0][1], 3))
    reopen = None
    for i in range(c0 + 10, n):
        if seq[i][4] > 0.92:
            reopen = i
            break
    info["reopen"] = reopen
    if gz > 0.07:
        return "cue", info
    if reopen is not None:
        return "ball", info
    l0 = None
    for i in range(c0, n):
        if seq[i][2] > gz + 0.1:
            l0 = i
            break
    if l0 is None:
        info["reason"] = "no lift"
        return "poke", info
    best = None
    i = l0
    while i < n:
        if seq[i][2] < gz + 0.045:
            j = i
            while j + 1 < n and seq[j + 1][2] < gz + 0.045:
                j += 1
            disp = math.hypot(seq[j][0] - seq[i][0], seq[j][1] - seq[i][1])
            if best is None or disp > best[2]:
                best = (i, j, disp)
            i = j + 1
        else:
            i += 1
    if best is None:
        info["reason"] = "no low run"
        return "poke", info
    a, b, disp = best
    info["low_run"] = (a, b, round(disp, 3))
    carry = False
    for k in range(b, n):
        if seq[k][2] > gz + 0.1 and closed[k]:
            if math.hypot(seq[k][0] - seq[b][0], seq[k][1] - seq[b][1]) > 0.08:
                carry = True
                break
    info["carry"] = carry
    if carry:
        return "scoop", info
    if cube0 is None or disp < 0.02:
        info["reason"] = "no cube or no displacement"
        return "poke", info
    dx = (seq[b][0] - seq[a][0]) / disp
    dy = (seq[b][1] - seq[a][1]) / disp
    gx = seq[a][0] - cube0[0]
    gy = seq[a][1] - cube0[1]
    gd = math.hypot(gx, gy)
    ahead = (gx * dx + gy * dy) / max(gd, 1e-6)
    info["ahead"] = round(ahead, 3)
    if ahead > 0.4:
        return "hook", info
    return "poke", info


def classifwyvideo():
    video = cam_robomme.get_conditioning_video()
    seq = []
    for ob in video:
        st = obs_state(ob)
        if st is None:
            continue
        p = st.end_effector_poses["primary"]
        g = float(st.gripper_positions["primary"])
        seq.append((float(p.position[0]), float(p.position[1]), float(p.position[2]),
                    yaw_of_quat(p.quaternion_wxyz), g))
    cube0 = None
    try:
        cam, rgb, depth = read_cam(video[0].cameras["front"])
        sc = analyse_scene(rgb, depth, cam, 0.08)
        if sc["cube"] is not None:
            cube0 = sc["cube"]["top"]
    except Exception as exc:
        print("cube0 detection failed", str(exc))
    if len(seq) < 10:
        print("VIDEO: no robot state found; sample:", str(video[0])[-800:])
        return "unknown", {"reason": "no state"}
    target0 = None
    ramp0 = None
    tools0 = []
    try:
        target0 = sc["target"]
        ramp0 = ramp_plane(rgb, depth, cam)
        tools0 = pair_tools(sc)
    except Exception:
        target0 = None
    method, info = classifwysequence(seq, cube0)
    info["frames"] = len(seq)
    info["cube0"] = cube0
    info["target0"] = target0
    info["ramp0"] = ramp0
    info["tools0"] = tools0
    vmax = 0.0
    c0 = None
    for i in range(len(seq)):
        if seq[i][4] < 0.85:
            c0 = i
            break
    if c0 is not None:
        for i in range(c0, len(seq) - 1):
            if seq[i][4] < 0.85 and seq[i + 1][4] < 0.85:
                v = math.hypot(seq[i + 1][0] - seq[i][0], seq[i + 1][1] - seq[i][1]) / 0.05
                if v > vmax:
                    vmax = v
    info["vmax"] = vmax
    info["seq"] = seq
    return method, info


# ----------------------------------------------------------------------------- motion helpers
# The native controller tracks a TCP target per tick (its own redundancy resolution), so joint-space
# convergence checks never settle. We servo ourselves: per-tick Cartesian interpolation, PyRoki IK
# per waypoint, one step() per tick, convergence measured on the TCP.

RS0 = get_robot_state()
BASE = RS0.base_frame
EMB = RS0.embodiment
cmd = {"x": 0.0, "y": 0.0, "z": 0.0, "yaw": 0.0, "pitch": 0.0}
ctl = {"g": 1.0, "q": None, "ticks": 0, "emb_kw": True, "ik_printed": False}


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def qmul(a, b):
    return (a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
            a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
            a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
            a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0])


def quat_rpy(roll, pitch, yaw):
    qx = (math.cos(roll / 2.0), math.sin(roll / 2.0), 0.0, 0.0)
    qy = (math.cos(pitch / 2.0), 0.0, math.sin(pitch / 2.0), 0.0)
    qz = (math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0))
    return qmul(qz, qmul(qy, qx))


def pose_of(x, y, z, yaw, pitch=0.0):
    return Pose((x, y, z), quat_rpy(math.pi, pitch, yaw), BASE)


def joints_of(r):
    v = None
    try:
        v = r.joint_positions
    except Exception:
        v = None
    if v is None:
        try:
            v = r.solution
        except Exception:
            v = None
    if v is None:
        try:
            v = r.joints
        except Exception:
            v = None
    if v is None:
        return None
    try:
        v = v["primary"]
    except Exception:
        pass
    return [float(x) for x in v]


def ik_q(x, y, z, yaw, pitch=0.0, seeded=True):
    pose = pose_of(x, y, z, yaw, pitch)
    r = None
    try:
        if seeded and ctl["q"] is not None:
            r = solve_ik(pose, seed_joints=ctl["q"])
        else:
            r = solve_ik(pose)
    except Exception as exc:
        print("solve_ik error", str(exc)[:200])
        r = None
    if r is None or not r.ok:
        if seeded and ctl["q"] is not None:
            return ik_q(x, y, z, yaw, pitch, False)
        return None
    q = joints_of(r)
    if q is None and not ctl["ik_printed"]:
        print("IKResult without joints?", str(r)[:600])
        ctl["ik_printed"] = True
    return q


def ik_ok(x, y, z, yaw, pitch=0.0):
    try:
        r = solve_ik(pose_of(x, y, z, yaw, pitch))
        if not r.ok:
            return False
        q = joints_of(r)
        if q is None:
            return True
        return abs(q[6]) < 2.45 and abs(q[0]) < 2.6
    except Exception:
        return False


def tick(q):
    act = None
    if ctl["emb_kw"]:
        try:
            act = RobotAction(arms={"primary": ArmCommand("joint_position", q, gripper_position=ctl["g"], embodiment=EMB)})
        except Exception:
            ctl["emb_kw"] = False
            act = None
    if act is None:
        act = RobotAction(arms={"primary": ArmCommand("joint_position", q, gripper_position=ctl["g"])})
    res = step(act)
    ctl["q"] = q
    ctl["ticks"] += 1
    return res


def measured():
    st = get_robot_state()
    p = st.end_effector_poses["primary"]
    return float(p.position[0]), float(p.position[1]), float(p.position[2]), yaw_of_quat(p.quaternion_wxyz)


def sync_cmd():
    x, y, z, yaw = measured()
    cmd["x"] = x
    cmd["y"] = y
    cmd["z"] = z
    cmd["yaw"] = yaw
    cmd["pitch"] = 0.0
    ctl["q"] = [float(v) for v in get_robot_state().joint_positions["primary"]]


def servo(x, y, z, yaw, pitch=0.0, lin=0.008, ang=0.05, settle=6, tol=0.004):
    x0, y0, z0, w0, p0 = cmd["x"], cmd["y"], cmd["z"], cmd["yaw"], cmd["pitch"]
    dyaw = wrap(yaw - w0)
    dp = pitch - p0
    dist = math.sqrt((x - x0) ** 2 + (y - y0) ** 2 + (z - z0) ** 2)
    n = int(max(1, math.ceil(max(dist / lin, abs(dyaw) / ang, abs(dp) / ang))))
    q = None
    fails = 0
    for i in range(1, n + 1):
        f = i / float(n)
        qi = ik_q(x0 + f * (x - x0), y0 + f * (y - y0), z0 + f * (z - z0), w0 + f * dyaw, p0 + f * dp)
        if qi is None:
            fails += 1
            continue
        q = qi
        tick(q)
    cmd["x"] = x
    cmd["y"] = y
    cmd["z"] = z
    cmd["yaw"] = wrap(w0 + dyaw)
    cmd["pitch"] = pitch
    if q is None:
        print("servo: no IK along path to", round(x, 3), round(y, 3), round(z, 3), round(yaw, 2))
        return False
    err = 1.0
    for k in range(settle):
        mx, my, mz, myaw = measured()
        err = math.sqrt((mx - x) ** 2 + (my - y) ** 2 + (mz - z) ** 2)
        if err < tol:
            break
        tick(q)
    if fails:
        print("servo: %d IK failures on path" % fails)
    return err < 3 * tol


def linear(x, y, z, yaw, lin, pitch=0.0):
    return servo(x, y, z, yaw, pitch, lin, 0.06, 8, 0.004)


def steps_left():
    try:
        md = get_task_context().metadata
        return int(md["episode_steps_remaining"])
    except Exception:
        return 1500 - ctl["ticks"]


def observe_front():
    obs = get_observation()
    return read_cam(obs.cameras["front"])


def look(max_handle_z):
    cam, rgb, depth = observe_front()
    return analyse_scene(rgb, depth, cam, max_handle_z)


def cube_xy(scene):
    if scene["cube"] is None:
        return None
    t = scene["cube"]["top"]
    return (t[0], t[1], t[2])


def hold(nsteps):
    if ctl["q"] is None:
        return
    for k in range(nsteps):
        tick(ctl["q"])


# ----------------------------------------------------------------------------- tool grasp

Z_TRANSIT = 0.25


def grasp_tool(tool, psi):
    hb = tool["handle"]
    hx, hy, htop = hb["top"]
    gz = max(htop - 0.009, 0.010)
    open_gripper()
    ctl["g"] = 1.0
    sync_cmd()
    linear(cmd["x"], cmd["y"], Z_TRANSIT, cmd["yaw"], 0.012)
    linear(hx, hy, Z_TRANSIT, psi, 0.012)
    linear(hx, hy, gz + 0.05, psi, 0.008)
    linear(hx, hy, gz, psi, 0.004)
    hold(3)
    g = close_gripper()
    ctl["g"] = 0.0
    print("close_gripper", g.ok, str(g.status), "grip", round(float(get_robot_state().gripper_positions["primary"]), 3), "ticks", ctl["ticks"])
    hold(2)
    linear(hx, hy, gz + 0.03, psi, 0.004)
    linear(hx, hy, Z_TRANSIT, psi, 0.008)
    return gz


def refine_head(tool, psi, delta, gz_grasp):
    """After lifting, re-observe the pink head in the gripper frame. Returns list of (s, l, dz)."""
    st = get_robot_state()
    p = st.end_effector_poses["primary"]
    gx, gy, gzc = float(p.position[0]), float(p.position[1]), float(p.position[2])
    yaw = yaw_of_quat(p.quaternion_wxyz)
    H = yaw + delta
    u = (math.cos(H), math.sin(H))
    nrm = (-u[1], u[0])
    cam, rgb, depth = observe_front()
    lab = label_image(rgb)
    hx, hy = tool["handle"]["top"][0], tool["handle"]["top"][1]
    # predicted head centre in world from the pre-grasp geometry
    hc = tool["head"]["c"]
    s0 = (hc[0] - hx) * math.cos(tool["heading"]) + (hc[1] - hy) * math.sin(tool["heading"])
    l0 = -(hc[0] - hx) * math.sin(tool["heading"]) + (hc[1] - hy) * math.cos(tool["heading"])
    px = gx + s0 * u[0] + l0 * nrm[0]
    py = gy + s0 * u[1] + l0 * nrm[1]
    best = None
    for pix in blobs(lab, 3, 3):
        pts = pix_points(pix, depth, cam)
        if len(pts) < 3:
            continue
        mz = med([q[2] for q in pts])
        if mz < gzc - 0.08:
            continue
        cx = med([q[0] for q in pts])
        cy = med([q[1] for q in pts])
        dd = math.hypot(cx - px, cy - py)
        if dd < 0.1 and (best is None or dd < best[0]):
            best = (dd, pts)
    if best is None:
        print("refine_head: head not found near prediction", round(px, 3), round(py, 3))
        return None
    out = []
    for q in best[1]:
        out.append(((q[0] - gx) * u[0] + (q[1] - gy) * u[1], -(q[0] - gx) * u[1] + (q[1] - gy) * u[0], q[2] - gzc))
    print("refine_head: found", len(out), "pts, offset from prediction", round(best[0], 3))
    return out


def head_local_from_scene(tool):
    hx, hy = tool["handle"]["top"][0], tool["handle"]["top"][1]
    H = tool["heading"]
    u = (math.cos(H), math.sin(H))
    out = []
    for q in tool["head"]["pts"]:
        out.append(((q[0] - hx) * u[0] + (q[1] - hy) * u[1], -(q[0] - hx) * u[1] + (q[1] - hy) * u[0], q[2]))
    return out


# ----------------------------------------------------------------------------- obstacles

def seg_dist(px, py, ax, ay, bx, by):
    vx, vy = bx - ax, by - ay
    L2 = vx * vx + vy * vy
    t = 0.0 if L2 < 1e-12 else max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / L2))
    return math.hypot(px - ax - t * vx, py - ay - t * vy)


def obstacles_for(scene, tools, held):
    """Points the held tool must not sweep through: ramp, ball, other tools (handle, head, shaft)."""
    obs = [(p[0], p[1], 0.01) for p in scene.get("ramp", []) if p[2] > 0.02]
    if scene.get("ball") is not None:
        b = scene["ball"]["c"]
        obs.append((b[0], b[1], 0.045))
    for t in tools:
        if t is held:
            continue
        hx, hy = t["handle"]["top"][0], t["handle"]["top"][1]
        kx, ky = t["head"]["c"][0], t["head"]["c"][1]
        for p in t["handle"]["pts"][::2]:
            obs.append((p[0], p[1], 0.022))
        for p in t["head"]["pts"][::2]:
            obs.append((p[0], p[1], 0.022))
        for p in scene["shaft"][::2]:
            if seg_dist(p[0], p[1], hx, hy, kx, ky) < 0.012:
                obs.append((p[0], p[1], 0.018))
    return obs


def footprint_clear(gx, gy, H, s_tip, lat_lo, lat_hi, obs, extra=0.0):
    """Held tool footprint (gripper at g, tool axis H): shaft segment from the handle back end to the
    tip plus a lateral band [lat_lo, lat_hi] over the head; returns min clearance minus required."""
    u = (math.cos(H), math.sin(H))
    nrm = (-u[1], u[0])
    worst = 1.0
    for (ox, oy, mg) in obs:
        dx, dy = ox - gx, oy - gy
        s = dx * u[0] + dy * u[1]
        l = dx * nrm[0] + dy * nrm[1]
        if s < -0.06 or s > s_tip + 0.06:
            continue
        # gripper / hand body
        dg = math.hypot(dx, dy) - (0.05 + extra)
        # shaft line
        sc = max(-0.035, min(s_tip, s))
        ds = math.hypot(s - sc, l) - mg
        # head band
        if s_tip - 0.10 < s < s_tip + 0.02:
            lc = max(lat_lo, min(lat_hi, l))
            ds = min(ds, math.hypot(s - max(s_tip - 0.10, min(s_tip, s)), l - lc) - mg)
        worst = min(worst, dg, ds)
    return worst


# ----------------------------------------------------------------------------- poke

def run_poke(scene, tool):
    cube = cube_xy(scene)
    T = scene["target"]
    hb = tool["handle"]
    hx, hy, htop = hb["top"]
    h0 = tool["heading"]
    loc = head_local_from_scene(tool)
    ss = sorted(q[0] for q in loc)
    L = 0.5 * (ss[0] + ss[-1])
    r_tip = max(0.010, min(0.025, 0.5 * (ss[-1] - ss[0])))
    lat = med([q[1] for q in loc])
    half = max(0.015, min(0.03, cube[2] / 2.0))
    gz = max(htop - 0.009, 0.010)
    zp = gz + 0.004
    print("POKE tool L", round(L, 3), "r_tip", round(r_tip, 3), "lat", round(lat, 3), "half", round(half, 3))

    def plan(C, delta):
        ex = T[0] - C[0]
        ey = T[1] - C[1]
        D = math.hypot(ex, ey)
        d = (ex / D, ey / D)
        th = math.atan2(d[1], d[0])
        tip_s = (C[0] - d[0] * (half + r_tip + 0.015), C[1] - d[1] * (half + r_tip + 0.015))
        tip_e = (T[0] - d[0] * (half + r_tip - 0.002), T[1] - d[1] * (half + r_tip - 0.002))
        for k in (0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6, 7, -7, 8, -8, 9, -9):
            H = th + k * math.radians(10)
            u = (math.cos(H), math.sin(H))
            nrm = (-u[1], u[0])
            gs = (tip_s[0] - L * u[0] - lat * nrm[0], tip_s[1] - L * u[1] - lat * nrm[1])
            ge = (tip_e[0] - L * u[0] - lat * nrm[0], tip_e[1] - L * u[1] - lat * nrm[1])
            rs = math.hypot(gs[0], gs[1])
            re = math.hypot(ge[0], ge[1])
            if rs < 0.2 or rs > 0.84 or re < 0.2 or re > 0.84:
                continue
            clr = min(footprint_clear(gs[0] + (ge[0] - gs[0]) * fr, gs[1] + (ge[1] - gs[1]) * fr, H, L + r_tip,
                                      lat - r_tip, lat + r_tip, OBST) for fr in (0.0, 0.25, 0.5, 0.75, 1.0))
            if clr < 0.0:
                continue
            psi = wrap(H - delta)
            if ik_ok(gs[0], gs[1], zp, psi) and ik_ok(ge[0], ge[1], zp, psi) and ik_ok(gs[0], gs[1], Z_TRANSIT, psi):
                return {"H": H, "psi": psi, "gs": gs, "ge": ge, "d": d, "D": D, "k": k, "clr": clr}
        return None

    OBST = obstacles_for(scene, TOOLS, tool)
    print("POKE obstacles", len(OBST), "ramp pts", len(scene.get("ramp", [])))
    choice = None
    for delta in (0.0, math.pi):
        psi_g = wrap(h0 - delta)
        if not ik_ok(hx, hy, gz, psi_g):
            continue
        pl = plan(cube, delta)
        if pl is None:
            continue
        cost = abs(pl["k"]) + 0.5 * abs(psi_g) + 0.5 * abs(pl["psi"])
        if choice is None or cost < choice[0]:
            choice = (cost, delta, psi_g, pl)
    if choice is None:
        raise ValueError("poke: no feasible grasp/push plan")
    cost, delta, psi_g, pl = choice
    print("POKE plan delta", round(delta, 2), "psi_g", round(psi_g, 2), "H", round(math.degrees(pl["H"]), 1), "k", pl["k"], "D", round(pl["D"], 3), "clear", round(pl["clr"], 3))
    report["poke_plan"] = {"delta": delta, "psi_g": psi_g, "H": pl["H"], "D": pl["D"]}

    gz = grasp_tool(tool, psi_g)
    ref = refine_head(tool, psi_g, delta, gz)
    if ref is not None and len(ref) >= 6:
        rs = sorted(q[0] for q in ref)
        L2 = 0.5 * (rs[0] + rs[-1])
        lat2 = med([q[1] for q in ref])
        dz = max(q[2] for q in ref)
        print("POKE refine L", round(L2, 3), "lat", round(lat2, 3), "head top dz", round(dz, 3))
        if abs(L2 - L) < 0.05 and abs(lat2) < 0.04:
            L = L2
            lat = lat2
    # positioning + pushing loop
    last_d = [None]
    for it in range(5):
        sc = look(0.08)
        C = cube_xy(sc)
        if C is None:
            print("poke: cube not visible on iteration", it)
            break
        err = math.hypot(T[0] - C[0], T[1] - C[1])
        print("POKE iter", it, "cube", round(C[0], 3), round(C[1], 3), "err", round(err, 4))
        if err < 0.007:
            break
        pl = plan(C, delta)
        if pl is None:
            print("poke: replanning failed")
            break
        # current tip position
        u = (math.cos(cmd["yaw"] + delta), math.sin(cmd["yaw"] + delta))
        nrm = (-u[1], u[0])
        tipx = cmd["x"] + L * u[0] + lat * nrm[0]
        tipy = cmd["y"] + L * u[1] + lat * nrm[1]
        d = pl["d"]
        want_tip = (C[0] - d[0] * (half + r_tip + 0.004), C[1] - d[1] * (half + r_tip + 0.004))
        contact = (it > 0 and cmd["z"] < zp + 0.01 and math.hypot(tipx - want_tip[0], tipy - want_tip[1]) < 0.012
                   and abs(wrap(pl["psi"] - cmd["yaw"])) < 0.35)
        if not contact:
            if cmd["z"] < zp + 0.02:
                bd = last_d[0] if last_d[0] is not None else u
                linear(cmd["x"] - 0.02 * bd[0], cmd["y"] - 0.02 * bd[1], cmd["z"], cmd["yaw"], 0.004)
                linear(cmd["x"], cmd["y"], zp + 0.13, cmd["yaw"], 0.008)
            linear(pl["gs"][0], pl["gs"][1], max(cmd["z"], zp + 0.13), pl["psi"], 0.01)
            linear(pl["gs"][0], pl["gs"][1], zp + 0.03, pl["psi"], 0.008)
            linear(pl["gs"][0], pl["gs"][1], zp, pl["psi"], 0.004)
            sx, sy = pl["gs"]
        else:
            sx, sy = cmd["x"], cmd["y"]
        ex, ey = pl["ge"][0] - sx, pl["ge"][1] - sy
        total = math.hypot(ex, ey)
        frac = 1.0
        if it == 0 and pl["D"] > 0.06:
            frac = 0.7
        tx = sx + ex * frac
        ty = sy + ey * frac
        linear(tx, ty, zp, pl["psi"], 0.004)
        last_d[0] = d
        if steps_left() < 160:
            print("poke: step budget low, stopping pushes")
            break
    # retract
    u = last_d[0] if last_d[0] is not None else (math.cos(cmd["yaw"] + delta), math.sin(cmd["yaw"] + delta))
    linear(cmd["x"] - 0.03 * u[0], cmd["y"] - 0.03 * u[1], cmd["z"], cmd["yaw"], 0.004)
    linear(cmd["x"], cmd["y"], cmd["z"] + 0.08, cmd["yaw"], 0.008)


# ----------------------------------------------------------------------------- hook

def run_hook(scene, tool):
    cube = cube_xy(scene)
    T = scene["target"]
    hb = tool["handle"]
    hx, hy, htop = hb["top"]
    h0 = tool["heading"]
    half = max(0.015, min(0.03, cube[2] / 2.0))
    gz = max(htop - 0.009, 0.010)
    zp = gz + 0.004

    def geom(loc):
        smax = max(q[0] for q in loc)
        bar = [q for q in loc if q[0] >= smax - 0.018]
        lmin = min(q[1] for q in bar)
        lmax = max(q[1] for q in bar)
        side = 1.0 if (lmax + lmin) > 0 else -1.0
        lmid = 0.5 * (lmin + lmax)
        rets = [q for q in loc if q[0] < smax - 0.025]
        near_r = [q[1] for q in rets if (q[1] - lmid) * side < 0]
        far_r = [q[1] for q in rets if (q[1] - lmid) * side > 0]
        if len(near_r) >= 3 and len(far_r) >= 3:
            lc = 0.5 * (med(near_r) + med(far_r))
        else:
            lc = lmid
        mids = [q[0] for q in bar if abs(q[1] - lc) < 0.015]
        if len(mids) >= 3:
            s_in = min(mids)
        else:
            s_in = smax - 0.015
        return {"smax": smax, "s_in": s_in, "lc": lc, "lmin": lmin, "lmax": lmax}

    gm = geom(head_local_from_scene(tool))
    print("HOOK geom (scene)", {k: round(v, 3) for k, v in gm.items()})

    def plan(C, delta, g):
        ex = T[0] - C[0]
        ey = T[1] - C[1]
        D = math.hypot(ex, ey)
        d = (ex / D, ey / D)
        th = math.atan2(d[1], d[0])
        sc_ = g["s_in"] - half - 0.010
        for k in (0, 1, -1, 2, -2, 3, -3, 4, -4):
            H = th + math.pi + k * math.radians(8)
            u = (math.cos(H), math.sin(H))
            nrm = (-u[1], u[0])
            gs = (C[0] - sc_ * u[0] - g["lc"] * nrm[0], C[1] - sc_ * u[1] - g["lc"] * nrm[1])
            ge = (gs[0] + d[0] * (D + 0.010), gs[1] + d[1] * (D + 0.010))
            rs = math.hypot(gs[0], gs[1])
            re = math.hypot(ge[0], ge[1])
            if rs < 0.2 or rs > 0.84 or re < 0.2 or re > 0.84:
                continue
            clr = min(footprint_clear(gs[0] + (ge[0] - gs[0]) * fr, gs[1] + (ge[1] - gs[1]) * fr, H, g["smax"],
                                      g["lmin"], g["lmax"], OBST) for fr in (0.0, 0.25, 0.5, 0.75, 1.0))
            if clr < 0.0:
                continue
            psi = wrap(H - delta)
            if ik_ok(gs[0], gs[1], zp, psi) and ik_ok(ge[0], ge[1], zp, psi) and ik_ok(gs[0], gs[1], Z_TRANSIT, psi):
                return {"H": H, "psi": psi, "gs": gs, "ge": ge, "d": d, "D": D, "k": k, "clr": clr}
        return None

    OBST = obstacles_for(scene, TOOLS, tool)
    print("HOOK obstacles", len(OBST), "ramp pts", len(scene.get("ramp", [])))
    choice = None
    for delta in (0.0, math.pi):
        psi_g = wrap(h0 - delta)
        if not ik_ok(hx, hy, gz, psi_g):
            continue
        pl = plan(cube, delta, gm)
        if pl is None:
            continue
        cost = abs(pl["k"]) + 0.5 * abs(psi_g) + 0.5 * abs(pl["psi"])
        if choice is None or cost < choice[0]:
            choice = (cost, delta, psi_g, pl)
    if choice is None:
        raise ValueError("hook: no feasible grasp/pull plan")
    cost, delta, psi_g, pl = choice
    print("HOOK plan delta", round(delta, 2), "psi_g", round(psi_g, 2), "H", round(math.degrees(pl["H"]), 1), "D", round(pl["D"], 3))
    gz = grasp_tool(tool, psi_g)
    ref = refine_head(tool, psi_g, delta, gz)
    if ref is not None and len(ref) >= 15:
        g2 = geom(ref)
        print("HOOK geom (refined)", {k: round(v, 3) for k, v in g2.items()})
        if abs(g2["s_in"] - gm["s_in"]) < 0.04 and abs(g2["lc"] - gm["lc"]) < 0.03:
            gm = g2
    for it in range(3):
        sc = look(0.08)
        C = cube_xy(sc)
        if C is None:
            print("hook: cube not visible", it)
            break
        err = math.hypot(T[0] - C[0], T[1] - C[1])
        print("HOOK iter", it, "cube", round(C[0], 3), round(C[1], 3), "err", round(err, 4))
        if err < 0.008:
            break
        pl = plan(C, delta, gm)
        if pl is None:
            print("hook: replanning failed")
            break
        if cmd["z"] < zp + 0.02:
            linear(cmd["x"], cmd["y"], zp + 0.13, cmd["yaw"], 0.008)
        linear(pl["gs"][0], pl["gs"][1], max(cmd["z"], zp + 0.13), pl["psi"], 0.01)
        linear(pl["gs"][0], pl["gs"][1], zp + 0.03, pl["psi"], 0.008)
        linear(pl["gs"][0], pl["gs"][1], zp, pl["psi"], 0.004)
        linear(pl["ge"][0], pl["ge"][1], zp, pl["psi"], 0.004)
    linear(cmd["x"], cmd["y"], cmd["z"] + 0.08, cmd["yaw"], 0.008)



# ----------------------------------------------------------------------------- cue

def find_cue(rgb, depth, cam):
    """Cue = vertical slate post (grasped) on a stick through a low slate pivot stand.
    The post shows two side faces: the shaded one (label 7) and the lit one (label 9, tall)."""
    lab = label_image(rgb)
    butt = None
    for pix in blobs(lab, 7, 8):
        pts = pix_points(pix, depth, cam)
        if len(pts) >= 8 and (butt is None or len(pts) > len(butt)):
            butt = pts
    stand = []
    lit = []
    for pix in blobs(lab, 9, 3):
        pts = pix_points(pix, depth, cam)
        if not pts:
            continue
        if max(q[2] for q in pts) < 0.07:
            stand.extend(pts)
        else:
            lit.append(pts)
    wood = []
    for pix in blobs(lab, 8, 3):
        wood.extend(pix_points(pix, depth, cam))
    return butt, stand, wood, lit


def cue_line(wood, ref):
    """Line of the wooden cue shaft: centroid + unit direction pointing away from ref (the post)."""
    pts = [q for q in wood if q[2] < 0.06 and math.hypot(q[0] - ref[0], q[1] - ref[1]) < 0.45]
    if len(pts) < 12:
        return None
    wx, wy, ang = pca_xy(pts)
    u = (math.cos(ang), math.sin(ang))
    if (wx - ref[0]) * u[0] + (wy - ref[1]) * u[1] < 0:
        u = (-u[0], -u[1])
    return (wx, wy, u)


def line_isect(l0, l1):
    (x0, y0, u0), (x1, y1, u1) = l0, l1
    den = u0[0] * u1[1] - u0[1] * u1[0]
    if abs(den) < 1e-6:
        return None
    t = ((x1 - x0) * u1[1] - (y1 - y0) * u1[0]) / den
    return (x0 + t * u0[0], y0 + t * u0[1])


def watch_reset(nsteps):
    """Hold the current command; report True if the robot is suddenly far from it (scene reset)."""
    for k in range(nsteps):
        tick(ctl["q"])
        mx, my, mz, myaw = measured()
        if math.sqrt((mx - cmd["x"]) ** 2 + (my - cmd["y"]) ** 2 + (mz - cmd["z"]) ** 2) > 0.08:
            return True
    return False


CUE_SPEED_EXP = 0.56  # strike speed ~ travel^0.56 (sliding friction: travel grows ~ v^1.8)


def run_cue(scene, info, v_override=None):
    C = cube_xy(scene)
    T = scene["target"]
    cam, rgb, depth = observe_front()
    butt, stand, wood, lit = find_cue(rgb, depth, cam)
    if butt is None:
        raise ValueError("cue butt not found")
    zmax = max(p[2] for p in butt)
    bx = med([p[0] for p in butt])
    by = med([p[1] for p in butt])
    # lit face of the same post (tall label-9 blob next to the shaded face)
    face2 = None
    for pts in lit:
        lx = med([q[0] for q in pts])
        ly = med([q[1] for q in pts])
        hp = [q for q in pts if q[2] > 0.5 * zmax]
        if len(hp) >= 5 and math.hypot(lx - bx, ly - by) < 0.04:
            if face2 is None or len(hp) > len(face2):
                face2 = hp
    if face2 is not None:
        cx = 0.5 * (bx + med([q[0] for q in face2]))
        cy = 0.5 * (by + med([q[1] for q in face2]))
        zmax = max(zmax, max(q[2] for q in face2))
    else:
        cx, cy = bx, by
    # visible faces are biased toward the camera: shift slightly away from it
    camx, camy = cam["t"][0], cam["t"][1]
    vd = math.hypot(cx - camx, cy - camy)
    cx += 0.005 * (cx - camx) / vd
    cy += 0.005 * (cy - camy) / vd
    L0 = cue_line(wood, (cx, cy))
    near_stand = [p for p in stand if 0.03 < math.hypot(p[0] - cx, p[1] - cy) < 0.14]
    if len(near_stand) >= 5:
        sx_ = med([p[0] for p in near_stand])
        sy_ = med([p[1] for p in near_stand])
    elif L0 is not None:
        sx_, sy_ = cx + 0.08 * L0[2][0], cy + 0.08 * L0[2][1]
    else:
        raise ValueError("cue pivot stand not found")
    if L0 is not None:
        # pivot lies on the cue line: project the stand centre onto it
        u0 = L0[2]
        t = (sx_ - L0[0]) * u0[0] + (sy_ - L0[1]) * u0[1]
        px, py = L0[0] + t * u0[0], L0[1] + t * u0[1]
    else:
        px, py = sx_, sy_
    th_c = math.atan2(py - cy, px - cx)  # cue forward direction (post -> pivot)
    gx, gy = cx, cy
    gz = max(zmax - 0.024, 0.03)
    r = math.hypot(px - gx, py - gy)
    th_aim = math.atan2(C[1] - py, C[0] - px)
    th_t = math.atan2(T[1] - C[1], T[0] - C[0])
    print("CUE post", round(cx, 3), round(cy, 3), round(zmax, 3), "lit face", face2 is not None, "stand", round(sx_, 3), round(sy_, 3),
          "line", L0 is not None and round(math.degrees(math.atan2(L0[2][1], L0[2][0])), 1), "pivot", round(px, 3), round(py, 3),
          "r", round(r, 3), "th_c", round(math.degrees(th_c), 1), "aim", round(math.degrees(th_aim), 1), "cube->target", round(math.degrees(th_t), 1))
    # strike speed from the demonstration (same cube mass and surface within an episode)
    D_exec = math.hypot(T[0] - C[0], T[1] - C[1])
    D_demo = None
    if info.get("cube0") is not None and info.get("target0") is not None:
        D_demo = math.hypot(info["target0"][0] - info["cube0"][0], info["target0"][1] - info["cube0"][1])
    v_demo = info.get("vmax", 0.0)
    if D_demo is not None and D_demo > 0.05 and v_demo > 0.1:
        v_des = v_demo * (D_exec / D_demo) ** CUE_SPEED_EXP
    else:
        v_des = 0.6
    if v_override is not None:
        v_des = v_override
    v_des = max(0.25, min(1.0, v_des))
    print("CUE D_exec", round(D_exec, 3), "D_demo", D_demo and round(D_demo, 3), "v_demo", round(v_demo, 3), "v_des", round(v_des, 3))
    report["cue"] = {"D_exec": D_exec, "D_demo": D_demo, "v_demo": v_demo, "v_des": v_des, "r": r}
    choice = None
    for delta in (0.0, math.pi):
        psi = wrap(th_c + math.pi - delta)  # gripper x axis along pivot -> post when delta == 0
        ok1 = ik_ok(gx, gy, gz, psi)
        ga = (px - r * math.cos(th_aim), py - r * math.sin(th_aim))
        psi_a = wrap(th_aim + math.pi - delta)
        ok2 = ik_ok(ga[0], ga[1], gz, psi_a)
        if ok1 and ok2:
            choice = (delta, psi)
            break
    if choice is None:
        raise ValueError("cue: no feasible grip")
    delta, psi = choice
    open_gripper()
    ctl["g"] = 1.0
    sync_cmd()
    linear(cmd["x"], cmd["y"], max(cmd["z"], gz + 0.12), cmd["yaw"], 0.012)
    linear(gx, gy, gz + 0.12, psi, 0.012)
    linear(gx, gy, gz + 0.03, psi, 0.006)
    linear(gx, gy, gz, psi, 0.003)
    hold(3)
    g = close_gripper()
    ctl["g"] = 0.0
    gpos = float(get_robot_state().gripper_positions["primary"])
    print("cue close", g.ok, str(g.status), "grip", round(gpos, 3))
    report["cue_grip"] = round(gpos, 3)
    hold(3)

    def swing(a_from, a_to, rr, step_deg):
        dth = wrap(a_to - a_from)
        n = int(max(1, math.ceil(abs(dth) / math.radians(step_deg))))
        for i in range(1, n + 1):
            a = a_from + dth * i / float(n)
            servo(px - rr * math.cos(a), py - rr * math.sin(a), gz, wrap(a + math.pi - delta), 0.0, 0.004, 0.03, 0, 0.004)

    swing(th_c, th_aim, r, 1.5)
    hold(10)
    th_cmd = th_aim
    # closed-loop aim on the observed cue shaft line
    Lprev = L0
    for it in range(3):
        cam, rgb, depth = observe_front()
        sc = analyse_scene(rgb, depth, cam, 0.08)
        C2 = cube_xy(sc)
        if C2 is not None and math.hypot(C2[0] - C[0], C2[1] - C[1]) < 0.03:
            C = C2
        cue_parts = find_cue(rgb, depth, cam)
        L1 = cue_line(cue_parts[2], (cmd["x"], cmd["y"]))
        if L1 is None:
            print("CUE aim: shaft not visible")
            break
        if Lprev is not None:
            ang = abs(wrap(math.atan2(L1[2][1], L1[2][0]) - math.atan2(Lprev[2][1], Lprev[2][0])))
            if ang > math.radians(8):
                P = line_isect(Lprev, L1)
                if P is not None and math.hypot(P[0] - px, P[1] - py) < 0.04:
                    print("CUE pivot refined", round(P[0], 3), round(P[1], 3), "from", round(px, 3), round(py, 3))
                    px, py = P
        phi = math.atan2(L1[2][1], L1[2][0])
        th_aim = math.atan2(C[1] - py, C[0] - px)
        err = wrap(th_aim - phi)
        print("CUE aim it", it, "shaft", round(math.degrees(phi), 1), "want", round(math.degrees(th_aim), 1), "err", round(math.degrees(err), 2))
        if abs(err) < math.radians(0.6):
            break
        if abs(err) > math.radians(10):
            print("CUE aim: implausible shaft error, keeping commanded aim")
            break
        # rotate the commanded post about the pivot by the observed error
        rr = math.hypot(cmd["x"] - px, cmd["y"] - py)
        a_now = math.atan2(py - cmd["y"], px - cmd["x"])
        swing(a_now, a_now + err, rr, 1.0)
        th_cmd = a_now + err
        hold(8)
        Lprev = L1
    # strike along the cue: post -> pivot direction
    rr = math.hypot(cmd["x"] - px, cmd["y"] - py)
    a_now = math.atan2(py - cmd["y"], px - cmd["x"])
    s_len = max(rr + 0.015, 0.06)
    u = (math.cos(a_now), math.sin(a_now))
    sx, sy = cmd["x"], cmd["y"]
    kap = (v_des / 0.61) * (0.089 / max(s_len, 0.03))
    prof = [min(0.61 * kap, 1.3), min(0.96 * kap, 1.3), min(1.29 * kap, 1.32), 1.10, 1.0, 1.0, 1.0, 1.0]
    yaw_s = wrap(a_now + math.pi - delta)
    qs = []
    for fr in prof:
        q = ik_q(sx + u[0] * s_len * fr, sy + u[1] * s_len * fr, gz, yaw_s)
        if q is None:
            break
        qs.append(q)
    print("CUE strike dir", round(math.degrees(a_now), 1), "stroke", round(s_len, 3), "kappa", round(kap, 3), "profile", [round(v, 2) for v in prof], "ik", len(qs))
    for q in qs:
        tick(q)
    cmd["x"] = sx + u[0] * s_len
    cmd["y"] = sy + u[1] * s_len
    # watch the outcome: cube rest position, and whether the scene gets reset for another try
    rest = None
    if not watch_reset(10):
        sc = look(0.08)
        rest = cube_xy(sc)
        if not watch_reset(4):
            sc = look(0.08)
            if cube_xy(sc) is not None:
                rest = cube_xy(sc)
            reset = watch_reset(40)
        else:
            reset = True
    else:
        reset = True
    print("CUE outcome rest", rest and [round(v, 3) for v in rest], "reset", reset)
    return {"reset": reset, "C0": C, "rest": rest, "v": v_des, "u": u, "T": T}

# ----------------------------------------------------------------------------- ball

BALL_MU = 0.27     # effective ramp loss coefficient in the release-energy model (generic physics constant)
BALL_K = 0.12      # lateral aim: fraction of the target's side offset to place the cube off the ball line


def ball_energy(R, P, S):
    """Release-energy per unit flat travel: (h - mu*s_h) cos^2(grade) / S."""
    h = plane_z(R, P[0], P[1])
    sh = h / R["tan"]
    return (h - BALL_MU * sh) * math.cos(R["grade"]) ** 2 / max(S, 0.05)


def run_ball(scene, info):
    C = cube_xy(scene)
    T = scene["target"]
    cam, rgb, depth = observe_front()
    R = ramp_plane(rgb, depth, cam)
    if R is None:
        raise ValueError("ball: ramp not found")
    if scene["ball"] is None:
        raise ValueError("ball: ball not found")
    up = R["up"]
    nrm = (-up[1], up[0])
    th = R["grade"]
    # demo calibration: release point of the demonstration relative to its ramp and target
    e_ref = None
    seq = info.get("seq")
    R0 = info.get("ramp0")
    if seq is not None and R0 is not None and info.get("reopen") is not None and info.get("target0") is not None:
        rel = seq[max(0, info["reopen"] - 4)]
        T0 = info["target0"]
        S0 = -plane_z(R0, T0[0], T0[1]) / R0["tan"]
        h0 = plane_z(R0, rel[0], rel[1])
        if S0 > 0.05 and h0 > 0.005:
            e_ref = ball_energy(R0, rel, S0)
            print("BALL demo release h", round(h0, 4), "s_h", round(h0 / R0["tan"], 4), "grade", round(math.degrees(R0["grade"]), 1), "S", round(S0, 3), "E/S", round(e_ref, 5))
    S = -plane_z(R, T[0], T[1]) / R["tan"]
    if e_ref is None or e_ref <= 0:
        e_ref = 0.037  # fallback energy per metre of flat travel
    E = e_ref * S
    denom = (R["tan"] - BALL_MU) * math.cos(th) ** 2
    ext = max(plane_z(R, p[0], p[1]) for p in R["pts"]) / R["tan"]
    if denom <= 0.01:
        sh = ext - 0.03
    else:
        sh = E / denom
    sh = max(0.02, min(ext - 0.03, sh))
    # lateral aim
    tl = (T[0] - C[0]) * nrm[0] + (T[1] - C[1]) * nrm[1]
    y0 = -BALL_K * tl / (1.0 - BALL_K)
    Q = (C[0] + nrm[0] * y0, C[1] + nrm[1] * y0)
    dq = -plane_z(R, Q[0], Q[1]) / R["tan"]
    P = (Q[0] + up[0] * (dq + sh), Q[1] + up[1] * (dq + sh))
    B = scene["ball"]["top"]
    rb = max(0.012, min(0.03, B[2] / 2.0))
    # the visible top band of the sphere is biased toward the camera: shift along the optical axis
    fwx, fwy = cam["R"][0][2], cam["R"][1][2]
    fn = math.hypot(fwx, fwy)
    bx = B[0] + 0.45 * rb * fwx / fn
    by = B[1] + 0.45 * rb * fwy / fn
    zrel = plane_z(R, P[0], P[1]) + rb / math.cos(th) + 0.002
    print("BALL ramp grade", round(math.degrees(th), 1), "up", round(math.degrees(math.atan2(up[1], up[0])), 1), "S", round(S, 3), "E", round(E, 5),
          "s_h", round(sh, 3), "ext", round(ext, 3), "lat", round(y0, 4), "release", round(P[0], 3), round(P[1], 3), round(zrel, 3), "ball", round(bx, 3), round(by, 3), round(rb, 3))
    report["ball"] = {"s_h": sh, "S": S, "release": P, "z": zrel}
    yaw_up = math.atan2(up[1], up[0])
    choice = None
    for yaw in (yaw_up, wrap(yaw_up + math.pi)):
        if ik_ok(bx, by, rb + 0.002, yaw) and ik_ok(P[0], P[1], zrel, yaw) and ik_ok(P[0], P[1], Z_TRANSIT, yaw):
            choice = yaw
            break
    if choice is None:
        raise ValueError("ball: no feasible yaw")
    yaw = choice
    open_gripper()
    ctl["g"] = 1.0
    sync_cmd()
    linear(cmd["x"], cmd["y"], Z_TRANSIT, cmd["yaw"], 0.012)
    linear(bx, by, Z_TRANSIT, yaw, 0.012)
    linear(bx, by, rb + 0.05, yaw, 0.008)
    linear(bx, by, rb + 0.002, yaw, 0.003)
    hold(3)
    g = close_gripper()
    ctl["g"] = 0.0
    print("ball close", g.ok, str(g.status), "grip", round(float(get_robot_state().gripper_positions["primary"]), 3))
    hold(2)
    linear(bx, by, rb + 0.04, yaw, 0.004)
    linear(bx, by, Z_TRANSIT, yaw, 0.008)
    linear(P[0], P[1], Z_TRANSIT, yaw, 0.010)
    linear(P[0], P[1], zrel + 0.03, yaw, 0.006)
    linear(P[0], P[1], zrel, yaw, 0.002)
    hold(4)
    g = open_gripper()
    ctl["g"] = 1.0
    print("ball release", g.ok, str(g.status))
    hold(10)
    linear(P[0], P[1], zrel + 0.10, yaw, 0.006)
    # wait for ball and cube to come to rest
    lastc = None
    for k in range(10):
        hold(15)
        sc = look(0.08)
        Cn = cube_xy(sc)
        if Cn is not None and lastc is not None and math.hypot(Cn[0] - lastc[0], Cn[1] - lastc[1]) < 0.002 and k >= 3:
            break
        lastc = Cn


# ----------------------------------------------------------------------------- scoop

def run_scoop(scene, tool, info):
    """Push the pan along the ramp's uphill direction under the cube (the incline is the backstop),
    lift and carry it over the target, then tilt the pan forward to slide the cube off."""
    C = cube_xy(scene)
    T = scene["target"]
    cam, rgb, depth = observe_front()
    R = ramp_plane(rgb, depth, cam)
    if R is None:
        raise ValueError("scoop: ramp not found")
    hb = tool["handle"]
    hx, hy, htop = hb["top"]
    h0 = tool["heading"]
    loc = head_local_from_scene(tool)
    s_front = max(q[0] for q in loc)
    lc = med([q[1] for q in loc])
    half = max(0.015, min(0.03, C[2] / 2.0))
    gz = max(htop - 0.009, 0.010)
    up = R["up"]
    H = math.atan2(up[1], up[0])
    nrm = (-up[1], up[0])
    # demo-derived: where the pan front stopped relative to the ramp toe, and where the target lay
    # relative to the pan front at the dump
    stop_up = -0.01
    dump_ahead = 0.04
    seq = info.get("seq")
    R0 = info.get("ramp0")
    dtool = None
    for t in info.get("tools0", []):
        if t["kind"] == "scoop":
            dtool = t
    if seq is not None and R0 is not None and dtool is not None and info.get("low_run") is not None:
        sf0 = max(q[0] for q in head_local_from_scene(dtool))
        b = info["low_run"][1]
        ge = seq[b]
        fe = (ge[0] + sf0 * math.cos(ge[3]), ge[1] + sf0 * math.sin(ge[3]))
        v1 = plane_z(R0, fe[0], fe[1]) / R0["tan"]
        last = seq[-1]
        T0 = info.get("target0")
        v2 = None
        if T0 is not None:
            v2 = (T0[0] - last[0]) * math.cos(last[3]) + (T0[1] - last[1]) * math.sin(last[3]) - sf0
        print("SCOOP demo: s_front", round(sf0, 3), "pan front stop vs toe", round(v1, 3), "target ahead of front at dump", v2 and round(v2, 3))
        if -0.06 < v1 < 0.04:
            stop_up = v1
        if v2 is not None and -0.02 < v2 < 0.10:
            dump_ahead = v2
    # put the cube on the pan's centre line
    Fs = (C[0] - up[0] * (half + 0.035), C[1] - up[1] * (half + 0.035))
    d_up_F = plane_z(R, Fs[0], Fs[1]) / R["tan"]
    push = max(0.03, stop_up - d_up_F)
    print("SCOOP pan s_front", round(s_front, 3), "lc", round(lc, 3), "ramp up", round(math.degrees(H), 1), "grade", round(math.degrees(R["grade"]), 1),
          "cube->toe", round(-plane_z(R, C[0], C[1]) / R["tan"], 3), "push", round(push, 3), "stop_up", round(stop_up, 3), "dump_ahead", round(dump_ahead, 3))
    choice = None
    for delta in (0.0, math.pi):
        sg = 1.0 if delta == 0.0 else -1.0
        psi_g = wrap(h0 - delta)
        psi = wrap(H - delta)
        pit = sg * 0.125
        zpush = gz + s_front * math.sin(0.125) - 0.001
        Gs = (Fs[0] - s_front * up[0] - lc * nrm[0], Fs[1] - s_front * up[1] - lc * nrm[1])
        Ge = (Gs[0] + push * up[0], Gs[1] + push * up[1])
        Gd = (T[0] - (s_front + dump_ahead) * up[0] - lc * nrm[0], T[1] - (s_front + dump_ahead) * up[1] - lc * nrm[1])
        oks = [ik_ok(hx, hy, gz, psi_g), ik_ok(Gs[0], Gs[1], zpush, psi, pit), ik_ok(Ge[0], Ge[1], zpush, psi, pit),
               ik_ok(Ge[0], Ge[1], Z_TRANSIT, psi), ik_ok(Gd[0], Gd[1], gz + 0.08, psi), ik_ok(Gd[0], Gd[1], gz + 0.105, psi, sg * 0.35)]
        print("SCOOP delta", round(delta, 2), "ik", oks)
        if all(oks):
            choice = (delta, sg, psi_g, psi, zpush, Gs, Ge, Gd)
            break
    if choice is None:
        raise ValueError("scoop: no feasible plan")
    delta, sg, psi_g, psi, zpush, Gs, Ge, Gd = choice
    report["scoop_plan"] = {"delta": delta, "H": H, "push": push}
    grasp_tool(tool, psi_g)
    # approach behind the cube, pitched so that the pan lip touches the table
    linear(Gs[0], Gs[1], Z_TRANSIT, psi, 0.010)
    servo(Gs[0], Gs[1], zpush + 0.06, psi, sg * 0.125, 0.008, 0.03, 6, 0.004)
    servo(Gs[0], Gs[1], zpush, psi, sg * 0.125, 0.003, 0.03, 6, 0.004)
    hold(4)
    n = int(math.ceil(push / 0.004))
    for i in range(1, n + 1):
        f = i / float(n)
        servo(Gs[0] + (Ge[0] - Gs[0]) * f, Gs[1] + (Ge[1] - Gs[1]) * f, zpush, psi, sg * 0.125, 0.004, 0.03, 0, 0.004)
    hold(6)
    # level the pan while lifting slightly, back off a little, then lift
    for i in range(1, 11):
        f = i / 10.0
        servo(Ge[0], Ge[1], zpush + 0.024 * f, psi, sg * 0.125 * (1 - f), 0.004, 0.03, 0, 0.004)
    hold(4)
    servo(Ge[0] - 0.016 * math.cos(psi + delta), Ge[1] - 0.016 * math.sin(psi + delta), zpush + 0.032, psi, 0.0, 0.002, 0.03, 4, 0.004)
    servo(cmd["x"], cmd["y"], Z_TRANSIT - 0.01, psi, 0.0, 0.004, 0.03, 6, 0.004)
    sc = look(0.08)
    Cn = cube_xy(sc)
    print("SCOOP after lift: cube", Cn and [round(v, 3) for v in Cn])
    # carry over the target and dump
    servo(Gd[0], Gd[1], Z_TRANSIT - 0.01, psi, 0.0, 0.006, 0.03, 6, 0.004)
    servo(Gd[0], Gd[1], gz + 0.08, psi, 0.0, 0.004, 0.03, 6, 0.004)
    hold(4)
    for i in range(1, 31):
        f = i / 30.0
        servo(Gd[0], Gd[1], gz + 0.08 + 0.025 * f, psi, sg * 0.35 * f, 0.004, 0.05, 0, 0.004)
    hold(30)
    servo(Gd[0], Gd[1], gz + 0.105, psi, sg * 0.5, 0.004, 0.05, 4, 0.004)
    hold(20)
    servo(cmd["x"] - 0.05 * math.cos(psi + delta), cmd["y"] - 0.05 * math.sin(psi + delta), gz + 0.16, psi, 0.0, 0.004, 0.05, 4, 0.004)


# ----------------------------------------------------------------------------- main

ctx = get_task_context()
report["language"] = ctx.language
method, cinfo = classifwyvideo()
print("METHOD", method, {k: v for k, v in cinfo.items() if k not in ("seq", "ramp0", "tools0")})
report["method"] = method
report["classify"] = str({k: v for k, v in cinfo.items() if k not in ("seq", "ramp0", "tools0")})

scene0 = look(0.08)
tools = pair_tools(scene0)
TOOLS = tools
for t in tools:
    print("TOOL", t["kind"], "handle", [round(v, 3) for v in t["handle"]["top"]], "heading", round(math.degrees(t["heading"]), 1),
          t["src"], "dist", round(t["dist"], 3), "head len", round(t["head"]["len"], 3))
print("CUBE", scene0["cube"] and [round(v, 3) for v in scene0["cube"]["top"]], "TARGET", scene0["target"] and [round(v, 3) for v in scene0["target"]],
      "BALL", scene0["ball"] and [round(v, 3) for v in scene0["ball"]["top"]])
report["tools"] = [t["kind"] for t in tools]
if scene0["cube"] is None or scene0["target"] is None:
    raise ValueError("cube or target not found")


def pick(kind):
    for t in tools:
        if t["kind"] == kind:
            return t
    return None


if method == "poke" and pick("poke") is not None:
    run_poke(scene0, pick("poke"))
elif method == "hook" and pick("hook") is not None:
    run_hook(scene0, pick("hook"))
elif method == "cue":
    vo = None
    for attempt in range(3):
        out = run_cue(scene0, cinfo, vo)
        if not out["reset"] or steps_left() < 260:
            break
        # the scene was reset after a miss: learn the speed correction from the observed travel
        ctl["g"] = 1.0
        sync_cmd()
        hold(5)
        sc = look(0.08)
        Cn = cube_xy(sc)
        if Cn is None or sc["target"] is None or math.hypot(Cn[0] - out["C0"][0], Cn[1] - out["C0"][1]) > 0.03:
            print("CUE reset but cube not back at start; stopping")
            break
        need = math.hypot(out["T"][0] - out["C0"][0], out["T"][1] - out["C0"][1])
        got = 0.0
        if out["rest"] is not None:
            got = (out["rest"][0] - out["C0"][0]) * out["u"][0] + (out["rest"][1] - out["C0"][1]) * out["u"][1]
        if got < 0.01:
            ratio = 1.35
        else:
            ratio = max(0.7, min(1.6, (need / got) ** CUE_SPEED_EXP))
        vo = out["v"] * ratio
        print("CUE retry", attempt + 1, "need", round(need, 3), "got", round(got, 3), "new v", round(vo, 3))
        report["cue_retry_%d" % (attempt + 1)] = {"need": need, "got": got, "v": vo}
        scene0 = sc
elif method == "ball":
    run_ball(scene0, cinfo)
elif method == "scoop" and pick("scoop") is not None:
    run_scoop(scene0, pick("scoop"), cinfo)
else:
    print("method", method, "not implemented in v01 or tool missing")
    report["skipped"] = True

hold(15)
final = look(0.08)
C = cube_xy(final)
if C is not None:
    report["final_cube"] = (round(C[0], 3), round(C[1], 3))
    report["final_err"] = round(math.hypot(scene0["target"][0] - C[0], scene0["target"][1] - C[1]), 4)
print("REPORT", report)
result = report

# MoveCube (RoboMME-Plus) -- imitate the demonstrated manner of moving the cube.
# The conditioning video shows one of five methods: hook (pull with a hook tool), poke
# (push with a stick tool), scoop (carry with a pan tool), ball (roll a ball down a ramp
# into the cube) or cue (strike the cube with a pivoted cue).  The program classifies the
# method from the video by which apparatus leaves its initial place, perceives the current
# scene with colour masks projected through mask_to_point_cloud, and executes that method.
# All poses are derived at runtime from perception; constants below are generic offsets,
# clearances, gains and step limits.
import math

REPORT = {"program": "MoveCube tool-method imitation"}
STATE = {"steps": 0, "budget": 1380, "mask_mode": None, "action_mode": None, "frame": None,
         "q_home": None, "yaw_home": 0.0, "cam": "front"}


def note(key, value):
    REPORT[key] = value
    print("[report]", key, value)




# ---------------------------------------------------------------- sort keys (no lambdas)
def neg_first(item):
    return -item[0]


def key_rgb_front(k):
    lk = str(k).lower()
    return (0 if "rgb" in lk else 1, 0 if "front" in lk else 1)


def key_camera(k):
    lk = str(k).lower()
    return (0 if str(k) == STATE["cam"] else (1 if STATE["cam"] in lk else 2))


def key_front_rgb_frame(k):
    lk = str(k).lower()
    return (0 if "front" in lk else 1, 0 if "rgb" in lk else 1, 0 if "frame" in lk else 1)


def key_n(t):
    return t["n"]


def key_ratio(t):
    return t["ratio"]


def key_fill(t):
    return t["fill"]


# ---------------------------------------------------------------- small math helpers
def wrap(angle):
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle <= -math.pi:
        angle += 2.0 * math.pi
    return angle


def quantile(values, fraction):
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return 0.0
    idx = int(round((len(ordered) - 1) * fraction))
    return ordered[max(0, min(len(ordered) - 1, idx))]


def median(values):
    return quantile(values, 0.5)


def clamp(value, low, high):
    return max(low, min(high, value))


def unit2(vx, vy):
    n = math.sqrt(vx * vx + vy * vy)
    if n < 1e-9:
        return (1.0, 0.0), 0.0
    return (vx / n, vy / n), n


def rot2(vec, ang):
    c = math.cos(ang)
    s = math.sin(ang)
    return (c * vec[0] - s * vec[1], s * vec[0] + c * vec[1])


def seg_point_dist(px, py, ax, ay, bx, by):
    dx = bx - ax
    dy = by - ay
    ll = dx * dx + dy * dy
    if ll < 1e-12:
        return math.sqrt((px - ax) ** 2 + (py - ay) ** 2)
    t = clamp(((px - ax) * dx + (py - ay) * dy) / ll, 0.0, 1.0)
    qx = ax + t * dx
    qy = ay + t * dy
    return math.sqrt((px - qx) ** 2 + (py - qy) ** 2)


def qmul(a, b):
    return (a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
            a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
            a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
            a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0])


def qaxis(axis, ang):
    n = math.sqrt(axis[0] ** 2 + axis[1] ** 2 + axis[2] ** 2)
    if n < 1e-9:
        return (1.0, 0.0, 0.0, 0.0)
    s = math.sin(ang / 2.0) / n
    return (math.cos(ang / 2.0), axis[0] * s, axis[1] * s, axis[2] * s)


def qnorm(q):
    n = math.sqrt(sum(v * v for v in q))
    if q[0] < 0:
        n = -n
    return tuple(v / n for v in q)


def q_xaxis(q):
    w, x, y, z = q
    return (1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y))


def orient(yaw, tilt=0.0, tilt_dir=None):
    """Top-down gripper orientation with its x-axis at `yaw`; optional world tilt that lowers
    the horizontal direction `tilt_dir` by `tilt` radians."""
    q = qmul(qaxis((0.0, 0.0, 1.0), yaw - STATE["yaw_home"]), STATE["q_home"])
    if abs(tilt) > 1e-6:
        td = yaw if tilt_dir is None else tilt_dir
        k = (-math.sin(td), math.cos(td), 0.0)
        q = qmul(qaxis(k, tilt), q)
    return qnorm(q)


# ---------------------------------------------------------------- robot wrappers
def init_robot():
    st = get_robot_state()
    STATE["frame"] = st.base_frame
    try:
        STATE["embodiment"] = st.embodiment
    except Exception:
        STATE["embodiment"] = None
    pose = st.end_effector_poses["primary"]
    q = tuple(float(v) for v in pose.quaternion_wxyz)
    STATE["q_home"] = qnorm(q)
    xa = q_xaxis(STATE["q_home"])
    STATE["yaw_home"] = math.atan2(xa[1], xa[0])
    STATE["home_xyz"] = tuple(float(v) for v in pose.position)
    note("robot_frame", str(STATE["frame"]))
    note("home_pose", [round(v, 3) for v in STATE["home_xyz"]] + [round(v, 3) for v in STATE["q_home"]])


def ee_xyz():
    st = get_robot_state()
    return tuple(float(v) for v in st.end_effector_poses["primary"].position)


def track(res, label):
    n = 0
    ok = False
    status = ""
    try:
        n = int(res.steps_executed)
    except Exception:
        n = 0
    try:
        ok = bool(res.ok)
    except Exception:
        ok = False
    try:
        status = str(res.status)
    except Exception:
        status = ""
    STATE["steps"] += n
    print("[motion]", label, "ok", ok, "steps", n, "total", STATE["steps"], status)
    return ok


def make_pose(xyz, yaw, tilt=0.0, tilt_dir=None):
    return Pose((float(xyz[0]), float(xyz[1]), float(xyz[2])), orient(yaw, tilt, tilt_dir), STATE["frame"])


def move(xyz, yaw, label, tilt=0.0, tilt_dir=None, tol=0.01, max_steps=250):
    if STATE["steps"] > STATE["budget"]:
        print("[motion] budget exhausted, skip", label)
        return False
    try:
        res = move_to_pose(make_pose(xyz, yaw, tilt, tilt_dir), tolerance=tol, max_steps=max_steps)
    except Exception as exc:
        print("[motion] exception", label, exc)
        return False
    ok = track(res, label)
    if not ok:
        executed = 0
        try:
            executed = int(res.steps_executed)
        except Exception:
            executed = 0
        if executed == 0 and STATE["steps"] < STATE["budget"]:
            # e.g. "planned trajectory exceeds max_steps": retry once with a larger cap
            try:
                res = move_to_pose(make_pose(xyz, yaw, tilt, tilt_dir), tolerance=max(tol, 0.012),
                                   max_steps=int(max_steps * 2.5))
                ok = track(res, label + "_retry")
            except Exception as exc:
                print("[motion] retry exception", label, exc)
    return ok


def ik_ok(xyz, yaw, tilt=0.0, tilt_dir=None):
    try:
        res = solve_ik(make_pose(xyz, yaw, tilt, tilt_dir))
        return bool(res.ok)
    except Exception as exc:
        print("[ik] exception", exc)
        return False


def ik_joints(xyz, yaw, tilt=0.0, tilt_dir=None, seed=None):
    try:
        if seed is None:
            res = solve_ik(make_pose(xyz, yaw, tilt, tilt_dir))
        else:
            res = solve_ik(make_pose(xyz, yaw, tilt, tilt_dir), seed_joints=seed)
        if bool(res.ok):
            return [float(v) for v in res.joint_positions]
    except Exception as exc:
        print("[ik] exception", exc)
    return None


def grip_open():
    try:
        return track(open_gripper(), "open_gripper")
    except Exception as exc:
        print("[gripper] open failed", exc)
        return False


def grip_close():
    try:
        return track(close_gripper(), "close_gripper")
    except Exception as exc:
        print("[gripper] close failed", exc)
        return False


def joint_action(q, gripper):
    modes = [STATE["action_mode"]] if STATE["action_mode"] is not None else [0, 1, 2, 3]
    for mode in modes:
        try:
            if mode == 0:
                act = RobotAction(arms={"primary": ArmCommand("joint_position", list(q), gripper_position=gripper)})
            elif mode == 1:
                act = RobotAction({"primary": ArmCommand("joint_position", list(q), gripper_position=gripper)})
            elif mode == 2:
                act = RobotAction(arms={"primary": ArmCommand("joint_position", list(q), gripper_position=gripper,
                                                              embodiment=STATE["embodiment"])})
            else:
                act = RobotAction(arms={"primary": ArmCommand("joint_position", list(q), gripper_position=gripper)},
                                  embodiment=STATE["embodiment"])
            res = step(act)
            STATE["action_mode"] = mode
            STATE["steps"] += 1
            return res
        except Exception as exc:
            print("[step] action mode", mode, "failed", exc)
    return None


def wait_ticks(count, gripper):
    try:
        q = [float(v) for v in get_robot_state().joint_positions["primary"]]
    except Exception as exc:
        print("[wait] no joints", exc)
        return
    for tick in range(count):
        if STATE["steps"] > STATE["budget"] + 60:
            return
        res = joint_action(q, gripper)
        if res is None:
            return
        try:
            if bool(res.terminated) or bool(res.truncated):
                print("[wait] episode terminated")
                return
        except Exception:
            pass


# ---------------------------------------------------------------- image access
def is_image(x):
    try:
        h = len(x)
        w = len(x[0])
        c = len(x[0][0])
        float(x[0][0][0])
        return h >= 32 and w >= 32 and c in (3, 4)
    except Exception:
        return False


def keys_of(x):
    try:
        return [k for k in x.keys()]
    except Exception:
        return None


def image_in(x, depth=0):
    """Find an RGB image inside a camera record / mapping."""
    if is_image(x):
        return x
    if depth > 3:
        return None
    for attr in ("rgb", "image", "color", "front_rgb"):
        val = None
        try:
            if attr == "rgb":
                val = x.rgb
            elif attr == "image":
                val = x.image
            elif attr == "color":
                val = x.color
            else:
                val = x.front_rgb
        except Exception:
            val = None
        if val is not None and is_image(val):
            return val
    ks = keys_of(x)
    if ks:
        pref = sorted(ks, key=key_rgb_front)
        for k in pref:
            if "depth" in str(k).lower() or "seg" in str(k).lower():
                continue
            try:
                found = image_in(x[k], depth + 1)
            except Exception:
                found = None
            if found is not None:
                return found
    for attr in ("cameras", "images", "front", "observation"):
        val = None
        try:
            if attr == "cameras":
                val = x.cameras
            elif attr == "images":
                val = x.images
            elif attr == "front":
                val = x.front
            else:
                val = x.observation
        except Exception:
            val = None
        if val is not None:
            found = camera_image(val, depth + 1)
            if found is not None:
                return found
    return None


def camera_image(cams, depth=0):
    ks = keys_of(cams)
    if ks:
        order = sorted(ks, key=key_camera)
        for k in order:
            if "wrist" in str(k).lower() or "hand" in str(k).lower():
                continue
            try:
                found = image_in(cams[k], depth + 1)
            except Exception:
                found = None
            if found is not None:
                return found
        return None
    try:
        for item in cams:
            name = ""
            try:
                name = str(item.name)
            except Exception:
                name = ""
            if "wrist" in name.lower():
                continue
            found = image_in(item, depth + 1)
            if found is not None:
                return found
    except Exception:
        pass
    return image_in(cams, depth + 1)


def front_rows():
    obs = None
    try:
        obs = get_observation(camera_names=[STATE["cam"]])
    except Exception:
        obs = None
    if obs is None:
        obs = get_observation()
    img = None
    try:
        img = camera_image(obs.cameras)
    except Exception:
        img = None
    if img is None:
        img = image_in(obs)
    if img is None:
        raise ValueError("front camera image not found in observation")
    return as_rows(img)


# ---------------------------------------------------------------- video access
def frames_in(x, depth=0):
    """Return a list of RGB frames (front camera preferred) from the conditioning video object."""
    if x is None or depth > 4:
        return None
    try:
        if len(x) >= 2 and is_image(x[0]) and not is_image(x):
            return x
    except Exception:
        pass
    ks = keys_of(x)
    if ks:
        pref = sorted(ks, key=key_front_rgb_frame)
        for k in pref:
            lk = str(k).lower()
            if "wrist" in lk or "depth" in lk or "seg" in lk:
                continue
            try:
                found = frames_in(x[k], depth + 1)
            except Exception:
                found = None
            if found is not None:
                return found
    for attr in ("frames", "front", "front_rgb", "rgb", "images", "video", "observations", "data"):
        val = None
        try:
            if attr == "frames":
                val = x.frames
            elif attr == "front":
                val = x.front
            elif attr == "front_rgb":
                val = x.front_rgb
            elif attr == "rgb":
                val = x.rgb
            elif attr == "images":
                val = x.images
            elif attr == "video":
                val = x.video
            elif attr == "observations":
                val = x.observations
            else:
                val = x.data
        except Exception:
            val = None
        if val is not None:
            found = frames_in(val, depth + 1)
            if found is not None:
                return found
    # a sequence of per-step records (dicts / observations)
    try:
        n = len(x)
        if n >= 2 and not is_image(x):
            first = image_in(x[0])
            if first is not None:
                out = []
                for i in range(n):
                    img = image_in(x[i])
                    if img is not None:
                        out.append(img)
                if len(out) >= 2:
                    return out
    except Exception:
        pass
    return None


def video_method():
    video = None
    for attempt in range(3):
        try:
            if attempt == 0:
                video = cam_robomme.get_conditioning_video()
            elif attempt == 1:
                video = cam_robomme.get_conditioning_video(camera_names=[STATE["cam"]])
            else:
                video = cam_robomme.get_conditioning_video(STATE["cam"])
            if video is not None:
                break
        except Exception as exc:
            print("[video] attempt", attempt, "failed", exc)
            video = None
    if video is None:
        note("video", "unavailable")
        return None
    try:
        print("[video] type summary", str(video)[:300])
    except Exception:
        pass
    frames = frames_in(video)
    if frames is None:
        note("video", "no frames found")
        return None
    info = {}
    method = None
    try:
        method = classify_video(frames, info)
    except Exception as exc:
        print("[video] classify failed", exc)
        method = None
    note("video_info", info)
    note("video_method", method)
    return method


def metadata_method():
    try:
        meta = cam_robomme.get_task_metadata()
    except Exception as exc:
        print("[meta] unavailable", exc)
        return None
    text = ""
    try:
        text = str(meta)
    except Exception:
        text = ""
    print("[meta]", text[:600])
    found = None
    ks = keys_of(meta)
    if ks:
        for k in ks:
            lk = str(k).lower()
            if lk in ("variant", "method", "demonstrated_method", "manner"):
                try:
                    val = str(meta[k]).lower()
                except Exception:
                    val = ""
                for m in ("hook", "poke", "scoop", "ball", "cue"):
                    if val == m:
                        found = m
    note("metadata_method", found)
    return found


# ---------------------------------------------------------------- point clouds
def cloud_points(pc):
    pts = None
    try:
        pts = pc.points
    except Exception:
        pts = None
    if pts is None:
        return None
    try:
        pts = pts.tolist()
    except Exception:
        pts = [list(p) for p in pts]
    out = []
    for p in pts:
        try:
            x = float(p[0])
            y = float(p[1])
            z = float(p[2])
        except Exception:
            continue
        if x == x and y == y and z == z and abs(x) < 5 and abs(y) < 5 and abs(z) < 5:
            out.append((x, y, z))
    return out


def cloud_from_pixels(pixels, scene, label):
    if not pixels:
        return []
    height = scene["H"]
    width = scene["W"]
    mask = [[False] * width for yy in range(height)]
    for (yy, xx) in pixels:
        mask[yy][xx] = True
    modes = ["bool", "int"] if STATE["mask_mode"] is None else [STATE["mask_mode"]]
    for mode in modes:
        try:
            m = mask if mode == "bool" else [[1 if v else 0 for v in row] for row in mask]
            pc = mask_to_point_cloud(m, STATE["cam"], target_frame=STATE["frame"])
            pts = cloud_points(pc)
            if pts is not None and len(pts) > 0:
                STATE["mask_mode"] = mode
                return pts
            print("[cloud]", label, "mode", mode, "returned no points")
        except Exception as exc:
            print("[cloud]", label, "mode", mode, "failed", exc)
    # fallback: prompt SAM with the component centroid and keep the most local mask
    try:
        cy = int(sum(p[0] for p in pixels) / float(len(pixels)))
        cx = int(sum(p[1] for p in pixels) / float(len(pixels)))
        best = pixels[0]
        bestd = None
        for p in pixels:
            dd = (p[0] - cy) ** 2 + (p[1] - cx) ** 2
            if bestd is None or dd < bestd:
                bestd = dd
                best = p
        seg = segment_points(STATE["cam"], [[int(best[1]), int(best[0])]])
        cands = []
        try:
            cands = list(seg.segmentations)
        except Exception:
            cands = []
        chosen = None
        chosen_area = None
        for cand in cands[:5]:
            try:
                x1, y1, x2, y2 = (float(v) for v in cand.box_xyxy)
                area = (x2 - x1) * (y2 - y1)
            except Exception:
                area = 1e9
            if chosen is None or area < chosen_area:
                chosen = cand
                chosen_area = area
        target = chosen if chosen is not None else seg
        pts = cloud_points(mask_to_point_cloud(target, STATE["cam"], target_frame=STATE["frame"]))
        if pts:
            print("[cloud]", label, "via segment_points", len(pts))
            return pts
    except Exception as exc:
        print("[cloud]", label, "segment_points fallback failed", exc)
    return []


def subsample(pixels, limit):
    if len(pixels) <= limit:
        return pixels
    stride = int(math.ceil(len(pixels) / float(limit)))
    return pixels[::stride]


def filter_near(pts, cx, cy, radius, zlow, zhigh):
    return [p for p in pts if (p[0] - cx) ** 2 + (p[1] - cy) ** 2 <= radius * radius and zlow <= p[2] <= zhigh]


def robust_cloud(pts, table, radius):
    if not pts:
        return []
    good = [p for p in pts if table - 0.02 <= p[2] <= table + 0.45]
    if not good:
        return []
    mx = median(p[0] for p in good)
    my = median(p[1] for p in good)
    return filter_near(good, mx, my, radius, table - 0.02, table + 0.45)


# ---------------------------------------------------------------- scene perception
def perceive(need_table=True):
    rows = front_rows()
    scene = {"rows": rows, "H": len(rows), "W": len(rows[0])}
    scene["grid"] = class_grid(rows, 1)
    if need_table:
        grid = scene["grid"]
        wood = []
        for yy in range(6, scene["H"] - 6, 6):
            for xx in range(6, scene["W"] - 6, 6):
                if grid[yy][xx] == 'W' and grid[yy - 3][xx] == 'W' and grid[yy + 3][xx] == 'W' \
                        and grid[yy][xx - 3] == 'W' and grid[yy][xx + 3] == 'W':
                    wood.append((yy, xx))
        pts = cloud_from_pixels(subsample(wood, 600), scene, "table")
        if pts:
            zs = sorted(p[2] for p in pts)
            scene["table"] = median(zs)
        else:
            scene["table"] = None
    return scene


def largest_comp(scene, classes, min_size):
    comps = components(scene["grid"], classes, min_size)
    if not comps:
        return None
    return max(comps, key=len)


def locate_cube(scene):
    table = scene["table"]
    comp = largest_comp(scene, ('R',), 6)
    if comp is None:
        return None
    pts = robust_cloud(cloud_from_pixels(comp, scene, "cube"), table, 0.06)
    pts = [p for p in pts if p[2] > table + 0.004]
    if len(pts) < 5:
        return None
    ztop = quantile([p[2] for p in pts], 0.92)
    top = [p for p in pts if p[2] > ztop - 0.006]
    if len(top) < 3:
        top = pts
    cx = sum(p[0] for p in top) / len(top)
    cy = sum(p[1] for p in top) / len(top)
    half = clamp((ztop - table) / 2.0, 0.012, 0.045)
    yaw = None
    if len(top) >= 15:
        best = None
        for deg in range(0, 90, 3):
            a = math.radians(deg)
            c = math.cos(a)
            s = math.sin(a)
            p1 = [(p[0] - cx) * c + (p[1] - cy) * s for p in top]
            p2 = [-(p[0] - cx) * s + (p[1] - cy) * c for p in top]
            area = (quantile(p1, 0.97) - quantile(p1, 0.03)) * (quantile(p2, 0.97) - quantile(p2, 0.03))
            if best is None or area < best[0]:
                best = (area, a)
        yaw = best[1]
    return {"x": cx, "y": cy, "half": half, "yaw": yaw, "n": len(pts)}


def locate_target(scene):
    table = scene["table"]
    comps = components(scene["grid"], ('U',), 3)
    if not comps:
        return None
    main = max(comps, key=len)
    my = sum(p[0] for p in main) / float(len(main))
    mx = sum(p[1] for p in main) / float(len(main))
    pix = []
    for c in comps:
        cy = sum(p[0] for p in c) / float(len(c))
        cx = sum(p[1] for p in c) / float(len(c))
        if (cy - my) ** 2 + (cx - mx) ** 2 < 20 * 20:
            pix.extend(c)
    pts = robust_cloud(cloud_from_pixels(pix, scene, "target"), table, 0.05)
    if len(pts) < 3:
        return None
    return {"x": median(p[0] for p in pts), "y": median(p[1] for p in pts), "n": len(pts)}


def part_pixels(scene, tool, cls):
    grid = scene["grid"]
    return [p for p in tool["pix"] if grid[p[0]][p[1]] == cls]


def tool_geometry(scene, tool):
    """3D handle centre, axis, head points in tool coordinates."""
    table = scene["table"]
    tp = robust_cloud(cloud_from_pixels(part_pixels(scene, tool, 'T'), scene, "handle"), table, 0.06)
    pp = robust_cloud(cloud_from_pixels(part_pixels(scene, tool, 'P'), scene, "head"), table, 0.09)
    sp = cloud_from_pixels(subsample(part_pixels(scene, tool, 'S'), 500), scene, "shaft")
    sp = [p for p in sp if table - 0.01 <= p[2] <= table + 0.06]
    if len(tp) < 5 or len(pp) < 4:
        return None
    ttop = quantile([p[2] for p in tp], 0.9)
    htop = [p for p in tp if p[2] > ttop - 0.005]
    hx = sum(p[0] for p in htop) / len(htop)
    hy = sum(p[1] for p in htop) / len(htop)
    px = median(p[0] for p in pp)
    py = median(p[1] for p in pp)
    head_dir, head_dist = unit2(px - hx, py - hy)
    axis = head_dir
    if len(sp) >= 12:
        n = float(len(sp))
        mx = sum(p[0] for p in sp) / n
        my = sum(p[1] for p in sp) / n
        sxx = sum((p[0] - mx) ** 2 for p in sp) / n
        syy = sum((p[1] - my) ** 2 for p in sp) / n
        sxy = sum((p[0] - mx) * (p[1] - my) for p in sp) / n
        ang = 0.5 * math.atan2(2 * sxy, sxx - syy)
        cand = (math.cos(ang), math.sin(ang))
        if cand[0] * head_dir[0] + cand[1] * head_dir[1] < 0:
            cand = (-cand[0], -cand[1])
        # trust the shaft direction only when it roughly agrees with the head direction
        if cand[0] * head_dir[0] + cand[1] * head_dir[1] > math.cos(math.radians(25)):
            axis = cand
    nrm = (-axis[1], axis[0])
    local = []
    for p in pp:
        dx = p[0] - hx
        dy = p[1] - hy
        local.append((dx * axis[0] + dy * axis[1], dx * nrm[0] + dy * nrm[1], p[2]))
    grasp_z = clamp(ttop - 0.010, table + 0.014, table + 0.035)
    shaft_local = []
    for p in sp:
        dx = p[0] - hx
        dy = p[1] - hy
        shaft_local.append((dx * axis[0] + dy * axis[1], dx * nrm[0] + dy * nrm[1], p[2]))
    geo = {"hx": hx, "hy": hy, "axis": math.atan2(axis[1], axis[0]), "head_local": local, "shaft_local": shaft_local,
           "head_top": quantile([p[2] for p in pp], 0.95), "grasp_z": grasp_z,
           "handle_top": ttop, "head_dist": head_dist, "kind": tool["kind"]}
    print("[tool]", tool["kind"], "handle", round(hx, 3), round(hy, 3), "axis_deg", round(math.degrees(geo["axis"]), 1),
          "head_dist", round(head_dist, 3), "grasp_z", round(grasp_z - table, 3))
    return geo


def scene_tools(scene):
    tools = find_tools_2d(scene["grid"])
    for t in tools:
        t["kind"] = tool_kind_2d(t)
    note("scene_tools", [(t["kind"], round(t["ratio"], 2), round(t["fill"], 2), t["np"]) for t in tools])
    return tools


def pick_tool(tools, kind):
    same = [t for t in tools if t["kind"] == kind]
    if same:
        return max(same, key=key_n)
    if not tools:
        return None
    if kind == "scoop":
        return min(tools, key=key_ratio)
    rest = [t for t in tools if t["kind"] != "scoop"] or tools
    if kind == "hook":
        return min(rest, key=key_fill)
    return max(rest, key=key_fill)


def obstacle_points(scene, exclude):
    """Sampled 3D points of raised clutter (other tools, ball, ramp, cue) for clearance checks."""
    grid = scene["grid"]
    pix = []
    for yy in range(0, scene["H"], 3):
        row = grid[yy]
        for xx in range(0, scene["W"], 3):
            if row[xx] in ('T', 'S', 'P', 'Y', 'B', 'C') and (yy, xx) not in exclude:
                pix.append((yy, xx))
    pts = cloud_from_pixels(subsample(pix, 900), scene, "obstacles")
    table = scene["table"]
    return [p for p in pts if table + 0.004 < p[2] < table + 0.4]


def clearance(obst, segments):
    best = 1.0
    for p in obst:
        for (ax, ay, bx, by) in segments:
            d = seg_point_dist(p[0], p[1], ax, ay, bx, by)
            if d < best:
                best = d
    return best


def sym_yaw(ang):
    """Choose ang or ang+pi, whichever is closer to the home yaw (symmetric grasps)."""
    a = wrap(ang - STATE["yaw_home"])
    if a > math.pi / 2:
        a -= math.pi
    elif a <= -math.pi / 2:
        a += math.pi
    return a + STATE["yaw_home"]


def rotate_in_place(xy, z, yaw_from, yaw_to, label, max_step_deg=25.0):
    delta = wrap(yaw_to - yaw_from)
    if abs(delta) > math.radians(100):
        # pick the rotation sense whose intermediate yaws are reachable (wrist joint limits)
        alt = delta - 2.0 * math.pi if delta > 0 else delta + 2.0 * math.pi
        okd = all(ik_ok((xy[0], xy[1], z), yaw_from + delta * f) for f in (0.33, 0.66))
        if not okd:
            oka = all(ik_ok((xy[0], xy[1], z), yaw_from + alt * f) for f in (0.33, 0.66))
            if oka:
                delta = alt
    n = max(1, int(math.ceil(abs(math.degrees(delta)) / max_step_deg)))
    ok = True
    for k in range(1, n + 1):
        ok = move((xy[0], xy[1], z), yaw_from + delta * k / n, label + "_rot" + str(k), tol=0.015, max_steps=150) and ok
    return yaw_from + delta


def linear_move(start, end, yaw, label, seg_len=0.02, tilt=0.0, tilt_dir=None, tol=0.006):
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    dz = end[2] - start[2]
    dist = math.sqrt(dx * dx + dy * dy + dz * dz)
    n = max(1, int(math.ceil(dist / seg_len)))
    for k in range(1, n + 1):
        f = k / float(n)
        if not move((start[0] + dx * f, start[1] + dy * f, start[2] + dz * f), yaw, label + str(k),
                     tilt=tilt, tilt_dir=tilt_dir, tol=tol, max_steps=80):
            if STATE["steps"] > STATE["budget"]:
                return False
    return True


# ---------------------------------------------------------------- tool handling
def grasp_tool(scene, geo, delta):
    """Grasp the tool handle with gripper yaw = tool_axis - delta (delta is 0 or pi).
    Returns (delta, grasp_yaw)."""
    table = scene["table"]
    gy = wrap(geo["axis"] - delta)
    carry_z = table + 0.25
    grip_open()
    move((geo["hx"], geo["hy"], carry_z), gy, "above_handle", tol=0.02, max_steps=300)
    move((geo["hx"], geo["hy"], geo["grasp_z"] + 0.07), gy, "pre_grasp", tol=0.01, max_steps=200)
    move((geo["hx"], geo["hy"], geo["grasp_z"]), gy, "grasp", tol=0.006, max_steps=150)
    grip_close()
    move((geo["hx"], geo["hy"], geo["grasp_z"] + 0.06), gy, "lift_tool", tol=0.01, max_steps=150)
    move((geo["hx"], geo["hy"], carry_z), gy, "carry_tool", tol=0.015, max_steps=200)
    return delta, gy
def pixel_class(r, g, b):
    if r > 120 and g < 70 and b < 70 and r > 2 * g:
        return 'R'
    if r > 140 and b > 150 and g < 0.65 * r:
        return 'U'
    if r > 100 and g > 0.72 * r and b < 0.55 * g and r - b > 60:
        return 'Y'
    if g > r + 35 and b > r + 25 and abs(g - b) < 15 and g > 80:
        return 'T'
    if b > r + 35 and b > g + 8 and b > 110:
        return 'B'
    if r > 100 and g > 0.74 * r and g < 0.9 * r and b > 0.54 * r and b < 0.7 * r:
        return 'C'
    if r > 110 and r - g > 30 and g > b and g - b < 34 and b > 0.5 * r:
        return 'P'
    if b > r + 6 and b >= g and r > 120 and b - r < 35:
        return 'S'
    if r > b + 40 and r > g + 20 and b < 0.5 * r:
        return 'W'
    if abs(r - g) < 14 and abs(g - b) < 14:
        return 'G'
    return '?'


def as_rows(image):
    """Return the image as nested python lists rows[y][x] = (r, g, b)."""
    rows = None
    try:
        rows = image.tolist()
    except Exception:
        rows = None
    if rows is None:
        rows = [list(row) for row in image]
    # channel order check: the wooden table dominates the scene, so BGR shows up as few 'W' pixels
    try:
        normal = 0
        swapped = 0
        hh = len(rows)
        ww = len(rows[0])
        for yy in range(hh // 4, hh, max(1, hh // 20)):
            for xx in range(0, ww, max(1, ww // 20)):
                px = rows[yy][xx]
                r0 = int(px[0])
                g0 = int(px[1])
                b0 = int(px[2])
                if pixel_class(r0, g0, b0) == 'W':
                    normal += 1
                if pixel_class(b0, g0, r0) == 'W':
                    swapped += 1
        if swapped > 3 * max(1, normal):
            print("[vision] BGR image detected; swapping channels")
            rows = [[(px[2], px[1], px[0]) for px in row] for row in rows]
    except Exception:
        pass
    # normalise float images in [0, 1]
    try:
        probe = rows[len(rows) // 2][len(rows[0]) // 2]
        mx = 0.0
        for yy in range(0, len(rows), max(1, len(rows) // 16)):
            for xx in range(0, len(rows[0]), max(1, len(rows[0]) // 16)):
                px = rows[yy][xx]
                mx = max(mx, float(px[0]), float(px[1]), float(px[2]))
        if mx <= 1.5:
            rows = [[(int(px[0] * 255), int(px[1] * 255), int(px[2] * 255)) for px in row] for row in rows]
    except Exception:
        pass
    return rows


def class_grid(rows, stride):
    grid = []
    height = len(rows)
    width = len(rows[0])
    for yy in range(0, height, stride):
        row = rows[yy]
        out = []
        for xx in range(0, width, stride):
            px = row[xx]
            out.append(pixel_class(int(px[0]), int(px[1]), int(px[2])))
        grid.append(out)
    return grid


def components(grid, classes, min_size):
    height = len(grid)
    width = len(grid[0])
    seen = [[False] * width for yy in range(height)]
    comps = []
    for y0 in range(height):
        for x0 in range(width):
            if seen[y0][x0] or grid[y0][x0] not in classes:
                continue
            stack = [(y0, x0)]
            seen[y0][x0] = True
            pix = []
            while stack:
                cy, cx = stack.pop()
                pix.append((cy, cx))
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        ny = cy + dy
                        nx = cx + dx
                        if 0 <= ny < height and 0 <= nx < width and not seen[ny][nx] and grid[ny][nx] in classes:
                            seen[ny][nx] = True
                            stack.append((ny, nx))
            if len(pix) >= min_size:
                comps.append(pix)
    return comps


def comp_stats(pix):
    n = float(len(pix))
    my = sum(p[0] for p in pix) / n
    mx = sum(p[1] for p in pix) / n
    syy = sum((p[0] - my) ** 2 for p in pix) / n
    sxx = sum((p[1] - mx) ** 2 for p in pix) / n
    sxy = sum((p[0] - my) * (p[1] - mx) for p in pix) / n
    tr = syy + sxx
    det = syy * sxx - sxy * sxy
    disc = math.sqrt(max(0.0, tr * tr / 4.0 - det))
    l1 = tr / 2.0 + disc
    l2 = max(1e-6, tr / 2.0 - disc)
    ys = [p[0] for p in pix]
    xs = [p[1] for p in pix]
    return {"n": len(pix), "cy": my, "cx": mx, "elong": math.sqrt(l1 / l2),
            "y0": min(ys), "y1": max(ys), "x0": min(xs), "x1": max(xs)}


def grid_diff(ga, gb):
    diff = 0
    total = 0
    for yy in range(len(ga)):
        ra = ga[yy]
        rb = gb[yy]
        for xx in range(len(ra)):
            if ra[xx] != 'W' or rb[xx] != 'W':
                total += 1
                if ra[xx] != rb[xx]:
                    diff += 1
    return diff


def classify_video(frames, report):
    """frames: demo video images in order; the last one is the first execution observation."""
    count = len(frames)
    report["video_frames"] = count
    if count < 4:
        return None
    coarse_stride = 8
    first_rows = as_rows(frames[0])
    last_rows = as_rows(frames[count - 1])
    g0 = class_grid(first_rows, coarse_stride)
    gE = class_grid(last_rows, coarse_stride)
    samples = 24
    idxs = sorted(set(int(round(k * (count - 1) / float(samples))) for k in range(samples + 1)))
    demo_idx = []
    for ii in idxs:
        if ii == 0 or ii == count - 1:
            continue
        gi = class_grid(as_rows(frames[ii]), coarse_stride)
        if grid_diff(gi, g0) < grid_diff(gi, gE):
            demo_idx.append(ii)
    report["demo_sample_count"] = len(demo_idx)
    if len(demo_idx) < 2:
        return None
    later = demo_idx[len(demo_idx) // 3:]
    grid0 = class_grid(first_rows, 1)
    objects = []
    for pix in components(grid0, ('Y',), 15):
        objects.append(("ball", pix))
    for pix in components(grid0, ('C',), 15):
        objects.append(("cue", pix))
    for tool in find_tools_2d(grid0):
        sig = [p for p in tool["pix"] if grid0[p[0]][p[1]] in ('T', 'P')]
        objects.append((tool_kind_2d(tool), sig))
    if not objects:
        return None
    later_rows = [as_rows(frames[ii]) for ii in later]
    scored = []
    for label, pix in objects:
        vals = []
        for rows in later_rows:
            wood = 0
            for (py, px) in pix:
                c = rows[py][px]
                if pixel_class(int(c[0]), int(c[1]), int(c[2])) == 'W':
                    wood += 1
            vals.append(wood / float(len(pix)))
        vals = sorted(vals)
        scored.append((vals[int(0.75 * (len(vals) - 1))], label, len(pix)))
    scored = sorted(scored, key=neg_first)
    report["video_scores"] = [(round(s, 2), lab, n) for s, lab, n in scored[:8]]
    if scored[0][0] < 0.3:
        return None
    return scored[0][1]


def pca2(points):
    n = float(len(points))
    my = sum(p[0] for p in points) / n
    mx = sum(p[1] for p in points) / n
    syy = sum((p[0] - my) ** 2 for p in points) / n
    sxx = sum((p[1] - mx) ** 2 for p in points) / n
    sxy = sum((p[0] - my) * (p[1] - mx) for p in points) / n
    tr = syy + sxx
    det = syy * sxx - sxy * sxy
    disc = math.sqrt(max(0.0, tr * tr / 4.0 - det))
    l1 = tr / 2.0 + disc
    l2 = max(0.0, tr / 2.0 - disc)
    # major axis direction (dy, dx)
    if abs(sxy) > 1e-9:
        vy, vx = l1 - sxx, sxy
    elif syy >= sxx:
        vy, vx = 1.0, 0.0
    else:
        vy, vx = 0.0, 1.0
    nv = math.sqrt(vy * vy + vx * vx)
    return my, mx, l1, l2, vy / nv, vx / nv


def find_tools_2d(grid):
    """Connected teal+shaft+pink structures that contain both a teal handle and a pink head."""
    tools = []
    for pix in components(grid, ('T', 'S', 'P'), 15):
        tpix = [p for p in pix if grid[p[0]][p[1]] == 'T']
        ppix = [p for p in pix if grid[p[0]][p[1]] == 'P']
        spix = [p for p in pix if grid[p[0]][p[1]] == 'S']
        if len(tpix) < 8 or len(ppix) < 6:
            continue
        ty, tx, tl1, tl2, tvy, tvx = pca2(tpix)
        py, px, pl1, pl2, pvy, pvx = pca2(ppix)
        handle_len = math.sqrt(12.0 * tl1)
        dist = math.sqrt((py - ty) ** 2 + (px - tx) ** 2)
        ys = [p[0] for p in ppix]
        xs = [p[1] for p in ppix]
        bw = max(xs) - min(xs) + 1
        bh = max(ys) - min(ys) + 1
        pset = set(ppix)
        inner = sum(1 for (y, x) in ppix if (y + 1, x) in pset and (y - 1, x) in pset and (y, x + 1) in pset and (y, x - 1) in pset)
        tools.append({"n": len(pix), "nt": len(tpix), "np": len(ppix), "ns": len(spix),
                      "ty": ty, "tx": tx, "py": py, "px": px,
                      "ratio": dist / max(1.0, handle_len), "rel_area": len(ppix) / float(len(tpix)),
                      "fill": len(ppix) / float(bw * bh), "inner": inner / float(len(ppix)),
                      "pel": math.sqrt(pl1 / max(1e-6, pl2)), "pix": pix})
    return tools


def tool_kind_2d(tool):
    if tool["ratio"] < 2.45:
        return "scoop"
    if tool["ratio"] < 2.9 and tool["rel_area"] > 1.5:
        return "scoop"
    if tool["fill"] < 0.59:
        return "hook"
    return "poke"


# ---------------------------------------------------------------- shared geometry
def contact_offset(cube, u):
    """Distance from cube centre to its boundary along unit direction u."""
    h = cube["half"]
    if cube["yaw"] is None:
        return h * 1.12
    ang = wrap(math.atan2(u[1], u[0]) - cube["yaw"])
    return h / max(abs(math.cos(ang)), abs(math.sin(ang)), 0.7071)


def tool_point(gx, gy, phi, s, l):
    d = (math.cos(phi), math.sin(phi))
    n = (-d[1], d[0])
    return (gx + s * d[0] + l * n[0], gy + s * d[1] + l * n[1])


def gripper_for(px, py, phi, s, l):
    """Gripper xy that puts tool-frame point (s, l) at world (px, py) with tool axis phi."""
    d = (math.cos(phi), math.sin(phi))
    n = (-d[1], d[0])
    return (px - s * d[0] - l * n[0], py - s * d[1] - l * n[1])


def refresh_cube(table, previous):
    try:
        sc = perceive(False)
        sc["table"] = table
        c = locate_cube(sc)
        if c is not None:
            if previous is not None and c.get("yaw") is None:
                c["yaw"] = previous.get("yaw")
            return c
    except Exception as exc:
        print("[cube] refresh failed", exc)
    return previous


def fit_ramp(scene):
    table = scene["table"]
    comps = components(scene["grid"], ('B',), 60)
    if not comps:
        return None
    comp = max(comps, key=len)
    pts = cloud_from_pixels(subsample(comp, 1200), scene, "ramp")
    pts = [p for p in pts if table + 0.002 < p[2] < table + 0.4]
    if len(pts) < 30:
        return None
    sel = pts
    plane = None
    for it in range(3):
        n = float(len(sel))
        mx = sum(p[0] for p in sel) / n
        my = sum(p[1] for p in sel) / n
        mz = sum(p[2] for p in sel) / n
        sxx = sum((p[0] - mx) ** 2 for p in sel)
        syy = sum((p[1] - my) ** 2 for p in sel)
        sxy = sum((p[0] - mx) * (p[1] - my) for p in sel)
        sxz = sum((p[0] - mx) * (p[2] - mz) for p in sel)
        syz = sum((p[1] - my) * (p[2] - mz) for p in sel)
        det = sxx * syy - sxy * sxy
        if abs(det) < 1e-12:
            return None
        a = (sxz * syy - syz * sxy) / det
        b = (syz * sxx - sxz * sxy) / det
        c = mz - a * mx - b * my
        plane = (a, b, c)
        res = [abs(a * p[0] + b * p[1] + c - p[2]) for p in pts]
        thr = max(0.004, quantile(res, 0.6) * 2.0) if it == 0 else 0.008
        nsel = [p for p, r in zip(pts, res) if r < thr]
        if len(nsel) < 20:
            break
        sel = nsel
    a, b, c = plane
    slope = math.sqrt(a * a + b * b)
    if slope < 0.08 or slope > 1.5:
        print("[ramp] implausible slope", slope)
        return None
    down = (-a / slope, -b / slope)
    info = {"a": a, "b": b, "c": c, "slope": slope, "grade": math.atan(slope), "down": down,
            "zmax": quantile([p[2] for p in sel], 0.97), "points": sel}
    print("[ramp] grade_deg", round(math.degrees(info["grade"]), 1), "down_deg",
          round(math.degrees(math.atan2(down[1], down[0])), 1), "height", round(info["zmax"] - table, 3))
    return info


def tool_offset(s, l, dz, tilt):
    """Tool-frame point (s along axis, l lateral, dz up) relative to the TCP after tilting the
    tool axis down by `tilt`: returns (horizontal along-axis, lateral, vertical)."""
    c = math.cos(tilt)
    sn = math.sin(tilt)
    return (s * c + dz * sn, l, dz * c - s * sn)


def clearance3(obst, segs3, hand_path):
    """Smallest horizontal distance from raised obstacle points to the swept tool segments.
    segs3: (ax, ay, az, bx, by, bz) tool centre-lines; points well below the line are ignored.
    hand_path: (ax, ay, bx, by, z) gripper-body path; points above z - 0.02 count."""
    best = 1.0
    for p in obst:
        for (ax, ay, az, bx, by, bz) in segs3:
            dx = bx - ax
            dy = by - ay
            ll = dx * dx + dy * dy
            t = 0.0 if ll < 1e-12 else clamp(((p[0] - ax) * dx + (p[1] - ay) * dy) / ll, 0.0, 1.0)
            zl = az + t * (bz - az)
            if p[2] < zl - 0.012:
                continue
            d = math.sqrt((p[0] - ax - t * dx) ** 2 + (p[1] - ay - t * dy) ** 2)
            if d < best:
                best = d
        for (ax, ay, bx, by, z) in hand_path:
            if p[2] < z - 0.02:
                continue
            d = max(0.0, seg_point_dist(p[0], p[1], ax, ay, bx, by) - 0.03)
            if d < best:
                best = d
    return best


def choose_plan(geo, base_angle, thetas, tilts_deg, geom_fn, obst, label):
    """Search grasp flip delta, tool-angle offset theta and tool tilt.  geom_fn(phi, tilt) returns
    (poses, segs3, hand_path) where poses are gripper (x, y, z) that must be IK-reachable."""
    cands = []
    for theta_deg in thetas:
        phi = wrap(base_angle + math.radians(theta_deg))
        for tdeg in tilts_deg:
            tilt = math.radians(tdeg)
            poses, segs3, hand = geom_fn(phi, tilt)
            clr = clearance3(obst, segs3, hand) if obst else 1.0
            for delta in (0.0, math.pi):
                yaw = wrap(phi - delta)
                gyaw = wrap(geo["axis"] - delta)
                cost = abs(theta_deg) / 60.0 * 0.6 + abs(wrap(yaw - STATE["yaw_home"])) / math.pi * 0.8 \
                    + abs(wrap(gyaw - STATE["yaw_home"])) / math.pi * 0.4 + tdeg / 18.0 * 0.25
                if clr < 0.03:
                    cost += 3.0 * (0.03 - clr) / 0.03
                cands.append((cost, delta, phi, theta_deg, tilt, clr, poses, yaw, gyaw))
    cands = sorted(cands, key=first_item)
    checked = 0
    for cand in cands:
        if checked >= 16:
            break
        cost, delta, phi, theta_deg, tilt, clr, poses, yaw, gyaw = cand
        checked += 1
        reach = ik_ok((geo["hx"], geo["hy"], geo["grasp_z"]), gyaw)
        for p in poses:
            if not reach:
                break
            reach = ik_ok(p, yaw, tilt, phi)
        print("[plan]", label, "theta", theta_deg, "tilt_deg", round(math.degrees(tilt), 1), "delta", round(delta, 2),
              "clearance", round(clr, 3), "cost", round(cost, 2), "reach", reach)
        if reach:
            return cand
    return None


def first_item(item):
    return item[0]


# ---------------------------------------------------------------- POKE: push with stick tool
def do_poke(scene, tool, cube, target):
    table = scene["table"]
    geo = tool_geometry(scene, tool)
    if geo is None:
        raise ValueError("poke tool geometry unavailable")
    loc = geo["head_local"]
    r_tip = clamp((geo["head_top"] - table) / 2.0, 0.008, 0.03)
    tops = [p for p in loc if p[2] > geo["head_top"] - 0.6 * r_tip] or loc
    tip_s = sum(p[0] for p in tops) / len(tops)
    tip_l = sum(p[1] for p in tops) / len(tops)
    tip_dz = (table + r_tip) - geo["grasp_z"]
    tip_zdes = table + r_tip + 0.003
    note("poke_tip", [round(tip_s, 3), round(tip_l, 3), round(r_tip, 3), round(tip_dz, 3)])
    carry_z = table + 0.25
    tx, ty = target["x"], target["y"]
    u, dist = unit2(tx - cube["x"], ty - cube["y"])
    off = contact_offset(cube, u)
    gap = 0.035
    obst = obstacle_points(scene, set(tool["pix"]))

    def layout(phi, tilt, c, uu, dd, gp):
        sh, lh, dzh = tool_offset(tip_s, tip_l, tip_dz, tilt)
        zg = tip_zdes - dzh
        t0 = (c["x"] - uu[0] * (off + r_tip + gp), c["y"] - uu[1] * (off + r_tip + gp))
        t1 = (c["x"] + uu[0] * (dd - off - r_tip), c["y"] + uu[1] * (dd - off - r_tip))
        g0 = gripper_for(t0[0], t0[1], phi, sh, lh)
        g1 = gripper_for(t1[0], t1[1], phi, sh, lh)
        return t0, t1, g0, g1, zg

    def geom(phi, tilt):
        t0, t1, g0, g1, zg = layout(phi, tilt, cube, u, dist, gap)
        segs3 = [(t0[0], t0[1], tip_zdes, g0[0], g0[1], zg), (t1[0], t1[1], tip_zdes, g1[0], g1[1], zg)]
        hand = [(g0[0], g0[1], g1[0], g1[1], zg)]
        return [(g0[0], g0[1], zg), (g1[0], g1[1], zg)], segs3, hand

    base = math.atan2(u[1], u[0])
    plan = choose_plan(geo, base, (0, 20, -20, 40, -40, 55, -55), (3, 10, 18), geom, obst, "poke")
    if plan is None:
        print("[poke] no reachable approach found; using straight approach")
        dl = 0.0 if abs(wrap(base - geo["axis"])) < math.pi / 2 else math.pi
        plan = (0.0, dl, base, 0, math.radians(3), 0.0, [], wrap(base - dl), wrap(geo["axis"] - dl))
    cost, delta, phi, theta_deg, tilt, clr, poses, yaw_use, gyaw_plan = plan
    note("poke_plan", {"theta_deg": theta_deg, "tilt_deg": round(math.degrees(tilt), 1), "delta": round(delta, 2),
                       "clearance": round(clr, 3), "dist": round(dist, 3)})
    delta, gyaw = grasp_tool(scene, geo, delta)
    yaw = gyaw
    here = (geo["hx"], geo["hy"])
    down = False
    gcur = None
    phi_prev = None
    c = cube
    zg = None
    hover_extra = 2.0 * cube["half"] + 0.03
    last_c = None
    for it in range(7):
        if it > 0:
            c = refresh_cube(table, c)
        u, dist = unit2(tx - c["x"], ty - c["y"])
        print("[poke] iter", it, "cube", round(c["x"], 3), round(c["y"], 3), "remaining", round(dist, 4))
        if dist < 0.009 or STATE["steps"] > STATE["budget"] - 80:
            break
        off = contact_offset(c, u)
        phi = wrap(math.atan2(u[1], u[0]) + math.radians(theta_deg))
        gp = gap if it == 0 else 0.02
        moved = 1.0
        if last_c is not None:
            moved = math.sqrt((c["x"] - last_c["x"]) ** 2 + (c["y"] - last_c["y"]) ** 2)
        if last_c is not None and moved < 0.004:
            gp = 0.03
        t0, t1, g0, g1, zg = layout(phi, tilt, c, u, dist, gp)
        new_yaw = wrap(phi - delta)
        if down:
            back = (gcur[0] - g0[0], gcur[1] - g0[1])
            along = back[0] * u[0] + back[1] * u[1]
            perp = math.sqrt(max(0.0, back[0] ** 2 + back[1] ** 2 - along ** 2))
            if phi_prev is not None and abs(wrap(phi - phi_prev)) < 0.12 and perp < 0.008 and along > -0.005 \
                    and moved >= 0.004:
                linear_move((gcur[0], gcur[1], zg), (g0[0], g0[1], zg), new_yaw, "poke_back", seg_len=0.03,
                            tilt=tilt, tilt_dir=phi)
            else:
                move((gcur[0], gcur[1], zg + hover_extra), yaw, "poke_raise", tilt=tilt, tilt_dir=phi_prev,
                     tol=0.01, max_steps=120)
                yaw = rotate_in_place(gcur, zg + hover_extra, yaw, new_yaw, "poke_hover")
                move((g0[0], g0[1], zg + hover_extra), new_yaw, "poke_hover_start", tilt=tilt, tilt_dir=phi,
                     tol=0.01, max_steps=150)
                move((g0[0], g0[1], zg), new_yaw, "poke_lower", tilt=tilt, tilt_dir=phi, tol=0.006, max_steps=120)
        else:
            yaw = rotate_in_place(here, carry_z, yaw, new_yaw, "poke_carry")
            move((g0[0], g0[1], carry_z), new_yaw, "poke_above_start", tol=0.015, max_steps=300)
            move((g0[0], g0[1], zg + hover_extra), new_yaw, "poke_hover_start", tilt=tilt, tilt_dir=phi,
                 tol=0.01, max_steps=200)
            move((g0[0], g0[1], zg), new_yaw, "poke_lower", tilt=tilt, tilt_dir=phi, tol=0.006, max_steps=150)
        yaw = new_yaw
        seg = dist if dist <= 0.13 else 0.10
        travel = gp + seg
        g1 = (g0[0] + u[0] * travel, g0[1] + u[1] * travel)
        linear_move((g0[0], g0[1], zg), (g1[0], g1[1], zg), yaw, "poke_push", seg_len=0.02, tilt=tilt, tilt_dir=phi)
        gb = (g1[0] - u[0] * 0.008, g1[1] - u[1] * 0.008)
        move((gb[0], gb[1], zg), yaw, "poke_release", tilt=tilt, tilt_dir=phi, tol=0.008, max_steps=60)
        gcur = gb
        phi_prev = phi
        last_c = c
        down = True
    if gcur is not None and zg is not None:
        move((gcur[0], gcur[1], zg + hover_extra + 0.03), yaw, "poke_lift", tilt=tilt, tilt_dir=phi_prev,
             tol=0.02, max_steps=120)
    note("poke_final_cube", None if c is None else [round(c["x"], 3), round(c["y"], 3)])


# ---------------------------------------------------------------- HOOK: pull with hook tool
def do_hook(scene, tool, cube, target):
    table = scene["table"]
    geo = tool_geometry(scene, tool)
    if geo is None:
        raise ValueError("hook tool geometry unavailable")
    loc = geo["head_local"]
    h = cube["half"]
    mean_l = sum(p[1] for p in loc) / len(loc)
    side = 1.0 if mean_l >= 0 else -1.0
    lats = [side * p[1] for p in loc]
    l_max = quantile(lats, 0.95)
    s_end = quantile([p[0] for p in loc], 0.95)
    bar = [p for p in loc if 0.3 * l_max <= side * p[1] <= 0.8 * l_max]
    s_inner = quantile([p[0] for p in bar], 0.1) if len(bar) >= 3 else s_end - 0.012
    s_inner = clamp(s_inner, s_end - 0.03, s_end - 0.004)
    leg = [p for p in loc if p[0] < s_inner - 0.004 and side * p[1] > 0.4 * l_max]
    l_leg = quantile([side * p[1] for p in leg], 0.1) if len(leg) >= 3 else l_max - 0.008
    lo = h + 0.010
    hi = l_leg - h - 0.004
    l_c = 0.5 * (lo + hi) if hi > lo else lo
    gap = 0.025
    s_c = s_inner - h - gap
    head_z0 = median([p[2] for p in loc])
    head_dz = head_z0 - geo["grasp_z"]
    head_zdes = head_z0 + 0.003
    note("hook_head", {"side": side, "l_max": round(l_max, 3), "s_end": round(s_end, 3), "s_inner": round(s_inner, 3),
                       "l_leg": round(l_leg, 3), "l_c": round(l_c, 3), "s_c": round(s_c, 3), "head_dz": round(head_dz, 3)})
    carry_z = table + 0.25
    tx, ty = target["x"], target["y"]
    u, dist = unit2(tx - cube["x"], ty - cube["y"])
    obst = obstacle_points(scene, set(tool["pix"]))

    def layout(phi, tilt, c):
        sc_h, lc_h, dzc = tool_offset(s_c, side * l_c, head_dz, tilt)
        zg = head_zdes - dzc
        g0 = gripper_for(c["x"], c["y"], phi, sc_h, lc_h)
        return g0, zg

    def geom(phi, tilt):
        g0, zg = layout(phi, tilt, cube)
        g1 = (g0[0] + u[0] * (gap + dist), g0[1] + u[1] * (gap + dist))
        se_h, zero, dze = tool_offset(s_end, 0.0, head_dz, tilt)
        e0 = tool_point(g0[0], g0[1], phi, se_h, 0.0)
        e1 = tool_point(g1[0], g1[1], phi, se_h, 0.0)
        f0 = tool_point(g0[0], g0[1], phi, se_h, side * l_max)
        f1 = tool_point(g1[0], g1[1], phi, se_h, side * l_max)
        ze = zg + dze
        segs3 = [(g0[0], g0[1], zg, e0[0], e0[1], ze), (g1[0], g1[1], zg, e1[0], e1[1], ze),
                 (e0[0], e0[1], ze, f0[0], f0[1], ze), (e0[0], e0[1], ze, e1[0], e1[1], ze),
                 (f0[0], f0[1], ze, f1[0], f1[1], ze)]
        hand = [(g0[0], g0[1], g1[0], g1[1], zg)]
        return [(g0[0], g0[1], zg), (g1[0], g1[1], zg)], segs3, hand

    base = math.atan2(-u[1], -u[0])
    plan = choose_plan(geo, base, (0, 12, -12, 24, -24), (3, 8, 14), geom, obst, "hook")
    if plan is None:
        print("[hook] no reachable approach found; using straight approach")
        dl = 0.0 if abs(wrap(base - geo["axis"])) < math.pi / 2 else math.pi
        plan = (0.0, dl, base, 0, math.radians(3), 0.0, [], wrap(base - dl), wrap(geo["axis"] - dl))
    cost, delta, phi, theta_deg, tilt, clr, poses, yaw_use, gyaw_plan = plan
    note("hook_plan", {"theta_deg": theta_deg, "tilt_deg": round(math.degrees(tilt), 1), "delta": round(delta, 2),
                       "clearance": round(clr, 3), "dist": round(dist, 3)})
    delta, gyaw = grasp_tool(scene, geo, delta)
    yaw = wrap(phi - delta)
    rotate_in_place((geo["hx"], geo["hy"]), carry_z, gyaw, yaw, "hook_carry")
    c = cube
    gcur = None
    zg = None
    hover_extra = 2.0 * h + 0.035
    for attempt in range(2):
        g0, zg = layout(phi, tilt, c)
        if attempt == 0:
            move((g0[0], g0[1], carry_z), yaw, "hook_above_start", tol=0.015, max_steps=300)
        else:
            move((gcur[0], gcur[1], zg + hover_extra), yaw, "hook_raise", tilt=tilt, tilt_dir=phi, tol=0.01, max_steps=120)
        move((g0[0], g0[1], zg + hover_extra), yaw, "hook_hover", tilt=tilt, tilt_dir=phi, tol=0.01, max_steps=200)
        move((g0[0], g0[1], zg), yaw, "hook_lower", tilt=tilt, tilt_dir=phi, tol=0.006, max_steps=150)
        rem_total = (tx - c["x"]) * u[0] + (ty - c["y"]) * u[1]
        first = gap + 0.6 * max(0.0, rem_total)
        g1 = (g0[0] + u[0] * first, g0[1] + u[1] * first)
        linear_move((g0[0], g0[1], zg), (g1[0], g1[1], zg), yaw, "hook_pull", seg_len=0.02, tilt=tilt, tilt_dir=phi)
        gcur = g1
        before = c
        c = refresh_cube(table, c)
        moved = math.sqrt((c["x"] - before["x"]) ** 2 + (c["y"] - before["y"]) ** 2)
        print("[hook] attempt", attempt, "cube moved", round(moved, 4), "expected", round(first - gap, 4))
        if moved > 0.3 * (first - gap) or first - gap < 0.02:
            break
        if STATE["steps"] > STATE["budget"] - 300:
            break
    for it in range(3):
        rem = (tx - c["x"]) * u[0] + (ty - c["y"]) * u[1]
        print("[hook] iter", it, "cube", round(c["x"], 3), round(c["y"], 3), "remaining_along", round(rem, 4))
        if rem < 0.006 or STATE["steps"] > STATE["budget"] - 60:
            break
        rem = min(rem, 0.2)
        g2 = (gcur[0] + u[0] * rem, gcur[1] + u[1] * rem)
        before = c
        linear_move((gcur[0], gcur[1], zg), (g2[0], g2[1], zg), yaw, "hook_pull_more", seg_len=0.02, tilt=tilt, tilt_dir=phi)
        gcur = g2
        c = refresh_cube(table, c)
        moved = math.sqrt((c["x"] - before["x"]) ** 2 + (c["y"] - before["y"]) ** 2)
        if moved < 0.3 * rem:
            print("[hook] cube not following; stop pulling")
            break
    gb = (gcur[0] - u[0] * 0.012, gcur[1] - u[1] * 0.012)
    move((gb[0], gb[1], zg), yaw, "hook_release", tilt=tilt, tilt_dir=phi, tol=0.008, max_steps=60)
    move((gb[0], gb[1], zg + hover_extra + 0.03), yaw, "hook_lift", tilt=tilt, tilt_dir=phi, tol=0.02, max_steps=120)
    note("hook_final_cube", None if c is None else [round(c["x"], 3), round(c["y"], 3)])


# ---------------------------------------------------------------- BALL: roll a ball down the ramp
def do_ball(scene, cube, target):
    table = scene["table"]
    comp = largest_comp(scene, ('Y',), 8)
    if comp is None:
        raise ValueError("ball not visible")
    pts = robust_cloud(cloud_from_pixels(comp, scene, "ball"), table, 0.06)
    pts = [p for p in pts if p[2] > table + 0.003]
    if len(pts) < 5:
        raise ValueError("ball cloud too small")
    zmax = quantile([p[2] for p in pts], 0.97)
    r = clamp((zmax - table) / 2.0, 0.012, 0.04)
    tops = [p for p in pts if p[2] > zmax - 0.5 * r] or pts
    bx = sum(p[0] for p in tops) / len(tops)
    by = sum(p[1] for p in tops) / len(tops)
    ramp = fit_ramp(scene)
    if ramp is None:
        raise ValueError("ramp not found")
    ur = ramp["down"]
    m = ramp["slope"]
    tx, ty = target["x"], target["y"]
    dist = math.sqrt((tx - cube["x"]) ** 2 + (ty - cube["y"]) ** 2)
    hmax = ramp["zmax"] - table
    h_rel = clamp(0.35 * dist, 0.015, max(0.015, hmax - r - 0.008))
    zc = ramp["a"] * cube["x"] + ramp["b"] * cube["y"] + ramp["c"] - table
    s = (h_rel - zc) / m
    rx = cube["x"] - ur[0] * s
    ry = cube["y"] - ur[1] * s
    nr = (-ur[1], ur[0])
    near = [p for p in ramp["points"] if abs(-(p[0] - cube["x"]) * ur[0] - (p[1] - cube["y"]) * ur[1] - s) < 0.04]
    if near:
        ws = [(p[0] - cube["x"]) * nr[0] + (p[1] - cube["y"]) * nr[1] for p in near]
        wlo = quantile(ws, 0.05) + r + 0.005
        whi = quantile(ws, 0.95) - r - 0.005
        w = 0.0
        if wlo <= whi:
            w = clamp(0.0, wlo, whi)
        else:
            w = 0.5 * (wlo + whi)
        rx += nr[0] * w
        ry += nr[1] * w
    release_z = table + h_rel + r / math.cos(ramp["grade"]) + 0.006
    carry_z = max(table + 0.16, ramp["zmax"] + 0.09)
    note("ball_plan", {"r": round(r, 3), "h_rel": round(h_rel, 3), "s": round(s, 3), "dist": round(dist, 3),
                       "release": [round(rx, 3), round(ry, 3), round(release_z - table, 3)]})
    yaw = sym_yaw(math.atan2(ur[1], ur[0]))
    grip_open()
    move((bx, by, carry_z), yaw, "above_ball", tol=0.02, max_steps=300)
    move((bx, by, table + 2 * r + 0.06), yaw, "pre_ball", tol=0.01, max_steps=200)
    move((bx, by, table + r + 0.002), yaw, "ball_grasp", tol=0.006, max_steps=150)
    grip_close()
    move((bx, by, table + 2 * r + 0.06), yaw, "ball_lift", tol=0.01, max_steps=150)
    move((bx, by, carry_z), yaw, "ball_carry", tol=0.015, max_steps=200)
    move((rx, ry, carry_z), yaw, "above_release", tol=0.015, max_steps=300)
    move((rx, ry, release_z + 0.04), yaw, "pre_release", tol=0.01, max_steps=150)
    move((rx, ry, release_z), yaw, "release_pose", tol=0.005, max_steps=120)
    grip_open()
    move((rx, ry, release_z + 0.12), yaw, "retreat", tol=0.02, max_steps=120)
    wait_ticks(90, 1.0)


# ---------------------------------------------------------------- CUE: strike with the pivoted cue
def do_cue(scene, cube, target):
    table = scene["table"]
    comp = largest_comp(scene, ('C',), 8)
    if comp is None:
        raise ValueError("cue not visible")
    pts = robust_cloud(cloud_from_pixels(comp, scene, "cue"), table, 0.35)
    if len(pts) < 8:
        raise ValueError("cue cloud too small")
    n = float(len(pts))
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    sxx = sum((p[0] - mx) ** 2 for p in pts) / n
    syy = sum((p[1] - my) ** 2 for p in pts) / n
    sxy = sum((p[0] - mx) * (p[1] - my) for p in pts) / n
    ang = 0.5 * math.atan2(2 * sxy, sxx - syy)
    e = (math.cos(ang), math.sin(ang))
    ss = [(p[0] - mx) * e[0] + (p[1] - my) * e[1] for p in pts]
    lo = quantile(ss, 0.15)
    hi = quantile(ss, 0.85)
    end_lo = (mx + e[0] * quantile(ss, 0.02), my + e[1] * quantile(ss, 0.02))
    end_hi = (mx + e[0] * quantile(ss, 0.98), my + e[1] * quantile(ss, 0.98))
    dlo = (end_lo[0] - cube["x"]) ** 2 + (end_lo[1] - cube["y"]) ** 2
    dhi = (end_hi[0] - cube["x"]) ** 2 + (end_hi[1] - cube["y"]) ** 2
    if dhi < dlo:
        e = (-e[0], -e[1])
        ss = [-sv for sv in ss]
    # e now points from the tip (end nearer the cube) towards the rear / pivot
    s_tip = quantile(ss, 0.02)
    s_rear = quantile(ss, 0.98)
    sm = sum(ss) / n
    zm = sum(p[2] for p in pts) / n
    var = sum((sv - sm) ** 2 for sv in ss)
    k = sum((sv - sm) * (p[2] - zm) for sv, p in zip(ss, pts)) / max(1e-9, var)
    k = clamp(k, -0.6, 0.6)
    pivot = (mx + e[0] * s_rear, my + e[1] * s_rear)
    tip = (mx + e[0] * s_tip, my + e[1] * s_tip)
    # the raised butt behind the pivot: dark components touching the rear end of the tan shaft
    grasp = None
    grasp_z = None
    try:
        iy, ix, il1, il2, ivy, ivx = pca2(comp)
        proj = [(p[0] - iy) * ivy + (p[1] - ix) * ivx for p in comp]
        pa = comp[proj.index(min(proj))]
        pb = comp[proj.index(max(proj))]
        cpx = largest_comp(scene, ('R',), 6)
        cy0 = sum(p[0] for p in cpx) / float(len(cpx))
        cx0 = sum(p[1] for p in cpx) / float(len(cpx))
        rear_px = pa if (pa[0] - cy0) ** 2 + (pa[1] - cx0) ** 2 > (pb[0] - cy0) ** 2 + (pb[1] - cx0) ** 2 else pb
        butt_pix = []
        for gc in components(scene["grid"], ('G',), 8):
            if len(gc) > 2500:
                continue
            near = False
            for q in gc:
                if abs(q[0] - rear_px[0]) <= 8 and abs(q[1] - rear_px[1]) <= 8:
                    near = True
                    break
            if near:
                butt_pix.extend(gc)
        if butt_pix:
            bpts = cloud_from_pixels(subsample(butt_pix, 600), scene, "cue_butt")
            bpts = [p for p in bpts if table + 0.008 < p[2] < table + 0.3
                    and (p[0] - pivot[0]) ** 2 + (p[1] - pivot[1]) ** 2 < 0.2 ** 2]
            sel = []
            for p in bpts:
                sb = (p[0] - pivot[0]) * e[0] + (p[1] - pivot[1]) * e[1]
                lb = -(p[0] - pivot[0]) * e[1] + (p[1] - pivot[1]) * e[0]
                if 0.03 <= sb <= 0.12 and abs(lb) < 0.03:
                    sel.append(p)
            if len(sel) >= 4:
                grasp = (median(p[0] for p in sel), median(p[1] for p in sel))
                grasp_z = clamp(median(p[2] for p in sel) - 0.008, table + 0.015, table + 0.3)
                note("cue_butt_points", len(sel))
    except Exception as exc:
        print("[cue] butt search failed", exc)
    if grasp is None:
        gs = s_rear + 0.06
        grasp = (mx + e[0] * gs, my + e[1] * gs)
        grasp_z = clamp(zm + k * (gs - sm) + 0.005, table + 0.015, table + 0.25)
    front = s_rear - s_tip
    fdes, pc_dist = unit2(cube["x"] - pivot[0], cube["y"] - pivot[1])
    f0 = (-e[0], -e[1])
    dlt = wrap(math.atan2(fdes[1], fdes[0]) - math.atan2(f0[1], f0[0]))
    dlt = clamp(dlt, -math.radians(75), math.radians(75))
    tx, ty = target["x"], target["y"]
    dist = math.sqrt((tx - cube["x"]) ** 2 + (ty - cube["y"]) ** 2)
    note("cue_plan", {"pivot": [round(pivot[0], 3), round(pivot[1], 3)], "front": round(front, 3), "slope": round(k, 3),
                      "grasp_z": round(grasp_z - table, 3), "aim_deg": round(math.degrees(dlt), 1), "dist": round(dist, 3)})
    yaw = sym_yaw(math.atan2(e[1], e[0]))
    grip_open()
    move((grasp[0], grasp[1], grasp_z + 0.15), yaw, "above_cue", tol=0.02, max_steps=300)
    move((grasp[0], grasp[1], grasp_z + 0.05), yaw, "pre_cue", tol=0.01, max_steps=150)
    move((grasp[0], grasp[1], grasp_z), yaw, "cue_grasp", tol=0.006, max_steps=120)
    grip_close()
    nrot = max(1, int(math.ceil(abs(math.degrees(dlt)) / 6.0)))
    rel = (grasp[0] - pivot[0], grasp[1] - pivot[1])
    for i in range(1, nrot + 1):
        a = dlt * i / nrot
        rr = rot2(rel, a)
        move((pivot[0] + rr[0], pivot[1] + rr[1], grasp_z), yaw + a, "cue_aim" + str(i), tol=0.008, max_steps=80)
    yaw = yaw + dlt
    rr = rot2(rel, dlt)
    g = (pivot[0] + rr[0], pivot[1] + rr[1])
    gap_tip = max(0.0, pc_dist - contact_offset(cube, fdes) - front)
    retract = 0.02
    gback = (g[0] - fdes[0] * retract, g[1] - fdes[1] * retract)
    zback = grasp_z + k * retract
    move((gback[0], gback[1], zback), yaw, "cue_retract", tol=0.006, max_steps=80)
    stroke = retract + gap_tip + 0.03
    speed = clamp(1.4 * math.sqrt(max(dist, 0.01)), 0.35, 0.9)
    spacing = speed * 0.05
    nway = max(2, int(math.ceil(stroke / spacing)))
    note("cue_strike", {"stroke": round(stroke, 3), "speed": round(speed, 2), "waypoints": nway})
    seed = None
    try:
        seed = [float(v) for v in get_robot_state().joint_positions["primary"]]
    except Exception:
        seed = None
    qs = []
    for i in range(1, nway + 1):
        d = stroke * i / nway
        p = (gback[0] + fdes[0] * d, gback[1] + fdes[1] * d, zback - k * d)
        q = ik_joints(p, yaw, seed=seed)
        if q is None:
            break
        qs.append(q)
        seed = q
    struck = False
    if len(qs) == nway:
        for q in qs:
            if joint_action(q, 0.0) is None:
                break
            struck = True
    if not struck:
        pend = (gback[0] + fdes[0] * stroke, gback[1] + fdes[1] * stroke, zback - k * stroke)
        move(pend, yaw, "cue_strike_fallback", tol=0.01, max_steps=40)
    wait_ticks(80, 0.0)


# ---------------------------------------------------------------- SCOOP: carry with the pan
def do_scoop(scene, tool, cube, target):
    table = scene["table"]
    geo = tool_geometry(scene, tool)
    if geo is None:
        raise ValueError("scoop geometry unavailable")
    loc = geo["head_local"]
    s_front = quantile([p[0] for p in loc], 0.97)
    s_back = quantile([p[0] for p in loc], 0.03)
    rim = [p for p in geo.get("shaft_local", []) if p[0] > s_back - 0.005 and abs(p[1]) < 0.06]
    if len(rim) >= 4:
        s_front = max(s_front, quantile([p[0] for p in rim], 0.97))
    pan_len = max(0.03, s_front - s_back)
    ramp = fit_ramp(scene)
    tx, ty = target["x"], target["y"]
    if ramp is not None:
        pdir = (-ramp["down"][0], -ramp["down"][1])
    else:
        pdir, dd = unit2(tx - cube["x"], ty - cube["y"])
    off = contact_offset(cube, pdir)
    pitch_load = 0.13
    push_z = geo["grasp_z"] + s_front * math.sin(pitch_load) + 0.004
    carry_z = table + 0.25
    lead = off + 0.015
    if ramp is not None:
        zc = ramp["a"] * cube["x"] + ramp["b"] * cube["y"] + ramp["c"] - table
        d_toe = clamp(-zc / ramp["slope"], 0.0, 0.25)
        travel = max(lead + d_toe + 0.035, lead + 0.8 * pan_len + off)
    else:
        travel = lead + 0.8 * pan_len + off
    travel = min(travel, 0.24)
    phi = math.atan2(pdir[1], pdir[0])
    front_h = s_front * math.cos(pitch_load)
    g0 = (cube["x"] - pdir[0] * lead - math.cos(phi) * front_h, cube["y"] - pdir[1] * lead - math.sin(phi) * front_h)
    best = None
    for dl in (0.0, math.pi):
        yaw_use = wrap(phi - dl)
        cost = abs(wrap(yaw_use - STATE["yaw_home"])) + 0.5 * abs(wrap(geo["axis"] - dl - STATE["yaw_home"]))
        if best is None or cost < best[0]:
            best = (cost, dl)
    delta = best[1]
    note("scoop_plan", {"s_front": round(s_front, 3), "pan_len": round(pan_len, 3), "travel": round(travel, 3),
                        "push_dir_deg": round(math.degrees(phi), 1), "ramp": ramp is not None})
    delta, gyaw = grasp_tool(scene, geo, delta)
    yaw = wrap(phi - delta)
    rotate_in_place((geo["hx"], geo["hy"]), carry_z, gyaw, yaw, "scoop_carry")
    # pitch is applied about the horizontal axis perpendicular to the pan direction phi
    move((g0[0], g0[1], carry_z), yaw, "scoop_above_start", tol=0.015, max_steps=300)
    move((g0[0], g0[1], push_z + 0.05), yaw, "scoop_hover", tilt=pitch_load, tilt_dir=phi, tol=0.01, max_steps=200)
    move((g0[0], g0[1], push_z), yaw, "scoop_lower", tilt=pitch_load, tilt_dir=phi, tol=0.006, max_steps=150)
    nseg = max(2, int(math.ceil(travel / 0.02)))
    gcur = g0
    for i in range(1, nseg + 1):
        f = i / float(nseg)
        pitch = pitch_load if f < 0.7 else 0.19
        gcur = (g0[0] + pdir[0] * travel * f, g0[1] + pdir[1] * travel * f)
        move((gcur[0], gcur[1], push_z), yaw, "scoop_push" + str(i), tilt=pitch, tilt_dir=phi, tol=0.006, max_steps=80)
    move((gcur[0], gcur[1], push_z + 0.025), yaw, "scoop_lift", tilt=0.055, tilt_dir=phi, tol=0.008, max_steps=100)
    gw = (gcur[0] - pdir[0] * 0.02, gcur[1] - pdir[1] * 0.02)
    move((gw[0], gw[1], push_z + 0.03), yaw, "scoop_withdraw", tilt=0.055, tilt_dir=phi, tol=0.008, max_steps=100)
    zc_carry = table + 0.17
    move((gw[0], gw[1], zc_carry), yaw, "scoop_raise", tilt=0.055, tilt_dir=phi, tol=0.01, max_steps=150)
    s_drop = s_front - 0.012
    chosen = None
    for dd in (0, 20, -20, 40, -40, 60, -60, 90, -90, 120, -120):
        ph = wrap(phi + math.radians(dd))
        gd = (tx - math.cos(ph) * s_drop, ty - math.sin(ph) * s_drop)
        if ik_ok((gd[0], gd[1], table + 0.135), wrap(ph - delta), 0.055, ph):
            chosen = (ph, gd)
            break
    if chosen is None:
        ph = phi
        chosen = (ph, (tx - math.cos(ph) * s_drop, ty - math.sin(ph) * s_drop))
    ph, gd = chosen
    nstep = 4
    dph = wrap(ph - phi)
    for i in range(1, nstep + 1):
        f = i / float(nstep)
        pp = (gw[0] + (gd[0] - gw[0]) * f, gw[1] + (gd[1] - gw[1]) * f)
        a = phi + dph * f
        move((pp[0], pp[1], zc_carry), wrap(a - delta), "scoop_transport" + str(i), tilt=0.055, tilt_dir=a,
             tol=0.012, max_steps=150)
    yaw = wrap(ph - delta)
    move((gd[0], gd[1], table + 0.135), yaw, "scoop_over_target", tilt=0.055, tilt_dir=ph, tol=0.008, max_steps=120)
    for tl in (0.15, 0.25, 0.35):
        move((gd[0], gd[1], table + 0.135), yaw, "scoop_dump", tilt=tl, tilt_dir=ph, tol=0.01, max_steps=60)
    wait_ticks(40, 0.0)
    move((gd[0], gd[1], table + 0.2), yaw, "scoop_away", tilt=0.0, tilt_dir=ph, tol=0.02, max_steps=120)


# ---------------------------------------------------------------- main
def run():
    init_robot()
    try:
        note("language", str(get_task_context().language))
    except Exception as exc:
        print("[ctx] failed", exc)
    try:
        print("[controller]", str(cam_robomme.get_controller_metadata())[:500])
    except Exception as exc:
        print("[controller] unavailable", exc)
    method = None
    try:
        method = video_method()
    except Exception as exc:
        print("[video] failed", exc)
        method = None
    if method is None:
        method = metadata_method()
    scene = perceive(True)
    if scene["table"] is None:
        raise ValueError("table height unavailable (point cloud projection failed)")
    note("table_z", round(scene["table"], 4))
    cube = locate_cube(scene)
    target = locate_target(scene)
    if cube is None or target is None:
        raise ValueError("cube or target not localized")
    note("cube", [round(cube["x"], 3), round(cube["y"], 3), round(cube["half"], 3),
                  None if cube["yaw"] is None else round(math.degrees(cube["yaw"]), 1)])
    note("target", [round(target["x"], 3), round(target["y"], 3)])
    tools = scene_tools(scene)
    present = [t["kind"] for t in tools]
    if largest_comp(scene, ('Y',), 10) is not None:
        present.append("ball")
    if largest_comp(scene, ('C',), 10) is not None:
        present.append("cue")
    note("present", present)
    if method is None:
        for m in ("poke", "hook", "ball", "scoop", "cue"):
            if m in present:
                method = m
                break
        if method is None:
            method = "poke"
        note("method_source", "scene_default")
    note("method", method)
    order = [method]
    if method in ("hook", "poke", "scoop") and tools:
        order.append("poke" if method != "poke" else "hook")
    done = False
    for attempt, m in enumerate(order):
        if STATE["steps"] > STATE["budget"] - 400 and attempt > 0:
            break
        try:
            if m == "poke":
                do_poke(scene, pick_tool(tools, "poke"), cube, target)
            elif m == "hook":
                do_hook(scene, pick_tool(tools, "hook"), cube, target)
            elif m == "scoop":
                do_scoop(scene, pick_tool(tools, "scoop"), cube, target)
            elif m == "ball":
                do_ball(scene, cube, target)
            else:
                do_cue(scene, cube, target)
            done = True
            note("executed", m)
            break
        except Exception as exc:
            note("method_error_" + m, str(exc))
            if STATE["steps"] > 0:
                break
    note("completed", done)
    note("steps_used", STATE["steps"])
    final = refresh_cube(scene["table"], None)
    if final is not None:
        note("final_cube_error", round(math.sqrt((final["x"] - target["x"]) ** 2 + (final["y"] - target["y"]) ** 2), 4))


try:
    run()
except Exception as exc:
    note("fatal", str(exc))
result = REPORT

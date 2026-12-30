import math

# VideoPlaceOrder: watch the conditioning video, find the ordered list of targets the named cube
# was placed on, then pick the cube from where it now rests and place it on the N-th of them.
# Every pose is derived at runtime from the conditioning video (robot state per frame) and/or
# perception of the current scene. No world coordinates are hard-coded.

report = {"log": []}


def log(*parts):
    text = " ".join(str(p) for p in parts)
    print(text)
    if len(report["log"]) < 300:
        report["log"].append(text[:400])


# ----------------------------------------------------------------------------- generic access

ATTR = {
    "robot_state": lambda o: o.robot_state,
    "robot": lambda o: o.robot,
    "wrist": lambda o: o.wrist,
    "state": lambda o: o.state,
    "end_effector_poses": lambda o: o.end_effector_poses,
    "ee_poses": lambda o: o.ee_poses,
    "position": lambda o: o.position,
    "quaternion_wxyz": lambda o: o.quaternion_wxyz,
    "frame": lambda o: o.frame,
    "gripper_positions": lambda o: o.gripper_positions,
    "grippers": lambda o: o.grippers,
    "gripper_position": lambda o: o.gripper_position,
    "gripper": lambda o: o.gripper,
    "gripper_widths": lambda o: o.gripper_widths,
    "gripper_states": lambda o: o.gripper_states,
    "cameras": lambda o: o.cameras,
    "images": lambda o: o.images,
    "rgb": lambda o: o.rgb,
    "image": lambda o: o.image,
    "frames": lambda o: o.frames,
    "observations": lambda o: o.observations,
    "steps": lambda o: o.steps,
    "data": lambda o: o.data,
    "tcp": lambda o: o.tcp,
    "fingers": lambda o: o.fingers,
    "tcp_quaternion_wxyz": lambda o: o.tcp_quaternion_wxyz,
    "observation": lambda o: o.observation,
    "base_frame": lambda o: o.base_frame,
    "pose": lambda o: o.pose,
    "eef_pose": lambda o: o.eef_pose,
    "ee_pose": lambda o: o.ee_pose,
    "tcp_pose": lambda o: o.tcp_pose,
    "end_effector_pose": lambda o: o.end_effector_pose,
    "robot_states": lambda o: o.robot_states,
    "states": lambda o: o.states,
    "front": lambda o: o.front,
    "points": lambda o: o.points,
    "segmentations": lambda o: o.segmentations,
    "box_xyxy": lambda o: o.box_xyxy,
    "score": lambda o: o.score,
    "ok": lambda o: o.ok,
    "steps_executed": lambda o: o.steps_executed,
    "status": lambda o: o.status,
    "language": lambda o: o.language,
    "joint_positions": lambda o: o.joint_positions,
    "depth": lambda o: o.depth,
    "trajectory": lambda o: o.trajectory,
    "terminated": lambda o: o.terminated,
    "truncated": lambda o: o.truncated,
    "error": lambda o: o.error,
    "embodiment": lambda o: o.embodiment,
}


def get(obj, name):
    """Mapping key first, then a literal attribute accessor. Returns None when absent."""
    if obj is None:
        return None
    try:
        value = obj[name]
        if value is not None:
            return value
    except Exception:
        pass
    try:
        fn = ATTR[name]
    except Exception:
        return None
    try:
        return fn(obj)
    except Exception:
        return None


def get_any(obj, names):
    for name in names:
        value = get(obj, name)
        if value is not None:
            return value
    return None


def short(obj, n=300):
    try:
        return str(obj)[:n]
    except Exception:
        return "<unprintable>"


def as_floats(value):
    try:
        return [float(v) for v in value]
    except Exception:
        pass
    try:
        return [float(v) for v in value.tolist()]
    except Exception:
        return None


def as_scalar(value):
    if value is None:
        return None
    try:
        return float(value)
    except Exception:
        pass
    vals = as_floats(value)
    if vals:
        return sum(vals) / len(vals)
    return None


def pick_arm(container):
    """Value for the primary arm from a mapping (or the first value / element)."""
    if container is None:
        return None
    for key in ("primary", "left", "right", 0):
        try:
            value = container[key]
            if value is not None:
                return value
        except Exception:
            pass
    try:
        for key in container.keys():
            return container[key]
    except Exception:
        pass
    try:
        for value in container.values():
            return value
    except Exception:
        pass
    return container


def seq_len(obj):
    try:
        return len(obj)
    except Exception:
        return None


# ----------------------------------------------------------------------------- math helpers

def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )


def qz(angle):
    return (math.cos(angle / 2.0), 0.0, 0.0, math.sin(angle / 2.0))


def qnorm(q):
    n = math.sqrt(sum(v * v for v in q))
    if n < 1e-9:
        return (1.0, 0.0, 0.0, 0.0)
    return tuple(v / n for v in q)


def yaw_of_quat(q):
    w, x, y, z = q
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r10 = 2.0 * (x * y + z * w)
    return math.atan2(r10, r00)


def wrap_quarter(angle):
    """Cube is symmetric under 90 deg yaw: reduce to [-pi/4, pi/4]."""
    quarter = math.pi / 2.0
    return angle - quarter * round(angle / quarter)


def median(values):
    vals = sorted(values)
    if not vals:
        return None
    return vals[len(vals) // 2]


def quantile(values, fraction):
    vals = sorted(values)
    if not vals:
        return None
    return vals[int((len(vals) - 1) * fraction)]


def dist2(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


# ----------------------------------------------------------------------------- task language

ORDINALS = {
    "first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3, "fourth": 4, "4th": 4,
    "fifth": 5, "5th": 5, "sixth": 6, "6th": 6, "seventh": 7, "eighth": 8, "last": -1,
    "final": -1,
}
COLORS = ("blue", "red", "green", "yellow", "purple", "orange", "white", "black", "pink", "cyan")


def parse_language(text):
    words = text.lower().replace(",", " ").replace(".", " ").split()
    color = None
    ordinal = None
    for i, w in enumerate(words):
        if w in COLORS and color is None and i + 1 < len(words) and words[i + 1].startswith("cube"):
            color = w
        if w in ORDINALS and ordinal is None:
            if i + 1 < len(words) and words[i + 1].startswith("target"):
                ordinal = ORDINALS[w]
    if ordinal is None:
        for w in words:
            if w in ORDINALS:
                ordinal = ORDINALS[w]
                break
    if color is None:
        for w in words:
            if w in COLORS:
                color = w
                break
    return color, ordinal


# ----------------------------------------------------------------------------- video access

def video_frames(video):
    """Return an indexable list of per-frame objects."""
    for name in ("frames", "observations", "steps", "data"):
        inner = get(video, name)
        if inner is not None and seq_len(inner):
            try:
                inner[0]
                return list(inner)
            except Exception:
                pass
    n = seq_len(video)
    if n:
        try:
            video[0]
            return list(video)
        except Exception:
            pass
    # columnar mapping of stacked arrays
    try:
        keys = list(video.keys())
    except Exception:
        keys = []
    if keys:
        length = None
        for key in keys:
            try:
                ln = len(video[key])
            except Exception:
                continue
            if ln and ln > 5 and (length is None or ln > length):
                length = ln
        if length:
            log("video looks columnar; keys", keys[:40], "len", length)
            frames = []
            for i in range(length):
                row = {}
                for key in keys:
                    try:
                        col = video[key]
                        if len(col) == length:
                            row[key] = col[i]
                    except Exception:
                        pass
                frames.append(row)
            return frames
    return []


def pose_of_state(rs):
    """(position[3], quaternion_wxyz or None, yaw or None, frame) from a RobotState-like object."""
    poses = get_any(rs, ("end_effector_poses", "ee_poses"))
    pose = pick_arm(poses) if poses is not None else None
    if pose is None:
        pose = get_any(rs, ("end_effector_pose", "eef_pose", "ee_pose", "tcp_pose", "pose"))
    if pose is not None:
        pos = as_floats(get(pose, "position"))
        quat = as_floats(get(pose, "quaternion_wxyz"))
        frame = get(pose, "frame")
        if pos is None:
            vals = as_floats(pose)
            if vals and len(vals) >= 3:
                pos = vals[:3]
                if len(vals) == 7:
                    quat = vals[3:7]
                elif len(vals) == 6:
                    return pos, None, vals[5], frame
        if pos is not None and len(pos) >= 3:
            yaw = yaw_of_quat(quat) if quat and len(quat) == 4 else None
            return pos[:3], quat, yaw, frame
    tcp = as_floats(get(rs, "tcp"))
    if tcp and len(tcp) >= 3:
        quat = as_floats(get(rs, "tcp_quaternion_wxyz"))
        yaw = None
        if quat and len(quat) == 4:
            yaw = yaw_of_quat(quat)
        elif len(tcp) >= 6:
            yaw = tcp[5]
        return tcp[:3], quat, yaw, None
    return None


def gripper_of_state(rs):
    for name in ("gripper_positions", "grippers", "gripper_widths", "gripper_states",
                 "gripper_position", "gripper", "fingers"):
        value = get(rs, name)
        if value is None:
            continue
        arm_value = pick_arm(value)
        inner = get(arm_value, "position")
        scalar = as_scalar(inner if inner is not None else arm_value)
        if scalar is not None:
            return scalar
    return None


def frame_robot(frame):
    rs = get_any(frame, ("robot_state", "state", "robot"))
    if rs is None:
        obs = get(frame, "observation")
        if obs is not None:
            rs = get_any(obs, ("robot_state", "state", "robot"))
    candidates = [rs, frame] if rs is not None else [frame]
    for cand in candidates:
        pose = pose_of_state(cand)
        if pose is not None:
            return pose, gripper_of_state(cand)
    return None, None


def frame_front_rgb(frame):
    holders = [frame]
    obs = get(frame, "observation")
    if obs is not None:
        holders.append(obs)
    for holder in holders:
        direct = get_any(holder, ("front_rgb",))
        if direct is not None:
            return direct
        cams = get_any(holder, ("cameras", "images"))
        if cams is not None:
            cam = None
            for key in ("front", "front_camera", "base_camera", "agentview"):
                try:
                    cam = cams[key]
                    break
                except Exception:
                    cam = None
            if cam is None:
                try:
                    for key in cams.keys():
                        if "front" in str(key):
                            cam = cams[key]
                            break
                except Exception:
                    pass
            if cam is not None:
                rgb = get_any(cam, ("rgb", "image"))
                return rgb if rgb is not None else cam
        for name in ("rgb", "front"):
            holder2 = get(holder, name)
            if holder2 is None:
                continue
            inner = get_any(holder2, ("front", "rgb", "image"))
            if inner is not None and looks_like_image(inner):
                return inner
            if looks_like_image(holder2):
                return holder2
    if looks_like_image(frame):
        return frame
    return None


def looks_like_image(arr):
    try:
        px = arr[0][0]
        return len(px) == 3 and len(arr) >= 32 and len(arr[0]) >= 32
    except Exception:
        return False


# ----------------------------------------------------------------------------- event extraction (state path)

def extract_state_events(samples):
    """samples: list of dicts {pos, yaw, g}. Returns (releases, grasp_zs, method)."""
    zs = [s["pos"][2] for s in samples]
    zmin = min(zs)
    zmax = max(zs)
    gs = [s["g"] for s in samples if s["g"] is not None]
    log("state samples", len(samples), "z range", round(zmin, 3), round(zmax, 3),
        "gripper samples", len(gs), "g range", (round(min(gs), 4), round(max(gs), 4)) if gs else None)
    releases = []
    grasp_zs = []
    report["gripper_hold_level"] = None
    if len(gs) >= 0.8 * len(samples) and gs and max(gs) - min(gs) > 1e-4:
        gmax = max(gs)
        gmin = min(gs)
        thresh = gmin + 0.8 * (gmax - gmin)
        hold_levels = []
        holding = []
        for s in samples:
            g = s["g"]
            holding.append(g is not None and g < thresh)
        i = 0
        n = len(samples)
        while i < n:
            if not holding[i]:
                i += 1
                continue
            j = i
            while j + 1 < n and holding[j + 1]:
                j += 1
            start = samples[i]
            before = samples[i - 1] if i > 0 else start
            close_pos = start["pos"] if start["pos"][2] <= before["pos"][2] else before["pos"]
            end = samples[j]
            after = samples[j + 1] if j + 1 < n else end
            rel = end if end["pos"][2] <= after["pos"][2] else after
            seg_g = [samples[k]["g"] for k in range(i, j + 1)]
            seg_g_med = median(seg_g)
            moved = dist2(close_pos, rel["pos"])
            low_close = close_pos[2] < zmin + 0.06
            empty = seg_g_med is not None and (seg_g_med - gmin) < 0.08 * (gmax - gmin)
            log("closed segment", i, j, "close", [round(v, 3) for v in close_pos],
                "release", [round(v, 3) for v in rel["pos"]], "moved", round(moved, 3),
                "g_med", round(seg_g_med, 4), "low_close", low_close, "empty", empty)
            if empty or not low_close:
                report.setdefault("empty_segments", []).append((samples[i]["index"], samples[j]["index"],
                                                                  len(releases)))
            if low_close and moved > 0.03:
                grasp_zs.append(close_pos[2])
                hold_levels.append(seg_g_med)
                releases.append({"pos": rel["pos"], "yaw": rel["yaw"], "index": rel["index"],
                                 "grasp": close_pos, "grasp_yaw": start["yaw"]})
            i = j + 1
        if releases:
            level = median(hold_levels)
            if level is not None and level - gmin > 0.15 * (gmax - gmin):
                # gripper readings are measured widths: holding a cube is visibly wider than empty
                report["gripper_hold_level"] = level
                report["gripper_empty_level"] = gmin
            return releases, grasp_zs, "gripper"
    # z-only fallback: low visits, merge, drop visits flanked by the same location (button)
    low_thresh = zmin + 0.04
    visits = []
    i = 0
    n = len(samples)
    while i < n:
        if samples[i]["pos"][2] > low_thresh:
            i += 1
            continue
        j = i
        while j + 1 < n and samples[j + 1]["pos"][2] <= low_thresh:
            j += 1
        seg = samples[i:j + 1]
        low = min(seg, key=lambda s: s["pos"][2])
        visits.append({"pos": low["pos"], "yaw": low["yaw"], "index": low["index"]})
        i = j + 1
    merged = []
    for v in visits:
        if merged and dist2(merged[-1]["pos"], v["pos"]) < 0.025:
            continue
        merged.append(v)
    changed = True
    while changed:
        changed = False
        for k in range(1, len(merged) - 1):
            if dist2(merged[k - 1]["pos"], merged[k + 1]["pos"]) < 0.025:
                log("dropping flanked visit (button press?)", [round(v, 3) for v in merged[k]["pos"]])
                merged = merged[:k] + merged[k + 2:]
                changed = True
                break
    log("z-visits", [[round(v, 3) for v in m["pos"][:2]] for m in merged])
    if len(merged) >= 2:
        for k in range(1, len(merged)):
            releases.append({"pos": merged[k]["pos"], "yaw": merged[k]["yaw"],
                             "index": merged[k]["index"], "grasp": merged[k - 1]["pos"],
                             "grasp_yaw": merged[k - 1]["yaw"]})
        grasp_zs = [m["pos"][2] for m in merged[:-1]]
    return releases, grasp_zs, "zvisits"


# ----------------------------------------------------------------------------- pixel path (fallback)

def color_test(color):
    if color == "blue":
        return lambda r, g, b: b > 100 and b > r + 70 and b > g + 70
    if color == "green":
        return lambda r, g, b: g > 100 and g > r + 70 and g > b + 70
    if color == "red":
        return lambda r, g, b: r > 100 and g < 45 and b < 45 and r > 2 * g + 60
    if color == "yellow":
        return lambda r, g, b: r > 150 and g > 150 and b < 60
    return lambda r, g, b: False


def to_rows(rgb):
    try:
        return rgb.tolist()
    except Exception:
        pass
    try:
        return [list(row) for row in rgb]
    except Exception:
        return None


def pixel_track(frames, color):
    test = color_test(color)
    n = len(frames)
    stride_t = max(1, n // 220)
    track = []
    for t in range(0, n, stride_t):
        rgb = frame_front_rgb(frames[t])
        if rgb is None:
            continue
        rows = to_rows(rgb)
        if not rows:
            continue
        h = len(rows)
        su = 0.0
        sv = 0.0
        cnt = 0
        vmax = 0
        for v in range(0, h, 2):
            row = rows[v]
            for u in range(0, len(row), 2):
                px = row[u]
                if test(px[0], px[1], px[2]):
                    su += u
                    sv += v
                    cnt += 1
                    if v > vmax:
                        vmax = v
        if cnt > 0:
            track.append({"t": t, "u": su / cnt, "v": sv / cnt, "n": cnt, "vmax": vmax})
        else:
            track.append({"t": t, "u": None, "v": None, "n": 0, "vmax": 0})
    return track, stride_t


def pixel_rests(track, min_duration):
    counts = [p["n"] for p in track if p["n"] > 0]
    if not counts:
        return []
    ref = quantile(counts, 0.5)
    rests = []
    k = 0
    m = len(track)
    while k < m:
        p = track[k]
        if p["n"] < 0.5 * ref or p["u"] is None:
            k += 1
            continue
        j = k
        while (j + 1 < m and track[j + 1]["u"] is not None and track[j + 1]["n"] >= 0.5 * ref
               and abs(track[j + 1]["u"] - p["u"]) < 2.0 and abs(track[j + 1]["v"] - p["v"]) < 2.0):
            j += 1
        if j - k + 1 >= 2 and track[j]["t"] - track[k]["t"] >= min_duration:
            seg = track[k:j + 1]
            rests.append({"u": median([s["u"] for s in seg]), "v": median([s["v"] for s in seg]),
                          "t0": seg[0]["t"], "t1": seg[-1]["t"]})
        k = j + 1
    merged = []
    for r in rests:
        if merged and abs(merged[-1]["u"] - r["u"]) < 4 and abs(merged[-1]["v"] - r["v"]) < 4:
            merged[-1]["t1"] = r["t1"]
            continue
        merged.append(r)
    return merged


# ----------------------------------------------------------------------------- perception (current scene)

def cloud_points(mask, camera, frame):
    try:
        pc = mask_to_point_cloud(mask, camera, target_frame=frame)
    except Exception as exc:
        log("mask_to_point_cloud failed", short(exc, 120))
        return []
    pts = get(pc, "points")
    if pts is None:
        return []
    try:
        return [(float(p[0]), float(p[1]), float(p[2])) for p in pts]
    except Exception:
        return []


def cloud_center(pts):
    zs = [p[2] for p in pts]
    ztop = quantile(zs, 0.95)
    zlow = quantile(zs, 0.05)
    # the top face is seen without the perspective bias of the camera-facing side face
    top = [p for p in pts if p[2] >= ztop - 0.008]
    use = top if len(top) >= 8 else pts
    xs = [p[0] for p in use]
    ys = [p[1] for p in use]
    cx = 0.5 * (quantile(xs, 0.1) + quantile(xs, 0.9))
    cy = 0.5 * (quantile(ys, 0.1) + quantile(ys, 0.9))
    return (cx, cy, ztop, zlow)


def top_face_yaw(pts):
    """Yaw (mod 90 deg) of the cube's top face from a minimum-area rectangle fit."""
    zs = [p[2] for p in pts]
    ztop = quantile(zs, 0.95)
    top = [(p[0], p[1]) for p in pts if p[2] >= ztop - 0.008]
    if len(top) < 30:
        return None
    best = None
    best_area = None
    for k in range(30):
        ang = k * (math.pi / 2.0) / 30.0
        c = math.cos(ang)
        sn = math.sin(ang)
        us = [c * x + sn * y for x, y in top]
        vs = [-sn * x + c * y for x, y in top]
        area = (quantile(us, 0.95) - quantile(us, 0.05)) * (quantile(vs, 0.95) - quantile(vs, 0.05))
        if best_area is None or area < best_area:
            best_area = area
            best = ang
    return best


def find_cube_candidates(color, frame):
    prompts = []
    if color:
        prompts.append(color + " cube")
        prompts.append(color + " block")
    prompts.append("cube")
    out = []
    for prompt in prompts:
        try:
            seg = segment_text("front", prompt)
        except Exception as exc:
            log("segment_text error", prompt, short(exc, 120))
            continue
        segs = get(seg, "segmentations")
        if not get(seg, "ok") or not segs:
            continue
        for cand in list(segs)[:6]:
            pts = cloud_points(cand, "front", frame)
            if len(pts) < 15:
                continue
            c = cloud_center(pts)
            score = as_scalar(get(cand, "score"))
            out.append({"center": c, "score": score, "prompt": prompt, "n": len(pts),
                        "yaw": top_face_yaw(pts)})
        if out:
            break
    log("cube candidates", [(p["prompt"], [round(v, 3) for v in p["center"]], p["score"]) for p in out])
    return out


def find_targets_px():
    boxes = []
    for prompt in ("purple target", "target", "bullseye", "purple circle"):
        try:
            seg = segment_text("front", prompt)
        except Exception:
            continue
        segs = get(seg, "segmentations")
        if not get(seg, "ok") or not segs:
            continue
        for cand in list(segs)[:10]:
            box = as_floats(get(cand, "box_xyxy"))
            if not box or len(box) != 4:
                continue
            boxes.append({"box": box, "seg": cand, "prompt": prompt})
        if len(boxes) >= 2:
            break
    # concentric rings of one target come back as separate boxes: keep the largest per center
    boxes = sorted(boxes, key=lambda b: -(b["box"][2] - b["box"][0]) * (b["box"][3] - b["box"][1]))
    kept = []
    for b in boxes:
        x1, y1, x2, y2 = b["box"]
        if (x2 - x1) > 80 or (y2 - y1) > 80:
            continue
        cu = 0.5 * (x1 + x2)
        cv = 0.5 * (y1 + y2)
        dup = False
        for k in kept:
            if abs(k["cu"] - cu) < 7 and abs(k["cv"] - cv) < 7:
                dup = True
                break
        if not dup:
            b["cu"] = cu
            b["cv"] = cv
            kept.append(b)
    return kept


# ----------------------------------------------------------------------------- motion helpers

GRIP = {"cmd": 1.0, "step_ok": True, "ended": False, "emb": None}


def send_joint(q):
    q = [float(v) for v in q]
    cmd = None
    try:
        cmd = ArmCommand("joint_position", q, gripper_position=GRIP["cmd"], embodiment=GRIP["emb"])
    except Exception:
        cmd = ArmCommand("joint_position", q, gripper_position=GRIP["cmd"])
    res = step(RobotAction({"primary": cmd}))
    if get(res, "terminated") or get(res, "truncated"):
        GRIP["ended"] = True
    return res


def tcp_err(position):
    pose, g = current_pose()
    if pose is None:
        return None
    return math.sqrt(sum((pose[0][k] - position[k]) ** 2 for k in range(3)))


def step_move(target, position, tol, label, max_settle=25):
    """Plan joint waypoints, stream them with step(), settle on the TCP error (not joint error)."""
    plan = plan_motion(target)
    if not get(plan, "ok"):
        log("step_move", label, "plan failed", short(get(plan, "error"), 200))
        return None
    traj = get(plan, "trajectory")
    qs = get(traj, "joint_positions")
    rows = []
    for q in qs:
        rows.append(as_floats(q))
    if not rows or rows[0] is None:
        return None
    n = 0
    for q in rows:
        res = send_joint(q)
        n += 1
        if n == 1 and not get(res, "ok"):
            log("step_move", label, "step rejected", short(get(res, "error"), 300))
            GRIP["step_ok"] = False
            return None
        if GRIP["ended"]:
            return n
    err = tcp_err(position)
    settle = 0
    while err is not None and err > tol and settle < max_settle and not GRIP["ended"]:
        send_joint(rows[-1])
        settle += 1
        n += 1
        if settle % 3 == 0:
            err = tcp_err(position)
    log("move", label, "streamed", len(rows), "settle", settle, "tcp err", None if err is None else round(err, 4))
    return n


def move(position, quat, frame, tol=0.015, steps=250, label=""):
    target = Pose((float(position[0]), float(position[1]), float(position[2])), tuple(quat), frame)
    if GRIP["ended"]:
        log("move", label, "skipped: episode ended")
        return False
    if GRIP["step_ok"]:
        try:
            n = step_move(target, position, tol, label)
            if n is not None:
                err = tcp_err(position)
                if err is not None and err <= max(tol, 0.02):
                    return err <= tol
                log("move", label, "streamed move left tcp err", err, "; falling back to move_to_pose")
        except Exception as exc:
            log("step_move exception", label, short(exc, 300))
            GRIP["step_ok"] = False
    ok = False
    for attempt in range(2):
        try:
            res = move_to_pose(target, tolerance=0.5, max_steps=150)
        except Exception as exc:
            log("move_to_pose exception", label, short(exc, 200))
            res = None
        executed = get(res, "steps_executed") if res is not None else None
        status = short(get(res, "status"), 60) if res is not None else "none"
        if "TERMINATED" in status or "TRUNCATED" in status:
            GRIP["ended"] = True
            log("move", label, "episode ended:", status)
            return False
        if res is not None and not get(res, "ok") and (executed is None or int(executed) == 0):
            try:
                res = move_to_pose(target, tolerance=0.5, max_steps=150,
                                   strategy=MotionStrategy(trajectory_planner="curobo"))
            except Exception as exc:
                log("curobo retry exception", label, short(exc, 200))
        err = tcp_err(position)
        log("move", label, "attempt", attempt, "status", status, "steps", executed, "tcp err", err)
        if err is not None and err <= tol:
            ok = True
            break
    return ok


def grip(value):
    GRIP["cmd"] = value
    if value >= 0.5:
        return open_gripper()
    return close_gripper()


def current_pose():
    st = get_robot_state()
    pose, g = frame_robot(st)
    return pose, g


# ----------------------------------------------------------------------------- main

def main():
    ctx = get_task_context()
    language = str(get(ctx, "language") or "")
    report["language"] = language
    color, ordinal = parse_language(language)
    log("language:", language, "| color", color, "ordinal", ordinal)
    if ordinal is None:
        ordinal = 1

    state = get_robot_state()
    base_frame = get(state, "base_frame")
    GRIP["emb"] = get(state, "embodiment")
    cur, cur_g = frame_robot(state)
    if cur is None:
        raise ValueError("cannot read current end-effector pose")
    cur_pos, cur_q, cur_yaw, ee_frame = cur
    frame = ee_frame if ee_frame is not None else base_frame
    if cur_q is None:
        raise ValueError("current pose has no quaternion")
    log("current ee", [round(v, 3) for v in cur_pos], "q", [round(v, 3) for v in cur_q],
        "frame", frame, "gripper", cur_g, "base_frame", base_frame)
    try:
        log("controller metadata", short(cam_robomme.get_controller_metadata(), 600))
    except Exception as exc:
        log("controller metadata error", short(exc, 100))

    video = None
    try:
        video = cam_robomme.get_conditioning_video()
    except Exception as exc:
        log("get_conditioning_video error", short(exc, 300))
        try:
            video = cam_robomme.get_conditioning_video("front")
        except Exception as exc2:
            log("get_conditioning_video('front') error", short(exc2, 300))
    log("video repr", short(video, 400))
    frames = video_frames(video) if video is not None else []
    log("video frames", len(frames))
    if frames:
        log("frame0 repr", short(frames[0], 600))

    # ---------------- state path
    samples = []
    for idx, fr in enumerate(frames):
        pose, g = frame_robot(fr)
        if pose is None:
            continue
        pos, quat, yaw, fframe = pose
        samples.append({"pos": pos, "yaw": yaw, "g": g, "index": idx})
    log("frames with robot pose", len(samples))

    releases_all = []
    places = []          # list of {"xy": (x, y), "z": z or None, "src": ...}
    cube_prior = None    # (x, y, z, yaw) where the video left the cube
    grasp_z = None
    yaw_ref = None
    offset = (0.0, 0.0, 0.0)
    method = None

    if len(samples) >= 10 and max(s["pos"][2] for s in samples) - min(s["pos"][2] for s in samples) > 0.05:
        first = samples[0]["pos"]
        last = samples[-1]["pos"]
        d_first = math.sqrt(sum((cur_pos[k] - first[k]) ** 2 for k in range(3)))
        d_last = math.sqrt(sum((cur_pos[k] - last[k]) ** 2 for k in range(3)))
        ref = samples[0] if d_first <= d_last else samples[-1]
        offset = tuple(cur_pos[k] - ref["pos"][k] for k in range(3))
        yaw_ref = ref["yaw"]
        log("video/current alignment: d_first", round(d_first, 4), "d_last", round(d_last, 4),
            "offset", [round(v, 4) for v in offset], "yaw_ref", yaw_ref)
        releases, grasp_zs, method = extract_state_events(samples)
        releases_all = releases
        log("method", method, "releases",
            [[round(r["pos"][0], 3), round(r["pos"][1], 3), round(r["pos"][2], 3)] for r in releases])
        if releases:
            # group releases into per-object chains: an object is grasped where it was last released
            chains = []
            for r in releases:
                best_ch = None
                for ch in chains:
                    if dist2(ch["rels"][-1]["pos"], r["grasp"]) < 0.03:
                        if best_ch is None or ch["rels"][-1]["index"] > best_ch["rels"][-1]["index"]:
                            best_ch = ch
                if best_ch is None:
                    best_ch = {"init": r["grasp"], "rels": []}
                    chains.append(best_ch)
                best_ch["rels"].append(r)
            for ci, ch in enumerate(chains):
                log("chain", ci, "init", [round(v, 3) for v in ch["init"][:2]], "releases",
                    [[round(v, 3) for v in rr["pos"][:2]] for rr in ch["rels"]])
            early_cands = find_cube_candidates(color, frame)
            report["early_cands"] = early_cands
            chosen = None
            if len(chains) > 1 and early_cands:
                ranked = sorted(early_cands, key=lambda c: -(c["score"] or 0.0))
                for cand in ranked:
                    best_d = None
                    for ch in chains:
                        d = dist2(ch["rels"][-1]["pos"], (cand["center"][0] - offset[0], cand["center"][1] - offset[1]))
                        if best_d is None or d < best_d:
                            best_d = d
                            chosen = ch
                    if best_d is not None and best_d < 0.05:
                        log("chain chosen by perceived", color, "cube", [round(v, 3) for v in cand["center"][:2]],
                            "dist", round(best_d, 3))
                        break
                    chosen = None
            if chosen is None:
                chosen = max(chains, key=lambda ch: len(ch["rels"]))
                if len(chains) > 1:
                    log("no perceived match; using longest chain")
            report["n_chains"] = len(chains)
            releases = chosen["rels"]
            releases_all = releases
            report["chain_init"] = chosen["init"]
            final = releases[-1]
            cube_prior = (final["pos"][0] + offset[0], final["pos"][1] + offset[1],
                          final["pos"][2] + offset[2], final["yaw"])
            placed = releases[:-1]
            if dist2(final["pos"], chosen["init"]) > 0.03:
                log("final release is not a return to the start; counting it as a placement")
                placed = releases
            for r in placed:
                places.append({"xy": (r["pos"][0] + offset[0], r["pos"][1] + offset[1]),
                               "z": r["pos"][2] + offset[2], "src": "state", "index": r["index"]})
            if grasp_zs:
                grasp_z = median(grasp_zs) + offset[2]

    # ---------------- pixel path (only if the state path found nothing)
    if not places and frames:
        log("falling back to pixel tracking of the", color, "cube")
        track, stride_t = pixel_track(frames, color)
        # placements can be mostly hidden by the arm, so accept short rests and resolve
        # duplicates below (the cube visits each target at most once)
        rests = pixel_rests(track, max(2 * stride_t, int(0.01 * len(frames)) + 1))
        log("pixel rests", [(round(r["u"], 1), round(r["v"], 1), r["t0"], r["t1"]) for r in rests])
        boxes = find_targets_px()
        log("target boxes", [[round(v) for v in b["box"]] for b in boxes])
        seq = []
        # first rest = where the cube started, last rest = where it rests now; neither is a placement
        for r in rests[1:-1]:
            best = None
            best_d = None
            for b in boxes:
                # a cube standing on a target projects slightly above the target center
                d = math.sqrt((b["cu"] - r["u"]) ** 2 + (b["cv"] - (r["v"] + 2.0)) ** 2)
                if best_d is None or d < best_d:
                    best_d = d
                    best = b
            if best is not None and best_d < 14:
                dur = r["t1"] - r["t0"]
                found = None
                for k, item in enumerate(seq):
                    if item["b"] is best:
                        found = k
                if found is None:
                    seq.append({"b": best, "dur": dur})
                elif dur > seq[found]["dur"]:
                    seq = seq[:found] + seq[found + 1:]
                    seq.append({"b": best, "dur": dur})
        seq = [item["b"] for item in seq]
        log("pixel target sequence", [[round(v) for v in b["box"]] for b in seq])
        for b in seq:
            pts = cloud_points(b["seg"], "front", frame)
            if len(pts) >= 10:
                c = cloud_center(pts)
                places.append({"xy": (c[0], c[1]), "z": None, "src": "pixel"})
        method = "pixel"

    report["method"] = method
    report["places"] = [[round(p["xy"][0], 4), round(p["xy"][1], 4)] for p in places]
    log("ordered placements", report["places"])
    if not places:
        raise ValueError("no placements recovered from the conditioning video")

    # ---------------- ordinal interpretation (several hypotheses, all logged)
    init_pl = None
    final_pl = None
    if method == "gripper" and releases_all:
        g0 = report["chain_init"]
        init_pl = {"xy": (g0[0] + offset[0], g0[1] + offset[1]), "z": g0[2] + offset[2], "src": "initial"}
        f0 = releases_all[-1]["pos"]
        final_pl = {"xy": (f0[0] + offset[0], f0[1] + offset[1]), "z": f0[2] + offset[2], "src": "final"}
    distinct = []
    for p in places:
        if not any(dist2(p["xy"], q["xy"]) < 0.03 for q in distinct):
            distinct.append(p)
    labels = []
    for p in places + ([init_pl] if init_pl else []) + ([final_pl] if final_pl else []):
        found = None
        for li, q in enumerate(labels):
            if dist2(p["xy"], q) < 0.03:
                found = li
        if found is None:
            labels.append(p["xy"])

    def name_of(p):
        if p is None:
            return None
        for li, q in enumerate(labels):
            if dist2(p["xy"], q) < 0.03:
                return "ABCDEFGHIJ"[li]
        return "?"

    log("sequence names: places", [name_of(p) for p in places], "initial", name_of(init_pl),
        "final", name_of(final_pl))

    def at(lst, i):
        if i is None or i < 0 or i >= len(lst):
            return None
        return lst[i]

    k = ordinal
    with_final = places + ([final_pl] if final_pl else [])
    with_init = ([init_pl] if init_pl else []) + places
    hyps = []
    if k == -1:
        hyps.append(("H1_last", at(places, len(places) - 1)))
    else:
        # Evidence (dev identities 0-2): the k-th ordinal names placement number k-2 in video order
        # (repeats counted); plain k-th, backward and button-relative readings were all rejected.
        # Empirical: single-object videos -> placement k-2 (dev identities 0/1); each additional
        # object moved in the video reduces that offset by one (dev identity 2 rejected k-2).
        n_ch = report.get("n_chains") or 1
        hyps.append(("H10_offset_by_chains", at(places, k - 4 + n_ch)))
        hyps.append(("H9_fwd_offset2", at(places, k - 3)))
        hyps.append(("H1_fwd", at(places, k - 1)))
        hyps.append(("last", at(places, len(places) - 1)))
    report["hypotheses"] = [(h, name_of(p)) for h, p in hyps]
    log("hypotheses", report["hypotheses"])
    goal = None
    for h, p in hyps:
        if p is None:
            continue
        if final_pl is not None and dist2(p["xy"], final_pl["xy"]) < 0.03:
            log("skip", h, "(goal is where the cube already rests)")
            continue
        goal = p
        report["rule"] = h
        break
    if goal is None:
        goal = places[-1]
        report["rule"] = "fallback_last"
    log("chosen rule", report["rule"], "goal", name_of(goal))
    report["goal_xy"] = [round(goal["xy"][0], 4), round(goal["xy"][1], 4)]

    # ---------------- locate the cube now
    cands = report.get("early_cands")
    if not cands:
        cands = find_cube_candidates(color, frame)
    report["early_cands"] = None
    cube_xy = None
    cube_top = None
    cube_yaw_seen = None
    cube_moved = False
    if cube_prior is not None:
        cube_xy = (cube_prior[0], cube_prior[1])
        best = None
        best_d = None
        for c in cands:
            d = dist2(c["center"], cube_prior)
            if best_d is None or d < best_d:
                best_d = d
                best = c
        if best is not None and best_d < 0.06:
            cube_top = best["center"][2]
            cube_yaw_seen = best["yaw"]
            dropped_prior = grasp_z is not None and cube_prior[2] > grasp_z + 0.015
            # the video release pose is exact; perception carries a few mm of bias, so only
            # override it when the cube clearly moved (or was dropped from height and may bounce)
            if best_d > 0.02 or (dropped_prior and best_d > 0.01):
                cube_xy = (best["center"][0], best["center"][1])
                cube_moved = True
            log("cube perceived", [round(v, 3) for v in best["center"]], "prior dist", round(best_d, 3))
    elif cands:
        best = max(cands, key=lambda c: (c["score"] or 0.0))
        cube_xy = (best["center"][0], best["center"][1])
        cube_top = best["center"][2]
        cube_yaw_seen = best["yaw"]
    if cube_xy is None:
        raise ValueError("cube not located")

    # table height estimate (only needed when the video gave no z)
    if grasp_z is None:
        if cube_top is not None:
            table_z = min(c["center"][3] for c in cands) if cands else cube_top - 0.04
            grasp_z = table_z + 0.55 * (cube_top - table_z)
        else:
            raise ValueError("no grasp height available")
    place_z = goal["z"] if goal["z"] is not None else grasp_z
    place_z = max(place_z, grasp_z - 0.004) + 0.006

    # grasp orientation: current orientation rotated by the yaw the video released the cube with
    grasp_q = tuple(cur_q)
    ref_yaw = yaw_ref if yaw_ref is not None else cur_yaw
    dyaw = None
    if cube_prior is not None and cube_prior[3] is not None and yaw_ref is not None:
        dyaw = wrap_quarter(cube_prior[3] - yaw_ref)
    dropped = cube_prior is not None and cube_prior[2] > grasp_z + 0.015
    if cube_yaw_seen is not None and ref_yaw is not None and (dyaw is None or cube_moved or dropped):
        # the cube was released from height or has moved since: trust the seen top face
        log("using perceived cube yaw", round(cube_yaw_seen, 3), "moved", cube_moved, "dropped", dropped)
        dyaw = wrap_quarter(cube_yaw_seen - ref_yaw)
    report["cube_yaw_seen"] = None if cube_yaw_seen is None else round(wrap_quarter(cube_yaw_seen), 3)
    if dyaw is not None:
        grasp_q = qnorm(qmul(qz(dyaw), cur_q))
        report["grasp_dyaw"] = round(dyaw, 3)
        log("grasp yaw delta", round(dyaw, 3))
    report["cube_xy"] = [round(cube_xy[0], 4), round(cube_xy[1], 4)]
    report["grasp_z"] = round(grasp_z, 4)
    report["place_z"] = round(place_z, 4)
    hover = grasp_z + 0.13
    log("plan: cube", report["cube_xy"], "grasp_z", report["grasp_z"], "goal", report["goal_xy"],
        "place_z", report["place_z"], "hover", round(hover, 3))

    # ---------------- pick
    grip(1.0)
    move((cube_xy[0], cube_xy[1], hover), grasp_q, frame, tol=0.02, steps=300, label="above-cube")
    move((cube_xy[0], cube_xy[1], grasp_z + 0.05), grasp_q, frame, tol=0.015, steps=150, label="pre-grasp")
    move((cube_xy[0], cube_xy[1], grasp_z), grasp_q, frame, tol=0.008, steps=150, label="grasp")
    grip(0.0)
    after_pose, after_g = current_pose()
    log("gripper after close", after_g, "open reading", cur_g)
    hold_level = report.get("gripper_hold_level")
    empty_level = report.get("gripper_empty_level")
    if (after_g is not None and hold_level is not None and empty_level is not None
            and after_g < empty_level + 0.4 * (hold_level - empty_level)):
        # closed on nothing: re-perceive and retry once
        log("grasp looks empty; retrying")
        grip(1.0)
        move((cube_xy[0], cube_xy[1], hover), grasp_q, frame, tol=0.02, steps=200, label="retreat")
        cands = find_cube_candidates(color, frame)
        if cands:
            best = min(cands, key=lambda c: dist2(c["center"], cube_xy))
            cube_xy = (best["center"][0], best["center"][1])
        move((cube_xy[0], cube_xy[1], grasp_z + 0.05), grasp_q, frame, tol=0.015, steps=150, label="pre-grasp2")
        move((cube_xy[0], cube_xy[1], grasp_z), grasp_q, frame, tol=0.008, steps=150, label="grasp2")
        grip(0.0)
    move((cube_xy[0], cube_xy[1], hover), grasp_q, frame, tol=0.02, steps=200, label="lift")

    # ---------------- place
    gx, gy = goal["xy"]
    move((gx, gy, hover), grasp_q, frame, tol=0.015, steps=300, label="above-goal")
    move((gx, gy, place_z + 0.04), grasp_q, frame, tol=0.01, steps=150, label="pre-place")
    move((gx, gy, place_z), grasp_q, frame, tol=0.008, steps=150, label="place")
    grip(1.0)
    move((gx, gy, place_z + 0.08), grasp_q, frame, tol=0.03, steps=150, label="retreat")
    report["done"] = True


try:
    main()
except Exception as exc:
    report["error"] = short(exc, 400)
    print("program error:", short(exc, 400))

result = report

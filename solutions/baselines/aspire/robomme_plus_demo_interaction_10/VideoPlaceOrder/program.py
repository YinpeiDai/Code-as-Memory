import math

# VideoPlaceOrder (RoboMME-Plus): watch the conditioning video, find the ordered list of targets the
# named cube was placed on, follow the N-th of those targets through the target swaps shown in the
# video (identical targets exchange places), then put the cube on that target where it now rests.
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

def move(position, quat, frame, tol=0.015, steps=250, label=""):
    target = Pose((float(position[0]), float(position[1]), float(position[2])), tuple(quat), frame)
    try:
        res = move_to_pose(target, tolerance=tol, max_steps=steps)
    except Exception as exc:
        log("move_to_pose exception", label, short(exc, 200))
        res = None
    ok = bool(get(res, "ok")) if res is not None else False
    executed = get(res, "steps_executed")
    if not ok:
        log("move", label, "not ok; status", short(get(res, "status"), 80), "steps", executed,
            "err", short(get(res, "error") if res is not None else None, 200))
        try:
            if executed is None or int(executed) == 0:
                res2 = move_to_pose(target, tolerance=tol, max_steps=steps,
                                    strategy=MotionStrategy(trajectory_planner="curobo"))
                ok = bool(get(res2, "ok"))
                log("move", label, "curobo retry ok", ok, "steps", get(res2, "steps_executed"))
        except Exception as exc:
            log("curobo retry exception", label, short(exc, 200))
    else:
        log("move", label, "ok steps", executed)
    return ok


def current_pose():
    st = get_robot_state()
    pose, g = frame_robot(st)
    return pose, g



# ----------------------------------------------------------------------------- target tracking (video)
# The targets are identical and are shuffled throughout the conditioning video by pair swaps:
# two targets exchange their resting places ("homes") while staying point-symmetric about the
# midpoint of the two homes. Identity is recovered per motion event as the involution (set of
# disjoint pair swaps) that best explains forward/backward tracks and the symmetry evidence.

def purple_test(r, g, b):
    return r - g > 25 and b - g > 40


def sliced_rows(img, step):
    """Pixel rows of an image already subsampled by `step` (slicing first keeps tolist cheap)."""
    try:
        return to_rows(img[::step, ::step]), True
    except Exception:
        return to_rows(img), False


COLOR_RG = [25]
COLOR_BG = [40]


def detect_blobs(img, step):
    rows, sliced = sliced_rows(img, step)
    cells = {}
    trg = COLOR_RG[0]
    tbg = COLOR_BG[0]
    if sliced:
        for cv in range(len(rows)):
            row = rows[cv]
            hits = [cu for cu in range(len(row)) if row[cu][0] - row[cu][1] > trg and row[cu][2] - row[cu][1] > tbg]
            for cu in hits:
                cells[(cu, cv)] = True
    else:
        for v in range(0, len(rows), step):
            row = rows[v]
            for u in range(0, len(row), step):
                p = row[u]
                if p[0] - p[1] > trg and p[2] - p[1] > tbg:
                    cells[(u // step, v // step)] = True
    parent = {}
    for c in cells:
        parent[c] = c

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    offs = ((1, 0), (2, 0), (0, 1), (0, 2), (1, 1), (-1, 1), (1, 2), (2, 1), (-1, 2), (-2, 1), (2, 2), (-2, 2))
    for c in cells:
        cu = c[0]
        cv = c[1]
        for o in offs:
            nb = (cu + o[0], cv + o[1])
            if nb in cells:
                ra = find(c)
                rb = find(nb)
                if ra != rb:
                    parent[ra] = rb
    groups = {}
    for c in cells:
        r = find(c)
        if r in groups:
            groups[r].append(c)
        else:
            groups[r] = [c]
    out = []
    for g in groups.values():
        su = 0.0
        sv = 0.0
        for c in g:
            su += c[0]
            sv += c[1]
        out.append({"u": su / len(g) * step, "v": sv / len(g) * step, "n": len(g), "cells": g})
    return out


def quat_to_R(q):
    w, x, y, z = q
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]


def make_camera(cam_obs):
    K = cam_obs.intrinsics
    pose = cam_obs.camera_pose
    pos = as_floats(pose.position)
    q = as_floats(pose.quaternion_wxyz)
    return {"fx": float(K[0][0]), "fy": float(K[1][1]), "cx": float(K[0][2]), "cy": float(K[1][2]),
            "pos": pos, "R": quat_to_R(q), "frame": pose.frame}


def cam_ray(cam, u, v):
    dx = (u - cam["cx"]) / cam["fx"]
    dy = (v - cam["cy"]) / cam["fy"]
    R = cam["R"]
    return (R[0][0] * dx + R[0][1] * dy + R[0][2],
            R[1][0] * dx + R[1][1] * dy + R[1][2],
            R[2][0] * dx + R[2][1] * dy + R[2][2])


def cam_plane_point(cam, u, v, z):
    d = cam_ray(cam, u, v)
    if abs(d[2]) < 1e-9:
        return None
    s = (z - cam["pos"][2]) / d[2]
    return (cam["pos"][0] + s * d[0], cam["pos"][1] + s * d[1], z, s)


def cam_depth_point(cam, u, v, depth):
    d = cam_ray(cam, u, v)
    p = cam["pos"]
    return (p[0] + depth * d[0], p[1] + depth * d[1], p[2] + depth * d[2])


def depth_at(depth, u, v):
    try:
        return float(depth[int(v)][int(u)])
    except Exception:
        return None


def blobs_world(blobs, cam, table_z, depth, step):
    out = []
    for b in blobs:
        cells = b["cells"]
        if depth is not None:
            k = max(1, len(cells) // 6)
            good = 0
            tot = 0
            for i in range(0, len(cells), k):
                c = cells[i]
                dv = depth_at(depth, c[0] * step, c[1] * step)
                if dv is None or dv <= 0:
                    continue
                p = cam_depth_point(cam, c[0] * step, c[1] * step, dv)
                tot += 1
                if abs(p[2] - table_z) < 0.015:
                    good += 1
            if tot and good < 0.5 * tot:
                continue
        res = cam_plane_point(cam, b["u"], b["v"], table_z)
        if res is None:
            continue
        pix = step * res[3] / cam["fx"]
        out.append({"x": res[0], "y": res[1], "a": b["n"] * pix * pix, "u": b["u"], "v": b["v"]})
    return out


def hungarian(cost):
    n = len(cost)
    INF = 1e18
    u = [0.0] * (n + 1)
    v = [0.0] * (n + 1)
    p = [0] * (n + 1)
    way = [0] * (n + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [INF] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = INF
            j1 = 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    ans = [0] * n
    for j in range(1, n + 1):
        if p[j] > 0:
            ans[p[j] - 1] = j - 1
    return ans


def nearest_home(homes, p):
    best = None
    bd = None
    for k in range(len(homes)):
        d = dist2(homes[k], p)
        if bd is None or d < bd:
            bd = d
            best = k
    return best, bd


def find_events(dets, homes, home_r=0.015, merge_gap=3, pad=2):
    off = []
    for D in dets:
        o = False
        for d in D:
            k, bd = nearest_home(homes, (d["x"], d["y"]))
            if bd > home_r:
                o = True
                break
        off.append(o)
    events = []
    t = 0
    n = len(dets)
    while t < n:
        if not off[t]:
            t += 1
            continue
        s = t
        e = t
        while True:
            j = e + 1
            while j < n and not off[j] and j - e <= merge_gap:
                j += 1
            if j < n and off[j] and j - e <= merge_gap:
                e = j
                continue
            break
        events.append([max(0, s - pad), min(n - 1, e + pad)])
        t = e + 1
    return events


def merge_short_events(events, max_span=40):
    """One swap lasts ~35 frames; an occlusion can split it into two windows that would
    otherwise be read as two swaps (which cancel). Merge neighbours that fit in one swap."""
    out = []
    for ev in events:
        if out and ev[1] - out[len(out) - 1][0] <= max_span:
            out[len(out) - 1] = [out[len(out) - 1][0], ev[1]]
        else:
            out.append([ev[0], ev[1]])
    return out


def run_tracker(dets, homes, frames, single_area, gate=0.045):
    K = len(homes)
    pos = [tuple(h) for h in homes]
    vel = [(0.0, 0.0)] * K
    trust = [True] * K
    first_bad = [len(frames)] * K
    out = [[] for i in range(K)]
    for fi in range(len(frames)):
        D = dets[frames[fi]]
        pred = [(pos[i][0] + vel[i][0], pos[i][1] + vel[i][1]) for i in range(K)]
        pairs = []
        for i in range(K):
            for j in range(len(D)):
                dd = dist2(pred[i], (D[j]["x"], D[j]["y"]))
                if dd < gate:
                    pairs.append((dd, i, j))
        pairs.sort()
        ti = {}
        dj = {}
        for pr in pairs:
            i = pr[1]
            j = pr[2]
            if i in ti or j in dj:
                continue
            ti[i] = j
            dj[j] = i
        for i in range(K):
            ambiguous = False
            if i in ti:
                j = ti[i]
                d = D[j]
                dp = (d["x"], d["y"])
                if d["a"] > 1.6 * single_area or d["a"] < 0.35 * single_area:
                    ambiguous = True
                for k in range(K):
                    if k != i and dist2(pred[k], dp) < 0.03:
                        ambiguous = True
                my = dist2(pred[i], dp)
                for jj in range(len(D)):
                    if jj != j and dist2(pred[i], (D[jj]["x"], D[jj]["y"])) < max(0.025, my + 0.012):
                        ambiguous = True
                newp = pred[i] if ambiguous else dp
                vel[i] = (0.5 * (newp[0] - pos[i][0]) + 0.5 * vel[i][0], 0.5 * (newp[1] - pos[i][1]) + 0.5 * vel[i][1])
                pos[i] = newp
            else:
                ambiguous = True
                vel[i] = (vel[i][0] * 0.7, vel[i][1] * 0.7)
                pos[i] = pred[i]
            if ambiguous and trust[i]:
                trust[i] = False
                first_bad[i] = fi
            out[i].append(pos[i])
    return out, first_bad


def event_cost(dets, homes, s, e, single_area):
    K = len(homes)
    fw, fbad = run_tracker(dets, homes, list(range(s, e + 1)), single_area)
    bw, bbad = run_tracker(dets, homes, list(range(e, s - 1, -1)), single_area)
    cost = [[0.0] * K for i in range(K)]
    for a in range(K):
        ta = s + fbad[a] - 1
        for b in range(K):
            tb = e - bbad[b] + 1
            if tb <= ta:
                tot = 0.0
                cnt = 0
                for t in range(tb, ta + 1):
                    tot += dist2(fw[a][t - s], bw[b][e - t])
                    cnt += 1
                c = tot / cnt
            else:
                pf = fw[a][max(0, ta - s)]
                pb = bw[b][max(0, e - tb)]
                c = 0.02 + dist2(pf, pb) / (1.0 + 0.1 * (tb - ta))
            cost[a][b] = c
    return cost


def swap_votes(dets, homes, home_r=0.015, mid_tol=0.008):
    K = len(homes)
    mids = []
    for a in range(K):
        for b in range(a + 1, K):
            mids.append(((homes[a][0] + homes[b][0]) / 2.0, (homes[a][1] + homes[b][1]) / 2.0, a, b,
                         dist2(homes[a], homes[b]) / 2.0))
    votes = {}
    for t in range(len(dets)):
        off = []
        for d in dets[t]:
            k, bd = nearest_home(homes, (d["x"], d["y"]))
            if bd > home_r:
                off.append((d["x"], d["y"]))
        seen = {}
        for i in range(len(off)):
            for j in range(i + 1, len(off)):
                m = ((off[i][0] + off[j][0]) / 2.0, (off[i][1] + off[j][1]) / 2.0)
                half = dist2(off[i], off[j]) / 2.0
                for mm in mids:
                    if dist2(m, (mm[0], mm[1])) < mid_tol and 0.25 * mm[4] < half < 3.0 * mm[4]:
                        key = (mm[2], mm[3])
                        if key not in seen:
                            seen[key] = True
                            if key in votes:
                                votes[key].append(t)
                            else:
                                votes[key] = [t]
    return votes


def involutions(K):
    res = []

    def rec(rem, pairs):
        if not rem:
            res.append(list(pairs))
            return
        rest = rem[1:]
        rec(rest, pairs)
        for i in range(len(rest)):
            rec(rest[:i] + rest[i + 1:], pairs + [(rem[0], rest[i])])

    rec(list(range(K)), [])
    return res


def vacant_runs(dets, homes, s, e, r=0.012):
    """Longest run of frames in [s, e] in which nothing is detected on each home."""
    K = len(homes)
    best = [0] * K
    cur = [0] * K
    for t in range(s, e + 1):
        occ = [False] * K
        for d in dets[t]:
            k, bd = nearest_home(homes, (d["x"], d["y"]))
            if bd < r:
                occ[k] = True
        for h in range(K):
            if occ[h]:
                cur[h] = 0
            else:
                cur[h] += 1
                if cur[h] > best[h]:
                    best[h] = cur[h]
    return best


def best_involution(cost, votes_in, invs, K, beta, vfull, min_votes, eligible_votes, vac, min_vacant):
    best = None
    for pairs in invs:
        ok = True
        for pr in pairs:
            if votes_in.get(pr, 0) < eligible_votes or vac[pr[0]] < min_vacant or vac[pr[1]] < min_vacant:
                ok = False
                break
        if not ok:
            continue
        perm = list(range(K))
        for pr in pairs:
            perm[pr[0]] = pr[1]
            perm[pr[1]] = pr[0]
        c = 0.0
        for a in range(K):
            c += cost[a][perm[a]]
        for pr in pairs:
            v = votes_in.get(pr, 0)
            if v >= min_votes:
                c -= beta * min(v, vfull) / vfull
        if best is None or c < best[0]:
            best = (c, perm, pairs)
    return best


ELIGIBLE_VOTES = 2
MIN_VACANT = 12


def track_video_targets(frames, step=2):
    """Returns dict with homes (robot_base xy of the targets in the last frame), table_z and
    label_at(home, t) -> identity, final_home_of(identity)."""
    cams = []
    last_cam = frames[len(frames) - 1].cameras["front"]
    cam = make_camera(last_cam)
    first_cam = make_camera(frames[0].cameras["front"])
    static = dist2(cam["pos"], first_cam["pos"]) < 1e-4 and abs(cam["pos"][2] - first_cam["pos"][2]) < 1e-4
    log("front camera", [round(v, 3) for v in cam["pos"]], "frame", cam["frame"], "static", static)
    # table height = median height of target pixels in the last frame
    depth = last_cam.depth_m
    bl = detect_blobs(last_cam.rgb, step)
    big_blobs = [b for b in bl if b["n"] >= 8]
    if len(big_blobs) < 2:
        # targets not found with the default purple test (e.g. coloured light): loosen it
        COLOR_RG[0] = 10
        COLOR_BG[0] = 20
        bl = detect_blobs(last_cam.rgb, step)
        log("purple test loosened; blobs", len(bl))
    zs = []
    for b in bl:
        cells = b["cells"]
        for i in range(0, len(cells), 3):
            c = cells[i]
            dv = depth_at(depth, c[0] * step, c[1] * step)
            if dv is not None and dv > 0:
                zs.append(cam_depth_point(cam, c[0] * step, c[1] * step, dv)[2])
    table_z = median(zs)
    log("target surface z", round(table_z, 4), "blobs last frame", len(bl))
    dets = []
    for t in range(len(frames)):
        fc = frames[t].cameras["front"]
        c = cam if static else make_camera(fc)
        dets.append(blobs_world(detect_blobs(fc.rgb, step), c, table_z, fc.depth_m, step))
    # homes: the targets' resting places in the final frame (robot parked, nothing occluded);
    # a target is a full-size blob, so small pink fragments (lit edges) are not homes
    areas = [d["a"] for d in dets[len(dets) - 1]]
    med_area = median(areas)
    home_dets = [d for d in dets[len(dets) - 1] if d["a"] >= 0.5 * med_area]
    single = median([d["a"] for d in home_dets])
    dets = [[d for d in D if d["a"] >= 0.25 * single] for D in dets]
    homes = [(d["x"], d["y"]) for d in home_dets]
    K = len(homes)
    log("homes", K, [[round(h[0], 3), round(h[1], 3)] for h in homes], "single area", round(single, 6))
    counts = {}
    for D in dets:
        counts[len(D)] = counts.get(len(D), 0) + 1
    log("detection count histogram", sorted(counts.items()))
    full = [[d for d in D if 0.5 * single <= d["a"] <= 1.6 * single] for D in dets]
    raw_events = find_events(full, homes)
    events = merge_short_events(raw_events)
    log("motion events", len(raw_events), "merged", len(events))
    votes = swap_votes(dets, homes)
    invs = involutions(K)
    lab = list(range(K))
    timeline = []
    for ev in events:
        s = ev[0]
        e = ev[1]
        cost = event_cost(dets, homes, s, e, single)
        vin = {}
        for key in votes:
            cnt = 0
            for tt in votes[key]:
                if s <= tt <= e:
                    cnt += 1
            if cnt:
                vin[key] = cnt
        vac = vacant_runs(dets, homes, s, e)
        best = best_involution(cost, vin, invs, K, 1.0, 20.0, 5, ELIGIBLE_VOTES, vac, MIN_VACANT)
        perm = best[1]
        new = [None] * K
        for a in range(K):
            new[perm[a]] = lab[a]
        if best[2]:
            log("swap event", s, e, "pairs", best[2], "votes", [(pr, vin.get(pr, 0)) for pr in best[2]],
                "vacant", [(vac[pr[0]], vac[pr[1]]) for pr in best[2]])
        timeline.append(((s + e) / 2.0, new))
        lab = new
    final_home = {}
    for h in range(K):
        final_home[lab[h]] = h

    def label_at(h, t):
        cur = list(range(K))
        for item in timeline:
            if item[0] > t:
                break
            cur = item[1]
        return cur[h]

    return {"homes": homes, "table_z": table_z, "label_at": label_at, "final_home": final_home,
            "cam": cam, "n_events": len(events)}


# ----------------------------------------------------------------------------- main

def cube_chains(releases):
    """Group pick/place segments into per-cube chains: a pick continues the chain whose latest
    release is where the pick happened."""
    chains = []
    for r in releases:
        best = None
        best_d = None
        for ch in chains:
            d = dist2(ch[len(ch) - 1]["pos"], r["grasp"])
            if d < 0.03 and (best_d is None or d < best_d):
                best_d = d
                best = ch
        if best is None:
            chains.append([r])
        else:
            best.append(r)
    return chains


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
    cur, cur_g = frame_robot(state)
    if cur is None:
        raise ValueError("cannot read current end-effector pose")
    cur_pos, cur_q, cur_yaw, ee_frame = cur
    frame = ee_frame if ee_frame is not None else base_frame
    log("current ee", [round(v, 3) for v in cur_pos], "q", [round(v, 3) for v in cur_q], "frame", frame)

    frames = list(cam_robomme.get_conditioning_video())
    log("video frames", len(frames))
    samples = []
    for idx in range(len(frames)):
        pose, g = frame_robot(frames[idx])
        if pose is None:
            continue
        samples.append({"pos": pose[0], "yaw": pose[2], "g": g, "index": idx})
    releases, grasp_zs, method = extract_state_events(samples)
    log("releases", [[r["index"], round(r["pos"][0], 3), round(r["pos"][1], 3)] for r in releases])
    if not releases:
        raise ValueError("no pick/place segments in the conditioning video")
    grasp_z = median(grasp_zs) if grasp_zs else None

    # ---------------- which chain belongs to the named cube
    chains = cube_chains(releases)
    cands = find_cube_candidates(color, frame)
    best_cube = None
    if cands:
        best_cube = max(cands, key=lambda c: (c["score"] or 0.0))
    chain = None
    if best_cube is not None:
        bd = None
        for ch in chains:
            d = dist2(ch[len(ch) - 1]["pos"], best_cube["center"])
            if bd is None or d < bd:
                bd = d
                chain = ch
        log("named cube seen at", [round(v, 3) for v in best_cube["center"]], "chain end dist", round(bd, 3))
    if chain is None:
        chain = max(chains, key=lambda ch: len(ch))
    final_rel = chain[len(chain) - 1]
    returned = dist2(final_rel["pos"], chain[0]["grasp"]) < 0.03
    placements = chain[:len(chain) - 1] if (returned and len(chain) > 1) else chain
    log("chains", [len(ch) for ch in chains], "chosen chain placements",
        [[p["index"], round(p["pos"][0], 3), round(p["pos"][1], 3)] for p in placements], "returned", returned)
    if ordinal == -1 or ordinal > len(placements):
        log("ordinal", ordinal, "beyond", len(placements), "placements; using last")
        target_rel = placements[len(placements) - 1]
    else:
        target_rel = placements[ordinal - 1]

    # ---------------- follow that target's identity through the swaps
    gx = target_rel["pos"][0]
    gy = target_rel["pos"][1]
    try:
        tr = track_video_targets(frames)
        homes = tr["homes"]
        if len(homes) < 1:
            raise ValueError("no targets detected")
        h, hd = nearest_home(homes, target_rel["pos"])
        ident = tr["label_at"](h, target_rel["index"])
        goal_home = tr["final_home"][ident]
        gx, gy = homes[goal_home]
        log("placement", ordinal, "at t", target_rel["index"], "was on home", h, "(d", round(hd, 3), ") identity", ident,
            "-> now at home", goal_home, [round(gx, 3), round(gy, 3)])
        report["events"] = tr["n_events"]
    except Exception as exc:
        log("target tracking failed (", short(exc, 200), "); using the placement location itself")
        report["tracking_error"] = short(exc, 200)
    report["goal_xy"] = [round(gx, 4), round(gy, 4)]

    # ---------------- locate the cube now (video release pose is exact unless it moved)
    cube_xy = (final_rel["pos"][0], final_rel["pos"][1])
    cube_top = None
    cube_yaw_seen = None
    cube_moved = False
    if best_cube is not None:
        d = dist2(best_cube["center"], cube_xy)
        cube_top = best_cube["center"][2]
        cube_yaw_seen = best_cube["yaw"]
        if d > 0.02:
            cube_xy = (best_cube["center"][0], best_cube["center"][1])
            cube_moved = True
    if grasp_z is None:
        grasp_z = final_rel["pos"][2]
    place_z = max(target_rel["pos"][2], grasp_z - 0.004) + 0.006

    grasp_q = tuple(cur_q)
    yaw_ref = samples[0]["yaw"]
    dyaw = None
    if final_rel["yaw"] is not None and yaw_ref is not None:
        dyaw = wrap_quarter(final_rel["yaw"] - yaw_ref)
    if cube_moved and cube_yaw_seen is not None and yaw_ref is not None:
        dyaw = wrap_quarter(cube_yaw_seen - yaw_ref)
    if dyaw is not None:
        grasp_q = qnorm(qmul(qz(dyaw), cur_q))
    report["cube_xy"] = [round(cube_xy[0], 4), round(cube_xy[1], 4)]
    hover = grasp_z + 0.13
    log("plan: cube", report["cube_xy"], "grasp_z", round(grasp_z, 4), "goal", report["goal_xy"],
        "place_z", round(place_z, 4))

    # ---------------- pick
    open_gripper()
    move((cube_xy[0], cube_xy[1], hover), grasp_q, frame, tol=0.02, steps=300, label="above-cube")
    move((cube_xy[0], cube_xy[1], grasp_z + 0.05), grasp_q, frame, tol=0.015, steps=150, label="pre-grasp")
    move((cube_xy[0], cube_xy[1], grasp_z), grasp_q, frame, tol=0.008, steps=150, label="grasp")
    close_gripper()
    after_pose, after_g = current_pose()
    log("gripper after close", after_g)
    hold_level = report.get("gripper_hold_level")
    empty_level = report.get("gripper_empty_level")
    if (after_g is not None and hold_level is not None and empty_level is not None
            and after_g < empty_level + 0.4 * (hold_level - empty_level)):
        log("grasp looks empty; retrying")
        open_gripper()
        move((cube_xy[0], cube_xy[1], hover), grasp_q, frame, tol=0.02, steps=200, label="retreat")
        cands = find_cube_candidates(color, frame)
        if cands:
            b2 = min(cands, key=lambda c: dist2(c["center"], cube_xy))
            cube_xy = (b2["center"][0], b2["center"][1])
        move((cube_xy[0], cube_xy[1], grasp_z + 0.05), grasp_q, frame, tol=0.015, steps=150, label="pre-grasp2")
        move((cube_xy[0], cube_xy[1], grasp_z), grasp_q, frame, tol=0.008, steps=150, label="grasp2")
        close_gripper()
    move((cube_xy[0], cube_xy[1], hover), grasp_q, frame, tol=0.02, steps=200, label="lift")

    # ---------------- place
    move((gx, gy, hover), grasp_q, frame, tol=0.015, steps=300, label="above-goal")
    move((gx, gy, place_z + 0.04), grasp_q, frame, tol=0.01, steps=150, label="pre-place")
    move((gx, gy, place_z), grasp_q, frame, tol=0.008, steps=150, label="place")
    open_gripper()
    move((gx, gy, place_z + 0.08), grasp_q, frame, tol=0.03, steps=150, label="retreat")
    report["done"] = True


try:
    main()
except Exception as exc:
    report["error"] = short(exc, 400)
    print("program error:", short(exc, 400))

result = report

# RememberColor3-VLA-v0 -- v05_guarded
# Strategy (derived from the 250 demonstrations, no world constants):
#   1. At reset, the single cue cube is visible: segment it, read its colour
#      (chromaticity) from the point-cloud colours / RGB pixels.
#   2. Hold still (commands are zeroed by the env during the cue / empty phase)
#      and re-segment after every tick until >= 2 cubes are visible.
#   3. Pick the cube whose colour is closest to the cue colour, localise its top
#      face in 3D, and servo the open gripper straight onto it so the fingers
#      straddle the cube (tcp ~20% of a cube height above the table), then close
#      the gripper on it.  One native tick per iteration; the budget is tiny (25).
import math

ARM = "primary"
CUBE_PROMPTS = ["cube", "small cube", "colored cube", "block"]
COLOR_WORDS = ["red", "green", "blue", "yellow", "purple", "orange", "cyan",
               "magenta", "pink", "white", "black", "brown", "gray"]
MIN_SCORE = 0.25
SCORE_FLOOR = [MIN_SCORE]
MAX_TICKS = 40          # safety cap; the env truncates first
EPISODE_STEP_BUDGET = 25   # native control steps per episode (benchmark control profile)
SERVO_GAIN = 2.0        # commanded offset = gain * remaining error (PD lag compensation)
STEP_CLIP = 0.15        # metres, per-axis cap on commanded offset

report = {"version": "v05_guarded", "events": []}


def note(*parts):
    text = " ".join(str(p) for p in parts)
    print(text)
    if len(report["events"]) < 200:
        report["events"].append(text)


def fl(v):
    return float(v)


def vec3(v):
    return [fl(v[0]), fl(v[1]), fl(v[2])]


def quantile(values, frac):
    ordered = sorted(values)
    if len(ordered) == 0:
        return 0.0
    idx = int(round((len(ordered) - 1) * frac))
    return ordered[idx]


# ---------------------------------------------------------------- context
ctx = get_task_context()
try:
    report["language"] = str(ctx.language)
except Exception:
    report["language"] = "?"
note("language:", report["language"])
try:
    note("task_meta:", str(cam_mikasa.get_task_metadata())[:1500])
except Exception as exc:
    note("task_meta error", exc)
CTRL_META = None
try:
    CTRL_META = cam_mikasa.get_controller_metadata()
    note("ctrl_meta:", str(CTRL_META)[:2500])
except Exception as exc:
    note("ctrl_meta error", exc)

state0 = get_robot_state()
EMB = None
try:
    EMB = state0.embodiment
except Exception:
    EMB = None
BASE_FRAME = None
try:
    BASE_FRAME = state0.base_frame
except Exception:
    BASE_FRAME = None


def ee_pose(state):
    return state.end_effector_poses[ARM]


def ee_pos(state):
    return vec3(ee_pose(state).position)


def joints(state):
    return [fl(v) for v in state.joint_positions[ARM]]


EE0 = ee_pose(state0)
FRAME = BASE_FRAME
try:
    FRAME = EE0.frame
except Exception:
    FRAME = BASE_FRAME
QUAT0 = [fl(v) for v in EE0.quaternion_wxyz]
Q0 = joints(state0)
P0 = ee_pos(state0)
note("frame", FRAME, "base", BASE_FRAME, "emb", EMB, "ee0", [round(v, 4) for v in P0], "quat0", [round(v, 4) for v in QUAT0])


# ---------------------------------------------------------------- cameras / pixels
def obs_cameras(obs):
    try:
        return obs.cameras
    except Exception:
        pass
    try:
        return obs.images
    except Exception:
        return None


CAM_NAMES = []
try:
    cams0 = obs_cameras(get_observation())
    for name in cams0:
        CAM_NAMES.append(str(name))
except Exception as exc:
    note("camera listing failed", exc)
note("cameras", CAM_NAMES)
FRONT = "front"
WRIST = "wrist"
if len(CAM_NAMES) > 0 and FRONT not in CAM_NAMES:
    for name in CAM_NAMES:
        if "front" in name or "base" in name:
            FRONT = name
if len(CAM_NAMES) > 0 and WRIST not in CAM_NAMES:
    for name in CAM_NAMES:
        if "wrist" in name or "hand" in name:
            WRIST = name


def camera_rgb(cam_name):
    """Return the current RGB image of a camera or None."""
    try:
        obs = get_observation([cam_name])
    except Exception:
        try:
            obs = get_observation()
        except Exception:
            return None
    cams = obs_cameras(obs)
    if cams is None:
        return None
    cam = None
    try:
        cam = cams[cam_name]
    except Exception:
        return None
    for attempt in range(4):
        try:
            if attempt == 0:
                return cam.rgb
            if attempt == 1:
                return cam.image
            if attempt == 2:
                return cam["rgb"]
            return cam.color
        except Exception:
            pass
    return None


def rgb_size(rgb):
    try:
        return len(rgb), len(rgb[0])
    except Exception:
        return None


def chroma(r, g, b):
    s = r + g + b
    if s <= 1e-6:
        return None
    return [r / s, g / s, b / s]


def chroma_dist(a, b):
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))


def robust_color(samples):
    """samples: list of (r,g,b) floats. Keep the more saturated half; return mean chroma and mean rgb."""
    rows = []
    for smp in samples:
        r, g, b = smp
        mx = max(r, g, b)
        mn = min(r, g, b)
        if mx <= 1e-6:
            continue
        rows.append(((mx - mn) / mx, r, g, b))
    if len(rows) == 0:
        return None
    rows = sorted(rows, key=lambda t: -t[0])
    keep = rows[: max(1, (len(rows) + 1) // 2)]
    r = sum(t[1] for t in keep) / len(keep)
    g = sum(t[2] for t in keep) / len(keep)
    b = sum(t[3] for t in keep) / len(keep)
    c = chroma(r, g, b)
    if c is None:
        return None
    return {"chroma": c, "rgb": [r, g, b], "n": len(keep)}


def pixel_color(rgb, box, mask):
    if rgb is None or box is None:
        return None
    size = rgb_size(rgb)
    if size is None:
        return None
    height, width = size
    x1 = max(0, int(math.floor(box[0])))
    y1 = max(0, int(math.floor(box[1])))
    x2 = min(width - 1, int(math.ceil(box[2])))
    y2 = min(height - 1, int(math.ceil(box[3])))
    samples = []
    use_mask = mask is not None
    for y in range(y1, y2 + 1):
        for x in range(x1, x2 + 1):
            if use_mask:
                try:
                    if not bool(mask[y][x]):
                        continue
                except Exception:
                    use_mask = False
            px = rgb[y][x]
            samples.append((fl(px[0]), fl(px[1]), fl(px[2])))
    if len(samples) == 0:
        return None
    return robust_color(samples)


def cloud_color(pc):
    cols = None
    for attempt in range(3):
        try:
            if attempt == 0:
                cols = pc.colors
            elif attempt == 1:
                cols = pc.rgb
            else:
                cols = pc.colors_rgb
            if cols is not None:
                break
        except Exception:
            cols = None
    if cols is None:
        return None
    samples = []
    try:
        count = len(cols)
        stride = max(1, count // 600)
        for i in range(0, count, stride):
            c = cols[i]
            samples.append((fl(c[0]), fl(c[1]), fl(c[2])))
    except Exception:
        return None
    if len(samples) == 0:
        return None
    return robust_color(samples)


# ---------------------------------------------------------------- segmentation
def box_of(cand):
    try:
        b = cand.box_xyxy
        if b is None:
            return None
        return [fl(b[0]), fl(b[1]), fl(b[2]), fl(b[3])]
    except Exception:
        return None


def iou(a, b):
    if a is None or b is None:
        return 0.0
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    if ua <= 1e-9:
        return 0.0
    return inter / ua


def seg_items(seg):
    """Normalise a SegmentationSet into a list of (cand, mask, score, box)."""
    items = []
    cands = None
    try:
        cands = list(seg.segmentations)
    except Exception:
        cands = None
    if cands is not None:
        for cand in cands[:10]:
            score = 1.0
            try:
                score = fl(cand.score)
            except Exception:
                score = 1.0
            mask = None
            try:
                mask = cand.mask
            except Exception:
                mask = None
            items.append((cand, mask, score, box_of(cand)))
        return items
    masks = []
    scores = []
    boxes = []
    try:
        masks = list(seg.masks)
    except Exception:
        masks = []
    try:
        scores = [fl(v) for v in seg.scores]
    except Exception:
        scores = []
    try:
        boxes = list(seg.boxes)
    except Exception:
        boxes = []
    for i in range(min(10, len(masks))):
        score = scores[i] if i < len(scores) else 1.0
        box = None
        if i < len(boxes):
            try:
                b = boxes[i]
                box = [fl(b[0]), fl(b[1]), fl(b[2]), fl(b[3])]
            except Exception:
                box = None
        items.append((None, masks[i], score, box))
    return items


def segment_all(cam, prompts, enough=3):
    out = []
    for prompt in prompts:
        try:
            seg = segment_text(cam, prompt)
        except Exception as exc:
            note("segment_text error", cam, prompt, str(exc)[:200])
            continue
        ok = False
        try:
            ok = bool(seg.ok)
        except Exception:
            ok = False
        if not ok:
            continue
        for item in seg_items(seg):
            cand, mask, score, box = item
            if score < SCORE_FLOOR[0]:
                continue
            dup = False
            for other in out:
                if box is not None and iou(other["box"], box) > 0.5:
                    dup = True
                    if score > other["score"]:
                        other["score"] = score
                        other["cand"] = cand
                        other["mask"] = mask
                        other["box"] = box
                    break
            if not dup:
                out.append({"cand": cand, "mask": mask, "score": score, "box": box, "prompt": prompt})
        if enough is not None and len(out) >= enough:
            break
    return out


def cloud_points(pc):
    try:
        return len(pc.points)
    except Exception:
        return 0


def cloud_of(item, cam):
    sources = []
    if item["cand"] is not None:
        sources.append(item["cand"])
    if item["mask"] is not None:
        sources.append(item["mask"])
    frames = [FRAME]
    if BASE_FRAME is not None and BASE_FRAME != FRAME:
        frames.append(BASE_FRAME)
    for frame in frames:
        for src in sources:
            try:
                pc = mask_to_point_cloud(src, cam, target_frame=frame)
            except Exception:
                continue
            if cloud_points(pc) >= 5:
                return pc
    return None


def cube_geometry(pc):
    try:
        pts = pc.points
        count = len(pts)
    except Exception:
        return None
    if count < 5:
        return None
    stride = max(1, count // 1500)
    xs = []
    ys = []
    zs = []
    for i in range(0, count, stride):
        p = pts[i]
        xs.append(fl(p[0]))
        ys.append(fl(p[1]))
        zs.append(fl(p[2]))
    ztop = quantile(zs, 0.97)
    zlow = quantile(zs, 0.03)
    zext = ztop - zlow
    band = max(0.004, 0.25 * zext)
    tx = []
    ty = []
    for i in range(len(zs)):
        if zs[i] >= ztop - band:
            tx.append(xs[i])
            ty.append(ys[i])
    if len(tx) < 3:
        tx = xs
        ty = ys
    cx = sum(tx) / len(tx)
    cy = sum(ty) / len(ty)
    top_ext = min(quantile(tx, 0.95) - quantile(tx, 0.05), quantile(ty, 0.95) - quantile(ty, 0.05))
    size = zext
    if top_ext > 0 and (size < 0.6 * top_ext or size > 2.0 * top_ext):
        size = top_ext
    return {
        "center_xy": [cx, cy],
        "ztop": ztop,
        "zlow": zlow,
        "size": size,
        "ext": [quantile(xs, 0.9) - quantile(xs, 0.1), quantile(ys, 0.9) - quantile(ys, 0.1), zext],
        "top_ext": top_ext,
        "n": count,
    }


def detect_cubes(cam, prompts, need_color, rgb=None, enough=3):
    """Return list of valid cube candidates with 3D geometry and colour."""
    found = segment_all(cam, prompts, enough)
    if rgb is None and need_color:
        rgb = camera_rgb(cam)
    ee_z = ee_pos(get_robot_state())[2]
    cubes = []
    for item in found:
        pc = cloud_of(item, cam)
        geo = None
        if pc is not None:
            geo = cube_geometry(pc)
        if geo is None:
            continue
        ext = geo["ext"]
        if ext[0] > 0.15 or ext[1] > 0.15 or ext[2] > 0.15:
            continue
        if geo["ztop"] > ee_z - 0.05:
            continue
        # a cube stands up from the table: reject flat patches (height << footprint)
        if geo["top_ext"] > 0 and geo["ext"][2] < 0.3 * geo["top_ext"]:
            continue
        dup = False
        for other in cubes:
            dx = other["geo"]["center_xy"][0] - geo["center_xy"][0]
            dy = other["geo"]["center_xy"][1] - geo["center_xy"][1]
            if math.sqrt(dx * dx + dy * dy) < 0.6 * max(0.02, geo["size"]):
                dup = True
        if dup:
            continue
        col = None
        if need_color:
            col = cloud_color(pc)
            if col is None:
                col = pixel_color(rgb, item["box"], item["mask"])
        cubes.append({"cand": item["cand"], "score": item["score"], "box": item["box"], "geo": geo, "color": col, "cam": cam})
    return cubes


def safe_detect(cam, prompts, need_color, rgb=None, enough=3):
    try:
        return detect_cubes(cam, prompts, need_color, rgb, enough)
    except Exception as exc:
        note("detect_cubes raised", cam, str(exc)[:300])
        return []


def describe(cubes):
    out = []
    for c in cubes:
        col = c["color"]
        out.append({
            "score": round(c["score"], 3),
            "box": [round(v, 1) for v in c["box"]] if c["box"] is not None else None,
            "xy": [round(v, 4) for v in c["geo"]["center_xy"]],
            "ztop": round(c["geo"]["ztop"], 4),
            "size": round(c["geo"]["size"], 4),
            "rgb": [round(v, 1) for v in col["rgb"]] if col is not None else None,
        })
    return out


def color_name_scores(cam, box):
    """Fallback colour identity via SAM colour prompts: score of each colour word on the box."""
    scores = {}
    for word in COLOR_WORDS:
        best = 0.0
        try:
            seg = segment_text(cam, word + " cube")
            if seg.ok:
                for item in seg_items(seg):
                    if iou(item[3], box) > 0.3:
                        best = max(best, item[2])
        except Exception:
            pass
        scores[word] = best
    return scores


# ---------------------------------------------------------------- stepping
TICKS = [0]
DONE = [False]


def term_flag(res):
    flags = []
    for attempt in range(4):
        try:
            if attempt == 0:
                flags.append(bool(res.terminated))
            elif attempt == 1:
                flags.append(bool(res.truncated))
            elif attempt == 2:
                flags.append(bool(res.done))
            else:
                flags.append(bool(res.terminal))
        except Exception:
            pass
    return any(flags)


MODES = ["joint_position", "absolute_joint_position", "joint_positions", "joint"]
MODE_IDX = [0]


def make_action(target, grip):
    tgt = [fl(v) for v in target]
    mode = MODES[MODE_IDX[0]]
    cmd = None
    try:
        cmd = ArmCommand(mode, tgt, gripper_position=grip, embodiment=EMB)
    except Exception:
        cmd = ArmCommand(mode, tgt, gripper_position=grip)
    try:
        return RobotAction(arms={ARM: cmd})
    except Exception:
        return RobotAction({ARM: cmd})


STEP_MODE = ["step"]
FAILS = [0]


def tick(target, grip):
    """Advance exactly one native control tick toward a joint target."""
    if DONE[0]:
        return False
    while STEP_MODE[0] == "step":
        try:
            res = step(make_action(target, grip))
        except Exception as exc:
            note("step() raised with mode", MODES[MODE_IDX[0]], ":", str(exc)[:300])
            if TICKS[0] > 0 or MODE_IDX[0] + 1 >= len(MODES):
                # it worked before (episode probably over) or no mode left
                if TICKS[0] > 0:
                    DONE[0] = True
                    return False
                STEP_MODE[0] = "servo"
                break
            MODE_IDX[0] += 1
            continue
        if term_flag(res):
            TICKS[0] += 1
            note("terminal flag after tick", TICKS[0])
            DONE[0] = True
            return True
        failed = False
        try:
            failed = not bool(res.ok)
        except Exception:
            failed = False
        err = None
        try:
            err = res.error
        except Exception:
            err = None
        if err is not None and str(err) not in ("", "None"):
            failed = True
        if not failed:
            TICKS[0] += 1
            return True
        note("step result failed with mode", MODES[MODE_IDX[0]], ":", str(err)[:300])
        if TICKS[0] == 0 and MODE_IDX[0] + 1 < len(MODES):
            MODE_IDX[0] += 1
            continue
        if TICKS[0] == 0:
            STEP_MODE[0] = "servo"
            break
        # a failed tick after earlier successes: tolerate a few, then give up
        FAILS[0] += 1
        if FAILS[0] > 5:
            DONE[0] = True
            return False
        return True
    try:
        res = move_to_joints([fl(v) for v in target], tolerance=0.001, max_steps=1, arm=ARM)
        steps_done = 1
        try:
            steps_done = int(res.steps_executed)
        except Exception:
            steps_done = 1
        TICKS[0] += max(1, steps_done)
        if term_flag(res):
            DONE[0] = True
        return True
    except Exception as exc:
        note("move_to_joints raised:", str(exc)[:300])
        DONE[0] = True
        return False


def ik_joints(position, seed):
    try:
        ik = solve_ik(Pose([fl(v) for v in position], QUAT0, FRAME), seed_joints=seed)
    except Exception as exc:
        note("solve_ik raised", str(exc)[:200])
        return None
    ok = False
    try:
        ok = bool(ik.ok)
    except Exception:
        ok = False
    if not ok:
        return None
    for attempt in range(3):
        try:
            if attempt == 0:
                return [fl(v) for v in ik.joint_positions]
            if attempt == 1:
                return [fl(v) for v in ik.solution]
            return [fl(v) for v in ik.joints]
        except Exception:
            pass
    return None


# ---------------------------------------------------------------- 1. read the cue
cue = None
cue_cubes = safe_detect(FRONT, CUBE_PROMPTS, True, None, 2)
note("reset detections (front):", describe(cue_cubes))
if len(cue_cubes) == 0 and WRIST in CAM_NAMES:
    cue_cubes = safe_detect(WRIST, CUBE_PROMPTS, True, None, 2)
    note("reset detections (wrist):", describe(cue_cubes))
if len(cue_cubes) == 0:
    # the cue may only be visible in this very first frame: retry with a lower score floor
    SCORE_FLOOR[0] = 0.08
    cue_cubes = safe_detect(FRONT, CUBE_PROMPTS + ["colored block", "toy block"], True, None, 1)
    if len(cue_cubes) == 0 and WRIST in CAM_NAMES:
        cue_cubes = safe_detect(WRIST, CUBE_PROMPTS, True, None, 1)
    SCORE_FLOOR[0] = MIN_SCORE
    note("reset detections (low floor):", describe(cue_cubes))
if len(cue_cubes) >= 1:
    best = sorted(cue_cubes, key=lambda c: -c["score"])[0]
    cue = {"color": best["color"], "geo": best["geo"], "box": best["box"], "cam": best["cam"], "names": None}
    if best["color"] is None:
        cue["names"] = color_name_scores(best["cam"], best["box"])
        note("cue colour-word scores", cue["names"])
    report["cue_rgb"] = describe([best])[0]["rgb"]
early_three = len(cue_cubes) >= 2
report["reset_cube_count"] = len(cue_cubes)

# ---------------------------------------------------------------- 2. wait for the choice phase
cubes = []
if early_three:
    # the demonstrations always show exactly one cue cube at reset; extra detections are
    # most likely false positives, so keep the highest-scoring one as the cue and wait
    note("WARNING: several cube detections at reset; using the highest-scoring as cue")
wait_ticks = 0
while len(cubes) < 2 and not DONE[0] and TICKS[0] < MAX_TICKS:
    tick(Q0, 1.0)
    wait_ticks += 1
    seen = safe_detect(FRONT, CUBE_PROMPTS[:2], True, None, 3)
    note("tick", TICKS[0], "front cubes", len(seen))
    if len(seen) >= 2:
        full = safe_detect(FRONT, CUBE_PROMPTS, True, None, None)
        note("thorough detection", len(full))
        cubes = full if len(full) >= len(seen) else seen
    elif len(seen) == 1 and cue is not None and cue["color"] is not None and seen[0]["color"] is not None:
        one = seen[0]
        same_colour = chroma_dist(one["color"]["chroma"], cue["color"]["chroma"]) < 0.2
        dxc = one["geo"]["center_xy"][0] - cue["geo"]["center_xy"][0]
        dyc = one["geo"]["center_xy"][1] - cue["geo"]["center_xy"][1]
        moved = math.sqrt(dxc * dxc + dyc * dyc) > 1.5 * max(0.02, cue["geo"]["size"])
        # the cue cube never moves; a single cube elsewhere, a differently coloured one, or any
        # cube seen after a long wait means the choice phase has started and others were missed
        if moved or (not same_colour and wait_ticks >= 2) or TICKS[0] >= EPISODE_STEP_BUDGET - 13:
            more = safe_detect(FRONT, CUBE_PROMPTS, True, None, None)
            if WRIST in CAM_NAMES and len(more) < 2:
                more = safe_detect(WRIST, CUBE_PROMPTS, True, None, None)
            if len(more) >= 2:
                cubes = more
            else:
                cubes = seen
            note("single-cube go-ahead: moved", moved, "same colour", same_colour, "found", len(cubes))
report["wait_ticks"] = wait_ticks
note("choice phase at tick", TICKS[0], describe(cubes))

# ---------------------------------------------------------------- 3. choose the cube
target = None
if len(cubes) > 0:
    if cue is not None and cue["color"] is not None:
        ranked = []
        for c in cubes:
            if c["color"] is None:
                continue
            ranked.append((chroma_dist(c["color"]["chroma"], cue["color"]["chroma"]), c))
        ranked = sorted(ranked, key=lambda t: t[0])
        if len(ranked) > 0:
            target = ranked[0][1]
            report["match_dists"] = [round(t[0], 3) for t in ranked]
            if ranked[0][0] > 0.2:
                # the matching cube was probably missed: search harder, keep the best match
                note("poor colour match", round(ranked[0][0], 3), "- searching more prompts/cameras")
                extra = []
                for word in COLOR_WORDS:
                    extra = extra + safe_detect(FRONT, [word + " cube"], True, None, None)
                if WRIST in CAM_NAMES:
                    extra = extra + safe_detect(WRIST, CUBE_PROMPTS, True, None, None)
                for c in extra:
                    if c["color"] is None:
                        continue
                    dd = chroma_dist(c["color"]["chroma"], cue["color"]["chroma"])
                    if dd < ranked[0][0]:
                        ranked = [(dd, c)] + ranked
                        target = c
                report["match_dists_after"] = [round(t[0], 3) for t in ranked[:4]]
    if target is None and cue is not None and cue["names"] is not None:
        names = cue["names"]
        word = sorted(COLOR_WORDS, key=lambda w: -names[w])[0]
        note("matching by colour word", word)
        best_s = -1.0
        for c in cubes:
            sc = color_name_scores(c["cam"], c["box"])[word]
            if sc > best_s:
                best_s = sc
                target = c
    if target is None and cue is not None:
        # nearest to where the cue cube stood
        cxy = cue["geo"]["center_xy"]
        target = sorted(cubes, key=lambda c: (c["geo"]["center_xy"][0] - cxy[0]) ** 2 + (c["geo"]["center_xy"][1] - cxy[1]) ** 2)[0]
        note("fallback: cube nearest the cue location")
    if target is None:
        target = sorted(cubes, key=lambda c: -c["score"])[0]
        note("fallback: highest-score cube")
if target is not None:
    report["target"] = describe([target])[0]
note("target", report.get("target"))

# ---------------------------------------------------------------- 4. reach and touch
if target is not None and not DONE[0]:
    geo = target["geo"]
    cx = geo["center_xy"][0]
    cy = geo["center_xy"][1]
    size = max(0.01, geo["size"])
    ztop = geo["ztop"]
    zbot = ztop - size
    goal = [cx, cy, zbot + 0.2 * size]
    floor_low = zbot
    floor_high = ztop + 0.015
    note("goal", [round(v, 4) for v in goal], "size", round(size, 4))
    closing = False
    zhist = []
    last_q = Q0
    loop_errors = 0
    while not DONE[0] and TICKS[0] < MAX_TICKS and loop_errors < 6:
      try:
        st = get_robot_state()
        p = ee_pos(st)
        q = joints(st)
        err = [goal[i] - p[i] for i in range(3)]
        exy = math.sqrt(err[0] ** 2 + err[1] ** 2)
        cmd = []
        for i in range(3):
            d = SERVO_GAIN * err[i]
            d = max(-STEP_CLIP, min(STEP_CLIP, d))
            cmd.append(p[i] + d)
        floor = floor_low if exy < 0.6 * size else floor_high
        cmd[2] = max(cmd[2], floor)
        stalled = False
        if len(zhist) >= 2 and exy < 0.6 * size and zhist[-2] - p[2] < 0.003 and p[2] < ztop + 0.02:
            stalled = True
        zhist.append(p[2])
        late = TICKS[0] >= EPISODE_STEP_BUDGET - 3 and exy < 0.6 * size
        if (p[2] < ztop - 0.45 * size and exy < 0.4 * size) or stalled or late or closing:
            if not closing:
                note("closing at tick", TICKS[0], "stalled", stalled, "late", late)
            closing = True
        grip = 0.0 if closing else 1.0
        qt = ik_joints(cmd, q)
        if qt is None:
            qt = ik_joints(goal, q)
        if qt is None:
            note("IK failed at tick", TICKS[0], [round(v, 4) for v in cmd])
            qt = last_q
        last_q = qt
        note("tick", TICKS[0], "p", [round(v, 4) for v in p], "exy", round(exy, 4), "cmd", [round(v, 4) for v in cmd], "grip", grip)
        if not tick(qt, grip):
            break
      except Exception as exc:
        loop_errors += 1
        note("reach iteration error", str(exc)[:300])
        try:
            tick(last_q, 0.0 if closing else 1.0)
        except Exception:
            pass
    report["closing"] = closing
    try:
        report["final_ee"] = [round(v, 4) for v in ee_pos(get_robot_state())]
    except Exception:
        pass
else:
    # nothing to reach: keep the episode alive until the env ends it
    while not DONE[0] and TICKS[0] < MAX_TICKS:
        if not tick(Q0, 1.0):
            break

report["ticks"] = TICKS[0]
result = report

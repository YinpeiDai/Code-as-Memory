import math

# v01: read the conditioning video's per-frame robot state (EEF pose + gripper) to recover
# the demo's event timeline (grasps, releases = placements, button press = low dip with no
# gripper change), choose the placement the instruction names relative to the press, then
# pick the instructed cube (colour + video's last release location) and place it there
# using the demo's own grasp/release poses.  Transit at the demo's carry height.

report = {"version": "v01", "errors": []}
CAM = "front"


def say(msg):
    print(str(msg))


def clip(value, limit=1200):
    text = str(value)
    if len(text) > limit:
        return text[:limit] + "...<len " + str(len(text)) + ">"
    return text


def note_error(where, exc):
    msg = where + ": " + clip(exc, 500)
    report["errors"].append(msg)
    say("ERROR " + msg)


def fl(seq):
    try:
        seq = seq.tolist()
    except Exception:
        pass
    return [float(v) for v in seq]


def quantile(values, fraction):
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return None
    return ordered[int((len(ordered) - 1) * fraction)]


def dist2(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


# ---------------------------------------------------------------------------------------
# Context
# ---------------------------------------------------------------------------------------
language = ""
try:
    language = str(get_task_context().language)
except Exception as exc:
    note_error("context", exc)
report["language"] = language
say("LANGUAGE " + language)
lang = " " + language.lower().replace(",", " ").replace(".", " ") + " "

state0 = get_robot_state()
base_frame = state0.base_frame

# ---------------------------------------------------------------------------------------
# Video -> per-frame EEF position, quaternion, gripper
# ---------------------------------------------------------------------------------------
series = []  # (t, pos[3], quat[4], grip)
try:
    video = cam_robomme.get_conditioning_video()
    n_frames = len(video)
    for t in range(n_frames):
        try:
            rs = video[t].robot_state
            pose = rs.end_effector_poses["primary"]
            series.append((t, fl(pose.position), fl(pose.quaternion_wxyz),
                           float(rs.gripper_positions["primary"])))
        except Exception:
            continue
except Exception as exc:
    note_error("video", exc)
report["video_state_frames"] = len(series)
say("VIDEO_STATES " + str(len(series)))

OPEN_MIN = 0.9
CLOSED_MAX = 0.2


def grip_state(g):
    if g >= OPEN_MIN:
        return "O"
    if g <= CLOSED_MAX:
        return "C"
    return "H"


def stable_segments(items, min_len=6):
    """Run-length segments of gripper state, short flickers merged into neighbours."""
    segs = []
    for idx, item in enumerate(items):
        s = grip_state(item[3])
        if segs and segs[-1][0] == s:
            segs[-1][2] = idx
        else:
            segs.append([s, idx, idx])
    # drop short transitional runs (e.g. open->closing passes through H briefly)
    kept = []
    for seg in segs:
        if seg[2] - seg[1] + 1 >= min_len:
            if kept and kept[-1][0] == seg[0]:
                kept[-1][2] = seg[2]
            else:
                kept.append(seg)
    return kept


events = []  # dicts: kind grasp/release/press, idx, t, pos, quat
press_events = []
if len(series) > 10:
    zs_all = [it[1][2] for it in series]
    z_floor = quantile(zs_all, 0.0)
    low_thr = z_floor + 0.06
    segs = stable_segments(series)
    say("GRIP_SEGMENTS " + clip([(s[0], series[s[1]][0], series[s[2]][0]) for s in segs], 2000))
    for k in range(1, len(segs)):
        prev = segs[k - 1]
        cur = segs[k]
        kind = None
        if prev[0] == "H" and cur[0] == "O":
            kind = "release"
        elif prev[0] == "O" and cur[0] == "H":
            kind = "grasp"
        elif prev[0] == "H" and cur[0] == "C":
            kind = "grasp_lost"
        if kind is None:
            continue
        idx = prev[2] if kind != "grasp" else prev[2]
        # pose at the moment of the gripper change (lowest point in a small window)
        best = idx
        for j in range(max(0, idx - 5), min(len(series), idx + 6)):
            if series[j][1][2] < series[best][1][2]:
                best = j
        it = series[best]
        events.append({"kind": kind, "idx": best, "t": it[0], "pos": it[1], "quat": it[2],
                       "grip": it[3], "low": it[1][2] < low_thr})
    # low dips: contiguous runs with z < low_thr
    run = None
    dips = []
    for idx, it in enumerate(series):
        if it[1][2] < low_thr:
            if run is None:
                run = [idx, idx]
            else:
                run[1] = idx
        else:
            if run is not None:
                dips.append(run)
            run = None
    if run is not None:
        dips.append(run)
    for d in dips:
        gs = [series[j][3] for j in range(d[0], d[1] + 1)]
        changed = max(gs) - min(gs) > 0.15
        best = d[0]
        for j in range(d[0], d[1] + 1):
            if series[j][1][2] < series[best][1][2]:
                best = j
        it = series[best]
        if not changed:
            press_events.append({"kind": "press", "idx": best, "t": it[0], "pos": it[1],
                                 "state": grip_state(it[3]), "grip": it[3]})
    say("EVENTS " + clip([(e["kind"], e["t"], [round(v, 3) for v in e["pos"]], e["low"]) for e in events], 3000))
    say("PRESS_CANDIDATES " + clip([(e["t"], [round(v, 3) for v in e["pos"]], e["state"]) for e in press_events], 2000))

# ---------------------------------------------------------------------------------------
# Scene perception
# ---------------------------------------------------------------------------------------
obs = get_observation()
rgb_img = None
try:
    rgb_img = obs.cameras[CAM].rgb
except Exception as exc:
    note_error("rgb", exc)


def box_of(seg):
    try:
        return [float(v) for v in seg.box_xyxy]
    except Exception:
        return None


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def cloud_list(seg):
    try:
        pc = mask_to_point_cloud(seg, CAM, target_frame=base_frame)
        pts = pc.points
        try:
            pts = pts.tolist()
        except Exception:
            pts = [list(p) for p in pts]
        return pts
    except Exception as exc:
        note_error("cloud", exc)
        return []


def box_color(box):
    """Median RGB of the central part of a box in the current front image."""
    if rgb_img is None or box is None:
        return None
    x1, y1, x2, y2 = box
    w = x2 - x1
    h = y2 - y1
    xa = int(x1 + w * 0.3)
    xb = int(x2 - w * 0.3) + 1
    ya = int(y1 + h * 0.3)
    yb = int(y2 - h * 0.3) + 1
    try:
        patch = rgb_img[max(0, ya):yb, max(0, xa):xb].tolist()
    except Exception:
        return None
    rs = []
    gs = []
    bs = []
    for row in patch:
        for px in row:
            rs.append(px[0])
            gs.append(px[1])
            bs.append(px[2])
    if not rs:
        return None
    return [quantile(rs, 0.5), quantile(gs, 0.5), quantile(bs, 0.5)]


def hue_sat(c):
    r = c[0] / 255.0
    g = c[1] / 255.0
    b = c[2] / 255.0
    mx = max(r, g, b)
    mn = min(r, g, b)
    if mx <= 0:
        return 0.0, 0.0
    sat = (mx - mn) / mx
    if mx == mn:
        return 0.0, sat
    if mx == r:
        hue = 60.0 * (((g - b) / (mx - mn)) % 6.0)
    elif mx == g:
        hue = 60.0 * ((b - r) / (mx - mn) + 2.0)
    else:
        hue = 60.0 * ((r - g) / (mx - mn) + 4.0)
    return hue, sat


COLOR_HUES = {"red": 0.0, "orange": 30.0, "yellow": 58.0, "green": 120.0, "cyan": 180.0,
              "blue": 235.0, "purple": 280.0, "violet": 280.0, "magenta": 310.0, "pink": 330.0}


def hue_gap(a, b):
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


def detect(prompts, min_score):
    cands = []
    for prompt in prompts:
        try:
            segs = segment_text(CAM, prompt)
            lst = segs.segmentations
        except Exception as exc:
            note_error("segment " + prompt, exc)
            continue
        for seg in lst[:10]:
            b = box_of(seg)
            try:
                s = float(seg.score)
            except Exception:
                s = 0.0
            if b is None or s < min_score:
                continue
            dup = False
            for c in cands:
                if iou(c["box"], b) > 0.5:
                    dup = True
                    if s > c["score"]:
                        c["score"] = s
                        c["seg"] = seg
                    break
            if not dup:
                cands.append({"box": b, "score": s, "seg": seg, "prompt": prompt})
    return cands


def add_geometry(c):
    pts = cloud_list(c["seg"])
    c["n"] = len(pts)
    if len(pts) < 5:
        return False
    zhi = quantile([p[2] for p in pts], 0.95)
    top = [p for p in pts if p[2] > zhi - 0.006]
    if len(top) < 3:
        top = pts
    c["cx"] = quantile([p[0] for p in pts], 0.5)
    c["cy"] = quantile([p[1] for p in pts], 0.5)
    c["tx"] = quantile([p[0] for p in top], 0.5)
    c["ty"] = quantile([p[1] for p in top], 0.5)
    c["zlo"] = quantile([p[2] for p in pts], 0.05)
    c["zhi"] = zhi
    return True


def brief(c):
    out = {}
    for k in ("box", "score", "prompt", "n", "cx", "cy", "tx", "ty", "zlo", "zhi", "color", "hue", "sat"):
        if k in c:
            v = c[k]
            if k == "box":
                v = [round(x, 1) for x in v]
            elif k not in ("prompt",):
                try:
                    v = round(float(v), 4)
                except Exception:
                    pass
            out[k] = v
    return out


targets = []
for c in detect(["red and white target", "circular target on the table", "target"], 0.45):
    if add_geometry(c) and c["zhi"] - c["zlo"] < 0.03:
        targets.append(c)
say("TARGETS " + clip([brief(c) for c in targets], 3000))

buttons = detect(["button", "push button", "round button on a square base"], 0.12)
button = None
for c in buttons:
    if add_geometry(c):
        button = c
        break
if button is not None:
    say("BUTTON " + clip(brief(button)))

cubes = []
for c in detect(["cube", "small cube", "block"], 0.4):
    overlaps_target = False
    for t in targets:
        if iou(c["box"], t["box"]) > 0.5:
            overlaps_target = True
    if button is not None and iou(c["box"], button["box"]) > 0.3:
        continue
    col = box_color(c["box"])
    if col is None:
        continue
    hue, sat = hue_sat(col)
    c["color"] = col
    c["hue"] = hue
    c["sat"] = sat
    if sat < 0.35 or overlaps_target:
        continue
    if add_geometry(c):
        cubes.append(c)
say("CUBES " + clip([brief(c) for c in cubes], 3000))

# ---------------------------------------------------------------------------------------
# Instruction -> which placement
# ---------------------------------------------------------------------------------------
ORDINALS = [(" first ", 1), (" second ", 2), (" third ", 3), (" fourth ", 4), (" fifth ", 5),
            (" 1st ", 1), (" 2nd ", 2), (" 3rd ", 3), (" 4th ", 4), (" once ", 1), (" twice ", 2)]
relation = None
before_pos = lang.find(" before ")
after_pos = lang.find(" after ")
if before_pos >= 0 and (after_pos < 0 or before_pos < after_pos):
    relation = "before"
elif after_pos >= 0:
    relation = "after"
ordinal = None
for word, val in ORDINALS:
    if word in lang:
        ordinal = val
        break
is_last = (" last " in lang) or (" right before " in lang) or (" just before " in lang) or (" immediately before " in lang)
if relation is None and ((" when " in lang) or (" while " in lang) or (" as " in lang)):
    relation = "before"
    is_last = True
if (" right after " in lang) or (" just after " in lang) or (" immediately after " in lang):
    ordinal = 1
report["relation"] = relation
report["ordinal"] = ordinal
report["is_last"] = is_last
say("PARSE relation=" + str(relation) + " ordinal=" + str(ordinal) + " last=" + str(is_last))

color_word = None
for name in COLOR_HUES:
    if (" " + name + " ") in lang and ((" " + name + " cube") in lang or (" " + name + " block") in lang):
        color_word = name
        break
if color_word is None:
    for name in COLOR_HUES:
        if (" " + name + " ") in lang and name not in ("red",):
            color_word = name
            break
    if color_word is None and " red cube" in lang:
        color_word = "red"
report["color_word"] = color_word

releases = [e for e in events if e["kind"] == "release" and e["low"]]
grasps = [e for e in events if e["kind"] == "grasp" and e["low"]]


def near_target(pos, limit=0.05):
    best = None
    bd = None
    for t in targets:
        d = dist2(pos, (t["cx"], t["cy"]))
        if bd is None or d < bd:
            bd = d
            best = t
    if bd is not None and bd <= limit:
        return best, bd
    return None, bd


# placements = releases onto a target (or, if no targets seen, every release except a
# final return to where the first grasp happened)
placements = []
for e in releases:
    t, d = near_target(e["pos"])
    e["target_dist"] = d
    if len(targets) >= 2:
        if t is not None:
            placements.append(e)
    else:
        placements.append(e)
if len(targets) < 2 and placements and grasps:
    if dist2(placements[-1]["pos"], grasps[0]["pos"]) < 0.03 and len(placements) > 1:
        placements = placements[:-1]
say("PLACEMENTS " + clip([(e["t"], [round(v, 3) for v in e["pos"]], e.get("target_dist")) for e in placements], 2000))

# press time
press = None
if press_events:
    scored = []
    for e in press_events:
        s = 0.0
        if e["state"] == "C":
            s += 2.0
        if button is not None:
            d = dist2(e["pos"], (button["cx"], button["cy"]))
            if d < 0.06:
                s += 3.0
            s -= d
        # a dip that sits on a target with an object is not a press
        t, d2 = near_target(e["pos"], 0.03)
        if t is not None:
            s -= 1.0
        scored.append((s, e))
    best = scored[0]
    for item in scored:
        if item[0] > best[0]:
            best = item
    press = best[1]
if press is None and button is not None and series:
    # closest low approach to the button
    bd = None
    for idx, it in enumerate(series):
        d = dist2(it[1], (button["cx"], button["cy"])) + max(0.0, it[1][2] - 0.05)
        if bd is None or d < bd:
            bd = d
            press = {"t": it[0], "pos": it[1], "idx": idx, "state": "?"}
report["press_t"] = None if press is None else press["t"]
say("PRESS " + clip(None if press is None else (press["t"], [round(v, 3) for v in press["pos"]])))

chosen = None
if press is not None and placements:
    pt = press["t"]
    before = [e for e in placements if e["t"] < pt]
    after = [e for e in placements if e["t"] > pt]
    if relation == "before":
        if before:
            if is_last or ordinal is None:
                chosen = before[-1]
            else:
                chosen = before[min(len(before), ordinal) - 1]
    else:
        if after:
            if is_last and ordinal is None:
                chosen = after[-1]
            else:
                k = 1 if ordinal is None else ordinal
                chosen = after[min(len(after), k) - 1]
    if chosen is None:
        # nearest placement in time to the press on the requested side failed: take closest
        best = None
        for e in placements:
            d = abs(e["t"] - pt)
            if best is None or d < best[0]:
                best = (d, e)
        chosen = best[1]
        report["chosen_fallback"] = "closest_in_time"
elif placements:
    chosen = placements[0]
    report["chosen_fallback"] = "no_press"
say("CHOSEN " + clip(None if chosen is None else (chosen["t"], [round(v, 3) for v in chosen["pos"]])))

# placement pose
place_xy = None
place_z = None
place_quat = None
if chosen is not None:
    place_xy = (chosen["pos"][0], chosen["pos"][1])
    place_z = chosen["pos"][2]
    place_quat = chosen["quat"]
elif targets:
    place_xy = (targets[0]["cx"], targets[0]["cy"])
    place_z = targets[0]["zhi"] + 0.012
    report["place_fallback"] = "first_target"

# ---------------------------------------------------------------------------------------
# Which cube, and where to grasp it
# ---------------------------------------------------------------------------------------
last_release = releases[-1] if releases else None
cube = None
if cubes:
    scored = []
    for c in cubes:
        s = 0.0
        if color_word is not None:
            gap = hue_gap(c["hue"], COLOR_HUES[color_word])
            s -= gap / 30.0
        if last_release is not None:
            s -= dist2((c["tx"], c["ty"]), last_release["pos"]) / 0.05
        scored.append((s, c))
    best = scored[0]
    for item in scored:
        if item[0] > best[0]:
            best = item
    cube = best[1]
say("CUBE " + clip(None if cube is None else brief(cube)))

grasp_xy = None
grasp_z = None
grasp_quat = None
if last_release is not None and cube is not None and dist2((cube["tx"], cube["ty"]), last_release["pos"]) < 0.045:
    grasp_xy = (last_release["pos"][0], last_release["pos"][1])
    grasp_z = last_release["pos"][2]
    grasp_quat = last_release["quat"]
    report["grasp_source"] = "video_last_release"
elif cube is not None:
    grasp_xy = (cube["tx"], cube["ty"])
    gz = [e["pos"][2] for e in grasps]
    grasp_z = quantile(gz, 0.5) if gz else max(cube["zhi"] - 0.02, cube["zlo"] + 0.01)
    grasp_quat = last_release["quat"] if last_release is not None else None
    report["grasp_source"] = "perception"
elif last_release is not None:
    grasp_xy = (last_release["pos"][0], last_release["pos"][1])
    grasp_z = last_release["pos"][2]
    grasp_quat = last_release["quat"]
    report["grasp_source"] = "video_only"

ee0 = state0.end_effector_poses["primary"]
q_home = fl(ee0.quaternion_wxyz)
if grasp_quat is None:
    grasp_quat = q_home
if place_quat is None:
    place_quat = grasp_quat

# carry height: what the demo used while holding (median z of HOLD frames above the dips)
carry = []
if series:
    zs_all = [it[1][2] for it in series]
    lowz = quantile(zs_all, 0.0) + 0.06
    for it in series:
        if grip_state(it[3]) == "H" and it[1][2] > lowz:
            carry.append(it[1][2])
transit_z = quantile(carry, 0.5) if len(carry) > 10 else 0.15
if grasp_z is not None and place_z is not None:
    transit_z = max(transit_z, max(grasp_z, place_z) + 0.10)
transit_z = min(transit_z, 0.25)
report["transit_z"] = round(transit_z, 4)

report["grasp"] = None if grasp_xy is None else [round(grasp_xy[0], 4), round(grasp_xy[1], 4), round(grasp_z, 4)]
report["place"] = None if place_xy is None else [round(place_xy[0], 4), round(place_xy[1], 4), round(place_z, 4)]
say("PLAN grasp=" + str(report["grasp"]) + " place=" + str(report["place"]) + " transit_z=" + str(report["transit_z"]))

# ---------------------------------------------------------------------------------------
# Motion
# ---------------------------------------------------------------------------------------


def eef_now():
    st = get_robot_state()
    return fl(st.end_effector_poses["primary"].position), float(st.gripper_positions["primary"])


def move(pos, quat, label, steps=60, tol=0.02):
    target = Pose(tuple(float(v) for v in pos), tuple(float(v) for v in quat), base_frame)
    res = move_to_pose(target, tolerance=tol, max_steps=steps)
    err = ""
    try:
        if not res.ok:
            err = str(res.error)
    except Exception:
        pass
    if (not res.ok) and ("exceeds max_steps" in err or "max_steps" in err) and int(res.steps_executed) == 0:
        res = move_to_pose(target, tolerance=tol, max_steps=steps * 3)
        try:
            err = "" if res.ok else str(res.error)
        except Exception:
            pass
    here, g = eef_now()
    d = math.sqrt(sum((here[i] - pos[i]) ** 2 for i in range(3)))
    info = {"ok": bool(res.ok), "steps": int(res.steps_executed), "pos_err": round(d, 4), "grip": round(g, 3)}
    if err:
        info["error"] = clip(err, 200)
    say("MOVE " + label + " " + str([round(float(v), 4) for v in pos]) + " " + str(info))
    report.setdefault("moves", []).append([label, info])
    return d


def path_to(start, goal, z, quat, label, max_seg=0.12):
    """Horizontal move at height z split into short segments."""
    dist = dist2(start, goal)
    nseg = max(1, int(math.ceil(dist / max_seg)))
    for k in range(1, nseg + 1):
        a = k / float(nseg)
        move((start[0] + (goal[0] - start[0]) * a, start[1] + (goal[1] - start[1]) * a, z), quat,
             label + "_" + str(k), 60, 0.03)


try:
    if grasp_xy is None or place_xy is None:
        raise ValueError("no grasp or place location")
    here, g = eef_now()
    if g < 0.95:
        open_gripper()
    # approach above the cube
    move((here[0], here[1], max(transit_z, min(here[2], transit_z + 0.1))), grasp_quat, "start", 80, 0.03)
    here, g = eef_now()
    path_to(here, grasp_xy, transit_z, grasp_quat, "to_cube")
    move((grasp_xy[0], grasp_xy[1], grasp_z + 0.05), grasp_quat, "pregrasp", 60, 0.02)
    move((grasp_xy[0], grasp_xy[1], grasp_z), grasp_quat, "grasp", 50, 0.01)
    close_gripper()
    move((grasp_xy[0], grasp_xy[1], transit_z), grasp_quat, "lift", 60, 0.03)
    here, g = eef_now()
    report["grip_after_lift"] = round(g, 3)
    if g < CLOSED_MAX:
        # missed: re-detect the cube and retry once from its observed top face
        report["regrasp"] = True
        open_gripper()
        redo = []
        for c in detect(["cube", "small cube"], 0.4):
            col = box_color(c["box"])
            if col is None:
                continue
            hue, sat = hue_sat(col)
            if sat < 0.35:
                continue
            if color_word is not None and hue_gap(hue, COLOR_HUES[color_word]) > 30:
                continue
            if add_geometry(c):
                redo.append(c)
        if redo:
            c = redo[0]
            grasp_xy = (c["tx"], c["ty"])
            path_to(here, grasp_xy, transit_z, grasp_quat, "re_to_cube")
            move((grasp_xy[0], grasp_xy[1], grasp_z + 0.05), grasp_quat, "re_pregrasp", 60, 0.02)
            move((grasp_xy[0], grasp_xy[1], grasp_z), grasp_quat, "re_grasp", 50, 0.01)
            close_gripper()
            move((grasp_xy[0], grasp_xy[1], transit_z), grasp_quat, "re_lift", 60, 0.03)
    here, g = eef_now()
    path_to(here, place_xy, transit_z, grasp_quat, "to_target")
    move((place_xy[0], place_xy[1], place_z + 0.05), grasp_quat, "preplace", 60, 0.02)
    move((place_xy[0], place_xy[1], place_z + 0.004), grasp_quat, "place", 50, 0.01)
    open_gripper()
    move((place_xy[0], place_xy[1], transit_z), grasp_quat, "retreat", 60, 0.03)
    report["placed"] = True
except Exception as exc:
    note_error("motion", exc)

result = report

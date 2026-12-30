import math

# place_block_mat: each block (left to right) goes blue mat -> green mat -> back to its own blue mat.
# All object positions come from runtime perception (head camera RGB-D + SAM3 masks).
# Constants below are generic relative offsets (EE height above an observed block top face) and the
# top-down gripper orientation convention for this station's arms.

DOWN = (0.5, -0.5, 0.5, 0.5)       # top-down gripper orientation (wxyz) for both arms
HOVER_ABOVE_TOP = 0.217            # transit / pre-grasp EE height above block top face
GRASP_ABOVE_TOP = 0.119            # EE height above block top face when closing
RELEASE_ABOVE_TOP = 0.130          # EE height above the target top-face level when opening
CLEAR_ABOVE_RELEASE = 0.06         # retreat after releasing on the green mat before re-grasping
STEP_LIMIT = 1500

LOG = []
STEPS = [0]


def note(text):
    text = str(text)
    print(text)
    if len(LOG) < 400:
        LOG.append(text)


def account(res, label):
    n = 0
    try:
        n = int(res.steps_executed)
    except Exception:
        n = 0
    STEPS[0] = STEPS[0] + n
    ok = None
    try:
        ok = bool(res.ok)
    except Exception:
        ok = None
    err = ""
    try:
        if res.error is not None:
            err = str(res.error)
    except Exception:
        err = ""
    status = ""
    try:
        status = str(res.status)
    except Exception:
        status = ""
    note("[%s] ok=%s status=%s steps=%d total=%d %s" % (label, ok, status, n, STEPS[0], err[:300]))
    return ok, n, err


def quantile(values, fraction):
    ordered = sorted(values)
    if len(ordered) == 0:
        return 0.0
    idx = int((len(ordered) - 1) * fraction)
    return ordered[idx]


def fmt(xyz):
    return "(%.3f,%.3f,%.3f)" % (xyz[0], xyz[1], xyz[2])


# ---------------------------------------------------------------- robot state helpers
STATE0 = get_robot_state()
FRAME = "world"
try:
    FRAME = str(STATE0.base_frame)
except Exception:
    FRAME = "world"


def ee_pos(arm):
    st = get_robot_state()
    p = st.end_effector_poses[arm].position
    return (float(p[0]), float(p[1]), float(p[2]))


def dist3(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def dist2(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


HOME = {}
HOME_JOINTS = {}
for arm_name in ("primary", "secondary"):
    try:
        HOME[arm_name] = ee_pos(arm_name)
    except Exception:
        HOME[arm_name] = None
    try:
        HOME_JOINTS[arm_name] = [float(v) for v in STATE0.joint_positions[arm_name]]
    except Exception:
        HOME_JOINTS[arm_name] = None


# ---------------------------------------------------------------- motion helpers
def move(arm, xyz, label, tol=0.01, max_steps=250):
    target = (float(xyz[0]), float(xyz[1]), float(xyz[2]))
    pose = Pose(target, DOWN, FRAME)
    steps_cap = max_steps
    for attempt in range(2):
        res = None
        try:
            res = move_to_pose(pose, tolerance=tol, max_steps=steps_cap, arm=arm)
        except Exception as exc:
            note("[%s] move_to_pose raised %s" % (label, str(exc)[:300]))
            res = None
        n = 0
        err = ""
        if res is not None:
            ok, n, err = account(res, label + ":try%d" % attempt)
            if ok:
                return True
            if n == 0 and "max_steps" in err:
                steps_cap = steps_cap * 2 + 100
                continue
        cur = None
        try:
            cur = ee_pos(arm)
        except Exception:
            cur = None
        if cur is not None:
            note("[%s] target=%s reached=%s err=%.4f" % (label, fmt(target), fmt(cur), dist3(cur, target)))
            if dist3(cur, target) < max(0.015, 1.5 * tol):
                return True
        # fallback: explicit IK then joint servo
        try:
            ik = solve_ik(pose, arm=arm)
            if ik.ok:
                r2 = move_to_joints(list(ik.joint_positions), tolerance=0.01, max_steps=steps_cap, arm=arm)
                account(r2, label + ":ik_servo%d" % attempt)
                cur = ee_pos(arm)
                note("[%s] after servo reached=%s err=%.4f" % (label, fmt(cur), dist3(cur, target)))
                if dist3(cur, target) < max(0.015, 1.5 * tol):
                    return True
            else:
                note("[%s] solve_ik failed: %s" % (label, str(ik.error)[:300]))
        except Exception as exc:
            note("[%s] ik fallback raised %s" % (label, str(exc)[:300]))
    return False


def gripper(arm, closed, label):
    try:
        if closed:
            res = close_gripper(arm=arm)
        else:
            res = open_gripper(arm=arm)
        account(res, label)
    except Exception as exc:
        note("[%s] gripper raised %s" % (label, str(exc)[:300]))


def home(arm, label):
    done = False
    try:
        res = go_home(arm=arm)
        ok, n, err = account(res, label)
        done = bool(ok)
    except Exception as exc:
        note("[%s] go_home raised %s" % (label, str(exc)[:300]))
    if not done and HOME.get(arm) is not None:
        try:
            cur = ee_pos(arm)
            if dist3(cur, HOME[arm]) < 0.03:
                return True
        except Exception:
            pass
        if HOME_JOINTS.get(arm) is not None:
            try:
                res = move_to_joints(HOME_JOINTS[arm], tolerance=0.02, max_steps=200, arm=arm)
                ok, n, err = account(res, label + ":servo")
                done = bool(ok)
            except Exception as exc:
                note("[%s] home servo raised %s" % (label, str(exc)[:300]))
    return done


# ---------------------------------------------------------------- perception helpers
def cloud_of(cand, cam):
    pc = None
    try:
        pc = mask_to_point_cloud(cand, cam, target_frame=FRAME)
    except Exception as exc:
        try:
            pc = mask_to_point_cloud(cand.mask, cam, target_frame=FRAME)
        except Exception as exc2:
            note("mask_to_point_cloud failed: %s / %s" % (str(exc)[:150], str(exc2)[:150]))
            return [], None
    pts = []
    try:
        for p in pc.points:
            x = float(p[0])
            y = float(p[1])
            z = float(p[2])
            if x == x and y == y and z == z:
                pts.append((x, y, z))
    except Exception:
        pts = []
    cols = None
    raw = None
    try:
        raw = pc.colors
    except Exception:
        raw = None
    if raw is None:
        try:
            raw = pc.rgb
        except Exception:
            raw = None
    try:
        if raw is not None:
            cols = []
            for c in raw:
                cols.append((float(c[0]), float(c[1]), float(c[2])))
            if len(cols) == 0:
                cols = None
    except Exception:
        cols = None
    return pts, cols


def mean_color(cols):
    if cols is None or len(cols) == 0:
        return None
    r = sum(c[0] for c in cols) / len(cols)
    g = sum(c[1] for c in cols) / len(cols)
    b = sum(c[2] for c in cols) / len(cols)
    return (r, g, b)


def candidates(cam, prompt):
    try:
        seg = segment_text(cam, prompt)
    except Exception as exc:
        note("segment_text(%s,%s) raised %s" % (cam, prompt, str(exc)[:200]))
        return []
    try:
        if not seg.ok:
            note("segment_text(%s,%s) not ok: %s" % (cam, prompt, str(seg.error)[:200]))
            return []
    except Exception:
        pass
    cands = None
    try:
        cands = list(seg.segmentations)
    except Exception:
        cands = None
    if cands is None:
        try:
            cands = list(seg.masks)
        except Exception as exc:
            note("segment_text(%s,%s) unreadable: %s" % (cam, prompt, str(exc)[:200]))
            return []
    scores = None
    try:
        scores = list(seg.scores)
    except Exception:
        scores = None
    out = []
    for i, cand in enumerate(cands[:12]):
        score = None
        try:
            score = float(cand.score)
        except Exception:
            score = None
            if scores is not None and i < len(scores):
                try:
                    score = float(scores[i])
                except Exception:
                    score = None
        out.append((cand, score))
    note("segment_text(%s,%s): %d candidates, scores=%s" % (
        cam, prompt, len(out), str([None if s is None else round(s, 3) for c, s in out])))
    return out


def detect_green():
    found = detect_green_pass(True)
    if found is None:
        note("green mat: no colour-consistent candidate, retrying without colour check")
        found = detect_green_pass(False)
    return found


def detect_green_pass(use_colour):
    best = None
    for cam in ("head", "front"):
        for prompt in ("green mat", "green square mat", "green square", "green pad"):
            for cand, score in candidates(cam, prompt):
                if score is not None and score < 0.15:
                    continue
                pts, cols = cloud_of(cand, cam)
                if len(pts) < 30:
                    continue
                col = mean_color(cols)
                if use_colour and col is not None and not (col[1] > col[0] * 1.15 and col[1] > col[2] * 1.02):
                    note("  green cand rejected by colour %s" % str(col))
                    continue
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                zs = [p[2] for p in pts]
                x0 = quantile(xs, 0.05)
                x1 = quantile(xs, 0.95)
                y0 = quantile(ys, 0.05)
                y1 = quantile(ys, 0.95)
                flat = quantile(zs, 0.95) - quantile(zs, 0.05)
                ext = max(x1 - x0, y1 - y0)
                note("  green cand %s score=%s n=%d ext=%.3f flat=%.3f col=%s" % (
                    prompt, score, len(pts), ext, flat, str(col)))
                if flat > 0.025 or ext < 0.03 or ext > 0.25:
                    continue
                center = ((x0 + x1) / 2.0, (y0 + y1) / 2.0, quantile(zs, 0.5))
                rank = score if score is not None else 0.0
                if best is None or rank > best[0]:
                    best = (rank, center, len(pts))
            if best is not None:
                return best[1]
    return None


def cluster_xy(points, cell=0.01):
    grid = {}
    for p in points:
        key = (int(math.floor(p[0] / cell)), int(math.floor(p[1] / cell)))
        if key in grid:
            grid[key].append(p)
        else:
            grid[key] = [p]
    seen = set()
    clusters = []
    for key in grid:
        if key in seen:
            continue
        stack = [key]
        seen.add(key)
        members = []
        while len(stack) > 0:
            k = stack.pop()
            members.extend(grid[k])
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    nb = (k[0] + dx, k[1] + dy)
                    if nb in grid and nb not in seen:
                        seen.add(nb)
                        stack.append(nb)
        clusters.append(members)
    return clusters


def detect_blocks(ref_z, cams=("head", "front"), prompts=("red block", "red cube", "red square block")):
    """Return list of (x, y, top_z, n_points) for red blocks resting above the mat plane."""
    found = detect_blocks_pass(ref_z, cams, prompts, True)
    if len(found) == 0:
        found = detect_blocks_pass(ref_z, cams, prompts, False)
    return found


def detect_blocks_pass(ref_z, cams, prompts, use_colour):
    for cam in cams:
        pooled = []
        for prompt in prompts:
            for cand, score in candidates(cam, prompt):
                if score is not None and score < 0.1:
                    continue
                pts, cols = cloud_of(cand, cam)
                if len(pts) < 8:
                    continue
                col = mean_color(cols)
                if use_colour and col is not None and not (col[0] > col[1] * 1.3 and col[0] > col[2] * 1.3):
                    continue
                for p in pts:
                    if p[2] > ref_z + 0.006 and p[2] < ref_z + 0.12:
                        pooled.append(p)
        found = []
        for members in cluster_xy(pooled):
            if len(members) < 20:
                continue
            zs = [p[2] for p in members]
            top = quantile(zs, 0.9)
            topface = [p for p in members if p[2] > top - 0.008]
            if len(topface) < 8:
                topface = members
            xs = [p[0] for p in topface]
            ys = [p[1] for p in topface]
            x0 = quantile(xs, 0.05)
            x1 = quantile(xs, 0.95)
            y0 = quantile(ys, 0.05)
            y1 = quantile(ys, 0.95)
            ext = max(x1 - x0, y1 - y0)
            height = top - ref_z
            if ext > 0.09 or height < 0.012:
                note("  block cluster rejected n=%d ext=%.3f height=%.3f" % (len(members), ext, height))
                continue
            found.append(((x0 + x1) / 2.0, (y0 + y1) / 2.0, top, len(members)))
        if len(found) > 0:
            note("detect_blocks(%s): %s" % (cam, str([(round(b[0], 3), round(b[1], 3), round(b[2], 3), b[3]) for b in found])))
            return found
    return []


def block_still_at(xy, top, ref_z):
    """True if perception still sees a block resting at xy (grasp failed)."""
    blocks = detect_blocks_pass(ref_z, ("head",), ("red block",), True)
    for b in blocks:
        if dist2(b, xy) < 0.03 and b[2] < top + 0.02:
            return b
    return None


# ---------------------------------------------------------------- task logic
def pick(arm, xy, top, ref_z, label, verify=True):
    hover = top + HOVER_ABOVE_TOP
    gripper(arm, False, label + ":open")
    already = False
    try:
        cur = ee_pos(arm)
        already = dist2(cur, xy) < 0.01 and cur[2] > top + GRASP_ABOVE_TOP + 0.03
    except Exception:
        already = False
    if not already:
        move(arm, (xy[0], xy[1], hover), label + ":above", tol=0.015)
    move(arm, (xy[0], xy[1], top + GRASP_ABOVE_TOP), label + ":descend", tol=0.008)
    gripper(arm, True, label + ":close")
    move(arm, (xy[0], xy[1], hover), label + ":lift", tol=0.015)
    if not verify:
        return True
    left = block_still_at(xy, top, ref_z)
    if left is None:
        return True
    note("[%s] block still at pick location -> retry once at %s" % (label, fmt(left)))
    gripper(arm, False, label + ":reopen")
    nxy = (left[0], left[1])
    move(arm, (nxy[0], nxy[1], left[2] + HOVER_ABOVE_TOP), label + ":re_above", tol=0.015)
    move(arm, (nxy[0], nxy[1], left[2] + GRASP_ABOVE_TOP), label + ":re_descend", tol=0.008)
    gripper(arm, True, label + ":re_close")
    move(arm, (nxy[0], nxy[1], left[2] + HOVER_ABOVE_TOP), label + ":re_lift", tol=0.015)
    return False


def place(arm, xy, top_level, hover, label):
    move(arm, (xy[0], xy[1], hover), label + ":above", tol=0.015)
    move(arm, (xy[0], xy[1], top_level + RELEASE_ABOVE_TOP), label + ":descend", tol=0.008)
    gripper(arm, False, label + ":release")


def block_x(b):
    return b[0]


def arm_for(x):
    # the arm whose home end-effector is nearer in world x handles the block
    px = HOME["primary"][0] if HOME.get("primary") is not None else -1.0
    sx = HOME["secondary"][0] if HOME.get("secondary") is not None else 1.0
    return "primary" if abs(x - px) <= abs(x - sx) else "secondary"


report = {}
try:
    ctx = get_task_context()
    report["task"] = str(ctx.language)
    note("task: " + report["task"])
except Exception as exc:
    note("task context failed: " + str(exc)[:200])
try:
    meta = cam_rmbench.get_controller_metadata()
    note("controller metadata: " + str(meta)[:1500])
except Exception as exc:
    note("controller metadata unavailable: " + str(exc)[:200])
note("frame=%s home primary=%s secondary=%s" % (FRAME, str(HOME.get("primary")), str(HOME.get("secondary"))))

try:
    green = detect_green()
    if green is None:
        raise ValueError("green mat not found")
    note("green mat centre=%s" % fmt(green))
    ref_z = green[2]
    blocks = detect_blocks(ref_z)
    if len(blocks) == 0:
        raise ValueError("no red blocks found")
    # never treat something already sitting on the green mat as a source block
    sources = [b for b in blocks if dist2(b, green) > 0.06]
    sources = sorted(sources, key=block_x)     # left to right in world x
    report["blocks"] = [fmt(b) for b in sources]
    report["green"] = fmt(green)

    current = None
    done = 0
    compact = False
    first_cost = None
    for index, b in enumerate(sources):
        start_steps = STEPS[0]
        if first_cost is not None:
            remaining = len(sources) - index
            if STEPS[0] + remaining * first_cost > STEP_LIMIT - 40:
                if not compact:
                    note("step budget tight (used %d, per-block %d, %d left) -> compact mode" % (STEPS[0], first_cost, remaining))
                compact = True
        arm = arm_for(b[0])
        if current is not None and arm != current:
            home(current, "b%d:home_%s" % (index, current))
        current = arm
        tag = "b%d" % index
        bxy = (b[0], b[1])
        btop = b[2]
        # top-face level of the block once it rests on the green mat (mats are coplanar)
        green_top = btop
        hover = max(btop, green_top) + HOVER_ABOVE_TOP
        note("%s arm=%s src=%s top=%.3f" % (tag, arm, fmt(b), btop))

        # 1) blue mat -> green mat
        pick(arm, bxy, btop, ref_z, tag + ":pick_src")
        place(arm, (green[0], green[1]), green_top, hover, tag + ":place_green")
        if not compact:
            move(arm, (green[0], green[1], green_top + RELEASE_ABOVE_TOP + CLEAR_ABOVE_RELEASE), tag + ":clear_green", tol=0.015)

        # 2) green mat -> original blue mat
        pick(arm, (green[0], green[1]), green_top, ref_z, tag + ":pick_green", verify=not compact)
        place(arm, bxy, btop, hover, tag + ":return")
        move(arm, (bxy[0], bxy[1], hover), tag + ":retreat", tol=0.02)
        done = done + 1
        if first_cost is None:
            first_cost = STEPS[0] - start_steps
        note("%s finished, total steps=%d" % (tag, STEPS[0]))
    if current is not None and STEPS[0] < STEP_LIMIT - 80:
        home(current, "final_home_" + current)
    report["blocks_done"] = done
except Exception as exc:
    note("program error: " + str(exc)[:400])
    report["error"] = str(exc)[:400]

report["steps"] = STEPS[0]
report["log_tail"] = LOG[-60:]
result = report

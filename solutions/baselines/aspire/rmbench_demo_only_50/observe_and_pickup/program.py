# observe_and_pickup v04 (v03 + shadow-proof grasp-failure check before retry): remember the shelf object at reset, match it on the table
# by colour / size / prompt-response, then top-down grasp and lift with the nearer arm.
import math

CAM = "head"
PROMPTS = ["object", "computer mouse", "toy car", "stapler", "bell", "box"]
MIN_SCORE = 0.1
# matching weights: chroma, brightness, extents, height, prompt-score vector
W_CHROMA = 1.0
W_BRIGHT = 0.05
W_EXT = 0.5
W_HEIGHT = 1.0
W_SCORE = 7.0
# generic gripper-geometry offsets (end-effector frame sits above the fingertips)
EE_ABOVE_TOP = 0.128
EE_ABOVE_SUPPORT = 0.148
PRE_HEIGHT = 0.10
LIFT_HEIGHT = 0.11
FAR_SIDE_BIAS = 0.004

report = {"version": "v04_retry_guard"}
steps_used = [0]


def note(key, value):
    report[key] = value
    print("[v04]", key, value)


def quant(sorted_vals, frac):
    if not sorted_vals:
        return 0.0
    idx = int((len(sorted_vals) - 1) * frac)
    return sorted_vals[idx]


def median(vals):
    s = sorted(vals)
    return quant(s, 0.5)


def res_steps(res):
    try:
        n = int(res.steps_executed)
        steps_used[0] += n
        return n
    except Exception:
        return -1


def res_ok(res):
    try:
        return bool(res.ok)
    except Exception:
        return False


def res_desc(res):
    out = {"ok": res_ok(res), "steps": res_steps(res)}
    try:
        out["status"] = str(res.status)
    except Exception:
        pass
    try:
        if res.error is not None:
            out["error"] = str(res.error)[:300]
    except Exception:
        pass
    return out


def seg_list(seg):
    try:
        if not seg.ok:
            return []
    except Exception:
        pass
    try:
        return list(seg.segmentations)
    except Exception:
        pass
    try:
        return list(seg.masks)
    except Exception:
        return []


def cand_score(cand):
    try:
        return float(cand.score)
    except Exception:
        return 0.0


def cand_box(cand):
    try:
        b = cand.box_xyxy
        return [float(b[0]), float(b[1]), float(b[2]), float(b[3])]
    except Exception:
        return None


def key_neg_score(c):
    return -cand_score(c)


def key_n(f):
    return f["n"]


def key_best_score(f):
    return max(f["scores"].values())


def key_first(t):
    return t[0]


def key_neg_second(kv):
    return -kv[1]


def box_iou(a, b):
    if a is None or b is None:
        return 0.0
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    if ua <= 0:
        return 0.0
    return inter / ua


def get_image(cam):
    obs = get_observation()
    cams = None
    try:
        cams = obs.cameras
    except Exception:
        cams = None
    frame = None
    if cams is not None:
        try:
            frame = cams[cam]
        except Exception:
            frame = None
    if frame is None:
        return None
    for attempt in range(3):
        try:
            if attempt == 0:
                return frame.rgb
            if attempt == 1:
                return frame["rgb"]
            return frame.image
        except Exception:
            pass
    return None


image_cache = {}


def mask_mean_color(cand, cam):
    # fallback colour: mean RGB of the mask pixels inside its box
    if cam not in image_cache:
        image_cache[cam] = get_image(cam)
    img = image_cache[cam]
    if img is None:
        return None
    try:
        mask = cand.mask
    except Exception:
        return None
    box = cand_box(cand)
    if box is None:
        return None
    x0 = max(0, int(box[0])); y0 = max(0, int(box[1]))
    x1 = int(box[2]) + 1; y1 = int(box[3]) + 1
    sr = 0.0; sg = 0.0; sb = 0.0; n = 0
    try:
        for v in range(y0, y1):
            mrow = mask[v]
            irow = img[v]
            for u in range(x0, min(x1, len(mrow))):
                if mrow[u]:
                    px = irow[u]
                    sr += float(px[0]); sg += float(px[1]); sb += float(px[2]); n += 1
    except Exception:
        pass
    if n == 0:
        return None
    return [sr / n, sg / n, sb / n]


def cloud_of(cand, cam, frame):
    pc = None
    try:
        pc = mask_to_point_cloud(cand, cam, target_frame=frame)
    except Exception as exc:
        try:
            pc = mask_to_point_cloud(cand.mask, cam, target_frame=frame)
        except Exception as exc2:
            print("[v04] mask_to_point_cloud failed", str(exc)[:200], str(exc2)[:200])
            return None, None
    pts = None
    try:
        pts = pc.points
    except Exception:
        return None, None
    cols = None
    try:
        cols = pc.colors
    except Exception:
        cols = None
    if cols is None:
        try:
            cols = pc.rgb
        except Exception:
            cols = None
    try:
        if cols is not None and len(cols) != len(pts):
            cols = None
    except Exception:
        cols = None
    return pts, cols


def features(cand, prompt, cam, frame, ee_list):
    pts, cols = cloud_of(cand, cam, frame)
    if pts is None:
        return None
    P = []
    C = []
    have_cols = cols is not None
    for i in range(len(pts)):
        p = pts[i]
        P.append((float(p[0]), float(p[1]), float(p[2])))
        if have_cols:
            c = cols[i]
            C.append((float(c[0]), float(c[1]), float(c[2])))
    if len(P) < 15:
        return None
    zs = sorted(p[2] for p in P)
    zlo = quant(zs, 0.05)
    keep = [i for i in range(len(P)) if P[i][2] < zlo + 0.10]
    P = [P[i] for i in keep]
    if have_cols:
        C = [C[i] for i in keep]
    if len(P) < 15:
        return None
    med = (median([p[0] for p in P]), median([p[1] for p in P]), median([p[2] for p in P]))
    for ee in ee_list:
        d = math.sqrt((med[0] - ee[0]) ** 2 + (med[1] - ee[1]) ** 2 + (med[2] - ee[2]) ** 2)
        if d < 0.15:
            return None
    n = len(P)
    cx = sum(p[0] for p in P) / n
    cy = sum(p[1] for p in P) / n
    sxx = sum((p[0] - cx) ** 2 for p in P) / n
    syy = sum((p[1] - cy) ** 2 for p in P) / n
    sxy = sum((p[0] - cx) * (p[1] - cy) for p in P) / n
    theta = 0.5 * math.atan2(2.0 * sxy, sxx - syy)
    ux = math.cos(theta); uy = math.sin(theta)
    vx = -uy; vy = ux
    A = sorted((p[0] - cx) * ux + (p[1] - cy) * uy for p in P)
    B = sorted((p[0] - cx) * vx + (p[1] - cy) * vy for p in P)
    a_lo = quant(A, 0.05); a_hi = quant(A, 0.95)
    b_lo = quant(B, 0.05); b_hi = quant(B, 0.95)
    ext_major = a_hi - a_lo
    ext_minor = b_hi - b_lo
    if ext_minor > ext_major:
        ext_major, ext_minor = ext_minor, ext_major
        theta = theta + math.pi / 2.0
    am = 0.5 * (a_hi + a_lo); bm = 0.5 * (b_hi + b_lo)
    mid = (cx + ux * am + vx * bm, cy + uy * am + vy * bm)
    zk = sorted(p[2] for p in P)
    top = quant(zk, 0.95)
    col = None
    if have_cols and C:
        col = [sum(c[0] for c in C) / len(C), sum(c[1] for c in C) / len(C), sum(c[2] for c in C) / len(C)]
        if max(col) <= 1.0:
            col = [c * 255.0 for c in col]
    if col is None:
        col = mask_mean_color(cand, cam)
    return {
        "scores": {prompt: cand_score(cand)},
        "box": cand_box(cand),
        "n": n,
        "med": med,
        "mid": mid,
        "zlo": zlo,
        "top": top,
        "ext": (ext_minor, ext_major),
        "theta": theta,
        "col": col,
        "cand": cand,
        "prompt": prompt,
    }


def ee_positions():
    out = []
    try:
        st = get_robot_state()
        poses = st.end_effector_poses
        for arm in ("primary", "secondary"):
            try:
                p = poses[arm].position
                out.append((float(p[0]), float(p[1]), float(p[2])))
            except Exception:
                pass
    except Exception as exc:
        print("[v04] ee_positions failed", str(exc)[:200])
    return out


def collect(cam, frame, prompts):
    ees = ee_positions()
    uniq = []
    for prompt in prompts:
        try:
            seg = segment_text(cam, prompt)
        except Exception as exc:
            print("[v04] segment_text failed", prompt, str(exc)[:200])
            continue
        cands = seg_list(seg)
        cands = sorted(cands, key=key_neg_score)
        for cand in cands:
            sc = cand_score(cand)
            if sc < MIN_SCORE:
                continue
            box = cand_box(cand)
            hit = None
            if box is not None:
                for u in uniq:
                    if box_iou(u["box"], box) > 0.6:
                        hit = u
                        break
            if hit is not None:
                prev = hit["scores"].get(prompt, 0.0)
                if sc > prev:
                    hit["scores"][prompt] = sc
                continue
            f = features(cand, prompt, cam, frame, ees)
            if f is None:
                # keep a stub so the same box from another prompt is not re-projected
                uniq.append({"box": box, "scores": {prompt: sc}, "stub": True})
                continue
            if box is None:
                # no box available: merge by 3D proximity instead
                for u in uniq:
                    if u["stub"]:
                        continue
                    dd = math.sqrt((u["mid"][0] - f["mid"][0]) ** 2 + (u["mid"][1] - f["mid"][1]) ** 2)
                    if dd < 0.015 and abs(u["top"] - f["top"]) < 0.015:
                        hit = u
                        break
                if hit is not None:
                    prev = hit["scores"].get(prompt, 0.0)
                    if sc > prev:
                        hit["scores"][prompt] = sc
                    continue
            f["stub"] = False
            uniq.append(f)
    return [u for u in uniq if not u["stub"]]


def chroma(col):
    s = col[0] + col[1] + col[2] + 1e-6
    return (col[0] / s, col[1] / s, col[2] / s), s / 3.0


def match_distance(a, b):
    d = 0.0
    if a["col"] is not None and b["col"] is not None:
        ca, ba = chroma(a["col"])
        cb, bb = chroma(b["col"])
        dc = math.sqrt(sum((ca[i] - cb[i]) ** 2 for i in range(3))) * 100.0
        db = abs(math.log((ba + 5.0) / (bb + 5.0))) * 100.0
        d += W_CHROMA * dc + W_BRIGHT * db
    de = math.sqrt((a["ext"][0] - b["ext"][0]) ** 2 + (a["ext"][1] - b["ext"][1]) ** 2) * 100.0
    ha = a["top"] - a["zlo"]
    hb = b["top"] - b["zlo"]
    dh = abs(ha - hb) * 100.0
    ds = 0.0
    for p in PROMPTS:
        ds += (a["scores"].get(p, 0.0) - b["scores"].get(p, 0.0)) ** 2
    ds = math.sqrt(ds)
    return d + W_EXT * de + W_HEIGHT * dh + W_SCORE * ds


def summarize(f):
    return {
        "mid": [round(f["mid"][0], 3), round(f["mid"][1], 3)],
        "z": [round(f["zlo"], 3), round(f["top"], 3)],
        "ext": [round(f["ext"][0], 3), round(f["ext"][1], 3)],
        "col": None if f["col"] is None else [round(c) for c in f["col"]],
        "scores": {k: round(v, 2) for k, v in f["scores"].items()},
        "n": f["n"],
    }


def quat_from_matrix(R):
    tr = R[0][0] + R[1][1] + R[2][2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2][1] - R[1][2]) / s
        y = (R[0][2] - R[2][0]) / s
        z = (R[1][0] - R[0][1]) / s
    elif R[0][0] > R[1][1] and R[0][0] > R[2][2]:
        s = math.sqrt(1.0 + R[0][0] - R[1][1] - R[2][2]) * 2.0
        w = (R[2][1] - R[1][2]) / s
        x = 0.25 * s
        y = (R[0][1] + R[1][0]) / s
        z = (R[0][2] + R[2][0]) / s
    elif R[1][1] > R[2][2]:
        s = math.sqrt(1.0 + R[1][1] - R[0][0] - R[2][2]) * 2.0
        w = (R[0][2] - R[2][0]) / s
        x = (R[0][1] + R[1][0]) / s
        y = 0.25 * s
        z = (R[1][2] + R[2][1]) / s
    else:
        s = math.sqrt(1.0 + R[2][2] - R[0][0] - R[1][1]) * 2.0
        w = (R[1][0] - R[0][1]) / s
        x = (R[0][2] + R[2][0]) / s
        y = (R[1][2] + R[2][1]) / s
        z = 0.25 * s
    nrm = math.sqrt(w * w + x * x + y * y + z * z)
    if w < 0:
        nrm = -nrm
    return [w / nrm, x / nrm, y / nrm, z / nrm]


def topdown_quat(yaw_deg):
    # EE x-axis points down (approach), EE z-axis lies along the object's long axis,
    # so the jaws (EE y-axis) close across the short side.
    a = math.radians(yaw_deg)
    X = (0.0, 0.0, -1.0)
    Z = (math.cos(a), math.sin(a), 0.0)
    Y = (-math.sin(a), math.cos(a), 0.0)
    R = [[X[0], Y[0], Z[0]], [X[1], Y[1], Z[1]], [X[2], Y[2], Z[2]]]
    return quat_from_matrix(R)


def wrap_yaw(arm, yaw):
    yaw = yaw % 180.0
    if arm == "primary":
        if yaw > 140.0:
            yaw -= 180.0
    else:
        if yaw < 40.0:
            yaw += 180.0
    return yaw


def ik_ok(pose, arm):
    try:
        r = solve_ik(pose, arm=arm)
        return bool(r.ok)
    except Exception as exc:
        print("[v04] solve_ik exception", str(exc)[:200])
        return False


def plan_grasp(T, frame, first_arm):
    gx = T["mid"][0]
    gy = T["mid"][1] + FAR_SIDE_BIAS
    gz = max(T["top"] + EE_ABOVE_TOP, T["zlo"] + EE_ABOVE_SUPPORT)
    ratio = T["ext"][1] / max(T["ext"][0], 1e-3)
    if ratio < 1.3:
        base_yaw = 0.0
    else:
        base_yaw = math.degrees(T["theta"])
    other = "secondary" if first_arm == "primary" else "primary"
    options = []
    for arm in (first_arm, other):
        y0 = wrap_yaw(arm, base_yaw)
        for dy in (0.0, 180.0, 25.0, -25.0, 50.0, -50.0, 90.0):
            options.append((arm, y0 + dy))
    for arm, yaw in options:
        q = topdown_quat(yaw)
        grasp = Pose((gx, gy, gz), q, frame)
        pre = Pose((gx, gy, gz + PRE_HEIGHT), q, frame)
        if ik_ok(grasp, arm) and ik_ok(pre, arm):
            return {"arm": arm, "yaw": yaw, "q": q, "xyz": (gx, gy, gz), "grasp": grasp, "pre": pre}
        print("[v04] IK rejected", arm, round(yaw, 1))
    # nothing verified: return the first option and let motion report the failure
    q = topdown_quat(wrap_yaw(first_arm, base_yaw))
    return {"arm": first_arm, "yaw": base_yaw, "q": q, "xyz": (gx, gy, gz),
            "grasp": Pose((gx, gy, gz), q, frame), "pre": Pose((gx, gy, gz + PRE_HEIGHT), q, frame),
            "unverified": True}


def find_target(frame):
    feats = collect(CAM, frame, PROMPTS)
    note("n_candidates", len(feats))
    if not feats:
        raise ValueError("no candidates segmented")
    table_z = min(f["zlo"] for f in feats)
    note("table_z_est", round(table_z, 3))
    elevated = [f for f in feats if f["med"][2] > table_z + 0.08 and f["ext"][1] < 0.2]
    shelf = None
    if elevated:
        # the shelf stands behind the table: keep only the farthest elevated cluster
        # (guards against robot links that survive the end-effector proximity filter)
        far_y = max(f["med"][1] for f in elevated)
        far = [f for f in elevated if f["med"][1] > far_y - 0.10]
        shelf = max(far, key=key_n)
    if shelf is None:
        # fallback: look at the shelf from the front camera
        try:
            ffe = collect("front", frame, PROMPTS)
            ffe = [f for f in ffe if f["med"][2] > table_z + 0.08 and f["ext"][1] < 0.2]
            if ffe:
                far_y = max(f["med"][1] for f in ffe)
                ffe = [f for f in ffe if f["med"][1] > far_y - 0.10]
                shelf = max(ffe, key=key_n)
                note("shelf_source", "front")
        except Exception as exc:
            print("[v04] front fallback failed", str(exc)[:200])
    table = []
    for f in feats:
        if f["med"][2] >= table_z + 0.08 or f["ext"][1] >= 0.2:
            continue
        if shelf is not None and f["med"][1] > shelf["med"][1] - 0.1:
            continue
        table.append(f)
    if not table:
        raise ValueError("no table candidates")
    if shelf is None:
        note("shelf", "NOT FOUND - guessing highest-score table object")
        best = max(table, key=key_best_score)
        return best, None, table
    note("shelf", summarize(shelf))
    scored = []
    for f in table:
        scored.append((match_distance(shelf, f), f))
    scored = sorted(scored, key=key_first)
    note("table_ranked", [[round(d, 1), summarize(f)] for d, f in scored])
    return scored[0][1], shelf, table


def still_on_table(T, frame, table_z):
    # re-segment around the target's original spot; True if a matching object is still there
    prompt_order = sorted(T["scores"].items(), key=key_neg_second)
    prompts = [kv[0] for kv in prompt_order[:2]]
    feats = collect(CAM, frame, prompts)
    for f in feats:
        d = math.sqrt((f["mid"][0] - T["mid"][0]) ** 2 + (f["mid"][1] - T["mid"][1]) ** 2)
        if d >= 0.04 or f["med"][2] >= table_z + 0.08:
            continue
        # a shadow under the lifted object is flat; a real object stands above the table
        if f["top"] < table_z + 0.010:
            continue
        if max(f["scores"].values()) < 0.3:
            continue
        md = match_distance(T, f)
        print("[v04] still-on-table candidate", round(d, 3), round(md, 1), summarize(f))
        if md < 20.0:
            return True, f
    return False, None


def go(pose, arm, tol, max_steps, tag):
    r = None
    try:
        r = move_to_pose(pose, tolerance=tol, max_steps=max_steps, arm=arm)
    except Exception as exc:
        print("[v04] move_to_pose exception", tag, str(exc)[:300])
    d = res_desc(r) if r is not None else {"ok": False, "steps": -1}
    note(tag, d)
    if d["ok"]:
        return True
    if d["steps"] == 0 or r is None:
        # plan rejected before moving (e.g. longer than max_steps): allow a longer plan
        try:
            r = move_to_pose(pose, tolerance=tol, max_steps=2 * max_steps, arm=arm)
            d = res_desc(r)
            note(tag + "_long", d)
            if d["ok"]:
                return True
        except Exception as exc:
            print("[v04] move_to_pose(long) exception", tag, str(exc)[:300])
    if d["steps"] != 0 and r is not None:
        # moved but did not converge: one short re-issue
        try:
            r = move_to_pose(pose, tolerance=tol * 1.5, max_steps=max(30, max_steps // 2), arm=arm)
            d = res_desc(r)
            note(tag + "_reissue", d)
            if d["ok"]:
                return True
        except Exception as exc:
            print("[v04] move_to_pose(reissue) exception", tag, str(exc)[:300])
    # last resort: IK + joint servo
    try:
        ik = solve_ik(pose, arm=arm)
        if ik.ok:
            r = move_to_joints(ik.joint_positions, tolerance=0.02, max_steps=max_steps, arm=arm)
            d = res_desc(r)
            note(tag + "_joints", d)
            return d["ok"]
    except Exception as exc:
        print("[v04] ik/move_to_joints exception", tag, str(exc)[:300])
    return False


def attempt(T, frame, first_arm, tag):
    plan = plan_grasp(T, frame, first_arm)
    arm = plan["arm"]
    note(tag + "_plan", {"arm": arm, "yaw": round(plan["yaw"], 1),
                         "xyz": [round(v, 3) for v in plan["xyz"]],
                         "unverified": plan.get("unverified", False)})
    try:
        r = open_gripper(arm=arm)
        note(tag + "_open", res_desc(r))
    except Exception as exc:
        print("[v04] open_gripper failed", str(exc)[:200])
    go(plan["pre"], arm, 0.02, 120, tag + "_pre")
    go(plan["grasp"], arm, 0.012, 60, tag + "_grasp")
    try:
        r = close_gripper(arm=arm)
        note(tag + "_close", res_desc(r))
    except Exception as exc:
        print("[v04] close_gripper exception", str(exc)[:300])
    gx, gy, gz = plan["xyz"]
    lift = Pose((gx, gy, gz + LIFT_HEIGHT), plan["q"], frame)
    if not go(lift, arm, 0.02, 60, tag + "_lift"):
        lift2 = Pose((gx, gy, gz + 0.6 * LIFT_HEIGHT), plan["q"], frame)
        go(lift2, arm, 0.03, 40, tag + "_lift_low")
    try:
        st = get_robot_state()
        note(tag + "_grippers", str(st.gripper_positions)[:200])
    except Exception:
        pass
    return plan


try:
    ctx = get_task_context()
    note("language", str(ctx.language))
except Exception as exc:
    print("[v04] task context failed", str(exc)[:200])
try:
    note("controller", str(cam_rmbench.get_controller_metadata())[:1500])
except Exception as exc:
    print("[v04] controller metadata failed", str(exc)[:200])

frame = "world"
try:
    frame = str(get_robot_state().base_frame)
except Exception:
    frame = "world"
note("frame", frame)

target, shelf_obj, table_objs = find_target(frame)
note("target", summarize(target))
table_z = min(f["zlo"] for f in table_objs)
first_arm = "primary" if target["mid"][0] < 0 else "secondary"
plan = attempt(target, frame, first_arm, "a1")

done = False
try:
    remaining, left = still_on_table(target, frame, table_z)
    note("a1_still_on_table", remaining)
    if remaining and steps_used[0] >= 0 and steps_used[0] < 150:
        arm = plan["arm"]
        r = open_gripper(arm=arm)
        note("a2_open", res_desc(r))
        upd = left
        upd["scores"] = target["scores"]
        attempt(upd, frame, arm, "a2")
except Exception as exc:
    print("[v04] verification/retry failed", str(exc)[:300])

note("steps_used_reported", steps_used[0])
result = report

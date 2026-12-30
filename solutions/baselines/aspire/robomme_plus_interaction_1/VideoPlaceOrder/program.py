import math

# VideoPlaceOrder v00: watch the conditioning video, find the order in which the
# cube was placed on the (identical-looking) targets, then pick the cube and place
# it on the target named by the instruction's ordinal.  Heavily instrumented: this
# is the only counted development episode.

report = {}
CAM = "front"


def log(*parts):
    print(" ".join(str(p) for p in parts))


def short(x, n=400):
    try:
        s = str(x)
    except Exception:
        s = "<unrepr>"
    s = s.replace("\n", " ")
    return s[:n]


# ---------------------------------------------------------------- generic access
def as_dict(obj):
    for which in range(4):
        try:
            if which == 0:
                d = obj.to_dict()
            elif which == 1:
                d = obj.model_dump()
            elif which == 2:
                d = obj.as_dict()
            else:
                d = obj.dict()
            d.keys()
            return d
        except Exception:
            pass
    return None


def attr(obj, name):
    try:
        if name == "frames":
            return obj.frames
        if name == "observations":
            return obj.observations
        if name == "images":
            return obj.images
        if name == "rgb":
            return obj.rgb
        if name == "image":
            return obj.image
        if name == "color":
            return obj.color
        if name == "cameras":
            return obj.cameras
        if name == "front":
            return obj.front
        if name == "video":
            return obj.video
        if name == "steps":
            return obj.steps
        if name == "data":
            return obj.data
        if name == "observation":
            return obj.observation
        if name == "obs":
            return obj.obs
        if name == "robot_state":
            return obj.robot_state
        if name == "robot_states":
            return obj.robot_states
        if name == "state":
            return obj.state
        if name == "states":
            return obj.states
        if name == "end_effector_poses":
            return obj.end_effector_poses
        if name == "position":
            return obj.position
        if name == "grippers":
            return obj.grippers
        if name == "gripper_positions":
            return obj.gripper_positions
        if name == "gripper_position":
            return obj.gripper_position
        if name == "gripper":
            return obj.gripper
        if name == "gripper_states":
            return obj.gripper_states
        if name == "gripper_widths":
            return obj.gripper_widths
        if name == "rgb_frames":
            return obj.rgb_frames
        if name == "camera_frames":
            return obj.camera_frames
        if name == "metadata":
            return obj.metadata
    except Exception:
        return None
    return None


def field(obj, name):
    if obj is None:
        return None
    try:
        v = obj[name]
        if v is not None:
            return v
    except Exception:
        pass
    v = attr(obj, name)
    if v is not None:
        return v
    d = as_dict(obj)
    if d is not None:
        try:
            return d[name]
        except Exception:
            pass
    return None


def keys_of(obj):
    try:
        return list(obj.keys())
    except Exception:
        pass
    d = as_dict(obj)
    if d is not None:
        return list(d.keys())
    return None


def is_image(x):
    try:
        h = len(x)
        w = len(x[0])
        c = len(x[0][0])
        return h >= 32 and w >= 32 and (c == 3 or c == 4)
    except Exception:
        return False


IMAGE_FIELDS = ("front", "rgb", "image", "color", "cameras", "images", "observation", "obs", "data")


def extract_rgb(item, depth=0):
    if item is None or depth > 4:
        return None
    if is_image(item):
        return item
    for name in IMAGE_FIELDS:
        v = field(item, name)
        if v is not None:
            got = extract_rgb(v, depth + 1)
            if got is not None:
                return got
    return None


def to_float(v):
    for which in range(4):
        try:
            if which == 0:
                return float(v)
            if which == 1:
                return float(v["primary"])
            if which == 2:
                return float(v[0])
            return float(v["primary"][0])
        except Exception:
            pass
    return None


def read_ee(rs):
    eep = field(rs, "end_effector_poses")
    if eep is None:
        return None
    pose = field(eep, "primary")
    if pose is None:
        pose = eep
    pos = field(pose, "position")
    if pos is None:
        return None
    try:
        return (float(pos[0]), float(pos[1]), float(pos[2]))
    except Exception:
        return None


def read_gripper(rs):
    for name in ("gripper_positions", "grippers", "gripper_position", "gripper_states", "gripper_widths", "gripper"):
        v = field(rs, name)
        if v is not None:
            f = to_float(v)
            if f is not None:
                return f
    return None


def read_quat(rs):
    eep = field(rs, "end_effector_poses")
    pose = field(eep, "primary")
    q = pose.quaternion_wxyz
    return (float(q[0]), float(q[1]), float(q[2]), float(q[3]))


# ---------------------------------------------------------------- math helpers
def quantile(values, fraction):
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return 0.0
    return ordered[int((len(ordered) - 1) * fraction)]


def median(values):
    return quantile(values, 0.5)


def quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def quat_to_mat(q):
    w, x, y, z = q
    return (
        (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
        (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
        (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
    )


def yaw_quat(angle):
    return (math.cos(angle / 2.0), 0.0, 0.0, math.sin(angle / 2.0))


def wrap_quarter(angle):
    # wrap into (-pi/4, pi/4]
    q = math.pi / 2.0
    while angle > q / 2.0:
        angle -= q
    while angle <= -q / 2.0:
        angle += q
    return angle


# ---------------------------------------------------------------- task language
ORDINALS = (
    ("first", 1), ("second", 2), ("third", 3), ("fourth", 4), ("fifth", 5),
    ("sixth", 6), ("seventh", 7), ("eighth", 8), ("ninth", 9), ("tenth", 10),
    ("1st", 1), ("2nd", 2), ("3rd", 3), ("4th", 4), ("5th", 5), ("6th", 6),
    ("once", 1), ("twice", 2), ("thrice", 3),
)


def parse_ordinal(text):
    t = " " + text.lower().replace(",", " ").replace(".", " ").replace("-", " ") + " "
    words = t.split()
    if "penultimate" in words or ("last" in words and ("second" in words or "before" in words)):
        if "second" in words and "last" in words:
            i = words.index("second")
            if i + 2 < len(words) and words[i + 1] == "to" and words[i + 2] == "last":
                return -2
            if i + 1 < len(words) and words[i + 1] == "last":
                return -2
        if "penultimate" in words:
            return -2
    found = []
    for i, w in enumerate(words):
        for name, val in ORDINALS:
            if w == name:
                nxt = words[i + 1] if i + 1 < len(words) else ""
                pref = nxt in ("time", "target", "one", "place", "placed", "placement", "position", "location", "spot")
                found.append((0 if pref else 1, i, val))
        if w in ("last", "final", "latest", "most"):
            nxt = words[i + 1] if i + 1 < len(words) else ""
            if w != "most" or nxt == "recent":
                found.append((0, i, -1))
    if not found:
        digits = []
        for i, w in enumerate(words):
            if w.isdigit():
                digits.append((1, i, int(w)))
        found = digits
    if not found:
        return None
    found.sort()
    return found[0][2]


# ---------------------------------------------------------------- perception
base_frame = get_robot_state().base_frame
task = get_task_context()
language = str(task.language)
log("LANGUAGE:", language)
log("TASK_CONTEXT:", short(task, 800))
report["language"] = language
ordinal = parse_ordinal(language)
log("ORDINAL:", ordinal)
report["ordinal"] = ordinal

try:
    log("TASK_META:", short(cam_robomme.get_task_metadata(), 1500))
except Exception as exc:
    log("TASK_META error", short(exc))
try:
    log("CTRL_META:", short(cam_robomme.get_controller_metadata(), 1500))
except Exception as exc:
    log("CTRL_META error", short(exc))

state0 = get_robot_state()
log("STATE0:", short(state0, 1500))
ee0 = read_ee(state0)
grip0 = read_gripper(state0)
log("EE0:", ee0, "GRIP0:", grip0)
report["ee0"] = ee0
report["grip0"] = grip0

obs0 = get_observation([CAM])
cur_img = extract_rgb(obs0)
cur_h = len(cur_img) if cur_img is not None else 256
cur_w = len(cur_img[0]) if cur_img is not None else 256
log("CUR_IMG size:", cur_h, cur_w)
try:
    cam_obj = field(field(obs0, "cameras"), CAM)
    log("CAM_OBJ:", short(cam_obj, 600))
except Exception as exc:
    log("CAM_OBJ error", short(exc))


def err_of(r):
    try:
        return short(r.error, 300)
    except Exception:
        return "?"


def status_of(r):
    try:
        return short(r.status, 80)
    except Exception:
        return "?"


def box_of(c):
    try:
        b = c.box_xyxy
        return (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
    except Exception:
        return None


def score_of(c):
    try:
        return float(c.score)
    except Exception:
        return 0.0


def iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def cloud_stats(cand):
    try:
        pc = mask_to_point_cloud(cand, CAM, target_frame=base_frame)
        pts = pc.points
        n = len(pts)
    except Exception as exc:
        log("cloud error", short(exc))
        return None
    if n < 15:
        return None
    xs = [float(p[0]) for p in pts]
    ys = [float(p[1]) for p in pts]
    zs = [float(p[2]) for p in pts]
    st = {
        "n": n,
        "cx": 0.5 * (quantile(xs, 0.05) + quantile(xs, 0.95)),
        "cy": 0.5 * (quantile(ys, 0.05) + quantile(ys, 0.95)),
        "mx": median(xs),
        "my": median(ys),
        "zlo": quantile(zs, 0.05),
        "zmed": median(zs),
        "zhi": quantile(zs, 0.95),
        "ex": quantile(xs, 0.95) - quantile(xs, 0.05),
        "ey": quantile(ys, 0.95) - quantile(ys, 0.05),
        "pts": [(float(p[0]), float(p[1]), float(p[2])) for p in pts],
    }
    st["ez"] = st["zhi"] - st["zlo"]
    return st


def gather(prompts, max_each=10):
    out = []
    for p in prompts:
        try:
            s = segment_text(CAM, p)
        except Exception as exc:
            log("segment_text error", p, short(exc))
            continue
        if not s.ok:
            log("SEG", p, "not ok", err_of(s))
            continue
        cands = list(s.segmentations)[:max_each]
        log("SEG", p, "n=", len(cands), [(round(score_of(c), 3), [round(v) for v in (box_of(c) or (0, 0, 0, 0))]) for c in cands])
        for c in cands:
            b = box_of(c)
            if b is None:
                continue
            out.append({"prompt": p, "score": score_of(c), "box": b, "cand": c})
    return out


def neg_score(it):
    return -it["score"]


def dedupe(items):
    items = sorted(items, key=neg_score)
    kept = []
    for it in items:
        dup = False
        for k in kept:
            if iou(it["box"], k["box"]) > 0.5:
                dup = True
                break
        if not dup:
            kept.append(it)
    return kept


img_area = float(cur_h * cur_w)

# --- cube candidates (selection happens after the video is read)
COLOR_PROTOS = (
    ("red", (0.96, 0.02, 0.02)), ("green", (0.02, 0.96, 0.02)), ("blue", (0.02, 0.02, 0.96)),
    ("yellow", (0.49, 0.49, 0.02)), ("purple", (0.49, 0.02, 0.49)), ("orange", (0.70, 0.28, 0.02)),
    ("pink", (0.55, 0.20, 0.25)), ("cyan", (0.02, 0.49, 0.49)),
)

def parse_color(text):
    words = text.lower().replace(",", " ").replace(".", " ").split()
    for i, w in enumerate(words):
        for name, proto in COLOR_PROTOS:
            if w == name:
                return name
    return None


def proto_of(name):
    for n, p in COLOR_PROTOS:
        if n == name:
            return p
    return None


def mean_rgb(img, box, shrink=0.3):
    x1, y1, x2, y2 = box
    w = x2 - x1
    h = y2 - y1
    ca = int(x1 + shrink * w)
    cb = max(ca + 1, int(x2 - shrink * w))
    ra = int(y1 + shrink * h)
    rb = max(ra + 1, int(y2 - shrink * h))
    acc = [0.0, 0.0, 0.0]
    n = 0
    for r in range(max(0, ra), min(rb, len(img))):
        for c in range(max(0, ca), min(cb, len(img[0]))):
            p = img[r][c]
            acc[0] += float(p[0])
            acc[1] += float(p[1])
            acc[2] += float(p[2])
            n += 1
    n = max(n, 1)
    return (acc[0] / n, acc[1] / n, acc[2] / n)


def chroma_dist(rgb, proto):
    tot = rgb[0] + rgb[1] + rgb[2] + 1e-6
    c = (rgb[0] / tot, rgb[1] / tot, rgb[2] / tot)
    return math.sqrt(sum((c[i] - proto[i]) ** 2 for i in range(3)))


cube_color = parse_color(language)
log("CUBE COLOR from language:", cube_color)
report["cube_color"] = cube_color
cube_prompts = ("cube", "small cube", "block")
if cube_color is not None:
    cube_prompts = (cube_color + " cube", cube_color + " block") + cube_prompts


def cube_candidates():
    img = extract_rgb(get_observation([CAM]))
    raw = dedupe(gather(cube_prompts))
    out = []
    for it in raw:
        b = it["box"]
        if (b[2] - b[0]) * (b[3] - b[1]) > 0.05 * img_area:
            continue
        st = cloud_stats(it["cand"])
        if st is None:
            continue
        if st["ex"] > 0.10 or st["ey"] > 0.10 or st["ez"] < 0.012 or st["ez"] > 0.10:
            continue
        it["st"] = st
        it["rgb"] = mean_rgb(img, b) if img is not None else (0.0, 0.0, 0.0)
        it["cdist"] = chroma_dist(it["rgb"], proto_of(cube_color)) if cube_color is not None else 0.0
        out.append(it)
    for it in out:
        st = it["st"]
        log("CUBE CAND", it["prompt"], round(it["score"], 3), [round(v) for v in it["box"]], "c=", round(st["cx"], 3), round(st["cy"], 3), "ztop", round(st["zhi"], 3), "ext", round(st["ex"], 3), round(st["ey"], 3), round(st["ez"], 3), "rgb", [round(v) for v in it["rgb"]], "cdist", round(it["cdist"], 3))
    return out


cube_cands = cube_candidates()
cube = None

# --- targets
target_raw = gather(("target", "red and white target", "bullseye target", "round target on the table", "disc"))
best_t = max([it["score"] for it in target_raw] + [0.0])
targets = []
for it in dedupe(target_raw):
    b = it["box"]
    if it["score"] < max(0.2, 0.35 * best_t):
        continue
    if (b[2] - b[0]) * (b[3] - b[1]) > 0.15 * img_area:
        continue
    st = cloud_stats(it["cand"])
    if st is None:
        continue
    if st["ex"] > 0.3 or st["ey"] > 0.3:
        continue
    it["st"] = st
    # a cube detection masquerading as a target: same box as the cube and tall
    is_cube = False
    for cc in cube_cands:
        if iou(b, cc["box"]) > 0.6 and st["ez"] > 0.025:
            is_cube = True
    if is_cube:
        log("drop target (is cube)", b)
        continue
    targets.append(it)

for i, t in enumerate(targets):
    st = t["st"]
    log("TARGET", i, t["prompt"], round(t["score"], 3), [round(v) for v in t["box"]], "c=", round(st["cx"], 4), round(st["cy"], 4), "z=", round(st["zmed"], 4), "ext", round(st["ex"], 3), round(st["ey"], 3), round(st["ez"], 3))
report["targets"] = [(round(t["st"]["cx"], 3), round(t["st"]["cy"], 3)) for t in targets]
if not targets:
    raise ValueError("no targets found")

table_z = median([t["st"]["zmed"] for t in targets])
log("TABLE_Z (target surface):", round(table_z, 4))

# ---------------------------------------------------------------- video
video = None
try:
    video = cam_robomme.get_conditioning_video()
except Exception as exc:
    log("VIDEO error", short(exc))
log("VIDEO repr:", short(video, 600))
log("VIDEO keys:", keys_of(video))
try:
    log("VIDEO len:", len(video))
except Exception:
    log("VIDEO len: n/a")


def find_frames(v, depth=0):
    if v is None or depth > 3:
        return None
    try:
        if len(v) > 0 and not is_image(v) and extract_rgb(v[0]) is not None:
            return v
    except Exception:
        pass
    for name in ("frames", "observations", "steps", "images", "rgb", "front", "rgb_frames", "camera_frames", "video", "data", "cameras"):
        sub = field(v, name)
        if sub is not None:
            got = find_frames(sub, depth + 1)
            if got is not None:
                return got
    return None


frames = find_frames(video)
nframes = 0
if frames is not None:
    nframes = len(frames)
log("FRAMES:", nframes)
report["video_frames"] = nframes
if nframes > 0:
    log("FRAME0 repr:", short(frames[0], 600))
    log("FRAME0 keys:", keys_of(frames[0]))

frame_imgs = []
frame_ee = []
frame_grip = []
for i in range(nframes):
    item = frames[i]
    frame_imgs.append(extract_rgb(item))
    rs = None
    for name in ("robot_state", "state", "observation", "obs"):
        rs = field(item, name)
        if rs is not None:
            if name in ("observation", "obs"):
                inner = field(rs, "robot_state")
                if inner is not None:
                    rs = inner
            break
    ee = read_ee(rs) if rs is not None else read_ee(item)
    gr = read_gripper(rs) if rs is not None else read_gripper(item)
    frame_ee.append(ee)
    frame_grip.append(gr)

have_imgs = nframes > 0 and all(im is not None for im in frame_imgs)
have_ee = nframes > 0 and sum(1 for e in frame_ee if e is not None) > 0.8 * nframes
have_grip = nframes > 0 and sum(1 for g in frame_grip if g is not None) > 0.8 * nframes
log("VIDEO have_imgs", have_imgs, "have_ee", have_ee, "have_grip", have_grip)

vid_h = cur_h
vid_w = cur_w
if have_imgs:
    vid_h = len(frame_imgs[0])
    vid_w = len(frame_imgs[0][0])
log("VIDEO img size", vid_h, vid_w)


def pix(img, r, c):
    p = img[r][c]
    return (float(p[0]), float(p[1]), float(p[2]))


# pixel scale (0..1 floats vs 0..255)
pix_scale = 255.0
if have_imgs:
    mx = 0.0
    im = frame_imgs[-1]
    for r in range(0, vid_h, 16):
        for c in range(0, vid_w, 16):
            p = pix(im, r, c)
            mx = max(mx, p[0], p[1], p[2])
    if mx <= 1.5:
        pix_scale = 1.0
    log("PIX max", mx, "scale", pix_scale)

# alignment check: last video frame vs current image
if have_imgs and cur_img is not None:
    tot = 0.0
    cnt = 0
    for r in range(0, cur_h, 8):
        for c in range(0, cur_w, 8):
            rr = int(r * vid_h / cur_h)
            cc = int(c * vid_w / cur_w)
            a = pix(frame_imgs[-1], rr, cc)
            b = pix(cur_img, r, c)
            tot += abs(a[0] - b[0]) + abs(a[1] - b[1]) + abs(a[2] - b[2])
            cnt += 3
    log("ALIGN last-frame vs current mean abs diff:", round(tot / max(cnt, 1), 3))

GRID = 4


def signature(img, box):
    x1, y1, x2, y2 = box
    sx = vid_w / float(cur_w)
    sy = vid_h / float(cur_h)
    w = x2 - x1
    h = y2 - y1
    x1 = (x1 + 0.15 * w) * sx
    x2 = (x2 - 0.15 * w) * sx
    y1 = (y1 + 0.15 * h) * sy
    y2 = (y2 - 0.15 * h) * sy
    sig = []
    for gy in range(GRID):
        for gx in range(GRID):
            ca = int(x1 + (x2 - x1) * gx / GRID)
            cb = max(ca + 1, int(x1 + (x2 - x1) * (gx + 1) / GRID))
            ra = int(y1 + (y2 - y1) * gy / GRID)
            rb = max(ra + 1, int(y1 + (y2 - y1) * (gy + 1) / GRID))
            acc = [0.0, 0.0, 0.0]
            n = 0
            step_c = max(1, (cb - ca) // 3)
            step_r = max(1, (rb - ra) // 3)
            for r in range(ra, min(rb, vid_h), step_r):
                for c in range(ca, min(cb, vid_w), step_c):
                    p = pix(img, r, c)
                    acc[0] += p[0]
                    acc[1] += p[1]
                    acc[2] += p[2]
                    n += 1
            n = max(n, 1)
            sig.extend((acc[0] / n, acc[1] / n, acc[2] / n))
    return sig


def runs_of(flags):
    out = []
    start = None
    for i, f in enumerate(flags):
        if f and start is None:
            start = i
        if not f and start is not None:
            out.append((start, i - 1))
            start = None
    if start is not None:
        out.append((start, len(flags) - 1))
    # merge small gaps
    merged = []
    for r in out:
        if merged and r[0] - merged[-1][1] <= 2:
            merged[-1] = (merged[-1][0], r[1])
        else:
            merged.append(r)
    return merged


def collapse(seq):
    out = []
    for s in seq:
        if not out or out[-1] != s:
            out.append(s)
    return out


pixel_sequence = None
if have_imgs:
    stride = 1
    if nframes > 600:
        stride = nframes // 300
    idxs = list(range(0, nframes, stride))
    if idxs[-1] != nframes - 1:
        idxs.append(nframes - 1)
    sigs = []
    for k, t in enumerate(targets):
        sigs.append([signature(frame_imgs[i], t["box"]) for i in idxs])
    dists = []
    for k in range(len(targets)):
        seq = sigs[k]
        dim = len(seq[0])
        ref = [median([s[j] for s in seq]) for j in range(dim)]
        dk = []
        for s in seq:
            dk.append(sum(abs(s[j] - ref[j]) for j in range(dim)) / dim * 255.0 / pix_scale)
        dists.append(dk)
    all_runs = []
    for k in range(len(targets)):
        dk = dists[k]
        thr = max(12.0, 0.4 * max(dk))
        rk = runs_of([d > thr for d in dk])
        log("PIXEL target", k, "max d", round(max(dk), 1), "thr", round(thr, 1), "runs(frame idx)", [(idxs[a], idxs[b]) for a, b in rk])
        compact = [int(round(d)) for d in dk[:: max(1, len(dk) // 60)]]
        log("PIXEL target", k, "timeline", compact)
        for a, b in rk:
            all_runs.append((a, b, k))
    longest = max([b - a + 1 for a, b, k in all_runs] + [1])
    kept = []
    for a, b, k in all_runs:
        if a == 0:
            continue
        if b - a + 1 < max(2, 0.25 * longest):
            continue
        kept.append((a, b, k))
    kept.sort()
    log("PIXEL kept runs", [(idxs[a], idxs[b], k) for a, b, k in kept])
    pixel_sequence = collapse([k for a, b, k in kept])
    log("PIXEL sequence", pixel_sequence)
report["pixel_sequence"] = pixel_sequence


def nearest_target(x, y):
    best = None
    bd = 1e9
    for k, t in enumerate(targets):
        d = math.hypot(t["st"]["cx"] - x, t["st"]["cy"] - y)
        if d < bd:
            bd = d
            best = k
    return best, bd


state_sequence = None
cube_rest_hint = None
cube_first_grasp = None
if have_ee and have_grip:
    gs = [g for g in frame_grip if g is not None]
    gmin = min(gs)
    gmax = max(gs)
    mid = 0.5 * (gmin + gmax)
    log("STATE grip range", gmin, gmax)
    if gmax - gmin > 1e-4:
        opened = [None if g is None else g > mid for g in frame_grip]
        events = []
        for i in range(1, nframes):
            if frame_ee[i] is None or opened[i] is None or opened[i - 1] is None:
                continue
            if opened[i] and not opened[i - 1]:
                events.append(("release", i))
            if opened[i - 1] and not opened[i]:
                events.append(("grasp", i))
        seq = []
        last_low_release = None
        for kind, i in events:
            e = frame_ee[i]
            k, d = nearest_target(e[0], e[1])
            low = e[2] < table_z + 0.08
            log("STATE", kind, i, "ee", [round(v, 3) for v in e], "low", low, "nearest target", k, "dist", round(d, 3))
            if kind == "grasp" and low:
                if cube_first_grasp is None:
                    cube_first_grasp = (e[0], e[1])
                last_low_release = None
            if kind == "release" and low:
                last_low_release = (e[0], e[1])
                if d < 0.05:
                    seq.append(k)
                else:
                    log("STATE low release off every detected target (not counted)")
        cube_rest_hint = last_low_release
        if seq:
            state_sequence = seq
    log("STATE sequence", state_sequence, "cube_rest_hint", cube_rest_hint, "cube_first_grasp", cube_first_grasp)
report["state_sequence"] = state_sequence

sequence = state_sequence if state_sequence else pixel_sequence
report["sequence"] = sequence
log("SEQUENCE used:", sequence, "(state)" if state_sequence else "(pixel)")

# --- choose the goal target(s)
goal_list = []
if sequence:
    if ordinal is None:
        goal_list = list(sequence)
    else:
        if ordinal > 0:
            idx = min(ordinal, len(sequence)) - 1
        else:
            idx = max(0, len(sequence) + ordinal)
        goal_list = [sequence[idx]]
if not goal_list:
    goal_list = [0]
    log("WARNING: no sequence; defaulting to target 0")
report["goal_targets"] = goal_list
log("GOAL target index list:", goal_list)

# --- select the cube named by the instruction, cross-checked with the video
def choose_cube(cands):
    if not cands:
        return None
    hint = cube_rest_hint
    for it in cands:
        it["hint_d"] = math.hypot(it["st"]["cx"] - hint[0], it["st"]["cy"] - hint[1]) if hint is not None else None
    pick = None
    if cube_color is not None:
        ordered = sorted(cands, key=cdist_key)
        if ordered[0]["cdist"] < 0.25:
            pick = ordered[0]
            log("CUBE chosen by colour", cube_color, "cdist", round(pick["cdist"], 3))
    if pick is None and hint is not None:
        ordered = sorted(cands, key=hint_key)
        if ordered[0]["hint_d"] < 0.06:
            pick = ordered[0]
            log("CUBE chosen by video rest location, d", round(pick["hint_d"], 3))
    if pick is None:
        pick = sorted(cands, key=neg_score)[0]
        log("CUBE chosen by top segmentation score (fallback)")
    if hint is not None and pick["hint_d"] is not None and pick["hint_d"] > 0.06:
        log("WARNING: chosen cube is", round(pick["hint_d"], 3), "m from where the video left the cube")
    return pick


def cdist_key(it):
    return it["cdist"]


def hint_key(it):
    return it["hint_d"]


cube = choose_cube(cube_cands)
if cube is not None:
    cs = cube["st"]
    log("CUBE:", cube["prompt"], round(cube["score"], 3), [round(v) for v in cube["box"]], "c=", round(cs["cx"], 4), round(cs["cy"], 4), "z=", round(cs["zlo"], 4), round(cs["zhi"], 4))
    report["cube_xy"] = (round(cs["cx"], 3), round(cs["cy"], 3))
else:
    log("CUBE: not found")

# ---------------------------------------------------------------- manipulation
q0 = read_quat(state0)
R0 = quat_to_mat(q0)
if R0[2][2] < -0.8:
    down_q = q0
else:
    down_q = (0.0, 1.0, 0.0, 0.0)
    log("EE not pointing down at start; using canonical top-down quaternion")
Rd = quat_to_mat(down_q)
finger_angle = math.atan2(Rd[1][1], Rd[0][1])

DEFAULT = MotionStrategy()
PLANNED = MotionStrategy(trajectory_planner="curobo")


run_state = {"ended": False}


def mark_end(res):
    msg = err_of(res) + " " + status_of(res)
    if "ended" in msg or "TERMINATED" in msg or "terminated" in msg:
        run_state["ended"] = True


def go(pos, quat, label, tol=0.015, max_steps=150):
    if run_state["ended"]:
        log("MOVE", label, "skipped: episode already ended")
        return False
    target = Pose((float(pos[0]), float(pos[1]), float(pos[2])), quat, base_frame)
    res = move_to_pose(target, tolerance=tol, max_steps=max_steps)
    ok = bool(res.ok)
    if not ok:
        log("MOVE", label, "failed:", err_of(res), "status", status_of(res))
        mark_end(res)
        if run_state["ended"]:
            return False
        res2 = move_to_pose(target, tolerance=tol, max_steps=250, strategy=PLANNED)
        ok = bool(res2.ok)
        mark_end(res2)
        log("MOVE", label, "curobo retry ok=", ok, err_of(res2))
    ee = read_ee(get_robot_state())
    log("MOVE", label, "ok=", ok, "goal", [round(v, 3) for v in pos], "ee", [round(v, 3) for v in ee] if ee else None)
    return ok


def go_line(start, end, quat, label, seg=0.08):
    dist = math.sqrt(sum((end[i] - start[i]) ** 2 for i in range(3)))
    n = max(1, int(math.ceil(dist / seg)))
    ok = True
    for j in range(1, n + 1):
        f = j / float(n)
        p = tuple(start[i] + f * (end[i] - start[i]) for i in range(3))
        ok = go(p, quat, label + "_" + str(j)) and ok
    return ok


def cube_yaw(st):
    top = [p for p in st["pts"] if p[2] > st["zhi"] - 0.012]
    if len(top) < 8:
        top = st["pts"]
    best_a = 0.0
    best_area = 1e9
    for step_i in range(30):
        a = step_i * (math.pi / 2.0) / 30.0
        ca = math.cos(a)
        sa = math.sin(a)
        us = [p[0] * ca + p[1] * sa for p in top]
        vs = [-p[0] * sa + p[1] * ca for p in top]
        area = (quantile(us, 0.97) - quantile(us, 0.03)) * (quantile(vs, 0.97) - quantile(vs, 0.03))
        if area < best_area:
            best_area = area
            best_a = a
    return best_a


def gripper_now():
    return read_gripper(get_robot_state())


cur = read_ee(get_robot_state())
safe_z = table_z + 0.15

# holding check at start
holding = False
if cube is not None and cur is not None:
    dc = math.hypot(cube["st"]["cx"] - cur[0], cube["st"]["cy"] - cur[1])
    dz = abs(0.5 * (cube["st"]["zlo"] + cube["st"]["zhi"]) - cur[2])
    log("START cube-ee xy dist", round(dc, 3), "dz", round(dz, 3), "grip", grip0)
    if dc < 0.03 and dz < 0.05 and grip0 is not None and grip0 < 0.9:
        holding = True
report["holding_at_start"] = holding

# first: rise straight up from wherever the video left the arm
if cur is not None and cur[2] < safe_z:
    go((cur[0], cur[1], safe_z), q0, "rise")
    cur = read_ee(get_robot_state())


def pick_cube(st):
    yaw = cube_yaw(st)
    dyaw = wrap_quarter(yaw - finger_angle)
    gq = quat_mul(yaw_quat(dyaw), down_q)
    top_z = st["zhi"]
    h = max(0.01, top_z - table_z)
    grasp_z = table_z + max(0.5 * h, 0.012)
    cx = st["cx"]
    cy = st["cy"]
    log("PICK cube yaw(deg)", round(math.degrees(yaw), 1), "dyaw", round(math.degrees(dyaw), 1), "top", round(top_z, 4), "h", round(h, 4), "grasp_z", round(grasp_z, 4))
    open_gripper()
    here = read_ee(get_robot_state())
    if here is None:
        here = (cx, cy, safe_z)
    above = (cx, cy, max(safe_z, grasp_z + 0.12))
    go_line((here[0], here[1], max(here[2], above[2])), above, gq, "to_cube")
    go((cx, cy, grasp_z + 0.05), gq, "pre_grasp")
    go((cx, cy, grasp_z), gq, "grasp", tol=0.01)
    if run_state["ended"]:
        return gq, grasp_z - table_z, None
    cres = close_gripper()
    log("CLOSE ok", cres.ok, "status", status_of(cres), "grip", gripper_now())
    go((cx, cy, above[2]), gq, "lift")
    g = gripper_now()
    log("AFTER LIFT grip", g)
    return gq, grasp_z - table_z, g


hold_q = down_q
grasp_offset = 0.02
if not holding:
    if cube is None:
        # re-try with a fresh observation
        cube = choose_cube(cube_candidates())
    if cube is None:
        raise ValueError("cube not found")
    hold_q, grasp_offset, g_after = pick_cube(cube["st"])
    report["grip_after_lift"] = g_after
    # grasp verification: gripper (normalised, 1 open) fully closed => missed the cube
    if not run_state["ended"] and g_after is not None and g_after < 0.05:
        log("GRASP looks empty (gripper fully closed); retrying once")
        again = choose_cube(cube_candidates())
        if again is not None:
            hold_q, grasp_offset, g_after = pick_cube(again["st"])
else:
    hold_q = q0
    grasp_offset = min(max(0.5 * (cube["st"]["zhi"] - cube["st"]["zlo"]), 0.012), 0.04)

placed = []
for gi in goal_list:
    if run_state["ended"]:
        break
    t = targets[gi]
    tx = t["st"]["cx"]
    ty = t["st"]["cy"]
    tz = t["st"]["zmed"]
    here = read_ee(get_robot_state())
    if here is None:
        here = (tx, ty, safe_z)
    above = (tx, ty, max(safe_z, here[2]))
    go_line((here[0], here[1], above[2]), above, hold_q, "to_target" + str(gi))
    release_z = tz + grasp_offset + 0.008
    go((tx, ty, release_z + 0.05), hold_q, "pre_place")
    go((tx, ty, release_z), hold_q, "place", tol=0.01)
    if run_state["ended"]:
        break
    open_gripper()
    go((tx, ty, release_z + 0.10), hold_q, "retreat")
    placed.append(gi)
    if len(goal_list) > 1 and gi != goal_list[-1]:
        # re-pick from this target for the next placement (replicate-order mode)
        again = choose_cube(cube_candidates())
        if again is None:
            break
        hold_q, grasp_offset, g_after = pick_cube(again["st"])

report["episode_ended_early"] = run_state["ended"]
# final check of where the cube ended
if not run_state["ended"]:
    fin = choose_cube(cube_candidates())
    if fin is not None:
        st = fin["st"]
        k, d = nearest_target(st["cx"], st["cy"])
        log("FINAL cube at", round(st["cx"], 3), round(st["cy"], 3), round(st["zhi"], 3), "nearest target", k, "dist", round(d, 3))
        report["final_cube_target"] = k
        report["final_cube_dist"] = round(d, 3)

report["placed"] = placed
result = report

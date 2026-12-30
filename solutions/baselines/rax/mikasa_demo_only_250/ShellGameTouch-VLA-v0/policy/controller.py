"""ShellGameTouch controller: remember the ball's position during the cue, then touch the cup above it.

Offline facts from 237 demos (see memory/PROGRESS.md):
- reset observation (frame 0) always shows the red ball, cups lifted out of view;
- cups never shuffle: the target cup is centred on the ball's xy (within ~1 cm);
- the front camera calibration is constant; ball centre z = 0.036 m, cup top z = 0.108 m;
- reset TCP (world) ~ (-0.066, -0.004, 0.327); TCP in wrist-camera frame = (0.020, 0.0465, 0.0674).
"""
import base64, io, json, os, time, traceback
import numpy as np

try:
    from PIL import Image
except Exception:  # pragma: no cover
    Image = None

OUT = "/workspace/output"
LOG = os.path.join(OUT, "controller_log.txt")

FRONT_K = np.array([[128., 0, 128.], [0, 128., 128.], [0, 0, 1.]])
FRONT_E = np.array([[0., 1., 0., 0.],
                    [0.78086877, 0., -0.62469506, 0.14055645],
                    [-0.62469506, 0., -0.78086877, 0.6559298]])
BALL_Z = 0.036
CUP_TOP_Z = 0.108
TCP0_WORLD = np.array([-0.066, -0.004, 0.327])
TCP_IN_WRIST = np.array([0.020, 0.0465, 0.0674])
SAFE_Z = 0.20
PRESS_Z = 0.085          # aim below the cup top so contact is guaranteed
MAX_STEPS = 200


def log(*a):
    try:
        os.makedirs(OUT, exist_ok=True)
        with open(LOG, "a") as f:
            f.write(time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a) + "\n")
    except Exception:
        pass
    try:
        print(*a, flush=True)
    except Exception:
        pass


# ---------------------------------------------------------------- reply parsing
def reply_json(reply):
    for b in reply.get("content", []) or []:
        if b.get("type") == "text":
            try:
                return json.loads(b.get("text", ""))
            except Exception:
                continue
    sc = reply.get("structuredContent")
    return sc if isinstance(sc, dict) else {}


def walk(obj, path=()):
    """Yield (path, value) for every node."""
    yield path, obj
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from walk(v, path + (str(k).lower(),))
    elif isinstance(obj, list) and len(obj) < 64:
        for i, v in enumerate(obj):
            yield from walk(v, path + (str(i),))


def find_key(obj, names):
    for p, v in walk(obj):
        if p and p[-1] in names and not isinstance(v, (dict, list)):
            return v
    return None


def is_num_list(v, n=None):
    return (isinstance(v, list) and (n is None or len(v) == n) and len(v) > 0
            and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v))


BAD_WORDS = ("calib", "dist", "intrinsic", "extrinsic", "limit", "action", "joint", "qpos", "camera")


def plausible(p):
    return p is not None and len(p) >= 3 and all(abs(x) < 2.0 for x in p[:3])


def find_state(meta):
    """Return the 8-D proprio state (or at least the 3-D EE position padded to 8)."""
    good, other = [], []
    for p, v in walk(meta):
        ps = "/".join(p)
        if is_num_list(v, 8) and not any(w in ps for w in BAD_WORDS):
            (good if ("state" in ps or "proprio" in ps or "robot" in ps) else other).append(np.array(v, float))
    for c in good + other:
        if plausible(c):
            return c
    for p, v in walk(meta):
        ps = "/".join(p)
        if any(w in ps for w in BAD_WORDS):
            continue
        if is_num_list(v, 3) and ("pos" in ps or "xyz" in ps) and (
                "ee" in ps or "tcp" in ps or "end" in ps or "effector" in ps or "state" in ps
                or "proprio" in ps) and plausible(v):
            return np.array(list(v) + [0] * 5, float)
    return None


def find_matrix(meta, must):
    """Find a 3x4 / 4x4 matrix whose key path contains every word in `must`."""
    for p, v in walk(meta):
        ps = "/".join(p)
        if all(m in ps for m in must) and isinstance(v, list) and len(v) in (3, 4) and all(
                is_num_list(r, 4) for r in v):
            return np.array(v, float)[:3]
        if all(m in ps for m in must) and is_num_list(v) and len(v) in (12, 16):
            return np.array(v, float).reshape(-1, 4)[:3]
    return None


def decode_images(reply):
    """Return list of RGB uint8 256x256 arrays found in the reply, in order."""
    ims = []
    if Image is None:
        return ims
    for b in reply.get("content", []) or []:
        if b.get("type") != "image":
            continue
        try:
            im = Image.open(io.BytesIO(base64.b64decode(b.get("data", ""))))
            if im.mode not in ("RGB", "RGBA"):
                continue
            a = np.array(im.convert("RGB"))
            if a.ndim == 3 and a.shape[2] == 3:
                ims.append(a)
        except Exception:
            continue
    return ims


def gray_top(im):
    t = im[:40].astype(int)
    return float(((np.abs(t[..., 0] - t[..., 2]) < 25) & (t[..., 0] > 60)).mean())


def front_image(reply):
    ims = decode_images(reply)
    if not ims:
        return None
    scores = [gray_top(a) for a in ims]
    i = int(np.argmax(scores))
    if scores[i] > 0.5:
        return ims[i]
    return ims[0]


# ---------------------------------------------------------------- perception
def ball_pixel(im):
    from scipy import ndimage
    a = im.astype(int)
    m = (a[..., 0] > 150) & (a[..., 1] < 70) & (a[..., 2] < 70)
    lab, n = ndimage.label(m)
    best = None
    for i in range(1, n + 1):
        ys, xs = np.nonzero(lab == i)
        area = len(xs)
        if area < 12 or area > 400:
            continue
        h, w = ys.ptp() + 1, xs.ptp() + 1
        if max(h, w) > 3 * min(h, w):
            continue
        if best is None or area > best[2]:
            best = (float(xs.mean()), float(ys.mean()), area)
    return best


def cup_area(im):
    a = im.astype(int)
    return int(((a[..., 0] > 60) & (a[..., 0] > 2 * a[..., 1] + 20) & (a[..., 1] < 40)).sum())


def pixel_to_plane(u, v, z, K=FRONT_K, E=FRONT_E):
    R, t = E[:, :3], E[:, 3]
    C = -R.T @ t
    d = R.T @ np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0])
    s = (z - C[2]) / d[2]
    return C + s * d


def cup_centres(im):
    """World xy of cup blobs in the front image (rough; plane z ~ 0.07)."""
    from scipy import ndimage
    a = im.astype(int)
    m = (a[..., 0] > 60) & (a[..., 0] > 2 * a[..., 1] + 20) & (a[..., 1] < 40)
    lab, n = ndimage.label(m)
    out = []
    for i in range(1, n + 1):
        ys, xs = np.nonzero(lab == i)
        if len(xs) > 150:
            out.append(pixel_to_plane(xs.mean(), ys.mean(), 0.07)[:2])
    return out


# ---------------------------------------------------------------- controller
class Robot:
    def __init__(self, ctx):
        self.ctx = ctx
        self.offset = np.zeros(3)  # state_pos - world_pos
        self.ended = False
        self.success = False
        self.steps = 0
        self.last_meta = {}

    def observe(self):
        r = self.ctx.call("mikasa_observe")
        self.last_meta = reply_json(r)
        return r

    def update_flags(self, meta):
        e = find_key(meta, {"episode_ended", "ended", "done"})
        if e is True:
            self.ended = True
        for k in ("task_complete", "success", "is_success"):
            if find_key(meta, {k}) is True:
                self.success = True

    def state_world(self, meta):
        s = find_state(meta)
        if s is None:
            return None
        return s[:3] - self.offset

    def step(self, row):
        row = [float(np.clip(x, -1, 1)) for x in row]
        r = self.ctx.call("mikasa_step", actions=[row])
        self.steps += 1
        meta = reply_json(r)
        self.last_meta = meta
        self.update_flags(meta)
        if find_state(meta) is None and not self.ended:
            try:
                r2 = self.ctx.call("mikasa_observe")
                m2 = reply_json(r2)
                self.update_flags(m2)
                if find_state(m2) is not None:
                    meta = dict(meta)
                    meta["_observed"] = m2
                    self.last_meta = meta
            except Exception as ex:
                log("observe after step failed", repr(ex))
        return r, meta


def calibrate_offset(meta):
    """Decide the frame of the reported EE position; return offset = state - world."""
    s = find_state(meta)
    if s is None:
        return np.zeros(3), "no-state"
    p = s[:3]
    wrist_est = None
    for must in (("wrist", "extrinsic"), ("hand", "extrinsic"), ("wrist", "world_to_cam"), ("wrist",)):
        E = find_matrix(meta, must)
        if E is not None:
            R, t = E[:, :3], E[:, 3]
            cand = [R.T @ (TCP_IN_WRIST - t), R @ TCP_IN_WRIST + t]  # w2c or c2w
            cand.sort(key=lambda c: np.linalg.norm(c - TCP0_WORLD))
            if np.linalg.norm(cand[0] - TCP0_WORLD) < 0.12:
                wrist_est = cand[0]
            break
    best = min((np.zeros(3), np.array([0.615, 0, 0]), np.array([-0.615, 0, 0])),
               key=lambda o: np.linalg.norm(p - o - TCP0_WORLD))
    if np.linalg.norm(p - best - TCP0_WORLD) < 0.07:
        return best, "candidate-offset"
    if wrist_est is not None:
        return p - wrist_est, "wrist-extrinsic %s" % np.round(wrist_est, 3).tolist()
    if np.linalg.norm(p - best - TCP0_WORLD) < 0.12:
        return best, "candidate-offset-loose"
    return p - TCP0_WORLD, "fallback-mean"


def move_to(robot, target, gripper=1.0, tol=0.012, max_steps=40, gain=1.3, zmin=None):
    """Closed-loop Cartesian move; returns final world position."""
    pos = None
    stall = 0
    prev = None
    for _ in range(max_steps):
        if robot.ended or robot.steps >= MAX_STEPS:
            break
        pos = robot.state_world(robot.last_meta)
        if pos is None:
            break
        err = target - pos
        if np.linalg.norm(err) < tol:
            break
        a = np.clip(gain * err / 0.1, -1, 1)
        robot.step([a[0], a[1], a[2], 0, 0, 0, gripper])
        newpos = robot.state_world(robot.last_meta)
        if prev is not None and newpos is not None and np.linalg.norm(newpos - prev) < 1e-3:
            stall += 1
        else:
            stall = 0
        prev = newpos
        if stall >= 6 and robot.steps > 12:
            log("move_to stall at", np.round(newpos, 3).tolist())
            break
    return robot.state_world(robot.last_meta)


def main(ctx):
    t0 = time.time()
    log("controller start")
    robot = Robot(ctx)
    try:
        r = robot.observe()
        meta = robot.last_meta
        try:
            with open(os.path.join(OUT, "reset_meta.json"), "w") as f:
                json.dump(meta, f, default=str)
        except Exception:
            pass
        robot.update_flags(meta)
        robot.offset, how = calibrate_offset(meta)
        log("offset", np.round(robot.offset, 4).tolist(), how, "state", find_state(meta))
        step_id = find_key(meta, {"step_id", "observation_step_id"})

        im = front_image(r)
        target = None
        if im is not None:
            try:
                Image.fromarray(im).save(os.path.join(OUT, "reset_front.png"))
            except Exception:
                pass
            bp = ball_pixel(im)
            log("ball pixel", bp, "cup area", cup_area(im))
            if bp is not None:
                target = pixel_to_plane(bp[0], bp[1], BALL_Z)
                log("ball world (plane)", np.round(target, 4).tolist())
                # cross-check with the live depth back-projection
                try:
                    if step_id is not None:
                        rr = ctx.call("mikasa_pixel_to_position", observation_step_id=step_id,
                                      depth_window_radius=1,
                                      selections=[{"camera": "front", "u": bp[0], "v": bp[1]}])
                        mm = reply_json(rr)
                        pts = [np.array(v, float) for p, v in walk(mm) if is_num_list(v, 3)]
                        log("pixel_to_position", mm)
                        if pts:
                            q = pts[0]
                            d = np.linalg.norm(q[:2] - target[:2])
                            log("depth point", np.round(q, 4).tolist(), "diff", round(float(d), 4))
                            if d > 0.05 and 0.0 < q[2] < 0.08:
                                log("calibration mismatch: using depth point")
                                target = q
                except Exception as ex:
                    log("pixel_to_position failed", repr(ex))
        if target is None:
            # Fallback: wait for cups, pick the middle one (1/3 chance)
            log("ball not found; fallback to middle cup")
            for _ in range(8):
                rr, _m = robot.step([0, 0, 0, 0, 0, 0, 1])
                imf = front_image(rr)
                if imf is not None and cup_area(imf) > 800:
                    cs = cup_centres(imf)
                    if cs:
                        cs.sort(key=lambda c: c[1])
                        c = cs[len(cs) // 2]
                        target = np.array([c[0], c[1], BALL_Z])
                        break
            if target is None:
                target = np.array([0.0, 0.0, BALL_Z])

        # 1. transit above the target at safe height (commands are ignored during the cue)
        above = np.array([target[0], target[1], SAFE_Z])
        pos = move_to(robot, above, tol=0.015, max_steps=40)
        log("above", None if pos is None else np.round(pos, 3).tolist(), "steps", robot.steps)

        # 2. descend onto the cup top; retry with small xy jitter if not ended
        jitters = [(0, 0), (0.0, 0.0), (0.015, 0), (-0.015, 0), (0, 0.015), (0, -0.015)]
        for k, (jx, jy) in enumerate(jitters):
            if robot.ended or robot.steps >= MAX_STEPS:
                break
            xy = target[:2] + np.array([jx, jy])
            move_to(robot, np.array([xy[0], xy[1], SAFE_Z - 0.04]), tol=0.015, max_steps=15)
            pos = move_to(robot, np.array([xy[0], xy[1], PRESS_Z]), tol=0.008, max_steps=25, gain=1.0)
            log("descent", k, None if pos is None else np.round(pos, 3).tolist(), "ended", robot.ended,
                "success", robot.success, "steps", robot.steps)
            on_top = pos is not None and pos[2] > CUP_TOP_Z - 0.025
            if on_top:
                # resting on the cup top: keep gentle contact until the episode ends
                log("contact on cup top; holding")
                while not robot.ended and robot.steps < MAX_STEPS:
                    p = robot.state_world(robot.last_meta)
                    e = np.zeros(3) if p is None else np.array([xy[0], xy[1], CUP_TOP_Z - 0.02]) - p
                    a = np.clip(e / 0.1, -0.3, 0.3)
                    robot.step([a[0], a[1], min(a[2], -0.1), 0, 0, 0, 1])
                break
            for _ in range(4):
                if robot.ended:
                    break
                robot.step([0, 0, -0.15, 0, 0, 0, 1])
            if robot.ended:
                break
            move_to(robot, np.array([xy[0], xy[1], SAFE_Z - 0.04]), tol=0.02, max_steps=10)
    except Exception:
        log("ERROR", traceback.format_exc())
    finally:
        try:
            log("final meta", json.dumps(robot.last_meta, default=str)[:3000])
        except Exception:
            pass
        log("done steps", robot.steps, "ended", robot.ended, "success", robot.success,
            "wall", round(time.time() - t0, 1))

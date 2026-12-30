"""SwingXtimes controller for the RoboMME-Plus 'plus_*' MCP interface.

Recipe (verified by hand, ep1): grasp named cube (wrist depth refine + yaw align), swing R/L at z 0.10 X times,
put the cube down on the left target, close gripper and push the button down until the episode ends.
"""
import os, sys, json, time, re, traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import perception as pe  # noqa: E402
from mcpio import decode_image  # noqa: E402

OUT_DIR = "/workspace/output"
WALL_LIMIT = 4200.0
POS_SCALE = 0.05
ROT_SCALE = 0.5

HOVER_Z = 0.15
SWING_Z = 0.10
GRASP_Z = 0.02
PLACE_Z = 0.035
FINGER_OPEN = 0.039
HOLD_MIN, HOLD_MAX = 0.008, 0.032
FIRST_POLICY = "words"  # "words": robot-frame left/right from instruction


class EpisodeEnded(Exception):
    pass


class Logger:
    def __init__(self):
        self.t0 = time.time()
        try:
            os.makedirs(OUT_DIR, exist_ok=True)
            self.f = open(os.path.join(OUT_DIR, "controller_log.txt"), "a")
        except Exception:
            self.f = None

    def __call__(self, msg):
        line = "[%7.1f] %s" % (time.time() - self.t0, msg)
        print(line, flush=True)
        if self.f:
            try:
                self.f.write(line + "\n")
                self.f.flush()
            except Exception:
                pass


# ------------------------------------------------------------------ geometry
def qR(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def R_of_rotvec(r):
    r = np.asarray(r, float)
    th = np.linalg.norm(r)
    if th < 1e-9:
        return np.eye(3)
    k = r / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def rotvec_of_R(R):
    c = (np.trace(R) - 1) / 2
    th = np.arccos(np.clip(c, -1, 1))
    if th < 1e-6:
        return np.zeros(3)
    if th > np.pi - 1e-3:
        w, V = np.linalg.eigh(R + R.T)
        return V[:, np.argmax(w)] * th
    return th / (2 * np.sin(th)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def Rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


R0 = np.diag([1.0, -1.0, -1.0])  # gripper pointing down, home orientation


def yaw_of(R):
    return float(np.arctan2(R[1, 0], R[0, 0]))


def wrap90(a):
    return (a + np.pi / 4) % (np.pi / 2) - np.pi / 4


def cloud(depth_mm, pose, K):
    d = depth_mm.astype(float) / 1000.0
    H, W = d.shape
    v, u = np.mgrid[0:H, 0:W]
    f, cx, cy = K[0][0], K[0][2], K[1][2]
    fy = K[1][1]
    pc = np.stack([(u - cx) * d / f, -(v - cy) * d / fy, -d], -1)
    R = qR(pose["quaternion_wxyz"])
    t = np.array(pose["position_m"])
    P = pc @ R.T + t
    P[d <= 0] = np.nan
    return P


# ------------------------------------------------------------------ observation
class Obs:
    def __init__(self, res):
        blocks = res.get("content", []) if isinstance(res, dict) else res
        self.meta = {}
        for b in blocks:
            if b.get("type") == "text":
                try:
                    self.meta = json.loads(b["text"])
                    break
                except Exception:
                    continue
        self.blocks = blocks
        self._imgs = {}
        self._clouds = {}

    @property
    def state(self):
        return np.array(self.meta["state"], float)

    @property
    def pos(self):
        return self.state[:3]

    @property
    def R(self):
        return R_of_rotvec(self.state[3:6])

    @property
    def fingers(self):
        s = self.state
        return float(np.mean(s[6:8])) if len(s) >= 8 else float("nan")

    @property
    def ended(self):
        m = self.meta
        tr = m.get("transition") or {}
        return bool(m.get("episode_ended") or tr.get("episode_ended"))

    @property
    def complete(self):
        m = self.meta
        tr = m.get("transition") or {}
        return bool(m.get("task_complete") or tr.get("task_complete"))

    @property
    def remaining(self):
        try:
            return int(self.meta["episode_limits"]["remaining_episode_steps"])
        except Exception:
            return None

    def img(self, cam, kind):
        k = (cam, kind)
        if k not in self._imgs:
            for a in self.meta.get("attachments", []):
                if a.get("camera") == cam and a.get("kind") == kind:
                    b = self.blocks[a["content_index"]]
                    self._imgs[k] = decode_image(b["data"])
                    break
            else:
                self._imgs[k] = None
        return self._imgs[k]

    def has_images(self):
        return bool(self.meta.get("attachments"))

    def cloud(self, cam):
        if cam not in self._clouds:
            d = self.img(cam, "depth")
            pose = (self.meta.get("camera_poses") or {}).get(cam)
            K = ((self.meta.get("camera_intrinsics") or {}).get(cam) or {}).get("matrix")
            if d is None or pose is None or K is None:
                self._clouds[cam] = None
            else:
                if d.ndim == 3:
                    d = d[..., 0]
                self._clouds[cam] = cloud(d, pose, K)
        return self._clouds[cam]

    def rgb(self, cam):
        im = self.img(cam, "rgb")
        if im is not None and im.ndim == 3 and im.shape[2] == 4:
            im = im[..., :3]
        return im


# ------------------------------------------------------------------ robot
class Robot:
    def __init__(self, ctx, log):
        self.ctx = ctx
        self.log = log
        self.o = None
        self.nsteps = 0
        self.errors = 0

    def call(self, tool, **kw):
        if time.time() - self.log.t0 > WALL_LIMIT:
            raise EpisodeEnded("wall guard")
        last = None
        for i in range(3):
            try:
                return self.ctx.call(tool, **kw)
            except Exception as ex:  # noqa
                last = ex
                msg = str(ex).lower()
                self.log("%s error: %r" % (tool, ex))
                if "ended" in msg or "no interactive" in msg or "no active" in msg:
                    raise EpisodeEnded(str(ex))
                if tool == "plus_step":
                    break
                time.sleep(1.0)
        raise last

    def observe(self):
        self.o = Obs(self.call("plus_observe"))
        if self.o.ended:
            raise EpisodeEnded("ended (observe)")
        return self.o

    def step(self, rows):
        rows = [[float(np.clip(v, -1, 1)) for v in r] for r in rows]
        try:
            o = Obs(self.call("plus_step", actions=rows))
        except EpisodeEnded:
            raise
        except Exception as ex:
            self.errors += 1
            try:
                st = self.ctx.call("plus_status")
                txt = json.dumps(st)[:2000].lower()
                if '"episode_ended": true' in txt:
                    raise EpisodeEnded("ended (status)")
            except EpisodeEnded:
                raise
            except Exception:
                pass
            if self.errors > 8:
                raise
            self.observe()
            return self.o
        self.nsteps += len(rows)
        if "state" not in o.meta:
            self.observe()
        else:
            self.o = o
        if o.ended:
            self.log("episode ended; task_complete=%s steps=%d" % (o.complete, self.nsteps))
            raise EpisodeEnded("ended (step)")
        return self.o

    def hold(self, grip, n):
        return self.step([[0, 0, 0, 0, 0, 0, grip]] * n)

    def move_to(self, tgt, grip, yaw=None, vmax=1.0, tol=0.004, maxit=60, label=""):
        tgt = np.asarray(tgt, float)
        best = 1e9
        stall = 0
        for it in range(maxit):
            o = self.o
            e = tgt - o.pos
            yd = yaw if yaw is not None else yaw_of(o.R)
            re = rotvec_of_R(Rz(yd) @ R0 @ o.R.T)
            dist = float(np.linalg.norm(e))
            if dist < tol and np.linalg.norm(re) < 0.03:
                return True
            if dist < best - 0.0005:
                best = dist
                stall = 0
            else:
                stall += 1
                if stall >= 8:
                    self.log("move_to %s stalled at err %.4f" % (label, dist))
                    return False
            d = e / POS_SCALE
            n = np.max(np.abs(d))
            if n > vmax:
                d = d * (vmax / n)
            r = np.clip(re / ROT_SCALE, -0.6, 0.6)
            chunk = 3 if dist > 0.06 else (2 if dist > 0.015 else 1)
            self.step([list(d) + list(r) + [grip]] * chunk)
        self.log("move_to %s maxit, err %.4f" % (label, float(np.linalg.norm(tgt - self.o.pos))))
        return False


# ------------------------------------------------------------------ instruction
WORDNUM = {"once": 1, "one": 1, "single": 1, "twice": 2, "two": 2, "thrice": 3, "three": 3, "four": 4, "five": 5,
           "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12}


def parse_instruction(s):
    s = (s or "").lower()
    color = None
    for c in pe.COLORS:
        if re.search(r"\b%s\b" % c, s):
            color = c
            break
    n = None
    m = re.search(r"(\d+)\s*(?:times|x\b)", s)
    if m:
        n = int(m.group(1))
    if n is None:
        m = re.search(r"\b(%s)\b(?:\s+times)?" % "|".join(WORDNUM), s.split("cube", 1)[-1])
        if m:
            n = WORDNUM[m.group(1)]
    if n is None:
        n = 1
    il, ir = s.find("left"), s.find("right")
    order = "LR" if (il >= 0 and (ir < 0 or il < ir)) else "RL"
    return color, max(1, min(n, 12)), order


# ------------------------------------------------------------------ perception
def detect_cubes(o, cam, color, zmin=0.02, zmax=0.09, min_px=12):
    rgb = o.rgb(cam)
    P = o.cloud(cam)
    if rgb is None or P is None:
        return []
    m = pe.color_mask(rgb, color)
    out = []
    for ys, xs in [c for c in pe.label(m) if len(c[0]) >= min_px][:6]:
        Q = P[ys, xs]
        Q = Q[np.isfinite(Q).all(1)]
        if len(Q) < 8:
            continue
        zt = float(np.percentile(Q[:, 2], 90))
        if zt < zmin or zt > zmax:
            continue
        top = Q[Q[:, 2] > zt - 0.006]
        xy = top[:, :2]
        c0 = xy.mean(0)
        best = None
        for a in np.deg2rad(np.arange(0, 90, 1.0)):
            ca, sa = np.cos(a), np.sin(a)
            p = (xy - c0) @ np.array([[ca, -sa], [sa, ca]])
            ar = np.ptp(p[:, 0]) * np.ptp(p[:, 1])
            if best is None or ar < best[0]:
                best = (ar, a, p)
        _, a, p = best
        ca, sa = np.cos(a), np.sin(a)
        mid = np.array([(p[:, 0].max() + p[:, 0].min()) / 2, (p[:, 1].max() + p[:, 1].min()) / 2])
        ctr = c0 + np.array([[ca, -sa], [sa, ca]]) @ mid
        ext = (float(np.ptp(p[:, 0])), float(np.ptp(p[:, 1])))
        out.append(dict(n=len(ys), npts=len(top), xyz=np.array([ctr[0], ctr[1], zt]), yaw=float(wrap90(a)),
                        ext=ext, px=(float(xs.mean()), float(ys.mean()))))
    return out


def detect_whites(o, cam):
    rgb = o.rgb(cam)
    P = o.cloud(cam)
    if rgb is None or P is None:
        return []
    wm = pe.white_mask(rgb)
    out = []
    for ys, xs in [c for c in pe.label(wm) if len(c[0]) >= 12][:14]:
        Q = P[ys, xs]
        Q = Q[np.isfinite(Q).all(1)]
        if len(Q) < 8:
            continue
        med = np.median(Q, 0)
        if med[0] < -0.45 or med[0] > 0.35 or abs(med[1]) > 0.5 or med[2] > 0.08 or med[2] < -0.03:
            continue
        zmax = float(np.percentile(Q[:, 2], 90))
        top = Q[Q[:, 2] > max(zmax - 0.006, 0.0)]
        out.append(dict(n=len(ys), xyz=med, top=top.mean(0), zmax=zmax, px=(float(xs.mean()), float(ys.mean())),
                        bbox=(int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))))
    return out


def detect_scene(o, color, log):
    """Targets: flat white disks (red ones included when active). Button: tall white object."""
    sc = {}
    for cam in ("front", "wrist"):
        try:
            cubes = detect_cubes(o, cam, color)
            whites = detect_whites(o, cam)
        except Exception as ex:
            log("detect %s failed %r" % (cam, ex))
            continue
        flat = sorted([w for w in whites if w["zmax"] < 0.016], key=lambda w: -w["n"])
        tall = sorted([w for w in whites if 0.016 <= w["zmax"] < 0.07], key=lambda w: -w["n"])
        # merge flat components that belong to the same disk (rings)
        tg = []
        for w in flat:
            if all(np.linalg.norm(w["xyz"][:2] - t["xyz"][:2]) > 0.05 for t in tg):
                tg.append(w)
        sc[cam] = dict(cubes=cubes, targets=tg[:2], button=tall[0] if tall else None, whites=whites)
        log("scene[%s]: cubes=%s targets=%s button=%s" % (
            cam, [(np.round(c["xyz"], 3).tolist(), c["n"]) for c in cubes],
            [np.round(t["xyz"], 3).tolist() for t in tg[:3]],
            None if not tall else np.round(tall[0]["top"], 3).tolist()))
    return sc


def project(o, cam, P):
    pose = o.meta["camera_poses"][cam]
    R = qR(pose["quaternion_wxyz"])
    t = np.array(pose["position_m"])
    pg = R.T @ (np.asarray(P, float) - t)
    K = o.meta["camera_intrinsics"][cam]["matrix"]
    return K[0][2] + K[0][0] * pg[0] / -pg[2], K[1][2] - K[1][1] * pg[1] / -pg[2]


def target_lit(o, txy, color):
    """fraction of saturated pixels (cube color or red) on the target disk in the front image."""
    try:
        im = o.rgb("front").astype(int)
        u, v = project(o, "front", [txy[0], txy[1], 0.009])
        u, v = int(round(u)), int(round(v))
        p = im[max(v - 4, 0):v + 5, max(u - 7, 0):u + 8]
        r, g, b = p[..., 0], p[..., 1], p[..., 2]
        mx = p.max(-1)
        mn = p.min(-1)
        sat = (mx > 110) & (mx - mn > 0.5 * mx)
        return float(sat.mean())
    except Exception:
        return -1.0


# ------------------------------------------------------------------ task
class Task:
    def __init__(self, ctx):
        self.log = Logger()
        self.r = Robot(ctx, self.log)
        self.color = None
        self.nswing = 1
        self.order = "RL"
        self.cube = None
        self.cube_yaw = 0.0
        self.targets = None  # (right_xy, left_xy)
        self.button = None  # xyz top
        self.grasp_attempts = 0
        self.last_idx = 1

    # ---------------- perception wrappers
    def perceive_initial(self):
        o = self.r.o
        sc = detect_scene(o, self.color, self.log)
        cube = None
        for cam in ("front", "wrist"):
            s = sc.get(cam)
            if s and s["cubes"]:
                cube = max(s["cubes"], key=lambda c: c["n"])["xyz"]
                break
        targets = None
        for cam in ("front", "wrist"):
            s = sc.get(cam)
            if s and len(s["targets"]) >= 2:
                t = [s["targets"][0]["xyz"][:2], s["targets"][1]["xyz"][:2]]
                t.sort(key=lambda p: p[1])
                targets = (np.array(t[0]), np.array(t[1]))
                break
        button = None
        for cam in ("front", "wrist"):
            s = sc.get(cam)
            if s and s["button"] is not None:
                b = s["button"]
                button = np.array([b["top"][0], b["top"][1], b["zmax"]])
                break
        # sanity cross-check front vs wrist targets
        self.log("initial: cube=%s targets=%s button=%s" % (
            None if cube is None else np.round(cube, 3).tolist(),
            None if targets is None else [np.round(t, 3).tolist() for t in targets],
            None if button is None else np.round(button, 3).tolist()))
        return cube, targets, button

    def wrist_cube(self, near_xy, radius=0.06):
        cs = detect_cubes(self.r.o, "wrist", self.color)
        cs = [c for c in cs if np.linalg.norm(c["xyz"][:2] - near_xy) < radius and c["npts"] >= 15]
        if not cs:
            return None
        return min(cs, key=lambda c: np.linalg.norm(c["xyz"][:2] - near_xy))

    def front_cube(self, near_xy=None):
        cs = detect_cubes(self.r.o, "front", self.color)
        if not cs:
            return None
        if near_xy is None:
            return max(cs, key=lambda c: c["n"])
        return min(cs, key=lambda c: np.linalg.norm(c["xyz"][:2] - near_xy))

    def first_is_neg(self):
        # robot convention: right-side target = world -y (robot base at -x facing +x)
        if FIRST_POLICY == "neg_y":
            return True
        return self.order == "RL"

    def holding(self):
        f = self.r.o.fingers
        return HOLD_MIN < f < HOLD_MAX

    # ---------------- phases
    def run(self):
        r = self.r
        o = r.observe()
        self.log("instruction: %s" % o.meta.get("instruction"))
        self.color, self.nswing, self.order = parse_instruction(o.meta.get("instruction") or o.meta.get("task", ""))
        if self.color is None:
            self.color = "red"
        self.log("color=%s nswing=%d order=%s remaining=%s state=%s" % (self.color, self.nswing, self.order, o.remaining,
                                                              np.round(o.state, 4).tolist()))
        cube, targets, button = self.perceive_initial()
        if cube is None or targets is None:
            # move out of the front camera's way and look again
            r.move_to([-0.06, 0.0, 0.48], -1, yaw=0.0, tol=0.02, label="lookout")
            cube, targets, button = self.perceive_initial()
        if targets is None:
            raise RuntimeError("targets not found")
        self.targets = targets
        self.button = button
        self.cube = cube
        if not self.grasp_with_retries():
            raise RuntimeError("grasp failed")
        self.swing()
        self.place()
        self.press_button()

    def grasp_with_retries(self):
        while self.grasp_attempts < 5:
            self.grasp_attempts += 1
            if self.cube is None:
                self.relocate_cube()
                if self.cube is None:
                    self.log("cube not found")
                    return False
            if self.grasp():
                return True
            self.relocate_cube()
        return False

    def relocate_cube(self):
        r = self.r
        # look from a high pose that does not occlude the table for the front camera
        r.move_to([-0.06, 0.0, 0.48], -1, yaw=0.0, tol=0.02, label="lookout")
        c = self.front_cube(None if self.cube is None else self.cube[:2])
        if c is None:
            r.move_to([-0.06, 0.0, 0.45], -1, yaw=0.0, tol=0.02, label="home")
            c = self.front_cube() or None
            if c is None:
                cs = detect_cubes(r.o, "wrist", self.color)
                c = max(cs, key=lambda c: c["n"]) if cs else None
        self.cube = None if c is None else c["xyz"]
        self.log("relocated cube: %s" % (None if c is None else np.round(c["xyz"], 3).tolist()))

    def grasp(self):
        r = self.r
        cx, cy = float(self.cube[0]), float(self.cube[1])
        self.log("grasp attempt %d at %.3f %.3f" % (self.grasp_attempts, cx, cy))
        r.move_to([cx, cy, HOVER_Z + 0.03], -1, yaw=None, tol=0.01, label="pre-hover")
        yaw = yaw_of(r.o.R)
        ok_det = False
        for it in range(4):
            r.move_to([cx, cy, HOVER_Z], -1, yaw=yaw, tol=0.003, label="hover")
            r.hold(-1, 2)
            c = self.wrist_cube(np.array([cx, cy]))
            if c is None:
                self.log("wrist: cube not seen near %.3f %.3f" % (cx, cy))
                break
            cur = yaw_of(r.o.R)
            # the cube yaw is defined mod 90 deg; choose gripper yaw closest to current
            ny = cur + wrap90(c["yaw"] - cur)
            dxy = np.linalg.norm(c["xyz"][:2] - np.array([cx, cy]))
            self.log("wrist cube %s yaw %.3f ext %s (d=%.4f), gripper yaw %.3f -> %.3f" % (
                np.round(c["xyz"], 4).tolist(), c["yaw"], np.round(c["ext"], 3).tolist(), dxy, cur, ny))
            cx, cy = float(c["xyz"][0]), float(c["xyz"][1])
            yaw = ny
            ok_det = True
            if dxy < 0.003 and abs(wrap90(c["yaw"] - cur)) < 0.04:
                break
        if not r.o.fingers > 0.03:
            r.hold(-1, 6)
        r.move_to([cx, cy, 0.06], -1, yaw=yaw, tol=0.004, label="pre-grasp")
        r.move_to([cx, cy, GRASP_Z], -1, yaw=yaw, vmax=0.3, tol=0.003, maxit=30, label="grasp")
        r.hold(1, 10)
        f_closed = r.o.fingers
        r.move_to([cx, cy, HOVER_Z], 1, yaw=yaw, tol=0.008, label="lift")
        r.hold(1, 2)
        ok = self.holding()
        self.log("grasp: fingers closed %.4f after lift %.4f -> %s (wrist det ok=%s)" % (
            f_closed, r.o.fingers, ok, ok_det))
        if not ok:
            r.hold(-1, 6)
            self.cube = np.array([cx, cy, 0.04])
        return ok

    def regrasp(self):
        self.log("cube dropped -> regrasp")
        self.r.hold(-1, 4)
        self.cube = None
        self.relocate_cube()
        return self.grasp_with_retries()

    # ---------------- target tracking (targets can move during the episode)
    def track_targets(self):
        """Re-detect flat target disks in the front image; update self.targets (-y, +y) by nearest match."""
        try:
            ws = detect_whites(self.r.o, "front")
        except Exception as ex:
            self.log("track failed %r" % ex)
            return
        flat = [w for w in ws if w["zmax"] < 0.016 and w["n"] >= 12]
        if not flat:
            return
        new = list(self.targets)
        for i in range(2):
            cur = self.targets[i]
            oth = self.targets[1 - i]
            best = None
            for w in flat:
                xy = w["xyz"][:2]
                d = np.linalg.norm(xy - cur)
                if d < 0.15 and d < np.linalg.norm(xy - oth) and (best is None or d < best[0]):
                    best = (d, xy)
            if best is not None:
                if best[0] > 0.01:
                    self.log("target %d moved %.3f -> %s" % (i, best[0], np.round(best[1], 3).tolist()))
                # merge components of the same disk: average all within 3 cm of best
                xs = [w["xyz"][:2] for w in flat if np.linalg.norm(w["xyz"][:2] - best[1]) < 0.03]
                new[i] = np.mean(xs, 0)
        self.targets = (np.array(new[0]), np.array(new[1]))

    def visit(self, idx, name, yaw):
        r = self.r
        tol = 0.005
        settle = 0
        for it in range(150):
            self.track_targets()
            T = self.targets[idx]
            e = np.array([T[0], T[1], SWING_Z]) - r.o.pos
            dist = float(np.linalg.norm(e))
            re = rotvec_of_R(Rz(yaw) @ R0 @ r.o.R.T)
            if dist < tol:
                settle += 1
                if settle >= 2:
                    return True
                r.step([[0, 0, 0] + list(np.clip(re / ROT_SCALE, -0.6, 0.6)) + [1]])
                continue
            settle = 0
            d = e / POS_SCALE
            n = np.max(np.abs(d))
            if n > 1.0:
                d = d / n
            chunk = 2 if dist > 0.06 else 1
            r.step([list(d) + list(np.clip(re / ROT_SCALE, -0.6, 0.6)) + [1]] * chunk)
            if not self.holding():
                return False
        self.log("visit %s gave up" % name)
        return False

    def swing(self):
        r = self.r
        yaw = yaw_of(r.o.R)
        first = 0 if self.first_is_neg() else 1
        seq = []
        for i in range(self.nswing):
            seq += [("%s%d" % (self.order[0], i + 1), first), ("%s%d" % (self.order[1], i + 1), 1 - first)]
        k = 0
        while k < len(seq):
            name, idx = seq[k]
            ok = self.visit(idx, name, yaw)
            if not self.holding():
                self.log("lost cube during %s (fingers %.4f)" % (name, r.o.fingers))
                if not self.regrasp():
                    raise RuntimeError("regrasp failed")
                yaw = yaw_of(r.o.R)
                if seq[k][1] != first:
                    k -= 1
                continue
            T = self.targets[idx]
            err = np.linalg.norm(r.o.pos[:2] - T)
            lit = [target_lit(r.o, x, self.color) for x in self.targets]
            self.log("%s ok=%s target %s xy err %.4f lit(-y,+y)=%s steps=%d remaining=%s" % (
                name, ok, np.round(T, 3).tolist(), err, np.round(lit, 2).tolist(), r.nsteps, r.o.remaining))
            k += 1
        self.last_idx = seq[-1][1]

    def place(self):
        r = self.r
        self.track_targets()
        L_T = self.targets[self.last_idx]
        yaw = yaw_of(r.o.R)
        r.move_to([L_T[0], L_T[1], 0.06], 1, yaw=yaw, tol=0.004, label="place-above")
        r.move_to([L_T[0], L_T[1], PLACE_Z], 1, yaw=yaw, vmax=0.25, tol=0.003, maxit=30, label="place")
        r.hold(-1, 8)
        r.move_to([L_T[0], L_T[1], HOVER_Z], -1, yaw=yaw, tol=0.01, label="retreat")
        self.log("placed; fingers %.4f steps=%d" % (r.o.fingers, r.nsteps))

    def locate_button(self):
        r = self.r
        sc = detect_scene(r.o, self.color, self.log)
        cands = []
        for cam in ("front", "wrist"):
            s = sc.get(cam)
            if s and s["button"] is not None:
                b = s["button"]
                cands.append(np.array([b["top"][0], b["top"][1], b["zmax"]]))
        if cands and self.button is not None:
            c = min(cands, key=lambda p: np.linalg.norm(p[:2] - self.button[:2]))
            if np.linalg.norm(c[:2] - self.button[:2]) < 0.15:
                if np.linalg.norm(c[:2] - self.button[:2]) > 0.01:
                    self.log("button moved -> %s" % np.round(c, 3).tolist())
                return c
        if self.button is not None:
            return self.button
        return cands[0] if cands else None

    def press_button(self):
        r = self.r
        r.hold(1, 6)
        try:
            nb = self.locate_button()
            if nb is not None:
                self.button = nb
        except Exception as ex:
            self.log("locate_button failed %r" % ex)
        for attempt in range(4):
            B = self.button
            if B is None or attempt > 0:
                r.move_to([-0.06, 0.0, 0.48], 1, yaw=0.0, tol=0.02, label="lookout")
                nb = self.locate_button()
                if nb is not None:
                    B = nb
            if B is None:
                raise RuntimeError("button not found")
            bx, by, bz = float(B[0]), float(B[1]), float(B[2])
            self.log("press attempt %d at %.3f %.3f top %.3f" % (attempt, bx, by, bz))
            r.move_to([bx, by, max(bz + 0.07, 0.10)], 1, yaw=0.0, tol=0.003, label="above-button")
            # refine with wrist view of the button (tall white object nearest expected xy)
            try:
                ws = detect_whites(r.o, "wrist")
                tall = [w for w in ws if 0.016 <= w["zmax"] < 0.07 and np.linalg.norm(w["top"][:2] - [bx, by]) < 0.06]
                if tall:
                    w = max(tall, key=lambda w: w["n"])
                    self.log("wrist button top %s z %.3f" % (np.round(w["top"], 3).tolist(), w["zmax"]))
                    bx, by = float(w["top"][0]), float(w["top"][1])
                    r.move_to([bx, by, max(bz + 0.07, 0.10)], 1, yaw=0.0, tol=0.003, label="above-button2")
            except Exception as ex:
                self.log("wrist button refine failed %r" % ex)
            zstop = bz - 0.03
            for i in range(30):
                r.step([[0, 0, -0.3, 0, 0, 0, 1]] * 2)
                z = r.o.pos[2]
                if z < zstop:
                    break
            self.log("press bottom z %.4f (not ended)" % r.o.pos[2])
            r.move_to([bx, by, bz + 0.08], 1, yaw=0.0, tol=0.01, label="press-retreat")
            self.button = np.array([bx, by, bz])


def main(ctx):
    t = Task(ctx)
    try:
        t.run()
        t.log("run() returned without episode end")
    except EpisodeEnded as ex:
        t.log("EpisodeEnded: %s" % ex)
    except Exception as ex:
        t.log("ERROR %r\n%s" % (ex, traceback.format_exc()))
        # keep using the episode: try remaining phases is risky; just stop.
    t.log("done steps=%d" % t.r.nsteps)

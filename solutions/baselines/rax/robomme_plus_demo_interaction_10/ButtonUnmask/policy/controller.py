"""ButtonUnmask controller v2 (live rgbd profile, plus_* tools).

Plan: detect button at step 0 -> press it fast -> return to overhead pose and track
coloured cubes in both cameras while they appear and get covered by containers ->
when the scene is static, pick the containers hiding the named cubes in order,
putting each back down except the last.
"""
import base64
import io
import json
import os
import re
import time
import traceback

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation as Rot

import percep as pc

VERSION = "v2.3"
OUT = "/workspace/output"

POS_SCALE = 0.05
ROT_SCALE = 0.5
OBS_POSE = (-0.10, 0.0, 0.50)
HOVER_Z = 0.20
GRASP_Z = 0.063
PUTDOWN_Z = 0.068
PRESS_Z = 0.020
BIN_X_BIAS = -0.006      # expert grasps ~7 mm toward -x of the detected top centre
FRONT_X_BIAS = -0.006    # front-camera cube centres read ~6 mm high in x
BUTTON_X_BIAS = -0.004
REVEAL_MIN_STEP = 95
REVEAL_QUIET = 45
REVEAL_MAX_STEP = 330
FINGER_HOLD_MIN = 0.008
FINGER_HOLD_MAX = 0.036


class EpisodeOver(Exception):
    pass


def log(*a):
    s = " ".join(str(x) for x in a)
    try:
        print(s, flush=True)
    except Exception:
        pass
    try:
        with open(os.path.join(OUT, "bu2_log.txt"), "a") as f:
            f.write(s + "\n")
    except Exception:
        pass


class Obs:
    def __init__(self, res):
        self.meta = {}
        imgs = []
        for b in res.get("content", []):
            if b.get("type") == "text" and not self.meta:
                try:
                    self.meta = json.loads(b["text"])
                except Exception:
                    self.meta = {"text": b.get("text")}
            elif b.get("type") == "image":
                imgs.append(b)
        self.images = {}
        for a in self.meta.get("attachments", []) or []:
            i = a.get("content_index", 0) - 1
            if 0 <= i < len(imgs):
                try:
                    arr = np.array(Image.open(io.BytesIO(base64.b64decode(imgs[i]["data"]))))
                except Exception:
                    continue
                self.images[(a.get("camera"), a.get("kind"))] = arr
        st = self.meta.get("state") or [0] * 8
        self.state = np.array(st, float)
        self.step_id = self.meta.get("step_id")
        tr = self.meta.get("transition") or {}
        self.ended = bool(self.meta.get("episode_ended") or tr.get("episode_ended"))
        self.task_complete = tr.get("task_complete")
        self.instruction = self.meta.get("instruction", "")
        self.cams = {}
        poses = self.meta.get("camera_poses") or {}
        intr = self.meta.get("camera_intrinsics") or {}
        for c in ("front", "wrist"):
            if c in poses and c in intr:
                try:
                    self.cams[c] = pc.Cam.from_gl_pose(poses[c], intr[c]["matrix"])
                except Exception:
                    pass
        self._P = {}

    def rgb(self, cam):
        im = self.images.get((cam, "rgb"))
        if im is not None and im.ndim == 3:
            im = im[..., :3]
        return im

    def depth(self, cam):
        d = self.images.get((cam, "depth"))
        if d is None:
            return None
        d = d.astype(float)
        if d.ndim == 3:
            d = d[..., 0]
        mpu = 0.001
        try:
            mpu = float(self.meta["depth"][cam].get("meters_per_unit", 0.001))
        except Exception:
            pass
        return d * mpu

    def P(self, cam):
        if cam not in self._P:
            d = self.depth(cam)
            if d is None or cam not in self.cams:
                self._P[cam] = None
            else:
                P = self.cams[cam].world(d)
                P[d <= 0] = np.nan
                self._P[cam] = P
        return self._P[cam]

    @property
    def pos(self):
        return self.state[:3]

    @property
    def R(self):
        return Rot.from_rotvec(self.state[3:6]).as_matrix()

    @property
    def yaw(self):
        R = self.R
        return float(np.arctan2(R[1, 0], R[0, 0]))

    @property
    def fingers(self):
        return float(np.mean(self.state[6:8]))


def down_R(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]]) @ np.diag([1., -1., -1.])


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class Robot:
    def __init__(self, ctx):
        self.ctx = ctx
        self.obs = None
        self.hooks = []
        self.nsteps = 0
        self.t0 = time.time()

    def _call(self, tool, **kw):
        try:
            res = self.ctx.call(tool, **kw)
        except RuntimeError as e:
            if "ended" in str(e).lower():
                raise EpisodeOver(str(e))
            raise
        return res

    def observe(self):
        o = Obs(self._call("plus_observe"))
        self.obs = o
        if o.ended:
            raise EpisodeOver("ended")
        return o

    def step(self, row):
        row = [float(np.clip(v, -1, 1)) for v in row]
        o = Obs(self._call("plus_step", actions=[row]))
        if not o.images and self.obs is not None:
            o.images = self.obs.images  # keep last images if none returned
        self.obs = o
        self.nsteps += 1
        for h in self.hooks:
            try:
                h(o)
            except Exception as e:
                log("hook error", repr(e))
        if o.ended:
            raise EpisodeOver("ended tc=%s" % o.task_complete)
        return o

    def action_to(self, target, yaw, grip, vmax=1.0, wmax=1.0):
        o = self.obs
        d = (np.asarray(target, float) - o.pos) / POS_SCALE
        n = np.linalg.norm(d)
        if n > vmax:
            d = d * (vmax / n)
        Rerr = down_R(yaw) @ o.R.T
        rv = Rot.from_matrix(Rerr).as_rotvec() / ROT_SCALE
        rn = np.linalg.norm(rv)
        if rn > wmax:
            rv = rv * (wmax / rn)
        return list(d) + list(rv) + [grip]

    def move(self, target, yaw=None, grip=-1.0, vmax=1.0, tol=0.004, ytol=0.02,
             max_steps=60, wmax=1.0, settle=0):
        if yaw is None:
            yaw = self.obs.yaw
        best = 1e9
        stall = 0
        for k in range(max_steps):
            o = self.obs
            err = np.linalg.norm(np.asarray(target) - o.pos)
            yerr = abs(Rot.from_matrix(down_R(yaw) @ o.R.T).magnitude())
            if err < tol and yerr < ytol:
                break
            if err < best - 0.0005:
                best = err
                stall = 0
            else:
                stall += 1
                if stall > 12:
                    log("move stall", np.round(target, 3), "err", round(err, 4))
                    break
            self.step(self.action_to(target, yaw, grip, vmax, wmax))
        for _ in range(settle):
            self.step(self.action_to(target, yaw, grip, vmax, wmax))
        return np.linalg.norm(np.asarray(target) - self.obs.pos)

    def hold(self, n, grip=-1.0):
        o = self.obs
        tgt = o.pos.copy()
        yaw = o.yaw
        for _ in range(n):
            self.step(self.action_to(tgt, yaw, grip, 0.3))


# ---------------------------------------------------------------- instruction
COLOR_WORDS = ("red", "green", "blue", "yellow", "orange", "purple", "pink", "cyan")


def parse_targets(instr):
    s = instr.lower()
    out = []
    for m in re.finditer(r"(all\s+(?:the\s+)?containers?|the\s+one|the\s+container|the\s+containers|one|containers?)\s+(?:that\s+)?(?:hiding|hides|hide)\s+(?:the\s+|a\s+|an\s+)?(\w+)\s+cubes?", s):
        mode = "all" if m.group(1).startswith("all") else "one"
        col = m.group(2)
        if col in COLOR_WORDS:
            out.append((col, mode))
    if not out:
        for c in re.findall(r"\b(" + "|".join(COLOR_WORDS) + r")\b", s):
            out.append((c, "one"))
    return out


# ---------------------------------------------------------------- tracking
class Tracker:
    def __init__(self, button_xy):
        self.dets = []  # (step, cam, color, x, y, npix)
        self.button = button_xy
        self.last_change = 0
        self.prev_sig = None
        self.active = True
        self.at_obs_pose = False

    def __call__(self, o):
        if not self.active:
            return
        sid = o.step_id or 0
        excl = [(self.button[0], self.button[1], 0.065)] if self.button else []
        seen = False
        for cam in ("front", "wrist"):
            rgb = o.rgb(cam)
            P = o.P(cam)
            if rgb is None or P is None:
                continue
            try:
                ds = pc.detect_cubes(rgb, P, exclude=excl)
            except Exception as e:
                log("detect err", repr(e))
                continue
            for (name, x, y, z, n, u, v) in ds:
                if cam == "front":
                    x += FRONT_X_BIAS
                self.dets.append((sid, cam, name, x, y, n))
                seen = True
        if seen:
            self.last_change = sid
        if self.at_obs_pose:
            P = o.P("wrist")
            if P is not None:
                z = np.nan_to_num(P[..., 2], nan=0.0)
                sig = (z > 0.02)[:185:2, ::2]
                if self.prev_sig is not None:
                    diff = int((sig ^ self.prev_sig).sum())
                    if diff > 25:
                        self.last_change = sid
                self.prev_sig = sig

    def clusters(self, color, r=0.03):
        pts = [(x, y, 3.0 if cam == "wrist" else 1.0, s) for (s, cam, c, x, y, n) in self.dets if c == color]
        cl = []
        for (x, y, w, s) in pts:
            for c in cl:
                if np.hypot(c["x"] - x, c["y"] - y) < r:
                    c["pts"].append((x, y, w))
                    W = sum(p[2] for p in c["pts"])
                    c["x"] = sum(p[0] * p[2] for p in c["pts"]) / W
                    c["y"] = sum(p[1] * p[2] for p in c["pts"]) / W
                    c["w"] = W
                    c["last"] = max(c["last"], s)
                    break
            else:
                cl.append({"x": x, "y": y, "w": w, "pts": [(x, y, w)], "last": s, "color": color})
        out = []
        for c in cl:
            ws = [p for p in c["pts"] if p[2] > 1.5]
            use = ws if len(ws) >= 2 else c["pts"]
            c["x"] = float(np.median([p[0] for p in use]))
            c["y"] = float(np.median([p[1] for p in use]))
            c["n_wrist"] = len(ws)
            out.append(c)
        out.sort(key=lambda c: -c["w"])
        return out


# ---------------------------------------------------------------- controller
def finger_clearance(P, cx, cy, yaw, top_z):
    """Count elevated points (other objects) in the two finger sweep zones for grasp yaw."""
    if P is None:
        return 0
    ax = np.array([np.sin(yaw), -np.cos(yaw)])   # finger closing axis
    lat = np.array([np.cos(yaw), np.sin(yaw)])
    d = P[..., :2] - np.array([cx, cy])
    a = np.abs(d @ ax)
    l = np.abs(d @ lat)
    z = P[..., 2]
    m = (a > 0.036) & (a < 0.066) & (l < 0.016) & (z > 0.03) & (z < top_z + 0.05)
    return int(np.nansum(m))


def choose_yaw(P, cx, cy, a, top_z=0.074):
    """a in [-pi/4, pi/4): default (expert) yaw; switch to a+-pi/2 only if clearly clearer."""
    alt = a + np.pi / 2 if a < 0 else a - np.pi / 2
    c0 = finger_clearance(P, cx, cy, a, top_z)
    c1 = finger_clearance(P, cx, cy, alt, top_z)
    if c0 > 30 and c1 < c0 / 3.0 and abs(alt) < 1.9:
        return alt, (c0, c1, "alt")
    return a, (c0, c1, "default")


class Controller:
    def __init__(self, ctx):
        self.rb = Robot(ctx)
        self.button = None
        self.tracker = None
        self.obstacles = []
        self.targets = []
        self.picked = []

    def save(self, name, o=None):
        o = o or self.rb.obs
        try:
            ims = [o.rgb(c) for c in ("front", "wrist") if o.rgb(c) is not None]
            if ims:
                Image.fromarray(np.concatenate(ims, 1)).save(os.path.join(OUT, "bu2_%s.png" % name))
        except Exception:
            pass

    def init(self):
        o = self.rb.observe()
        self.instr = o.instruction
        self.targets = parse_targets(self.instr)
        log("VERSION", VERSION, "instr:", self.instr, "targets:", self.targets)
        self.save("start")
        b = None
        for cam in ("wrist", "front"):
            P = o.P(cam)
            if P is None:
                continue
            try:
                b = pc.detect_button(o.rgb(cam), P, gripper_v=185 if cam == "wrist" else 256)
            except Exception as e:
                log("button err", repr(e))
            if b is not None:
                log("button via", cam, np.round(b, 4))
                break
            try:
                self.obstacles = pc.tall_obstacles(o.P("wrist"))
            except Exception:
                pass
        try:
            self.obstacles = pc.tall_obstacles(o.P("wrist"))
        except Exception:
            pass
        log("obstacles", self.obstacles)
        if b is None:
            b = (-0.18, 0.0, 0.034)
            log("button fallback")
        self.button = (b[0] + BUTTON_X_BIAS, b[1])
        self.tracker = Tracker(self.button)
        self.rb.hooks.append(self.tracker)
        self.tracker(o)

    def press(self):
        bx, by = self.button
        rb = self.rb
        rb.move((bx, by, 0.10), yaw=0.0, grip=1.0, vmax=1.0, tol=0.012, max_steps=30)
        rb.move((bx, by, 0.05), yaw=0.0, grip=1.0, vmax=0.6, tol=0.006, max_steps=15)
        # descend until blocked by the button (z stops decreasing) or reach PRESS_Z
        low = 1.0
        blocked = 0
        for _ in range(20):
            rb.step(rb.action_to((bx, by, PRESS_Z), 0.0, 1.0, 0.3))
            z = rb.obs.pos[2]
            if z < low - 0.001:
                low = z
                blocked = 0
            else:
                blocked += 1
            if (z < 0.032 and blocked >= 3) or z <= PRESS_Z + 0.002:
                break
        rb.hold(2, grip=1.0)
        log("pressed at", np.round(rb.obs.pos, 4), "step", rb.obs.step_id)
        self.save("press")
        rb.move((bx, by, 0.12), yaw=0.0, grip=-1.0, vmax=1.0, tol=0.015, max_steps=15)
        rb.move(OBS_POSE, yaw=0.0, grip=-1.0, vmax=1.0, tol=0.01, max_steps=30)

    def watch_reveal(self):
        rb = self.rb
        tr = self.tracker
        tr.at_obs_pose = True
        tgt = np.array(OBS_POSE)
        while True:
            sid = rb.obs.step_id or 0
            if sid >= REVEAL_MIN_STEP and sid - tr.last_change >= REVEAL_QUIET:
                break
            if sid >= REVEAL_MAX_STEP:
                log("reveal max step reached")
                break
            rb.step(rb.action_to(tgt, 0.0, -1.0, 0.5))
        tr.at_obs_pose = False
        log("reveal done at step", rb.obs.step_id, "last change", tr.last_change, "dets", len(tr.dets))
        self.save("reveal_end")
        self.scene = rb.obs

    def plan(self):
        tr = self.tracker
        plan = []
        for (color, mode) in self.targets:
            cl = [c for c in tr.clusters(color) if c["w"] >= 4]
            log("clusters", color, [(round(c["x"], 3), round(c["y"], 3), c["w"], c["n_wrist"], c["last"]) for c in cl])
            if not cl:
                log("no cube found for", color)
                continue
            P = self.scene.P("wrist")
            for c in cl:
                c["bin"] = None
                if P is not None:
                    try:
                        r = pc.bin_near(P, c["x"], c["y"], r=0.04, rgb=self.scene.rgb("wrist"))
                    except Exception:
                        r = None
                    if r is not None and np.hypot(r[0] - c["x"], r[1] - c["y"]) < 0.035:
                        c["bin"] = r
            withbin = [c for c in cl if c["bin"] is not None]
            log("  with bin", [(round(c["x"], 3), round(c["y"], 3), c["w"]) for c in withbin])
            if withbin:
                cl = withbin
            # merge clusters that resolve to the same container
            uniq = []
            for c in cl:
                if c["bin"] is not None and any(u["bin"] is not None and np.hypot(u["bin"][0] - c["bin"][0], u["bin"][1] - c["bin"][1]) < 0.025 for u in uniq):
                    continue
                uniq.append(c)
            cl = uniq
            if mode == "one":
                sel = cl[:1]
            else:
                wmax = cl[0]["w"]
                sel = [c for c in cl if c["w"] >= max(4, 0.12 * wmax)]
            for c in sel:
                plan.append({"color": color, "x": c["x"], "y": c["y"]})
        # refine each with bins in overhead scene
        P = self.scene.P("wrist")
        for p in plan:
            r = None
            if P is not None:
                try:
                    r = pc.bin_near(P, p["x"], p["y"], r=0.04, rgb=self.scene.rgb("wrist"))
                except Exception as e:
                    log("bin_near err", repr(e))
            if r is not None and np.hypot(r[0] - p["x"], r[1] - p["y"]) < 0.035:
                p["bx"], p["by"], p["yaw"] = r[0], r[1], r[3]
            else:
                p["bx"], p["by"], p["yaw"] = p["x"], p["y"], None
            log("plan", p)
        # order 'all' groups nearest-first is unnecessary; keep instruction order
        self.plan_list = plan

    def localize(self, x, y):
        o = self.rb.obs
        P = o.P("wrist")
        if P is None:
            return None
        try:
            return pc.bin_near(P, x, y, r=0.04, rgb=o.rgb("wrist"))
        except Exception as e:
            log("localize err", repr(e))
            return None

    def pick(self, p, last, idx):
        rb = self.rb
        x, y = p["bx"], p["by"]
        yaw = p["yaw"] if p["yaw"] is not None else 0.0
        for attempt in range(3):
            rb.move((x + BIN_X_BIAS, y, HOVER_Z), yaw=yaw, grip=-1.0, vmax=1.0, tol=0.008, max_steps=40)
            rb.hold(2)
            r = self.localize(x, y)
            if r is not None:
                x, y, yaw = r[0], r[1], r[3]
                rb.move((x + BIN_X_BIAS, y, HOVER_Z), yaw=yaw, grip=-1.0, vmax=0.5, tol=0.004, max_steps=25)
                rb.hold(2)
                r2 = self.localize(x, y)
                if r2 is not None and np.hypot(r2[0] - x, r2[1] - y) < 0.02:
                    x, y, yaw = r2[0], r2[1], r2[3]
            ych, info = choose_yaw(rb.obs.P("wrist"), x, y, yaw)
            if attempt == 1:
                ych = ych + np.pi / 2 if ych < 0 else ych - np.pi / 2
                info = info + ("retry-flip",)
            if abs(ych - yaw) > 0.1:
                rb.move((x + BIN_X_BIAS, y, HOVER_Z), yaw=ych, grip=-1.0, vmax=0.5, tol=0.006, max_steps=25)
            yaw = ych
            log("  yaw choice", round(yaw, 3), info)
            log("pick", idx, p["color"], "step", rb.obs.step_id, "attempt", attempt, "bin", np.round([x, y, yaw], 4), "det", r is not None)
            self.save("hover%d_%d" % (idx, attempt))
            gx, gy = x + BIN_X_BIAS, y
            rb.move((gx, gy, 0.11), yaw=yaw, grip=-1.0, vmax=0.6, tol=0.004, max_steps=25)
            rb.move((gx, gy, GRASP_Z), yaw=yaw, grip=-1.0, vmax=0.3, tol=0.003, max_steps=25)
            for _ in range(8):
                rb.step(rb.action_to((gx, gy, GRASP_Z), yaw, 1.0, 0.2))
            f = rb.obs.fingers
            log("closed fingers", round(f, 4), "pos", np.round(rb.obs.pos, 4))
            if f < FINGER_HOLD_MIN or f > FINGER_HOLD_MAX:
                log("grasp miss")
                rb.move((gx, gy, 0.12), yaw=yaw, grip=-1.0, vmax=0.6, tol=0.01, max_steps=20)
                continue
            rb.move((gx, gy, HOVER_Z), yaw=yaw, grip=1.0, vmax=0.6, tol=0.006, max_steps=30)
            f = rb.obs.fingers
            log("lifted fingers", round(f, 4), "pos", np.round(rb.obs.pos, 4), "step", rb.obs.step_id)
            self.save("lift%d_%d" % (idx, attempt))
            if f < FINGER_HOLD_MIN:
                log("dropped during lift")
                continue
            if not last:
                rb.hold(3, grip=1.0)
                rb.move((gx, gy, PUTDOWN_Z), yaw=yaw, grip=1.0, vmax=0.5, tol=0.004, max_steps=30)
                for _ in range(6):
                    rb.step(rb.action_to((gx, gy, PUTDOWN_Z), yaw, -1.0, 0.2))
                rb.move((gx, gy, 0.15), yaw=yaw, grip=-1.0, vmax=0.8, tol=0.01, max_steps=20)
            else:
                rb.hold(10, grip=1.0)
            return True
        return False

    def run(self):
        self.init()
        self.press()
        self.watch_reveal()
        self.plan()
        self.tracker.active = False
        n = len(self.plan_list)
        for i, p in enumerate(self.plan_list):
            ok = self.pick(p, last=(i == n - 1), idx=i)
            log("pick result", i, ok)
        # wait a bit for task completion
        for _ in range(20):
            self.rb.hold(1, grip=1.0)


def main(ctx):
    os.makedirs(OUT, exist_ok=True)
    c = Controller(ctx)
    try:
        c.run()
    except EpisodeOver as e:
        log("episode over:", e)
    except Exception as e:
        log("ERROR", repr(e), traceback.format_exc())
    log("done; steps", c.rb.nsteps, "wall", round(time.time() - c.rb.t0, 1))

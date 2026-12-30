"""BinFill controller: put N cubes of given colours into the bin, then press the button.

Transition table (each step re-perceives; failures fall back to SCAN):
  INIT   -> SCAN
  SCAN   -> (all counts met) BUTTON | (target found) INSPECT | (none visible) WAIT -> SCAN
  INSPECT-> (refined) GRASP | (lost) SCAN
  GRASP  -> (holding) CARRY | (miss / blocked) SCAN (attempt counter per target, cap)
  CARRY  -> (holding at bin) RELEASE | (dropped) SCAN
  RELEASE-> count++ -> SCAN
  BUTTON -> inspect, press, lift -> (episode ended) DONE | retry (max 3) -> DONE
The main loop never raises; it returns when the episode ends or steps are exhausted.
"""
import math
import os
import re
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import geom as G          # noqa: E402
import percep as P        # noqa: E402
import obsio as IO        # noqa: E402

VERSION = "binfill-v1"

# ---------------------------------------------------------------- tunables (derived from 25 demos)
HOME = np.array([-0.0605, 0.0, 0.5211])      # identical in all demos
POS_SCALE = 0.05                              # action -> metres
ROT_SCALE = 0.5                               # action -> radians
VMAX_FREE = 0.03                              # m/step in free space (expert peaks ~0.02)
VMAX_CARRY = 0.022                            # m/step while holding a cube
VMAX_NEAR = 0.012                             # m/step near objects
CUBE_TOP_Z = 0.04                             # cube 4 cm, on table z=0
GRASP_Z = 0.019                               # expert tcp z at grasp (0.017-0.026)
PREGRASP_Z = 0.10
CARRY_Z = 0.20                                # expert releases at z~0.2
INSPECT_TCP_Z = 0.14                          # camera ~0.207 m high
SCAN_POSE = np.array([-0.06, 0.0, 0.45])
BIN_RIM_Z = 0.051
BIN_EXCL_R = 0.062                            # detections closer than this to bin centre are inside bin
BUTTON_TOP_Z = 0.030
BUTTON_BASE_Z = 0.016
EXPERT_XY_OFFSET = np.array([-0.007, 0.0])    # tcp - perceived centre in demos (grasps, bin, button)
FINGER_HALF_SPAN = 0.047                      # finger centre offset from tcp when open (approx)
HOLD_RATIO = (0.22, 0.85)                     # fingers/open when holding a cube (0.0183/0.04 = 0.46)
MAX_GRASP_ATTEMPTS = 3

NUMBERS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
           "nine": 9, "ten": 10, "a": 1, "an": 1, "single": 1}


def parse_goal(text):
    goal = {}
    if not text:
        return goal
    t = text.lower()
    for m in re.finditer(r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten|a|an|single)\s+(red|green|blue)\s+cubes?", t):
        n = int(m.group(1)) if m.group(1).isdigit() else NUMBERS[m.group(1)]
        goal[m.group(2)] = goal.get(m.group(2), 0) + n
    return goal


class EpisodeOver(Exception):
    pass


class Robot:
    def __init__(self, ctx, log):
        self.ctx = ctx
        self.log = log
        self.mask_open = np.load(os.path.join(HERE, "mask_open.npy"))
        self.mask_closed = np.load(os.path.join(HERE, "mask_closed.npy"))
        self.pos_offset = np.zeros(3)
        self.orient_mode = "auto"      # auto | unknown
        self.yaw_est = 0.0
        self.f_open = 0.04
        self.ended = False
        self.task_complete = False
        self.remaining = None
        self.steps_sent = 0
        self.state = None
        self.imgs = {}
        self.step_id = None
        self.instruction = None
        self.n_obs = 0
        self.grip_cmd = -1.0
        self.tf = {"front": "id", "wrist": "id"}
        self.dead_reckon = False
        self.M_inv = np.eye(3)        # world displacement -> action (translation), from self-test
        self.rot_mode = "world"       # or "tool"
        self.trans_mode = "world"     # or "tool"
        self.dr_pos = HOME.copy()
        self.dr_yaw = 0.0
        self.raw = {}

    # ------------------------------------------------------------ io
    def _absorb(self, reply, need_images):
        objs, texts = IO.text_json(reply)
        e = IO.find_bool(objs, "episode_ended")
        if e is None:
            e = IO.find_bool(objs, "done")
        if e:
            self.ended = True
        tc = IO.find_bool(objs, "task_complete")
        if tc is None:
            tc = IO.find_bool(objs, "success")
        if tc:
            self.task_complete = True
        r = IO.find_remaining(objs)
        if r is not None and not getattr(self, "ignore_remaining", False):
            self.remaining = r
        st = IO.find_state(objs)
        if st is not None:
            self.state = st
        sid = IO.find_step_id(objs)
        if sid is not None:
            self.step_id = sid
        ins = IO.find_instruction(objs, texts)
        if ins and not self.instruction:
            self.instruction = ins
        ims = IO.classify_images(reply, objs, self.mask_open)
        if ims:
            for k, v in ims.items():
                if k in ("front", "wrist"):
                    if v.shape[0] != 256 or v.shape[1] != 256:
                        from PIL import Image as _I
                        v = np.asarray(_I.fromarray(v).resize((256, 256)))
                    self.raw[k] = v
                    self.imgs[k] = apply_tf(v, self.tf[k])
        return objs, texts, st, ims

    def observe(self):
        reply = self.ctx.call("robomme_observe")
        objs, texts, st, ims = self._absorb(reply, True)
        self.n_obs += 1
        if self.n_obs <= 1:
            t0 = texts[0] if texts else ""
            self.log("first observe text (truncated): " + t0[:1500].replace("\n", " "))
            self.log("images found: %s ; state src=%s" % (
                {k: getattr(v, "shape", None) for k, v in ims.items()}, (st or {}).get("src")))
        if st is None:
            if not self.dead_reckon:
                self.log("WARN no state found in observation; dead reckoning from demo home")
            self.dead_reckon = True
            self._dr_state()
            st = self.state
        return st

    def _dr_state(self):
        hold = 0.0183 if self.grip_cmd > 0 else 0.04
        self.state = {"pos": list(self.dr_pos), "orient": list(G.mat_to_rotvec(G.down_yaw_mat(self.dr_yaw))),
                      "fingers": [hold, hold], "src": "dead-reckoning"}

    def status(self):
        try:
            reply = self.ctx.call("robomme_status")
            objs, texts = IO.text_json(reply)
            r = IO.find_remaining(objs)
            if r is not None and not getattr(self, "ignore_remaining", False):
                self.remaining = r
            e = IO.find_bool(objs, "episode_ended")
            if e:
                self.ended = True
            return texts[0] if texts else ""
        except Exception as ex:  # noqa
            return "status error %s" % ex

    def send(self, rows, fresh_images=False):
        if self.ended:
            raise EpisodeOver()
        rows = [[float(max(-1.0, min(1.0, x))) for x in r] for r in rows]
        if self.remaining is not None:
            if self.remaining <= 0:
                self.ended = True
                raise EpisodeOver()
            rows = rows[:max(1, self.remaining)]
        reply = self.ctx.call("robomme_step", actions=rows)
        self.steps_sent += len(rows)
        for r in rows:
            self.dr_pos = self.dr_pos + np.array(r[:3]) * POS_SCALE
            self.dr_yaw += r[5] * ROT_SCALE
        if self.remaining is not None:
            self.remaining -= len(rows)
        objs, texts, st, ims = self._absorb(reply, False)
        if self.orient_mode == "unknown":
            self.yaw_est += sum(r[5] for r in rows) * ROT_SCALE
        if self.ended:
            raise EpisodeOver()
        if self.dead_reckon:
            self._dr_state()
        if (st is None and not self.dead_reckon) or fresh_images or not ims:
            self.observe()
        if self.ended:
            raise EpisodeOver()

    # ------------------------------------------------------------ state helpers
    def pos(self):
        return np.array(self.state["pos"], float) - self.pos_offset

    def R(self):
        if self.orient_mode == "unknown":
            return G.down_yaw_mat(self.yaw_est)
        return G.orient_to_mat(self.state["orient"])

    def yaw(self):
        return G.yaw_of(self.R())

    def finger_ratio(self):
        f = self.state.get("fingers") or [self.f_open, self.f_open]
        return float(np.mean(np.abs(f))) / max(self.f_open, 1e-6)

    def calibrate(self):
        st = self.observe()
        p = np.array(st["pos"], float)
        d = p - HOME
        if np.linalg.norm(d) > 0.03:
            # Not at the demo home: if it looks like a constant frame offset (e.g. base frame), remove it.
            if abs(p[2] - HOME[2]) < 0.05:
                self.pos_offset = d
                self.log("WARN state position differs from demo home by %s; using as frame offset" % np.round(d, 3))
            else:
                self.log("WARN state position %s far from demo home; no offset applied" % np.round(p, 3))
        R1 = G.rotvec_to_mat(st["orient"])
        R2 = G.euler_xyz_to_mat(st["orient"])
        if min(R1[2, 2], R2[2, 2]) > -0.9:
            self.orient_mode = "unknown"
            self.log("WARN orientation %s not interpretable as tool-down; open-loop yaw" % np.round(st["orient"], 3))
        if self.remaining is not None and self.remaining < 150:
            self.log("WARN parsed remaining=%s implausibly small; ignoring step budget" % self.remaining)
            self.remaining = None
            self.ignore_remaining = True
        f = st.get("fingers")
        if f:
            fo = float(np.mean(np.abs(f)))
            if fo > 1e-3:
                self.f_open = fo
        self.log("calib pos=%s orient=%s fingers=%s f_open=%.4f mode=%s remaining=%s" % (
            np.round(p, 4), np.round(st["orient"], 3), st.get("fingers"), self.f_open, self.orient_mode, self.remaining))

    # ------------------------------------------------------------ motion
    def trans_cmd(self, d):
        if self.trans_mode == "tool":
            return self.R().T @ d
        return self.M_inv @ d

    def rot_cmd(self, w):
        """World-frame rotation vector -> commanded rotation vector."""
        if self.rot_mode == "tool" and self.orient_mode != "unknown":
            return self.R().T @ w
        if self.rot_mode == "tool":
            return np.array([w[0], -w[1], -w[2]])
        return w

    def self_test(self):
        """Measure response to small translations/rotation; adapt if frames differ from the docs."""
        if self.dead_reckon:
            return
        cols = []
        amp = 0.3
        for i, sgn in ((0, 1), (1, 1), (2, -1)):
            p0 = self.pos().copy()
            row = [0.0] * 7
            row[i] = sgn * amp
            row[6] = -1.0
            self.send([list(row), list(row)])
            self.hold(1, -1.0)
            d = self.pos() - p0
            back = [0.0] * 7
            back[i] = -sgn * amp
            back[6] = -1.0
            self.send([list(back), list(back)])
            cols.append(d * sgn / (2 * amp * POS_SCALE))
        M = np.array(cols).T     # column i = response of world displacement to unit action i
        self.log("self-test translation response M=%s" % np.round(M, 2).tolist())
        ok = all(M[i, i] > 0.3 for i in range(3)) and np.max(np.abs(M - np.diag(np.diag(M)))) < 0.3
        if not ok and np.min(np.max(np.abs(M), 0)) > 0.3:
            Pm = np.zeros((3, 3))
            for j in range(3):
                i = int(np.argmax(np.abs(M[:, j])))
                Pm[i, j] = np.sign(M[i, j])
            if np.allclose(Pm, np.diag([1.0, -1.0, -1.0])):
                self.trans_mode = "tool"
                self.log("WARN translation deltas behave tool-frame; converting with R^T")
            elif abs(np.linalg.det(Pm)) > 0.5:
                self.M_inv = np.linalg.inv(Pm)
                self.log("WARN translation frame differs; using signed permutation %s" % Pm.tolist())
        elif not ok:
            self.log("WARN translation self-test inconclusive; keeping identity")
        # yaw test
        if self.orient_mode == "unknown":
            return
        y0 = self.yaw()
        self.send([[0, 0, 0, 0, 0, 0.3, -1.0]] * 2)
        self.hold(1, -1.0)
        dy = G.wrap(self.yaw() - y0)
        self.log("self-test yaw response %.3f rad for +0.3 rad cmd" % dy)
        if dy < -0.08:
            self.rot_mode = "tool"
            self.log("WARN rotation deltas behave tool-frame; converting")
        elif abs(dy) < 0.03:
            self.log("WARN yaw response tiny; orientation feedback may be wrong")
        # return to yaw 0 / tool down
        self.move_to(self.pos(), yaw=0.0, grip=-1.0, tol=0.01, max_calls=8, stall_check=False)

    def rot_err(self, yaw):
        if self.orient_mode == "unknown":
            return np.array([0, 0, G.wrap(yaw - self.yaw_est)])
        Rd = G.down_yaw_mat(yaw)
        return G.mat_to_rotvec(Rd @ self.R().T)

    def move_to(self, target, yaw=None, grip=None, tol=0.004, vmax=VMAX_FREE, max_calls=40,
                rot_tol=0.04, stall_check=True):
        """Closed-loop Cartesian move. Returns (ok, why)."""
        target = np.asarray(target, float)
        if grip is None:
            grip = self.grip_cmd
        self.grip_cmd = grip
        if yaw is None:
            yaw = self.yaw()
        best = 1e9
        no_prog = 0
        for _ in range(max_calls):
            p = self.pos()
            e = target - p
            er = self.rot_err(yaw)
            dist = float(np.linalg.norm(e))
            rerr = float(np.linalg.norm(er))
            if dist < tol and rerr < rot_tol:
                return True, "reached"
            if stall_check:
                if dist < best - 0.0015:
                    best = dist
                    no_prog = 0
                else:
                    no_prog += 1
                    if no_prog >= 4 and rerr < 0.1:
                        return False, "stall at %.3f m" % dist
            n = int(math.ceil(max(dist / vmax, rerr / 0.25, 1e-9)))
            n = max(1, min(n, 4))
            rows = []
            for i in range(n):
                dp = e / n
                if dist < 0.02:
                    dp = e * 0.9
                drot = self.rot_cmd(er / n)
                da = self.trans_cmd(dp)
                rows.append([da[0] / POS_SCALE, da[1] / POS_SCALE, da[2] / POS_SCALE,
                             drot[0] / ROT_SCALE, drot[1] / ROT_SCALE, drot[2] / ROT_SCALE, grip])
                if dist < 0.02:
                    break
            self.send(rows)
        return False, "max_calls"

    def hold(self, n, grip, dz=0.0, yaw=None):
        """n steps without translation (keeps orientation), with gripper command."""
        self.grip_cmd = grip
        rows = []
        er = self.rot_err(yaw if yaw is not None else self.yaw()) if self.state else np.zeros(3)
        dzv = self.trans_cmd(np.array([0.0, 0.0, dz]))
        for i in range(n):
            d = self.rot_cmd(er / max(n, 1)) if i == 0 else np.zeros(3)
            rows.append([dzv[0], dzv[1], dzv[2], d[0] / ROT_SCALE, d[1] / ROT_SCALE, d[2] / ROT_SCALE, grip])
        self.send(rows)

    # ------------------------------------------------------------ cameras
    def wrist_pose(self):
        return G.wrist_cam_pose(self.pos(), self.R())


# ==================================================================== perception wrappers
def apply_tf(a, tf):
    if tf == "rot180":
        return np.ascontiguousarray(a[::-1, ::-1])
    if tf == "flipud":
        return np.ascontiguousarray(a[::-1])
    if tf == "fliplr":
        return np.ascontiguousarray(a[:, ::-1])
    return a


def detect_cubes_front(rgb):
    out = []
    if rgb is None:
        return out
    H = P.hsv(rgb)
    FR, Fc = G.front_cam_pose()
    excl = np.zeros(H.shape[:2], bool)
    excl[:22] = True
    for col in P.COLORS:
        for b in P.blobs(P.color_mask(H, col) & ~excl, min_area=6):
            xs, ys = P.top_face(None, b, H)
            u, v = float(np.mean(xs)), float(np.mean(ys))
            Pw = G.pix_to_plane(u, v, G.FRONT_K, FR, Fc, CUBE_TOP_Z)
            if Pw is None:
                continue
            n_est = max(1, int(round(b["area"] / 140.0))) if b["area"] > 260 else 1
            out.append({"color": col, "xy": Pw[:2], "area": b["area"], "src": "front", "multi": n_est})
    return out


def detect_cubes_wrist(rgb, Rc, c, mask):
    out = []
    if rgb is None:
        return out
    H = P.hsv(rgb)
    for col in P.COLORS:
        for b in P.blobs(P.color_mask(H, col) & ~mask, min_area=4):
            xs, ys = P.top_face(None, b, H)
            u, v = float(np.mean(xs)), float(np.mean(ys))
            Pw = G.pix_to_plane(u, v, G.WRIST_K, Rc, c, CUBE_TOP_Z)
            if Pw is None:
                continue
            out.append({"color": col, "xy": Pw[:2], "area": b["area"], "src": "wrist"})
    return out


def detect_bin(H, K, Rc, c, excl):
    r, bb = P.bin_rim_pixels(H, excl)
    if r is None:
        if bb is None:
            return None
        Pw = G.pix_to_plane(bb["u"], bb["v"], K, Rc, c, 0.0)
        return None if Pw is None else {"xy": Pw[:2], "n": 0, "yaw": 0.0}
    pts = [G.pix_to_plane(u, v, K, Rc, c, BIN_RIM_Z) for u, v in zip(*r)]
    pts = np.array([p[:2] for p in pts if p is not None])
    if len(pts) < 10:
        return None
    yaw = 0.0
    try:
        import cv2
        rect = cv2.minAreaRect((pts * 1000).astype(np.float32))
        yaw = math.radians(rect[2])
    except Exception:
        pass
    return {"xy": pts.mean(0), "n": len(pts), "yaw": yaw}


def detect_button(H, K, Rc, c, excl):
    d = P.button_detect(H, excl)
    if d is None:
        return None
    b = d["blob"]
    pts = [G.pix_to_plane(u, v, K, Rc, c, BUTTON_BASE_Z) for u, v in zip(b["xs"], b["ys"])]
    pts = np.array([p[:2] for p in pts if p is not None])
    if len(pts) < 5:
        return None
    return {"xy": pts.mean(0), "n": len(pts)}


def merge_dets(primary, secondary, r=0.03):
    out = list(primary)
    for d in secondary:
        if all(np.linalg.norm(d["xy"] - e["xy"]) > r for e in out):
            out.append(d)
    return out


def in_workspace(xy):
    return -0.36 < xy[0] < 0.25 and -0.33 < xy[1] < 0.33


# ==================================================================== controller
class BinFill:
    def __init__(self, ctx):
        self.t0 = time.time()
        os.makedirs("/workspace/output", exist_ok=True)
        self.logf = open("/workspace/output/binfill_log.txt", "a")
        self.rb = Robot(ctx, self.log)
        self.goal = {}
        self.count = {}
        self.bin = None
        self.button = None
        self.fail_spots = []      # (xy, n) grasp failures
        self.events = []

    def log(self, msg):
        line = "[%s t=%.1f steps=%s rem=%s] %s" % (VERSION, time.time() - self.t0,
                                                 getattr(getattr(self, "rb", None), "steps_sent", "?"),
                                                 getattr(getattr(self, "rb", None), "remaining", "?"), msg)
        try:
            print(line, flush=True)
        except Exception:
            pass
        try:
            self.logf.write(line + "\n")
            self.logf.flush()
        except Exception:
            pass

    # ------------------------------------------------------------ helpers
    def needed(self):
        return {c: n - self.count.get(c, 0) for c, n in self.goal.items() if n - self.count.get(c, 0) > 0}

    def time_left(self):
        return 4300 - (time.time() - self.t0)

    def steps_left(self):
        r = self.rb.remaining
        return 10 ** 6 if r is None else r

    def scene(self, use_wrist=True):
        """Detect cubes, bin and button in current images."""
        rb = self.rb
        Rc, c = rb.wrist_pose()
        mask = rb.mask_open if rb.finger_ratio() > 0.85 else (rb.mask_open | rb.mask_closed)
        wd = []
        if use_wrist and rb.pos()[2] > 0.28 and "wrist" in rb.imgs:
            wd = detect_cubes_wrist(rb.imgs["wrist"], Rc, c, mask)
        fd = detect_cubes_front(rb.imgs.get("front"))
        dets = merge_dets(wd, fd)
        dets = [d for d in dets if in_workspace(d["xy"])]
        return dets, wd, fd

    def update_bin_button(self):
        rb = self.rb
        Rc, c = rb.wrist_pose()
        FR, Fc = G.front_cam_pose()
        fex = np.zeros((256, 256), bool)
        fex[:22] = True
        ests_bin, ests_btn = [], []
        if "front" in rb.imgs:
            Hf = P.hsv(rb.imgs["front"])
            b = detect_bin(Hf, G.FRONT_K, FR, Fc, fex)
            if b and b["n"] > 30:
                ests_bin.append(("front", b))
            bt = detect_button(Hf, G.FRONT_K, FR, Fc, fex)
            if bt:
                ests_btn.append(("front", bt))
        if "wrist" in rb.imgs and rb.pos()[2] > 0.28:
            Hw = P.hsv(rb.imgs["wrist"])
            b = detect_bin(Hw, G.WRIST_K, Rc, c, rb.mask_open | rb.mask_closed)
            if b and b["n"] > 30:
                ests_bin.append(("wrist", b))
            bt = detect_button(Hw, G.WRIST_K, Rc, c, rb.mask_open | rb.mask_closed)
            if bt:
                ests_btn.append(("wrist", bt))
        if ests_bin:
            xy = np.mean([e[1]["xy"] for e in ests_bin], 0)
            if len(ests_bin) == 2:
                dd = np.linalg.norm(ests_bin[0][1]["xy"] - ests_bin[1][1]["xy"])
                self.log("bin front/wrist disagreement %.3f m" % dd)
                if dd > 0.04:
                    xy = ests_bin[1][1]["xy"]  # prefer wrist (closer, top-down)
            if in_workspace(xy):
                self.bin = {"xy": xy, "yaw": ests_bin[0][1]["yaw"]}
        if ests_btn:
            xys = [e[1]["xy"] for e in ests_btn]
            xy = np.mean(xys, 0)
            if len(xys) == 2 and np.linalg.norm(xys[0] - xys[1]) > 0.04:
                xy = xys[0]  # front more reliable at overview (wrist may confuse fingers)
                self.log("button front/wrist disagreement %.3f" % np.linalg.norm(xys[0] - xys[1]))
            if in_workspace(xy) and (self.bin is None or np.linalg.norm(xy - self.bin["xy"]) > 0.06):
                self.button = {"xy": xy}
        self.log("bin=%s button=%s (ests bin %s btn %s)" % (
            None if self.bin is None else np.round(self.bin["xy"], 3),
            None if self.button is None else np.round(self.button["xy"], 3),
            [(s, np.round(e["xy"], 3).tolist()) for s, e in ests_bin],
            [(s, np.round(e["xy"], 3).tolist()) for s, e in ests_btn]))

    def check_image_orientation(self):
        """Front (fixed calib) and wrist (tcp + hand-eye) must agree on the bin; else try flips."""
        rb = self.rb
        if "front" not in rb.raw or "wrist" not in rb.raw:
            return
        Rc, c = rb.wrist_pose()
        FR, Fc = G.front_cam_pose()
        fex = np.zeros((256, 256), bool)
        fex[:22] = True
        wex = rb.mask_open | rb.mask_closed
        res = []
        for tf_f, tf_w in [("id", "id"), ("id", "rot180"), ("id", "flipud"), ("id", "fliplr"),
                           ("rot180", "id"), ("flipud", "id"), ("fliplr", "id"), ("rot180", "rot180")]:
            try:
                bf = detect_bin(P.hsv(apply_tf(rb.raw["front"], tf_f)), G.FRONT_K, FR, Fc,
                                apply_tf(fex, tf_f) if tf_f != "id" else fex)
                bw = detect_bin(P.hsv(apply_tf(rb.raw["wrist"], tf_w)), G.WRIST_K, Rc, c, wex)
            except Exception:
                continue
            if bf is None or bw is None or bf["n"] < 30 or bw["n"] < 30:
                d = 1.0
            else:
                d = float(np.linalg.norm(bf["xy"] - bw["xy"]))
            res.append((d, tf_f, tf_w))
            if tf_f == "id" and tf_w == "id" and d < 0.03:
                break
        if not res:
            return
        res.sort(key=lambda x: x[0])
        self.log("orientation check: %s" % [(round(d, 3), a, b) for d, a, b in res[:4]])
        ident = [r for r in res if r[1] == "id" and r[2] == "id"]
        if ident and ident[0][0] < 0.03:
            return
        if res[0][0] < 0.025 and (not ident or ident[0][0] > 0.05):
            rb.tf = {"front": res[0][1], "wrist": res[0][2]}
            for k in ("front", "wrist"):
                rb.imgs[k] = apply_tf(rb.raw[k], rb.tf[k])
            self.log("WARN applying image transforms %s" % rb.tf)

    def not_in_bin(self, dets):
        if self.bin is None:
            return dets
        return [d for d in dets if np.linalg.norm(d["xy"] - self.bin["xy"]) > BIN_EXCL_R]

    def isolation(self, d, dets):
        o = [np.linalg.norm(d["xy"] - e["xy"]) for e in dets if e is not d]
        if self.bin is not None:
            o.append(np.linalg.norm(d["xy"] - self.bin["xy"]) - 0.05)
        if self.button is not None:
            o.append(np.linalg.norm(d["xy"] - self.button["xy"]) - 0.02)
        return min(o) if o else 1.0

    def choose_target(self, dets):
        need = self.needed()
        cands = [d for d in dets if d["color"] in need]
        if not cands:
            return None
        p = self.rb.pos()[:2]
        scored = []
        for d in cands:
            iso = self.isolation(d, dets)
            fails = sum(1 for (xy, n) in self.fail_spots if np.linalg.norm(xy - d["xy"]) < 0.03)
            s = min(iso, 0.08) * 10 - 0.5 * np.linalg.norm(d["xy"] - p) - 0.6 * fails
            if fails >= MAX_GRASP_ATTEMPTS:
                s -= 5
            scored.append((s, d))
        scored.sort(key=lambda x: -x[0])
        return scored[0][1]

    # ------------------------------------------------------------ phases
    def go_scan(self):
        rb = self.rb
        p = rb.pos()
        if p[2] < 0.3:
            # rise first to avoid sweeping cubes
            rb.move_to([p[0], p[1], 0.30], yaw=0.0, grip=-1.0, tol=0.02, vmax=VMAX_FREE, max_calls=12)
        rb.move_to(SCAN_POSE, yaw=0.0, grip=-1.0, tol=0.02, vmax=VMAX_FREE, max_calls=20, rot_tol=0.08)
        rb.hold(2, -1.0)
        rb.observe()

    def inspect(self, target):
        """Hover wrist camera above target; return refined dict or None."""
        rb = self.rb
        yaw = rb.yaw()
        Rd = G.down_yaw_mat(yaw)
        cam_off = (Rd @ G.HE_T)[:2]
        tcp_xy = target["xy"] - cam_off
        p = rb.pos()
        if p[2] < INSPECT_TCP_Z - 0.03:
            rb.move_to([p[0], p[1], INSPECT_TCP_Z], yaw=yaw, tol=0.01, max_calls=8)
        ok, why = rb.move_to([tcp_xy[0], tcp_xy[1], INSPECT_TCP_Z], yaw=yaw, grip=-1.0, tol=0.005, vmax=VMAX_FREE, max_calls=25)
        rb.hold(2, -1.0)
        rb.observe()
        Rc, c = rb.wrist_pose()
        rgb = rb.imgs.get("wrist")
        if rgb is None:
            return None
        H = P.hsv(rgb)
        mask = rb.mask_open
        cam_h = c[2] - CUBE_TOP_Z
        side_px = 0.04 * G.WRIST_K[0, 0] / max(cam_h, 0.05)
        exp_area = side_px ** 2
        allc = []
        best = None
        for col in P.COLORS:
            m = P.color_mask(H, col) & ~mask
            for b in P.blobs(m, min_area=8):
                parts = split_blob(b, exp_area, side_px, m.shape)
                for part in parts:
                    xs, ys = part
                    u, v = float(np.mean(xs)), float(np.mean(ys))
                    Pw = G.pix_to_plane(u, v, G.WRIST_K, Rc, c, CUBE_TOP_Z)
                    if Pw is None:
                        continue
                    ang = None
                    ra = P.rect_angle(xs, ys)
                    if ra is not None:
                        ang = ra[0]
                    e = {"color": col, "xy": Pw[:2], "uv": (u, v), "ang_img": ang, "area": len(xs)}
                    allc.append(e)
                    if col == target["color"]:
                        dd = np.linalg.norm(Pw[:2] - target["xy"])
                        if best is None or dd < best[0]:
                            best = (dd, e)
        if best is None or best[0] > 0.06:
            self.log("inspect: target %s lost (best %s)" % (target["color"], None if best is None else round(best[0], 3)))
            return None
        e = best[1]
        # world yaw of a cube edge from image angle
        yaw_edge = None
        if e["ang_img"] is not None:
            dimg = np.array([math.cos(e["ang_img"]), math.sin(e["ang_img"]), 0.0])
            dw = Rc @ dimg
            yaw_edge = math.atan2(dw[1], dw[0])
        e["yaw_edge"] = yaw_edge
        e["others"] = [o for o in allc if o is not e]
        self.log("inspect: %s refined %s (moved %.3f) area %d/%.0f yaw_edge %s, %d others" % (
            e["color"], np.round(e["xy"], 3), best[0], e["area"], exp_area,
            None if yaw_edge is None else round(math.degrees(yaw_edge), 1), len(e["others"])))
        return e

    def grasp_yaw(self, e):
        """Pick TCP yaw (fingers close along TCP y) aligned with cube, maximising finger clearance."""
        cur = self.rb.yaw()
        base = e["yaw_edge"] if e["yaw_edge"] is not None else cur
        cands = []
        for k in range(-2, 3):
            y = G.wrap90(base) + k * math.pi / 2
            if abs(y) > math.radians(150):
                continue
            cands.append(y)
        obst = [o["xy"] for o in e["others"]]
        if self.bin is not None:
            # sample the bin outline as obstacles
            bc = self.bin["xy"]
            for a in np.linspace(0, 2 * math.pi, 16, endpoint=False):
                obst.append(bc + 0.05 * np.array([math.cos(a), math.sin(a)]))
        best = None
        for y in cands:
            ay = np.array([-math.sin(y), math.cos(y)])   # TCP y-axis (closing axis) for down_yaw_mat
            fingers = [e["xy"] + s * FINGER_HALF_SPAN * ay for s in (-1, 1)]
            clr = min([np.linalg.norm(f - o) for f in fingers for o in obst] + [1.0])
            rot = abs(G.wrap(y - cur))
            score = min(clr, 0.05) - 0.01 * rot
            if best is None or score > best[0]:
                best = (score, y, clr)
        return best[1], best[2]

    def pick(self, target):
        rb = self.rb
        e = self.inspect(target)
        if e is None:
            return False, "lost"
        # second look if we moved a lot
        if np.linalg.norm(e["xy"] - target["xy"]) > 0.02:
            e2 = self.inspect(e)
            if e2 is not None:
                e = e2
        yaw, clr = self.grasp_yaw(e)
        gxy = e["xy"] + EXPERT_XY_OFFSET
        self.log("grasp %s at %s yaw %.1f deg clearance %.3f" % (e["color"], np.round(gxy, 3), math.degrees(yaw), clr))
        ok, why = rb.move_to([gxy[0], gxy[1], PREGRASP_Z], yaw=yaw, grip=-1.0, tol=0.004, vmax=VMAX_FREE, max_calls=25)
        ok, why = rb.move_to([gxy[0], gxy[1], GRASP_Z], yaw=yaw, grip=-1.0, tol=0.004, vmax=VMAX_NEAR, max_calls=20)
        z = rb.pos()[2]
        if z > GRASP_Z + 0.015:
            self.log("descent blocked at z=%.3f (%s)" % (z, why))
            self.fail_spots.append((e["xy"], 1))
            rb.move_to([gxy[0], gxy[1], PREGRASP_Z], yaw=yaw, grip=-1.0, tol=0.01, max_calls=8)
            return False, "blocked"
        rb.hold(8, 1.0)
        fr = rb.finger_ratio()
        rb.move_to([gxy[0], gxy[1], 0.08], yaw=yaw, grip=1.0, tol=0.008, vmax=VMAX_NEAR, max_calls=10)
        fr2 = rb.finger_ratio()
        holding = HOLD_RATIO[0] < fr2 < HOLD_RATIO[1]
        self.log("closed: finger ratio %.3f -> after lift %.3f holding=%s" % (fr, fr2, holding))
        if not holding:
            self.fail_spots.append((e["xy"], 1))
            rb.hold(4, -1.0)
            return False, "miss"
        e["grasp_yaw"] = yaw
        return True, e

    def carry_and_release(self, e):
        rb = self.rb
        yaw = rb.yaw()
        p = rb.pos()
        rb.move_to([p[0], p[1], CARRY_Z], yaw=yaw, grip=1.0, tol=0.01, vmax=VMAX_FREE, max_calls=10)
        if self.bin is None:
            return False, "no bin"
        bxy = self.bin["xy"] + EXPERT_XY_OFFSET
        ok, why = rb.move_to([bxy[0], bxy[1], CARRY_Z], yaw=yaw, grip=1.0, tol=0.005, vmax=VMAX_CARRY, max_calls=30)
        fr = rb.finger_ratio()
        holding = HOLD_RATIO[0] < fr < HOLD_RATIO[1]
        err = np.linalg.norm(rb.pos()[:2] - bxy)
        self.log("at bin: err %.3f holding=%s ratio %.3f (%s)" % (err, holding, fr, why))
        if not holding:
            return False, "dropped"
        if err > 0.012:
            rb.move_to([bxy[0], bxy[1], CARRY_Z], yaw=yaw, grip=1.0, tol=0.004, vmax=VMAX_NEAR, max_calls=10)
        rb.hold(6, -1.0)
        rb.hold(3, -1.0)
        return True, "released"

    def press_button(self):
        rb = self.rb
        if self.button is None:
            self.go_scan()
            self.update_bin_button()
            if self.button is None:
                return False
        # inspect from above with wrist camera
        yaw = 0.0
        Rd = G.down_yaw_mat(yaw)
        cam_off = (Rd @ G.HE_T)[:2]
        bxy = self.button["xy"]
        p = rb.pos()
        if p[2] < 0.15:
            rb.move_to([p[0], p[1], 0.16], yaw=yaw, grip=-1.0, tol=0.01, max_calls=8)
        tcp = bxy - cam_off
        rb.move_to([tcp[0], tcp[1], 0.16], yaw=yaw, grip=-1.0, tol=0.006, vmax=VMAX_FREE, max_calls=25)
        rb.hold(2, -1.0)
        rb.observe()
        Rc, c = rb.wrist_pose()
        if "wrist" in rb.imgs:
            bt = detect_button(P.hsv(rb.imgs["wrist"]), G.WRIST_K, Rc, c, rb.mask_open)
            if bt is not None and np.linalg.norm(bt["xy"] - bxy) < 0.05:
                self.log("button refined %s -> %s" % (np.round(bxy, 3), np.round(bt["xy"], 3)))
                bxy = bt["xy"]
                self.button = {"xy": bxy}
            else:
                self.log("button refine failed (%s)" % (None if bt is None else np.round(bt["xy"], 3)))
        pxy = bxy + EXPERT_XY_OFFSET
        rb.move_to([pxy[0], pxy[1], 0.12], yaw=yaw, grip=1.0, tol=0.004, vmax=VMAX_FREE, max_calls=20)
        rb.hold(6, 1.0)
        ok, why = rb.move_to([pxy[0], pxy[1], 0.006], yaw=yaw, grip=1.0, tol=0.003, vmax=0.01, max_calls=20)
        zmin = rb.pos()[2]
        self.log("press: z=%.4f (%s)" % (zmin, why))
        # push a little more
        rb.hold(4, 1.0, dz=-0.2)
        self.log("press hold: z=%.4f ended=%s complete=%s" % (rb.pos()[2], rb.ended, rb.task_complete))
        rb.move_to([pxy[0], pxy[1], 0.12], yaw=yaw, grip=1.0, tol=0.01, vmax=VMAX_NEAR, max_calls=10)
        return True

    # ------------------------------------------------------------ main loop
    def run(self):
        rb = self.rb
        try:
            rb.calibrate()
        except EpisodeOver:
            return
        self.log("status: " + rb.status()[:800].replace("\n", " "))
        try:
            rb.self_test()
        except EpisodeOver:
            return
        except Exception:
            self.log("self-test error " + traceback.format_exc())
        self.goal = parse_goal(rb.instruction or "")
        self.count = {c: 0 for c in self.goal}
        self.log("instruction=%r goal=%s" % (rb.instruction, self.goal))
        if not self.goal:
            self.log("WARN no goal parsed; will only press the button")
        try:
            self.check_image_orientation()
        except Exception:
            self.log("orientation check error " + traceback.format_exc())
        try:
            self.update_bin_button()
        except Exception:
            self.log("bin/button init error " + traceback.format_exc())
        presses = 0
        waits = 0
        iters = 0
        while not rb.ended and iters < 200:
            iters += 1
            try:
                if self.time_left() < 120:
                    self.log("time nearly out")
                    break
                need = self.needed()
                if not need or self.steps_left() < 70:
                    if presses >= 3:
                        break
                    presses += 1
                    self.log("BUTTON phase (need=%s counts=%s)" % (need, self.count))
                    self.press_button()
                    if rb.ended:
                        break
                    rb.observe()
                    continue
                # SCAN
                self.go_scan()
                if self.bin is None or self.button is None:
                    self.update_bin_button()
                dets, wd, fd = self.scene()
                dets = self.not_in_bin(dets)
                self.log("scan: %d dets (%d wrist, %d front): %s" % (len(dets), len(wd), len(fd),
                         [(d["color"][0], np.round(d["xy"], 3).tolist()) for d in dets]))
                if self.bin is None:
                    self.log("no bin yet; waiting")
                    rb.hold(10, -1.0)
                    continue
                tgt = self.choose_target(dets)
                if tgt is None:
                    waits += 1
                    self.log("no needed cube visible (need %s); wait %d" % (need, waits))
                    rb.hold(15, -1.0)
                    continue
                self.log("target %s at %s" % (tgt["color"], np.round(tgt["xy"], 3)))
                ok, res = self.pick(tgt)
                if not ok:
                    self.log("pick failed: %s" % res)
                    continue
                ok, why = self.carry_and_release(res)
                if ok:
                    self.count[res["color"]] = self.count.get(res["color"], 0) + 1
                    self.log("DEPOSITED %s -> counts %s / goal %s" % (res["color"], self.count, self.goal))
                else:
                    self.log("carry failed: %s" % why)
            except EpisodeOver:
                break
            except Exception:
                self.log("ERROR " + traceback.format_exc())
                try:
                    rb.observe()
                except Exception:
                    pass
                if rb.ended:
                    break
        self.log("END ended=%s complete=%s counts=%s goal=%s steps=%d" % (
            rb.ended, rb.task_complete, self.count, self.goal, rb.steps_sent))


def split_blob(b, exp_area, side_px, shape):
    """Split merged same-colour cubes by erosion; returns list of (xs, ys) pixel sets."""
    xs, ys = b["xs"], b["ys"]
    if len(xs) < 1.6 * exp_area:
        return [(xs, ys)]
    try:
        import cv2
    except Exception:
        return [(xs, ys)]
    m = np.zeros(shape, np.uint8)
    m[ys, xs] = 1
    for k in range(1, int(side_px * 0.45)):
        er = cv2.erode(m, np.ones((2 * k + 1, 2 * k + 1), np.uint8))
        n, lab = cv2.connectedComponents(er)
        if n - 1 >= 2:
            parts = []
            for i in range(1, n):
                yy, xx = np.nonzero(lab == i)
                if len(xx) >= 3:
                    # dilate back by assigning original pixels to nearest component centre
                    parts.append((xx.mean(), yy.mean()))
            if len(parts) >= 2:
                cent = np.array(parts)
                d = (xs[:, None] - cent[None, :, 0]) ** 2 + (ys[:, None] - cent[None, :, 1]) ** 2
                a = np.argmin(d, 1)
                return [(xs[a == i], ys[a == i]) for i in range(len(parts))]
    return [(xs, ys)]


def main(ctx):
    bf = BinFill(ctx)
    try:
        bf.run()
    except Exception:
        bf.log("FATAL " + traceback.format_exc())

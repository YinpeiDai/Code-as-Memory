"""ButtonUnmask controller (v1, offline-developed from 25 demonstrations; never run live).

Pipeline (each step logs one line; every step is wrapped so main never crashes):
  INIT      observe at step 0 -> identify state layout, cameras; parse instruction
  PERCEIVE  cubes (wrist top-down + front) and button at step 0 (bins cover cubes at ~step 32)
  PROBE     small moves to verify action axes / rotation frame / pose feedback
  PRESS     close gripper, go above button, descend to z=0.024, hold, rise
  PICK(c)   hover above remembered cube xy, detect bins, choose nearest, align yaw,
            refine, descend, close, verify fingers, lift; retry ladder on miss
  PLACE     (only between two targets) lower, open, rise
  HOLD      keep last container lifted, check task_complete
"""
import json
import math
import os
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import geometry as G  # noqa: E402
import mcpio as M  # noqa: E402
import perception as P  # noqa: E402

VERSION = "v2.1"

# ----------------------------------------------------------------- tunables
POS_SCALE = 0.05            # m per unit action (tool doc)
ROT_SCALE = 0.5             # rad per unit action (tool doc)
GRIP_OPEN = -1.0            # tool doc: -1 opens
GRIP_CLOSE = 1.0
V_FAST = 0.022              # m/step transit (expert peak ~0.012-0.015 m/frame)
V_MED = 0.012
V_SLOW = 0.006
W_MAX = 0.12                # rad/step
CHUNK = 8                   # rows per step call
HOVER_Z = 0.20              # tested in demos: expert hovers 0.18-0.20
REFINE_Z = 0.15
BIN_TOP_Z = 0.074           # measured from demo depth (all eps)
Z_GRASP = 0.063             # expert successful grasps 0.061-0.065
PRE_GRASP_Z = 0.11
PRESS_Z = 0.024             # expert press depth (all eps 0.024-0.025)
PRESS_APPROACH_Z = 0.12
LIFT_Z = 0.20
CUBE_PLANE_Z = 0.017        # centroid plane for cube pixels (bias +5mm x vs expert)
BUTTON_PLANE_Z = 0.02
CUBE_X_BIAS = -0.005        # mimic expert grasp xy (offline, 34 grasps)
BUTTON_X_BIAS = -0.007
BIN_X_BIAS = -0.006         # v2: refit on 3 new demos (310 hover frames, err<=6mm)
BIN_PLANE_Z = 0.065
MATCH_RADIUS = 0.035        # bin centre to remembered cube xy
FINGER_EMPTY = 0.004        # finger joint (m) below which the grasp missed
OUT_DIR = Path("/workspace/output")
RUNS_DIR = Path("/workspace/runtime/autonomous_controller/runs")

COLORS = ("red", "green", "blue")
TOOLS = {"observe": ["plus_observe", "robomme_observe"], "step": ["plus_step", "robomme_step"],
         "status": ["plus_status", "robomme_status"]}


class EpisodeOver(Exception):
    pass


def _now():
    return time.strftime("%H:%M:%S")


class Logger:
    def __init__(self):
        self.f = None
        try:
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            self.f = open(OUT_DIR / "controller_log.txt", "a")
        except Exception:
            self.f = None

    def __call__(self, *a):
        line = "[%s %s] " % (VERSION, _now()) + " ".join(str(x) for x in a)
        try:
            print(line, flush=True)
        except Exception:
            pass
        if self.f:
            try:
                self.f.write(line + "\n")
                self.f.flush()
            except Exception:
                pass

    def dump(self, name, obj):
        try:
            with open(OUT_DIR / name, "w") as fh:
                json.dump(obj, fh, indent=1, default=str)
        except Exception:
            pass


def save_png(name, arr):
    try:
        from PIL import Image
        Image.fromarray(arr).save(OUT_DIR / name)
    except Exception:
        pass


# ======================================================================= robot
class Robot:
    def __init__(self, ctx, log):
        self.ctx = ctx
        self.log = log
        self.ended = False
        self.complete = False
        self.ncalls = {}
        self.steps_sent = 0
        self.step_id = None
        self.last = None              # last parsed observation dict
        self.state_src = None         # ('joints', path, offset) / ('tcp', ...)
        self.state_len = None
        self.finger_src = None
        self.cam_idx = None           # {'front': i, 'wrist': j} into RGB images list
        self.flip = {"front": None, "wrist": None}
        self.dead_T = G.fk(G.START_Q)  # dead-reckoning fallback
        self.pose_stale = True
        self.T = None
        self.fingers = None
        self.grip_cmd = GRIP_OPEN
        self.axis_map = np.eye(3)
        self.rot_mode = "world"
        self.grip_sign = 1.0
        self.steps_remaining = None
        self.instruction = None
        self.tool_names = {}
        self.ori_src = None

    # ------------------------------------------------------------ raw calls
    def tcall(self, kind, **args):
        """Call a robot tool by kind, falling back to alternative names if the first is unknown."""
        names = TOOLS[kind]
        if self.tool_names.get(kind):
            nm = self.tool_names[kind]
            for k in range(3):
                try:
                    return self.call(nm, **args)
                except EpisodeOver:
                    raise
                except Exception as e:
                    if k == 2 or self.ended:
                        raise
                    self.log("transient tool error on", nm, "-> retry", k + 1, repr(e)[:200])
                    time.sleep(0.5 * (k + 1))
        last = None
        for nm in names:
            try:
                rep = self.call(nm, **args)
                self.tool_names[kind] = nm
                return rep
            except EpisodeOver:
                raise
            except Exception as e:
                last = e
                msg = str(e).lower()
                if not ("unknown" in msg or "not found" in msg or "no such" in msg or "invalid tool" in msg
                        or "not available" in msg):
                    self.tool_names[kind] = nm
                    if self.ended:
                        raise
                    self.log("tool error on first call of", nm, "-> retrying", repr(e)[:200])
                    time.sleep(0.5)
                    return self.tcall(kind, **args)
        raise last

    def call(self, tool, **args):
        n = self.ncalls.get(tool, 0)
        self.ncalls[tool] = n + 1
        try:
            res = self.ctx.call(tool, **args)
        except Exception as e:
            msg = str(e).lower()
            self.log("tool error", tool, str(e)[:500])
            if "ended" in msg or "episode is over" in msg or "no active episode" in msg or "finished" in msg:
                self.ended = True
                raise EpisodeOver()
            raise
        rep = M.parse_reply(res)
        if n < 3 or (tool.endswith("_step") and n % 25 == 0):
            self.log.dump("reply_%s_%d.json" % (tool, n),
                          {"jsons": [M.strip_big(j) for j in rep["jsons"]],
                           "texts": [t[:2000] for t in rep["texts"] if not t.strip().startswith("{")],
                           "images": [{"shape": None if im.get("arr") is None else list(im["arr"].shape),
                                       "dtype": None if im.get("arr") is None else str(im["arr"].dtype),
                                       "meta": im.get("meta"), "error": im.get("error")}
                                      for im in rep["images"]]})
        ended = M.find_flag(rep["jsons"], ("episode_ended",))
        comp = M.find_flag(rep["jsons"], ("task_complete",))
        if comp:
            self.complete = True
        if ended:
            self.ended = True
        sid = self._find_step_id(rep["jsons"])
        if sid is not None:
            self.step_id = sid
        rem = self._find_remaining(rep["jsons"])
        if rem is not None:
            self.steps_remaining = rem
        return rep

    def _find_step_id(self, jsons):
        for j in jsons:
            for path, v in M.walk(j):
                if path and isinstance(path[-1], str) and path[-1] in ("step_id", "observation_step_id") \
                        and isinstance(v, int) and not isinstance(v, bool):
                    return v
        return None

    def _find_remaining(self, jsons):
        for j in jsons:
            for path, v in M.walk(j):
                if path and isinstance(path[-1], str) and "remaining" in path[-1].lower() \
                        and M.is_num(v) and "step" in "/".join(str(p) for p in path).lower():
                    return int(v)
        return None

    # ------------------------------------------------------------ state
    def _identify_state(self, jsons):
        """Locate the joint vector (by start-pose values, then by name) and finger values."""
        lists = []
        for ji, j in enumerate(jsons):
            for path, vals in M.numeric_lists(j):
                lists.append(((ji,) + tuple(path), vals))
        # 1) joints by value at start
        for path, vals in lists:
            offs = M.match_window(vals, list(G.START_Q), 0.03)
            if offs and len(vals) < 64:
                o = offs[0]
                self.state_src = ("joints", path, o)
                # fingers right after joints?
                if len(vals) >= o + 9 and all(0.0 <= vals[o + 7 + i] <= 0.05 for i in range(2)):
                    self.finger_src = (path, o + 7, 2)
                break
        # 2) joints by name
        if self.state_src is None:
            for path, vals in lists:
                key = "/".join(str(p) for p in path).lower()
                if re.search(r"joint|qpos", key) and not re.search(r"vel|action|target|torque|effort|limit", key) \
                        and 7 <= len(vals) <= 9:
                    self.state_src = ("joints", path, 0)
                    if len(vals) == 9:
                        self.finger_src = (path, 7, 2)
                    break
        # 3) tcp by value / name
        if self.state_src is None:
            for path, vals in lists:
                offs = M.match_window(vals, list(G.START_TCP), 0.012)
                if offs and len(vals) < 64:
                    o = offs[0]
                    self.state_src = ("tcp", path, o)
                    # 8-D state: xyz, axis-angle (3), two finger positions
                    if len(vals) >= o + 8 and all(-0.002 <= vals[o + 6 + i] <= 0.05 for i in range(2)):
                        self.finger_src = (path, o + 6, 2)
                    break
        if self.state_src is None:
            for path, vals in lists:
                key = "/".join(str(p) for p in path).lower()
                if re.search(r"tcp|eef|ee_pos|end_effector", key) and 3 <= len(vals) <= 16 and \
                        not re.search(r"action|target|vel", key):
                    self.state_src = ("tcp", path, 0)
                    break
        # 3b) separate orientation / finger lists when the tcp list holds only xyz
        if self.state_src is not None and self.state_src[0] == "tcp":
            kind, tpath, o = self.state_src
            tv = [v for p, v in lists if p == tpath]
            if tv and len(tv[0]) < o + 6:
                for path, vals in lists:
                    key = "/".join(str(p) for p in path).lower()
                    if path != tpath and len(vals) in (3, 4) and re.search(r"rot|ori|axis|angle|quat|aa|rpy|euler", key) \
                            and not re.search(r"action|target|vel|cmd", key):
                        self.ori_src = path
                        break
                if self.ori_src is None and isinstance(tpath[-1], int):
                    sib = tuple(tpath[:-1]) + (tpath[-1] + 1,)
                    for path, vals in lists:
                        if tuple(path) == sib and len(vals) in (3, 4):
                            self.ori_src = path
                    sib2 = tuple(tpath[:-1]) + (tpath[-1] + 2,)
                    for path, vals in lists:
                        if tuple(path) == sib2 and 1 <= len(vals) <= 2 and all(-0.002 <= v <= 0.06 for v in vals) \
                                and self.finger_src is None:
                            self.finger_src = (path, 0, len(vals))
        # 4) wrist extrinsic from calibration
        if self.state_src is None:
            try:
                mats = find_matrices(jsons)
                conv = None
                fpath = None
                for path, A in mats:
                    b = extrinsic_convention(A)
                    if b is not None and b[0] < 0.02 and (conv is None or b[0] < conv[0]):
                        conv, fpath = b, path
                if conv is not None:
                    for path, A in mats:
                        if path == fpath:
                            continue
                        T = tcp_from_wrist_w2c(conv[2](A))
                        if np.linalg.norm(T[:3, 3] - G.START_TCP) < 0.03 or "wrist" in "/".join(map(str, path)).lower():
                            self.state_src = ("wristcal", path, conv[1])
                            self.cal_fn = conv[2]
                            break
            except Exception as e:
                self.log("calibration search error", repr(e))
        # fingers by name
        if self.finger_src is None:
            for path, vals in lists:
                key = "/".join(str(p) for p in path).lower()
                if re.search(r"finger|gripper", key) and 1 <= len(vals) <= 2 and \
                        all(-0.001 <= v <= 0.06 for v in vals) and not re.search(r"action|cmd", key):
                    self.finger_src = (path, 0, len(vals))
                    break
        self.log("state_src", self.state_src, "finger_src", self.finger_src, "ori_src", self.ori_src)

    def _extract_pose(self, jsons, strict=False):
        if self.state_src is None:
            return None, None
        kind, path, o = self.state_src
        ji = path[0]
        if ji >= len(jsons):
            return None, None
        vals = M.get_path(jsons[ji], path[1:])
        if isinstance(vals, dict):
            vals = list(vals.values())
        if strict and (not isinstance(vals, list) or len(vals) != self.state_len):
            return None, None
        if not strict and isinstance(vals, list):
            self.state_len = len(vals)
        T = None
        fing = None
        try:
            if isinstance(vals, list):
                vals = [float(x) for x in np.asarray(vals, float).ravel()]
                if kind == "wristcal":
                    A = np.array(vals, float).reshape(-1, 4)[:3] if len(vals) in (12, 16) else None
                    if A is not None:
                        T = tcp_from_wrist_w2c(self.cal_fn(A))
                elif kind == "joints" and len(vals) >= o + 7:
                    T = G.fk(np.array(vals[o:o + 7]))
                elif kind == "tcp" and len(vals) >= o + 3:
                    T = np.eye(4)
                    T[:3, 3] = vals[o:o + 3]
                    rest = vals[o + 3:]
                    if len(rest) < 3 and self.ori_src is not None:
                        ov = M.get_path(jsons[self.ori_src[0]], self.ori_src[1:]) if self.ori_src[0] < len(jsons) else None
                        if isinstance(ov, dict):
                            ov = list(ov.values())
                        if isinstance(ov, list) and len(ov) in (3, 4):
                            rest = [float(x) for x in ov]
                    R = None
                    if len(rest) >= 4 and abs(np.linalg.norm(rest[:4]) - 1) < 0.02:
                        q = np.array(rest[:4])
                        R_wxyz = G.quat_wxyz_to_R(q)
                        R_xyzw = G.quat_wxyz_to_R(np.array([q[3], q[0], q[1], q[2]]))
                        # pick the one pointing down (start pose is pointing down)
                        R = R_wxyz if R_wxyz[2, 2] < R_xyzw[2, 2] else R_xyzw
                    elif len(rest) >= 3:
                        R = orientation_from3(rest[:3])
                    if R is None:
                        R = G.down_rot(G.yaw_of(self.dead_T[:3, :3]))
                    T[:3, :3] = R
            if self.finger_src is not None:
                fp, fo, fn = self.finger_src
                fv = M.get_path(jsons[fp[0]], fp[1:]) if fp[0] < len(jsons) else None
                if isinstance(fv, dict):
                    fv = list(fv.values())
                if isinstance(fv, list) and len(fv) >= fo + fn:
                    fing = float(np.mean([float(x) for x in fv[fo:fo + fn]]))
        except Exception as e:
            self.log("pose extract error", repr(e))
        return T, fing

    # ------------------------------------------------------------ observe
    def observe(self):
        rep = self.tcall("observe")
        jsons = rep["jsons"]
        if self.state_src is None:
            self._identify_state(jsons)
        T, fing = self._extract_pose(jsons)
        if T is not None:
            self.T = T
            self.pose_stale = False
        if fing is not None:
            self.fingers = fing
        if self.instruction is None:
            self.instruction = self._find_instruction(jsons)
        rgb = [im["arr"] for im in rep["images"] if im.get("arr") is not None and im["arr"].ndim == 3
               and im["arr"].shape[2] == 3 and im["arr"].dtype == np.uint8]
        try:
            imgs = self._assign_cameras(rgb)
        except Exception as e:
            self.log("camera assignment error", repr(e))
            imgs = {"front": rgb[0] if rgb else None, "wrist": rgb[1] if len(rgb) > 1 else None}
        obs = {"jsons": jsons, "rgb_all": rgb, "front": imgs.get("front"), "wrist": imgs.get("wrist"),
               "T": self.pose(), "step_id": self.step_id, "fingers": self.fingers}
        self.last = obs
        return obs

    def _find_instruction(self, jsons):
        for path, s in M.find_strings(jsons, r"press the button"):
            return s
        return None

    def _assign_cameras(self, rgb):
        """Images are upright (tool doc). Identify wrist vs front once: the wrist view shows the dark
        gripper fingers in its bottom corners; depth renderings are excluded by the wood-colour test."""
        res = {}
        if not rgb:
            return res
        if self.cam_idx is None or max(self.cam_idx.values()) >= len(rgb):
            info = []
            for i, im in enumerate(rgb):
                try:
                    wf = wood_frac(im)
                    dk = finger_dark_score(im)
                except Exception:
                    wf, dk = 0.0, 0.0
                info.append((i, round(wf, 3), round(dk, 3)))
            cands = [x for x in info if x[1] > 0.2] or info
            wi = max(cands, key=lambda x: x[2])[0] if cands else 0
            if not cands or max(c[2] for c in cands) < 0.25:
                # no clear gripper signature: tool order (front, wrist)
                wi = cands[1][0] if len(cands) > 1 else cands[0][0]
            rest = [x[0] for x in cands if x[0] != wi]
            fi = rest[0] if rest else wi
            self.cam_idx = {"front": fi, "wrist": wi}
            self.log("cameras", self.cam_idx, "info(i,wood,dark)", info)
        for k, i in self.cam_idx.items():
            res[k] = rgb[i]
        return res

    # ------------------------------------------------------------ pose
    def pose(self):
        if self.pose_stale and self.state_src is not None:
            self.observe()
        if self.T is not None and self.state_src is not None:
            return self.T
        return self.dead_T

    def has_feedback(self):
        return self.state_src is not None

    # ------------------------------------------------------------ step
    def step(self, rows):
        if self.ended:
            raise EpisodeOver()
        rows = [[float(np.clip(x, -1, 1)) for x in r] for r in rows]
        rep = self.tcall("step", actions=rows)
        self.steps_sent += len(rows)
        # dead reckoning
        for r in rows:
            self.dead_T[:3, 3] += np.array(r[:3]) * POS_SCALE
            w = np.array(r[3:6]) * ROT_SCALE
            ang = np.linalg.norm(w)
            if ang > 1e-9:
                k = w / ang
                Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
                Rd = np.eye(3) + math.sin(ang) * Kx + (1 - math.cos(ang)) * Kx @ Kx
                self.dead_T[:3, :3] = Rd @ self.dead_T[:3, :3]
        T, fing = self._extract_pose(rep["jsons"], strict=True)
        if T is not None:
            self.T = T
            self.pose_stale = False
        else:
            self.pose_stale = True
            fing = None
        if fing is not None:
            self.fingers = fing
        if self.ended:
            raise EpisodeOver()
        return rep

    def row(self, dp=(0, 0, 0), dw=(0, 0, 0), grip=None):
        g = self.grip_cmd if grip is None else grip
        cmd = self.axis_map @ (np.asarray(dp, float) / POS_SCALE)
        w = np.asarray(dw, float)
        if self.rot_mode == "body":
            w = self.pose()[:3, :3].T @ w
        elif self.rot_mode == "neg":
            w = -w
        return list(cmd) + list(w / ROT_SCALE) + [g * self.grip_sign]

    def hold(self, n, grip=None):
        if grip is not None:
            self.grip_cmd = grip
        left = n
        while left > 0:
            k = min(left, CHUNK * 2)
            self.step([self.row(grip=grip)] * k)
            left -= k

    def get_fingers(self):
        if self.finger_src is None:
            return None
        if self.pose_stale:
            self.observe()
        return self.fingers


def axis_angle_to_R(w):
    w = np.asarray(w, float)
    ang = float(np.linalg.norm(w))
    if ang < 1e-9:
        return np.eye(3)
    k = w / ang
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(ang) * Kx + (1 - math.cos(ang)) * Kx @ Kx


def orientation_from3(v):
    """3 orientation numbers: axis-angle (tool doc) or sxyz euler (demo files); keep the one whose
    tool z-axis points down (the gripper always points down in this task)."""
    Ra = axis_angle_to_R(v)
    Re = G.euler_sxyz_to_R(*v)
    return Ra if Ra[2, 2] <= Re[2, 2] + 1e-6 else Re


GL_FLIP = np.diag([1.0, -1.0, -1.0])


def find_matrices(jsons):
    """All 3x4 / 4x4 numeric matrices: list of (path, 3x4 array)."""
    out = []
    for ji, j in enumerate(jsons):
        for path, v in M.walk(j):
            if isinstance(v, list) and len(v) in (3, 4) and all(isinstance(r, list) and len(r) == 4 and
                                                                all(M.is_num(x) for x in r) for r in v):
                A = np.array(v, float)[:3]
                out.append(((ji,) + tuple(path), A))
    return out


def extrinsic_convention(A):
    """Return a function mapping a matrix in A's convention to world->cam OpenCV 3x4, by matching FRONT_E."""
    def inv(X):
        R, t = X[:, :3], X[:, 3]
        return np.concatenate([R.T, (-R.T @ t)[:, None]], 1)
    convs = {
        "w2c": lambda X: X,
        "c2w": lambda X: inv(X),
        "w2c_gl": lambda X: np.concatenate([GL_FLIP @ X[:, :3], (GL_FLIP @ X[:, 3])[:, None]], 1),
        "c2w_gl": lambda X: (lambda Y: np.concatenate([GL_FLIP @ Y[:, :3], (GL_FLIP @ Y[:, 3])[:, None]], 1))(inv(X)),
    }
    best = None
    for name, fn in convs.items():
        try:
            r = float(np.abs(fn(A) - G.FRONT_E).max())
        except Exception:
            continue
        if best is None or r < best[0]:
            best = (r, name, fn)
    return best


def tcp_from_wrist_w2c(E):
    R, t = E[:, :3], E[:, 3]
    Rwc = R.T
    C = -R.T @ t
    T = np.eye(4)
    T[:3, 1] = Rwc[:, 0]
    T[:3, 2] = Rwc[:, 2]
    T[:3, 0] = -Rwc[:, 1]
    T[:3, 3] = C + Rwc @ G.TCP_IN_CAM
    return T


def _ds(im):
    # 256 -> 32 box downsample
    h, w = im.shape[:2]
    f = im[:h - h % 8, :w - w % 8].astype(np.float32)
    return f.reshape(h // 8, 8, w // 8, 8, 3).mean((1, 3))


FLIPS = (None, "rot", "ud", "lr")


def apply_flip(im, mode):
    if mode == "rot":
        return np.ascontiguousarray(im[::-1, ::-1])
    if mode == "ud":
        return np.ascontiguousarray(im[::-1])
    if mode == "lr":
        return np.ascontiguousarray(im[:, ::-1])
    return im


def _best_flip(d, tmpl):
    best = None
    for m in FLIPS:
        sc = float(np.abs(apply_flip(d, m) - tmpl).mean())
        if best is None or sc < best[1] - 1e-9:
            best = (m, sc)
    return best


def _safe_flip(d, tmpl):
    """Flip only when a flipped version matches the template well and clearly better than identity."""
    mode, sc = _best_flip(d, tmpl)
    ident = float(np.abs(d - tmpl).mean())
    if mode is not None and sc < 8.0 and sc + 5.0 < ident:
        return mode
    return None


def _hsv(im):
    x = im.astype(np.float32) / 255.0
    mx = x.max(2)
    mn = x.min(2)
    d = mx - mn + 1e-9
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60
    s = (mx - mn) / (mx + 1e-6)
    return h, s, mx


def wood_mask(im):
    h, s, v = _hsv(im)
    return (h >= 12) & (h <= 32) & (s > 0.4) & (s < 0.85) & (v > 0.3)


def wood_frac(im):
    return float(wood_mask(im).mean())


def finger_dark_score(im):
    """Fraction of dark pixels where the wrist view shows the gripper fingers (bottom-left/right)."""
    v = im.astype(np.int32).max(2)
    a = (v[200:250, 45:90] < 70).mean()
    b = (v[200:250, 236:256] < 70).mean()
    return float(0.5 * (a + b))


def _orange_frac(im):
    x = im.astype(np.int32)
    return float(((x[..., 0] > x[..., 1] + 25) & (x[..., 1] > x[..., 2] + 10)).mean())


# ======================================================================= motion
def move_to(rb, log, target, yaw=None, grip=None, vmax=V_FAST, tol=0.004, rot_tol=0.03,
            max_iter=40, name="move"):
    """Closed-loop move of the TCP to target xyz (world) with gripper pointing down at yaw."""
    target = np.asarray(target, float)
    if grip is not None:
        rb.grip_cmd = grip
    stall = 0
    err_n = None
    for it in range(max_iter):
        T = rb.pose()
        pos = T[:3, 3]
        cur_yaw = G.yaw_of(T[:3, :3])
        y = cur_yaw if yaw is None else yaw
        R_des = G.down_rot(y)
        w = G.rot_to_axis_angle(R_des @ T[:3, :3].T)
        err = target - pos
        en = float(np.linalg.norm(err))
        wn = float(np.linalg.norm(w))
        if en < tol and wn < rot_tol:
            return {"ok": True, "err": en, "rot_err": wn, "iters": it}
        if err_n is not None and it > 0:
            if err_n - en < 0.15 * min(err_n, vmax * k) and en > tol:
                stall += 1
            else:
                stall = 0
            if stall >= 3:
                log(name, "stall", "err", round(en, 4), "pos", np.round(pos, 3))
                return {"ok": False, "err": en, "rot_err": wn, "iters": it, "why": "stall"}
        n = max(1, int(math.ceil(en / vmax)), int(math.ceil(wn / W_MAX)))
        k = min(n, CHUNK)
        dp = err / n
        dw = w / n
        rb.step([rb.row(dp, dw)] * k)
        err_n = en
        if not rb.has_feedback():
            # open loop: one pass only
            if it * CHUNK >= n:
                return {"ok": True, "err": None, "iters": it, "why": "open-loop"}
    T = rb.pose()
    en = float(np.linalg.norm(target - T[:3, 3]))
    return {"ok": en < 3 * tol, "err": en, "iters": max_iter, "why": "max_iter"}


# ======================================================================= perception
CUBE_COLORS = {  # hue range (deg), min saturation
    "red": ((-10, 9), 0.75), "orange": ((32, 50), 0.75), "yellow": ((52, 70), 0.75),
    "green": ((95, 145), 0.75), "cyan": ((170, 200), 0.75), "blue": ((225, 255), 0.75),
    "purple": ((265, 300), 0.45), "pink": ((305, 345), 0.45),
}
COLOR_ALIASES = {"violet": "purple", "magenta": "purple", "pink": "pink"}


def parse_targets(instr):
    """Ordered pick list: [{'color': c, 'all': bool}], from e.g. 'pick up the container hiding the blue
    cube, followed by the one hiding the green cube, and finally all containers hiding green cubes'."""
    if not instr:
        return []
    s = instr.lower()
    k = s.find("button")
    if k >= 0:
        s = s[k:]
    words = "|".join(list(CUBE_COLORS) + list(COLOR_ALIASES))
    rx = re.compile(r"(all\s+(?:of\s+)?(?:the\s+)?containers|containers|container|one|ones|bins?|cups?)\s+"
                    r"(?:that\s+)?(?:is\s+|are\s+)?hid(?:ing|es|e)?\s+(?:the\s+|a\s+|an\s+)?(" + words + r")\s+(cubes?)")
    out = []
    for m in rx.finditer(s):
        c = COLOR_ALIASES.get(m.group(2), m.group(2))
        allm = m.group(1).startswith("all") or m.group(3) == "cubes"
        out.append({"color": c, "all": bool(allm)})
    if not out:
        for c in re.findall(r"\b(" + words + r")\b", s):
            c = COLOR_ALIASES.get(c, c)
            if not any(o["color"] == c for o in out):
                out.append({"color": c, "all": False})
    return out


def cube_color_masks(rgb):
    h, s, v = _hsv(rgb)
    out = {}
    for c, ((lo, hi), smin) in CUBE_COLORS.items():
        if lo < 0:
            hh = np.where(h > 180, h - 360, h)
        else:
            hh = h
        out[c] = (hh >= lo) & (hh <= hi) & (s > smin) & (v > 0.28)
    return out


def cubes_all_wrist(rgb, T, min_px=10, exclude=None, excl_r=0.035):
    """All coloured cubes in a wrist image: list of (colour, xy, n_px)."""
    res = []
    try:
        gm = np.load(HERE / "gripper_mask_open.npy")
    except Exception:
        gm = None
    for c, m in cube_color_masks(rgb).items():
        if gm is not None:
            m = m & ~gm
        for b in P.blobs(m, min_px):
            p = G.wrist_pixel_to_plane(T, b["u"], b["v"], CUBE_PLANE_Z)
            if p is None:
                continue
            xy = np.array([p[0] + CUBE_X_BIAS, p[1]])
            if not (-0.40 < xy[0] < 0.26 and -0.48 < xy[1] < 0.48):
                continue
            if exclude is not None and np.linalg.norm(xy - exclude) < excl_r:
                continue
            res.append((c, xy, b["n"]))
    return res


def cubes_from_wrist(rgb, T):
    res = {}
    for c, b in P.find_cubes(rgb).items():
        p = G.wrist_pixel_to_plane(T, b["u"], b["v"], CUBE_PLANE_Z)
        if p is not None:
            res[c] = np.array([p[0] + CUBE_X_BIAS, p[1]])
    return res


def button_any_wrist(rgb, T):
    """Button at step 0 (table otherwise empty): largest compact non-wood blob near the expected area."""
    nw = ~wood_mask(rgb)
    try:
        gm = np.load(HERE / "gripper_mask_open.npy")
        nw &= ~gm
    except Exception:
        pass
    cands = []
    for b in P.blobs(nw, 40):
        if b["umin"] <= 1 or b["umax"] >= 254 or b["vmin"] <= 1 or b["vmax"] >= 254:
            continue
        if b["n"] > 3000:
            continue
        w = b["umax"] - b["umin"] + 1
        h = b["vmax"] - b["vmin"] + 1
        if max(w, h) > 2.6 * min(w, h) or b["n"] < 0.35 * w * h:
            continue
        p = G.wrist_pixel_to_plane(T, b["u"], b["v"], BUTTON_PLANE_Z)
        if p is None:
            continue
        xy = np.array([p[0] + BUTTON_X_BIAS, p[1]])
        if not (-0.42 < xy[0] < 0.12 and -0.35 < xy[1] < 0.35):
            continue
        prior = np.linalg.norm(xy - np.array([-0.18, 0.0]))
        cands.append((prior - 0.0001 * b["n"], xy, b["n"]))
    if not cands:
        return None
    cands.sort(key=lambda x: x[0])
    return cands[0][1]


def button_from_wrist(rgb, T):
    m = P.color_masks(rgb)["gray"]
    try:
        gm = np.load(HERE / "gripper_mask_open.npy")
        m = m & ~gm
    except Exception:
        pass
    cands = []
    for b in P.blobs(m, 15):
        if b["umin"] <= 1 or b["umax"] >= 254 or b["vmin"] <= 1 or b["vmax"] >= 254:
            continue
        if not (60 <= b["n"] <= 2500):
            continue
        p = G.wrist_pixel_to_plane(T, b["u"], b["v"], BUTTON_PLANE_Z)
        if p is None or not (-0.45 < p[0] < 0.35 and -0.4 < p[1] < 0.4):
            continue
        cands.append((b["n"], np.array([p[0] + BUTTON_X_BIAS, p[1]])))
    if not cands:
        return None
    cands.sort(key=lambda x: -x[0])
    return cands[0][1]


def detect_bins(rgb, T, gripper_open=True, exclude=None):
    """Bin top faces in the wrist image (white components; merged tops split by erosion).
    Returns list of dict(xy, a (image angle), n, wh, uv, touch)."""
    masks = P.color_masks(rgb)
    white = masks["white"].copy()
    try:
        gm = np.load(HERE / ("gripper_mask_open.npy" if gripper_open else "gripper_mask_closed.npy"))
        white &= ~gm
    except Exception:
        pass
    cam_h = max(0.03, T[2, 3] + 0.0674 - BIN_TOP_Z)
    side = 36.0 * 0.193 / cam_h
    exp_area = side * side
    out = []

    def add(us, vs, split=False):
        u, v = float(us.mean()), float(vs.mean())
        p = G.wrist_pixel_to_plane(T, u, v, BIN_PLANE_Z)
        if p is None:
            return
        a, w, h = P.min_area_angle(us, vs)
        touches = us.min() <= 1 or us.max() >= 254 or vs.min() <= 1 or vs.max() >= 254
        xy = np.array([p[0] + BIN_X_BIAS, p[1]])
        if exclude is not None and np.linalg.norm(xy - exclude) < 0.03:
            return
        out.append({"xy": xy, "a": a, "n": int(len(us)), "wh": (round(w), round(h)), "uv": (round(u), round(v)),
                    "touch": bool(touches), "split": split})

    for b in P.blobs(white, max(20, int(0.15 * exp_area))):
        us, vs = b["us"], b["vs"]
        a, w, h = P.min_area_angle(us, vs)
        if max(w, h) > 1.45 * side and len(us) > 1.3 * exp_area and P._ndi is not None:
            sub = np.zeros(white.shape, bool)
            sub[vs, us] = True
            done = False
            for it in range(1, 9):
                er = P._ndi.binary_erosion(sub, iterations=it)
                lab, n = P._ndi.label(er)
                parts = [np.nonzero(lab == k) for k in range(1, n + 1)]
                parts = [pp for pp in parts if len(pp[0]) > 0.12 * exp_area]
                if len(parts) >= 2:
                    for pv, pu in parts:
                        add(pu, pv, True)
                    done = True
                    break
            if done:
                continue
        add(us, vs)
    return out


BIN_HALF = 0.027          # bin top half-width (0.054 m measured in demo wrist images)


def finger_clearance(center, yaw, others, per_side=False):
    """Smallest clearance (m) between the open fingers at gripper yaw and neighbouring bin footprints
    (footprint inflated: neighbour centroids seen off-axis are biased outward by their side faces).
    others: list of (xy, bin_yaw or None). per_side -> (clear_minus, clear_plus)."""
    fx, fy = math.sin(yaw), -math.cos(yaw)
    lx, ly = -fy, fx
    half = BIN_HALF + 0.004
    res = []
    for sgn in (-1, 1):
        best = 1.0
        for al in (0.040, 0.046, 0.052):
            for lat in (-0.010, 0.0, 0.010):
                px = center[0] + sgn * al * fx + lat * lx
                py = center[1] + sgn * al * fy + lat * ly
                for oxy, oyaw in others:
                    dx, dy = px - oxy[0], py - oxy[1]
                    if oyaw is None:
                        d = math.hypot(dx, dy) - half * 1.2
                    else:
                        c, s_ = math.cos(oyaw), math.sin(oyaw)
                        d = max(abs(c * dx + s_ * dy), abs(-s_ * dx + c * dy)) - half
                    best = min(best, d)
        res.append(best)
    return tuple(res) if per_side else min(res)


def grasp_shift(center, yaw, others, max_shift=0.006):
    """Shift the grasp centre along the finger axis (<= max_shift) to balance finger clearances."""
    if not others:
        return np.asarray(center, float)
    oth = [(o[0], o[1]) if isinstance(o, tuple) else (o, None) for o in others]
    cm, cp = finger_clearance(center, yaw, oth, per_side=True)
    sh = float(np.clip((cp - cm) / 2.0, -max_shift, max_shift))
    if min(cm, cp) > 0.012:
        sh = 0.0
    fx, fy = math.sin(yaw), -math.cos(yaw)
    return np.asarray(center, float) + sh * np.array([fx, fy])


def choose_yaw(cur_yaw, a, center, others, avoid=None):
    """Gripper yaw aligned with the bin edges; maximise finger clearance from neighbours (capped at 12 mm),
    then prefer a small turn. others: list of xy or (xy, yaw)."""
    oth = [(o[0], o[1]) if isinstance(o, tuple) else (o, None) for o in others]
    base = cur_yaw - a
    best = None
    for k in (-2, -1, 0, 1, 2):
        y = base + k * math.pi / 2
        if abs(y) > 2.0:
            continue
        clr = finger_clearance(center, y, oth) if oth else 1.0
        score = -min(clr, 0.015) * 100.0 + 0.05 * abs(y - cur_yaw) + (0.3 if abs(y) > 1.7 else 0.0)
        if avoid is not None and abs(P.wrap_quarter(y - avoid)) < 0.3 and abs(math.remainder(y - avoid, math.pi)) < 0.4:
            score += 0.5      # retry after a miss: prefer the other finger orientation
        if best is None or score < best[0]:
            best = (score, y, round(clr, 4))
    if best is None:
        return P.wrap_quarter(base), -1
    return best[1], best[2]


# ======================================================================= controller
WATCH_DT = 2            # steps between watch observations
WATCH_QUIET = 26        # stop watching this many steps after the last visible cube (rounds come every 44)
WATCH_NOCUBE = 90       # give up waiting for a first round after this many steps
WATCH_MAX = 330         # hard cap on watching
TRACK_R = 0.025         # same cube between observations


class Controller:
    def __init__(self, ctx):
        self.log = Logger()
        self.rb = Robot(ctx, self.log)
        self.targets = []
        self.tracks = []
        self.button = None
        self.t0 = time.time()
        self.picked = []          # bin xy already handled

    # ------------------------------------------------------------ init
    def init(self):
        rb, log = self.rb, self.log
        try:
            st = rb.tcall("status")
            log.dump("status0.json", [M.strip_big(j) for j in st["jsons"]])
            if rb.instruction is None:
                rb.instruction = rb._find_instruction(st["jsons"])
        except EpisodeOver:
            raise
        except Exception as e:
            log("status error", repr(e))
        obs = rb.observe()
        log("instruction", rb.instruction, "step_id", rb.step_id, "n_rgb", len(obs["rgb_all"]),
            "pose", np.round(rb.pose()[:3, 3], 4), "yaw", round(G.yaw_of(rb.pose()[:3, :3]), 3),
            "fingers", rb.fingers, "remaining", rb.steps_remaining)
        self.targets = parse_targets(rb.instruction)
        if not self.targets:
            log("WARNING no targets parsed; default to red")
            self.targets = [{"color": "red", "all": False}]
        log("targets", self.targets)
        for i, im in enumerate(obs["rgb_all"]):
            save_png("start_rgb_%d.png" % i, im)
        return obs

    def find_button(self, obs):
        rb, log = self.rb, self.log
        T = rb.pose()
        b = None
        if obs.get("wrist") is not None:
            try:
                b = button_any_wrist(obs["wrist"], T)
            except Exception as e:
                log("button_any error", repr(e))
            if b is None:
                b = button_from_wrist(obs["wrist"], T)
        log("button", None if b is None else np.round(b, 4).tolist())
        self.button = b

    # ------------------------------------------------------------ watch
    def _update_tracks(self, dets, step):
        ids = set()
        for c, xy, n in dets:
            best = None
            for ti, t in enumerate(self.tracks):
                if t["color"] != c:
                    continue
                d = np.linalg.norm(np.median(t["xys"], 0) - xy)
                if d < TRACK_R and (best is None or d < best[0]):
                    best = (d, t, ti)
            if best is None:
                self.tracks.append({"color": c, "xys": [xy], "first": step, "last": step, "n": 1, "px": n})
                ids.add(len(self.tracks) - 1)
            else:
                t = best[1]
                t["xys"].append(xy)
                t["last"] = step
                t["n"] += 1
                t["px"] = max(t["px"], n)
                ids.add(best[2])
        return ids

    def watch(self):
        """Stay at the start pose; the wrist camera sees the whole table. Cubes appear in rounds and are
        then covered by containers; record every cube until no new round comes."""
        rb, log = self.rb, self.log
        s0 = rb.steps_sent
        last_seen = None
        last_event = s0
        prev_ids = set()
        prev_n = 0
        covers = []
        it = 0
        while True:
            obs = rb.observe() if it > 0 else rb.last
            it += 1
            step = rb.steps_sent
            T = rb.pose()
            dets = []
            if obs is not None and obs.get("wrist") is not None:
                try:
                    dets = cubes_all_wrist(obs["wrist"], T, exclude=self.button)
                except Exception as e:
                    log("watch detect error", repr(e))
            ids = self._update_tracks(dets, step)
            if ids != prev_ids:
                last_event = step
            prev_ids = ids
            if dets:
                last_seen = step
                if prev_n == 0:
                    log("watch: round starts at step", step, [(c, np.round(xy, 3).tolist()) for c, xy, n in dets])
                    try:
                        save_png("watch_round_%d.png" % step, obs["wrist"])
                    except Exception:
                        pass
            elif prev_n > 0:
                covers.append(step)
                log("watch: cubes covered at step", step)
                try:
                    save_png("watch_cover_%d.png" % step, obs["wrist"])
                except Exception:
                    pass
            prev_n = len(dets)
            el = step - s0
            if last_seen is not None and step - last_event >= WATCH_QUIET and \
                    (not dets or step - last_event >= WATCH_QUIET + 20):
                break
            if last_seen is None and el >= WATCH_NOCUBE:
                log("watch: no cube seen in", el, "steps")
                break
            if el >= WATCH_MAX:
                log("watch: max watch reached")
                break
            if rb.steps_remaining is not None and rb.steps_remaining < 500:
                log("watch: low remaining steps", rb.steps_remaining)
                break
            rb.hold(WATCH_DT)
        self.tracks = [t for t in self.tracks if t["n"] >= 2]
        for t in self.tracks:
            t["xy"] = np.median(np.array(t["xys"]), 0)
        log("watch done steps", rb.steps_sent - s0, "covers", covers, "cubes",
            [(t["color"], np.round(t["xy"], 3).tolist(), t["n"], t["first"], t["last"]) for t in self.tracks])
        try:
            if rb.last is not None and rb.last.get("wrist") is not None:
                save_png("watch_end_wrist.png", rb.last["wrist"])
        except Exception:
            pass

    def plan(self):
        """Ordered list of (colour, xy) to pick. 'all' entries are ordered greedily by distance at run time."""
        plan = []
        used = set()
        for t in self.tracks:
            if "xy" not in t:
                t["xy"] = np.median(np.array(t["xys"]), 0)
        for tg in self.targets:
            c = tg["color"]
            cands = [i for i, t in enumerate(self.tracks) if t["color"] == c and i not in used]
            if not cands:
                self.log("PLAN: no cube recorded for", c)
                plan.append({"color": c, "group": [None]})
                continue
            if tg["all"]:
                for i in cands:
                    used.add(i)
                plan.append({"color": c, "group": [self.tracks[i]["xy"] for i in cands]})
            else:
                i = max(cands, key=lambda j: (self.tracks[j]["n"], self.tracks[j]["px"]))
                used.add(i)
                plan.append({"color": c, "group": [self.tracks[i]["xy"]]})
        self.log("plan", [(p["color"], [None if x is None else np.round(x, 3).tolist() for x in p["group"]])
                          for p in plan])
        return plan

    # ------------------------------------------------------------ probe
    def probe(self):
        rb, log = self.rb, self.log
        if not rb.has_feedback():
            log("no pose feedback: skipping probe (open loop)")
            return
        cmds = [np.array([0, 0, -0.035]), np.array([-0.03, 0, 0]), np.array([0, 0.02, 0])]
        D = []
        for c in cmds:
            p0 = rb.pose()[:3, 3].copy()
            rb.step([rb.row(c / 3)] * 3)
            rb.hold(2)
            p1 = rb.pose()[:3, 3].copy()
            D.append(p1 - p0)
            log("probe cmd", c, "moved", np.round(p1 - p0, 4))
        C = np.stack(cmds, 1)
        Dm = np.stack(D, 1)
        try:
            Mx = Dm @ np.linalg.inv(C)
            diag = np.diag(Mx)
            off = Mx - np.diag(diag)
            log("probe map", np.round(Mx, 3).tolist())
            if np.all(diag > 0.3) and np.abs(off).max() < 0.3 * diag.min():
                rb.axis_map = np.eye(3)
            elif np.linalg.cond(Mx) < 20 and np.abs(Mx).max() > 0.2:
                rb.axis_map = np.linalg.inv(Mx / np.abs(np.linalg.det(Mx)) ** (1 / 3))
                log("USING axis map", np.round(rb.axis_map, 3).tolist())
        except Exception as e:
            log("probe map error", repr(e))
        try:
            W = []
            R0 = rb.pose()[:3, :3].copy()
            cmds = [np.array([0, 0, 0.1]), np.array([0.08, 0, 0]), np.array([0, 0.08, 0])]
            for c in cmds:
                Ra = rb.pose()[:3, :3].copy()
                rb.step([list(np.zeros(3)) + list(c / 2 / ROT_SCALE) + [rb.grip_cmd * rb.grip_sign]] * 2)
                rb.hold(2)
                Rb = rb.pose()[:3, :3].copy()
                W.append(G.rot_to_axis_angle(Rb @ Ra.T))
                log("probe rot cmd", c, "measured world", np.round(W[-1], 3))
            Mr = np.stack(W, 1) @ np.linalg.inv(np.stack(cmds, 1))
            gnorm = np.linalg.norm(Mr) / math.sqrt(3) + 1e-9
            cands = {"world": np.eye(3), "body": R0, "neg": -np.eye(3)}
            res = {k: float(np.linalg.norm(Mr / gnorm - v)) for k, v in cands.items()}
            best = min(res, key=res.get)
            log("probe rot map", np.round(Mr, 3).tolist(), "residuals", {k: round(v, 2) for k, v in res.items()})
            if res[best] < 0.8 and gnorm > 0.2:
                rb.rot_mode = best
            elif abs(Mr[2, 2]) > 0.2:
                # only yaw matters for this task: decide from the sign of the z-command response
                if Mr[2, 2] > 0:
                    rb.rot_mode = "world"
                else:
                    rb.rot_mode = "body" if R0[2, 2] < 0 else "neg"
                log("rot_mode from yaw response only", round(float(Mr[2, 2]), 3))
            log("rot_mode", rb.rot_mode)
        except EpisodeOver:
            raise
        except Exception as e:
            log("rot probe error", repr(e))
        r = move_to(rb, log, rb.pose()[:3, 3].copy(), yaw=0.0, vmax=V_MED, name="probe_restore", max_iter=10)
        log("probe restore", r)

    # ------------------------------------------------------------ press
    def press_button(self):
        rb, log = self.rb, self.log
        if self.button is None:
            log("no button found; using prior button position")
            self.button = np.array([-0.18, 0.0])
        bx, by = self.button
        rb.grip_cmd = GRIP_CLOSE
        r = move_to(rb, log, [bx, by, PRESS_APPROACH_Z], yaw=0.0, vmax=V_FAST, name="press_approach")
        log("press approach", r, "fingers", rb.get_fingers())
        # refine the button position from close range (open-gripper mask not valid: closed fingers)
        try:
            obs = rb.observe()
            if obs.get("wrist") is not None:
                save_png("press_approach_wrist.png", obs["wrist"])
        except EpisodeOver:
            raise
        except Exception:
            pass
        f = rb.get_fingers()
        if f is not None and f > 0.03:
            rb.hold(6)
            f = rb.get_fingers()
            if f is not None and f > 0.03:
                rb.grip_sign = -rb.grip_sign
                log("fingers stayed open while closing -> gripper sign flipped")
                rb.hold(8)
                log("fingers now", rb.get_fingers())
        r = move_to(rb, log, [bx, by, 0.05], yaw=0.0, vmax=V_MED, tol=0.004, name="press_pre")
        r = move_to(rb, log, [bx, by, PRESS_Z], yaw=0.0, vmax=V_SLOW, tol=0.003, max_iter=12, name="press")
        log("press", r, "pos", np.round(rb.pose()[:3, 3], 4), "fingers", rb.fingers)
        rb.hold(4)
        r = move_to(rb, log, [bx, by, HOVER_Z], yaw=0.0, vmax=V_MED, name="press_up")
        return True

    # ------------------------------------------------------------ pick
    def find_bin(self, ref_xy, tag, radius=MATCH_RADIUS, gripper_open=True):
        rb, log = self.rb, self.log
        obs = rb.observe()
        if obs["wrist"] is None:
            return None, []
        T = rb.pose()
        bins = detect_bins(obs["wrist"], T, gripper_open, exclude=self.button)
        save_png("%s_wrist.png" % tag, obs["wrist"])
        log(tag, "bins", [(np.round(b["xy"], 3).tolist(), round(b["a"], 3), b["n"], b["wh"], b["touch"]) for b in bins])
        if not bins:
            return None, []
        d = [np.linalg.norm(b["xy"] - ref_xy) for b in bins]
        i = int(np.argmin(d))
        cy = G.yaw_of(T[:3, :3])
        others = [(b["xy"], cy - b["a"]) for j, b in enumerate(bins) if j != i]
        if d[i] > radius:
            log(tag, "nearest bin too far", round(d[i], 3))
            return None, others
        return bins[i], others

    def pick(self, color, ref, tag):
        rb, log = self.rb, self.log
        if ref is None:
            log("no position for", color, "-> skipping")
            return {"ok": False}
        ref = np.asarray(ref, float)
        z_grasp = Z_GRASP
        miss_yaw = None
        for attempt in range(4):
            rb.grip_cmd = GRIP_OPEN
            cur_yaw = G.yaw_of(rb.pose()[:3, :3])
            r = move_to(rb, log, [ref[0], ref[1], HOVER_Z], yaw=cur_yaw if abs(cur_yaw) < 1.2 else 0.0,
                        vmax=V_FAST, name="hover")
            log("hover", tag, "attempt", attempt, r)
            b, others = self.find_bin(ref, "hover_%s_%d" % (tag, attempt))
            if b is None:
                move_to(rb, log, [ref[0], ref[1], 0.28], vmax=V_FAST, name="hover_high")
                b, others = self.find_bin(ref, "hoverhigh_%s_%d" % (tag, attempt), radius=0.05)
            if b is None:
                log("no bin near", tag, "; using remembered cube xy")
                b = {"xy": ref.copy(), "a": 0.0}
                others = []
            T = rb.pose()
            cur_yaw = G.yaw_of(T[:3, :3])
            yaw, hits = choose_yaw(cur_yaw, b["a"], b["xy"], others, avoid=miss_yaw)
            center = b["xy"]
            log("bin", np.round(center, 4), "a", round(b["a"], 3), "yaw", round(yaw, 3), "clearance", hits)
            move_to(rb, log, [center[0], center[1], REFINE_Z], yaw=yaw, vmax=V_MED, name="refine")
            b2, others2 = self.find_bin(center, "refine_%s_%d" % (tag, attempt), radius=0.03)
            if b2 is not None:
                T = rb.pose()
                cy = G.yaw_of(T[:3, :3])
                y2 = cy - b2["a"]
                y2 = yaw + P.wrap_quarter(y2 - yaw)
                center = b2["xy"]
                # neighbours: union of refine and hover detections (refine view is narrower but closer)
                near = list(others2)
                for o in others:
                    oxy = o[0] if isinstance(o, tuple) else o
                    if all(np.linalg.norm(oxy - (n[0] if isinstance(n, tuple) else n)) > 0.03 for n in near):
                        near.append(o)
                y3, clr = choose_yaw(y2, 0.0, center, near, avoid=miss_yaw)
                yaw = y3
                c2 = grasp_shift(center, yaw, near)
                if np.linalg.norm(c2 - center) > 0.0005:
                    log("grasp centre shifted", np.round(c2 - center, 4))
                center = c2
                log("refined", np.round(center, 4), "yaw", round(yaw, 3), "a", round(b2["a"], 3), "clearance", clr)
            move_to(rb, log, [center[0], center[1], PRE_GRASP_Z], yaw=yaw, vmax=V_MED, tol=0.004, name="pregrasp")
            r = move_to(rb, log, [center[0], center[1], z_grasp], yaw=yaw, vmax=V_SLOW, tol=0.002,
                        max_iter=20, name="descend")
            log("descend", r, "pos", np.round(rb.pose()[:3, 3], 4))
            rb.hold(8, grip=GRIP_CLOSE)
            fing = rb.get_fingers()
            log("closed fingers", fing)
            if fing is not None and fing < FINGER_EMPTY:
                log("grasp missed (empty) -> retry lower / other orientation")
                miss_yaw = yaw
                rb.hold(5, grip=GRIP_OPEN)
                move_to(rb, log, [center[0], center[1], REFINE_Z], vmax=V_MED, name="retreat")
                ref = center
                z_grasp = max(0.052, z_grasp - 0.005)
                continue
            r = move_to(rb, log, [center[0], center[1], LIFT_Z], vmax=V_MED, name="lift")
            fing2 = rb.get_fingers()
            log("lifted", r, "fingers", fing2)
            if fing2 is not None and fing2 < FINGER_EMPTY:
                log("lost during lift -> retry")
                rb.hold(4, grip=GRIP_OPEN)
                ref = center
                continue
            try:
                obs = rb.observe()
                if obs.get("front") is not None:
                    save_png("lifted_%s_front.png" % tag, obs["front"])
            except EpisodeOver:
                raise
            except Exception:
                pass
            return {"ok": True, "center": center, "yaw": yaw, "z": z_grasp}
        return {"ok": False}

    def place(self, res):
        rb, log = self.rb, self.log
        c = res["center"]
        move_to(rb, log, [c[0], c[1], res["z"] + 0.006], vmax=V_MED, tol=0.004, max_iter=25, name="place")
        rb.hold(6, grip=GRIP_OPEN)
        move_to(rb, log, [c[0], c[1], HOVER_Z], vmax=V_MED, name="place_up")

    # ------------------------------------------------------------ run
    def _safe(self, name, fn, *a):
        try:
            return fn(*a)
        except EpisodeOver:
            raise
        except Exception as e:
            self.log(name, "ERROR", repr(e), traceback.format_exc())
            return None

    def run(self):
        log = self.log
        log("=== controller", VERSION, "start")
        obs = self.init()
        self._safe("button", self.find_button, obs)
        self._safe("watch", self.watch)
        plan = self._safe("plan", self.plan) or []
        self._safe("probe", self.probe)
        self._safe("press", self.press_button)
        # flatten plan into a pick sequence; groups ordered greedily by distance from the gripper
        seq = []
        for p in plan:
            group = list(p["group"])
            if any(g is None for g in group):
                seq.append((p["color"], None))
                group = [g for g in group if g is not None]
            while group:
                cur = self.rb.pose()[:2, 3] if not seq or seq[-1][1] is None else seq[-1][1]
                j = int(np.argmin([np.linalg.norm(g - cur) for g in group]))
                seq.append((p["color"], group.pop(j)))
        log("pick sequence", [(c, None if x is None else np.round(x, 3).tolist()) for c, x in seq])
        held = None
        for i, (c, xy) in enumerate(seq):
            last = i == len(seq) - 1
            if xy is None:
                continue
            res = self._safe("pick", self.pick, c, xy, "%d_%s" % (i, c)) or {"ok": False}
            log("pick result", i, c, res.get("ok"), "steps", self.rb.steps_sent, "remaining", self.rb.steps_remaining)
            more = any(x is not None for _, x in seq[i + 1:])
            if more:
                if res.get("ok"):
                    self._safe("place", self.place, res)
                else:
                    def _reset():
                        self.rb.hold(4, grip=GRIP_OPEN)
                        move_to(self.rb, log, list(self.rb.pose()[:2, 3]) + [HOVER_Z], name="reset_up")
                    self._safe("reset", _reset)
            else:
                held = res
        for _ in range(3):
            if self.rb.complete or self.rb.ended:
                break
            self.rb.hold(5, grip=GRIP_CLOSE if (held and held.get("ok")) else None)
        log("done; complete", self.rb.complete, "ended", self.rb.ended, "steps", self.rb.steps_sent,
            "elapsed", round(time.time() - self.t0, 1))


def main(ctx):
    c = Controller(ctx)
    try:
        c.run()
    except EpisodeOver:
        c.log("episode over; complete", c.rb.complete, "steps", c.rb.steps_sent)
    except Exception as e:
        c.log("FATAL", repr(e), traceback.format_exc())
        # last resort: try to keep whatever is held
        try:
            if not c.rb.ended:
                c.rb.hold(3)
        except Exception:
            pass
